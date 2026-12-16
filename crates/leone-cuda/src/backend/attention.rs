use super::*;
use crate::cuda::attention_rows::{
    check_buffer, AppendRowsInput, AppendRowsWorkspace, AttentionRowsWorkspace, Capacity,
    MAX_FLASH_SPANS, MAX_ROWS,
};

/// Holds workspaces for row attention and KV append.
#[derive(Debug, Default)]
pub(super) struct AttentionRowWorkspace {
    workspace: Option<AttentionRowsWorkspace>,
    capacity: Capacity,
    admitted: bool,
    append: Option<AppendRowsWorkspace>,
}

impl AttentionRowWorkspace {
    /// Releases append owners and staging after the backend stream completes.
    pub(super) fn retire_append(&mut self) {
        if let Some(workspace) = &mut self.append {
            workspace.reset();
        }
    }

    fn append_prepared(&mut self) -> Result<&mut AppendRowsWorkspace, BackendError> {
        self.append.as_mut().ok_or_else(|| {
            BackendError::operation("append KV rows", "append workspace is not prepared")
        })
    }

    fn prepare_append(
        &mut self,
        context: &Context,
    ) -> Result<&mut AppendRowsWorkspace, BackendError> {
        if self.append.is_none() {
            self.append = Some(map_cuda_result(
                AppendRowsWorkspace::new(context),
                "allocate KV append row workspace",
            )?);
        }
        let workspace = self.append_prepared()?;
        workspace.reset();
        Ok(workspace)
    }

    fn prepared(&mut self) -> Result<&mut AttentionRowsWorkspace, BackendError> {
        self.workspace.as_mut().ok_or_else(|| {
            BackendError::operation("run decode row attention", "row workspace is not prepared")
        })
    }
}

impl CudaBackend {
    pub(super) fn attention_prefill_spans(
        &mut self,
        query: &CudaBuffer,
        cache: KvReadView<'_, CudaBuffer>,
        output: &mut CudaBuffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        self.ensure_span_execution_allowed()?;
        validate_span_attention_range(
            shape,
            cache.mapped_tokens(),
            start_position,
            tokens,
            "span prefill tokens",
        )?;
        let kind = span_cache_kind(cache, shape)?;
        if !flash_shape(shape, kind, cache.spans().len()) {
            return self.cublaslt_attention_prefill_spans(
                query,
                cache,
                output,
                shape,
                start_position,
                tokens,
                kind,
            );
        }
        self.flash_attention_prefill_spans(query, cache, output, shape, start_position, tokens)
    }

    fn flash_attention_prefill_spans(
        &mut self,
        query: &CudaBuffer,
        cache: KvReadView<'_, CudaBuffer>,
        output: &mut CudaBuffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        validate_flash_spans(cache, shape, self.context.device())?;
        let input = read_span_descriptors(cache, shape)?;
        let index = self.retain_span_table_input(&input)?;
        let table = span_table_from_parts(
            self.graph_capture_active,
            &self.graph_span_tables,
            &self.eager_span_tables,
            index,
        )?;
        map_cuda_result(
            crate::cuda::attention_rows::flash_prefill(
                &self.stream,
                query.f32()?,
                table,
                output.f32_mut()?,
                attention_shape(shape)?,
                start_position,
                tokens,
                input.mapped_tokens,
            ),
            "run flash prefill attention",
        )?;
        self.profile_launches(1);
        Ok(())
    }

    /// Runs span prefill through the materialized cuBLASLt path.
    ///
    /// Views that flash prefill does not accept use this path: a non-F16 cache, another
    /// head dimension, or more spans than `MAX_FLASH_SPANS`. With an F16 cache it rounds
    /// the query and the probabilities to F16, as flash prefill does, so
    /// `flash_prefill_oracle` holds both paths to the same FP64 acceptance thresholds
    /// (2e-3 maximum, 1e-4 mean absolute error) for F16 K and V in [-1, 1] and FP32
    /// queries up to magnitude 6. cuBLASLt picks its algorithm per device, so the output
    /// bits can differ between GPUs with different SM counts. The test passes on an RTX
    /// 4090 (128 SMs) and an L4 (58 SMs).
    #[allow(clippy::too_many_arguments)]
    fn cublaslt_attention_prefill_spans(
        &mut self,
        query: &CudaBuffer,
        cache: KvReadView<'_, CudaBuffer>,
        output: &mut CudaBuffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
        cache_kind: BufferStorage,
    ) -> Result<(), BackendError> {
        let cuda_shape = attention_shape(shape)?;
        let table_input = read_span_descriptors(cache, shape)?;
        let table_index = self.retain_span_table_input(&table_input)?;
        self.profile_launches(1);
        ensure_attention_scratch(self, shape, cuda_shape)?;
        run_backend_attention_prefill_span(
            self,
            query,
            output,
            cuda_shape,
            start_position,
            tokens,
            cache_kind,
            table_index,
        )
    }

    pub(super) fn attention_row_workspace_bytes(
        &self,
        plan: RowWorkspacePlan,
    ) -> Result<usize, BackendError> {
        let rows = if canonical_shape(plan.attention) {
            map_cuda_result(
                attention_row_capacity(plan).bytes(),
                "size attention row workspace",
            )?
        } else {
            0
        };
        rows.checked_add(self.fallback_attention_workspace_bytes(plan.attention)?)
            .ok_or(BackendError::SizeOverflow {
                field: "attention row workspace bytes",
            })
    }

    fn fallback_attention_workspace_bytes(
        &self,
        shape: AttentionShape,
    ) -> Result<usize, BackendError> {
        let attention = if self.attention_scratch.contains_key(&shape) {
            0
        } else {
            map_cuda_result(
                AttentionScratch::required_bytes(attention_shape(shape)?, 1),
                "size fallback attention scratch",
            )?
        };
        attention
            .checked_add(self.attention_output_workspace_bytes(shape)?)
            .ok_or(BackendError::SizeOverflow {
                field: "fallback attention scratch bytes",
            })
    }

    fn attention_output_workspace_bytes(
        &self,
        shape: AttentionShape,
    ) -> Result<usize, BackendError> {
        if !attention_prepares_output(shape) {
            return Ok(0);
        }
        let width = shape.query_elements()?;
        if self.gemv_scratch.contains_key(&width) {
            return Ok(0);
        }
        map_cuda_result(
            GemvScratch::required_bytes(width, 1),
            "size attention output scratch",
        )
    }

    pub(super) fn prepare_attention_row_workspace(
        &mut self,
        plan: RowWorkspacePlan,
    ) -> Result<(), BackendError> {
        prepare_scalar_attention_scratch(self, plan.attention, attention_shape(plan.attention)?)?;
        let capacity = if canonical_shape(plan.attention) {
            attention_row_capacity(plan)
        } else {
            Capacity::default()
        };
        if self.attention_rows.capacity != capacity {
            self.replace_attention_rows(capacity)?;
        }
        self.attention_rows.admitted = true;
        Ok(())
    }

    pub(super) fn attention_decode_rows(
        &mut self,
        mut batch: DecodeRows<'_, CudaBuffer>,
    ) -> Result<(), BackendError> {
        if !canonical_batch(&batch) {
            return leone::backend::fallback::attention_decode_rows(self, batch);
        }
        self.ensure_span_execution_allowed()?;
        validate_batch(&mut batch, self.context.device())?;
        self.grow_attention_rows(Capacity::for_shape(batch.rows.len(), batch.shape))?;
        self.stage_attention_rows(&batch)?;
        if batch
            .rows
            .iter()
            .any(|row| matches!(row.position, Position::Device(_)))
        {
            self.arm_span_error(batch.shape.max_context());
        }
        self.launch_attention_rows(batch)
    }

    fn launch_attention_rows(
        &mut self,
        batch: DecodeRows<'_, CudaBuffer>,
    ) -> Result<(), BackendError> {
        let shared_tokens = batch.shared_tokens;
        let workspace = self.attention_rows.prepared()?;
        map_cuda_result(
            workspace.launch(
                &self.stream,
                &mut self.upload_ring,
                batch.query.buffer().f32()?,
                batch.output.into_buffer().f32_mut()?,
                batch.shape,
                &mut self.span_error,
            ),
            "decode attention rows",
        )?;
        self.record_decode_row_launch(shared_tokens);
        self.profile_launches(2);
        Ok(())
    }

    fn stage_attention_rows(
        &mut self,
        batch: &DecodeRows<'_, CudaBuffer>,
    ) -> Result<(), BackendError> {
        let workspace = self.attention_rows.prepared()?;
        workspace.reset(batch.rows.len())?;
        stage_rows(workspace, batch, self.context.device())?;
        workspace
            .plan
            .finish(batch.shared_tokens, batch.shape.n_head_kv())
    }

    fn grow_attention_rows(&mut self, needed: Capacity) -> Result<(), BackendError> {
        if self.attention_rows.capacity.contains(needed) {
            return Ok(());
        }
        if self.attention_rows.admitted {
            return Err(BackendError::operation(
                "run decode row attention",
                "decode rows exceed prepared capacity",
            ));
        }
        self.replace_attention_rows(self.attention_rows.capacity.grow(needed))
    }

    fn replace_attention_rows(&mut self, capacity: Capacity) -> Result<(), BackendError> {
        let workspace = if capacity.rows == 0 {
            None
        } else {
            let workspace = map_cuda_result(
                AttentionRowsWorkspace::new(&self.context, capacity),
                "allocate attention row workspace",
            )?;
            let upload_bytes = map_cuda_result(
                workspace.upload_capacity_bytes(),
                "size attention row upload ring",
            )?;
            map_cuda_result(
                self.upload_ring.prepare_capacity(upload_bytes),
                "reserve attention row upload ring",
            )?;
            Some(workspace)
        };
        self.attention_rows.workspace = workspace;
        self.attention_rows.capacity = capacity;
        Ok(())
    }

    pub(super) fn kv_append_rows(
        &mut self,
        batch: KvAppendRows<'_, '_, CudaBuffer>,
    ) -> Result<(), BackendError> {
        if !f16_append_batch(batch.rows) {
            return leone::backend::fallback::kv_append_rows(self, batch);
        }
        validate_append_batch(&batch)?;
        self.ensure_span_execution_allowed()?;
        let workspace = self.attention_rows.prepare_append(&self.context)?;
        stage_append_rows(workspace, batch.rows, batch.shape, self.context.device())?;
        if batch
            .rows
            .iter()
            .any(|row| matches!(row.position, Position::Device(_)))
        {
            self.arm_span_error(batch.shape.max_context());
        }
        self.launch_append_rows(batch)
    }

    fn launch_append_rows(
        &mut self,
        batch: KvAppendRows<'_, '_, CudaBuffer>,
    ) -> Result<(), BackendError> {
        let workspace = self.attention_rows.append_prepared()?;
        map_cuda_result(
            workspace.launch(
                &self.stream,
                &mut self.upload_ring,
                AppendRowsInput {
                    key: batch.key.buffer().f32()?,
                    value: batch.value.buffer().f32()?,
                    shape: batch.shape,
                    status: self.hybrid_error.as_ref(),
                    span_error: &mut self.span_error,
                },
            ),
            "append KV rows",
        )?;
        self.profile_launches(1);
        Ok(())
    }
}

fn attention_row_capacity(plan: RowWorkspacePlan) -> Capacity {
    Capacity::for_shape(plan.rows.get().min(MAX_ROWS), plan.attention)
}

fn canonical_shape(shape: AttentionShape) -> bool {
    matches!(shape.head_dim(), 128 | 256) && shape.n_head() / shape.n_head_kv() == 4
}

fn canonical_batch(batch: &DecodeRows<'_, CudaBuffer>) -> bool {
    canonical_shape(batch.shape)
        && (1..=MAX_ROWS).contains(&batch.rows.len())
        && batch.rows.iter().all(|row| canonical_cache(row.cache))
}

fn canonical_cache(cache: KvReadView<'_, CudaBuffer>) -> bool {
    cache.spans().iter().all(|span| {
        span.key().layout.storage() == BufferStorage::F16
            && span.value().layout.storage() == BufferStorage::F16
    })
}

fn row_equal(name: &'static str, expected: usize, actual: usize) -> Result<(), BackendError> {
    if expected != actual {
        return Err(BackendError::SizeMismatch {
            name,
            expected,
            actual,
        });
    }
    Ok(())
}

fn validate_batch(batch: &mut DecodeRows<'_, CudaBuffer>, device: i32) -> Result<(), BackendError> {
    let rows = batch.rows.len();
    let width = batch.shape.query_elements()?;
    row_equal("query rows", rows, batch.query.rows())?;
    row_equal("output rows", rows, batch.output.rows())?;
    row_equal("query row width", width, batch.query.width())?;
    row_equal("output row width", width, batch.output.width())?;
    map_cuda_result(
        check_buffer(batch.query.buffer().f32()?, device, batch.query.elements()),
        "validate row query",
    )?;
    let elements = batch.output.elements();
    map_cuda_result(
        check_buffer(batch.output.buffer().f32()?, device, elements),
        "validate row output",
    )
}

fn stage_rows(
    workspace: &mut AttentionRowsWorkspace,
    batch: &DecodeRows<'_, CudaBuffer>,
    device: i32,
) -> Result<(), BackendError> {
    for (index, row) in batch.rows.iter().enumerate() {
        for span in row.cache.spans() {
            stage_span(workspace, index, span, batch.shape, device)?;
        }
        stage_position(workspace, row, batch.shape)?;
    }
    Ok(())
}

fn stage_span(
    workspace: &mut AttentionRowsWorkspace,
    row: usize,
    span: &leone::KvReadSpan<'_, CudaBuffer>,
    shape: AttentionShape,
    device: i32,
) -> Result<(), BackendError> {
    let (descriptor, _, _) = span_descriptor(
        span.key(),
        span.value(),
        span.logical_start(),
        span.token_count(),
        span.capacity_token_count(),
        shape,
    )?;
    let elements = span
        .capacity_token_count()
        .checked_mul(shape.projected_kv_elements()?)
        .ok_or(BackendError::SizeOverflow {
            field: "attention row KV elements",
        })?;
    map_cuda_result(
        check_buffer(span.key().f16()?, device, elements),
        "validate row key",
    )?;
    map_cuda_result(
        check_buffer(span.value().f16()?, device, elements),
        "validate row value",
    )?;
    workspace.plan.push_span(row, descriptor)
}

fn stage_position(
    workspace: &mut AttentionRowsWorkspace,
    row: &leone::backend::DecodeRow<'_, CudaBuffer>,
    shape: AttentionShape,
) -> Result<(), BackendError> {
    validate_span_read_position(row.cache, shape, row.position)?;
    let position = match row.position {
        Position::Host(position) => Position::Host(position),
        Position::Device(buffer) => Position::Device(buffer.u32()?),
    };
    map_cuda_result(workspace.position(position), "stage row position")
}

fn flash_shape(shape: AttentionShape, kind: BufferStorage, spans: usize) -> bool {
    spans <= MAX_FLASH_SPANS
        && kind == BufferStorage::F16
        && shape.head_dim() == 256
        && shape.n_head().is_multiple_of(shape.n_head_kv())
}

fn validate_flash_spans(
    cache: KvReadView<'_, CudaBuffer>,
    shape: AttentionShape,
    device: i32,
) -> Result<(), BackendError> {
    for span in cache.spans() {
        let elements = span
            .capacity_token_count()
            .checked_mul(shape.projected_kv_elements()?)
            .ok_or(BackendError::SizeOverflow {
                field: "flash prefill KV elements",
            })?;
        map_cuda_result(
            check_buffer(span.key().f16()?, device, elements),
            "validate flash key",
        )?;
        map_cuda_result(
            check_buffer(span.value().f16()?, device, elements),
            "validate flash value",
        )?;
    }
    Ok(())
}

fn validate_append_batch(batch: &KvAppendRows<'_, '_, CudaBuffer>) -> Result<(), BackendError> {
    let rows = batch.rows.len();
    let width = batch.shape.projected_kv_elements()?;
    row_equal("key rows", rows, batch.key.rows())?;
    row_equal("value rows", rows, batch.value.rows())?;
    row_equal("key row width", width, batch.key.width())?;
    row_equal("value row width", width, batch.value.width())?;
    for row in batch.rows.iter() {
        validate_span_host_position(&row.target, batch.shape, row.position)?;
    }
    Ok(())
}

fn f16_append_batch(rows: &mut [leone::backend::KvAppendRow<'_, CudaBuffer>]) -> bool {
    (1..=MAX_ROWS).contains(&rows.len())
        && rows.iter_mut().all(|row| {
            let (key, value, _, _) = row.target.reborrow().into_parts();
            key.layout.storage() == BufferStorage::F16
                && value.layout.storage() == BufferStorage::F16
        })
}

fn stage_append_rows(
    workspace: &mut AppendRowsWorkspace,
    rows: &mut [leone::backend::KvAppendRow<'_, CudaBuffer>],
    shape: AttentionShape,
    device: i32,
) -> Result<(), BackendError> {
    let mut targets = Vec::with_capacity(rows.len());
    for row in rows.iter_mut() {
        let (descriptor, owners) = append_target(row.target.reborrow(), shape, device)?;
        check_append_target(&targets, descriptor, row.position)?;
        targets.push((descriptor, row.position));
        let position = match row.position {
            Position::Host(value) => Position::Host(value),
            Position::Device(buffer) => Position::Device(buffer.u32()?),
        };
        map_cuda_result(
            workspace.push(descriptor, owners, position),
            "stage KV append row",
        )?;
    }
    Ok(())
}

fn append_target(
    target: KvWriteSpan<'_, CudaBuffer>,
    shape: AttentionShape,
    device: i32,
) -> Result<(KvSpanDescriptor, KvSpanOwners), BackendError> {
    let (descriptor, _, owners, key, value) = write_span_descriptor(target, shape)?;
    let elements = descriptor.capacity_tokens * shape.projected_kv_elements()?;
    map_cuda_result(
        check_buffer(key.f16()?, device, elements),
        "validate append key target",
    )?;
    map_cuda_result(
        check_buffer(value.f16()?, device, elements),
        "validate append value target",
    )?;
    Ok((descriptor, owners))
}

fn check_append_target(
    previous: &[(KvSpanDescriptor, Position<'_, CudaBuffer>)],
    target: KvSpanDescriptor,
    position: Position<'_, CudaBuffer>,
) -> Result<(), BackendError> {
    for (other, other_position) in previous {
        if append_targets_overlap(*other, *other_position, target, position) {
            return Err(BackendError::operation(
                "append KV rows",
                "row targets overlap",
            ));
        }
    }
    Ok(())
}

fn append_targets_overlap(
    a: KvSpanDescriptor,
    a_position: Position<'_, CudaBuffer>,
    b: KvSpanDescriptor,
    b_position: Position<'_, CudaBuffer>,
) -> bool {
    let shares_buffer =
        a.key == b.key || a.value == b.value || a.key == b.value || a.value == b.key;
    if !shares_buffer {
        return false;
    }
    // Device positions can alias even when their pointers differ. Reject uncertain overlap.
    match (a_position, b_position) {
        (Position::Host(a_pos), Position::Host(b_pos)) => {
            a.capacity_tokens != b.capacity_tokens
                || a_pos - a.logical_start == b_pos - b.logical_start
        }
        _ => true,
    }
}

#[cfg(test)]
mod append_tests {
    use super::*;

    fn target(key: usize, value: usize, start: usize) -> KvSpanDescriptor {
        KvSpanDescriptor {
            key: std::ptr::without_provenance(key),
            value: std::ptr::without_provenance(value),
            logical_start: start,
            mapped_tokens: 8,
            capacity_tokens: 8,
        }
    }

    #[test]
    fn append_targets_reject_the_same_physical_slot() {
        let first = target(1, 2, 4);
        let shifted = target(1, 2, 12);
        let previous = [(first, Position::Host(5))];
        assert!(check_append_target(&previous, first, Position::Host(5)).is_err());
        assert!(check_append_target(&previous, shifted, Position::Host(13)).is_err());
        assert!(check_append_target(&previous, first, Position::Host(6)).is_ok());
        assert!(check_append_target(&previous, target(3, 4, 4), Position::Host(5)).is_ok());
    }

    #[test]
    fn append_targets_reject_cross_key_value_aliases() {
        let previous = [(target(1, 2, 4), Position::Host(5))];
        assert!(check_append_target(&previous, target(3, 1, 4), Position::Host(5)).is_err());
        assert!(check_append_target(&previous, target(2, 3, 4), Position::Host(5)).is_err());
    }
}
