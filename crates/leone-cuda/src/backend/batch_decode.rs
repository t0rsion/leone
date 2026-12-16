use super::*;

pub use leone::backend::AttentionBatchPath as CudaAttentionBatchPath;

pub use leone::backend::AttentionBatchStats as CudaAttentionBatchStats;

pub(super) const fn max_batch_size_for(path: CudaAttentionBatchPath) -> usize {
    match path {
        CudaAttentionBatchPath::PerRow
        | CudaAttentionBatchPath::FixedTilePerRow
        | CudaAttentionBatchPath::SharedReadUnconstrained
        | CudaAttentionBatchPath::SharedReadFixedReduction => RESEARCH_BATCH_SIZE,
    }
}

#[derive(Debug)]
pub(super) struct BatchDecodeWorkspace {
    rows: DeviceBuffer<BatchDecodeRow>,
    spans: DeviceBuffer<KvSpanDescriptor>,
    row_ids: DeviceBuffer<u32>,
    groups: DeviceBuffer<BatchDecodeGroup>,
    host_rows: Vec<BatchDecodeRow>,
    host_spans: Vec<KvSpanDescriptor>,
    host_row_ids: Vec<u32>,
    host_groups: Vec<BatchDecodeGroup>,
    allocations: Vec<KvSpanAllocation>,
    _owners: Vec<KvSpanOwners>,
}

#[derive(Debug)]
struct BatchDecodeHostPlan {
    rows: Vec<BatchDecodeRow>,
    spans: Vec<KvSpanDescriptor>,
    row_ids: Vec<u32>,
    groups: Vec<BatchDecodeGroup>,
    allocations: Vec<KvSpanAllocation>,
    owners: Vec<KvSpanOwners>,
}

struct BatchDecodeRowsInput {
    rows: Vec<BatchDecodeRow>,
    spans: Vec<KvSpanDescriptor>,
    allocations: Vec<KvSpanAllocation>,
    owners: Vec<KvSpanOwners>,
    ranges: Vec<(usize, usize)>,
}

fn batch_u32(value: usize, field: &'static str) -> Result<u32, BackendError> {
    u32::try_from(value).map_err(|_| BackendError::SizeOverflow { field })
}

pub(super) fn native_batch_rows(rows: &[AttentionDecodeRow<'_, CudaBuffer>]) -> bool {
    rows.iter()
        .all(|row| matches!(row.position, Position::Host(_)) && row.shape.head_dim() <= 128)
}

pub(super) fn attention_decode_batch_scalar(
    backend: &mut CudaBackend,
    rows: &mut [AttentionDecodeRow<'_, CudaBuffer>],
) -> Result<(), BackendError> {
    for row in &mut *rows {
        backend.attention_decode_spans(
            row.query,
            row.cache,
            row.output,
            row.shape,
            row.position,
        )?;
    }
    backend
        .attention_batch_stats
        .record_dispatch(rows.len(), 0, 0);
    Ok(())
}

fn same_span_layout(left: &KvSpanDescriptor, right: &KvSpanDescriptor) -> bool {
    left.key == right.key
        && left.value == right.value
        && left.logical_start == right.logical_start
        && left.mapped_tokens == right.mapped_tokens
        && left.capacity_tokens == right.capacity_tokens
}

fn common_span_count(first: &[KvSpanDescriptor], candidate: &[KvSpanDescriptor]) -> usize {
    first
        .iter()
        .zip(candidate)
        .take_while(|(left, right)| same_span_layout(left, right))
        .count()
}

fn batch_position_descriptor(
    position: Position<'_, CudaBuffer>,
    shape: AttentionShape,
) -> Result<(*const u32, u32, u32), BackendError> {
    match position {
        Position::Host(position) => {
            let end = position.checked_add(1).ok_or(BackendError::SizeOverflow {
                field: "batch attention context",
            })?;
            if end > shape.max_context() {
                return Err(BackendError::PositionOutOfBounds {
                    position,
                    max_context: shape.max_context(),
                });
            }
            Ok((
                std::ptr::null(),
                batch_u32(position, "batch attention position")?,
                0,
            ))
        }
        Position::Device(position) => {
            let buffer = position.u32()?;
            if buffer.len() != 1 {
                return Err(BackendError::SizeMismatch {
                    name: "batch attention device position",
                    expected: 1,
                    actual: buffer.len(),
                });
            }
            Ok((buffer.const_ptr(), 0, 1))
        }
    }
}

fn check_batch_row_devices(
    row: &AttentionDecodeRow<'_, CudaBuffer>,
    device: i32,
) -> Result<(), BackendError> {
    if cuda_storage_device(&row.query.storage) != device
        || cuda_storage_device(&row.output.storage) != device
    {
        return Err(BackendError::operation(
            "prepare batched attention",
            "query and output buffers use a different CUDA device",
        ));
    }
    if let Position::Device(position) = row.position {
        if position.u32()?.device() != device {
            return Err(BackendError::operation(
                "prepare batched attention",
                "device position uses a different CUDA device",
            ));
        }
    }
    Ok(())
}

fn check_batch_span_devices(input: &SpanTableInput, device: i32) -> Result<(), BackendError> {
    if input
        .allocations
        .iter()
        .any(|allocation| allocation.device != device)
    {
        return Err(BackendError::operation(
            "prepare batched attention",
            "KV buffers use a different CUDA device",
        ));
    }
    Ok(())
}

fn batch_row_pointers(
    row: &AttentionDecodeRow<'_, CudaBuffer>,
) -> Result<(*const f32, *mut f32), BackendError> {
    Ok((
        row.query.f32()?.const_ptr(),
        row.output.f32()?.const_ptr().cast_mut(),
    ))
}

fn batch_row_descriptor(
    row: &AttentionDecodeRow<'_, CudaBuffer>,
    shape: AttentionShape,
    device: i32,
    span_offset: usize,
    span_count: usize,
) -> Result<BatchDecodeRow, BackendError> {
    check_batch_row_devices(row, device)?;
    let query_elements = shape.query_elements()?;
    let expected_layout = BufferLayout::f32(query_elements)?;
    if row.query.layout != expected_layout || row.output.layout != expected_layout {
        return Err(BackendError::operation(
            "prepare batched attention",
            "query and output layouts do not match attention shape",
        ));
    }
    let (position, host_position, device_position) =
        batch_position_descriptor(row.position, shape)?;
    let (query, output) = batch_row_pointers(row)?;
    Ok(BatchDecodeRow {
        query,
        output,
        position,
        host_position,
        spans_offset: batch_u32(span_offset, "batch attention span offset")?,
        span_count: batch_u32(span_count, "batch attention span count")?,
        device_position,
    })
}

fn prepare_batch_row(
    row: &AttentionDecodeRow<'_, CudaBuffer>,
    shape: AttentionShape,
    device: i32,
    span_offset: usize,
) -> Result<(BatchDecodeRow, SpanTableInput), BackendError> {
    if row.shape != shape {
        return Err(BackendError::operation(
            "prepare batched attention",
            "all rows must use one attention shape",
        ));
    }
    let cache_kind = span_cache_kind(row.cache, row.shape)?;
    if cache_kind != BufferStorage::F16 {
        return Err(BackendError::operation(
            "prepare batched shared attention",
            "the native path requires FP16 KV spans",
        ));
    }
    validate_span_read_position(row.cache, shape, row.position)?;
    let input = read_span_descriptors(row.cache, row.shape)?;
    check_batch_span_devices(&input, device)?;
    let descriptor =
        batch_row_descriptor(row, shape, device, span_offset, input.descriptors.len())?;
    Ok((descriptor, input))
}

fn collect_batch_rows(
    rows: &[AttentionDecodeRow<'_, CudaBuffer>],
    shape: AttentionShape,
    device: i32,
) -> Result<BatchDecodeRowsInput, BackendError> {
    let mut plan_rows = Vec::with_capacity(rows.len());
    let mut all_spans = Vec::new();
    let mut allocations = Vec::new();
    let mut owners = Vec::new();
    let mut row_span_ranges = Vec::with_capacity(rows.len());
    for row in rows {
        let span_offset = all_spans.len();
        let (descriptor, input) = prepare_batch_row(row, shape, device, span_offset)?;
        all_spans.extend_from_slice(&input.descriptors);
        allocations.extend_from_slice(&input.allocations);
        owners.extend_from_slice(&input.owners);
        row_span_ranges.push((span_offset, input.descriptors.len()));
        plan_rows.push(descriptor);
    }
    Ok(BatchDecodeRowsInput {
        rows: plan_rows,
        spans: all_spans,
        allocations,
        owners,
        ranges: row_span_ranges,
    })
}

fn span_fully_visible(span: &KvSpanDescriptor, row: &BatchDecodeRow) -> bool {
    span.logical_start
        .checked_add(span.mapped_tokens)
        .is_some_and(|end| end <= (row.host_position as usize).saturating_add(1))
}

fn collect_group_members(
    seed: usize,
    rows: &[BatchDecodeRow],
    allow_shared_reads: bool,
    assigned: &mut [bool],
    all_spans: &[KvSpanDescriptor],
    row_span_ranges: &[(usize, usize)],
) -> Vec<usize> {
    if !allow_shared_reads {
        assigned[seed] = true;
        return vec![seed];
    }
    let (seed_offset, seed_count) = row_span_ranges[seed];
    let seed_spans = &all_spans[seed_offset..seed_offset + seed_count];
    let Some(seed_span) = seed_spans.first() else {
        assigned[seed] = true;
        return vec![seed];
    };
    if !span_fully_visible(seed_span, &rows[seed]) {
        assigned[seed] = true;
        return vec![seed];
    }
    let mut members = Vec::new();
    for candidate in seed..rows.len() {
        if assigned[candidate] || members.len() == BATCH_DECODE_MAX_ROWS {
            continue;
        }
        let (offset, count) = row_span_ranges[candidate];
        let candidate_spans = &all_spans[offset..offset + count];
        if seed_spans
            .first()
            .zip(candidate_spans.first())
            .is_some_and(|(left, right)| {
                same_span_layout(left, right)
                    && span_fully_visible(seed_span, &rows[seed])
                    && span_fully_visible(right, &rows[candidate])
            })
        {
            assigned[candidate] = true;
            members.push(candidate);
        }
    }
    members
}

fn append_group_descriptors(
    groups: &mut Vec<BatchDecodeGroup>,
    row_offset: usize,
    row_count: usize,
    shared_span_offset: usize,
    shared_span_count: usize,
    shape: AttentionShape,
) -> Result<(), BackendError> {
    for query_head in 0..shape.n_head() {
        groups.push(BatchDecodeGroup {
            row_offset: batch_u32(row_offset, "batch attention row offset")?,
            row_count: batch_u32(row_count, "batch attention row count")?,
            shared_span_offset: batch_u32(
                shared_span_offset,
                "batch attention shared span offset",
            )?,
            shared_span_count: batch_u32(shared_span_count, "batch attention shared span count")?,
            query_head: batch_u32(query_head, "batch attention query head")?,
            kv_head: batch_u32(
                query_head * shape.n_head_kv() / shape.n_head(),
                "batch attention KV head",
            )?,
        });
    }
    Ok(())
}

fn append_batch_groups(
    rows: &[BatchDecodeRow],
    shape: AttentionShape,
    allow_shared_reads: bool,
    all_spans: &[KvSpanDescriptor],
    row_span_ranges: &[(usize, usize)],
) -> Result<(Vec<u32>, Vec<BatchDecodeGroup>), BackendError> {
    let rows_len = rows.len();
    let mut row_ids = Vec::new();
    let mut groups = Vec::new();
    let mut assigned = vec![false; rows_len];
    for seed in 0..rows_len {
        if assigned[seed] {
            continue;
        }
        let members = collect_group_members(
            seed,
            rows,
            allow_shared_reads,
            &mut assigned,
            all_spans,
            row_span_ranges,
        );
        let (seed_offset, seed_count) = row_span_ranges[seed];
        let seed_spans = &all_spans[seed_offset..seed_offset + seed_count];
        let shared_count = members
            .iter()
            .map(|member| {
                let (offset, count) = row_span_ranges[*member];
                let candidate_spans = &all_spans[offset..offset + count];
                common_span_count(seed_spans, candidate_spans)
                    .min(visible_span_count(seed_spans, &rows[seed]))
                    .min(visible_span_count(candidate_spans, &rows[*member]))
            })
            .min()
            .unwrap_or(0);
        let row_offset = row_ids.len();
        row_ids.extend(members.iter().map(|member| *member as u32));
        append_group_descriptors(
            &mut groups,
            row_offset,
            members.len(),
            seed_offset,
            shared_count,
            shape,
        )?;
    }
    Ok((row_ids, groups))
}

fn visible_span_count(spans: &[KvSpanDescriptor], row: &BatchDecodeRow) -> usize {
    spans
        .iter()
        .take_while(|span| span_fully_visible(span, row))
        .count()
}

fn build_batch_decode_plan(
    rows: &[AttentionDecodeRow<'_, CudaBuffer>],
    device: i32,
    allow_shared_reads: bool,
) -> Result<(BatchDecodeHostPlan, AttentionShape), BackendError> {
    let first = rows.first().ok_or(BackendError::Zero {
        field: "batch attention rows",
    })?;
    let shape = first.shape;
    let input = collect_batch_rows(rows, shape, device)?;
    let (row_ids, groups) = append_batch_groups(
        &input.rows,
        shape,
        allow_shared_reads,
        &input.spans,
        &input.ranges,
    )?;
    if input.spans.is_empty() || groups.is_empty() {
        return Err(BackendError::Zero {
            field: "batch attention descriptors",
        });
    }
    Ok((
        BatchDecodeHostPlan {
            rows: input.rows,
            spans: input.spans,
            row_ids,
            groups,
            allocations: input.allocations,
            owners: input.owners,
        },
        shape,
    ))
}

impl BatchDecodeWorkspace {
    fn new(context: &Context, plan: BatchDecodeHostPlan) -> Result<Self, BackendError> {
        let workspace = Self {
            rows: context
                .alloc_class(plan.rows.len(), MemoryClass::BackendScratch)
                .map_err(|error| cuda_error("allocate batch attention rows", error))?,
            spans: context
                .alloc_class(plan.spans.len(), MemoryClass::BackendScratch)
                .map_err(|error| cuda_error("allocate batch attention spans", error))?,
            row_ids: context
                .alloc_class(plan.row_ids.len(), MemoryClass::BackendScratch)
                .map_err(|error| cuda_error("allocate batch attention row ids", error))?,
            groups: context
                .alloc_class(plan.groups.len(), MemoryClass::BackendScratch)
                .map_err(|error| cuda_error("allocate batch attention groups", error))?,
            host_rows: plan.rows,
            host_spans: plan.spans,
            host_row_ids: plan.row_ids,
            host_groups: plan.groups,
            allocations: plan.allocations,
            _owners: plan.owners,
        };
        workspace.upload()
    }

    fn upload(mut self) -> Result<Self, BackendError> {
        self.rows
            .copy_from(&self.host_rows)
            .map_err(|error| cuda_error("upload batch attention rows", error))?;
        self.spans
            .copy_from(&self.host_spans)
            .map_err(|error| cuda_error("upload batch attention spans", error))?;
        self.row_ids
            .copy_from(&self.host_row_ids)
            .map_err(|error| cuda_error("upload batch attention row ids", error))?;
        self.groups
            .copy_from(&self.host_groups)
            .map_err(|error| cuda_error("upload batch attention groups", error))?;
        Ok(self)
    }

    fn matches(&self, plan: &BatchDecodeHostPlan) -> bool {
        self.host_rows == plan.rows
            && self.host_spans == plan.spans
            && self.host_row_ids == plan.row_ids
            && self.host_groups == plan.groups
            && self.allocations == plan.allocations
    }
}

impl CudaBackend {
    pub(super) fn prepare_batch_decode_workspace(
        &mut self,
        rows: &[AttentionDecodeRow<'_, CudaBuffer>],
        allow_shared_reads: bool,
    ) -> Result<(), BackendError> {
        let (plan, _) = build_batch_decode_plan(rows, self.context.device(), allow_shared_reads)?;
        if self.batch_workspace_index(&plan).is_some() {
            return Ok(());
        }
        if self.graph_capture_active {
            return Err(BackendError::operation(
                "prepare batched attention",
                "graph capture requires the prepared batch layout",
            ));
        }
        self.install_batch_workspace(plan)
    }

    fn batch_workspace_index(&self, plan: &BatchDecodeHostPlan) -> Option<usize> {
        self.batch_decode_workspaces
            .iter()
            .position(|workspace| workspace.matches(plan))
    }

    fn fence_batch_workspace(&self) -> Result<(), BackendError> {
        self.stream
            .synchronize()
            .map_err(|error| cuda_error("fence batch attention workspace", error))
    }

    fn install_batch_workspace(&mut self, plan: BatchDecodeHostPlan) -> Result<(), BackendError> {
        if self.batch_decode_workspaces.len() == MAX_BATCH_DECODE_WORKSPACES {
            return Err(BackendError::operation(
                "prepare batched attention",
                "batch workspace retention limit reached",
            ));
        }
        self.fence_batch_workspace()?;
        self.batch_decode_workspaces
            .push(BatchDecodeWorkspace::new(&self.context, plan)?);
        Ok(())
    }

    fn batch_decode_workspace(
        &self,
        rows: &[AttentionDecodeRow<'_, CudaBuffer>],
        allow_shared_reads: bool,
    ) -> Result<(AttentionShape, &BatchDecodeWorkspace), BackendError> {
        let (plan, shape) =
            build_batch_decode_plan(rows, self.context.device(), allow_shared_reads)?;
        let index = self.batch_workspace_index(&plan).ok_or_else(|| {
            BackendError::operation(
                "run batched attention",
                "batch attention workspace is not prepared",
            )
        })?;
        let workspace = self.batch_decode_workspaces.get(index).ok_or_else(|| {
            BackendError::operation(
                "run batched attention",
                "batch attention workspace disappeared after preflight",
            )
        })?;
        Ok((shape, workspace))
    }

    pub(super) fn retire_eager_decode_workspaces(&mut self) {
        self.eager_span_tables.clear();
        self.batch_decode_workspaces.clear();
        self.attention_rows.retire_append();
        self.hybrid_rows.invalidate_position_upload();
    }

    pub(super) fn dispatch_native_attention_decode_batch(
        &mut self,
        rows: &mut [AttentionDecodeRow<'_, CudaBuffer>],
    ) -> Result<(), BackendError> {
        let view_rows = rows
            .iter_mut()
            .map(|row| AttentionDecodeRow {
                query: row.query,
                cache: row.cache,
                output: row.output,
                shape: row.shape,
                position: row.position,
            })
            .collect::<Vec<_>>();
        let (shape, workspace) =
            self.batch_decode_workspace(&view_rows, self.attention_batch_path.uses_shared_reads())?;
        let cuda_shape = attention_shape(shape)?;
        for row in &view_rows {
            row.output.f32()?.mark_written();
        }
        attention_decode_batch_spans_f16(
            &self.stream,
            &workspace.rows,
            &workspace.spans,
            &workspace.row_ids,
            &workspace.groups,
            cuda_shape,
            BATCH_DECODE_TILE_TOKENS,
            self.attention_batch_path.fixed_reduction(),
        )
        .map_err(|error| cuda_error("launch batched span attention", error))?;
        let multi_row_groups = workspace
            .host_groups
            .iter()
            .filter(|group| group.row_count > 1)
            .count();
        self.attention_batch_stats.record_dispatch(
            rows.len(),
            workspace.host_groups.len(),
            multi_row_groups,
        );
        self.profile_launches(1);
        Ok(())
    }
}
