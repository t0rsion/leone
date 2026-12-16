use super::*;

pub use leone::backend::AttentionBatchPath as MetalAttentionPath;

pub use leone::backend::AttentionBatchStats as MetalAttentionBatchStats;

/// Counts successful decode calls with at least two native attention rows.
///
/// Singleton calls, fallback rows, and prefill do not contribute.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MetalAttentionRowsStats {
    /// Number of calls containing at least two native rows.
    pub dispatches: usize,
    /// Number of native rows submitted by those calls.
    pub rows: usize,
}

pub(super) struct BatchAttentionGather {
    pub(super) shape: AttentionShape,
    pub(super) rows: Vec<usize>,
    pub(super) signatures: Vec<Vec<KvSpanSignature>>,
    pub(super) shared_end: usize,
    pub(super) row_offsets: Vec<usize>,
    pub(super) gather_stride: usize,
    pub(super) regions: Vec<CopyRegion>,
    pub(super) key: MetalBuffer,
    pub(super) value: MetalBuffer,
    tiles: Vec<u32>,
    groups: Vec<u32>,
    row_ids: Vec<u32>,
}

pub(super) struct PreparedBatchAttention {
    pub(super) workspaces: Vec<BatchAttentionWorkspace>,
    pub(super) gathers: Vec<RetainedKvGather>,
    pub(super) prefix_gathers: Vec<BatchAttentionGather>,
}

pub(super) struct BatchAttentionWorkspace {
    pub(super) shape: AttentionShape,
    pub(super) rows: usize,
    pub(super) tile_count: usize,
    pub(super) query: MetalBuffer,
    pub(super) output: MetalBuffer,
    pub(super) positions: MetalBuffer,
    pub(super) tiles: MetalBuffer,
    pub(super) groups: MetalBuffer,
    pub(super) row_ids: MetalBuffer,
}

struct AttentionBatchGroup {
    signature: Vec<KvSpanSignature>,
    rows: Vec<usize>,
}

pub(super) struct AttentionShapeGroup {
    pub(super) shape: AttentionShape,
    pub(super) rows: Vec<usize>,
}

pub(super) type AttentionDescriptorWords = (Vec<u32>, Vec<u32>, Vec<u32>);

impl MetalBackend {
    pub(super) fn check_batch_attention_rows(
        &self,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
    ) -> Result<Vec<AttentionShapeGroup>, BackendError> {
        rows.first().ok_or(BackendError::Zero {
            field: "Metal batch attention rows",
        })?;
        if rows.len() > ATTENTION_MAX_BATCH_ROWS {
            return Err(BackendError::operation(
                "prepare Metal batch attention",
                "the batch row limit was exceeded",
            ));
        }
        for row in rows {
            self.check_batch_attention_row(row)?;
        }
        Self::shape_groups(rows)
    }

    fn shape_groups(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
    ) -> Result<Vec<AttentionShapeGroup>, BackendError> {
        let mut groups = Vec::new();
        groups.try_reserve(rows.len()).map_err(|_| {
            BackendError::operation(
                "prepare Metal batch attention",
                "shape descriptor allocation failed",
            )
        })?;
        for (row_index, row) in rows.iter().enumerate() {
            if let Some(group) = groups
                .iter_mut()
                .find(|group: &&mut AttentionShapeGroup| group.shape == row.shape)
            {
                group.rows.push(row_index);
            } else {
                groups.push(AttentionShapeGroup {
                    shape: row.shape,
                    rows: vec![row_index],
                });
            }
        }
        Ok(groups)
    }

    fn check_batch_attention_row(
        &self,
        row: &AttentionDecodeRow<'_, MetalBuffer>,
    ) -> Result<(), BackendError> {
        self.check_batch_row_buffers(row)?;
        self.check_batch_row_shape(row.shape)?;
        Self::check_batch_position(self, row)
    }

    fn check_batch_row_buffers(
        &self,
        row: &AttentionDecodeRow<'_, MetalBuffer>,
    ) -> Result<(), BackendError> {
        self.check_owner(row.query, "prepare Metal batch query")?;
        self.check_owner(row.output, "prepare Metal batch output")?;
        Self::check_storage(row.query, BufferStorage::F32, "batch attention query")?;
        Self::check_storage(row.output, BufferStorage::F32, "batch attention output")?;
        let elements = row.shape.query_elements()?;
        Self::check_elements(row.query, elements, "batch attention query")?;
        Self::check_elements(row.output, elements, "batch attention output")
    }

    fn check_batch_row_shape(&self, shape: AttentionShape) -> Result<(), BackendError> {
        if self.attention_path.uses_native_kernel() && shape.head_dim() > ATTENTION_MAX_HEAD_DIM {
            return Err(BackendError::operation(
                "prepare Metal batch attention",
                "the four-path kernels require head_dim at most 128",
            ));
        }
        Ok(())
    }

    fn check_batch_position(
        backend: &Self,
        row: &AttentionDecodeRow<'_, MetalBuffer>,
    ) -> Result<(), BackendError> {
        match row.position {
            Position::Host(position) => {
                check_context_position(position, row.shape.max_context())?;
                let end = position.checked_add(1).ok_or(BackendError::SizeOverflow {
                    field: "Metal batch attention context",
                })?;
                if end > row.cache.mapped_tokens() {
                    return Err(BackendError::PositionOutOfBounds {
                        position: end - 1,
                        max_context: row.cache.mapped_tokens(),
                    });
                }
            }
            Position::Device(buffer) => {
                backend.check_owner(buffer, "prepare Metal batch position")?;
                Self::check_storage(buffer, BufferStorage::U32, "batch attention position")?;
                Self::check_elements(buffer, 1, "batch attention position")?;
                if row.cache.mapped_tokens() == 0 {
                    return Err(BackendError::Zero {
                        field: "batch attention mapped tokens",
                    });
                }
            }
        }
        Ok(())
    }

    fn allocate_attention_workspaces(
        &mut self,
        groups: &[AttentionShapeGroup],
    ) -> Result<Vec<BatchAttentionWorkspace>, BackendError> {
        if !self.attention_path.uses_native_kernel() {
            return Ok(Vec::new());
        }
        let mut workspaces = Vec::new();
        workspaces.try_reserve_exact(groups.len()).map_err(|_| {
            BackendError::operation(
                "prepare Metal attention workspace",
                "workspace list allocation failed",
            )
        })?;
        for group in groups {
            let tile_count = Self::attention_tile_count(group.shape)?;
            workspaces.push(self.allocate_attention_workspace(
                group.shape,
                group.rows.len(),
                tile_count,
            )?);
        }
        Ok(workspaces)
    }

    fn allocate_batch_gathers(
        &mut self,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        shape_groups: &[AttentionShapeGroup],
    ) -> Result<Vec<RetainedKvGather>, BackendError> {
        let mut gathers = Vec::new();
        for shape_group in shape_groups {
            let cache_groups = Self::cache_groups(rows, &shape_group.rows, shape_group.shape)?;
            for cache_group in cache_groups {
                let row = rows
                    .get(cache_group.rows[0])
                    .ok_or(BackendError::operation(
                        "prepare Metal batch attention",
                        "cache group row is outside the batch",
                    ))?;
                self.check_span_cache(&row.cache, shape_group.shape)?;
                gathers.push(self.allocate_span_gather(
                    &row.cache,
                    shape_group.shape,
                    cache_group.signature,
                )?);
            }
        }
        Ok(gathers)
    }

    fn allocate_prefix_gather(
        &mut self,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        shape: AttentionShape,
    ) -> Result<BatchAttentionGather, BackendError> {
        self.check_prefix_caches(rows, selected, shape)?;
        let common_end = Self::common_prefix_end(rows, selected)?;
        let shared_end = common_end / ATTENTION_TILE_TOKENS * ATTENTION_TILE_TOKENS;
        let (row_offsets, stride) = Self::prefix_row_layout(rows, selected, shared_end)?;
        let (key, value) = self.allocate_packed_cache(shape, stride)?;
        let regions = Self::packed_regions(
            rows,
            selected,
            shape,
            shared_end,
            &row_offsets,
            stride.max(1),
            &key,
            &value,
        )?;
        let signatures = selected
            .iter()
            .map(|index| Self::span_signatures(&rows[*index].cache, shape))
            .collect::<Result<Vec<_>, _>>()?;
        let reverse = self.attention_path == MetalAttentionPath::SharedReadUnconstrained;
        let (tiles, groups, row_ids) = Self::prefix_descriptor_words(
            rows,
            selected,
            shape,
            shared_end,
            &row_offsets,
            reverse,
        )?;
        Ok(BatchAttentionGather {
            shape,
            rows: selected.to_vec(),
            signatures,
            shared_end,
            row_offsets,
            gather_stride: stride.max(1),
            regions,
            key,
            value,
            tiles,
            groups,
            row_ids,
        })
    }

    fn check_prefix_caches(
        &self,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        shape: AttentionShape,
    ) -> Result<(), BackendError> {
        for index in selected.iter().copied() {
            let row = rows.get(index).ok_or(BackendError::operation(
                "prepare Metal shared attention",
                "row descriptor index is outside the batch",
            ))?;
            self.check_span_cache(&row.cache, shape)?;
        }
        Ok(())
    }

    fn prefix_row_layout(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        shared_end: usize,
    ) -> Result<(Vec<usize>, usize), BackendError> {
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(selected.len()).map_err(|_| {
            BackendError::operation(
                "prepare Metal shared attention",
                "row offset allocation failed",
            )
        })?;
        let mut stride = shared_end;
        for index in selected.iter().copied() {
            offsets.push(stride);
            let mapped = rows
                .get(index)
                .ok_or(BackendError::operation(
                    "prepare Metal shared attention",
                    "row descriptor index is outside the batch",
                ))?
                .cache
                .mapped_tokens();
            stride = stride
                .checked_add(mapped.saturating_sub(shared_end))
                .ok_or(BackendError::SizeOverflow {
                    field: "Metal packed KV cache stride",
                })?;
        }
        Ok((offsets, stride))
    }

    fn allocate_prefix_gathers(
        &mut self,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        shape_groups: &[AttentionShapeGroup],
    ) -> Result<Vec<BatchAttentionGather>, BackendError> {
        let mut gathers = Vec::new();
        gathers.try_reserve_exact(shape_groups.len()).map_err(|_| {
            BackendError::operation(
                "prepare Metal shared attention",
                "prefix gather list allocation failed",
            )
        })?;
        for group in shape_groups {
            gathers.push(self.allocate_prefix_gather(rows, &group.rows, group.shape)?);
        }
        Ok(gathers)
    }

    pub(super) fn prepare_batch_attention_resources(
        &mut self,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        shape_groups: &[AttentionShapeGroup],
    ) -> Result<PreparedBatchAttention, BackendError> {
        let workspaces = self.allocate_attention_workspaces(shape_groups)?;
        let (gathers, prefix_gathers) = match self.attention_path {
            MetalAttentionPath::PerRow => (Vec::new(), Vec::new()),
            MetalAttentionPath::FixedTilePerRow => {
                (self.allocate_batch_gathers(rows, shape_groups)?, Vec::new())
            }
            MetalAttentionPath::SharedReadUnconstrained
            | MetalAttentionPath::SharedReadFixedReduction => (
                Vec::new(),
                self.allocate_prefix_gathers(rows, shape_groups)?,
            ),
        };
        Ok(PreparedBatchAttention {
            workspaces,
            gathers,
            prefix_gathers,
        })
    }

    fn cache_groups(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        shape: AttentionShape,
    ) -> Result<Vec<AttentionBatchGroup>, BackendError> {
        let mut groups = Vec::new();
        for row_index in selected.iter().copied() {
            let row = rows.get(row_index).ok_or(BackendError::operation(
                "prepare Metal batch attention",
                "row descriptor index is outside the batch",
            ))?;
            let signature = Self::span_signatures(&row.cache, shape)?;
            if let Some(group) = groups
                .iter_mut()
                .find(|group: &&mut AttentionBatchGroup| group.signature == signature)
            {
                group.rows.push(row_index);
            } else {
                groups.push(AttentionBatchGroup {
                    signature,
                    rows: vec![row_index],
                });
            }
        }
        Ok(groups)
    }

    fn write_words(buffer: &MetalBuffer, values: &[u32]) -> Result<(), BackendError> {
        if buffer.layout.storage() != BufferStorage::U32 {
            return Err(BackendError::operation(
                "write Metal attention descriptors",
                "descriptor buffer is not u32",
            ));
        }
        if buffer.layout.elements() < values.len() {
            return Err(BackendError::SizeMismatch {
                name: "Metal attention descriptors",
                expected: values.len(),
                actual: buffer.layout.elements(),
            });
        }
        buffer
            .handle
            .write(&Self::as_u32_bytes(values))
            .map_err(|error| BackendError::operation("write Metal attention descriptors", error))
    }

    fn stage_batch_rows(
        &self,
        workspace: &BatchAttentionWorkspace,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
    ) -> Result<Vec<usize>, BackendError> {
        self.stage_query_copies(workspace, rows, selected)?;
        let (positions, device_copies) = Self::position_stage(workspace, rows, selected)?;
        Self::write_words(&workspace.positions, &positions)?;
        if !device_copies.is_empty() {
            self.context.copy_regions(&device_copies).map_err(|error| {
                BackendError::operation("stage Metal attention positions", error)
            })?;
        }
        let positions = Self::read_staged_positions(workspace, selected.len())?;
        Self::validate_staged_positions(rows, selected, &positions)?;
        Ok(positions)
    }

    fn stage_query_copies(
        &self,
        workspace: &BatchAttentionWorkspace,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
    ) -> Result<(), BackendError> {
        let row_bytes = Self::batch_row_bytes(workspace.shape)?;
        let mut copies = Vec::new();
        copies.try_reserve_exact(selected.len()).map_err(|_| {
            BackendError::operation(
                "stage Metal attention queries",
                "copy descriptor allocation failed",
            )
        })?;
        for (local, index) in selected.iter().copied().enumerate() {
            copies.push(CopyRegion::new(
                rows[index].query.handle.raw(),
                workspace.query.handle.raw(),
                0,
                local
                    .checked_mul(row_bytes)
                    .ok_or(BackendError::SizeOverflow {
                        field: "batch attention query staging offset",
                    })?,
                row_bytes,
            ));
        }
        self.context
            .copy_regions(&copies)
            .map_err(|error| BackendError::operation("stage Metal attention queries", error))
    }

    fn batch_row_bytes(shape: AttentionShape) -> Result<usize, BackendError> {
        shape
            .query_elements()?
            .checked_mul(4)
            .ok_or(BackendError::SizeOverflow {
                field: "batch attention row bytes",
            })
    }

    fn position_stage(
        workspace: &BatchAttentionWorkspace,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
    ) -> Result<(Vec<u32>, Vec<CopyRegion>), BackendError> {
        let mut positions = vec![0_u32; selected.len()];
        let mut position_copies = Vec::new();
        for (local, index) in selected.iter().copied().enumerate() {
            match rows[index].position {
                Position::Host(position) => {
                    positions[local] = as_u32("batch attention position", position)?
                }
                Position::Device(buffer) => position_copies.push(CopyRegion::new(
                    buffer.handle.raw(),
                    workspace.positions.handle.raw(),
                    0,
                    local.checked_mul(4).ok_or(BackendError::SizeOverflow {
                        field: "batch attention position offset",
                    })?,
                    4,
                )),
            }
        }
        Ok((positions, position_copies))
    }

    fn read_staged_positions(
        workspace: &BatchAttentionWorkspace,
        count: usize,
    ) -> Result<Vec<usize>, BackendError> {
        let bytes_len = count.checked_mul(4).ok_or(BackendError::SizeOverflow {
            field: "batch attention position bytes",
        })?;
        let mut bytes = vec![0_u8; bytes_len];
        workspace
            .positions
            .handle
            .read(&mut bytes)
            .map_err(|error| BackendError::operation("read Metal attention positions", error))?;
        bytes
            .chunks_exact(4)
            .map(|chunk| {
                usize::try_from(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .map_err(|_| BackendError::SizeOverflow {
                        field: "batch attention position",
                    })
            })
            .collect()
    }

    fn validate_staged_positions(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        positions: &[usize],
    ) -> Result<(), BackendError> {
        if positions.len() != selected.len() {
            return Err(BackendError::SizeMismatch {
                name: "batch attention positions",
                expected: selected.len(),
                actual: positions.len(),
            });
        }
        for (local, index) in selected.iter().copied().enumerate() {
            let row = rows.get(index).ok_or(BackendError::operation(
                "stage Metal attention positions",
                "row descriptor index is outside the batch",
            ))?;
            let position = positions[local];
            check_context_position(position, row.shape.max_context())?;
            let end = position.checked_add(1).ok_or(BackendError::SizeOverflow {
                field: "Metal batch attention context",
            })?;
            if end > row.cache.mapped_tokens() {
                return Err(BackendError::PositionOutOfBounds {
                    position: end - 1,
                    max_context: row.cache.mapped_tokens(),
                });
            }
        }
        Ok(())
    }

    fn copy_batch_outputs(
        &self,
        workspace: &BatchAttentionWorkspace,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
    ) -> Result<(), BackendError> {
        let row_bytes = Self::batch_row_bytes(workspace.shape)?;
        let mut copies = Vec::new();
        copies.try_reserve_exact(selected.len()).map_err(|_| {
            BackendError::operation(
                "store Metal attention outputs",
                "copy descriptor allocation failed",
            )
        })?;
        for (local, index) in selected.iter().copied().enumerate() {
            copies.push(CopyRegion::new(
                workspace.output.handle.raw(),
                rows[index].output.handle.raw(),
                local
                    .checked_mul(row_bytes)
                    .ok_or(BackendError::SizeOverflow {
                        field: "batch attention output staging offset",
                    })?,
                0,
                row_bytes,
            ));
        }
        self.context
            .copy_regions(&copies)
            .map_err(|error| BackendError::operation("store Metal attention outputs", error))
    }

    fn batch_attention_args(
        shape: AttentionShape,
        path: MetalAttentionPath,
        rows: usize,
        tile_count: usize,
        groups: usize,
    ) -> Result<DispatchArgs, BackendError> {
        let op = Self::batch_attention_op(path)?;
        let threads = Self::batch_attention_threads(path, rows, groups, shape)?;
        let mut args = Self::args(op, threads)?;
        Self::set_batch_attention_dimensions(&mut args, shape, rows, tile_count, groups)?;
        Self::set_batch_threadgroup_bytes(&mut args, path, shape)?;
        Ok(args)
    }

    fn batch_attention_op(path: MetalAttentionPath) -> Result<u32, BackendError> {
        match path {
            MetalAttentionPath::FixedTilePerRow => Ok(OP_ATTENTION_BATCH_FIXED_TILE),
            MetalAttentionPath::SharedReadUnconstrained => Ok(OP_ATTENTION_BATCH_SHARED),
            MetalAttentionPath::SharedReadFixedReduction => Ok(OP_ATTENTION_BATCH_FIXED_SHARED),
            MetalAttentionPath::PerRow => Err(BackendError::operation(
                "dispatch Metal batch attention",
                "per-row path has no batch descriptor dispatch",
            )),
        }
    }

    fn batch_attention_threads(
        path: MetalAttentionPath,
        rows: usize,
        groups: usize,
        shape: AttentionShape,
    ) -> Result<usize, BackendError> {
        match path {
            MetalAttentionPath::FixedTilePerRow => {
                batch_elements(rows, shape.n_head(), "batch attention threads")
            }
            MetalAttentionPath::SharedReadUnconstrained
            | MetalAttentionPath::SharedReadFixedReduction => {
                batch_elements(groups, 256, "batch attention shared threads")
            }
            MetalAttentionPath::PerRow => Ok(1),
        }
    }

    fn set_batch_attention_dimensions(
        args: &mut DispatchArgs,
        shape: AttentionShape,
        rows: usize,
        tile_count: usize,
        groups: usize,
    ) -> Result<(), BackendError> {
        Self::set_batch_shape_dimensions(args, shape)?;
        Self::set_batch_descriptor_dimensions(args, rows, tile_count, groups)
    }

    fn set_batch_shape_dimensions(
        args: &mut DispatchArgs,
        shape: AttentionShape,
    ) -> Result<(), BackendError> {
        args.max_context = as_u32("batch attention max context", shape.max_context())?;
        args.gather_stride = args.max_context;
        args.n_head = as_u32("batch attention heads", shape.n_head())?;
        args.n_head_kv = as_u32("batch attention KV heads", shape.n_head_kv())?;
        args.head_dim = as_u32("batch attention head_dim", shape.head_dim())?;
        Ok(())
    }

    fn set_batch_descriptor_dimensions(
        args: &mut DispatchArgs,
        rows: usize,
        tile_count: usize,
        groups: usize,
    ) -> Result<(), BackendError> {
        args.rows = as_u32("batch attention rows", rows)?;
        args.tokens = as_u32("batch attention tile count", tile_count)?;
        args.batch_rows = as_u32("batch attention rows", rows)?;
        args.tile_tokens = as_u32("batch attention tile tokens", ATTENTION_TILE_TOKENS)?;
        args.tile_count = as_u32("batch attention tile count", tile_count)?;
        args.group_count = as_u32("batch attention groups", groups)?;
        Ok(())
    }

    fn set_batch_threadgroup_bytes(
        args: &mut DispatchArgs,
        path: MetalAttentionPath,
        shape: AttentionShape,
    ) -> Result<(), BackendError> {
        if matches!(
            path,
            MetalAttentionPath::SharedReadUnconstrained
                | MetalAttentionPath::SharedReadFixedReduction
        ) {
            args.threadgroup_bytes = as_u32(
                "batch attention threadgroup bytes",
                ATTENTION_TILE_TOKENS
                    .checked_mul(shape.head_dim())
                    .and_then(|elements| elements.checked_mul(2 * 2))
                    .ok_or(BackendError::SizeOverflow {
                        field: "batch attention threadgroup bytes",
                    })?,
            )?;
        }
        Ok(())
    }

    fn dispatch_batch_group(
        &mut self,
        workspace: &BatchAttentionWorkspace,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        shape: AttentionShape,
    ) -> Result<(), BackendError> {
        let positions = self.stage_batch_rows(workspace, rows, selected)?;
        let causal_end = positions
            .iter()
            .copied()
            .max()
            .and_then(|position| position.checked_add(1))
            .ok_or(BackendError::Zero {
                field: "batch attention positions",
            })?;
        let gather_index =
            self.refresh_batch_gather(&rows[selected[0]].cache, shape, causal_end)?;
        let gather = &self.batch_kv_gathers[gather_index];
        let (tiles, groups, row_ids) = self.batch_descriptor_words(shape, selected.len())?;
        let group_count = self.write_batch_descriptors(workspace, &tiles, &groups, &row_ids)?;
        let args = Self::batch_attention_args(
            shape,
            self.attention_path,
            selected.len(),
            workspace.tile_count,
            group_count,
        )?;
        self.dispatch_batch_kernel(workspace, gather, args)?;
        self.copy_batch_outputs(workspace, rows, selected)
    }

    fn write_batch_descriptors(
        &self,
        workspace: &BatchAttentionWorkspace,
        tiles: &[u32],
        groups: &[u32],
        row_ids: &[u32],
    ) -> Result<usize, BackendError> {
        Self::write_words(&workspace.tiles, tiles)?;
        if groups.is_empty() {
            return Ok(0);
        }
        Self::write_words(&workspace.groups, groups)?;
        Self::write_words(&workspace.row_ids, row_ids)?;
        Ok(groups.len() / 6)
    }

    fn batch_descriptor_words(
        &self,
        shape: AttentionShape,
        rows: usize,
    ) -> Result<AttentionDescriptorWords, BackendError> {
        match self.attention_path {
            MetalAttentionPath::SharedReadUnconstrained => {
                Self::shared_descriptor_words(shape, rows, true)
            }
            MetalAttentionPath::SharedReadFixedReduction => {
                Self::shared_descriptor_words(shape, rows, false)
            }
            MetalAttentionPath::FixedTilePerRow => {
                Ok((Self::tile_words(shape, false)?, Vec::new(), Vec::new()))
            }
            MetalAttentionPath::PerRow => Err(BackendError::operation(
                "dispatch Metal batch attention",
                "per-row path has no batch descriptor dispatch",
            )),
        }
    }

    fn dispatch_batch_kernel(
        &self,
        workspace: &BatchAttentionWorkspace,
        gather: &RetainedKvGather,
        args: DispatchArgs,
    ) -> Result<(), BackendError> {
        self.dispatch_batch_buffers(workspace, &gather.key, &gather.value, args)
    }

    fn dispatch_batch_buffers(
        &self,
        workspace: &BatchAttentionWorkspace,
        key: &MetalBuffer,
        value: &MetalBuffer,
        args: DispatchArgs,
    ) -> Result<(), BackendError> {
        self.dispatch(
            args,
            [
                None,
                Some(&workspace.query),
                Some(&workspace.output),
                None,
                None,
                Some(key),
                Some(value),
                None,
                Some(&workspace.tiles),
                Some(&workspace.groups),
                Some(&workspace.row_ids),
                Some(&workspace.positions),
            ],
        )
    }

    pub(super) fn dispatch_batch_per_row(
        &mut self,
        rows: &mut [AttentionDecodeRow<'_, MetalBuffer>],
    ) -> Result<(), BackendError> {
        for row in rows {
            self.attention_decode_spans(row.query, row.cache, row.output, row.shape, row.position)?;
        }
        Ok(())
    }

    pub(super) fn batch_group_stats(
        &self,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        shape_groups: &[AttentionShapeGroup],
    ) -> Result<(usize, usize), BackendError> {
        let mut groups = 0_usize;
        let mut multi_row_groups = 0_usize;
        for shape_group in shape_groups {
            let head_groups = shape_group.shape.n_head();
            if self.attention_path.uses_shared_reads() {
                groups = groups.saturating_add(head_groups);
                if shape_group.rows.len() > 1 {
                    multi_row_groups = multi_row_groups.saturating_add(head_groups);
                }
                continue;
            }
            for group in Self::cache_groups(rows, &shape_group.rows, shape_group.shape)? {
                groups = groups.saturating_add(head_groups);
                if group.rows.len() > 1 {
                    multi_row_groups = multi_row_groups.saturating_add(head_groups);
                }
            }
        }
        Ok((groups, multi_row_groups))
    }

    fn dispatch_batch_groups(
        &mut self,
        workspace: &BatchAttentionWorkspace,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        shape_group: &AttentionShapeGroup,
    ) -> Result<(), BackendError> {
        if workspace.shape != shape_group.shape || workspace.rows < shape_group.rows.len() {
            return Err(BackendError::operation(
                "dispatch Metal batch attention",
                "prepared workspace does not match the shape group",
            ));
        }
        if self.attention_path.uses_shared_reads() {
            self.dispatch_shared_batch_group(workspace, rows, shape_group)?;
        } else {
            let groups = Self::cache_groups(rows, &shape_group.rows, shape_group.shape)?;
            for group in &groups {
                self.dispatch_batch_group(workspace, rows, &group.rows, shape_group.shape)?;
            }
        }
        Ok(())
    }

    fn dispatch_shared_batch_group(
        &mut self,
        workspace: &BatchAttentionWorkspace,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        shape_group: &AttentionShapeGroup,
    ) -> Result<(), BackendError> {
        let positions = self.stage_batch_rows(workspace, rows, &shape_group.rows)?;
        let gather_index = self.refresh_prefix_gather(rows, shape_group, &positions)?;
        let gather = &self.batch_prefix_gathers[gather_index];
        let group_count = self.write_batch_descriptors(
            workspace,
            &gather.tiles,
            &gather.groups,
            &gather.row_ids,
        )?;
        let stride =
            shape_group
                .shape
                .n_head()
                .checked_mul(6)
                .ok_or(BackendError::SizeOverflow {
                    field: "shared tile descriptor stride",
                })?;
        let tile_count =
            gather
                .tiles
                .len()
                .checked_div(stride)
                .ok_or(BackendError::SizeOverflow {
                    field: "shared tile descriptor count",
                })?;
        let mut args = Self::batch_attention_args(
            shape_group.shape,
            self.attention_path,
            shape_group.rows.len(),
            tile_count,
            group_count,
        )?;
        args.gather_stride = as_u32("shared KV gather stride", gather.gather_stride)?;
        self.dispatch_batch_buffers(workspace, &gather.key, &gather.value, args)?;
        self.copy_batch_outputs(workspace, rows, &shape_group.rows)
    }

    pub(super) fn dispatch_batch_shape_groups(
        &mut self,
        workspaces: &[BatchAttentionWorkspace],
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        shape_groups: &[AttentionShapeGroup],
    ) -> Result<(), BackendError> {
        for shape_group in shape_groups {
            let workspace = workspaces
                .iter()
                .find(|workspace| workspace.shape == shape_group.shape)
                .ok_or_else(|| {
                    BackendError::operation(
                        "dispatch Metal batch attention",
                        "prepared workspace is missing a shape group",
                    )
                })?;
            self.dispatch_batch_groups(workspace, rows, shape_group)?;
        }
        Ok(())
    }
}
