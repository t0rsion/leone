use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct KvSpanSignature {
    key_identity: u64,
    value_identity: u64,
    logical_start: usize,
    tokens: usize,
    capacity: usize,
}

pub(super) struct RetainedKvGather {
    shape: AttentionShape,
    pub(super) signature: Vec<KvSpanSignature>,
    pub(super) regions: Vec<CopyRegion>,
    pub(super) key: MetalBuffer,
    pub(super) value: MetalBuffer,
}

impl MetalBackend {
    pub(super) fn allocate_packed_cache(
        &mut self,
        shape: AttentionShape,
        stride: usize,
    ) -> Result<(MetalBuffer, MetalBuffer), BackendError> {
        let elements = Self::packed_cache_elements(shape, stride.max(1))?;
        let layout = BufferLayout::f16(elements)?;
        let buffers = self.allocate_precharged(&[layout, layout], MemoryClass::BackendScratch)?;
        let mut buffers = buffers.into_iter();
        let key = buffers.next().ok_or(BackendError::operation(
            "prepare Metal packed KV cache",
            "key buffer is missing",
        ))?;
        let value = buffers.next().ok_or(BackendError::operation(
            "prepare Metal packed KV cache",
            "value buffer is missing",
        ))?;
        Ok((key, value))
    }

    fn allocate_span_cache(&mut self, shape: AttentionShape) -> Result<MetalBuffer, BackendError> {
        let elements = shape.cache_elements()?;
        check_u32_index_range(elements, "Metal span gather scalar index")?;
        let layout = BufferLayout::f16(elements)?;
        self.allocate_classified(layout, MemoryClass::BackendScratch)
    }

    pub(super) fn allocate_span_gather(
        &mut self,
        cache: &KvReadView<'_, MetalBuffer>,
        shape: AttentionShape,
        signature: Vec<KvSpanSignature>,
    ) -> Result<RetainedKvGather, BackendError> {
        let key = self.allocate_span_cache(shape)?;
        let value = self.allocate_span_cache(shape)?;
        let regions = Self::build_span_copy_regions(cache, &key, &value, shape)?;
        Ok(RetainedKvGather {
            shape,
            signature,
            regions,
            key,
            value,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_cache_range_copy_regions(
        regions: &mut Vec<CopyRegion>,
        cache: &KvReadView<'_, MetalBuffer>,
        range_start: usize,
        range_end: usize,
        destination_start: usize,
        destination_stride: usize,
        shape: AttentionShape,
        key_destination: &MetalBuffer,
        value_destination: &MetalBuffer,
    ) -> Result<(), BackendError> {
        if range_start > range_end || range_end > cache.mapped_tokens() {
            return Err(BackendError::operation(
                "prepare Metal KV span copies",
                "cache copy range is outside mapped tokens",
            ));
        }
        for span in cache.spans() {
            let start = range_start.max(span.logical_start());
            let end = range_end.min(span.mapped_end());
            if start < end {
                let destination = destination_start.checked_add(start - range_start).ok_or(
                    BackendError::SizeOverflow {
                        field: "Metal packed KV destination offset",
                    },
                )?;
                Self::append_span_range_copy_regions(
                    regions,
                    span,
                    key_destination,
                    value_destination,
                    shape,
                    start - span.logical_start(),
                    end - start,
                    destination,
                    destination_stride,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn append_prefix_regions(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        shape: AttentionShape,
        shared_end: usize,
        row_offsets: &[usize],
        stride: usize,
        ends: &[usize],
        regions: &mut Vec<CopyRegion>,
        key: &MetalBuffer,
        value: &MetalBuffer,
    ) -> Result<(), BackendError> {
        let common_end = ends.iter().copied().max().unwrap_or(0).min(shared_end);
        let first = selected[0];
        Self::append_cache_range_copy_regions(
            regions,
            &rows[first].cache,
            0,
            common_end,
            0,
            stride,
            shape,
            key,
            value,
        )?;
        for (local, index) in selected.iter().copied().enumerate() {
            let start = shared_end.min(ends[local]);
            if start < ends[local] {
                Self::append_cache_range_copy_regions(
                    regions,
                    &rows[index].cache,
                    start,
                    ends[local],
                    row_offsets[local],
                    stride,
                    shape,
                    key,
                    value,
                )?;
            }
        }
        Ok(())
    }

    fn append_span_copy_regions(
        regions: &mut Vec<CopyRegion>,
        span: &KvReadSpan<'_, MetalBuffer>,
        key_destination: &MetalBuffer,
        value_destination: &MetalBuffer,
        shape: AttentionShape,
    ) -> Result<(), BackendError> {
        Self::append_span_range_copy_regions(
            regions,
            span,
            key_destination,
            value_destination,
            shape,
            0,
            span.token_count(),
            span.logical_start(),
            shape.max_context(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn append_span_range_copy_regions(
        regions: &mut Vec<CopyRegion>,
        span: &KvReadSpan<'_, MetalBuffer>,
        key_destination: &MetalBuffer,
        value_destination: &MetalBuffer,
        shape: AttentionShape,
        source_start: usize,
        tokens: usize,
        destination_start: usize,
        destination_stride: usize,
    ) -> Result<(), BackendError> {
        let source_end = source_start
            .checked_add(tokens)
            .ok_or(BackendError::SizeOverflow {
                field: "Metal KV span source range",
            })?;
        if source_end > span.token_count() {
            return Err(BackendError::operation(
                "prepare Metal KV span copies",
                "copy range exceeds the mapped span",
            ));
        }
        let bytes = tokens
            .checked_mul(shape.head_dim())
            .and_then(|value| value.checked_mul(2))
            .ok_or(BackendError::SizeOverflow {
                field: "Metal KV span copy bytes",
            })?;
        for head in 0..shape.n_head_kv() {
            let source_offset = Self::span_copy_offset(
                head,
                span.capacity_token_count(),
                shape.head_dim(),
                source_start,
            )?;
            let destination_offset = Self::span_copy_offset(
                head,
                destination_stride,
                shape.head_dim(),
                destination_start,
            )?;
            regions.push(CopyRegion::new(
                span.key().handle.raw(),
                key_destination.handle.raw(),
                source_offset,
                destination_offset,
                bytes,
            ));
            regions.push(CopyRegion::new(
                span.value().handle.raw(),
                value_destination.handle.raw(),
                source_offset,
                destination_offset,
                bytes,
            ));
        }
        Ok(())
    }

    fn batch_gather_index(
        &self,
        cache: &KvReadView<'_, MetalBuffer>,
        shape: AttentionShape,
    ) -> Result<usize, BackendError> {
        self.check_span_cache(cache, shape)?;
        let signature = Self::span_signatures(cache, shape)?;
        self.batch_kv_gathers
            .iter()
            .position(|gather| {
                gather.shape == shape
                    && (gather.signature == signature
                        || Self::same_span_storage(&gather.signature, &signature))
            })
            .ok_or_else(|| {
                BackendError::operation(
                    "dispatch Metal batch attention",
                    "KV span gather was not precharged for this batch",
                )
            })
    }

    fn build_span_copy_regions(
        cache: &KvReadView<'_, MetalBuffer>,
        key_destination: &MetalBuffer,
        value_destination: &MetalBuffer,
        shape: AttentionShape,
    ) -> Result<Vec<CopyRegion>, BackendError> {
        let region_count = Self::span_copy_region_count(cache, shape)?;
        if region_count > MAX_KV_COPY_REGIONS {
            return Err(BackendError::operation(
                "prepare Metal KV span copies",
                format!("{region_count} copy regions exceed the bounded descriptor limit"),
            ));
        }
        let mut regions = Vec::new();
        regions.try_reserve(region_count).map_err(|_| {
            BackendError::operation(
                "prepare Metal KV span copies",
                "descriptor allocation failed",
            )
        })?;
        for span in cache.spans() {
            Self::append_span_copy_regions(
                &mut regions,
                span,
                key_destination,
                value_destination,
                shape,
            )?;
        }
        Ok(regions)
    }

    fn check_prefix_signature(
        &self,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        shape_group: &AttentionShapeGroup,
        gather: &BatchAttentionGather,
        local: usize,
        index: usize,
    ) -> Result<(), BackendError> {
        let row = rows.get(index).ok_or(BackendError::operation(
            "dispatch Metal shared attention",
            "row descriptor index is outside the batch",
        ))?;
        self.check_span_cache(&row.cache, shape_group.shape)?;
        if !Self::same_prefix_storage(&row.cache, &gather.signatures[local]) {
            return Err(BackendError::operation(
                "refresh Metal shared attention",
                "the prepared KV source changed",
            ));
        }
        Ok(())
    }

    pub(super) fn clear_batch_attention_resources(&mut self) {
        self.batch_kv_gathers.clear();
        self.attention_workspaces.clear();
        self.batch_prefix_gathers.clear();
        self.prepared_batches.clear();
    }

    pub(super) fn common_prefix_end(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
    ) -> Result<usize, BackendError> {
        let first = selected.first().copied().ok_or(BackendError::Zero {
            field: "Metal shared attention rows",
        })?;
        let limit = Self::common_prefix_limit(rows, selected, first)?;
        let mut position = 0;
        while position < limit {
            match Self::common_prefix_step(rows, selected, first, position, limit)? {
                Some(next) => position = next,
                None => return Ok(position),
            }
        }
        Ok(limit)
    }

    fn common_prefix_limit(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        first: usize,
    ) -> Result<usize, BackendError> {
        let mut limit = rows
            .get(first)
            .ok_or(BackendError::operation(
                "prepare Metal shared attention",
                "row descriptor index is outside the batch",
            ))?
            .cache
            .mapped_tokens();
        for index in selected.iter().copied().skip(1) {
            limit = limit.min(
                rows.get(index)
                    .ok_or(BackendError::operation(
                        "prepare Metal shared attention",
                        "row descriptor index is outside the batch",
                    ))?
                    .cache
                    .mapped_tokens(),
            );
        }
        Ok(limit)
    }

    fn common_prefix_step(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        first: usize,
        position: usize,
        limit: usize,
    ) -> Result<Option<usize>, BackendError> {
        let reference = rows[first]
            .cache
            .span_for_position(position)
            .map(|(span, _)| span)
            .ok_or(BackendError::operation(
                "prepare Metal shared attention",
                "the first cache has a gap in mapped tokens",
            ))?;
        let mut next = reference.mapped_end().min(limit);
        for index in selected.iter().copied().skip(1) {
            let span = rows[index]
                .cache
                .span_for_position(position)
                .map(|(span, _)| span)
                .ok_or(BackendError::operation(
                    "prepare Metal shared attention",
                    "a cache has a gap in mapped tokens",
                ))?;
            if !Self::same_span_source(reference, span) {
                return Ok(None);
            }
            next = next.min(span.mapped_end());
        }
        if next <= position {
            return Err(BackendError::operation(
                "prepare Metal shared attention",
                "the shared cache span does not advance",
            ));
        }
        Ok(Some(next))
    }

    pub(super) fn packed_cache_elements(
        shape: AttentionShape,
        stride: usize,
    ) -> Result<usize, BackendError> {
        let elements = stride
            .checked_mul(shape.n_head_kv())
            .and_then(|value| value.checked_mul(shape.head_dim()))
            .ok_or(BackendError::SizeOverflow {
                field: "Metal packed KV cache elements",
            })?;
        check_u32_index_range(elements, "Metal packed KV scalar index")?;
        Ok(elements)
    }

    fn packed_region_estimate(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        shape: AttentionShape,
    ) -> Result<usize, BackendError> {
        let first = selected.first().copied().ok_or(BackendError::Zero {
            field: "Metal shared attention rows",
        })?;
        let mut total = 0_usize;
        for index in selected.iter().copied() {
            let row = rows.get(index).ok_or(BackendError::operation(
                "prepare Metal shared attention",
                "row descriptor index is outside the batch",
            ))?;
            total = total
                .checked_add(Self::span_copy_region_count(&row.cache, shape)?)
                .ok_or(BackendError::SizeOverflow {
                    field: "Metal packed KV copy regions",
                })?;
        }
        total = total
            .checked_add(Self::span_copy_region_count(&rows[first].cache, shape)?)
            .ok_or(BackendError::SizeOverflow {
                field: "Metal packed KV copy regions",
            })?;
        if total > MAX_KV_COPY_REGIONS {
            return Err(BackendError::operation(
                "prepare Metal shared attention",
                format!("{total} copy regions exceed the bounded descriptor limit"),
            ));
        }
        Ok(total)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn packed_regions(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        shape: AttentionShape,
        shared_end: usize,
        row_offsets: &[usize],
        stride: usize,
        key: &MetalBuffer,
        value: &MetalBuffer,
    ) -> Result<Vec<CopyRegion>, BackendError> {
        let capacity = Self::packed_region_estimate(rows, selected, shape)?;
        let mut regions = Vec::new();
        regions.try_reserve_exact(capacity).map_err(|_| {
            BackendError::operation(
                "prepare Metal shared attention",
                "copy descriptor allocation failed",
            )
        })?;
        let first = selected.first().copied().ok_or(BackendError::Zero {
            field: "Metal shared attention rows",
        })?;
        let common = rows.get(first).ok_or(BackendError::operation(
            "prepare Metal shared attention",
            "row descriptor index is outside the batch",
        ))?;
        Self::append_cache_range_copy_regions(
            &mut regions,
            &common.cache,
            0,
            shared_end,
            0,
            stride,
            shape,
            key,
            value,
        )?;
        for (local, index) in selected.iter().copied().enumerate() {
            let row = rows.get(index).ok_or(BackendError::operation(
                "prepare Metal shared attention",
                "row descriptor index is outside the batch",
            ))?;
            Self::append_cache_range_copy_regions(
                &mut regions,
                &row.cache,
                shared_end,
                row.cache.mapped_tokens(),
                row_offsets[local],
                stride,
                shape,
                key,
                value,
            )?;
        }
        Ok(regions)
    }

    fn prefix_causal_ends(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        shape: AttentionShape,
        positions: &[usize],
    ) -> Result<Vec<usize>, BackendError> {
        let mut ends = Vec::new();
        ends.try_reserve_exact(positions.len()).map_err(|_| {
            BackendError::operation(
                "refresh Metal shared attention",
                "position descriptor allocation failed",
            )
        })?;
        for (local, index) in selected.iter().copied().enumerate() {
            let row = rows.get(index).ok_or(BackendError::operation(
                "refresh Metal shared attention",
                "row descriptor index is outside the batch",
            ))?;
            check_context_position(positions[local], shape.max_context())?;
            let end = positions[local]
                .checked_add(1)
                .ok_or(BackendError::SizeOverflow {
                    field: "shared attention causal end",
                })?;
            if end > row.cache.mapped_tokens() {
                return Err(BackendError::PositionOutOfBounds {
                    position: end - 1,
                    max_context: row.cache.mapped_tokens(),
                });
            }
            ends.push(end);
        }
        Ok(ends)
    }

    pub(super) fn refresh_batch_gather(
        &mut self,
        cache: &KvReadView<'_, MetalBuffer>,
        shape: AttentionShape,
        causal_end: usize,
    ) -> Result<usize, BackendError> {
        let index = self.batch_gather_index(cache, shape)?;
        let gather = &mut self.batch_kv_gathers[index];
        Self::refresh_span_gather(&self.context, cache, gather, shape, causal_end)?;
        Ok(index)
    }

    pub(super) fn refresh_prefix_gather(
        &mut self,
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        shape_group: &AttentionShapeGroup,
        positions: &[usize],
    ) -> Result<usize, BackendError> {
        let index = self
            .batch_prefix_gathers
            .iter()
            .position(|gather| gather.shape == shape_group.shape && gather.rows == shape_group.rows)
            .ok_or_else(|| {
                BackendError::operation(
                    "dispatch Metal shared attention",
                    "prefix gather was not precharged for this batch",
                )
            })?;
        let gather = &self.batch_prefix_gathers[index];
        for (local, index) in shape_group.rows.iter().copied().enumerate() {
            self.check_prefix_signature(rows, shape_group, gather, local, index)?;
        }
        let gather = &mut self.batch_prefix_gathers[index];
        Self::rewrite_prefix_regions(
            rows,
            &shape_group.rows,
            shape_group.shape,
            gather.shared_end,
            &gather.row_offsets,
            gather.gather_stride,
            positions,
            &mut gather.regions,
            &gather.key,
            &gather.value,
        )?;
        self.context
            .copy_regions(&gather.regions)
            .map_err(|error| BackendError::operation("gather Metal shared KV spans", error))?;
        Ok(index)
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite_prefix_regions(
        rows: &[AttentionDecodeRow<'_, MetalBuffer>],
        selected: &[usize],
        shape: AttentionShape,
        shared_end: usize,
        row_offsets: &[usize],
        stride: usize,
        positions: &[usize],
        regions: &mut Vec<CopyRegion>,
        key: &MetalBuffer,
        value: &MetalBuffer,
    ) -> Result<(), BackendError> {
        if selected.is_empty() || selected.len() != positions.len() {
            return Err(BackendError::SizeMismatch {
                name: "shared attention positions",
                expected: selected.len(),
                actual: positions.len(),
            });
        }
        if row_offsets.len() != selected.len() {
            return Err(BackendError::SizeMismatch {
                name: "shared attention row offsets",
                expected: selected.len(),
                actual: row_offsets.len(),
            });
        }
        let ends = Self::prefix_causal_ends(rows, selected, shape, positions)?;
        regions.clear();
        Self::append_prefix_regions(
            rows,
            selected,
            shape,
            shared_end,
            row_offsets,
            stride,
            &ends,
            regions,
            key,
            value,
        )?;
        if regions.is_empty() {
            return Err(BackendError::Zero {
                field: "shared attention copy regions",
            });
        }
        Ok(())
    }

    fn same_prefix_storage(
        cache: &KvReadView<'_, MetalBuffer>,
        expected: &[KvSpanSignature],
    ) -> bool {
        cache.spans().len() == expected.len()
            && cache.spans().iter().zip(expected).all(|(span, signature)| {
                span.key().allocation.identity() == signature.key_identity
                    && span.value().allocation.identity() == signature.value_identity
                    && span.logical_start() == signature.logical_start
                    && span.token_count() == signature.tokens
                    && span.capacity_token_count() == signature.capacity
            })
    }

    fn same_span_source(
        left: &KvReadSpan<'_, MetalBuffer>,
        right: &KvReadSpan<'_, MetalBuffer>,
    ) -> bool {
        left.key().allocation.identity() == right.key().allocation.identity()
            && left.value().allocation.identity() == right.value().allocation.identity()
            && left.logical_start() == right.logical_start()
            && left.token_count() == right.token_count()
            && left.capacity_token_count() == right.capacity_token_count()
    }

    pub(super) fn same_span_storage(left: &[KvSpanSignature], right: &[KvSpanSignature]) -> bool {
        left.len() == right.len()
            && left.iter().zip(right).all(|(left, right)| {
                left.key_identity == right.key_identity
                    && left.value_identity == right.value_identity
                    && left.logical_start == right.logical_start
                    && left.tokens == right.tokens
                    && left.capacity == right.capacity
            })
    }

    fn span_copy_offset(
        head: usize,
        tokens: usize,
        head_dim: usize,
        token_offset: usize,
    ) -> Result<usize, BackendError> {
        head.checked_mul(tokens)
            .and_then(|value| value.checked_add(token_offset))
            .and_then(|value| value.checked_mul(head_dim))
            .and_then(|value| value.checked_mul(2))
            .ok_or(BackendError::SizeOverflow {
                field: "Metal KV span byte offset",
            })
    }

    fn span_copy_region_count(
        cache: &KvReadView<'_, MetalBuffer>,
        shape: AttentionShape,
    ) -> Result<usize, BackendError> {
        cache
            .spans()
            .len()
            .checked_mul(shape.n_head_kv())
            .and_then(|value| value.checked_mul(2))
            .ok_or(BackendError::SizeOverflow {
                field: "Metal KV span copy regions",
            })
    }

    pub(super) fn span_signatures(
        cache: &KvReadView<'_, MetalBuffer>,
        shape: AttentionShape,
    ) -> Result<Vec<KvSpanSignature>, BackendError> {
        let region_count = Self::span_copy_region_count(cache, shape)?;
        if region_count > MAX_KV_COPY_REGIONS {
            return Err(BackendError::operation(
                "prepare Metal KV spans",
                format!("{region_count} copy regions exceed the bounded descriptor limit"),
            ));
        }
        let mut signatures = Vec::new();
        signatures.try_reserve(cache.spans().len()).map_err(|_| {
            BackendError::operation("prepare Metal KV spans", "descriptor allocation failed")
        })?;
        for span in cache.spans() {
            signatures.push(KvSpanSignature {
                key_identity: span.key().allocation.identity(),
                value_identity: span.value().allocation.identity(),
                logical_start: span.logical_start(),
                tokens: span.token_count(),
                capacity: span.capacity_token_count(),
            });
        }
        Ok(signatures)
    }
}
