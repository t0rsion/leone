use super::*;

fn attention_dispatch_threads(
    shape: AttentionShape,
    tokens: usize,
    field: &'static str,
) -> Result<(usize, bool), BackendError> {
    let tiled = shape.head_dim() <= REDUCTION_LANES;
    let outputs = if tiled {
        batch_elements(tokens, shape.n_head(), field)?
    } else {
        batch_elements(tokens, shape.query_elements()?, field)?
    };
    let threads = if tiled {
        reduction_dispatch_threads(outputs, field)?
    } else {
        as_u32(field, outputs)?;
        outputs
    };
    Ok((threads, tiled))
}

impl MetalBackend {
    pub(super) fn allocate_attention_workspace(
        &mut self,
        shape: AttentionShape,
        rows: usize,
        tile_count: usize,
    ) -> Result<BatchAttentionWorkspace, BackendError> {
        let layouts = Self::attention_workspace_layouts(shape, rows, tile_count)?;
        let buffers = self.allocate_precharged(&layouts, MemoryClass::BackendScratch)?;
        Self::workspace_from_buffers(buffers, shape, rows, tile_count)
    }

    fn attention_workspace_layouts(
        shape: AttentionShape,
        rows: usize,
        tile_count: usize,
    ) -> Result<[BufferLayout; 6], BackendError> {
        let (query_elements, tile_words, group_words, row_words) =
            Self::attention_workspace_sizes(shape, rows, tile_count)?;
        Ok([
            Self::attention_f32_layout(query_elements)?,
            Self::attention_f32_layout(query_elements)?,
            Self::attention_u32_layout(rows)?,
            Self::attention_u32_layout(tile_words)?,
            Self::attention_u32_layout(group_words)?,
            Self::attention_u32_layout(row_words)?,
        ])
    }

    pub(super) fn attention_workspace_sizes(
        shape: AttentionShape,
        rows: usize,
        tile_count: usize,
    ) -> Result<(usize, usize, usize, usize), BackendError> {
        let query_elements =
            batch_elements(rows, shape.query_elements()?, "batch attention query")?;
        let tile_words = shape
            .n_head()
            .checked_mul(tile_count)
            .and_then(|value| value.checked_mul(rows.checked_add(1)?))
            .and_then(|value| value.checked_mul(6))
            .ok_or(BackendError::SizeOverflow {
                field: "batch attention tile descriptors",
            })?;
        let group_words = shape
            .n_head()
            .checked_mul(6)
            .ok_or(BackendError::SizeOverflow {
                field: "batch attention group descriptors",
            })?;
        let row_words = rows
            .checked_mul(shape.n_head())
            .ok_or(BackendError::SizeOverflow {
                field: "batch attention row descriptors",
            })?;
        Self::check_workspace_index_ranges(query_elements, tile_words, group_words, row_words)?;
        Ok((query_elements, tile_words, group_words, row_words))
    }

    fn check_workspace_index_ranges(
        query_elements: usize,
        tile_words: usize,
        group_words: usize,
        row_words: usize,
    ) -> Result<(), BackendError> {
        check_u32_index_range(query_elements, "batch attention query scalar index")?;
        check_u32_index_range(tile_words, "batch attention tile descriptor index")?;
        check_u32_index_range(group_words, "batch attention group descriptor index")?;
        check_u32_index_range(row_words, "batch attention row descriptor index")
    }

    fn attention_f32_layout(elements: usize) -> Result<BufferLayout, BackendError> {
        BufferLayout::f32(elements)
    }

    fn attention_u32_layout(elements: usize) -> Result<BufferLayout, BackendError> {
        BufferLayout::u32(elements)
    }

    fn workspace_from_buffers(
        mut buffers: Vec<MetalBuffer>,
        shape: AttentionShape,
        rows: usize,
        tile_count: usize,
    ) -> Result<BatchAttentionWorkspace, BackendError> {
        let row_ids = Self::take_workspace_buffer(&mut buffers, "row descriptor is missing")?;
        let groups = Self::take_workspace_buffer(&mut buffers, "group descriptor is missing")?;
        let tiles = Self::take_workspace_buffer(&mut buffers, "tile descriptor is missing")?;
        let positions = Self::take_workspace_buffer(&mut buffers, "position staging is missing")?;
        let output = Self::take_workspace_buffer(&mut buffers, "output staging is missing")?;
        let query = Self::take_workspace_buffer(&mut buffers, "query staging is missing")?;
        Ok(BatchAttentionWorkspace {
            shape,
            rows,
            tile_count,
            query,
            output,
            positions,
            tiles,
            groups,
            row_ids,
        })
    }

    fn take_workspace_buffer(
        buffers: &mut Vec<MetalBuffer>,
        field: &'static str,
    ) -> Result<MetalBuffer, BackendError> {
        buffers.pop().ok_or(BackendError::operation(
            "prepare Metal attention workspace",
            field,
        ))
    }

    fn check_attention_buffers(
        &self,
        query: &MetalBuffer,
        key_cache: &MetalBuffer,
        value_cache: &MetalBuffer,
        output: &MetalBuffer,
        shape: AttentionShape,
    ) -> Result<(), BackendError> {
        Self::check_storage_pair(
            query,
            BufferStorage::F32,
            "attention query",
            output,
            BufferStorage::F32,
            "attention output",
        )?;
        Self::check_storage_pair(
            key_cache,
            BufferStorage::F16,
            "attention key cache",
            value_cache,
            BufferStorage::F16,
            "attention value cache",
        )?;
        let cache_elements = shape.cache_elements()?;
        as_u32("attention query elements", shape.query_elements()?)?;
        as_u32("attention cache elements", cache_elements)?;
        Self::check_cache_elements(
            key_cache,
            value_cache,
            cache_elements,
            "attention key cache",
            "attention value cache",
        )
    }

    pub(super) fn check_attention_io(
        query: &MetalBuffer,
        output: &MetalBuffer,
        elements: usize,
        query_name: &'static str,
        output_name: &'static str,
    ) -> Result<(), BackendError> {
        Self::check_elements(query, elements, query_name)?;
        Self::check_elements(output, elements, output_name)
    }

    fn dispatch_gathered_decode(
        &mut self,
        query: &MetalBuffer,
        cache: KvReadView<'_, MetalBuffer>,
        output: &MetalBuffer,
        shape: AttentionShape,
        position: usize,
    ) -> Result<(), BackendError> {
        self.check_owner(query, "read Metal span attention query")?;
        self.check_owner(output, "write Metal span attention output")?;
        let visible_end = position.checked_add(1).ok_or(BackendError::SizeOverflow {
            field: "Metal gathered decode visible end",
        })?;
        let gather_shape = self.gather_span_cache(&cache, shape, visible_end)?;
        let scratch = self.span_scratch.borrow();
        let key = scratch.gather_key.as_ref().ok_or_else(|| {
            BackendError::operation("dispatch Metal span attention", "key scratch missing")
        })?;
        let value = scratch.gather_value.as_ref().ok_or_else(|| {
            BackendError::operation("dispatch Metal span attention", "value scratch missing")
        })?;
        self.attention_decode_contiguous(query, key, value, output, gather_shape, position)
    }

    fn dispatch_direct_decode(
        &mut self,
        query: &MetalBuffer,
        cache: KvReadView<'_, MetalBuffer>,
        output: &MetalBuffer,
        shape: AttentionShape,
        position: usize,
    ) -> Result<(), BackendError> {
        self.check_owner(query, "read Metal span attention query")?;
        self.check_owner(output, "write Metal span attention output")?;
        let span_count = self.prepare_span_descriptors(&cache, shape)?;
        let scratch = self.span_scratch.borrow();
        let descriptor = scratch.descriptors.as_ref().ok_or_else(|| {
            BackendError::operation("dispatch Metal span attention", "descriptor missing")
        })?;
        let buffers = Self::span_dispatch_buffers(&cache, descriptor, query, output)?;
        let args = Self::attention_decode_span_args(shape, position, span_count)?;
        self.dispatch_span(args, buffers)
    }

    pub(super) fn dispatch_attention_decode_spans(
        &mut self,
        query: &MetalBuffer,
        cache: KvReadView<'_, MetalBuffer>,
        output: &MetalBuffer,
        shape: AttentionShape,
        position: usize,
    ) -> Result<(), BackendError> {
        self.with_span_scratch(|backend| {
            if cache.spans().len() > MAX_DIRECT_KV_SPANS {
                backend.dispatch_gathered_decode(query, cache, output, shape, position)
            } else {
                backend.dispatch_direct_decode(query, cache, output, shape, position)
            }
        })
    }

    fn dispatch_gathered_prefill(
        &mut self,
        query: &MetalBuffer,
        cache: KvReadView<'_, MetalBuffer>,
        output: &MetalBuffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        Self::check_span_attention_io(query, output, shape, tokens)?;
        self.check_owner(query, "read Metal span attention query")?;
        self.check_owner(output, "write Metal span attention output")?;
        let visible_end = start_position
            .checked_add(tokens)
            .ok_or(BackendError::SizeOverflow {
                field: "Metal gathered prefill visible end",
            })?;
        let gather_shape = self.gather_span_cache(&cache, shape, visible_end)?;
        let scratch = self.span_scratch.borrow();
        let key = scratch.gather_key.as_ref().ok_or_else(|| {
            BackendError::operation("dispatch Metal span attention", "key scratch missing")
        })?;
        let value = scratch.gather_value.as_ref().ok_or_else(|| {
            BackendError::operation("dispatch Metal span attention", "value scratch missing")
        })?;
        self.attention_prefill_contiguous(
            query,
            key,
            value,
            output,
            gather_shape,
            start_position,
            tokens,
        )
    }

    fn dispatch_direct_prefill(
        &mut self,
        query: &MetalBuffer,
        cache: KvReadView<'_, MetalBuffer>,
        output: &MetalBuffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        let _ = Self::check_span_attention_io(query, output, shape, tokens)?;
        self.check_owner(query, "read Metal span attention query")?;
        self.check_owner(output, "write Metal span attention output")?;
        let span_count = self.prepare_span_descriptors(&cache, shape)?;
        let scratch = self.span_scratch.borrow();
        let descriptor = scratch.descriptors.as_ref().ok_or_else(|| {
            BackendError::operation("dispatch Metal span attention", "descriptor missing")
        })?;
        let buffers = Self::span_dispatch_buffers(&cache, descriptor, query, output)?;
        let args = Self::attention_prefill_span_args(shape, start_position, tokens, span_count)?;
        self.dispatch_span(args, buffers)
    }

    pub(super) fn dispatch_attention_prefill_spans(
        &mut self,
        query: &MetalBuffer,
        cache: KvReadView<'_, MetalBuffer>,
        output: &MetalBuffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        self.with_span_scratch(|backend| {
            if cache.spans().len() > MAX_DIRECT_KV_SPANS {
                backend.dispatch_gathered_prefill(
                    query,
                    cache,
                    output,
                    shape,
                    start_position,
                    tokens,
                )
            } else {
                backend.dispatch_direct_prefill(query, cache, output, shape, start_position, tokens)
            }
        })
    }

    fn attention_decode_args(
        shape: AttentionShape,
        position: usize,
    ) -> Result<DispatchArgs, BackendError> {
        let (threads, tiled) = attention_dispatch_threads(shape, 1, "attention dispatch threads")?;
        let mut args = Self::args(OP_ATTENTION_DECODE, threads)?;
        args.position = as_u32("attention position", position)?;
        args.max_context = as_u32("attention max context", shape.max_context())?;
        args.n_head = as_u32("attention heads", shape.n_head())?;
        args.n_head_kv = as_u32("attention KV heads", shape.n_head_kv())?;
        args.head_dim = as_u32("attention head_dim", shape.head_dim())?;
        args.pairing = u32::from(tiled);
        Ok(args)
    }

    fn attention_decode_span_args(
        shape: AttentionShape,
        position: usize,
        span_count: usize,
    ) -> Result<DispatchArgs, BackendError> {
        let mut args = Self::attention_decode_args(shape, position)?;
        args.op = OP_ATTENTION_DECODE_SPANS;
        args.row = as_u32("Metal KV span count", span_count)?;
        Ok(args)
    }

    fn attention_prefill_args(
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<DispatchArgs, BackendError> {
        let (threads, tiled) =
            attention_dispatch_threads(shape, tokens, "attention prefill dispatch threads")?;
        let mut args = Self::args(OP_ATTENTION_PREFILL, threads)?;
        args.tokens = as_u32("attention prefill tokens", tokens)?;
        args.start_position = as_u32("attention prefill start", start_position)?;
        args.max_context = as_u32("attention max context", shape.max_context())?;
        args.n_head = as_u32("attention heads", shape.n_head())?;
        args.n_head_kv = as_u32("attention KV heads", shape.n_head_kv())?;
        args.head_dim = as_u32("attention head_dim", shape.head_dim())?;
        args.pairing = u32::from(tiled);
        Ok(args)
    }

    fn attention_prefill_span_args(
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
        span_count: usize,
    ) -> Result<DispatchArgs, BackendError> {
        let mut args = Self::attention_prefill_args(shape, start_position, tokens)?;
        args.op = OP_ATTENTION_PREFILL_SPANS;
        args.row = as_u32("Metal KV span count", span_count)?;
        Ok(args)
    }

    pub(super) fn attention_decode_contiguous(
        &self,
        query: &MetalBuffer,
        key_cache: &MetalBuffer,
        value_cache: &MetalBuffer,
        output: &MetalBuffer,
        shape: AttentionShape,
        position: usize,
    ) -> Result<(), BackendError> {
        check_context_position(position, shape.max_context())?;
        self.check_attention_buffers(query, key_cache, value_cache, output, shape)?;
        let elements = shape.query_elements()?;
        Self::check_attention_io(
            query,
            output,
            elements,
            "attention query",
            "attention output",
        )?;
        let args = Self::attention_decode_args(shape, position)?;
        self.dispatch(
            args,
            [
                None,
                Some(query),
                Some(output),
                None,
                None,
                Some(key_cache),
                Some(value_cache),
                None,
                None,
                None,
                None,
                None,
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_prefill_contiguous(
        &self,
        query: &MetalBuffer,
        key_cache: &MetalBuffer,
        value_cache: &MetalBuffer,
        output: &MetalBuffer,
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
    ) -> Result<(), BackendError> {
        check_nonzero_tokens(tokens, "attention prefill tokens")?;
        check_context_range(start_position, tokens, shape.max_context())?;
        self.check_attention_buffers(query, key_cache, value_cache, output, shape)?;
        let elements = batch_elements(
            tokens,
            shape.query_elements()?,
            "attention prefill elements",
        )?;
        Self::check_attention_io(
            query,
            output,
            elements,
            "attention prefill query",
            "attention prefill output",
        )?;
        let args = Self::attention_prefill_args(shape, start_position, tokens)?;
        self.dispatch(
            args,
            [
                None,
                Some(query),
                Some(output),
                None,
                None,
                Some(key_cache),
                Some(value_cache),
                None,
                None,
                None,
                None,
                None,
            ],
        )
    }
}
