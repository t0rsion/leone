use super::*;

#[derive(Default)]
pub(super) struct SpanScratch {
    pub(super) descriptors: Option<MetalBuffer>,
    pub(super) attention: Option<MetalBuffer>,
    pub(super) gather_key: Option<MetalBuffer>,
    pub(super) gather_value: Option<MetalBuffer>,
    gather_dimensions: Option<(usize, usize)>,
}

impl SpanScratch {
    fn shared_handles(&self) -> Self {
        Self {
            descriptors: self.descriptors.as_ref().map(MetalBuffer::shared_handle),
            attention: self.attention.as_ref().map(MetalBuffer::shared_handle),
            gather_key: self.gather_key.as_ref().map(MetalBuffer::shared_handle),
            gather_value: self.gather_value.as_ref().map(MetalBuffer::shared_handle),
            gather_dimensions: self.gather_dimensions,
        }
    }
}

// Prepared KV allocations share this lease, including their prefix handles.
pub(super) struct SpanScratchLease(Rc<RefCell<SpanScratch>>);

impl SpanScratchLease {
    pub(super) fn retain(self: &Rc<Self>, cache: KvReadView<'_, MetalBuffer>) {
        for span in cache.spans() {
            *span.key().span_scratch.borrow_mut() = Some(Rc::clone(self));
            *span.value().span_scratch.borrow_mut() = Some(Rc::clone(self));
        }
    }
}

impl Drop for SpanScratchLease {
    fn drop(&mut self) {
        *self.0.borrow_mut() = SpanScratch::default();
    }
}

impl MetalBackend {
    pub(super) fn check_span_cache(
        &self,
        cache: &KvReadView<'_, MetalBuffer>,
        shape: AttentionShape,
    ) -> Result<(), BackendError> {
        if cache.spans().is_empty() {
            return Err(BackendError::operation(
                "read Metal KV spans",
                "the view has no spans",
            ));
        }
        if cache.mapped_tokens() > shape.max_context() {
            return Err(BackendError::PositionOutOfBounds {
                position: cache.mapped_tokens() - 1,
                max_context: shape.max_context(),
            });
        }
        for span in cache.spans() {
            self.check_span_cache_buffer(span, shape)?;
        }
        Ok(())
    }

    fn check_span_cache_buffer(
        &self,
        span: &leone::KvReadSpan<'_, MetalBuffer>,
        shape: AttentionShape,
    ) -> Result<(), BackendError> {
        self.check_owner(span.key(), "read Metal KV spans")?;
        self.check_owner(span.value(), "read Metal KV spans")?;
        Self::check_storage(span.key(), BufferStorage::F16, "Metal KV key span")?;
        Self::check_storage(span.value(), BufferStorage::F16, "Metal KV value span")?;
        let elements = span
            .capacity_token_count()
            .checked_mul(shape.n_head_kv())
            .and_then(|value| value.checked_mul(shape.head_dim()))
            .ok_or(BackendError::SizeOverflow {
                field: "Metal KV span elements",
            })?;
        check_u32_index_range(elements, "Metal KV span scalar index")?;
        Self::check_elements(span.key(), elements, "Metal KV key span")?;
        Self::check_elements(span.value(), elements, "Metal KV value span")
    }

    pub(super) fn check_span_write_buffers(
        key: &MetalBuffer,
        value: &MetalBuffer,
        shape: AttentionShape,
        capacity: usize,
    ) -> Result<AttentionShape, BackendError> {
        let physical_shape = shape.with_max_context(capacity)?;
        Self::check_storage_pair(
            key,
            BufferStorage::F16,
            "Metal KV write key span",
            value,
            BufferStorage::F16,
            "Metal KV write value span",
        )?;
        let elements = physical_shape.cache_elements()?;
        check_u32_index_range(elements, "Metal KV write span scalar index")?;
        Self::check_cache_elements(
            key,
            value,
            elements,
            "Metal KV write key span",
            "Metal KV write value span",
        )?;
        Ok(physical_shape)
    }

    pub(super) fn check_span_attention_io(
        query: &MetalBuffer,
        output: &MetalBuffer,
        shape: AttentionShape,
        tokens: usize,
    ) -> Result<usize, BackendError> {
        Self::check_storage_pair(
            query,
            BufferStorage::F32,
            "Metal span attention query",
            output,
            BufferStorage::F32,
            "Metal span attention output",
        )?;
        let elements = batch_elements(
            tokens,
            shape.query_elements()?,
            "Metal span attention elements",
        )?;
        Self::check_attention_io(
            query,
            output,
            elements,
            "Metal span attention query",
            "Metal span attention output",
        )?;
        as_u32("Metal span attention elements", elements)?;
        Ok(elements)
    }

    fn check_direct_span_count(cache: &KvReadView<'_, MetalBuffer>) -> Result<usize, BackendError> {
        let count = cache.spans().len();
        if count > MAX_DIRECT_KV_SPANS {
            return Err(BackendError::operation(
                "dispatch Metal span attention",
                format!("{count} KV spans exceed the {MAX_DIRECT_KV_SPANS}-span limit"),
            ));
        }
        Ok(count)
    }

    fn kv_copy_span_args(
        shape: AttentionShape,
        logical_start: usize,
        tokens: usize,
        source_capacity: usize,
        destination_capacity: usize,
        elements: usize,
    ) -> Result<DispatchArgs, BackendError> {
        let mut args = Self::args(OP_KV_COPY_SPAN, elements)?;
        args.start_position = as_u32("Metal KV copy logical start", logical_start)?;
        args.tokens = as_u32("Metal KV copy tokens", tokens)?;
        args.max_context = as_u32("Metal KV copy destination capacity", destination_capacity)?;
        args.n_head_kv = as_u32("Metal KV copy KV heads", shape.n_head_kv())?;
        args.head_dim = as_u32("Metal KV copy head_dim", shape.head_dim())?;
        args.row = as_u32("Metal KV copy source capacity", source_capacity)?;
        Ok(args)
    }

    fn ensure_span_gather_capacity(
        &mut self,
        shape: AttentionShape,
        capacity: usize,
    ) -> Result<(), BackendError> {
        let elements = Self::packed_cache_elements(shape, capacity)?;
        let dimensions = (shape.n_head_kv(), shape.head_dim());
        let scratch = Rc::clone(&self.span_scratch);
        let mut scratch = scratch.borrow_mut();
        let needs_replace = scratch.gather_dimensions != Some(dimensions)
            || scratch
                .gather_key
                .as_ref()
                .is_none_or(|buffer| buffer.layout.elements() < elements)
            || scratch
                .gather_value
                .as_ref()
                .is_none_or(|buffer| buffer.layout.elements() < elements);
        if needs_replace {
            scratch.gather_key = None;
            scratch.gather_value = None;
            let (key, value) = self.allocate_packed_cache(shape, capacity)?;
            scratch.gather_key = Some(key);
            scratch.gather_value = Some(value);
            scratch.gather_dimensions = Some(dimensions);
        }
        Ok(())
    }

    fn dispatch_kv_copy_span(
        &self,
        source: &MetalBuffer,
        destination: &MetalBuffer,
        args: DispatchArgs,
    ) -> Result<(), BackendError> {
        self.dispatch(
            args,
            [
                None,
                None,
                None,
                None,
                None,
                Some(source),
                Some(destination),
                None,
                None,
                None,
                None,
                None,
            ],
        )
    }

    pub(super) fn check_gather_span_inputs(
        cache: &KvReadView<'_, MetalBuffer>,
        shape: AttentionShape,
        visible_end: usize,
    ) -> Result<(), BackendError> {
        let projected = shape.projected_kv_elements()?;
        for span in cache.spans() {
            Self::check_gather_span_input(span, projected, visible_end)?;
        }
        Ok(())
    }

    fn check_gather_span_input(
        span: &leone::KvReadSpan<'_, MetalBuffer>,
        projected: usize,
        visible_end: usize,
    ) -> Result<(), BackendError> {
        let copy_tokens = Self::gather_copy_tokens(span, visible_end)?;
        let elements = batch_elements(copy_tokens, projected, "Metal KV span copy elements")?;
        let source_elements = batch_elements(
            span.capacity_token_count(),
            projected,
            "Metal KV span source elements",
        )?;
        as_u32("Metal KV span copy scalar index", elements)?;
        check_u32_index_range(source_elements, "Metal KV span source scalar index")?;
        as_u32("Metal KV span copy logical end", span.mapped_end())?;
        as_u32("Metal KV span copy capacity", span.capacity_token_count())?;
        Ok(())
    }

    fn check_gather_visible_end(
        cache: &KvReadView<'_, MetalBuffer>,
        visible_end: usize,
    ) -> Result<(), BackendError> {
        if visible_end == 0 || visible_end > cache.mapped_tokens() {
            return Err(BackendError::PositionOutOfBounds {
                position: visible_end.saturating_sub(1),
                max_context: cache.mapped_tokens(),
            });
        }
        Ok(())
    }

    fn gather_copy_tokens(
        span: &leone::KvReadSpan<'_, MetalBuffer>,
        visible_end: usize,
    ) -> Result<usize, BackendError> {
        if span.logical_start() >= visible_end {
            return Ok(0);
        }
        span.mapped_end()
            .min(visible_end)
            .checked_sub(span.logical_start())
            .ok_or(BackendError::SizeOverflow {
                field: "Metal KV gather visible span end",
            })
    }

    fn copy_gather_span(
        &self,
        shape: AttentionShape,
        visible_end: usize,
        span: &leone::KvReadSpan<'_, MetalBuffer>,
        key_destination: &MetalBuffer,
        value_destination: &MetalBuffer,
    ) -> Result<(), BackendError> {
        let tokens = Self::gather_copy_tokens(span, visible_end)?;
        if tokens == 0 {
            return Ok(());
        }
        let elements = batch_elements(
            tokens,
            shape.projected_kv_elements()?,
            "Metal KV span copy elements",
        )?;
        let args = Self::kv_copy_span_args(
            shape,
            span.logical_start(),
            tokens,
            span.capacity_token_count(),
            shape.max_context(),
            elements,
        )?;
        self.dispatch_kv_copy_span(span.key(), key_destination, args)?;
        self.dispatch_kv_copy_span(span.value(), value_destination, args)
    }

    pub(super) fn prepare_span_gather(
        &mut self,
        cache: &KvReadView<'_, MetalBuffer>,
        shape: AttentionShape,
        visible_end: usize,
        capacity: usize,
    ) -> Result<AttentionShape, BackendError> {
        self.check_span_cache(cache, shape)?;
        Self::check_gather_visible_end(cache, visible_end)?;
        let gather_shape = shape.with_max_context(capacity)?;
        check_u32_index_range(
            gather_shape.cache_elements()?,
            "Metal gathered KV scalar index",
        )?;
        Self::check_gather_span_inputs(cache, shape, visible_end)?;
        self.ensure_span_gather_capacity(shape, capacity)?;
        self.span_gather_shape(shape)
    }

    fn span_gather_shape(&self, shape: AttentionShape) -> Result<AttentionShape, BackendError> {
        let capacity = self
            .span_scratch
            .borrow()
            .gather_key
            .as_ref()
            .ok_or_else(|| {
                BackendError::operation("prepare Metal KV gather", "key scratch missing")
            })?
            .layout
            .elements()
            / shape.projected_kv_elements()?;
        shape.with_max_context(capacity)
    }

    pub(super) fn copy_span_gather(
        &self,
        cache: &KvReadView<'_, MetalBuffer>,
        shape: AttentionShape,
        visible_end: usize,
    ) -> Result<(), BackendError> {
        let scratch = self.span_scratch.borrow();
        let key_destination = scratch.gather_key.as_ref().ok_or_else(|| {
            BackendError::operation("prepare Metal KV gather", "key scratch missing")
        })?;
        let value_destination = scratch.gather_value.as_ref().ok_or_else(|| {
            BackendError::operation("prepare Metal KV gather", "value scratch missing")
        })?;
        for span in cache.spans() {
            self.copy_gather_span(shape, visible_end, span, key_destination, value_destination)?;
        }
        Ok(())
    }

    pub(super) fn gather_span_cache(
        &mut self,
        cache: &KvReadView<'_, MetalBuffer>,
        shape: AttentionShape,
        visible_end: usize,
    ) -> Result<AttentionShape, BackendError> {
        let gather_shape = self.prepare_span_gather(cache, shape, visible_end, visible_end)?;
        self.copy_span_gather(cache, gather_shape, visible_end)?;
        Ok(gather_shape)
    }

    /// Keeps leased buffers usable if preparation or a direct dispatch fails.
    pub(super) fn with_span_scratch(
        &mut self,
        operation: impl FnOnce(&mut Self) -> Result<(), BackendError>,
    ) -> Result<(), BackendError> {
        // Unleased scratch can be freed before a replacement to fit a tight budget.
        let previous = if self.span_scratch_lease.strong_count() == 0 {
            SpanScratch::default()
        } else {
            self.span_scratch.borrow().shared_handles()
        };
        let result = operation(self);
        if result.is_err() {
            *self.span_scratch.borrow_mut() = previous;
        }
        result
    }

    pub(super) fn prepare_span_workspace(
        &mut self,
        shape: AttentionShape,
        spans: usize,
        mapped: usize,
    ) -> Result<Rc<SpanScratchLease>, BackendError> {
        self.with_span_scratch(|backend| {
            // A native view can gain spans and cross the direct limit after preparation.
            if rows::native_attention_shape(shape) {
                backend.ensure_span_gather_capacity(shape, shape.max_context())?;
            } else if spans > MAX_DIRECT_KV_SPANS {
                backend.ensure_span_gather_capacity(shape, mapped)?;
            }
            let count = spans.min(MAX_DIRECT_KV_SPANS);
            backend.ensure_span_descriptor_capacity(count * SPAN_DESCRIPTOR_WORDS)?;
            rows::prepare_span_attention(backend, shape)
        })?;
        Ok(self.span_scratch_lease())
    }

    pub(super) fn span_scratch_lease(&mut self) -> Rc<SpanScratchLease> {
        if let Some(lease) = self.span_scratch_lease.upgrade() {
            return lease;
        }
        let lease = Rc::new(SpanScratchLease(Rc::clone(&self.span_scratch)));
        self.span_scratch_lease = Rc::downgrade(&lease);
        lease
    }

    pub(super) fn prepare_span_descriptors(
        &mut self,
        cache: &KvReadView<'_, MetalBuffer>,
        shape: AttentionShape,
    ) -> Result<usize, BackendError> {
        self.check_span_cache(cache, shape)?;
        let count = Self::check_direct_span_count(cache)?;
        let words = count
            .checked_mul(SPAN_DESCRIPTOR_WORDS)
            .ok_or(BackendError::SizeOverflow {
                field: "Metal KV span descriptors",
            })?;
        let mut descriptors = [0_u32; MAX_DIRECT_KV_SPANS * SPAN_DESCRIPTOR_WORDS];
        Self::fill_span_descriptor_values(cache, &mut descriptors[..words])?;
        self.ensure_span_descriptor_capacity(words)?;
        self.write_span_descriptors(&descriptors[..words])?;
        Ok(count)
    }

    fn fill_span_descriptor_values(
        cache: &KvReadView<'_, MetalBuffer>,
        descriptors: &mut [u32],
    ) -> Result<(), BackendError> {
        for (index, span) in cache.spans().iter().enumerate() {
            let offset = index * SPAN_DESCRIPTOR_WORDS;
            descriptors[offset] = as_u32("Metal KV span logical start", span.logical_start())?;
            descriptors[offset + 1] = as_u32("Metal KV span tokens", span.token_count())?;
            descriptors[offset + 2] =
                as_u32("Metal KV span capacity", span.capacity_token_count())?;
        }
        Ok(())
    }

    pub(super) fn ensure_span_descriptor_capacity(
        &mut self,
        words: usize,
    ) -> Result<(), BackendError> {
        let desired_words = words.max(SPAN_DESCRIPTOR_WORDS);
        let scratch = Rc::clone(&self.span_scratch);
        let mut scratch = scratch.borrow_mut();
        let replace = scratch
            .descriptors
            .as_ref()
            .is_none_or(|buffer| buffer.layout.elements() < desired_words);
        if replace {
            scratch.descriptors = None;
            scratch.descriptors = Some(self.allocate_classified(
                BufferLayout::u32(desired_words)?,
                MemoryClass::BackendScratch,
            )?);
        }
        Ok(())
    }

    fn write_span_descriptors(&self, descriptors: &[u32]) -> Result<(), BackendError> {
        let scratch = self.span_scratch.borrow();
        let descriptor = scratch.descriptors.as_ref().ok_or_else(|| {
            BackendError::operation("prepare Metal KV spans", "descriptor missing")
        })?;
        descriptor
            .handle
            .write_tracked(&Self::as_u32_bytes(descriptors))
            .map_err(|error| BackendError::operation("write Metal KV spans", error))
    }

    pub(super) fn span_dispatch_buffers<'a>(
        cache: &'a KvReadView<'a, MetalBuffer>,
        descriptor: &'a MetalBuffer,
        query: &'a MetalBuffer,
        output: &'a MetalBuffer,
    ) -> Result<[Option<&'a MetalBuffer>; 13], BackendError> {
        let count = Self::check_direct_span_count(cache)?;
        let mut buffers = [None; 13];
        buffers[1] = Some(query);
        buffers[2] = Some(output);
        buffers[3] = Some(descriptor);
        for (index, span) in cache.spans().iter().enumerate() {
            buffers[5 + index * 2] = Some(span.key());
            buffers[6 + index * 2] = Some(span.value());
        }
        if count == 0 {
            return Err(BackendError::operation(
                "dispatch Metal span attention",
                "the view has no spans",
            ));
        }
        Ok(buffers)
    }

    pub(super) fn check_span_mapped_context(
        cache: &KvReadView<'_, MetalBuffer>,
        start_position: usize,
        tokens: usize,
        field: &'static str,
    ) -> Result<(), BackendError> {
        let context_end = start_position
            .checked_add(tokens)
            .ok_or(BackendError::SizeOverflow { field })?;
        if context_end > cache.mapped_tokens() {
            return Err(BackendError::PositionOutOfBounds {
                position: context_end - 1,
                max_context: cache.mapped_tokens(),
            });
        }
        Ok(())
    }

    pub(super) fn refresh_span_gather(
        context: &Context,
        cache: &KvReadView<'_, MetalBuffer>,
        gather: &mut RetainedKvGather,
        shape: AttentionShape,
        causal_end: usize,
    ) -> Result<(), BackendError> {
        let signature = Self::span_signatures(cache, shape)?;
        if !Self::same_span_storage(&gather.signature, &signature) {
            return Err(BackendError::operation(
                "refresh Metal KV spans",
                "the prepared KV source changed",
            ));
        }
        if causal_end == 0 || causal_end > cache.mapped_tokens() {
            return Err(BackendError::PositionOutOfBounds {
                position: causal_end.saturating_sub(1),
                max_context: cache.mapped_tokens(),
            });
        }
        gather.regions.clear();
        Self::append_cache_range_copy_regions(
            &mut gather.regions,
            cache,
            0,
            causal_end,
            0,
            shape.max_context(),
            shape,
            &gather.key,
            &gather.value,
        )?;
        context
            .copy_regions(&gather.regions)
            .map_err(|error| BackendError::operation("gather Metal KV spans", error))
    }
}
