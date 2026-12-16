use super::*;

struct ChunkedEvalWindow<B: Backend> {
    state: KvState<B>,
    full: PrefillEvalActivations<B>,
    tail: Option<PrefillEvalActivations<B>>,
}

struct ChunkedEvalRows<'a, B: Backend> {
    window: &'a [u32],
    start: usize,
    offset: usize,
    block: &'a [u32],
    activations: &'a PrefillEvalActivations<B>,
    scored: &'a mut usize,
}

impl<B: Backend> Runtime<B> {
    /// Evaluates one exact token stream and emits full-vocabulary logits.
    ///
    /// Windows overlap by one token. A window of 512 tokens scores 511
    /// next-token positions.
    pub fn evaluate_logits<F>(
        &mut self,
        tokens: &[u32],
        window_tokens: usize,
        kv_cache_dtype: KvCacheDtype,
        mut on_logits: F,
    ) -> Result<usize, RuntimeError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), RuntimeError>,
    {
        self.validate_eval_tokens(tokens, window_tokens)?;
        let attention_shape = self.eval_attention_shape(window_tokens)?;
        let stride = window_tokens - 1;
        let (mut logits, _host_logits) = staged_logit_rows(&self.staging, 1, self.vocab_size())?;
        let mut scored = 0_usize;
        for start in (0..tokens.len() - 1).step_by(stride) {
            let end = start
                .checked_add(window_tokens)
                .map(|end| end.min(tokens.len()))
                .ok_or(RuntimeError::SizeOverflow)?;
            let window = &tokens[start..end];
            scored = scored
                .checked_add(self.evaluate_logits_window(
                    window,
                    start,
                    attention_shape,
                    kv_cache_dtype,
                    &mut logits,
                    &mut on_logits,
                )?)
                .ok_or(RuntimeError::SizeOverflow)?;
        }
        self.backend.synchronize()?;
        Ok(scored)
    }

    /// Evaluates fixed tokens through the chunked prefill path and emits logits.
    ///
    /// Windows overlap by one token, as in [`Self::evaluate_logits`]. Every
    /// emitted row uses the same prefill path as generation.
    pub fn evaluate_logits_chunked<F>(
        &mut self,
        tokens: &[u32],
        window_tokens: usize,
        chunk_tokens: usize,
        kv_cache_dtype: KvCacheDtype,
        mut on_logits: F,
    ) -> Result<usize, RuntimeError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), RuntimeError>,
    {
        if self.model.weights.hybrid_layers().is_some() {
            return Err(RuntimeError::HybridExecutionUnsupported(
                "chunked logit evaluation",
            ));
        }
        self.evaluate_dense_logits_chunked(
            tokens,
            window_tokens,
            chunk_tokens,
            kv_cache_dtype,
            &mut on_logits,
        )
    }

    /// Evaluates one hybrid token stream and returns only its final scored rows.
    pub fn evaluate_hybrid_tail_logits(
        &mut self,
        tokens: &[u32],
        tail_rows: usize,
        kv_cache_dtype: KvCacheDtype,
        arm: HybridTailLogitArm,
    ) -> Result<HybridTailLogitReport, RuntimeError> {
        if self.model.weights.hybrid_layers().is_none() {
            return Err(RuntimeError::HybridExecutionUnsupported(
                "tail logit evaluation",
            ));
        }
        self.evaluate_hybrid_tail_logits_arm(tokens, tail_rows, kv_cache_dtype, arm)
    }

    fn evaluate_dense_logits_chunked<F>(
        &mut self,
        tokens: &[u32],
        window_tokens: usize,
        chunk_tokens: usize,
        kv_cache_dtype: KvCacheDtype,
        on_logits: &mut F,
    ) -> Result<usize, RuntimeError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), RuntimeError>,
    {
        self.validate_chunked_eval_tokens(tokens, window_tokens, chunk_tokens)?;
        let attention_context = decode_graph_bucket(window_tokens)?;
        let attention_shape = AttentionShape::new(
            self.model.config.n_head,
            self.model.config.n_head_kv,
            self.model.config.head_dim,
            attention_context,
        )?;
        let stride = window_tokens - 1;
        let mut scored = 0_usize;
        for start in (0..tokens.len() - 1).step_by(stride) {
            let end = start
                .checked_add(window_tokens)
                .map(|end| end.min(tokens.len()))
                .ok_or(RuntimeError::SizeOverflow)?;
            let window = &tokens[start..end];
            let block_tokens = chunk_tokens.min(window.len());
            let ChunkedEvalWindow {
                mut state,
                mut full,
                mut tail,
            } = self.prepare_chunked_eval_window(
                window.len(),
                block_tokens,
                attention_shape,
                kv_cache_dtype,
            )?;
            self.process_chunked_eval_window(
                window,
                start,
                block_tokens,
                &mut state,
                &mut full,
                &mut tail,
                attention_shape,
                &mut scored,
                on_logits,
            )?;
        }
        self.backend.synchronize()?;
        Ok(scored)
    }

    fn validate_eval_tokens(
        &self,
        tokens: &[u32],
        window_tokens: usize,
    ) -> Result<(), RuntimeError> {
        if tokens.len() < 2 {
            return Err(RuntimeError::TooFewEvalTokens);
        }
        if window_tokens < 2 {
            return Err(RuntimeError::EvalWindowTooSmall);
        }
        if window_tokens > self.model.config.context_length {
            return Err(RuntimeError::ContextCapacity {
                requested: window_tokens,
                capacity: self.model.config.context_length,
            });
        }
        self.validate_eval_vocab(tokens)
    }

    fn validate_chunked_eval_tokens(
        &self,
        tokens: &[u32],
        window_tokens: usize,
        chunk_tokens: usize,
    ) -> Result<(), RuntimeError> {
        if tokens.len() < 2 {
            return Err(RuntimeError::TooFewEvalTokens);
        }
        if window_tokens < 2 {
            return Err(RuntimeError::EvalWindowTooSmall);
        }
        if chunk_tokens == 0 {
            return Err(BackendError::Zero {
                field: "evaluation prefill chunk tokens",
            }
            .into());
        }
        if self.backend.prefill_method() == PrefillMethod::SequentialDecode {
            return Err(BackendError::operation(
                "evaluate chunked prefill logits",
                "the backend selects sequential decode prefill",
            )
            .into());
        }
        if window_tokens > self.model.config.context_length {
            return Err(RuntimeError::ContextCapacity {
                requested: window_tokens,
                capacity: self.model.config.context_length,
            });
        }
        self.validate_eval_vocab(tokens)
    }

    pub(super) fn validate_eval_vocab(&self, tokens: &[u32]) -> Result<(), RuntimeError> {
        for (index, token) in tokens.iter().copied().enumerate() {
            if usize::try_from(token)
                .map(|token| token >= self.model.config.vocab_size)
                .unwrap_or(true)
            {
                return Err(RuntimeError::EvalTokenOutOfRange {
                    index,
                    token,
                    vocab_size: self.model.config.vocab_size,
                });
            }
        }
        Ok(())
    }

    fn eval_attention_shape(&self, window_tokens: usize) -> Result<AttentionShape, RuntimeError> {
        let context = decode_graph_bucket(window_tokens)?;
        AttentionShape::new(
            self.model.config.n_head,
            self.model.config.n_head_kv,
            self.model.config.head_dim,
            context,
        )
        .map_err(Into::into)
    }

    fn evaluate_logits_window<F>(
        &mut self,
        window: &[u32],
        start: usize,
        attention_shape: AttentionShape,
        kv_cache_dtype: KvCacheDtype,
        logits: &mut [f32],
        on_logits: &mut F,
    ) -> Result<usize, RuntimeError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), RuntimeError>,
    {
        if self.model.weights.hybrid_layers().is_some() {
            return self.evaluate_hybrid_logits_window(
                window,
                start,
                kv_cache_dtype,
                logits,
                on_logits,
            );
        }
        self.evaluate_dense_logits_window(
            window,
            start,
            attention_shape,
            kv_cache_dtype,
            logits,
            on_logits,
        )
    }

    fn evaluate_dense_logits_window<F>(
        &mut self,
        window: &[u32],
        start: usize,
        attention_shape: AttentionShape,
        kv_cache_dtype: KvCacheDtype,
        logits: &mut [f32],
        on_logits: &mut F,
    ) -> Result<usize, RuntimeError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), RuntimeError>,
    {
        let mut state = KvState::new(
            &mut self.backend,
            self.model.config.n_layer,
            attention_shape,
            kv_cache_dtype,
        )?;
        let mut activations = Activations::new(&mut self.backend, &self.model.config)?;
        let mut scored = 0_usize;
        for (offset, token) in window.iter().copied().enumerate() {
            self.backend.write_u32(&mut activations.sampled, &[token])?;
            self.forward(&mut state, &mut activations, attention_shape)?;
            if offset + 1 < window.len() {
                self.backend.read_f32(&activations.logits, logits)?;
                on_logits(start + offset + 1, logits)?;
                scored = scored.checked_add(1).ok_or(RuntimeError::SizeOverflow)?;
            }
        }
        Ok(scored)
    }

    fn prepare_chunked_eval_window(
        &mut self,
        window_tokens: usize,
        block_tokens: usize,
        attention_shape: AttentionShape,
        kv_cache_dtype: KvCacheDtype,
    ) -> Result<ChunkedEvalWindow<B>, RuntimeError> {
        let plan = PrefillPlan::new(
            block_tokens,
            window_tokens,
            self.model.config.n_head,
            self.model.config.n_head_kv,
            self.model.config.head_dim,
            self.model.config.n_embd,
            self.model.config.n_ff,
            self.model.config.n_ff.max(self.model.config.vocab_size),
        )?;
        self.backend.prepare_prefill(plan)?;
        let state = KvState::new(
            &mut self.backend,
            self.model.config.n_layer,
            attention_shape,
            kv_cache_dtype,
        )?;
        let full =
            PrefillEvalActivations::new(&mut self.backend, &self.model.config, block_tokens)?;
        let remainder = window_tokens % block_tokens;
        let tail = if remainder == 0 {
            None
        } else {
            Some(PrefillEvalActivations::new(
                &mut self.backend,
                &self.model.config,
                remainder,
            )?)
        };
        Ok(ChunkedEvalWindow { state, full, tail })
    }

    #[allow(clippy::too_many_arguments)]
    fn process_chunked_eval_window<F>(
        &mut self,
        window: &[u32],
        start: usize,
        block_tokens: usize,
        state: &mut KvState<B>,
        full: &mut PrefillEvalActivations<B>,
        tail: &mut Option<PrefillEvalActivations<B>>,
        attention_shape: AttentionShape,
        scored: &mut usize,
        on_logits: &mut F,
    ) -> Result<(), RuntimeError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), RuntimeError>,
    {
        for offset in (0..window.len()).step_by(block_tokens) {
            let block_end = (offset + block_tokens).min(window.len());
            let block = &window[offset..block_end];
            let activations = if block.len() == block_tokens {
                &mut *full
            } else {
                tail.as_mut().ok_or(RuntimeError::SizeOverflow)?
            };
            self.forward_prefill_chunk(
                block,
                offset,
                state,
                &mut activations.forward,
                attention_shape,
            )?;
            self.finish_prefill_logits_batch(activations, block.len())?;
            self.backend
                .read_f32(&activations.logits, &mut activations.host_logits)?;
            self.emit_chunked_eval_rows(
                ChunkedEvalRows {
                    window,
                    start,
                    offset,
                    block,
                    activations,
                    scored,
                },
                on_logits,
            )?;
            debug_assert_eq!(state.position, block_end);
        }
        Ok(())
    }

    fn emit_chunked_eval_rows<F>(
        &self,
        rows: ChunkedEvalRows<'_, B>,
        on_logits: &mut F,
    ) -> Result<(), RuntimeError>
    where
        F: FnMut(usize, &[f32]) -> Result<(), RuntimeError>,
    {
        for row_index in 0..rows.block.len() {
            let window_position = rows.offset + row_index;
            if window_position + 1 >= rows.window.len() {
                break;
            }
            let row_start = row_index
                .checked_mul(self.model.config.vocab_size)
                .ok_or(RuntimeError::SizeOverflow)?;
            let row_end = row_start
                .checked_add(self.model.config.vocab_size)
                .ok_or(RuntimeError::SizeOverflow)?;
            on_logits(
                rows.start + window_position + 1,
                rows.activations
                    .host_logits
                    .get(row_start..row_end)
                    .ok_or(RuntimeError::SizeOverflow)?,
            )?;
            let next = (*rows.scored)
                .checked_add(1)
                .ok_or(RuntimeError::SizeOverflow)?;
            *rows.scored = next;
        }
        Ok(())
    }
}

pub(super) fn staged_logit_rows(
    staging: &HostStaging,
    rows: usize,
    vocabulary: usize,
) -> Result<(Vec<f32>, crate::MemoryReservation), RuntimeError> {
    let elements = rows
        .checked_mul(vocabulary)
        .ok_or(RuntimeError::SizeOverflow)?;
    let metadata = staging
        .reserve(checked_capacity_bytes::<f32>(elements)?)
        .map_err(BackendError::from)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|error| BackendError::operation("reserve logit rows", error))?;
    values.resize(elements, 0.0);
    Ok((values, metadata))
}
