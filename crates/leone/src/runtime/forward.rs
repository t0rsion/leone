use super::*;

impl<B: Backend> Runtime<B> {
    pub(super) fn capture_decode_graph(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
    ) -> Result<(), RuntimeError> {
        self.batch_graph_signature = None;
        if state.position >= state.shape.max_context() {
            return Ok(());
        }
        let replacement = self.backend.clone_buffer(&state.device_position)?;
        let mut capture_position = std::mem::replace(&mut state.device_position, replacement);
        let result = self.capture_decode_graph_body(
            state,
            activations,
            attention_shape,
            &mut capture_position,
        );
        state.device_position = capture_position;
        if result.is_err() {
            self.retire_decode_graph()?;
        }
        result?;
        state.graph_revision = Some(self.graph_revision_token(state));
        Ok(())
    }

    fn capture_decode_graph_body(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        capture_position: &mut B::Buffer,
    ) -> Result<(), RuntimeError> {
        let range = self.with_kv_graph_preflight(|runtime| {
            runtime.prepare_decode_capture(state, activations, capture_position, attention_shape)
        })?;
        activations.retain_decode_graph_buffers(&mut self.backend)?;
        let capture_buffers = [&*capture_position];
        self.backend.retain_decode_graph_buffers(&capture_buffers)?;
        self.reserve_decode_graph_generation()?;
        self.backend.begin_decode_graph()?;
        let body = self.capture_decode_graph_work(
            state,
            activations,
            attention_shape,
            capture_position,
            range,
        );
        let end = self.backend.end_decode_graph();
        body?;
        end?;
        Ok(())
    }

    fn prepare_decode_capture(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        capture_position: &mut B::Buffer,
        attention_shape: AttentionShape,
    ) -> Result<KvAppendRange, RuntimeError> {
        let device_position =
            u32::try_from(state.position).map_err(|_| RuntimeError::ContextCapacity {
                requested: state.position,
                capacity: u32::MAX as usize,
            })?;
        self.backend
            .write_u32(capture_position, &[device_position])?;
        let range = state.prepare_append(&mut self.backend, self.model.config.n_layer, 1, 32)?;
        self.prepare_kv_state_views(state, range, attention_shape)?;
        self.prepare_decode_attention_views(state, activations, attention_shape, capture_position)?;
        Ok(range)
    }

    pub(super) fn prepare_kv_state_reads(
        &mut self,
        state: &KvState<B>,
        attention_shape: AttentionShape,
    ) -> Result<(), RuntimeError> {
        let layers = self
            .model
            .weights
            .dense_layers()
            .ok_or(RuntimeError::DenseLayersUnavailable)?
            .len();
        for layer_index in 0..layers {
            let spans = state.read_spans(layer_index)?;
            let cache = KvReadView::new(&spans)?;
            self.backend.prepare_kv_read_view(cache, attention_shape)?;
        }
        Ok(())
    }

    pub(super) fn prepare_kv_state_views(
        &mut self,
        state: &mut KvState<B>,
        range: KvAppendRange,
        attention_shape: AttentionShape,
    ) -> Result<(), RuntimeError> {
        let layers = self
            .model
            .weights
            .dense_layers()
            .ok_or(RuntimeError::DenseLayersUnavailable)?
            .len();
        for layer_index in 0..layers {
            let target = state.write_span(layer_index, range)?;
            self.backend
                .prepare_kv_write_span(target, attention_shape)?;
            let spans = state.read_spans(layer_index)?;
            let cache = KvReadView::new(&spans)?;
            self.backend.prepare_kv_read_view(cache, attention_shape)?;
        }
        Ok(())
    }

    fn prepare_decode_attention_views(
        &mut self,
        state: &KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        capture_position: &B::Buffer,
    ) -> Result<(), RuntimeError> {
        for (layer_index, layer) in self
            .model
            .weights
            .dense_layers()
            .ok_or(RuntimeError::DenseLayersUnavailable)?
            .iter()
            .enumerate()
        {
            let spans = state.read_spans(layer_index)?;
            let cache = KvReadView::new(&spans)?;
            let query = if matches!(layer.qk_norm, QkNorm::Rms { .. }) {
                &activations.layer.query_norm
            } else {
                &activations.layer.query
            };
            let row = AttentionDecodeRow {
                query,
                cache,
                output: &mut activations.layer.attention,
                shape: attention_shape,
                position: Position::Device(capture_position),
            };
            self.backend
                .prepare_attention_decode_batch_spans(std::slice::from_ref(&row))?;
        }
        Ok(())
    }

    pub(super) fn prepare_batch_kv_views(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        ranges: &[KvAppendRange],
    ) -> Result<(), RuntimeError> {
        for (input, range) in inputs.iter_mut().zip(ranges) {
            let state = input
                .session
                .dense_state_mut()
                .ok_or(RuntimeError::BatchSessionMismatch)?;
            let shape = state.shape;
            self.prepare_kv_state_views(state, *range, shape)?;
        }
        Ok(())
    }

    fn with_kv_graph_preflight<T, F>(&mut self, work: F) -> Result<T, RuntimeError>
    where
        F: FnOnce(&mut Self) -> Result<T, RuntimeError>,
    {
        self.backend.begin_kv_graph_preflight()?;
        let result = work(self);
        let finish = self.backend.end_kv_graph_preflight(result.is_ok());
        match (result, finish) {
            (Err(error), _) => Err(error),
            (Ok(value), Ok(())) => Ok(value),
            (Ok(_), Err(error)) => Err(error.into()),
        }
    }

    fn capture_decode_graph_work(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        capture_position: &mut B::Buffer,
        range: KvAppendRange,
    ) -> Result<(), RuntimeError> {
        self.forward_at(
            state,
            activations,
            attention_shape,
            Position::Device(capture_position),
            range,
        )?;
        self.enqueue_sample(activations)?;
        self.backend.increment_u32(capture_position)?;
        Ok(())
    }

    pub(super) fn forward(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
    ) -> Result<(), RuntimeError> {
        let (range, hidden_shape) = self.prepare_forward(state, activations, attention_shape)?;
        self.forward_at_output(activations, hidden_shape)?;
        state.commit_append(range)?;
        Ok(())
    }

    pub(super) fn forward_hidden(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
    ) -> Result<(), RuntimeError> {
        let (range, _) = self.prepare_forward(state, activations, attention_shape)?;
        state.commit_append(range)?;
        Ok(())
    }

    fn prepare_forward(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
    ) -> Result<(KvAppendRange, VectorShape), RuntimeError> {
        let position = state.position;
        let range = state.prepare_append(&mut self.backend, self.model.config.n_layer, 1, 32)?;
        self.prepare_kv_state_views(state, range, attention_shape)?;
        let hidden_shape = self.forward_at_hidden(
            state,
            activations,
            attention_shape,
            Position::Host(position),
            range,
        )?;
        Ok((range, hidden_shape))
    }

    fn forward_at(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        position: Position<'_, B::Buffer>,
        range: KvAppendRange,
    ) -> Result<(), RuntimeError> {
        let hidden_shape =
            self.forward_at_hidden(state, activations, attention_shape, position, range)?;
        self.forward_at_output(activations, hidden_shape)
    }

    fn forward_at_hidden(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        position: Position<'_, B::Buffer>,
        range: KvAppendRange,
    ) -> Result<VectorShape, RuntimeError> {
        let epsilon = self.model.config.rms_epsilon;
        let theta = self.model.config.rope_theta;
        let (hidden_shape, query_shape, key_shape) =
            self.forward_at_input(activations, position)?;
        self.forward_at_layers(
            state,
            activations,
            attention_shape,
            hidden_shape,
            query_shape,
            key_shape,
            position,
            epsilon,
            theta,
            range,
        )?;
        Ok(hidden_shape)
    }

    fn forward_at_input(
        &mut self,
        activations: &mut Activations<B>,
        position: Position<'_, B::Buffer>,
    ) -> Result<(VectorShape, VectorShape, VectorShape), RuntimeError> {
        self.backend.profile_decode_op(DecodeOp::Embed)?;
        self.backend.embed_gather(
            &self.model.weights.token_embedding.buffer,
            &activations.sampled,
            &mut activations.layer.hidden,
            self.model.weights.token_embedding.shape,
        )?;
        let hidden_shape = VectorShape::new(1, self.model.config.n_embd)?;
        let query_shape = VectorShape::new(self.model.config.n_head, self.model.config.head_dim)?;
        let key_shape = VectorShape::new(self.model.config.n_head_kv, self.model.config.head_dim)?;
        self.backend.prepare_rope(position)?;
        Ok((hidden_shape, query_shape, key_shape))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_at_layers(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        position: Position<'_, B::Buffer>,
        epsilon: f32,
        theta: f32,
        range: KvAppendRange,
    ) -> Result<(), RuntimeError> {
        for (layer_index, layer) in self
            .model
            .weights
            .dense_layers()
            .ok_or(RuntimeError::DenseLayersUnavailable)?
            .iter()
            .enumerate()
        {
            Self::forward_layer(
                &mut self.backend,
                layer,
                state,
                activations,
                attention_shape,
                hidden_shape,
                query_shape,
                key_shape,
                position,
                epsilon,
                theta,
                range,
                layer_index,
            )?;
        }
        Ok(())
    }

    fn forward_at_output(
        &mut self,
        activations: &mut Activations<B>,
        hidden_shape: VectorShape,
    ) -> Result<(), RuntimeError> {
        let epsilon = self.model.config.rms_epsilon;
        self.backend.profile_decode_op(DecodeOp::Norm)?;
        self.backend.rms_norm(
            &activations.layer.hidden,
            &self.model.weights.output_norm,
            &mut activations.layer.norm,
            hidden_shape,
            epsilon,
        )?;
        let output = match &self.model.weights.output {
            OutputWeight::Separate(weight) => weight,
            OutputWeight::Tied => &self.model.weights.token_embedding,
        };
        self.backend.profile_decode_op(DecodeOp::LmHeadGemv)?;
        self.backend.gemv(
            &output.buffer,
            &activations.layer.norm,
            &mut activations.logits,
            output.shape,
        )?;
        Ok(())
    }

    pub(super) fn forward_verify(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut VerifyActivations<B>,
        attention_shape: AttentionShape,
        tokens: &[u32],
    ) -> Result<(), RuntimeError> {
        let positions = self.verify_position_count(activations, tokens)?;
        let start_position = state.position;
        let range = state.prepare_append(
            &mut self.backend,
            self.model.config.n_layer,
            positions,
            positions.max(MIN_DECODE_KV_GROWTH_TOKENS),
        )?;
        self.prepare_kv_state_views(state, range, attention_shape)?;
        let (hidden_shape, query_shape, key_shape) = self.verify_shapes(positions)?;
        self.prepare_verify_inputs(activations, tokens, positions)?;
        self.forward_verify_layers(
            state,
            activations,
            attention_shape,
            hidden_shape,
            query_shape,
            key_shape,
            start_position,
            positions,
            range,
        )?;
        self.finish_forward_verify(activations, hidden_shape, positions)?;
        state.commit_append(range)?;
        Ok(())
    }

    fn verify_position_count(
        &self,
        activations: &VerifyActivations<B>,
        tokens: &[u32],
    ) -> Result<usize, RuntimeError> {
        let positions = tokens.len();
        if positions != activations.positions {
            return Err(BackendError::SizeMismatch {
                name: "verifier positions",
                expected: activations.positions,
                actual: positions,
            }
            .into());
        }
        Ok(positions)
    }

    fn verify_shapes(
        &self,
        positions: usize,
    ) -> Result<(VectorShape, VectorShape, VectorShape), RuntimeError> {
        Ok((
            VectorShape::new(positions, self.model.config.n_embd)?,
            VectorShape::new(self.model.config.n_head, self.model.config.head_dim)?,
            VectorShape::new(self.model.config.n_head_kv, self.model.config.head_dim)?,
        ))
    }

    fn prepare_verify_inputs(
        &mut self,
        activations: &mut VerifyActivations<B>,
        tokens: &[u32],
        positions: usize,
    ) -> Result<(), RuntimeError> {
        self.backend.write_u32(&mut activations.tokens, tokens)?;
        self.backend.embed_gather_batch(
            &self.model.weights.token_embedding.buffer,
            &activations.tokens,
            &mut activations.layer.hidden,
            self.model.weights.token_embedding.shape,
            positions,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_verify_layers(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut VerifyActivations<B>,
        attention_shape: AttentionShape,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        start_position: usize,
        positions: usize,
        range: KvAppendRange,
    ) -> Result<(), RuntimeError> {
        let epsilon = self.model.config.rms_epsilon;
        let theta = self.model.config.rope_theta;
        let n_ff = self.model.config.n_ff;
        for (layer_index, layer) in self
            .model
            .weights
            .dense_layers()
            .ok_or(RuntimeError::DenseLayersUnavailable)?
            .iter()
            .enumerate()
        {
            Self::forward_verify_layer(
                &mut self.backend,
                layer,
                state,
                activations,
                attention_shape,
                hidden_shape,
                query_shape,
                key_shape,
                start_position,
                positions,
                n_ff,
                epsilon,
                theta,
                range,
                layer_index,
            )?;
        }
        Ok(())
    }

    fn finish_forward_verify(
        &mut self,
        activations: &mut VerifyActivations<B>,
        hidden_shape: VectorShape,
        positions: usize,
    ) -> Result<(), RuntimeError> {
        self.backend.prefill_rms_norm(
            &activations.layer.hidden,
            &self.model.weights.output_norm,
            &mut activations.layer.norm,
            hidden_shape,
            self.model.config.rms_epsilon,
        )?;
        let output = match &self.model.weights.output {
            OutputWeight::Separate(weight) => weight,
            OutputWeight::Tied => &self.model.weights.token_embedding,
        };
        self.backend.gemm_rows(
            &output.buffer,
            &activations.layer.norm,
            &mut activations.logits,
            output.shape,
            positions,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_verify_layer(
        backend: &mut B,
        layer: &DenseLayer<B>,
        state: &mut KvState<B>,
        activations: &mut VerifyActivations<B>,
        attention_shape: AttentionShape,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        start_position: usize,
        positions: usize,
        n_ff: usize,
        epsilon: f32,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<(), RuntimeError> {
        Self::forward_verify_attention(
            backend,
            layer,
            state,
            activations,
            attention_shape,
            hidden_shape,
            query_shape,
            key_shape,
            start_position,
            positions,
            epsilon,
            theta,
            range,
            layer_index,
        )?;
        Self::forward_rows_ffn(
            backend,
            layer,
            activations,
            hidden_shape,
            positions,
            n_ff,
            epsilon,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_verify_attention(
        backend: &mut B,
        layer: &DenseLayer<B>,
        state: &mut KvState<B>,
        activations: &mut VerifyActivations<B>,
        attention_shape: AttentionShape,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        start_position: usize,
        positions: usize,
        epsilon: f32,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<(), RuntimeError> {
        let normalized = Self::forward_verify_inputs(
            backend,
            layer,
            state,
            activations,
            attention_shape,
            hidden_shape,
            query_shape,
            key_shape,
            start_position,
            positions,
            epsilon,
            theta,
            range,
            layer_index,
        )?;
        Self::forward_verify_attention_apply(
            backend,
            layer,
            state,
            activations,
            attention_shape,
            start_position,
            positions,
            normalized,
            layer_index,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_verify_inputs(
        backend: &mut B,
        layer: &DenseLayer<B>,
        state: &mut KvState<B>,
        activations: &mut VerifyActivations<B>,
        attention_shape: AttentionShape,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        start_position: usize,
        positions: usize,
        epsilon: f32,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<bool, RuntimeError> {
        backend.prefill_rms_norm(
            &activations.layer.hidden,
            &layer.attention_norm,
            &mut activations.layer.norm,
            hidden_shape,
            epsilon,
        )?;
        backend.gemm_rows_triple(
            &layer.query.buffer,
            &layer.key.buffer,
            &layer.value.buffer,
            &activations.layer.norm,
            &mut activations.layer.query,
            &mut activations.layer.key,
            &mut activations.layer.value,
            layer.query.shape,
            layer.key.shape,
            layer.value.shape,
            positions,
        )?;
        Self::forward_verify_qk(
            backend,
            &layer.qk_norm,
            state,
            activations,
            attention_shape,
            query_shape,
            key_shape,
            start_position,
            positions,
            epsilon,
            theta,
            range,
            layer_index,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_verify_attention_apply(
        backend: &mut B,
        layer: &DenseLayer<B>,
        state: &mut KvState<B>,
        activations: &mut VerifyActivations<B>,
        attention_shape: AttentionShape,
        start_position: usize,
        positions: usize,
        normalized: bool,
        layer_index: usize,
    ) -> Result<(), RuntimeError> {
        let query = if normalized {
            &activations.layer.query_norm
        } else {
            &activations.layer.query
        };
        let attention_prepares_output = backend.verifier_attention_prepares_output(attention_shape);
        let spans = state.read_spans(layer_index)?;
        let cache = KvReadView::new(&spans)?;
        backend.verify_attention_spans(
            query,
            cache,
            &mut activations.layer.attention,
            attention_shape,
            start_position,
            positions,
        )?;
        if attention_prepares_output {
            backend.gemm_rows_residual_prepared(
                &layer.attention_output.buffer,
                &activations.layer.attention,
                &activations.layer.hidden,
                &mut activations.layer.residual,
                layer.attention_output.shape,
                positions,
            )?;
        } else {
            backend.gemm_rows_residual(
                &layer.attention_output.buffer,
                &activations.layer.attention,
                &activations.layer.hidden,
                &mut activations.layer.residual,
                layer.attention_output.shape,
                positions,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_verify_qk(
        backend: &mut B,
        qk_norm: &QkNorm<B>,
        state: &mut KvState<B>,
        activations: &mut VerifyActivations<B>,
        attention_shape: AttentionShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        start_position: usize,
        positions: usize,
        epsilon: f32,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<bool, RuntimeError> {
        match qk_norm {
            QkNorm::Rms { query, key } => Self::forward_verify_rms_qk(
                backend,
                query,
                key,
                state,
                activations,
                attention_shape,
                query_shape,
                key_shape,
                start_position,
                positions,
                epsilon,
                theta,
                range,
                layer_index,
            ),
            QkNorm::Identity => Self::forward_verify_identity_qk(
                backend,
                state,
                activations,
                attention_shape,
                query_shape,
                key_shape,
                start_position,
                positions,
                theta,
                range,
                layer_index,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_verify_rms_qk(
        backend: &mut B,
        query: &B::Buffer,
        key: &B::Buffer,
        state: &mut KvState<B>,
        activations: &mut VerifyActivations<B>,
        attention_shape: AttentionShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        start_position: usize,
        positions: usize,
        epsilon: f32,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<bool, RuntimeError> {
        let target = state.write_span(layer_index, range)?;
        backend.verify_qk_norm_rope_kv_append_span(
            &activations.layer.query,
            query,
            &mut activations.layer.query_norm,
            query_shape,
            &activations.layer.key,
            key,
            &mut activations.layer.key_norm,
            key_shape,
            &activations.layer.value,
            target,
            attention_shape,
            start_position,
            positions,
            epsilon,
            theta,
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_verify_identity_qk(
        backend: &mut B,
        state: &mut KvState<B>,
        activations: &mut VerifyActivations<B>,
        attention_shape: AttentionShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        start_position: usize,
        positions: usize,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<bool, RuntimeError> {
        backend.rope(
            &mut activations.layer.query,
            start_position,
            RopeShape::new(positions, query_shape.rows(), query_shape.columns())?,
            theta,
        )?;
        backend.rope(
            &mut activations.layer.key,
            start_position,
            RopeShape::new(positions, key_shape.rows(), key_shape.columns())?,
            theta,
        )?;
        let target = state.write_span(layer_index, range)?;
        backend.kv_append_chunk_span(
            &activations.layer.key,
            &activations.layer.value,
            target,
            attention_shape,
            start_position,
            positions,
        )?;
        Ok(false)
    }

    /// Runs the FFN block on `rows` rows of verify or batch activations.
    pub(super) fn forward_rows_ffn(
        backend: &mut B,
        layer: &DenseLayer<B>,
        activations: &mut VerifyActivations<B>,
        hidden_shape: VectorShape,
        rows: usize,
        n_ff: usize,
        epsilon: f32,
    ) -> Result<(), RuntimeError> {
        backend.prefill_rms_norm(
            &activations.layer.residual,
            &layer.ffn_norm,
            &mut activations.layer.norm,
            hidden_shape,
            epsilon,
        )?;
        backend.gemm_rows_pair(
            &layer.ffn_gate.buffer,
            &layer.ffn_up.buffer,
            &activations.layer.norm,
            &mut activations.layer.gate,
            &mut activations.layer.up,
            layer.ffn_gate.shape,
            layer.ffn_up.shape,
            rows,
        )?;
        backend.gemm_rows_swiglu(
            &activations.layer.gate,
            &activations.layer.up,
            &mut activations.layer.ffn,
            n_ff,
            rows,
        )?;
        backend.gemm_rows_residual_prepared(
            &layer.ffn_down.buffer,
            &activations.layer.ffn,
            &activations.layer.residual,
            &mut activations.layer.hidden,
            layer.ffn_down.shape,
            rows,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer(
        backend: &mut B,
        layer: &DenseLayer<B>,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        position: Position<'_, B::Buffer>,
        epsilon: f32,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<(), RuntimeError> {
        Self::forward_layer_attention(
            backend,
            layer,
            state,
            activations,
            attention_shape,
            hidden_shape,
            query_shape,
            key_shape,
            position,
            epsilon,
            theta,
            range,
            layer_index,
        )?;
        Self::forward_layer_ffn(backend, layer, activations, hidden_shape, epsilon)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_attention(
        backend: &mut B,
        layer: &DenseLayer<B>,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        position: Position<'_, B::Buffer>,
        epsilon: f32,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<(), RuntimeError> {
        Self::forward_layer_inputs(backend, layer, activations, hidden_shape, epsilon)?;
        let normalized = Self::forward_layer_qk(
            backend,
            &layer.qk_norm,
            state,
            activations,
            attention_shape,
            query_shape,
            key_shape,
            position,
            epsilon,
            theta,
            range,
            layer_index,
        )?;
        let spans = state.read_spans(layer_index)?;
        let cache = KvReadView::new(&spans)?;
        Self::forward_layer_attention_output(
            backend,
            layer,
            activations,
            attention_shape,
            position,
            normalized,
            cache,
        )
    }

    fn forward_layer_inputs(
        backend: &mut B,
        layer: &DenseLayer<B>,
        activations: &mut Activations<B>,
        hidden_shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), RuntimeError> {
        backend.profile_decode_op(DecodeOp::Norm)?;
        backend.rms_norm(
            &activations.layer.hidden,
            &layer.attention_norm,
            &mut activations.layer.norm,
            hidden_shape,
            epsilon,
        )?;
        backend.profile_decode_op(DecodeOp::QkvGemv)?;
        backend.qkv_gemv(
            &layer.query.buffer,
            layer.query.shape,
            &layer.key.buffer,
            layer.key.shape,
            &layer.value.buffer,
            layer.value.shape,
            &activations.layer.norm,
            &mut activations.layer.query,
            &mut activations.layer.key,
            &mut activations.layer.value,
        )?;
        Ok(())
    }

    fn forward_layer_attention_output(
        backend: &mut B,
        layer: &DenseLayer<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        position: Position<'_, B::Buffer>,
        normalized: bool,
        cache: KvReadView<'_, B::Buffer>,
    ) -> Result<(), RuntimeError> {
        let query = if normalized {
            &activations.layer.query_norm
        } else {
            &activations.layer.query
        };
        backend.profile_decode_op(DecodeOp::KvAppend)?;
        backend.profile_decode_op(DecodeOp::Attention)?;
        backend.attention_decode_spans(
            query,
            cache,
            &mut activations.layer.attention,
            attention_shape,
            position,
        )?;
        backend.profile_decode_op(DecodeOp::OutputGemv)?;
        backend.gemv_residual(
            &layer.attention_output.buffer,
            &activations.layer.attention,
            &activations.layer.hidden,
            &mut activations.layer.residual,
            layer.attention_output.shape,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_layer_qk(
        backend: &mut B,
        qk_norm: &QkNorm<B>,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        position: Position<'_, B::Buffer>,
        epsilon: f32,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<bool, RuntimeError> {
        match qk_norm {
            QkNorm::Rms { query, key } => Self::forward_layer_rms_qk(
                backend,
                query,
                key,
                state,
                activations,
                attention_shape,
                query_shape,
                key_shape,
                position,
                epsilon,
                theta,
                range,
                layer_index,
            )
            .map(|()| true),
            QkNorm::Identity => Self::forward_layer_identity_qk(
                backend,
                state,
                activations,
                attention_shape,
                query_shape,
                key_shape,
                position,
                theta,
                range,
                layer_index,
            )
            .map(|()| false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_rms_qk(
        backend: &mut B,
        query: &B::Buffer,
        key: &B::Buffer,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        position: Position<'_, B::Buffer>,
        epsilon: f32,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<(), RuntimeError> {
        backend.profile_decode_op(DecodeOp::QkNorm)?;
        let target = state.write_span(layer_index, range)?;
        backend.qk_norm_rope_kv_append_span(
            &activations.layer.query,
            query,
            &mut activations.layer.query_norm,
            query_shape,
            &activations.layer.key,
            key,
            &mut activations.layer.key_norm,
            key_shape,
            &activations.layer.value,
            target,
            attention_shape,
            position,
            epsilon,
            theta,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_identity_qk(
        backend: &mut B,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        position: Position<'_, B::Buffer>,
        theta: f32,
        range: KvAppendRange,
        layer_index: usize,
    ) -> Result<(), RuntimeError> {
        backend.profile_decode_op(DecodeOp::Rope)?;
        backend.rope_position(
            &mut activations.layer.query,
            position,
            RopeShape::new(1, query_shape.rows(), query_shape.columns())?,
            theta,
        )?;
        backend.rope_position(
            &mut activations.layer.key,
            position,
            RopeShape::new(1, key_shape.rows(), key_shape.columns())?,
            theta,
        )?;
        let target = state.write_span(layer_index, range)?;
        backend.kv_append_span(
            &activations.layer.key,
            &activations.layer.value,
            target,
            attention_shape,
            position,
        )?;
        Ok(())
    }

    fn forward_layer_ffn(
        backend: &mut B,
        layer: &DenseLayer<B>,
        activations: &mut Activations<B>,
        hidden_shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), RuntimeError> {
        backend.profile_decode_op(DecodeOp::Norm)?;
        backend.rms_norm(
            &activations.layer.residual,
            &layer.ffn_norm,
            &mut activations.layer.norm,
            hidden_shape,
            epsilon,
        )?;
        backend.profile_decode_op(DecodeOp::FfnGemv)?;
        backend.gemv_pair_swiglu(
            &layer.ffn_gate.buffer,
            layer.ffn_gate.shape,
            &layer.ffn_up.buffer,
            layer.ffn_up.shape,
            &activations.layer.norm,
            &mut activations.layer.gate,
            &mut activations.layer.up,
            &mut activations.layer.ffn,
        )?;
        backend.profile_decode_op(DecodeOp::SwiGlu)?;
        backend.profile_decode_op(DecodeOp::FfnGemv)?;
        backend.gemv_residual(
            &layer.ffn_down.buffer,
            &activations.layer.ffn,
            &activations.layer.residual,
            &mut activations.layer.hidden,
            layer.ffn_down.shape,
        )?;
        Ok(())
    }
}
