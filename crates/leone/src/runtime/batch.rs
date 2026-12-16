//! Runs batched decode steps for sessions that share one model.

use super::*;
use crate::backend::{fallback::logit_digest, LogitRows, Rows, SampleRow, SampleStatus};
use crate::digest::logit_digest_from_words;
use crate::model::hybrid_forward::rows::{forward_rows, RowPlan, RowSelection, RowWorkspace};
use crate::{SamplerRow, SamplerWorkers};

struct BatchAttentionRow<'a, T> {
    query: &'a T,
    spans: Vec<KvReadSpan<'a, T>>,
    output: &'a mut T,
    shape: AttentionShape,
    position: Position<'a, T>,
}

impl<T> BatchAttentionRow<'_, T> {
    fn descriptor(&mut self) -> Result<AttentionDecodeRow<'_, T>, BackendError> {
        Ok(AttentionDecodeRow {
            query: self.query,
            cache: KvReadView::new(&self.spans)?,
            output: self.output,
            shape: self.shape,
            position: self.position,
        })
    }
}

type BatchGraphPreparation<B> = (
    Vec<KvAppendRange>,
    (VectorShape, VectorShape, VectorShape),
    Vec<<B as Backend>::Buffer>,
);

enum BatchSamples {
    Host,
    Device(Vec<u32>),
}

static EMPTY_SAMPLER: Sampler = Sampler::greedy();

fn empty_sample_row() -> SampleRow<'static> {
    SampleRow {
        sampler: &EMPTY_SAMPLER,
        uniform: 0.0,
    }
}

fn recycle_sample_rows(rows: Vec<SampleRow<'_>>) -> Vec<SampleRow<'static>> {
    rows.into_iter().map(|_| empty_sample_row()).collect()
}

#[derive(Debug)]
pub(super) struct HybridBatchWorkspace<B: Backend> {
    rows: RowWorkspace<B>,
    host_logits: Vec<f32>,
    host_tokens: Vec<u32>,
    sample_rows: Vec<SampleRow<'static>>,
}

impl<B: Backend> HybridBatchWorkspace<B> {
    fn new(runtime: &mut Runtime<B>, width: NonZeroUsize) -> Result<Self, RuntimeError> {
        let rows = RowWorkspace::new(
            &mut runtime.backend,
            &runtime.model.weights,
            &runtime.staging,
            width,
            LogitRows::All,
        )?;
        let elements = rows.logits(width.get())?.elements();
        Ok(Self {
            rows,
            host_logits: vec![0.0; elements],
            host_tokens: vec![u32::MAX; width.get()],
            sample_rows: vec![empty_sample_row(); width.get()],
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HybridBatchStep {
    Decode,
    Retained,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HybridSelection {
    Host,
    Argmax,
    Sample,
}

impl<B: Backend> Runtime<B> {
    /// Advances each retained session by one shared decode pass.
    ///
    /// Weight matrices execute over position-major request rows. Attention and
    /// sampling remain isolated per request. The method rejects features whose
    /// state is not represented by [`GenerationSession`].
    ///
    /// Unsupported or mixed sampling uses one `read_f32` for all logit rows.
    /// All-greedy rows use `argmax_rows`; all eligible sampled rows use `sample_rows`.
    /// Both device arms use one `read_u32_at` for tokens or token/status pairs
    /// and any enabled raw logit digests from the same step.
    /// A `Host` sampling status adds one logit-row read. Backend fallbacks may read too.
    /// Retained logits use one device-to-device copy per row. Hybrid decode
    /// does not capture graphs.
    ///
    /// Hybrid rows first prepare one KV append each through
    /// [`Self::prepare_hybrid_batch_kv`]. A rejected row returns
    /// [`RuntimeError::BatchKvAdmission`] with its index. Every session then stays
    /// unchanged and none is quarantined; the caller removes the row and retries.
    pub fn generate_session_batch_token(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        if let Err(error) = self.validate_batch_sessions(inputs) {
            return Err(error.with_session_failure_effect(SessionFailureEffect::Unchanged));
        }
        if Self::batch_is_hybrid(inputs) {
            self.prepare_batch_kv(inputs)?;
        }
        for input in inputs.iter_mut() {
            input.session.retained_logits_position = None;
        }
        let tokens = match self.generate_session_batch_token_inner(inputs) {
            Ok(tokens) => tokens,
            Err(error) => return Err(self.quarantine_batch_failure(inputs, error)),
        };
        for input in inputs {
            input.session.retained_logits_position = Some(input.session.evaluated_tokens.len());
        }
        Ok(tokens)
    }

    /// Samples one token per session from its retained logits without a forward pass.
    ///
    /// Sessions must satisfy [`Self::retained_session_ready`] and share one KV dtype.
    /// Each retained row uses one device-to-device copy into the width's runtime workspace.
    /// The host, greedy, and sampled arms use the transfer contract of
    /// [`Self::generate_session_batch_token`].
    ///
    /// Success advances sampler feedback and records enabled digests. Sequence state,
    /// evaluated tokens, and retained logits stay unchanged. The caller appends each
    /// emitted token to its transcript before [`Self::generate_session_batch_token`].
    /// Errors restore sampler feedback and do not commit the current token's digest.
    pub fn sample_session_batch_retained(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        self.validate_retained_batch(inputs)
            .map_err(|error| error.with_session_failure_effect(SessionFailureEffect::Unchanged))?;
        let feedback = inputs
            .iter()
            .map(|input| input.session.mirostat)
            .collect::<Vec<_>>();
        let context = self.batch_allocation_context(inputs)?;
        let mut scope = self.allocation_scope(&context)?;
        let runtime = &mut *scope;
        match runtime.run_hybrid_batch(inputs, HybridBatchStep::Retained) {
            Ok(tokens) => Ok(tokens),
            Err(error) => {
                for (input, mirostat) in inputs.iter_mut().zip(feedback) {
                    input.session.mirostat = mirostat;
                }
                Err(error.with_forced_session_failure_effect(SessionFailureEffect::Unchanged))
            }
        }
    }

    /// Returns true when a hybrid session can sample its retained logit row.
    ///
    /// The transcript must be nonempty and equal the evaluated tokens. Its length
    /// must match the retained-logit position. The sequence must have context
    /// capacity and batch-supported options.
    pub fn retained_session_ready(
        &self,
        session: &GenerationSession<B>,
        transcript: &[u32],
        options: &GenerateOptions,
    ) -> bool {
        session.check_model(&self.model_identity).is_ok()
            && self.batch_options_supported(options)
            && Self::retained_batch_state_matches(session, transcript)
    }

    fn retained_batch_state_matches(session: &GenerationSession<B>, transcript: &[u32]) -> bool {
        let (Some(SequenceState::Hybrid(state)), Some(SessionBuffers::Hybrid(_))) =
            (session.state.as_ref(), session.activations.as_ref())
        else {
            return false;
        };
        !transcript.is_empty()
            && session.evaluated_tokens == transcript
            && state.position() == transcript.len()
            && session.retained_logits_position == Some(transcript.len())
            && state.position() < state.attention().shape.max_context()
    }

    fn validate_retained_batch(&self, inputs: &[BatchSession<'_, B>]) -> Result<(), RuntimeError> {
        if inputs.is_empty() {
            return Err(RuntimeError::BatchUnavailable("the batch is empty"));
        }
        if inputs.len() > self.backend.max_batch_size().get() {
            return Err(RuntimeError::BatchUnavailable(
                "the batch exceeds the backend width limit",
            ));
        }
        Self::validate_batch_cohort(inputs)?;
        if inputs.iter().any(|input| {
            !self.retained_session_ready(input.session, input.transcript, input.options)
        }) {
            return Err(RuntimeError::BatchUnavailable(
                "the hybrid session has no matching retained logit row or uses unsupported options",
            ));
        }
        Ok(())
    }

    fn quarantine_batch_failure(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        error: RuntimeError,
    ) -> RuntimeError {
        for input in inputs.iter_mut() {
            if matches!(input.session.state, Some(SequenceState::Hybrid(_))) {
                input.session.invalidate();
            }
        }
        self.batch_graph_signature = None;
        let retirement = self.retire_decode_graph();
        if let Err(retirement) = retirement {
            return retirement.with_forced_session_failure_effect(SessionFailureEffect::Quarantine);
        }
        let cleanup = Self::discard_batch_pending(inputs);
        let error = match cleanup {
            Ok(()) => error,
            Err(cleanup) => cleanup.into(),
        };
        error.with_forced_session_failure_effect(SessionFailureEffect::Quarantine)
    }

    fn generate_session_batch_token_inner(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        let context = self.batch_allocation_context(inputs)?;
        let mut scope = self.allocation_scope(&context)?;
        let runtime = &mut *scope;
        if Self::batch_is_hybrid(inputs) {
            return runtime.run_hybrid_batch(inputs, HybridBatchStep::Decode);
        }
        runtime.prepare_batch_appends(inputs, 1)?;
        let signature = runtime.assign_batch_signature(inputs)?;
        let width = inputs.len();
        let mut activations = match runtime.batch_activations.remove(&width) {
            Some(activations) => activations,
            None => VerifyActivations::new(&mut runtime.backend, &runtime.model.config, width)?,
        };
        let result = runtime.run_dense_batch_token(inputs, &mut activations, &signature);
        runtime.batch_activations.insert(width, activations);
        result
    }

    fn batch_allocation_context(
        &mut self,
        inputs: &[BatchSession<'_, B>],
    ) -> Result<crate::AllocationContext, BackendError> {
        let active = self.backend.allocation_context()?.clone();
        let contexts = inputs
            .iter()
            .map(|input| {
                if input.session.allocation_context.is_empty() {
                    active.clone()
                } else {
                    input.session.allocation_context.clone()
                }
            })
            .collect();
        Ok(crate::AllocationContext::shared(contexts))
    }

    fn run_dense_batch_token(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
        signature: &[u64],
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        if !self.backend.decode_graph_supported()
            || inputs
                .iter()
                .any(|input| input.options.decode_execution == DecodeExecution::Eager)
        {
            return self.run_batch_token(inputs, activations);
        }
        if self.batch_graph_signature.as_deref() == Some(signature) {
            return self.replay_batch_token(inputs, activations);
        }
        let tokens = self.run_batch_token(inputs, activations)?;
        self.capture_batch_graph(inputs, activations, &tokens)?;
        Ok(tokens)
    }

    fn assign_batch_signature(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
    ) -> Result<Vec<u64>, RuntimeError> {
        let mut signature = Vec::with_capacity(inputs.len());
        for input in inputs {
            let identity = match input.session.batch_identity {
                Some(identity) => identity,
                None => {
                    let identity = self.next_batch_identity;
                    self.next_batch_identity = self
                        .next_batch_identity
                        .checked_add(1)
                        .ok_or(RuntimeError::SizeOverflow)?;
                    input.session.batch_identity = Some(identity);
                    identity
                }
            };
            signature.push(identity);
            let state = input
                .session
                .dense_state()
                .ok_or(RuntimeError::BatchSessionMismatch)?;
            signature.push(state.revision());
            signature.push(
                u64::try_from(state.shape.max_context()).map_err(|_| RuntimeError::SizeOverflow)?,
            );
        }
        Ok(signature)
    }

    /// Returns true when a session can enter the shared decode path.
    pub fn batch_session_ready(
        &self,
        session: &GenerationSession<B>,
        transcript: &[u32],
        options: &GenerateOptions,
    ) -> bool {
        session.check_model(&self.model_identity).is_ok()
            && self.batch_options_supported(options)
            && Self::batch_state_matches(session, transcript)
            && (matches!(session.state, Some(SequenceState::Hybrid(_)))
                || self.backend.verify_supported())
    }

    fn batch_options_supported(&self, options: &GenerateOptions) -> bool {
        matches!(options.speculation, Speculation::Disabled)
            && options.output_constraint.is_none()
            && options.logit_capture == LogitCapture::Disabled
            && options.decode_profile == DecodeProfileMode::Disabled
    }

    fn batch_state_matches(session: &GenerationSession<B>, transcript: &[u32]) -> bool {
        let Some(state) = session.state.as_ref() else {
            return false;
        };
        let buffers_match = matches!(
            (state, session.activations.as_ref()),
            (SequenceState::Dense(_), Some(SessionBuffers::Dense(_)))
                | (SequenceState::Hybrid(_), Some(SessionBuffers::Hybrid(_)))
        );
        buffers_match
            && state.position().checked_add(1) == Some(transcript.len())
            && session.evaluated_tokens == transcript[..state.position()]
            && state.position() < state.attention().shape.max_context()
    }

    fn prepare_batch_kv(&mut self, inputs: &mut [BatchSession<'_, B>]) -> Result<(), RuntimeError> {
        let mut rows = Vec::new();
        if let Err(error) = rows.try_reserve_exact(inputs.len()) {
            let error = BackendError::operation("allocate hybrid KV admission rows", error);
            return Err(RuntimeError::from(error)
                .with_session_failure_effect(SessionFailureEffect::Unchanged));
        }
        rows.extend(
            inputs
                .iter_mut()
                .map(|input| (&mut *input.session, NonZeroUsize::MIN)),
        );
        Ok(self.prepare_hybrid_batch_kv(&mut rows)?)
    }

    fn batch_is_hybrid(inputs: &[BatchSession<'_, B>]) -> bool {
        matches!(inputs[0].session.state, Some(SequenceState::Hybrid(_)))
    }

    fn validate_batch_cohort(inputs: &[BatchSession<'_, B>]) -> Result<(), RuntimeError> {
        let hybrid = Self::batch_is_hybrid(inputs);
        let dtype = inputs[0]
            .session
            .state
            .as_ref()
            .map(|state| state.attention().dtype);
        for input in inputs {
            input.options.sampler.validate()?;
            let is_hybrid = matches!(input.session.state, Some(SequenceState::Hybrid(_)));
            if hybrid != is_hybrid {
                return Err(RuntimeError::BatchUnavailable(
                    "dense and hybrid sessions cannot share a batch",
                ));
            }
            if hybrid
                && input
                    .session
                    .state
                    .as_ref()
                    .map(|state| state.attention().dtype)
                    != dtype
            {
                return Err(RuntimeError::BatchUnavailable(
                    "hybrid sessions need one KV dtype",
                ));
            }
        }
        Ok(())
    }

    fn validate_batch_sessions(&self, inputs: &[BatchSession<'_, B>]) -> Result<(), RuntimeError> {
        if inputs.is_empty() {
            return Err(RuntimeError::BatchUnavailable("the batch is empty"));
        }
        Self::validate_batch_cohort(inputs)?;
        Self::validate_batch_width(inputs.len(), self.backend.max_batch_size().get())?;
        if !Self::batch_is_hybrid(inputs) && !self.backend.verify_supported() {
            return Err(RuntimeError::BatchUnavailable(
                "the backend lacks position-major matrix operations",
            ));
        }
        for input in inputs {
            input.session.check_model(&self.model_identity)?;
            if !self.batch_options_supported(input.options) {
                return Err(RuntimeError::BatchUnavailable(
                    "the request uses speculation, constrained output, or diagnostics",
                ));
            }
            if !Self::batch_state_matches(input.session, input.transcript) {
                return Err(RuntimeError::BatchSessionMismatch);
            }
        }
        Ok(())
    }

    pub(super) fn validate_batch_width(
        requested: usize,
        maximum: usize,
    ) -> Result<(), RuntimeError> {
        if requested > maximum {
            return Err(RuntimeError::BatchSizeExceeded { requested, maximum });
        }
        Ok(())
    }

    fn run_batch_token(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        let ranges = self.prepare_batch_appends(inputs, 1)?;
        self.prepare_batch_attention_views(inputs, None)?;
        self.forward_batch_token(inputs, activations, &ranges)?;
        self.finish_batch_token(inputs, activations, &ranges)
    }

    fn forward_batch_token(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
        ranges: &[KvAppendRange],
    ) -> Result<(), RuntimeError> {
        let width = inputs.len();
        let (hidden_shape, query_shape, key_shape) = self.batch_vector_shapes(width)?;
        self.write_batch_inputs(inputs, activations)?;
        self.embed_batch_inputs(activations, width)?;
        self.run_batch_layers(
            inputs,
            activations,
            hidden_shape,
            query_shape,
            key_shape,
            ranges,
        )?;
        self.finish_batch_forward(activations, hidden_shape, width)
    }

    fn run_batch_layers(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        ranges: &[KvAppendRange],
    ) -> Result<(), RuntimeError> {
        let width = inputs.len();
        for layer_index in 0..self
            .model
            .weights
            .dense_layers()
            .ok_or(RuntimeError::DenseLayersUnavailable)?
            .len()
        {
            self.forward_batch_layer(
                inputs,
                activations,
                layer_index,
                hidden_shape,
                query_shape,
                key_shape,
                width,
                None,
                ranges,
            )?;
        }
        Ok(())
    }

    pub(super) fn prepare_batch_appends(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        tokens: usize,
    ) -> Result<Vec<KvAppendRange>, RuntimeError> {
        let mut ranges = Vec::with_capacity(inputs.len());
        for input in inputs.iter_mut() {
            let state = input
                .session
                .dense_state_mut()
                .ok_or(RuntimeError::BatchSessionMismatch)?;
            match state.prepare_append(&mut self.backend, self.model.config.n_layer, tokens, 32) {
                Ok(range) => ranges.push(range),
                Err(error) => return Err(error.into()),
            }
        }
        self.prepare_batch_kv_views(inputs, &ranges)?;
        Ok(ranges)
    }

    fn commit_batch_appends(
        inputs: &mut [BatchSession<'_, B>],
        ranges: &[KvAppendRange],
    ) -> Result<(), RuntimeError> {
        for (input, range) in inputs.iter_mut().zip(ranges) {
            let state = input
                .session
                .dense_state_mut()
                .ok_or(RuntimeError::BatchSessionMismatch)?;
            state.commit_append(*range)?;
        }
        Ok(())
    }

    pub(super) fn prepare_batch_attention_views(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        capture_positions: Option<&[B::Buffer]>,
    ) -> Result<(), RuntimeError> {
        self.prepare_batch_attention_layers(inputs, capture_positions)
    }

    fn prepare_batch_attention_layers(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        capture_positions: Option<&[B::Buffer]>,
    ) -> Result<(), RuntimeError> {
        for (layer_index, layer) in self
            .model
            .weights
            .dense_layers()
            .ok_or(RuntimeError::DenseLayersUnavailable)?
            .iter()
            .enumerate()
        {
            let normalized = matches!(layer.qk_norm, QkNorm::Rms { .. });
            let mut borrowed = Self::borrow_batch_attention_rows(
                inputs,
                layer_index,
                normalized,
                capture_positions,
            )?;
            let rows = Self::batch_attention_descriptors(&mut borrowed)?;
            self.backend.prepare_attention_decode_batch_spans(&rows)?;
        }
        Ok(())
    }

    fn borrow_batch_attention_rows<'a>(
        inputs: &'a mut [BatchSession<'_, B>],
        layer_index: usize,
        normalized: bool,
        capture_positions: Option<&'a [B::Buffer]>,
    ) -> Result<Vec<BatchAttentionRow<'a, B::Buffer>>, RuntimeError> {
        let mut rows = Vec::new();
        rows.try_reserve_exact(inputs.len())
            .map_err(|error| BackendError::operation("allocate batch attention rows", error))?;
        for (row, input) in inputs.iter_mut().enumerate() {
            let (state, single) = Self::batch_session_buffers(input)?;
            let position = Self::batch_attention_position(state.position, row, capture_positions)?;
            let query = if normalized {
                &single.layer.query_norm
            } else {
                &single.layer.query
            };
            rows.push(BatchAttentionRow {
                query,
                spans: state.read_spans(layer_index)?,
                output: &mut single.layer.attention,
                shape: state.shape,
                position,
            });
        }
        Ok(rows)
    }

    fn batch_attention_position(
        host_position: usize,
        row: usize,
        capture_positions: Option<&[B::Buffer]>,
    ) -> Result<Position<'_, B::Buffer>, RuntimeError> {
        match capture_positions {
            Some(positions) => positions
                .get(row)
                .map(Position::Device)
                .ok_or(RuntimeError::BatchSessionMismatch),
            None => Ok(Position::Host(host_position)),
        }
    }

    fn batch_attention_descriptors<'a>(
        borrowed: &'a mut [BatchAttentionRow<'_, B::Buffer>],
    ) -> Result<Vec<AttentionDecodeRow<'a, B::Buffer>>, RuntimeError> {
        let mut rows = Vec::new();
        rows.try_reserve_exact(borrowed.len()).map_err(|error| {
            BackendError::operation("allocate batch attention descriptors", error)
        })?;
        for row in borrowed {
            rows.push(row.descriptor()?);
        }
        Ok(rows)
    }

    fn write_batch_inputs(
        &mut self,
        inputs: &[BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
    ) -> Result<(), RuntimeError> {
        activations.input_tokens.clear();
        activations
            .input_tokens
            .extend(inputs.iter().map(|input| first_token(input.transcript)));
        self.backend
            .write_u32(&mut activations.tokens, &activations.input_tokens)?;
        Ok(())
    }

    fn embed_batch_inputs(
        &mut self,
        activations: &mut VerifyActivations<B>,
        width: usize,
    ) -> Result<(), RuntimeError> {
        self.backend.embed_gather_batch(
            &self.model.weights.token_embedding.buffer,
            &activations.tokens,
            &mut activations.layer.hidden,
            self.model.weights.token_embedding.shape,
            width,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch_layer(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
        layer_index: usize,
        hidden_shape: VectorShape,
        query_shape: VectorShape,
        key_shape: VectorShape,
        width: usize,
        capture_positions: Option<&[B::Buffer]>,
        ranges: &[KvAppendRange],
    ) -> Result<(), RuntimeError> {
        let layer = &self
            .model
            .weights
            .dense_layers()
            .ok_or(RuntimeError::DenseLayersUnavailable)?[layer_index];
        let epsilon = self.model.config.rms_epsilon;
        self.backend.prefill_rms_norm(
            &activations.layer.hidden,
            &layer.attention_norm,
            &mut activations.layer.norm,
            hidden_shape,
            epsilon,
        )?;
        self.backend.gemm_rows_triple(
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
            width,
        )?;
        Self::forward_batch_attention_rows(
            &mut self.backend,
            layer,
            inputs,
            activations,
            layer_index,
            query_shape,
            key_shape,
            epsilon,
            self.model.config.rope_theta,
            self.model.config.n_embd,
            capture_positions,
            ranges,
        )?;
        self.backend.gemm_rows_residual(
            &layer.attention_output.buffer,
            &activations.layer.attention,
            &activations.layer.hidden,
            &mut activations.layer.residual,
            layer.attention_output.shape,
            width,
        )?;
        Self::forward_rows_ffn(
            &mut self.backend,
            layer,
            activations,
            hidden_shape,
            width,
            self.model.config.n_ff,
            epsilon,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_batch_attention_rows(
        backend: &mut B,
        layer: &DenseLayer<B>,
        inputs: &mut [BatchSession<'_, B>],
        batch: &mut VerifyActivations<B>,
        layer_index: usize,
        query_shape: VectorShape,
        key_shape: VectorShape,
        epsilon: f32,
        theta: f32,
        hidden_columns: usize,
        capture_positions: Option<&[B::Buffer]>,
        ranges: &[KvAppendRange],
    ) -> Result<(), RuntimeError> {
        let key_columns = key_shape.elements()?;
        for (row, input) in inputs.iter_mut().enumerate() {
            Self::append_batch_attention_row(
                backend,
                layer,
                input,
                batch,
                row,
                layer_index,
                query_shape,
                key_shape,
                key_columns,
                epsilon,
                theta,
                hidden_columns,
                capture_positions,
                ranges[row],
            )?;
        }
        let normalized = matches!(layer.qk_norm, QkNorm::Rms { .. });
        let mut borrowed =
            Self::borrow_batch_attention_rows(inputs, layer_index, normalized, capture_positions)?;
        let mut rows = Self::batch_attention_descriptors(&mut borrowed)?;
        backend.attention_decode_batch_spans(&mut rows)?;
        for (row, descriptor) in rows.iter().enumerate() {
            backend.write_f32_row(
                descriptor.output,
                &mut batch.layer.attention,
                row,
                hidden_columns,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn append_batch_attention_row(
        backend: &mut B,
        layer: &DenseLayer<B>,
        input: &mut BatchSession<'_, B>,
        batch: &mut VerifyActivations<B>,
        row: usize,
        layer_index: usize,
        query_shape: VectorShape,
        key_shape: VectorShape,
        key_columns: usize,
        epsilon: f32,
        theta: f32,
        hidden_columns: usize,
        capture_positions: Option<&[B::Buffer]>,
        range: KvAppendRange,
    ) -> Result<(), RuntimeError> {
        let (state, single) = Self::batch_session_buffers(input)?;
        let position = Self::batch_attention_position(state.position, row, capture_positions)?;
        Self::copy_batch_qkv(backend, batch, single, row, hidden_columns, key_columns)?;
        backend.prepare_rope(position)?;
        Self::forward_layer_qk(
            backend,
            &layer.qk_norm,
            state,
            single,
            state.shape,
            query_shape,
            key_shape,
            position,
            epsilon,
            theta,
            range,
            layer_index,
        )?;
        Ok(())
    }

    fn batch_session_buffers<'a>(
        input: &'a mut BatchSession<'_, B>,
    ) -> Result<(&'a mut KvState<B>, &'a mut Activations<B>), RuntimeError> {
        let state = input
            .session
            .state
            .as_mut()
            .and_then(SequenceState::dense_mut)
            .ok_or(RuntimeError::BatchSessionMismatch)?;
        let activations = input
            .session
            .activations
            .as_mut()
            .and_then(SessionBuffers::dense_mut)
            .ok_or(RuntimeError::BatchSessionMismatch)?;
        Ok((state, activations))
    }

    fn copy_batch_qkv(
        backend: &mut B,
        batch: &VerifyActivations<B>,
        single: &mut Activations<B>,
        row: usize,
        hidden_columns: usize,
        key_columns: usize,
    ) -> Result<(), RuntimeError> {
        backend.copy_f32_row(
            &batch.layer.query,
            row,
            hidden_columns,
            &mut single.layer.query,
        )?;
        backend.copy_f32_row(&batch.layer.key, row, key_columns, &mut single.layer.key)?;
        backend.copy_f32_row(
            &batch.layer.value,
            row,
            key_columns,
            &mut single.layer.value,
        )?;
        Ok(())
    }

    fn finish_batch_forward(
        &mut self,
        activations: &mut VerifyActivations<B>,
        hidden_shape: VectorShape,
        width: usize,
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
            width,
        )?;
        Ok(())
    }

    fn read_batch_logits(
        &mut self,
        activations: &mut VerifyActivations<B>,
    ) -> Result<(), RuntimeError> {
        self.backend
            .read_f32(&activations.logits, &mut activations.host_logits)?;
        Ok(())
    }

    fn replay_batch_token(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        let ranges = self.prepare_batch_appends(inputs, 1)?;
        self.write_batch_inputs(inputs, activations)?;
        self.write_batch_device_positions(inputs)?;
        self.backend.replay_decode_graph()?;
        self.finish_batch_token(inputs, activations, &ranges)
    }

    fn finish_batch_token(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
        ranges: &[KvAppendRange],
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        self.copy_batch_logits_to_sessions(inputs, activations)?;
        let samples = self.read_batch_samples(inputs, activations)?;
        Self::commit_batch_appends(inputs, ranges)?;
        match samples {
            BatchSamples::Host => self.sample_batch_rows(inputs, activations),
            BatchSamples::Device(tokens) => self.commit_batch_device_samples(inputs, tokens),
        }
    }

    fn read_batch_samples(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
    ) -> Result<BatchSamples, RuntimeError> {
        if inputs.iter().any(Self::batch_row_needs_logits) {
            self.read_batch_logits(activations)?;
            return Ok(BatchSamples::Host);
        }
        for input in inputs.iter_mut() {
            let (_, single) = Self::batch_session_buffers(input)?;
            self.enqueue_sample(single)?;
        }
        let mut tokens = Vec::with_capacity(inputs.len());
        for input in inputs {
            let (_, single) = Self::batch_session_buffers(input)?;
            let mut token = [u32::MAX];
            self.backend.read_u32(&single.sampled, &mut token)?;
            tokens.push(token[0]);
        }
        Ok(BatchSamples::Device(tokens))
    }

    fn batch_row_requires_host_sampling(input: &BatchSession<'_, B>) -> bool {
        Self::uses_host_sampling(input.options, input.options.output_constraint.is_some())
            || input.session.mirostat.is_some()
            || input.options.logit_capture != LogitCapture::Disabled
    }

    fn commit_batch_device_samples(
        &self,
        inputs: &mut [BatchSession<'_, B>],
        tokens: Vec<u32>,
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        crate::backend::exact_len("batch samples", inputs.len(), tokens.len())?;
        let mut output = Vec::with_capacity(inputs.len());
        for (input, token) in inputs.iter_mut().zip(tokens) {
            input.options.penalties.validate()?;
            let token = checked_sample_token(token)?;
            input
                .session
                .evaluated_tokens
                .push(first_token(input.transcript));
            output.push(GeneratedToken {
                id: token,
                bytes: self.model.tokenizer.token_bytes(token)?,
            });
        }
        Ok(output)
    }

    fn copy_batch_logits_to_sessions(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
    ) -> Result<(), RuntimeError> {
        let vocab = self.model.config.vocab_size;
        for (row_index, input) in inputs.iter_mut().enumerate() {
            let session_activations = input
                .session
                .activations
                .as_mut()
                .and_then(SessionBuffers::dense_mut)
                .ok_or(RuntimeError::BatchSessionMismatch)?;
            self.backend.copy_f32_row(
                &activations.logits,
                row_index,
                vocab,
                &mut session_activations.logits,
            )?;
        }
        Ok(())
    }

    fn capture_batch_graph(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
        next_tokens: &[GeneratedToken],
    ) -> Result<(), RuntimeError> {
        self.batch_graph_signature = None;
        if inputs.iter().any(|input| {
            input
                .session
                .dense_state()
                .is_none_or(|state| state.position >= state.shape.max_context())
        }) {
            return Ok(());
        }
        self.stage_batch_graph_inputs(inputs, activations, next_tokens)?;
        let (ranges, shapes, mut capture_positions) = self.prepare_batch_graph_capture(inputs)?;
        let result = self.capture_batch_forward_prepared(
            inputs,
            activations,
            shapes,
            &ranges,
            &mut capture_positions,
        );
        self.restore_batch_capture_positions(inputs, capture_positions);
        result?;
        self.batch_graph_signature = Some(self.assign_batch_signature(inputs)?);
        Ok(())
    }

    pub(super) fn prepare_batch_graph_capture(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
    ) -> Result<BatchGraphPreparation<B>, RuntimeError> {
        self.backend.begin_kv_graph_preflight()?;
        let mut capture_positions = Vec::new();
        let result = (|| {
            let ranges = self.prepare_batch_appends(inputs, 1)?;
            let shapes = self.batch_vector_shapes(inputs.len())?;
            capture_positions = self.take_batch_capture_positions(inputs)?;
            self.prepare_batch_attention_views(inputs, Some(&capture_positions))?;
            Ok((ranges, shapes))
        })();
        let finish = self.backend.end_kv_graph_preflight(result.is_ok());
        match (result, finish) {
            (Ok((ranges, shapes)), Ok(())) => Ok((ranges, shapes, capture_positions)),
            (Err(error), _) => {
                self.restore_batch_capture_positions(inputs, capture_positions);
                Err(error)
            }
            (Ok(_), Err(error)) => {
                self.restore_batch_capture_positions(inputs, capture_positions);
                Err(error.into())
            }
        }
    }

    fn stage_batch_graph_inputs(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
        next_tokens: &[GeneratedToken],
    ) -> Result<(), RuntimeError> {
        activations.input_tokens.clear();
        activations
            .input_tokens
            .extend(next_tokens.iter().map(|token| token.id));
        self.backend
            .write_u32(&mut activations.tokens, &activations.input_tokens)?;
        self.write_batch_device_positions(inputs)?;
        Ok(())
    }

    pub(super) fn batch_vector_shapes(
        &self,
        width: usize,
    ) -> Result<(VectorShape, VectorShape, VectorShape), RuntimeError> {
        Ok((
            VectorShape::new(width, self.model.config.n_embd)?,
            VectorShape::new(self.model.config.n_head, self.model.config.head_dim)?,
            VectorShape::new(self.model.config.n_head_kv, self.model.config.head_dim)?,
        ))
    }

    #[cfg(test)]
    pub(super) fn capture_batch_forward(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
        shapes: (VectorShape, VectorShape, VectorShape),
        ranges: &[KvAppendRange],
        capture_positions: &mut [B::Buffer],
    ) -> Result<(), RuntimeError> {
        self.prepare_batch_attention_views(inputs, Some(capture_positions))?;
        self.capture_batch_forward_prepared(inputs, activations, shapes, ranges, capture_positions)
    }

    fn capture_batch_forward_prepared(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
        shapes: (VectorShape, VectorShape, VectorShape),
        ranges: &[KvAppendRange],
        capture_positions: &mut [B::Buffer],
    ) -> Result<(), RuntimeError> {
        self.retain_batch_capture_buffers(inputs, activations, capture_positions)?;
        self.reserve_decode_graph_generation()?;
        self.backend.begin_decode_graph()?;
        let body =
            self.capture_batch_forward_body(inputs, activations, shapes, ranges, capture_positions);
        self.finish_batch_graph_capture(body, capture_positions)
    }

    fn retain_batch_capture_buffers(
        &mut self,
        inputs: &[BatchSession<'_, B>],
        activations: &VerifyActivations<B>,
        capture_positions: &[B::Buffer],
    ) -> Result<(), RuntimeError> {
        activations.retain_decode_graph_buffers(&mut self.backend)?;
        for input in inputs.iter() {
            self.retain_batch_session_buffers(input)?;
        }
        for position in capture_positions.iter() {
            self.backend
                .retain_decode_graph_buffers(std::slice::from_ref(&position))?;
        }
        Ok(())
    }

    fn retain_batch_session_buffers(
        &mut self,
        input: &BatchSession<'_, B>,
    ) -> Result<(), RuntimeError> {
        let session_activations = input
            .session
            .activations
            .as_ref()
            .and_then(SessionBuffers::dense)
            .ok_or(RuntimeError::BatchSessionMismatch)?;
        session_activations.retain_decode_graph_buffers(&mut self.backend)?;
        Ok(())
    }

    fn finish_batch_graph_capture(
        &mut self,
        body: Result<(), RuntimeError>,
        capture_positions: &mut [B::Buffer],
    ) -> Result<(), RuntimeError> {
        let increment = body
            .as_ref()
            .map(|_| self.increment_capture_positions(capture_positions))
            .unwrap_or_else(|_| Ok(()));
        let end = self.backend.end_decode_graph();
        body?;
        increment?;
        end?;
        Ok(())
    }

    fn capture_batch_forward_body(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
        shapes: (VectorShape, VectorShape, VectorShape),
        ranges: &[KvAppendRange],
        capture_positions: &[B::Buffer],
    ) -> Result<(), RuntimeError> {
        let (hidden_shape, query_shape, key_shape) = shapes;
        let width = inputs.len();
        self.embed_batch_inputs(activations, width)?;
        for layer_index in 0..self
            .model
            .weights
            .dense_layers()
            .ok_or(RuntimeError::DenseLayersUnavailable)?
            .len()
        {
            self.forward_batch_layer(
                inputs,
                activations,
                layer_index,
                hidden_shape,
                query_shape,
                key_shape,
                width,
                Some(capture_positions),
                ranges,
            )?;
        }
        self.finish_batch_forward(activations, hidden_shape, width)
    }

    pub(super) fn take_batch_capture_positions(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
    ) -> Result<Vec<B::Buffer>, RuntimeError> {
        let mut positions = Vec::with_capacity(inputs.len());
        for input in inputs.iter_mut() {
            let context = self.batch_allocation_context(std::slice::from_ref(input))?;
            let mut backend = context.enter_backend(&mut self.backend)?;
            let state = input
                .session
                .dense_state_mut()
                .ok_or(RuntimeError::BatchSessionMismatch)?;
            let replacement = match backend.clone_buffer(&state.device_position) {
                Ok(replacement) => replacement,
                Err(error) => {
                    drop(backend);
                    self.restore_batch_capture_positions(inputs, positions);
                    return Err(error.into());
                }
            };
            positions.push(std::mem::replace(&mut state.device_position, replacement));
        }
        Ok(positions)
    }

    pub(super) fn restore_batch_capture_positions(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        positions: Vec<B::Buffer>,
    ) {
        for (input, position) in inputs.iter_mut().zip(positions) {
            if let Some(state) = input.session.dense_state_mut() {
                state.device_position = position;
            }
        }
    }

    pub(super) fn discard_batch_pending(
        inputs: &mut [BatchSession<'_, B>],
    ) -> Result<(), BackendError> {
        let mut cleanup_error = None;
        for input in inputs {
            if let Some(state) = input.session.dense_state_mut() {
                state.graph_revision = None;
                if let Err(error) = state.discard_pending() {
                    if cleanup_error.is_none() {
                        cleanup_error = Some(error);
                    }
                }
            }
        }
        cleanup_error.map_or(Ok(()), Err)
    }

    fn increment_capture_positions(
        &mut self,
        positions: &mut [B::Buffer],
    ) -> Result<(), RuntimeError> {
        for position in positions {
            self.backend.increment_u32(position)?;
        }
        Ok(())
    }

    fn write_batch_device_positions(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
    ) -> Result<(), RuntimeError> {
        for input in inputs {
            let state = input
                .session
                .dense_state_mut()
                .ok_or(RuntimeError::BatchSessionMismatch)?;
            let position =
                u32::try_from(state.position).map_err(|_| RuntimeError::ContextCapacity {
                    requested: state.position,
                    capacity: u32::MAX as usize,
                })?;
            self.backend
                .write_u32(&mut state.device_position, &[position])?;
        }
        Ok(())
    }

    fn sample_batch_rows(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        activations: &mut VerifyActivations<B>,
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        let vocab = self.model.config.vocab_size;
        let mut output = Vec::with_capacity(inputs.len());
        for (row_index, input) in inputs.iter_mut().enumerate() {
            output.push(self.sample_batch_row(input, activations, row_index, vocab)?);
        }
        Ok(output)
    }

    fn sample_batch_row(
        &mut self,
        input: &mut BatchSession<'_, B>,
        activations: &mut VerifyActivations<B>,
        row_index: usize,
        vocab: usize,
    ) -> Result<GeneratedToken, RuntimeError> {
        let position = Self::advance_batch_position(input)?;
        let logits = Self::batch_row_logits_mut(&mut activations.host_logits, row_index, vocab)?;
        let digest = Self::batch_logit_digest(input.session, logits);
        input.options.penalties.apply(logits, input.transcript)?;
        let token = self.sample_host_token(
            logits,
            &input.options.sampler,
            SamplerRng::new(input.options.seed),
            position as u64,
            input.session.mirostat.as_mut(),
            None,
        )?;
        self.commit_batch_sample(input, token)?;
        input.session.logit_digests.extend(digest);
        Ok(GeneratedToken {
            id: token,
            bytes: self.model.tokenizer.token_bytes(token)?,
        })
    }

    fn advance_batch_position(input: &mut BatchSession<'_, B>) -> Result<usize, RuntimeError> {
        let state = input
            .session
            .dense_state_mut()
            .ok_or(RuntimeError::BatchSessionMismatch)?;
        state
            .position
            .checked_sub(1)
            .ok_or(RuntimeError::SizeOverflow)
    }

    fn batch_row_logits_mut(
        host_logits: &mut [f32],
        row_index: usize,
        vocab: usize,
    ) -> Result<&mut [f32], RuntimeError> {
        let start = row_index
            .checked_mul(vocab)
            .ok_or(RuntimeError::SizeOverflow)?;
        let end = start.checked_add(vocab).ok_or(RuntimeError::SizeOverflow)?;
        host_logits
            .get_mut(start..end)
            .ok_or(RuntimeError::SizeOverflow)
    }

    fn commit_batch_sample(
        &mut self,
        input: &mut BatchSession<'_, B>,
        token: u32,
    ) -> Result<(), RuntimeError> {
        let activations = input
            .session
            .activations
            .as_mut()
            .and_then(SessionBuffers::dense_mut)
            .ok_or(RuntimeError::BatchSessionMismatch)?;
        self.backend.write_u32(&mut activations.sampled, &[token])?;
        input
            .session
            .evaluated_tokens
            .push(first_token(input.transcript));
        Ok(())
    }
}

impl<B: Backend> Runtime<B> {
    fn run_hybrid_batch(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        step: HybridBatchStep,
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        let width = NonZeroUsize::new(inputs.len()).ok_or(RuntimeError::BatchSessionMismatch)?;
        let mut workspace = match self.hybrid_batch_workspaces.remove(&width.get()) {
            Some(workspace) => workspace,
            None => HybridBatchWorkspace::new(self, width)?,
        };
        let result = self.run_hybrid_batch_token(inputs, &mut workspace, step);
        self.hybrid_batch_workspaces.insert(width.get(), workspace);
        result
    }

    fn run_hybrid_batch_token(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        workspace: &mut HybridBatchWorkspace<B>,
        step: HybridBatchStep,
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        self.prepare_hybrid_batch_logits(inputs, workspace, step)?;
        let selection = Self::hybrid_selection(inputs);
        if selection == HybridSelection::Host {
            self.backend
                .read_f32(workspace.rows.logit_buffer(), &mut workspace.host_logits)?;
            return self.sample_hybrid_batch_host(inputs, &mut workspace.host_logits, step);
        }
        self.sample_hybrid_batch_device(inputs, workspace, selection, step)
    }

    fn hybrid_selection(inputs: &[BatchSession<'_, B>]) -> HybridSelection {
        if inputs
            .iter()
            .all(|input| !Self::batch_row_requires_host_sampling(input))
        {
            return HybridSelection::Argmax;
        }
        if inputs.iter().all(Self::device_sample_row) {
            HybridSelection::Sample
        } else {
            HybridSelection::Host
        }
    }

    fn device_sample_row(input: &BatchSession<'_, B>) -> bool {
        crate::sampler::device_eligible(&input.options.sampler)
            && !input.options.penalties.is_active()
            && input.options.mirostat.is_none()
            && input.session.mirostat.is_none()
            && input.options.logit_capture == LogitCapture::Disabled
            && input.options.output_constraint.is_none()
    }

    fn sample_hybrid_batch_device(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        workspace: &mut HybridBatchWorkspace<B>,
        selection: HybridSelection,
        step: HybridBatchStep,
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        let digests = inputs
            .iter()
            .any(|input| input.session.logit_digest_mode == LogitDigests::Enabled);
        let rows = inputs.len();
        let result = if selection == HybridSelection::Sample {
            let policies =
                Self::sample_policies(inputs, std::mem::take(&mut workspace.sample_rows));
            let result = workspace.rows.selection_step(
                &mut self.backend,
                rows,
                RowSelection::Sample(&policies),
                digests,
            );
            workspace.sample_rows = recycle_sample_rows(policies);
            result?
        } else {
            workspace
                .rows
                .selection_step(&mut self.backend, rows, RowSelection::Argmax, digests)?
        };
        let tokens = if selection == HybridSelection::Sample {
            self.decode_sample_statuses(
                inputs,
                result.words,
                &mut workspace.host_tokens,
                &mut workspace.host_logits,
            )?;
            &workspace.host_tokens[..]
        } else {
            result.words
        };
        self.commit_hybrid_batch_tokens(
            inputs,
            tokens,
            (0..rows).map(|row| result.digests.get(row).map(logit_digest_from_words)),
            step,
        )
    }

    fn sample_policies<'a>(
        inputs: &[BatchSession<'a, B>],
        storage: Vec<SampleRow<'static>>,
    ) -> Vec<SampleRow<'a>> {
        storage
            .into_iter()
            .zip(inputs)
            .map(|(_, input)| SampleRow {
                sampler: &input.options.sampler,
                uniform: SamplerRng::new(input.options.seed).uniform(
                    (input.transcript.len() - 1) as u64,
                    crate::sampler::Draw::Select,
                ),
            })
            .collect()
    }

    fn decode_sample_statuses(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        words: &[u32],
        tokens: &mut [u32],
        logits: &mut [f32],
    ) -> Result<(), RuntimeError> {
        for (row, input) in inputs.iter_mut().enumerate() {
            tokens[row] = self.hybrid_sample_status(
                input,
                &words[row * 2..row * 2 + 2],
                &mut logits[..self.model.config.vocab_size],
            )?;
        }
        Ok(())
    }

    pub(super) fn hybrid_sample_status(
        &mut self,
        input: &mut BatchSession<'_, B>,
        words: &[u32],
        host: &mut [f32],
    ) -> Result<u32, RuntimeError> {
        match SampleStatus::from_code(words[1])? {
            SampleStatus::Sampled => Ok(words[0]),
            SampleStatus::NoFiniteLogit => Err(crate::SamplerError::AllNaN.into()),
            SampleStatus::Host => self.sample_hybrid_fallback_row(input, host),
        }
    }

    fn sample_hybrid_fallback_row(
        &mut self,
        input: &mut BatchSession<'_, B>,
        host: &mut [f32],
    ) -> Result<u32, RuntimeError> {
        let buffers = input
            .session
            .activations
            .as_ref()
            .ok_or(RuntimeError::BatchSessionMismatch)?;
        self.backend.read_f32(buffers.logits(), host)?;
        input.options.penalties.apply(host, input.transcript)?;
        let distribution = distribution(host, &input.options.sampler)?;
        Self::select_hybrid_batch_distribution(input, &distribution)
    }

    fn prepare_hybrid_batch_logits(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        workspace: &mut HybridBatchWorkspace<B>,
        step: HybridBatchStep,
    ) -> Result<(), RuntimeError> {
        for input in inputs.iter_mut() {
            input.session.mirostat =
                Self::restore_mirostat(input.session, input.options, SessionReuseClass::AppendOnly);
        }
        match step {
            HybridBatchStep::Decode => {
                self.forward_hybrid_batch(inputs, &mut workspace.rows)?;
                self.retain_hybrid_batch_logits(inputs, &workspace.rows)
            }
            HybridBatchStep::Retained => self.gather_retained_hybrid_logits(inputs, workspace),
        }
    }

    fn gather_retained_hybrid_logits(
        &mut self,
        inputs: &[BatchSession<'_, B>],
        workspace: &mut HybridBatchWorkspace<B>,
    ) -> Result<(), RuntimeError> {
        for (row, input) in inputs.iter().enumerate() {
            let (_, source) = retained_session_logits(input.session)?;
            workspace.rows.write_logit_row(
                &mut self.backend,
                Rows::new(source, 1, self.model.config.vocab_size)?,
                row,
            )?;
        }
        Ok(())
    }

    fn forward_hybrid_batch(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        workspace: &mut RowWorkspace<B>,
    ) -> Result<(), RuntimeError> {
        let tokens = inputs
            .iter()
            .map(|input| first_token(input.transcript))
            .collect::<Vec<_>>();
        let mut sequences = inputs
            .iter_mut()
            .map(|input| match input.session.state.as_mut() {
                Some(SequenceState::Hybrid(state)) => Ok(state),
                _ => Err(RuntimeError::BatchSessionMismatch),
            })
            .collect::<Result<Vec<_>, _>>()?;
        forward_rows(
            &mut self.backend,
            &self.model.weights,
            RowPlan::Decode {
                sequences: &mut sequences,
            },
            workspace,
            &tokens,
        )?;
        Ok(())
    }

    fn retain_hybrid_batch_logits(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        workspace: &RowWorkspace<B>,
    ) -> Result<(), RuntimeError> {
        let logits = workspace.logits(inputs.len())?;
        for (row, input) in inputs.iter_mut().enumerate() {
            let context = self.batch_allocation_context(std::slice::from_ref(input))?;
            let mut backend = context.enter_backend(&mut self.backend)?;
            let Some(SessionBuffers::Hybrid(buffers)) = input.session.activations.as_mut() else {
                return Err(RuntimeError::BatchSessionMismatch);
            };
            buffers.retain_logit_row(&mut *backend, logits, row)?;
        }
        Ok(())
    }

    fn batch_row_needs_logits(input: &BatchSession<'_, B>) -> bool {
        Self::batch_row_requires_host_sampling(input)
            || input.session.logit_digest_mode == LogitDigests::Enabled
    }

    fn batch_logit_digest(session: &GenerationSession<B>, logits: &[f32]) -> Option<[u8; 32]> {
        (session.logit_digest_mode == LogitDigests::Enabled).then(|| logit_digest(logits))
    }

    fn sampler_workers(&mut self) -> Result<&SamplerWorkers, RuntimeError> {
        if self.sampler_workers.is_none() {
            let threads = std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
            let threads = threads.min(NonZeroUsize::new(8).expect("8 is nonzero"));
            self.sampler_workers = Some(SamplerWorkers::new(threads)?);
        }
        Ok(self
            .sampler_workers
            .as_ref()
            .expect("sampler workers initialized"))
    }

    fn prepare_hybrid_host_rows(
        inputs: &mut [BatchSession<'_, B>],
        logits: &mut [f32],
        vocabulary: usize,
    ) -> Result<Vec<Option<[u8; 32]>>, RuntimeError> {
        let mut digests = Vec::with_capacity(inputs.len());
        for (input, row) in inputs.iter_mut().zip(logits.chunks_exact_mut(vocabulary)) {
            digests.push(Self::batch_logit_digest(input.session, row));
            input.options.penalties.apply(row, input.transcript)?;
        }
        Ok(digests)
    }

    fn sample_hybrid_batch_host(
        &mut self,
        inputs: &mut [BatchSession<'_, B>],
        logits: &mut [f32],
        step: HybridBatchStep,
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        let vocabulary = self.model.config.vocab_size;
        let digests = Self::prepare_hybrid_host_rows(inputs, logits, vocabulary)?;
        let mut distributions = self.hybrid_batch_distributions(inputs, logits)?.into_iter();
        let mut tokens = Vec::with_capacity(inputs.len());
        for (input, row) in inputs.iter_mut().zip(logits.chunks_exact(vocabulary)) {
            let token = if Self::batch_row_requires_host_sampling(input) {
                let distribution = distributions
                    .next()
                    .ok_or(RuntimeError::BatchSessionMismatch)??;
                Self::select_hybrid_batch_distribution(input, &distribution)?
            } else {
                crate::sampler::argmax(row).ok_or(crate::SamplerError::AllNaN)? as u32
            };
            tokens.push(token);
        }
        self.commit_hybrid_batch_tokens(inputs, &tokens, digests.into_iter(), step)
    }

    fn hybrid_batch_distributions(
        &mut self,
        inputs: &[BatchSession<'_, B>],
        logits: &[f32],
    ) -> Result<Vec<Result<Distribution, crate::SamplerError>>, RuntimeError> {
        let vocabulary = self.model.config.vocab_size;
        let rows = inputs
            .iter()
            .zip(logits.chunks_exact(vocabulary))
            .filter(|(input, _)| Self::batch_row_requires_host_sampling(input))
            .map(|(input, logits)| SamplerRow {
                logits,
                sampler: &input.options.sampler,
            })
            .collect::<Vec<_>>();
        Ok(if rows.is_empty() {
            Vec::new()
        } else {
            self.sampler_workers()?.distributions(&rows)
        })
    }

    fn select_hybrid_batch_distribution(
        input: &mut BatchSession<'_, B>,
        distribution: &Distribution,
    ) -> Result<u32, RuntimeError> {
        let position = input
            .transcript
            .len()
            .checked_sub(1)
            .ok_or(RuntimeError::SizeOverflow)?;
        let rng = SamplerRng::new(input.options.seed);
        Ok(select_token(
            input.session.mirostat.as_mut(),
            distribution,
            rng,
            position as u64,
        )?)
    }

    fn commit_hybrid_batch_tokens(
        &self,
        inputs: &mut [BatchSession<'_, B>],
        tokens: &[u32],
        digests: impl ExactSizeIterator<Item = Option<[u8; 32]>>,
        step: HybridBatchStep,
    ) -> Result<Vec<GeneratedToken>, RuntimeError> {
        crate::backend::exact_len("batch tokens", inputs.len(), tokens.len())?;
        crate::backend::exact_len("batch digest rows", inputs.len(), digests.len())?;
        // Validate the tokens and reserve every destination before committing any row.
        let output = inputs
            .iter_mut()
            .zip(tokens)
            .map(|(input, &token)| self.prepare_hybrid_batch_output(input, token))
            .collect::<Result<Vec<_>, _>>()?;
        for (input, digest) in inputs.iter_mut().zip(digests) {
            if step == HybridBatchStep::Decode {
                input
                    .session
                    .evaluated_tokens
                    .push(first_token(input.transcript));
            }
            if input.session.logit_digest_mode == LogitDigests::Enabled {
                input.session.logit_digests.extend(digest);
            }
        }
        Ok(output)
    }

    fn prepare_hybrid_batch_output(
        &self,
        input: &mut BatchSession<'_, B>,
        token: u32,
    ) -> Result<GeneratedToken, RuntimeError> {
        input.options.penalties.validate()?;
        let id = checked_sample_token(token)?;
        let bytes = self.model.tokenizer.token_bytes(id)?;
        if input.session.logit_digest_mode == LogitDigests::Enabled {
            input
                .session
                .logit_digests
                .try_reserve(1)
                .map_err(|error| BackendError::operation("reserve batch digests", error))?;
        }
        Ok(GeneratedToken { id, bytes })
    }
}

#[cfg(test)]
mod digest_delivery_tests {
    use super::*;

    #[test]
    fn digest_history_supports_multiple_borrows_without_copying() {
        let mut session = GenerationSession::<crate::CpuBackend>::new();
        session.logit_digests = vec![[1; 32], [2; 32]];
        let a = session.logit_digests();
        let b = session.logit_digests();
        assert_eq!(a.as_ptr(), session.logit_digests.as_ptr());
        assert_eq!(a.as_ptr(), b.as_ptr());
        assert_eq!(b, [[1; 32], [2; 32]]);
    }

    #[test]
    fn sample_policy_storage_reuses_its_allocation() {
        let policies = [Sampler::temperature(0.8), Sampler::temperature(0.9)];
        let mut storage = vec![empty_sample_row(); policies.len()];
        let pointer = storage.as_ptr();
        let capacity = storage.capacity();
        for _ in 0..3 {
            let borrowed = storage
                .into_iter()
                .zip(&policies)
                .map(|(_, sampler)| SampleRow {
                    sampler,
                    uniform: 0.5,
                })
                .collect();
            storage = recycle_sample_rows(borrowed);
            assert_eq!(storage.as_ptr(), pointer);
            assert_eq!(storage.capacity(), capacity);
        }
    }
}
