use super::*;

/// Timings from one fixed-token decode benchmark repetition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodeBenchmarkRun {
    pub prompt_tokens: usize,
    pub decode_tokens: usize,
    pub prefill_duration: Duration,
    pub ttft_duration: Duration,
    pub decode_duration: Duration,
    pub detokenized_bytes: usize,
    pub prefill_method: PrefillMethod,
    pub prefill_workspace: PrefillWorkspace,
    pub transcript_sha256: String,
}

/// Timings from one prompt-only benchmark repetition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillBenchmarkRun {
    pub prompt_tokens: usize,
    pub prefill_duration: Duration,
    pub ttft_duration: Duration,
    pub prefill_method: PrefillMethod,
    pub prefill_workspace: PrefillWorkspace,
}

/// Maximum KV error for one layer against sequential decode prefill.
///
/// Relative error divides by `max(abs(sequential), 1e-6)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefillKvLayerError {
    pub layer: usize,
    pub key_max_abs: f32,
    pub key_max_rel: f32,
    pub value_max_abs: f32,
    pub value_max_rel: f32,
}

/// KV and greedy-token results from the ignored prefill characterization.
#[derive(Debug, Clone, PartialEq)]
pub struct PrefillCharacterization {
    pub prompt_tokens: usize,
    pub chunk_tokens: usize,
    pub layers: Vec<PrefillKvLayerError>,
    pub repeated_layers: Vec<PrefillKvLayerError>,
    /// Exact F16 storage comparison between the two chunked runs.
    pub repeated_kv_bits: PrefillBitwiseComparison,
    pub sequential_tokens: Vec<u32>,
    pub chunked_tokens: Vec<u32>,
    pub repeated_chunked_tokens: Vec<u32>,
}

/// Counts bitwise differences between two diagnostic outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillBitwiseComparison {
    /// Number of scalar values compared.
    pub compared: usize,
    /// Number of compared values with different bit patterns.
    pub mismatching: usize,
}

impl PrefillBitwiseComparison {
    const fn empty() -> Self {
        Self {
            compared: 0,
            mismatching: 0,
        }
    }

    fn add(&mut self, other: Self) -> Result<(), RuntimeError> {
        self.compared = self
            .compared
            .checked_add(other.compared)
            .ok_or(RuntimeError::SizeOverflow)?;
        self.mismatching = self
            .mismatching
            .checked_add(other.mismatching)
            .ok_or(RuntimeError::SizeOverflow)?;
        Ok(())
    }
}

/// Bitwise results from one retained-prefix warm prefill comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WarmPrefillCharacterization {
    /// Number of tokens in the shared cold prefix.
    pub prefix_tokens: usize,
    /// Number of tokens appended by warm prefill.
    pub suffix_tokens: usize,
    /// Requested chunk size for the subject prefill.
    pub chunk_tokens: usize,
    /// Number of greedy decode positions compared after the warm append.
    pub continuation_tokens: usize,
    /// Numerical contract selected for the subject prefill.
    pub numerics: PrefillNumerics,
    /// Method used by the sequential control.
    pub control_method: PrefillMethod,
    /// Prefill method selected for the subject prefill.
    pub subject_method: PrefillMethod,
    /// Number of complete subject chunks.
    pub subject_full_chunks: usize,
    /// Number of tokens in the subject tail chunk.
    pub subject_tail_tokens: usize,
    /// KV bits compared after the shared cold prefix.
    pub prefix_kv: PrefillBitwiseComparison,
    /// Full vocabulary logits compared after the shared cold prefix.
    pub prefix_logits: PrefillBitwiseComparison,
    /// KV bits compared after the warm suffix.
    pub suffix_kv: PrefillBitwiseComparison,
    /// KV bits compared after continued decode.
    pub continued_kv: PrefillBitwiseComparison,
    /// Full vocabulary logits compared for suffix rows.
    pub suffix_logits: PrefillBitwiseComparison,
    /// Full vocabulary logits compared for continued decode decisions.
    pub continuation_logits: PrefillBitwiseComparison,
    /// Greedy tokens selected by the sequential control.
    pub sequential_tokens: Vec<u32>,
    /// Greedy tokens selected by the decode-equivalent subject.
    pub subject_tokens: Vec<u32>,
}

struct WarmPrefillCompletion {
    suffix_kv: PrefillBitwiseComparison,
    continued_kv: PrefillBitwiseComparison,
    sequential_tokens: Vec<u32>,
    subject_tokens: Vec<u32>,
    continuation_logits: PrefillBitwiseComparison,
}

struct WarmPrefillStates<B: Backend> {
    sequential_state: KvState<B>,
    sequential_activations: Activations<B>,
    subject_state: KvState<B>,
    subject_activations: Activations<B>,
}

/// Bitwise comparison between sequential decode and one verifier pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyCharacterization {
    pub positions: usize,
    pub compared_floats: usize,
    pub mismatching_floats: usize,
}

impl PrefillBenchmarkRun {
    pub fn prefill_rate(&self) -> MeasuredRate {
        measured_rate(self.prompt_tokens, self.prefill_duration)
    }
}

impl DecodeBenchmarkRun {
    pub fn prefill_rate(&self) -> MeasuredRate {
        measured_rate(self.prompt_tokens, self.prefill_duration)
    }

    pub fn decode_rate(&self) -> MeasuredRate {
        measured_rate(self.decode_tokens, self.decode_duration)
    }
}

struct BenchmarkState<B: Backend> {
    state: KvState<B>,
    activations: Activations<B>,
    prepared: PreparedPrefill<B>,
}

impl<B: Backend> Runtime<B> {
    /// Measures one fixed-token prefill and contiguous decode repetition.
    ///
    /// The decode timer includes one token D2H copy and allocation-free
    /// detokenization for each evaluation. Graph capture and the initial
    /// post-prefill sample are outside the timer.
    pub fn benchmark_decode(
        &mut self,
        prompt_tokens: &[u32],
        decode_tokens: usize,
        kv_cache_dtype: KvCacheDtype,
        decode_execution: DecodeExecution,
    ) -> Result<DecodeBenchmarkRun, RuntimeError> {
        self.benchmark_decode_with_prefill_chunk(
            prompt_tokens,
            decode_tokens,
            kv_cache_dtype,
            decode_execution,
            DEFAULT_PREFILL_CHUNK_TOKENS,
        )
    }

    /// Measures decode with an explicit prompt position-block size.
    pub fn benchmark_decode_with_prefill_chunk(
        &mut self,
        prompt_tokens: &[u32],
        decode_tokens: usize,
        kv_cache_dtype: KvCacheDtype,
        decode_execution: DecodeExecution,
        prefill_chunk_tokens: usize,
    ) -> Result<DecodeBenchmarkRun, RuntimeError> {
        let attention_shape =
            self.validate_benchmark_decode(prompt_tokens, decode_tokens, decode_execution)?;
        let BenchmarkState {
            mut state,
            mut activations,
            mut prepared,
        } = self.prepare_benchmark_state(
            prompt_tokens.len(),
            attention_shape,
            kv_cache_dtype,
            prefill_chunk_tokens,
        )?;

        let prefill_start = Instant::now();
        let prefill = self.run_prompt_prefill(
            prompt_tokens,
            &mut state,
            &mut activations,
            attention_shape,
            &mut prepared,
            || false,
        )?;
        self.backend.synchronize()?;
        let prefill_duration = prefill_start.elapsed();

        let mut snapshots = Vec::new();
        self.sample(
            &mut activations,
            LogitCapture::Disabled,
            &mut snapshots,
            state.position - 1,
        )?;
        let ttft_duration = prefill_start.elapsed();
        let use_graph = self.prepare_benchmark_decode_graph(
            decode_execution,
            &mut state,
            &mut activations,
            attention_shape,
        )?;

        let decode_start = Instant::now();
        let (detokenized_bytes, transcript) = self.run_benchmark_decode_steps(
            &mut state,
            &mut activations,
            attention_shape,
            decode_tokens,
            use_graph,
            &mut snapshots,
        )?;
        let decode_duration = decode_start.elapsed();
        Ok(DecodeBenchmarkRun {
            prompt_tokens: prompt_tokens.len(),
            decode_tokens,
            prefill_duration,
            ttft_duration,
            decode_duration,
            detokenized_bytes,
            prefill_method: prefill.prefill_method,
            prefill_workspace: prefill.workspace,
            transcript_sha256: token_stream_sha256(&transcript),
        })
    }

    fn validate_benchmark_decode(
        &self,
        prompt_tokens: &[u32],
        decode_tokens: usize,
        decode_execution: DecodeExecution,
    ) -> Result<AttentionShape, RuntimeError> {
        if decode_execution != DecodeExecution::Eager
            && !self.model.config.architecture.decode_graph_supported()
        {
            return Err(RuntimeError::UnsupportedDecodeGraph {
                architecture: self.model.config.architecture.name(),
            });
        }
        if prompt_tokens.is_empty() {
            return Err(RuntimeError::EmptyPrompt);
        }
        if decode_tokens == 0 {
            return Err(RuntimeError::ZeroGeneration);
        }
        let requested_context = prompt_tokens
            .len()
            .checked_add(decode_tokens)
            .ok_or(RuntimeError::SizeOverflow)?;
        if requested_context > self.model.config.context_length {
            return Err(RuntimeError::ContextCapacity {
                requested: requested_context,
                capacity: self.model.config.context_length,
            });
        }
        let context_bucket = decode_graph_bucket(requested_context)?;
        AttentionShape::new(
            self.model.config.n_head,
            self.model.config.n_head_kv,
            self.model.config.head_dim,
            context_bucket,
        )
        .map_err(Into::into)
    }

    fn prepare_benchmark_decode_graph(
        &mut self,
        decode_execution: DecodeExecution,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
    ) -> Result<bool, RuntimeError> {
        let use_graph =
            decode_execution == DecodeExecution::Graph && self.backend.decode_graph_supported();
        if use_graph {
            self.capture_decode_graph(state, activations, attention_shape)?;
        }
        Ok(use_graph)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_benchmark_decode_steps(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        decode_tokens: usize,
        use_graph: bool,
        snapshots: &mut Vec<LogitSnapshot>,
    ) -> Result<(usize, Vec<u32>), RuntimeError> {
        let mut detokenized = Vec::with_capacity(self.model.tokenizer.max_token_bytes());
        let mut transcript = Vec::with_capacity(decode_tokens);
        let mut detokenized_bytes = 0_usize;
        for _ in 0..decode_tokens {
            let token = self.run_benchmark_decode_step(
                state,
                activations,
                attention_shape,
                use_graph,
                snapshots,
            )?;
            transcript.push(token);
            self.model
                .tokenizer
                .token_bytes_into(token, &mut detokenized)?;
            detokenized_bytes = detokenized_bytes
                .checked_add(detokenized.len())
                .ok_or(RuntimeError::SizeOverflow)?;
        }
        Ok((detokenized_bytes, transcript))
    }

    fn run_benchmark_decode_step(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        use_graph: bool,
        snapshots: &mut Vec<LogitSnapshot>,
    ) -> Result<u32, RuntimeError> {
        if use_graph {
            let range =
                state.prepare_append(&mut self.backend, self.model.config.n_layer, 1, 32)?;
            if state.graph_revision != Some(self.graph_revision_token(state)) {
                self.capture_decode_graph(state, activations, attention_shape)?;
            } else {
                self.prepare_kv_state_views(state, range, attention_shape)?;
            }
            self.backend.replay_decode_graph()?;
            state.commit_append(range)?;
        } else {
            self.forward(state, activations, attention_shape)?;
            self.enqueue_sample(activations)?;
        }
        self.read_sample(
            activations,
            LogitCapture::Disabled,
            snapshots,
            state.position - 1,
        )
    }

    /// Measures one prompt prefill through the first sampled token.
    pub fn benchmark_prefill(
        &mut self,
        prompt_tokens: &[u32],
        kv_cache_dtype: KvCacheDtype,
        chunk_tokens: usize,
    ) -> Result<PrefillBenchmarkRun, RuntimeError> {
        let context_bucket = self.validate_benchmark_prompt(prompt_tokens)?;
        let attention_shape = self.benchmark_attention_shape(context_bucket)?;
        let BenchmarkState {
            mut state,
            mut activations,
            mut prepared,
        } = self.prepare_benchmark_state(
            prompt_tokens.len(),
            attention_shape,
            kv_cache_dtype,
            chunk_tokens,
        )?;
        let started = Instant::now();
        let prefill = self.run_prompt_prefill(
            prompt_tokens,
            &mut state,
            &mut activations,
            attention_shape,
            &mut prepared,
            || false,
        )?;
        self.backend.synchronize()?;
        let prefill_duration = started.elapsed();
        let mut snapshots = Vec::new();
        self.sample(
            &mut activations,
            LogitCapture::Disabled,
            &mut snapshots,
            state.position - 1,
        )?;
        let ttft_duration = started.elapsed();
        Ok(PrefillBenchmarkRun {
            prompt_tokens: prompt_tokens.len(),
            prefill_duration,
            ttft_duration,
            prefill_method: prefill.prefill_method,
            prefill_workspace: prefill.workspace,
        })
    }

    fn validate_benchmark_prompt(&self, prompt_tokens: &[u32]) -> Result<usize, RuntimeError> {
        if prompt_tokens.is_empty() {
            return Err(RuntimeError::EmptyPrompt);
        }
        if prompt_tokens.len() > self.model.config.context_length {
            return Err(RuntimeError::ContextCapacity {
                requested: prompt_tokens.len(),
                capacity: self.model.config.context_length,
            });
        }
        decode_graph_bucket(prompt_tokens.len()).map_err(Into::into)
    }

    fn benchmark_attention_shape(
        &self,
        context_bucket: usize,
    ) -> Result<AttentionShape, RuntimeError> {
        AttentionShape::new(
            self.model.config.n_head,
            self.model.config.n_head_kv,
            self.model.config.head_dim,
            context_bucket,
        )
        .map_err(Into::into)
    }

    fn prepare_benchmark_state(
        &mut self,
        prompt_tokens: usize,
        attention_shape: AttentionShape,
        kv_cache_dtype: KvCacheDtype,
        chunk_tokens: usize,
    ) -> Result<BenchmarkState<B>, RuntimeError> {
        self.require_dense_operation("decode and prefill benchmarks")?;
        let state = KvState::new(
            &mut self.backend,
            self.model.config.n_layer,
            attention_shape,
            kv_cache_dtype,
        )?;
        let activations = Activations::new(&mut self.backend, &self.model.config)?;
        let prepared = if kv_cache_dtype == KvCacheDtype::Q8 && !self.backend.q8_prefill_supported()
        {
            PreparedPrefill::Sequential
        } else {
            self.prepare_prompt_prefill(prompt_tokens, prompt_tokens, chunk_tokens)?
        };
        Ok(BenchmarkState {
            state,
            activations,
            prepared,
        })
    }

    /// Compares chunked prefill with sequential decode prefill.
    ///
    /// This diagnostic uses an FP16 KV cache and eager greedy continuation.
    /// It runs chunked prefill twice to check fixed-order determinism.
    pub fn characterize_prefill(
        &mut self,
        prompt_tokens: &[u32],
        continuation_tokens: usize,
        chunk_tokens: usize,
    ) -> Result<PrefillCharacterization, RuntimeError> {
        self.require_dense_operation("chunked prefill characterization")?;
        let attention_shape =
            self.validate_prefill_characterization(prompt_tokens, continuation_tokens)?;
        let (sequential_kv, sequential_tokens) = self.run_sequential_characterization(
            prompt_tokens,
            continuation_tokens,
            attention_shape,
        )?;
        let mut prepared =
            self.prepare_prompt_prefill(prompt_tokens.len(), prompt_tokens.len(), chunk_tokens)?;
        let (chunked_kv, chunked_tokens) = self.run_chunked_characterization(
            prompt_tokens,
            continuation_tokens,
            attention_shape,
            &mut prepared,
        )?;
        let (repeated_kv, repeated_chunked_tokens) = self.run_chunked_characterization(
            prompt_tokens,
            continuation_tokens,
            attention_shape,
            &mut prepared,
        )?;

        Ok(PrefillCharacterization {
            prompt_tokens: prompt_tokens.len(),
            chunk_tokens: chunk_tokens.min(prompt_tokens.len()),
            layers: compare_prefill_kv(&sequential_kv, &chunked_kv),
            repeated_layers: compare_prefill_kv(&chunked_kv, &repeated_kv),
            repeated_kv_bits: compare_prefill_kv_bits(&chunked_kv, &repeated_kv)?,
            sequential_tokens,
            chunked_tokens,
            repeated_chunked_tokens,
        })
    }

    /// Compares decode-equivalent warm prefill with a sequential control.
    ///
    /// The prefix uses backend-preferred cold prefill in both states.
    /// The suffix runs sequentially in the control and in exact chunks in the
    /// subject. The comparison reads every committed F16 KV value and every
    /// F32 vocabulary logit. The continuation uses greedy decode decisions.
    pub fn characterize_warm_prefill(
        &mut self,
        prefix_tokens: &[u32],
        suffix_tokens: &[u32],
        chunk_tokens: NonZeroUsize,
        continuation_tokens: NonZeroUsize,
    ) -> Result<WarmPrefillCharacterization, RuntimeError> {
        self.require_dense_operation("warm prefill characterization")?;
        let attention_shape = self.validate_warm_prefill_characterization(
            prefix_tokens,
            suffix_tokens,
            continuation_tokens,
        )?;
        let mut states = self.new_warm_prefill_states(attention_shape)?;
        let (prefix_logits, prefix_kv) = self.compare_warm_prefix(
            prefix_tokens,
            chunk_tokens.get(),
            attention_shape,
            &mut states,
        )?;
        let mut prepared = self.prepare_prompt_prefill_with_numerics(
            suffix_tokens.len(),
            attention_shape.max_context(),
            chunk_tokens.get(),
            PrefillNumerics::DecodeEquivalent,
        )?;
        let (subject_method, subject_chunk_tokens, numerics) =
            self.warm_prefill_plan_details(&prepared)?;
        let (suffix_logits, subject_full_chunks, subject_tail_tokens) = self.compare_warm_suffix(
            suffix_tokens,
            &mut states,
            attention_shape,
            &mut prepared,
            subject_chunk_tokens,
        )?;
        let WarmPrefillCompletion {
            suffix_kv,
            continued_kv,
            sequential_tokens,
            subject_tokens,
            continuation_logits,
        } = self.finish_warm_suffix_phase(
            &mut states,
            attention_shape,
            prefix_tokens.len(),
            suffix_tokens.len(),
            continuation_tokens.get(),
        )?;
        Ok(WarmPrefillCharacterization {
            prefix_tokens: prefix_tokens.len(),
            suffix_tokens: suffix_tokens.len(),
            chunk_tokens: subject_chunk_tokens,
            continuation_tokens: continuation_tokens.get(),
            numerics,
            control_method: PrefillMethod::SequentialDecode,
            subject_method,
            subject_full_chunks,
            subject_tail_tokens,
            prefix_kv,
            prefix_logits,
            suffix_kv,
            continued_kv,
            suffix_logits,
            continuation_logits,
            sequential_tokens,
            subject_tokens,
        })
    }

    fn new_warm_prefill_states(
        &mut self,
        attention_shape: AttentionShape,
    ) -> Result<WarmPrefillStates<B>, RuntimeError> {
        let sequential_state = KvState::new(
            &mut self.backend,
            self.model.config.n_layer,
            attention_shape,
            KvCacheDtype::F16,
        )?;
        let sequential_activations = Activations::new(&mut self.backend, &self.model.config)?;
        let subject_state = KvState::new(
            &mut self.backend,
            self.model.config.n_layer,
            attention_shape,
            KvCacheDtype::F16,
        )?;
        let subject_activations = Activations::new(&mut self.backend, &self.model.config)?;
        Ok(WarmPrefillStates {
            sequential_state,
            sequential_activations,
            subject_state,
            subject_activations,
        })
    }

    fn compare_warm_prefix(
        &mut self,
        prefix_tokens: &[u32],
        chunk_tokens: usize,
        attention_shape: AttentionShape,
        states: &mut WarmPrefillStates<B>,
    ) -> Result<(PrefillBitwiseComparison, PrefillBitwiseComparison), RuntimeError> {
        let sequential_logits = self.run_cold_prefill_history(
            prefix_tokens,
            &mut states.sequential_state,
            &mut states.sequential_activations,
            attention_shape,
            chunk_tokens,
        )?;
        let subject_logits = self.run_cold_prefill_history(
            prefix_tokens,
            &mut states.subject_state,
            &mut states.subject_activations,
            attention_shape,
            chunk_tokens,
        )?;
        let logits = compare_f32_bits(&sequential_logits, &subject_logits)?;
        let kv = self.compare_warm_kv_states(states, attention_shape, prefix_tokens.len())?;
        Ok((logits, kv))
    }

    fn finish_warm_suffix_phase(
        &mut self,
        states: &mut WarmPrefillStates<B>,
        attention_shape: AttentionShape,
        prefix_tokens: usize,
        suffix_tokens: usize,
        continuation_tokens: usize,
    ) -> Result<WarmPrefillCompletion, RuntimeError> {
        let suffix_positions = prefix_tokens
            .checked_add(suffix_tokens)
            .ok_or(RuntimeError::SizeOverflow)?;
        let suffix_kv = self.compare_warm_kv_states(states, attention_shape, suffix_positions)?;
        self.finish_prefill_logits(&mut states.subject_activations)?;
        let (sequential_tokens, subject_tokens, continuation_logits) =
            self.compare_warm_continuation(states, continuation_tokens)?;
        let continued_positions = suffix_positions
            .checked_add(continuation_tokens.saturating_sub(1))
            .ok_or(RuntimeError::SizeOverflow)?;
        let continued_kv =
            self.compare_warm_kv_states(states, attention_shape, continued_positions)?;
        Ok(WarmPrefillCompletion {
            suffix_kv,
            continued_kv,
            sequential_tokens,
            subject_tokens,
            continuation_logits,
        })
    }

    fn validate_warm_prefill_characterization(
        &self,
        prefix_tokens: &[u32],
        suffix_tokens: &[u32],
        continuation_tokens: NonZeroUsize,
    ) -> Result<AttentionShape, RuntimeError> {
        if prefix_tokens.is_empty() || suffix_tokens.is_empty() {
            return Err(RuntimeError::EmptyPrompt);
        }
        if !self.backend.decode_equivalent_prefill_supported() {
            return Err(BackendError::operation(
                "characterize warm prefill",
                "the backend does not support decode-equivalent prefill",
            )
            .into());
        }
        self.validate_generation_tokens(prefix_tokens)?;
        self.validate_generation_tokens(suffix_tokens)?;
        let requested_context = prefix_tokens
            .len()
            .checked_add(suffix_tokens.len())
            .and_then(|tokens| tokens.checked_add(continuation_tokens.get().saturating_sub(1)))
            .ok_or(RuntimeError::SizeOverflow)?;
        if requested_context > self.model.config.context_length {
            return Err(RuntimeError::ContextCapacity {
                requested: requested_context,
                capacity: self.model.config.context_length,
            });
        }
        let context_bucket = decode_graph_bucket(requested_context)?;
        AttentionShape::new(
            self.model.config.n_head,
            self.model.config.n_head_kv,
            self.model.config.head_dim,
            context_bucket,
        )
        .map_err(Into::into)
    }

    fn run_cold_prefill_history(
        &mut self,
        tokens: &[u32],
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        chunk_tokens: usize,
    ) -> Result<Vec<f32>, RuntimeError> {
        let mut prepared =
            self.prepare_prompt_prefill(tokens.len(), attention_shape.max_context(), chunk_tokens)?;
        if !matches!(prepared, PreparedPrefill::Chunked { .. }) {
            return Err(BackendError::operation(
                "characterize warm prefill",
                "the cold prefix did not select chunked prefill",
            )
            .into());
        }
        self.run_prompt_prefill(
            tokens,
            state,
            activations,
            attention_shape,
            &mut prepared,
            || false,
        )?;
        self.backend.synchronize()?;
        let mut logits = vec![0.0_f32; self.model.config.vocab_size];
        self.backend.read_f32(&activations.logits, &mut logits)?;
        Ok(logits)
    }

    fn warm_prefill_plan_details(
        &self,
        prepared: &PreparedPrefill<B>,
    ) -> Result<(PrefillMethod, usize, PrefillNumerics), RuntimeError> {
        match prepared {
            PreparedPrefill::Chunked {
                plan, chunk_tokens, ..
            } if plan.numerics() == PrefillNumerics::DecodeEquivalent => Ok((
                self.backend.prefill_method(),
                *chunk_tokens,
                plan.numerics(),
            )),
            PreparedPrefill::Chunked { .. } => Err(BackendError::operation(
                "characterize warm prefill",
                "the prepared plan does not require decode-equivalent arithmetic",
            )
            .into()),
            PreparedPrefill::Reused | PreparedPrefill::Sequential => Err(BackendError::operation(
                "characterize warm prefill",
                "the backend did not prepare a chunked decode-equivalent plan",
            )
            .into()),
        }
    }

    fn compare_warm_suffix(
        &mut self,
        suffix_tokens: &[u32],
        states: &mut WarmPrefillStates<B>,
        attention_shape: AttentionShape,
        prepared: &mut PreparedPrefill<B>,
        chunk_tokens: usize,
    ) -> Result<(PrefillBitwiseComparison, usize, usize), RuntimeError> {
        let plan = self.warm_prefill_plan(prepared)?;
        self.backend.prepare_prefill(plan)?;
        let mut compared = PrefillBitwiseComparison::empty();
        let mut processed = 0_usize;
        let base_position = states.subject_state.position;
        while processed < suffix_tokens.len() {
            let count = chunk_tokens.min(suffix_tokens.len() - processed);
            compared.add(self.compare_warm_suffix_chunk(
                suffix_tokens,
                &mut processed,
                base_position,
                states,
                attention_shape,
                prepared,
                count,
            )?)?;
        }
        let full_chunks = suffix_tokens.len() / chunk_tokens;
        let tail_tokens = suffix_tokens.len() % chunk_tokens;
        Ok((compared, full_chunks, tail_tokens))
    }

    fn warm_prefill_plan(
        &self,
        prepared: &PreparedPrefill<B>,
    ) -> Result<PrefillPlan, RuntimeError> {
        match prepared {
            PreparedPrefill::Chunked { plan, .. }
                if plan.numerics() == PrefillNumerics::DecodeEquivalent =>
            {
                Ok(*plan)
            }
            PreparedPrefill::Chunked { .. } => Err(BackendError::operation(
                "characterize warm prefill",
                "the prepared plan does not require decode-equivalent arithmetic",
            )
            .into()),
            PreparedPrefill::Reused | PreparedPrefill::Sequential => Err(BackendError::operation(
                "characterize warm prefill",
                "the backend did not prepare a chunked decode-equivalent plan",
            )
            .into()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compare_warm_suffix_chunk(
        &mut self,
        suffix_tokens: &[u32],
        processed: &mut usize,
        base_position: usize,
        states: &mut WarmPrefillStates<B>,
        attention_shape: AttentionShape,
        prepared: &mut PreparedPrefill<B>,
        count: usize,
    ) -> Result<PrefillBitwiseComparison, RuntimeError> {
        let logits_elements = count
            .checked_mul(self.model.config.vocab_size)
            .ok_or(RuntimeError::SizeOverflow)?;
        let mut batch_logits = self.backend.allocate_classified(
            BufferLayout::f32(logits_elements)?,
            MemoryClass::PrefillScratch,
        )?;
        self.run_warm_subject_chunk(
            suffix_tokens,
            processed,
            base_position,
            &mut states.subject_state,
            &mut states.subject_activations,
            attention_shape,
            prepared,
            count,
            &mut batch_logits,
        )?;
        self.compare_warm_suffix_rows(
            suffix_tokens,
            processed
                .checked_sub(count)
                .ok_or(RuntimeError::SizeOverflow)?,
            count,
            &batch_logits,
            states,
            attention_shape,
        )
    }

    fn compare_warm_suffix_rows(
        &mut self,
        suffix_tokens: &[u32],
        start: usize,
        count: usize,
        batch_logits: &B::Buffer,
        states: &mut WarmPrefillStates<B>,
        attention_shape: AttentionShape,
    ) -> Result<PrefillBitwiseComparison, RuntimeError> {
        let mut compared = PrefillBitwiseComparison::empty();
        let mut subject_row = vec![0.0_f32; self.model.config.vocab_size];
        let mut sequential_row = vec![0.0_f32; self.model.config.vocab_size];
        for row in 0..count {
            compared.add(self.compare_warm_suffix_row(
                suffix_tokens[start + row],
                row,
                batch_logits,
                states,
                attention_shape,
                &mut sequential_row,
                &mut subject_row,
            )?)?;
        }
        Ok(compared)
    }

    #[allow(clippy::too_many_arguments)]
    fn compare_warm_suffix_row(
        &mut self,
        token: u32,
        row: usize,
        batch_logits: &B::Buffer,
        states: &mut WarmPrefillStates<B>,
        attention_shape: AttentionShape,
        sequential_row: &mut [f32],
        subject_row: &mut [f32],
    ) -> Result<PrefillBitwiseComparison, RuntimeError> {
        self.backend.copy_f32_row(
            batch_logits,
            row,
            self.model.config.vocab_size,
            &mut states.subject_activations.logits,
        )?;
        self.backend
            .read_f32(&states.subject_activations.logits, subject_row)?;
        self.backend
            .write_u32(&mut states.sequential_activations.sampled, &[token])?;
        self.forward(
            &mut states.sequential_state,
            &mut states.sequential_activations,
            attention_shape,
        )?;
        self.backend
            .read_f32(&states.sequential_activations.logits, sequential_row)?;
        compare_f32_bits(sequential_row, subject_row)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_warm_subject_chunk(
        &mut self,
        suffix_tokens: &[u32],
        processed: &mut usize,
        base_position: usize,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        prepared: &mut PreparedPrefill<B>,
        count: usize,
        batch_logits: &mut B::Buffer,
    ) -> Result<(), RuntimeError> {
        let PreparedPrefill::Chunked {
            chunk_tokens,
            full,
            tail,
            ..
        } = prepared
        else {
            return Err(BackendError::operation(
                "characterize warm prefill",
                "the subject prefill is not chunked",
            )
            .into());
        };
        self.run_chunked_prefill_step(
            suffix_tokens,
            processed,
            base_position,
            state,
            activations,
            attention_shape,
            chunk_tokens,
            count,
            full,
            tail,
        )?;
        let batch = if count == *chunk_tokens {
            &mut *full
        } else {
            tail.as_mut().ok_or_else(|| {
                BackendError::operation(
                    "characterize warm prefill",
                    "the tail activation storage is missing",
                )
            })?
        };
        self.finish_warm_prefill_logits(batch, batch_logits, count)
    }

    fn finish_warm_prefill_logits(
        &mut self,
        activations: &mut PrefillActivations<B>,
        logits: &mut B::Buffer,
        tokens: usize,
    ) -> Result<(), RuntimeError> {
        let config = &self.model.config;
        self.backend.prefill_rms_norm(
            &activations.layer.hidden,
            &self.model.weights.output_norm,
            &mut activations.layer.norm,
            VectorShape::new(tokens, config.n_embd)?,
            config.rms_epsilon,
        )?;
        let output = match &self.model.weights.output {
            OutputWeight::Separate(weight) => weight,
            OutputWeight::Tied => &self.model.weights.token_embedding,
        };
        self.backend.prefill_gemm(
            &output.buffer,
            &activations.layer.norm,
            logits,
            output.shape,
            tokens,
        )?;
        Ok(())
    }

    fn compare_warm_continuation(
        &mut self,
        states: &mut WarmPrefillStates<B>,
        tokens: usize,
    ) -> Result<(Vec<u32>, Vec<u32>, PrefillBitwiseComparison), RuntimeError> {
        let mut sequential_row = vec![0.0_f32; self.model.config.vocab_size];
        let mut subject_row = vec![0.0_f32; self.model.config.vocab_size];
        let mut sequential_tokens = Vec::with_capacity(tokens);
        let mut subject_tokens = Vec::with_capacity(tokens);
        let mut compared = PrefillBitwiseComparison::empty();
        for step in 0..tokens {
            let (sequential_token, subject_token, row_comparison) =
                self.compare_warm_continuation_row(states, &mut sequential_row, &mut subject_row)?;
            compared.add(row_comparison)?;
            sequential_tokens.push(sequential_token);
            subject_tokens.push(subject_token);
            if step + 1 < tokens {
                self.advance_warm_continuation(states, sequential_token, subject_token)?;
            }
        }
        self.backend.synchronize()?;
        Ok((sequential_tokens, subject_tokens, compared))
    }

    fn compare_warm_continuation_row(
        &mut self,
        states: &mut WarmPrefillStates<B>,
        sequential_row: &mut [f32],
        subject_row: &mut [f32],
    ) -> Result<(u32, u32, PrefillBitwiseComparison), RuntimeError> {
        self.backend
            .read_f32(&states.sequential_activations.logits, sequential_row)?;
        self.backend
            .read_f32(&states.subject_activations.logits, subject_row)?;
        let comparison = compare_f32_bits(sequential_row, subject_row)?;
        let sequential_token = greedy_token(sequential_row)?;
        let subject_token = greedy_token(subject_row)?;
        Ok((sequential_token, subject_token, comparison))
    }

    fn advance_warm_continuation(
        &mut self,
        states: &mut WarmPrefillStates<B>,
        sequential_token: u32,
        subject_token: u32,
    ) -> Result<(), RuntimeError> {
        self.backend.write_u32(
            &mut states.sequential_activations.sampled,
            &[sequential_token],
        )?;
        let sequential_shape = states.sequential_state.shape;
        self.forward(
            &mut states.sequential_state,
            &mut states.sequential_activations,
            sequential_shape,
        )?;
        self.backend
            .write_u32(&mut states.subject_activations.sampled, &[subject_token])?;
        let subject_shape = states.subject_state.shape;
        self.forward(
            &mut states.subject_state,
            &mut states.subject_activations,
            subject_shape,
        )?;
        Ok(())
    }

    fn compare_warm_kv_states(
        &mut self,
        states: &WarmPrefillStates<B>,
        attention_shape: AttentionShape,
        positions: usize,
    ) -> Result<PrefillBitwiseComparison, RuntimeError> {
        self.backend.synchronize()?;
        let sequential =
            self.read_prefill_kv(&states.sequential_state, attention_shape, positions)?;
        let subject = self.read_prefill_kv(&states.subject_state, attention_shape, positions)?;
        compare_prefill_kv_bits(&sequential, &subject)
    }

    fn validate_prefill_characterization(
        &self,
        prompt_tokens: &[u32],
        continuation_tokens: usize,
    ) -> Result<AttentionShape, RuntimeError> {
        if prompt_tokens.is_empty() {
            return Err(RuntimeError::EmptyPrompt);
        }
        if continuation_tokens == 0 {
            return Err(RuntimeError::ZeroGeneration);
        }
        if self.backend.prefill_method() == PrefillMethod::SequentialDecode {
            return Err(BackendError::operation(
                "characterize chunked prefill",
                "the backend selects sequential decode prefill",
            )
            .into());
        }
        let requested_context = prompt_tokens
            .len()
            .checked_add(continuation_tokens.saturating_sub(1))
            .ok_or(RuntimeError::SizeOverflow)?;
        if requested_context > self.model.config.context_length {
            return Err(RuntimeError::ContextCapacity {
                requested: requested_context,
                capacity: self.model.config.context_length,
            });
        }
        let context_bucket = decode_graph_bucket(requested_context)?;
        AttentionShape::new(
            self.model.config.n_head,
            self.model.config.n_head_kv,
            self.model.config.head_dim,
            context_bucket,
        )
        .map_err(Into::into)
    }

    fn run_sequential_characterization(
        &mut self,
        prompt_tokens: &[u32],
        continuation_tokens: usize,
        attention_shape: AttentionShape,
    ) -> Result<(PrefillKvSnapshot, Vec<u32>), RuntimeError> {
        let mut state = KvState::new(
            &mut self.backend,
            self.model.config.n_layer,
            attention_shape,
            KvCacheDtype::F16,
        )?;
        let mut activations = Activations::new(&mut self.backend, &self.model.config)?;
        for token in prompt_tokens.iter().copied() {
            self.backend.write_u32(&mut activations.sampled, &[token])?;
            self.forward(&mut state, &mut activations, attention_shape)?;
        }
        self.backend.synchronize()?;
        let kv = self.read_prefill_kv(&state, attention_shape, prompt_tokens.len())?;
        let tokens = self.greedy_continuation(
            &mut state,
            &mut activations,
            attention_shape,
            continuation_tokens,
        )?;
        Ok((kv, tokens))
    }

    fn run_chunked_characterization(
        &mut self,
        prompt_tokens: &[u32],
        continuation_tokens: usize,
        attention_shape: AttentionShape,
        prepared: &mut PreparedPrefill<B>,
    ) -> Result<(PrefillKvSnapshot, Vec<u32>), RuntimeError> {
        let mut state = KvState::new(
            &mut self.backend,
            self.model.config.n_layer,
            attention_shape,
            KvCacheDtype::F16,
        )?;
        let mut activations = Activations::new(&mut self.backend, &self.model.config)?;
        self.run_prompt_prefill(
            prompt_tokens,
            &mut state,
            &mut activations,
            attention_shape,
            prepared,
            || false,
        )?;
        self.backend.synchronize()?;
        let kv = self.read_prefill_kv(&state, attention_shape, prompt_tokens.len())?;
        let tokens = self.greedy_continuation(
            &mut state,
            &mut activations,
            attention_shape,
            continuation_tokens,
        )?;
        Ok((kv, tokens))
    }

    /// Compares one verifier pass with consecutive one-position decode passes.
    pub fn characterize_verify(
        &mut self,
        prompt_tokens: &[u32],
        verify_tokens: &[u32],
        kv_cache_dtype: KvCacheDtype,
    ) -> Result<VerifyCharacterization, RuntimeError> {
        self.require_dense_operation("verifier characterization")?;
        let attention_shape =
            self.validate_verify_characterization(prompt_tokens, verify_tokens)?;
        let sequential = self.run_sequential_verify_characterization(
            prompt_tokens,
            verify_tokens,
            attention_shape,
            kv_cache_dtype,
        )?;
        let verifier = self.run_batched_verify_characterization(
            prompt_tokens,
            verify_tokens,
            attention_shape,
            kv_cache_dtype,
        )?;
        let mismatching_floats = sequential
            .iter()
            .zip(&verifier)
            .filter(|(left, right)| left.to_bits() != right.to_bits())
            .count();
        Ok(VerifyCharacterization {
            positions: verify_tokens.len(),
            compared_floats: sequential.len(),
            mismatching_floats,
        })
    }

    fn require_dense_operation(&self, operation: &'static str) -> Result<(), RuntimeError> {
        if self.model.weights.hybrid_layers().is_some() {
            Err(RuntimeError::HybridExecutionUnsupported(operation))
        } else {
            Ok(())
        }
    }

    fn validate_verify_characterization(
        &self,
        prompt_tokens: &[u32],
        verify_tokens: &[u32],
    ) -> Result<AttentionShape, RuntimeError> {
        if prompt_tokens.is_empty() || verify_tokens.is_empty() {
            return Err(RuntimeError::EmptyPrompt);
        }
        if !self.backend.verify_supported() {
            return Err(BackendError::operation(
                "characterize verifier",
                "the backend does not support batched verification",
            )
            .into());
        }
        if verify_tokens.len() > 8 {
            return Err(BackendError::operation(
                "characterize verifier",
                "verifier width exceeds eight positions",
            )
            .into());
        }
        let context = prompt_tokens
            .len()
            .checked_add(verify_tokens.len())
            .ok_or(RuntimeError::SizeOverflow)?;
        if context > self.model.config.context_length {
            return Err(RuntimeError::ContextCapacity {
                requested: context,
                capacity: self.model.config.context_length,
            });
        }
        AttentionShape::new(
            self.model.config.n_head,
            self.model.config.n_head_kv,
            self.model.config.head_dim,
            decode_graph_bucket(context).map_err(RuntimeError::from)?,
        )
        .map_err(Into::into)
    }

    fn run_sequential_verify_characterization(
        &mut self,
        prompt_tokens: &[u32],
        verify_tokens: &[u32],
        attention_shape: AttentionShape,
        kv_cache_dtype: KvCacheDtype,
    ) -> Result<Vec<f32>, RuntimeError> {
        let mut sequential = Vec::with_capacity(
            verify_tokens
                .len()
                .checked_mul(self.model.config.vocab_size)
                .ok_or(RuntimeError::SizeOverflow)?,
        );
        let mut state = KvState::new(
            &mut self.backend,
            self.model.config.n_layer,
            attention_shape,
            kv_cache_dtype,
        )?;
        let mut activations = Activations::new(&mut self.backend, &self.model.config)?;
        self.replay_verify_prompt(prompt_tokens, &mut state, &mut activations, attention_shape)?;
        let mut row = vec![0.0; self.model.config.vocab_size];
        self.collect_sequential_verify(
            verify_tokens,
            &mut state,
            &mut activations,
            attention_shape,
            &mut row,
            &mut sequential,
        )?;
        Ok(sequential)
    }

    fn replay_verify_prompt(
        &mut self,
        prompt_tokens: &[u32],
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
    ) -> Result<(), RuntimeError> {
        for token in prompt_tokens.iter().copied() {
            self.backend.write_u32(&mut activations.sampled, &[token])?;
            self.forward(state, activations, attention_shape)?;
        }
        Ok(())
    }

    fn collect_sequential_verify(
        &mut self,
        verify_tokens: &[u32],
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        row: &mut [f32],
        sequential: &mut Vec<f32>,
    ) -> Result<(), RuntimeError> {
        for token in verify_tokens.iter().copied() {
            self.backend.write_u32(&mut activations.sampled, &[token])?;
            self.forward(state, activations, attention_shape)?;
            self.backend.read_f32(&activations.logits, row)?;
            sequential.extend_from_slice(row);
        }
        Ok(())
    }

    fn run_batched_verify_characterization(
        &mut self,
        prompt_tokens: &[u32],
        verify_tokens: &[u32],
        attention_shape: AttentionShape,
        kv_cache_dtype: KvCacheDtype,
    ) -> Result<Vec<f32>, RuntimeError> {
        let mut state = KvState::new(
            &mut self.backend,
            self.model.config.n_layer,
            attention_shape,
            kv_cache_dtype,
        )?;
        let mut activations = Activations::new(&mut self.backend, &self.model.config)?;
        for token in prompt_tokens.iter().copied() {
            self.backend.write_u32(&mut activations.sampled, &[token])?;
            self.forward(&mut state, &mut activations, attention_shape)?;
        }
        let mut verify =
            VerifyActivations::new(&mut self.backend, &self.model.config, verify_tokens.len())?;
        self.forward_verify(&mut state, &mut verify, attention_shape, verify_tokens)?;
        self.backend
            .read_f32(&verify.logits, &mut verify.host_logits)?;
        Ok(verify.host_logits)
    }

    fn read_prefill_kv(
        &mut self,
        state: &KvState<B>,
        _shape: AttentionShape,
        positions: usize,
    ) -> Result<PrefillKvSnapshot, RuntimeError> {
        let snapshot = state.snapshot(&mut self.backend)?;
        let layer_count = self.model.config.n_layer;
        let row_elements = self
            .model
            .config
            .n_head_kv
            .checked_mul(self.model.config.head_dim)
            .ok_or(RuntimeError::SizeOverflow)?;
        let valid_elements = row_elements
            .checked_mul(positions)
            .ok_or(RuntimeError::SizeOverflow)?;
        let mut layers = Vec::with_capacity(layer_count);
        for layer_index in 0..layer_count {
            layers.push(self.read_prefill_kv_layer(
                &snapshot,
                layer_index,
                positions,
                valid_elements,
            )?);
        }
        Ok(PrefillKvSnapshot { layers })
    }

    fn read_prefill_kv_layer(
        &self,
        snapshot: &KvSnapshot,
        layer_index: usize,
        positions: usize,
        valid_elements: usize,
    ) -> Result<PrefillKvLayerSnapshot, RuntimeError> {
        let mut key = vec![0_u16; valid_elements];
        let mut value = vec![0_u16; valid_elements];
        let mut covered = vec![false; positions];
        for segment in &snapshot.segments {
            self.read_prefill_kv_segment(
                segment,
                layer_index,
                positions,
                &mut key,
                &mut value,
                &mut covered,
            )?;
        }
        if covered.iter().any(|covered| !covered) {
            return Err(BackendError::operation(
                "read prefill KV snapshot",
                "the snapshot does not cover the requested positions",
            )
            .into());
        }
        Ok(PrefillKvLayerSnapshot { key, value })
    }

    fn read_prefill_kv_segment(
        &self,
        segment: &crate::kv::KvSnapshotSegment,
        layer_index: usize,
        positions: usize,
        key: &mut [u16],
        value: &mut [u16],
        covered: &mut [bool],
    ) -> Result<(), RuntimeError> {
        let key_cache = f16_snapshot_values(&segment.layers[layer_index].0)?;
        let value_cache = f16_snapshot_values(&segment.layers[layer_index].1)?;
        let local_tokens = segment.committed_tokens.min(
            positions
                .checked_sub(segment.logical_start)
                .unwrap_or_default(),
        );
        if local_tokens == 0 {
            return Ok(());
        }
        let head_dim = self.model.config.head_dim;
        for head in 0..self.model.config.n_head_kv {
            copy_prefill_kv_values(
                &key_cache,
                PrefillKvCopyLayout {
                    head,
                    capacity_tokens: segment.capacity_tokens.get(),
                    logical_start: segment.logical_start,
                    tokens: local_tokens,
                    positions,
                    head_dim,
                },
                key,
                covered,
                head == 0,
            )?;
            copy_prefill_kv_values(
                &value_cache,
                PrefillKvCopyLayout {
                    head,
                    capacity_tokens: segment.capacity_tokens.get(),
                    logical_start: segment.logical_start,
                    tokens: local_tokens,
                    positions,
                    head_dim,
                },
                value,
                covered,
                false,
            )?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PrefillKvCopyLayout {
    pub(super) head: usize,
    pub(super) capacity_tokens: usize,
    pub(super) logical_start: usize,
    pub(super) tokens: usize,
    pub(super) positions: usize,
    pub(super) head_dim: usize,
}

pub(super) fn copy_prefill_kv_values(
    source: &[u16],
    layout: PrefillKvCopyLayout,
    destination: &mut [u16],
    covered: &mut [bool],
    mark_coverage: bool,
) -> Result<(), RuntimeError> {
    for local in 0..layout.tokens {
        copy_prefill_kv_row(source, layout, local, destination)?;
        if mark_coverage {
            let covered_position = covered
                .get_mut(
                    layout
                        .logical_start
                        .checked_add(local)
                        .ok_or(RuntimeError::SizeOverflow)?,
                )
                .ok_or(RuntimeError::SizeOverflow)?;
            if *covered_position {
                return Err(BackendError::operation(
                    "read prefill KV snapshot",
                    "the snapshot contains overlapping positions",
                )
                .into());
            }
            *covered_position = true;
        }
    }
    Ok(())
}

fn copy_prefill_kv_row(
    source: &[u16],
    layout: PrefillKvCopyLayout,
    local: usize,
    destination: &mut [u16],
) -> Result<(), RuntimeError> {
    let (source_start, source_end, destination_start, destination_end) =
        prefill_kv_row_offsets(layout, local)?;
    let source_row = source.get(source_start..source_end).ok_or_else(|| {
        BackendError::operation("read prefill KV snapshot", "source row is missing")
    })?;
    let destination_row = destination
        .get_mut(destination_start..destination_end)
        .ok_or_else(|| {
            BackendError::operation("read prefill KV snapshot", "destination row is missing")
        })?;
    destination_row.copy_from_slice(source_row);
    Ok(())
}

fn prefill_kv_row_offsets(
    layout: PrefillKvCopyLayout,
    local: usize,
) -> Result<(usize, usize, usize, usize), RuntimeError> {
    let (source_start, source_end) = prefill_kv_source_offsets(layout, local)?;
    let (destination_start, destination_end) = prefill_kv_destination_offsets(layout, local)?;
    Ok((source_start, source_end, destination_start, destination_end))
}

fn prefill_kv_source_offsets(
    layout: PrefillKvCopyLayout,
    local: usize,
) -> Result<(usize, usize), RuntimeError> {
    let source_head = checked_size_mul(
        checked_size_mul(layout.head, layout.capacity_tokens)?,
        layout.head_dim,
    )?;
    let source_start = checked_size_add(source_head, checked_size_mul(local, layout.head_dim)?)?;
    let source_end = checked_size_add(source_start, layout.head_dim)?;
    Ok((source_start, source_end))
}

fn prefill_kv_destination_offsets(
    layout: PrefillKvCopyLayout,
    local: usize,
) -> Result<(usize, usize), RuntimeError> {
    let destination_head = checked_size_mul(
        checked_size_mul(layout.head, layout.positions)?,
        layout.head_dim,
    )?;
    let position = checked_size_add(layout.logical_start, local)?;
    let destination_start = checked_size_add(
        destination_head,
        checked_size_mul(position, layout.head_dim)?,
    )?;
    let destination_end = checked_size_add(destination_start, layout.head_dim)?;
    Ok((destination_start, destination_end))
}

fn checked_size_add(left: usize, right: usize) -> Result<usize, RuntimeError> {
    left.checked_add(right).ok_or(RuntimeError::SizeOverflow)
}

fn checked_size_mul(left: usize, right: usize) -> Result<usize, RuntimeError> {
    left.checked_mul(right).ok_or(RuntimeError::SizeOverflow)
}

fn f16_snapshot_values(snapshot: &BufferSnapshot) -> Result<Vec<u16>, RuntimeError> {
    if snapshot.layout().storage() != crate::BufferStorage::F16 {
        return Err(BackendError::operation(
            "read prefill KV snapshot",
            "the KV snapshot is not f16",
        )
        .into());
    }
    snapshot
        .bytes()
        .chunks_exact(2)
        .map(|bytes| {
            let pair = [bytes[0], bytes[1]];
            Ok(u16::from_le_bytes(pair))
        })
        .collect()
}

#[derive(Debug)]
struct PrefillKvSnapshot {
    layers: Vec<PrefillKvLayerSnapshot>,
}

#[derive(Debug)]
struct PrefillKvLayerSnapshot {
    key: Vec<u16>,
    value: Vec<u16>,
}

fn compare_prefill_kv(
    sequential: &PrefillKvSnapshot,
    chunked: &PrefillKvSnapshot,
) -> Vec<PrefillKvLayerError> {
    sequential
        .layers
        .iter()
        .zip(&chunked.layers)
        .enumerate()
        .map(|(layer, (sequential, chunked))| {
            let (key_max_abs, key_max_rel) = half_error(&sequential.key, &chunked.key);
            let (value_max_abs, value_max_rel) = half_error(&sequential.value, &chunked.value);
            PrefillKvLayerError {
                layer,
                key_max_abs,
                key_max_rel,
                value_max_abs,
                value_max_rel,
            }
        })
        .collect()
}

fn compare_prefill_kv_bits(
    sequential: &PrefillKvSnapshot,
    chunked: &PrefillKvSnapshot,
) -> Result<PrefillBitwiseComparison, RuntimeError> {
    if sequential.layers.len() != chunked.layers.len() {
        return Err(BackendError::operation(
            "compare warm prefill KV",
            "the two snapshots have different layer counts",
        )
        .into());
    }
    let mut compared = PrefillBitwiseComparison::empty();
    for (sequential, chunked) in sequential.layers.iter().zip(&chunked.layers) {
        compared.add(compare_u16_bits(&sequential.key, &chunked.key)?)?;
        compared.add(compare_u16_bits(&sequential.value, &chunked.value)?)?;
    }
    Ok(compared)
}

fn compare_u16_bits(left: &[u16], right: &[u16]) -> Result<PrefillBitwiseComparison, RuntimeError> {
    if left.len() != right.len() {
        return Err(BackendError::SizeMismatch {
            name: "warm prefill KV values",
            expected: left.len(),
            actual: right.len(),
        }
        .into());
    }
    Ok(PrefillBitwiseComparison {
        compared: left.len(),
        mismatching: left
            .iter()
            .zip(right)
            .filter(|(left, right)| left != right)
            .count(),
    })
}

fn compare_f32_bits(left: &[f32], right: &[f32]) -> Result<PrefillBitwiseComparison, RuntimeError> {
    if left.len() != right.len() {
        return Err(BackendError::SizeMismatch {
            name: "warm prefill logits",
            expected: left.len(),
            actual: right.len(),
        }
        .into());
    }
    ensure_finite_warm_logits(left)?;
    ensure_finite_warm_logits(right)?;
    Ok(PrefillBitwiseComparison {
        compared: left.len(),
        mismatching: left
            .iter()
            .zip(right)
            .filter(|(left, right)| left.to_bits() != right.to_bits())
            .count(),
    })
}

fn ensure_finite_warm_logits(values: &[f32]) -> Result<(), RuntimeError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(BackendError::operation(
            "compare warm prefill logits",
            "the logits contain a non-finite value",
        )
        .into());
    }
    Ok(())
}

fn greedy_token(logits: &[f32]) -> Result<u32, RuntimeError> {
    let token = crate::argmax(logits).ok_or_else(|| {
        BackendError::operation(
            "characterize warm prefill",
            "continued logits contain no finite value",
        )
    })?;
    u32::try_from(token).map_err(|_| RuntimeError::SizeOverflow)
}

fn half_error(sequential: &[u16], chunked: &[u16]) -> (f32, f32) {
    sequential
        .iter()
        .zip(chunked)
        .fold((0.0_f32, 0.0_f32), |(max_abs, max_rel), (left, right)| {
            let left = half::f16::from_bits(*left).to_f32();
            let right = half::f16::from_bits(*right).to_f32();
            let absolute = (left - right).abs();
            let relative = absolute / left.abs().max(1e-6);
            (max_abs.max(absolute), max_rel.max(relative))
        })
}
