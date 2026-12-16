//! Runs bounded generation quanta against retained runtime sessions.

use std::collections::BTreeMap;
use std::error::Error;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use thiserror::Error;

use crate::backend::Backend;
use crate::runtime::{
    GenerateOptions, GeneratedToken, GenerationOutputContext, GenerationSession, PendingPrefill,
    PrefillProgress, ReadyPrefill, Runtime, RuntimeError,
};
use crate::scheduler::{
    Dispatch, DispatchKind, RequestId, RequestStatus, SessionMemoryReservation,
};
use crate::service::{PrefillTiming, QuantumExecutor, QuantumOutput};
use crate::StopTokenSet;

/// The input and cancellation state for one scheduled generation.
#[derive(Clone, Debug)]
pub struct ScheduledGenerationRequest {
    /// Prompt tokens at admission.
    pub prompt_tokens: Vec<u32>,
    /// `max_tokens` is the total request limit, not the per-quantum bound.
    pub options: GenerateOptions,
    cancelled: Arc<AtomicBool>,
}

impl ScheduledGenerationRequest {
    pub fn new(prompt_tokens: Vec<u32>, options: GenerateOptions) -> Self {
        Self {
            prompt_tokens,
            options,
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Requests cancellation at the next runtime callback or quantum boundary.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Returns true after any clone requests cancellation.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// The output of one bounded call to a pausable generation driver.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GenerationQuantum {
    /// Token identifiers in emission order.
    pub tokens: Vec<u32>,
    /// Exact byte pieces reported by the tokenizer callback.
    pub pieces: Vec<Vec<u8>>,
    /// True when the uncancelled call emitted EOS or stopped before the bound.
    pub eos: bool,
    pub cancelled: bool,
}

/// Runs retained generation state for one bounded token quantum.
pub trait PausableGenerationDriver {
    type Session;
    type PendingPrefill;
    type ReadyPrefill;
    type Error: Error + Send + Sync + 'static;

    /// Creates empty retained state after admission succeeds.
    fn start_session(&mut self) -> Self::Session {
        self.start_session_with_reservation(None)
    }

    /// Creates retained state under the admitted session's memory reservation.
    fn start_session_with_reservation(
        &mut self,
        reservation: Option<SessionMemoryReservation>,
    ) -> Self::Session;

    /// Starts prompt evaluation without modifying the target session.
    fn begin_prefill(
        &mut self,
        session: &mut Self::Session,
        transcript: &[u32],
        options: GenerateOptions,
    ) -> Result<Self::PendingPrefill, Self::Error>;

    /// Advances prompt evaluation by at most one scheduler prefill budget.
    fn advance_prefill(
        &mut self,
        pending: Self::PendingPrefill,
        budget: NonZeroUsize,
        cancelled: &AtomicBool,
    ) -> Result<DriverPrefillProgress<Self::PendingPrefill, Self::ReadyPrefill>, Self::Error>;

    /// Commits ready prompt state to the target session.
    fn finish_prefill(
        &mut self,
        ready: Self::ReadyPrefill,
        session: &mut Self::Session,
    ) -> Result<(), Self::Error>;

    /// Generates at most `options.max_tokens` tokens from the transcript.
    fn generate_quantum(
        &mut self,
        session: &mut Self::Session,
        transcript: &[u32],
        options: GenerateOptions,
        output_context: &GenerationOutputContext,
        cancelled: &AtomicBool,
    ) -> Result<GenerationQuantum, Self::Error>;

    /// Releases or invalidates retained state after a terminal status.
    fn finish_session(
        &mut self,
        session: &mut Self::Session,
        status: RequestStatus,
    ) -> Result<(), Self::Error>;
}

/// Reports one bounded prompt advance from a pausable generation driver.
pub enum DriverPrefillProgress<P, R> {
    Pending { pending: P, processed_tokens: usize },
    Ready { ready: R, processed_tokens: usize },
    Cancelled { processed_tokens: usize },
}

pub(crate) fn runtime_prefill_progress<B: Backend>(
    progress: PrefillProgress<B>,
    before: usize,
) -> DriverPrefillProgress<PendingPrefill<B>, ReadyPrefill<B>> {
    match progress {
        PrefillProgress::Pending(pending) => DriverPrefillProgress::Pending {
            processed_tokens: pending.processed_tokens().saturating_sub(before),
            pending,
        },
        PrefillProgress::Ready(ready) => DriverPrefillProgress::Ready {
            processed_tokens: ready.processed_tokens().saturating_sub(before),
            ready,
        },
        PrefillProgress::Cancelled(cancelled) => DriverPrefillProgress::Cancelled {
            processed_tokens: cancelled.processed_tokens().saturating_sub(before),
        },
    }
}

/// Adapts `Runtime` retained sessions to bounded generation calls.
pub struct LeoneRuntimeDriver<B: Backend> {
    runtime: Runtime<B>,
    stop_tokens: StopTokenSet,
}

impl<B: Backend> LeoneRuntimeDriver<B> {
    /// Wraps a loaded runtime and records its model stop-token policy.
    pub fn new(runtime: Runtime<B>) -> Self {
        let stop_tokens = runtime.model().stop_tokens();
        Self {
            runtime,
            stop_tokens,
        }
    }

    pub const fn runtime(&self) -> &Runtime<B> {
        &self.runtime
    }

    pub const fn runtime_mut(&mut self) -> &mut Runtime<B> {
        &mut self.runtime
    }

    pub fn into_runtime(self) -> Runtime<B> {
        self.runtime
    }
}

/// An invariant failure or runtime error during scheduled execution.
#[derive(Debug, Error)]
pub enum LeoneRuntimeDriverError {
    #[error("runtime token callback disagreed with the generation result")]
    CallbackMismatch,
    #[error(transparent)]
    Runtime(#[from] RuntimeError),
}

impl<B: Backend> PausableGenerationDriver for LeoneRuntimeDriver<B> {
    type Session = GenerationSession<B>;
    type PendingPrefill = PendingPrefill<B>;
    type ReadyPrefill = ReadyPrefill<B>;
    type Error = LeoneRuntimeDriverError;

    fn start_session_with_reservation(
        &mut self,
        reservation: Option<SessionMemoryReservation>,
    ) -> Self::Session {
        let mut session = GenerationSession::new();
        if let Some(reservation) = reservation {
            session.bind_memory_reservation(reservation);
        }
        session
    }

    fn begin_prefill(
        &mut self,
        session: &mut Self::Session,
        transcript: &[u32],
        options: GenerateOptions,
    ) -> Result<Self::PendingPrefill, Self::Error> {
        self.runtime
            .begin_prefill(session, transcript, options)
            .map_err(Into::into)
    }

    fn advance_prefill(
        &mut self,
        pending: Self::PendingPrefill,
        budget: NonZeroUsize,
        cancelled: &AtomicBool,
    ) -> Result<DriverPrefillProgress<Self::PendingPrefill, Self::ReadyPrefill>, Self::Error> {
        let before = pending.processed_tokens();
        let progress = self
            .runtime
            .advance_prefill(pending, budget, || cancelled.load(Ordering::Acquire))
            .map_err(LeoneRuntimeDriverError::from)?;
        Ok(runtime_prefill_progress(progress, before))
    }

    fn finish_prefill(
        &mut self,
        ready: Self::ReadyPrefill,
        session: &mut Self::Session,
    ) -> Result<(), Self::Error> {
        self.runtime
            .finish_prefill(ready, session)
            .map_err(Into::into)
    }

    fn generate_quantum(
        &mut self,
        session: &mut Self::Session,
        transcript: &[u32],
        options: GenerateOptions,
        output_context: &GenerationOutputContext,
        cancelled: &AtomicBool,
    ) -> Result<GenerationQuantum, Self::Error> {
        let token_budget = options.max_tokens;
        let mut callback_tokens = Vec::with_capacity(token_budget);
        let mut pieces = Vec::with_capacity(token_budget);
        let result = self.runtime.generate_session_tokens_with_output_context(
            session,
            transcript,
            options,
            output_context,
            |token: &GeneratedToken| {
                callback_tokens.push(token.id);
                pieces.push(token.bytes.clone());
                Ok(())
            },
            || cancelled.load(Ordering::Acquire),
            || false,
        )?;
        if callback_tokens != result.tokens {
            return Err(LeoneRuntimeDriverError::CallbackMismatch);
        }

        let was_cancelled = result.stats.cancelled || cancelled.load(Ordering::Acquire);
        Ok(GenerationQuantum {
            eos: quantum_finished(
                &result.tokens,
                token_budget,
                was_cancelled,
                self.stop_tokens,
            ),
            tokens: result.tokens,
            pieces,
            cancelled: was_cancelled,
        })
    }

    fn finish_session(
        &mut self,
        session: &mut Self::Session,
        status: RequestStatus,
    ) -> Result<(), Self::Error> {
        // Finished sessions may retain KV. Other terminal statuses drop it.
        if status != RequestStatus::Finished {
            self.runtime.discard_session(session)?;
        }
        Ok(())
    }
}

fn quantum_finished(
    tokens: &[u32],
    token_budget: usize,
    cancelled: bool,
    stop_tokens: StopTokenSet,
) -> bool {
    !cancelled
        && (tokens
            .last()
            .is_some_and(|token| stop_tokens.contains(*token))
            || tokens.len() < token_budget)
}

struct RequestState<S, P> {
    session: S,
    pending_prefill: Option<P>,
    prefill_timing: PrefillTiming,
    transcript: Vec<u32>,
    options: GenerateOptions,
    output_context: GenerationOutputContext,
    remaining_tokens: usize,
    emitted_tokens: Vec<u32>,
    emitted_pieces: Vec<Vec<u8>>,
    cancelled: Arc<AtomicBool>,
}

/// The exact terminal transcript retained for a scheduled request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedGeneration {
    pub status: RequestStatus,
    /// Token identifiers in emission order.
    pub tokens: Vec<u32>,
    /// Exact byte pieces in emission order.
    pub pieces: Vec<Vec<u8>>,
}

/// Executes scheduler selections with one retained session per admitted request.
pub struct RuntimeQuantumExecutor<D: PausableGenerationDriver> {
    driver: D,
    active: BTreeMap<RequestId, RequestState<D::Session, D::PendingPrefill>>,
    completed: BTreeMap<RequestId, CompletedGeneration>,
}

impl<D: PausableGenerationDriver> RuntimeQuantumExecutor<D> {
    pub fn new(driver: D) -> Self {
        Self {
            driver,
            active: BTreeMap::new(),
            completed: BTreeMap::new(),
        }
    }

    pub const fn driver(&self) -> &D {
        &self.driver
    }

    /// Returns the exact terminal transcript for a request.
    pub fn completed(&self, request_id: RequestId) -> Option<&CompletedGeneration> {
        self.completed.get(&request_id)
    }

    /// Returns the number of admitted requests with retained state.
    pub fn active_len(&self) -> usize {
        self.active.len()
    }

    fn execute_prefill(
        &mut self,
        dispatch: &Dispatch,
    ) -> Result<QuantumOutput, RuntimeQuantumExecutorError> {
        let started = Instant::now();
        let budget =
            NonZeroUsize::new(usize::try_from(dispatch.token_budget).expect("u32 fits usize"))
                .ok_or(RuntimeQuantumExecutorError::ZeroPrefillBudget)?;
        let state = self.active.get_mut(&dispatch.request_id).ok_or(
            RuntimeQuantumExecutorError::UnknownRequest(dispatch.request_id.0),
        )?;
        let pending = match state.pending_prefill.take() {
            Some(pending) => pending,
            None => self
                .driver
                .begin_prefill(&mut state.session, &state.transcript, state.options.clone())
                .map_err(|error| RuntimeQuantumExecutorError::Driver(Box::new(error)))?,
        };
        let progress = self
            .driver
            .advance_prefill(pending, budget, &state.cancelled)
            .map_err(|error| RuntimeQuantumExecutorError::Driver(Box::new(error)))?;
        let output = Self::finish_prefill_progress(&mut self.driver, state, progress)?;
        let elapsed_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        state.prefill_timing = PrefillTiming::Measured(elapsed_ns);
        Ok(output)
    }

    fn finish_prefill_progress(
        driver: &mut D,
        state: &mut RequestState<D::Session, D::PendingPrefill>,
        progress: DriverPrefillProgress<D::PendingPrefill, D::ReadyPrefill>,
    ) -> Result<QuantumOutput, RuntimeQuantumExecutorError> {
        match progress {
            DriverPrefillProgress::Pending {
                pending,
                processed_tokens,
            } => {
                state.pending_prefill = Some(pending);
                Ok(QuantumOutput::prefill(
                    u32::try_from(processed_tokens).unwrap_or(u32::MAX),
                    false,
                    false,
                ))
            }
            DriverPrefillProgress::Ready {
                ready,
                processed_tokens,
            } => {
                driver
                    .finish_prefill(ready, &mut state.session)
                    .map_err(|error| RuntimeQuantumExecutorError::Driver(Box::new(error)))?;
                Ok(QuantumOutput::prefill(
                    u32::try_from(processed_tokens).unwrap_or(u32::MAX),
                    true,
                    false,
                ))
            }
            DriverPrefillProgress::Cancelled { processed_tokens } => Ok(QuantumOutput::prefill(
                u32::try_from(processed_tokens).unwrap_or(u32::MAX),
                false,
                true,
            )),
        }
    }
}

/// An invariant or driver failure during scheduled generation.
#[derive(Debug, Error)]
pub enum RuntimeQuantumExecutorError {
    #[error("executor state already exists for request {0}")]
    DuplicateRequest(u64),
    #[error("executor state does not exist for request {0}")]
    UnknownRequest(u64),
    #[error("driver emitted {emitted} tokens for a {budget}-token quantum")]
    QuantumOverflow { budget: usize, emitted: usize },
    #[error("decode cannot run while prompt prefill is pending")]
    PrefillPending,
    #[error("prefill dispatch has a zero-token budget")]
    ZeroPrefillBudget,
    #[error("generation driver failed: {0}")]
    Driver(#[source] Box<dyn Error + Send + Sync>),
}

impl<D: PausableGenerationDriver> QuantumExecutor for RuntimeQuantumExecutor<D> {
    type Request = ScheduledGenerationRequest;
    type Error = RuntimeQuantumExecutorError;

    fn begin(&mut self, request_id: RequestId, request: &Self::Request) -> Result<(), Self::Error> {
        self.begin_with_reservation(request_id, request, None)
    }

    fn begin_with_reservation(
        &mut self,
        request_id: RequestId,
        request: &Self::Request,
        reservation: Option<SessionMemoryReservation>,
    ) -> Result<(), Self::Error> {
        if self.active.contains_key(&request_id) {
            return Err(RuntimeQuantumExecutorError::DuplicateRequest(request_id.0));
        }
        self.completed.remove(&request_id);
        let session = self
            .driver
            .start_session_with_reservation(reservation.clone());
        self.active.insert(
            request_id,
            RequestState {
                session,
                pending_prefill: None,
                prefill_timing: PrefillTiming::NotMeasured,
                transcript: request.prompt_tokens.clone(),
                options: request.options.clone(),
                output_context: GenerationOutputContext::new(
                    request.prompt_tokens.len(),
                    request.options.output_constraint,
                ),
                remaining_tokens: request.options.max_tokens,
                emitted_tokens: Vec::with_capacity(request.options.max_tokens),
                emitted_pieces: Vec::with_capacity(request.options.max_tokens),
                cancelled: Arc::clone(&request.cancelled),
            },
        );
        Ok(())
    }

    fn execute(
        &mut self,
        request_id: RequestId,
        token_budget: u32,
    ) -> Result<QuantumOutput, Self::Error> {
        let state = self
            .active
            .get_mut(&request_id)
            .ok_or(RuntimeQuantumExecutorError::UnknownRequest(request_id.0))?;
        if state.pending_prefill.is_some() {
            return Err(RuntimeQuantumExecutorError::PrefillPending);
        }
        // The scheduler quantum cannot exceed the remaining request limit.
        let budget = usize::try_from(token_budget)
            .expect("u32 fits usize")
            .min(state.remaining_tokens);
        let mut options = state.options.clone();
        options.max_tokens = budget;
        let quantum = self
            .driver
            .generate_quantum(
                &mut state.session,
                &state.transcript,
                options,
                &state.output_context,
                &state.cancelled,
            )
            .map_err(|error| RuntimeQuantumExecutorError::Driver(Box::new(error)))?;
        if quantum.tokens.len() > budget {
            return Err(RuntimeQuantumExecutorError::QuantumOverflow {
                budget,
                emitted: quantum.tokens.len(),
            });
        }

        state.remaining_tokens -= quantum.tokens.len();
        state.transcript.extend_from_slice(&quantum.tokens);
        state.emitted_tokens.extend_from_slice(&quantum.tokens);
        state.emitted_pieces.extend(quantum.pieces);
        // Remaining == 0 ends the request even if the model did not emit EOS.
        Ok(QuantumOutput {
            tokens: quantum.tokens,
            eos: quantum.eos || state.remaining_tokens == 0,
            cancelled: quantum.cancelled,
            prefill: None,
        })
    }

    fn execute_dispatch(&mut self, dispatch: &Dispatch) -> Result<QuantumOutput, Self::Error> {
        match dispatch.kind {
            DispatchKind::Prefill => self.execute_prefill(dispatch),
            DispatchKind::Decode => self.execute(dispatch.request_id, dispatch.token_budget),
        }
    }

    fn prefill_elapsed_ns(&self, request_id: RequestId) -> PrefillTiming {
        self.active
            .get(&request_id)
            .map_or(PrefillTiming::NotMeasured, |state| state.prefill_timing)
    }

    fn finish(&mut self, request_id: RequestId, status: RequestStatus) -> Result<(), Self::Error> {
        let mut state = self
            .active
            .remove(&request_id)
            .ok_or(RuntimeQuantumExecutorError::UnknownRequest(request_id.0))?;
        self.driver
            .finish_session(&mut state.session, status)
            .map_err(|error| RuntimeQuantumExecutorError::Driver(Box::new(error)))?;
        self.completed.insert(
            request_id,
            CompletedGeneration {
                status,
                tokens: state.emitted_tokens,
                pieces: state.emitted_pieces,
            },
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use crate::scheduler::{RequestSpec, SchedulerPolicy, SessionMemoryLedger};
    use crate::service::ScheduledService;

    use super::*;

    #[test]
    fn cpu_runtime_reports_positive_time_for_every_prefill_chunk() {
        let driver = LeoneRuntimeDriver::new(cpu_toy_runtime());
        let mut executor = RuntimeQuantumExecutor::new(driver);
        let request =
            ScheduledGenerationRequest::new(vec![1, 2, 3, 4, 5], GenerateOptions::greedy(1));
        assert_eq!(
            executor.prefill_elapsed_ns(RequestId(1)),
            PrefillTiming::NotMeasured
        );
        executor.begin(RequestId(1), &request).unwrap();
        assert_eq!(
            executor.prefill_elapsed_ns(RequestId(1)),
            PrefillTiming::NotMeasured
        );
        let mut processed = 0;
        let mut chunks = 0;
        loop {
            let dispatch = Dispatch {
                request_id: RequestId(1),
                token_budget: 2,
                dispatch_ns: chunks,
                kind: DispatchKind::Prefill,
            };
            let output = executor.execute_dispatch(&dispatch).unwrap();
            let progress = output.prefill.unwrap();
            assert!(
                matches!(executor.prefill_elapsed_ns(RequestId(1)), PrefillTiming::Measured(ns) if ns > 0)
            );
            assert!(output.tokens.is_empty());
            processed += progress.processed_tokens;
            chunks += 1;
            if progress.ready {
                break;
            }
            assert!(chunks < 5);
        }
        assert_eq!(processed, 5);
        assert_eq!(chunks, 3);
        let last_prefill_time = executor.prefill_elapsed_ns(RequestId(1));
        let decode = executor
            .execute_batch(&[Dispatch {
                request_id: RequestId(1),
                token_budget: 1,
                dispatch_ns: 3,
                kind: DispatchKind::Decode,
            }])
            .unwrap();
        assert!(decode[0].prefill.is_none());
        assert_eq!(executor.prefill_elapsed_ns(RequestId(1)), last_prefill_time);
        executor
            .finish(RequestId(1), RequestStatus::Finished)
            .unwrap();
        assert_eq!(
            executor.prefill_elapsed_ns(RequestId(1)),
            PrefillTiming::NotMeasured
        );
    }

    #[test]
    fn runtime_executor_charges_cpu_allocations_until_session_drop() {
        let driver = LeoneRuntimeDriver::new(cpu_toy_runtime());
        let baseline = driver.runtime().backend().memory_accounting();
        let ledger = SessionMemoryLedger::new();
        let mut service =
            ScheduledService::new(policy(), RuntimeQuantumExecutor::new(driver)).unwrap();
        service
            .scheduler()
            .bind_memory_ledger(ledger.clone())
            .unwrap();
        let request = ScheduledGenerationRequest::new(vec![1, 2, 3], GenerateOptions::greedy(1));
        let spec = RequestSpec {
            memory_plan: None,
            session_state_copies: std::num::NonZeroU64::MIN,
            id: RequestId(1),
            arrival_ns: 0,
            prompt_tokens: 3,
            prefix_reused_tokens: 0,
            decode_width: std::num::NonZeroU32::MIN,
            max_output_tokens: 1,
            priority: 1,
            deadline_ns: None,
        };
        service.admit(spec, &request, 0).unwrap();
        while service.has_runnable_requests() {
            service.tick(0).unwrap();
        }

        let accounting = service
            .executor()
            .driver()
            .runtime()
            .backend()
            .memory_accounting();
        assert_eq!(
            ledger.total_bytes(),
            accounting
                .live_bytes
                .checked_sub(baseline.live_bytes)
                .expect("terminal runtime remains above the baseline")
        );
        assert!(
            ledger.peak_bytes()
                >= accounting
                    .peak_live_bytes
                    .checked_sub(baseline.live_bytes)
                    .expect("runtime peak remains above the baseline")
        );
        assert!(accounting
            .classes
            .get(&crate::MemoryClass::Activation)
            .is_some_and(|class| class.allocations > 0));
    }

    fn cpu_toy_runtime() -> Runtime<crate::CpuBackend> {
        let config = crate::ModelConfig {
            architecture: crate::ModelArchitecture::Qwen3,
            n_layer: 0,
            n_head: 8,
            n_head_kv: 8,
            n_embd: 256,
            n_ff: 256,
            head_dim: 32,
            vocab_size: 256,
            context_length: 128,
            rope_theta: 10_000.0,
            rope_frequency_factors: None,
            rms_epsilon: 1e-6,
        };
        let metadata = BTreeMap::from([
            (
                "tokenizer.ggml.model".to_owned(),
                leone_gguf::MetadataValue::String("gpt2".to_owned()),
            ),
            (
                "tokenizer.ggml.pre".to_owned(),
                leone_gguf::MetadataValue::String("qwen2".to_owned()),
            ),
            (
                "tokenizer.ggml.tokens".to_owned(),
                leone_gguf::MetadataValue::Array(leone_gguf::MetadataArray::String(
                    vec!["a".to_owned(); config.vocab_size],
                )),
            ),
            (
                "tokenizer.ggml.token_type".to_owned(),
                leone_gguf::MetadataValue::Array(leone_gguf::MetadataArray::Int32(
                    vec![1; config.vocab_size],
                )),
            ),
            (
                "tokenizer.ggml.merges".to_owned(),
                leone_gguf::MetadataValue::Array(leone_gguf::MetadataArray::String(Vec::new())),
            ),
        ]);
        let tokenizer =
            crate::Tokenizer::from_metadata(&metadata).expect("toy tokenizer metadata is valid");
        let mut backend = crate::CpuBackend::new();
        let embedding_shape =
            crate::QuantMatrix::new(config.vocab_size, config.n_embd, crate::QuantFormat::Q4K)
                .expect("toy embedding shape is valid");
        let embedding = backend
            .allocate(
                embedding_shape
                    .layout()
                    .expect("toy embedding layout is valid"),
            )
            .expect("toy embedding allocates");
        let output_norm = backend
            .allocate(crate::BufferLayout::f32(config.n_embd).expect("toy norm layout is valid"))
            .expect("toy output norm allocates");
        let weights = crate::model::ModelWeights {
            token_embedding: crate::model::QuantWeight {
                buffer: embedding,
                shape: embedding_shape,
            },
            output_norm,
            output: crate::model::OutputWeight::Tied,
            layers: crate::model::LayerSet::Dense(crate::model::StagedVec::empty()),
        };
        let model = crate::LoadedModel::from_test_parts(config, tokenizer, weights);
        Runtime::from_model(backend, model)
    }

    #[derive(Debug, Default)]
    struct FakeDriver {
        started_with_reservation: Vec<bool>,
    }

    impl PausableGenerationDriver for FakeDriver {
        type Session = ();
        type PendingPrefill = ();
        type ReadyPrefill = ();
        type Error = Infallible;

        fn start_session_with_reservation(
            &mut self,
            reservation: Option<SessionMemoryReservation>,
        ) -> Self::Session {
            self.started_with_reservation.push(reservation.is_some());
        }

        fn begin_prefill(
            &mut self,
            _session: &mut Self::Session,
            _transcript: &[u32],
            _options: GenerateOptions,
        ) -> Result<Self::PendingPrefill, Self::Error> {
            Ok(())
        }

        fn advance_prefill(
            &mut self,
            _pending: Self::PendingPrefill,
            _budget: NonZeroUsize,
            _cancelled: &AtomicBool,
        ) -> Result<DriverPrefillProgress<Self::PendingPrefill, Self::ReadyPrefill>, Self::Error>
        {
            Ok(DriverPrefillProgress::Ready {
                ready: (),
                processed_tokens: 0,
            })
        }

        fn finish_prefill(
            &mut self,
            _ready: Self::ReadyPrefill,
            _session: &mut Self::Session,
        ) -> Result<(), Self::Error> {
            Ok(())
        }

        fn generate_quantum(
            &mut self,
            _session: &mut Self::Session,
            transcript: &[u32],
            options: GenerateOptions,
            _output_context: &GenerationOutputContext,
            cancelled: &AtomicBool,
        ) -> Result<GenerationQuantum, Self::Error> {
            let cancelled = cancelled.load(Ordering::Acquire);
            let tokens = if cancelled {
                Vec::new()
            } else {
                (0..options.max_tokens)
                    .map(|offset| {
                        transcript[0]
                            .wrapping_mul(31)
                            .wrapping_add(u32::try_from(transcript.len() + offset).unwrap())
                    })
                    .collect::<Vec<_>>()
            };
            let pieces = tokens
                .iter()
                .map(|token| token.to_le_bytes().to_vec())
                .collect();
            Ok(GenerationQuantum {
                tokens,
                pieces,
                eos: false,
                cancelled,
            })
        }

        fn finish_session(
            &mut self,
            _session: &mut Self::Session,
            _status: RequestStatus,
        ) -> Result<(), Self::Error> {
            Ok(())
        }
    }

    fn policy() -> SchedulerPolicy {
        SchedulerPolicy {
            max_active_requests: 2,
            max_queued_requests: 4,
            max_batch_requests: 2,
            max_reserved_kv_bytes: 1 << 20,
            kv_bytes_per_token: 8,
            session_state_bytes: 0,
            request_memory: Default::default(),
            kv_page_tokens: 16,
            max_prompt_tokens: 64,
            max_output_tokens: 64,
            service_quantum_tokens: 2,
            prefill_chunk_tokens: 4,
            urgent_window_ns: 0,
            max_prefix_credit_tokens: 0,
        }
    }

    fn spec(id: u64, prompt_tokens: usize, output_tokens: usize) -> RequestSpec {
        RequestSpec {
            memory_plan: None,
            session_state_copies: std::num::NonZeroU64::MIN,
            id: RequestId(id),
            arrival_ns: 0,
            prompt_tokens: u64::try_from(prompt_tokens).unwrap(),
            prefix_reused_tokens: u64::try_from(prompt_tokens).unwrap(),
            decode_width: std::num::NonZeroU32::MIN,
            max_output_tokens: u64::try_from(output_tokens).unwrap(),
            priority: 1,
            deadline_ns: None,
        }
    }

    fn run(requests: &[(u64, Vec<u32>, usize)]) -> BTreeMap<RequestId, Vec<u32>> {
        let mut service =
            ScheduledService::new(policy(), RuntimeQuantumExecutor::new(FakeDriver::default()))
                .unwrap();
        for (id, prompt, max_tokens) in requests {
            let request = ScheduledGenerationRequest::new(
                prompt.clone(),
                GenerateOptions::greedy(*max_tokens),
            );
            service
                .admit(spec(*id, prompt.len(), *max_tokens), &request, *id)
                .unwrap();
        }
        let mut now = 100;
        while service.has_runnable_requests() {
            service.tick(now).unwrap();
            now += 1;
        }
        requests
            .iter()
            .map(|(id, _, _)| {
                let request_id = RequestId(*id);
                (
                    request_id,
                    service
                        .executor()
                        .completed(request_id)
                        .unwrap()
                        .tokens
                        .clone(),
                )
            })
            .collect()
    }

    #[test]
    fn interleaved_requests_match_isolated_execution() {
        let requests = vec![(1, vec![11, 12], 7), (2, vec![23, 24, 25], 5)];
        let concurrent = run(&requests);
        for request in &requests {
            let isolated = run(std::slice::from_ref(request));
            let id = RequestId(request.0);
            assert_eq!(concurrent[&id], isolated[&id]);
        }
    }

    #[test]
    fn quantum_ends_on_either_model_stop_and_not_on_other_tokens() {
        let pair = StopTokenSet::Pair([2, 3]);
        assert!(quantum_finished(&[9, 2], 2, false, pair));
        assert!(quantum_finished(&[9, 3], 2, false, pair));
        assert!(!quantum_finished(&[9, 4], 2, false, pair));
        assert!(!quantum_finished(&[9, 3], 2, true, pair));
        assert!(quantum_finished(&[9], 2, false, pair));

        let dense = StopTokenSet::Single(2);
        assert!(quantum_finished(&[9, 2], 2, false, dense));
        assert!(!quantum_finished(&[9, 3], 2, false, dense));
        assert!(!quantum_finished(&[9, 3], 2, false, StopTokenSet::Disabled));
    }

    #[test]
    fn cancellation_releases_state_at_the_next_quantum() {
        let mut service =
            ScheduledService::new(policy(), RuntimeQuantumExecutor::new(FakeDriver::default()))
                .unwrap();
        let request = ScheduledGenerationRequest::new(vec![7, 8], GenerateOptions::greedy(12));
        service.admit(spec(9, 2, 12), &request, 0).unwrap();
        service.tick(1).unwrap();
        request.cancel();
        service.tick(2).unwrap();

        assert_eq!(service.status(RequestId(9)), Some(RequestStatus::Cancelled));
        assert_eq!(service.executor().active_len(), 0);
        assert_eq!(
            service
                .executor()
                .completed(RequestId(9))
                .unwrap()
                .tokens
                .len(),
            2
        );
    }

    #[test]
    fn group_admission_passes_each_reservation_to_the_default_executor() {
        let mut service =
            ScheduledService::new(policy(), RuntimeQuantumExecutor::new(FakeDriver::default()))
                .unwrap();
        let group = crate::scheduler::RequestGroup {
            id: crate::scheduler::GroupId(11),
            members: vec![spec(1, 0, 1), spec(2, 0, 1)],
            terms: crate::scheduler::ReservationTerms {
                slab_bytes: 0,
                checkpoint_bytes: 0,
                workspace_bytes: 0,
            },
        };
        let requests = [
            ScheduledGenerationRequest::new(Vec::new(), GenerateOptions::greedy(1)),
            ScheduledGenerationRequest::new(Vec::new(), GenerateOptions::greedy(1)),
        ];

        service.admit_group(&group, &requests, 0).unwrap();

        assert_eq!(
            service.executor().driver().started_with_reservation,
            [true, true]
        );
    }
}
