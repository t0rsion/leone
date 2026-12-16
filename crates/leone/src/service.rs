use crate::scheduler::{
    AdmissionOutcome, ContinuousScheduler, Dispatch, DispatchKind, PrefillChunking,
    QuantumCompletion, RequestGroup, RequestId, RequestSpec, RequestStatus, SchedulerError,
    SchedulerPolicy, SessionMemoryReservation,
};
use std::collections::BTreeMap;
use std::error::Error;
use thiserror::Error;

/// The tokens and terminal state returned by one executor quantum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantumOutput {
    pub tokens: Vec<u32>,
    pub eos: bool,
    pub cancelled: bool,
    /// Progress returned by a resumable prefill call.
    pub prefill: Option<PrefillProgress>,
}

/// Reports prompt positions evaluated by one prefill dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillProgress {
    pub processed_tokens: u32,
    pub ready: bool,
}

impl QuantumOutput {
    /// Creates output from a decode dispatch.
    pub fn decode(tokens: Vec<u32>, eos: bool, cancelled: bool) -> Self {
        Self {
            tokens,
            eos,
            cancelled,
            prefill: None,
        }
    }

    /// Creates progress from a prefill dispatch.
    pub fn prefill(processed_tokens: u32, ready: bool, cancelled: bool) -> Self {
        Self {
            tokens: Vec::new(),
            eos: false,
            cancelled,
            prefill: Some(PrefillProgress {
                processed_tokens,
                ready,
            }),
        }
    }
}

/// The executor's measured duration of a request's last prefill dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillTiming {
    NotMeasured,
    Measured(u64),
}

/// Executes bounded inference quanta selected by the service scheduler.
pub trait QuantumExecutor {
    type Request;
    type Error: Error + Send + Sync + 'static;

    /// Creates executor state after the scheduler admits a request.
    fn begin(&mut self, request_id: RequestId, request: &Self::Request) -> Result<(), Self::Error>;

    /// Creates executor state under the scheduler's memory reservation.
    fn begin_with_reservation(
        &mut self,
        request_id: RequestId,
        request: &Self::Request,
        reservation: Option<SessionMemoryReservation>,
    ) -> Result<(), Self::Error>;

    /// Executes at most `token_budget` tokens for one admitted request.
    fn execute(
        &mut self,
        request_id: RequestId,
        token_budget: u32,
    ) -> Result<QuantumOutput, Self::Error>;

    /// Executes the selected phase for one scheduler dispatch.
    ///
    /// Executors that support resumable prefill inspect `dispatch.kind`.
    /// Existing executors use the decode-compatible default.
    fn execute_dispatch(&mut self, dispatch: &Dispatch) -> Result<QuantumOutput, Self::Error> {
        self.execute(dispatch.request_id, dispatch.token_budget)
    }

    /// Executes one scheduler-selected request set in dispatch order.
    ///
    /// The default preserves compatibility for executors without a batch path.
    fn execute_batch(
        &mut self,
        dispatches: &[crate::scheduler::Dispatch],
    ) -> Result<Vec<QuantumOutput>, Self::Error> {
        dispatches
            .iter()
            .map(|dispatch| self.execute_dispatch(dispatch))
            .collect()
    }

    /// Returns the duration of the last prefill dispatch run for this request.
    ///
    /// The executor measures the duration in nanoseconds. The default is `NotMeasured`.
    fn prefill_elapsed_ns(&self, _request_id: RequestId) -> PrefillTiming {
        PrefillTiming::NotMeasured
    }

    /// Releases executor state after any terminal scheduler result.
    fn finish(&mut self, request_id: RequestId, status: RequestStatus) -> Result<(), Self::Error>;

    /// Releases executor state with the scheduler timestamp for deadline expiry.
    fn finish_at(
        &mut self,
        request_id: RequestId,
        status: RequestStatus,
        _at_ns: u64,
    ) -> Result<(), Self::Error> {
        self.finish(request_id, status)
    }
}

/// An invalid transition across the scheduler and executor boundary.
#[derive(Debug, Error)]
pub enum ServiceError<E: Error + Send + Sync + 'static> {
    #[error("scheduler failed: {0}")]
    Scheduler(#[from] SchedulerError),
    #[error("quantum executor failed: {0}")]
    Executor(#[source] E),
    #[error("group has {expected} members but received {actual} requests")]
    GroupRequestCount { expected: usize, actual: usize },
    #[error("executor returned {emitted} tokens with a budget of {budget}")]
    ExecutorBudget { emitted: usize, budget: u32 },
    #[error("executor returned {actual} outputs for a batch of {expected}")]
    ExecutorBatchSize { expected: usize, actual: usize },
    #[error("prefill dispatch {request_id:?} emitted {emitted} generated tokens")]
    PrefillOutput {
        request_id: RequestId,
        emitted: usize,
    },
    #[error("prefill dispatch {request_id:?} returned no progress")]
    PrefillNoProgress { request_id: RequestId },
    #[error("prefill dispatch {request_id:?} omitted progress")]
    PrefillProgressMissing { request_id: RequestId },
    #[error(
        "prefill dispatch {request_id:?} progressed {progress} tokens with a budget of {budget}"
    )]
    PrefillProgressOverBudget {
        request_id: RequestId,
        progress: u32,
        budget: u32,
    },
    #[error("decode dispatch {request_id:?} returned prefill progress")]
    DecodePrefillProgress { request_id: RequestId },
    #[error("decode dispatch {request_id:?} made no progress")]
    NoProgress { request_id: RequestId },
}

/// The committed result of one scheduled executor quantum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceQuantum {
    pub completion: QuantumCompletion,
    pub kind: DispatchKind,
    pub progress_tokens: u32,
    pub tokens: Vec<u32>,
}

/// The largest interval between consecutive decode dispatches for one request.
///
/// The interval includes the request's own step time. Fewer than two dispatches
/// produce `NotObserved`; simultaneous dispatch timestamps produce `Observed(0)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DecodeGap {
    #[default]
    NotObserved,
    Observed(u64),
}

#[derive(Debug, Default)]
struct DecodeTiming {
    last_dispatch_ns: Option<u64>,
    max_gap_ns: DecodeGap,
}

impl DecodeTiming {
    fn record(&mut self, now_ns: u64) {
        if let Some(previous) = self.last_dispatch_ns {
            let gap = now_ns.saturating_sub(previous);
            self.max_gap_ns = DecodeGap::Observed(match self.max_gap_ns {
                DecodeGap::NotObserved => gap,
                DecodeGap::Observed(maximum) => maximum.max(gap),
            });
        }
        self.last_dispatch_ns = Some(now_ns);
    }
}

/// Connects bounded admission and scheduling to a quantum executor.
#[derive(Debug)]
pub struct ScheduledService<E: QuantumExecutor> {
    scheduler: ContinuousScheduler,
    executor: E,
    outputs: BTreeMap<RequestId, Vec<u32>>,
    retain_output_history: bool,
    decode_timing: BTreeMap<RequestId, DecodeTiming>,
    finish_error: Option<ServiceError<E::Error>>,
}

impl<E: QuantumExecutor> ScheduledService<E> {
    pub fn new(policy: SchedulerPolicy, executor: E) -> Result<Self, SchedulerError> {
        Ok(Self {
            scheduler: ContinuousScheduler::new(policy)?,
            executor,
            outputs: BTreeMap::new(),
            retain_output_history: true,
            decode_timing: BTreeMap::new(),
            finish_error: None,
        })
    }

    /// Creates a service that returns each tick's quanta without retaining token history.
    ///
    /// [Self::output] always returns `None` for this service.
    pub fn new_without_output_history(
        policy: SchedulerPolicy,
        executor: E,
    ) -> Result<Self, SchedulerError> {
        let mut service = Self::new(policy, executor)?;
        service.retain_output_history = false;
        Ok(service)
    }

    /// Selects prefill chunking without changing admission policy literals.
    pub fn with_prefill_chunking(
        mut self,
        chunking: PrefillChunking,
    ) -> Result<Self, SchedulerError> {
        self.scheduler = self.scheduler.with_prefill_chunking(chunking)?;
        Ok(self)
    }

    /// Returns the maximum decode dispatch gap, including the request's own step time.
    ///
    /// Unknown and pruned requests return `NotObserved`.
    pub fn max_decode_gap_ns(&self, request_id: RequestId) -> DecodeGap {
        self.decode_timing
            .get(&request_id)
            .map_or(DecodeGap::NotObserved, |timing| timing.max_gap_ns)
    }

    fn record_decode_dispatches(&mut self, dispatches: &[Dispatch]) {
        for dispatch in dispatches {
            if dispatch.kind == DispatchKind::Decode {
                self.decode_timing
                    .entry(dispatch.request_id)
                    .or_default()
                    .record(dispatch.dispatch_ns);
            }
        }
    }

    /// Admits a request and creates executor state only after admission passes.
    pub fn admit(
        &mut self,
        spec: RequestSpec,
        request: &E::Request,
        now_ns: u64,
    ) -> Result<AdmissionOutcome, ServiceError<E::Error>> {
        let request_id = spec.id;
        let outcome = self.scheduler.admit(spec, now_ns)?;
        if matches!(outcome, AdmissionOutcome::Admitted { .. }) {
            if let Err(error) = self.begin_admitted(request_id, request) {
                // Admission reserved KV. Release it if the executor cannot start.
                self.scheduler.cancel(request_id)?;
                return Err(ServiceError::Executor(error));
            }
        }
        Ok(outcome)
    }

    /// Admits a group before creating executor state for any member.
    ///
    /// A failed begin cancels the group and finishes members whose begin succeeded.
    /// Cleanup errors do not replace the begin error.
    pub fn admit_group(
        &mut self,
        group: &RequestGroup,
        requests: &[E::Request],
        now_ns: u64,
    ) -> Result<AdmissionOutcome, ServiceError<E::Error>> {
        if requests.len() != group.members.len() {
            return Err(ServiceError::GroupRequestCount {
                expected: group.members.len(),
                actual: requests.len(),
            });
        }
        let outcome = self.scheduler.admit_group(group, now_ns)?;
        if matches!(outcome, AdmissionOutcome::Admitted { .. }) {
            self.begin_group(group, requests)?;
        }
        Ok(outcome)
    }

    fn begin_group(
        &mut self,
        group: &RequestGroup,
        requests: &[E::Request],
    ) -> Result<(), ServiceError<E::Error>> {
        for (index, (member, request)) in group.members.iter().zip(requests).enumerate() {
            if let Err(error) = self.begin_admitted(member.id, request) {
                self.scheduler
                    .cancel_group(group.id)
                    .expect("newly admitted group exists");
                for begun in &group.members[..index] {
                    let _ = self.executor.finish(begun.id, RequestStatus::Cancelled);
                    self.outputs.remove(&begun.id);
                }
                return Err(ServiceError::Executor(error));
            }
        }
        Ok(())
    }

    fn begin_admitted(
        &mut self,
        request_id: RequestId,
        request: &E::Request,
    ) -> Result<(), E::Error> {
        let reservation = self.scheduler.memory_reservation(request_id);
        self.executor
            .begin_with_reservation(request_id, request, reservation)?;
        if self.retain_output_history {
            self.outputs.insert(request_id, Vec::new());
        }
        Ok(())
    }

    /// Executes one scheduler-selected quantum.
    pub fn tick(&mut self, now_ns: u64) -> Result<Option<ServiceQuantum>, ServiceError<E::Error>> {
        Ok(self.tick_batch_with_limit(now_ns, 1)?.into_iter().next())
    }

    /// Executes one scheduler-selected request batch.
    pub fn tick_batch(
        &mut self,
        now_ns: u64,
    ) -> Result<Vec<ServiceQuantum>, ServiceError<E::Error>> {
        let limit = self.scheduler.policy().max_batch_requests;
        self.tick_batch_with_limit(now_ns, limit)
    }

    fn tick_batch_with_limit(
        &mut self,
        now_ns: u64,
        limit: u32,
    ) -> Result<Vec<ServiceQuantum>, ServiceError<E::Error>> {
        self.finish_error = None;
        let dispatches = match self.scheduler.dispatch_batch(now_ns, limit) {
            Ok(dispatches) => dispatches,
            Err(error) => {
                self.finish_expired_requests(now_ns);
                return Err(error.into());
            }
        };
        self.finish_expired_requests(now_ns);
        if dispatches.is_empty() {
            return self.finish_error.take().map_or_else(|| Ok(Vec::new()), Err);
        }
        self.record_decode_dispatches(&dispatches);
        let result = self
            .execute_validated_batch(&dispatches)
            .and_then(|outputs| self.commit_batch(dispatches, outputs));
        let finish_error = self.finish_error.take();
        match result {
            Err(error) => Err(error),
            Ok(quantums) => finish_error.map_or(Ok(quantums), Err),
        }
    }

    fn finish_expired_requests(&mut self, at_ns: u64) {
        for request_id in self.scheduler.take_expired_deadlines() {
            if let Err(error) =
                self.executor
                    .finish_at(request_id, RequestStatus::DeadlineExpired, at_ns)
            {
                self.remember_finish_error(error);
            }
        }
    }

    fn remember_finish_error(&mut self, error: E::Error) {
        if self.finish_error.is_none() {
            self.finish_error = Some(ServiceError::Executor(error));
        }
    }

    fn execute_validated_batch(
        &mut self,
        dispatches: &[crate::scheduler::Dispatch],
    ) -> Result<Vec<QuantumOutput>, ServiceError<E::Error>> {
        let outputs = match self.executor.execute_batch(dispatches) {
            Ok(outputs) => outputs,
            Err(error) => {
                return self.abort_with_error(dispatches, ServiceError::Executor(error));
            }
        };
        if outputs.len() != dispatches.len() {
            return self.abort_with_error(
                dispatches,
                ServiceError::ExecutorBatchSize {
                    expected: dispatches.len(),
                    actual: outputs.len(),
                },
            );
        }
        if let Some((emitted, budget)) = over_budget_output(dispatches, &outputs) {
            return self
                .abort_with_error(dispatches, ServiceError::ExecutorBudget { emitted, budget });
        }
        if let Some(error) = invalid_output_phase(dispatches, &outputs) {
            return self.abort_with_error(dispatches, error);
        }
        Ok(outputs)
    }

    fn abort_with_error<T>(
        &mut self,
        dispatches: &[crate::scheduler::Dispatch],
        error: ServiceError<E::Error>,
    ) -> Result<T, ServiceError<E::Error>> {
        self.abort_batch(dispatches)?;
        Err(error)
    }

    fn abort_batch(
        &mut self,
        dispatches: &[crate::scheduler::Dispatch],
    ) -> Result<(), ServiceError<E::Error>> {
        let mut first_error = None;
        for dispatch in dispatches {
            match self.scheduler.abort_quantum(dispatch.request_id) {
                Ok(status) => {
                    if let Err(error) = self.executor.finish(dispatch.request_id, status) {
                        first_error.get_or_insert(ServiceError::Executor(error));
                    }
                }
                Err(error) => {
                    first_error.get_or_insert(ServiceError::Scheduler(error));
                }
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    fn commit_batch(
        &mut self,
        dispatches: Vec<crate::scheduler::Dispatch>,
        outputs: Vec<QuantumOutput>,
    ) -> Result<Vec<ServiceQuantum>, ServiceError<E::Error>> {
        let mut committed = Vec::with_capacity(dispatches.len());
        for (index, (dispatch, output)) in dispatches.iter().copied().zip(outputs).enumerate() {
            match self.commit_quantum(dispatch, output) {
                Ok(quantum) => committed.push(quantum),
                Err(error) => {
                    self.abort_running_batch(&dispatches[index..]);
                    return Err(error);
                }
            }
        }
        Ok(committed)
    }

    fn abort_running_batch(&mut self, dispatches: &[crate::scheduler::Dispatch]) {
        for dispatch in dispatches {
            if self.scheduler.status(dispatch.request_id) != Some(RequestStatus::Running) {
                continue;
            }
            let Ok(status) = self.scheduler.abort_quantum(dispatch.request_id) else {
                continue;
            };
            let _ = self.executor.finish(dispatch.request_id, status);
        }
    }

    fn commit_quantum(
        &mut self,
        dispatch: crate::scheduler::Dispatch,
        output: QuantumOutput,
    ) -> Result<ServiceQuantum, ServiceError<E::Error>> {
        if output.cancelled {
            self.scheduler.cancel(dispatch.request_id)?;
        }
        let emitted_tokens = u32::try_from(output.tokens.len())
            .expect("an output within a u32 token budget fits u32");
        let progress_tokens = output
            .prefill
            .map_or(emitted_tokens, |progress| progress.processed_tokens);
        let completion =
            self.complete_progress(dispatch, &output, emitted_tokens, progress_tokens)?;
        if self.retain_output_history {
            self.outputs
                .get_mut(&dispatch.request_id)
                .expect("an admitted request has an output")
                .extend_from_slice(&output.tokens);
        }
        if completion.status.is_terminal() {
            if let Err(error) = self.executor.finish(dispatch.request_id, completion.status) {
                self.remember_finish_error(error);
            }
        }
        Ok(ServiceQuantum {
            completion,
            kind: dispatch.kind,
            progress_tokens,
            tokens: output.tokens,
        })
    }

    fn complete_progress(
        &mut self,
        dispatch: Dispatch,
        output: &QuantumOutput,
        emitted_tokens: u32,
        progress_tokens: u32,
    ) -> Result<QuantumCompletion, SchedulerError> {
        if dispatch.kind == DispatchKind::Prefill {
            if let PrefillTiming::Measured(elapsed_ns) =
                self.executor.prefill_elapsed_ns(dispatch.request_id)
            {
                return self.scheduler.complete_prefill(
                    dispatch.request_id,
                    progress_tokens,
                    output.prefill.is_some_and(|progress| progress.ready),
                    elapsed_ns,
                );
            }
        }
        self.scheduler.complete_quantum_with_progress(
            dispatch.request_id,
            emitted_tokens,
            progress_tokens,
            output.prefill.is_some_and(|progress| progress.ready),
            output.eos,
        )
    }

    /// Cancels a request.
    ///
    /// A queued request releases executor state immediately. A running request
    /// stops at the next quantum boundary.
    pub fn cancel(
        &mut self,
        request_id: RequestId,
    ) -> Result<RequestStatus, ServiceError<E::Error>> {
        let before = self
            .scheduler
            .status(request_id)
            .ok_or(SchedulerError::UnknownRequest(request_id))?;
        let status = self.scheduler.cancel(request_id)?;
        if before == RequestStatus::Queued && status == RequestStatus::Cancelled {
            self.executor
                .finish(request_id, status)
                .map_err(ServiceError::Executor)?;
        }
        Ok(status)
    }

    /// Removes terminal scheduler records and their retained output tokens.
    ///
    /// Callers must consume terminal results before pruning.
    pub fn prune_terminal(&mut self) {
        let is_active = |id: &RequestId| {
            self.scheduler
                .status(*id)
                .is_some_and(|status| !status.is_terminal())
        };
        self.outputs.retain(|id, _| is_active(id));
        self.decode_timing.retain(|id, _| is_active(id));
        self.scheduler.prune_terminal();
    }

    /// Returns the retained decode tokens for a request before pruning.
    pub fn output(&self, request_id: RequestId) -> Option<&[u32]> {
        self.outputs.get(&request_id).map(Vec::as_slice)
    }

    pub fn status(&self, request_id: RequestId) -> Option<RequestStatus> {
        self.scheduler.status(request_id)
    }

    pub fn has_runnable_requests(&self) -> bool {
        self.scheduler.has_runnable_requests()
    }

    pub fn scheduler(&self) -> &ContinuousScheduler {
        &self.scheduler
    }

    pub fn executor(&self) -> &E {
        &self.executor
    }

    pub fn executor_mut(&mut self) -> &mut E {
        &mut self.executor
    }
}

fn over_budget_output(
    dispatches: &[crate::scheduler::Dispatch],
    outputs: &[QuantumOutput],
) -> Option<(usize, u32)> {
    dispatches
        .iter()
        .zip(outputs)
        .find(|(dispatch, output)| {
            output.tokens.len() > usize::try_from(dispatch.token_budget).unwrap_or(usize::MAX)
        })
        .map(|(dispatch, output)| (output.tokens.len(), dispatch.token_budget))
}

fn invalid_output_phase<E: Error + Send + Sync + 'static>(
    dispatches: &[Dispatch],
    outputs: &[QuantumOutput],
) -> Option<ServiceError<E>> {
    dispatches
        .iter()
        .zip(outputs)
        .find_map(|(dispatch, output)| invalid_output_for_dispatch(*dispatch, output))
}

fn invalid_output_for_dispatch<E: Error + Send + Sync + 'static>(
    dispatch: Dispatch,
    output: &QuantumOutput,
) -> Option<ServiceError<E>> {
    match dispatch.kind {
        DispatchKind::Prefill => invalid_prefill_output(dispatch, output),
        DispatchKind::Decode => invalid_decode_output(dispatch, output),
    }
}

fn invalid_prefill_output<E: Error + Send + Sync + 'static>(
    dispatch: Dispatch,
    output: &QuantumOutput,
) -> Option<ServiceError<E>> {
    let Some(progress) = output.prefill else {
        return Some(ServiceError::PrefillProgressMissing {
            request_id: dispatch.request_id,
        });
    };
    if !output.tokens.is_empty() {
        return Some(ServiceError::PrefillOutput {
            request_id: dispatch.request_id,
            emitted: output.tokens.len(),
        });
    }
    if progress.processed_tokens > dispatch.token_budget {
        return Some(ServiceError::PrefillProgressOverBudget {
            request_id: dispatch.request_id,
            progress: progress.processed_tokens,
            budget: dispatch.token_budget,
        });
    }
    if progress.processed_tokens == 0 && !progress.ready && !output.cancelled {
        return Some(ServiceError::PrefillNoProgress {
            request_id: dispatch.request_id,
        });
    }
    None
}

fn invalid_decode_output<E: Error + Send + Sync + 'static>(
    dispatch: Dispatch,
    output: &QuantumOutput,
) -> Option<ServiceError<E>> {
    if output.prefill.is_some() {
        return Some(ServiceError::DecodePrefillProgress {
            request_id: dispatch.request_id,
        });
    }
    if output.tokens.is_empty() && !output.eos && !output.cancelled {
        return Some(ServiceError::NoProgress {
            request_id: dispatch.request_id,
        });
    }
    None
}

#[cfg(test)]
mod tests;
