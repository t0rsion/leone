use crate::backend::AllocationCharge;
use crate::{AllocationContext, MemoryError};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::num::{NonZeroU32, NonZeroU64};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use thiserror::Error;

mod memory;
mod trace;
#[cfg(test)]
pub(crate) use memory::SessionAllocation;
pub use memory::{SessionMemoryLedger, SessionMemoryReservation};
pub use trace::{
    run_service_trace_json, verify_service_trace, ServiceEvent, ServiceTrace, ServiceTraceReport,
    ServiceTraceRequest, ServiceTraceResult,
};

/// The stable identity of one scheduled request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RequestId(pub u64);

/// Fixed admission and service limits for one scheduler.
///
/// Decoding rejects unknown fields, so a trace with the retired `sequence_metadata_bytes` or
/// `request_workspace_bytes` fields fails instead of replaying with a zero promise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulerPolicy {
    pub max_active_requests: u32,
    pub max_queued_requests: u32,
    pub max_batch_requests: u32,
    /// Limit for promised session bytes and live session or batch allocations.
    pub max_reserved_kv_bytes: u64,
    pub kv_bytes_per_token: u64,
    /// Recurrent payload per live session or retained device snapshot, defaulting to zero.
    ///
    /// Admission charges `RequestSpec::session_state_copies * session_state_bytes`.
    /// Each child, retained device snapshot, and transient candidate owns one copy.
    /// A group charges shared prefix KV once and each child's private tokens.
    /// Existing prefix owners retain their charge. The ledger charges an owner the
    /// greater of its promised request bytes and live allocation guards. The request
    /// promise ends at terminal, while a retained session stays charged until its
    /// final backend owner drops. Every allocation class created under a request
    /// scope is charged, including activations, scratch, and tracked host staging.
    /// Shared batch buffers split their charge across the allocating rows and keep it while cached.
    #[serde(default)]
    pub session_state_bytes: u64,
    /// Host metadata and row workspace bytes each request promises, defaulting to zero.
    #[serde(default)]
    pub request_memory: RequestMemoryPromise,
    /// Runtime KV growth unit. Child admission plans round each private tail separately.
    pub kv_page_tokens: u64,
    pub max_prompt_tokens: u64,
    pub max_output_tokens: u64,
    /// Number of decode steps per dispatch.
    ///
    /// One decode dispatch runs at most `service_quantum_tokens` steps and emits at most
    /// `service_quantum_tokens * decode_width` tokens. One dispatch therefore delays every other
    /// queued request by at most `service_quantum_tokens` decode steps.
    pub service_quantum_tokens: u32,
    #[serde(default = "default_prefill_chunk_tokens")]
    pub prefill_chunk_tokens: u32,
    pub urgent_window_ns: u64,
    pub max_prefix_credit_tokens: u64,
}

const fn default_prefill_chunk_tokens() -> u32 {
    4
}

impl SchedulerPolicy {
    pub fn validate(self) -> Result<Self, SchedulerError> {
        validate_request_limits(self)?;
        validate_memory_limits(self)?;
        validate_token_limits(self)?;
        validate_quantum_limits(self)?;
        Ok(self)
    }
}

/// Row workspace bytes that one request owns at once, sized by its prompt.
///
/// A dense chunked prefill of `p` prompt tokens holds one chunk of `min(p, c)` rows and a
/// tail of fewer than `c` rows, where `c` is `prefill_chunk_rows`. Decode and batch
/// workspaces do not grow with the prompt and sit in `fixed_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestWorkspace {
    pub fixed_bytes: u64,
    /// Prefill activation bytes per prefill row. Zero when prefill holds no rows.
    pub prefill_row_bytes: u64,
    pub prefill_chunk_rows: NonZeroU64,
}

impl Default for RequestWorkspace {
    fn default() -> Self {
        Self {
            fixed_bytes: 0,
            prefill_row_bytes: 0,
            prefill_chunk_rows: NonZeroU64::MIN,
        }
    }
}

impl RequestWorkspace {
    /// Returns the most prefill rows that one prefill of `prompt_tokens` tokens holds at once.
    ///
    /// The bound grows with `prompt_tokens`, so it also covers a prefill of any suffix.
    #[must_use]
    pub fn prefill_rows(self, prompt_tokens: u64) -> u64 {
        let chunk = self.prefill_chunk_rows.get();
        let full = prompt_tokens.min(chunk);
        full + (prompt_tokens - full).min(chunk - 1)
    }

    /// Returns the workspace bytes that a request with `prompt_tokens` prompt tokens owns at once.
    pub fn bytes(self, prompt_tokens: u64) -> Option<u64> {
        self.prefill_row_bytes
            .checked_mul(self.prefill_rows(prompt_tokens))?
            .checked_add(self.fixed_bytes)
    }
}

/// Memory outside KV that admission promises for one request, sized by the request.
///
/// Admission charges `workspace` once per request at the request's prompt length. It
/// charges the metadata terms once per state copy at the request's context, which is
/// `prompt_tokens + max_output_tokens`. A short request therefore promises less than one at
/// the context limit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestMemoryPromise {
    pub workspace: RequestWorkspace,
    /// Host metadata bytes per state copy that do not grow with the context.
    pub fixed_metadata_bytes: u64,
    /// Host metadata bytes per state copy for each context token.
    pub metadata_token_bytes: u64,
}

impl RequestMemoryPromise {
    /// Returns the host metadata bytes that one state copy promises at `context_tokens`.
    pub fn metadata_bytes(self, context_tokens: u64) -> Option<u64> {
        self.metadata_token_bytes
            .checked_mul(context_tokens)?
            .checked_add(self.fixed_metadata_bytes)
    }
}

fn validate_request_limits(policy: SchedulerPolicy) -> Result<(), SchedulerError> {
    if policy.max_active_requests == 0
        || policy.max_queued_requests == 0
        || policy.max_batch_requests == 0
    {
        return Err(SchedulerError::InvalidPolicy(
            "request limits must be nonzero",
        ));
    }
    Ok(())
}

fn validate_memory_limits(policy: SchedulerPolicy) -> Result<(), SchedulerError> {
    if policy.max_reserved_kv_bytes == 0
        || policy.kv_bytes_per_token == 0
        || policy.kv_page_tokens == 0
    {
        return Err(SchedulerError::InvalidPolicy(
            "KV byte limits must be nonzero",
        ));
    }
    Ok(())
}

fn validate_token_limits(policy: SchedulerPolicy) -> Result<(), SchedulerError> {
    if policy.max_prompt_tokens == 0 || policy.max_output_tokens == 0 {
        return Err(SchedulerError::InvalidPolicy(
            "token limits must be nonzero",
        ));
    }
    Ok(())
}

fn validate_quantum_limits(policy: SchedulerPolicy) -> Result<(), SchedulerError> {
    if policy.service_quantum_tokens == 0 || policy.prefill_chunk_tokens == 0 {
        return Err(SchedulerError::InvalidPolicy(
            "service and prefill quanta must be nonzero",
        ));
    }
    if policy
        .service_quantum_tokens
        .checked_mul(policy.max_batch_requests)
        .is_none()
    {
        return Err(SchedulerError::InvalidPolicy(
            "decode quantum token budget must fit u32",
        ));
    }
    Ok(())
}

/// The measured duration target and token floor for adaptive prefill.
///
/// Above the quantum, the next limit is `max(min, floor(tokens * quantum / elapsed))`.
/// At most half the quantum, the limit doubles, capped at the policy chunk size.
/// Other durations keep the limit. The token floor cannot exceed the policy chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillQuantum {
    pub quantum_ns: NonZeroU64,
    pub min_chunk_tokens: NonZeroU32,
}

/// Selects fixed policy chunks or adaptation from measured prefill durations.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PrefillChunking {
    #[default]
    Fixed,
    Adaptive(PrefillQuantum),
}

impl PrefillQuantum {
    fn next_limit(self, limit: u32, tokens: u32, elapsed_ns: u64, cap: u32) -> u32 {
        let quantum_ns = self.quantum_ns.get();
        if elapsed_ns > quantum_ns {
            let scaled = u128::from(tokens) * u128::from(quantum_ns) / u128::from(elapsed_ns);
            return u32::try_from(scaled)
                .expect("shrinking a u32 token count fits u32")
                .max(self.min_chunk_tokens.get());
        }
        if elapsed_ns <= quantum_ns / 2 {
            return limit.saturating_mul(2).min(cap);
        }
        limit
    }
}

/// One bounded request submitted to the scheduler.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestSpec {
    pub id: RequestId,
    pub arrival_ns: u64,
    pub prompt_tokens: u64,
    pub prefix_reused_tokens: u64,
    /// Peak live recurrent copies owned by this request, including retained device snapshots.
    /// Defaults to one. Existing prefix owners retain their own charge.
    #[serde(default = "default_session_state_copies")]
    pub session_state_copies: NonZeroU64,
    pub max_output_tokens: u64,
    pub priority: u16,
    pub deadline_ns: Option<u64>,
    /// Number of rows one decode step of this request runs.
    /// Defaults to one.
    #[serde(default = "default_decode_width")]
    pub decode_width: NonZeroU32,
    /// Runtime memory bounds for private child growth and restored source state.
    ///
    /// Without a plan, admission rounds private tokens together.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_plan: Option<SessionMemoryPlan>,
}

const fn default_session_state_copies() -> NonZeroU64 {
    NonZeroU64::MIN
}

const fn default_decode_width() -> NonZeroU32 {
    NonZeroU32::MIN
}

/// The stable identity of one request group.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct GroupId(pub u64);

/// Additional device bytes beyond one member's KV and recurrent copy reservation.
///
/// Slabs and checkpoints already counted in `session_state_copies` are excluded.
/// `workspace_bytes` is the member's share of the row workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReservationTerms {
    pub slab_bytes: u64,
    pub checkpoint_bytes: u64,
    pub workspace_bytes: u64,
}

/// Requests that the scheduler admits together or not at all.
///
/// A member's `prompt_tokens - prefix_reused_tokens + max_output_tokens`
/// bounds its private KV. The parent's prompt extension is a member like the
/// branches. Every member also reserves `terms`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestGroup {
    pub id: GroupId,
    pub members: Vec<RequestSpec>,
    pub terms: ReservationTerms,
}

/// A typed overload or request-bound rejection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AdmissionReject {
    ActiveLimit,
    QueueLimit,
    KvCapacity,
    PromptLimit,
    OutputLimit,
    DecodeWidthLimit,
    InvalidPrefix,
    InvalidPriority,
    ExpiredDeadline,
}

/// The result of one admission attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "kebab-case")]
pub enum AdmissionOutcome {
    Admitted { reserved_kv_bytes: u64 },
    Rejected { reason: AdmissionReject },
}

/// The terminal or runnable state of one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RequestStatus {
    Queued,
    Running,
    Finished,
    Cancelled,
    DeadlineExpired,
    Rejected,
}

impl RequestStatus {
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Finished | Self::Cancelled | Self::DeadlineExpired | Self::Rejected
        )
    }
}

/// One resident transaction selected for execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dispatch {
    pub request_id: RequestId,
    pub token_budget: u32,
    pub dispatch_ns: u64,
    #[serde(default)]
    pub kind: DispatchKind,
}

/// The work selected for one scheduler transaction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DispatchKind {
    /// Evaluates one bounded prompt chunk and emits no generated token.
    Prefill,
    /// Evaluates one or more generated tokens.
    #[default]
    Decode,
}

/// The result committed at one transaction boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantumCompletion {
    pub request_id: RequestId,
    pub emitted_tokens: u32,
    pub status: RequestStatus,
}

/// Aggregate scheduler counters.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerStats {
    pub admission_attempts: u64,
    pub admitted_requests: u64,
    pub rejected_requests: u64,
    pub dispatched_quanta: u64,
    pub dispatched_batches: u64,
    #[serde(default)]
    pub prefill_chunks: u64,
    #[serde(default)]
    pub prefill_tokens: u64,
    #[serde(default)]
    pub decode_quanta: u64,
    pub emitted_tokens: u64,
    pub completed_requests: u64,
    pub cancelled_requests: u64,
    pub expired_requests: u64,
    pub max_queue_depth: u32,
    pub max_batch_width: u32,
    pub max_reserved_kv_bytes: u64,
    pub max_cancellation_overshoot_tokens: u32,
}

/// An invalid scheduler transition or configuration.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SchedulerError {
    #[error("session memory {0}")]
    Memory(#[from] MemoryError),
    #[error("invalid scheduler policy: {0}")]
    InvalidPolicy(&'static str),
    #[error("request {0:?} already exists")]
    DuplicateRequest(RequestId),
    #[error("group {0:?} is empty")]
    EmptyGroup(GroupId),
    #[error("group {0:?} already exists")]
    DuplicateGroup(GroupId),
    #[error("group {0:?} does not exist")]
    UnknownGroup(GroupId),
    #[error("request {0:?} does not exist")]
    UnknownRequest(RequestId),
    #[error("request {0:?} has not arrived")]
    FutureArrival(RequestId),
    #[error("request {0:?} is not running")]
    NotRunning(RequestId),
    #[error("request {id:?} emitted {emitted} tokens with a budget of {budget}")]
    QuantumExceeded {
        id: RequestId,
        emitted: u32,
        budget: u32,
    },
    #[error("prefill request {0:?} emitted generated tokens")]
    PrefillEmittedTokens(RequestId),
    #[error("prefill request {0:?} requires explicit progress")]
    PrefillProgressRequired(RequestId),
    #[error("request {0:?} is not running a prefill dispatch")]
    NotPrefill(RequestId),
    #[error("a scheduler transaction is already running")]
    DispatchInFlight,
    #[error("scheduler byte or token accounting overflowed")]
    AccountingOverflow,
    #[error("the scheduler memory ledger is already bound")]
    MemoryLedgerBound,
    #[error("service trace schema {0} is not supported")]
    TraceSchema(u32),
    #[error("service trace is invalid: {0}")]
    InvalidTrace(String),
    #[error("service trace JSON failed: {0}")]
    Json(String),
    #[error("scheduler does not support {0}")]
    Unsupported(&'static str),
}

#[derive(Debug, Clone)]
struct RequestState {
    spec: RequestSpec,
    status: RequestStatus,
    reserved_kv_bytes: u64,
    memory_reservation: Option<SessionMemoryReservation>,
    remaining_prefill_tokens: u64,
    remaining_tokens: u64,
    emitted_tokens: u64,
    /// Virtual runtime charges prefill tokens and `min(emitted_tokens, service_quantum_tokens)` decode
    /// steps because a decode step's GPU time depends weakly on row count, so equal step shares
    /// approximate equal GPU time.
    /// The decode charge is an upper bound, exact for width one or a full quantum of steps.
    /// It can overcharge only dispatches that finish a request early or have a smaller final budget.
    virtual_runtime: u128,
    sequence: u64,
    cancellation_requested: bool,
}

/// Schedules resident request batches under page-rounded KV admission.
#[derive(Debug)]
pub struct ContinuousScheduler {
    policy: SchedulerPolicy,
    prefill_chunking: PrefillChunking,
    prefill_chunk_limit: u32,
    requests: BTreeMap<RequestId, RequestState>,
    groups: BTreeMap<GroupId, Vec<RequestId>>,
    running: BTreeMap<RequestId, Dispatch>,
    expired: Vec<RequestId>,
    next_sequence: u64,
    stats: SchedulerStats,
    memory_ledger: RefCell<SessionMemoryLedger>,
}

/// Runtime memory bounds that determine one request's reservation.
///
/// The caller supplies bounds for the model and executor. The scheduler checks the
/// reservation arithmetic and ledger limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionMemoryPlan {
    /// Children that each own private KV growth.
    pub children: NonZeroU64,
    /// Exact saved KV bytes that the request restores.
    pub restored_kv_bytes: u64,
    /// Host metadata bytes that the source session's leases need beyond the per-copy promise.
    ///
    /// A fork, prefix reuse, wake, or restore sizes its metadata lease by the source history,
    /// which can exceed the request's own context. Zero when the request has no source.
    pub source_metadata_bytes: u64,
}

impl SessionMemoryPlan {
    /// Returns a plan for `children` children without restored KV or a source session.
    #[must_use]
    pub const fn children(children: NonZeroU64) -> Self {
        Self {
            children,
            restored_kv_bytes: 0,
            source_metadata_bytes: 0,
        }
    }
}

impl Drop for ContinuousScheduler {
    fn drop(&mut self) {
        for state in self.requests.values() {
            if let Some(reservation) = &state.memory_reservation {
                let _ = reservation.set_promised(0);
            }
        }
    }
}

impl ContinuousScheduler {
    pub fn new(policy: SchedulerPolicy) -> Result<Self, SchedulerError> {
        let policy = policy.validate()?;
        let ledger = SessionMemoryLedger::new();
        ledger.set_limit(policy.max_reserved_kv_bytes)?;
        Ok(Self {
            policy,
            prefill_chunking: PrefillChunking::Fixed,
            prefill_chunk_limit: policy.prefill_chunk_tokens,
            requests: BTreeMap::new(),
            groups: BTreeMap::new(),
            running: BTreeMap::new(),
            expired: Vec::new(),
            next_sequence: 0,
            stats: SchedulerStats::default(),
            memory_ledger: RefCell::new(ledger),
        })
    }

    /// Binds physical session allocation accounting before admitting requests.
    pub fn bind_memory_ledger(&self, ledger: SessionMemoryLedger) -> Result<(), SchedulerError> {
        if self.memory_ledger.borrow().same_as(&ledger) {
            return Ok(());
        }
        if !self.requests.is_empty() || self.memory_ledger.borrow().total_bytes() != 0 {
            return Err(SchedulerError::MemoryLedgerBound);
        }
        ledger.set_limit(self.policy.max_reserved_kv_bytes)?;
        *self.memory_ledger.borrow_mut() = ledger;
        Ok(())
    }

    /// Selects prefill chunking and resets the limit to the policy chunk size.
    pub fn with_prefill_chunking(
        mut self,
        chunking: PrefillChunking,
    ) -> Result<Self, SchedulerError> {
        if let PrefillChunking::Adaptive(quantum) = chunking {
            if quantum.min_chunk_tokens.get() > self.policy.prefill_chunk_tokens {
                return Err(SchedulerError::InvalidPolicy(
                    "minimum prefill chunk exceeds the policy chunk",
                ));
            }
        }
        self.prefill_chunking = chunking;
        self.prefill_chunk_limit = self.policy.prefill_chunk_tokens;
        Ok(self)
    }

    pub fn admit(
        &mut self,
        spec: RequestSpec,
        now_ns: u64,
    ) -> Result<AdmissionOutcome, SchedulerError> {
        if self.requests.contains_key(&spec.id)
            || self.memory_ledger.borrow().reservation(spec.id).is_some()
        {
            return Err(SchedulerError::DuplicateRequest(spec.id));
        }
        if spec.arrival_ns > now_ns {
            return Err(SchedulerError::FutureArrival(spec.id));
        }
        let outcome = self.check_admission(&spec, now_ns)?;
        self.insert_request(spec, outcome)?;
        self.stats.admission_attempts += 1;
        match outcome {
            AdmissionOutcome::Rejected { .. } => self.stats.rejected_requests += 1,
            AdmissionOutcome::Admitted { .. } => {
                self.stats.admitted_requests += 1;
                self.update_high_watermarks();
            }
        }
        Ok(outcome)
    }

    /// Admits every group member together with its full reservation, or rejects all.
    ///
    /// Structural and accounting errors leave the scheduler unchanged.
    pub fn admit_group(
        &mut self,
        group: &RequestGroup,
        now_ns: u64,
    ) -> Result<AdmissionOutcome, SchedulerError> {
        self.validate_group(group, now_ns)?;
        let (outcome, reservations) = self.plan_group_admission(group, now_ns)?;
        let count =
            u64::try_from(group.members.len()).map_err(|_| SchedulerError::AccountingOverflow)?;
        self.next_sequence
            .checked_add(count)
            .ok_or(SchedulerError::AccountingOverflow)?;
        self.commit_group_admission(group, outcome, reservations, count)?;
        Ok(outcome)
    }

    fn commit_group_admission(
        &mut self,
        group: &RequestGroup,
        outcome: AdmissionOutcome,
        reservations: Vec<u64>,
        count: u64,
    ) -> Result<(), SchedulerError> {
        let base_runtime = self.base_runtime();
        match outcome {
            AdmissionOutcome::Rejected { .. } => {
                for member in &group.members {
                    self.insert_request_state(
                        member.clone(),
                        0,
                        RequestStatus::Rejected,
                        None,
                        base_runtime,
                    );
                }
                self.stats.rejected_requests += count;
            }
            AdmissionOutcome::Admitted { .. } => {
                let owners = self
                    .memory_ledger
                    .borrow()
                    .reserve_group(&group.members, &reservations)?;
                for ((member, bytes), owner) in group.members.iter().zip(reservations).zip(owners) {
                    self.insert_request_state(
                        member.clone(),
                        bytes,
                        RequestStatus::Queued,
                        Some(owner),
                        base_runtime,
                    );
                }
                self.groups.insert(
                    group.id,
                    group.members.iter().map(|member| member.id).collect(),
                );
                self.stats.admitted_requests += count;
                self.update_high_watermarks();
            }
        }
        self.stats.admission_attempts += count;
        Ok(())
    }

    fn validate_group(&self, group: &RequestGroup, now_ns: u64) -> Result<(), SchedulerError> {
        if group.members.is_empty() {
            return Err(SchedulerError::EmptyGroup(group.id));
        }
        if self.groups.contains_key(&group.id) {
            return Err(SchedulerError::DuplicateGroup(group.id));
        }
        let mut ids = BTreeSet::new();
        for member in &group.members {
            if self.requests.contains_key(&member.id)
                || self.memory_ledger.borrow().reservation(member.id).is_some()
                || !ids.insert(member.id)
            {
                return Err(SchedulerError::DuplicateRequest(member.id));
            }
            if member.arrival_ns > now_ns {
                return Err(SchedulerError::FutureArrival(member.id));
            }
        }
        Ok(())
    }

    fn plan_group_admission(
        &self,
        group: &RequestGroup,
        now_ns: u64,
    ) -> Result<(AdmissionOutcome, Vec<u64>), SchedulerError> {
        let (active, queued) = self.request_counts();
        let occupied = self.reserved_kv_bytes();
        let mut total = occupied;
        let mut reservations = Vec::with_capacity(group.members.len());
        for (index, member) in group.members.iter().enumerate() {
            let rejection = self
                .basic_admission_rejection(member, now_ns)
                .or_else(|| self.request_limit_rejection(active + index, queued + index));
            if let Some(reason) = rejection {
                return Ok((AdmissionOutcome::Rejected { reason }, Vec::new()));
            }
            let reservation = self.group_member_reservation(member, group.terms)?;
            total = total
                .checked_add(reservation)
                .ok_or(SchedulerError::AccountingOverflow)?;
            if total > self.policy.max_reserved_kv_bytes {
                return Ok((
                    AdmissionOutcome::Rejected {
                        reason: AdmissionReject::KvCapacity,
                    },
                    Vec::new(),
                ));
            }
            reservations.push(reservation);
        }
        Ok((
            AdmissionOutcome::Admitted {
                reserved_kv_bytes: total - occupied,
            },
            reservations,
        ))
    }

    /// Returns one member's page-rounded KV, recurrent copies, and additional `terms`.
    pub fn group_member_reservation(
        &self,
        spec: &RequestSpec,
        terms: ReservationTerms,
    ) -> Result<u64, SchedulerError> {
        [
            terms.slab_bytes,
            terms.checkpoint_bytes,
            terms.workspace_bytes,
        ]
        .into_iter()
        .try_fold(self.reservation_bytes(spec)?, u64::checked_add)
        .ok_or(SchedulerError::AccountingOverflow)
    }

    pub fn dispatch(&mut self, now_ns: u64) -> Result<Option<Dispatch>, SchedulerError> {
        Ok(self.dispatch_batch(now_ns, 1)?.into_iter().next())
    }

    /// Selects at most `limit` requests for one executor batch.
    pub fn dispatch_batch(
        &mut self,
        now_ns: u64,
        limit: u32,
    ) -> Result<Vec<Dispatch>, SchedulerError> {
        self.check_dispatch_state(limit)?;
        self.expire_deadlines(now_ns)?;
        let limit = limit.min(self.policy.max_batch_requests);
        let request_ids = self.select_batch_ids(now_ns, limit);
        let dispatches = self.start_batch(&request_ids, now_ns)?;
        self.record_batch_dispatch(&dispatches)?;
        Ok(dispatches)
    }

    fn check_dispatch_state(&self, limit: u32) -> Result<(), SchedulerError> {
        if !self.running.is_empty() {
            return Err(SchedulerError::DispatchInFlight);
        }
        if limit == 0 {
            return Err(SchedulerError::InvalidPolicy(
                "dispatch batch limit must be nonzero",
            ));
        }
        Ok(())
    }

    fn select_batch_ids(&self, now_ns: u64, limit: u32) -> Vec<RequestId> {
        let mut selected = self
            .requests
            .values()
            .filter(|state| state.status == RequestStatus::Queued)
            .collect::<Vec<_>>();
        selected.sort_by(|left, right| compare_requests(left, right, now_ns, self.policy));
        let max_requests = usize::try_from(limit).unwrap_or(usize::MAX);
        let mut remaining_rows = self.policy.max_batch_requests;
        let mut request_ids = Vec::new();
        for state in selected {
            if request_ids.len() >= max_requests {
                break;
            }
            let request_rows = dispatch_rows(state);
            if request_rows <= remaining_rows {
                remaining_rows -= request_rows;
                request_ids.push(state.spec.id);
            }
        }
        request_ids
    }

    fn start_batch(
        &mut self,
        request_ids: &[RequestId],
        now_ns: u64,
    ) -> Result<Vec<Dispatch>, SchedulerError> {
        let mut dispatches = Vec::with_capacity(request_ids.len());
        for request_id in request_ids.iter().copied() {
            let state = self
                .requests
                .get_mut(&request_id)
                .expect("selected request exists");
            let (remaining, limit, kind) = if state.remaining_prefill_tokens > 0 {
                (
                    state.remaining_prefill_tokens,
                    u64::from(self.prefill_chunk_limit),
                    DispatchKind::Prefill,
                )
            } else {
                let token_limit = u64::from(self.policy.service_quantum_tokens)
                    .checked_mul(u64::from(state.spec.decode_width.get()))
                    .ok_or(SchedulerError::AccountingOverflow)?;
                (state.remaining_tokens, token_limit, DispatchKind::Decode)
            };
            let token_budget = u32::try_from(remaining.min(limit))
                .map_err(|_| SchedulerError::AccountingOverflow)?;
            state.status = RequestStatus::Running;
            let dispatch = Dispatch {
                request_id,
                token_budget,
                dispatch_ns: now_ns,
                kind,
            };
            self.running.insert(request_id, dispatch);
            dispatches.push(dispatch);
        }
        Ok(dispatches)
    }

    fn record_batch_dispatch(&mut self, dispatches: &[Dispatch]) -> Result<(), SchedulerError> {
        if !dispatches.is_empty() {
            self.stats.dispatched_batches += 1;
            self.stats.dispatched_quanta = self
                .stats
                .dispatched_quanta
                .checked_add(u64::try_from(dispatches.len()).unwrap_or(u64::MAX))
                .ok_or(SchedulerError::AccountingOverflow)?;
            self.stats.max_batch_width = self
                .stats
                .max_batch_width
                .max(u32::try_from(dispatches.len()).unwrap_or(u32::MAX));
        }
        Ok(())
    }

    pub fn complete_quantum(
        &mut self,
        request_id: RequestId,
        emitted_tokens: u32,
        eos: bool,
    ) -> Result<QuantumCompletion, SchedulerError> {
        let dispatch = self
            .running
            .get(&request_id)
            .copied()
            .ok_or(SchedulerError::NotRunning(request_id))?;
        if dispatch.kind == DispatchKind::Prefill {
            return Err(SchedulerError::PrefillProgressRequired(request_id));
        }
        let progress_tokens = match dispatch.kind {
            DispatchKind::Decode => emitted_tokens,
            DispatchKind::Prefill => unreachable!("prefill was rejected above"),
        };
        self.complete_quantum_with_progress(request_id, emitted_tokens, progress_tokens, false, eos)
    }

    /// Commits measured prefill progress and adjusts the next chunk limit.
    ///
    /// `elapsed_ns` covers the completed chunk, including any finalization work.
    pub fn complete_prefill(
        &mut self,
        request_id: RequestId,
        processed_tokens: u32,
        ready: bool,
        elapsed_ns: u64,
    ) -> Result<QuantumCompletion, SchedulerError> {
        let dispatch = self
            .running
            .get(&request_id)
            .ok_or(SchedulerError::NotRunning(request_id))?;
        if dispatch.kind != DispatchKind::Prefill {
            return Err(SchedulerError::NotPrefill(request_id));
        }
        let completion =
            self.complete_quantum_with_progress(request_id, 0, processed_tokens, ready, false)?;
        if let PrefillChunking::Adaptive(quantum) = self.prefill_chunking {
            self.prefill_chunk_limit = quantum.next_limit(
                self.prefill_chunk_limit,
                processed_tokens,
                elapsed_ns,
                self.policy.prefill_chunk_tokens,
            );
        }
        Ok(completion)
    }

    /// Commits a dispatch with explicit prompt or decode progress.
    pub fn complete_quantum_with_progress(
        &mut self,
        request_id: RequestId,
        emitted_tokens: u32,
        progress_tokens: u32,
        prefill_ready: bool,
        eos: bool,
    ) -> Result<QuantumCompletion, SchedulerError> {
        let dispatch = self
            .running
            .get(&request_id)
            .copied()
            .ok_or(SchedulerError::NotRunning(request_id))?;
        validate_quantum_completion(dispatch, request_id, emitted_tokens, progress_tokens)?;
        let (terminal, status) = {
            let state = self
                .requests
                .get_mut(&request_id)
                .ok_or(SchedulerError::UnknownRequest(request_id))?;
            apply_quantum_state(
                state,
                &mut self.stats,
                dispatch,
                emitted_tokens,
                progress_tokens,
                prefill_ready,
                self.policy.service_quantum_tokens,
            )?;
            apply_quantum_status(state, &mut self.stats, dispatch.kind, emitted_tokens, eos);
            (state.status.is_terminal(), state.status)
        };
        self.running.remove(&request_id);
        if terminal {
            self.release_request_reservation(request_id)?;
        }
        Ok(QuantumCompletion {
            request_id,
            emitted_tokens,
            status,
        })
    }

    fn insert_request(
        &mut self,
        spec: RequestSpec,
        outcome: AdmissionOutcome,
    ) -> Result<(), SchedulerError> {
        self.next_sequence
            .checked_add(1)
            .ok_or(SchedulerError::AccountingOverflow)?;
        let (reservation, status, memory_reservation) = match outcome {
            AdmissionOutcome::Admitted { reserved_kv_bytes } => {
                let owner = self
                    .memory_ledger
                    .borrow()
                    .reserve_one(spec.id, reserved_kv_bytes)?;
                (reserved_kv_bytes, RequestStatus::Queued, Some(owner))
            }
            AdmissionOutcome::Rejected { .. } => (0, RequestStatus::Rejected, None),
        };
        self.insert_request_state(
            spec,
            reservation,
            status,
            memory_reservation,
            self.base_runtime(),
        );
        Ok(())
    }

    fn base_runtime(&self) -> u128 {
        self.requests
            .values()
            .filter(|state| !state.status.is_terminal())
            .map(|state| state.virtual_runtime)
            .min()
            .unwrap_or(0)
    }

    fn insert_request_state(
        &mut self,
        spec: RequestSpec,
        reservation: u64,
        status: RequestStatus,
        memory_reservation: Option<SessionMemoryReservation>,
        base_runtime: u128,
    ) {
        let sequence = self.next_sequence;
        self.next_sequence += 1;
        let remaining_prefill_tokens = if status == RequestStatus::Queued {
            spec.prompt_tokens - spec.prefix_reused_tokens
        } else {
            0
        };
        // 1024 keeps virtual runtime moving when priority is large.
        let credit = u128::from(
            spec.prefix_reused_tokens
                .min(self.policy.max_prefix_credit_tokens),
        )
        .saturating_mul(1_024)
        .checked_div(u128::from(spec.priority.max(1)))
        .unwrap_or(0);
        let id = spec.id;
        self.requests.insert(
            id,
            RequestState {
                remaining_prefill_tokens,
                remaining_tokens: spec.max_output_tokens,
                spec,
                status,
                reserved_kv_bytes: reservation,
                memory_reservation,
                emitted_tokens: 0,
                virtual_runtime: base_runtime.saturating_sub(credit),
                sequence,
                cancellation_requested: false,
            },
        );
    }

    /// Aborts one running quantum and releases its reservation.
    ///
    /// The executor calls this when it cannot commit a quantum. No emitted
    /// token is recorded.
    pub fn abort_quantum(
        &mut self,
        request_id: RequestId,
    ) -> Result<RequestStatus, SchedulerError> {
        self.running
            .get(&request_id)
            .ok_or(SchedulerError::NotRunning(request_id))?;
        {
            let state = self
                .requests
                .get_mut(&request_id)
                .ok_or(SchedulerError::UnknownRequest(request_id))?;
            state.status = RequestStatus::Cancelled;
            state.cancellation_requested = false;
        }
        self.stats.cancelled_requests += 1;
        self.running.remove(&request_id);
        self.release_request_reservation(request_id)?;
        Ok(RequestStatus::Cancelled)
    }

    pub fn cancel(&mut self, request_id: RequestId) -> Result<RequestStatus, SchedulerError> {
        let (status, transitioned) = {
            let state = self
                .requests
                .get_mut(&request_id)
                .ok_or(SchedulerError::UnknownRequest(request_id))?;
            if state.status == RequestStatus::Queued {
                state.status = RequestStatus::Cancelled;
                (RequestStatus::Cancelled, true)
            } else if state.status == RequestStatus::Running {
                state.cancellation_requested = true;
                (RequestStatus::Running, false)
            } else {
                (state.status, false)
            }
        };
        if transitioned {
            self.stats.cancelled_requests += 1;
            self.release_request_reservation(request_id)?;
        }
        Ok(status)
    }

    fn release_request_reservation(&mut self, request_id: RequestId) -> Result<(), SchedulerError> {
        let state = self
            .requests
            .get_mut(&request_id)
            .ok_or(SchedulerError::UnknownRequest(request_id))?;
        if let Some(reservation) = state.memory_reservation.take() {
            reservation.set_promised(0)?;
        }
        state.reserved_kv_bytes = 0;
        Ok(())
    }

    /// Cancels group members and returns their statuses in member order.
    ///
    /// Running members stop at the next quantum boundary. Terminal members keep their status.
    pub fn cancel_group(
        &mut self,
        group_id: GroupId,
    ) -> Result<Vec<RequestStatus>, SchedulerError> {
        let members = self
            .groups
            .get(&group_id)
            .ok_or(SchedulerError::UnknownGroup(group_id))?
            .clone();
        members.into_iter().map(|id| self.cancel(id)).collect()
    }

    /// Removes terminal requests and groups while retaining cumulative statistics.
    ///
    /// A live group retains every member's status until all members are terminal.
    pub fn prune_terminal(&mut self) {
        self.groups.retain(|_, members| {
            members
                .iter()
                .any(|id| !self.requests[id].status.is_terminal())
        });
        let retained: BTreeSet<_> = self.groups.values().flatten().copied().collect();
        self.requests
            .retain(|id, state| !state.status.is_terminal() || retained.contains(id));
    }

    pub fn status(&self, id: RequestId) -> Option<RequestStatus> {
        self.requests.get(&id).map(|state| state.status)
    }

    /// Takes requests that expired during the last dispatch attempt.
    pub fn take_expired_deadlines(&mut self) -> Vec<RequestId> {
        std::mem::take(&mut self.expired)
    }
    pub fn emitted_tokens(&self, id: RequestId) -> Option<u64> {
        self.requests.get(&id).map(|state| state.emitted_tokens)
    }
    pub fn reserved_kv_bytes(&self) -> u64 {
        self.memory_ledger.borrow().total_bytes()
    }

    /// Returns the allocation owner for a request or its retained buffers.
    pub fn memory_reservation(&self, id: RequestId) -> Option<SessionMemoryReservation> {
        self.memory_ledger.borrow().reservation(id)
    }
    pub const fn stats(&self) -> SchedulerStats {
        self.stats
    }
    pub const fn policy(&self) -> SchedulerPolicy {
        self.policy
    }
    pub fn has_runnable_requests(&self) -> bool {
        self.requests
            .values()
            .any(|state| matches!(state.status, RequestStatus::Queued | RequestStatus::Running))
    }

    /// Checks capacity and limits without changing scheduler state.
    ///
    /// Admission checks duplicate IDs and future arrivals separately.
    pub fn check_admission(
        &self,
        spec: &RequestSpec,
        now_ns: u64,
    ) -> Result<AdmissionOutcome, SchedulerError> {
        if let Some(reason) = self.basic_admission_rejection(spec, now_ns) {
            return Ok(AdmissionOutcome::Rejected { reason });
        }
        let (active, queued) = self.request_counts();
        if let Some(reason) = self.request_limit_rejection(active, queued) {
            return Ok(AdmissionOutcome::Rejected { reason });
        }
        let reservation = self.reservation_bytes(spec)?;
        if self
            .reserved_kv_bytes()
            .checked_add(reservation)
            .ok_or(SchedulerError::AccountingOverflow)?
            > self.policy.max_reserved_kv_bytes
        {
            return Ok(AdmissionOutcome::Rejected {
                reason: AdmissionReject::KvCapacity,
            });
        }
        Ok(AdmissionOutcome::Admitted {
            reserved_kv_bytes: reservation,
        })
    }

    fn request_limit_rejection(&self, active: usize, queued: usize) -> Option<AdmissionReject> {
        if active >= usize::try_from(self.policy.max_active_requests).unwrap_or(usize::MAX) {
            return Some(AdmissionReject::ActiveLimit);
        }
        if queued >= usize::try_from(self.policy.max_queued_requests).unwrap_or(usize::MAX) {
            return Some(AdmissionReject::QueueLimit);
        }
        None
    }

    fn basic_admission_rejection(
        &self,
        spec: &RequestSpec,
        now_ns: u64,
    ) -> Option<AdmissionReject> {
        if spec.prefix_reused_tokens > spec.prompt_tokens {
            return Some(AdmissionReject::InvalidPrefix);
        }
        if spec.prompt_tokens > self.policy.max_prompt_tokens {
            return Some(AdmissionReject::PromptLimit);
        }
        if spec.max_output_tokens == 0 || spec.max_output_tokens > self.policy.max_output_tokens {
            return Some(AdmissionReject::OutputLimit);
        }
        if spec.decode_width.get() > self.policy.max_batch_requests {
            return Some(AdmissionReject::DecodeWidthLimit);
        }
        // Virtual runtime divides by priority, so zero is undefined. The
        // allowed range is 1 through 100.
        if spec.priority == 0 || spec.priority > 100 {
            return Some(AdmissionReject::InvalidPriority);
        }
        spec.deadline_ns
            .is_some_and(|deadline| deadline <= now_ns)
            .then_some(AdmissionReject::ExpiredDeadline)
    }

    fn request_counts(&self) -> (usize, usize) {
        let active = self
            .requests
            .values()
            .filter(|state| !state.status.is_terminal())
            .count();
        let queued = self
            .requests
            .values()
            .filter(|state| state.status == RequestStatus::Queued)
            .count();
        (active, queued)
    }

    fn reservation_bytes(&self, spec: &RequestSpec) -> Result<u64, SchedulerError> {
        if let Some(plan) = spec.memory_plan {
            return self.configured_reservation_bytes(spec, plan);
        }
        let state = self.state_reservation_bytes(spec, 0, 0)?;
        self.private_kv_reservation_bytes(spec)?
            .checked_add(state)
            .ok_or(SchedulerError::AccountingOverflow)
    }

    /// Returns per-copy state, position, and metadata bytes plus the request workspace.
    ///
    /// Each copy promises its metadata at the request context. `source_metadata_bytes` adds
    /// once.
    fn state_reservation_bytes(
        &self,
        spec: &RequestSpec,
        position_bytes: u64,
        source_metadata_bytes: u64,
    ) -> Result<u64, SchedulerError> {
        let memory = self.policy.request_memory;
        let metadata = spec
            .prompt_tokens
            .checked_add(spec.max_output_tokens)
            .and_then(|context| memory.metadata_bytes(context));
        let workspace = memory
            .workspace
            .bytes(spec.prompt_tokens)
            .and_then(|bytes| bytes.checked_add(source_metadata_bytes));
        self.policy
            .session_state_bytes
            .checked_add(position_bytes)
            .zip(metadata)
            .and_then(|(bytes, metadata)| bytes.checked_add(metadata))
            .and_then(|bytes| bytes.checked_mul(spec.session_state_copies.get()))
            .zip(workspace)
            .and_then(|(bytes, workspace)| bytes.checked_add(workspace))
            .ok_or(SchedulerError::AccountingOverflow)
    }

    fn configured_reservation_bytes(
        &self,
        spec: &RequestSpec,
        plan: SessionMemoryPlan,
    ) -> Result<u64, SchedulerError> {
        let position_bytes =
            crate::session_position_bytes().map_err(|_| SchedulerError::AccountingOverflow)?;
        let state_bytes =
            self.state_reservation_bytes(spec, position_bytes, plan.source_metadata_bytes)?;
        let kv_bytes = self.configured_kv_reservation_bytes(spec, plan.children)?;
        state_bytes
            .checked_add(kv_bytes)
            .and_then(|bytes| bytes.checked_add(plan.restored_kv_bytes))
            .ok_or(SchedulerError::AccountingOverflow)
    }

    fn configured_kv_reservation_bytes(
        &self,
        spec: &RequestSpec,
        children: NonZeroU64,
    ) -> Result<u64, SchedulerError> {
        let prompt_tokens = spec
            .prompt_tokens
            .checked_sub(spec.prefix_reused_tokens)
            .ok_or(SchedulerError::AccountingOverflow)?;
        let child_count = children.get();
        let child_output = ceil_div(spec.max_output_tokens, child_count)?;
        let parent_bytes = self.rounded_kv_bytes(prompt_tokens)?;
        let child_bytes = self.rounded_kv_bytes(child_output)?;
        parent_bytes
            .checked_add(
                child_bytes
                    .checked_mul(child_count)
                    .ok_or(SchedulerError::AccountingOverflow)?,
            )
            .ok_or(SchedulerError::AccountingOverflow)
    }

    fn rounded_kv_bytes(&self, tokens: u64) -> Result<u64, SchedulerError> {
        let pages = ceil_div(tokens, self.policy.kv_page_tokens)?;
        pages
            .checked_mul(self.policy.kv_page_tokens)
            .and_then(|tokens| tokens.checked_mul(self.policy.kv_bytes_per_token))
            .ok_or(SchedulerError::AccountingOverflow)
    }

    fn private_kv_reservation_bytes(&self, spec: &RequestSpec) -> Result<u64, SchedulerError> {
        let tokens = spec
            .prompt_tokens
            .checked_sub(spec.prefix_reused_tokens)
            .and_then(|tokens| tokens.checked_add(spec.max_output_tokens))
            .ok_or(SchedulerError::AccountingOverflow)?;
        self.rounded_kv_bytes(tokens)
    }

    fn expire_deadlines(&mut self, now_ns: u64) -> Result<(), SchedulerError> {
        let ids: Vec<_> = self
            .requests
            .values()
            .filter(|state| {
                state.status == RequestStatus::Queued
                    && state
                        .spec
                        .deadline_ns
                        .is_some_and(|deadline| deadline <= now_ns)
            })
            .map(|state| state.spec.id)
            .collect();
        for id in ids {
            self.requests
                .get_mut(&id)
                .expect("expired request exists")
                .status = RequestStatus::DeadlineExpired;
            self.stats.expired_requests += 1;
            self.expired.push(id);
            self.release_request_reservation(id)?;
        }
        Ok(())
    }

    fn update_high_watermarks(&mut self) {
        let depth = self
            .requests
            .values()
            .filter(|state| state.status == RequestStatus::Queued)
            .count();
        self.stats.max_queue_depth = self
            .stats
            .max_queue_depth
            .max(u32::try_from(depth).unwrap_or(u32::MAX));
        self.stats.max_reserved_kv_bytes = self
            .stats
            .max_reserved_kv_bytes
            .max(self.reserved_kv_bytes());
    }
}

fn dispatch_rows(state: &RequestState) -> u32 {
    if state.remaining_prefill_tokens > 0 {
        1
    } else {
        state.spec.decode_width.get()
    }
}

fn validate_quantum_completion(
    dispatch: Dispatch,
    request_id: RequestId,
    emitted_tokens: u32,
    progress_tokens: u32,
) -> Result<(), SchedulerError> {
    if emitted_tokens > dispatch.token_budget || progress_tokens > dispatch.token_budget {
        return Err(SchedulerError::QuantumExceeded {
            id: request_id,
            emitted: emitted_tokens.max(progress_tokens),
            budget: dispatch.token_budget,
        });
    }
    if dispatch.kind == DispatchKind::Prefill && emitted_tokens != 0 {
        return Err(SchedulerError::PrefillEmittedTokens(request_id));
    }
    if dispatch.kind == DispatchKind::Decode && progress_tokens != emitted_tokens {
        return Err(SchedulerError::QuantumExceeded {
            id: request_id,
            emitted: progress_tokens,
            budget: dispatch.token_budget,
        });
    }
    Ok(())
}

fn ceil_div(value: u64, divisor: u64) -> Result<u64, SchedulerError> {
    if divisor == 0 {
        return Err(SchedulerError::AccountingOverflow);
    }
    value
        .checked_add(divisor - 1)
        .and_then(|value| value.checked_div(divisor))
        .ok_or(SchedulerError::AccountingOverflow)
}

// Deadlines inside urgent_window_ns preempt virtual-runtime order.
fn compare_requests(
    left: &RequestState,
    right: &RequestState,
    now_ns: u64,
    policy: SchedulerPolicy,
) -> Ordering {
    let limit = now_ns.saturating_add(policy.urgent_window_ns);
    let left_urgent = left
        .spec
        .deadline_ns
        .is_some_and(|deadline| deadline <= limit);
    let right_urgent = right
        .spec
        .deadline_ns
        .is_some_and(|deadline| deadline <= limit);
    right_urgent.cmp(&left_urgent).then_with(|| {
        if left_urgent && right_urgent {
            left.spec
                .deadline_ns
                .cmp(&right.spec.deadline_ns)
                .then_with(|| left.virtual_runtime.cmp(&right.virtual_runtime))
                .then_with(|| left.sequence.cmp(&right.sequence))
        } else {
            left.virtual_runtime
                .cmp(&right.virtual_runtime)
                .then_with(|| right.spec.priority.cmp(&left.spec.priority))
                .then_with(|| left.sequence.cmp(&right.sequence))
        }
    })
}

fn apply_quantum_state(
    state: &mut RequestState,
    stats: &mut SchedulerStats,
    dispatch: Dispatch,
    emitted_tokens: u32,
    progress_tokens: u32,
    prefill_ready: bool,
    service_quantum_tokens: u32,
) -> Result<(), SchedulerError> {
    let virtual_progress = match dispatch.kind {
        DispatchKind::Prefill => {
            apply_prefill_progress(state, stats, progress_tokens, prefill_ready)?
        }
        DispatchKind::Decode => {
            apply_decode_progress(state, stats, emitted_tokens, service_quantum_tokens)?
        }
    };
    state.virtual_runtime = state
        .virtual_runtime
        .checked_add(
            u128::from(virtual_progress)
                .saturating_mul(1_024)
                .div_ceil(u128::from(state.spec.priority)),
        )
        .ok_or(SchedulerError::AccountingOverflow)?;
    stats.emitted_tokens = stats
        .emitted_tokens
        .checked_add(u64::from(emitted_tokens))
        .ok_or(SchedulerError::AccountingOverflow)?;
    Ok(())
}

fn apply_prefill_progress(
    state: &mut RequestState,
    stats: &mut SchedulerStats,
    progress_tokens: u32,
    ready: bool,
) -> Result<u64, SchedulerError> {
    state.remaining_prefill_tokens = if ready {
        0
    } else {
        state
            .remaining_prefill_tokens
            .checked_sub(u64::from(progress_tokens))
            .ok_or(SchedulerError::AccountingOverflow)?
    };
    stats.prefill_chunks = stats
        .prefill_chunks
        .checked_add(1)
        .ok_or(SchedulerError::AccountingOverflow)?;
    stats.prefill_tokens = stats
        .prefill_tokens
        .checked_add(u64::from(progress_tokens))
        .ok_or(SchedulerError::AccountingOverflow)?;
    Ok(u64::from(progress_tokens))
}

fn apply_decode_progress(
    state: &mut RequestState,
    stats: &mut SchedulerStats,
    emitted_tokens: u32,
    service_quantum_tokens: u32,
) -> Result<u64, SchedulerError> {
    state.remaining_tokens -= u64::from(emitted_tokens);
    stats.decode_quanta = stats
        .decode_quanta
        .checked_add(1)
        .ok_or(SchedulerError::AccountingOverflow)?;
    state.emitted_tokens = state
        .emitted_tokens
        .checked_add(u64::from(emitted_tokens))
        .ok_or(SchedulerError::AccountingOverflow)?;
    Ok(u64::from(emitted_tokens.min(service_quantum_tokens)))
}

fn apply_quantum_status(
    state: &mut RequestState,
    stats: &mut SchedulerStats,
    kind: DispatchKind,
    emitted_tokens: u32,
    eos: bool,
) {
    if state.cancellation_requested {
        state.status = RequestStatus::Cancelled;
        stats.cancelled_requests += 1;
        stats.max_cancellation_overshoot_tokens =
            stats.max_cancellation_overshoot_tokens.max(emitted_tokens);
    } else if kind == DispatchKind::Prefill {
        state.status = RequestStatus::Queued;
    } else if eos || state.remaining_tokens == 0 {
        state.status = RequestStatus::Finished;
        stats.completed_requests += 1;
    } else {
        state.status = RequestStatus::Queued;
    }
}

#[cfg(test)]
mod tests;
