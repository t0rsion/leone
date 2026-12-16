use leone::{
    AllocationContext, MemoryAccounting, MemoryAllocation, MemoryBudget, MemoryClass, MemoryError,
    MemoryReservation, MemoryTracker, MemoryTrackerRoot,
};
use std::num::NonZeroU64;
#[cfg(target_os = "macos")]
use std::process::Command;
use thiserror::Error;

/// Numerator for the automatic four-fifths capacity policy.
pub const AUTO_HEADROOM_NUMERATOR: u64 = 4;
/// Denominator for the automatic four-fifths capacity policy.
pub const AUTO_HEADROOM_DENOMINATOR: u64 = 5;

/// Reserves a finite service limit automatically or uses an explicit byte count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetRequest {
    Auto,
    Bytes(NonZeroU64),
}

impl BudgetRequest {
    /// Parses `auto` or a positive decimal byte count.
    pub fn parse(value: &str) -> Result<Self, BudgetRequestError> {
        if value == "auto" {
            return Ok(Self::Auto);
        }
        let bytes = value
            .parse::<u64>()
            .map_err(|_| BudgetRequestError::InvalidNumber)?;
        NonZeroU64::new(bytes)
            .map(Self::Bytes)
            .ok_or(BudgetRequestError::Zero)
    }

    fn is_explicit(self) -> bool {
        matches!(self, Self::Bytes(_))
    }
}

/// Reports an invalid finite service limit request.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum BudgetRequestError {
    #[error("budget request is not a positive decimal byte count")]
    InvalidNumber,
    #[error("budget request must be nonzero")]
    Zero,
}

/// Service limits that are resolved before model loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServiceBudgetArgs {
    pub memory: BudgetRequest,
    pub host: BudgetRequest,
    pub kv_reservation: BudgetRequest,
}

impl Default for ServiceBudgetArgs {
    fn default() -> Self {
        Self {
            memory: BudgetRequest::Auto,
            host: BudgetRequest::Auto,
            kv_reservation: BudgetRequest::Auto,
        }
    }
}

/// Describes the physical memory topology used by the service policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryTopology {
    Discrete,
    Unified,
    Cpu,
}

/// Reports an unavailable capacity observation without inventing a byte count.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum ObservationUnavailable {
    #[error("the platform has no supported memory observation")]
    UnsupportedPlatform,
    #[error("the memory observation source is unavailable")]
    SourceUnavailable,
    #[error("the memory observation source returned malformed data")]
    Malformed,
    #[error("the memory observation is internally inconsistent")]
    Inconsistent,
}

/// Reports a host observation or its typed unavailable state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostMemoryObservation {
    Available {
        total_bytes: u64,
        available_bytes: u64,
        source: HostMemorySource,
        semantics: HostMemorySemantics,
    },
    Unavailable {
        reason: ObservationUnavailable,
    },
}

/// Identifies the operating system source for a host observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostMemorySource {
    LinuxMeminfo,
    MacVmStat,
}

/// Describes how an operating system produced the host capacity estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostMemorySemantics {
    /// Linux `MemAvailable`, which is a kernel estimate rather than a free-page count.
    KernelAvailableEstimate,
    /// macOS free and file-backed pages from one `vm_stat` snapshot.
    ReclaimablePagesEstimate,
    /// macOS free pages when file-backed pages are absent from `vm_stat`.
    FreePagesOnly,
}

/// Reports backend capacity without calling guidance free memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendCapacityObservation {
    Discrete {
        total_bytes: u64,
        available_bytes: u64,
    },
    Recommended {
        working_set_bytes: u64,
        current_allocated_bytes: u64,
        unified_memory: bool,
    },
    Cpu,
    Unavailable {
        reason: ObservationUnavailable,
    },
}

/// Inputs collected before service policy resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServiceMemoryInputs {
    pub topology: MemoryTopology,
    pub backend: BackendCapacityObservation,
    pub host: HostMemoryObservation,
    pub backend_owned_bytes: u64,
    pub host_owned_bytes: u64,
}

/// Resolved finite backend and host limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServiceMemoryPools {
    Discrete {
        backend_bytes: NonZeroU64,
        host_bytes: NonZeroU64,
    },
    Shared {
        combined_bytes: NonZeroU64,
        host_bytes: NonZeroU64,
    },
}

impl ServiceMemoryPools {
    /// Returns the limit that includes backend and host storage for this pool.
    pub fn combined_bytes(self) -> NonZeroU64 {
        match self {
            Self::Discrete { backend_bytes, .. } => backend_bytes,
            Self::Shared { combined_bytes, .. } => combined_bytes,
        }
    }

    /// Returns the independent host storage limit.
    pub fn host_bytes(self) -> NonZeroU64 {
        match self {
            Self::Discrete { host_bytes, .. } | Self::Shared { host_bytes, .. } => host_bytes,
        }
    }
}

/// A finite policy suitable for pre-load backend configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServiceMemoryPolicy {
    pools: ServiceMemoryPools,
    kv_reservation: BudgetRequest,
}

impl ServiceMemoryPolicy {
    /// Returns the resolved pool limits.
    pub fn pools(self) -> ServiceMemoryPools {
        self.pools
    }

    /// Returns the host limit used by a host allocation ledger.
    pub fn host_budget(self) -> NonZeroU64 {
        self.pools.host_bytes()
    }

    /// Returns the combined parent budget for unified and CPU pools.
    ///
    /// The caller creates one shared tracker root from this value before loading.
    pub fn shared_budget(self) -> Option<MemoryBudget> {
        match self.pools {
            ServiceMemoryPools::Discrete { .. } => None,
            ServiceMemoryPools::Shared { combined_bytes, .. } => {
                Some(MemoryBudget::Bytes(combined_bytes))
            }
        }
    }

    /// Returns the logical KV reservation request for post-load resolution.
    pub fn kv_reservation(self) -> BudgetRequest {
        self.kv_reservation
    }
}

/// Resolves finite service limits from observations and requests.
pub fn resolve_policy(
    args: ServiceBudgetArgs,
    inputs: ServiceMemoryInputs,
) -> Result<ServiceMemoryPolicy, MemoryPolicyError> {
    let host = host_capacity(inputs.host)?;
    let combined_owned = checked_add(
        inputs.backend_owned_bytes,
        inputs.host_owned_bytes,
        "owned service memory",
    )?;
    let host_limit = resolve_limit(args.host, host, inputs.host_owned_bytes, "host")?;
    let result = match inputs.topology {
        MemoryTopology::Discrete => resolve_discrete(args, inputs, host_limit),
        MemoryTopology::Unified => resolve_unified(args, inputs, host, host_limit, combined_owned),
        MemoryTopology::Cpu => resolve_cpu(args, inputs, host, host_limit, combined_owned),
    }?;
    if result.pools.host_bytes().get() < inputs.host_owned_bytes {
        return Err(MemoryPolicyError::HostBelowOwned {
            requested: result.pools.host_bytes().get(),
            owned: inputs.host_owned_bytes,
        });
    }
    Ok(result)
}

/// Bytes that one admitted session promises, by term.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SessionPayload {
    pub kv_bytes_per_token: u64,
    /// KV growth unit. A session reserves its context rounded up to whole pages.
    pub kv_page_tokens: u64,
    /// Recurrent state bytes per sequence copy.
    pub state_bytes: u64,
    /// Sequence copies one single-choice request owns, such as a session and its candidate.
    pub copies: u64,
    /// Host KV metadata bound per sequence copy.
    pub metadata_bytes: u64,
    /// Row workspace bound per request.
    pub request_workspace_bytes: u64,
}

/// Resolves a logical KV and recurrent state reservation after model loading.
///
/// Each session reserves the full context of KV, one request workspace, and
/// `copies` sequence copies. Each copy holds state, metadata, and a device position.
pub fn resolve_kv_reservation(
    request: BudgetRequest,
    session_payload: SessionPayload,
    context_limit: u64,
    max_active_requests: u64,
    backend_limit: u64,
    owned_non_kv_bytes: u64,
    transient_headroom_bytes: u64,
) -> Result<NonZeroU64, MemoryPolicyError> {
    let logical = logical_session_reservation(session_payload, context_limit, max_active_requests)?;
    let non_kv = checked_add(
        owned_non_kv_bytes,
        transient_headroom_bytes,
        "non-KV allocation",
    )?;
    let physical = backend_limit
        .checked_sub(non_kv)
        .ok_or(MemoryPolicyError::ZeroCapacity {
            field: "physical KV reservation",
        })?;
    let maximum = logical.min(physical);
    let maximum = positive(maximum, "KV reservation")?;
    match request {
        BudgetRequest::Auto => Ok(maximum),
        BudgetRequest::Bytes(requested) if requested > maximum => {
            Err(MemoryPolicyError::KvReservationExceedsLimit {
                requested: requested.get(),
                limit: maximum.get(),
            })
        }
        BudgetRequest::Bytes(requested) => Ok(requested),
    }
}

fn logical_session_reservation(
    payload: SessionPayload,
    context_limit: u64,
    max_active_requests: u64,
) -> Result<u64, MemoryPolicyError> {
    let session = checked_add(
        payload.kv_bytes(context_limit)?,
        payload.request_bytes()?,
        "session state reservation",
    )?;
    checked_mul(session, max_active_requests, "KV reservation")
}

impl SessionPayload {
    /// Returns the KV bytes of `context_limit` tokens rounded up to whole pages.
    fn kv_bytes(&self, context_limit: u64) -> Result<u64, MemoryPolicyError> {
        let page = self.kv_page_tokens;
        if page == 0 {
            return Err(MemoryPolicyError::ZeroCapacity {
                field: "KV page tokens",
            });
        }
        let tokens = checked_mul(context_limit.div_ceil(page), page, "KV reservation")?;
        checked_mul(self.kv_bytes_per_token, tokens, "KV reservation")
    }

    /// Returns the sequence copies, each with state, position, and metadata, plus the request workspace.
    fn request_bytes(&self) -> Result<u64, MemoryPolicyError> {
        let position =
            leone::session_position_bytes().map_err(|_| MemoryPolicyError::Overflow {
                field: "session position reservation",
            })?;
        let copy = checked_add(self.state_bytes, position, "session state reservation")?;
        let copy = checked_add(copy, self.metadata_bytes, "session metadata reservation")?;
        let copies = checked_mul(copy, self.copies, "session state reservation")?;
        checked_add(
            copies,
            self.request_workspace_bytes,
            "request workspace reservation",
        )
    }
}

/// Captures host memory for one service process without treating mapped bytes as resident.
pub fn observe_host_memory() -> HostMemoryObservation {
    #[cfg(target_os = "linux")]
    {
        return observe_linux_memory();
    }
    #[cfg(target_os = "macos")]
    {
        return observe_macos_memory();
    }
    #[allow(unreachable_code)]
    HostMemoryObservation::Unavailable {
        reason: ObservationUnavailable::UnsupportedPlatform,
    }
}

/// Tracks host snapshots and staging through the checked allocation ledger.
#[derive(Debug, Clone)]
pub struct HostMemoryLedger {
    tracker: MemoryTracker,
}

impl HostMemoryLedger {
    /// Creates a finite host ledger with the backend reservation and rollback rules.
    pub fn new(limit: NonZeroU64) -> Self {
        Self::from_tracker(MemoryTracker::new(MemoryBudget::Bytes(limit)))
    }

    /// Creates a host child ledger under one shared physical parent.
    pub fn child(limit: NonZeroU64, root: MemoryTrackerRoot) -> Self {
        Self::from_tracker(MemoryTracker::child(MemoryBudget::Bytes(limit), root))
    }

    /// Wraps an existing host tracker without creating another quota.
    pub fn from_tracker(tracker: MemoryTracker) -> Self {
        Self { tracker }
    }

    /// Returns the tracker used by host staging and snapshots.
    pub fn tracker(&self) -> MemoryTracker {
        self.tracker.clone()
    }

    pub(crate) fn allocation_context(&self) -> AllocationContext {
        let mut tracker = self.tracker.clone();
        tracker.allocation_context().clone()
    }

    pub(crate) fn replace_allocation_context(
        &mut self,
        context: AllocationContext,
    ) -> AllocationContext {
        std::mem::replace(self.tracker.allocation_context(), context)
    }

    /// Returns the shared parent charged by this host ledger.
    pub fn root(&self) -> MemoryTrackerRoot {
        self.tracker.root()
    }

    /// Changes the host limit when owned and pending bytes fit.
    pub fn set_limit(&self, limit: NonZeroU64) -> Result<(), MemoryError> {
        self.tracker.set_budget(MemoryBudget::Bytes(limit))
    }

    /// Reserves bytes before host storage construction begins.
    pub fn reserve(&self, bytes: u64) -> Result<MemoryReservation, MemoryError> {
        self.tracker.reserve(MemoryClass::ContractBuffer, bytes)
    }

    /// Allocates one committed host lease through the checked ledger.
    pub fn allocate(&self, bytes: u64) -> Result<MemoryAllocation, MemoryError> {
        self.tracker.allocate(MemoryClass::ContractBuffer, bytes)
    }

    /// Returns the host allocation accounting snapshot.
    pub fn snapshot(&self) -> MemoryAccounting {
        self.tracker.snapshot()
    }
}

/// Reports that the cached request workspaces reserved at startup exceed the memory budget.
///
/// `shortfall_bytes` covers the first refused allocation, so the full reservation needs at
/// least that many more bytes. Startup never lowers `--prefill-chunk` on its own.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
#[error(
    "request workspaces at --context-limit {context_limit} and --prefill-chunk {prefill_chunk} \
     exceed memory budget {budget} by at least {shortfall_bytes} bytes; \
     lower --prefill-chunk or --context-limit"
)]
pub struct WorkspaceBudgetError {
    pub context_limit: usize,
    pub prefill_chunk: usize,
    pub budget: u64,
    pub shortfall_bytes: u64,
}

impl WorkspaceBudgetError {
    /// Returns the startup error for a budget refusal, or `None` for any other memory error.
    pub fn from_refusal(
        error: &MemoryError,
        context_limit: usize,
        prefill_chunk: usize,
    ) -> Option<Self> {
        let MemoryError::BudgetExceeded {
            requested,
            budget,
            owned,
            reserved,
        } = *error
        else {
            return None;
        };
        let needed = u128::from(owned) + u128::from(reserved) + u128::from(requested);
        let shortfall_bytes =
            u64::try_from(needed.saturating_sub(u128::from(budget))).unwrap_or(u64::MAX);
        Some(Self {
            context_limit,
            prefill_chunk,
            budget,
            shortfall_bytes,
        })
    }
}

/// Reports an invalid or unavailable service memory policy input.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPolicyError {
    #[error("{pool} capacity is unavailable: {reason}")]
    MissingObservation {
        pool: &'static str,
        reason: ObservationUnavailable,
    },
    #[error("{pool} capacity observation is invalid: {reason}")]
    InvalidObservation {
        pool: &'static str,
        reason: ObservationInvalid,
    },
    #[error("{field} arithmetic overflows")]
    Overflow { field: &'static str },
    #[error("{field} resolves to zero")]
    ZeroCapacity { field: &'static str },
    #[error("{pool} owns {owned} bytes but the observation totals {total} bytes")]
    BaselineExceedsObserved {
        pool: &'static str,
        owned: u64,
        total: u64,
    },
    #[error("{field} requests {requested} bytes above observed capacity {maximum}")]
    ExplicitExceedsObserved {
        field: &'static str,
        requested: u64,
        maximum: u64,
    },
    #[error("{field} requests {requested} bytes below {owned} owned bytes")]
    ExplicitBelowOwned {
        field: &'static str,
        requested: u64,
        owned: u64,
    },
    #[error("{field} resolves to {limit} bytes below {owned} owned bytes")]
    ResolvedBelowOwned {
        field: &'static str,
        limit: u64,
        owned: u64,
    },
    #[error("host limit {requested} exceeds shared limit {combined}")]
    HostExceedsCombined { requested: u64, combined: u64 },
    #[error("host limit {requested} is below {owned} owned bytes")]
    HostBelowOwned { requested: u64, owned: u64 },
    #[error("requested KV reservation {requested} exceeds the allowed limit {limit}")]
    KvReservationExceedsLimit { requested: u64, limit: u64 },
    #[error("backend capacity observation does not match the selected topology")]
    TopologyMismatch,
}

/// Explains why a known capacity observation cannot be used.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum ObservationInvalid {
    #[error("total bytes are zero")]
    ZeroTotal,
    #[error("available bytes exceed total bytes")]
    AvailableExceedsTotal,
    #[error("working-set guidance is zero")]
    ZeroWorkingSet,
    #[error("working-set guidance is not marked unified")]
    NotUnified,
}

#[derive(Debug, Clone, Copy)]
enum CapacityState {
    Known {
        total_bytes: u64,
        available_bytes: u64,
    },
    Unavailable {
        reason: ObservationUnavailable,
    },
}

#[derive(Debug, Clone, Copy)]
struct Recommendation {
    working_set_bytes: u64,
}

fn resolve_discrete(
    args: ServiceBudgetArgs,
    inputs: ServiceMemoryInputs,
    host_limit: NonZeroU64,
) -> Result<ServiceMemoryPolicy, MemoryPolicyError> {
    let backend = discrete_capacity(inputs.backend)?;
    let backend_limit = resolve_limit(args.memory, backend, inputs.backend_owned_bytes, "backend")?;
    let pools = ServiceMemoryPools::Discrete {
        backend_bytes: backend_limit,
        host_bytes: host_limit,
    };
    Ok(make_policy(args, pools))
}

fn resolve_unified(
    args: ServiceBudgetArgs,
    inputs: ServiceMemoryInputs,
    host: CapacityState,
    host_limit: NonZeroU64,
    combined_owned: u64,
) -> Result<ServiceMemoryPolicy, MemoryPolicyError> {
    let recommendation = unified_recommendation(inputs.backend)?;
    let combined = resolve_combined(args.memory, host, recommendation, combined_owned)?;
    let host_limit = cap_host_limit(args.host, host_limit, combined)?;
    let pools = ServiceMemoryPools::Shared {
        combined_bytes: combined,
        host_bytes: host_limit,
    };
    Ok(make_policy(args, pools))
}

fn resolve_cpu(
    args: ServiceBudgetArgs,
    inputs: ServiceMemoryInputs,
    host: CapacityState,
    host_limit: NonZeroU64,
    combined_owned: u64,
) -> Result<ServiceMemoryPolicy, MemoryPolicyError> {
    if !matches!(inputs.backend, BackendCapacityObservation::Cpu) {
        return Err(MemoryPolicyError::TopologyMismatch);
    }
    let combined = resolve_limit(args.memory, host, combined_owned, "backend")?;
    ensure_at_least(combined, combined_owned, "backend")?;
    let host_limit = cap_host_limit(args.host, host_limit, combined)?;
    let pools = ServiceMemoryPools::Shared {
        combined_bytes: combined,
        host_bytes: host_limit,
    };
    Ok(make_policy(args, pools))
}

fn make_policy(args: ServiceBudgetArgs, pools: ServiceMemoryPools) -> ServiceMemoryPolicy {
    ServiceMemoryPolicy {
        pools,
        kv_reservation: args.kv_reservation,
    }
}

fn resolve_limit(
    request: BudgetRequest,
    capacity: CapacityState,
    owned: u64,
    field: &'static str,
) -> Result<NonZeroU64, MemoryPolicyError> {
    match request {
        BudgetRequest::Auto => resolve_automatic(capacity, owned, field),
        BudgetRequest::Bytes(requested) => resolve_explicit(requested, capacity, owned, field),
    }
}

fn resolve_automatic(
    capacity: CapacityState,
    owned: u64,
    field: &'static str,
) -> Result<NonZeroU64, MemoryPolicyError> {
    let CapacityState::Known {
        total_bytes,
        available_bytes,
    } = capacity
    else {
        let CapacityState::Unavailable { reason } = capacity else {
            unreachable!("capacity state match is exhaustive")
        };
        return Err(MemoryPolicyError::MissingObservation {
            pool: field,
            reason,
        });
    };
    let maximum = observed_maximum(total_bytes, available_bytes, owned, field)?;
    let headroom = four_fifths(available_bytes, field)?;
    let automatic = checked_add(owned, headroom, field)?.min(maximum);
    ensure_at_least(positive(automatic, field)?, owned, field)
}

fn resolve_explicit(
    requested: NonZeroU64,
    capacity: CapacityState,
    owned: u64,
    field: &'static str,
) -> Result<NonZeroU64, MemoryPolicyError> {
    if requested.get() < owned {
        return Err(MemoryPolicyError::ExplicitBelowOwned {
            field,
            requested: requested.get(),
            owned,
        });
    }
    if let CapacityState::Known {
        total_bytes,
        available_bytes,
    } = capacity
    {
        let maximum = observed_maximum(total_bytes, available_bytes, owned, field)?;
        if requested.get() > maximum {
            return Err(MemoryPolicyError::ExplicitExceedsObserved {
                field,
                requested: requested.get(),
                maximum,
            });
        }
    }
    Ok(requested)
}

fn observed_maximum(
    total_bytes: u64,
    available_bytes: u64,
    owned: u64,
    field: &'static str,
) -> Result<u64, MemoryPolicyError> {
    if owned > total_bytes {
        return Err(MemoryPolicyError::BaselineExceedsObserved {
            pool: field,
            owned,
            total: total_bytes,
        });
    }
    Ok(total_bytes.min(checked_add(owned, available_bytes, field)?))
}

fn resolve_combined(
    request: BudgetRequest,
    host: CapacityState,
    recommendation: Option<Recommendation>,
    owned: u64,
) -> Result<NonZeroU64, MemoryPolicyError> {
    match request {
        request @ BudgetRequest::Bytes(_) => resolve_limit(request, host, owned, "backend"),
        BudgetRequest::Auto => {
            let recommendation = recommendation.ok_or(MemoryPolicyError::MissingObservation {
                pool: "backend",
                reason: ObservationUnavailable::SourceUnavailable,
            })?;
            let host = match host {
                CapacityState::Known {
                    total_bytes,
                    available_bytes,
                    ..
                } => CapacityState::Known {
                    total_bytes,
                    available_bytes,
                },
                CapacityState::Unavailable { reason } => {
                    return Err(MemoryPolicyError::MissingObservation {
                        pool: "host",
                        reason,
                    });
                }
            };
            let guidance = four_fifths(recommendation.working_set_bytes, "backend")?;
            let host_derived = resolve_automatic(host, owned, "backend")?;
            positive(guidance.min(host_derived.get()), "backend")
                .and_then(|limit| ensure_at_least(limit, owned, "backend"))
        }
    }
}

fn cap_host_limit(
    request: BudgetRequest,
    host: NonZeroU64,
    combined: NonZeroU64,
) -> Result<NonZeroU64, MemoryPolicyError> {
    if host <= combined {
        return Ok(host);
    }
    if request.is_explicit() {
        return Err(MemoryPolicyError::HostExceedsCombined {
            requested: host.get(),
            combined: combined.get(),
        });
    }
    Ok(combined)
}

fn host_capacity(observation: HostMemoryObservation) -> Result<CapacityState, MemoryPolicyError> {
    match observation {
        HostMemoryObservation::Available {
            total_bytes,
            available_bytes,
            ..
        } => checked_capacity("host", total_bytes, available_bytes),
        HostMemoryObservation::Unavailable { reason } => Ok(CapacityState::Unavailable { reason }),
    }
}

fn discrete_capacity(
    observation: BackendCapacityObservation,
) -> Result<CapacityState, MemoryPolicyError> {
    match observation {
        BackendCapacityObservation::Discrete {
            total_bytes,
            available_bytes,
        } => checked_capacity("backend", total_bytes, available_bytes),
        BackendCapacityObservation::Unavailable { reason } => {
            Ok(CapacityState::Unavailable { reason })
        }
        _ => Err(MemoryPolicyError::TopologyMismatch),
    }
}

fn unified_recommendation(
    observation: BackendCapacityObservation,
) -> Result<Option<Recommendation>, MemoryPolicyError> {
    match observation {
        BackendCapacityObservation::Recommended {
            working_set_bytes,
            current_allocated_bytes: _,
            unified_memory,
        } => {
            if !unified_memory {
                return Err(MemoryPolicyError::InvalidObservation {
                    pool: "backend",
                    reason: ObservationInvalid::NotUnified,
                });
            }
            if working_set_bytes == 0 {
                return Err(MemoryPolicyError::InvalidObservation {
                    pool: "backend",
                    reason: ObservationInvalid::ZeroWorkingSet,
                });
            }
            Ok(Some(Recommendation { working_set_bytes }))
        }
        BackendCapacityObservation::Unavailable { .. } => Ok(None),
        _ => Err(MemoryPolicyError::TopologyMismatch),
    }
}

fn checked_capacity(
    pool: &'static str,
    total_bytes: u64,
    available_bytes: u64,
) -> Result<CapacityState, MemoryPolicyError> {
    if total_bytes == 0 {
        return Err(MemoryPolicyError::InvalidObservation {
            pool,
            reason: ObservationInvalid::ZeroTotal,
        });
    }
    if available_bytes > total_bytes {
        return Err(MemoryPolicyError::InvalidObservation {
            pool,
            reason: ObservationInvalid::AvailableExceedsTotal,
        });
    }
    Ok(CapacityState::Known {
        total_bytes,
        available_bytes,
    })
}

fn ensure_at_least(
    limit: NonZeroU64,
    owned: u64,
    field: &'static str,
) -> Result<NonZeroU64, MemoryPolicyError> {
    if limit.get() < owned {
        return Err(MemoryPolicyError::ResolvedBelowOwned {
            field,
            limit: limit.get(),
            owned,
        });
    }
    Ok(limit)
}

fn positive(value: u64, field: &'static str) -> Result<NonZeroU64, MemoryPolicyError> {
    NonZeroU64::new(value).ok_or(MemoryPolicyError::ZeroCapacity { field })
}

fn checked_add(left: u64, right: u64, field: &'static str) -> Result<u64, MemoryPolicyError> {
    left.checked_add(right)
        .ok_or(MemoryPolicyError::Overflow { field })
}

fn checked_mul(left: u64, right: u64, field: &'static str) -> Result<u64, MemoryPolicyError> {
    left.checked_mul(right)
        .ok_or(MemoryPolicyError::Overflow { field })
}

fn four_fifths(value: u64, field: &'static str) -> Result<u64, MemoryPolicyError> {
    let quotient = value / AUTO_HEADROOM_DENOMINATOR;
    let remainder = value % AUTO_HEADROOM_DENOMINATOR;
    quotient
        .checked_mul(AUTO_HEADROOM_NUMERATOR)
        .and_then(|value| {
            value.checked_add(remainder * AUTO_HEADROOM_NUMERATOR / AUTO_HEADROOM_DENOMINATOR)
        })
        .ok_or(MemoryPolicyError::Overflow { field })
}

#[cfg(target_os = "linux")]
fn observe_linux_memory() -> HostMemoryObservation {
    match std::fs::read_to_string("/proc/meminfo") {
        Ok(contents) => parse_linux_meminfo(&contents),
        Err(_) => unavailable_source(),
    }
}

#[cfg(target_os = "linux")]
fn parse_linux_meminfo(contents: &str) -> HostMemoryObservation {
    let total = parse_meminfo_kib(contents, "MemTotal:");
    let available = parse_meminfo_kib(contents, "MemAvailable:");
    match (total, available) {
        (Some(total), Some(available)) => {
            match (total.checked_mul(1024), available.checked_mul(1024)) {
                (Some(total_bytes), Some(available_bytes)) => HostMemoryObservation::Available {
                    total_bytes,
                    available_bytes,
                    source: HostMemorySource::LinuxMeminfo,
                    semantics: HostMemorySemantics::KernelAvailableEstimate,
                },
                _ => unavailable_malformed(),
            }
        }
        _ => unavailable_malformed(),
    }
}

#[cfg(target_os = "linux")]
fn parse_meminfo_kib(contents: &str, key: &str) -> Option<u64> {
    contents.lines().find_map(|line| {
        let mut fields = line.strip_prefix(key)?.split_whitespace();
        let value = fields.next()?;
        if fields.next()? != "kB" {
            return None;
        }
        value.parse().ok()
    })
}

#[cfg(target_os = "macos")]
fn observe_macos_memory() -> HostMemoryObservation {
    let total = command_u64("sysctl", &["-n", "hw.memsize"]);
    let Ok(output) = Command::new("vm_stat").output() else {
        return unavailable_source();
    };
    if !output.status.success() {
        return unavailable_source();
    }
    let Ok(contents) = String::from_utf8(output.stdout) else {
        return unavailable_malformed();
    };
    let Some(page_size) = parse_vm_stat_page_size(&contents) else {
        return unavailable_malformed();
    };
    let Some((free_pages, file_backed_pages)) = parse_vm_stat(&contents) else {
        return unavailable_malformed();
    };
    let Some(total) = total else {
        return unavailable_source();
    };
    let Some(available_pages) = free_pages.checked_add(file_backed_pages.unwrap_or(0)) else {
        return unavailable_malformed();
    };
    let Some(available) = available_pages.checked_mul(page_size) else {
        return unavailable_malformed();
    };
    if available > total {
        return unavailable_inconsistent();
    }
    let semantics = if file_backed_pages.is_some() {
        HostMemorySemantics::ReclaimablePagesEstimate
    } else {
        HostMemorySemantics::FreePagesOnly
    };
    HostMemoryObservation::Available {
        total_bytes: total,
        available_bytes: available,
        source: HostMemorySource::MacVmStat,
        semantics,
    }
}

#[cfg(target_os = "macos")]
fn parse_vm_stat(contents: &str) -> Option<(u64, Option<u64>)> {
    let free = parse_vm_stat_pages(contents, "Pages free:")?;
    let file_backed = parse_vm_stat_pages(contents, "File-backed pages:");
    Some((free, file_backed))
}

#[cfg(target_os = "macos")]
fn parse_vm_stat_page_size(contents: &str) -> Option<u64> {
    let prefix = "page size of ";
    let value = contents.lines().find_map(|line| {
        let start = line.find(prefix)? + prefix.len();
        line[start..].split_whitespace().next()
    })?;
    value.parse().ok()
}

#[cfg(target_os = "macos")]
fn parse_vm_stat_pages(contents: &str, label: &str) -> Option<u64> {
    contents.lines().find_map(|line| {
        let value = line.strip_prefix(label)?.trim().trim_end_matches('.');
        value.parse().ok()
    })
}

#[cfg(target_os = "macos")]
fn command_u64(command: &str, args: &[&str]) -> Option<u64> {
    let output = Command::new(command).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()?.trim().parse().ok()
}

fn unavailable_source() -> HostMemoryObservation {
    HostMemoryObservation::Unavailable {
        reason: ObservationUnavailable::SourceUnavailable,
    }
}

fn unavailable_malformed() -> HostMemoryObservation {
    HostMemoryObservation::Unavailable {
        reason: ObservationUnavailable::Malformed,
    }
}

#[cfg(target_os = "macos")]
fn unavailable_inconsistent() -> HostMemoryObservation {
    HostMemoryObservation::Unavailable {
        reason: ObservationUnavailable::Inconsistent,
    }
}

#[cfg(test)]
mod tests;
