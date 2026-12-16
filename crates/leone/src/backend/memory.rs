use super::*;

/// Selects the maximum bytes that one tracker may own or reserve.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MemoryBudget {
    #[default]
    Unlimited,
    Bytes(NonZeroU64),
}

impl MemoryBudget {
    /// Creates a finite budget and rejects zero.
    pub fn limited(bytes: u64) -> Result<Self, MemoryError> {
        NonZeroU64::new(bytes)
            .map(Self::Bytes)
            .ok_or(MemoryError::ZeroBudget)
    }
}

/// Reports a failed checked memory reservation or budget change.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MemoryError {
    #[error("allocation bytes must be nonzero")]
    ZeroBytes,
    #[error("memory budget must be nonzero")]
    ZeroBudget,
    #[error(
        "allocation of {requested} bytes exceeds budget {budget}; {owned} bytes are owned and {reserved} bytes are reserved"
    )]
    BudgetExceeded {
        requested: u64,
        budget: u64,
        owned: u64,
        reserved: u64,
    },
    #[error("memory budget {budget} is below {owned} owned bytes and {reserved} reserved bytes")]
    BudgetBelowOwned {
        budget: u64,
        owned: u64,
        reserved: u64,
    },
    #[error("memory accounting byte count overflows")]
    ByteOverflow,
    #[error("memory accounting allocation count overflows")]
    AllocationCountOverflow,
    #[error("memory reservation state is invalid")]
    InvalidReservation,
    #[error("memory tracker has {owned} owned and {reserved} reserved bytes")]
    TrackerInUse { owned: u64, reserved: u64 },
}

/// Selects one physical allocation class reported by a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum MemoryClass {
    ContractBuffer = 0,
    ModelWeight = 1,
    RepackedWeight = 2,
    Activation = 3,
    KvCache = 4,
    BackendScratch = 5,
    PrefillScratch = 6,
    GraphBuffer = 7,
    RecurrentState = 8,
}

impl MemoryClass {
    /// Lists every class that can appear in a memory snapshot.
    pub const ALL: [Self; 9] = [
        Self::ContractBuffer,
        Self::ModelWeight,
        Self::RepackedWeight,
        Self::Activation,
        Self::KvCache,
        Self::BackendScratch,
        Self::PrefillScratch,
        Self::GraphBuffer,
        Self::RecurrentState,
    ];

    /// Returns the stable receipt name for this class.
    pub const fn name(self) -> &'static str {
        match self {
            Self::ContractBuffer => "contract_buffer",
            Self::ModelWeight => "model_weight",
            Self::RepackedWeight => "repacked_weight",
            Self::Activation => "activation",
            Self::KvCache => "kv_cache",
            Self::BackendScratch => "backend_scratch",
            Self::PrefillScratch => "prefill_scratch",
            Self::GraphBuffer => "graph_buffer",
            Self::RecurrentState => "recurrent_state",
        }
    }

    fn from_index(index: u8) -> Self {
        Self::ALL[usize::from(index)]
    }
}

/// Counts allocations attributed to one physical memory class.
///
/// Reclassification transfers an allocation's count and live bytes. Earlier
/// peaks stay recorded in the original class. Frees accrue to the final class.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryClassStats {
    pub live_bytes: u64,
    pub peak_live_bytes: u64,
    pub live_allocations: u64,
    pub peak_live_allocations: u64,
    pub allocations: u64,
    pub frees: u64,
}

/// Counts backend objects whose byte size is owned by an external library.
///
/// Their byte sizes stay separate from tracked allocation bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UntrackedMemory {
    pub graph_objects: u64,
    pub library_handles: u64,
    pub execution_streams: u64,
    pub execution_events: u64,
}

impl UntrackedMemory {
    pub fn object_count(self) -> u64 {
        self.graph_objects
            .checked_add(self.library_handles)
            .and_then(|count| count.checked_add(self.execution_streams))
            .and_then(|count| count.checked_add(self.execution_events))
            .expect("untracked object count overflow")
    }
}

/// A physical allocation snapshot with live bytes, high-water marks, and counts.
///
/// `live_bytes` covers allocations made through the backend's checked allocator.
/// `reserved_bytes` covers bytes held by reservations, including backend calls
/// in progress and conservative bounds retained across calls.
/// `peak_owned_and_reserved_bytes` records the highest admitted sum of live and
/// reserved bytes for this ownership scope. It measures accounting, not RSS.
/// `budget` bounds `live_bytes + reserved_bytes`.
/// External library objects are reported in `untracked` when their byte sizes
/// are not available through the backend contract.
/// Counters follow ownership release. They cannot confirm device cleanup after
/// an external library or driver rejects a destructor operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryAccounting {
    pub live_bytes: u64,
    pub reserved_bytes: u64,
    pub peak_live_bytes: u64,
    pub peak_owned_and_reserved_bytes: u64,
    pub live_allocations: u64,
    pub peak_live_allocations: u64,
    pub allocations: u64,
    pub frees: u64,
    pub classes: BTreeMap<MemoryClass, MemoryClassStats>,
    pub untracked: UntrackedMemory,
    pub budget: MemoryBudget,
}

pub(crate) fn reserve_rope_host_bytes(
    staging: &HostStaging,
    head_dim: usize,
) -> Result<Option<MemoryReservation>, BackendError> {
    let pairs = head_dim / 2;
    if pairs == 0 {
        return Ok(None);
    }
    let pairs = u64::try_from(pairs).map_err(|_| BackendError::SizeOverflow {
        field: "RoPE inverse frequency count",
    })?;
    let element_bytes =
        u64::try_from(std::mem::size_of::<f64>()).map_err(|_| BackendError::SizeOverflow {
            field: "RoPE inverse frequency element size",
        })?;
    let bytes = pairs
        .checked_mul(element_bytes)
        .ok_or(BackendError::SizeOverflow {
            field: "RoPE inverse frequency bytes",
        })?;
    staging.reserve(bytes).map(Some).map_err(BackendError::from)
}

impl Default for MemoryAccounting {
    fn default() -> Self {
        Self {
            live_bytes: 0,
            reserved_bytes: 0,
            peak_live_bytes: 0,
            peak_owned_and_reserved_bytes: 0,
            live_allocations: 0,
            peak_live_allocations: 0,
            allocations: 0,
            frees: 0,
            classes: MemoryClass::ALL
                .into_iter()
                .map(|class| (class, MemoryClassStats::default()))
                .collect(),
            untracked: UntrackedMemory::default(),
            budget: MemoryBudget::Unlimited,
        }
    }
}

impl MemoryAccounting {
    /// Checks an additional allocation bound against this ownership scope.
    pub(crate) fn check_additional(&self, requested: u64) -> Result<(), MemoryError> {
        let total = self
            .live_bytes
            .checked_add(self.reserved_bytes)
            .and_then(|bytes| bytes.checked_add(requested))
            .ok_or(MemoryError::ByteOverflow)?;
        if let MemoryBudget::Bytes(limit) = self.budget {
            if total > limit.get() {
                return Err(MemoryError::BudgetExceeded {
                    requested,
                    budget: limit.get(),
                    owned: self.live_bytes,
                    reserved: self.reserved_bytes,
                });
            }
        }
        Ok(())
    }

    /// Returns the snapshot for one allocation class.
    pub fn class(&self, class: MemoryClass) -> MemoryClassStats {
        self.classes.get(&class).copied().unwrap_or_default()
    }

    /// Adds counts for external-library objects without assigning them byte sizes.
    pub fn with_untracked(mut self, untracked: UntrackedMemory) -> Self {
        self.untracked = untracked;
        self
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct MemoryCounters {
    live_bytes: u64,
    peak_live_bytes: u64,
    live_allocations: u64,
    peak_live_allocations: u64,
    allocations: u64,
    frees: u64,
}

impl MemoryCounters {
    fn snapshot(self) -> MemoryClassStats {
        MemoryClassStats {
            live_bytes: self.live_bytes,
            peak_live_bytes: self.peak_live_bytes,
            live_allocations: self.live_allocations,
            peak_live_allocations: self.peak_live_allocations,
            allocations: self.allocations,
            frees: self.frees,
        }
    }
}

#[derive(Debug, Default)]
struct MemoryRootState {
    total: MemoryCounters,
    budget: MemoryBudget,
    reserved_bytes: u64,
    reserved_allocations: u64,
    peak_owned_and_reserved_bytes: u64,
    device_to_host_transfers: u64,
}

/// Describes how backend and host staging allocations share physical memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MemoryTopology {
    /// The backend has not declared a host and device memory relation.
    #[default]
    Unknown,
    /// Backend and host staging allocations share one physical memory budget.
    Unified,
    /// Backend and host staging allocations use separate physical budgets.
    Discrete,
}

/// Owns the physical byte ceiling shared by sibling trackers.
#[derive(Debug, Clone)]
pub struct MemoryTrackerRoot {
    state: Arc<Mutex<MemoryRootState>>,
}

impl Default for MemoryTrackerRoot {
    fn default() -> Self {
        Self::new(MemoryBudget::Unlimited)
    }
}

impl MemoryTrackerRoot {
    /// Creates a parent with the supplied combined owned-byte budget.
    pub fn new(budget: MemoryBudget) -> Self {
        Self {
            state: Arc::new(Mutex::new(MemoryRootState {
                budget,
                ..MemoryRootState::default()
            })),
        }
    }

    /// Returns the combined parent budget.
    pub fn budget(&self) -> MemoryBudget {
        lock_tracker(&self.state).budget
    }

    /// Changes the parent budget when every child allocation and reservation fits.
    pub fn set_budget(&self, budget: MemoryBudget) -> Result<(), MemoryError> {
        let mut state = lock_tracker(&self.state);
        check_budget_change(budget, state.total.live_bytes, state.reserved_bytes)?;
        state.budget = budget;
        Ok(())
    }

    /// Returns bytes owned by all child trackers.
    pub fn owned_bytes(&self) -> u64 {
        lock_tracker(&self.state).total.live_bytes
    }

    /// Returns bytes reserved by all child trackers.
    pub fn reserved_bytes(&self) -> u64 {
        lock_tracker(&self.state).reserved_bytes
    }

    /// Returns combined parent accounting without child class attribution.
    pub fn snapshot(&self) -> MemoryAccounting {
        root_snapshot(&lock_tracker(&self.state))
    }

    /// Returns the number of successful device-to-host transfers in this root.
    pub fn device_to_host_transfers(&self) -> u64 {
        lock_tracker(&self.state).device_to_host_transfers
    }

    /// Returns whether two handles refer to the same parent ledger.
    pub fn same_root(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

#[derive(Debug, Default)]
struct MemoryTrackerState {
    total: MemoryCounters,
    classes: BTreeMap<MemoryClass, MemoryCounters>,
    reserved_classes: BTreeMap<MemoryClass, u64>,
    budget: MemoryBudget,
    reserved_bytes: u64,
    reserved_allocations: u64,
    peak_owned_and_reserved_bytes: u64,
    device_to_host_transfers: u64,
}

/// Tracks exact bytes owned by one backend or host child allocation pool.
#[derive(Debug, Clone)]
pub struct MemoryTracker {
    state: Arc<Mutex<MemoryTrackerState>>,
    shared: MemoryTrackerRoot,
    allocation_context: AllocationContext,
    root_owner: bool,
}

impl Default for MemoryTracker {
    fn default() -> Self {
        Self::new(MemoryBudget::Unlimited)
    }
}

/// Unspent physical capacity of one admitted request. Only allocations through
/// its tracker and context can draw on the reservation.
#[derive(Debug)]
pub(crate) struct MemoryCredit(Mutex<CreditBalance>);

#[derive(Debug)]
struct CreditBalance {
    remaining: MemoryReservation,
    excess: u64,
}

impl MemoryCredit {
    pub(crate) fn reserve(mut tracker: MemoryTracker, capacity: u64) -> Result<Self, MemoryError> {
        // The session owns this reservation. Only its actual allocations charge the session.
        tracker.allocation_context = AllocationContext::default();
        let remaining = tracker.reserve(MemoryClass::ContractBuffer, capacity)?;
        Ok(Self(Mutex::new(CreditBalance {
            remaining,
            excess: 0,
        })))
    }

    fn for_tracker(
        &self,
        tracker: &MemoryTracker,
    ) -> Option<std::sync::MutexGuard<'_, CreditBalance>> {
        let balance = lock_tracker(&self.0);
        Arc::ptr_eq(&balance.remaining.tracker.state, &tracker.state).then_some(balance)
    }

    /// Returns the part of a released allocation that is still promised.
    fn refund(&self, tracker: &MemoryTracker, bytes: u64) -> u64 {
        let Some(mut balance) = self.for_tracker(tracker) else {
            return 0;
        };
        // While live bytes exceed the promise, the next freed bytes return to the tracker.
        let refund = bytes.saturating_sub(balance.excess);
        balance.excess = balance.excess.saturating_sub(bytes);
        balance.remaining.bytes += refund;
        refund
    }
}

impl MemoryTracker {
    /// Creates an independent tracker with the supplied owned-byte budget.
    pub fn new(budget: MemoryBudget) -> Self {
        Self::from_parts(budget, MemoryTrackerRoot::new(budget), true)
    }

    /// Creates a child quota that charges the supplied shared parent.
    pub fn child(budget: MemoryBudget, shared: MemoryTrackerRoot) -> Self {
        Self::from_parts(budget, shared, false)
    }

    fn from_parts(budget: MemoryBudget, shared: MemoryTrackerRoot, root_owner: bool) -> Self {
        Self {
            state: Arc::new(Mutex::new(MemoryTrackerState {
                budget,
                ..MemoryTrackerState::default()
            })),
            shared,
            allocation_context: AllocationContext::default(),
            root_owner,
        }
    }

    /// Returns this tracker's mutable allocation context.
    pub fn allocation_context(&mut self) -> &mut AllocationContext {
        &mut self.allocation_context
    }

    /// Returns the shared parent used by this tracker.
    pub fn root(&self) -> MemoryTrackerRoot {
        self.shared.clone()
    }

    /// Returns the tracker budget.
    pub fn budget(&self) -> MemoryBudget {
        if self.root_owner {
            lock_tracker(&self.shared.state).budget
        } else {
            lock_tracker(&self.state).budget
        }
    }

    /// Changes this child quota when all owned and pending bytes fit.
    pub fn set_budget(&self, budget: MemoryBudget) -> Result<(), MemoryError> {
        let mut shared = lock_tracker(&self.shared.state);
        let mut state = lock_tracker(&self.state);
        check_budget_change(budget, state.total.live_bytes, state.reserved_bytes)?;
        if self.root_owner {
            check_budget_change(budget, shared.total.live_bytes, shared.reserved_bytes)?;
            shared.budget = budget;
        }
        state.budget = budget;
        Ok(())
    }

    /// Returns true when this child owns and reserves no bytes.
    pub fn is_empty(&self) -> bool {
        let state = lock_tracker(&self.state);
        state.total.live_bytes == 0 && state.reserved_bytes == 0
    }

    /// Replaces this tracker with `tracker` when this one owns and reserves no bytes.
    ///
    /// Returns `MemoryError::TrackerInUse` with the current owned and reserved
    /// bytes otherwise, and keeps this tracker.
    pub fn replace_if_empty(&mut self, tracker: Self) -> Result<(), MemoryError> {
        if !self.is_empty() {
            return Err(MemoryError::TrackerInUse {
                owned: self.owned_bytes(),
                reserved: self.reserved_bytes(),
            });
        }
        *self = tracker;
        Ok(())
    }

    /// Reserves bytes before a backend performs its physical allocation.
    pub fn reserve(
        &self,
        class: MemoryClass,
        bytes: u64,
    ) -> Result<MemoryReservation, MemoryError> {
        if bytes == 0 {
            return Err(MemoryError::ZeroBytes);
        }
        let charge = self.allocation_context.charge(class, bytes)?;
        // The last credit drops a reservation. Release tracker locks before dropping it.
        let credit = self.allocation_context.credit();
        let mut shared = lock_tracker(&self.shared.state);
        let mut state = lock_tracker(&self.state);
        let balance = credit.as_ref().and_then(|credit| credit.for_tracker(self));
        let extra = balance
            .as_ref()
            .map_or(bytes, |b| bytes.saturating_sub(b.remaining.bytes));
        let (shared_reserved_bytes, shared_reserved_allocations, shared_accounted) =
            checked_shared_reservation(&shared, extra)?;
        let budget = if self.root_owner {
            shared.budget
        } else {
            state.budget
        };
        let (reserved_bytes, reserved_allocations, class_reservations, accounted) =
            checked_reservation(&state, budget, class, extra)?;
        if let Some(mut balance) = balance {
            balance.excess += extra;
            balance.remaining.bytes -= bytes - extra;
        }
        if self.root_owner {
            state.budget = shared.budget;
        }
        shared.reserved_bytes = shared_reserved_bytes;
        shared.reserved_allocations = shared_reserved_allocations;
        shared.peak_owned_and_reserved_bytes =
            shared.peak_owned_and_reserved_bytes.max(shared_accounted);
        state.reserved_bytes = reserved_bytes;
        state.reserved_allocations = reserved_allocations;
        state.reserved_classes.insert(class, class_reservations);
        state.peak_owned_and_reserved_bytes = state.peak_owned_and_reserved_bytes.max(accounted);
        Ok(MemoryReservation {
            tracker: self.clone(),
            class,
            bytes,
            committed: false,
            charge,
        })
    }

    /// Records one allocation through the checked reservation path.
    pub fn allocate(
        &self,
        class: MemoryClass,
        bytes: u64,
    ) -> Result<MemoryAllocation, MemoryError> {
        self.reserve(class, bytes)?.commit()
    }

    /// Returns the bytes currently owned by allocations in this child.
    pub fn owned_bytes(&self) -> u64 {
        lock_tracker(&self.state).total.live_bytes
    }

    /// Returns bytes reserved by allocations in this child.
    pub fn reserved_bytes(&self) -> u64 {
        lock_tracker(&self.state).reserved_bytes
    }

    /// Records one successful device-to-host transfer.
    pub fn record_device_to_host_transfer(&self) {
        let mut shared = lock_tracker(&self.shared.state);
        let mut state = lock_tracker(&self.state);
        shared.device_to_host_transfers = shared
            .device_to_host_transfers
            .checked_add(1)
            .expect("device-to-host transfer counter overflow");
        state.device_to_host_transfers = state
            .device_to_host_transfers
            .checked_add(1)
            .expect("device-to-host transfer counter overflow");
    }

    /// Returns the number of successful device-to-host transfers in this tracker.
    pub fn device_to_host_transfers(&self) -> u64 {
        lock_tracker(&self.state).device_to_host_transfers
    }

    /// Returns a snapshot of this child's allocation classes.
    pub fn snapshot(&self) -> MemoryAccounting {
        if self.root_owner {
            let shared = lock_tracker(&self.shared.state);
            let state = lock_tracker(&self.state);
            let mut snapshot = tracker_snapshot(&state);
            snapshot.budget = shared.budget;
            snapshot
        } else {
            let state = lock_tracker(&self.state);
            tracker_snapshot(&state)
        }
    }
}

/// Holds a checked reservation until a physical allocation succeeds.
#[must_use]
pub struct MemoryReservation {
    tracker: MemoryTracker,
    class: MemoryClass,
    bytes: u64,
    committed: bool,
    charge: Option<AllocationCharge>,
}

impl fmt::Debug for MemoryReservation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MemoryReservation")
            .field("bytes", &self.bytes)
            .field("class", &self.class)
            .field("committed", &self.committed)
            .finish()
    }
}

impl MemoryReservation {
    /// Returns the reserved physical byte count.
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Commits the reservation as one owned allocation.
    pub fn commit(mut self) -> Result<MemoryAllocation, MemoryError> {
        let mut shared = lock_tracker(&self.tracker.shared.state);
        let mut state = lock_tracker(&self.tracker.state);
        let shared_other_reservations = checked_shared_commit(&shared, self.bytes)?;
        let class_reservations = state
            .reserved_classes
            .get(&self.class)
            .copied()
            .unwrap_or(0);
        if state.reserved_bytes < self.bytes
            || state.reserved_allocations == 0
            || class_reservations == 0
        {
            return Err(MemoryError::InvalidReservation);
        }
        let other_reservations = state.reserved_allocations - 1;
        checked_counter_capacity(&state.total, self.bytes, other_reservations)?;
        let class_counters = state.classes.get(&self.class).copied().unwrap_or_default();
        checked_counter_capacity(&class_counters, self.bytes, class_reservations - 1)?;
        shared.reserved_bytes -= self.bytes;
        shared.reserved_allocations = shared_other_reservations;
        record_allocate(&mut shared.total, self.bytes);
        state.reserved_bytes -= self.bytes;
        state.reserved_allocations -= 1;
        decrement_reserved_class(&mut state.reserved_classes, self.class);
        record_allocate(&mut state.total, self.bytes);
        record_allocate(state.classes.entry(self.class).or_default(), self.bytes);
        let record = AllocationRecord {
            identity: state.total.allocations,
            tracker: self.tracker.clone(),
            class: AtomicU8::new(self.class as u8),
            bytes: self.bytes,
        };
        self.committed = true;
        Ok(MemoryAllocation {
            record,
            _charge: self.charge.take(),
        })
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        let credit = self.tracker.allocation_context.credit();
        let mut shared = lock_tracker(&self.tracker.shared.state);
        let mut state = lock_tracker(&self.tracker.state);
        let refund = credit
            .as_ref()
            .map_or(0, |credit| credit.refund(&self.tracker, self.bytes));
        shared.reserved_bytes = shared
            .reserved_bytes
            .checked_sub(self.bytes - refund)
            .expect("shared memory reservation byte underflow");
        shared.reserved_allocations = shared
            .reserved_allocations
            .checked_sub(1)
            .expect("shared memory reservation count underflow");
        state.reserved_bytes = state
            .reserved_bytes
            .checked_sub(self.bytes - refund)
            .expect("memory reservation byte underflow");
        state.reserved_allocations = state
            .reserved_allocations
            .checked_sub(1)
            .expect("memory reservation count underflow");
        decrement_reserved_class(&mut state.reserved_classes, self.class);
    }
}

/// Drop-tracked ownership of one backend allocation.
pub struct MemoryAllocation {
    record: AllocationRecord,
    _charge: Option<AllocationCharge>,
}

#[derive(Debug)]
struct AllocationRecord {
    identity: u64,
    tracker: MemoryTracker,
    class: AtomicU8,
    bytes: u64,
}

impl fmt::Debug for MemoryAllocation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MemoryAllocation")
            .field("bytes", &self.record.bytes)
            .field("class", &self.class())
            .finish()
    }
}

impl MemoryAllocation {
    /// Returns whether this allocation belongs to the supplied tracker.
    pub fn belongs_to(&self, tracker: &MemoryTracker) -> bool {
        Arc::ptr_eq(&self.record.tracker.state, &tracker.state)
    }

    /// Returns an identity that is never reused within the allocation tracker.
    pub fn identity(&self) -> u64 {
        self.record.identity
    }

    /// Returns the exact physical byte count assigned to this allocation.
    pub fn bytes(&self) -> u64 {
        self.record.bytes
    }

    /// Returns the current allocation class.
    pub fn class(&self) -> MemoryClass {
        MemoryClass::from_index(self.record.class.load(Ordering::Acquire))
    }

    /// Moves live bytes to another class without changing allocation identity.
    pub fn reclassify(&self, class: MemoryClass) {
        let _shared = lock_tracker(&self.record.tracker.shared.state);
        let mut state = lock_tracker(&self.record.tracker.state);
        let previous = MemoryClass::from_index(self.record.class.load(Ordering::Acquire));
        if previous == class {
            return;
        }
        self.record.class.store(class as u8, Ordering::Release);
        move_live(&mut state, previous, class, self.record.bytes);
    }

    /// Creates an independent allocation through the checked reservation path.
    pub fn duplicate(&self) -> Result<Self, MemoryError> {
        self.record
            .tracker
            .allocate(self.class(), self.record.bytes)
    }
}

impl Drop for MemoryAllocation {
    fn drop(&mut self) {
        let credit = self.record.tracker.allocation_context.credit();
        let mut shared = lock_tracker(&self.record.tracker.shared.state);
        let mut state = lock_tracker(&self.record.tracker.state);
        let class = MemoryClass::from_index(self.record.class.load(Ordering::Acquire));
        record_free(&mut state.total, self.record.bytes);
        record_free(state.classes.entry(class).or_default(), self.record.bytes);
        record_free(&mut shared.total, self.record.bytes);
        if let Some(credit) = &credit {
            let refund = credit.refund(&self.record.tracker, self.record.bytes);
            shared.reserved_bytes += refund;
            state.reserved_bytes += refund;
        }
    }
}

fn lock_tracker<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn check_budget_change(budget: MemoryBudget, owned: u64, reserved: u64) -> Result<(), MemoryError> {
    let accounted = owned
        .checked_add(reserved)
        .ok_or(MemoryError::ByteOverflow)?;
    if let MemoryBudget::Bytes(limit) = budget {
        if accounted > limit.get() {
            return Err(MemoryError::BudgetBelowOwned {
                budget: limit.get(),
                owned,
                reserved,
            });
        }
    }
    Ok(())
}

fn root_snapshot(state: &MemoryRootState) -> MemoryAccounting {
    let mut snapshot = MemoryAccounting {
        live_bytes: state.total.live_bytes,
        reserved_bytes: state.reserved_bytes,
        peak_live_bytes: state.total.peak_live_bytes,
        peak_owned_and_reserved_bytes: state.peak_owned_and_reserved_bytes,
        live_allocations: state.total.live_allocations,
        peak_live_allocations: state.total.peak_live_allocations,
        allocations: state.total.allocations,
        frees: state.total.frees,
        budget: state.budget,
        ..MemoryAccounting::default()
    };
    snapshot.classes = MemoryClass::ALL
        .into_iter()
        .map(|class| (class, MemoryClassStats::default()))
        .collect();
    snapshot
}

fn tracker_snapshot(state: &MemoryTrackerState) -> MemoryAccounting {
    let classes = MemoryClass::ALL
        .into_iter()
        .map(|class| {
            (
                class,
                state
                    .classes
                    .get(&class)
                    .copied()
                    .unwrap_or_default()
                    .snapshot(),
            )
        })
        .collect::<BTreeMap<_, _>>();
    MemoryAccounting {
        live_bytes: state.total.live_bytes,
        reserved_bytes: state.reserved_bytes,
        peak_live_bytes: state.total.peak_live_bytes,
        peak_owned_and_reserved_bytes: state.peak_owned_and_reserved_bytes,
        live_allocations: state.total.live_allocations,
        peak_live_allocations: state.total.peak_live_allocations,
        allocations: state.total.allocations,
        frees: state.total.frees,
        classes,
        untracked: UntrackedMemory::default(),
        budget: state.budget,
    }
}

fn checked_shared_reservation(
    state: &MemoryRootState,
    bytes: u64,
) -> Result<(u64, u64, u64), MemoryError> {
    let accounted = state
        .total
        .live_bytes
        .checked_add(state.reserved_bytes)
        .and_then(|value| value.checked_add(bytes))
        .ok_or(MemoryError::ByteOverflow)?;
    if let MemoryBudget::Bytes(limit) = state.budget {
        if accounted > limit.get() {
            return Err(MemoryError::BudgetExceeded {
                requested: bytes,
                budget: limit.get(),
                owned: state.total.live_bytes,
                reserved: state.reserved_bytes,
            });
        }
    }
    checked_counter_capacity(&state.total, bytes, state.reserved_allocations)?;
    let reserved_bytes = state
        .reserved_bytes
        .checked_add(bytes)
        .ok_or(MemoryError::ByteOverflow)?;
    let reserved_allocations = state
        .reserved_allocations
        .checked_add(1)
        .ok_or(MemoryError::AllocationCountOverflow)?;
    Ok((reserved_bytes, reserved_allocations, accounted))
}

fn checked_shared_commit(state: &MemoryRootState, bytes: u64) -> Result<u64, MemoryError> {
    if state.reserved_bytes < bytes || state.reserved_allocations == 0 {
        return Err(MemoryError::InvalidReservation);
    }
    let other_reservations = state.reserved_allocations - 1;
    checked_counter_capacity(&state.total, bytes, other_reservations)?;
    Ok(other_reservations)
}

fn checked_counter_capacity(
    counters: &MemoryCounters,
    bytes: u64,
    pending_allocations: u64,
) -> Result<(), MemoryError> {
    counters
        .live_bytes
        .checked_add(bytes)
        .ok_or(MemoryError::ByteOverflow)?;
    counters
        .live_allocations
        .checked_add(pending_allocations)
        .and_then(|value| value.checked_add(1))
        .ok_or(MemoryError::AllocationCountOverflow)?;
    counters
        .allocations
        .checked_add(pending_allocations)
        .and_then(|value| value.checked_add(1))
        .ok_or(MemoryError::AllocationCountOverflow)?;
    Ok(())
}

fn checked_reservation(
    state: &MemoryTrackerState,
    budget: MemoryBudget,
    class: MemoryClass,
    bytes: u64,
) -> Result<(u64, u64, u64, u64), MemoryError> {
    let accounted = state
        .total
        .live_bytes
        .checked_add(state.reserved_bytes)
        .and_then(|value| value.checked_add(bytes))
        .ok_or(MemoryError::ByteOverflow)?;
    if let MemoryBudget::Bytes(limit) = budget {
        let limit = limit.get();
        if accounted > limit {
            return Err(MemoryError::BudgetExceeded {
                requested: bytes,
                budget: limit,
                owned: state.total.live_bytes,
                reserved: state.reserved_bytes,
            });
        }
    }
    checked_counter_capacity(&state.total, bytes, state.reserved_allocations)?;
    let class_reservations = state.reserved_classes.get(&class).copied().unwrap_or(0);
    let class_counters = state.classes.get(&class).copied().unwrap_or_default();
    checked_counter_capacity(&class_counters, bytes, class_reservations)?;
    let reserved_bytes = state
        .reserved_bytes
        .checked_add(bytes)
        .ok_or(MemoryError::ByteOverflow)?;
    let reserved_allocations = state
        .reserved_allocations
        .checked_add(1)
        .ok_or(MemoryError::AllocationCountOverflow)?;
    let class_reservations = class_reservations
        .checked_add(1)
        .ok_or(MemoryError::AllocationCountOverflow)?;
    Ok((
        reserved_bytes,
        reserved_allocations,
        class_reservations,
        accounted,
    ))
}

fn decrement_reserved_class(classes: &mut BTreeMap<MemoryClass, u64>, class: MemoryClass) {
    let count = classes
        .get_mut(&class)
        .expect("reserved memory class invariant");
    *count = count
        .checked_sub(1)
        .expect("reserved memory class underflow");
    if *count == 0 {
        classes.remove(&class);
    }
}

fn record_allocate(counters: &mut MemoryCounters, bytes: u64) {
    counters.live_bytes = counters
        .live_bytes
        .checked_add(bytes)
        .expect("memory accounting byte overflow");
    counters.live_allocations = counters
        .live_allocations
        .checked_add(1)
        .expect("memory accounting allocation overflow");
    counters.allocations = counters
        .allocations
        .checked_add(1)
        .expect("memory accounting allocation overflow");
    counters.peak_live_bytes = counters.peak_live_bytes.max(counters.live_bytes);
    counters.peak_live_allocations = counters
        .peak_live_allocations
        .max(counters.live_allocations);
}

fn record_free(counters: &mut MemoryCounters, bytes: u64) {
    counters.live_bytes = counters
        .live_bytes
        .checked_sub(bytes)
        .expect("memory accounting byte underflow");
    counters.live_allocations = counters
        .live_allocations
        .checked_sub(1)
        .expect("memory accounting allocation underflow");
    counters.frees = counters
        .frees
        .checked_add(1)
        .expect("memory accounting free overflow");
}

fn move_live(state: &mut MemoryTrackerState, previous: MemoryClass, next: MemoryClass, bytes: u64) {
    let previous_counters = state.classes.entry(previous).or_default();
    previous_counters.live_bytes = previous_counters
        .live_bytes
        .checked_sub(bytes)
        .expect("memory accounting class byte underflow");
    previous_counters.live_allocations = previous_counters
        .live_allocations
        .checked_sub(1)
        .expect("memory accounting class allocation underflow");
    previous_counters.allocations = previous_counters
        .allocations
        .checked_sub(1)
        .expect("memory accounting class allocation underflow");
    let next_counters = state.classes.entry(next).or_default();
    next_counters.live_bytes = next_counters
        .live_bytes
        .checked_add(bytes)
        .expect("memory accounting class byte overflow");
    next_counters.live_allocations = next_counters
        .live_allocations
        .checked_add(1)
        .expect("memory accounting class allocation overflow");
    next_counters.allocations = next_counters
        .allocations
        .checked_add(1)
        .expect("memory accounting class allocation overflow");
    next_counters.peak_live_bytes = next_counters.peak_live_bytes.max(next_counters.live_bytes);
    next_counters.peak_live_allocations = next_counters
        .peak_live_allocations
        .max(next_counters.live_allocations);
}

/// The memory capacity reported by a backend driver.
///
/// This describes free and total device memory. `MemoryBudget` bounds Leone's
/// owned allocations separately and does not claim that the driver has space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryCapacity {
    Limited {
        available_bytes: u64,
        total_bytes: u64,
    },
    Unbounded,
}
