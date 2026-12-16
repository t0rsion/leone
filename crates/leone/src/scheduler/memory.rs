use super::*;

/// Tracks allocations owned by live sessions and their requests.
///
/// The ledger keeps one charge per owner, using the greater of the owner's
/// promised admission bytes and the bytes held by live allocation guards.
/// Each physical allocation keeps one guard through forks and backend
/// keepalives. Its charge ends when the final device owner drops.
#[derive(Debug, Clone)]
pub struct SessionMemoryLedger {
    state: Arc<Mutex<SessionMemoryLedgerState>>,
}

#[derive(Debug, Default)]
struct SessionMemoryLedgerState {
    owners: BTreeMap<RequestId, Weak<SessionMemoryOwner>>,
    total_bytes: u64,
    limit_bytes: Option<u64>,
    peak_bytes: u64,
    peak_promise_overrun_bytes: u64,
}

#[derive(Debug)]
struct SessionMemoryOwner {
    ledger: Arc<Mutex<SessionMemoryLedgerState>>,
    bytes: Mutex<SessionMemoryOwnerBytes>,
}

#[derive(Debug, Default)]
struct SessionMemoryOwnerBytes {
    promised: u64,
    host: Option<Arc<crate::backend::MemoryCredit>>,
    live: u64,
}

/// A handle to one request or retained session's ledger owner.
#[derive(Debug, Clone)]
pub struct SessionMemoryReservation {
    owner: Arc<SessionMemoryOwner>,
}

/// A live allocation charge released when the guard is dropped.
#[derive(Debug)]
pub(crate) struct SessionAllocation {
    reservation: SessionMemoryReservation,
    bytes: u64,
}

impl Default for SessionMemoryLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionMemoryLedger {
    /// Creates an empty session memory ledger.
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(SessionMemoryLedgerState::default())),
        }
    }

    /// Returns the owner for `id` while a request or allocation still holds it.
    pub fn reservation(&self, id: RequestId) -> Option<SessionMemoryReservation> {
        let mut state = lock_memory(&self.state);
        state.owners.retain(|_, owner| owner.strong_count() != 0);
        state
            .owners
            .get(&id)
            .and_then(Weak::upgrade)
            .map(|owner| SessionMemoryReservation { owner })
    }

    /// Returns the current sum of owner charges.
    pub fn total_bytes(&self) -> u64 {
        lock_memory(&self.state).total_bytes
    }

    /// Returns the peak total charge, including admission promises.
    pub fn peak_bytes(&self) -> u64 {
        lock_memory(&self.state).peak_bytes
    }

    /// Returns the largest amount by which a promised owner's live bytes exceeded its promise.
    ///
    /// Owners without a promise, such as retained sessions and the service owner, do not count.
    pub fn peak_promise_overrun_bytes(&self) -> u64 {
        lock_memory(&self.state).peak_promise_overrun_bytes
    }

    /// Creates an owner for service-scoped allocations that no request identifier names.
    ///
    /// Its charge is the bytes its allocations hold. [`Self::total_bytes`] includes
    /// that charge, so admission promises never use those bytes.
    pub fn service_reservation(&self) -> SessionMemoryReservation {
        SessionMemoryReservation {
            owner: Arc::new(SessionMemoryOwner {
                ledger: Arc::clone(&self.state),
                bytes: Mutex::new(SessionMemoryOwnerBytes::default()),
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn test_reservation(&self, id: RequestId) -> SessionMemoryReservation {
        self.reserve_one(id, 0).unwrap()
    }

    pub(super) fn same_as(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }

    pub(super) fn set_limit(&self, limit: u64) -> Result<(), SchedulerError> {
        let mut state = lock_memory(&self.state);
        if state.total_bytes > limit {
            return Err(SchedulerError::InvalidPolicy(
                "session memory ledger exceeds scheduler capacity",
            ));
        }
        if state.limit_bytes.is_some_and(|value| value != limit) {
            return Err(SchedulerError::MemoryLedgerBound);
        }
        state.limit_bytes = Some(limit);
        Ok(())
    }

    pub(super) fn reserve_one(
        &self,
        id: RequestId,
        bytes: u64,
    ) -> Result<SessionMemoryReservation, SchedulerError> {
        let mut state = lock_memory(&self.state);
        state.charge_new([(id, bytes)])?;
        Ok(self.insert_owner(&mut state, id, bytes))
    }

    pub(super) fn reserve_group(
        &self,
        members: &[RequestSpec],
        promises: &[u64],
    ) -> Result<Vec<SessionMemoryReservation>, SchedulerError> {
        assert_eq!(members.len(), promises.len());
        let mut state = lock_memory(&self.state);
        let entries = members
            .iter()
            .zip(promises)
            .map(|(member, &bytes)| (member.id, bytes));
        state.charge_new(entries.clone())?;
        Ok(entries
            .map(|(id, bytes)| self.insert_owner(&mut state, id, bytes))
            .collect())
    }

    fn insert_owner(
        &self,
        state: &mut SessionMemoryLedgerState,
        id: RequestId,
        promised: u64,
    ) -> SessionMemoryReservation {
        let owner = Arc::new(SessionMemoryOwner {
            ledger: Arc::clone(&self.state),
            bytes: Mutex::new(SessionMemoryOwnerBytes {
                promised,
                ..Default::default()
            }),
        });
        state.owners.insert(id, Arc::downgrade(&owner));
        SessionMemoryReservation { owner }
    }
}

impl SessionMemoryLedgerState {
    // An allocation or another scheduler can claim capacity or IDs after planning.
    // The caller validates distinct IDs within the group before taking the lock.
    fn charge_new(
        &mut self,
        entries: impl IntoIterator<Item = (RequestId, u64)>,
    ) -> Result<(), SchedulerError> {
        let mut total = 0_u64;
        for (id, bytes) in entries {
            if self
                .owners
                .get(&id)
                .is_some_and(|owner| owner.strong_count() != 0)
            {
                return Err(SchedulerError::DuplicateRequest(id));
            }
            total = total
                .checked_add(bytes)
                .ok_or(SchedulerError::AccountingOverflow)?;
        }
        Ok(replace_ledger_charge(self, 0, total)?)
    }
}

impl SessionMemoryReservation {
    /// Returns an immutable allocation context for this reservation.
    pub fn allocation_context(&self) -> AllocationContext {
        let reservation = self.clone();
        let credit = lock_memory(&self.owner.bytes)
            .host
            .as_ref()
            .map(Arc::downgrade)
            .unwrap_or_default();
        AllocationContext::with_credit(
            Box::new(move |_class, bytes| {
                reservation
                    .allocate(bytes)
                    .map(|allocation| Some(Box::new(allocation) as AllocationCharge))
            }),
            credit,
        )
    }

    /// Reserves the host part of an admission promise before creating the allocation context.
    ///
    /// The request can reuse bytes freed before completion. Retained allocations
    /// keep their physical and logical charges after the scheduler ends the promise.
    pub fn reserve_host(
        &self,
        tracker: crate::MemoryTracker,
        bytes: u64,
    ) -> Result<(), MemoryError> {
        let mut owner = lock_memory(&self.owner.bytes);
        if owner.host.is_some() || owner.live != 0 || bytes > owner.promised {
            return Err(MemoryError::InvalidReservation);
        }
        owner.host = Some(Arc::new(crate::backend::MemoryCredit::reserve(
            tracker, bytes,
        )?));
        Ok(())
    }

    /// Charges one live allocation to this owner.
    pub(crate) fn allocate(&self, bytes: u64) -> Result<SessionAllocation, MemoryError> {
        if bytes == 0 {
            return Err(MemoryError::ZeroBytes);
        }
        let mut owner_bytes = lock_memory(&self.owner.bytes);
        let live_bytes = owner_bytes
            .live
            .checked_add(bytes)
            .ok_or(MemoryError::ByteOverflow)?;
        let old_charge = owner_charge(&owner_bytes);
        let new_charge = owner_bytes.promised.max(live_bytes);
        let mut ledger = lock_memory(&self.owner.ledger);
        replace_ledger_charge(&mut ledger, old_charge, new_charge)?;
        if owner_bytes.promised != 0 {
            ledger.peak_promise_overrun_bytes = ledger
                .peak_promise_overrun_bytes
                .max(live_bytes.saturating_sub(owner_bytes.promised));
        }
        owner_bytes.live = live_bytes;
        Ok(SessionAllocation {
            reservation: self.clone(),
            bytes,
        })
    }

    pub(super) fn set_promised(&self, bytes: u64) -> Result<(), SchedulerError> {
        let mut owner_bytes = lock_memory(&self.owner.bytes);
        let old_charge = owner_charge(&owner_bytes);
        let new_charge = bytes.max(owner_bytes.live);
        let mut ledger = lock_memory(&self.owner.ledger);
        replace_ledger_charge(&mut ledger, old_charge, new_charge)?;
        owner_bytes.promised = bytes;
        if bytes == 0 {
            let host = owner_bytes.host.take();
            drop(ledger);
            drop(owner_bytes);
            drop(host);
        }
        Ok(())
    }

    fn release_live(&self, bytes: u64) {
        let mut owner_bytes = lock_memory(&self.owner.bytes);
        let Some(live_bytes) = owner_bytes.live.checked_sub(bytes) else {
            debug_assert!(false, "session allocation guard outlived its owner bytes");
            return;
        };
        let old_charge = owner_charge(&owner_bytes);
        let new_charge = owner_bytes.promised.max(live_bytes);
        let mut ledger = lock_memory(&self.owner.ledger);
        if replace_ledger_charge(&mut ledger, old_charge, new_charge).is_ok() {
            owner_bytes.live = live_bytes;
        } else {
            debug_assert!(false, "session memory ledger underflow");
        }
    }
}

impl Drop for SessionAllocation {
    fn drop(&mut self) {
        self.reservation.release_live(self.bytes);
    }
}

fn owner_charge(owner: &SessionMemoryOwnerBytes) -> u64 {
    owner.promised.max(owner.live)
}

fn replace_ledger_charge(
    state: &mut SessionMemoryLedgerState,
    old_charge: u64,
    new_charge: u64,
) -> Result<(), MemoryError> {
    let total = state
        .total_bytes
        .checked_sub(old_charge)
        .and_then(|total| total.checked_add(new_charge))
        .ok_or(MemoryError::ByteOverflow)?;
    if let Some(budget) = state.limit_bytes.filter(|limit| total > *limit) {
        return Err(MemoryError::BudgetExceeded {
            requested: new_charge.saturating_sub(old_charge),
            budget,
            owned: state.total_bytes,
            reserved: 0,
        });
    }
    state.total_bytes = total;
    state.peak_bytes = state.peak_bytes.max(total);
    Ok(())
}

fn lock_memory<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}
