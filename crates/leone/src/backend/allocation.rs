use super::{Backend, BackendError, MemoryClass, MemoryError, MemoryTracker};
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Weak};

pub(crate) type AllocationCharge = Box<dyn Send + Sync>;

type AllocationCharger =
    dyn Fn(MemoryClass, u64) -> Result<Option<AllocationCharge>, MemoryError> + Send + Sync;

/// Selects the owner that receives charges for allocations made through a tracker.
#[derive(Clone, Default)]
pub struct AllocationContext {
    charger: Option<Arc<ContextCharger>>,
}

struct ContextCharger {
    charge: Box<AllocationCharger>,
    credit: Weak<super::MemoryCredit>,
}

impl fmt::Debug for AllocationContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AllocationContext")
            .field("charged", &self.charger.is_some())
            .finish()
    }
}

impl AllocationContext {
    pub(crate) fn new<F>(charger: F) -> Self
    where
        F: Fn(MemoryClass, u64) -> Result<Option<AllocationCharge>, MemoryError>
            + Send
            + Sync
            + 'static,
    {
        Self::with_credit(Box::new(charger), Weak::new())
    }

    pub(crate) fn with_credit(
        charge: Box<AllocationCharger>,
        credit: Weak<super::MemoryCredit>,
    ) -> Self {
        Self {
            charger: Some(Arc::new(ContextCharger { charge, credit })),
        }
    }

    pub(super) fn credit(&self) -> Option<Arc<super::MemoryCredit>> {
        self.charger.as_ref()?.credit.upgrade()
    }

    /// Returns a context that charges no owner.
    ///
    /// Trackers still count every byte against their budgets. Unlike the default
    /// context, this context is active: an operation that falls back to a session's
    /// own context when the active one is empty charges nothing under it.
    pub fn unowned() -> Self {
        Self::new(|_class, _bytes| Ok(None))
    }

    pub(crate) fn shared(contexts: Vec<Self>) -> Self {
        let contexts: Vec<Self> = contexts
            .into_iter()
            .filter(|context| !context.is_empty())
            .collect();
        let Some(first) = contexts.first() else {
            return Self::default();
        };
        // Sibling branches draw batch scratch from their parent's reservation.
        if let Some(owner) = first.credit() {
            if contexts[1..].iter().all(|context| {
                context
                    .credit()
                    .is_some_and(|credit| Arc::ptr_eq(&credit, &owner))
            }) {
                return first.clone();
            }
        }
        Self::new(move |class, bytes| shared_charge(&contexts, class, bytes))
    }

    /// Returns whether allocations use the default uncharged context.
    pub fn is_empty(&self) -> bool {
        self.charger.is_none()
    }

    pub(crate) fn charge(
        &self,
        class: MemoryClass,
        bytes: u64,
    ) -> Result<Option<AllocationCharge>, MemoryError> {
        self.charger
            .as_ref()
            .map(|charger| (charger.charge)(class, bytes))
            .transpose()
            .map(Option::flatten)
    }

    /// Installs this context on a target until the returned guard is dropped.
    ///
    /// `S::from` selects this context for every target. `replace` must install
    /// its argument and return each target's previous context independently.
    /// It must continue succeeding while the guard is
    /// alive. The target remains borrowed by the guard so callers cannot alter
    /// the context through another mutable access.
    pub fn enter<'a, T: ?Sized, S: From<AllocationContext> + Default>(
        &'a self,
        target: &'a mut T,
        replace: fn(&mut T, S) -> Result<S, BackendError>,
    ) -> Result<AllocationScope<'a, T, S>, BackendError> {
        let previous = replace(target, self.clone().into())?;
        Ok(AllocationScope::new(target, self, previous, replace))
    }

    /// Runs backend allocations under this context until the returned guard is dropped.
    ///
    /// Every backend allocation, including scratch and readback storage, must use the
    /// context returned by [`Backend::allocation_context`]. A backend that successfully
    /// returns a context must continue supporting that hook for the guard's lifetime.
    ///
    /// ```compile_fail
    /// use leone::{AllocationContext, Backend};
    ///
    /// fn nested<B: Backend>(context: &AllocationContext, backend: &mut B) {
    ///     let mut outer = context.enter_backend(backend).unwrap();
    ///     let inner = context.enter_backend(&mut *outer).unwrap();
    ///     drop(outer);
    ///     drop(inner);
    /// }
    /// ```
    pub fn enter_backend<'a, B: Backend>(
        &'a self,
        backend: &'a mut B,
    ) -> Result<AllocationScope<'a, B>, BackendError> {
        self.enter(backend, replace_backend_context::<B>)
    }

    /// Borrows a tracker under this context until the guard drops.
    pub fn enter_tracker<'a>(
        &'a self,
        tracker: &'a mut MemoryTracker,
    ) -> AllocationScope<'a, MemoryTracker> {
        self.enter(tracker, replace_tracker_context)
            .expect("memory tracker allocation context replacement cannot fail")
    }
}

fn shared_charge(
    contexts: &[AllocationContext],
    class: MemoryClass,
    bytes: u64,
) -> Result<Option<AllocationCharge>, MemoryError> {
    let count = u64::try_from(contexts.len()).map_err(|_| MemoryError::AllocationCountOverflow)?;
    let share = bytes / count;
    let remainder =
        usize::try_from(bytes % count).map_err(|_| MemoryError::AllocationCountOverflow)?;
    let mut charges = Vec::with_capacity(contexts.len());
    for (index, context) in contexts.iter().enumerate() {
        let bytes = share
            .checked_add(u64::from(index < remainder))
            .ok_or(MemoryError::ByteOverflow)?;
        if bytes == 0 {
            continue;
        }
        if let Some(charge) = context.charge(class, bytes)? {
            charges.push(charge);
        }
    }
    Ok(Some(Box::new(charges)))
}

fn replace_backend_context<B: Backend>(
    backend: &mut B,
    context: AllocationContext,
) -> Result<AllocationContext, BackendError> {
    let current = backend.allocation_context()?;
    Ok(std::mem::replace(current, context))
}

fn replace_tracker_context(
    tracker: &mut MemoryTracker,
    context: AllocationContext,
) -> Result<AllocationContext, BackendError> {
    Ok(std::mem::replace(tracker.allocation_context(), context))
}

/// Borrows a target and its allocation context until restoration on drop.
#[must_use]
pub struct AllocationScope<'a, T: ?Sized, S: Default = AllocationContext> {
    target: &'a mut T,
    _context: &'a AllocationContext,
    previous: S,
    replace: fn(&mut T, S) -> Result<S, BackendError>,
}

impl<'a, T: ?Sized, S: Default> AllocationScope<'a, T, S> {
    fn new(
        target: &'a mut T,
        context: &'a AllocationContext,
        previous: S,
        replace: fn(&mut T, S) -> Result<S, BackendError>,
    ) -> Self {
        Self {
            target,
            _context: context,
            previous,
            replace,
        }
    }
}

impl<T: ?Sized, S: Default> Deref for AllocationScope<'_, T, S> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        self.target
    }
}

impl<T: ?Sized, S: Default> DerefMut for AllocationScope<'_, T, S> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.target
    }
}

impl<T: ?Sized, S: Default> Drop for AllocationScope<'_, T, S> {
    fn drop(&mut self) {
        let previous = std::mem::take(&mut self.previous);
        (self.replace)(self.target, previous)
            .expect("allocation context replacement cannot fail while its scope is alive");
    }
}
