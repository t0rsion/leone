use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// Host-observed latency for serialized Metal dispatches.
///
/// Each sample includes encoding, submission, GPU execution, and the completion
/// wait. These are not GPU timer measurements. Serialization changes overlap.
/// Sequences remain intact and contribute one sample under `sequence[op + op]`.
/// Their latency is not attributed to individual kernels.
///
/// Copy entries include blits and their unaligned shared-memory fallbacks.
/// Uploads and readbacks use CPU copies and are outside these totals, as are
/// allocation, standalone waits, sampling, and other host work.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DispatchLatencyProfile {
    /// Entries in order of first observation. An empty profile has no entries.
    pub entries: Vec<DispatchLatencyEntry>,
}

/// Accumulates completed dispatch latency for one operation or sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DispatchLatencyEntry {
    /// Kernel name, ordered sequence of kernel names, or buffer copy name.
    pub op: String,
    /// Kernel dispatch count. Sequences count each kernel; copies count calls.
    pub dispatch_count: u64,
    /// Sum of host-observed nanoseconds for successfully completed calls.
    pub total_nanoseconds: u128,
}

/// Controls profiling when a runtime exposes only a shared backend reference.
///
/// Handles from one backend share enablement and accumulated entries.
#[derive(Clone)]
pub struct DispatchLatencyProfileHandle {
    pub(crate) recorder: Rc<DispatchLatencyRecorder>,
}

impl DispatchLatencyProfileHandle {
    /// Enables serialized dispatch measurements without clearing prior entries.
    ///
    /// Uses the same semantics as [`crate::MetalBackend::set_dispatch_latency_profile`].
    pub fn set_enabled(&mut self, enabled: bool) {
        self.recorder.set_enabled(enabled);
    }

    /// Takes completed entries and resets their totals without changing enablement.
    ///
    /// This does not synchronize.
    pub fn take(&mut self) -> DispatchLatencyProfile {
        self.recorder.take()
    }
}

impl DispatchLatencyProfile {
    fn record(&mut self, op: String, dispatch_count: u64, total_nanoseconds: u128) {
        if let Some(entry) = self.entries.iter_mut().find(|entry| entry.op == op) {
            entry.dispatch_count += dispatch_count;
            entry.total_nanoseconds += total_nanoseconds;
        } else {
            self.entries.push(DispatchLatencyEntry {
                op,
                dispatch_count,
                total_nanoseconds,
            });
        }
    }
}

#[derive(Default)]
pub(crate) struct DispatchLatencyRecorder {
    enabled: Cell<bool>,
    needs_drain: Cell<bool>,
    profile: RefCell<DispatchLatencyProfile>,
}

impl DispatchLatencyRecorder {
    pub(crate) fn set_enabled(&self, enabled: bool) {
        if enabled && !self.enabled.get() {
            self.needs_drain.set(true);
        }
        self.enabled.set(enabled);
    }

    pub(crate) fn enabled(&self) -> bool {
        self.enabled.get()
    }

    pub(crate) fn take_needs_drain(&self) -> bool {
        self.needs_drain.replace(false)
    }

    pub(crate) fn record(&self, op: String, dispatch_count: u64, nanoseconds: u128) {
        self.profile
            .borrow_mut()
            .record(op, dispatch_count, nanoseconds);
    }

    pub(crate) fn take(&self) -> DispatchLatencyProfile {
        std::mem::take(&mut *self.profile.borrow_mut())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulation_keeps_operations_and_sequence_counts_separate() {
        let mut profile = DispatchLatencyProfile::default();
        profile.record("first".into(), 1, 7);
        profile.record("sequence[first + second]".into(), 2, 11);
        profile.record("first".into(), 1, 13);
        assert_eq!(
            profile.entries,
            [
                DispatchLatencyEntry {
                    op: "first".into(),
                    dispatch_count: 2,
                    total_nanoseconds: 20,
                },
                DispatchLatencyEntry {
                    op: "sequence[first + second]".into(),
                    dispatch_count: 2,
                    total_nanoseconds: 11,
                },
            ]
        );
    }

    #[test]
    fn take_resets_totals_and_preserves_the_enabled_setting() {
        let recorder = DispatchLatencyRecorder::default();
        assert!(!recorder.enabled());
        assert!(!recorder.take_needs_drain());
        assert!(recorder.take().entries.is_empty());
        recorder.set_enabled(true);
        assert!(recorder.take_needs_drain());
        assert!(!recorder.take_needs_drain());
        recorder.record("first".into(), 1, 7);
        let profile = recorder.take();
        assert_eq!(profile.entries[0].dispatch_count, 1);
        assert_eq!(profile.entries[0].total_nanoseconds, 7);
        assert!(recorder.enabled());
        assert!(recorder.take().entries.is_empty());
        recorder.record("first".into(), 1, 3);
        recorder.set_enabled(false);
        assert!(!recorder.enabled());
        assert_eq!(recorder.take().entries[0].total_nanoseconds, 3);
        recorder.set_enabled(true);
        assert!(recorder.take_needs_drain());
        recorder.set_enabled(true);
        assert!(!recorder.take_needs_drain());
    }

    #[test]
    fn handles_share_enablement_and_reset() {
        let recorder = Rc::new(DispatchLatencyRecorder::default());
        let mut first = DispatchLatencyProfileHandle {
            recorder: Rc::clone(&recorder),
        };
        let mut second = first.clone();
        first.set_enabled(true);
        assert!(recorder.enabled());
        recorder.record("first".into(), 1, 7);
        assert_eq!(second.take().entries[0].total_nanoseconds, 7);
        assert!(first.take().entries.is_empty());
        second.set_enabled(false);
        assert!(!recorder.enabled());
    }
}
