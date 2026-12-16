use super::measurement::Measurement;
use super::MemoryAccounting;
use serde::Serialize;

/// Reports one fresh workload-backend memory observation.
///
/// Tracked and native counts are separate fields and can overlap. Host and device
/// reads need not be atomic. Available system bytes are an OS estimate.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BackendMemoryObservation {
    pub tracked_live_bytes: u64,
    pub tracked_reserved_bytes: u64,
    pub tracked_peak_live_bytes: u64,
    pub native_allocated_bytes: Measurement<u64>,
    pub recommended_working_set_bytes: Measurement<u64>,
    pub process_resident_bytes: Measurement<u64>,
    pub process_virtual_bytes: Measurement<u64>,
    pub system_total_bytes: Measurement<u64>,
    pub system_available_estimate_bytes: Measurement<u64>,
    /// Cumulative system swapout pages. A workload delta requires two observations.
    pub system_swapouts_pages: Measurement<u64>,
}

impl BackendMemoryObservation {
    /// Keeps tracked counts while marking native and OS sources unavailable.
    pub fn unavailable(accounting: &MemoryAccounting, reason: &'static str) -> Self {
        Self {
            tracked_live_bytes: accounting.live_bytes,
            tracked_reserved_bytes: accounting.reserved_bytes,
            tracked_peak_live_bytes: accounting.peak_live_bytes,
            native_allocated_bytes: Measurement::unavailable(reason),
            recommended_working_set_bytes: Measurement::unavailable(reason),
            process_resident_bytes: Measurement::unavailable(reason),
            process_virtual_bytes: Measurement::unavailable(reason),
            system_total_bytes: Measurement::unavailable(reason),
            system_available_estimate_bytes: Measurement::unavailable(reason),
            system_swapouts_pages: Measurement::unavailable(reason),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Backend, BufferLayout, CpuBackend, MeasurementStatus};

    #[test]
    fn default_observation_reads_current_accounting_without_inventing_native_values() {
        let mut backend = CpuBackend::new();
        let before = backend.observe_memory();
        let buffer = backend.allocate(BufferLayout::f32(8).unwrap()).unwrap();
        let allocated = backend.observe_memory();
        assert_eq!(allocated.tracked_live_bytes - before.tracked_live_bytes, 32);
        assert_eq!(
            allocated.native_allocated_bytes.status(),
            MeasurementStatus::Unavailable
        );
        assert_eq!(allocated.native_allocated_bytes.value(), None);
        assert_eq!(
            allocated.native_allocated_bytes.reason(),
            Some("source_unavailable")
        );
        drop(buffer);
        let released = backend.observe_memory();
        assert_eq!(released.tracked_live_bytes, before.tracked_live_bytes);
        assert_eq!(
            released.tracked_peak_live_bytes,
            allocated.tracked_peak_live_bytes
        );
    }

    #[test]
    fn missing_swapout_source_is_serialized_without_a_zero_counter() {
        let value = serde_json::to_value(CpuBackend::new().observe_memory()).unwrap();
        assert_eq!(value["system_swapouts_pages"]["status"], "unavailable");
        assert_eq!(
            value["system_swapouts_pages"]["reason"],
            "source_unavailable"
        );
        assert!(value["system_swapouts_pages"]["value"].is_null());
        assert_eq!(value["tracked_live_bytes"], 0);
    }
}
