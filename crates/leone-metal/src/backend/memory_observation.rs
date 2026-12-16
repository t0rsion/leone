use super::MetalDeviceInfo;
use crate::MetalHostMemorySnapshot;
use leone::{BackendError, BackendMemoryObservation, Measurement, MemoryAccounting};

pub(super) fn assemble(
    accounting: MemoryAccounting,
    device: Result<MetalDeviceInfo, BackendError>,
    host: Result<MetalHostMemorySnapshot, String>,
) -> BackendMemoryObservation {
    BackendMemoryObservation {
        tracked_live_bytes: accounting.live_bytes,
        tracked_reserved_bytes: accounting.reserved_bytes,
        tracked_peak_live_bytes: accounting.peak_live_bytes,
        native_allocated_bytes: field(&device, |value| Some(value.current_allocated)),
        recommended_working_set_bytes: field(&device, |value| Some(value.recommended_working_set)),
        process_resident_bytes: field(&host, |value| value.process_resident_bytes),
        process_virtual_bytes: field(&host, |value| value.process_virtual_bytes),
        system_total_bytes: field(&host, |value| value.system_total_bytes),
        system_available_estimate_bytes: field(&host, |value| value.system_available_bytes),
        system_swapouts_pages: field(&host, |value| value.system_swapouts_pages),
    }
}

fn field<T, E>(source: &Result<T, E>, value: impl FnOnce(&T) -> Option<u64>) -> Measurement<u64> {
    match source {
        Ok(source) => value(source)
            .map(Measurement::observed)
            .unwrap_or_else(|| Measurement::unavailable("source_unavailable")),
        Err(_) => Measurement::unavailable("read_failed"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> MetalDeviceInfo {
        MetalDeviceInfo {
            max_buffer_length: 400,
            recommended_working_set: 300,
            current_allocated: 200,
            supports_simdgroup_matrix: false,
        }
    }

    #[test]
    fn native_observations_remain_independent_of_tracked_counts() {
        let accounting = MemoryAccounting {
            live_bytes: 1,
            reserved_bytes: 2,
            peak_live_bytes: 3,
            ..MemoryAccounting::default()
        };
        let host = MetalHostMemorySnapshot {
            process_resident_bytes: Some(4),
            process_virtual_bytes: Some(5),
            system_total_bytes: Some(6),
            system_available_bytes: Some(0),
            system_swapouts_pages: Some(0),
            ..MetalHostMemorySnapshot::default()
        };
        let observed = assemble(accounting, Ok(device()), Ok(host));
        assert_eq!(observed.tracked_live_bytes, 1);
        assert_eq!(observed.tracked_reserved_bytes, 2);
        assert_eq!(observed.tracked_peak_live_bytes, 3);
        assert_eq!(observed.native_allocated_bytes.value(), Some(&200));
        assert_eq!(observed.recommended_working_set_bytes.value(), Some(&300));
        assert_eq!(observed.process_resident_bytes.value(), Some(&4));
        assert_eq!(observed.process_virtual_bytes.value(), Some(&5));
        assert_eq!(observed.system_total_bytes.value(), Some(&6));
        assert_eq!(observed.system_available_estimate_bytes.value(), Some(&0));
        assert_eq!(observed.system_swapouts_pages.value(), Some(&0));
    }

    #[test]
    fn failed_device_read_preserves_host_observations() {
        let error = BackendError::operation("test observation", "read failed");
        let host = MetalHostMemorySnapshot {
            process_resident_bytes: Some(4),
            ..MetalHostMemorySnapshot::default()
        };
        let observed = assemble(MemoryAccounting::default(), Err(error), Ok(host));
        assert_eq!(
            observed.native_allocated_bytes.reason(),
            Some("read_failed")
        );
        assert_eq!(
            observed.recommended_working_set_bytes.reason(),
            Some("read_failed")
        );
        assert_eq!(observed.process_resident_bytes.value(), Some(&4));
        assert_eq!(
            observed.system_swapouts_pages.reason(),
            Some("source_unavailable")
        );
    }

    #[test]
    fn failed_host_read_preserves_device_observations() {
        let observed = assemble(
            MemoryAccounting::default(),
            Ok(device()),
            Err("read failed".into()),
        );
        assert_eq!(observed.native_allocated_bytes.value(), Some(&200));
        assert_eq!(observed.recommended_working_set_bytes.value(), Some(&300));
        assert_eq!(
            observed.process_resident_bytes.reason(),
            Some("read_failed")
        );
        assert_eq!(observed.process_virtual_bytes.reason(), Some("read_failed"));
        assert_eq!(observed.system_total_bytes.reason(), Some("read_failed"));
        assert_eq!(
            observed.system_available_estimate_bytes.reason(),
            Some("read_failed")
        );
        assert_eq!(observed.system_swapouts_pages.reason(), Some("read_failed"));
    }
}
