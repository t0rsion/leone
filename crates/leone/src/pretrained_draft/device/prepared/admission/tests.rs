use super::*;
use crate::{MemoryBudget, MemoryClass, MemoryTracker};

fn root(bytes: u64) -> MemoryTrackerRoot {
    MemoryTrackerRoot::new(MemoryBudget::limited(bytes).unwrap())
}

#[test]
fn unified_admission_counts_existing_host_and_device_bytes_together() {
    let shared = root(100);
    let device = MemoryTracker::child(MemoryBudget::Unlimited, shared.clone());
    let host = MemoryTracker::child(MemoryBudget::Unlimited, shared.clone());
    let _device = device.allocate(MemoryClass::ModelWeight, 50).unwrap();
    let _host = host.allocate(MemoryClass::ContractBuffer, 45).unwrap();
    assert!(roots(MemoryTopology::Unified, &shared, &shared, 5, 5).is_err());
    roots(MemoryTopology::Unified, &shared, &shared, 2, 3).unwrap();
}

#[test]
fn unified_admission_rejects_an_independent_host_root() {
    let device = root(100);
    let host = root(100);
    let device_tracker = MemoryTracker::child(MemoryBudget::Unlimited, device.clone());
    let host_tracker = MemoryTracker::child(MemoryBudget::Unlimited, host.clone());
    let _device = device_tracker
        .allocate(MemoryClass::ModelWeight, 50)
        .unwrap();
    let _host = host_tracker
        .allocate(MemoryClass::ContractBuffer, 45)
        .unwrap();
    assert!(matches!(
        roots(MemoryTopology::Unified, &device, &host, 5, 5),
        Err(DeviceDraftError::Plan(_))
    ));
}

#[test]
fn discrete_admission_checks_separate_physical_budgets() {
    let device = root(55);
    let host = root(50);
    let device_tracker = MemoryTracker::child(MemoryBudget::Unlimited, device.clone());
    let host_tracker = MemoryTracker::child(MemoryBudget::Unlimited, host.clone());
    let _device = device_tracker
        .allocate(MemoryClass::ModelWeight, 50)
        .unwrap();
    let _host = host_tracker
        .allocate(MemoryClass::ContractBuffer, 45)
        .unwrap();
    roots(MemoryTopology::Discrete, &device, &host, 5, 5).unwrap();
    assert!(roots(MemoryTopology::Discrete, &device, &host, 6, 5).is_err());
    assert!(roots(MemoryTopology::Discrete, &device, &host, 5, 6).is_err());
    assert!(roots(MemoryTopology::Discrete, &device, &device, 1, 1).is_err());
    assert!(roots(MemoryTopology::Unknown, &device, &host, 1, 1).is_err());
}
