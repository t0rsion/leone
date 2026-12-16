use super::*;
use std::sync::{Arc, Barrier};
use std::thread;

#[test]
fn verifier_attention_preparation_checks_width_and_byte_extent() {
    let mut backend = crate::cpu::CpuBackend::new();
    let shape = AttentionShape::new(2, 1, 32, 8).unwrap();
    for dtype in [
        crate::KvCacheDtype::F32,
        crate::KvCacheDtype::F16,
        crate::KvCacheDtype::Q8,
    ] {
        assert!(backend.verify_attention_supported(shape, dtype, 8));
        assert_eq!(
            backend
                .verify_attention_scratch_bytes(shape, dtype, 8)
                .unwrap(),
            0
        );
        backend.prepare_verify_attention(shape, dtype, 8).unwrap();
        for positions in [0, 9] {
            assert!(!backend.verify_attention_supported(shape, dtype, positions));
            assert!(backend
                .verify_attention_scratch_bytes(shape, dtype, positions)
                .is_err());
            assert!(backend
                .prepare_verify_attention(shape, dtype, positions)
                .is_err());
        }
    }
    let wide = AttentionShape::new(1, 1, usize::MAX, 1).unwrap();
    assert!(!backend.verify_attention_supported(wide, crate::KvCacheDtype::F32, 1));
    assert!(matches!(
        backend.prepare_verify_attention(wide, crate::KvCacheDtype::F32, 1),
        Err(BackendError::SizeOverflow { .. })
    ));
    let unaligned = AttentionShape::new(1, 1, 16, 1).unwrap();
    assert!(!backend.verify_attention_supported(unaligned, crate::KvCacheDtype::Q8, 1));
}

#[test]
fn memory_tracker_returns_live_bytes_after_drop() {
    let tracker = MemoryTracker::default();
    let allocation = tracker.allocate(MemoryClass::KvCache, 128).unwrap();
    let duplicate = allocation.duplicate().unwrap();
    let live = tracker.snapshot();
    assert_eq!(live.live_bytes, 256);
    assert_eq!(live.class(MemoryClass::KvCache).live_allocations, 2);
    drop(duplicate);
    allocation.reclassify(MemoryClass::BackendScratch);
    let live = tracker.snapshot();
    assert_eq!(live.class(MemoryClass::KvCache).live_bytes, 0);
    assert_eq!(live.class(MemoryClass::BackendScratch).live_bytes, 128);
    assert_eq!(live.class(MemoryClass::BackendScratch).allocations, 1);
    assert_eq!(live.peak_live_bytes, 256);
    drop(allocation);
    let empty = tracker.snapshot();
    assert_eq!(empty.live_bytes, 0);
    assert_eq!(empty.frees, 2);
}

#[test]
fn memory_budget_reserves_before_commit_and_releases_on_drop() {
    let tracker = MemoryTracker::new(MemoryBudget::limited(128).unwrap());
    let reservation = tracker.reserve(MemoryClass::BackendScratch, 96).unwrap();
    let pending = tracker.snapshot();
    assert_eq!(pending.live_bytes, 0);
    assert_eq!(pending.reserved_bytes, 96);
    assert_eq!(pending.peak_owned_and_reserved_bytes, 96);
    assert!(matches!(
        tracker.reserve(MemoryClass::KvCache, 33),
        Err(MemoryError::BudgetExceeded { .. })
    ));
    drop(reservation);
    let after_failed_allocation = tracker.snapshot();
    assert_eq!(after_failed_allocation.reserved_bytes, 0);
    assert_eq!(after_failed_allocation.peak_owned_and_reserved_bytes, 96);

    let allocation = tracker.allocate(MemoryClass::KvCache, 96).unwrap();
    let live = tracker.snapshot();
    assert_eq!(live.reserved_bytes, 0);
    assert_eq!(live.peak_owned_and_reserved_bytes, 96);
    assert!(matches!(
        tracker.set_budget(MemoryBudget::limited(64).unwrap()),
        Err(MemoryError::BudgetBelowOwned { .. })
    ));
    assert_eq!(tracker.budget(), MemoryBudget::limited(128).unwrap());
    assert!(matches!(
        allocation.duplicate(),
        Err(MemoryError::BudgetExceeded { .. })
    ));
    drop(allocation);
    tracker
        .set_budget(MemoryBudget::limited(64).unwrap())
        .unwrap();
    assert_eq!(tracker.budget(), MemoryBudget::limited(64).unwrap());
}

#[test]
fn concurrent_reservations_share_one_budget() {
    let tracker = Arc::new(MemoryTracker::new(MemoryBudget::limited(128).unwrap()));
    let barrier = Arc::new(Barrier::new(4));
    let workers = (0..4)
        .map(|_| {
            let tracker = Arc::clone(&tracker);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                tracker.reserve(MemoryClass::KvCache, 64)
            })
        })
        .collect::<Vec<_>>();
    let reservations = workers
        .into_iter()
        .map(|worker| worker.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        reservations.iter().filter(|result| result.is_ok()).count(),
        2
    );
    assert_eq!(tracker.reserved_bytes(), 128);
    drop(reservations);
    assert_eq!(tracker.reserved_bytes(), 0);
}

#[test]
fn shared_parent_rejects_combined_overlap() {
    let root = MemoryTrackerRoot::new(MemoryBudget::limited(100).unwrap());
    let host = MemoryTracker::child(MemoryBudget::limited(60).unwrap(), root.clone());
    let device = MemoryTracker::child(MemoryBudget::limited(80).unwrap(), root.clone());
    let host_allocation = host.allocate(MemoryClass::ContractBuffer, 40).unwrap();
    let device_allocation = device.allocate(MemoryClass::ModelWeight, 40).unwrap();
    let staging = host.reserve(MemoryClass::ContractBuffer, 20).unwrap();
    let before_rejection = root.snapshot();
    assert!(matches!(
        device.reserve(MemoryClass::ModelWeight, 1),
        Err(MemoryError::BudgetExceeded {
            budget: 100,
            owned: 80,
            reserved: 20,
            ..
        })
    ));
    assert_eq!(root.snapshot(), before_rejection);
    assert_eq!(root.snapshot().reserved_bytes, 20);
    drop(staging);
    assert_eq!(root.snapshot().reserved_bytes, 0);
    drop(device_allocation);
    drop(host_allocation);
    assert_eq!(root.owned_bytes(), 0);
}

#[test]
fn shared_parent_reservation_commit_and_drop_charge_once() {
    let root = MemoryTrackerRoot::new(MemoryBudget::limited(64).unwrap());
    let child = MemoryTracker::child(MemoryBudget::limited(64).unwrap(), root.clone());
    let reservation = child.reserve(MemoryClass::KvCache, 32).unwrap();
    assert_eq!(child.snapshot().reserved_bytes, 32);
    assert_eq!(root.snapshot().reserved_bytes, 32);
    assert_eq!(child.snapshot().peak_owned_and_reserved_bytes, 32);
    assert_eq!(root.snapshot().peak_owned_and_reserved_bytes, 32);
    let allocation = reservation.commit().unwrap();
    assert_eq!(child.snapshot().live_bytes, 32);
    assert_eq!(root.snapshot().live_bytes, 32);
    assert_eq!(root.snapshot().allocations, 1);
    assert_eq!(child.snapshot().peak_owned_and_reserved_bytes, 32);
    assert_eq!(root.snapshot().peak_owned_and_reserved_bytes, 32);
    drop(allocation);
    assert_eq!(child.snapshot().live_bytes, 0);
    assert_eq!(root.snapshot().live_bytes, 0);
    assert_eq!(root.snapshot().frees, 1);
    assert_eq!(child.snapshot().peak_owned_and_reserved_bytes, 32);
    assert_eq!(root.snapshot().peak_owned_and_reserved_bytes, 32);
}

#[test]
fn shared_parent_failed_physical_allocation_rolls_back_reservation() {
    let root = MemoryTrackerRoot::new(MemoryBudget::limited(64).unwrap());
    let child = MemoryTracker::child(MemoryBudget::limited(64).unwrap(), root.clone());
    let reservation = child.reserve(MemoryClass::BackendScratch, 48).unwrap();
    assert_eq!(root.reserved_bytes(), 48);
    drop(reservation);
    assert_eq!(child.snapshot().reserved_bytes, 0);
    assert_eq!(root.snapshot().reserved_bytes, 0);
    assert_eq!(root.snapshot().live_bytes, 0);
    assert_eq!(root.snapshot().peak_owned_and_reserved_bytes, 48);
    let allocation = child.allocate(MemoryClass::BackendScratch, 64).unwrap();
    assert_eq!(root.owned_bytes(), 64);
    drop(allocation);
}

#[test]
fn child_rejection_leaves_shared_parent_unchanged() {
    let root = MemoryTrackerRoot::new(MemoryBudget::limited(128).unwrap());
    let child = MemoryTracker::child(MemoryBudget::limited(16).unwrap(), root.clone());
    assert!(matches!(
        child.reserve(MemoryClass::Activation, 17),
        Err(MemoryError::BudgetExceeded {
            budget: 16,
            owned: 0,
            reserved: 0,
            ..
        })
    ));
    assert_eq!(root.snapshot().live_bytes, 0);
    assert_eq!(root.snapshot().reserved_bytes, 0);
    assert_eq!(root.snapshot().peak_owned_and_reserved_bytes, 0);
    assert_eq!(child.snapshot().reserved_bytes, 0);
    assert_eq!(child.snapshot().peak_owned_and_reserved_bytes, 0);
}

#[test]
fn shared_parent_budget_change_includes_pending_siblings() {
    let root = MemoryTrackerRoot::new(MemoryBudget::limited(128).unwrap());
    let host = MemoryTracker::child(MemoryBudget::limited(128).unwrap(), root.clone());
    let device = MemoryTracker::child(MemoryBudget::limited(128).unwrap(), root.clone());
    let host_allocation = host.allocate(MemoryClass::ContractBuffer, 80).unwrap();
    let device_reservation = device.reserve(MemoryClass::ModelWeight, 40).unwrap();
    assert!(matches!(
        root.set_budget(MemoryBudget::limited(100).unwrap()),
        Err(MemoryError::BudgetBelowOwned {
            budget: 100,
            owned: 80,
            reserved: 40,
        })
    ));
    assert_eq!(root.budget(), MemoryBudget::limited(128).unwrap());
    assert!(matches!(
        host.set_budget(MemoryBudget::limited(79).unwrap()),
        Err(MemoryError::BudgetBelowOwned {
            budget: 79,
            owned: 80,
            reserved: 0,
        })
    ));
    drop(device_reservation);
    root.set_budget(MemoryBudget::limited(80).unwrap()).unwrap();
    drop(host_allocation);
}

#[test]
fn root_budget_updates_an_independent_tracker_view() {
    let tracker = MemoryTracker::new(MemoryBudget::limited(128).unwrap());
    let root = tracker.root();
    root.set_budget(MemoryBudget::limited(64).unwrap()).unwrap();
    assert_eq!(tracker.budget(), MemoryBudget::limited(64).unwrap());
    assert_eq!(
        tracker.snapshot().budget,
        MemoryBudget::limited(64).unwrap()
    );
}

#[test]
fn concurrent_sibling_reservations_share_parent_atomically() {
    let root = MemoryTrackerRoot::new(MemoryBudget::limited(64).unwrap());
    let host = MemoryTracker::child(MemoryBudget::limited(128).unwrap(), root.clone());
    let device = MemoryTracker::child(MemoryBudget::limited(128).unwrap(), root.clone());
    let barrier = Arc::new(Barrier::new(4));
    let workers = [host.clone(), device.clone(), host, device]
        .into_iter()
        .map(|tracker| {
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                tracker.reserve(MemoryClass::BackendScratch, 64)
            })
        })
        .collect::<Vec<_>>();
    let reservations = workers
        .into_iter()
        .map(|worker| worker.join().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        reservations.iter().filter(|result| result.is_ok()).count(),
        1
    );
    assert_eq!(root.reserved_bytes(), 64);
    assert_eq!(root.snapshot().peak_owned_and_reserved_bytes, 64);
    drop(reservations);
    assert_eq!(root.reserved_bytes(), 0);
    assert_eq!(root.snapshot().peak_owned_and_reserved_bytes, 64);
}

#[test]
fn shared_peak_includes_staggered_reservations() {
    let root = MemoryTrackerRoot::new(MemoryBudget::limited(128).unwrap());
    let host = MemoryTracker::child(MemoryBudget::limited(128).unwrap(), root.clone());
    let device = MemoryTracker::child(MemoryBudget::limited(128).unwrap(), root.clone());
    let host_reservation = host.reserve(MemoryClass::ContractBuffer, 64).unwrap();
    let device_reservation = device.reserve(MemoryClass::ModelWeight, 32).unwrap();

    let pending = root.snapshot();
    assert_eq!(pending.live_bytes, 0);
    assert_eq!(pending.reserved_bytes, 96);
    assert_eq!(pending.peak_owned_and_reserved_bytes, 96);
    assert_eq!(host.snapshot().peak_owned_and_reserved_bytes, 64);
    assert_eq!(device.snapshot().peak_owned_and_reserved_bytes, 32);

    let host_allocation = host_reservation.commit().unwrap();
    let committed = root.snapshot();
    assert_eq!(committed.live_bytes, 64);
    assert_eq!(committed.reserved_bytes, 32);
    assert_eq!(committed.peak_owned_and_reserved_bytes, 96);

    drop(device_reservation);
    assert_eq!(root.snapshot().live_bytes, 64);
    assert_eq!(root.snapshot().reserved_bytes, 0);
    assert_eq!(root.snapshot().peak_owned_and_reserved_bytes, 96);
    drop(host_allocation);
    assert_eq!(root.snapshot().live_bytes, 0);
    assert_eq!(root.snapshot().peak_owned_and_reserved_bytes, 96);
}

#[test]
fn failed_reservation_leaves_owned_reserved_peak_unchanged() {
    let root = MemoryTrackerRoot::new(MemoryBudget::limited(64).unwrap());
    let child = MemoryTracker::child(MemoryBudget::limited(64).unwrap(), root.clone());
    let allocation = child.allocate(MemoryClass::BackendScratch, 48).unwrap();
    let root_before = root.snapshot();
    let child_before = child.snapshot();

    assert!(matches!(
        child.reserve(MemoryClass::BackendScratch, 17),
        Err(MemoryError::BudgetExceeded { .. })
    ));
    assert_eq!(root.snapshot(), root_before);
    assert_eq!(child.snapshot(), child_before);

    drop(allocation);
    assert_eq!(root.snapshot().live_bytes, 0);
    assert_eq!(root.snapshot().peak_owned_and_reserved_bytes, 48);
    assert_eq!(child.snapshot().peak_owned_and_reserved_bytes, 48);
}

#[test]
fn shared_peak_records_simultaneous_ownership() {
    let root = MemoryTrackerRoot::new(MemoryBudget::limited(128).unwrap());
    let host = MemoryTracker::child(MemoryBudget::limited(128).unwrap(), root.clone());
    let device = MemoryTracker::child(MemoryBudget::limited(128).unwrap(), root.clone());
    let staging = host.allocate(MemoryClass::ContractBuffer, 64).unwrap();
    drop(staging);
    let weight = device.allocate(MemoryClass::ModelWeight, 32).unwrap();
    let snapshot = host.allocate(MemoryClass::ContractBuffer, 16).unwrap();

    assert_eq!(root.snapshot().live_bytes, 48);
    assert_eq!(root.snapshot().peak_live_bytes, 64);
    assert_eq!(root.snapshot().peak_owned_and_reserved_bytes, 64);
    assert_eq!(host.snapshot().peak_live_bytes, 64);
    assert_eq!(host.snapshot().peak_owned_and_reserved_bytes, 64);
    assert_eq!(device.snapshot().peak_live_bytes, 32);
    assert_eq!(device.snapshot().peak_owned_and_reserved_bytes, 32);
    drop((weight, snapshot));
    assert_eq!(root.snapshot().live_bytes, 0);
    assert_eq!(root.snapshot().peak_live_bytes, 64);
    assert_eq!(root.snapshot().peak_owned_and_reserved_bytes, 64);
}

#[test]
fn allocation_byte_overflow_is_rejected_without_state_change() {
    let tracker = MemoryTracker::default();
    let allocation = tracker
        .allocate(MemoryClass::ModelWeight, u64::MAX)
        .unwrap();
    assert!(matches!(
        tracker.reserve(MemoryClass::ModelWeight, 1),
        Err(MemoryError::ByteOverflow)
    ));
    assert_eq!(tracker.owned_bytes(), u64::MAX);
    assert_eq!(tracker.snapshot().peak_owned_and_reserved_bytes, u64::MAX);
    drop(allocation);
    assert_eq!(tracker.owned_bytes(), 0);
    assert_eq!(tracker.snapshot().peak_owned_and_reserved_bytes, u64::MAX);
}

#[test]
fn budget_types_reject_zero_and_charge_one_commit() {
    assert_eq!(MemoryBudget::limited(0), Err(MemoryError::ZeroBudget));
    let tracker = MemoryTracker::new(MemoryBudget::limited(64).unwrap());
    let reservation = tracker.reserve(MemoryClass::KvCache, 64).unwrap();
    assert_eq!(tracker.owned_bytes(), 0);
    let allocation = reservation.commit().unwrap();
    let live = tracker.snapshot();
    assert_eq!(live.live_bytes, 64);
    assert_eq!(live.reserved_bytes, 0);
    assert_eq!(live.allocations, 1);
    drop(allocation);
    assert_eq!(tracker.snapshot().frees, 1);
}

#[test]
fn qwen_shapes_have_checked_storage() {
    let matrix = QuantMatrix::new(151_936, 4_096, QuantFormat::Q6K).unwrap();
    assert_eq!(matrix.layout().unwrap().bytes(), 510_504_960);
    let attention = AttentionShape::new(32, 8, 128, 8_192).unwrap();
    assert_eq!(attention.query_elements().unwrap(), 4_096);
    assert_eq!(attention.cache_elements().unwrap(), 8_388_608);
}

#[test]
fn partial_quantized_rows_are_rejected() {
    assert!(matches!(
        QuantMatrix::new(1, 255, QuantFormat::Q4K),
        Err(BackendError::NotDivisible { .. })
    ));
}

#[test]
fn q8_zero_matrix_uses_complete_32_value_blocks() {
    let matrix = QuantMatrix::new(3, 64, QuantFormat::Q8Zero).unwrap();
    assert_eq!(matrix.row_bytes().unwrap(), 68);
    assert_eq!(matrix.layout().unwrap().bytes(), 204);
    assert_eq!(matrix.layout().unwrap().storage(), BufferStorage::Q8Zero);
    assert_ne!(matrix.layout().unwrap(), BufferLayout::q8_kv(192).unwrap());
    assert!(matches!(
        QuantMatrix::new(1, 31, QuantFormat::Q8Zero),
        Err(BackendError::NotDivisible { .. })
    ));
    assert!(matches!(
        QuantMatrix::new(1, 32, QuantFormat::Q4K),
        Err(BackendError::NotDivisible { .. })
    ));
    assert!(matches!(
        BufferLayout::quantized(33, QuantFormat::Q8Zero),
        Err(BackendError::NotDivisible { .. })
    ));
    assert!(matches!(
        BufferLayout::quantized(usize::MAX - 31, QuantFormat::Q8Zero),
        Err(BackendError::SizeOverflow { .. })
    ));
}

#[test]
fn attention_batch_stats_add_each_dispatch_and_saturate() {
    let mut stats = AttentionBatchStats::default();
    stats.record_dispatch(2, 4, 1);
    stats.record_dispatch(3, 0, 0);
    assert_eq!(
        stats,
        AttentionBatchStats {
            dispatches: 2,
            rows: 5,
            groups: 4,
            multi_row_groups: 1,
        }
    );
    stats.record_dispatch(usize::MAX, usize::MAX, usize::MAX);
    assert_eq!(
        stats,
        AttentionBatchStats {
            dispatches: 3,
            rows: usize::MAX,
            groups: usize::MAX,
            multi_row_groups: usize::MAX,
        }
    );
}
