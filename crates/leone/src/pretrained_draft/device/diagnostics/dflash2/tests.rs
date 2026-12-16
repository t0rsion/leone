use super::*;
use crate::pretrained_draft::device::selector::scratch_bytes;
use crate::CpuBuffer;

fn prepared(backend: &mut CpuBackend) -> PreparedDraft<CpuBackend> {
    PreparedDraft::fixture(
        backend,
        FrozenDraftFixture::Second,
        &HostStaging::unlimited(),
    )
}

#[test]
fn selector_rejects_unprepared_anchor_and_stale_rows_then_recovers() {
    let mut backend = CpuBackend::default();
    let draft = prepared(&mut backend);
    let fixture = fixture("second");
    let call = &fixture["calls"][0];
    let hidden = upload(&mut backend, &values(&call["hidden"]));
    let logits = upload(&mut backend, &values(&call["logits"]));
    let weights = draft.fixture_selector().unwrap();
    let plan = draft.fixture_plan();
    let mut scratch = SelectorScratch::new(&mut backend, draft.config(), 4, plan).unwrap();
    assert!(scratch
        .step(&mut backend, weights, plan, 1, 0, 0.8)
        .is_err());
    scratch
        .prepare(&mut backend, weights, plan, &hidden, &logits)
        .unwrap();
    reject_bad_steps(&mut backend, &mut scratch, &draft);
    scratch
        .step(&mut backend, weights, plan, 1, 0, 0.8)
        .unwrap();
    scratch.invalidate();
    assert!(scratch
        .step(&mut backend, weights, plan, 1, 0, 0.8)
        .is_err());
    let invalid = upload(&mut backend, &[0.0]);
    assert!(scratch
        .prepare(&mut backend, weights, plan, &hidden, &invalid)
        .is_err());
    assert!(scratch
        .step(&mut backend, weights, plan, 1, 0, 0.8)
        .is_err());
    scratch
        .prepare(&mut backend, weights, plan, &hidden, &logits)
        .unwrap();
    let before = backend.memory_accounting();
    backend.fail_allocations_after(0);
    scratch
        .step(&mut backend, weights, plan, 3, 0, 0.8)
        .unwrap();
    assert_eq!(backend.memory_accounting(), before);
}

fn reject_bad_steps(
    backend: &mut CpuBackend,
    scratch: &mut SelectorScratch<CpuBuffer>,
    draft: &PreparedDraft<CpuBackend>,
) {
    let weights = draft.fixture_selector().unwrap();
    let plan = draft.fixture_plan();
    for (row, predecessor, temperature) in [
        (0, 0, 0.8),
        (4, 0, 0.8),
        (1, draft.config().dimensions().vocabulary as u32, 0.8),
        (1, 0, f32::NAN),
        (1, 0, -0.1),
    ] {
        assert!(scratch
            .step(backend, weights, plan, row, predecessor, temperature)
            .is_err());
    }
}

#[test]
fn selector_partial_allocation_failure_releases_every_payload() {
    let mut backend = CpuBackend::default();
    let draft = prepared(&mut backend);
    let before = backend.memory_accounting();
    let make = |backend: &mut CpuBackend| {
        SelectorScratch::new(backend, draft.config(), 4, draft.fixture_plan())
    };
    let scratch = make(&mut backend).unwrap();
    let after = backend.memory_accounting();
    assert_eq!(
        after.live_bytes - before.live_bytes,
        scratch_bytes(draft.config(), 4).unwrap() as u64
    );
    drop(scratch);
    for fault in 0..after.allocations - before.allocations {
        backend.fail_allocations_after(fault as usize);
        assert!(make(&mut backend).is_err());
        assert_eq!(backend.memory_accounting().live_bytes, before.live_bytes);
        assert_eq!(
            backend.memory_accounting().reserved_bytes,
            before.reserved_bytes
        );
    }
}

#[test]
fn convolution_block_partial_allocation_failure_releases_every_payload() {
    let mut backend = CpuBackend::default();
    let draft = prepared(&mut backend);
    let before = backend.memory_accounting();
    let block = draft.allocate_block(&mut backend, 4).unwrap();
    let allocated = backend.memory_accounting().allocations - before.allocations;
    drop(block);
    for fault in 0..allocated {
        backend.fail_allocations_after(fault as usize);
        assert!(draft.allocate_block(&mut backend, 4).is_err());
        assert_eq!(backend.memory_accounting().live_bytes, before.live_bytes);
        assert_eq!(
            backend.memory_accounting().reserved_bytes,
            before.reserved_bytes
        );
    }
}
