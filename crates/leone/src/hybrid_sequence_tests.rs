use super::*;
use crate::{BufferLayout, CpuBackend, CpuBuffer, GatedDeltaShape, MemoryBudget, Position};

const SLOTS: [HybridLayerSlot; 4] = [
    HybridLayerSlot::Recurrent { state_index: 0 },
    HybridLayerSlot::FullAttention { kv_index: 0 },
    HybridLayerSlot::Recurrent { state_index: 1 },
    HybridLayerSlot::FullAttention { kv_index: 1 },
];
fn attention_shape() -> AttentionShape {
    AttentionShape::new(2, 1, 4, 512).unwrap()
}
fn recurrent_shape() -> RecurrentShape {
    RecurrentShape::new(GatedDeltaShape::new(1, 2, 2, 3).unwrap(), 3).unwrap()
}
fn sequence(backend: &mut CpuBackend, staging: HostStaging) -> HybridSequence<CpuBackend> {
    HybridSequence::new(
        backend,
        &SLOTS,
        attention_shape(),
        attention_shape().max_context(),
        recurrent_shape(),
        KvCacheDtype::F16,
        staging,
    )
    .unwrap()
}
fn input(backend: &mut CpuBackend, values: &[f32]) -> CpuBuffer {
    backend
        .upload(
            BufferLayout::f32(values.len()).unwrap(),
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap()
}
fn advance(state: &mut HybridSequence<CpuBackend>, backend: &mut CpuBackend, value: f32) {
    let slab = input(backend, &vec![value; state.slab().layout().elements()]);
    let key = input(backend, &[value; 4]);
    let range = state.prepare_append(backend, 1).unwrap();
    let elements = state.slab().layout().elements();
    backend
        .write_f32_row(&slab, state.slab_mut().buffer_mut(), 0, elements)
        .unwrap();
    for layer in 0..2 {
        backend
            .kv_append_span(
                &key,
                &key,
                state.kv_mut().write_span(layer, range).unwrap(),
                attention_shape(),
                Position::Host(range.start),
            )
            .unwrap();
    }
    state.commit_append(backend, range).unwrap();
}
fn contents(backend: &mut CpuBackend, state: &HybridSequence<CpuBackend>) -> Vec<Vec<u8>> {
    let mut result = vec![backend
        .download_buffer(state.slab().buffer())
        .unwrap()
        .bytes()
        .to_vec()];
    for layer in 0..2 {
        for is_key in [true, false] {
            let mut data = Vec::new();
            for span in state.attention().read_spans(layer).unwrap() {
                let source = if is_key { span.key() } else { span.value() };
                data.extend_from_slice(
                    &backend.download_buffer(source).unwrap().bytes()[..span.token_count() * 8],
                );
            }
            result.push(data);
        }
    }
    result
}
fn restore_snapshot(
    backend: &mut CpuBackend,
    snapshot: &HybridSnapshot,
    staging: HostStaging,
) -> Result<HybridSequence<CpuBackend>, HybridStateError> {
    HybridSequence::from_snapshot(
        backend,
        snapshot,
        &SLOTS,
        attention_shape(),
        attention_shape().max_context(),
        recurrent_shape(),
        KvCacheDtype::F16,
        staging,
    )
}

#[test]
fn fork_copies_slab_shares_kv_and_checkpoints_remain_owned() {
    let mut backend = CpuBackend::new();
    let mut parent = sequence(&mut backend, HostStaging::unlimited());
    advance(&mut parent, &mut backend, 2.0);
    let before = contents(&mut backend, &parent);
    let checkpoint = parent.checkpoint(&mut backend).unwrap();
    let live = backend.memory_accounting().live_bytes;
    let mut child = parent.fork(&mut backend).unwrap();
    assert_eq!(
        backend.memory_accounting().live_bytes - live,
        parent.slab.layout().buffer_layout().unwrap().bytes() as u64 + 4
    );
    assert!(matches!(
        child.restore(&mut backend, &checkpoint),
        Err(HybridStateError::CheckpointOwner)
    ));
    advance(&mut parent, &mut backend, 3.0);
    advance(&mut child, &mut backend, 5.0);
    let child_before = contents(&mut backend, &child);
    let slab_address = parent.slab().buffer() as *const CpuBuffer;
    parent.restore(&mut backend, &checkpoint).unwrap();
    assert_eq!(slab_address, parent.slab().buffer() as *const CpuBuffer);
    assert_eq!(contents(&mut backend, &parent), before);
    assert_eq!(contents(&mut backend, &child), child_before);
}

#[test]
fn snapshot_restores_slab_and_kv_and_owns_host_budget() {
    let mut backend = CpuBackend::new();
    let staging = HostStaging::unlimited();
    let mut source = sequence(&mut backend, staging.clone());
    advance(&mut source, &mut backend, 2.0);
    let before = contents(&mut backend, &source);
    let reserved = staging.snapshot().reserved_bytes;
    let expected = source.snapshot_staging_bytes().unwrap();
    let snapshot = source.snapshot(&mut backend).unwrap();
    let actual = staging.snapshot();
    assert_eq!(
        actual.live_bytes + actual.reserved_bytes - reserved,
        expected
    );
    assert_eq!(snapshot.position(), 1);
    assert_eq!(staging.snapshot().live_bytes, snapshot.payload_bytes());
    drop(source);
    assert_eq!(backend.memory_accounting().live_bytes, 0);
    let restored = restore_snapshot(&mut backend, &snapshot, staging.clone()).unwrap();
    assert_eq!(contents(&mut backend, &restored), before);
    drop(snapshot);
    drop(restored);
    assert_eq!(staging.snapshot().live_bytes, 0);
    assert_eq!(staging.snapshot().reserved_bytes, 0);
    assert_eq!(backend.memory_accounting().live_bytes, 0);
}

#[test]
fn snapshot_host_budget_failure_releases_reservations() {
    let mut backend = CpuBackend::new();
    let staging = HostStaging::unlimited();
    let mut source = sequence(&mut backend, staging.clone());
    advance(&mut source, &mut backend, 2.0);
    let before = contents(&mut backend, &source);
    let host = staging.snapshot();
    staging
        .set_budget(MemoryBudget::limited(host.live_bytes + host.reserved_bytes).unwrap())
        .unwrap();
    assert!(source.snapshot(&mut backend).is_err());
    assert_eq!(staging.snapshot().reserved_bytes, host.reserved_bytes);
    assert_eq!(contents(&mut backend, &source), before);
}

#[test]
fn every_snapshot_restore_allocation_failure_releases_partial_state() {
    let mut backend = CpuBackend::new();
    let staging = HostStaging::unlimited();
    let mut source = sequence(&mut backend, staging.clone());
    advance(&mut source, &mut backend, 2.0);
    let snapshot = source.snapshot(&mut backend).unwrap();
    let slab_bytes = snapshot.slab.layout().bytes() as u64;
    let live = backend.memory_accounting().live_bytes;
    for allowance in [
        slab_bytes - 1,
        slab_bytes + 3,
        slab_bytes + 4 + 7,
        slab_bytes + 4 + 15,
        slab_bytes + 4 + 23,
        slab_bytes + 4 + 31,
    ] {
        let host = staging.snapshot().reserved_bytes;
        backend
            .set_memory_budget(MemoryBudget::limited(live + allowance).unwrap())
            .unwrap();
        assert!(restore_snapshot(&mut backend, &snapshot, staging.clone()).is_err());
        backend.set_memory_budget(MemoryBudget::Unlimited).unwrap();
        assert_eq!(backend.memory_accounting().live_bytes, live);
        assert_eq!(staging.snapshot().reserved_bytes, host);
    }
}

#[test]
fn snapshot_layout_mismatch_precedes_allocation() {
    let mut backend = CpuBackend::new();
    let source = sequence(&mut backend, HostStaging::unlimited());
    let snapshot = source.snapshot(&mut backend).unwrap();
    let allocations = backend.memory_accounting().allocations;
    assert!(HybridSequence::from_snapshot(
        &mut backend,
        &snapshot,
        &SLOTS,
        attention_shape(),
        attention_shape().max_context(),
        recurrent_shape(),
        KvCacheDtype::F32,
        HostStaging::unlimited()
    )
    .is_err());
    assert_eq!(backend.memory_accounting().allocations, allocations);
}

#[test]
fn malformed_layer_maps_fail_before_allocating_state() {
    let mut backend = CpuBackend::new();
    let before = backend.memory_accounting();
    for slots in [
        &[][..],
        &[HybridLayerSlot::FullAttention { kv_index: 0 }][..],
        &[HybridLayerSlot::Recurrent { state_index: 0 }][..],
        &[
            HybridLayerSlot::Recurrent { state_index: 1 },
            HybridLayerSlot::FullAttention { kv_index: 0 },
        ][..],
    ] {
        assert!(matches!(
            HybridSequence::new(
                &mut backend,
                slots,
                attention_shape(),
                attention_shape().max_context(),
                recurrent_shape(),
                KvCacheDtype::F16,
                HostStaging::unlimited()
            ),
            Err(HybridStateError::LayerMap)
        ));
        assert_eq!(backend.memory_accounting(), before);
    }
}

#[test]
fn failed_checkpoint_restore_preserves_live_state() {
    let mut backend = CpuBackend::new();
    let mut state = sequence(&mut backend, HostStaging::unlimited());
    let checkpoint = state.checkpoint(&mut backend).unwrap();
    advance(&mut state, &mut backend, 3.0);
    let before = contents(&mut backend, &state);
    let live = backend.memory_accounting().live_bytes;
    backend
        .set_memory_budget(MemoryBudget::limited(live).unwrap())
        .unwrap();
    assert!(state.restore(&mut backend, &checkpoint).is_err());
    backend.set_memory_budget(MemoryBudget::Unlimited).unwrap();
    assert_eq!(contents(&mut backend, &state), before);
    state.require_healthy().unwrap();
}

fn advance_empty(state: &mut HybridSequence<CpuBackend>, backend: &mut CpuBackend) {
    let range = state.prepare_append(backend, 1).unwrap();
    state.commit_append(backend, range).unwrap();
}

#[test]
fn reserved_tail_keeps_one_span_and_constant_live_allocations() {
    let mut backend = CpuBackend::new();
    let mut state = sequence(&mut backend, HostStaging::unlimited());
    state.reserve_kv(&mut backend, 40).unwrap();
    let before = backend.memory_accounting();
    backend.fail_allocations_after(0);
    state.reserve_kv(&mut backend, 40).unwrap();
    for _ in 0..40 {
        advance_empty(&mut state, &mut backend);
    }
    assert_eq!(backend.memory_accounting().allocations, before.allocations);
    assert_eq!(state.attention().read_spans(0).unwrap().len(), 1);
}

#[test]
fn reserved_tail_crossing_256_grows_by_the_existing_segment_size() {
    let mut backend = CpuBackend::new();
    let mut state = sequence(&mut backend, HostStaging::unlimited());
    state.reserve_kv(&mut backend, 300).unwrap();
    let before = backend.memory_accounting();
    let before_physical = state.attention().physical_bytes();
    backend.fail_allocations_after(0);
    for _ in 0..300 {
        advance_empty(&mut state, &mut backend);
    }
    let after = backend.memory_accounting();
    assert_eq!(after.allocations, before.allocations);
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(state.attention().physical_bytes(), before_physical);
    backend.clear_allocation_failure();
    advance_empty(&mut state, &mut backend);
    assert_eq!(state.position(), 301);
    assert_eq!(state.attention().read_spans(0).unwrap().len(), 2);
    assert_eq!(
        state.attention().read_spans(0).unwrap()[1].capacity_token_count(),
        256.min(attention_shape().max_context() - 300)
    );
    let after = backend.memory_accounting();
    assert!(after.allocations > before.allocations);
    assert!(after.live_bytes > before.live_bytes);
    assert!(state.attention().physical_bytes() > before_physical);
}

#[test]
fn checkpoint_restore_does_not_reallocate_an_uncommitted_reserved_tail() {
    let mut backend = CpuBackend::new();
    let mut state = sequence(&mut backend, HostStaging::unlimited());
    state.reserve_kv(&mut backend, 300).unwrap();
    let checkpoint = state.checkpoint(&mut backend).unwrap();

    // A soft reservation is physical state, not checkpoint state. Restoring
    // this empty-prefix checkpoint only clones its device-position buffer.
    backend.fail_allocations_after(1);
    state.restore(&mut backend, &checkpoint).unwrap();
    backend.clear_allocation_failure();
    state.require_healthy().unwrap();
    assert_eq!(state.position(), 0);
}

#[test]
fn unreserved_tail_grows_in_256_token_segments() {
    let mut backend = CpuBackend::new();
    let mut state = sequence(&mut backend, HostStaging::unlimited());
    for _ in 0..300 {
        advance_empty(&mut state, &mut backend);
    }
    assert_eq!(state.position(), 300);
    assert_eq!(state.attention().read_spans(0).unwrap().len(), 2);
}

#[test]
fn reserved_nested_forks_keep_private_suffixes_after_parent_drop() {
    let mut backend = CpuBackend::new();
    let mut parent = sequence(&mut backend, HostStaging::unlimited());
    advance(&mut parent, &mut backend, 2.0);
    let mut child = parent.fork(&mut backend).unwrap();
    advance(&mut child, &mut backend, 3.0);
    let mut grandchild = child.fork(&mut backend).unwrap();
    let before = contents(&mut backend, &grandchild);
    drop(parent);
    child.reserve_kv(&mut backend, 40).unwrap();
    advance(&mut child, &mut backend, 5.0);
    assert_eq!(contents(&mut backend, &grandchild), before);
    drop(child);
    advance(&mut grandchild, &mut backend, 7.0);
    assert_eq!(grandchild.position(), 3);
}

#[test]
fn poison_discards_pending_and_restore_clears_it() {
    let mut backend = CpuBackend::new();
    let mut state = sequence(&mut backend, HostStaging::unlimited());
    advance(&mut state, &mut backend, 2.0);
    let checkpoint = state.checkpoint(&mut backend).unwrap();
    state.prepare_append(&mut backend, 2).unwrap();
    state.poison();
    assert!(state.attention().pending_range().is_none());
    assert!(matches!(
        state.snapshot(&mut backend),
        Err(HybridStateError::Poisoned)
    ));
    assert!(matches!(
        state.checkpoint(&mut backend),
        Err(HybridStateError::Poisoned)
    ));
    assert!(matches!(
        state.fork(&mut backend),
        Err(HybridStateError::Poisoned)
    ));
    state.restore(&mut backend, &checkpoint).unwrap();
    state.check_append(1).unwrap();
    assert_eq!(state.position(), 1);
}

#[test]
fn shared_decode_tokens_follow_identical_leading_spans() {
    let mut backend = CpuBackend::new();
    let mut parent = sequence(&mut backend, HostStaging::unlimited());
    for _ in 0..4 {
        advance(&mut parent, &mut backend, 1.0);
    }
    let first_end = parent.position();
    let _share = parent.fork(&mut backend).unwrap();
    for _ in 0..3 {
        advance(&mut parent, &mut backend, 2.0);
    }
    let prefix = parent.position();
    let mut children: Vec<_> = (0..5).map(|_| parent.fork(&mut backend).unwrap()).collect();
    prepare_tails(&mut backend, &mut children);
    assert_eq!(shared_of(&children), prefix);
    children[0].kv_mut().truncate(first_end).unwrap();
    prepare_tails(&mut backend, std::slice::from_mut(&mut children[0]));
    assert_eq!(shared_of(&children), first_end);
    children[0].kv_mut().truncate(0).unwrap();
    prepare_tails(&mut backend, std::slice::from_mut(&mut children[0]));
    assert_eq!(shared_of(&children), 0);
}

fn prepare_tails(backend: &mut CpuBackend, sequences: &mut [HybridSequence<CpuBackend>]) {
    for sequence in sequences {
        sequence.prepare_append(backend, 1).unwrap();
    }
}

fn shared_of(sequences: &[HybridSequence<CpuBackend>]) -> usize {
    let views: Vec<_> = sequences.iter().collect();
    crate::model::hybrid_forward::rows::shared_decode_tokens(&views)
}
