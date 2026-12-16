use super::*;
use crate::KvReadView;
use crate::{AttentionShape, CpuBackend, MemoryClass};

fn test_shape() -> AttentionShape {
    AttentionShape::new(4, 2, 32, 64).expect("test shape is valid")
}

#[test]
fn checked_kv_host_reservation_reports_capacity_overflow() {
    let mut values = Vec::<u8>::new();
    let error = reserve_vec(&mut values, usize::MAX, "allocate KV rollback tokens")
        .expect_err("capacity overflow must be returned");
    assert!(matches!(
        error,
        BackendError::Operation {
            operation: "allocate KV rollback tokens",
            ..
        }
    ));
    assert!(values.is_empty());
}

#[test]
fn layer_reservation_rejects_overflow_before_backend_allocations() {
    let mut backend = CpuBackend::new();
    let layout = BufferLayout::u32(1).expect("test layout is valid");
    let error = KvState::<CpuBackend>::allocate_layers(&mut backend, layout, usize::MAX)
        .expect_err("layer metadata overflow must be returned");
    assert!(matches!(
        error,
        BackendError::Operation {
            operation: "allocate KV layers",
            ..
        }
    ));
    assert_eq!(backend.memory_accounting().live_allocations, 0);
}

fn segmented_state(backend: &mut CpuBackend) -> KvState<CpuBackend> {
    let mut state = KvState::new(backend, 2, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    for _ in 0..3 {
        let range = state
            .prepare_append(backend, 2, 4, 4)
            .expect("segment allocation succeeds");
        state.commit_append(range).expect("segment commits");
    }
    state
}

fn assert_gap_free_spans(state: &KvState<CpuBackend>) {
    let spans = state.read_spans(0).expect("spans are readable");
    let view = KvReadView::new(&spans).expect("spans are gap free");
    let mut end = 0;
    for span in &spans {
        assert_eq!(span.logical_start(), end);
        end = span.mapped_end();
    }
    assert_eq!(view.mapped_tokens(), end);
}

fn stage_cut(
    backend: &mut CpuBackend,
    state: &mut KvState<CpuBackend>,
    cut: usize,
) -> KvAppendRange {
    state
        .prepare_append_at(backend, 2, cut, 1, 4)
        .expect("cut stages")
}

#[test]
fn fork_shares_kv_storage_and_copies_only_position_state() {
    let mut backend = CpuBackend::new();
    let mut source = KvState::new(&mut backend, 2, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let range = source
        .prepare_append(&mut backend, 2, 4, 8)
        .expect("append allocation succeeds");
    source.commit_append(range).expect("append commits");
    let before = backend.memory_accounting().class(MemoryClass::KvCache);
    let child = KvState::fork(&mut backend, &source).expect("fork succeeds");
    let after = backend.memory_accounting().class(MemoryClass::KvCache);
    assert_eq!(after.live_bytes - before.live_bytes, 4);
    assert_eq!(source.physical_bytes() - 4, child.physical_bytes() - 4);
    assert_eq!(source.position, child.position);
}

#[test]
fn source_append_after_fork_allocates_a_private_tail() {
    let mut backend = CpuBackend::new();
    let mut source = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let range = source
        .prepare_append(&mut backend, 1, 2, 4)
        .expect("append allocation succeeds");
    source.commit_append(range).expect("append commits");
    let child = KvState::fork(&mut backend, &source).expect("fork succeeds");
    let before = backend.memory_accounting().class(MemoryClass::KvCache);
    let range = source
        .prepare_append(&mut backend, 1, 1, 4)
        .expect("copy-on-write allocation succeeds");
    let after = backend.memory_accounting().class(MemoryClass::KvCache);
    assert!(after.live_bytes > before.live_bytes);
    source.commit_append(range).expect("append commits");
    assert_eq!(child.position, 2);
    assert_eq!(source.position, 3);
}

#[test]
fn truncate_drops_private_segments_without_rewriting_shared_prefix() {
    let mut backend = CpuBackend::new();
    let mut source = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let first = source
        .prepare_append(&mut backend, 1, 2, 2)
        .expect("first append allocation succeeds");
    source.commit_append(first).expect("first append commits");
    let child = KvState::fork(&mut backend, &source).expect("fork succeeds");
    let second = source
        .prepare_append(&mut backend, 1, 2, 2)
        .expect("second append allocation succeeds");
    source.commit_append(second).expect("second append commits");
    let revision = source.revision();
    source.truncate(2).expect("truncate succeeds");
    assert!(source.revision() > revision);
    assert_eq!(source.position, child.position);
    assert_eq!(
        backend
            .memory_accounting()
            .class(MemoryClass::KvCache)
            .live_allocations,
        4
    );
}

#[test]
fn shared_pending_tail_is_restaged_and_invalidates_the_old_plan() {
    let mut backend = CpuBackend::new();
    let mut source = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let first = source
        .prepare_append(&mut backend, 1, 2, 4)
        .expect("first append allocation succeeds");
    source.commit_append(first).expect("first append commits");
    let pending = source
        .prepare_append(&mut backend, 1, 1, 4)
        .expect("pending append stages");
    let child = KvState::fork(&mut backend, &source).expect("fork succeeds");
    let revision = source.revision();
    let restaged = source
        .prepare_append(&mut backend, 1, 1, 4)
        .expect("shared pending append restages");
    assert_ne!(restaged.segment_index, pending.segment_index);
    assert!(source.revision() > revision);
    assert_eq!(child.position, 2);
}

#[test]
fn truncating_at_the_committed_position_invalidates_graph_state() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let range = state
        .prepare_append(&mut backend, 1, 2, 2)
        .expect("append allocation succeeds");
    state.commit_append(range).expect("append commits");
    let revision = state.revision();
    state.truncate(state.position).expect("truncate succeeds");
    assert!(state.revision() > revision);
}

#[test]
fn failed_tail_allocation_preserves_committed_state_and_releases_partials() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let first = state
        .prepare_append(&mut backend, 1, 2, 2)
        .expect("first append allocation succeeds");
    state.commit_append(first).expect("append commits");
    let before = backend.memory_accounting();
    backend.fail_allocations_after(1);
    let result = state.prepare_append(&mut backend, 2, 1, 4);
    assert!(result.is_err());
    assert_eq!(state.position, 2);
    assert_eq!(state.segments.len(), 1);
    let after = backend.memory_accounting();
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.live_allocations, before.live_allocations);
}

#[test]
fn failed_staged_branch_append_restores_the_warm_layout() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let first = state
        .prepare_append(&mut backend, 1, 2, 2)
        .expect("first append allocation succeeds");
    state.commit_append(first).expect("first append commits");
    let second = state
        .prepare_append(&mut backend, 1, 2, 2)
        .expect("second append allocation succeeds");
    state.commit_append(second).expect("second append commits");
    let before = backend.memory_accounting();
    let revision = state.revision();
    backend.fail_allocations_after(0);
    let result = state.prepare_append_at(&mut backend, 1, 2, 1, 4);
    assert!(result.is_err());
    assert_eq!(state.position, 4);
    assert_eq!(state.revision(), revision);
    assert_eq!(state.segments.len(), 2);
    assert_eq!(state.segments[0].committed_tokens, 2);
    assert_eq!(state.segments[1].committed_tokens, 2);
    let after = backend.memory_accounting();
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.live_allocations, before.live_allocations);
}

#[test]
fn staged_branch_append_commits_only_after_the_target_is_ready() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let first = state
        .prepare_append(&mut backend, 1, 2, 2)
        .expect("first append allocation succeeds");
    state.commit_append(first).expect("first append commits");
    let second = state
        .prepare_append(&mut backend, 1, 2, 2)
        .expect("second append allocation succeeds");
    state.commit_append(second).expect("second append commits");
    let range = state
        .prepare_append_at(&mut backend, 1, 2, 1, 4)
        .expect("branch append stages");
    assert_eq!(range.start, 2);
    assert_eq!(state.position, 2);
    state.commit_append(range).expect("branch append commits");
    assert_eq!(state.position, 3);
}

#[test]
fn interior_branch_shortens_the_retained_tail_after_removing_segments() {
    let mut backend = CpuBackend::new();
    let mut state = segmented_state(&mut backend);
    let range = state
        .prepare_append_at(&mut backend, 2, 6, 1, 4)
        .expect("interior branch stages");
    assert_eq!(range.start, 6);
    assert_eq!(state.segments.len(), 2);
    assert_eq!(state.segments[0].committed_tokens, 4);
    assert_eq!(state.segments[1].committed_tokens, 2);
    assert_gap_free_spans(&state);
    state.commit_append(range).expect("branch append commits");
    assert_eq!(state.position, 7);
    assert_gap_free_spans(&state);
}

#[test]
fn staged_branch_cuts_keep_contiguous_spans_for_shared_and_private_prefixes() {
    let cuts = [0, 2, 4, 6, 8, 10, 12];
    for shared in [false, true] {
        for cut in cuts {
            let mut backend = CpuBackend::new();
            let mut source = segmented_state(&mut backend);
            if shared {
                let mut branch = KvState::fork(&mut backend, &source).expect("fork succeeds");
                let range = stage_cut(&mut backend, &mut branch, cut);
                assert_gap_free_spans(&branch);
                branch.commit_append(range).expect("cut commits");
                assert_eq!(branch.position, cut + 1);
                assert_eq!(source.position, 12);
                assert_gap_free_spans(&source);
            } else {
                let range = stage_cut(&mut backend, &mut source, cut);
                assert_gap_free_spans(&source);
                source.commit_append(range).expect("cut commits");
                assert_eq!(source.position, cut + 1);
            }
        }
    }
}

#[test]
fn allocation_failure_restores_every_partition_cut() {
    for cut in [0, 2, 4, 6, 8, 10, 12] {
        let mut backend = CpuBackend::new();
        let mut state = segmented_state(&mut backend);
        let before = backend.memory_accounting();
        let revision = state.revision();
        backend.fail_allocations_after(0);
        let result = state.prepare_append_at(&mut backend, 2, cut, 3, 4);
        assert!(result.is_err());
        assert_eq!(state.position, 12);
        assert_eq!(state.revision(), revision);
        assert_eq!(state.segments.len(), 3);
        assert!(state
            .segments
            .iter()
            .all(|segment| segment.committed_tokens == 4));
        assert_gap_free_spans(&state);
        let after = backend.memory_accounting();
        assert_eq!(after.live_bytes, before.live_bytes);
        assert_eq!(after.live_allocations, before.live_allocations);
    }
}

#[test]
fn matching_pending_append_survives_transactional_staging() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let first = state
        .prepare_append(&mut backend, 1, 2, 4)
        .expect("first append stages");
    state.commit_append(first).expect("first append commits");
    let pending = state
        .prepare_append(&mut backend, 1, 1, 4)
        .expect("pending append stages");
    let restaged = state
        .prepare_append_at(&mut backend, 1, 2, 1, 4)
        .expect("matching pending append remains valid");
    assert_eq!(restaged, pending);
    state
        .commit_append(restaged)
        .expect("pending append commits");
    assert_eq!(state.position, 3);
}

#[test]
fn append_transaction_restores_segment_allocation_and_revisions() {
    let mut backend = CpuBackend::new();
    let mut state = segmented_state(&mut backend);
    assert_eq!(state.segments.len(), state.segments.capacity());
    let original_segments = state.segments.as_ptr();
    let metadata = state.container_bytes().unwrap();
    let revision = state.revision();
    state.graph_revision = Some(KvGraphRevision {
        layout: revision,
        generation: 7,
    });
    let graph_revision = state.graph_revision;
    let before = backend.memory_accounting();

    let (_, rollback) = state
        .prepare_append_transactional(&mut backend, 2, 1, 4)
        .unwrap();
    assert!(state.pending.is_some());
    assert!(backend.memory_accounting().live_bytes > before.live_bytes);
    state.restore_append_position(rollback);

    assert_eq!(state.segments.as_ptr(), original_segments);
    assert_eq!(state.container_bytes().unwrap(), metadata);
    assert_eq!(state.revision(), revision);
    assert_eq!(state.graph_revision, graph_revision);
    assert_eq!(state.position, 12);
    assert_eq!(state.pending, None);
    assert_eq!(backend.memory_accounting().live_bytes, before.live_bytes);
    assert_eq!(
        backend.memory_accounting().live_allocations,
        before.live_allocations
    );
    assert_gap_free_spans(&state);
}

#[test]
fn append_transaction_restores_replaced_pending_storage() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16).unwrap();
    let range = state.prepare_append(&mut backend, 1, 4, 4).unwrap();
    state.commit_append(range).unwrap();
    let pending = state.prepare_append(&mut backend, 1, 1, 1).unwrap();
    let storage = Rc::as_ptr(&state.segments[pending.segment_index].storage);
    let revision = state.revision();
    let metadata = state.container_bytes().unwrap();
    let before = backend.memory_accounting();

    let (_, rollback) = state
        .prepare_append_transactional(&mut backend, 1, 2, 2)
        .unwrap();
    assert_ne!(
        Rc::as_ptr(&state.segments[pending.segment_index].storage),
        storage
    );
    state.restore_append_position(rollback);

    assert_eq!(
        Rc::as_ptr(&state.segments[pending.segment_index].storage),
        storage
    );
    assert_eq!(state.pending, Some(pending));
    assert_eq!(state.revision(), revision);
    assert_eq!(state.container_bytes().unwrap(), metadata);
    assert_eq!(backend.memory_accounting().live_bytes, before.live_bytes);
    assert_eq!(
        backend.memory_accounting().live_allocations,
        before.live_allocations
    );
    backend.fail_allocations_after(0);
    let allocations = backend.memory_accounting().allocations;
    assert_eq!(
        state.prepare_append(&mut backend, 1, 1, 1).unwrap(),
        pending
    );
    assert_eq!(backend.memory_accounting().allocations, allocations);
}

#[test]
fn shape_growth_reuses_pending_capture_tail_without_allocation() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let committed = state
        .prepare_append(&mut backend, 1, 4, 4)
        .expect("committed prefix allocates");
    state
        .commit_append(committed)
        .expect("committed prefix commits");
    let pending = state
        .prepare_append(&mut backend, 1, 1, 4)
        .expect("capture tail stages");
    let before = backend.memory_accounting();
    let grown_shape = AttentionShape::new(4, 2, 32, 128).expect("grown shape is valid");
    backend.fail_allocations_after(0);
    state
        .prepare_shape_transition(&mut backend, 1, grown_shape, 4, Some((1, 4)))
        .expect("matching pending tail is reused");
    assert_eq!(state.pending, Some(pending));
    assert_eq!(state.shape, grown_shape);
    assert_eq!(backend.memory_accounting(), before);
    state
        .commit_append(pending)
        .expect("reused capture tail commits");
    assert_eq!(state.position, 5);
}

#[test]
fn failed_shape_growth_restores_pending_capture_tail() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let committed = state
        .prepare_append(&mut backend, 1, 4, 4)
        .expect("committed prefix allocates");
    state
        .commit_append(committed)
        .expect("committed prefix commits");
    let pending = state
        .prepare_append(&mut backend, 1, 1, 4)
        .expect("capture tail stages");
    let before = backend.memory_accounting();
    let revision = state.revision();
    let shape = state.shape;
    let grown_shape = AttentionShape::new(4, 2, 32, 128).expect("grown shape is valid");
    backend.fail_allocations_after(0);
    let error = state
        .prepare_shape_transition(&mut backend, 1, grown_shape, 4, Some((5, 8)))
        .expect_err("new tail allocation is denied");
    assert!(error.to_string().contains("allocate CPU buffer"));
    assert_eq!(state.pending, Some(pending));
    assert_eq!(state.shape, shape);
    assert_eq!(state.revision(), revision);
    assert_eq!(state.position, 4);
    assert_eq!(backend.memory_accounting(), before);
}

#[test]
fn pending_capture_range_retargets_for_a_wider_verifier_append() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let committed = state
        .prepare_append(&mut backend, 1, 4, 4)
        .expect("committed prefix allocates");
    state
        .commit_append(committed)
        .expect("committed prefix commits");
    let captured = state
        .prepare_append(&mut backend, 1, 1, 32)
        .expect("capture target stages");
    let revision = state.revision();

    let verifier = state
        .prepare_append(&mut backend, 1, 4, 4)
        .expect("verifier target retargets");

    assert_eq!(verifier.segment_index, captured.segment_index);
    assert_eq!(verifier.start, captured.start);
    assert_eq!(verifier.tokens.get(), 4);
    assert!(state.revision() > revision);
    state
        .commit_append(verifier)
        .expect("verifier target commits");
    assert_eq!(state.position, 8);
}

#[test]
fn mismatched_pending_append_restores_on_allocation_failure() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let first = state
        .prepare_append(&mut backend, 1, 4, 4)
        .expect("first append stages");
    state.commit_append(first).expect("first append commits");
    let pending = state
        .prepare_append(&mut backend, 1, 1, 4)
        .expect("pending append stages");
    let before = backend.memory_accounting();
    let revision = state.revision();
    backend.fail_allocations_after(0);
    let result = state.prepare_append_at(&mut backend, 1, 4, 2, 4);
    assert!(result.is_err());
    assert_eq!(state.pending, Some(pending));
    assert_eq!(state.position, 4);
    assert_eq!(state.revision(), revision);
    let after = backend.memory_accounting();
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.live_allocations, before.live_allocations);
}

#[test]
fn failed_wider_verifier_append_restores_the_captured_pending_range() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let committed = state
        .prepare_append(&mut backend, 1, 4, 4)
        .expect("committed prefix allocates");
    state
        .commit_append(committed)
        .expect("committed prefix commits");
    let captured = state
        .prepare_append(&mut backend, 1, 1, 1)
        .expect("capture target stages");
    let before = backend.memory_accounting();
    let revision = state.revision();
    backend.fail_allocations_after(0);

    let result = state.prepare_append(&mut backend, 1, 2, 2);

    assert!(result.is_err());
    assert_eq!(state.pending, Some(captured));
    assert_eq!(state.position, 4);
    assert_eq!(state.revision(), revision);
    assert_eq!(state.segments.len(), 2);
    let after = backend.memory_accounting();
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.live_allocations, before.live_allocations);
}

#[test]
fn snapshot_omits_empty_pending_tails_and_reports_captured_bytes() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let committed = state
        .prepare_append(&mut backend, 1, 2, 2)
        .expect("committed segment allocates");
    state
        .commit_append(committed)
        .expect("committed segment commits");
    state
        .prepare_append(&mut backend, 1, 1, 8)
        .expect("pending tail allocates");
    let snapshot = state.snapshot(&mut backend).expect("snapshot succeeds");

    assert_eq!(snapshot.segments.len(), 1);
    assert_eq!(snapshot.segments[0].committed_tokens, 2);
    let snapshot_bytes =
        KvState::<CpuBackend>::snapshot_bytes(&snapshot).expect("snapshot bytes are checked");
    assert!(snapshot_bytes < state.physical_bytes());
    let restored = KvState::restore(&mut backend, &snapshot).expect("restore succeeds");
    assert_eq!(restored.physical_bytes(), snapshot_bytes);
    assert_eq!(restored.pending, None);
}

#[test]
fn revision_overflow_restores_staged_and_truncated_layouts() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let range = state
        .prepare_append(&mut backend, 1, 4, 4)
        .expect("append stages");
    state.commit_append(range).expect("append commits");
    state.revision = u64::MAX;
    let result = state.prepare_append_at(&mut backend, 1, 2, 1, 4);
    assert!(result.is_err());
    assert_eq!(state.position, 4);
    assert_eq!(state.revision(), u64::MAX);
    assert_eq!(state.segments[0].committed_tokens, 4);
    assert!(state.truncate(4).is_err());
    assert_eq!(state.position, 4);
    assert_eq!(state.revision(), u64::MAX);
    assert_eq!(state.segments[0].committed_tokens, 4);
}

#[test]
fn revision_overflow_rejects_direct_append_before_allocation() {
    let mut backend = CpuBackend::new();
    let mut state = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    state.revision = u64::MAX;
    let before = backend.memory_accounting();
    let result = state.prepare_append(&mut backend, 1, 1, 4);
    assert!(result.is_err());
    assert!(state.segments.is_empty());
    assert_eq!(state.pending, None);
    assert_eq!(state.revision(), u64::MAX);
    let after = backend.memory_accounting();
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.live_allocations, before.live_allocations);
}

fn lent_one_row_append(
    backend: &mut CpuBackend,
    mut lender: KvState<CpuBackend>,
) -> KvState<CpuBackend> {
    let mut borrower = KvState::fork(backend, &lender).expect("fork succeeds");
    assert!(lender.lend_segments(&mut borrower).is_some());
    let end = borrower.position + 1;
    borrower
        .reserve_tail(backend, 1, end, 4)
        .expect("tail reserves");
    let range = borrower
        .prepare_append(backend, 1, 1, 4)
        .expect("tail appends");
    borrower.commit_append(range).expect("append commits");
    borrower
}

#[test]
fn lent_segments_keep_one_row_continuations_in_the_private_tail() {
    let mut backend = CpuBackend::new();
    let mut parent = KvState::new(&mut backend, 1, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    let range = parent
        .prepare_append(&mut backend, 1, 3, 4)
        .expect("append allocation succeeds");
    parent.commit_append(range).expect("append commits");
    let mut state = KvState::fork(&mut backend, &parent).expect("fork succeeds");
    for appended in 1..=60_usize {
        state = lent_one_row_append(&mut backend, state);
        assert_eq!(state.position, 3 + appended);
        assert_eq!(state.committed_spans().count(), 1 + appended.div_ceil(4));
        assert_gap_free_spans(&state);
    }
    assert_eq!(parent.position, 3);
    assert_eq!(parent.committed_spans().collect::<Vec<_>>(), [(0, 3, true)]);
}

#[test]
fn reclaimed_segments_hide_borrower_rows_and_keep_the_lender_layout() {
    let mut backend = CpuBackend::new();
    let mut lender = segmented_state(&mut backend);
    let expected: Vec<_> = lender.committed_spans().collect();
    let mut borrower = KvState::fork(&mut backend, &lender).expect("fork succeeds");
    let loan = lender
        .lend_segments(&mut borrower)
        .expect("an idle fork borrows");
    assert_eq!(lender.committed_spans().count(), 0);
    for _ in 0..6 {
        let range = borrower
            .prepare_append(&mut backend, 2, 1, 4)
            .expect("borrower appends");
        borrower.commit_append(range).expect("append commits");
    }
    lender.reclaim_segments(&mut borrower, loan);
    assert_eq!(lender.committed_spans().collect::<Vec<_>>(), expected);
    assert_eq!(lender.position, 12);
    assert_gap_free_spans(&lender);
}

#[test]
fn lending_rejects_a_borrower_at_another_position() {
    let mut backend = CpuBackend::new();
    let mut lender = segmented_state(&mut backend);
    let mut borrower = KvState::new(&mut backend, 2, test_shape(), KvCacheDtype::F16)
        .expect("state allocation succeeds");
    assert_eq!(lender.lend_segments(&mut borrower), None);
    assert_eq!(lender.committed_spans().count(), 3);
}
