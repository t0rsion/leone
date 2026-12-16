use super::*;
use crate::{CpuBackend, CpuBuffer, GatedDeltaShape, GatedDeltaStep, MemoryBudget};
use proptest::prelude::*;

fn count(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

fn shape() -> RecurrentShape {
    RecurrentShape::new(GatedDeltaShape::new(1, 2, 2, 3).unwrap(), 4).unwrap()
}

fn sequence(backend: &mut CpuBackend) -> RecurrentSequence<CpuBackend> {
    RecurrentSequence::new(backend, shape(), count(8), HostStaging::unlimited()).unwrap()
}

fn contents(
    backend: &mut CpuBackend,
    buffers: RecurrentRead<'_, CpuBuffer>,
) -> (BufferSnapshot, BufferSnapshot) {
    (
        backend.download_buffer(buffers.matrix).unwrap(),
        backend.download_buffer(buffers.history).unwrap(),
    )
}

fn fill(
    backend: &mut CpuBackend,
    buffers: RecurrentWrite<'_, CpuBuffer>,
    value: f32,
) -> Result<(), BackendError> {
    replace(
        backend,
        buffers.matrix,
        shape().delta().state_elements(),
        value,
    )?;
    replace(
        backend,
        buffers.history,
        shape().convolution().state_elements(),
        -value,
    )
}

fn replace(
    backend: &mut CpuBackend,
    buffer: &mut CpuBuffer,
    elements: usize,
    value: f32,
) -> Result<(), BackendError> {
    let bytes = (0..elements).flat_map(|_| value.to_le_bytes()).collect();
    let snapshot = BufferSnapshot::new(BufferLayout::f32(elements)?, bytes)?;
    *buffer = backend.restore_buffer_classified(&snapshot, MemoryClass::RecurrentState)?;
    Ok(())
}

fn append(round: &mut RecurrentRound<'_, CpuBackend>, backend: &mut CpuBackend, value: f32) {
    round
        .append(backend, |backend, buffers| fill(backend, buffers, value))
        .unwrap();
}

fn advance(sequence: &mut RecurrentSequence<CpuBackend>, backend: &mut CpuBackend, value: f32) {
    let mut round = sequence.begin_round(count(1)).unwrap();
    append(&mut round, backend, value);
    round.commit(1).unwrap();
}

#[test]
fn accepting_a_prefix_keeps_both_states_at_that_token() {
    let mut backend = CpuBackend::new();
    let mut sequence = sequence(&mut backend);
    let mut round = sequence.begin_round(count(3)).unwrap();
    append(&mut round, &mut backend, 1.0);
    let accepted = contents(&mut backend, round.buffers());
    append(&mut round, &mut backend, 2.0);
    append(&mut round, &mut backend, 3.0);
    round.commit(1).unwrap();
    drop(round);
    assert_eq!(sequence.position(), 1);
    assert_eq!(contents(&mut backend, sequence.buffers()), accepted);
    assert_eq!(
        backend
            .memory_accounting()
            .class(MemoryClass::RecurrentState)
            .live_bytes,
        shape().payload_bytes() as u64
    );
}

#[test]
fn dropping_a_round_rolls_back_every_candidate() {
    let mut backend = CpuBackend::new();
    let mut sequence = sequence(&mut backend);
    advance(&mut sequence, &mut backend, 1.0);
    let committed = contents(&mut backend, sequence.buffers());
    let mut round = sequence.begin_round(count(2)).unwrap();
    append(&mut round, &mut backend, 2.0);
    append(&mut round, &mut backend, 3.0);
    drop(round);
    assert_eq!(sequence.position(), 1);
    assert_eq!(contents(&mut backend, sequence.buffers()), committed);
}

#[test]
fn invalid_commit_and_closed_round_leave_state_unchanged() {
    let mut backend = CpuBackend::new();
    let mut sequence = sequence(&mut backend);
    let original = contents(&mut backend, sequence.buffers());
    let mut round = sequence.begin_round(count(2)).unwrap();
    append(&mut round, &mut backend, 1.0);
    let candidate = contents(&mut backend, round.buffers());
    assert!(matches!(
        round.commit(2),
        Err(RecurrentStateError::AcceptedPrefix { .. })
    ));
    assert_eq!(round.position(), 1);
    assert_eq!(contents(&mut backend, round.buffers()), candidate);
    round.rollback().unwrap();
    assert!(matches!(
        round.rollback(),
        Err(RecurrentStateError::ClosedRound)
    ));
    assert!(matches!(
        round.append(&mut backend, |_, _| Ok(())),
        Err(RecurrentStateError::ClosedRound)
    ));
    drop(round);
    assert_eq!(contents(&mut backend, sequence.buffers()), original);
}

#[test]
fn failed_update_preserves_the_previous_candidate() {
    let mut backend = CpuBackend::new();
    let mut sequence = sequence(&mut backend);
    let mut round = sequence.begin_round(count(2)).unwrap();
    append(&mut round, &mut backend, 1.0);
    let before = contents(&mut backend, round.buffers());
    let bytes = backend.memory_accounting().live_bytes;
    let result = round.append(&mut backend, |backend, buffers| {
        fill(backend, buffers, 9.0)?;
        Err::<(), _>(BackendError::operation(
            "test recurrent update",
            "injected failure",
        ))
    });
    assert!(result.is_err());
    assert_eq!(round.evaluated_tokens(), 1);
    assert_eq!(contents(&mut backend, round.buffers()), before);
    assert_eq!(backend.memory_accounting().live_bytes, bytes);
}

#[test]
fn fork_and_checkpoint_share_storage_until_a_write() {
    let mut backend = CpuBackend::new();
    let mut parent = sequence(&mut backend);
    advance(&mut parent, &mut backend, 1.0);
    let checkpoint = parent.checkpoint();
    let before = contents(&mut backend, parent.buffers());
    let bytes = backend.memory_accounting().live_bytes;
    let mut child = parent.fork().unwrap();
    assert_eq!(backend.memory_accounting().live_bytes, bytes);
    advance(&mut child, &mut backend, 2.0);
    assert_eq!(contents(&mut backend, parent.buffers()), before);
    assert_ne!(contents(&mut backend, child.buffers()), before);
    assert!(matches!(
        child.restore_checkpoint(&checkpoint),
        Err(RecurrentStateError::CheckpointOwner)
    ));
    advance(&mut parent, &mut backend, 3.0);
    parent.restore_checkpoint(&checkpoint).unwrap();
    assert_eq!(parent.position(), 1);
    assert_eq!(contents(&mut backend, parent.buffers()), before);
}

#[test]
fn checkpoints_reject_a_different_sequence() {
    let mut backend = CpuBackend::new();
    let first = sequence(&mut backend);
    let mut second = sequence(&mut backend);
    advance(&mut second, &mut backend, 2.0);
    let before = contents(&mut backend, second.buffers());
    assert!(matches!(
        second.restore_checkpoint(&first.checkpoint()),
        Err(RecurrentStateError::CheckpointOwner)
    ));
    assert_eq!(second.position(), 1);
    assert_eq!(contents(&mut backend, second.buffers()), before);
}

#[test]
fn snapshots_restore_both_buffers_and_release_host_accounting() {
    let mut backend = CpuBackend::new();
    let staging = HostStaging::new(MemoryBudget::limited(4096).unwrap());
    let mut sequence =
        RecurrentSequence::new(&mut backend, shape(), count(8), staging.clone()).unwrap();
    advance(&mut sequence, &mut backend, 2.0);
    let before = contents(&mut backend, sequence.buffers());
    let snapshot = sequence.snapshot(&mut backend).unwrap();
    assert_eq!(
        staging.snapshot().live_bytes,
        shape().payload_bytes() as u64
    );
    drop(sequence);
    assert_eq!(backend.memory_accounting().live_bytes, 0);
    let restored = RecurrentSequence::from_snapshot(
        &mut backend,
        &snapshot,
        shape(),
        count(8),
        staging.clone(),
    )
    .unwrap();
    assert_eq!(restored.position(), 1);
    assert_eq!(contents(&mut backend, restored.buffers()), before);
    drop(snapshot);
    assert_eq!(staging.snapshot().live_bytes, 0);
}

#[test]
fn snapshot_shape_mismatch_fails_before_allocation() {
    let mut backend = CpuBackend::new();
    let sequence = sequence(&mut backend);
    let snapshot = sequence.snapshot(&mut backend).unwrap();
    let other = RecurrentShape::new(shape().delta(), 2).unwrap();
    let before = backend.memory_accounting();
    let result = RecurrentSequence::from_snapshot(
        &mut backend,
        &snapshot,
        other,
        count(8),
        HostStaging::unlimited(),
    );
    assert!(matches!(result, Err(RecurrentStateError::SnapshotShape)));
    assert_eq!(backend.memory_accounting(), before);
}

#[test]
fn host_budget_rejects_snapshots_and_round_indices_without_side_effects() {
    let mut backend = CpuBackend::new();
    let staging = HostStaging::unlimited();
    let mut sequence =
        RecurrentSequence::new(&mut backend, shape(), count(8), staging.clone()).unwrap();
    let metadata = staging.snapshot().reserved_bytes;
    staging
        .set_budget(MemoryBudget::limited(metadata + 1).unwrap())
        .unwrap();
    let before = backend.memory_accounting();
    assert!(sequence.snapshot(&mut backend).is_err());
    assert!(sequence.begin_round(count(1)).is_err());
    assert_eq!(sequence.position(), 0);
    assert_eq!(backend.memory_accounting(), before);
    assert_eq!(staging.snapshot().live_bytes, 0);
    assert_eq!(staging.snapshot().reserved_bytes, metadata);
}

#[test]
fn snapshot_context_mismatch_fails_before_allocation() {
    let mut backend = CpuBackend::new();
    let mut sequence = sequence(&mut backend);
    advance(&mut sequence, &mut backend, 1.0);
    advance(&mut sequence, &mut backend, 2.0);
    let snapshot = sequence.snapshot(&mut backend).unwrap();
    let before = backend.memory_accounting();
    let result = RecurrentSequence::from_snapshot(
        &mut backend,
        &snapshot,
        shape(),
        count(1),
        HostStaging::unlimited(),
    );
    assert!(matches!(
        result,
        Err(RecurrentStateError::ContextCapacity { .. })
    ));
    assert_eq!(backend.memory_accounting(), before);
}

#[test]
fn allocation_rejection_releases_partial_candidate_buffers() {
    let mut backend = CpuBackend::new();
    let mut sequence = sequence(&mut backend);
    let original = contents(&mut backend, sequence.buffers());
    let owned = backend.memory_accounting().live_bytes;
    let matrix_bytes = (shape().delta().state_elements() * 4) as u64;
    backend
        .set_memory_budget(MemoryBudget::limited(owned + matrix_bytes).unwrap())
        .unwrap();
    let staging = sequence.staging.clone();
    let mut round = sequence.begin_round(count(1)).unwrap();
    let reserved = staging.snapshot().reserved_bytes;
    assert!(round.append(&mut backend, |_, _| Ok(())).is_err());
    assert_eq!(round.evaluated_tokens(), 0);
    assert_eq!(backend.memory_accounting().live_bytes, owned);
    assert_eq!(contents(&mut backend, round.buffers()), original);
    assert_eq!(staging.snapshot().reserved_bytes, reserved);
    drop(round);
    drop(sequence);
    assert_eq!(staging.snapshot().reserved_bytes, 0);
    assert_eq!(staging.snapshot().live_bytes, 0);
}

#[test]
fn sequence_ids_never_wrap_or_repeat() {
    let counter = AtomicU64::new(u64::MAX - 1);
    assert_eq!(
        next_sequence_id(&counter).unwrap(),
        SequenceId(u64::MAX - 1)
    );
    assert!(matches!(
        next_sequence_id(&counter),
        Err(RecurrentStateError::IdentifierExhausted)
    ));
    assert!(matches!(
        next_sequence_id(&counter),
        Err(RecurrentStateError::IdentifierExhausted)
    ));
    assert_eq!(counter.load(Ordering::Relaxed), u64::MAX);
}

#[test]
fn frame_metadata_reservation_follows_the_last_shared_owner() {
    let mut backend = CpuBackend::new();
    let staging = HostStaging::unlimited();
    let parent = RecurrentSequence::new(&mut backend, shape(), count(8), staging.clone()).unwrap();
    let frame_bytes = frame_metadata_bound::<CpuBackend>().unwrap();
    assert_eq!(staging.snapshot().reserved_bytes, frame_bytes);
    staging
        .set_budget(MemoryBudget::limited(frame_bytes).unwrap())
        .unwrap();
    let checkpoint = parent.checkpoint();
    let child = parent.fork().unwrap();
    assert_ne!(parent.owner, child.owner);
    assert_eq!(staging.snapshot().reserved_bytes, frame_bytes);
    drop(parent);
    drop(child);
    assert_eq!(staging.snapshot().reserved_bytes, frame_bytes);
    drop(checkpoint);
    assert_eq!(staging.snapshot().reserved_bytes, 0);
    assert_eq!(staging.snapshot().live_bytes, 0);
    assert_eq!(backend.memory_accounting().live_bytes, 0);
}

#[test]
fn initial_metadata_rejection_precedes_device_allocation() {
    let mut backend = CpuBackend::new();
    let staging = HostStaging::new(
        MemoryBudget::limited(frame_metadata_bound::<CpuBackend>().unwrap() - 1).unwrap(),
    );
    let before = backend.memory_accounting();
    assert!(RecurrentSequence::new(&mut backend, shape(), count(8), staging.clone()).is_err());
    assert_eq!(backend.memory_accounting(), before);
    assert_eq!(staging.snapshot().reserved_bytes, 0);
    assert_eq!(staging.snapshot().live_bytes, 0);
}

#[test]
fn candidate_metadata_rejection_precedes_payload_cloning() {
    let mut backend = CpuBackend::new();
    let staging = HostStaging::unlimited();
    let mut sequence =
        RecurrentSequence::new(&mut backend, shape(), count(8), staging.clone()).unwrap();
    let mut round = sequence.begin_round(count(1)).unwrap();
    let before = backend.memory_accounting();
    let host = staging.snapshot();
    let budget =
        host.live_bytes + host.reserved_bytes + frame_metadata_bound::<CpuBackend>().unwrap() - 1;
    staging
        .set_budget(MemoryBudget::limited(budget).unwrap())
        .unwrap();
    assert!(round.append(&mut backend, |_, _| Ok(())).is_err());
    assert_eq!(backend.memory_accounting(), before);
    assert_eq!(round.evaluated_tokens(), 0);
    assert_eq!(staging.snapshot().reserved_bytes, host.reserved_bytes);
}

#[test]
fn restored_metadata_rejection_precedes_device_upload() {
    let mut backend = CpuBackend::new();
    let source = sequence(&mut backend);
    let snapshot = source.snapshot(&mut backend).unwrap();
    let staging = HostStaging::new(
        MemoryBudget::limited(frame_metadata_bound::<CpuBackend>().unwrap() - 1).unwrap(),
    );
    let before = backend.memory_accounting();
    let result = RecurrentSequence::from_snapshot(
        &mut backend,
        &snapshot,
        shape(),
        count(8),
        staging.clone(),
    );
    assert!(result.is_err());
    assert_eq!(backend.memory_accounting(), before);
    assert_eq!(staging.snapshot().reserved_bytes, 0);
    assert_eq!(staging.snapshot().live_bytes, 0);
}

#[test]
fn failed_callback_releases_its_frame_metadata() {
    let mut backend = CpuBackend::new();
    let mut sequence = sequence(&mut backend);
    let staging = sequence.staging.clone();
    let mut round = sequence.begin_round(count(1)).unwrap();
    let before = staging.snapshot().reserved_bytes;
    let result = round.append(&mut backend, |_, _| {
        Err::<(), _>(BackendError::operation("test callback", "injected failure"))
    });
    assert!(result.is_err());
    assert_eq!(staging.snapshot().reserved_bytes, before);
    drop(round);
    drop(sequence);
    assert_eq!(staging.snapshot().reserved_bytes, 0);
    assert_eq!(staging.snapshot().live_bytes, 0);
}

#[test]
fn committing_a_prefix_releases_rejected_frame_reservations() {
    let mut backend = CpuBackend::new();
    let mut sequence = sequence(&mut backend);
    let staging = sequence.staging.clone();
    let frame_bytes = frame_metadata_bound::<CpuBackend>().unwrap();
    let checkpoint = sequence.checkpoint();
    let mut round = sequence.begin_round(count(3)).unwrap();
    for _ in 0..3 {
        round.append(&mut backend, |_, _| Ok(())).unwrap();
    }
    assert_eq!(staging.snapshot().reserved_bytes, 4 * frame_bytes);
    round.commit(1).unwrap();
    drop(round);
    assert_eq!(staging.snapshot().reserved_bytes, 2 * frame_bytes);
    drop(checkpoint);
    assert_eq!(staging.snapshot().reserved_bytes, frame_bytes);
    drop(sequence);
    assert_eq!(staging.snapshot().reserved_bytes, 0);
    assert_eq!(staging.snapshot().live_bytes, 0);
}

#[test]
fn frame_bound_covers_the_pinned_rc_layout_with_alignment() {
    #[repr(C, align(2))]
    struct PinnedRc<T> {
        strong: std::cell::Cell<usize>,
        weak: std::cell::Cell<usize>,
        value: T,
    }
    assert_eq!(
        frame_metadata_bound::<CpuBackend>().unwrap(),
        std::mem::size_of::<PinnedRc<RecurrentFrame<CpuBackend>>>() as u64
    );
}

#[test]
fn round_and_context_limits_never_truncate() {
    let mut backend = CpuBackend::new();
    let mut sequence = sequence(&mut backend);
    assert!(matches!(
        sequence.begin_round(count(9)),
        Err(RecurrentStateError::ContextCapacity { .. })
    ));
    let mut round = sequence.begin_round(count(1)).unwrap();
    append(&mut round, &mut backend, 1.0);
    assert!(matches!(
        round.append(&mut backend, |_, _| Ok(())),
        Err(RecurrentStateError::RoundCapacity { .. })
    ));
    assert_eq!(round.position(), 1);
}

#[test]
fn speculative_gated_delta_matches_the_committed_prefix() {
    let mut backend = CpuBackend::new();
    let mut speculative = sequence(&mut backend);
    let mut reference = sequence(&mut backend);
    let inputs = recurrent_inputs(&mut backend);
    let mut round = speculative.begin_round(count(3)).unwrap();
    for _ in 0..3 {
        evaluate(&mut round, &mut backend, &inputs);
    }
    round.commit(2).unwrap();
    drop(round);
    for _ in 0..2 {
        let mut round = reference.begin_round(count(1)).unwrap();
        evaluate(&mut round, &mut backend, &inputs);
        round.commit(1).unwrap();
    }
    assert_eq!(
        contents(&mut backend, speculative.buffers()),
        contents(&mut backend, reference.buffers())
    );
}

proptest! {
    #[test]
    fn every_committed_prefix_matches_a_scalar_position_log(values in prop::collection::vec(-100_i16..100, 1..8), draw in any::<usize>()) {
        let mut backend = CpuBackend::new();
        let mut sequence = sequence(&mut backend);
        let accepted = draw % (values.len() + 1);
        let mut round = sequence.begin_round(count(values.len())).unwrap();
        for value in &values {
            append(&mut round, &mut backend, f32::from(*value));
        }
        round.commit(accepted).unwrap();
        drop(round);
        let expected = accepted.checked_sub(1).map_or(0.0, |index| f32::from(values[index]));
        let mut matrix = vec![0.0; shape().delta().state_elements()];
        backend.read_f32(sequence.buffers().matrix, &mut matrix).unwrap();
        let mut history = vec![0.0; shape().convolution().state_elements()];
        backend.read_f32(sequence.buffers().history, &mut history).unwrap();
        prop_assert_eq!(matrix, vec![expected; shape().delta().state_elements()]);
        prop_assert_eq!(history, vec![-expected; shape().convolution().state_elements()]);
        prop_assert_eq!(sequence.position(), accepted);
    }
}

fn recurrent_inputs(backend: &mut CpuBackend) -> Vec<CpuBuffer> {
    let lengths = [2, 2, 6, 2, 2];
    lengths
        .into_iter()
        .enumerate()
        .map(|(index, length)| {
            let value = if index == 3 { -0.2_f32 } else { 0.5_f32 };
            let bytes: Vec<_> = (0..length).flat_map(|_| value.to_le_bytes()).collect();
            backend
                .upload(BufferLayout::f32(length).unwrap(), &bytes)
                .unwrap()
        })
        .collect()
}

fn evaluate(
    round: &mut RecurrentRound<'_, CpuBackend>,
    backend: &mut CpuBackend,
    inputs: &[CpuBuffer],
) {
    let mut output = backend.allocate(BufferLayout::f32(6).unwrap()).unwrap();
    round
        .append(backend, |backend, state| {
            let step = GatedDeltaStep {
                query: &inputs[0],
                key: &inputs[1],
                value: &inputs[2],
                log_decay: &inputs[3],
                beta: &inputs[4],
            };
            backend.recurrent_gated_delta(step, state.matrix, &mut output, shape().delta())
        })
        .unwrap();
}
