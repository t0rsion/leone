use super::*;
use crate::backend::{fallback, DecodeRow, DecodeRows, Rows, RowsMut};
use crate::model::hybrid_forward::tests::{fixture_model, with_fixture};
use crate::{CpuBackend, CpuBuffer, HostStaging, KvCacheDtype, KvReadView, Position};
use proptest::prelude::*;

pub(super) fn sequence(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
) -> HybridSequence<CpuBackend> {
    sequence_with_dtype(backend, weights, KvCacheDtype::F16)
}

fn sequence_with_dtype(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
    dtype: KvCacheDtype,
) -> HybridSequence<CpuBackend> {
    let (config, _) = weights.hybrid_layers().unwrap();
    HybridSequence::new(
        backend,
        config.slots(),
        config.attention_shape().unwrap(),
        config.attention_shape().unwrap().max_context(),
        config.recurrent_shape().unwrap(),
        dtype,
        HostStaging::unlimited(),
    )
    .unwrap()
}

fn workspace(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
    rows: usize,
) -> RowWorkspace<CpuBackend> {
    RowWorkspace::new(
        backend,
        weights,
        &HostStaging::unlimited(),
        NonZeroUsize::new(rows).unwrap(),
        LogitRows::All,
    )
    .unwrap()
}

fn bytes(backend: &mut CpuBackend, buffer: &CpuBuffer) -> Vec<u8> {
    backend.download_buffer(buffer).unwrap().bytes().to_vec()
}

fn device_position(backend: &mut CpuBackend, state: &HybridSequence<CpuBackend>) -> u32 {
    let mut position = [0_u32];
    backend
        .read_u32(&state.attention().device_position, &mut position)
        .unwrap();
    position[0]
}

fn assert_state_unchanged(
    backend: &mut CpuBackend,
    state: &HybridSequence<CpuBackend>,
    before: &[Vec<u8>],
    position: usize,
    expected_device_position: u32,
) {
    assert_eq!(state_bytes(backend, state), before);
    assert_eq!(state.position(), position);
    assert_eq!(device_position(backend, state), expected_device_position);
}

fn logits(backend: &mut CpuBackend, work: &RowWorkspace<CpuBackend>, rows: usize) -> Vec<u8> {
    bytes(backend, work.logits(rows).unwrap().buffer())[..rows * work.plan().vocabulary * 4]
        .to_vec()
}

pub(super) fn state_bytes(
    backend: &mut CpuBackend,
    state: &HybridSequence<CpuBackend>,
) -> Vec<Vec<u8>> {
    let mut result = vec![bytes(backend, state.slab().buffer())];
    for layer in 0..1 {
        let spans = state.attention().read_spans(layer).unwrap();
        for key in [true, false] {
            let mut data = Vec::new();
            for span in &spans {
                let buffer = if key { span.key() } else { span.value() };
                let width = state.attention().shape.head_dim();
                let element_bytes = state.attention().dtype.layout(1).unwrap().bytes();
                let source = bytes(backend, buffer);
                for head in 0..state.attention().shape.n_head_kv() {
                    let start = head * span.capacity_token_count() * width * element_bytes;
                    let end = start + span.token_count() * width * element_bytes;
                    data.extend_from_slice(&source[start..end]);
                }
            }
            result.push(data);
        }
    }
    result
}

pub(super) fn token_loop(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
    state: &mut HybridSequence<CpuBackend>,
    tokens: &[u32],
) -> Vec<u8> {
    let mut work = workspace(backend, weights, 1);
    let mut result = Vec::new();
    for &token in tokens {
        forward_rows(
            backend,
            weights,
            RowPlan::Decode {
                sequences: &mut [&mut *state],
            },
            &mut work,
            &[token],
        )
        .unwrap();
        result.extend(logits(backend, &work, 1));
    }
    result
}

#[test]
fn chunk_rows_match_token_loop_bitwise() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        for count in [1, 3, 8, 13] {
            let tokens: Vec<_> = (0..count).map(|r| (r % 9 + 1) as u32).collect();
            let mut alone = sequence(&mut backend, &weights);
            let expected = token_loop(&mut backend, &weights, &mut alone, &tokens);
            for mode in [LogitRows::All, LogitRows::Last] {
                let mut chunk = sequence(&mut backend, &weights);
                let mut work = RowWorkspace::new(
                    &mut backend,
                    &weights,
                    &HostStaging::unlimited(),
                    NonZeroUsize::new(count + 1).unwrap(),
                    mode,
                )
                .unwrap();
                forward_rows(
                    &mut backend,
                    &weights,
                    RowPlan::Chunk {
                        sequence: &mut chunk,
                    },
                    &mut work,
                    &tokens,
                )
                .unwrap();
                let expected = match mode {
                    LogitRows::All => &expected[..],
                    LogitRows::Last => &expected[expected.len() - work.plan().vocabulary * 4..],
                };
                let rows = if mode == LogitRows::All { count } else { 1 };
                assert_eq!(logits(&mut backend, &work, rows), expected);
                assert_eq!(
                    state_bytes(&mut backend, &chunk),
                    state_bytes(&mut backend, &alone)
                );
            }
        }
    });
}

#[test]
fn decode_batches_match_independent_forked_sequences_bitwise() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        for count in [2, 3, 5, 8] {
            check_batch(&mut backend, &weights, count);
        }
    });
}

fn check_batch(backend: &mut CpuBackend, weights: &ModelWeights<CpuBackend>, count: usize) {
    let mut parent = sequence(backend, weights);
    token_loop(backend, weights, &mut parent, &[1, 2]);
    let mut batch = Vec::new();
    let mut references = Vec::new();
    for row in 0..count {
        let mut branch = parent.fork(backend).unwrap();
        token_loop(backend, weights, &mut branch, &vec![3; row % 3]);
        references.push(branch.fork(backend).unwrap());
        batch.push(branch);
    }
    drop(parent);
    let mut work = workspace(backend, weights, count);
    for step in 0..3 {
        let tokens: Vec<_> = (0..count)
            .map(|row| ((row + step) % 9 + 1) as u32)
            .collect();
        let mut expected = Vec::new();
        for (reference, &token) in references.iter_mut().zip(&tokens) {
            expected.extend(token_loop(backend, weights, reference, &[token]));
        }
        let mut sequences: Vec<_> = batch.iter_mut().collect();
        forward_rows(
            backend,
            weights,
            RowPlan::Decode {
                sequences: &mut sequences,
            },
            &mut work,
            &tokens,
        )
        .unwrap();
        assert_eq!(logits(backend, &work, count), expected);
        for (branch, reference) in batch.iter().zip(&references) {
            assert_eq!(
                state_bytes(backend, branch),
                state_bytes(backend, reference)
            );
        }
    }
}

#[test]
fn accepted_prefixes_restore_and_replay_bitwise() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        for accepted in 0..=3 {
            let mut state = sequence(&mut backend, &weights);
            token_loop(&mut backend, &weights, &mut state, &[2]);
            let mut reference = state.fork(&mut backend).unwrap();
            let mut work = workspace(&mut backend, &weights, 3);
            let tokens = [3, 5, 7];
            verify_rows(
                &mut backend,
                &weights,
                &mut state,
                &mut work,
                &tokens,
                |_| accepted,
            )
            .unwrap();
            token_loop(&mut backend, &weights, &mut reference, &tokens[..accepted]);
            assert_eq!(state.position(), accepted + 1);
            assert_eq!(
                state_bytes(&mut backend, &state),
                state_bytes(&mut backend, &reference)
            );
            assert_eq!(
                token_loop(&mut backend, &weights, &mut state, &[9]),
                token_loop(&mut backend, &weights, &mut reference, &[9])
            );
        }
    });
}

proptest! {
    #[test]
    fn arbitrary_accepted_prefix_matches_scalar_history(
        values in prop::collection::vec(1_u8..12, 1..8),
        accepted in 0_usize..8,
    ) {
        with_fixture(|gguf| {
            let mut backend = CpuBackend::new();
            let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
            let tokens: Vec<u32> = values.into_iter().map(u32::from).collect();
            let accepted = accepted.min(tokens.len());
            let mut state = sequence(&mut backend, &weights);
            token_loop(&mut backend, &weights, &mut state, &[13]);
            let mut work = workspace(&mut backend, &weights, tokens.len());
            verify_rows(
                &mut backend,
                &weights,
                &mut state,
                &mut work,
                &tokens,
                |_| accepted,
            )
            .unwrap();

            let mut evaluated = sequence(&mut backend, &weights);
            token_loop(&mut backend, &weights, &mut evaluated, &[13]);
            let expected_logits = token_loop(&mut backend, &weights, &mut evaluated, &tokens);
            assert_eq!(logits(&mut backend, &work, tokens.len()), expected_logits);

            let mut accepted_state = sequence(&mut backend, &weights);
            token_loop(&mut backend, &weights, &mut accepted_state, &[13]);
            let expected_accepted =
                token_loop(&mut backend, &weights, &mut accepted_state, &tokens[..accepted]);
            if accepted != 0 {
                assert_eq!(
                    logits(&mut backend, &work, accepted),
                    expected_accepted
                );
            }
            assert_eq!(
                state_bytes(&mut backend, &state),
                state_bytes(&mut backend, &accepted_state)
            );
            assert_eq!(state.position(), accepted_state.position());
            assert_eq!(
                device_position(&mut backend, &state),
                device_position(&mut backend, &accepted_state)
            );
        });
    }
}

#[test]
fn invalid_capacity_and_partial_requests_never_truncate() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut state = sequence(&mut backend, &weights);
        token_loop(&mut backend, &weights, &mut state, &[7]);
        let mut work = workspace(&mut backend, &weights, 2);
        let state_before = state_bytes(&mut backend, &state);
        let state_position = state.position();
        let state_device_position = device_position(&mut backend, &state);
        assert!(matches!(
            forward_rows(
                &mut backend,
                &weights,
                RowPlan::Chunk {
                    sequence: &mut state
                },
                &mut work,
                &[1, 2, 3]
            ),
            Err(HybridStateError::Backend(BackendError::RowOutOfBounds {
                row: 2,
                rows: 2
            }))
        ));
        assert_state_unchanged(
            &mut backend,
            &state,
            &state_before,
            state_position,
            state_device_position,
        );

        let mut states: Vec<_> = (0..9).map(|_| sequence(&mut backend, &weights)).collect();
        for state in &mut states {
            token_loop(&mut backend, &weights, state, &[7]);
        }
        let states_before: Vec<_> = states
            .iter()
            .map(|state| state_bytes(&mut backend, state))
            .collect();
        let positions: Vec<_> = states.iter().map(|state| state.position()).collect();
        let device_positions: Vec<_> = states
            .iter()
            .map(|state| device_position(&mut backend, state))
            .collect();
        let mut decode_work = workspace(&mut backend, &weights, 9);
        let mut rows: Vec<_> = states.iter_mut().collect();
        assert!(matches!(
            forward_rows(
                &mut backend,
                &weights,
                RowPlan::Decode {
                    sequences: &mut rows
                },
                &mut decode_work,
                &[1; 9]
            ),
            Err(HybridStateError::Backend(BackendError::RowOutOfBounds {
                row: 8,
                rows: 8
            }))
        ));
        drop(rows);
        for (((state, before), position), device_position) in states
            .iter()
            .zip(states_before)
            .zip(positions)
            .zip(device_positions)
        {
            assert_state_unchanged(&mut backend, state, &before, position, device_position);
        }

        let context = weights
            .hybrid_layers()
            .unwrap()
            .0
            .attention_shape()
            .unwrap()
            .max_context();
        assert!(matches!(
            state.reserve_kv(&mut backend, context + 1),
            Err(HybridStateError::Backend(BackendError::PositionOutOfBounds {
                position,
                max_context
            })) if position == context && max_context == context
        ));
        assert_state_unchanged(
            &mut backend,
            &state,
            &state_before,
            state_position,
            state_device_position,
        );

        let mut accepted_state = sequence(&mut backend, &weights);
        token_loop(&mut backend, &weights, &mut accepted_state, &[7]);
        let accepted_before = state_bytes(&mut backend, &accepted_state);
        let accepted_position = accepted_state.position();
        let accepted_device_position = device_position(&mut backend, &accepted_state);
        let mut accepted_work = workspace(&mut backend, &weights, 2);
        assert!(matches!(
            verify_rows(
                &mut backend,
                &weights,
                &mut accepted_state,
                &mut accepted_work,
                &[1, 2],
                |_| 3,
            ),
            Err(HybridStateError::AcceptedPrefix {
                accepted: 3,
                evaluated: 2
            })
        ));
        assert_state_unchanged(
            &mut backend,
            &accepted_state,
            &accepted_before,
            accepted_position,
            accepted_device_position,
        );
        accepted_state.poison();
        let poisoned_before = state_bytes(&mut backend, &accepted_state);
        let poisoned_position = accepted_state.position();
        let poisoned_device_position = device_position(&mut backend, &accepted_state);
        assert!(matches!(
            forward_rows(
                &mut backend,
                &weights,
                RowPlan::Decode {
                    sequences: &mut [&mut accepted_state]
                },
                &mut accepted_work,
                &[1]
            ),
            Err(HybridStateError::Poisoned)
        ));
        assert_state_unchanged(
            &mut backend,
            &accepted_state,
            &poisoned_before,
            poisoned_position,
            poisoned_device_position,
        );
        assert!(matches!(
            accepted_state.reserve_kv(&mut backend, 1),
            Err(HybridStateError::Poisoned)
        ));
        assert_state_unchanged(
            &mut backend,
            &accepted_state,
            &poisoned_before,
            poisoned_position,
            poisoned_device_position,
        );
    });
}

#[test]
fn mixed_kv_dtype_decode_rows_reject_before_state_change() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut f16 = sequence_with_dtype(&mut backend, &weights, KvCacheDtype::F16);
        let mut f32 = sequence_with_dtype(&mut backend, &weights, KvCacheDtype::F32);
        let f16_before = state_bytes(&mut backend, &f16);
        let f32_before = state_bytes(&mut backend, &f32);
        let mut work = workspace(&mut backend, &weights, 2);
        let mut rows = vec![&mut f16, &mut f32];
        assert!(matches!(
            forward_rows(
                &mut backend,
                &weights,
                RowPlan::Decode {
                    sequences: &mut rows
                },
                &mut work,
                &[1, 2]
            ),
            Err(HybridStateError::StateLayout)
        ));
        drop(rows);
        assert_eq!(state_bytes(&mut backend, &f16), f16_before);
        assert_eq!(state_bytes(&mut backend, &f32), f32_before);
    });
}

#[test]
fn failed_batch_poisons_all_participants_and_restore_recovers_bits() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let mut weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut parent = sequence(&mut backend, &weights);
        token_loop(&mut backend, &weights, &mut parent, &[1, 2]);
        let mut first = parent.fork(&mut backend).unwrap();
        let mut second = parent.fork(&mut backend).unwrap();
        let checkpoint = first.checkpoint(&mut backend).unwrap();
        let mut work = workspace(&mut backend, &weights, 2);
        let saved = corrupt_later_recurrent_gate(&mut backend, &mut weights);
        assert!(forward_rows(
            &mut backend,
            &weights,
            RowPlan::Decode {
                sequences: &mut [&mut first, &mut second]
            },
            &mut work,
            &[3, 4]
        )
        .is_err());
        for state in [&mut first, &mut second] {
            assert_poisoned(&mut backend, &weights, state, &mut work);
        }
        assert!(parent.checkpoint(&mut backend).is_ok());
        restore_later_recurrent_gate(&mut backend, &mut weights, &saved);
        first.restore(&mut backend, &checkpoint).unwrap();
        assert_eq!(
            token_loop(&mut backend, &weights, &mut first, &[3, 5]),
            token_loop(&mut backend, &weights, &mut parent, &[3, 5])
        );
        assert_eq!(
            state_bytes(&mut backend, &first),
            state_bytes(&mut backend, &parent)
        );
    });
}

fn corrupt_later_recurrent_gate(
    backend: &mut CpuBackend,
    weights: &mut ModelWeights<CpuBackend>,
) -> crate::BufferSnapshot {
    let crate::model::LayerSet::Hybrid { layers, .. } = &mut weights.layers else {
        panic!("hybrid fixture")
    };
    let crate::model::hybrid::HybridMixer::Recurrent { dt_bias, .. } = &mut layers.values[1].mixer
    else {
        panic!("recurrent fixture layer")
    };
    let saved = backend.download_buffer(dt_bias).unwrap();
    let values = vec![f32::NAN; saved.layout().elements()];
    *dt_bias = backend
        .upload(
            saved.layout(),
            &values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    saved
}

fn restore_later_recurrent_gate(
    backend: &mut CpuBackend,
    weights: &mut ModelWeights<CpuBackend>,
    saved: &crate::BufferSnapshot,
) {
    let crate::model::LayerSet::Hybrid { layers, .. } = &mut weights.layers else {
        panic!("hybrid fixture")
    };
    let crate::model::hybrid::HybridMixer::Recurrent { dt_bias, .. } = &mut layers.values[1].mixer
    else {
        panic!("recurrent fixture layer")
    };
    *dt_bias = backend
        .restore_buffer_classified(saved, MemoryClass::ModelWeight)
        .unwrap();
}

fn assert_poisoned(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
    state: &mut HybridSequence<CpuBackend>,
    work: &mut RowWorkspace<CpuBackend>,
) {
    assert!(matches!(
        forward_rows(
            backend,
            weights,
            RowPlan::Decode {
                sequences: &mut [&mut *state]
            },
            work,
            &[1]
        ),
        Err(HybridStateError::Poisoned)
    ));
    assert!(matches!(
        state.fork(backend),
        Err(HybridStateError::Poisoned)
    ));
    assert!(matches!(
        state.checkpoint(backend),
        Err(HybridStateError::Poisoned)
    ));
    assert!(matches!(
        state.snapshot(backend),
        Err(HybridStateError::Poisoned)
    ));
}

#[test]
fn validation_errors_leave_sequences_healthy_and_unchanged() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut state = sequence(&mut backend, &weights);
        let mut work = workspace(&mut backend, &weights, 2);
        let before = state_bytes(&mut backend, &state);
        assert!(forward_rows(
            &mut backend,
            &weights,
            RowPlan::Decode {
                sequences: &mut [&mut state]
            },
            &mut work,
            &[1, 2]
        )
        .is_err());
        for tokens in [&[][..], &[1, 2, 3][..], &[u32::MAX][..]] {
            assert!(forward_rows(
                &mut backend,
                &weights,
                RowPlan::Chunk {
                    sequence: &mut state
                },
                &mut work,
                tokens
            )
            .is_err());
            state.require_healthy().unwrap();
            assert_eq!(state_bytes(&mut backend, &state), before);
        }
        assert!(matches!(
            verify_rows(
                &mut backend,
                &weights,
                &mut state,
                &mut work,
                &[1, 2],
                |_| 3
            ),
            Err(HybridStateError::AcceptedPrefix { .. })
        ));
        assert_eq!(state_bytes(&mut backend, &state), before);
        assert_eq!(state.position(), 0);
    });
}

#[test]
fn nested_fork_cancel_and_checkpoint_isolate_all_rows() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut parent = sequence(&mut backend, &weights);
        token_loop(&mut backend, &weights, &mut parent, &[1, 2]);
        let mut child = parent.fork(&mut backend).unwrap();
        token_loop(&mut backend, &weights, &mut child, &[3]);
        let mut nested = child.fork(&mut backend).unwrap();
        let checkpoint = nested.checkpoint(&mut backend).unwrap();
        let mut reference = sequence(&mut backend, &weights);
        token_loop(&mut backend, &weights, &mut reference, &[1, 2, 3]);
        drop(parent);
        let mut work = workspace(&mut backend, &weights, 2);
        forward_rows(
            &mut backend,
            &weights,
            RowPlan::Decode {
                sequences: &mut [&mut child, &mut nested],
            },
            &mut work,
            &[4, 5],
        )
        .unwrap();
        drop(child);
        nested.restore(&mut backend, &checkpoint).unwrap();
        assert_eq!(
            token_loop(&mut backend, &weights, &mut nested, &[6, 7]),
            token_loop(&mut backend, &weights, &mut reference, &[6, 7])
        );
        assert_eq!(
            state_bytes(&mut backend, &nested),
            state_bytes(&mut backend, &reference)
        );
    });
}

#[test]
fn completion_failure_preserves_fork_and_snapshot_boundaries() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut parent = sequence(&mut backend, &weights);
        token_loop(&mut backend, &weights, &mut parent, &[2]);
        let mut child = parent.fork(&mut backend).unwrap();
        let checkpoint = child.checkpoint(&mut backend).unwrap();
        let before = state_bytes(&mut backend, &parent);
        let mut work = workspace(&mut backend, &weights, 2);
        backend.completion_probe = Some(crate::cpu::CompletionProbe {
            calls: 0,
            fail: true,
        });
        assert!(verify_rows(
            &mut backend,
            &weights,
            &mut child,
            &mut work,
            &[3, 5],
            |_| 1
        )
        .is_err());
        backend.completion_probe = None;
        assert_eq!(state_bytes(&mut backend, &parent), before);
        assert_poisoned(&mut backend, &weights, &mut child, &mut work);
        child.restore(&mut backend, &checkpoint).unwrap();
        verify_rows(
            &mut backend,
            &weights,
            &mut child,
            &mut work,
            &[3, 5],
            |_| 1,
        )
        .unwrap();
        let snapshot = child.snapshot(&mut backend).unwrap();
        let (config, _) = weights.hybrid_layers().unwrap();
        let restored = HybridSequence::from_snapshot(
            &mut backend,
            &snapshot,
            config.slots(),
            config.attention_shape().unwrap(),
            config.attention_shape().unwrap().max_context(),
            config.recurrent_shape().unwrap(),
            KvCacheDtype::F16,
            HostStaging::unlimited(),
        )
        .unwrap();
        assert_eq!(
            state_bytes(&mut backend, &restored),
            state_bytes(&mut backend, &child)
        );
    });
}

#[test]
fn every_checkpoint_allocation_failure_releases_private_state() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut state = sequence(&mut backend, &weights);
        token_loop(&mut backend, &weights, &mut state, &[2]);
        let before = state_bytes(&mut backend, &state);
        let mut work = workspace(&mut backend, &weights, 2);
        let slab_bytes = state.slab().layout().buffer_layout().unwrap().bytes() as u64;
        for allowance in [slab_bytes - 1, slab_bytes + 3] {
            let live = backend.memory_accounting().live_bytes;
            backend
                .set_memory_budget(crate::MemoryBudget::limited(live + allowance).unwrap())
                .unwrap();
            assert!(verify_rows(
                &mut backend,
                &weights,
                &mut state,
                &mut work,
                &[3, 5],
                |_| 1
            )
            .is_err());
            backend
                .set_memory_budget(crate::MemoryBudget::Unlimited)
                .unwrap();
            state.require_healthy().unwrap();
            assert_eq!(backend.memory_accounting().live_bytes, live);
            assert_eq!(state_bytes(&mut backend, &state), before);
        }
    });
}

#[test]
fn verification_checkpoint_budget_rejects_before_execution() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut state = sequence(&mut backend, &weights);
        let mut work = workspace(&mut backend, &weights, 3);
        let before = state_bytes(&mut backend, &state);
        let live = backend.memory_accounting().live_bytes;
        backend
            .set_memory_budget(crate::MemoryBudget::limited(live).unwrap())
            .unwrap();
        assert!(verify_rows(
            &mut backend,
            &weights,
            &mut state,
            &mut work,
            &[3, 5, 7],
            |_| 1
        )
        .is_err());
        assert_eq!(backend.memory_accounting().live_bytes, live);
        state.require_healthy().unwrap();
        assert_eq!(state_bytes(&mut backend, &state), before);
        backend
            .set_memory_budget(crate::MemoryBudget::Unlimited)
            .unwrap();
        let host = state.staging().snapshot();
        state
            .staging()
            .set_budget(
                crate::MemoryBudget::limited(host.live_bytes + host.reserved_bytes).unwrap(),
            )
            .unwrap();
        assert!(verify_rows(
            &mut backend,
            &weights,
            &mut state,
            &mut work,
            &[3, 5, 7],
            |_| panic!("host admission failed before execution")
        )
        .is_err());
        state.require_healthy().unwrap();
        assert_eq!(backend.memory_accounting().live_bytes, live);
        assert_eq!(
            state.staging().snapshot().reserved_bytes,
            host.reserved_bytes
        );
        assert_eq!(state_bytes(&mut backend, &state), before);
    });
}

#[test]
fn injected_projection_failure_after_state_write_poisons_verification() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut state = sequence(&mut backend, &weights);
        let mut work = workspace(&mut backend, &weights, 2);
        backend.verification_probe = Some(crate::cpu::VerificationProbe {
            fail_ffn: true,
            ..Default::default()
        });
        assert!(verify_rows(
            &mut backend,
            &weights,
            &mut state,
            &mut work,
            &[3, 5],
            |_| panic!("failed rows cannot be accepted")
        )
        .is_err());
        assert_poisoned(&mut backend, &weights, &mut state, &mut work);
    });
}

#[test]
fn workspace_admission_matches_planned_activation_bytes() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        for rows in [1, 3, 8, 13] {
            let before = backend.memory_accounting().live_bytes;
            let work = workspace(&mut backend, &weights, rows);
            assert_eq!(
                backend.memory_accounting().live_bytes - before,
                work.device_bytes().unwrap()
            );
        }
    });
}

struct FailingCapture {
    invalid: CpuBuffer,
}
impl HybridFeatureCapture<CpuBackend> for FailingCapture {
    fn selected_layers(&self) -> &[usize] {
        &[3]
    }
    fn capture(
        &mut self,
        backend: &mut CpuBackend,
        _: usize,
        hidden: &CpuBuffer,
    ) -> Result<(), BackendError> {
        backend.write_f32_row(hidden, &mut self.invalid, 0, 1)
    }
}

#[test]
fn malformed_write_after_kv_append_discards_pending_and_poisons() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut state = sequence(&mut backend, &weights);
        token_loop(&mut backend, &weights, &mut state, &[2]);
        let checkpoint = state.checkpoint(&mut backend).unwrap();
        let before = state_bytes(&mut backend, &state);
        let mut work = workspace(&mut backend, &weights, 2);
        let mut capture = FailingCapture {
            invalid: backend.allocate(BufferLayout::f32(1).unwrap()).unwrap(),
        };
        assert!(forward_rows_capture(
            &mut backend,
            &weights,
            RowPlan::Chunk {
                sequence: &mut state
            },
            &mut work,
            &[3, 5],
            Some(&mut capture)
        )
        .is_err());
        assert_eq!(state.position(), 1);
        assert!(state.attention().pending_range().is_none());
        assert_poisoned(&mut backend, &weights, &mut state, &mut work);
        state.restore(&mut backend, &checkpoint).unwrap();
        assert_eq!(state_bytes(&mut backend, &state), before);
    });
}

#[test]
fn incompatible_layout_and_context_overflow_fail_before_writes() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let (config, _) = weights.hybrid_layers().unwrap();
        let attention = config.attention_shape().unwrap();
        let changed = crate::AttentionShape::new(
            attention.n_head(),
            attention.n_head_kv(),
            attention.head_dim(),
            attention.max_context() + 1,
        )
        .unwrap();
        let mut state = HybridSequence::new(
            &mut backend,
            config.slots(),
            changed,
            changed.max_context(),
            config.recurrent_shape().unwrap(),
            KvCacheDtype::F16,
            HostStaging::unlimited(),
        )
        .unwrap();
        let mut work = workspace(&mut backend, &weights, 2);
        assert!(matches!(
            forward_rows(
                &mut backend,
                &weights,
                RowPlan::Chunk {
                    sequence: &mut state
                },
                &mut work,
                &[1]
            ),
            Err(HybridStateError::StateLayout)
        ));
        state.require_healthy().unwrap();
        let mut full = sequence(&mut backend, &weights);
        let range = full
            .prepare_append(&mut backend, attention.max_context())
            .unwrap();
        full.commit_append(&mut backend, range).unwrap();
        assert!(matches!(
            forward_rows(
                &mut backend,
                &weights,
                RowPlan::Chunk {
                    sequence: &mut full
                },
                &mut work,
                &[1]
            ),
            Err(HybridStateError::Backend(
                BackendError::PositionOutOfBounds { .. }
            ))
        ));
        full.require_healthy().unwrap();
        assert_eq!(full.position(), attention.max_context());
    });
}

#[test]
fn rows_preserve_frozen_scalar_logits_slab_and_kv_bits() {
    use sha2::{Digest, Sha256};
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut state = sequence(&mut backend, &weights);
        let tokens: Vec<_> = (0..13).map(|r| (r % 9 + 1) as u32).collect();
        let mut digest = Sha256::new();
        digest.update(token_loop(&mut backend, &weights, &mut state, &tokens));
        for bytes in state_bytes(&mut backend, &state) {
            digest.update(bytes);
        }
        // Scalar decode fixes the logits, matrices, windows, and committed F16 KV bits.
        assert_eq!(
            format!("{:x}", digest.finalize()),
            "fe0d23533d9694aefb0d0c34f92c3c09c7e9588fcef2d1e1eb1ad9b0d22c27eb"
        );
    });
}

#[test]
fn prefill_rows_match_decode_with_short_chunks_and_shrinking_capacity() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        for capacity in [1, 3, 8, 13] {
            check_prefill_chunks(&mut backend, &weights, capacity);
        }
    });
}

fn check_prefill_chunks(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
    capacity: usize,
) {
    let mut state = sequence(backend, weights);
    let mut reference = sequence(backend, weights);
    let context_tokens = capacity + capacity.div_ceil(2) + 1;
    let mut work = RowWorkspace::new_prefill(
        backend,
        weights,
        &HostStaging::unlimited(),
        NonZeroUsize::new(capacity).unwrap(),
        context_tokens,
    )
    .unwrap();
    assert_eq!(work.capacity().get(), capacity);
    assert!(work.prefill_workspace().is_some());
    let counts = [capacity, capacity.div_ceil(2), 1];
    for count in counts {
        work.set_prefill_chunk_rows(NonZeroUsize::new(count).unwrap())
            .unwrap();
        let tokens: Vec<_> = (0..count).map(|r| (r % 9 + 1) as u32).collect();
        let expected = token_loop(backend, weights, &mut reference, &tokens);
        let poisoned_tail =
            vec![f32::NAN; capacity * work.shape.attention.query_elements().unwrap()];
        work.a.attended = backend
            .upload(
                BufferLayout::f32(poisoned_tail.len()).unwrap(),
                &poisoned_tail
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let before = backend.memory_accounting();
        forward_rows(
            backend,
            weights,
            RowPlan::Prefill {
                sequence: &mut state,
            },
            &mut work,
            &tokens,
        )
        .unwrap();
        let after = backend.memory_accounting();
        assert_eq!(
            after.class(MemoryClass::Activation).allocations,
            before.class(MemoryClass::Activation).allocations
        );
        assert_eq!(
            after.class(MemoryClass::PrefillScratch).allocations,
            before.class(MemoryClass::PrefillScratch).allocations
        );
        let expected = &expected[expected.len() - work.plan().vocabulary * 4..];
        assert_eq!(logits(backend, &work, 1), expected);
        let attended = bytes(backend, &work.a.attended);
        let active_bytes = count * work.shape.attention.query_elements().unwrap() * 4;
        assert!(attended[active_bytes..].iter().all(|&byte| byte == 0));
        assert_eq!(
            state_bytes(backend, &state),
            state_bytes(backend, &reference)
        );
    }
    let expected = token_loop(backend, weights, &mut reference, &[7]);
    forward_rows(
        backend,
        weights,
        RowPlan::Decode {
            sequences: &mut [&mut state],
        },
        &mut work,
        &[7],
    )
    .unwrap();
    assert_eq!(logits(backend, &work, 1), expected);
    assert_eq!(
        state_bytes(backend, &state),
        state_bytes(backend, &reference)
    );
}

#[test]
fn prefill_gemm_capacity_preserves_tail_and_matches_decode_bits() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let (_, layers) = weights.hybrid_layers().unwrap();
        let weight = &layers[0].ffn_gate;
        let input = backend
            .upload(
                BufferLayout::f32(3 * weight.shape.columns()).unwrap(),
                &vec![0.25f32; 3 * weight.shape.columns()]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let sentinel = vec![17.0f32; 3 * weight.shape.rows()];
        let mut output = backend
            .upload(
                BufferLayout::f32(sentinel.len()).unwrap(),
                &sentinel
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        backend
            .prefill_gemm(&weight.buffer, &input, &mut output, weight.shape, 2)
            .unwrap();
        let exact_input = backend
            .upload(
                BufferLayout::f32(2 * weight.shape.columns()).unwrap(),
                &vec![0.25f32; 2 * weight.shape.columns()]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut expected = backend
            .allocate(BufferLayout::f32(2 * weight.shape.rows()).unwrap())
            .unwrap();
        backend
            .gemm_rows(&weight.buffer, &exact_input, &mut expected, weight.shape, 2)
            .unwrap();
        let actual = bytes(&mut backend, &output);
        assert_eq!(
            &actual[..8 * weight.shape.rows()],
            bytes(&mut backend, &expected)
        );
        assert_eq!(
            &actual[8 * weight.shape.rows()..],
            &sentinel[..weight.shape.rows()]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert!(backend
            .prefill_gemm(&weight.buffer, &exact_input, &mut output, weight.shape, 3)
            .is_err());
        assert!(backend
            .prefill_gemm(&weight.buffer, &input, &mut expected, weight.shape, 3)
            .is_err());
    });
}

#[test]
fn five_forked_decode_rows_share_parent_prefix_and_match_isolated_bits() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut parent = sequence(&mut backend, &weights);
        token_loop(&mut backend, &weights, &mut parent, &[1, 2, 3, 4]);
        let prefix = parent.position();
        let mut children = fork_children(&mut backend, &parent, 5);
        let mut isolated = fork_children(&mut backend, &parent, 5);
        let vocab = weights.token_embedding.shape.rows();
        for step in 0..3 {
            let tokens: Vec<u32> = (0..5).map(|row| (row + step + 1) as u32).collect();
            let expected = decode_isolated(&mut backend, &weights, &mut isolated, &tokens);
            let (actual, shared) = decode_batch(&mut backend, &weights, &mut children, &tokens);
            assert_eq!(shared, prefix);
            assert_eq!(last_decode_shared_tokens(), prefix);
            assert_eq!(actual, expected);
            assert_eq!(
                row_digests(&actual, 5, vocab),
                row_digests(&expected, 5, vocab)
            );
            assert_eq!(
                greedy_tokens(&actual, 5, vocab),
                greedy_tokens(&expected, 5, vocab)
            );
        }
    });
}

#[test]
fn batched_shared_tokens_shrink_when_a_child_replaces_a_leading_span() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let (parent, _share, first_end, prefix) = two_segment_parent(&mut backend, &weights, 4, 3);
        let mut children = fork_children(&mut backend, &parent, 5);
        let (_, shared) = decode_batch(&mut backend, &weights, &mut children, &[1; 5]);
        assert_eq!(shared, prefix);
        children[0].kv_mut().truncate(first_end).unwrap();
        let (_, shared) = decode_batch(&mut backend, &weights, &mut children, &[2; 5]);
        assert_eq!(shared, first_end);
        children[0].kv_mut().truncate(0).unwrap();
        let (_, shared) = decode_batch(&mut backend, &weights, &mut children, &[3; 5]);
        assert_eq!(shared, 0);
    });
}

#[test]
fn batched_shared_prefix_matches_unshared_cpu_and_fallback_bits() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut parent = sequence(&mut backend, &weights);
        token_loop(&mut backend, &weights, &mut parent, &[1, 2, 3, 4]);
        let mut claimed = fork_children(&mut backend, &parent, 5);
        let mut unshared = fork_children(&mut backend, &parent, 5);
        let tokens = [5_u32, 6, 7, 8, 9];
        let (claimed_logits, shared) = decode_batch(&mut backend, &weights, &mut claimed, &tokens);
        assert_eq!(shared, parent.position());
        let _force = ForcedSharedTokens::new(0);
        let (zero_logits, forced) = decode_batch(&mut backend, &weights, &mut unshared, &tokens);
        assert_eq!(forced, 0);
        assert_eq!(claimed_logits, zero_logits);
        assert_shared_attention_bits(&mut backend, &claimed, shared);
    });
}

#[test]
fn chunk_and_single_decode_rows_claim_no_shared_prefix() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut state = sequence(&mut backend, &weights);
        let mut work = workspace(&mut backend, &weights, 4);
        forward_rows(
            &mut backend,
            &weights,
            RowPlan::Chunk {
                sequence: &mut state,
            },
            &mut work,
            &[1, 2, 3],
        )
        .unwrap();
        assert_eq!(last_decode_shared_tokens(), 0);
        assert_eq!(work.shared_tokens(), 0);
        forward_rows(
            &mut backend,
            &weights,
            RowPlan::Decode {
                sequences: &mut [&mut state],
            },
            &mut work,
            &[4],
        )
        .unwrap();
        assert_eq!(last_decode_shared_tokens(), 0);
        assert_eq!(work.shared_tokens(), 0);
    });
}

fn fork_children(
    backend: &mut CpuBackend,
    parent: &HybridSequence<CpuBackend>,
    count: usize,
) -> Vec<HybridSequence<CpuBackend>> {
    (0..count).map(|_| parent.fork(backend).unwrap()).collect()
}

fn two_segment_parent(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
    first: usize,
    second: usize,
) -> (
    HybridSequence<CpuBackend>,
    HybridSequence<CpuBackend>,
    usize,
    usize,
) {
    let mut parent = sequence(backend, weights);
    token_loop(backend, weights, &mut parent, &vec![1; first]);
    let first_end = parent.position();
    let share = parent.fork(backend).unwrap();
    token_loop(backend, weights, &mut parent, &vec![2; second]);
    let prefix = parent.position();
    (parent, share, first_end, prefix)
}

fn decode_batch(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
    sequences: &mut [HybridSequence<CpuBackend>],
    tokens: &[u32],
) -> (Vec<u8>, usize) {
    let count = sequences.len();
    let mut work = workspace(backend, weights, count);
    {
        let mut rows: Vec<_> = sequences.iter_mut().collect();
        forward_rows(
            backend,
            weights,
            RowPlan::Decode {
                sequences: &mut rows,
            },
            &mut work,
            tokens,
        )
        .unwrap();
    }
    (logits(backend, &work, count), work.shared_tokens())
}

fn decode_isolated(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
    sequences: &mut [HybridSequence<CpuBackend>],
    tokens: &[u32],
) -> Vec<u8> {
    let mut expected = Vec::new();
    for (sequence, &token) in sequences.iter_mut().zip(tokens) {
        expected.extend(token_loop(backend, weights, sequence, &[token]));
    }
    expected
}

fn logit_values(logits: &[u8], rows: usize, vocab: usize) -> Vec<Vec<f32>> {
    (0..rows)
        .map(|row| {
            logits[row * vocab * 4..(row + 1) * vocab * 4]
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect()
        })
        .collect()
}

fn row_digests(logits: &[u8], rows: usize, vocab: usize) -> Vec<[u8; 32]> {
    logit_values(logits, rows, vocab)
        .iter()
        .map(|row| fallback::logit_digest(row))
        .collect()
}

fn greedy_tokens(logits: &[u8], rows: usize, vocab: usize) -> Vec<u32> {
    logit_values(logits, rows, vocab)
        .iter()
        .map(|row| greedy_token(row))
        .collect()
}

fn greedy_token(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index as u32)
        .unwrap()
}

fn assert_shared_attention_bits(
    backend: &mut CpuBackend,
    sequences: &[HybridSequence<CpuBackend>],
    shared: usize,
) {
    let refs: Vec<_> = sequences.iter().collect();
    let span_rows: Vec<_> = refs
        .iter()
        .map(|sequence| sequence.attention().read_spans(0).unwrap())
        .collect();
    let rows = decode_attention_rows(&span_rows, &refs);
    let shape = sequences[0].attention().shape;
    let width = shape.query_elements().unwrap();
    let n = sequences.len();
    let query = f32_buffer(backend, &vec![0.25; n * width]);
    let claimed = run_row_attention(backend, &query, &rows, shared, shape, n, width);
    let zero = run_row_attention(backend, &query, &rows, 0, shape, n, width);
    let fallback_claimed = run_fallback_attention(backend, &query, &rows, shared, shape, n, width);
    let fallback_zero = run_fallback_attention(backend, &query, &rows, 0, shape, n, width);
    assert_eq!(claimed, zero);
    assert_eq!(claimed, fallback_claimed);
    assert_eq!(zero, fallback_zero);
}

fn decode_attention_rows<'a>(
    span_rows: &'a [Vec<crate::KvReadSpan<'a, CpuBuffer>>],
    sequences: &'a [&HybridSequence<CpuBackend>],
) -> Vec<DecodeRow<'a, CpuBuffer>> {
    span_rows
        .iter()
        .zip(sequences)
        .map(|(spans, sequence)| DecodeRow {
            cache: KvReadView::new(spans).unwrap(),
            position: Position::Host(sequence.position() - 1),
        })
        .collect()
}

fn run_row_attention(
    backend: &mut CpuBackend,
    query: &CpuBuffer,
    rows: &[DecodeRow<'_, CpuBuffer>],
    shared_tokens: usize,
    shape: crate::AttentionShape,
    n: usize,
    width: usize,
) -> Vec<u8> {
    let mut output = f32_buffer(backend, &vec![19.0; n * width]);
    backend
        .attention_decode_rows(DecodeRows {
            query: Rows::new(query, n, width).unwrap(),
            output: RowsMut::new(&mut output, n, width).unwrap(),
            rows,
            shared_tokens,
            shape,
        })
        .unwrap();
    bytes(backend, &output)
}

fn run_fallback_attention(
    backend: &mut CpuBackend,
    query: &CpuBuffer,
    rows: &[DecodeRow<'_, CpuBuffer>],
    shared_tokens: usize,
    shape: crate::AttentionShape,
    n: usize,
    width: usize,
) -> Vec<u8> {
    let mut output = f32_buffer(backend, &vec![19.0; n * width]);
    fallback::attention_decode_rows(
        backend,
        DecodeRows {
            query: Rows::new(query, n, width).unwrap(),
            output: RowsMut::new(&mut output, n, width).unwrap(),
            rows,
            shared_tokens,
            shape,
        },
    )
    .unwrap();
    bytes(backend, &output)
}

fn f32_buffer(backend: &mut CpuBackend, values: &[f32]) -> CpuBuffer {
    backend
        .upload(
            crate::BufferLayout::f32(values.len()).unwrap(),
            &values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap()
}
