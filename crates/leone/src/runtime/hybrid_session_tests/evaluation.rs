use super::*;

#[test]
fn public_hybrid_evaluation_matches_executed_upstream_logits() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let oracle: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../research/oracle/fixtures/qwen35-four-layer-oracle.json"
        ))
        .unwrap();
        let scored = runtime
            .evaluate_logits(&[1, 7, 3, 9], 4, KvCacheDtype::F32, |position, values| {
                assert_logit_oracle(
                    values,
                    &oracle["decode"][position - 1]["logits"]["values"],
                    &oracle["tolerance"],
                );
                Ok(())
            })
            .unwrap();
        assert_eq!(scored, 3);
    });
}

#[test]
fn hybrid_tail_sequential_matches_evaluate_logits_bitwise() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let tokens = [1, 7, 3, 9, 2, 4, 6, 8, 1, 5, 0, 2];
        let tail_rows = 3;
        let report = runtime
            .evaluate_hybrid_tail_logits(
                &tokens,
                tail_rows,
                KvCacheDtype::F32,
                HybridTailLogitArm::Sequential,
            )
            .unwrap();
        let start = report.scored_row_start;
        let mut expected = Vec::new();
        runtime
            .evaluate_logits(
                &tokens,
                tokens.len(),
                KvCacheDtype::F32,
                |position, values| {
                    if position > start {
                        expected.extend_from_slice(values);
                    }
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(report.scored_row_end, start + tail_rows);
        assert_eq!(report.logits.len(), expected.len());
        assert_eq!(
            report
                .logits
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert!(report.chunk_sizes.iter().all(|&rows| rows <= 8));
    });
}

#[test]
fn hybrid_tail_sequential_matches_single_token_decode_bitwise() {
    with_fixture(|gguf| {
        let tokens = [1, 7, 3, 9, 2, 4, 6, 8, 1, 5, 0, 2];
        for tail_rows in [1, 3, 9, 11] {
            let mut runtime = fixture_runtime(gguf);
            let report = runtime
                .evaluate_hybrid_tail_logits(
                    &tokens,
                    tail_rows,
                    KvCacheDtype::F32,
                    HybridTailLogitArm::Sequential,
                )
                .unwrap();
            let expected = single_token_decode_tail(gguf, &tokens, tail_rows);
            assert_eq!(report.scored_row_start, tokens.len() - 1 - tail_rows);
            assert_eq!(report.scored_row_end, tokens.len() - 1);
            assert_eq!(report.logits.len(), expected.len());
            for (actual, expected) in report.logits.iter().zip(expected) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    });
}

fn single_token_decode_tail(gguf: &Gguf, tokens: &[u32], tail_rows: usize) -> Vec<f32> {
    let mut runtime = fixture_runtime(gguf);
    let mut session = fixture_session(&mut runtime, &[]);
    let vocabulary = runtime.vocab_size();
    let start = tokens.len() - 1 - tail_rows;
    let mut logits = vec![0.0; tail_rows * vocabulary];
    for (row, token) in tokens[..tokens.len() - 1].iter().enumerate() {
        advance(&mut runtime, &mut session, std::slice::from_ref(token));
        if row >= start {
            let offset = (row - start) * vocabulary;
            runtime
                .read_session_logits(&session, &mut logits[offset..offset + vocabulary])
                .unwrap();
        }
    }
    logits
}

#[test]
fn hybrid_tail_chunked_matches_prefill_rows_bitwise() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        runtime.backend.enable_prefill_routing_stub();
        let tokens = [1, 7, 3, 9, 2, 4, 6, 8, 1, 5, 0, 2];
        let tail_rows = 3;
        let report = runtime
            .evaluate_hybrid_tail_logits(
                &tokens,
                tail_rows,
                KvCacheDtype::F32,
                HybridTailLogitArm::Chunked,
            )
            .unwrap();
        let (config, _) = runtime.model.weights.hybrid_layers().unwrap();
        let attention = config.attention_shape().unwrap();
        let context_limit = runtime.hybrid_sequence_limit(attention);
        let mut state = HybridSequence::new(
            &mut runtime.backend,
            config.slots(),
            attention,
            context_limit,
            config.recurrent_shape().unwrap(),
            KvCacheDtype::F32,
            runtime.staging.clone(),
        )
        .unwrap();
        state
            .reserve_kv(&mut runtime.backend, tokens.len() - 1)
            .unwrap();
        let capacity = NonZeroUsize::new(8).unwrap();
        let mut prefix = RowWorkspace::new_prefill_with_logits(
            &mut runtime.backend,
            &runtime.model.weights,
            &runtime.staging,
            capacity,
            tokens.len(),
            crate::backend::LogitRows::Last,
        )
        .unwrap();
        let mut tail = RowWorkspace::new_prefill_with_logits(
            &mut runtime.backend,
            &runtime.model.weights,
            &runtime.staging,
            capacity,
            tokens.len(),
            crate::backend::LogitRows::All,
        )
        .unwrap();
        forward_rows(
            &mut runtime.backend,
            &runtime.model.weights,
            RowPlan::Prefill {
                sequence: &mut state,
            },
            &mut prefix,
            &tokens[..8],
        )
        .unwrap();
        forward_rows(
            &mut runtime.backend,
            &runtime.model.weights,
            RowPlan::Prefill {
                sequence: &mut state,
            },
            &mut tail,
            &tokens[8..11],
        )
        .unwrap();
        runtime.backend.synchronize().unwrap();
        let mut host = vec![0.0; capacity.get() * runtime.vocab_size()];
        runtime
            .backend
            .read_f32(tail.logit_buffer(), &mut host)
            .unwrap();
        assert_eq!(report.logits.len(), tail_rows * runtime.vocab_size());
        assert_eq!(
            report
                .logits
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            host[..report.logits.len()]
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    });
}

#[test]
fn hybrid_tail_chunk_capacity_covers_short_prefix() {
    assert_eq!(
        hybrid::tail_forward_capacity(1, 513, HybridTailLogitArm::Chunked),
        514
    );
    assert_eq!(
        hybrid::tail_forward_capacity(255, 513, HybridTailLogitArm::Chunked),
        4
    );
    assert_eq!(
        hybrid::tail_forward_capacity(0, 513, HybridTailLogitArm::Chunked),
        1
    );
}

fn assert_logit_oracle(
    actual: &[f32],
    expected: &serde_json::Value,
    tolerance: &serde_json::Value,
) {
    let absolute = tolerance["absolute"].as_f64().unwrap();
    let relative = tolerance["relative"].as_f64().unwrap();
    for (&actual, expected) in actual.iter().zip(expected.as_array().unwrap()) {
        let expected = expected.as_f64().unwrap();
        assert!((f64::from(actual) - expected).abs() <= absolute + relative * expected.abs());
    }
}

#[test]
fn hybrid_kv_probe_counts_only_attention_layers() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let live = runtime.backend.memory_accounting().live_bytes;
        let probe = runtime.probe_kv_capacity(7, KvCacheDtype::F32).unwrap();
        let (config, _) = runtime.model.weights.hybrid_layers().unwrap();
        let shape = config.attention_shape().unwrap();
        let expected = 2
            * shape.n_head_kv()
            * shape.head_dim()
            * probe.allocated_context_tokens
            * std::mem::size_of::<f32>();
        assert_eq!(probe.cache_bytes, expected as u64);
        let accounting = runtime.backend.memory_accounting();
        assert_eq!(accounting.live_bytes, live);
        assert_eq!(
            accounting.class(MemoryClass::KvCache).peak_live_bytes,
            probe.cache_bytes + 4
        );
    });
}

#[test]
fn unsupported_hybrid_diagnostics_fail_before_allocation() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        runtime.backend.fail_allocations_after(0);
        let results = [
            runtime
                .benchmark_decode(&[1, 7], 1, KvCacheDtype::F32, DecodeExecution::Eager)
                .map(drop),
            runtime
                .benchmark_prefill(&[1, 7], KvCacheDtype::F32, 2)
                .map(drop),
            runtime.characterize_prefill(&[1, 7], 1, 2).map(drop),
            runtime
                .characterize_warm_prefill(&[1], &[7], NonZeroUsize::MIN, NonZeroUsize::MIN)
                .map(drop),
            runtime
                .characterize_verify(&[1], &[7], KvCacheDtype::F32)
                .map(drop),
        ];
        assert!(results
            .into_iter()
            .all(|result| matches!(result, Err(RuntimeError::HybridExecutionUnsupported(_)))));
        runtime.backend.clear_allocation_failure();
    });
}

fn scalar_evaluation_rows(
    runtime: &mut Runtime<CpuBackend>,
    tokens: &[u32],
    window_tokens: usize,
) -> Vec<(usize, Vec<f32>)> {
    let mut rows = Vec::new();
    for start in (0..tokens.len() - 1).step_by(window_tokens - 1) {
        let end = (start + window_tokens).min(tokens.len());
        let mut session = fixture_session(runtime, &[]);
        for (offset, token) in tokens[start..end - 1].iter().enumerate() {
            advance(runtime, &mut session, &[*token]);
            let mut row = vec![0.0; runtime.vocab_size()];
            runtime.read_session_logits(&session, &mut row).unwrap();
            rows.push((start + offset + 1, row));
        }
    }
    rows
}

fn assert_evaluation_rows(actual: &[(usize, Vec<f32>)], expected: &[(usize, Vec<f32>)]) {
    assert_eq!(actual.len(), expected.len());
    for ((position, row), (reference_position, reference)) in actual.iter().zip(expected) {
        assert_eq!(position, reference_position);
        assert_eq!(row.len(), reference.len());
        for (value, expected) in row.iter().zip(reference) {
            assert!(
                (value - expected).abs() <= 1e-5 + 1e-5 * expected.abs(),
                "{value} differs from {expected}"
            );
        }
    }
}

#[test]
fn block_evaluation_preserves_windows_and_partial_last_block_rows() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let tokens = [1, 7, 3, 9, 2, 8, 4, 6, 1, 2, 3, 4, 7, 1, 9, 3, 2, 8];
        let expected = scalar_evaluation_rows(&mut runtime, &tokens, 12);
        let mut actual = Vec::new();
        let scored = runtime
            .evaluate_logits(&tokens, 12, KvCacheDtype::F32, |position, row| {
                actual.push((position, row.to_vec()));
                Ok(())
            })
            .unwrap();
        assert_eq!(scored, tokens.len() - 1);
        assert_evaluation_rows(&actual, &expected);
    });
}

#[test]
fn block_evaluation_callback_failure_stops_rows_and_releases_candidates() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let tokens = [1, 7, 3, 9, 2, 8, 4, 6, 1, 2, 3, 4];
        let device = runtime.backend.memory_accounting().live_bytes;
        let host = runtime.staging.snapshot().reserved_bytes;
        let mut positions = Vec::new();
        let result = runtime.evaluate_logits(&tokens, 12, KvCacheDtype::F32, |position, _| {
            positions.push(position);
            if position == 3 {
                return Err(RuntimeError::logit_callback("cancelled evaluation"));
            }
            Ok(())
        });
        assert!(matches!(result, Err(RuntimeError::LogitCallback(_))));
        assert_eq!(positions, [1, 2, 3]);
        assert_eq!(runtime.backend.memory_accounting().live_bytes, device);
        assert_eq!(runtime.staging.snapshot().reserved_bytes, host);
        let mut actual = Vec::new();
        runtime
            .evaluate_logits(&tokens, 12, KvCacheDtype::F32, |position, row| {
                actual.push((position, row.to_vec()));
                Ok(())
            })
            .unwrap();
        let expected = scalar_evaluation_rows(&mut runtime, &tokens, 12);
        assert_evaluation_rows(&actual, &expected);
    });
}

#[test]
fn block_evaluation_admits_host_rows_before_device_state() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let tokens = [1, 7, 3, 9, 2, 8, 4, 6, 1, 2, 3, 4];
        let host = runtime.staging.snapshot();
        let row_bytes = (runtime.vocab_size() * std::mem::size_of::<f32>()) as u64;
        runtime
            .staging
            .set_budget(
                MemoryBudget::limited(host.live_bytes + host.reserved_bytes + row_bytes * 9 - 1)
                    .unwrap(),
            )
            .unwrap();
        let allocations = runtime.backend.memory_accounting().allocations;
        let result = runtime.evaluate_logits(&tokens, 12, KvCacheDtype::F32, |_, _| {
            panic!("logit callback ran after admission failure")
        });
        assert!(result.is_err());
        assert_eq!(runtime.backend.memory_accounting().allocations, allocations);
        assert_eq!(
            runtime.staging.snapshot().reserved_bytes,
            host.reserved_bytes
        );
    });
}
