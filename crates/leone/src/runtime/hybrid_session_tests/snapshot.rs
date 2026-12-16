use super::*;

#[test]
fn fork_and_wake_preserve_all_hybrid_layers_and_logits() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let source = fixture_session(&mut runtime, &[1, 7]);
        let before = fingerprint(&mut runtime, &source);
        let mut child = runtime.fork_session(&source).unwrap();
        assert_eq!(fingerprint(&mut runtime, &child), before);
        let expected = fixture_session(&mut runtime, &[1, 7, 3, 9]);
        let hibernated = runtime.hibernate_session(&mut child).unwrap();
        assert!(child.is_empty());
        let mut child = runtime.wake_session(&hibernated).unwrap();
        assert_eq!(fingerprint(&mut runtime, &child), before);
        advance(&mut runtime, &mut child, &[3, 9]);
        assert_eq!(
            fingerprint(&mut runtime, &child),
            fingerprint(&mut runtime, &expected)
        );
        assert_eq!(fingerprint(&mut runtime, &source), before);
    });
}

#[test]
fn hybrid_snapshot_payload_has_one_owner() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut session = fixture_session(&mut runtime, &[1, 7]);
        let state = match session.state.as_ref().unwrap() {
            SequenceState::Hybrid(state) => state,
            _ => panic!("hybrid state"),
        };
        let state_payload = state.snapshot_payload_bytes().unwrap();
        let logits_payload = u64::try_from(runtime.vocab_size() * 4).unwrap();
        assert_eq!(runtime.hibernation_bytes(&session).unwrap(), logits_payload);
        let external = runtime.staging.reserve(logits_payload).unwrap();
        let snapshot = runtime.hibernate_session(&mut session).unwrap();
        assert_eq!(snapshot.record.host_bytes, state_payload + logits_payload);
        assert_eq!(snapshot.external_payload_bytes(), logits_payload);
        assert!(runtime.staging.snapshot().live_bytes >= state_payload);
        drop(external);
        let restored = runtime.wake_session(&snapshot).unwrap();
        assert_eq!(restored.evaluated_tokens(), &[1, 7]);
    });
}

fn checked_greedy_step(
    runtime: &mut Runtime<CpuBackend>,
    session: &mut GenerationSession<CpuBackend>,
    input: u32,
    mode: LogitDigests,
) -> u32 {
    let before = runtime.backend.device_to_host_transfers();
    let (token, digest) = runtime
        .advance_hybrid_greedy_session(session, input, mode)
        .unwrap();
    assert_eq!(runtime.backend.device_to_host_transfers() - before, 1);
    let mut logits = vec![0.0; runtime.vocab_size()];
    let position = runtime.read_session_logits(session, &mut logits).unwrap();
    assert_eq!(position, session.evaluated_tokens().len());
    assert_eq!(crate::argmax(&logits), Some(token as usize));
    let expected =
        (mode == LogitDigests::Enabled).then(|| crate::backend::fallback::logit_digest(&logits));
    assert_eq!(digest, expected);
    assert!(session.logit_digests().is_empty());
    token
}

#[test]
fn hibernation_keeps_logits_without_digest_scratch() {
    with_fixture(|gguf| {
        for steps in [1, 2] {
            let mut runtime = fixture_runtime(gguf);
            let mut session = fixture_session(&mut runtime, &[1, 7]);
            let payload = runtime.hibernation_bytes(&session).unwrap();
            for _ in 0..steps {
                checked_greedy_step(&mut runtime, &mut session, 3, LogitDigests::Enabled);
            }
            let expected = session_digest(&mut runtime, &session);
            assert_eq!(runtime.hibernation_bytes(&session).unwrap(), payload);
            let Some(SequenceState::Hybrid(state)) = session.state.as_ref() else {
                panic!("hybrid state");
            };
            let state_payload = state.snapshot_payload_bytes().unwrap();
            let snapshot = runtime.hibernate_session(&mut session).unwrap();
            assert_eq!(snapshot.record.host_bytes, state_payload + payload);
            for mode in [LogitDigests::Enabled, LogitDigests::Disabled] {
                let mut restored = runtime.wake_session(&snapshot).unwrap();
                assert_eq!(session_digest(&mut runtime, &restored), expected);
                checked_greedy_step(&mut runtime, &mut restored, 9, mode);
                assert_eq!(runtime.hibernation_bytes(&restored).unwrap(), payload);
            }
        }
    });
}

#[test]
fn fork_copies_logits_and_supports_independent_digest_modes() {
    with_fixture(|gguf| {
        for steps in [1, 2] {
            let mut runtime = fixture_runtime(gguf);
            let mut source = fixture_session(&mut runtime, &[1, 7]);
            for _ in 0..steps {
                checked_greedy_step(&mut runtime, &mut source, 3, LogitDigests::Enabled);
            }
            let expected = session_digest(&mut runtime, &source);
            let payload = runtime.hibernation_bytes(&source).unwrap();
            let before_fork = runtime.backend.memory_accounting();
            let recurrent_bytes = runtime.model.session_state_bytes().unwrap();
            let position_bytes = session_position_bytes().unwrap();
            let mut child = runtime.fork_session(&source).unwrap();
            let after_fork = runtime.backend.memory_accounting();
            assert_eq!(runtime.hibernation_bytes(&child).unwrap(), payload);
            assert_eq!(
                after_fork.class(MemoryClass::RecurrentState).live_bytes
                    - before_fork.class(MemoryClass::RecurrentState).live_bytes,
                recurrent_bytes
            );
            assert_eq!(
                after_fork.class(MemoryClass::KvCache).live_bytes
                    - before_fork.class(MemoryClass::KvCache).live_bytes,
                position_bytes
            );
            assert_eq!(
                child.last_fork().unwrap().copied_bytes,
                payload + recurrent_bytes + position_bytes
            );
            assert_eq!(session_digest(&mut runtime, &child), expected);
            let child_token =
                checked_greedy_step(&mut runtime, &mut child, 9, LogitDigests::Enabled);
            assert_eq!(session_digest(&mut runtime, &source), expected);
            let source_token =
                checked_greedy_step(&mut runtime, &mut source, 9, LogitDigests::Disabled);
            assert_eq!(source_token, child_token);
            assert_eq!(
                fingerprint(&mut runtime, &source),
                fingerprint(&mut runtime, &child)
            );
        }
    });
}

#[test]
fn ordinary_hybrid_generation_between_digest_steps_keeps_token_order() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut session = fixture_session(&mut runtime, &[1, 7]);
        let token = checked_greedy_step(&mut runtime, &mut session, 3, LogitDigests::Enabled);
        let prompt = session.evaluated_tokens().to_vec();
        let result = generate(&mut runtime, &mut session, &prompt, 3);
        assert_eq!(result.tokens[0], token);
        let last = *result.tokens.last().unwrap();
        let next = checked_greedy_step(&mut runtime, &mut session, last, LogitDigests::Disabled);
        checked_greedy_step(&mut runtime, &mut session, next, LogitDigests::Enabled);
    });
}

#[test]
fn failed_greedy_read_poisons_the_committed_session() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        for mode in [LogitDigests::Enabled, LogitDigests::Disabled] {
            let mut session = fixture_session(&mut runtime, &[1, 7]);
            checked_greedy_step(&mut runtime, &mut session, 3, LogitDigests::Enabled);
            runtime.backend.fail_next_read_u32_at = true;
            let before = runtime.backend.device_to_host_transfers();
            let error = runtime
                .advance_hybrid_greedy_session(&mut session, 9, mode)
                .unwrap_err();
            assert!(error.to_string().contains("injected read failure"));
            assert_eq!(session.evaluated_tokens(), &[1, 7, 3, 9]);
            assert!(session.logit_digests().is_empty());
            assert!(matches!(
                runtime.advance_hybrid_greedy_session(&mut session, 2, mode),
                Err(RuntimeError::HybridState(crate::HybridStateError::Poisoned))
            ));
            assert_eq!(session.evaluated_tokens(), &[1, 7, 3, 9]);
            assert_eq!(runtime.backend.device_to_host_transfers(), before);
        }
    });
}

#[test]
fn failed_hybrid_token_validation_returns_no_digest() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut session = fixture_session(&mut runtime, &[1, 7]);
        checked_greedy_step(&mut runtime, &mut session, 3, LogitDigests::Enabled);
        let elements = runtime.model.config.n_embd;
        let bytes: Vec<_> = (0..elements).flat_map(|_| f32::NAN.to_le_bytes()).collect();
        runtime.model.weights.output_norm = runtime
            .backend
            .upload(BufferLayout::f32(elements).unwrap(), &bytes)
            .unwrap();
        let before = runtime.backend.device_to_host_transfers();
        assert!(matches!(
            runtime.advance_hybrid_greedy_session(&mut session, 9, LogitDigests::Enabled),
            Err(RuntimeError::Sampler(crate::SamplerError::AllNaN))
        ));
        assert_eq!(runtime.backend.device_to_host_transfers() - before, 1);
        assert!(session.logit_digests().is_empty());
    });
}

#[test]
fn hybrid_fork_allocation_failure_preserves_source() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let source = fixture_session(&mut runtime, &[1, 7]);
        let before = fingerprint(&mut runtime, &source);
        let live = runtime.backend.memory_accounting().live_bytes;
        runtime.backend.fail_allocations_after(2);
        assert!(runtime.fork_session(&source).is_err());
        runtime.backend.clear_allocation_failure();
        assert_eq!(runtime.backend.memory_accounting().live_bytes, live);
        assert_eq!(fingerprint(&mut runtime, &source), before);
    });
}

#[test]
fn hybrid_hibernation_budget_failure_preserves_source() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut source = fixture_session(&mut runtime, &[1, 7]);
        let before = fingerprint(&mut runtime, &source);
        let accounting = runtime.staging.snapshot();
        let bound = accounting.live_bytes + accounting.reserved_bytes;
        runtime
            .staging
            .set_budget(MemoryBudget::limited(bound).unwrap())
            .unwrap();
        assert!(runtime.hibernate_session(&mut source).is_err());
        assert_eq!(runtime.staging.snapshot().live_bytes, accounting.live_bytes);
        assert_eq!(
            runtime.staging.snapshot().reserved_bytes,
            accounting.reserved_bytes
        );
        assert_eq!(fingerprint(&mut runtime, &source), before);
    });
}

#[test]
fn hybrid_wake_allocation_failure_keeps_snapshot_reusable() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut source = fixture_session(&mut runtime, &[1, 7]);
        let before = fingerprint(&mut runtime, &source);
        let snapshot = runtime.hibernate_session(&mut source).unwrap();
        let live = runtime.backend.memory_accounting().live_bytes;
        runtime.backend.fail_allocations_after(4);
        assert!(runtime.wake_session(&snapshot).is_err());
        runtime.backend.clear_allocation_failure();
        assert_eq!(runtime.backend.memory_accounting().live_bytes, live);
        let restored = runtime.wake_session(&snapshot).unwrap();
        assert_eq!(fingerprint(&mut runtime, &restored), before);
    });
}

#[test]
fn hybrid_checkpoint_keeps_token_replay_contract() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let source = fixture_session(&mut runtime, &[1, 7]);
        let checkpoint = source.checkpoint();
        let mut restored = GenerationSession::<CpuBackend>::new();
        restored.restore(checkpoint.clone());
        assert_eq!(restored.restored_tokens, source.evaluated_tokens());
        assert_eq!(restored.prefill_boundary, checkpoint.prefill_boundary);
        assert!(restored.state.is_none());
        let prefix = runtime.fork_session_prefix(&source, 1).unwrap();
        let expected = fixture_session(&mut runtime, &[1]);
        assert_eq!(
            fingerprint(&mut runtime, &prefix),
            fingerprint(&mut runtime, &expected)
        );
        assert_eq!(
            prefix.last_replay().reuse_class,
            SessionReuseClass::RestoreReplay
        );
        assert!(runtime.fork_session_prefix(&source, 2).is_ok());
    });
}

#[test]
fn hybrid_prefix_fork_records_decode_replay_layout() {
    with_context_fixture(8, |gguf| {
        let mut runtime = fixture_runtime(gguf);
        runtime.backend.enable_prefill_routing_stub();
        let mut source = GenerationSession::new();
        generate(&mut runtime, &mut source, &[1, 7, 3, 9], 1);
        assert!(!source.prefill_chunks.is_empty());
        runtime
            .advance_hybrid_greedy_session(&mut source, 2, LogitDigests::Disabled)
            .unwrap();

        let mut prefix = runtime.fork_session_prefix(&source, 4).unwrap();
        assert_eq!(prefix.prefill_boundary, 4);
        assert!(prefix.prefill_chunks.is_empty());
        let checkpoint = serialized_checkpoint(&prefix.checkpoint());
        let mut restored = GenerationSession::<CpuBackend>::new();
        restored.restore(checkpoint);

        let prompt = prefix.evaluated_tokens().to_vec();
        let live = generate(&mut runtime, &mut prefix, &prompt, 1);
        let replay = generate(&mut runtime, &mut restored, &prompt, 1);
        assert_eq!(replay.stats.prefill_method, PrefillMethod::SequentialDecode);
        assert_eq!(replay.tokens, live.tokens);
        assert_eq!(
            fingerprint(&mut runtime, &prefix),
            fingerprint(&mut runtime, &restored)
        );
    });
}

#[test]
fn forced_sequential_checkpoint_replays_sequentially() {
    with_context_fixture(8, |gguf| {
        let mut runtime = fixture_runtime(gguf);
        runtime.backend.enable_prefill_routing_stub();
        let prompt = [1, 7, 3, 9];
        let mut expected = GenerationSession::new();
        let mut pending = runtime
            .begin_prefill_with_method(
                &mut expected,
                &prompt,
                options(1),
                PrefillMethod::SequentialDecode,
            )
            .unwrap();
        let ready = loop {
            pending = match runtime
                .advance_prefill(pending, NonZeroUsize::MIN, || false)
                .unwrap()
            {
                PrefillProgress::Pending(next) => next,
                PrefillProgress::Ready(ready) => break ready,
                PrefillProgress::Cancelled(_) => panic!("uncancelled hybrid prefill"),
            };
        };
        runtime.finish_prefill(ready, &mut expected).unwrap();
        let checkpoint = serialized_checkpoint(&expected.checkpoint());
        assert!(checkpoint.prefill_boundary() > 0);
        assert!(checkpoint.prefill_chunks().is_empty());
        let mut restored = GenerationSession::<CpuBackend>::new();
        restored.restore(checkpoint.clone());

        let live = generate(&mut runtime, &mut expected, &prompt, 1);
        let replay = generate(&mut runtime, &mut restored, &prompt, 1);
        assert_eq!(replay.stats.prefill_method, PrefillMethod::SequentialDecode);
        assert_eq!(replay.tokens, live.tokens);
        assert_eq!(
            fingerprint(&mut runtime, &expected),
            fingerprint(&mut runtime, &restored)
        );

        let mut raw = GenerationSession::new();
        raw.restore_tokens(prompt.to_vec(), None);
        let raw_result = generate(&mut runtime, &mut raw, &prompt, 1);
        assert_eq!(raw_result.stats.prefill_method, PrefillMethod::ChunkedGpu);

        let mut raw_extended = GenerationSession::new();
        raw_extended.restore_tokens(prompt.to_vec(), None);
        let raw_extended_result = generate(&mut runtime, &mut raw_extended, &[1, 7, 3, 9, 2], 1);
        assert_eq!(
            raw_extended_result.stats.prefill_method,
            PrefillMethod::ChunkedGpu
        );
        assert_eq!(raw_extended.checkpoint().prefill_boundary(), prompt.len());

        let mut truncated = GenerationSession::new();
        truncated.restore(checkpoint);
        let truncated_result = generate(&mut runtime, &mut truncated, &[1, 7], 1);
        assert_eq!(
            truncated_result.stats.prefill_method,
            PrefillMethod::ChunkedGpu
        );
    });
}

fn serialized_checkpoint(checkpoint: &GenerationCheckpoint) -> GenerationCheckpoint {
    const MODEL: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let archive = crate::SessionArchive::new(MODEL, checkpoint).unwrap();
    crate::SessionArchive::from_json(&archive.to_json().unwrap(), MODEL)
        .unwrap()
        .checkpoint()
        .unwrap()
}

#[test]
fn dense_model_rejects_hybrid_snapshot_before_allocation() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut source = fixture_session(&mut runtime, &[1, 7]);
        let snapshot = runtime.hibernate_session(&mut source).unwrap();
        let mut dense = tests::cpu_toy_runtime();
        let live = dense.backend.memory_accounting().live_bytes;
        assert!(matches!(
            dense.wake_session(&snapshot),
            Err(RuntimeError::SessionModelIdentityMismatch)
        ));
        assert_eq!(dense.backend.memory_accounting().live_bytes, live);
    });
}
