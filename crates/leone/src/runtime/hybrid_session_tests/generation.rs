use super::*;

#[test]
fn public_hybrid_generation_reuses_and_replays_complete_state() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut source = GenerationSession::new();
        let initial = generate(&mut runtime, &mut source, &[1, 7], 3);
        let mut prompt = vec![1, 7];
        prompt.extend_from_slice(&initial.tokens);
        let expected = generate(&mut runtime, &mut GenerationSession::new(), &prompt, 2);
        let checkpoint = source.checkpoint();
        let continued = generate(&mut runtime, &mut source, &prompt, 2);
        assert_eq!(continued.tokens, expected.tokens);
        assert_eq!(
            source.last_replay().reuse_class,
            SessionReuseClass::AppendOnly
        );
        let mut restored = GenerationSession::new();
        restored.restore(checkpoint);
        assert_eq!(
            generate(&mut runtime, &mut restored, &prompt, 2).tokens,
            expected.tokens
        );
        assert_eq!(
            restored.last_replay().reuse_class,
            SessionReuseClass::RestoreReplay
        );
        assert_eq!(
            fingerprint(&mut runtime, &restored),
            fingerprint(&mut runtime, &source)
        );
    });
}

#[test]
fn checkpoint_round_trip_preserves_a_restored_hybrid_session() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut source = GenerationSession::new();
        generate(&mut runtime, &mut source, &[1, 7], 3);
        let checkpoint = source.checkpoint();

        let mut restored = GenerationSession::<CpuBackend>::new();
        restored.restore(checkpoint.clone());

        assert_eq!(restored.checkpoint(), checkpoint);
    });
}

#[test]
fn hybrid_generation_callback_failure_preserves_prior_boundary() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut source = fixture_session(&mut runtime, &[1, 7]);
        let before = fingerprint(&mut runtime, &source);
        let live = runtime.backend.memory_accounting().live_bytes;
        let mut emitted = 0;
        let failure = runtime
            .generate_session_tokens(
                &mut source,
                &[1, 7, 3],
                options(3),
                |_| {
                    emitted += 1;
                    if emitted == 2 {
                        Err(RuntimeError::token_callback("injected callback failure"))
                    } else {
                        Ok(())
                    }
                },
                || false,
            )
            .unwrap_err();
        assert_eq!(
            failure.session_failure_effect(),
            Some(SessionFailureEffect::Unchanged)
        );
        assert_eq!(fingerprint(&mut runtime, &source), before);
        assert_eq!(runtime.backend.memory_accounting().live_bytes, live);
    });
}

#[test]
fn hybrid_generation_checks_both_stop_ids() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let token = generate(&mut runtime, &mut GenerationSession::new(), &[1, 7], 1).tokens[0];
        for stops in [[token, (token + 1) % 32], [(token + 1) % 32, token]] {
            runtime
                .model
                .set_test_stop_tokens(StopTokenSet::Pair(stops));
            let mut session = GenerationSession::new();
            let result = generate(&mut runtime, &mut session, &[1, 7], 4);
            assert_eq!(result.tokens, [token]);
            assert_eq!(session.evaluated_tokens(), &[1, 7]);
            assert_eq!(result.stats.decode_evaluations, 0);
        }
    });
}

#[test]
fn hybrid_generation_stop_retains_and_cancellation_discards_state() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut source = GenerationSession::new();
        let result = runtime
            .generate_session_tokens_with_stop(
                &mut source,
                &[1, 7],
                options(3),
                |_| Ok(()),
                || false,
                || true,
            )
            .unwrap();
        assert_eq!(result.termination, GenerationTermination::Stopped);
        assert_eq!(source.evaluated_tokens(), &[1, 7]);
        let result = runtime
            .generate_session_tokens(&mut source, &[1, 7], options(3), |_| Ok(()), || true)
            .unwrap();
        assert_eq!(result.termination, GenerationTermination::Cancelled);
        assert!(source.is_empty());
    });
}

#[test]
fn hybrid_unsupported_options_preserve_the_session() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut session = fixture_session(&mut runtime, &[1, 7]);
        let before = fingerprint(&mut runtime, &session);
        for rejected in [
            GenerateOptions {
                decode_execution: DecodeExecution::Graph,
                ..options(2)
            },
            GenerateOptions {
                decode_profile: DecodeProfileMode::Steps(NonZeroUsize::MIN),
                ..options(2)
            },
        ] {
            assert!(runtime
                .generate_session_tokens(&mut session, &[1, 7], rejected, |_| Ok(()), || false)
                .is_err());
            assert_eq!(fingerprint(&mut runtime, &session), before);
        }
    });
}

#[test]
fn hybrid_runtime_preserves_requested_kv_storage_through_wake() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        for dtype in [KvCacheDtype::F32, KvCacheDtype::F16, KvCacheDtype::Q8] {
            let mut source = GenerationSession::new();
            let request = GenerateOptions {
                kv_cache_dtype: dtype,
                ..options(3)
            };
            runtime
                .generate_session_tokens(
                    &mut source,
                    &[1, 7],
                    request.clone(),
                    |_| Ok(()),
                    || false,
                )
                .unwrap();
            assert_eq!(source.state.as_ref().unwrap().attention().dtype, dtype);
            let expected = fingerprint(&mut runtime, &source);
            let snapshot = runtime.hibernate_session(&mut source).unwrap();
            let restored = runtime.wake_session(&snapshot).unwrap();
            assert_eq!(restored.state.as_ref().unwrap().attention().dtype, dtype);
            assert_eq!(fingerprint(&mut runtime, &restored), expected);
        }
    });
}

#[test]
fn hybrid_stochastic_sampling_uses_retained_logits_and_absolute_position() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let source = fixture_session(&mut runtime, &[1, 7]);
        let mut row = vec![0.0; runtime.vocab_size()];
        let position = runtime.read_session_logits(&source, &mut row).unwrap();
        let sampler = Sampler::temperature(0.8);
        let target = distribution(&row, &sampler).unwrap();
        for seed in [0, 7, 19] {
            let expected = select(&target, SamplerRng::new(seed), (position - 1) as u64).unwrap();
            let mut child = runtime.fork_session(&source).unwrap();
            let request = GenerateOptions {
                sampler: sampler.clone(),
                seed,
                ..options(1)
            };
            let result = runtime
                .generate_session_tokens(&mut child, &[1, 7], request, |_| Ok(()), || false)
                .unwrap();
            assert_eq!(result.tokens, [expected]);
            assert_eq!(
                child.last_replay().reuse_class,
                SessionReuseClass::DeviceFork
            );
        }
    });
}

#[test]
fn hybrid_request_host_admission_failure_precedes_callback_and_state_change() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut source = fixture_session(&mut runtime, &[1, 7]);
        let before = fingerprint(&mut runtime, &source);
        let accounting = runtime.staging.snapshot();
        runtime
            .staging
            .set_budget(
                MemoryBudget::limited(accounting.live_bytes + accounting.reserved_bytes).unwrap(),
            )
            .unwrap();
        let error = runtime
            .generate_session_tokens(
                &mut source,
                &[1, 7, 3],
                options(2),
                |_| panic!("callback before admission"),
                || false,
            )
            .unwrap_err();
        assert_eq!(
            error.session_failure_effect(),
            Some(SessionFailureEffect::Unchanged)
        );
        assert_eq!(fingerprint(&mut runtime, &source), before);
    });
}

#[test]
fn same_layout_different_weights_cannot_fork_or_wake_a_session() {
    with_fixture(|gguf| {
        let mut source_runtime = fixture_runtime(gguf);
        let mut other = fixture_runtime(gguf);
        different_weights(&mut other);
        assert_eq!(source_runtime.model.config, other.model.config);
        let mut source = fixture_session(&mut source_runtime, &[1, 7]);
        let other_session = fixture_session(&mut other, &[1, 7]);
        assert_ne!(
            fingerprint(&mut source_runtime, &source).last(),
            fingerprint(&mut other, &other_session).last()
        );
        let live = other.backend.memory_accounting().live_bytes;
        assert!(matches!(
            other.fork_session(&source),
            Err(RuntimeError::SessionModelIdentityMismatch)
        ));
        assert_eq!(other.backend.memory_accounting().live_bytes, live);
        let snapshot = source_runtime.hibernate_session(&mut source).unwrap();
        assert!(matches!(
            other.wake_session(&snapshot),
            Err(RuntimeError::SessionModelIdentityMismatch)
        ));
        assert_eq!(other.backend.memory_accounting().live_bytes, live);
        assert!(source_runtime.wake_session(&snapshot).is_ok());
    });
}

#[test]
fn another_runtime_cannot_generate_from_or_read_hybrid_state() {
    with_fixture(|gguf| {
        let mut original = fixture_runtime(gguf);
        let mut other = fixture_runtime(gguf);
        different_weights(&mut other);
        let mut source = fixture_session(&mut original, &[1, 7]);
        let before = fingerprint(&mut original, &source);
        let mut row = vec![f32::NAN; other.vocab_size()];
        assert!(matches!(
            other.read_session_logits(&source, &mut row),
            Err(RuntimeError::SessionModelIdentityMismatch)
        ));
        assert!(row.iter().all(|value| value.is_nan()));
        let error = other
            .generate_session_tokens(
                &mut source,
                &[1, 7, 3],
                options(2),
                |_| panic!("cross-model callback"),
                || false,
            )
            .unwrap_err();
        assert_eq!(
            error.session_failure_effect(),
            Some(SessionFailureEffect::Unchanged)
        );
        assert_eq!(fingerprint(&mut original, &source), before);
    });
}

#[test]
fn dense_sessions_and_pending_prefill_keep_runtime_identity() {
    let mut original = tests::cycle_runtime();
    let mut other = tests::cycle_runtime();
    let mut session = GenerationSession::new();
    original
        .generate_session_tokens(
            &mut session,
            &[0, 1],
            GenerateOptions::greedy(2),
            |_| Ok(()),
            || false,
        )
        .unwrap();
    assert!(matches!(
        other.fork_session(&session),
        Err(RuntimeError::SessionModelIdentityMismatch)
    ));
    let pending = original
        .begin_prefill(
            &mut GenerationSession::new(),
            &[0, 1],
            GenerateOptions::greedy(2),
        )
        .unwrap();
    let live = other.backend.memory_accounting().live_bytes;
    assert!(matches!(
        other.advance_prefill(pending, NonZeroUsize::MIN, || false),
        Err(RuntimeError::SessionModelIdentityMismatch)
    ));
    assert_eq!(other.backend.memory_accounting().live_bytes, live);
}

#[test]
fn scheduled_hybrid_quanta_match_isolated_generation() {
    use crate::runtime_service::{
        LeoneRuntimeDriver, RuntimeQuantumExecutor, ScheduledGenerationRequest,
    };
    use crate::scheduler::{DispatchKind, RequestId, RequestSpec, RequestStatus};
    use crate::service::ScheduledService;

    with_fixture(|gguf| {
        let mut oracle = fixture_runtime(gguf);
        let prompts = [vec![1, 7, 3], vec![9, 4, 2, 6]];
        let expected = prompts
            .each_ref()
            .map(|prompt| generate(&mut oracle, &mut GenerationSession::new(), prompt, 4).tokens);
        let runtime = fixture_runtime(gguf);
        let executor = RuntimeQuantumExecutor::new(LeoneRuntimeDriver::new(runtime));
        let mut service = ScheduledService::new(hybrid_service_policy(), executor).unwrap();
        for (index, prompt) in prompts.iter().enumerate() {
            let spec = RequestSpec {
                memory_plan: None,
                session_state_copies: std::num::NonZeroU64::MIN,
                id: RequestId(index as u64),
                arrival_ns: 0,
                prompt_tokens: prompt.len() as u64,
                prefix_reused_tokens: 0,
                decode_width: std::num::NonZeroU32::MIN,
                max_output_tokens: 4,
                priority: 1,
                deadline_ns: None,
            };
            service
                .admit(
                    spec,
                    &ScheduledGenerationRequest::new(prompt.clone(), options(4)),
                    0,
                )
                .unwrap();
        }
        let mut prefill_positions = 0;
        let mut now = 1;
        while service.has_runnable_requests() {
            assert!(now < 32);
            let quantum = service.tick(now).unwrap().unwrap();
            if quantum.kind == DispatchKind::Prefill {
                assert!(quantum.progress_tokens <= 2);
                prefill_positions += quantum.progress_tokens;
            }
            now += 1;
        }
        assert_eq!(prefill_positions, 7);
        for (index, expected) in expected.iter().enumerate() {
            let complete = service
                .executor()
                .completed(RequestId(index as u64))
                .unwrap();
            assert_eq!(complete.status, RequestStatus::Finished);
            assert_eq!(complete.tokens, *expected);
        }
    });
}

#[test]
fn hybrid_sampling_quanta_keep_absolute_rng_positions() {
    with_fixture(|gguf| {
        let prompt = [1, 7, 3];
        let sampling = GenerateOptions {
            sampler: Sampler::temperature(0.8),
            seed: 731,
            ..options(5)
        };
        let mut runtime = fixture_runtime(gguf);
        let expected = runtime
            .generate_session_tokens(
                &mut GenerationSession::new(),
                &prompt,
                sampling.clone(),
                |_| Ok(()),
                || false,
            )
            .unwrap();
        let mut session = GenerationSession::new();
        let ready = ready_prefill(&mut runtime, &mut session, &prompt);
        runtime.finish_prefill(ready, &mut session).unwrap();
        let mut transcript = prompt.to_vec();
        for &token in &expected.tokens {
            let result = runtime
                .generate_session_tokens(
                    &mut session,
                    &transcript,
                    GenerateOptions {
                        max_tokens: 1,
                        ..sampling.clone()
                    },
                    |_| Ok(()),
                    || false,
                )
                .unwrap();
            assert_eq!(result.tokens, [token]);
            transcript.push(token);
        }
    });
}
