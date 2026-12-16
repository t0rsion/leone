use super::*;

#[derive(Debug, PartialEq)]
struct SessionMetadata {
    model_identity_present: bool,
    state_present: bool,
    activations_present: bool,
    evaluated_tokens: Vec<u32>,
    restored_tokens: Vec<u32>,
    retained_logits_position: Option<usize>,
    prefill_boundary: usize,
    mirostat: Option<MirostatState>,
    adaptive_controller: Option<crate::adaptive_draft::AdaptiveControllerStats>,
    correctable_controller: Option<crate::correctable::CorrectableControllerStats>,
    last_replay: SessionReplay,
    pending_fork: Option<SessionFork>,
    last_fork: Option<SessionFork>,
    pending_wake: Option<SessionHibernation>,
    last_hibernation: Option<SessionHibernation>,
    batch_identity: Option<u64>,
}

fn session_metadata(session: &GenerationSession<CpuBackend>) -> SessionMetadata {
    SessionMetadata {
        model_identity_present: session.model_identity.is_some(),
        state_present: session.state.is_some(),
        activations_present: session.activations.is_some(),
        evaluated_tokens: session.evaluated_tokens.clone(),
        restored_tokens: session.restored_tokens.clone(),
        retained_logits_position: session.retained_logits_position,
        prefill_boundary: session.prefill_boundary,
        mirostat: session.mirostat,
        adaptive_controller: session
            .adaptive_controller
            .as_ref()
            .map(|value| value.stats()),
        correctable_controller: session
            .correctable_controller
            .as_ref()
            .map(|value| value.stats()),
        last_replay: session.last_replay,
        pending_fork: session.pending_fork,
        last_fork: session.last_fork,
        pending_wake: session.pending_wake,
        last_hibernation: session.last_hibernation,
        batch_identity: session.batch_identity,
    }
}

fn assert_session_metadata_unchanged(
    runtime: &Runtime<CpuBackend>,
    session: &GenerationSession<CpuBackend>,
    before: &SessionMetadata,
) {
    assert_eq!(session_metadata(session), *before);
    if before.model_identity_present {
        assert!(session
            .model_identity
            .as_ref()
            .is_some_and(|identity| identity.check(&runtime.model_identity).is_ok()));
    }
}

#[test]
fn hybrid_chunk_duration_only_reduces_capacity() {
    for (rows, expected) in [(4096, 2048), (512, 256), (256, 256), (3, 3)] {
        let rows = NonZeroUsize::new(rows).unwrap();
        assert_eq!(
            hybrid::adapt_hybrid_prefill_chunk(rows, Duration::from_millis(1500)),
            rows
        );
        assert_eq!(
            hybrid::adapt_hybrid_prefill_chunk(rows, Duration::from_millis(1501)).get(),
            expected
        );
    }
}

fn chunked_fixture_session(
    runtime: &mut Runtime<CpuBackend>,
    prompt_tokens: usize,
) -> GenerationSession<CpuBackend> {
    let mut session = fixture_session(runtime, &[]);
    let buffers = RowWorkspace::new_prefill(
        &mut runtime.backend,
        &runtime.model.weights,
        &runtime.staging,
        NonZeroUsize::new(3).unwrap(),
        prompt_tokens,
    )
    .unwrap();
    session.activations = Some(SessionBuffers::Hybrid(Box::new(buffers)));
    session
}

fn advance_chunked_fixture(
    runtime: &mut Runtime<CpuBackend>,
    session: &mut GenerationSession<CpuBackend>,
    prompt: &[u32],
    budget: usize,
    cancelled: &mut impl FnMut() -> bool,
) -> Result<PrefillExecution, RuntimeError> {
    let Some(SequenceState::Hybrid(state)) = session.state.as_mut() else {
        panic!("hybrid state");
    };
    let Some(SessionBuffers::Hybrid(buffers)) = session.activations.as_mut() else {
        panic!("hybrid buffers");
    };
    let layout = hybrid::HybridPrefillLayout {
        chunks: &mut session.prefill_chunks,
        decode_from: usize::MAX,
    };
    runtime.advance_hybrid_prefill(prompt, layout, state, buffers, budget, cancelled)
}

#[test]
fn hybrid_chunk_cancellation_resumes_with_budget_and_short_tail() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let prompt = [1, 7, 3, 9, 2, 4, 6];
        let expected = fixture_session(&mut runtime, &prompt);
        let mut session = chunked_fixture_session(&mut runtime, prompt.len());
        runtime.backend.completion_probe = Some(crate::cpu::CompletionProbe::default());
        let mut checks = 0;
        let cancelled =
            advance_chunked_fixture(&mut runtime, &mut session, &prompt, 5, &mut || {
                checks += 1;
                checks == 2
            })
            .unwrap();
        assert!(cancelled.cancelled);
        assert_eq!(cancelled.processed_tokens, 3);
        let live = runtime.backend.memory_accounting().live_bytes;
        let partial =
            advance_chunked_fixture(&mut runtime, &mut session, &prompt, 2, &mut || false).unwrap();
        assert_eq!(partial.processed_tokens, 2);
        assert!(!partial.complete);
        let finished =
            advance_chunked_fixture(&mut runtime, &mut session, &prompt, usize::MAX, &mut || {
                false
            })
            .unwrap();
        assert_eq!(finished.processed_tokens, 2);
        assert!(finished.complete);
        let recurrent_layers = runtime
            .model
            .weights
            .hybrid_layers()
            .unwrap()
            .0
            .slots()
            .iter()
            .filter(|slot| matches!(slot, crate::model::HybridLayerSlot::Recurrent { .. }))
            .count();
        assert_eq!(
            runtime.backend.completion_probe.as_ref().unwrap().calls,
            3 * (1 + recurrent_layers)
        );
        assert_eq!(runtime.backend.memory_accounting().live_bytes, live);
        assert_eq!(
            fingerprint(&mut runtime, &session),
            fingerprint(&mut runtime, &expected)
        );
    });
}

#[test]
fn hybrid_chunk_synchronization_failure_poisons_state() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut session = chunked_fixture_session(&mut runtime, 4);
        runtime.backend.completion_probe = Some(crate::cpu::CompletionProbe {
            calls: 0,
            fail: true,
        });
        assert!(
            advance_chunked_fixture(&mut runtime, &mut session, &[1, 7, 3, 9], 3, &mut || false)
                .is_err()
        );
        runtime.backend.completion_probe = None;
        let error =
            advance_chunked_fixture(&mut runtime, &mut session, &[1, 7, 3, 9], 1, &mut || false)
                .unwrap_err();
        assert!(error.to_string().contains("poisoned"));
    });
}

#[test]
fn hybrid_generation_routes_cold_prefill_and_preserves_warm_decode() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        runtime.backend.enable_prefill_routing_stub();
        let mut session = GenerationSession::new();
        let cold = generate(&mut runtime, &mut session, &[1, 7, 3], 1);
        assert_eq!(cold.stats.prefill_method, PrefillMethod::ChunkedGpu);
        let Some(SessionBuffers::Hybrid(buffers)) = session.activations.as_ref() else {
            panic!("hybrid buffers");
        };
        assert_eq!(buffers.capacity(), NonZeroUsize::MIN);
        assert!(
            cold.stats.prefill_workspace.batch_activation_bytes > buffers.device_bytes().unwrap()
        );
        let warm = generate(&mut runtime, &mut session, &[1, 7, 3, 9], 1);
        assert_eq!(warm.stats.prefill_method, PrefillMethod::SequentialDecode);
        let expected = fixture_session(&mut runtime, &[1, 7, 3, 9]);
        assert_eq!(
            fingerprint(&mut runtime, &session),
            fingerprint(&mut runtime, &expected)
        );
    });
}

#[test]
fn hybrid_warm_decode_equivalent_prefill_uses_decode_arithmetic() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        runtime.backend.enable_prefill_routing_stub();
        let mut session = GenerationSession::new();
        let mut request = options(1);
        request.kv_cache_dtype = KvCacheDtype::F16;
        let cold = runtime
            .generate_session_tokens(&mut session, &[1, 7], request.clone(), |_| Ok(()), || false)
            .unwrap();
        assert_eq!(cold.stats.prefill_method, PrefillMethod::ChunkedGpu);
        assert_eq!(
            runtime.generation_prefill_numerics(&request, 2),
            Some(PrefillNumerics::DecodeEquivalent)
        );
        let warm = runtime
            .generate_session_tokens(&mut session, &[1, 7, 3, 9], request, |_| Ok(()), || false)
            .unwrap();
        assert_eq!(warm.stats.prefill_method, PrefillMethod::SequentialDecode);
    });
}

#[test]
fn pending_hybrid_prefill_keeps_capacity_across_budgeted_advances() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        runtime.backend.enable_prefill_routing_stub();
        let mut session = GenerationSession::new();
        let pending = runtime
            .begin_prefill(&mut session, &[1, 7, 3, 9], options(1))
            .unwrap();
        assert_eq!(pending.minimum_budget().get(), 4);
        let PrefillProgress::Pending(pending) = runtime
            .advance_prefill(pending, NonZeroUsize::new(3).unwrap(), || false)
            .unwrap()
        else {
            panic!("partial prefill");
        };
        assert_eq!(pending.processed_tokens(), 3);
        assert_eq!(pending.minimum_budget().get(), 1);
        let PrefillProgress::Ready(ready) = runtime
            .advance_prefill(pending, NonZeroUsize::MIN, || false)
            .unwrap()
        else {
            panic!("complete prefill");
        };
        runtime.finish_prefill(ready, &mut session).unwrap();
        let Some(SessionBuffers::Hybrid(buffers)) = session.activations.as_ref() else {
            panic!("hybrid buffers");
        };
        assert_eq!(buffers.capacity(), NonZeroUsize::MIN);
        let expected = fixture_session(&mut runtime, &[1, 7, 3, 9]);
        assert_eq!(
            fingerprint(&mut runtime, &session),
            fingerprint(&mut runtime, &expected)
        );
    });
}

#[test]
fn requested_sequential_prefill_matches_dense_decode() {
    let mut dense = tests::cpu_toy_runtime();
    dense.backend.enable_prefill_routing_stub();
    assert_eq!(dense.prefill_method(), PrefillMethod::ChunkedGpu);
    let dense_tokens = [1, 7, 3, 9];
    let mut dense_session = GenerationSession::new();
    let dense_pending = dense
        .begin_prefill_with_method(
            &mut dense_session,
            &dense_tokens,
            options(1),
            PrefillMethod::SequentialDecode,
        )
        .unwrap();
    assert_eq!(
        dense_pending.prefill_method(),
        PrefillMethod::SequentialDecode
    );
    assert_eq!(
        dense_pending.requested_method(),
        Some(PrefillMethod::SequentialDecode)
    );
    finish_pending_prefill(
        &mut dense,
        dense_pending,
        &mut dense_session,
        PrefillMethod::SequentialDecode,
    );
    let mut dense_actual = vec![0.0; dense.vocab_size()];
    dense
        .read_session_logits(&dense_session, &mut dense_actual)
        .unwrap();
    let mut dense_expected = vec![0.0; dense.vocab_size()];
    dense
        .evaluate_logits(
            &[1, 7, 3, 9, 11],
            dense_tokens.len() + 1,
            KvCacheDtype::F32,
            |position, values| {
                if position == dense_tokens.len() {
                    dense_expected.copy_from_slice(values);
                }
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(
        dense_actual
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        dense_expected
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn requested_sequential_prefill_matches_hybrid_decode() {
    with_fixture(|gguf| {
        let mut hybrid = fixture_runtime(gguf);
        let hybrid_tokens = [1, 7, 3, 9];
        let expected = fixture_session(&mut hybrid, &hybrid_tokens);
        hybrid.backend.enable_prefill_routing_stub();
        assert_eq!(hybrid.prefill_method(), PrefillMethod::ChunkedGpu);
        let mut actual = GenerationSession::new();
        let pending = hybrid
            .begin_prefill_with_method(
                &mut actual,
                &hybrid_tokens,
                options(1),
                PrefillMethod::SequentialDecode,
            )
            .unwrap();
        assert_eq!(pending.prefill_method(), PrefillMethod::SequentialDecode);
        finish_pending_prefill(
            &mut hybrid,
            pending,
            &mut actual,
            PrefillMethod::SequentialDecode,
        );
        assert_eq!(
            fingerprint(&mut hybrid, &actual),
            fingerprint(&mut hybrid, &expected)
        );
    });
}

#[test]
fn requested_hybrid_prefill_uses_session_allocation_context() {
    with_fixture(|gguf| {
        for method in [PrefillMethod::SequentialDecode, PrefillMethod::ChunkedGpu] {
            let mut runtime = fixture_runtime(gguf);
            runtime.backend.enable_prefill_routing_stub();
            let baseline = tracked_bytes(&runtime);
            let ledger = crate::scheduler::SessionMemoryLedger::new();
            let reservation = ledger.test_reservation(crate::scheduler::RequestId(31));
            let mut session = GenerationSession::new();
            session.bind_allocation_context(reservation.allocation_context());
            let pending = runtime
                .begin_prefill_with_method(&mut session, &[1, 7, 3], options(1), method)
                .unwrap();
            assert_eq!(pending.prefill_method(), method);
            assert!(ledger.total_bytes() > 0);
            assert_eq!(ledger.total_bytes(), tracked_bytes(&runtime) - baseline);
            finish_pending_prefill(&mut runtime, pending, &mut session, method);
            assert_eq!(ledger.total_bytes(), tracked_bytes(&runtime) - baseline);
            runtime.discard_session(&mut session).unwrap();
            assert_eq!(ledger.total_bytes(), 0);
            assert_eq!(tracked_bytes(&runtime), baseline);
        }
    });
}

fn finish_pending_prefill<B: Backend>(
    runtime: &mut Runtime<B>,
    mut pending: PendingPrefill<B>,
    session: &mut GenerationSession<B>,
    requested_method: PrefillMethod,
) {
    loop {
        assert_eq!(
            pending.requested_method(),
            Some(requested_method),
            "pending prefill method changed before advance"
        );
        let budget = pending.minimum_budget();
        match runtime.advance_prefill(pending, budget, || false).unwrap() {
            PrefillProgress::Ready(ready) => {
                assert_eq!(
                    ready.requested_method(),
                    Some(requested_method),
                    "ready prefill method changed"
                );
                runtime.finish_prefill(ready, session).unwrap();
                return;
            }
            PrefillProgress::Pending(next) => {
                assert_eq!(
                    next.requested_method(),
                    Some(requested_method),
                    "pending prefill method changed after advance"
                );
                pending = next;
            }
            _ => panic!("prefill did not complete"),
        }
    }
}

#[test]
fn unsupported_prefill_method_leaves_hybrid_session_unchanged() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut session = fixture_session(&mut runtime, &[1, 7]);
        let before = fingerprint(&mut runtime, &session);
        let before_metadata = session_metadata(&session);
        let error = runtime
            .begin_prefill_with_method(
                &mut session,
                &[1, 7, 3],
                options(1),
                PrefillMethod::ChunkedGpu,
            )
            .unwrap_err();
        assert!(matches!(
            error,
            RuntimeError::PrefillMethodUnavailable {
                requested: PrefillMethod::ChunkedGpu
            }
        ));
        assert_eq!(fingerprint(&mut runtime, &session), before);
        assert_session_metadata_unchanged(&runtime, &session, &before_metadata);
    });

    let mut dense = tests::cpu_toy_runtime();
    dense.backend.enable_prefill_routing_stub();
    let before = dense.backend.memory_accounting().live_bytes;
    let mut session = GenerationSession::new();
    let before_metadata = session_metadata(&session);
    let error = dense
        .begin_prefill_with_method(
            &mut session,
            &[1, 7, 3],
            options(1),
            PrefillMethod::TiledCublasLtFp16,
        )
        .unwrap_err();
    assert!(matches!(
        error,
        RuntimeError::PrefillMethodUnavailable {
            requested: PrefillMethod::TiledCublasLtFp16
        }
    ));
    assert!(session.is_empty());
    assert_eq!(dense.backend.memory_accounting().live_bytes, before);
    assert_session_metadata_unchanged(&dense, &session, &before_metadata);
}

#[test]
fn explicit_chunked_prefill_rejects_fallback_before_writing() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        runtime.backend.enable_prefill_routing_stub();
        let mut session = fixture_session(&mut runtime, &[1, 7]);
        let before = fingerprint(&mut runtime, &session);
        let before_metadata = session_metadata(&session);
        let mut q8 = options(1);
        q8.kv_cache_dtype = KvCacheDtype::Q8;
        let error = runtime
            .begin_prefill_with_method(&mut session, &[1, 7, 3], q8, PrefillMethod::ChunkedGpu)
            .unwrap_err();
        assert!(matches!(
            error,
            RuntimeError::PrefillMethodUnavailable {
                requested: PrefillMethod::ChunkedGpu
            }
        ));
        assert_eq!(fingerprint(&mut runtime, &session), before);
        assert_session_metadata_unchanged(&runtime, &session, &before_metadata);
        let error = runtime
            .begin_prefill_with_method(
                &mut session,
                &[1, 7, 3],
                options(1),
                PrefillMethod::ChunkedGpu,
            )
            .unwrap_err();
        assert!(matches!(
            error,
            RuntimeError::PrefillMethodUnavailable {
                requested: PrefillMethod::ChunkedGpu
            }
        ));
        assert_eq!(fingerprint(&mut runtime, &session), before);
        assert_session_metadata_unchanged(&runtime, &session, &before_metadata);
    });
}

#[test]
fn bounded_hybrid_prefill_matches_complete_prompt_state() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let prompt = [1, 7, 3, 9, 4];
        let expected = fixture_session(&mut runtime, &prompt);
        let mut session = GenerationSession::new();
        let pending = runtime
            .begin_prefill(&mut session, &prompt, options(3))
            .unwrap();
        assert!(session.is_empty());
        assert_eq!(pending.remaining_tokens(), prompt.len());
        let PrefillProgress::Pending(pending) = runtime
            .advance_prefill(pending, NonZeroUsize::new(2).unwrap(), || false)
            .unwrap()
        else {
            panic!("two-token quantum remains pending");
        };
        assert_eq!(pending.processed_tokens(), 2);
        assert_eq!(pending.remaining_tokens(), 3);
        let PrefillProgress::Ready(ready) = runtime
            .advance_prefill(pending, NonZeroUsize::new(3).unwrap(), || false)
            .unwrap()
        else {
            panic!("complete prompt is ready");
        };
        assert_eq!(ready.processed_tokens(), prompt.len());
        runtime.finish_prefill(ready, &mut session).unwrap();
        assert_eq!(session.evaluated_tokens(), prompt);
        assert_eq!(
            fingerprint(&mut runtime, &session),
            fingerprint(&mut runtime, &expected)
        );
        assert_eq!(runtime.prefill_method(), PrefillMethod::SequentialDecode);
    });
}

#[test]
fn fully_reused_hybrid_prefill_reports_reused_in_pending_and_ready() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let prompt = [1, 7, 3, 9];
        let mut session = fixture_session(&mut runtime, &prompt);
        let expected = fingerprint(&mut runtime, &session);
        runtime.backend.enable_prefill_routing_stub();
        for requested in [None, Some(PrefillMethod::SequentialDecode)] {
            let pending = match requested {
                Some(method) => {
                    runtime.begin_prefill_with_method(&mut session, &prompt, options(1), method)
                }
                None => runtime.begin_prefill(&mut session, &prompt, options(1)),
            }
            .unwrap();
            assert_eq!(pending.prefill_method(), PrefillMethod::Reused);
            assert_eq!(pending.requested_method(), requested);
            assert_eq!(pending.processed_tokens(), 0);
            assert_eq!(pending.remaining_tokens(), 0);
            let PrefillProgress::Ready(ready) = runtime
                .advance_prefill(pending, NonZeroUsize::MIN, || false)
                .unwrap()
            else {
                panic!("fully reused prompt is ready");
            };
            assert_eq!(ready.prefill_method(), PrefillMethod::Reused);
            assert_eq!(ready.requested_method(), requested);
            assert_eq!(ready.processed_tokens(), 0);
            runtime.finish_prefill(ready, &mut session).unwrap();
            assert_eq!(fingerprint(&mut runtime, &session), expected);
        }
    });
}

#[test]
fn hybrid_prefill_quantum_reuses_only_complete_prefixes() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut session = fixture_session(&mut runtime, &[1, 7]);
        let ready = ready_prefill(&mut runtime, &mut session, &[1, 7, 3, 9]);
        assert_eq!(ready.processed_tokens(), 2);
        assert_eq!(ready.reuse_class(), SessionReuseClass::AppendOnly);
        runtime.finish_prefill(ready, &mut session).unwrap();
        assert_eq!(session.last_replay.reused_tokens, 2);
        let expected = fixture_session(&mut runtime, &[1, 7, 3, 9]);
        assert_eq!(
            fingerprint(&mut runtime, &session),
            fingerprint(&mut runtime, &expected)
        );
        let ready = ready_prefill(&mut runtime, &mut session, &[1, 7, 3, 9]);
        assert_eq!(ready.processed_tokens(), 0);
        runtime.finish_prefill(ready, &mut session).unwrap();
        assert_eq!(
            session.last_replay.reuse_class,
            SessionReuseClass::ExactRepeat
        );
        assert_eq!(session.last_replay.reused_tokens, 4);
    });
}

#[test]
fn restored_hybrid_prefill_replays_all_layers_before_continuation() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let source = fixture_session(&mut runtime, &[1, 7]);
        let mut session = GenerationSession::new();
        session.restore(source.checkpoint());
        let ready = ready_prefill(&mut runtime, &mut session, &[1, 7, 3, 9]);
        assert_eq!(ready.processed_tokens(), 4);
        assert_eq!(ready.reuse_class(), SessionReuseClass::RestoreReplay);
        runtime.finish_prefill(ready, &mut session).unwrap();
        assert_eq!(session.last_replay.replayed_tokens, 2);
        assert_eq!(session.last_replay.computed_tokens, 2);
        let expected = fixture_session(&mut runtime, &[1, 7, 3, 9]);
        assert_eq!(
            fingerprint(&mut runtime, &session),
            fingerprint(&mut runtime, &expected)
        );
    });
}

#[test]
fn cancelled_hybrid_prefill_drops_every_partial_layer() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let live = runtime.backend.memory_accounting().live_bytes;
        let host = runtime.staging.snapshot().live_bytes;
        let mut session = GenerationSession::new();
        let pending = runtime
            .begin_prefill(&mut session, &[1, 7, 3], options(3))
            .unwrap();
        let PrefillProgress::Pending(pending) = runtime
            .advance_prefill(pending, NonZeroUsize::MIN, || false)
            .unwrap()
        else {
            panic!("one-token quantum remains pending");
        };
        let PrefillProgress::Cancelled(cancelled) = runtime
            .advance_prefill(pending, NonZeroUsize::MIN, || true)
            .unwrap()
        else {
            panic!("prefill is cancelled");
        };
        assert_eq!(cancelled.processed_tokens(), 1);
        assert!(session.is_empty());
        assert_eq!(runtime.backend.memory_accounting().live_bytes, live);
        assert_eq!(runtime.staging.snapshot().live_bytes, host);
    });
}

#[test]
fn failed_hybrid_prefill_quantum_drops_every_partial_layer() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let live = runtime.backend.memory_accounting().live_bytes;
        let host = runtime.staging.snapshot().live_bytes;
        let mut session = GenerationSession::new();
        let pending = runtime
            .begin_prefill(&mut session, &[1, 7, 3], options(3))
            .unwrap();
        let PrefillProgress::Pending(pending) = runtime
            .advance_prefill(pending, NonZeroUsize::MIN, || false)
            .unwrap()
        else {
            panic!("one-token quantum remains pending");
        };
        let admitted = runtime.backend.memory_accounting().live_bytes + 4;
        runtime
            .backend
            .set_memory_budget(MemoryBudget::limited(admitted).unwrap())
            .unwrap();
        let error = runtime
            .advance_prefill(pending, NonZeroUsize::MIN, || false)
            .unwrap_err();
        runtime
            .backend
            .set_memory_budget(MemoryBudget::Unlimited)
            .unwrap();
        assert_eq!(
            error.session_failure_effect(),
            Some(SessionFailureEffect::Quarantine)
        );
        assert!(session.is_empty());
        assert_eq!(runtime.backend.memory_accounting().live_bytes, live);
        assert_eq!(runtime.staging.snapshot().live_bytes, host);
    });
}

#[test]
fn hybrid_prefill_admission_failure_preserves_the_source() {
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
            .begin_prefill(&mut source, &[1, 7, 3], options(3))
            .unwrap_err();
        assert_eq!(
            error.session_failure_effect(),
            Some(SessionFailureEffect::Unchanged)
        );
        assert_eq!(fingerprint(&mut runtime, &source), before);
    });
}

#[test]
fn ready_hybrid_prefill_rejects_another_model_owner() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut other = fixture_runtime(gguf);
        different_weights(&mut other);
        let ready = ready_prefill(&mut runtime, &mut GenerationSession::new(), &[1, 7]);
        let live = other.backend.memory_accounting().live_bytes;
        let mut session = GenerationSession::new();
        assert!(matches!(
            other.finish_prefill(ready, &mut session),
            Err(RuntimeError::SessionModelIdentityMismatch)
        ));
        assert!(session.is_empty());
        assert_eq!(other.backend.memory_accounting().live_bytes, live);
    });
}
