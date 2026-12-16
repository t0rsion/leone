use super::*;

#[test]
fn hybrid_request_past_the_sequence_context_limit_fails_typed() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let model_context = runtime.model.config.context_length;
        assert!(matches!(
            runtime.set_sequence_context_limit(NonZeroUsize::new(model_context + 1).unwrap()),
            Err(RuntimeError::ContextCapacity { .. })
        ));
        runtime
            .set_sequence_context_limit(NonZeroUsize::new(8).unwrap())
            .unwrap();
        let prompt = [1, 7, 3, 5, 2, 4];
        let mut session = GenerationSession::new();
        let Err(RuntimeError::SessionFailure { effect, source }) =
            runtime.begin_prefill(&mut session, &prompt, options(4))
        else {
            panic!("a request past the limit must fail typed");
        };
        assert_eq!(effect, SessionFailureEffect::Unchanged);
        assert!(matches!(
            *source,
            RuntimeError::ContextCapacity {
                requested: 9,
                capacity: 8,
            }
        ));
        let pending = runtime
            .begin_prefill(&mut session, &prompt, options(3))
            .unwrap();
        drop(pending);
    });
}

#[test]
fn hybrid_kv_capacity_follows_the_sequence_context_limit_through_hibernation() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        assert!(runtime.model.config.context_length > 16);
        runtime
            .set_sequence_context_limit(NonZeroUsize::new(16).unwrap())
            .unwrap();
        let kv_capacity = |session: &GenerationSession<CpuBackend>| {
            session
                .state
                .as_ref()
                .expect("live state")
                .attention()
                .shape
                .max_context()
        };
        let mut session = GenerationSession::new();
        runtime
            .generate_session_tokens(&mut session, &[1, 7, 3], options(2), |_| Ok(()), || false)
            .unwrap();
        assert_eq!(kv_capacity(&session), 16);
        let snapshot = runtime.hibernate_session(&mut session).unwrap();
        assert_eq!(snapshot.record.context_tokens, 16);
        let restored = runtime.wake_session(&snapshot).unwrap();
        assert_eq!(kv_capacity(&restored), 16);
    });
}

#[test]
fn hybrid_request_workspace_rows_follow_the_prefill_chunk_and_context_limit() {
    with_fixture(|gguf| {
        let request_bytes = |limit: usize, chunk: usize| {
            let mut runtime = fixture_runtime(gguf);
            runtime.backend.enable_prefill_routing_stub();
            runtime
                .set_sequence_context_limit(NonZeroUsize::new(limit).unwrap())
                .unwrap();
            runtime
                .reserve_request_workspaces(NonZeroUsize::MIN, NonZeroUsize::new(chunk).unwrap())
                .unwrap()
                .request
                .fixed_bytes
        };
        let model_context = fixture_runtime(gguf).model.config.context_length;
        assert!(model_context > 16);
        let at_model_context = request_bytes(model_context, 4096);
        let at_limit = request_bytes(16, 4096);
        assert!(at_limit < at_model_context);
        assert_eq!(request_bytes(16, 16), at_limit);
        assert!(request_bytes(16, 4) < at_limit);
    });
}

#[test]
fn cold_hybrid_request_resets_the_replay_prefill_boundary() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut session = GenerationSession::new();
        generate(&mut runtime, &mut session, &[1, 7], 3);
        assert_eq!(session.checkpoint().prefill_boundary(), 2);
        let rewrite = [9, 2, 4, 6, 5];
        generate(&mut runtime, &mut session, &rewrite, 1);
        assert_eq!(session.last_replay().reuse_class, SessionReuseClass::Cold);
        assert_eq!(session.checkpoint().prefill_boundary(), rewrite.len());
    });
}

#[test]
fn restored_hybrid_branch_resets_the_replay_prefill_boundary() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut live = GenerationSession::new();
        generate(&mut runtime, &mut live, &[1, 7], 3);
        let checkpoint = live.checkpoint();
        assert_eq!(checkpoint.prefill_boundary(), 2);
        for keep in [1, 3] {
            let evaluated = checkpoint.evaluated_tokens();
            let other = if evaluated[keep] == 2 { 3 } else { 2 };
            let mut branch = evaluated[..keep].to_vec();
            branch.extend_from_slice(&[other, 9, 4]);
            let mut restored = GenerationSession::new();
            restored.restore(checkpoint.clone());
            generate(&mut runtime, &mut restored, &branch, 1);
            assert_eq!(
                restored.last_replay().reuse_class,
                SessionReuseClass::RestoreReplay
            );
            assert_eq!(restored.checkpoint().prefill_boundary(), branch.len());
        }
    });
}
