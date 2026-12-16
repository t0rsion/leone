use super::*;

fn routing_runtime() -> Runtime<crate::CpuBackend> {
    let mut runtime = super::tests::cpu_toy_runtime();
    runtime.backend.enable_prefill_routing_stub();
    assert!(runtime.backend.decode_equivalent_prefill_supported());
    assert_eq!(runtime.backend.prefill_method(), PrefillMethod::ChunkedGpu);
    runtime
}

fn prepare_generation(
    dtype: KvCacheDtype,
    prefill_tokens: usize,
    context_tokens: usize,
    reused_tokens: usize,
) -> PreparedPrefill<crate::CpuBackend> {
    let mut runtime = routing_runtime();
    let mut options = GenerateOptions::greedy(1);
    options.prefill_chunk_tokens = 2;
    options.kv_cache_dtype = dtype;
    runtime
        .prepare_generation_prefill(prefill_tokens, context_tokens, &options, reused_tokens)
        .expect("routing stub prepares prefill")
}

fn prepared_numerics(prepared: &PreparedPrefill<crate::CpuBackend>) -> Option<PrefillNumerics> {
    match prepared {
        PreparedPrefill::Chunked { plan, .. } => Some(plan.numerics()),
        PreparedPrefill::Reused | PreparedPrefill::Sequential => None,
    }
}

#[test]
fn generation_prefill_selects_by_capability_and_kv_dtype() {
    assert_eq!(
        prepared_numerics(&prepare_generation(KvCacheDtype::F16, 4, 4, 0)),
        Some(PrefillNumerics::BackendPreferred)
    );
    assert_eq!(
        prepared_numerics(&prepare_generation(KvCacheDtype::F32, 4, 4, 0)),
        Some(PrefillNumerics::BackendPreferred)
    );
    assert!(matches!(
        prepare_generation(KvCacheDtype::Q8, 4, 4, 0),
        PreparedPrefill::Sequential
    ));

    assert_eq!(
        prepared_numerics(&prepare_generation(KvCacheDtype::F16, 2, 4, 2)),
        Some(PrefillNumerics::DecodeEquivalent)
    );
    assert!(matches!(
        prepare_generation(KvCacheDtype::F32, 2, 4, 2),
        PreparedPrefill::Sequential
    ));
    assert!(matches!(
        prepare_generation(KvCacheDtype::Q8, 2, 4, 2),
        PreparedPrefill::Sequential
    ));

    let reused = prepare_generation(KvCacheDtype::F16, 0, 4, 4);
    assert!(matches!(reused, PreparedPrefill::Reused));
}

#[test]
fn bounded_dense_replay_spends_only_the_remaining_budget_on_continuation() {
    let mut runtime = super::tests::cycle_runtime();
    runtime.backend.enable_prefill_routing_stub();
    let prompt = [0, 1, 2, 3, 0, 1, 2];
    let checkpoint = GenerationCheckpoint::from_parts(prompt.to_vec(), 4, Vec::new(), None);
    let options = GenerateOptions {
        prefill_chunk_tokens: 2,
        ..super::tests::cycle_options(1, false)
    };
    let mut direct = GenerationSession::new();
    direct.restore(checkpoint.clone());
    runtime
        .generate_session_tokens(&mut direct, &prompt, options.clone(), |_| Ok(()), || false)
        .unwrap();
    let mut expected = vec![0.0; runtime.vocab_size()];
    runtime.read_session_logits(&direct, &mut expected).unwrap();

    for continuation in [0, 1] {
        let mut session = GenerationSession::new();
        session.restore(checkpoint.clone());
        let pending = runtime
            .begin_prefill(&mut session, &prompt, options.clone())
            .unwrap();
        assert_eq!(pending.minimum_budget().get(), 2);
        let PrefillProgress::Pending(pending) = runtime
            .advance_prefill(pending, NonZeroUsize::new(2).unwrap(), || false)
            .unwrap()
        else {
            panic!("the first chunk leaves pending prefill");
        };
        assert_eq!(pending.processed_tokens(), 2);
        assert_eq!(pending.minimum_budget().get(), 2);
        runtime.backend.completion_probe = Some(crate::cpu::CompletionProbe::default());
        let PrefillProgress::Pending(pending) = runtime
            .advance_prefill(
                pending,
                NonZeroUsize::new(2 + continuation).unwrap(),
                || false,
            )
            .unwrap()
        else {
            panic!("the replay boundary leaves pending prefill");
        };
        assert_eq!(runtime.backend.completion_probe.take().unwrap().calls, 1);
        assert_eq!(pending.processed_tokens(), 4 + continuation);
        assert_eq!(pending.minimum_budget().get(), 1);
        let remaining = NonZeroUsize::new(pending.remaining_tokens()).unwrap();
        let PrefillProgress::Ready(ready) = runtime
            .advance_prefill(pending, remaining, || false)
            .unwrap()
        else {
            panic!("the remaining budget completes prefill");
        };
        assert_eq!(ready.processed_tokens(), prompt.len());
        runtime.finish_prefill(ready, &mut session).unwrap();
        let mut logits = vec![0.0; runtime.vocab_size()];
        runtime.read_session_logits(&session, &mut logits).unwrap();
        assert_eq!(session.evaluated_tokens(), prompt);
        assert_eq!(logits, expected);
    }
}

#[test]
fn undersized_dense_prefill_budget_keeps_the_chunk_error() {
    let mut runtime = routing_runtime();
    let mut session = GenerationSession::new();
    let options = GenerateOptions {
        prefill_chunk_tokens: 2,
        ..GenerateOptions::greedy(1)
    };
    let pending = runtime
        .begin_prefill(&mut session, &[1, 2, 3], options)
        .unwrap();
    runtime.backend.completion_probe = Some(crate::cpu::CompletionProbe {
        calls: 0,
        fail: true,
    });
    let error = runtime
        .advance_prefill(pending, NonZeroUsize::MIN, || {
            panic!("the first chunk checks its budget before cancellation")
        })
        .unwrap_err();
    assert!(matches!(
        error,
        RuntimeError::SessionFailure {
            effect: SessionFailureEffect::Quarantine,
            source,
        } if matches!(*source, RuntimeError::PrefillBudgetTooSmall { budget: 1, chunk: 2 })
    ));
    assert_eq!(runtime.backend.completion_probe.take().unwrap().calls, 1);
    assert!(session.is_empty());
}
