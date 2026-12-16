use super::*;
use crate::runtime::{DecodeExecution, GenerationSession, Runtime, SessionFailureEffect};
use crate::{Backend, BufferLayout, KvCacheDtype};
use crate::{CpuBackend, OutputConstraint, Tokenizer};
use leone_gguf::{MetadataArray, MetadataValue};
use std::collections::BTreeMap;

fn json_runtime(runtime: &mut Runtime<CpuBackend>) {
    let vocabulary = runtime.vocab_size();
    let mut tokens = vec!["a".to_owned(); vocabulary];
    for (index, token) in ["{", "}", "Ġ"].into_iter().enumerate() {
        tokens[index] = token.to_owned();
    }
    let metadata = BTreeMap::from([
        (
            "tokenizer.ggml.model".into(),
            MetadataValue::String("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".into(),
            MetadataValue::String("qwen2".into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            MetadataValue::Array(MetadataArray::String(tokens)),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            MetadataValue::Array(MetadataArray::Int32(vec![1; vocabulary])),
        ),
        (
            "tokenizer.ggml.merges".into(),
            MetadataValue::Array(MetadataArray::String(Vec::new())),
        ),
    ]);
    runtime.model.tokenizer = Tokenizer::from_metadata(&metadata).unwrap();
    runtime.model.weights.output_norm = runtime
        .backend
        .allocate(BufferLayout::f32(runtime.model.config.n_embd).unwrap())
        .unwrap();
}

fn options(tokens: usize) -> GenerateOptions {
    GenerateOptions {
        output_constraint: Some(OutputConstraint::JsonObject),
        decode_execution: DecodeExecution::Eager,
        kv_cache_dtype: KvCacheDtype::F32,
        ..GenerateOptions::greedy(tokens)
    }
}

fn quantum(
    runtime: &mut Runtime<CpuBackend>,
    session: &mut GenerationSession<CpuBackend>,
    transcript: &[u32],
    context: &GenerationOutputContext,
    tokens: usize,
) -> Vec<u32> {
    runtime
        .generate_session_tokens_with_output_context(
            session,
            transcript,
            options(tokens),
            context,
            |_| Ok(()),
            || false,
            || false,
        )
        .unwrap()
        .tokens
}

fn assert_split_json(runtime: &mut Runtime<CpuBackend>) {
    json_runtime(runtime);
    let context = GenerationOutputContext::new(1, Some(OutputConstraint::JsonObject));
    let mut uninterrupted = GenerationSession::new();
    let expected = quantum(runtime, &mut uninterrupted, &[3], &context, 8);
    assert_eq!(expected, [0, 1, 2, 2, 2, 2, 2, 2]);
    let mut split = GenerationSession::new();
    let mut transcript = vec![3];
    let first = quantum(runtime, &mut split, &transcript, &context, 4);
    transcript.extend(first);
    let second = quantum(runtime, &mut split, &transcript, &context, 4);
    transcript.extend(second);
    assert_eq!(&transcript[1..], expected);
    let text = runtime.model.tokenizer.decode(&transcript[1..]).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&text).unwrap(),
        serde_json::json!({})
    );
    let fresh = GenerationOutputContext::new(transcript.len(), Some(OutputConstraint::JsonObject));
    assert_eq!(
        quantum(runtime, &mut split, &transcript, &fresh, 8),
        expected
    );
}

#[test]
fn dense_output_context_preserves_json_across_quanta() {
    assert_split_json(&mut super::super::tests::cpu_toy_runtime());
}

#[test]
fn hybrid_output_context_preserves_json_across_quanta() {
    crate::model::hybrid_forward::tests::with_fixture(|gguf| {
        assert_split_json(&mut super::super::hybrid_session_tests::fixture_runtime(
            gguf,
        ));
    });
}

#[test]
fn hybrid_json_snapshots_precede_penalties_and_masking() {
    crate::model::hybrid_forward::tests::with_fixture(|gguf| {
        let mut runtime = super::super::hybrid_session_tests::fixture_runtime(gguf);
        json_runtime(&mut runtime);
        let mut options = options(3);
        options.penalties.presence = 1.0;
        options.logit_capture = crate::LogitCapture::Top(1.try_into().unwrap());
        let result = runtime
            .generate_session_tokens(
                &mut GenerationSession::new(),
                &[0],
                options,
                |_| Ok(()),
                || false,
            )
            .unwrap();
        // Token 0 is the opening brace. Its presence penalty puts a space first.
        assert_eq!(result.tokens, [2, 0, 1]);
        assert_eq!(result.logits.len(), 3);
        for (index, row) in result.logits.iter().enumerate() {
            assert_eq!(row.input_position, index);
            assert_eq!(row.sampled_token, result.tokens[index]);
            assert_eq!(
                row.top,
                [crate::Logit {
                    token: 0,
                    value: 0.0
                }]
            );
        }
    });
}

#[test]
fn logit_replay_validates_the_row_and_prompt_before_applying_a_mask() {
    let mut runtime = super::super::tests::cpu_toy_runtime();
    json_runtime(&mut runtime);
    let width = runtime.vocab_size();
    let replay = |logits: &mut [f32], transcript: &[u32], start| {
        runtime.select_from_logits(
            logits,
            transcript,
            GenerationOutputContext::new(start, Some(OutputConstraint::JsonObject)),
            &crate::Sampler::greedy(),
            crate::SamplerRng::new(0),
            None,
        )
    };
    let mut row = vec![0.0; width];
    assert!(replay(&mut row[..width - 1], &[3], 1).is_err());
    assert!(matches!(
        replay(&mut row, &[], 0),
        Err(RuntimeError::EmptyPrompt)
    ));
    assert!(matches!(
        replay(&mut row, &[3], 2),
        Err(RuntimeError::OutputContextMismatch)
    ));
    assert!(matches!(
        replay(&mut row, &[u32::MAX], 1),
        Err(RuntimeError::EvalTokenOutOfRange { .. })
    ));
    assert!(replay(&mut row, &[3, 1], 1).is_err());
    assert_eq!(row, vec![0.0; width]);
    assert_eq!(replay(&mut row, &[3, 0], 1).unwrap(), 1);
    row.fill(0.0);
    assert_eq!(replay(&mut row, &[3, 0], 2).unwrap(), 0);
}

#[test]
fn mismatched_output_context_preserves_the_session() {
    let mut runtime = super::super::tests::cpu_toy_runtime();
    json_runtime(&mut runtime);
    for context in [
        GenerationOutputContext::new(1, None),
        GenerationOutputContext::new(2, Some(OutputConstraint::JsonObject)),
    ] {
        let mut session = GenerationSession::new();
        let before = runtime.backend.memory_accounting().live_bytes;
        let error = runtime
            .generate_session_tokens_with_output_context(
                &mut session,
                &[3],
                options(4),
                &context,
                |_| panic!("context failure emitted a token"),
                || false,
                || false,
            )
            .unwrap_err();
        assert_eq!(
            error.session_failure_effect(),
            Some(SessionFailureEffect::Unchanged)
        );
        assert!(error.to_string().contains("output context"));
        assert!(session.is_empty());
        assert_eq!(runtime.backend.memory_accounting().live_bytes, before);
    }
}

#[test]
fn output_context_reserves_grammar_before_model_state() {
    let mut runtime = super::super::tests::cpu_toy_runtime();
    json_runtime(&mut runtime);
    let before = runtime.staging.snapshot();
    runtime
        .staging
        .set_budget(
            crate::MemoryBudget::limited(before.live_bytes + before.reserved_bytes + 1).unwrap(),
        )
        .unwrap();
    let mut session = GenerationSession::new();
    let context = GenerationOutputContext::new(1, Some(OutputConstraint::JsonObject));
    let device_bytes = runtime.backend.memory_accounting().live_bytes;
    let error = runtime
        .generate_session_tokens_with_output_context(
            &mut session,
            &[3],
            options(4),
            &context,
            |_| panic!("admission failure emitted a token"),
            || false,
            || false,
        )
        .unwrap_err();
    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Unchanged)
    );
    assert!(session.is_empty());
    assert_eq!(runtime.backend.memory_accounting().live_bytes, device_bytes);
    assert_eq!(
        runtime.staging.snapshot().reserved_bytes,
        before.reserved_bytes
    );
}
fn assert_scheduled_json(mut runtime: Runtime<CpuBackend>) {
    use crate::runtime_service::{
        LeoneRuntimeDriver, RuntimeQuantumExecutor, ScheduledGenerationRequest,
    };
    use crate::scheduler::RequestId;
    use crate::service::QuantumExecutor;

    json_runtime(&mut runtime);
    let mut executor = RuntimeQuantumExecutor::new(LeoneRuntimeDriver::new(runtime));
    let request = ScheduledGenerationRequest::new(vec![3], options(8));
    executor.begin(RequestId(1), &request).unwrap();
    executor.begin(RequestId(2), &request).unwrap();
    assert_eq!(
        executor.execute(RequestId(1), 4).unwrap().tokens,
        [0, 1, 2, 2]
    );
    assert_eq!(
        executor.execute(RequestId(2), 4).unwrap().tokens,
        [0, 1, 2, 2]
    );
    assert_eq!(
        executor.execute(RequestId(1), 4).unwrap().tokens,
        [2, 2, 2, 2]
    );
    assert_eq!(
        executor.execute(RequestId(2), 4).unwrap().tokens,
        [2, 2, 2, 2]
    );
}

#[test]
fn scheduled_dense_requests_keep_independent_json_boundaries() {
    assert_scheduled_json(super::super::tests::cpu_toy_runtime());
}

#[test]
fn scheduled_hybrid_requests_keep_independent_json_boundaries() {
    crate::model::hybrid_forward::tests::with_fixture(|gguf| {
        assert_scheduled_json(super::super::hybrid_session_tests::fixture_runtime(gguf));
    });
}
