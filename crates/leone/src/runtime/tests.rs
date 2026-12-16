use super::benchmark::{copy_prefill_kv_values, PrefillKvCopyLayout};
use super::*;
use crate::runtime_service::{
    LeoneRuntimeDriver, RuntimeQuantumExecutor, ScheduledGenerationRequest,
};
use crate::scheduler::{DispatchKind, RequestId, RequestSpec, RequestStatus, SchedulerPolicy};
use crate::service::ScheduledService;

fn kv_test_config() -> crate::ModelConfig {
    crate::ModelConfig {
        architecture: crate::ModelArchitecture::Qwen3,
        n_layer: 2,
        n_head: 4,
        n_head_kv: 2,
        n_embd: 128,
        n_ff: 256,
        head_dim: 32,
        vocab_size: 256,
        context_length: 128,
        rope_theta: 10_000.0,
        rope_frequency_factors: None,
        rms_epsilon: 1e-6,
    }
}

#[test]
fn prefill_plan_defaults_to_backend_preferred_numerics() {
    let plan = PrefillPlan::new(4, 8, 4, 2, 32, 128, 256, 256).expect("prefill plan is valid");
    assert_eq!(plan.numerics(), PrefillNumerics::BackendPreferred);
    assert_eq!(
        plan.with_numerics(PrefillNumerics::DecodeEquivalent)
            .numerics(),
        PrefillNumerics::DecodeEquivalent
    );
}

#[test]
fn unsupported_decode_equivalent_plan_is_rejected_by_cpu_backend() {
    let plan = PrefillPlan::new(4, 8, 4, 2, 32, 128, 256, 256)
        .expect("prefill plan is valid")
        .with_numerics(PrefillNumerics::DecodeEquivalent);
    let mut backend = crate::CpuBackend::new();
    let error = backend
        .prepare_prefill(plan)
        .expect_err("CPU has no decode-equivalent prefill capability");
    assert!(error.to_string().contains("decode-equivalent prefill"));
}

#[test]
fn selected_prefill_method_reports_prepared_modes() {
    let runtime = cpu_toy_runtime();
    assert_eq!(
        runtime.selected_prefill_method(&PreparedPrefill::<crate::CpuBackend>::Reused),
        PrefillMethod::Reused
    );
    assert_eq!(
        runtime.selected_prefill_method(&PreparedPrefill::<crate::CpuBackend>::Sequential),
        PrefillMethod::SequentialDecode
    );
}

#[test]
fn reused_prefill_execution_reports_zero_work() {
    let mut runtime = cpu_toy_runtime();
    let config = runtime.model.config.clone();
    let shape = AttentionShape::new(
        config.n_head,
        config.n_head_kv,
        config.head_dim,
        config.context_length,
    )
    .expect("test attention shape is valid");
    let (mut state, mut activations) = cpu_generation_parts(&mut runtime.backend, &config, 1);
    let mut prepared = PreparedPrefill::Reused;
    let mut cancelled = || false;
    let execution = runtime
        .run_prompt_prefill_bounded(
            &[],
            &mut state,
            &mut activations,
            shape,
            &mut prepared,
            1,
            &mut cancelled,
        )
        .expect("reused prefill completes");
    assert_eq!(execution.processed_tokens, 0);
    assert_eq!(execution.prefill_method, PrefillMethod::Reused);
    assert!(execution.complete);
}

#[test]
fn reused_prefill_method_has_a_stable_name() {
    assert_eq!(PrefillMethod::Reused.name(), "reused");
}

fn cpu_generation_parts(
    backend: &mut crate::CpuBackend,
    config: &crate::ModelConfig,
    tokens: usize,
) -> (KvState<crate::CpuBackend>, Activations<crate::CpuBackend>) {
    let shape = AttentionShape::new(
        config.n_head,
        config.n_head_kv,
        config.head_dim,
        config.context_length,
    )
    .expect("test attention shape is valid");
    let mut state = KvState::new(backend, config.n_layer, shape, KvCacheDtype::F16)
        .expect("test KV state allocates");
    let range = state
        .prepare_append(backend, config.n_layer, tokens, tokens)
        .expect("test KV append allocates");
    state.commit_append(range).expect("test KV append commits");
    let activations = Activations::new(backend, config).expect("test activations allocate");
    (state, activations)
}

pub(super) fn cpu_toy_runtime() -> Runtime<crate::CpuBackend> {
    let config = crate::ModelConfig {
        architecture: crate::ModelArchitecture::Qwen3,
        n_layer: 0,
        n_head: 8,
        n_head_kv: 8,
        n_embd: 256,
        n_ff: 256,
        head_dim: 32,
        vocab_size: 256,
        context_length: 128,
        rope_theta: 10_000.0,
        rope_frequency_factors: None,
        rms_epsilon: 1e-6,
    };
    let metadata =
        BTreeMap::from([
            (
                "tokenizer.ggml.model".to_owned(),
                leone_gguf::MetadataValue::String("gpt2".to_owned()),
            ),
            (
                "tokenizer.ggml.pre".to_owned(),
                leone_gguf::MetadataValue::String("qwen2".to_owned()),
            ),
            (
                "tokenizer.ggml.tokens".to_owned(),
                leone_gguf::MetadataValue::Array(leone_gguf::MetadataArray::String(
                    vec!["a".to_owned(); config.vocab_size],
                )),
            ),
            (
                "tokenizer.ggml.token_type".to_owned(),
                leone_gguf::MetadataValue::Array(leone_gguf::MetadataArray::Int32(
                    vec![1; config.vocab_size],
                )),
            ),
            (
                "tokenizer.ggml.merges".to_owned(),
                leone_gguf::MetadataValue::Array(leone_gguf::MetadataArray::String(Vec::new())),
            ),
        ]);
    let tokenizer =
        crate::Tokenizer::from_metadata(&metadata).expect("toy tokenizer metadata is valid");
    let mut backend = crate::CpuBackend::new();
    let embedding_shape =
        crate::QuantMatrix::new(config.vocab_size, config.n_embd, crate::QuantFormat::Q4K)
            .expect("toy embedding shape is valid");
    let embedding = backend
        .allocate(
            embedding_shape
                .layout()
                .expect("toy embedding layout is valid"),
        )
        .expect("toy embedding allocates");
    let output_norm = backend
        .allocate(crate::BufferLayout::f32(config.n_embd).expect("toy norm layout is valid"))
        .expect("toy output norm allocates");
    let weights = crate::model::ModelWeights {
        token_embedding: crate::model::QuantWeight {
            buffer: embedding,
            shape: embedding_shape,
        },
        output_norm,
        output: crate::model::OutputWeight::Tied,
        layers: crate::model::LayerSet::Dense(crate::model::StagedVec::empty()),
    };
    let model = crate::LoadedModel::from_test_parts(config, tokenizer, weights);
    Runtime::from_model(backend, model)
}

use crate::test_support::cpu_fixture as cpu_fixture_support;

fn assert_model_configured(runtime: &Runtime<crate::CpuBackend>) {
    let allocations = runtime.backend.memory_accounting().allocations;
    assert!(allocations > 0);
    assert_eq!(
        runtime.backend.model_configuration_calls,
        [(runtime.model.config.architecture, allocations)]
    );
}

#[test]
fn from_model_configures_model_once_after_weights() {
    assert_model_configured(&cpu_toy_runtime());
    crate::model::hybrid_forward::tests::with_fixture(|gguf| {
        assert_model_configured(&super::hybrid_session_tests::fixture_runtime(gguf));
    });
}

#[test]
fn load_configures_model_once_after_weights() {
    let hybrid =
        include_str!("../../../../research/oracle/fixtures/qwen35-head256-four-layer-gguf.hex")
            .trim()
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect();
    let path =
        std::env::temp_dir().join(format!("leone-configure-model-{}.gguf", std::process::id()));
    for bytes in [cpu_fixture_support::bytes(), hybrid] {
        std::fs::write(&path, bytes).unwrap();
        let runtime = Runtime::load(crate::CpuBackend::new(), &path).unwrap();
        assert_model_configured(&runtime);
        drop(runtime);
        std::fs::remove_file(&path).unwrap();
    }
}

fn cycle_weights(output: bool) -> Vec<u8> {
    let mut bytes = vec![0; 256 * 144];
    for row in 0..4 {
        let block = &mut bytes[row * 144..(row + 1) * 144];
        block[0..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        block[4] = 1;
        let column = if output { (row + 3) % 4 } else { row };
        block[16 + column] = 1;
    }
    bytes
}

pub(super) fn cycle_runtime() -> Runtime<crate::CpuBackend> {
    let mut runtime = cpu_toy_runtime();
    runtime.backend.set_test_batch_size(2);
    let shape = runtime.model.weights.token_embedding.shape;
    let layout = shape.layout().expect("cycle weight layout is valid");
    runtime.model.weights.token_embedding.buffer = runtime
        .backend
        .upload(layout, &cycle_weights(false))
        .expect("cycle embedding uploads");
    let output = runtime
        .backend
        .upload(layout, &cycle_weights(true))
        .expect("cycle output uploads");
    runtime.model.weights.output = OutputWeight::Separate(crate::model::QuantWeight {
        buffer: output,
        shape,
    });
    let norm = [1.0_f32; 256]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    runtime.model.weights.output_norm = runtime
        .backend
        .upload(
            BufferLayout::f32(256).expect("cycle norm layout is valid"),
            &norm,
        )
        .expect("cycle norm uploads");
    runtime
}

fn graph_runtime_with_session() -> (
    Runtime<crate::CpuBackend>,
    GenerationSession<crate::CpuBackend>,
) {
    let mut runtime = cycle_runtime();
    runtime.backend.graph_capture = true;
    runtime.backend.preflight_probe = Some(crate::cpu::PreflightProbe::default());
    let mut session = GenerationSession::new();
    runtime
        .generate_session_tokens(
            &mut session,
            &[0, 1, 2, 3],
            GenerateOptions::greedy(2),
            |_| Ok(()),
            || false,
        )
        .expect("graph-backed generation succeeds");
    (runtime, session)
}

fn install_charged_graph_buffer(runtime: &mut Runtime<crate::CpuBackend>) {
    let graph_buffer = runtime
        .backend
        .allocate_classified(
            BufferLayout::u32(256 * 1024).expect("graph buffer layout is valid"),
            MemoryClass::GraphBuffer,
        )
        .expect("test graph buffer allocates");
    runtime
        .backend
        .preflight_probe
        .as_mut()
        .expect("graph probe")
        .graph_buffer = Some(graph_buffer);
}

pub(super) fn cycle_options(max_tokens: usize, speculative: bool) -> GenerateOptions {
    let speculation = if speculative {
        Speculation::Suffix(
            SuffixDrafter::new(
                NonZeroUsize::new(1).unwrap(),
                NonZeroUsize::new(1).unwrap(),
                NonZeroUsize::new(3).unwrap(),
            )
            .unwrap(),
        )
    } else {
        Speculation::Disabled
    };
    GenerateOptions {
        decode_execution: DecodeExecution::Eager,
        speculation,
        ..GenerateOptions::greedy(max_tokens)
    }
}

fn finish_cpu_prefill(
    runtime: &mut Runtime<crate::CpuBackend>,
    session: &mut GenerationSession<crate::CpuBackend>,
    prompt: &[u32],
    options: GenerateOptions,
) {
    let mut pending = runtime
        .begin_prefill(session, prompt, options)
        .expect("CPU prefill starts");
    loop {
        let budget = pending.minimum_budget();
        pending = match runtime
            .advance_prefill(pending, budget, || false)
            .expect("CPU prefill advances")
        {
            PrefillProgress::Pending(next) => next,
            PrefillProgress::Ready(ready) => {
                runtime
                    .finish_prefill(ready, session)
                    .expect("CPU prefill commits");
                return;
            }
            PrefillProgress::Cancelled(_) => panic!("CPU prefill was cancelled"),
        };
    }
}

fn cpu_service_policy() -> SchedulerPolicy {
    SchedulerPolicy {
        max_active_requests: 2,
        max_queued_requests: 2,
        max_batch_requests: 2,
        max_reserved_kv_bytes: 1 << 20,
        kv_bytes_per_token: 8,
        session_state_bytes: 0,
        request_memory: Default::default(),
        kv_page_tokens: 16,
        max_prompt_tokens: 64,
        max_output_tokens: 64,
        service_quantum_tokens: 2,
        prefill_chunk_tokens: 4,
        urgent_window_ns: 0,
        max_prefix_credit_tokens: 64,
    }
}

fn set_cycle_eos(runtime: &mut Runtime<crate::CpuBackend>, eos: u32) {
    let metadata = BTreeMap::from([
        (
            "tokenizer.ggml.model".to_owned(),
            leone_gguf::MetadataValue::String("gpt2".to_owned()),
        ),
        (
            "tokenizer.ggml.pre".to_owned(),
            leone_gguf::MetadataValue::String("qwen2".to_owned()),
        ),
        (
            "tokenizer.ggml.tokens".to_owned(),
            leone_gguf::MetadataValue::Array(leone_gguf::MetadataArray::String(vec![
                "a".to_owned();
                256
            ])),
        ),
        (
            "tokenizer.ggml.token_type".to_owned(),
            leone_gguf::MetadataValue::Array(leone_gguf::MetadataArray::Int32(vec![1; 256])),
        ),
        (
            "tokenizer.ggml.merges".to_owned(),
            leone_gguf::MetadataValue::Array(leone_gguf::MetadataArray::String(Vec::new())),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_owned(),
            leone_gguf::MetadataValue::Uint32(eos),
        ),
    ]);
    runtime.model.tokenizer =
        crate::Tokenizer::from_metadata(&metadata).expect("cycle tokenizer metadata is valid");
    runtime
        .model
        .set_test_stop_tokens(StopTokenSet::Single(eos));
}

fn assert_cycle_continuation(
    runtime: &mut Runtime<crate::CpuBackend>,
    session: &mut GenerationSession<crate::CpuBackend>,
) {
    super::diagnostics_tests::assert_cycle_row(runtime, session);
    let prefix = session.evaluated_tokens.clone();
    assert_eq!(
        session.dense_state().expect("state is retained").position,
        prefix.len()
    );
    let expected = (prefix.last().expect("prefix is nonempty") + 1) % 4;
    let result = runtime
        .generate_session_tokens(
            session,
            &prefix,
            cycle_options(1, false),
            |_| Ok(()),
            || false,
        )
        .expect("exact continuation succeeds");
    assert_eq!(result.tokens, [expected]);
}

fn correctable_options(max_tokens: usize) -> GenerateOptions {
    GenerateOptions {
        decode_execution: DecodeExecution::Eager,
        speculation: Speculation::Correctable(
            CorrectableDrafter::new(256, NonZeroUsize::new(3).unwrap()).unwrap(),
        ),
        ..GenerateOptions::greedy(max_tokens)
    }
}

#[test]
fn top_logits_use_lowest_token_on_a_tie() {
    assert_eq!(
        top_logits(&[f32::NAN, 4.0, 3.0, 4.0], 3).unwrap(),
        [
            Logit {
                token: 1,
                value: 4.0
            },
            Logit {
                token: 3,
                value: 4.0
            },
            Logit {
                token: 2,
                value: 3.0
            }
        ]
    );
}

#[test]
fn top_logits_match_full_sort_by_id_and_bits() {
    use rand::{rngs::SmallRng, Rng, SeedableRng};

    let mut rng = SmallRng::seed_from_u64(927);
    let edges = [
        f32::NAN,
        f32::NEG_INFINITY,
        -0.0,
        0.0,
        1.0,
        1.0,
        f32::INFINITY,
    ];
    for row in [
        Vec::new(),
        vec![f32::NAN; 19],
        edges.repeat(17),
        (0..255).map(|i| i as f32).collect(),
        (0..255).rev().map(|i| i as f32).collect(),
        (0..256).map(|_| f32::from_bits(rng.random())).collect(),
    ] {
        let mut expected: Vec<_> = row
            .iter()
            .enumerate()
            .filter(|(_, value)| !value.is_nan())
            .map(|(id, value)| (id as u32, value.to_bits()))
            .collect();
        // Stable sorting preserves input token order on ties.
        expected.sort_by(|a, b| f32::from_bits(b.1).total_cmp(&f32::from_bits(a.1)));
        for count in (0..=row.len() + 1).chain([usize::MAX]) {
            let actual: Vec<_> = top_logits(&row, count)
                .unwrap()
                .iter()
                .map(|logit| (logit.token, logit.value.to_bits()))
                .collect();
            assert_eq!(actual, expected[..count.min(expected.len())], "k={count}");
        }
    }
}

#[test]
fn invalid_device_argmax_returns_sampler_error_before_capture() {
    let mut runtime = cpu_toy_runtime();
    let mut activations = Activations::new(&mut runtime.backend, &runtime.model.config).unwrap();
    for (value, capture) in [
        (f32::NAN, LogitCapture::Disabled),
        (
            f32::INFINITY,
            LogitCapture::Top(NonZeroUsize::new(2).unwrap()),
        ),
        (f32::NEG_INFINITY, LogitCapture::Disabled),
    ] {
        let bytes: Vec<_> = vec![value; runtime.vocab_size()]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        activations.logits = runtime
            .backend
            .upload(BufferLayout::f32(runtime.vocab_size()).unwrap(), &bytes)
            .unwrap();
        runtime.enqueue_sample(&mut activations).unwrap();
        let mut snapshots = Vec::new();
        assert!(matches!(
            runtime.read_sample(&mut activations, capture, &mut snapshots, 0),
            Err(RuntimeError::Sampler(crate::SamplerError::AllNaN))
        ));
        assert!(snapshots.is_empty());
    }
}

#[test]
fn device_argmax_skips_infinities_and_preserves_the_first_finite_tie() {
    let mut runtime = cpu_toy_runtime();
    let mut activations = Activations::new(&mut runtime.backend, &runtime.model.config).unwrap();
    let mut values = vec![f32::NEG_INFINITY; runtime.vocab_size()];
    values[..4].copy_from_slice(&[f32::NAN, f32::INFINITY, -0.0, 0.0]);
    let bytes: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
    activations.logits = runtime
        .backend
        .upload(BufferLayout::f32(runtime.vocab_size()).unwrap(), &bytes)
        .unwrap();
    runtime.enqueue_sample(&mut activations).unwrap();
    assert_eq!(runtime.read_sample_token(&activations).unwrap(), 2);
}

#[test]
fn zero_decode_work_has_an_explicit_unavailable_rate() {
    let stats = GenerationStats {
        prompt_tokens: 1,
        emitted_tokens: 1,
        decode_evaluations: 0,
        prefill_duration: Duration::from_secs(1),
        ttft_duration: Some(Duration::from_secs(1)),
        decode_duration: Duration::ZERO,
        verify_duration: Duration::ZERO,
        cancelled: false,
        speculation: SpeculationStats::default(),
        prefill_method: PrefillMethod::SequentialDecode,
        prefill_workspace: PrefillWorkspace::default(),
    };
    assert_eq!(stats.prefill_rate(), MeasuredRate::TokensPerSecond(1.0));
    assert_eq!(stats.decode_rate(), MeasuredRate::Unavailable);
}

#[test]
fn partial_adaptive_round_preserves_measured_speedup() {
    use crate::adaptive_draft::{AdaptiveDecision, AdaptiveObservation, AdaptiveReason};

    let config = crate::AdaptiveControllerConfig::new(
        std::num::NonZeroU64::new(1).unwrap(),
        1.1,
        0.03,
        0.25,
    )
    .unwrap();
    let mut adaptive = crate::AdaptiveController::new(config);
    adaptive
        .observe(AdaptiveObservation {
            verifier_positions: NonZeroUsize::new(1).unwrap(),
            produced_tokens: NonZeroUsize::new(1).unwrap(),
            wall_duration: Duration::from_millis(10),
            controller_duration: Duration::ZERO,
        })
        .unwrap();
    let mut controller = Some(adaptive);
    Runtime::<crate::CpuBackend>::observe_generation_round(
        Some((NonZeroUsize::new(2).unwrap(), Duration::ZERO)),
        None,
        1,
        2,
        &mut controller,
        &mut None,
        Duration::from_millis(12),
        0,
        0,
        0.0,
        0,
    )
    .expect("partial adaptive observation is valid");
    assert_eq!(
        controller.unwrap().decide(1),
        AdaptiveDecision::Speculate {
            verifier_positions: NonZeroUsize::new(2).unwrap(),
            reason: AdaptiveReason::BestMeasuredWidth,
        }
    );
}

#[test]
fn correctable_observation_keeps_executed_work_after_partial_emit() {
    let mut controller = Some(CorrectableController::new(
        CorrectableControllerConfig::default(),
    ));
    Runtime::<crate::CpuBackend>::observe_generation_round(
        None,
        Some((
            Some(crate::CorrectablePlan::Bigram),
            NonZeroUsize::new(3).unwrap(),
            Duration::ZERO,
        )),
        1,
        4,
        &mut None,
        &mut controller,
        Duration::ZERO,
        3,
        2,
        2.0,
        3,
    )
    .expect("partial correctable observation is valid");
    let stats = controller.expect("controller remains present").stats();
    assert_eq!(stats.proposed_tokens, 3);
    assert_eq!(stats.accepted_tokens, 2);
    assert_eq!(stats.overlap_sum, 2.0);
    assert_eq!(stats.overlap_proposals, 3);
    assert!(stats.overlap_sum <= stats.overlap_proposals as f64);
}

#[test]
fn speculative_stop_restores_logits_at_retained_boundary() {
    let mut runtime = cycle_runtime();
    let mut session = GenerationSession::new();
    let emitted = std::rc::Rc::new(std::cell::Cell::new(0_usize));
    let callback_emitted = std::rc::Rc::clone(&emitted);
    let result = runtime
        .generate_session_tokens_with_stop(
            &mut session,
            &[0, 1, 2, 3, 0, 1, 2, 3],
            cycle_options(8, true),
            move |_| {
                callback_emitted.set(callback_emitted.get() + 1);
                Ok(())
            },
            || false,
            move || emitted.get() == 2,
        )
        .expect("speculative stop succeeds");
    assert_eq!(result.tokens, [0, 1]);
    assert_eq!(result.termination, GenerationTermination::Stopped);
    let mut sampled = [u32::MAX];
    runtime
        .backend
        .read_u32(
            &session
                .activations
                .as_ref()
                .and_then(SessionBuffers::dense)
                .expect("activations are retained")
                .sampled,
            &mut sampled,
        )
        .expect("retained sampled token is readable");
    assert_eq!(sampled, [1]);
    let prefix = session.evaluated_tokens.clone();
    let mut fresh_runtime = cycle_runtime();
    let mut fresh_session = GenerationSession::new();
    let expected = fresh_runtime
        .generate_session_tokens(
            &mut fresh_session,
            &prefix,
            cycle_options(1, false),
            |_| Ok(()),
            || false,
        )
        .expect("fresh continuation succeeds");
    let actual = runtime
        .generate_session_tokens(
            &mut session,
            &prefix,
            cycle_options(1, false),
            |_| Ok(()),
            || false,
        )
        .expect("retained continuation succeeds");
    assert_eq!(actual.tokens, expected.tokens);
}

#[test]
fn eos_inside_speculative_round_restores_exact_repeat() {
    for eos in 1..4 {
        let mut runtime = cycle_runtime();
        set_cycle_eos(&mut runtime, eos);
        let mut session = GenerationSession::new();
        let result = runtime
            .generate_session_tokens(
                &mut session,
                &[0, 1, 2, 3, 0, 1, 2, 3],
                cycle_options(8, true),
                |_| Ok(()),
                || false,
            )
            .expect("EOS boundary succeeds");
        assert_eq!(result.tokens, (0..=eos).collect::<Vec<_>>());
        assert_eq!(result.termination, GenerationTermination::Completed);
        assert_cycle_continuation(&mut runtime, &mut session);
    }
}

#[test]
fn rejected_speculation_stop_restores_exact_repeat() {
    let mut runtime = cycle_runtime();
    let mut session = GenerationSession::new();
    let emitted = std::rc::Rc::new(std::cell::Cell::new(0_usize));
    let callback_emitted = std::rc::Rc::clone(&emitted);
    let result = runtime
        .generate_session_tokens_with_stop(
            &mut session,
            &[0, 1, 3, 2, 0, 3],
            cycle_options(8, true),
            move |_| {
                callback_emitted.set(callback_emitted.get() + 1);
                Ok(())
            },
            || false,
            move || emitted.get() == 2,
        )
        .expect("rejected speculative stop succeeds");
    assert_eq!(result.tokens, [0, 1]);
    assert_eq!(result.stats.speculation.proposed, 3);
    assert_eq!(result.stats.speculation.accepted, 1);
    assert_cycle_continuation(&mut runtime, &mut session);
}

#[test]
fn verifier_restores_exact_repeat_at_each_emission_cut() {
    for emitted in 2..6 {
        let mut runtime = cycle_runtime();
        let mut session = GenerationSession::new();
        let count = std::rc::Rc::new(std::cell::Cell::new(0_usize));
        let callback_count = std::rc::Rc::clone(&count);
        let result = runtime
            .generate_session_tokens_with_stop(
                &mut session,
                &[0, 1, 2, 3, 0, 1, 2, 3],
                cycle_options(8, true),
                move |_| {
                    callback_count.set(callback_count.get() + 1);
                    Ok(())
                },
                || false,
                move || count.get() == emitted,
            )
            .expect("verifier stop succeeds");
        assert_eq!(
            result.tokens,
            (0..emitted)
                .map(|index| index as u32 % 4)
                .collect::<Vec<_>>()
        );
        assert!(result.stats.speculation.verify_passes > 0);
        assert_cycle_continuation(&mut runtime, &mut session);
    }
}

#[test]
fn speculative_limit_trims_kv_to_evaluated_prefix() {
    let mut runtime = cycle_runtime();
    let mut session = GenerationSession::new();
    let result = runtime
        .generate_session_tokens(
            &mut session,
            &[0, 1, 2, 3, 0, 1, 2, 3],
            cycle_options(2, true),
            |_| Ok(()),
            || false,
        )
        .expect("limited speculation succeeds");
    assert_eq!(result.tokens, [0, 1]);
    assert_eq!(
        session.dense_state().expect("state is retained").position,
        session.evaluated_tokens.len()
    );
    super::diagnostics_tests::assert_cycle_row(&mut runtime, &session);
}

#[test]
fn suffix_speculation_respects_remaining_context() {
    let mut runtime = cycle_runtime();
    runtime.model.config.context_length = 512;
    let prompt = (0..510).map(|index| index % 4).collect::<Vec<_>>();
    let mut session = GenerationSession::new();
    let result = runtime
        .generate_session_tokens(
            &mut session,
            &prompt,
            cycle_options(2, true),
            |_| Ok(()),
            || false,
        )
        .expect("suffix speculation fits the requested context");
    assert_eq!(result.tokens.len(), 2);
    assert_eq!(
        session.dense_state().expect("state is retained").position,
        511
    );
}

#[test]
fn batch_raw_logits_survive_exact_repeat() {
    let mut runtime = cycle_runtime();
    let mut session = GenerationSession::new();
    let options = GenerateOptions {
        penalties: Penalties {
            repetition: 2.0,
            ..Penalties::none()
        },
        ..GenerateOptions::greedy(1)
    };
    runtime
        .generate_session_tokens(
            &mut session,
            &[0, 1, 2, 3],
            options.clone(),
            |_| Ok(()),
            || false,
        )
        .expect("cycle prefill succeeds");
    let transcript = [0, 1, 2, 3, 0];
    let batch_tokens = {
        let mut batch = [BatchSession {
            session: &mut session,
            transcript: &transcript,
            options: &options,
        }];
        let tokens = runtime
            .generate_session_batch_token(&mut batch)
            .expect("CPU reference batch succeeds");
        tokens.iter().map(|token| token.id).collect::<Vec<_>>()
    };
    assert_eq!(batch_tokens, [1]);
    let transcript = [0, 1, 2, 3, 0, 1];
    let second_batch_tokens = {
        let mut batch = [BatchSession {
            session: &mut session,
            transcript: &transcript,
            options: &options,
        }];
        let tokens = runtime
            .generate_session_batch_token(&mut batch)
            .expect("repeated CPU reference batch succeeds");
        tokens.iter().map(|token| token.id).collect::<Vec<_>>()
    };
    assert_eq!(second_batch_tokens, [2]);
    let prefix = session.evaluated_tokens.clone();
    let repeated = runtime
        .generate_session_tokens(&mut session, &prefix, options, |_| Ok(()), || false)
        .expect("exact repeat succeeds");
    assert_eq!(repeated.tokens, second_batch_tokens);
}

#[test]
fn two_row_nonuniform_penalties_preserve_raw_logits() {
    let mut runtime = cycle_runtime();
    let mut first = GenerationSession::new();
    let mut second = GenerationSession::new();
    let seed_options = cycle_options(1, false);
    runtime
        .generate_session_tokens(
            &mut first,
            &[0, 1, 2, 3],
            seed_options.clone(),
            |_| Ok(()),
            || false,
        )
        .expect("first seed succeeds");
    runtime
        .generate_session_tokens(
            &mut second,
            &[0, 1, 3, 2],
            seed_options,
            |_| Ok(()),
            || false,
        )
        .expect("second seed succeeds");
    let first_transcript = [0, 1, 2, 3, 0];
    let second_transcript = [0, 1, 3, 2, 3];
    let first_options = GenerateOptions {
        penalties: Penalties {
            repetition: 2.0,
            presence: 10.0,
            frequency: 0.0,
            ..Penalties::none()
        },
        ..cycle_options(1, false)
    };
    let second_options = GenerateOptions {
        penalties: Penalties {
            repetition: 1.5,
            presence: 5.0,
            frequency: 1.0,
            ..Penalties::none()
        },
        ..cycle_options(1, false)
    };
    let batch_tokens = {
        let mut inputs = [
            BatchSession {
                session: &mut first,
                transcript: &first_transcript,
                options: &first_options,
            },
            BatchSession {
                session: &mut second,
                transcript: &second_transcript,
                options: &second_options,
            },
        ];
        runtime
            .generate_session_batch_token(&mut inputs)
            .expect("two-row batch succeeds")
            .into_iter()
            .map(|token| token.id)
            .collect::<Vec<_>>()
    };
    let mut first_raw = vec![0.0; 256];
    runtime
        .backend
        .read_f32(
            &first
                .activations
                .as_ref()
                .and_then(SessionBuffers::dense)
                .expect("first activations")
                .logits,
            &mut first_raw,
        )
        .expect("first raw logits are readable");
    let mut second_raw = vec![0.0; 256];
    runtime
        .backend
        .read_f32(
            &second
                .activations
                .as_ref()
                .and_then(SessionBuffers::dense)
                .expect("second activations")
                .logits,
            &mut second_raw,
        )
        .expect("second raw logits are readable");
    let mut first_reference = cycle_runtime();
    let mut first_reference_session = GenerationSession::new();
    let first_expected = first_reference
        .generate_session_tokens(
            &mut first_reference_session,
            &first_transcript,
            first_options.clone(),
            |_| Ok(()),
            || false,
        )
        .expect("first scalar reference succeeds");
    let mut first_expected_raw = vec![0.0; 256];
    first_reference
        .backend
        .read_f32(
            &first_reference_session
                .activations
                .as_ref()
                .and_then(SessionBuffers::dense)
                .expect("first reference activations")
                .logits,
            &mut first_expected_raw,
        )
        .expect("first reference logits are readable");
    let mut second_reference = cycle_runtime();
    let mut second_reference_session = GenerationSession::new();
    let second_expected = second_reference
        .generate_session_tokens(
            &mut second_reference_session,
            &second_transcript,
            second_options,
            |_| Ok(()),
            || false,
        )
        .expect("second scalar reference succeeds");
    let mut second_expected_raw = vec![0.0; 256];
    second_reference
        .backend
        .read_f32(
            &second_reference_session
                .activations
                .as_ref()
                .and_then(SessionBuffers::dense)
                .expect("second reference activations")
                .logits,
            &mut second_expected_raw,
        )
        .expect("second reference logits are readable");
    assert_eq!(
        batch_tokens,
        [first_expected.tokens[0], second_expected.tokens[0]]
    );
    assert_eq!(first_raw, first_expected_raw);
    assert_eq!(second_raw, second_expected_raw);
    assert_ne!(first_raw, second_raw);
}

#[test]
fn correctable_stop_reports_full_round_work() {
    let mut runtime = cycle_runtime();
    let mut session = GenerationSession::new();
    let emitted = std::rc::Rc::new(std::cell::Cell::new(0_usize));
    let callback_emitted = std::rc::Rc::clone(&emitted);
    let result = runtime
        .generate_session_tokens_with_stop(
            &mut session,
            &[0, 1, 2, 3, 0, 1, 2, 3],
            correctable_options(14),
            move |_| {
                callback_emitted.set(callback_emitted.get() + 1);
                Ok(())
            },
            || false,
            move || emitted.get() == 10,
        )
        .expect("correctable stop succeeds");
    assert_eq!(result.termination, GenerationTermination::Stopped);
    assert!(result.stats.speculation.correctable_speculative_rounds > 0);
    assert!(result.stats.speculation.correctable_overlap_proposals > 0);
    assert!(
        result.stats.speculation.correctable_overlap_sum
            <= result.stats.speculation.correctable_overlap_proposals as f64
    );
    super::diagnostics_tests::assert_cycle_row(&mut runtime, &session);
}

#[test]
fn one_token_generation_skips_unused_graph_capture() {
    let options = GenerateOptions {
        decode_execution: DecodeExecution::Graph,
        ..GenerateOptions::greedy(1)
    };
    assert!(!Runtime::<crate::CpuBackend>::generation_graph_after_first(
        &options,
        0,
        true,
        StopTokenSet::Disabled,
        0,
        false,
    ));
}

#[test]
fn cold_preparation_retires_a_graph_owned_by_another_session_first() {
    let mut runtime = cycle_runtime();
    runtime.backend.graph_capture = true;
    runtime.backend.preflight_probe = Some(crate::cpu::PreflightProbe::default());
    let mut session = GenerationSession::new();
    runtime
        .generate_session_tokens(
            &mut session,
            &[0, 1, 2, 3],
            GenerateOptions::greedy(2),
            |_| Ok(()),
            || false,
        )
        .expect("graph-backed generation succeeds");
    assert!(session
        .dense_state()
        .expect("generation retains state")
        .graph_revision
        .is_some());
    let drop_calls = runtime
        .backend
        .preflight_probe
        .as_ref()
        .expect("graph probe")
        .drop_calls;
    runtime.backend.fail_allocations_after(0);
    let mut cold_session = GenerationSession::new();
    let error = match runtime.prepare_generation_session(
        &mut cold_session,
        &[0, 1, 2, 3],
        &cycle_options(2, true),
    ) {
        Ok(_) => panic!("cold speculative preparation allocation was expected to fail"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("allocate CPU buffer"));
    assert!(
        runtime
            .backend
            .preflight_probe
            .as_ref()
            .expect("graph probe")
            .drop_calls
            > drop_calls
    );
    assert!(!session.is_empty());
}

#[test]
fn cold_preparation_releases_a_charged_graph_before_scratch_allocation() {
    let mut runtime = cycle_runtime();
    runtime.backend.graph_capture = true;
    runtime.backend.preflight_probe = Some(crate::cpu::PreflightProbe::default());
    let mut session = GenerationSession::new();
    runtime
        .generate_session_tokens(
            &mut session,
            &[0, 1, 2, 3],
            GenerateOptions::greedy(2),
            |_| Ok(()),
            || false,
        )
        .expect("graph-backed generation succeeds");
    let graph_buffer = runtime
        .backend
        .allocate_classified(
            BufferLayout::u32(256 * 1024).expect("graph buffer layout is valid"),
            MemoryClass::GraphBuffer,
        )
        .expect("test graph buffer allocates");
    runtime
        .backend
        .preflight_probe
        .as_mut()
        .expect("graph probe")
        .graph_buffer = Some(graph_buffer);
    let budget = runtime.backend.memory_accounting().live_bytes;
    runtime
        .set_memory_budget(MemoryBudget::limited(budget).expect("budget is positive"))
        .expect("budget matches current ownership");
    let drop_calls = runtime
        .backend
        .preflight_probe
        .as_ref()
        .expect("graph probe")
        .drop_calls;
    let mut cold_session = GenerationSession::new();
    runtime
        .prepare_generation_session(&mut cold_session, &[0, 1, 2, 3], &cycle_options(2, true))
        .expect("retiring the graph makes scratch allocation fit");
    assert!(
        runtime
            .backend
            .preflight_probe
            .as_ref()
            .expect("graph probe")
            .drop_calls
            > drop_calls
    );
    assert!(runtime
        .backend
        .preflight_probe
        .as_ref()
        .expect("graph probe")
        .graph_buffer
        .is_none());
}

#[test]
fn graph_retirement_stales_revisions_before_backend_drop_errors() {
    let (mut runtime, mut session) = graph_runtime_with_session();
    install_charged_graph_buffer(&mut runtime);
    runtime.batch_graph_signature = Some(vec![1]);
    let revision = session
        .dense_state()
        .expect("generation retains state")
        .graph_revision
        .expect("generation captures a graph");
    let generation = runtime.decode_graph_generation;
    runtime
        .backend
        .preflight_probe
        .as_mut()
        .expect("graph probe")
        .fail_drop_before_release = true;
    let error = runtime
        .discard_session(&mut session)
        .expect_err("pre-release graph drop failure is injected");
    assert!(error.to_string().contains("pre-release failure"));
    assert_eq!(runtime.decode_graph_generation, generation + 1);
    assert!(runtime.batch_graph_signature.is_none());
    assert_eq!(
        session
            .dense_state()
            .expect("failed discard preserves state")
            .graph_revision,
        Some(revision)
    );
    assert!(runtime
        .backend
        .preflight_probe
        .as_ref()
        .expect("graph probe")
        .graph_buffer
        .is_some());
    runtime
        .backend
        .preflight_probe
        .as_mut()
        .expect("graph probe")
        .fail_drop_before_release = false;
    runtime
        .discard_session(&mut session)
        .expect("retry releases the retained graph");

    let (mut runtime, mut session) = graph_runtime_with_session();
    install_charged_graph_buffer(&mut runtime);
    runtime.batch_graph_signature = Some(vec![1]);
    let revision = session
        .dense_state()
        .expect("generation retains state")
        .graph_revision
        .expect("generation captures a graph");
    let generation = runtime.decode_graph_generation;
    runtime
        .backend
        .preflight_probe
        .as_mut()
        .expect("graph probe")
        .fail_drop_after_release = true;
    let error = runtime
        .discard_session(&mut session)
        .expect_err("post-release graph drop failure is injected");
    assert!(error.to_string().contains("post-release failure"));
    assert_eq!(runtime.decode_graph_generation, generation + 1);
    assert!(runtime.batch_graph_signature.is_none());
    assert_eq!(
        session
            .dense_state()
            .expect("failed discard preserves state")
            .graph_revision,
        Some(revision)
    );
    assert!(runtime
        .backend
        .preflight_probe
        .as_ref()
        .expect("graph probe")
        .graph_buffer
        .is_none());
    runtime
        .backend
        .preflight_probe
        .as_mut()
        .expect("graph probe")
        .fail_drop_after_release = false;
    runtime
        .discard_session(&mut session)
        .expect("retry clears the stale session");
    assert!(session.is_empty());
}

#[test]
fn prefill_kv_oracle_uses_head_major_absolute_positions() {
    let positions = 5;
    let head_dim = 1;
    let mut output = vec![0_u16; 2 * positions * head_dim];
    let mut covered = vec![false; positions];
    let segments = [(0, 2), (2, 3)];
    for (logical_start, capacity_tokens) in segments {
        let source = (0..2)
            .flat_map(|head| {
                (0..capacity_tokens).map(move |local| (head * 100 + logical_start + local) as u16)
            })
            .collect::<Vec<_>>();
        for head in 0..2 {
            copy_prefill_kv_values(
                &source,
                PrefillKvCopyLayout {
                    head,
                    capacity_tokens,
                    logical_start,
                    tokens: capacity_tokens,
                    positions,
                    head_dim,
                },
                &mut output,
                &mut covered,
                head == 0,
            )
            .expect("canonical copy succeeds");
        }
    }
    assert_eq!(output, [0, 1, 2, 3, 4, 100, 101, 102, 103, 104]);
    assert!(covered.into_iter().all(|position| position));
}

#[test]
fn failed_verifier_setup_releases_partial_buffers() {
    let config = kv_test_config();
    let mut backend = crate::CpuBackend::new();
    let before = backend.memory_accounting();
    backend.fail_allocations_after(2);
    let result = VerifyActivations::new(&mut backend, &config, 2);
    assert!(result.is_err());
    let after = backend.memory_accounting();
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.live_allocations, before.live_allocations);
}

#[test]
fn failed_prefill_activation_setup_releases_partial_buffers() {
    let config = kv_test_config();
    let mut backend = crate::CpuBackend::new();
    let before = backend.memory_accounting();
    backend.fail_allocations_after(2);
    let result = PrefillActivations::new(&mut backend, &config, 2);
    assert!(result.is_err());
    let after = backend.memory_accounting();
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(after.live_allocations, before.live_allocations);
}

#[test]
fn dense_activation_snapshot_preserves_buffer_order_and_bits() {
    let mut backend = crate::CpuBackend::new();
    let mut source = Activations::new(&mut backend, &kv_test_config()).unwrap();
    let fields = [
        &mut source.layer.hidden,
        &mut source.layer.norm,
        &mut source.layer.query,
        &mut source.layer.key,
        &mut source.layer.value,
        &mut source.layer.query_norm,
        &mut source.layer.key_norm,
        &mut source.layer.attention,
        &mut source.layer.residual,
        &mut source.layer.gate,
        &mut source.layer.up,
        &mut source.layer.ffn,
        &mut source.logits,
    ];
    for (index, field) in fields.into_iter().enumerate() {
        let marker = (index as f32 + 1.0).to_le_bytes();
        let input = backend
            .upload(BufferLayout::f32(1).unwrap(), &marker)
            .unwrap();
        backend.write_f32_row(&input, field, 0, 1).unwrap();
    }
    backend.write_u32(&mut source.sampled, &[u32::MAX]).unwrap();

    let snapshot = HibernatedActivations::capture(&mut backend, &source).unwrap();
    assert_eq!(snapshot.buffers.len(), 14);
    for (index, buffer) in snapshot.buffers[..13].iter().enumerate() {
        assert_eq!(buffer.bytes()[..4], (index as f32 + 1.0).to_le_bytes());
    }
    assert_eq!(snapshot.buffers[13].bytes(), u32::MAX.to_le_bytes());

    let forked = Activations::fork(&mut backend, &source).unwrap();
    let restored = snapshot.restore(&mut backend).unwrap();
    for candidate in [forked, restored] {
        let actual = HibernatedActivations::capture(&mut backend, &candidate).unwrap();
        assert_eq!(actual.buffers, snapshot.buffers);
    }
}

#[test]
fn cancelled_child_preserves_reusable_prefix_source() {
    let mut runtime = cycle_runtime();
    let mut source = GenerationSession::new();
    let options = cycle_options(2, false);
    runtime
        .generate_session_tokens(
            &mut source,
            &[0, 1, 2, 3],
            options.clone(),
            |_| Ok(()),
            || false,
        )
        .expect("source generation succeeds");
    let source_tokens = source.evaluated_tokens.clone();
    let mut child = runtime
        .reuse_prefix_session(&source)
        .expect("child fork succeeds");

    let result = runtime
        .generate_session_tokens(&mut child, &source_tokens, options, |_| Ok(()), || true)
        .expect("child cancellation returns a result");

    assert_eq!(result.termination, GenerationTermination::Cancelled);
    assert!(child.is_empty());
    assert_eq!(source.evaluated_tokens, source_tokens);
    assert_eq!(
        runtime
            .reusable_prefill_tokens(&source, &source_tokens, &cycle_options(2, false))
            .expect("source reuse check succeeds"),
        source_tokens.len()
    );
}

#[test]
fn sequential_forked_children_reuse_one_prefix_without_mutating_source() {
    let mut runtime = cycle_runtime();
    let mut source = GenerationSession::new();
    let options = cycle_options(1, false);
    runtime
        .generate_session_tokens(
            &mut source,
            &[0, 1, 2, 3],
            options.clone(),
            |_| Ok(()),
            || false,
        )
        .expect("source generation succeeds");
    let source_tokens = source.evaluated_tokens.clone();
    let mut first = runtime
        .reuse_prefix_session(&source)
        .expect("first child fork succeeds");
    let mut second = runtime
        .reuse_prefix_session(&source)
        .expect("second child fork succeeds");

    let first_result = runtime
        .generate_session_tokens(
            &mut first,
            &source_tokens,
            options.clone(),
            |_| Ok(()),
            || false,
        )
        .expect("first child generation succeeds");
    let second_result = runtime
        .generate_session_tokens(&mut second, &source_tokens, options, |_| Ok(()), || false)
        .expect("second child generation succeeds");

    assert_eq!(first_result.tokens, second_result.tokens);
    assert_eq!(first.evaluated_tokens, second.evaluated_tokens);
    assert_eq!(source.evaluated_tokens, source_tokens);
    assert_eq!(
        runtime
            .reusable_prefill_tokens(&source, &source_tokens, &cycle_options(1, false))
            .expect("source reuse check succeeds"),
        source_tokens.len()
    );
}

#[test]
fn cpu_service_mixed_prefill_decode_keeps_cancellation_local() {
    let decode_request = ScheduledGenerationRequest::new(vec![0, 1, 2, 3], cycle_options(2, false));
    let prefill_request =
        ScheduledGenerationRequest::new(vec![0, 1, 2, 3], cycle_options(2, false));
    let driver = LeoneRuntimeDriver::new(cycle_runtime());
    let mut service =
        ScheduledService::new(cpu_service_policy(), RuntimeQuantumExecutor::new(driver))
            .expect("CPU service policy is valid");
    service
        .admit(
            RequestSpec {
                memory_plan: None,
                session_state_copies: std::num::NonZeroU64::MIN,
                id: RequestId(1),
                arrival_ns: 0,
                prompt_tokens: 4,
                prefix_reused_tokens: 4,
                decode_width: std::num::NonZeroU32::MIN,
                max_output_tokens: 2,
                priority: 1,
                deadline_ns: None,
            },
            &decode_request,
            0,
        )
        .expect("decode request admits");
    service
        .admit(
            RequestSpec {
                memory_plan: None,
                session_state_copies: std::num::NonZeroU64::MIN,
                id: RequestId(2),
                arrival_ns: 0,
                prompt_tokens: 4,
                prefix_reused_tokens: 0,
                decode_width: std::num::NonZeroU32::MIN,
                max_output_tokens: 2,
                priority: 1,
                deadline_ns: None,
            },
            &prefill_request,
            0,
        )
        .expect("prefill request admits");
    prefill_request.cancel();

    let quantums = service.tick_batch(0).expect("mixed CPU batch succeeds");
    assert_eq!(quantums.len(), 2);
    assert!(quantums.iter().any(|quantum| {
        quantum.completion.request_id == RequestId(1)
            && quantum.kind == DispatchKind::Decode
            && quantum.completion.status == RequestStatus::Finished
            && quantum.tokens.len() == 2
    }));
    assert!(quantums.iter().any(|quantum| {
        quantum.completion.request_id == RequestId(2)
            && quantum.kind == DispatchKind::Prefill
            && quantum.completion.status == RequestStatus::Cancelled
            && quantum.tokens.is_empty()
    }));
    assert_eq!(service.executor().active_len(), 0);
}

#[test]
fn warm_append_allocation_failure_preserves_session() {
    let mut runtime = cpu_toy_runtime();
    runtime.model.config.n_layer = 1;
    let mut source = GenerationSession::new();
    runtime
        .generate_session_tokens(
            &mut source,
            &[0],
            GenerateOptions::greedy(1),
            |_| Ok(()),
            || false,
        )
        .expect("source generation succeeds");
    let mut child = runtime.fork_session(&source).expect("source fork succeeds");
    let evaluated = child.evaluated_tokens.clone();
    let position = child.dense_state().expect("child state exists").position;
    runtime.backend.fail_allocations_after(0);
    let error = runtime
        .generate_session_tokens(
            &mut child,
            &[0, 1],
            GenerateOptions::greedy(1),
            |_| Ok(()),
            || false,
        )
        .expect_err("warm append allocation is denied");
    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Unchanged)
    );
    assert_eq!(child.evaluated_tokens, evaluated);
    assert_eq!(
        child.dense_state().expect("child state remains").position,
        position
    );
    runtime.backend.fail_allocations_after(usize::MAX);
    runtime
        .generate_session_tokens(
            &mut child,
            &[0, 1],
            GenerateOptions::greedy(1),
            |_| Ok(()),
            || false,
        )
        .expect("preserved session accepts the retry");
}

#[test]
fn context_growth_allocation_failure_restores_shape_and_revision() {
    let mut runtime = super::batch_attention_tests::attention_runtime(1, false);
    runtime.model.config.context_length = 2_048;
    let options = cycle_options(1, false);
    let initial_prompt = (0..480).map(|index| index as u32 % 4).collect::<Vec<_>>();
    let mut session = GenerationSession::new();
    runtime
        .generate_session_tokens(
            &mut session,
            &initial_prompt,
            options.clone(),
            |_| Ok(()),
            || false,
        )
        .expect("initial generation succeeds");
    let state = session.dense_state().expect("state is retained");
    assert_eq!(state.shape.max_context(), 512);
    assert_eq!(state.position, 480);
    let original_shape = state.shape;
    let original_revision = state.revision();
    let original_position = state.position;
    let original_tokens = session.evaluated_tokens.clone();
    let original_memory = runtime.backend.memory_accounting();
    let mut original_logits = vec![0.0; runtime.vocab_size()];
    runtime
        .read_session_logits(&session, &mut original_logits)
        .expect("initial logits are readable");
    let mut grown_prompt = original_tokens.clone();
    grown_prompt.extend((0..500).map(|index| (index as u32 + 1) % 4));
    runtime.backend.fail_allocations_after(0);
    let error = match runtime.prepare_generation_session(&mut session, &grown_prompt, &options) {
        Ok(_) => panic!("growth tail allocation is denied"),
        Err(error) => error,
    };

    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Unchanged)
    );
    {
        let state = session.dense_state().expect("state remains retained");
        assert_eq!(state.shape, original_shape);
        assert_eq!(state.revision(), original_revision);
        assert_eq!(state.position, original_position);
    }
    assert_eq!(session.evaluated_tokens, original_tokens);
    assert_eq!(runtime.backend.memory_accounting(), original_memory);
    let mut failed_logits = vec![0.0; runtime.vocab_size()];
    runtime
        .read_session_logits(&session, &mut failed_logits)
        .expect("failed growth keeps raw logits");
    assert_eq!(failed_logits, original_logits);

    runtime.backend.clear_allocation_failure();
    let state = session.dense_state_mut().expect("state remains retained");
    let pending = state
        .prepare_append(&mut runtime.backend, runtime.model.config.n_layer, 1, 1)
        .expect("capture tail stages");
    let pending_revision = state.revision();
    let pending_memory = runtime.backend.memory_accounting();
    let grown_shape = AttentionShape::new(
        state.shape.n_head(),
        state.shape.n_head_kv(),
        state.shape.head_dim(),
        1_024,
    )
    .expect("grown shape is valid");
    runtime.backend.fail_allocations_after(1);
    let error = state
        .prepare_shape_transition(
            &mut runtime.backend,
            runtime.model.config.n_layer,
            grown_shape,
            original_position,
            Some((5, 8)),
        )
        .expect_err("partial growth allocation is denied");
    assert!(error.to_string().contains("allocate CPU buffer"));
    assert_eq!(state.pending_range(), Some(pending));
    assert_eq!(state.shape, original_shape);
    assert_eq!(state.revision(), pending_revision);
    assert_eq!(state.position, original_position);
    let restored_memory = runtime.backend.memory_accounting();
    assert_eq!(restored_memory.live_bytes, pending_memory.live_bytes);
    assert_eq!(
        restored_memory.live_allocations,
        pending_memory.live_allocations
    );
    runtime.backend.clear_allocation_failure();
    let mut restored_logits = vec![0.0; runtime.vocab_size()];
    runtime
        .read_session_logits(&session, &mut restored_logits)
        .expect("restored logits are readable");
    assert_eq!(restored_logits, original_logits);
    runtime
        .generate_session_tokens(
            &mut session,
            &original_tokens,
            options,
            |_| Ok(()),
            || false,
        )
        .expect("the original request retries after growth failure");
}

#[test]
fn prefix_fork_truncates_state_and_reuses_the_retained_prefix() {
    let mut runtime = cpu_toy_runtime();
    let mut source = GenerationSession::new();
    runtime
        .generate_session_tokens(
            &mut source,
            &[0, 1, 2, 3],
            GenerateOptions::greedy(1),
            |_| Ok(()),
            || false,
        )
        .expect("source generation succeeds");

    assert!(matches!(
        runtime.fork_session_prefix(&source, 0),
        Err(RuntimeError::EmptyPrompt)
    ));
    assert!(matches!(
        runtime.fork_session_prefix(&source, source.evaluated_tokens().len() + 1),
        Err(RuntimeError::ContextCapacity { .. })
    ));

    let mut child = runtime
        .fork_session_prefix(&source, 2)
        .expect("prefix fork succeeds");
    assert_eq!(child.evaluated_tokens(), &[0, 1]);
    assert_eq!(child.dense_state().expect("child state").position, 2);
    assert_eq!(child.last_fork().expect("fork record").cached_tokens, 2);
    assert_eq!(child.last_replay().reused_tokens, 2);
    assert!(child.retained_logits_position.is_none());

    runtime
        .generate_session_tokens(
            &mut child,
            &[0, 1, 9],
            GenerateOptions::greedy(1),
            |_| Ok(()),
            || false,
        )
        .expect("prefix continuation succeeds");
    assert_eq!(
        child.last_replay().reuse_class,
        SessionReuseClass::DeviceFork
    );
    assert_eq!(child.last_replay().reused_tokens, 2);
}

#[test]
fn prefix_fork_exact_repeat_recomputes_logits_at_the_prefix() {
    let mut runtime = cycle_runtime();
    let mut source = GenerationSession::new();
    runtime
        .generate_session_tokens(
            &mut source,
            &[0, 1, 2, 3],
            cycle_options(1, false),
            |_| Ok(()),
            || false,
        )
        .expect("source generation succeeds");

    let mut child = runtime
        .fork_session_prefix(&source, 2)
        .expect("prefix fork succeeds");
    let child_result = runtime
        .generate_session_tokens(
            &mut child,
            &[0, 1],
            cycle_options(1, false),
            |_| Ok(()),
            || false,
        )
        .expect("exact prefix generation succeeds");

    let mut reference_runtime = cycle_runtime();
    let mut reference = GenerationSession::new();
    let reference_result = reference_runtime
        .generate_session_tokens(
            &mut reference,
            &[0, 1],
            cycle_options(1, false),
            |_| Ok(()),
            || false,
        )
        .expect("reference generation succeeds");

    assert_eq!(child_result.tokens, reference_result.tokens);
}

#[test]
fn cpu_runtime_probe_preserves_nested_prefix_lineage() {
    let mut runtime = cycle_runtime();
    let options = cycle_options(1, false);
    let parent_prompt = [0, 1, 2, 3];
    let child_prompt = [0, 1, 8, 9];
    let mut parent = GenerationSession::new();
    finish_cpu_prefill(&mut runtime, &mut parent, &parent_prompt, options.clone());
    let before_fork = runtime.backend.memory_accounting();
    let mut child = runtime
        .fork_session_prefix(&parent, 2)
        .expect("CPU prefix fork succeeds");
    let after_fork = runtime.backend.memory_accounting();
    assert_eq!(child.evaluated_tokens(), &[0, 1]);
    assert_eq!(child.last_fork().expect("fork record").cached_tokens, 2);
    assert_eq!(child.last_replay().reused_tokens, 2);
    assert!(after_fork.live_allocations > before_fork.live_allocations);
    finish_cpu_prefill(&mut runtime, &mut child, &child_prompt, options);
    assert_eq!(child.evaluated_tokens(), child_prompt);
    assert_eq!(
        child.last_replay().reuse_class,
        SessionReuseClass::DeviceFork
    );
    assert_eq!(child.last_replay().reused_tokens, 2);
    assert_eq!(parent.evaluated_tokens(), parent_prompt);
    assert_eq!(
        runtime
            .reusable_prefill_tokens(&child, &child_prompt, &cycle_options(1, false))
            .expect("child reuse check succeeds"),
        child_prompt.len()
    );
    runtime
        .discard_session(&mut child)
        .expect("child discard succeeds");
    let after_discard = runtime.backend.memory_accounting();
    assert!(after_discard.live_allocations < after_fork.live_allocations);
}

#[test]
fn cpu_runtime_probe_keeps_owned_prefixes_private() {
    let mut runtime = cycle_runtime();
    let options = cycle_options(1, false);
    let prefix = [0, 1];
    let first_prompt = [0, 1, 6];
    let second_prompt = [0, 1, 7];
    let mut first = GenerationSession::new();
    let mut second = GenerationSession::new();
    finish_cpu_prefill(&mut runtime, &mut first, &prefix, options.clone());
    let after_first = runtime.backend.memory_accounting();
    finish_cpu_prefill(&mut runtime, &mut second, &prefix, options.clone());
    let after_second = runtime.backend.memory_accounting();
    assert!(after_second.live_allocations > after_first.live_allocations);
    assert!(first.last_fork().is_none());
    assert!(second.last_fork().is_none());
    runtime
        .generate_session_tokens(
            &mut first,
            &first_prompt,
            options.clone(),
            |_| Ok(()),
            || false,
        )
        .expect("CPU first owned tail succeeds");
    runtime
        .generate_session_tokens(&mut second, &second_prompt, options, |_| Ok(()), || false)
        .expect("CPU second owned tail succeeds");
    assert_eq!(first.evaluated_tokens(), first_prompt);
    assert_eq!(second.evaluated_tokens(), second_prompt);
    assert_eq!(first.dense_state().expect("first state").position, 3);
    assert_eq!(second.dense_state().expect("second state").position, 3);
    assert!(first.last_fork().is_none());
    assert!(second.last_fork().is_none());
}

#[test]
fn speculative_logit_scratch_is_reused_after_preflight() {
    let mut runtime = cycle_runtime();
    let options = cycle_options(4, true);
    runtime
        .ensure_speculative_logits(&options)
        .expect("speculative scratch preflight succeeds");
    let first = runtime.backend.memory_accounting();
    runtime
        .ensure_speculative_logits(&options)
        .expect("reusing speculative scratch succeeds");
    let second = runtime.backend.memory_accounting();
    let first_class = first.class(MemoryClass::BackendScratch);
    let second_class = second.class(MemoryClass::BackendScratch);
    assert!(first_class.live_bytes > 0);
    assert_eq!(second_class.live_bytes, first_class.live_bytes);
    assert_eq!(second_class.live_allocations, first_class.live_allocations);
}

#[test]
fn bounded_prefill_skips_speculative_scratch_and_decode_still_verifies() {
    let mut runtime = cycle_runtime();
    let mut session = GenerationSession::new();
    let prompt = [0, 1, 2, 3, 0, 1, 2, 3];
    let options = cycle_options(8, true);
    let scratch_before = runtime
        .backend
        .memory_accounting()
        .class(MemoryClass::BackendScratch);
    finish_cpu_prefill(&mut runtime, &mut session, &prompt, options.clone());
    assert_eq!(
        runtime
            .backend
            .memory_accounting()
            .class(MemoryClass::BackendScratch),
        scratch_before,
    );
    let resumed = runtime
        .generate_session_tokens(&mut session, &prompt, options.clone(), |_| Ok(()), || false)
        .expect("speculative decode after bounded prefill succeeds");
    let direct = runtime
        .generate_tokens(&prompt, options, |_| Ok(()), || false)
        .expect("direct speculative generation succeeds");
    assert!(resumed.stats.speculation.verify_passes > 0);
    assert_eq!(resumed.stats.speculation, direct.stats.speculation);
    assert_eq!(resumed.tokens, direct.tokens);
}

#[test]
fn speculative_workspace_denial_preserves_warm_session() {
    for cached_logits in [false, true] {
        let mut runtime = cycle_runtime();
        let mut source = GenerationSession::new();
        runtime
            .generate_session_tokens(
                &mut source,
                &[0],
                GenerateOptions::greedy(1),
                |_| Ok(()),
                || false,
            )
            .expect("source generation succeeds");
        let mut child = runtime.fork_session(&source).expect("source fork succeeds");
        let evaluated = child.evaluated_tokens.clone();
        let position = child.dense_state().expect("child state exists").position;
        let options = cycle_options(2, true);
        if cached_logits {
            runtime.ensure_speculative_logits(&options).unwrap();
        }
        runtime.backend.fail_allocations_after(0);
        let error = runtime
            .generate_session_tokens(
                &mut child,
                &[0, 1],
                options,
                |_| panic!("workspace admission precedes token emission"),
                || false,
            )
            .expect_err("speculative workspace allocation is denied");
        assert_eq!(
            error.session_failure_effect(),
            Some(SessionFailureEffect::Unchanged)
        );
        assert_eq!(child.evaluated_tokens, evaluated);
        assert_eq!(
            child.dense_state().expect("state remains").position,
            position
        );
    }
}

#[test]
fn session_failure_effect_is_preserved_by_the_runtime_wrapper() {
    let error = RuntimeError::Backend(BackendError::operation(
        "test operation",
        "injected failure",
    ));
    let unchanged = error.with_session_failure_effect(SessionFailureEffect::Unchanged);
    assert_eq!(
        unchanged.session_failure_effect(),
        Some(SessionFailureEffect::Unchanged)
    );
    let quarantine = RuntimeError::Backend(BackendError::operation(
        "test operation",
        "post-execution failure",
    ))
    .with_session_failure_effect(SessionFailureEffect::Quarantine);
    assert_eq!(
        quarantine.session_failure_effect(),
        Some(SessionFailureEffect::Quarantine)
    );
}

#[test]
fn post_execution_effect_overrides_nested_callback_effect() {
    let callback_error =
        RuntimeError::Backend(BackendError::operation("callback", "injected failure"))
            .with_session_failure_effect(SessionFailureEffect::Unchanged);
    let error = callback_error.with_forced_session_failure_effect(SessionFailureEffect::Quarantine);
    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Quarantine)
    );
}

#[test]
fn decode_profile_closes_at_target_and_returns_its_result_once() {
    let mut runtime = cpu_toy_runtime();
    let mut profile = runtime
        .begin_generation_profile(2, 0, StopTokenSet::Disabled, None)
        .expect("profile begins");
    profile
        .record_step(|_, _| panic!("profile ended before its target"))
        .expect("first step");
    profile
        .record_step(|steps, wall_duration| {
            assert_eq!(steps, 2);
            Ok(Some(DecodeProfile {
                steps,
                wall_duration,
                gpu_duration_by_op: BTreeMap::new(),
                gemv_by_shape: BTreeMap::new(),
                kernel_launches: 3,
                h2d_copies: 0,
                d2h_copies: 0,
                stream_synchronizations: 1,
            }))
        })
        .expect("target step");
    profile
        .record_step(|_, _| panic!("completed profile ended twice"))
        .expect("later step");
    let result = profile
        .finish(|_, _| panic!("finished profile ended twice"))
        .expect("profile result")
        .expect("backend profile");
    assert_eq!(result.steps, 2);
    assert_eq!(result.kernel_launches, 3);
    assert_eq!(result.stream_synchronizations, 1);
}

#[test]
fn decode_profile_early_finish_reports_only_completed_steps() {
    let mut runtime = cpu_toy_runtime();
    for completed in [0, 1, 3] {
        let mut profile = runtime
            .begin_generation_profile(4, 0, StopTokenSet::Disabled, None)
            .expect("profile begins");
        for _ in 0..completed {
            profile
                .record_step(|_, _| panic!("profile ended before its target"))
                .expect("profile step");
        }
        let mut observed = None;
        let result = profile
            .finish(|steps, _| {
                observed = Some(steps);
                Ok(None)
            })
            .expect("early finish");
        assert_eq!(observed, Some(completed));
        assert!(result.is_none());
    }
}

#[test]
fn inactive_decode_profiles_never_close_the_backend() {
    let mut runtime = cpu_toy_runtime();
    for (target, eos, termination) in [
        (0, StopTokenSet::Disabled, None),
        (1, StopTokenSet::Single(0), None),
        (
            1,
            StopTokenSet::Disabled,
            Some(GenerationTermination::Stopped),
        ),
        (
            1,
            StopTokenSet::Disabled,
            Some(GenerationTermination::Cancelled),
        ),
    ] {
        let mut profile = runtime
            .begin_generation_profile(target, 0, eos, termination)
            .expect("inactive profile");
        profile
            .record_step(|_, _| panic!("inactive profile ended"))
            .expect("inactive step");
        assert!(profile
            .finish(|_, _| panic!("inactive profile ended"))
            .expect("inactive finish")
            .is_none());
    }
}

#[test]
fn failed_decode_profile_close_is_not_retried() {
    let mut runtime = cpu_toy_runtime();
    let mut profile = runtime
        .begin_generation_profile(1, 0, StopTokenSet::Disabled, None)
        .expect("profile begins");
    let error = profile
        .record_step(|_, _| Err(BackendError::operation("profile", "injected close failure")))
        .expect_err("close failure");
    assert!(error.to_string().contains("injected close failure"));
    assert!(profile
        .finish(|_, _| panic!("failed close was retried"))
        .expect("failed profile is inactive")
        .is_none());
}

#[test]
fn termination_poll_latches_stop_before_cancellation() {
    let mut cancelled_calls = 0;
    let mut stopped_calls = 0;
    let termination = Runtime::<crate::CpuBackend>::poll_generation_termination(
        &mut || {
            cancelled_calls += 1;
            true
        },
        &mut || {
            stopped_calls += 1;
            true
        },
    );

    assert_eq!(termination, Some(GenerationTermination::Stopped));
    assert_eq!(cancelled_calls, 0);
    assert_eq!(stopped_calls, 1);
}

#[test]
fn matched_stop_commits_cpu_runtime_and_continues() {
    let mut runtime = cpu_toy_runtime();
    let mut session = GenerationSession::new();
    let stop = std::rc::Rc::new(std::cell::Cell::new(false));
    let callback_stop = std::rc::Rc::clone(&stop);
    let result = runtime
        .generate_session_tokens_with_stop(
            &mut session,
            &[0],
            GenerateOptions {
                decode_execution: DecodeExecution::Eager,
                ..GenerateOptions::greedy(1)
            },
            move |_| {
                callback_stop.set(true);
                Ok(())
            },
            || false,
            move || stop.get(),
        )
        .expect("matched stop succeeds");

    assert_eq!(result.termination, GenerationTermination::Stopped);
    assert!(!session.is_empty());
    let continuation = runtime
        .generate_session_tokens_with_stop(
            &mut session,
            &[0],
            GenerateOptions {
                decode_execution: DecodeExecution::Eager,
                ..GenerateOptions::greedy(1)
            },
            |_| Ok(()),
            || false,
            || false,
        )
        .expect("retained session continues");
    assert_eq!(continuation.termination, GenerationTermination::Completed);
    assert!(!session.is_empty());
}

#[test]
fn callback_cancellation_invalidates_cpu_runtime() {
    let mut runtime = cpu_toy_runtime();
    let mut session = GenerationSession::new();
    let cancelled = std::rc::Rc::new(std::cell::Cell::new(false));
    let callback_cancelled = std::rc::Rc::clone(&cancelled);
    let result = runtime
        .generate_session_tokens_with_stop(
            &mut session,
            &[0],
            GenerateOptions {
                decode_execution: DecodeExecution::Eager,
                ..GenerateOptions::greedy(1)
            },
            move |_| {
                callback_cancelled.set(true);
                Ok(())
            },
            move || cancelled.get(),
            || false,
        )
        .expect("callback cancellation returns a result");

    assert_eq!(result.termination, GenerationTermination::Cancelled);
    assert!(session.is_empty());
}

#[test]
fn callback_error_quarantines_cpu_runtime() {
    let mut runtime = cpu_toy_runtime();
    let mut session = GenerationSession::new();
    let error = runtime
        .generate_session_tokens_with_stop(
            &mut session,
            &[0],
            GenerateOptions {
                decode_execution: DecodeExecution::Eager,
                ..GenerateOptions::greedy(1)
            },
            |_| Err(RuntimeError::token_callback("callback failed")),
            || false,
            || false,
        )
        .expect_err("callback failure is returned");

    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Quarantine)
    );
    assert!(session.is_empty());
}

#[test]
fn rejected_verifier_width_reuses_decode_growth_tail() {
    let mut backend = crate::CpuBackend::new();
    let shape = AttentionShape::new(4, 2, 32, 64).expect("test shape is valid");
    let mut state =
        KvState::new(&mut backend, 1, shape, KvCacheDtype::F16).expect("state allocation succeeds");
    for committed in 1..=4 {
        let range = state
            .prepare_append(&mut backend, 1, 8, MIN_DECODE_KV_GROWTH_TOKENS)
            .expect("verifier append allocates or reuses");
        state.commit_append(range).expect("verifier append commits");
        state
            .truncate(committed)
            .expect("rejected suffix truncates");
    }

    let spans = state.read_spans(0).expect("retained KV span is readable");
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].capacity_token_count(), MIN_DECODE_KV_GROWTH_TOKENS);
}

#[test]
fn stopped_generation_commits_cpu_state_for_continuation() {
    let config = kv_test_config();
    let mut backend = crate::CpuBackend::new();
    let (state, activations) = cpu_generation_parts(&mut backend, &config, 2);
    let mut session = GenerationSession::new();

    Runtime::<crate::CpuBackend>::commit_generation_session(
        &mut session,
        &[11],
        &[12],
        SequenceState::Dense(state),
        SessionBuffers::Dense(activations),
        SessionReuseClass::Cold,
        0,
        GenerationTermination::Stopped,
        None,
        None,
        None,
    );

    assert_eq!(session.evaluated_tokens(), &[11, 12]);
    assert!(!session.is_empty());
    let state = session
        .dense_state_mut()
        .expect("stopped state is retained");
    let range = state
        .prepare_append(&mut backend, config.n_layer, 1, 1)
        .expect("retained state accepts continuation");
    state.commit_append(range).expect("continuation commits");
    assert_eq!(state.position, 3);
}

#[test]
fn cancelled_generation_invalidates_cpu_state() {
    let config = kv_test_config();
    let mut backend = crate::CpuBackend::new();
    let (state, activations) = cpu_generation_parts(&mut backend, &config, 2);
    let mut session = GenerationSession::new();

    Runtime::<crate::CpuBackend>::commit_generation_session(
        &mut session,
        &[11],
        &[12],
        SequenceState::Dense(state),
        SessionBuffers::Dense(activations),
        SessionReuseClass::Cold,
        0,
        GenerationTermination::Cancelled,
        None,
        None,
        None,
    );

    assert!(session.is_empty());
}

#[test]
fn callback_failure_quarantines_and_clears_cpu_session() {
    let config = kv_test_config();
    let mut runtime = cpu_toy_runtime();
    let (state, activations) = cpu_generation_parts(&mut runtime.backend, &config, 2);
    let mut session = GenerationSession::new();
    Runtime::<crate::CpuBackend>::commit_generation_session(
        &mut session,
        &[11],
        &[12],
        SequenceState::Dense(state),
        SessionBuffers::Dense(activations),
        SessionReuseClass::Cold,
        0,
        GenerationTermination::Completed,
        None,
        None,
        None,
    );
    let callback_error = RuntimeError::token_callback("stop stream failed")
        .with_session_failure_effect(SessionFailureEffect::Unchanged);

    let error = runtime.quarantine_generation_failure(&mut session, callback_error);

    assert!(session.is_empty());
    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Quarantine)
    );
}

#[test]
fn batch_width_rejects_rows_above_backend_limit() {
    assert!(Runtime::<crate::CpuBackend>::validate_batch_width(1, 1).is_ok());
    match Runtime::<crate::CpuBackend>::validate_batch_width(2, 1) {
        Err(RuntimeError::BatchSizeExceeded {
            requested: 2,
            maximum: 1,
        }) => {}
        other => panic!("unexpected batch validation result: {other:?}"),
    }
}
