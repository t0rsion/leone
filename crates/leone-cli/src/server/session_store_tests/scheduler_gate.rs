use super::*;
#[cfg(feature = "cuda")]
use leone::runtime_service::{
    LeoneRuntimeDriver, RuntimeQuantumExecutor, ScheduledGenerationRequest,
};

#[test]
fn dense_scheduler_gate_policy_matches_serve() {
    let fixture = cpu_fixture();
    assert_model_gate_policies(fixture.path(), false);
}

#[test]
fn hybrid_scheduler_gate_policy_matches_serve() {
    let fixture = crate::logit_digest::fixture::hybrid_model(None);
    assert_model_gate_policies(fixture.path(), true);
}

fn assert_model_gate_policies(path: &Path, hybrid: bool) {
    let mut backend = CpuBackend::new();
    let memory = prepare_service_memory(
        &mut backend,
        BackendChoice::Cpu,
        ServiceBudgetArgs::default(),
    )
    .unwrap();
    let staging = leone::HostStaging::from_tracker(memory.host.tracker());
    let runtime = Runtime::load_with_host_staging(backend, path, &staging).unwrap();
    let mut server = fixture_server(runtime);
    server.memory = memory;
    assert_eq!(
        server.runtime.model().session_state_bytes().unwrap() != 0,
        hybrid
    );
    let context = server.runtime.model().config().context_length;
    for dtype in [KvCacheDtype::F16, KvCacheDtype::F32, KvCacheDtype::Q8] {
        for (context, requests) in [(context / 2, 1), (context, 3)] {
            server = assert_gate_policy(server, dtype, context, requests);
        }
    }
}

fn assert_gate_policy(
    mut server: Server<CpuBackend>,
    dtype: KvCacheDtype,
    context: usize,
    requests: usize,
) -> Server<CpuBackend> {
    server.kv_cache_dtype = dtype;
    server.max_sessions = requests;
    server.context_limit = serve_context_limit(
        Some(context),
        server.runtime.model().config().context_length,
    )
    .unwrap();
    let mut options = GenerateOptions::greedy(context);
    options.kv_cache_dtype = dtype;
    server.prefill_chunk_tokens = options.prefill_chunk_tokens;
    let server = complete_server_setup(server, Vec::new()).unwrap();
    let mut expected = server_scheduler_policy(&server, requests, requests).unwrap();
    expected.max_queued_requests = expected.max_active_requests;
    expected.service_quantum_tokens = 2;
    expected.urgent_window_ns = 0;
    expected.max_prefix_credit_tokens = 0;
    let actual = scheduler_gate_policy(
        &server.runtime,
        &server.memory,
        requests,
        &options,
        context,
        2,
    )
    .unwrap();
    assert_eq!(
        actual, expected,
        "dtype={dtype:?}, context={context}, requests={requests}"
    );
    server
}

fn scheduler_gate_policy<B: Backend>(
    runtime: &Runtime<B>,
    memory: &ServerMemory,
    request_count: usize,
    options: &GenerateOptions,
    context: usize,
    quantum: u32,
) -> Result<SchedulerPolicy, Box<dyn Error>> {
    let context = serve_context_limit(Some(context), runtime.model().config().context_length)?;
    let reservation =
        memory.resolve_logical_kv(runtime, options.kv_cache_dtype, context, request_count)?;
    let mut policy = resolved_scheduler_policy(
        runtime,
        options.kv_cache_dtype,
        (reservation, memory.request_workspace.request),
        (request_count, request_count),
        (host_u64(context)?, host_u64(options.max_tokens)?),
        u32::try_from(options.prefill_chunk_tokens)?,
    )?;
    policy.max_queued_requests = policy.max_active_requests;
    policy.service_quantum_tokens = quantum;
    policy.urgent_window_ns = 0;
    policy.max_prefix_credit_tokens = 0;
    Ok(policy.validate()?)
}

#[cfg(feature = "cuda")]
type CudaScheduledService =
    ScheduledService<RuntimeQuantumExecutor<LeoneRuntimeDriver<CudaBackend>>>;

/// Three requests (greedy, seeded temperature 0.8, Mirostat v2) served together by the
/// scheduler must emit the same tokens as each request generated alone.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf and an idle CUDA device"]
fn cuda_qwen35_9b_scheduler_transcripts_match_isolated() {
    const TOKENS: usize = 32;
    const QUANTUM: u32 = 4;
    const SEED: u64 = 0x4c65_6f6e_652d_7631;
    let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf");
    let mut backend = CudaBackend::new(0).unwrap();
    let memory = prepare_service_memory(
        &mut backend,
        BackendChoice::Cuda,
        ServiceBudgetArgs::default(),
    )
    .unwrap();
    let staging = leone::HostStaging::from_tracker(memory.host.tracker());
    let mut runtime = Runtime::load_with_host_staging(backend, &model, &staging).unwrap();
    let (prompts, options) = scheduler_gate_workload(&runtime, TOKENS, SEED);
    let context = runtime.model().config().context_length;
    for prompt in &prompts {
        assert!(prompt.len() + TOKENS <= context);
    }
    let policy = scheduler_gate_policy(
        &runtime,
        &memory,
        prompts.len(),
        &options[0],
        context,
        QUANTUM,
    )
    .unwrap();
    let isolated = scheduler_isolated(&mut runtime, &prompts, &options);
    let executor = RuntimeQuantumExecutor::new(LeoneRuntimeDriver::new(runtime));
    let mut service = ScheduledService::new(policy, executor).unwrap();
    admit_scheduler_requests(&mut service, &prompts, &options, TOKENS);
    let mut now_ns = 1_u64;
    while service.has_runnable_requests() {
        service.tick_batch(now_ns).unwrap();
        now_ns += 1;
    }
    for (offset, expected) in isolated.iter().enumerate() {
        let request_id = RequestId(u64::try_from(offset).unwrap() + 1);
        let scheduled = &service
            .executor()
            .completed(request_id)
            .expect("the scheduler completes every admitted request")
            .tokens;
        println!(
            "request={} tokens={} transcript={}",
            request_id.0,
            scheduled.len(),
            token_stream_sha256(scheduled)
        );
        assert!(
            !expected.is_empty(),
            "request {} emitted no tokens",
            request_id.0
        );
        assert_eq!(scheduled, expected, "request {}", request_id.0);
    }
}

#[cfg(feature = "cuda")]
fn scheduler_gate_workload(
    runtime: &Runtime<CudaBackend>,
    tokens: usize,
    seed: u64,
) -> (Vec<Vec<u32>>, Vec<GenerateOptions>) {
    let prompts = [
        "Explain one invariant of exact local inference in two sentences.",
        "List three reasons to bound a server work quantum.",
        "Write a short definition of reproducible performance evidence.",
    ];
    let prompt_tokens = prompts
        .iter()
        .map(|prompt| runtime.model().tokenizer().encode(prompt).unwrap())
        .collect::<Vec<_>>();
    let mut options = vec![GenerateOptions::greedy(tokens); prompts.len()];
    for option in &mut options {
        option.decode_execution = DecodeExecution::Eager;
    }
    options[1].sampler = Sampler::temperature(0.8);
    options[1].seed = seed;
    options[2].sampler = Sampler::temperature(1.0);
    options[2].seed = seed ^ 0x9e37_79b9_7f4a_7c15;
    options[2].mirostat = Some(MirostatConfig::new(5.0, 0.1).unwrap());
    (prompt_tokens, options)
}

#[cfg(feature = "cuda")]
fn scheduler_isolated(
    runtime: &mut Runtime<CudaBackend>,
    prompts: &[Vec<u32>],
    options: &[GenerateOptions],
) -> Vec<Vec<u32>> {
    prompts
        .iter()
        .zip(options)
        .map(|(prompt, options)| {
            let mut session = GenerationSession::new();
            runtime
                .generate_session_tokens(
                    &mut session,
                    prompt,
                    options.clone(),
                    |_| Ok(()),
                    || false,
                )
                .unwrap()
                .tokens
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn admit_scheduler_requests(
    service: &mut CudaScheduledService,
    prompts: &[Vec<u32>],
    options: &[GenerateOptions],
    tokens: usize,
) {
    let copies = session_state_copies(
        service.executor().driver().runtime(),
        NonZeroU64::MIN,
        false,
        false,
        false,
    )
    .unwrap();
    for (offset, (prompt, options)) in prompts.iter().zip(options).enumerate() {
        let request_id = RequestId(u64::try_from(offset).unwrap() + 1);
        let request = ScheduledGenerationRequest::new(prompt.clone(), options.clone());
        let spec = RequestSpec {
            memory_plan: Some(leone::scheduler::SessionMemoryPlan::children(
                NonZeroU64::MIN,
            )),
            decode_width: std::num::NonZeroU32::MIN,
            session_state_copies: copies,
            id: request_id,
            arrival_ns: 0,
            prompt_tokens: host_u64(prompt.len()).unwrap(),
            prefix_reused_tokens: 0,
            max_output_tokens: host_u64(tokens).unwrap(),
            priority: 1,
            deadline_ns: None,
        };
        assert!(matches!(
            service.admit(spec, &request, 0).unwrap(),
            AdmissionOutcome::Admitted { .. }
        ));
    }
}
