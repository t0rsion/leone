use super::*;

#[cfg(feature = "cuda")]
const GATE_TWO_BRANCHES: usize = 5;
#[cfg(feature = "cuda")]
const GATE_TWO_OUTPUT_TOKENS: usize = 1024;
#[cfg(feature = "cuda")]
const GATE_TWO_TOLERANCE_TOKENS: usize = 8;

#[test]
fn cpu_serve_requests_at_the_context_limit_stay_within_their_promises() {
    let (_fixture, _root, mut service) = cpu_budget_service(BudgetRequest::Auto);
    let server = &service.executor().server;
    assert_eq!(
        server.memory.session_memory.total_bytes(),
        server.memory.request_workspace.cached_bytes
    );
    for first in [1, 2] {
        send_at_limit(&mut service, first);
    }
}

#[test]
fn cpu_serve_requests_at_a_nondefault_prefill_chunk_stay_within_their_promises() {
    let (_fixture, _root, mut service) = cpu_budget_service_with(
        BudgetRequest::Auto,
        &["--context-limit", "16", "--prefill-chunk", "3"],
    );
    assert_eq!(service.executor().server.prefill_chunk_tokens, 3);
    for first in [1, 2, 3] {
        send_at_limit(&mut service, first);
    }
    let memory = &service.executor().server.memory;
    assert!(memory.session_memory.peak_bytes() > memory.request_workspace.cached_bytes);
}

#[test]
fn cpu_serve_workspace_reservation_names_its_flags_when_it_exceeds_the_budget() {
    let (_fixture, _root, mut service) = cpu_budget_service_with(
        BudgetRequest::Auto,
        &["--context-limit", "16", "--prefill-chunk", "3"],
    );
    let server = &mut service.executor_mut().server;
    let request_bytes = server
        .memory
        .request_workspace
        .request
        .bytes(16)
        .expect("request bytes");
    assert!(request_bytes > 1);
    let root = server.runtime.backend().memory_tracker_root();
    let limit = root.owned_bytes() + root.reserved_bytes() + request_bytes / 2;
    root.set_budget(MemoryBudget::limited(limit).expect("budget"))
        .expect("lower the shared budget");
    let error = server
        .memory
        .reserve_service_workspaces(
            &mut server.runtime,
            NonZeroUsize::MIN,
            NonZeroUsize::new(3).expect("chunk"),
            16,
        )
        .expect_err("workspaces exceed the budget");
    let error = error
        .downcast_ref::<WorkspaceBudgetError>()
        .unwrap_or_else(|| panic!("untyped startup error: {error}"));
    assert_eq!((error.context_limit, error.prefill_chunk), (16, 3));
    assert_eq!(error.budget, limit);
    assert!(error.shortfall_bytes > 0);
    let message = error.to_string();
    assert!(message.contains("--prefill-chunk 3") && message.contains("--context-limit 16"));
}

#[test]
fn cpu_serve_startup_at_a_small_context_limit_owns_weights_and_cached_workspaces() {
    let (_fixture, _root, service) =
        cpu_budget_service_with(BudgetRequest::Auto, &["--context-limit", "16"]);
    let server = &service.executor().server;
    assert_eq!(server.context_limit, 16);
    let accounting = server.runtime.backend().memory_accounting();
    let weights = [MemoryClass::ModelWeight, MemoryClass::RepackedWeight]
        .into_iter()
        .map(|class| accounting.class(class).live_bytes)
        .sum::<u64>();
    assert_eq!(
        accounting.live_bytes - weights,
        server.memory.request_workspace.cached_bytes
    );
    assert_eq!(
        server.memory.session_memory.total_bytes(),
        server.memory.request_workspace.cached_bytes
    );
}

#[test]
fn cpu_serve_hibernation_leaves_request_owners_and_frees_kv_for_admission() {
    let (_fixture, _root, mut probe) = cpu_budget_service(BudgetRequest::Auto);
    let OneResident {
        cached,
        promise,
        retained,
    } = measure_one_resident(&mut probe);
    for first in [2, 3] {
        send_at_limit(&mut probe, first);
    }
    let server = &probe.executor().server;
    assert_eq!(server.hibernated.len(), 1);
    assert_eq!(session_hibernations(server), 1);
    assert_eq!(
        server.memory.session_memory.total_bytes(),
        cached + 2 * retained,
        "a snapshot taken at request completion is charged to the host ledger alone"
    );
    drop(probe);

    let budget = NonZeroU64::new(promise + retained / 2).expect("KV budget");
    let (_fixture, _root, mut service) = cpu_budget_service(BudgetRequest::Bytes(budget));
    send_at_limit(&mut service, 1);
    let server = &service.executor().server;
    let first: Vec<_> = server.sessions.keys().cloned().collect();
    assert_eq!(first.len(), 1);
    let memory = &server.memory;
    assert!(
        memory.session_memory.total_bytes() + promise > memory.logical_kv_reservation,
        "the retained resident must leave no room for a second promise"
    );
    send_at_limit(&mut service, 2);
    let server = &service.executor().server;
    assert!(server.hibernated.contains_key(&first[0]));
    assert!(!server.sessions.contains_key(&first[0]));
    assert_eq!(session_hibernations(server), 1);
}

#[test]
fn impossible_hybrid_snapshot_keeps_the_idle_session() {
    let (_fixture, _root, mut service) =
        cpu_budget_service_with(BudgetRequest::Auto, &["--context-limit", "16"]);
    hibernate_with_short_sessions(&mut service, &["idle"]);
    send_at_limit(&mut service, 4);
    send_at_limit(&mut service, 3);
    constrain_host(&service, 0);
    let server = &mut service.executor_mut().server;
    let victim = server.sessions.keys().next().unwrap().clone();
    assert!(server.hibernated.contains_key("idle"));
    let error = server.hibernate_for_admission(&victim, &[]).unwrap_err();
    assert!(budget_error(&error).is_some());
    assert!(server.sessions.contains_key(&victim));
    assert!(server.hibernated.contains_key("idle"));
}

#[test]
fn hybrid_snapshot_pressure_retries_only_after_an_unprotected_eviction() {
    let (_fixture, _root, mut service) = cpu_budget_service(BudgetRequest::Auto);
    for first in 1..=3 {
        send_at_limit(&mut service, first);
    }
    let server = &mut service.executor_mut().server;
    let old = server.hibernated.keys().next().unwrap().clone();
    let victim = server.sessions.keys().next().unwrap().clone();
    let generation = &server.sessions[&victim].generation;
    let before = server.memory.host.snapshot();
    // Admit the outer reservation but deny the hybrid snapshot's staging storage.
    let limit = before.live_bytes
        + before.reserved_bytes
        + server.runtime.hibernation_bytes(generation).unwrap()
        + server
            .runtime
            .hibernation_metadata_bytes(generation)
            .unwrap();
    server
        .memory
        .host
        .set_limit(NonZeroU64::new(limit).unwrap())
        .unwrap();

    let error = server
        .hibernate_for_admission(&victim, std::slice::from_ref(&old))
        .unwrap_err();
    assert!(
        matches!(
            error,
            RuntimeError::HybridState(leone::HybridStateError::Backend(BackendError::Memory(
                MemoryError::BudgetExceeded { .. }
            )))
        ),
        "{error:?}"
    );
    assert!(server.sessions.contains_key(&victim));
    assert!(server.hibernated.contains_key(&old));
    assert_eq!(
        server.memory.host.snapshot().reserved_bytes,
        before.reserved_bytes
    );

    server.hibernate_for_admission(&victim, &[]).unwrap();
    assert!(!server.sessions.contains_key(&victim));
    assert!(!server.hibernated.contains_key(&old));
    assert!(server.hibernated.contains_key(&victim));
}

fn pressure_plan(server: &Server<CpuBackend>, session: &str) -> ChatPlan {
    let mut plan = session_chat(server, &[1, 2, 3, 4], 2, Some(session), None);
    plan.request.n = Some(5);
    plan
}

fn constrain_host(service: &ChatService<CpuBackend>, free: u64) -> u64 {
    let host = &service.executor().server.memory.host;
    let before = host.snapshot();
    let limit = before.live_bytes + before.reserved_bytes + free;
    host.set_limit(NonZeroU64::new(limit).unwrap()).unwrap();
    limit
}

fn assert_host_refusal(service: &mut ChatService<CpuBackend>, plan: ChatPlan) {
    let server = &service.executor().server;
    let before = server.memory.host.snapshot();
    let logical = server.memory.session_memory.total_bytes();
    let (_transport, mut client, incoming) = test_server_incoming();
    let request_id = RequestId(incoming.request_id);
    let spec = scheduled_chat_spec(server, request_id, &plan, incoming.deadline).unwrap();
    service
        .executor_mut()
        .server
        .metrics
        .request_started(request_id, incoming.received_at_ns);
    let error = admit_pending_chat(service, spec, pending_test_chat(incoming, plan))
        .expect_err("host metadata must fit before the first tick");
    assert!(session_lease_capacity_error(error.as_ref()), "{error:?}");
    let wire = read_test_response(&mut client);
    assert!(wire.starts_with("HTTP/1.1 429"), "{wire}");
    assert!(wire.contains("session-capacity"), "{wire}");
    let server = &service.executor().server;
    let after = server.memory.host.snapshot();
    assert_eq!(after.reserved_bytes, before.reserved_bytes);
    assert_eq!(after.live_bytes, before.live_bytes);
    assert_eq!(server.memory.session_memory.total_bytes(), logical);
    assert!(service.scheduler().memory_reservation(request_id).is_none());
    assert!(!service.executor().tasks.contains_key(&request_id));
}

fn finish_pressure_group(service: &mut ChatService<CpuBackend>, mut chat: QueuedChat) {
    let wire = run_queued_chat(service, &mut chat);
    assert!(wire.starts_with("HTTP/1.1 200"), "{wire}");
    let response: Value = serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
    let choices = response["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 5);
    for choice in choices {
        assert_ne!(choice["finish_reason"], "error", "{choice}");
        let session = choice["leone_session"].as_str().unwrap();
        assert!(service.executor().server.sessions[session]
            .metadata_allocation
            .is_some());
    }
    assert_within_resolved_bound(service);
}

#[test]
fn hybrid_branch_host_pressure_rejects_before_decode_and_allows_retry() {
    let (_fixture, _root, mut service) = cpu_budget_service_with(
        BudgetRequest::Auto,
        &["--sessions", "6", "--context-limit", "16"],
    );
    let seq = service
        .executor()
        .server
        .runtime
        .sequence_metadata_bytes()
        .unwrap();
    constrain_host(&service, seq * 5);
    let plan = pressure_plan(&service.executor().server, "pressure");
    assert_host_refusal(&mut service, plan);

    // The parent, five children, and one decode candidate each hold up to six tokens.
    let promised = service
        .scheduler()
        .policy()
        .request_memory
        .metadata_bytes(6)
        .unwrap()
        * 7;
    let limit = constrain_host(&service, promised);
    let plan = pressure_plan(&service.executor().server, "pressure");
    let chat = branch_group::admit_group_plan(&mut service, plan);
    let during = service.executor().server.memory.host.snapshot();
    assert_eq!(during.reserved_bytes + during.live_bytes, limit);
    let second = session_chat(&service.executor().server, &[5, 6], 1, Some("other"), None);
    assert_host_refusal(&mut service, second);
    finish_pressure_group(&mut service, chat);
    let after = service.executor().server.memory.host.snapshot();
    assert!(after.reserved_bytes < during.reserved_bytes);
}

#[test]
fn hybrid_branch_host_pressure_evicts_only_when_an_idle_snapshot_can_help() {
    let (_fixture, _root, mut service) = cpu_budget_service_with(
        BudgetRequest::Auto,
        &["--sessions", "6", "--context-limit", "16"],
    );
    hibernate_with_short_sessions(&mut service, &["protected", "idle"]);
    for _ in 0..2 {
        service.executor_mut().server.hibernate_oldest().unwrap();
    }
    let promised = service
        .scheduler()
        .policy()
        .request_memory
        .metadata_bytes(6)
        .unwrap()
        * 7;
    let snapshot = &service.executor().server.hibernated["idle"];
    let idle = snapshot.generation.record().host_bytes + snapshot.metadata_bytes;
    assert!(idle > snapshot.host_allocation.bytes());
    // The idle payload and its outer metadata fall one byte short of the promise.
    constrain_host(&service, promised - idle - 1);
    let plan = pressure_plan(&service.executor().server, "protected");
    assert_host_refusal(&mut service, plan);
    let server = &service.executor().server;
    assert!(server.hibernated.contains_key("protected"));
    assert!(server.hibernated.contains_key("idle"));

    constrain_host(&service, promised - idle);
    let plan = pressure_plan(&service.executor().server, "protected");
    let chat = branch_group::admit_group_plan(&mut service, plan);
    assert!(!service.executor().server.hibernated.contains_key("idle"));
    finish_pressure_group(&mut service, chat);
    assert!(service.executor().server.sessions.contains_key("protected"));
}

#[test]
fn reclaim_failure_retires_the_admission_and_allows_retry() {
    let (_fixture, _root, mut probe) = cpu_budget_service(BudgetRequest::Auto);
    let OneResident {
        promise, retained, ..
    } = measure_one_resident(&mut probe);
    drop(probe);

    let budget = NonZeroU64::new(promise + retained / 2).expect("KV budget");
    let (_fixture, _root, mut service) = cpu_budget_service(BudgetRequest::Bytes(budget));
    send_at_limit(&mut service, 1);
    let server = &service.executor().server;
    let resident = server.sessions.keys().next().expect("resident").clone();
    let ledger_bytes = server.memory.session_memory.total_bytes();
    assert!(ledger_bytes + promise > server.memory.logical_kv_reservation);
    let prompt = conversation_tokens(2, server.context_limit - 2);
    let plan = planned_chat(server, &prompt, 2);
    let wire_id = plan.completion_id.clone();
    let tracker = server.runtime.backend().memory_tracker_root();
    let physical_budget = tracker.budget();
    let used = tracker.owned_bytes() + tracker.reserved_bytes();
    tracker
        .set_budget(MemoryBudget::limited(used).expect("finite physical budget"))
        .expect("leave no room to hibernate");

    let (transport, mut client, incoming) = test_server_incoming();
    let request_id = RequestId(incoming.request_id);
    let spec = scheduled_chat_spec(server, request_id, &plan, incoming.deadline).expect("spec");
    let received_at = incoming.received_at_ns;
    service
        .executor_mut()
        .server
        .metrics
        .request_started(request_id, received_at);
    let before_admission = scheduler_now_ns();
    let error = admit_pending_chat(&mut service, spec, pending_test_chat(incoming, plan))
        .expect_err("reclaim fails");
    let after_admission = scheduler_now_ns();
    assert!(session_lease_capacity_error(error.as_ref()), "{error}");
    tracker
        .set_budget(physical_budget)
        .expect("restore physical budget");

    let executor = service.executor();
    assert_eq!(executor.request_id_by_wire(&wire_id), None);
    assert!(!service.has_runnable_requests());
    assert!(executor.tasks.is_empty());
    assert_eq!(service.status(request_id), None);
    assert!(service.scheduler().memory_reservation(request_id).is_none());
    let terminal = executor
        .server
        .metrics
        .terminal_status_by_id(&wire_id)
        .expect("terminal");
    assert_eq!(terminal.outcome, "execution_error");
    assert!((before_admission..=after_admission).contains(&terminal.terminal_at_ns));
    let metrics: Value =
        serde_json::from_slice(&executor.server.metrics.body().1).expect("metrics");
    assert_eq!(metrics["cancellation"]["sample_count"], 0);
    assert!(terminal.reclaimed);
    assert_eq!(terminal.delivery_status, DeliveryStatus::Queued);
    assert_eq!(
        executor.server.memory.session_memory.total_bytes(),
        ledger_bytes
    );
    assert!(executor.server.sessions.contains_key(&resident));

    let response = read_test_response(&mut client);
    assert!(response.starts_with("HTTP/1.1 429"), "{response}");
    assert!(response.contains("session-capacity"), "{response}");
    drop(transport);
    assert_retry_admission(&mut service, request_id, &prompt);
    assert!(service.executor().server.hibernated.contains_key(&resident));
}

fn assert_retry_admission(
    service: &mut ChatService<CpuBackend>,
    request_id: RequestId,
    prompt: &[u32],
) {
    let (transport, mut client, incoming) = test_server_incoming();
    let plan = planned_chat(&service.executor().server, prompt, 2);
    let spec = scheduled_chat_spec(
        &service.executor().server,
        request_id,
        &plan,
        incoming.deadline,
    )
    .expect("spec");
    service
        .executor_mut()
        .server
        .metrics
        .request_started(request_id, incoming.received_at_ns);
    admit_pending_chat(service, spec, pending_test_chat(incoming, plan))
        .expect("retry admits without stale preparation");
    while service.has_runnable_requests() {
        service.tick_batch(scheduler_now_ns()).expect("tick");
    }
    let response = read_test_response(&mut client);
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    drop(transport);
}

/// Reads `session_hibernations` from the `/debug/service-metrics` body.
fn session_hibernations<B: Backend>(server: &Server<B>) -> u64 {
    let (status, body) = server.metrics.body();
    assert_eq!(status, 200);
    let body: Value = serde_json::from_slice(&body).expect("metrics body");
    body["session_hibernations"]
        .as_u64()
        .expect("session_hibernations counter")
}

#[test]
fn cpu_serve_admission_passes_over_a_checkpoint_only_resident() {
    let (_fixture, _root, mut probe) = cpu_budget_service(BudgetRequest::Auto);
    let OneResident {
        promise, retained, ..
    } = measure_one_resident(&mut probe);
    drop(probe);

    let budget = NonZeroU64::new(promise + retained / 2).expect("KV budget");
    let (_fixture, _root, mut service) = cpu_budget_service(BudgetRequest::Bytes(budget));
    send_at_limit(&mut service, 1);
    let server = &mut service.executor_mut().server;
    let live = server
        .sessions
        .keys()
        .next()
        .cloned()
        .expect("live resident");
    let mut generation = GenerationSession::new();
    generation.restore(server.sessions[&live].generation.checkpoint());
    assert!(!generation.has_live_state());
    let checkpoint_only = StoredSession {
        generation,
        metadata_allocation: None,
        reference_lease: None,
        last_used: 0,
    };
    server
        .sessions
        .insert("checkpoint-only".to_owned(), checkpoint_only);
    send_at_limit(&mut service, 2);
    let server = &service.executor().server;
    assert!(server.sessions.contains_key("checkpoint-only"));
    assert!(server.hibernated.contains_key(&live));
}

/// Promise and ledger bytes of one request that fills the context limit.
struct OneResident {
    /// Cached request workspace bytes charged at startup.
    cached: u64,
    /// Logical KV promise of one request at the context limit.
    promise: u64,
    /// Ledger bytes the completed session keeps while resident.
    retained: u64,
}

/// Sends one request at the context limit and measures its promise and retained bytes.
fn measure_one_resident(probe: &mut ChatService<CpuBackend>) -> OneResident {
    let cached = probe
        .executor()
        .server
        .memory
        .request_workspace
        .cached_bytes;
    send_at_limit(probe, 1);
    OneResident {
        cached,
        promise: probe.scheduler().stats().max_reserved_kv_bytes - cached,
        retained: probe.executor().server.memory.session_memory.total_bytes() - cached,
    }
}

/// Serves the hybrid CPU fixture with `--sessions 2` at its model context under `kv_reservation`.
fn cpu_budget_service(
    kv_reservation: BudgetRequest,
) -> (
    tempfile::NamedTempFile,
    tempfile::TempDir,
    ChatService<CpuBackend>,
) {
    cpu_budget_service_with(kv_reservation, &[])
}

/// Serves the hybrid CPU fixture with `--sessions 2` and `extra` serve arguments.
fn cpu_budget_service_with(
    kv_reservation: BudgetRequest,
    extra: &[&str],
) -> (
    tempfile::NamedTempFile,
    tempfile::TempDir,
    ChatService<CpuBackend>,
) {
    let budget = ServiceBudgetArgs {
        kv_reservation,
        ..ServiceBudgetArgs::default()
    };
    let (fixture, root, setup) = cpu_serve_setup(budget, extra);
    (
        fixture,
        root,
        scheduled_service(setup.expect("serve setup")),
    )
}

/// Builds `leone serve` for the hybrid CPU fixture with `--sessions 2` under `budget`.
fn cpu_serve_setup(
    budget: ServiceBudgetArgs,
    extra: &[&str],
) -> (
    tempfile::NamedTempFile,
    tempfile::TempDir,
    Result<ServeSetup<CpuBackend>, Box<dyn Error>>,
) {
    let fixture = crate::logit_digest::fixture::hybrid_model(Some(7));
    let root = tempfile::tempdir().expect("receipt root");
    let mut backend = CpuBackend::new();
    let memory =
        prepare_service_memory(&mut backend, BackendChoice::Cpu, budget).expect("service memory");
    let arguments = [
        "-m".to_owned(),
        fixture.path().display().to_string(),
        "--backend".to_owned(),
        "cpu".to_owned(),
        "--sessions".to_owned(),
        "2".to_owned(),
        "--receipt-dir".to_owned(),
        root.path().join("receipts").display().to_string(),
    ]
    .into_iter()
    .chain(extra.iter().map(|value| (*value).to_owned()))
    .collect::<Vec<_>>();
    let arguments = parse(&arguments).expect("serve arguments");
    let binding = test_serve_binding(&arguments);
    let setup = build_serve_setup(backend, arguments, binding, memory);
    (fixture, root, setup)
}

#[test]
fn cpu_dense_serve_requests_at_the_context_limit_stay_within_their_promises() {
    let (_fixture, _root, mut service) = cpu_dense_service();
    let page = usize::try_from(service.scheduler().policy().kv_page_tokens).expect("page");
    assert_eq!(service.executor().server.context_limit, 2 * page);
    for first in [1, 2, 3] {
        send_conversation(&mut service, first, page, page);
    }
}

#[test]
fn cpu_dense_serve_requests_of_every_prompt_length_stay_within_their_promises() {
    const CHUNK: usize = 8;
    let (_fixture, _root, mut service) = cpu_dense_service();
    let page = usize::try_from(service.scheduler().policy().kv_page_tokens).expect("page");
    let memory = service.scheduler().policy().request_memory;
    assert!(memory.metadata_token_bytes > 0);
    assert!(memory.metadata_bytes(6).unwrap() < memory.metadata_bytes(2 * page as u64).unwrap());
    let prompts = [1, 4, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK - 1];
    for (first, prompt_tokens) in (1..).zip(prompts) {
        send_conversation(&mut service, first, prompt_tokens, 2);
    }
    send_conversation(&mut service, 7, page, page);
}

#[cfg(feature = "metal")]
fn metal_budget_setup(model: &str, flags: &[&str]) -> ServeSetup<leone_metal::MetalBackend> {
    let path = std::env::var(model).expect("Metal test model");
    let mut args = vec![
        "-m",
        &path,
        "--backend",
        "metal",
        "--sessions",
        "4",
        "--batch-size",
        "1",
        "--prefill-chunk",
        "128",
    ];
    args.extend_from_slice(flags);
    let args = parse(&args.into_iter().map(str::to_owned).collect::<Vec<_>>()).unwrap();
    let mut backend = leone_metal::MetalBackend::new().unwrap();
    let memory = prepare_service_memory(
        &mut backend,
        args.backend,
        ServiceBudgetArgs {
            memory: args.memory_budget,
            host: args.host_memory_budget,
            kv_reservation: args.kv_reservation_budget,
        },
    )
    .unwrap();
    let binding = test_serve_binding(&args);
    build_serve_setup(backend, args, binding, memory).unwrap()
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires LEONE_METAL_MODEL and an idle Metal device"]
fn metal_dense_serve_covers_the_largest_decode_bucket() {
    let setup = metal_budget_setup("LEONE_METAL_MODEL", &["--context-limit", "3000"]);
    let transport = test_server_incoming_with(setup.request_timeout, setup.max_output_bytes);
    let mut service = scheduled_service(setup);
    let plan = planned_chat(&service.executor().server, &[1; 2049], 1);
    let mut chat = branch_group::admit_group_plan_with_transport(&mut service, plan, transport);
    let wire = run_queued_chat(&mut service, &mut chat);
    assert!(wire.starts_with("HTTP/1.1 200"), "{wire}");
    assert_within_resolved_bound(&service);
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires LEONE_METAL_QWEN35_MODEL and an idle Metal device"]
fn metal_qwen35_serve_charges_kv_scratch_once_across_sessions() {
    let setup = metal_budget_setup(
        "LEONE_METAL_QWEN35_MODEL",
        &[
            "--memory-budget-bytes",
            "9000000000",
            "--kv-reservation-budget-bytes",
            "1666366257",
        ],
    );
    let mut service = scheduled_service(setup);
    let server = &service.executor().server;
    let cached = server.memory.request_workspace.cached_bytes;
    assert_eq!(server.memory.session_memory.total_bytes(), cached);
    for name in ["first", "second", "first"] {
        let plan = session_chat(&service.executor().server, &[1; 29], 2, Some(name), None);
        send_plan(&mut service, plan);
    }
    let server = &service.executor().server;
    assert!(server.sessions.contains_key("first"));
    assert!(server.sessions.contains_key("second") || server.hibernated.contains_key("second"));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires models/Qwen3-8B-Q4_K_M.gguf and an idle CUDA device"]
fn cuda_qwen3_serve_requests_at_the_context_limit_stay_within_their_promises() {
    let model = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-8B-Q4_K_M.gguf");
    let mut backend = CudaBackend::new(0).expect("CUDA backend");
    let memory = prepare_service_memory(
        &mut backend,
        BackendChoice::Cuda,
        ServiceBudgetArgs::default(),
    )
    .expect("service memory");
    let setup = cuda_serve_setup(
        backend,
        memory,
        &[
            "-m".to_owned(),
            model.display().to_string(),
            "--sessions".to_owned(),
            "1".to_owned(),
            "--context-limit".to_owned(),
            "8192".to_owned(),
        ],
    );
    let mut service = scheduled_service(setup);
    let page = usize::try_from(service.scheduler().policy().kv_page_tokens).expect("page");
    send_conversation(&mut service, 1, 8192 - 2 * page, 2 * page);
    // After the first request the ledger holds about 0.7 MB above the cached workspaces,
    // so later requests stop one KV page short of the limit.
    for first in [2, 3] {
        send_conversation(&mut service, first, 8192 - 3 * page, 2 * page);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires models/Qwen3-8B-Q4_K_M.gguf and an idle CUDA device"]
fn cuda_qwen3_serve_short_and_chunk_edge_requests_stay_within_their_promises() {
    const CHUNK: usize = 256;
    let model = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-8B-Q4_K_M.gguf");
    let mut backend = CudaBackend::new(0).expect("CUDA backend");
    let memory = prepare_service_memory(
        &mut backend,
        BackendChoice::Cuda,
        ServiceBudgetArgs::default(),
    )
    .expect("service memory");
    let setup = cuda_serve_setup(
        backend,
        memory,
        &[
            "-m".to_owned(),
            model.display().to_string(),
            "--sessions".to_owned(),
            "1".to_owned(),
            "--context-limit".to_owned(),
            "8192".to_owned(),
            "--prefill-chunk".to_owned(),
            CHUNK.to_string(),
        ],
    );
    let mut service = scheduled_service(setup);
    let workspace = service.scheduler().policy().request_memory.workspace;
    assert!(workspace.bytes(4).unwrap() < workspace.bytes(CHUNK as u64).unwrap());
    let prompts = [1, 4, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK - 1];
    for (first, prompt_tokens) in (1..).zip(prompts) {
        send_conversation(&mut service, first, prompt_tokens, 64);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires models/Qwen3-8B-Q4_K_M.gguf and an idle CUDA device"]
fn cuda_qwen3_serve_decodes_eight_concurrent_requests_in_one_graph() {
    let model = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-8B-Q4_K_M.gguf");
    let mut backend = CudaBackend::new(0).expect("CUDA backend");
    let memory = prepare_service_memory(
        &mut backend,
        BackendChoice::Cuda,
        ServiceBudgetArgs::default(),
    )
    .expect("service memory");
    let setup = cuda_serve_setup(
        backend,
        memory,
        &[
            "-m".to_owned(),
            model.display().to_string(),
            "--sessions".to_owned(),
            "8".to_owned(),
            "--batch-size".to_owned(),
            "8".to_owned(),
            "--context-limit".to_owned(),
            "8192".to_owned(),
        ],
    );
    let timeout = setup.request_timeout;
    let output_bytes = setup.max_output_bytes;
    let mut service = scheduled_service(setup);
    let mut chats: Vec<_> = (1..=8)
        .map(|first| {
            let prompt: Vec<_> = (0..200).map(|index| first + index % 5).collect();
            let plan = planned_chat(&service.executor().server, &prompt, 64);
            let id = plan.completion_id.clone();
            let transport = test_server_incoming_with(timeout, output_bytes);
            let chat = branch_group::admit_group_plan_with_transport(&mut service, plan, transport);
            (id, chat)
        })
        .collect();
    while service.has_runnable_requests() {
        service.tick_batch(scheduler_now_ns()).expect("tick");
    }
    assert_eq!(service.scheduler().stats().max_batch_width, 8);
    for (id, chat) in &mut chats {
        let wire = read_test_response(&mut chat.client);
        assert!(wire.starts_with("HTTP/1.1 200"), "request {id}: {wire}");
        let response = branch_group::parsed_response(&wire);
        assert_eq!(response["id"], id.as_str());
        assert_eq!(response["usage"]["prompt_tokens"], 200);
        assert!(matches!(
            response["usage"]["completion_tokens"].as_u64(),
            Some(1..=64)
        ));
    }
    assert_within_resolved_bound(&service);
}

#[test]
fn cpu_dense_serve_prefix_reuse_from_a_longer_resident_stays_within_its_promise() {
    let (_fixture, _root, mut service) = cpu_dense_service_at(2, SOURCE_CONTEXT);
    let long = conversation_tokens(1, SOURCE_HISTORY);
    let plan = planned_chat(&service.executor().server, &long, 2);
    send_plan(&mut service, plan);
    let mut short = long[..8].to_vec();
    short.extend([9, 9]);
    let plan = planned_chat(&service.executor().server, &short, 2);
    assert!(matches!(plan.source, ChatPlanSource::PrefixReuse { .. }));
    send_plan(&mut service, plan);
}

#[test]
fn cpu_dense_serve_fork_of_a_longer_parent_stays_within_its_promise() {
    let (_fixture, _root, mut service) = cpu_dense_service_at(2, SOURCE_CONTEXT);
    let long = conversation_tokens(1, SOURCE_HISTORY);
    let plan = session_chat(&service.executor().server, &long, 2, Some("parent"), None);
    send_plan(&mut service, plan);
    let short = long[..8].to_vec();
    let plan = session_chat(&service.executor().server, &short, 2, None, Some("parent"));
    assert!(matches!(plan.source, ChatPlanSource::ExplicitFork { .. }));
    send_plan(&mut service, plan);
}

#[test]
fn cpu_dense_serve_wake_of_a_longer_hibernated_session_stays_within_its_promise() {
    let (_fixture, _root, mut service) = cpu_dense_service_at(1, SOURCE_CONTEXT);
    let long = conversation_tokens(1, SOURCE_HISTORY);
    let plan = session_chat(&service.executor().server, &long, 2, Some("long"), None);
    send_plan(&mut service, plan);
    hibernate_with_short_sessions(&mut service, &["other"]);
    assert!(service.executor().server.hibernated.contains_key("long"));
    let short = long[..8].to_vec();
    let plan = session_chat(&service.executor().server, &short, 2, Some("long"), None);
    send_plan(&mut service, plan);
}

fn displace_short_session(service: &mut ChatService<CpuBackend>) {
    hibernate_with_short_sessions(service, &["idle"]);
    let long = conversation_tokens(1, SOURCE_HISTORY);
    let plan = session_chat(&service.executor().server, &long, 2, Some("long"), None);
    send_plan(service, plan);
    assert!(service.executor().server.hibernated.contains_key("idle"));
}

#[test]
fn impossible_snapshot_keeps_the_idle_session() {
    let (_fixture, _root, mut service) = cpu_dense_service_at(1, SOURCE_CONTEXT);
    displace_short_session(&mut service);
    constrain_host(&service, 0);
    let server = &mut service.executor_mut().server;
    let error = server.hibernate_for_admission("long", &[]).unwrap_err();
    assert!(budget_error(&error).is_some());
    assert!(server.sessions.contains_key("long"));
    assert!(server.hibernated.contains_key("idle"));
}

#[test]
fn rejected_fork_returns_the_parent_to_hibernation() {
    let (_fixture, _root, mut service) = cpu_dense_service_at(1, SOURCE_CONTEXT);
    displace_short_session(&mut service);
    let server = &service.executor().server;
    let wake = server
        .runtime
        .wake_metadata_bytes(&server.hibernated["idle"].generation)
        .unwrap();
    let metadata = server.runtime.resident_metadata_bound(6).unwrap();
    constrain_host(&service, wake.max(metadata));
    let server = &mut service.executor_mut().server;
    let error = server
        .lease_available_fork_session("idle", 6)
        .err()
        .expect("long snapshot is too large");
    assert!(error
        .downcast_ref::<RuntimeError>()
        .and_then(budget_error)
        .is_some());
    assert!(server.sessions.contains_key("long"));
    assert_eq!(server.sessions.len(), server.max_sessions);
    assert!(server.hibernated.contains_key("idle"));
}

#[test]
fn cpu_dense_serve_reclaim_keeps_the_hibernated_source_it_promised() {
    let flags = ["--hibernated-sessions", "1"];
    let (_fixture, root, mut service) = cpu_dense_service_with_flags(1, SOURCE_CONTEXT, &flags);
    // A store at startup adds room for restore buffers and avoids the eviction.
    // On macOS, any store would retire the session instead of hibernating it.
    if !cfg!(target_os = "macos") {
        let (store, _, _) = SessionStore::open(root.path().join("sessions"), 16).expect("store");
        service.executor_mut().server.session_store = Some(store);
    }
    let long = displace_dense_session(&mut service);
    assert!(service.executor().server.hibernated.contains_key("long"));
    // Admission must evict "other" when its snapshot would displace the promised source.
    resume_dense_session(&mut service, &long);
    let server = &service.executor().server;
    assert_eq!(session_hibernations(server), 2);
    assert!(!server.hibernated.contains_key("other"));
}

#[test]
fn cpu_dense_serve_reclaim_resumes_a_persisted_source() {
    let flags = [
        "--session-store",
        "{root}/sessions",
        "--hibernated-sessions",
        "1",
    ];
    let (_fixture, _root, mut service) = cpu_dense_service_with_flags(1, SOURCE_CONTEXT, &flags);
    let long = displace_dense_session(&mut service);
    let server = &service.executor().server;
    assert!(server.has_persisted_session("long").expect("saved source"));
    // macOS retires a persisted session to free unified memory.
    assert_eq!(
        server.hibernated.contains_key("long"),
        !cfg!(target_os = "macos")
    );
    resume_dense_session(&mut service, &long);
}

fn displace_dense_session(service: &mut ChatService<CpuBackend>) -> Vec<u32> {
    let long = conversation_tokens(1, SOURCE_HISTORY);
    let plan = session_chat(&service.executor().server, &long, 2, Some("long"), None);
    send_plan(service, plan);
    let other = conversation_tokens(2, SOURCE_HISTORY);
    let plan = session_chat(&service.executor().server, &other, 2, Some("other"), None);
    send_plan(service, plan);
    let server = &service.executor().server;
    assert!(!server.sessions.contains_key("long"));
    long
}

fn resume_dense_session(service: &mut ChatService<CpuBackend>, long: &[u32]) {
    let server = &service.executor().server;
    let plan = session_chat(server, &long[..8], 2, Some("long"), None);
    send_plan(service, plan);
    assert!(service.executor().server.sessions.contains_key("long"));
}

#[test]
fn cpu_dense_serve_fork_of_a_longer_hibernated_parent_stays_within_its_promise() {
    let (_fixture, _root, mut service) = cpu_dense_service_at(2, SOURCE_CONTEXT);
    let long = conversation_tokens(1, SOURCE_HISTORY);
    let plan = session_chat(&service.executor().server, &long, 2, Some("parent"), None);
    send_plan(&mut service, plan);
    hibernate_with_short_sessions(&mut service, &["other", "third"]);
    assert!(service.executor().server.hibernated.contains_key("parent"));
    let short = long[..8].to_vec();
    let plan = session_chat(&service.executor().server, &short, 2, None, Some("parent"));
    assert!(matches!(plan.source, ChatPlanSource::ExplicitFork { .. }));
    send_plan(&mut service, plan);
}

/// Serves one four-token conversation in each of `sessions` to hibernate older sessions.
fn hibernate_with_short_sessions<B: Backend>(service: &mut ChatService<B>, sessions: &[&str]) {
    for (first, session) in (2..).zip(sessions) {
        let prompt = conversation_tokens(first, 4);
        let plan = session_chat(&service.executor().server, &prompt, 2, Some(session), None);
        send_plan(service, plan);
    }
}

#[test]
fn cpu_dense_serve_restore_of_a_longer_persisted_session_stays_within_its_promise() {
    restore_longer_persisted_session(8, PERSISTED_CONTEXT, SOURCE_HISTORY);
}

#[test]
fn cpu_dense_serve_restore_near_the_context_limit_stays_within_its_promise() {
    // A history near the limit leaves almost no gap between the lease and its promise, and
    // 80 sessions make room for the session reference read and parse buffers.
    restore_longer_persisted_session(80, 512, 512 - 64);
}

#[test]
fn cpu_dense_serve_one_session_restores_a_persisted_session_near_the_context_limit() {
    let flags = ["--session-store", "{root}/sessions"];
    let (_fixture, _root, mut service) = cpu_dense_service_with_flags(1, 512, &flags);
    let long = conversation_tokens(1, 512 - 64);
    let plan = session_chat(&service.executor().server, &long, 2, Some("long"), None);
    send_plan(&mut service, plan);
    let server = &mut service.executor_mut().server;
    server.sessions.remove("long");
    assert!(server
        .has_persisted_session("long")
        .expect("persisted lookup"));
    let short = long[..8].to_vec();
    let plan = session_chat(&service.executor().server, &short, 2, Some("long"), None);
    send_plan(&mut service, plan);
}

/// Persists a `history`-token session and continues it with an 8-token prompt.
///
/// The store bounds archives at the context limit, as `leone serve` configures it.
fn restore_longer_persisted_session(sessions: usize, context: u32, history: usize) {
    let (_fixture, root, mut service) = cpu_dense_service_at(sessions, context);
    let archive_limit = session_archive_json_bound(context as usize).expect("archive limit");
    let (store, _, _) =
        SessionStore::open_with_archive_limit(root.path().join("sessions"), 16, archive_limit)
            .expect("store");
    service.executor_mut().server.session_store = Some(store);
    let long = conversation_tokens(1, history);
    let plan = session_chat(&service.executor().server, &long, 2, Some("long"), None);
    send_plan(&mut service, plan);
    let server = &mut service.executor_mut().server;
    let mut stored = server.sessions.remove("long");
    persist_chat_session(server, "long", &mut stored, false).expect("persist");
    server.sessions.remove("long");
    let short = long[..8].to_vec();
    let plan = session_chat(&service.executor().server, &short, 2, Some("long"), None);
    send_plan(&mut service, plan);
}

/// Model context of the persisted restore test.
///
/// Eight sessions at this context leave room for the session reference read and parse
/// buffers that a restore promises.
const PERSISTED_CONTEXT: u32 = 8192;

#[test]
fn cpu_dense_serve_speculation_at_the_widest_verifier_stays_within_its_promise() {
    let (_fixture, _root, mut service) = cpu_dense_service_with(2);
    let page = usize::try_from(service.scheduler().policy().kv_page_tokens).expect("page");
    // The prompts of 40 tokens end their context on a KV page boundary at the context limit.
    assert_eq!((40 + 24) % page, 0);
    let shapes = [
        (1, 20, json!({"draft_tokens": 7})),
        (2, 40, json!({"draft_tokens": 7})),
        (3, 40, json!({"adaptive_speculation": true})),
    ];
    for (first, prompt, speculation) in shapes {
        let server = &service.executor().server;
        let mut request = json!({"model": server.model_id, "messages": [], "max_tokens": 24});
        request
            .as_object_mut()
            .expect("request object")
            .extend(speculation.as_object().expect("speculation object").clone());
        let request: ChatRequest = serde_json::from_value(request).expect("chat request");
        let prompt = conversation_tokens(first, prompt);
        let plan = request_chat(server, request, &prompt, None, None);
        assert!(matches!(
            plan.options.speculation,
            Speculation::Suffix(_) | Speculation::Adaptive(_)
        ));
        send_plan(&mut service, plan);
    }
}

/// Model context of the source-history tests.
const SOURCE_CONTEXT: u32 = 512;
/// Prompt tokens of the long source session, far above the short request's context.
const SOURCE_HISTORY: usize = 400;

fn conversation_tokens(first: u32, tokens: usize) -> Vec<u32> {
    (0..tokens).map(|index| first + index as u32 % 5).collect()
}

/// Serves the dense CPU fixture with `--sessions 1 --context-limit 64`.
///
/// The limit is two dense KV pages, so a page-aligned prompt and output promise exactly the
/// ledger's KV bytes.
fn cpu_dense_service() -> (
    tempfile::NamedTempFile,
    tempfile::TempDir,
    ChatService<CpuBackend>,
) {
    cpu_dense_service_with(1)
}

/// Serves the dense CPU fixture with `--context-limit 64` and `sessions` sessions.
fn cpu_dense_service_with(
    sessions: usize,
) -> (
    tempfile::NamedTempFile,
    tempfile::TempDir,
    ChatService<CpuBackend>,
) {
    cpu_dense_service_at(sessions, 64)
}

/// Serves the dense CPU fixture with a `context` model context and context limit.
fn cpu_dense_service_at(
    sessions: usize,
    context: u32,
) -> (
    tempfile::NamedTempFile,
    tempfile::TempDir,
    ChatService<CpuBackend>,
) {
    cpu_dense_service_with_flags(sessions, context, &[])
}

/// Serves the dense CPU fixture with extra `leone serve` flags. `{root}` names the temp root.
fn cpu_dense_service_with_flags(
    sessions: usize,
    context: u32,
    flags: &[&str],
) -> (
    tempfile::NamedTempFile,
    tempfile::TempDir,
    ChatService<CpuBackend>,
) {
    let fixture = tempfile::NamedTempFile::new().expect("dense GGUF fixture");
    crate::bench_branches::fixture::write_model_with_context(fixture.path(), context);
    let root = tempfile::tempdir().expect("receipt root");
    let mut backend = CpuBackend::new();
    let memory = prepare_service_memory(
        &mut backend,
        BackendChoice::Cpu,
        ServiceBudgetArgs::default(),
    )
    .expect("service memory");
    let mut arguments = vec![
        "-m".to_owned(),
        fixture.path().display().to_string(),
        "--backend".to_owned(),
        "cpu".to_owned(),
        "--sessions".to_owned(),
        sessions.to_string(),
        "--context-limit".to_owned(),
        context.to_string(),
        "--receipt-dir".to_owned(),
        root.path().join("receipts").display().to_string(),
    ];
    let root_path = root.path().display().to_string();
    arguments.extend(flags.iter().map(|flag| flag.replace("{root}", &root_path)));
    let arguments = parse(&arguments).expect("serve arguments");
    let binding = test_serve_binding(&arguments);
    let setup = build_serve_setup(backend, arguments, binding, memory).expect("serve setup");
    (fixture, root, scheduled_service(setup))
}

/// Sends one new conversation that fills the context limit and checks its promise.
fn send_at_limit(service: &mut ChatService<CpuBackend>, first: u32) {
    let context = service.executor().server.context_limit;
    send_conversation(service, first, context - 2, 2);
}

/// Sends one new conversation with a `prompt_tokens` prompt and checks its promise.
fn send_conversation<B: Backend>(
    service: &mut ChatService<B>,
    first: u32,
    prompt_tokens: usize,
    max_tokens: usize,
) {
    let prompt: Vec<_> = (0..prompt_tokens)
        .map(|index| first + index as u32 % 5)
        .collect();
    let plan = planned_chat(&service.executor().server, &prompt, max_tokens);
    send_plan(service, plan);
}

/// Sends one planned chat and checks its promise.
fn send_plan<B: Backend>(service: &mut ChatService<B>, plan: ChatPlan) {
    let session = plan.session_id.clone();
    let mut chat = branch_group::admit_group_plan(service, plan);
    let wire = run_queued_chat(service, &mut chat);
    assert!(
        wire.starts_with("HTTP/1.1 200"),
        "session {session}: {wire}"
    );
    assert_within_resolved_bound(service);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf and an idle CUDA device"]
fn cuda_qwen35_gate_two_serve_admits_32k_calibration_and_branches() {
    run_gate_two_shape(32_768);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf and an idle CUDA device"]
fn cuda_qwen35_gate_two_serve_admits_128k_calibration_and_branches() {
    run_gate_two_shape(131_072);
}

/// Checks that no request outgrew its promise and that the ledger stayed within its limit.
fn assert_within_resolved_bound<B: Backend>(service: &ChatService<B>) {
    let memory = &service.executor().server.memory;
    assert_eq!(memory.session_memory.peak_promise_overrun_bytes(), 0);
    assert!(memory.session_memory.peak_bytes() <= memory.logical_kv_reservation);
}

#[cfg(feature = "cuda")]
fn cuda_serve_setup<B: Backend>(
    backend: B,
    memory: ServerMemory,
    arguments: &[String],
) -> ServeSetup<B> {
    let arguments = parse(arguments).expect("serve arguments");
    let binding = test_serve_binding(&arguments);
    build_serve_setup(backend, arguments, binding, memory).expect("serve setup")
}

fn scheduled_service<B: Backend>(setup: ServeSetup<B>) -> ChatService<B> {
    let policy = server_scheduler_policy(&setup.server, setup.max_sessions, setup.batch_size)
        .expect("scheduler policy");
    ScheduledService::new(policy, test_server_executor_from_server(setup.server)).expect("service")
}

/// Plans one chat over `prompt` with the options and session selection `leone serve` uses.
fn planned_chat<B: Backend>(server: &Server<B>, prompt: &[u32], max_tokens: usize) -> ChatPlan {
    session_chat(server, prompt, max_tokens, None, None)
}

/// Plans one chat in `session`, or a fork of `parent`, as `leone serve` does.
fn session_chat<B: Backend>(
    server: &Server<B>,
    prompt: &[u32],
    max_tokens: usize,
    session: Option<&str>,
    parent: Option<&str>,
) -> ChatPlan {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": server.model_id,
        "messages": [],
        "max_tokens": max_tokens,
    }))
    .expect("chat request");
    request_chat(server, request, prompt, session, parent)
}

/// Plans `request` over `prompt` in `session`, or a fork of `parent`, as `leone serve` does.
fn request_chat<B: Backend>(
    server: &Server<B>,
    request: ChatRequest,
    prompt: &[u32],
    session: Option<&str>,
    parent: Option<&str>,
) -> ChatPlan {
    let options = chat_plan_options(server, &request, prompt).expect("chat options");
    let (session_id, source) =
        chat_plan_session(server, session, parent, prompt, &options).expect("chat session");
    let prefix_reused_tokens =
        scheduler_prefix_reused_tokens(server, &session_id, &source, prompt, &options)
            .expect("prefix credit");
    let mut plan = test_chat_plan(&session_id, source, prompt, options);
    plan.request = request;
    plan.prefix_reused_tokens = prefix_reused_tokens;
    plan.completion_id = new_completion_id();
    plan.request_sha256 = sha256_bytes(plan.completion_id.as_bytes());
    plan
}

/// Replays the gate 2 request order against `leone serve --sessions 5`.
///
/// The order is the harness order: sizing probes with one output token, a warm
/// primer, a warm group of five branches, and a cold group of five branches.
#[cfg(feature = "cuda")]
fn run_gate_two_shape(target: usize) {
    let root = tempfile::tempdir().expect("receipt root");
    let mut gate = GateTwoService::new(root.path(), target);
    gate.send(&gate.text("calibration", 0), 1, 1);
    gate.send(&gate.text("calibration", target * 7 / 8), 1, 1);
    let calibrated = gate.text("calibration", target);
    gate.send(&calibrated, 1, 1);
    let warm = gate.text("warm", target);
    gate.send(&warm, 1, 1);
    gate.send(&warm, GATE_TWO_BRANCHES, GATE_TWO_OUTPUT_TOKENS);
    let cold = gate.text("cold", target);
    gate.send(&cold, GATE_TWO_BRANCHES, GATE_TWO_OUTPUT_TOKENS);
}

#[cfg(feature = "cuda")]
struct GateTwoService {
    service: ChatService<CudaBackend>,
    target: usize,
}

#[cfg(feature = "cuda")]
impl GateTwoService {
    fn new(root: &Path, target: usize) -> Self {
        let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf");
        let context = target + GATE_TWO_OUTPUT_TOKENS + GATE_TWO_TOLERANCE_TOKENS;
        let mut backend = CudaBackend::new(0).expect("CUDA backend");
        let memory = prepare_service_memory(
            &mut backend,
            BackendChoice::Cuda,
            ServiceBudgetArgs::default(),
        )
        .expect("service memory");
        let setup = cuda_serve_setup(
            backend,
            memory,
            &[
                "-m".to_owned(),
                model.display().to_string(),
                "--sessions".to_owned(),
                GATE_TWO_BRANCHES.to_string(),
                "--context-limit".to_owned(),
                context.to_string(),
                "--receipt-dir".to_owned(),
                root.join("receipts").display().to_string(),
            ],
        );
        let service = scheduled_service(setup);
        Self { service, target }
    }

    /// Returns a user message whose chat prompt has at most `tokens` tokens.
    ///
    /// The bound is exact for `tokens` at or above the template overhead.
    fn text(&self, nonce: &str, tokens: usize) -> String {
        let header = format!("Document nonce {nonce}-{}\n", self.target);
        let (mut low, mut high) = (0_usize, tokens.max(1));
        while low < high {
            let words = (low + high).div_ceil(2);
            if self.prompt_tokens(&gate_two_body(&header, words)) <= tokens {
                low = words;
            } else {
                high = words - 1;
            }
        }
        gate_two_body(&header, low)
    }

    fn prompt_tokens(&self, text: &str) -> usize {
        let server = &self.service.executor().server;
        let request = gate_two_request(&server.model_id, text, 1, 1);
        let request: ChatRequest = serde_json::from_value(request).expect("chat request");
        let model = server.runtime.model();
        request_prompt_tokens(model.tokenizer(), model.config(), &request)
            .expect("prompt tokens")
            .len()
    }

    fn send(&mut self, text: &str, choices: usize, max_tokens: usize) {
        let model_id = self.service.executor().server.model_id.clone();
        let body = gate_two_request(&model_id, text, choices, max_tokens);
        let (_transport, mut client, mut incoming) =
            test_server_incoming_with(Duration::from_secs(3600), 1 << 26);
        incoming.request.method = "POST".to_owned();
        incoming.request.path = "/v1/chat/completions".to_owned();
        incoming.request.body = serde_json::to_vec(&body).expect("request body");
        admit_incoming_request(&mut self.service, incoming).expect("admit request");
        while self.service.has_runnable_requests() {
            self.service.tick_batch(scheduler_now_ns()).expect("tick");
        }
        let wire = read_test_response(&mut client);
        let (head, payload) = wire.split_once("\r\n\r\n").expect("HTTP response");
        assert!(head.starts_with("HTTP/1.1 200"), "{wire}");
        let value: Value = serde_json::from_str(payload).expect("response JSON");
        let results = value["choices"].as_array().expect("choices");
        assert_eq!(results.len(), choices);
        for result in results {
            assert_eq!(result["finish_reason"], "length", "{result}");
        }
        assert_within_resolved_bound(&self.service);
    }
}

#[cfg(feature = "cuda")]
fn gate_two_body(header: &str, words: usize) -> String {
    let mut text = header.to_owned();
    let mut state = 0x9e37_79b9_u32;
    for _ in 0..words {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        text.push_str(GATE_TWO_WORDS[(state >> 24) as usize % GATE_TWO_WORDS.len()]);
        text.push(' ');
    }
    text
}

#[cfg(feature = "cuda")]
fn gate_two_request(model: &str, text: &str, choices: usize, max_tokens: usize) -> Value {
    json!({
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0.8,
        "top_p": 0.95,
        "seed": 0,
        "max_tokens": max_tokens,
        "ignore_eos": true,
        "enable_thinking": false,
        "n": choices,
    })
}

#[cfg(feature = "cuda")]
const GATE_TWO_WORDS: [&str; 16] = [
    "river", "stone", "ledger", "copper", "window", "harbor", "signal", "orchard", "lantern",
    "meadow", "anchor", "canvas", "thread", "summit", "valley", "engine",
];
