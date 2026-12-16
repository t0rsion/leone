use super::*;
use crate::sessions::reuse_class_name;
use leone::SessionReuseClass;

mod audit_digests;
mod branch_group;
mod checkpoint;
mod control;
mod executor_dispatch;
mod generation_prompt;
mod http_transport;
mod ignore_eos;
mod json_output;
mod model_policy;
mod observed_cpu;
mod prefix_reuse;
mod request_validation;
mod scheduler_gate;
mod serve_budget;
mod serve_config;
mod serve_receipts;
mod service_endpoints;
mod service_trace;
mod session_fork;
mod speculation;
mod stop_sequences;
mod store_discards;
mod store_metadata_leases;
mod store_publication;
mod store_recovery;
mod store_retention;
mod stream_wire;
mod template_fixtures;
mod template_utf8;
mod tool_calls;

use crate::service_memory::{HostMemoryObservation, HostMemorySemantics, HostMemorySource};
use std::net::TcpListener;
use std::num::NonZeroU64;

const MODEL: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn cpu_fixture() -> tempfile::NamedTempFile {
    let mut file = tempfile::NamedTempFile::new().expect("CPU GGUF fixture");
    file.write_all(&super::cpu_fixture_support::bytes())
        .expect("write CPU GGUF fixture");
    file
}

fn cpu_chat_fixture() -> tempfile::NamedTempFile {
    let mut fixture = tempfile::NamedTempFile::new().unwrap();
    let mut tokens: Vec<_> = (0..256).map(|i| format!("tok{i}")).collect();
    for (i, byte) in (b'!'..=b'~').enumerate() {
        tokens[i] = char::from(byte).to_string();
    }
    for (i, token) in ["Ġ", "Ċ", IM_START, "<|im_end|>", "<|endoftext|>"]
        .into_iter()
        .enumerate()
    {
        tokens[94 + i] = token.into();
    }
    fixture
        .write_all(&cpu_fixture_support::bytes_with_tokens(&tokens))
        .unwrap();
    fixture
}

pub(super) fn cpu_fixture_model(root: &Path) -> PathBuf {
    let model = root.join("model.gguf");
    fs::write(&model, super::cpu_fixture_support::bytes()).expect("write CPU GGUF fixture");
    model
}

fn cpu_options(max_tokens: usize) -> GenerateOptions {
    let mut options = GenerateOptions::greedy(max_tokens);
    options.decode_execution = leone::DecodeExecution::Eager;
    options.prefill_chunk_tokens = 4;
    options
}

fn install_test_archives<B: Backend>(server: &mut Server<B>, archives: Vec<LoadedSessionArchive>) {
    for loaded in archives {
        server
            .persisted
            .insert(
                loaded.session_id,
                PersistedArchiveEntry {
                    archive: loaded.archive,
                    _allocation: loaded.allocation,
                },
            )
            .expect("persisted archive table capacity");
    }
}

fn test_server_memory() -> ServerMemory {
    let limit = NonZeroU64::new(1 << 40).expect("test memory limit");
    let policy = resolve_policy(
        ServiceBudgetArgs {
            memory: BudgetRequest::Bytes(limit),
            host: BudgetRequest::Bytes(limit),
            kv_reservation: BudgetRequest::Bytes(limit),
        },
        ServiceMemoryInputs {
            topology: PolicyMemoryTopology::Cpu,
            backend: BackendCapacityObservation::Cpu,
            host: HostMemoryObservation::Available {
                total_bytes: 1 << 50,
                available_bytes: 1 << 50,
                source: HostMemorySource::LinuxMeminfo,
                semantics: HostMemorySemantics::KernelAvailableEstimate,
            },
            backend_owned_bytes: 0,
            host_owned_bytes: 0,
        },
    )
    .expect("test memory policy");
    let mut memory = ServerMemory::with_topology(
        policy,
        PolicyMemoryTopology::Cpu,
        HostMemoryLedger::new(policy.host_budget()),
    );
    memory.logical_kv_reservation = 1 << 20;
    memory
}

fn shared_test_server_memory(limit: NonZeroU64) -> ServerMemory {
    let policy = resolve_policy(
        ServiceBudgetArgs {
            memory: BudgetRequest::Bytes(limit),
            host: BudgetRequest::Bytes(limit),
            kv_reservation: BudgetRequest::Auto,
        },
        ServiceMemoryInputs {
            topology: PolicyMemoryTopology::Cpu,
            backend: BackendCapacityObservation::Cpu,
            host: HostMemoryObservation::Available {
                total_bytes: limit.get(),
                available_bytes: limit.get(),
                source: HostMemorySource::LinuxMeminfo,
                semantics: HostMemorySemantics::KernelAvailableEstimate,
            },
            backend_owned_bytes: 0,
            host_owned_bytes: 0,
        },
    )
    .expect("shared test memory policy");
    let root = MemoryTrackerRoot::new(policy.shared_budget().expect("shared budget"));
    let host = HostMemoryLedger::child(policy.host_budget(), root);
    ServerMemory::with_topology(policy, PolicyMemoryTopology::Cpu, host)
}

pub(super) fn fill_host_budget(server: &Server<CpuBackend>) -> MemoryAllocation {
    let accounting = server.memory.host.snapshot();
    let MemoryBudget::Bytes(limit) = accounting.budget else {
        panic!("test host budget is finite");
    };
    let owned = accounting
        .live_bytes
        .checked_add(accounting.reserved_bytes)
        .expect("host accounting sum");
    server
        .memory
        .host
        .allocate(
            limit
                .get()
                .checked_sub(owned)
                .expect("available host budget"),
        )
        .expect("fill host budget")
}

fn cpu_server(model: &Path) -> Server<CpuBackend> {
    fixture_server(Runtime::load(CpuBackend::new(), model).expect("load CPU fixture"))
}

fn fixture_server<B: Backend>(runtime: Runtime<B>) -> Server<B> {
    let memory = test_server_memory();
    let persisted_tables =
        allocate_persisted_cache_tables(&memory, 16).expect("persisted cache tables");
    Server {
        runtime,
        model_id: "fixture".to_owned(),
        registry_model_id: None,
        model_sha256: Some(MODEL.to_owned()),
        sessions: HashMap::new(),
        hibernated: HashMap::new(),
        persisted: persisted_tables.entries,
        _persisted_table_allocation: persisted_tables.allocation,
        persisted_cache_limit: 16,
        session_store: None,
        max_sessions: 8,
        max_choices: NonZeroUsize::MIN,
        max_hibernated_sessions: 8,
        clock: 0,
        kv_cache_dtype: KvCacheDtype::F16,
        #[cfg(feature = "cuda")]
        execution_plan: None,
        prefill_chunk_tokens: 4,
        context_limit: 64,
        audit_digests: false,
        receipt_signer: None,
        memory,
        cors_origins: Vec::new(),
        proxy_origin: None,
        metrics: ServerMetrics::new().expect("test metrics"),
        identity: ServiceIdentity::new("test-service", MODEL, Some(MODEL.to_owned()), 1)
            .expect("test identity"),
        test_finalize_delay: None,
        test_group_trim_start: None,
    }
}

/// Binds a serve setup to `MODEL` and signs receipts with the zero test key.
fn test_serve_binding(arguments: &ServeArgs) -> ServeBinding {
    ServeBinding {
        receipt_signer: arguments.receipts.as_ref().map(|config| {
            ReceiptSigner::new(config.directory.clone(), SigningKey::from_bytes(&[0; 32]))
        }),
        model_sha256: Some(MODEL.to_owned()),
        registry_model_id: None,
    }
}

fn resident_cpu_source(server: &mut Server<CpuBackend>, id: &str, options: GenerateOptions) {
    let prompt = [1, 2, 3, 4];
    let mut generation = GenerationSession::new();
    server
        .runtime
        .generate_session_tokens(&mut generation, &prompt, options, |_| Ok(()), || false)
        .expect("generate CPU fixture source");
    let mut stored = StoredSession {
        generation,
        metadata_allocation: None,
        reference_lease: None,
        last_used: 1,
    };
    let context_tokens = stored.generation.evaluated_tokens().len();
    server
        .ensure_resident_metadata(&mut stored, context_tokens)
        .expect("resident metadata lease");
    server.sessions.insert(id.to_owned(), stored);
}

fn populated_cpu_checkpoint() -> leone::GenerationCheckpoint {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    resident_cpu_source(&mut server, "checkpoint", cpu_options(1));
    server
        .sessions
        .remove("checkpoint")
        .expect("populated checkpoint")
        .generation
        .checkpoint()
}

fn persisted_cpu_server_default(label: &str) -> (PathBuf, Server<CpuBackend>) {
    let root = std::env::temp_dir().join(format!("leone-{label}-{}", Uuid::new_v4()));
    let (store, persisted, clock) = SessionStore::open(root.clone(), 8).expect("new store");
    let empty = GenerationSession::<CpuBackend>::new().checkpoint();
    store
        .persist("session", MODEL, empty, 1)
        .expect("persist session");
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    server.session_store = Some(store);
    install_test_archives(&mut server, persisted);
    server.clock = clock;
    (root, server)
}

fn test_chat_plan(
    session_id: &str,
    source: ChatPlanSource,
    prompt_tokens: &[u32],
    options: GenerateOptions,
) -> ChatPlan {
    ChatPlan {
        request: serde_json::from_value(json!({
            "model": "fixture",
            "messages": []
        }))
        .expect("fixture request"),
        stop_sequences: Vec::new(),
        prompt_tokens: prompt_tokens.to_vec(),
        options,
        session_id: session_id.to_owned(),
        source,
        prefix_reused_tokens: 0,
        request_sha256: String::new(),
        created: 0,
        completion_id: String::new(),
        cors_origin: None,
    }
}

fn usage_stream_wire(
    request: ChatRequest,
    speculation_disabled_reason: Option<SpeculationDisabledReason>,
) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind usage listener");
    let mut client = TcpStream::connect(listener.local_addr().expect("usage listener address"))
        .expect("connect usage client");
    let (mut server, _) = listener.accept().expect("accept usage client");
    write_chat_headers_io(&mut server, "session", "chatcmpl-usage", 1, "leone", None)
        .expect("write usage headers");
    let context = ChatResponseContext {
        output: ChoiceOutput::default(),
        request: &request,
        session_id: "session".to_owned(),
        completion_id: "chatcmpl-usage".to_owned(),
        created: 1,
        request_sha256: "0".repeat(64),
        seed: 0,
        model_id: "leone".to_owned(),
        cors_origin: None,
    };
    let generated = ChatGeneration {
        audit: None,
        prompt_tokens: vec![1],
        tokens: vec![2],
        request_replay: Some(leone::SessionReplay {
            reuse_class: leone::SessionReuseClass::Cold,
            cached_tokens: 0,
            reused_tokens: 0,
            replayed_tokens: 0,
            computed_tokens: 1,
        }),
        cancelled: false,
        stop: None,
        eos: true,
        prefill: Default::default(),
        telemetry: ChatTelemetry {
            prefill_chunks: 0,
            prefill_tokens: 0,
            decode_quanta: 1,
            phase_trace: vec![DispatchKind::Decode],
        },
    };
    let details = ChatResponseDetails {
        decoded_content: Some("answer".to_owned()),
        generated_tool_calls: None,
        finish_reason: "stop".to_owned(),
        speculation_disabled_reason,
    };
    let receipt = ResponseReceipt::sign(
        ResponseClaim {
            schema_version: RESPONSE_SCHEMA_V1,
            receipt_id: Uuid::new_v4(),
            created_utc: Timestamp::now(),
            engine_version: "test".to_owned(),
            model_sha256: "1".repeat(64),
            request_sha256: "2".repeat(64),
            prompt_tokens_sha256: "3".repeat(64),
            response_tokens_sha256: "4".repeat(64),
            transcript_sha256: "5".repeat(64),
            seed: 0,
            prompt_tokens: 1,
            generated_tokens: 1,
            finish_reason: "stop".to_owned(),
            cancelled: false,
            prefill: None,
            session: SessionReplayRecord {
                session_id: "session".to_owned(),
                reuse_class: "new".to_owned(),
                cached_tokens: 0,
                reused_tokens: 0,
                replayed_tokens: 0,
                computed_tokens: 1,
            },
            sampler_definition: None,
            branch_group: None,
            audit: None,
        },
        &SigningKey::from_bytes(&[7; 32]),
    )
    .expect("sign usage receipt");
    let mut streamed = Utf8Stream::default();
    streamed.push(b"answer");
    write_choice_response(
        &mut server,
        &context,
        &mut streamed,
        &generated,
        &details,
        Some(&receipt),
    )
    .expect("write usage response");
    drop(server);
    let mut response = String::new();
    client
        .read_to_string(&mut response)
        .expect("read usage response");
    response
}

struct QueuedChat {
    _transport: Transport<HttpRequest>,
    client: TcpStream,
    request_id: RequestId,
    cancellation: Cancellation,
}

pub(super) fn cpu_chat_service(root: &Path, model: &Path) -> ChatService<CpuBackend> {
    cpu_chat_service_with_batch(root, model, 1)
}

pub(super) fn cpu_chat_service_with_batch(
    root: &Path,
    model: &Path,
    batch_size: usize,
) -> ChatService<CpuBackend> {
    cpu_chat_service_with_options(root, model, batch_size, NonZeroUsize::MIN, None)
}

pub(super) fn cpu_chat_service_with_options(
    root: &Path,
    model: &Path,
    batch_size: usize,
    max_choices: NonZeroUsize,
    logical_kv_reservation: Option<u64>,
) -> ChatService<CpuBackend> {
    let mut executor = test_server_executor_from_server(cpu_server(model));
    executor.server.receipt_signer = Some(ReceiptSigner::new(
        root.join("receipts"),
        SigningKey::from_bytes(&[0; 32]),
    ));
    executor.server.max_choices = max_choices;
    if let Some(capacity) = logical_kv_reservation {
        executor.server.memory.logical_kv_reservation = capacity;
    }
    let policy =
        server_scheduler_policy(&executor.server, 4, batch_size).expect("scheduler policy");
    ScheduledService::new(policy, executor).expect("service")
}

fn admit_planned_chat(
    service: &mut ChatService<CpuBackend>,
    requested_session: Option<&str>,
    fork_parent: Option<&str>,
    prompt: &[u32],
    options: &GenerateOptions,
) -> QueuedChat {
    let (transport, client, incoming) = test_server_incoming();
    let request_id = RequestId(incoming.request_id);
    let wire = format!("chatcmpl-queued-{}", request_id.0);
    let executor = service.executor_mut();
    let server = &mut executor.server;
    server
        .metrics
        .request_started(request_id, incoming.received_at_ns);
    let (session_id, source) =
        chat_plan_session(server, requested_session, fork_parent, prompt, options)
            .expect("chat plan");
    let credit = scheduler_prefix_reused_tokens(server, &session_id, &source, prompt, options)
        .expect("plan credit");
    let mut plan = test_chat_plan(&session_id, source, prompt, options.clone());
    plan.prefix_reused_tokens = credit;
    plan.completion_id = wire.clone();
    plan.request_sha256 = sha256_bytes(wire.as_bytes());
    let spec =
        scheduled_chat_spec(server, request_id, &plan, incoming.deadline).expect("chat spec");
    let cancellation = incoming.cancellation.clone();
    admit_pending_chat(service, spec, pending_test_chat(incoming, plan)).expect("admit chat");
    QueuedChat {
        _transport: transport,
        client,
        request_id,
        cancellation,
    }
}

fn run_queued_chat<B: Backend>(service: &mut ChatService<B>, chat: &mut QueuedChat) -> String {
    while service.has_runnable_requests() {
        service.tick_batch(scheduler_now_ns()).expect("tick");
    }
    read_test_response(&mut chat.client)
}

fn response_receipt(response: &str) -> ResponseReceipt {
    let (_, body) = response.split_once("\r\n\r\n").expect("HTTP response");
    let value: Value = serde_json::from_str(body).expect("response JSON");
    serde_json::from_value(value["leone_receipt"].clone()).expect("response receipt")
}

fn isolated_cpu_tokens(
    runtime: &mut Runtime<CpuBackend>,
    prompt: &[u32],
    options: &GenerateOptions,
) -> Vec<u32> {
    runtime
        .generate_session_tokens(
            &mut GenerationSession::new(),
            prompt,
            options.clone(),
            |_| Ok(()),
            || false,
        )
        .expect("isolated CPU oracle")
        .tokens
}

struct TestTensor {
    name: &'static str,
    shape: Vec<u64>,
    dtype: u32,
    data: Vec<u8>,
}

fn test_server_root(label: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("leone-server-{label}-{}", Uuid::new_v4()));
    fs::create_dir_all(&root).expect("test server root");
    root
}

fn remove_test_server_root(root: PathBuf) {
    fs::remove_dir_all(root).expect("remove test server root");
}

fn test_server_fixture(
    label: &str,
    finalize_delay: Option<Duration>,
) -> (PathBuf, ServerExecutor<CpuBackend>) {
    let root = test_server_root(label);
    let model = root.join("model.gguf");
    write_test_server_model(&model);
    let executor = test_server_executor(&model, &root.join("receipts"), finalize_delay);
    (root, executor)
}

fn test_server_executor(
    model: &Path,
    receipts: &Path,
    finalize_delay: Option<Duration>,
) -> ServerExecutor<CpuBackend> {
    let mut server = cpu_server(model);
    server.model_id = "tiny".to_owned();
    server.max_sessions = 4;
    server.max_hibernated_sessions = 4;
    server.context_limit = 16;
    server.receipt_signer = Some(ReceiptSigner::new(
        receipts.to_owned(),
        SigningKey::from_bytes(&[7; 32]),
    ));
    server.test_finalize_delay = finalize_delay;
    test_server_executor_from_server(server)
}

fn test_server_executor_from_server<B: Backend>(server: Server<B>) -> ServerExecutor<B> {
    let trace = ServiceTraceRecorder::new(
        &server.runtime,
        MetricsMemoryTopology::BackendChildFallback,
        None,
    );
    ServerExecutor {
        audits: audits::AuditQueue::default(),
        server,
        tasks: BTreeMap::new(),
        terminal_outputs: VecDeque::new(),
        trace,
    }
}

fn test_server_incoming() -> (Transport<HttpRequest>, TcpStream, Incoming<HttpRequest>) {
    test_server_incoming_with(Duration::from_secs(5), 1 << 20)
}

fn test_server_incoming_with(
    read_timeout: Duration,
    max_output_bytes: usize,
) -> (Transport<HttpRequest>, TcpStream, Incoming<HttpRequest>) {
    let transport = bind_test_server_transport(read_timeout, max_output_bytes, 2);
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"GET /test HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_transport_request(&transport);
    (transport, client, incoming)
}

fn bind_test_server_transport(
    read_timeout: Duration,
    max_output_bytes: usize,
    max_connections: usize,
) -> Transport<HttpRequest> {
    let stop = Arc::new(AtomicBool::new(false));
    Transport::bind(
        "127.0.0.1:0".parse().expect("address"),
        crate::transport::Config {
            max_connections,
            max_connections_per_client: max_connections,
            max_pending_requests: 2,
            max_output_bytes,
            read_timeout,
            write_timeout: Duration::from_millis(50),
            trusted_proxy_ips: Vec::new(),
        },
        stop,
        read_request,
        request_client_identity,
    )
    .expect("transport")
}

pub(super) fn test_server_request(
    method: &str,
    path: &str,
    body: Vec<u8>,
) -> (Transport<HttpRequest>, TcpStream, Incoming<HttpRequest>) {
    let (transport, client, mut incoming) = test_server_incoming();
    incoming.request.method = method.to_owned();
    incoming.request.path = path.to_owned();
    incoming.request.body = body;
    (transport, client, incoming)
}

fn send_test_request(
    transport: &Transport<HttpRequest>,
    method: &str,
    path: &str,
    body: &[u8],
) -> (TcpStream, Incoming<HttpRequest>) {
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    let request = format!(
        "{method} {path} HTTP/1.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    client.write_all(request.as_bytes()).expect("request");
    client.write_all(body).expect("request body");
    let incoming = receive_transport_request(transport);
    (client, incoming)
}

fn test_chat_task(
    incoming: Incoming<HttpRequest>,
    stream: bool,
    session_id: &str,
) -> ChatTask<CpuBackend> {
    if stream {
        let mut output = incoming.output.clone();
        output.mark_streaming();
        output
            .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
            .expect("stream headers");
    }
    ChatTask {
        audit: None,
        choice_index: 0,
        branches: None,
        request: ChatRequest {
            model: "tiny".to_owned(),
            messages: Vec::new(),
            leone_template: ChatTemplateMode::Legacy,
            stream,
            ignore_eos: false,
            add_generation_prompt: None,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            top_k: None,
            top_a: None,
            tfs_z: None,
            typical_p: None,
            repetition_penalty: None,
            repetition_window: None,
            stream_options: None,
            min_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            seed: None,
            n: None,
            stop: None,
            tools: None,
            tool_choice: None,
            response_format: None,
            logprobs: None,
            top_logprobs: None,
            _user: None,
            leone_session: None,
            leone_fork_session: None,
            mirostat_tau: None,
            mirostat_eta: None,
            draft_tokens: None,
            adaptive_speculation: None,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: None,
        },
        prompt_tokens: Vec::new(),
        transcript: Vec::new(),
        options: GenerateOptions::greedy(1),
        output_context: leone::GenerationOutputContext::new(0, None),
        pending_prefill: None,
        request_replay: Some(leone::SessionReplay::default()),
        planned_prefix_tokens: 0,
        remaining_tokens: 0,
        session_id: session_id.to_owned(),
        stored: StoredSession {
            generation: GenerationSession::new(),
            metadata_allocation: None,
            reference_lease: None,
            last_used: 0,
        },
        stream: incoming.output,
        cancellation: incoming.cancellation,
        deadline: incoming.deadline,
        deadline_expired: false,
        deadline_expired_at_ns: None,
        request_sha256: sha256_bytes(b"test-request"),
        created: 1,
        completion_id: "chatcmpl-test".to_owned(),
        cors_origin: None,
        streamed: Utf8Stream::default(),
        stop: StopMatcher::new(Vec::new()),
        tokens: vec![0],
        eos: true,
        disconnected: false,
        disconnected_at_ns: None,
        failure: None,
        failure_effect: None,
        headers_written: stream,
        prefill: Default::default(),
        prefill_processed: 0,
        telemetry: ChatTelemetry::default(),
        token_boundaries_ns: Vec::new(),
        client_cancelled: false,
        client_cancelled_at_ns: None,
    }
}

fn test_pending_chat(incoming: Incoming<HttpRequest>, session_id: &str) -> PendingChat {
    pending_test_chat(
        incoming,
        test_chat_plan(session_id, ChatPlanSource::Continue, &[], cpu_options(1)),
    )
}

fn pending_test_chat(incoming: Incoming<HttpRequest>, plan: ChatPlan) -> PendingChat {
    PendingChat {
        plan,
        stream: incoming.output,
        cancellation: incoming.cancellation,
        deadline: incoming.deadline,
    }
}

fn persisted_cpu_server(label: &str, recovery_limit: usize) -> (PathBuf, Server<CpuBackend>) {
    let root = std::env::temp_dir().join(format!("leone-{label}-{}", Uuid::new_v4()));
    let (store, _, clock) = SessionStore::open(root.clone(), recovery_limit).expect("new store");
    store
        .persist(
            "session",
            MODEL,
            GenerationSession::<CpuBackend>::new().checkpoint(),
            1,
        )
        .expect("persist session");
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    server.session_store = Some(store);
    server.clock = clock;
    (root, server)
}

fn prefill_cancel_error() -> Value {
    json!({
        "error": {
            "code": "request-cancelled",
            "type": "invalid_request_error",
            "message": "the request was cancelled before prefill completed"
        }
    })
}

fn read_test_response(client: &mut TcpStream) -> String {
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("response timeout");
    let mut response = String::new();
    client.read_to_string(&mut response).expect("response");
    response
}

fn write_test_server_model(path: &Path) {
    let metadata = test_server_metadata();
    let tensors = test_server_tensors();
    let mut file = Vec::new();
    file.extend_from_slice(b"GGUF");
    put_u32(&mut file, 3);
    put_u64(&mut file, tensors.len() as u64);
    put_u64(&mut file, metadata.len() as u64);
    for entry in metadata {
        put_string(&mut file, entry.0);
        put_u32(&mut file, entry.1);
        file.extend_from_slice(&entry.2);
    }
    let mut offset = 0_u64;
    for tensor in &tensors {
        put_string(&mut file, tensor.name);
        put_u32(&mut file, tensor.shape.len() as u32);
        for dimension in &tensor.shape {
            put_u64(&mut file, *dimension);
        }
        put_u32(&mut file, tensor.dtype);
        put_u64(&mut file, offset);
        offset += tensor.data.len() as u64;
    }
    while file.len() % 32 != 0 {
        file.push(0);
    }
    for tensor in tensors {
        file.extend_from_slice(&tensor.data);
    }
    fs::write(path, file).expect("test model");
}

fn test_server_metadata() -> Vec<(&'static str, u32, Vec<u8>)> {
    let tokens = std::iter::once("a".to_owned())
        .chain(std::iter::once("b".to_owned()))
        .chain((0..254).map(|index| format!("tok{index}")))
        .collect();
    vec![
        ("general.architecture", 8, gguf_string("llama")),
        ("general.alignment", 4, gguf_u32(32)),
        ("llama.block_count", 4, gguf_u32(1)),
        ("llama.attention.head_count", 4, gguf_u32(1)),
        ("llama.attention.head_count_kv", 4, gguf_u32(1)),
        ("llama.embedding_length", 4, gguf_u32(256)),
        ("llama.feed_forward_length", 4, gguf_u32(256)),
        ("llama.vocab_size", 4, gguf_u32(256)),
        ("llama.context_length", 4, gguf_u32(16)),
        ("llama.attention.key_length", 4, gguf_u32(256)),
        ("llama.rope.freq_base", 6, gguf_f32(10_000.0)),
        (
            "llama.attention.layer_norm_rms_epsilon",
            6,
            gguf_f32(0.00001),
        ),
        ("tokenizer.ggml.model", 8, gguf_string("gpt2")),
        ("tokenizer.ggml.pre", 8, gguf_string("llama-bpe")),
        ("tokenizer.ggml.tokens", 9, gguf_string_array(tokens)),
        ("tokenizer.ggml.token_type", 9, gguf_i32_array(256, 1)),
        ("tokenizer.ggml.merges", 9, gguf_string_array(Vec::new())),
    ]
}

fn test_server_tensors() -> Vec<TestTensor> {
    let quant_names = [
        "token_embd.weight",
        "output.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
    ];
    let norm_names = [
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
    ];
    let quant = vec![0; 144 * 256];
    let norm = (0..256)
        .flat_map(|_| 1.0_f32.to_le_bytes())
        .collect::<Vec<_>>();
    quant_names
        .into_iter()
        .map(|name| TestTensor {
            name,
            shape: vec![256, 256],
            dtype: 12,
            data: quant.clone(),
        })
        .chain(norm_names.into_iter().map(|name| TestTensor {
            name,
            shape: vec![256],
            dtype: 0,
            data: norm.clone(),
        }))
        .collect()
}

fn gguf_string(value: &str) -> Vec<u8> {
    let mut bytes = Vec::new();
    put_string(&mut bytes, value);
    bytes
}

fn gguf_string_array(values: Vec<String>) -> Vec<u8> {
    let mut bytes = Vec::new();
    put_u32(&mut bytes, 8);
    put_u64(&mut bytes, values.len() as u64);
    for value in values {
        put_string(&mut bytes, &value);
    }
    bytes
}

fn gguf_i32_array(length: usize, value: i32) -> Vec<u8> {
    let mut bytes = Vec::new();
    put_u32(&mut bytes, 5);
    put_u64(&mut bytes, length as u64);
    for _ in 0..length {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn gguf_u32(value: u32) -> Vec<u8> {
    value.to_le_bytes().to_vec()
}

fn gguf_f32(value: f32) -> Vec<u8> {
    value.to_le_bytes().to_vec()
}

fn put_string(bytes: &mut Vec<u8>, value: &str) {
    put_u64(bytes, value.len() as u64);
    bytes.extend_from_slice(value.as_bytes());
}

fn put_u32(bytes: &mut Vec<u8>, value: u32) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut Vec<u8>, value: u64) {
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn receive_transport_request(transport: &Transport<HttpRequest>) -> Incoming<HttpRequest> {
    for _ in 0..100 {
        if let Some(request) = transport.try_recv().expect("transport receive") {
            return request;
        }
        thread::sleep(Duration::from_millis(2));
    }
    panic!("request did not arrive");
}
