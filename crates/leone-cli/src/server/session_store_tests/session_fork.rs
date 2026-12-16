use super::*;

const FORK_PATH: &str = "/v1/leone/sessions/fork";

fn fork_service() -> (tempfile::TempDir, ChatService<CpuBackend>) {
    fork_service_with_capacity(None)
}

fn fork_service_with_capacity(
    capacity: Option<u64>,
) -> (tempfile::TempDir, ChatService<CpuBackend>) {
    let root = tempfile::tempdir().unwrap();
    let fixture = cpu_chat_fixture();
    let mut service =
        cpu_chat_service_with_options(root.path(), fixture.path(), 1, NonZeroUsize::MIN, capacity);
    resident_cpu_source(&mut service.executor_mut().server, "parent", cpu_options(1));
    (root, service)
}

fn parse_wire(wire: &str) -> (u16, Value) {
    let status = wire.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = wire.split_once("\r\n\r\n").unwrap().1;
    (status, serde_json::from_str(body).unwrap())
}

fn fork_body(service: &mut ChatService<CpuBackend>, body: &[u8]) -> (u16, Value) {
    let mut output = Vec::new();
    session_api::handle_fork(service, body, &mut output, None).unwrap();
    parse_wire(std::str::from_utf8(&output).unwrap())
}

fn fork(service: &mut ChatService<CpuBackend>, parent: &str, children: &[&str]) -> (u16, Value) {
    fork_body(
        service,
        &serde_json::to_vec(&json!({"parent": parent, "children": children})).unwrap(),
    )
}

fn parent_tokens(service: &ChatService<CpuBackend>) -> Vec<u32> {
    service.executor().server.sessions["parent"]
        .generation
        .evaluated_tokens()
        .to_vec()
}

fn assert_absent(service: &ChatService<CpuBackend>, id: &str) {
    let server = &service.executor().server;
    assert!(!server_has_session_identity(server, id).unwrap(), "{id}");
    assert!(!active_session_exists(service, id));
}

#[test]
fn resident_children_preserve_parent_and_report_inspection_state() {
    let (_root, mut service) = fork_service();
    let tokens = parent_tokens(&service);
    let (status, body) = fork(&mut service, "parent", &["a", "b", "c"]);
    assert_eq!(status, 200);
    assert_eq!(
        body,
        json!({"schema_version": 1, "parent": "parent", "position": tokens.len(),
        "children": [
            {"schema_version": 1, "session_id": "a", "state": "resident", "persistence": "disabled"},
            {"schema_version": 1, "session_id": "b", "state": "resident", "persistence": "disabled"},
            {"schema_version": 1, "session_id": "c", "state": "resident", "persistence": "disabled"}
        ]})
    );
    assert_eq!(parent_tokens(&service), tokens);
    for id in ["a", "b", "c"] {
        assert_eq!(
            service.executor().server.sessions[id]
                .generation
                .evaluated_tokens(),
            tokens
        );
    }
}

#[test]
fn invalid_forks_create_no_children() {
    let (_root, mut service) = fork_service();
    let bodies = [
        r#"{"parent":"parent","children":["a","a"]}"#,
        r#"{"parent":"parent","children":["a","parent"]}"#,
        r#"{"parent":"parent","children":[]}"#,
        r#"{"parent":"parent","children":["a","bad id"]}"#,
        r#"{"parent":"bad id","children":["a"]}"#,
        r#"{"parent":"parent","children":["a"],"position":0}"#,
        r#"{"parent":"parent","parent":"other","children":["a"]}"#,
        r#"{"parent":"parent","children":["a"],"children":["b"]}"#,
    ];
    for body in bodies {
        let (status, error) = fork_body(&mut service, body.as_bytes());
        assert_eq!(status, 400, "{body}: {error}");
        assert_eq!(error["error"]["type"], "invalid_request_error");
        assert_absent(&service, "a");
        assert_absent(&service, "b");
    }
}

#[test]
fn oversized_bodies_and_identifiers_are_rejected() {
    let (_root, mut service) = fork_service();
    service.executor_mut().server.max_sessions = 2;
    let bodies = [
        vec![b' '; 1025],
        serde_json::to_vec(
            &json!({"parent": "parent", "children": ["x".repeat(MAX_SESSION_ID_BYTES + 1)]}),
        )
        .unwrap(),
        serde_json::to_vec(
            &json!({"parent": "x".repeat(MAX_SESSION_ID_BYTES + 1), "children": ["a"]}),
        )
        .unwrap(),
    ];
    for body in bodies {
        assert_eq!(fork_body(&mut service, &body).0, 400);
        assert_absent(&service, "a");
    }
}

#[test]
fn existing_child_and_capacity_reject_the_whole_fork() {
    let (_root, mut service) = fork_service();
    resident_cpu_source(
        &mut service.executor_mut().server,
        "existing",
        cpu_options(1),
    );
    let (status, error) = fork(&mut service, "parent", &["a", "existing", "b"]);
    assert_eq!(status, 409);
    assert_eq!(error["error"]["code"], "session-exists");
    assert_absent(&service, "a");
    assert_absent(&service, "b");
    service.executor_mut().server.max_sessions = 2;
    let (status, error) = fork(&mut service, "parent", &["a", "b"]);
    assert_eq!(status, 400);
    assert!(error["error"]["message"].as_str().unwrap().contains('2'));
    assert_absent(&service, "a");
    assert_absent(&service, "b");
}

#[test]
fn absent_and_hibernated_parents() {
    let (_root, mut service) = fork_service();
    let tokens = parent_tokens(&service);
    let (status, error) = fork(&mut service, "missing", &["a"]);
    assert_eq!(status, 404);
    assert_eq!(error["error"]["code"], "session-absent");
    assert_absent(&service, "a");
    let server = &mut service.executor_mut().server;
    let parent = server.sessions.remove("parent").unwrap();
    server.hibernate_stored("parent".into(), parent).unwrap();
    assert_eq!(fork(&mut service, "parent", &["a"]).0, 200);
    assert_eq!(parent_tokens(&service), tokens);
    assert_eq!(
        service.executor().server.sessions["a"]
            .generation
            .evaluated_tokens(),
        tokens
    );
}

fn enable_store(service: &mut ChatService<CpuBackend>, root: &Path) {
    let (store, _, _) = SessionStore::open(root.join("sessions"), 16).unwrap();
    service.executor_mut().server.session_store = Some(store);
}

#[test]
fn persisted_parent_and_children_use_response_persistence() {
    let (root, mut service) = fork_service();
    enable_store(&mut service, root.path());
    let tokens = parent_tokens(&service);
    let server = &mut service.executor_mut().server;
    let mut parent = server.sessions.remove("parent");
    persist_chat_session(server, "parent", &mut parent, false).unwrap();
    server.sessions.remove("parent");
    server.persisted.remove("parent");
    let (status, body) = fork(&mut service, "parent", &["a", "b", "c"]);
    assert_eq!(status, 200);
    assert_eq!(body["position"], tokens.len());
    for child in body["children"].as_array().unwrap() {
        assert_eq!(child["state"], "resident");
        assert_eq!(child["persistence"], "referenced");
        let id = child["session_id"].as_str().unwrap();
        assert_eq!(
            service.executor().server.sessions[id]
                .generation
                .evaluated_tokens(),
            tokens
        );
        assert!(service
            .executor()
            .server
            .session_store
            .as_ref()
            .unwrap()
            .has_reference(id)
            .unwrap());
    }
    drop(service);
    let (_, archives, _) = SessionStore::open(root.path().join("sessions"), 16).unwrap();
    assert_eq!(archives.len(), 4);
}

#[test]
fn full_cache_keeps_parent_and_all_children_resident() {
    let (_root, mut service) = fork_service();
    let server = &mut service.executor_mut().server;
    server.max_sessions = 4;
    server.sessions.get_mut("parent").unwrap().last_used = 0;
    for id in ["old-a", "old-b", "old-c"] {
        resident_cpu_source(server, id, cpu_options(1));
    }
    let tokens = parent_tokens(&service);
    assert_eq!(fork(&mut service, "parent", &["a", "b", "c"]).0, 200);
    assert_eq!(parent_tokens(&service), tokens);
    for id in ["a", "b", "c"] {
        assert!(service.executor().server.sessions.contains_key(id));
    }
}

#[test]
fn maximum_length_escaped_ids_fit_the_control_body() {
    let (_root, mut service) = fork_service();
    let parent = "\\".repeat(MAX_SESSION_ID_BYTES);
    let children: Vec<_> = (0..service.executor().server.max_sessions - 1)
        .map(|i| format!("{i}{}", "\"".repeat(MAX_SESSION_ID_BYTES - 1)))
        .collect();
    let server = &mut service.executor_mut().server;
    let stored = server.sessions.remove("parent").unwrap();
    server.sessions.insert(parent.clone(), stored);
    let body = serde_json::to_vec(&json!({"parent": parent, "children": children})).unwrap();
    assert_eq!(fork_body(&mut service, &body).0, 200);
}

#[test]
fn memory_failure_drops_every_prepared_child() {
    let (_root, mut service) = fork_service();
    let tokens = parent_tokens(&service);
    let server = &mut service.executor_mut().server;
    let before = server.memory.host.snapshot();
    let mut child = server.lease_available_fork_session("parent", 0).unwrap();
    server
        .ensure_resident_metadata(&mut child, tokens.len())
        .unwrap();
    let child_bytes = server.memory.host.snapshot().live_bytes - before.live_bytes;
    drop(child);
    server
        .memory
        .host
        .set_limit(
            NonZeroU64::new(before.live_bytes + before.reserved_bytes + child_bytes).unwrap(),
        )
        .unwrap();
    let (status, error) = fork(&mut service, "parent", &["a", "b", "c"]);
    assert_eq!(status, 507, "{error}");
    for id in ["a", "b", "c"] {
        assert_absent(&service, id);
    }
    assert_eq!(parent_tokens(&service), tokens);
    assert_eq!(
        service.executor().server.memory.host.snapshot().live_bytes,
        before.live_bytes
    );
    assert_eq!(fork(&mut service, "parent", &["a"]).0, 200);
}

#[test]
fn hibernated_and_persisted_child_ids_are_conflicts() {
    let (root, mut service) = fork_service();
    enable_store(&mut service, root.path());
    for state in ["hibernated", "persisted", "reference"] {
        let server = &mut service.executor_mut().server;
        resident_cpu_source(server, state, cpu_options(1));
        let mut stored = server.sessions.remove(state);
        persist_chat_session(server, state, &mut stored, false).unwrap();
        let stored = server.sessions.remove(state).unwrap();
        if state == "hibernated" {
            server.hibernate_stored(state.into(), stored).unwrap();
        }
        if state == "reference" {
            server.persisted.remove(state);
        }
        let (status, error) = fork(&mut service, "parent", &["a", state]);
        assert_eq!(status, 409, "{state}: {error}");
        assert_eq!(error["error"]["code"], "session-exists");
        assert_absent(&service, "a");
    }
}

#[test]
fn malformed_child_reference_still_reserves_its_id() {
    let (root, mut service) = fork_service();
    enable_store(&mut service, root.path());
    let store = service.executor().server.session_store.as_ref().unwrap();
    let path = store.reference_path("existing");
    fs::write(&path, b"invalid reference").unwrap();
    let (status, error) = fork(&mut service, "parent", &["a", "existing"]);
    assert_eq!(status, 409);
    assert_eq!(error["error"]["code"], "session-exists");
    assert_absent(&service, "a");
    assert_eq!(fs::read(path).unwrap(), b"invalid reference");
}

#[test]
fn cleanup_pending_parent_and_child_are_rejected() {
    let (root, mut service) = fork_service();
    enable_store(&mut service, root.path());
    let server = &mut service.executor_mut().server;
    resident_cpu_source(server, "pending", cpu_options(1));
    let mut stored = server.sessions.remove("pending");
    persist_chat_session(server, "pending", &mut stored, false).unwrap();
    let lease = server.lease_session_reference("pending").unwrap();
    server.sessions.get_mut("pending").unwrap().reference_lease = lease;
    fs::remove_dir(root.path().join("sessions/refs")).unwrap();
    assert!(server.discard_session("pending").is_err());
    let (status, error) = fork(&mut service, "pending", &["a"]);
    assert_eq!(status, 500);
    assert_eq!(error["error"]["code"], "session-cleanup-pending");
    let (status, error) = fork(&mut service, "parent", &["a", "pending"]);
    assert_eq!(status, 409);
    assert_eq!(error["error"]["code"], "session-exists");
    assert_absent(&service, "a");
}

#[test]
fn persistence_errors_leave_no_children() {
    let (root, mut service) = fork_service();
    enable_store(&mut service, root.path());
    fs::remove_dir(root.path().join("sessions/blobs")).unwrap();
    fs::write(root.path().join("sessions/blobs"), b"blocked").unwrap();
    assert_eq!(fork(&mut service, "parent", &["a", "b"]).0, 500);
    for id in ["a", "b"] {
        assert_absent(&service, id);
    }
}

#[test]
fn unreadable_parent_checkpoint_returns_server_error() {
    let (root, mut service) = fork_service();
    enable_store(&mut service, root.path());
    let server = &mut service.executor_mut().server;
    let mut parent = server.sessions.remove("parent");
    persist_chat_session(server, "parent", &mut parent, false).unwrap();
    let archive = server.persisted.get("parent").unwrap().archive.clone();
    server.sessions.remove("parent");
    fs::write(
        root.path()
            .join("sessions/blobs")
            .join(format!("{}.json", archive.blob_sha256)),
        b"invalid archive",
    )
    .unwrap();
    assert_eq!(fork(&mut service, "parent", &["a", "b"]).0, 500);
    for id in ["a", "b"] {
        assert_absent(&service, id);
    }
}

fn chat_body(child: Option<&str>, parent: Option<&str>, seed: u64) -> Vec<u8> {
    serde_json::to_vec(
        &json!({"model": "fixture", "messages": [{"role": "user", "content": "ab"}],
        "n": 1, "max_tokens": 4, "temperature": 0.8, "seed": seed,
        "leone_session": child, "leone_fork_session": parent}),
    )
    .unwrap()
}

pub(super) fn http_chat(service: &mut ChatService<CpuBackend>, body: Vec<u8>) -> Value {
    let (_transport, mut client, incoming) =
        test_server_request("POST", "/v1/chat/completions", body);
    admit_incoming_request(service, incoming).unwrap();
    while service.has_runnable_requests() {
        service.tick_batch(scheduler_now_ns()).unwrap();
    }
    let (status, value) = parse_wire(&read_test_response(&mut client));
    assert_eq!(status, 200, "{value}");
    value
}

fn prepare_http_parent(service: &mut ChatService<CpuBackend>) {
    let server = &mut service.executor_mut().server;
    let request: ChatRequest = serde_json::from_slice(&chat_body(None, None, 42)).unwrap();
    let prompt = request_prompt_tokens(
        server.runtime.model().tokenizer(),
        server.runtime.model().config(),
        &request,
    )
    .unwrap();
    let mut parent = server.sessions.remove("parent").unwrap();
    server
        .runtime
        .generate_session_tokens(
            &mut parent.generation,
            &prompt,
            cpu_options(1),
            |_| Ok(()),
            || false,
        )
        .unwrap();
    server.insert_session("parent".into(), parent).unwrap();
    assert_eq!(parent_tokens(service), prompt);
}

#[test]
fn oracle_request_uses_the_parent_position() {
    let (_root, mut service) = fork_service();
    prepare_http_parent(&mut service);
}

fn assert_oracle(actual: &Value, oracle: &Value) {
    let actual_receipt: ResponseReceipt =
        serde_json::from_value(actual["leone_receipt"].clone()).unwrap();
    let oracle_receipt: ResponseReceipt =
        serde_json::from_value(oracle["leone_receipt"].clone()).unwrap();
    assert_eq!(
        actual_receipt.claim.response_tokens_sha256,
        oracle_receipt.claim.response_tokens_sha256
    );
    assert_eq!(
        actual["choices"][0]["message"],
        oracle["choices"][0]["message"]
    );
}

fn persist_fork_parent(service: &mut ChatService<CpuBackend>, root: &Path) -> Vec<u32> {
    enable_store(service, root);
    let tokens = parent_tokens(service);
    let server = &mut service.executor_mut().server;
    let mut parent = server.sessions.remove("parent");
    persist_chat_session(server, "parent", &mut parent, false).unwrap();
    server.sessions.remove("parent");
    server.persisted.remove("parent");
    tokens
}

#[test]
fn persisted_fork_replays_once_and_matches_generation_oracles() {
    let (root, mut service) = fork_service();
    resident_cpu_source(&mut service.executor_mut().server, "parent", cpu_options(3));
    let tokens = persist_fork_parent(&mut service, root.path());
    assert_eq!(fork(&mut service, "parent", &["a", "b", "c"]).0, 200);
    let server = &mut service.executor_mut().server;
    let replays = ["a", "b", "c"].map(|id| server.sessions[id].generation.last_replay());
    assert_eq!(
        replays
            .iter()
            .filter(|replay| replay.replayed_tokens > 0)
            .count(),
        1
    );
    assert_eq!(
        replays
            .iter()
            .map(|replay| replay.replayed_tokens)
            .sum::<usize>(),
        tokens.len()
    );
    for replay in &replays[1..] {
        assert_eq!(replay.reuse_class, leone::SessionReuseClass::DeviceFork);
        assert_eq!(replay.reused_tokens, tokens.len());
        assert_eq!(replay.computed_tokens, 0);
    }
    for (id, seed) in [("a", 42), ("b", 43), ("c", 44)] {
        let mut oracle = server
            .lease_available_fork_session("parent", tokens.len())
            .unwrap();
        let mut child = server.sessions.remove(id).unwrap();
        let mut options = cpu_options(4);
        let request: ChatRequest = serde_json::from_slice(&chat_body(None, None, seed)).unwrap();
        options.sampler = sampler(&request).unwrap();
        options.seed = seed;
        let expected = server
            .runtime
            .generate_session_tokens(
                &mut oracle.generation,
                &tokens,
                options.clone(),
                |_| Ok(()),
                || false,
            )
            .unwrap();
        let actual = server
            .runtime
            .generate_session_tokens(
                &mut child.generation,
                &tokens,
                options,
                |_| Ok(()),
                || false,
            )
            .unwrap();
        assert_eq!(actual.tokens, expected.tokens);
    }
}

#[test]
fn persisted_children_match_http_single_fork_oracles() {
    let (root, mut service) = fork_service_with_capacity(Some(u64::MAX));
    prepare_http_parent(&mut service);
    persist_fork_parent(&mut service, root.path());
    assert_eq!(fork(&mut service, "parent", &["a", "b", "c"]).0, 200);
    for (id, seed) in [("a", 42), ("b", 43), ("c", 44)] {
        let oracle = http_chat(&mut service, chat_body(None, Some("parent"), seed));
        let actual = http_chat(&mut service, chat_body(Some(id), None, seed));
        assert_oracle(&actual, &oracle);
    }
}

#[test]
fn empty_persisted_parent_keeps_every_child_at_position_zero() {
    let (root, mut service) = fork_service();
    enable_store(&mut service, root.path());
    let server = &mut service.executor_mut().server;
    server
        .session_store
        .as_ref()
        .unwrap()
        .persist(
            "empty",
            MODEL,
            GenerationSession::<CpuBackend>::new().checkpoint(),
            server.clock,
        )
        .unwrap();
    let (status, body) = fork(&mut service, "empty", &["a", "b", "c"]);
    assert_eq!(status, 200);
    assert_eq!(body["position"], 0);
    for id in ["a", "b", "c"] {
        assert!(service.executor().server.sessions[id].generation.is_empty());
    }
}

#[test]
fn http_fork_routes_and_child_matches_single_fork_oracle() {
    let (_root, mut service) = fork_service();
    prepare_http_parent(&mut service);
    let tokens = parent_tokens(&service);
    let (_transport, mut client, incoming) = test_server_request(
        "POST",
        FORK_PATH,
        br#"{"parent":"parent","children":["a","b","c"]}"#.to_vec(),
    );
    admit_incoming_request(&mut service, incoming).unwrap();
    let (status, body) = parse_wire(&read_test_response(&mut client));
    assert_eq!(status, 200);
    for child in body["children"].as_array().unwrap() {
        let (_transport, mut client, incoming) = test_server_request(
            "POST",
            "/v1/leone/sessions/inspect",
            serde_json::to_vec(&json!({"session_id": child["session_id"]})).unwrap(),
        );
        admit_incoming_request(&mut service, incoming).unwrap();
        assert_eq!(
            parse_wire(&read_test_response(&mut client)),
            (200, child.clone())
        );
    }
    let oracle = http_chat(&mut service, chat_body(None, Some("parent"), 42));
    let actual = http_chat(&mut service, chat_body(Some("a"), None, 42));
    assert_oracle(&actual, &oracle);
    assert_eq!(parent_tokens(&service), tokens);
}

#[test]
fn chat_fork_rejects_a_busy_parent_before_loading_its_checkpoint() {
    let (root, mut service) = fork_service_with_capacity(Some(u64::MAX));
    enable_store(&mut service, root.path());
    let server = &mut service.executor_mut().server;
    let mut parent = server.sessions.remove("parent");
    persist_chat_session(server, "parent", &mut parent, false).unwrap();
    let mut active = admit_planned_chat(
        &mut service,
        Some("parent"),
        None,
        &[1, 2, 3, 4],
        &cpu_options(4),
    );
    assert_busy_chat_fork(&mut service);
    assert!(run_queued_chat(&mut service, &mut active).starts_with("HTTP/1.1 200"));
}

fn assert_busy_chat_fork(service: &mut ChatService<CpuBackend>) {
    assert!(active_session_exists(service, "parent"));
    for (child, expected) in [("child", 409), ("parent", 400)] {
        let (_transport, mut client, incoming) = test_server_request(
            "POST",
            "/v1/chat/completions",
            chat_body(Some(child), Some("parent"), 42),
        );
        admit_incoming_request(service, incoming).unwrap();
        let (status, body) = parse_wire(&read_test_response(&mut client));
        assert_eq!(status, expected, "{body}");
    }
    assert_absent(service, "child");
}

#[test]
fn admitted_parent_and_child_are_conflicts() {
    let (_root, mut service) = fork_service();
    let _chat = admit_planned_chat(
        &mut service,
        Some("parent"),
        None,
        &[1, 2, 3, 4],
        &cpu_options(4),
    );
    assert_busy_chat_fork(&mut service);
    let (status, error) = fork(&mut service, "parent", &["a"]);
    assert_eq!(status, 409);
    assert_eq!(error["error"]["code"], "session-busy");
    resident_cpu_source(&mut service.executor_mut().server, "other", cpu_options(1));
    let (status, error) = fork(&mut service, "other", &["a", "parent"]);
    assert_eq!(status, 409);
    assert_eq!(error["error"]["code"], "session-exists");
    assert_absent(&service, "a");
}

fn fork_transport() -> Transport<HttpRequest> {
    Transport::bind(
        "127.0.0.1:0".parse().unwrap(),
        crate::transport::Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 1 << 20,
            read_timeout: Duration::from_secs(5),
            write_timeout: Duration::from_secs(5),
            trusted_proxy_ips: Vec::new(),
        },
        Arc::new(AtomicBool::new(false)),
        read_request,
        request_client_identity,
    )
    .unwrap()
}

#[test]
fn concurrent_child_requests_match_their_single_fork_oracles() {
    let (_root, mut service) = fork_service();
    prepare_http_parent(&mut service);
    assert_eq!(fork(&mut service, "parent", &["a", "b"]).0, 200);
    let oracles = [
        http_chat(&mut service, chat_body(None, Some("parent"), 42)),
        http_chat(&mut service, chat_body(None, Some("parent"), 43)),
    ];
    let transport = fork_transport();
    let address = transport.local_addr();
    let workers: Vec<_> = [("a", 42), ("b", 43)].into_iter().map(|(id, seed)| {
        thread::spawn(move || {
            let mut client = TcpStream::connect(address).unwrap();
            let body = chat_body(Some(id), None, seed);
            write!(client, "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
            client.write_all(&body).unwrap();
            parse_wire(&read_test_response(&mut client))
        })
    }).collect();
    for _ in 0..2 {
        admit_incoming_request(&mut service, receive_transport_request(&transport)).unwrap();
    }
    while service.has_runnable_requests() {
        service.tick_batch(scheduler_now_ns()).unwrap();
    }
    for (worker, oracle) in workers.into_iter().zip(oracles) {
        let (status, actual) = worker.join().unwrap();
        assert_eq!(status, 200);
        assert_oracle(&actual, &oracle);
    }
}
