use super::*;

mod quantum;

fn group_service(root: &Path) -> ChatService<CpuBackend> {
    group_service_with_capacity(root, None)
}

fn group_service_with_capacity(root: &Path, capacity: Option<u64>) -> ChatService<CpuBackend> {
    let model = cpu_fixture_model(root);
    cpu_chat_service_with_options(root, &model, 4, NonZeroUsize::new(3).unwrap(), capacity)
}

#[test]
fn request_completion_charges_persistence_and_retained_host_allocations() {
    let root = test_server_root("completion-allocation-context");
    let model = cpu_fixture_model(&root);
    let mut server = cpu_server(&model);
    let staging = leone::HostStaging::from_tracker(server.memory.host.tracker());
    server.runtime = Runtime::load_with_host_staging(CpuBackend::new(), &model, &staging).unwrap();
    let (store, _, _) = SessionStore::open_with_archive_limit_and_host(
        root.join("sessions"),
        8,
        DEFAULT_SESSION_ARCHIVE_BYTES,
        server.memory.host.clone(),
    )
    .unwrap();
    server.session_store = Some(store);
    server.receipt_signer = Some(ReceiptSigner::new(
        root.join("receipts"),
        SigningKey::from_bytes(&[0; 32]),
    ));
    let policy = server_scheduler_policy(&server, 4, 1).unwrap();
    let executor = test_server_executor_from_server(server);
    let mut service = ScheduledService::new(policy, executor).unwrap();
    let backend_before = service
        .executor()
        .server
        .runtime
        .backend()
        .memory_accounting();
    let host_before = staging.snapshot();
    let mut chat = admit_planned_chat(
        &mut service,
        Some("retained"),
        None,
        &[1, 2, 3],
        &cpu_options(1),
    );
    run_queued_chat(&mut service, &mut chat);
    let server = &service.executor().server;
    assert!(server.persisted.contains_key("retained"));
    let backend_after = server.runtime.backend().memory_accounting();
    let host_after = staging.snapshot();
    let ledger = server.memory.session_memory.clone();
    assert_eq!(
        ledger.total_bytes(),
        backend_after.live_bytes - backend_before.live_bytes + host_after.live_bytes
            - host_before.live_bytes
    );
    assert!(ledger.peak_bytes() >= backend_after.peak_live_bytes - backend_before.live_bytes);
    assert!(ledger.peak_bytes() >= host_after.peak_live_bytes - host_before.live_bytes);
    drop((chat, service));
    assert_eq!(ledger.total_bytes(), 0);
    remove_test_server_root(root);
}

#[test]
fn retained_group_allocations_stay_charged_until_the_last_owner_drops() {
    let root = test_server_root("branch-retained-charge");
    let mut service = group_service(&root);
    let baseline = tracked_session_payload(&service);
    let mut chat = admit_group(&mut service, false);
    run_queued_chat(&mut service, &mut chat);
    assert!(!service.scheduler().has_runnable_requests());
    assert!(
        service.scheduler().reserved_kv_bytes() >= tracked_session_payload(&service) - baseline
    );
    assert!(tracked_session_payload(&service) > baseline);
    release_retained_session(&mut service, "parent", baseline);
    assert!(tracked_session_payload(&service) > baseline);
    let children: Vec<_> = service.executor().server.sessions.keys().cloned().collect();
    for child in children {
        release_retained_session(&mut service, &child, baseline);
    }
    let ledger = service.executor().server.memory.session_memory.clone();
    assert!(ledger.total_bytes() >= tracked_session_payload(&service) - baseline);
    drop((chat, service));
    assert_eq!(ledger.total_bytes(), 0);
    remove_test_server_root(root);
}

fn tracked_session_payload(service: &ChatService<CpuBackend>) -> u64 {
    let accounting = service
        .executor()
        .server
        .runtime
        .backend()
        .memory_accounting();
    accounting.live_bytes + accounting.reserved_bytes
}

fn release_retained_session(service: &mut ChatService<CpuBackend>, id: &str, baseline: u64) {
    let before = tracked_session_payload(service);
    let host_before = service.executor().server.memory.host.snapshot();
    let charge = service.scheduler().reserved_kv_bytes();
    let mut stored = service.executor_mut().server.sessions.remove(id).unwrap();
    service
        .executor_mut()
        .server
        .runtime
        .discard_session(&mut stored.generation)
        .unwrap();
    drop(stored);
    let after = tracked_session_payload(service);
    let host_after = service.executor().server.memory.host.snapshot();
    let host_freed = host_before.live_bytes + host_before.reserved_bytes
        - host_after.live_bytes
        - host_after.reserved_bytes;
    let released = charge - service.scheduler().reserved_kv_bytes();
    assert!(released >= before - after);
    assert!(released <= before - after + host_freed);
    assert!(service.scheduler().reserved_kv_bytes() >= after - baseline);
}

fn group_options(seed: u64) -> GenerateOptions {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "fixture", "messages": [], "temperature": 0.8
    }))
    .unwrap();
    let mut options = GenerateOptions::greedy(6);
    options.sampler = sampler(&request).unwrap();
    options.seed = seed;
    options
}

fn group_plan(n: usize, stream: bool, parent: &str, prompt: &[u32]) -> ChatPlan {
    let mut plan = test_chat_plan(parent, ChatPlanSource::Continue, prompt, group_options(42));
    plan.request.n = Some(n);
    plan.request.stream = stream;
    plan.request.stream_options = Some(StreamOptions {
        include_usage: Some(true),
    });
    plan.completion_id = new_completion_id();
    plan.request_sha256 = sha256_bytes(plan.completion_id.as_bytes());
    plan
}

pub(super) fn admit_group_plan<B: Backend>(
    service: &mut ChatService<B>,
    plan: ChatPlan,
) -> QueuedChat {
    admit_group_plan_with_transport(service, plan, test_server_incoming())
}

pub(super) fn admit_group_plan_with_transport<B: Backend>(
    service: &mut ChatService<B>,
    plan: ChatPlan,
    (transport, client, incoming): (Transport<HttpRequest>, TcpStream, Incoming<HttpRequest>),
) -> QueuedChat {
    let request_id = RequestId(incoming.request_id);
    let spec = scheduled_chat_spec(
        &service.executor().server,
        request_id,
        &plan,
        incoming.deadline,
    )
    .unwrap();
    let executor = service.executor_mut();
    executor
        .server
        .metrics
        .request_started(request_id, incoming.received_at_ns);
    let cancellation = incoming.cancellation.clone();
    admit_pending_chat(service, spec, pending_test_chat(incoming, plan)).unwrap();
    QueuedChat {
        _transport: transport,
        client,
        request_id,
        cancellation,
    }
}

fn admit_group(service: &mut ChatService<CpuBackend>, stream: bool) -> QueuedChat {
    admit_group_plan(service, group_plan(3, stream, "parent", &[1, 2, 3, 4]))
}

pub(super) fn parsed_response(wire: &str) -> Value {
    serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap()
}

fn choice_receipt(choice: &Value) -> ResponseReceipt {
    let receipt =
        ResponseReceipt::from_json(&serde_json::to_vec(&choice["leone_receipt"]).unwrap()).unwrap();
    receipt.verify().unwrap();
    receipt
}

#[test]
fn three_choices_match_temperature_oracles_and_retain_sessions() {
    let root = test_server_root("branch-oracle");
    let mut service = group_service(&root);
    let mut chat = admit_group(&mut service, false);
    let wire = run_queued_chat(&mut service, &mut chat);
    assert!(!wire.to_ascii_lowercase().contains("x-leone-session:"));
    let response = parsed_response(&wire);
    let choices = response["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 3);
    assert!(response.get("leone_receipt").is_none());
    let mut completion_tokens = 0_u64;
    let mut shared_prefill = None;
    for (i, choice) in choices.iter().enumerate() {
        let oracle = single_choice_oracle(&mut service, i);
        let receipt = choice_receipt(choice);
        assert_eq!(
            receipt.claim.response_tokens_sha256,
            choice_receipt_top(&oracle).claim.response_tokens_sha256
        );
        assert_eq!(choice["message"], oracle["choices"][0]["message"]);
        let server = &mut service.executor_mut().server;
        assert_eq!(
            receipt.claim.schema_version,
            leone_receipt::RESPONSE_SCHEMA_V2
        );
        let prefill = receipt.claim.prefill.as_ref().expect("v2 prefill");
        assert!(prefill.wall_ns > 0);
        assert_eq!(prefill.quanta, 1);
        assert_eq!(prefill.computed_tokens, 4);
        assert_eq!(prefill.clock, "monotonic");
        if let Some(shared) = &shared_prefill {
            assert_eq!(prefill, shared);
        } else {
            shared_prefill = Some(prefill.clone());
        }
        assert_eq!(
            receipt.claim.session.session_id,
            choice["leone_session"].as_str().unwrap()
        );
        let binding = receipt.claim.branch_group.unwrap();
        assert_eq!(binding.choice, i as u32);
        assert_eq!(binding.choices, 3);
        assert_eq!(binding.group_id, response["id"].as_str().unwrap());
        assert_eq!(
            response["leone_branch_group"]["choices"][i],
            choice["leone_session"]
        );
        assert!(server
            .sessions
            .contains_key(choice["leone_session"].as_str().unwrap()));
        completion_tokens += receipt.claim.generated_tokens;
    }
    assert_eq!(response["usage"]["prompt_tokens"], 4);
    assert_eq!(response["usage"]["completion_tokens"], completion_tokens);
    let parent = response["leone_branch_group"]["parent"].as_str().unwrap();
    assert_eq!(
        service.executor().server.sessions[parent]
            .generation
            .evaluated_tokens(),
        &[1, 2, 3, 4]
    );
    drop(chat);
    remove_test_server_root(root);
}

#[test]
fn group_hibernates_surplus_sessions_only_after_the_response() {
    let root = test_server_root("branch-trim");
    let mut service = group_service(&root);
    service.executor_mut().server.max_sessions = 2;
    let mut chat = admit_group(&mut service, false);
    let wire = run_queued_chat(&mut service, &mut chat);
    assert_eq!(
        parsed_response(&wire)["choices"].as_array().unwrap().len(),
        3
    );
    let server = &service.executor().server;
    assert_eq!(server.test_group_trim_start, Some((4, 0)));
    assert_eq!(server.sessions.len(), 2);
    assert_eq!(server.hibernated.len(), 2);
    drop(chat);
    remove_test_server_root(root);
}

#[test]
fn an_unrelated_insert_trims_while_group_sessions_are_untrimmed() {
    let root = test_server_root("branch-defer");
    let mut service = group_service(&root);
    let mut chat = admit_group(&mut service, false);
    run_queued_chat(&mut service, &mut chat);
    let server = &mut service.executor_mut().server;
    assert_eq!(server.sessions.len(), 4);
    server.max_sessions = 3;
    let stored = server.sessions.remove("parent").unwrap();
    server
        .insert_session_untrimmed("parent".to_owned(), stored)
        .unwrap();
    assert_eq!(server.sessions.len(), 4);
    assert!(server.hibernated.is_empty());
    let stored = server.sessions.remove("parent").unwrap();
    server.insert_session("parent".to_owned(), stored).unwrap();
    assert_eq!(server.sessions.len(), 3);
    assert_eq!(server.hibernated.len(), 1);
    drop(chat);
    remove_test_server_root(root);
}

#[test]
fn choice_limit_and_group_reservation_are_checked() {
    let root = test_server_root("branch-reservation");
    let service = group_service(&root);
    let request = |n| {
        serde_json::from_value::<ChatRequest>(json!({"model":"fixture", "messages": [], "n":n}))
            .unwrap()
    };
    for n in [0, 4] {
        let error = validate_choices(&request(n), NonZeroUsize::new(3).unwrap()).unwrap_err();
        assert!(error.to_string().contains('3'));
    }
    let mut fork = request(2);
    fork.leone_fork_session = Some("parent".into());
    assert!(validate_choices(&fork, NonZeroUsize::new(3).unwrap()).is_err());
    let mut plan = test_chat_plan(
        "parent",
        ChatPlanSource::Continue,
        &[1, 2, 3],
        group_options(42),
    );
    plan.request.n = Some(3);
    let spec = scheduled_chat_spec(
        &service.executor().server,
        RequestId(1),
        &plan,
        std::time::Instant::now() + Duration::from_secs(5),
    )
    .unwrap();
    assert_eq!(spec.max_output_tokens, (3 * plan.options.max_tokens) as u64);
    plan.options.max_tokens = usize::MAX;
    assert!(scheduled_chat_spec(
        &service.executor().server,
        RequestId(1),
        &plan,
        std::time::Instant::now()
    )
    .is_err());
    drop(service);
    remove_test_server_root(root);
}

#[test]
fn group_state_copies_include_retained_parent_and_rollback_checkpoint() {
    let root = test_server_root("branch-state-copies");
    let mut service = group_service(&root);
    let plan = group_plan(3, false, "parent", &[1, 2, 3, 4]);
    let spec = scheduled_chat_spec(
        &service.executor().server,
        RequestId(1),
        &plan,
        std::time::Instant::now() + Duration::from_secs(5),
    )
    .unwrap();
    assert_eq!(spec.session_state_copies.get(), 3 + 1);
    let mut chat = admit_group_plan(&mut service, plan);
    run_queued_chat(&mut service, &mut chat);
    let continued = group_plan(3, false, "parent", &[1, 2, 3, 4, 5]);
    let server = &mut service.executor_mut().server;
    assert_eq!(
        scheduled_state_copies(server, &continued).unwrap().get(),
        3 + 2
    );
    let stored = server.sessions.remove("parent").unwrap();
    server.hibernate_stored("parent".into(), stored).unwrap();
    assert_eq!(
        scheduled_state_copies(server, &continued).unwrap().get(),
        3 + 2
    );
    let single = group_plan(1, false, "parent", &[1, 2, 3, 4, 5]);
    assert_eq!(scheduled_state_copies(server, &single).unwrap().get(), 2);
    drop((chat, service));
    remove_test_server_root(root);
}

#[test]
fn branch_state_copy_count_rejects_zero_choices() {
    let root = test_server_root("branch-state-copies-zero");
    let service = group_service(&root);
    let plan = group_plan(0, false, "parent", &[1]);
    let error = scheduled_state_copies(&service.executor().server, &plan).unwrap_err();
    assert_eq!(
        error.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::InvalidData
    );
    drop(service);
    remove_test_server_root(root);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn branch_state_copy_count_overflow_is_typed() {
    let root = test_server_root("branch-state-copies-overflow");
    let service = group_service(&root);
    let plan = group_plan(usize::MAX, false, "parent", &[1]);
    let error = scheduled_state_copies(&service.executor().server, &plan).unwrap_err();
    assert!(matches!(
        error.downcast_ref::<RuntimeError>(),
        Some(RuntimeError::SizeOverflow)
    ));
    drop(service);
    remove_test_server_root(root);
}

fn sse_values(wire: &str) -> Vec<Value> {
    wire.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

#[test]
fn streaming_choices_match_oracles_and_order_the_trailer() {
    let root = test_server_root("branch-stream");
    let mut service = group_service(&root);
    let mut chat = admit_group(&mut service, true);
    let wire = run_queued_chat(&mut service, &mut chat);
    assert_eq!(wire.matches("HTTP/1.1").count(), 1);
    assert!(!wire.to_ascii_lowercase().contains("x-leone-session:"));
    assert_eq!(wire.matches("data: [DONE]").count(), 1);
    let values = sse_values(&wire);
    for i in 0..3 {
        assert_stream_choice(&mut service.executor_mut().server, &values, i);
    }
    let usage = &values[values.len() - 2];
    assert!(usage["choices"].as_array().unwrap().is_empty());
    assert_eq!(usage["usage"]["prompt_tokens"], 4);
    assert!(values.last().unwrap().get("leone_branch_group").is_some());
    drop(chat);
    remove_test_server_root(root);
}

#[test]
fn deadline_after_group_fork_writes_one_terminal_error_without_choice_receipts() {
    for (stream, existing) in [(false, false), (true, false), (false, true), (true, true)] {
        let root = test_server_root(if stream {
            "branch-deadline-stream"
        } else {
            "branch-deadline-json"
        });
        let mut service = group_service(&root);
        if existing {
            resident_cpu_source(
                &mut service.executor_mut().server,
                "parent",
                group_options(7),
            );
        }
        let mut chat = admit_group(&mut service, stream);
        service.tick_batch(scheduler_now_ns()).unwrap();
        {
            let executor = service.executor_mut();
            let task = executor.tasks.get_mut(&chat.request_id).unwrap();
            super::super::branch_group::fork_branch_children(&mut executor.server, task).unwrap();
        }
        service.tick_batch(u64::MAX).unwrap();
        let wire = read_test_response(&mut chat.client);
        assert_eq!(wire.matches("HTTP/1.1").count(), 1, "{wire}");
        if stream {
            assert!(wire.starts_with("HTTP/1.1 200"), "{wire}");
            let events = sse_values(&wire);
            assert_eq!(
                events
                    .iter()
                    .filter(|event| event.get("error").is_some())
                    .count(),
                1,
                "{wire}"
            );
            assert!(events.iter().all(|event| {
                event
                    .get("choices")
                    .and_then(Value::as_array)
                    .is_none_or(|choices| {
                        choices
                            .iter()
                            .all(|choice| choice["finish_reason"].is_null())
                    })
            }));
            assert_eq!(wire.matches("data: [DONE]").count(), 1);
        } else {
            assert!(wire.starts_with("HTTP/1.1 408"), "{wire}");
            assert!(wire.contains("the request deadline expired"), "{wire}");
        }
        let receipts = root
            .join("receipts")
            .read_dir()
            .map(|entries| entries.count())
            .unwrap_or(0);
        assert_eq!(receipts, 0, "{wire}");
        let sessions = &service.executor().server.sessions;
        assert_eq!(sessions.len(), 1);
        assert_eq!(
            sessions["parent"].generation.evaluated_tokens(),
            &[1, 2, 3, 4]
        );
        drop((chat, service));
        remove_test_server_root(root);
    }
}

fn assert_stream_choice(server: &mut Server<CpuBackend>, values: &[Value], index: usize) {
    let chunks: Vec<_> = values
        .iter()
        .filter(|value| value["choices"][0]["index"] == index)
        .collect();
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    let content: String = chunks
        .iter()
        .filter_map(|value| value["choices"][0]["delta"]["content"].as_str())
        .collect();
    let tokens = isolated_cpu_tokens(
        &mut server.runtime,
        &[1, 2, 3, 4],
        &group_options(42 + index as u64),
    );
    assert_eq!(
        content,
        String::from_utf8_lossy(
            &server
                .runtime
                .model()
                .tokenizer()
                .decode_bytes(&tokens)
                .unwrap()
        )
    );
    let terminal = chunks.last().unwrap();
    assert!(terminal["choices"][0]["finish_reason"].is_string());
    assert_eq!(
        choice_receipt(terminal).claim.branch_group.unwrap().choice,
        index as u32
    );
}

#[test]
fn children_continue_and_existing_parent_stops_at_extended_prompt() {
    let root = test_server_root("branch-continuation");
    let mut service = group_service(&root);
    let mut first = admit_group(&mut service, false);
    let response = parsed_response(&run_queued_chat(&mut service, &mut first));
    let child = response["choices"][0]["leone_session"].as_str().unwrap();
    let mut prompt = service.executor().server.sessions[child]
        .generation
        .evaluated_tokens()
        .to_vec();
    prompt.push(5);
    let mut continuation = admit_group_plan(&mut service, group_plan(1, false, child, &prompt));
    let continued = run_queued_chat(&mut service, &mut continuation);
    assert!(continued.contains("X-Leone-Session:"));
    assert_eq!(
        response_receipt(&continued).claim.schema_version,
        RESPONSE_SCHEMA_V1
    );
    let extended = [1, 2, 3, 4, 5, 6];
    let mut next = admit_group_plan(&mut service, group_plan(3, false, "parent", &extended));
    run_queued_chat(&mut service, &mut next);
    assert_eq!(
        service.executor().server.sessions["parent"]
            .generation
            .evaluated_tokens(),
        &extended
    );
    drop((first, continuation, next));
    remove_test_server_root(root);
}

fn cancel_via_route(
    service: &mut ChatService<CpuBackend>,
    chat: &QueuedChat,
    body: &[u8],
) -> String {
    let wire = service.executor().tasks[&chat.request_id]
        .completion_id
        .clone();
    let (mut client, incoming) = send_test_request(
        &chat._transport,
        "POST",
        &format!("/v1/leone/requests/{wire}/cancel"),
        body,
    );
    admit_incoming_request(service, incoming).unwrap();
    read_test_response(&mut client)
}

#[test]
fn cancelling_one_choice_preserves_its_peers() {
    let root = test_server_root("branch-cancel");
    let mut service = group_service(&root);
    let mut plan = group_plan(3, false, "parent", &[1, 2, 3, 4]);
    plan.options.max_tokens = 40;
    let mut chat = admit_group_plan(&mut service, plan);
    service.tick_batch(scheduler_now_ns()).unwrap();
    assert!(cancel_via_route(&mut service, &chat, br#"{"choice":3}"#).starts_with("HTTP/1.1 404"));
    assert!(cancel_via_route(&mut service, &chat, br#"{"choice":1}"#).starts_with("HTTP/1.1 202"));
    service.tick_batch(scheduler_now_ns()).unwrap();
    assert!(cancel_via_route(&mut service, &chat, br#"{"choice":1}"#).starts_with("HTTP/1.1 404"));
    let response = parsed_response(&run_queued_chat(&mut service, &mut chat));
    assert_eq!(response["choices"][1]["finish_reason"], "cancelled");
    assert!(choice_receipt(&response["choices"][1]).claim.cancelled);
    for index in [0, 2] {
        assert!(!choice_receipt(&response["choices"][index]).claim.cancelled);
        assert_ne!(response["choices"][index]["finish_reason"], "error");
    }
    let cancelled = response["choices"][1]["leone_session"].as_str().unwrap();
    assert!(!server_has_session_identity(&service.executor().server, cancelled).unwrap());
    drop(chat);
    remove_test_server_root(root);
}

#[test]
fn whole_group_cancel_uses_the_public_route() {
    let root = test_server_root("branch-cancel-all");
    let mut service = group_service(&root);
    let mut chat = admit_group(&mut service, false);
    service.tick_batch(scheduler_now_ns()).unwrap();
    assert!(cancel_via_route(&mut service, &chat, b"{}").starts_with("HTTP/1.1 202"));
    let response = parsed_response(&read_test_response(&mut chat.client));
    for choice in response["choices"].as_array().unwrap() {
        assert_eq!(choice["finish_reason"], "cancelled");
        assert!(choice_receipt(choice).claim.cancelled);
    }
    assert!(service.executor().server.sessions.contains_key("parent"));
    drop(chat);
    remove_test_server_root(root);
}

#[test]
fn prefill_failure_restores_the_existing_parent() {
    let root = test_server_root("branch-rollback");
    let mut service = group_service(&root);
    resident_cpu_source(
        &mut service.executor_mut().server,
        "parent",
        group_options(7),
    );
    let before = service.executor().server.sessions["parent"]
        .generation
        .evaluated_tokens()
        .to_vec();
    let mut chat = admit_group_plan(
        &mut service,
        group_plan(3, false, "parent", &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]),
    );
    service.tick_batch(scheduler_now_ns()).unwrap();
    assert!(service.executor().tasks[&chat.request_id]
        .pending_prefill
        .is_some());
    service
        .executor_mut()
        .tasks
        .get_mut(&chat.request_id)
        .unwrap()
        .branches
        .as_mut()
        .unwrap()
        .fail_prefill = true;
    let response = run_queued_chat(&mut service, &mut chat);
    assert!(response.starts_with("HTTP/1.1 500"));
    assert_eq!(
        service.executor().server.sessions["parent"]
            .generation
            .evaluated_tokens(),
        before
    );
    drop(chat);
    remove_test_server_root(root);
}

#[test]
fn cancel_body_rejects_duplicates_and_unknown_fields() {
    for body in [
        br#"{"choice":1,"choice":2}"#.as_slice(),
        br#"{"unknown":1}"#,
        br#"{"choice":-1}"#,
    ] {
        assert!(super::super::branch_group::parse_cancel_choice(body).is_err());
    }
}

fn single_choice_oracle(service: &mut ChatService<CpuBackend>, index: usize) -> Value {
    let mut plan = group_plan(1, false, &format!("oracle-{index}"), &[1, 2, 3, 4]);
    plan.options.seed = 42_u64.wrapping_add(index as u64);
    let mut chat = admit_group_plan(service, plan);
    parsed_response(&run_queued_chat(service, &mut chat))
}

fn choice_receipt_top(response: &Value) -> ResponseReceipt {
    ResponseReceipt::from_json(&serde_json::to_vec(&response["leone_receipt"]).unwrap()).unwrap()
}

#[test]
fn group_kv_rejection_leaves_the_parent_unchanged() {
    let root = test_server_root("branch-kv-reject");
    let mut service = group_service_with_capacity(&root, Some(1));
    resident_cpu_source(
        &mut service.executor_mut().server,
        "parent",
        group_options(7),
    );
    let before = service.executor().server.sessions["parent"]
        .generation
        .evaluated_tokens()
        .to_vec();
    let mut chat = admit_group_plan(&mut service, group_plan(2, false, "parent", &[1, 2, 3, 4]));
    let response = read_test_response(&mut chat.client);
    assert!(response.starts_with("HTTP/1.1 429"));
    assert_eq!(parsed_response(&response)["error"]["code"], "kv-capacity");
    assert_eq!(
        service.executor().server.sessions["parent"]
            .generation
            .evaluated_tokens(),
        before
    );
    drop(chat);
    remove_test_server_root(root);
}

#[test]
fn invalid_group_requests_return_400_without_mutating_the_parent() {
    let root = test_server_root("branch-validation");
    let mut service = group_service(&root);
    resident_cpu_source(
        &mut service.executor_mut().server,
        "parent",
        group_options(7),
    );
    let before = service.executor().server.sessions["parent"]
        .generation
        .evaluated_tokens()
        .to_vec();
    let (transport, client, incoming) = test_server_incoming();
    drop((client, incoming));
    for (n, fork) in [(0, Value::Null), (4, Value::Null), (2, json!("parent"))] {
        let body = serde_json::to_vec(&json!({"model":"fixture", "messages":[{"role":"user","content":"hello"}], "n":n, "leone_session":"parent", "leone_fork_session":fork})).unwrap();
        let (mut client, incoming) =
            send_test_request(&transport, "POST", "/v1/chat/completions", &body);
        admit_incoming_request(&mut service, incoming).unwrap();
        assert!(read_test_response(&mut client).starts_with("HTTP/1.1 400"));
        assert_eq!(
            service.executor().server.sessions["parent"]
                .generation
                .evaluated_tokens(),
            before
        );
    }
    drop(transport);
    remove_test_server_root(root);
}

#[test]
fn public_choice_cancel_rejects_single_choice_requests_and_invalid_bodies() {
    let root = test_server_root("branch-cancel-validation");
    let mut service = group_service(&root);
    let mut chat = admit_group_plan(&mut service, group_plan(1, false, "parent", &[1, 2, 3, 4]));
    assert!(cancel_via_route(&mut service, &chat, br#"{"choice":0}"#).starts_with("HTTP/1.1 404"));
    for body in [
        br#"{"choice":1,"choice":2}"#.as_slice(),
        br#"{"unknown":1}"#,
    ] {
        assert!(cancel_via_route(&mut service, &chat, body).starts_with("HTTP/1.1 400"));
    }
    assert!(cancel_via_route(&mut service, &chat, b"").starts_with("HTTP/1.1 202"));
    read_test_response(&mut chat.client);
    drop(chat);
    remove_test_server_root(root);
}

#[test]
fn scheduler_group_limit_changes_only_the_output_limit() {
    let root = test_server_root("branch-policy");
    let mut service = group_service(&root);
    let group = server_scheduler_policy(&service.executor().server, 4, 4).unwrap();
    service.executor_mut().server.max_choices = NonZeroUsize::MIN;
    let single = server_scheduler_policy(&service.executor().server, 4, 4).unwrap();
    assert_eq!(group.max_output_tokens, single.max_output_tokens * 3);
    let mut expected = single;
    expected.max_output_tokens = group.max_output_tokens;
    assert_eq!(group, expected);
    remove_test_server_root(root);
}

#[test]
fn cpu_forked_steps_match_each_seed_oracle() {
    let root = test_server_root("branch-runtime-oracle");
    let mut service = group_service(&root);
    let runtime = &mut service.executor_mut().server.runtime;
    let prompt = [1, 2, 3, 4];
    let mut parent = GenerationSession::new();
    prefill_cpu_parent(runtime, &mut parent, &prompt);
    let mut children = runtime
        .fork_branches(
            &parent,
            NonZeroUsize::new(3).unwrap(),
            NonZeroUsize::new(6).unwrap(),
        )
        .unwrap();
    let options: Vec<_> = (0..3).map(|i| group_options(42 + i)).collect();
    let mut transcripts = vec![prompt.to_vec(); 3];
    for _ in 0..6 {
        for ((session, transcript), options) in
            children.iter_mut().zip(&mut transcripts).zip(&options)
        {
            let mut options = options.clone();
            options.max_tokens = 1;
            let result = runtime
                .generate_session_tokens_with_output_context(
                    session,
                    transcript,
                    options,
                    &leone::GenerationOutputContext::new(prompt.len(), None),
                    |_| Ok(()),
                    || false,
                    || false,
                )
                .unwrap();
            transcript.extend(result.tokens);
        }
    }
    for (i, transcript) in transcripts.iter().enumerate() {
        assert_eq!(
            transcript[prompt.len()..],
            isolated_cpu_tokens(runtime, &prompt, &options[i])
        );
    }
    assert_eq!(parent.evaluated_tokens(), prompt);
    remove_test_server_root(root);
}

fn prefill_cpu_parent(
    runtime: &mut Runtime<CpuBackend>,
    parent: &mut GenerationSession<CpuBackend>,
    prompt: &[u32],
) {
    let mut pending = runtime
        .begin_prefill(parent, prompt, group_options(42))
        .unwrap();
    loop {
        match runtime
            .advance_prefill(pending, NonZeroUsize::new(4).unwrap(), || false)
            .unwrap()
        {
            leone::PrefillProgress::Pending(next) => pending = next,
            leone::PrefillProgress::Ready(ready) => {
                runtime.finish_prefill(ready, parent).unwrap();
                break;
            }
            _ => panic!("prefill cancelled"),
        }
    }
}

#[test]
fn cancel_before_prefill_retains_an_existing_parent() {
    let wire = cancel_unforked_group(false);
    assert!(wire.starts_with("HTTP/1.1 409 "), "{wire}");
    assert_eq!(parsed_response(&wire), prefill_cancel_error());
}

#[test]
fn cancel_during_group_prefill_writes_one_sse_terminal() {
    let wire = cancel_unforked_group(true);
    assert!(wire.starts_with("HTTP/1.1 200 OK\r\n"), "{wire}");
    let events = sse_values(&wire);
    assert_eq!(events.last(), Some(&prefill_cancel_error()));
    assert_eq!(
        events
            .iter()
            .filter(|event| event.get("error").is_some())
            .count(),
        1
    );
    assert_eq!(wire.matches("data: [DONE]\n\n").count(), 1);
    assert!(
        wire.ends_with("e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n"),
        "{wire}"
    );
}

fn cancel_unforked_group(stream: bool) -> String {
    let root = test_server_root("branch-cancel-before-prefill");
    let mut service = group_service(&root);
    resident_cpu_source(
        &mut service.executor_mut().server,
        "parent",
        group_options(7),
    );
    let before = service.executor().server.sessions["parent"]
        .generation
        .evaluated_tokens()
        .to_vec();
    let prompt: Vec<_> = (1..=12).collect();
    let mut chat = admit_group_plan(&mut service, group_plan(3, stream, "parent", &prompt));
    if stream {
        service
            .tick_batch(scheduler_now_ns())
            .expect("start prefill");
        let task = &service.executor().tasks[&chat.request_id];
        assert!(task.headers_written);
        assert!(task.pending_prefill.is_some() && task.request_replay.is_none());
    }
    let acknowledgement = cancel_via_route(&mut service, &chat, b"");
    assert!(
        acknowledgement.starts_with("HTTP/1.1 202 Accepted\r\n"),
        "{acknowledgement}"
    );
    let wire = read_test_response(&mut chat.client);
    assert_eq!(wire.matches("HTTP/1.1").count(), 1);
    assert!(!wire.contains("leone_receipt"), "{wire}");
    assert!(!root.join("receipts").exists());
    let sessions = &service.executor().server.sessions;
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions["parent"].generation.evaluated_tokens(), before);
    drop((chat, service));
    remove_test_server_root(root);
    wire
}

#[test]
fn missing_batch_task_restores_both_peers() {
    let root = test_server_root("branch-missing-row");
    let mut service = group_service(&root);
    let mut chat = admit_group(&mut service, false);
    service.tick_batch(scheduler_now_ns()).unwrap();
    let parent = service
        .executor_mut()
        .tasks
        .get_mut(&chat.request_id)
        .unwrap();
    let group = parent.branches.as_mut().unwrap();
    assert!(group.restore_with_missing_row(chat.request_id).is_err());
    let id = parent.completion_id.clone();
    let response = parsed_response(&run_queued_chat(&mut service, &mut chat));
    for index in 0..3 {
        let choice = &response["choices"][index];
        assert_eq!(choice["leone_session"], format!("{id}-{index}"));
        assert_eq!(
            choice_receipt(choice).claim.branch_group.unwrap().choice,
            index as u32
        );
    }
    drop(chat);
    remove_test_server_root(root);
}

#[test]
fn failed_choice_has_a_signed_error_and_other_choices_finish() {
    let root = test_server_root("branch-choice-failure");
    let mut service = group_service(&root);
    let mut chat = admit_group(&mut service, false);
    service.tick_batch(scheduler_now_ns()).unwrap();
    service
        .executor_mut()
        .tasks
        .get_mut(&chat.request_id)
        .unwrap()
        .branches
        .as_mut()
        .unwrap()
        .fail_choice(1);
    let response = parsed_response(&run_queued_chat(&mut service, &mut chat));
    let failed = &response["choices"][1];
    assert_eq!(failed["finish_reason"], "error");
    assert_eq!(failed["error"]["type"], "server_error");
    assert_eq!(choice_receipt(failed).claim.finish_reason, "error");
    assert!(!server_has_session_identity(
        &service.executor().server,
        failed["leone_session"].as_str().unwrap()
    )
    .unwrap());
    for index in [0, 2] {
        assert_ne!(response["choices"][index]["finish_reason"], "error");
    }
    assert!(service.executor().server.sessions.contains_key("parent"));
    drop(chat);
    remove_test_server_root(root);
}

#[test]
fn group_step_progress_guard_requires_tokens_or_finished_choices() {
    assert!(group_step_stalled(0, 0));
    assert!(!group_step_stalled(1, 0));
    assert!(!group_step_stalled(0, 1));
    assert!(!group_step_stalled(1, 1));
}

fn finalization_context(request: &ChatRequest, group: bool) -> ChatResponseContext<'_> {
    let output = if group {
        ChoiceOutput {
            index: 1,
            binding: Some(leone_receipt::BranchGroupBinding {
                group_id: "chatcmpl-finalization".into(),
                parent_session: "parent".into(),
                choice: 1,
                choices: 3,
            }),
            error: None,
        }
    } else {
        ChoiceOutput::default()
    };
    ChatResponseContext {
        output,
        request,
        session_id: "chatcmpl-finalization-1".into(),
        completion_id: "chatcmpl-finalization".into(),
        created: 1,
        request_sha256: sha256_bytes(b"finalization"),
        seed: 42,
        model_id: "fixture".into(),
        cors_origin: None,
    }
}

fn finalization_generation() -> ChatGeneration {
    ChatGeneration {
        audit: None,
        prompt_tokens: vec![1, 2, 3, 4],
        tokens: vec![2],
        request_replay: Some(leone::SessionReplay::default()),
        cancelled: false,
        stop: None,
        eos: false,
        prefill: Default::default(),
        telemetry: ChatTelemetry {
            prefill_chunks: 1,
            prefill_tokens: 4,
            decode_quanta: 1,
            phase_trace: vec![DispatchKind::Prefill, DispatchKind::Decode],
        },
    }
}

#[test]
fn streaming_finalization_skips_nonstream_choice_construction() {
    let root = test_server_root("branch-stream-finalization");
    let mut service = group_service(&root);
    let server = &mut service.executor_mut().server;
    for group in [false, true] {
        let choices = if group { 3 } else { 1 };
        let request = group_plan(choices, true, "parent", &[1, 2, 3, 4]).request;
        let context = finalization_context(&request, group);
        resident_cpu_source(server, &context.session_id, group_options(42));
        let mut stored = server.sessions.remove(&context.session_id);
        let mut wire = Vec::new();
        let result = finish_choice_response(
            server,
            &mut wire,
            &context,
            &mut Utf8Stream::default(),
            &mut stored,
            &finalization_generation(),
        )
        .unwrap();
        assert_eq!(result, Value::Null);
        let wire = String::from_utf8(wire).unwrap();
        let values = sse_values(&wire);
        let terminal = values
            .iter()
            .find(|value| value.get("leone_receipt").is_some())
            .unwrap();
        assert_eq!(terminal["choices"][0]["finish_reason"], "length");
        assert_eq!(choice_receipt(terminal).claim.branch_group.is_some(), group);
        assert_eq!(wire.contains("data: [DONE]"), !group);
    }
    remove_test_server_root(root);
}

#[test]
fn failed_choice_without_session_has_null_content_and_signed_receipt() {
    let root = test_server_root("branch-error-finalization");
    let mut service = group_service(&root);
    let server = &mut service.executor_mut().server;
    for stream in [false, true] {
        let request = group_plan(3, stream, "parent", &[1, 2, 3, 4]).request;
        let mut context = finalization_context(&request, true);
        context.output.error = Some("injected finalization failure".into());
        let mut stored = None;
        let mut wire = Vec::new();
        let value = finish_failed_choice(
            server,
            &mut wire,
            &context,
            &mut Utf8Stream::default(),
            &mut stored,
            &finalization_generation(),
        );
        assert!(stored.is_none());
        assert!(server.sessions.is_empty());
        assert_finalization_error(value, wire, stream);
    }
    let receipts = fs::read_dir(server.receipt_signer.as_ref().unwrap().directory())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "json")
        })
        .count();
    assert_eq!(receipts, 2);
    remove_test_server_root(root);
}

fn assert_finalization_error(value: Value, wire: Vec<u8>, stream: bool) {
    let choice = if stream {
        assert_eq!(value, Value::Null);
        sse_values(&String::from_utf8(wire).unwrap()).pop().unwrap()
    } else {
        assert!(wire.is_empty());
        assert_eq!(
            value["message"],
            json!({"role": "assistant", "content": null})
        );
        value
    };
    let receipt = choice_receipt(&choice);
    assert_eq!(receipt.claim.finish_reason, "error");
    assert_eq!(
        receipt.claim.schema_version,
        leone_receipt::RESPONSE_SCHEMA_V2
    );
    assert_eq!(receipt.claim.branch_group.unwrap().choice, 1);
    assert_eq!(choice["error"]["message"], "injected finalization failure");
}
