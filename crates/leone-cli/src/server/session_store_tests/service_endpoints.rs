use super::*;

#[test]
fn service_metrics_endpoint_uses_complete_bounded_response() {
    let (root, executor) = test_server_fixture("metrics-endpoint", None);
    let policy = server_scheduler_policy(&executor.server, 4, 1).expect("scheduler policy");
    let mut service = ScheduledService::new(policy, executor).expect("service");
    let (transport, mut client, mut incoming) = test_server_incoming();
    incoming.request.path = "/debug/service-metrics".to_owned();
    admit_incoming_request(&mut service, incoming).expect("metrics request");
    let response = read_test_response(&mut client);
    assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(response.contains("\"token_timing_definition\""));
    assert!(response.contains("\"collection_losses\""));
    let body = response
        .split_once("\r\n\r\n")
        .map(|(_, body)| body)
        .expect("metrics response body");
    let value: serde_json::Value = serde_json::from_str(body).expect("metrics JSON");
    assert!(value["requests"]["values"].is_array());
    assert!(value["terminal_requests"].is_null());
    assert!(value["source_id"].is_string());
    assert!(value["process_instance_id"].is_string());
    assert!(value["physical_tracker_ledger"].is_string());
    assert_eq!(value["clock_domain"], "caller_monotonic_ns");
    drop(transport);
    remove_test_server_root(root);
}

#[test]
fn service_capabilities_endpoint_reports_fork_method() {
    let (root, executor) = test_server_fixture("capabilities-endpoint", None);
    let policy = server_scheduler_policy(&executor.server, 4, 1).expect("scheduler policy");
    let mut service = ScheduledService::new(policy, executor).expect("service");
    let (transport, mut client, mut incoming) = test_server_incoming();
    incoming.request.path = "/debug/service-capabilities".to_owned();
    admit_incoming_request(&mut service, incoming).expect("capabilities request");
    let response = read_test_response(&mut client);
    assert!(response.starts_with("HTTP/1.1 200 OK\r\n"));
    let body = response
        .split_once("\r\n\r\n")
        .map(|(_, body)| body)
        .expect("capabilities response body");
    let value: serde_json::Value = serde_json::from_str(body).expect("capabilities JSON");
    assert_eq!(value["schema_version"], 1);
    assert_eq!(value["branch_methods"], json!(["leone_fork_session"]));
    drop(transport);
    remove_test_server_root(root);
}

#[test]
fn cancellation_endpoint_records_client_terminal_state_and_reclaims_request() {
    queued_request_releases_capacity(QueuedTermination::Cancel);
}

#[test]
fn deadline_expires_queued_request_and_reclaims_capacity() {
    queued_request_releases_capacity(QueuedTermination::Deadline);
}

#[test]
fn disconnect_retires_queued_request_and_reclaims_capacity() {
    queued_request_releases_capacity(QueuedTermination::Disconnect);
}

enum QueuedTermination {
    Cancel,
    Deadline,
    Disconnect,
}

fn queued_request_releases_capacity(termination: QueuedTermination) {
    let model = cpu_chat_fixture();
    let executor = test_server_executor_from_server(cpu_server(model.path()));
    let policy = server_scheduler_policy(&executor.server, 2, 1).expect("scheduler policy");
    let mut service = ScheduledService::new(policy, executor).expect("service");
    let transport = bind_test_server_transport(Duration::from_secs(5), 1 << 20, 4);
    let (mut client_a, incoming_a) = queued_chat_request(&transport, "a", false);
    let id_a = RequestId(incoming_a.request_id);
    admit_incoming_request(&mut service, incoming_a).expect("admit A");
    let reserved_with_a = service.scheduler().reserved_kv_bytes();

    let (mut client_b, mut incoming_b) = queued_chat_request(&transport, "b", true);
    let id_b = RequestId(incoming_b.request_id);
    if matches!(termination, QueuedTermination::Deadline) {
        // Leave the transport writer time to send the scheduler's timeout response.
        incoming_b.deadline = std::time::Instant::now() + Duration::from_millis(200);
    }
    let deadline = incoming_b.deadline;
    admit_incoming_request(&mut service, incoming_b).expect("admit B");
    let first = service.tick_batch(scheduler_now_ns()).expect("dispatch A");
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].completion.request_id, id_a);
    assert_eq!(first[0].kind, DispatchKind::Prefill);
    assert_eq!(service.status(id_a), Some(RequestStatus::Queued));
    let task = &service.executor().tasks[&id_b];
    let wire_id = task.completion_id.clone();
    assert_eq!(service.status(id_b), Some(RequestStatus::Queued));
    assert!(task.pending_prefill.is_none() && task.request_replay.is_none());
    assert!(!task.headers_written);
    assert!(service.scheduler().reserved_kv_bytes() > reserved_with_a);

    let (mut blocked_client, blocked) = queued_chat_request(&transport, "c", false);
    let blocked_id = RequestId(blocked.request_id);
    admit_incoming_request(&mut service, blocked).expect("reject at capacity");
    assert_eq!(service.status(blocked_id), Some(RequestStatus::Rejected));
    let rejected = read_test_response(&mut blocked_client);
    assert!(rejected.starts_with("HTTP/1.1 429 "), "{rejected}");
    assert!(rejected.contains("active-limit"), "{rejected}");

    let (timestamps, cause, outcome, delivery) = match termination {
        QueuedTermination::Cancel => {
            let (mut client, incoming) = send_test_request(
                &transport,
                "POST",
                &format!("/debug/service-requests/{wire_id}/cancel"),
                &[],
            );
            let before = scheduler_now_ns();
            admit_incoming_request(&mut service, incoming).expect("cancel B");
            let after = scheduler_now_ns();
            let response = read_test_response(&mut client);
            assert!(
                response.starts_with("HTTP/1.1 202 Accepted\r\n"),
                "{response}"
            );
            assert!(response.contains("\"reclaimed\":true"));
            assert!(response.contains(&wire_id));
            let response = assert_terminal_response(&mut client_b, 409);
            let body = response.split_once("\r\n\r\n").expect("error body").1;
            assert_eq!(
                serde_json::from_str::<Value>(body).unwrap(),
                prefill_cancel_error()
            );
            (
                before..=after,
                "client_cancellation",
                "cancelled",
                DeliveryStatus::Queued,
            )
        }
        QueuedTermination::Deadline => {
            std::thread::sleep(deadline.saturating_duration_since(std::time::Instant::now()));
            let at = scheduler_now_ns();
            let next = service.tick_batch(at).expect("expire B");
            assert!(next
                .iter()
                .all(|quantum| quantum.completion.request_id != id_b));
            let response = assert_terminal_response(&mut client_b, 408);
            assert!(
                response.contains("the request deadline expired"),
                "{response}"
            );
            (
                at..=at,
                "deadline_expired",
                "deadline_expired",
                DeliveryStatus::Queued,
            )
        }
        QueuedTermination::Disconnect => {
            let at = scheduler_now_ns();
            // A TCP FIN can be a half-close. Model the state reported after a socket reset.
            let task = service.executor_mut().tasks.get_mut(&id_b).expect("B");
            task.disconnected = true;
            task.disconnected_at_ns = Some(at);
            task.cancellation.cancel();
            cancel_unresponsive_requests(&mut service).expect("retire disconnected B");
            assert!(read_test_response(&mut client_b).is_empty());
            (
                at..=at,
                "client_disconnected",
                "client_disconnected",
                DeliveryStatus::NotAttempted,
            )
        }
    };

    let executor = service.executor();
    let terminal = executor
        .server
        .metrics
        .terminal_status_by_id(&wire_id)
        .expect("terminal metrics");
    assert_eq!(terminal.numeric_request_id, id_b.0);
    assert_eq!(terminal.outcome, outcome);
    assert_eq!(terminal.delivery_status, delivery);
    assert!(terminal.reclaimed);
    let metrics: Value =
        serde_json::from_slice(&executor.server.metrics.body().1).expect("metrics");
    let samples = metrics["cancellation"]["values"]
        .as_array()
        .expect("control samples");
    assert_eq!(samples.len(), 1);
    assert_eq!(samples[0]["request_id"], id_b.0.to_string());
    assert_eq!(samples[0]["reason"], cause);
    assert_eq!(samples[0]["latency_ns"]["status"], "observed");
    let latency = samples[0]["latency_ns"]["value"]
        .as_u64()
        .expect("control latency");
    let observed_at = terminal
        .terminal_at_ns
        .checked_sub(latency)
        .expect("control timestamp");
    assert!(timestamps.contains(&observed_at));
    assert!(terminal.terminal_at_ns <= scheduler_now_ns());
    assert_eq!(executor.request_id_by_wire(&wire_id), None);
    assert!(!server_has_session_identity(&executor.server, "b").unwrap());
    let status = match termination {
        QueuedTermination::Deadline => RequestStatus::DeadlineExpired,
        QueuedTermination::Cancel | QueuedTermination::Disconnect => RequestStatus::Cancelled,
    };
    assert_eq!(service.status(id_b), Some(status));
    assert!(service.scheduler().memory_reservation(id_b).is_none());
    assert_eq!(service.scheduler().reserved_kv_bytes(), reserved_with_a);

    let (mut client_c, incoming_c) = queued_chat_request(&transport, "c", false);
    let id_c = RequestId(incoming_c.request_id);
    assert_eq!(service.status(id_a), Some(RequestStatus::Queued));
    admit_incoming_request(&mut service, incoming_c).expect("admit C before A completes");
    assert_eq!(service.status(id_c), Some(RequestStatus::Queued));
    while service.has_runnable_requests() {
        service
            .tick_batch(scheduler_now_ns())
            .expect("complete admitted chats");
    }
    for client in [&mut client_a, &mut client_c] {
        let response = read_test_response(client);
        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
    }
}

fn assert_terminal_response(client: &mut TcpStream, status: u16) -> String {
    let response = read_test_response(client);
    assert!(
        response.starts_with(&format!("HTTP/1.1 {status} ")),
        "{response}"
    );
    assert_eq!(response.matches("HTTP/1.1").count(), 1);
    response
}

fn queued_chat_request(
    transport: &Transport<HttpRequest>,
    session: &str,
    stream: bool,
) -> (TcpStream, Incoming<HttpRequest>) {
    let body = json!({
        "model": "fixture",
        "messages": [{"role": "user", "content": "a"}],
        "max_tokens": 2,
        "leone_session": session,
        "stream": stream,
    });
    send_test_request(
        transport,
        "POST",
        "/v1/chat/completions",
        &serde_json::to_vec(&body).unwrap(),
    )
}

#[test]
fn metrics_metadata_bound_grows_with_each_retained_class() {
    let base = metrics_metadata_bytes(1, 1, 1, 1).expect("base metadata bound");
    let more_tokens = metrics_metadata_bytes(1, 1, 2, 1).expect("token metadata bound");
    let more_requests = metrics_metadata_bytes(2, 1, 1, 1).expect("request metadata bound");
    let more_output = metrics_metadata_bytes(1, 1, 1, 2).expect("output metadata bound");
    assert!(more_tokens > base);
    assert!(more_requests > base);
    assert!(more_output > base);
}

#[test]
fn failed_lease_retains_wire_identity_and_removes_mapping() {
    let (root, executor) = test_server_fixture("metrics-failed-lease-identity", None);
    let policy = server_scheduler_policy(&executor.server, 4, 1).expect("policy");
    let mut service = ScheduledService::new(policy, executor).expect("service");
    let (transport, _client, incoming) = test_server_incoming();
    let id = RequestId(incoming.request_id);
    let wire = "chatcmpl-failed-lease".to_owned();
    service
        .executor_mut()
        .server
        .metrics
        .request_started(id, incoming.received_at_ns);
    let (plan, spec) = test_chat_plan_and_spec(
        &incoming,
        "failed-child",
        ChatPlanSource::ExplicitFork {
            parent_id: "missing-parent".to_owned(),
        },
        &wire,
        b"failed-lease",
    );
    assert!(admit_pending_chat(&mut service, spec, pending_test_chat(incoming, plan)).is_err());
    let executor = service.executor();
    let terminal = executor
        .server
        .metrics
        .terminal_status_by_id(&wire)
        .expect("wire terminal");
    assert_eq!(terminal.request_id, wire);
    assert_eq!(terminal.numeric_request_id, id.0);
    assert_eq!(terminal.delivery_status, DeliveryStatus::Queued);
    assert_eq!(executor.request_id_by_wire(&wire), None);
    assert!(executor
        .server
        .metrics
        .terminal_status_by_id(&id.0.to_string())
        .is_some());
    drop(transport);
    remove_test_server_root(root);
}

fn test_chat_plan_and_spec(
    incoming: &Incoming<HttpRequest>,
    session_id: &str,
    source: ChatPlanSource,
    wire: &str,
    request_hash: &[u8],
) -> (ChatPlan, RequestSpec) {
    let request_id = RequestId(incoming.request_id);
    let plan = ChatPlan {
        request: serde_json::from_value(json!({"model": "tiny", "messages": []}))
            .expect("chat request"),
        prompt_tokens: vec![1],
        options: GenerateOptions::greedy(1),
        session_id: session_id.to_owned(),
        source,
        prefix_reused_tokens: 0,
        request_sha256: sha256_bytes(request_hash),
        created: 1,
        completion_id: wire.to_owned(),
        cors_origin: None,
        stop_sequences: Vec::new(),
    };
    let spec = RequestSpec {
        memory_plan: None,
        decode_width: std::num::NonZeroU32::MIN,
        id: request_id,
        arrival_ns: scheduler_now_ns(),
        prompt_tokens: 1,
        prefix_reused_tokens: 0,
        max_output_tokens: 1,
        priority: 1,
        deadline_ns: Some(deadline_ns(incoming.deadline)),
        session_state_copies: std::num::NonZeroU64::MIN,
    };
    (plan, spec)
}
