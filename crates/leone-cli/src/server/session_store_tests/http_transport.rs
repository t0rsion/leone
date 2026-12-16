use super::*;

#[test]
fn forwarded_identity_requires_explicit_trusted_proxy() {
    let mut headers = BTreeMap::new();
    headers.insert(
        "x-forwarded-for".to_owned(),
        "198.51.100.9, 192.0.2.44, 192.0.2.1".to_owned(),
    );
    let request = HttpRequest {
        method: "GET".to_owned(),
        path: "/health".to_owned(),
        headers,
        body: Vec::new(),
    };
    let peer = "127.0.0.1:8080".parse().expect("peer");
    assert_eq!(request_client_identity(&request, peer, &[]), peer.ip());
    assert_eq!(
        request_client_identity(&request, peer, &[peer.ip(), "192.0.2.1".parse().unwrap()],),
        "192.0.2.44".parse::<IpAddr>().expect("forwarded identity")
    );
    assert_eq!(request_client_identity(&request, peer, &[]), peer.ip());
}

#[test]
fn mapped_proxy_identity_uses_one_client_quota_key() {
    let request = HttpRequest {
        method: "GET".to_owned(),
        path: "/health".to_owned(),
        headers: BTreeMap::from([("x-forwarded-for".to_owned(), "192.0.2.44".to_owned())]),
        body: Vec::new(),
    };
    let peer = "[::ffff:127.0.0.1]:8080".parse().expect("mapped peer");
    assert_eq!(
        request_client_identity(&request, peer, &["127.0.0.1".parse().unwrap()]),
        "192.0.2.44".parse::<IpAddr>().unwrap()
    );
}

#[test]
fn invalid_forwarded_identity_falls_back_to_proxy() {
    let request = HttpRequest {
        method: "GET".to_owned(),
        path: "/health".to_owned(),
        headers: BTreeMap::from([(
            "x-forwarded-for".to_owned(),
            "198.51.100.9, 192.0.2.44:8080".to_owned(),
        )]),
        body: Vec::new(),
    };
    let peer = "127.0.0.1:8080".parse().expect("peer");
    assert_eq!(
        request_client_identity(&request, peer, &[peer.ip()]),
        peer.ip()
    );
}

#[test]
fn trusted_proxy_transport_uses_rightmost_untrusted_hop() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = Transport::bind(
        "127.0.0.1:0".parse().expect("address"),
        crate::transport::Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 1024,
            read_timeout: Duration::from_secs(1),
            write_timeout: Duration::from_millis(100),
            trusted_proxy_ips: vec!["127.0.0.1".parse().expect("proxy")],
        },
        Arc::clone(&stop),
        read_request,
        request_client_identity,
    )
    .expect("transport");
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(
            b"GET /health HTTP/1.1\r\nX-Forwarded-For: 198.51.100.9, 192.0.2.44, 127.0.0.1\r\n\r\n",
        )
        .expect("request");
    let incoming = receive_transport_request(&transport);
    assert_eq!(
        incoming.client_id,
        "192.0.2.44".parse::<IpAddr>().expect("client identity")
    );
    drop(incoming);
    stop.store(true, Ordering::Release);
}

#[test]
fn oversized_request_returns_typed_payload_error() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = Transport::bind(
        "127.0.0.1:0".parse().expect("address"),
        crate::transport::Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 1024,
            read_timeout: Duration::from_secs(1),
            write_timeout: Duration::from_millis(100),
            trusted_proxy_ips: Vec::new(),
        },
        Arc::clone(&stop),
        read_request,
        request_client_identity,
    )
    .expect("transport");
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 4194305\r\n\r\n")
        .expect("request");
    client
        .write_all(b"partial body still uploading")
        .expect("body");
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = String::new();
    client.read_to_string(&mut response).expect("response");
    assert!(response.starts_with("HTTP/1.1 413 Payload Too Large"));
    assert!(response.contains("transport-body-too-large"));
    stop.store(true, Ordering::Release);
}

#[test]
fn expired_stream_preserves_http_and_chunk_boundaries() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = Transport::bind(
        "127.0.0.1:0".parse().expect("address"),
        crate::transport::Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 4096,
            read_timeout: Duration::from_millis(50),
            write_timeout: Duration::from_millis(50),
            trusted_proxy_ips: Vec::new(),
        },
        Arc::clone(&stop),
        read_request,
        request_client_identity,
    )
    .expect("transport");
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"GET /stream HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_transport_request(&transport);
    let mut output = incoming.output.clone();
    output.mark_streaming();
    let header = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n";
    let role = b"data: role\n\n";
    let error = b"data: {\"error\":{\"message\":\"the request deadline expired\"}}\n\n";
    let done = b"data: [DONE]\n\n";
    let chunk = |payload: &[u8]| {
        let mut frame = Vec::new();
        write!(&mut frame, "{:x}\r\n", payload.len()).expect("chunk size");
        frame.extend_from_slice(payload);
        frame.extend_from_slice(b"\r\n");
        frame
    };
    output.write_all(header).expect("headers");
    output.write_all(&chunk(role)).expect("role chunk");
    assert!(output.begin_terminal_response());
    thread::sleep(Duration::from_millis(75));
    incoming.cancellation.cancel();
    output.write_all(&chunk(error)).expect("error chunk");
    output.write_all(&chunk(done)).expect("done chunk");
    output.write_all(b"0\r\n\r\n").expect("end chunk");
    drop(output);
    drop(incoming);
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = Vec::new();
    client.read_to_end(&mut response).expect("response");
    let mut expected = header.to_vec();
    expected.extend_from_slice(&chunk(role));
    expected.extend_from_slice(&chunk(error));
    expected.extend_from_slice(&chunk(done));
    expected.extend_from_slice(b"0\r\n\r\n");
    assert_eq!(response, expected);
    stop.store(true, Ordering::Release);
}

#[test]
fn server_completion_claim_prevents_transport_timeout_response() {
    let (root, mut executor) =
        test_server_fixture("completion-claim", Some(Duration::from_millis(300)));
    let (transport, mut client, incoming) =
        test_server_incoming_with(Duration::from_millis(200), 1 << 20);
    let task = test_chat_task(incoming, false, "completion-claim");

    executor.tasks.insert(RequestId(1), task);
    executor
        .finish(RequestId(1), RequestStatus::Finished)
        .expect("server completion");
    thread::sleep(Duration::from_millis(350));
    let response = read_test_response(&mut client);
    assert_eq!(response.matches("HTTP/1.1").count(), 1);
    assert!(!response.contains("408 Request Timeout"));
    assert!(response.contains("\"leone_receipt\""));
    assert!(executor.server.sessions.contains_key("completion-claim"));
    drop(transport);
    remove_test_server_root(root);
}

#[test]
fn writer_owned_deadline_discards_late_server_completion() {
    let (root, mut executor) = test_server_fixture("writer-deadline", None);
    let receipts = root.join("receipts");
    let (transport, mut client, incoming) =
        test_server_incoming_with(Duration::from_millis(50), 1 << 20);
    thread::sleep(Duration::from_millis(350));
    let task = test_chat_task(incoming, false, "writer-deadline");

    executor.tasks.insert(RequestId(1), task);
    executor
        .finish(RequestId(1), RequestStatus::Finished)
        .expect("late completion is request-local");
    let response = read_test_response(&mut client);
    assert_eq!(response.matches("HTTP/1.1").count(), 1);
    assert!(response.starts_with("HTTP/1.1 408 Request Timeout\r\n"));
    assert!(!executor.server.sessions.contains_key("writer-deadline"));
    assert!(!receipts.exists());
    drop(transport);
    remove_test_server_root(root);
}

#[test]
fn delayed_persistence_and_receipt_after_grace_discards_session() {
    let (root, mut executor) =
        test_server_fixture("completion-delay", Some(Duration::from_millis(350)));
    let receipts = root.join("receipts");
    let session_store_root = root.join("sessions");
    let (session_store, persisted, _) =
        SessionStore::open(session_store_root.clone(), 8).expect("session store");
    executor.server.session_store = Some(session_store);
    install_test_archives(&mut executor.server, persisted);
    let (transport, mut client, incoming) =
        test_server_incoming_with(Duration::from_millis(50), 1 << 20);
    let task = test_chat_task(incoming, false, "completion-delay");

    executor.tasks.insert(RequestId(1), task);
    executor
        .finish(RequestId(1), RequestStatus::Finished)
        .expect("disconnected completion is request-local");
    let response = read_test_response(&mut client);
    assert!(response.is_empty());
    assert!(!executor.server.sessions.contains_key("completion-delay"));
    let receipt_count = fs::read_dir(&receipts)
        .expect("receipt directory")
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "json"))
        .count();
    assert_eq!(receipt_count, 1);
    let reference_count = fs::read_dir(session_store_root.join("refs"))
        .expect("session references")
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "json"))
        .count();
    assert_eq!(reference_count, 0);
    let blob_count = fs::read_dir(session_store_root.join("blobs"))
        .expect("session blobs")
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "json"))
        .count();
    assert_eq!(blob_count, 1);
    drop(transport);
    remove_test_server_root(root);
}

#[test]
fn server_stream_completion_has_one_terminal_sequence_after_slow_read() {
    let (root, mut executor) = test_server_fixture("stream-completion", None);
    let (transport, mut client, incoming) =
        test_server_incoming_with(Duration::from_secs(1), 16 << 20);
    let mut task = test_chat_task(incoming, true, "stream-completion");
    task.streamed.pending = vec![b'x'; 8 << 20];

    executor.tasks.insert(RequestId(1), task);
    executor
        .finish(RequestId(1), RequestStatus::Finished)
        .expect("stream completion");
    thread::sleep(Duration::from_millis(100));
    let response = read_test_response(&mut client);
    assert_eq!(response.matches("HTTP/1.1").count(), 1);
    assert_eq!(response.matches("data: [DONE]").count(), 1);
    assert_eq!(response.matches("0\r\n\r\n").count(), 1);
    drop(transport);
    remove_test_server_root(root);
}

#[test]
fn transport_rejection_is_not_recorded_as_client_disconnect() {
    let context = FinishContext {
        client_cancelled: false,
        client_cancelled_at_ns: None,
        deadline_expired: false,
        deadline_expired_at_ns: None,
        disconnected: false,
        disconnected_at_ns: None,
        failed: false,
    };
    let result: Result<(), Box<dyn Error>> = Err(Box::new(io::Error::new(
        io::ErrorKind::WouldBlock,
        "response queue is full",
    )));
    let observation = finish_observation(
        RequestStatus::Cancelled,
        &context,
        &result,
        false,
        DeliveryFailurePhase::EnqueueRejected,
        None,
    );
    assert_eq!(observation.cause, TerminalCause::TransportFailure);
    assert!(!observation.disconnected);
    assert_eq!(observation.delivery_status, DeliveryStatus::EnqueueRejected);
}

#[test]
fn late_transport_failure_overrides_earlier_disconnect_observation() {
    let context = FinishContext {
        client_cancelled: false,
        client_cancelled_at_ns: None,
        deadline_expired: false,
        deadline_expired_at_ns: None,
        disconnected: true,
        disconnected_at_ns: Some(12),
        failed: false,
    };
    let result: Result<(), Box<dyn Error>> = Err(Box::new(io::Error::new(
        io::ErrorKind::BrokenPipe,
        "socket writer failed",
    )));
    let observation = finish_observation(
        RequestStatus::Finished,
        &context,
        &result,
        true,
        DeliveryFailurePhase::SocketWrite,
        Some(12),
    );
    assert_eq!(observation.cause, TerminalCause::TransportFailure);
    assert!(!observation.disconnected);
    assert_eq!(
        observation.delivery_status,
        DeliveryStatus::SocketWriteFailed
    );
}

#[test]
fn terminal_cause_keeps_deadline_and_disconnect_timestamps() {
    let expired = FinishContext {
        deadline_expired: true,
        deadline_expired_at_ns: Some(55),
        ..FinishContext::default()
    };
    assert_eq!(
        active_terminal_cause(RequestStatus::DeadlineExpired, &expired, false),
        TerminalCause::DeadlineExpired {
            requested_at_ns: Some(55)
        }
    );
    let disconnected = FinishContext {
        disconnected: true,
        disconnected_at_ns: Some(66),
        ..FinishContext::default()
    };
    assert_eq!(
        active_terminal_cause(RequestStatus::Cancelled, &disconnected, false),
        TerminalCause::Disconnected {
            requested_at_ns: Some(66)
        }
    );
    let cancelled_and_expired = FinishContext {
        client_cancelled: true,
        client_cancelled_at_ns: Some(77),
        deadline_expired_at_ns: Some(88),
        ..expired
    };
    assert_eq!(
        active_terminal_cause(RequestStatus::Cancelled, &cancelled_and_expired, false),
        TerminalCause::DeadlineExpired {
            requested_at_ns: Some(88)
        }
    );
}

#[test]
fn transport_limits_and_origin_policy_are_explicit() {
    let defaults = parse(&["-m".to_owned(), "model.gguf".to_owned()]).expect("defaults");
    assert_eq!(defaults.max_connections, 64);
    assert_eq!(defaults.max_connections_per_client, 4);
    assert_eq!(defaults.max_pending_requests, 64);
    assert!(defaults.cors_origins.is_empty());
    assert!(defaults.proxy_origin.is_none());
    assert!(defaults.trusted_proxy_ips.is_empty());

    let configured = parse(&[
        "-m".to_owned(),
        "model.gguf".to_owned(),
        "--max-connections".to_owned(),
        "4".to_owned(),
        "--max-connections-per-client".to_owned(),
        "2".to_owned(),
        "--max-pending-requests".to_owned(),
        "3".to_owned(),
        "--max-output-bytes".to_owned(),
        "4096".to_owned(),
        "--request-timeout-ms".to_owned(),
        "1200".to_owned(),
        "--cors-origin".to_owned(),
        "https://client.example".to_owned(),
        "--proxy-origin".to_owned(),
        "https://proxy.example".to_owned(),
        "--trusted-proxy".to_owned(),
        "127.0.0.1".to_owned(),
    ])
    .expect("configured transport");
    assert_eq!(configured.max_connections, 4);
    assert_eq!(configured.max_connections_per_client, 2);
    assert_eq!(configured.max_pending_requests, 3);
    assert_eq!(configured.max_output_bytes, 4096);
    assert_eq!(configured.request_timeout_ms, 1200);
    assert_eq!(
        configured.cors_origins,
        vec!["https://client.example".to_owned()]
    );
    assert_eq!(
        configured.proxy_origin.as_deref(),
        Some("https://proxy.example")
    );
    assert_eq!(
        configured.trusted_proxy_ips,
        vec!["127.0.0.1".parse::<IpAddr>().unwrap()]
    );
    assert!(parse(&[
        "-m".to_owned(),
        "model.gguf".to_owned(),
        "--cors-origin".to_owned(),
        "*".to_owned(),
    ])
    .is_err());
    assert!(parse(&[
        "-m".to_owned(),
        "model.gguf".to_owned(),
        "--proxy-origin".to_owned(),
        "https://proxy.example\r\nX-Injected: true".to_owned(),
    ])
    .is_err());
}

#[test]
fn scheduled_request_errors_use_the_openai_shape() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind test listener");
    let mut client = TcpStream::connect(listener.local_addr().expect("listener address"))
        .expect("connect test client");
    let (mut server, _) = listener.accept().expect("accept test client");

    let result = scheduled_request_or_error::<()>(
        &mut server,
        Err(invalid_data("invalid request").into()),
        None,
    )
    .expect("write error response");
    assert!(result.is_none());
    drop(server);

    let mut response = String::new();
    client
        .read_to_string(&mut response)
        .expect("read error response");
    assert!(response.starts_with("HTTP/1.1 400 Error\r\n"));
    assert!(response.contains("\"type\":\"invalid_request_error\""));
    assert!(response.contains("\"message\":\"invalid request\""));
}

#[test]
fn admission_rejections_use_typed_openai_errors() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind test listener");
    let mut client = TcpStream::connect(listener.local_addr().expect("listener address"))
        .expect("connect test client");
    let (mut server, _) = listener.accept().expect("accept test client");

    write_admission_rejection(&mut server, AdmissionReject::KvCapacity).expect("write rejection");
    drop(server);

    let mut response = String::new();
    client
        .read_to_string(&mut response)
        .expect("read rejection");
    assert!(response.starts_with("HTTP/1.1 429 Error\r\n"));
    assert!(response.contains("\"type\":\"server_overloaded\""));
    assert!(response.contains("\"code\":\"kv-capacity\""));
}
