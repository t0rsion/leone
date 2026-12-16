use super::*;
use std::io::Read;
use std::net::TcpStream;

#[test]
fn config_rejects_unbounded_zero_limits() {
    let config = Config {
        max_connections: 0,
        max_connections_per_client: 1,
        max_pending_requests: 1,
        max_output_bytes: 1,
        read_timeout: Duration::from_secs(1),
        write_timeout: Duration::from_secs(1),
        trusted_proxy_ips: Vec::new(),
    };
    assert!(config.validate().is_err());
}

#[test]
fn output_sink_marks_cancellation_when_byte_budget_is_full() {
    let (mut sink, _receiver) = OutputSink::new(3, 2);
    assert_eq!(sink.write(b"abc").expect("first frame"), 3);
    assert!(sink.write(b"d").is_err());
    assert!(sink.is_cancelled());
}

#[test]
fn output_sink_telemetry_separates_queue_and_socket() {
    let (mut sink, _receiver) = OutputSink::new(16, 2);
    sink.write_all(b"abc").expect("first frame");
    sink.write_all(b"defg").expect("second frame");
    let telemetry = sink.transport_telemetry();
    assert_eq!(telemetry.queue_high_water_bytes, 7);
    assert_eq!(telemetry.socket_blocked_ns, 0);
    assert_eq!(telemetry.socket_blocked_events, 0);
}

#[test]
fn output_sink_records_delivery_failure_after_writer_rejects_frame() {
    let (mut sink, receiver) = OutputSink::new(16, 1);
    drop(receiver);
    assert!(sink.write_all(b"frame").is_err());
    let telemetry = sink.transport_telemetry();
    assert!(telemetry.delivery_failed);
    assert_eq!(
        telemetry.delivery_failure_phase,
        DeliveryFailurePhase::EnqueueRejected
    );
}

#[test]
fn output_sink_retains_client_disconnect_timestamp() {
    let (sink, _receiver) = OutputSink::new(16, 1);
    sink.state.record_client_disconnect();
    let telemetry = sink.transport_telemetry();
    assert!(telemetry.client_disconnected_at_ns.is_some());
    assert!(sink.is_cancelled());
}

#[test]
fn output_sink_pressure_intervals_have_a_fixed_bound() {
    let (sink, _receiver) = OutputSink::new(16, 1);
    for index in 0..(MAX_PRESSURE_INTERVALS + 2) {
        let start_ns = u64::try_from(index).expect("interval index") * 10;
        sink.state.record_socket_blocked(start_ns, start_ns + 3);
    }
    let telemetry = sink.transport_telemetry();
    assert_eq!(
        telemetry.socket_blocked_interval_count,
        MAX_PRESSURE_INTERVALS
    );
    assert_eq!(telemetry.socket_blocked_intervals_dropped, 2);
    assert_eq!(
        telemetry.socket_blocked_ns,
        (MAX_PRESSURE_INTERVALS as u64 + 2) * 3
    );
    assert_eq!(
        telemetry.socket_blocked_events,
        (MAX_PRESSURE_INTERVALS + 2) as u64
    );
    assert_eq!(telemetry.socket_blocked_intervals[0].start_ns, 0);
    assert_eq!(
        telemetry.socket_blocked_intervals[MAX_PRESSURE_INTERVALS - 1].start_ns,
        310
    );
}

#[test]
fn terminal_deadline_grace_is_absolute() {
    let (sink, _receiver) = OutputSink::new(16, 1);
    let deadline = Instant::now()
        .checked_sub(Duration::from_millis(1))
        .unwrap();
    let first = terminal_deadline(&sink.state, deadline);
    thread::sleep(Duration::from_millis(5));
    let second = terminal_deadline(&sink.state, deadline);
    assert_eq!(first, second);
}

#[test]
fn terminal_frame_survives_expired_queued_frames() {
    let (mut sink, receiver) = OutputSink::new(128, 3);
    let deadline = Instant::now()
        .checked_add(Duration::from_millis(10))
        .expect("deadline");
    sink.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
        .expect("header frame");
    sink.write_all(b"5\r\nhello\r\n").expect("content frame");
    thread::sleep(Duration::from_millis(20));
    assert!(sink.begin_terminal_response());
    sink.write_all(b"0\r\n\r\n").expect("terminal frame");
    let cancellation = Cancellation::new();
    let stop = AtomicBool::new(false);
    let header = expect_frame(next_frame(
        &receiver,
        &sink.state,
        &cancellation,
        deadline,
        &stop,
    ));
    let content = expect_frame(next_frame(
        &receiver,
        &sink.state,
        &cancellation,
        deadline,
        &stop,
    ));
    let terminal = expect_frame(next_frame(
        &receiver,
        &sink.state,
        &cancellation,
        deadline,
        &stop,
    ));
    assert!(matches!(header, Frame::Bytes { bytes, .. } if bytes.starts_with(b"HTTP/1.1 200")));
    assert!(matches!(content, Frame::Bytes { bytes, .. } if bytes == b"5\r\nhello\r\n"));
    assert!(matches!(terminal, Frame::Terminal(bytes) if bytes == b"0\r\n\r\n"));
}

#[test]
fn canonical_ip_preserves_native_ipv6_and_maps_ipv4() {
    assert_eq!(
        canonical_ip("::1".parse().expect("IPv6 loopback")),
        "::1".parse::<IpAddr>().expect("IPv6 loopback")
    );
    assert_eq!(
        canonical_ip("::ffff:192.0.2.1".parse().expect("mapped IPv4")),
        "192.0.2.1".parse::<IpAddr>().expect("IPv4 address")
    );
}

#[test]
fn slow_sender_does_not_hold_the_accept_loop() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 4,
            max_connections_per_client: 4,
            max_pending_requests: 4,
            max_output_bytes: 1024,
            read_timeout: Duration::from_millis(100),
            write_timeout: Duration::from_millis(100),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut slow = TcpStream::connect(transport.local_addr()).expect("slow client");
    slow.write_all(b"GET /health HTTP/1.1\r\n")
        .expect("partial request");
    let mut fast = TcpStream::connect(transport.local_addr()).expect("fast client");
    fast.write_all(b"GET /health HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_request(&transport);
    assert_eq!(incoming.request, b"GET /health HTTP/1.1");
    stop.store(true, Ordering::Release);
}

#[test]
fn accepted_socket_waits_for_delayed_request_bytes() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("listener");
    let mut client =
        TcpStream::connect(listener.local_addr().expect("listener address")).expect("client");
    let (mut accepted, _) = listener.accept().expect("accepted client");
    accepted
        .set_nonblocking(true)
        .expect("force accepted socket mode");
    let config = Config {
        max_connections: 1,
        max_connections_per_client: 1,
        max_pending_requests: 1,
        max_output_bytes: 1024,
        read_timeout: Duration::from_secs(1),
        write_timeout: Duration::from_secs(1),
        trusted_proxy_ips: Vec::new(),
    };
    assert!(configure_stream(&accepted, &config));
    client
        .write_all(b"GET /health HTTP/1.1")
        .expect("request prefix");
    let writer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        client.write_all(b"\r\n\r\n").expect("request terminator");
    });
    let result = read_test_request(
        &mut accepted,
        Instant::now()
            .checked_add(Duration::from_secs(1))
            .expect("deadline"),
    );
    writer.join().expect("delayed request writer");
    assert_eq!(
        result.expect("delayed request"),
        Some(b"GET /health HTTP/1.1".to_vec())
    );
}

#[test]
fn trickling_sender_hits_absolute_deadline() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 1024,
            read_timeout: Duration::from_millis(100),
            write_timeout: Duration::from_millis(100),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut slow = TcpStream::connect(transport.local_addr()).expect("slow client");
    slow.write_all(b"G").expect("first byte");
    thread::sleep(Duration::from_millis(150));
    slow.set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = String::new();
    slow.read_to_string(&mut response)
        .expect("timeout response");
    assert!(response.starts_with("HTTP/1.1 408 Request Timeout"));
    assert!(response.contains("transport-deadline"));
    stop.store(true, Ordering::Release);
}

#[test]
fn terminal_deadline_response_survives_writer_deadline() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 1024,
            read_timeout: Duration::from_millis(50),
            write_timeout: Duration::from_millis(50),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"GET /deadline HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_request(&transport);
    let mut output = incoming.output.clone();
    assert!(output.begin_terminal_response());
    thread::sleep(Duration::from_millis(75));
    incoming.cancellation.cancel();
    output
        .write_all(b"HTTP/1.1 408 Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        .expect("terminal response");
    drop(output);
    drop(incoming);
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = String::new();
    client.read_to_string(&mut response).expect("response");
    assert!(response.starts_with("HTTP/1.1 408 Error\r\n"));
    stop.store(true, Ordering::Release);
}

#[test]
fn deadline_fallback_writes_nonstream_error_while_executor_is_held() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 1024,
            read_timeout: Duration::from_millis(50),
            write_timeout: Duration::from_millis(50),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"GET /held HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_request(&transport);
    thread::sleep(Duration::from_millis(75));
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = String::new();
    client.read_to_string(&mut response).expect("response");
    assert!(response.starts_with("HTTP/1.1 408 Request Timeout\r\n"));
    assert!(incoming.cancellation.is_cancelled());
    drop(incoming);
    stop.store(true, Ordering::Release);
}

#[test]
fn deadline_fallback_finishes_stream_after_queued_content() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 4096,
            read_timeout: Duration::from_millis(50),
            write_timeout: Duration::from_millis(50),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"GET /held-stream HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_request(&transport);
    let mut output = incoming.output.clone();
    output.mark_streaming();
    let header = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n";
    let role = b"5\r\nhello\r\n";
    output.write_all(header).expect("headers");
    output.write_all(role).expect("content");
    thread::sleep(Duration::from_millis(75));
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = Vec::new();
    client.read_to_end(&mut response).expect("response");
    assert!(response.starts_with(header));
    assert!(response.windows(role.len()).any(|window| window == role));
    assert!(response.ends_with(b"0\r\n\r\n"));
    assert!(response
        .windows(b"data: [DONE]\n\n".len())
        .any(|window| { window == b"data: [DONE]\n\n" }));
    drop(output);
    drop(incoming);
    stop.store(true, Ordering::Release);
}

#[test]
fn claimed_terminal_closes_after_grace_and_releases_connection() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 1,
            max_connections_per_client: 1,
            max_pending_requests: 1,
            max_output_bytes: 1024,
            read_timeout: Duration::from_millis(50),
            write_timeout: Duration::from_millis(50),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"GET /held-terminal HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_request(&transport);
    assert!(incoming.output.begin_terminal_response());
    thread::sleep(Duration::from_millis(350));
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = Vec::new();
    client.read_to_end(&mut response).expect("response");
    assert!(response.is_empty());
    drop(incoming);

    let mut next = TcpStream::connect(transport.local_addr()).expect("next client");
    next.write_all(b"GET /next HTTP/1.1\r\n\r\n")
        .expect("next request");
    let next_request = receive_request(&transport);
    assert_eq!(next_request.request, b"GET /next HTTP/1.1");
    stop.store(true, Ordering::Release);
}

#[test]
fn completed_nonstream_response_does_not_get_a_second_timeout() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 1024,
            read_timeout: Duration::from_millis(50),
            write_timeout: Duration::from_millis(50),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"GET /complete HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_request(&transport);
    let mut output = incoming.output.clone();
    assert!(output.begin_terminal_response());
    output
        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
        .expect("response");
    thread::sleep(Duration::from_millis(350));
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = String::new();
    client.read_to_string(&mut response).expect("response");
    assert_eq!(response.matches("HTTP/1.1").count(), 1);
    assert!(!response.contains("408 Request Timeout"));
    drop(output);
    drop(incoming);
    stop.store(true, Ordering::Release);
}

#[test]
fn completed_stream_response_has_one_terminal_sequence() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 4096,
            read_timeout: Duration::from_millis(50),
            write_timeout: Duration::from_millis(50),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"GET /complete-stream HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_request(&transport);
    let mut output = incoming.output.clone();
    output.mark_streaming();
    assert!(output.begin_terminal_response());
    output
        .write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
        .expect("headers");
    output.write_all(b"5\r\nhello\r\n").expect("content");
    output
        .write_all(b"e\r\ndata: [DONE]\n\n\r\n")
        .expect("done");
    output.write_all(b"0\r\n\r\n").expect("end");
    thread::sleep(Duration::from_millis(350));
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = String::new();
    client.read_to_string(&mut response).expect("response");
    assert_eq!(response.matches("HTTP/1.1").count(), 1);
    assert_eq!(response.matches("data: [DONE]").count(), 1);
    assert_eq!(response.matches("0\r\n\r\n").count(), 1);
    drop(output);
    drop(incoming);
    stop.store(true, Ordering::Release);
}

#[test]
fn malformed_request_returns_typed_bad_request() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = Transport::bind(
        "127.0.0.1:0".parse().expect("address"),
        Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 1024,
            read_timeout: Duration::from_secs(1),
            write_timeout: Duration::from_millis(100),
            trusted_proxy_ips: Vec::new(),
        },
        Arc::clone(&stop),
        malformed_request,
        test_identity,
    )
    .expect("transport");
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"not an HTTP request\r\n\r\n")
        .expect("request");
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = String::new();
    client.read_to_string(&mut response).expect("response");
    assert!(response.starts_with("HTTP/1.1 400 Bad Request"));
    assert!(response.contains("transport-invalid-request"));
    stop.store(true, Ordering::Release);
}

#[test]
fn slow_reader_does_not_block_other_request() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 4,
            max_connections_per_client: 4,
            max_pending_requests: 4,
            max_output_bytes: 4096,
            read_timeout: Duration::from_secs(1),
            write_timeout: Duration::from_millis(100),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let slow = TcpStream::connect(transport.local_addr()).expect("slow client");
    slow.set_nodelay(true).expect("nodelay");
    slow.try_clone()
        .expect("slow clone")
        .write_all(b"GET /slow HTTP/1.1\r\n\r\n")
        .expect("slow request");
    let incoming = receive_request(&transport);
    let mut output = incoming.output.clone();
    let frame = [b'x'; 1024];
    let started = Instant::now();
    for _ in 0..16 {
        let _ = output.write(&frame);
    }
    assert!(started.elapsed() < Duration::from_millis(100));

    let mut fast = TcpStream::connect(transport.local_addr()).expect("fast client");
    fast.write_all(b"GET /fast HTTP/1.1\r\n\r\n")
        .expect("fast request");
    let fast_request = receive_request(&transport);
    assert_eq!(fast_request.request, b"GET /fast HTTP/1.1");
    drop(output);
    drop(incoming);
    stop.store(true, Ordering::Release);
}

#[test]
fn slow_reader_records_socket_backpressure_separately() {
    let stop = Arc::new(AtomicBool::new(false));
    let max_output_bytes = 16_usize << 20;
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes,
            read_timeout: Duration::from_secs(3),
            write_timeout: Duration::from_millis(25),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut slow = TcpStream::connect(transport.local_addr()).expect("slow client");
    slow.set_nodelay(true).expect("nodelay");
    slow.write_all(b"GET /telemetry HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_request(&transport);
    let payload = vec![b'x'; max_output_bytes];
    incoming
        .output
        .clone()
        .write_all(&payload)
        .expect("queue response");
    let wait_until = Instant::now()
        .checked_add(Duration::from_secs(1))
        .expect("telemetry deadline");
    while Instant::now() < wait_until {
        if incoming.output.transport_telemetry().socket_blocked_events > 0 {
            break;
        }
        thread::sleep(Duration::from_millis(5));
    }
    let telemetry = incoming.output.transport_telemetry();
    assert!(telemetry.queue_high_water_bytes >= max_output_bytes as u64);
    assert!(telemetry.socket_blocked_events > 0, "{telemetry:?}");
    assert!(telemetry.socket_blocked_ns > 0, "{telemetry:?}");
    assert!(telemetry.socket_blocked_interval_count > 0);
    let intervals = &telemetry.socket_blocked_intervals[..telemetry.socket_blocked_interval_count];
    assert!(intervals
        .iter()
        .all(|interval| interval.start_ns <= interval.end_ns));
    assert_eq!(
        telemetry.socket_blocked_events,
        telemetry.socket_blocked_interval_count as u64 + telemetry.socket_blocked_intervals_dropped
    );
    drop(incoming);
    drop(slow);
    stop.store(true, Ordering::Release);
}

#[test]
fn dropped_consumer_cancels_request() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 1024,
            read_timeout: Duration::from_secs(1),
            write_timeout: Duration::from_millis(100),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"GET /drop HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_request(&transport);
    drop(client);
    let mut output = incoming.output.clone();
    for _ in 0..100 {
        if incoming.cancellation.is_cancelled() {
            stop.store(true, Ordering::Release);
            return;
        }
        let _ = output.write_all(b"response");
        thread::sleep(Duration::from_millis(2));
    }
    panic!("dropped client did not cancel request");
}

#[test]
fn disconnected_response_does_not_stop_next_request() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 1024,
            read_timeout: Duration::from_secs(1),
            write_timeout: Duration::from_millis(100),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"GET /closed HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_request(&transport);
    drop(client);
    let mut output = incoming.output.clone();
    for _ in 0..100 {
        if incoming.cancellation.is_cancelled() {
            break;
        }
        let _ = output.write_all(b"response");
        thread::sleep(Duration::from_millis(2));
    }
    assert!(output.write_all(b"late response").is_err());
    drop(output);
    drop(incoming);

    let mut next = TcpStream::connect(transport.local_addr()).expect("next client");
    next.write_all(b"GET /next HTTP/1.1\r\n\r\n")
        .expect("next request");
    let next_request = receive_request(&transport);
    assert_eq!(next_request.request, b"GET /next HTTP/1.1");
    stop.store(true, Ordering::Release);
}

#[test]
fn queued_frame_after_deadline_gets_typed_timeout() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 1024,
            read_timeout: Duration::from_millis(100),
            write_timeout: Duration::from_millis(50),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .write_all(b"GET /late HTTP/1.1\r\n\r\n")
        .expect("request");
    let incoming = receive_request(&transport);
    thread::sleep(Duration::from_millis(150));
    let mut output = incoming.output.clone();
    let _ = output.write_all(b"late response");
    drop(output);
    drop(incoming);
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = String::new();
    client.read_to_string(&mut response).expect("response");
    assert!(response.starts_with("HTTP/1.1 408 Request Timeout\r\n"));
    stop.store(true, Ordering::Release);
}

#[test]
fn client_write_half_close_preserves_response_and_releases_worker() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 1,
            max_connections_per_client: 1,
            max_pending_requests: 1,
            max_output_bytes: 1024,
            read_timeout: Duration::from_secs(1),
            write_timeout: Duration::from_millis(100),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut first = TcpStream::connect(transport.local_addr()).expect("first client");
    first
        .write_all(b"GET /first HTTP/1.1\r\n\r\n")
        .expect("first request");
    let incoming = receive_request(&transport);
    first
        .shutdown(Shutdown::Write)
        .expect("client write half close");
    thread::sleep(Duration::from_millis(30));
    assert!(!incoming.cancellation.is_cancelled());
    let mut output = incoming.output.clone();
    output.write_all(b"ok").expect("response");
    drop(output);
    drop(incoming);
    first
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut first_response = Vec::new();
    first
        .read_to_end(&mut first_response)
        .expect("response close");
    assert_eq!(first_response, b"ok");

    let mut second = TcpStream::connect(transport.local_addr()).expect("second client");
    second
        .write_all(b"GET /second HTTP/1.1\r\n\r\n")
        .expect("second request");
    let second_request = receive_request(&transport);
    assert_eq!(second_request.request, b"GET /second HTTP/1.1");
    drop(second_request);
    stop.store(true, Ordering::Release);
}

#[test]
fn rejected_connection_does_not_block_accept_loop() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 1,
            max_connections_per_client: 1,
            max_pending_requests: 1,
            max_output_bytes: 1024,
            read_timeout: Duration::from_secs(1),
            write_timeout: Duration::from_secs(1),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let slow = TcpStream::connect(transport.local_addr()).expect("slow client");
    slow.try_clone()
        .expect("slow clone")
        .write_all(b"G")
        .expect("partial request");
    let mut rejected = TcpStream::connect(transport.local_addr()).expect("rejected client");
    rejected
        .write_all(b"GET /rejected HTTP/1.1\r\n\r\n")
        .expect("rejected request");
    rejected
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = String::new();
    rejected
        .read_to_string(&mut response)
        .expect("overload response");
    assert!(response.starts_with("HTTP/1.1 429 Too Many Requests"));
    assert!(response.contains("transport-connection-limit"));
    stop.store(true, Ordering::Release);
}

#[test]
fn per_client_connection_limit_returns_typed_overload() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 4,
            max_connections_per_client: 1,
            max_pending_requests: 4,
            max_output_bytes: 1024,
            read_timeout: Duration::from_secs(1),
            write_timeout: Duration::from_millis(100),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut first = TcpStream::connect(transport.local_addr()).expect("first client");
    first
        .write_all(b"GET /first HTTP/1.1\r\n\r\n")
        .expect("first request");
    let _first_request = receive_request(&transport);
    let mut rejected = TcpStream::connect(transport.local_addr()).expect("second client");
    rejected
        .write_all(b"GET /rejected HTTP/1.1\r\n\r\n")
        .expect("second request");
    rejected
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    let mut response = String::new();
    rejected
        .read_to_string(&mut response)
        .expect("overload response");
    assert!(response.starts_with("HTTP/1.1 429 Too Many Requests"));
    assert!(response.contains("transport-client-limit"));
    stop.store(true, Ordering::Release);
}

#[test]
fn dropping_transport_closes_trickling_connection() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 2,
            max_connections_per_client: 2,
            max_pending_requests: 2,
            max_output_bytes: 1024,
            read_timeout: Duration::from_secs(10),
            write_timeout: Duration::from_secs(1),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut client = TcpStream::connect(transport.local_addr()).expect("client");
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .expect("timeout");
    client.write_all(b"G").expect("partial request");
    drop(transport);
    let mut response = [0_u8; 1];
    let result = client.read(&mut response);
    let closed = match result {
        Ok(0) => true,
        Err(error) => matches!(
            error.kind(),
            io::ErrorKind::ConnectionReset
                | io::ErrorKind::ConnectionAborted
                | io::ErrorKind::UnexpectedEof
        ),
        Ok(_) => false,
    };
    assert!(closed);
}

#[test]
fn full_input_queue_returns_typed_overload_and_recovers() {
    let stop = Arc::new(AtomicBool::new(false));
    let transport = bind_test_transport(
        &stop,
        Config {
            max_connections: 4,
            max_connections_per_client: 4,
            max_pending_requests: 1,
            max_output_bytes: 1024,
            read_timeout: Duration::from_secs(1),
            write_timeout: Duration::from_millis(100),
            trusted_proxy_ips: Vec::new(),
        },
    );
    let mut first = TcpStream::connect(transport.local_addr()).expect("first client");
    first
        .write_all(b"GET /one HTTP/1.1\r\n\r\n")
        .expect("first request");
    let mut second = TcpStream::connect(transport.local_addr()).expect("second client");
    second
        .write_all(b"GET /two HTTP/1.1\r\n\r\n")
        .expect("second request");
    // Keep the admitted request queued until the other worker rejects overload.
    let first_response = read_optional_response(&mut first);
    let second_response = read_optional_response(&mut second);
    let response = format!("{first_response}{second_response}");
    assert!(response.contains("server_overloaded"));
    let _ = receive_request(&transport);
    drop(first);
    drop(second);

    let mut third = TcpStream::connect(transport.local_addr()).expect("third client");
    third
        .write_all(b"GET /three HTTP/1.1\r\n\r\n")
        .expect("third request");
    let incoming = receive_request(&transport);
    assert_eq!(incoming.request, b"GET /three HTTP/1.1");
    stop.store(true, Ordering::Release);
}

fn read_optional_response(stream: &mut TcpStream) -> String {
    let mut response = String::new();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .expect("timeout");
    let _ = stream.read_to_string(&mut response);
    response
}

fn bind_test_transport(stop: &Arc<AtomicBool>, config: Config) -> Transport<Vec<u8>> {
    Transport::bind(
        "127.0.0.1:0".parse().expect("address"),
        config,
        Arc::clone(stop),
        read_test_request,
        test_identity,
    )
    .expect("transport")
}

fn receive_request(transport: &Transport<Vec<u8>>) -> Incoming<Vec<u8>> {
    for _ in 0..100 {
        if let Some(request) = transport.try_recv().expect("transport receive") {
            return request;
        }
        thread::sleep(Duration::from_millis(2));
    }
    panic!("request did not arrive");
}

fn expect_frame(next: NextFrame) -> Frame {
    match next {
        NextFrame::Frame(frame) => frame,
        NextFrame::Deadline => panic!("frame deadline expired"),
        NextFrame::Closed => panic!("frame receiver closed"),
    }
}

fn read_test_request(stream: &mut TcpStream, deadline: Instant) -> io::Result<Option<Vec<u8>>> {
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 64];
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "request deadline expired",
            ));
        }
        stream.set_read_timeout(Some(remaining))?;
        let read = stream.read(&mut buffer)?;
        if read == 0 {
            return Ok(None);
        }
        bytes.extend_from_slice(&buffer[..read]);
        if bytes.windows(4).any(|window| window == b"\r\n\r\n") {
            bytes.truncate(bytes.len().saturating_sub(4));
            return Ok(Some(bytes));
        }
    }
}

fn malformed_request(stream: &mut TcpStream, _deadline: Instant) -> io::Result<Option<Vec<u8>>> {
    let mut bytes = [0_u8; 64];
    let _ = stream.read(&mut bytes)?;
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "HTTP request line is missing",
    ))
}

fn test_identity(_request: &Vec<u8>, peer: SocketAddr, _trusted: &[IpAddr]) -> IpAddr {
    peer.ip()
}
