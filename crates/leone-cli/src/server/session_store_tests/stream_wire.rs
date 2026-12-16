use super::*;

#[test]
fn stream_usage_flag_controls_usage_events() {
    let false_request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": true,
        "stream_options": {"include_usage": false}
    }))
    .expect("stream options");
    assert!(!stream_usage_requested(&false_request));
    let absent_request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": true
    }))
    .expect("stream options absent");
    assert!(!stream_usage_requested(&absent_request));
    let null_request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": true,
        "stream_options": {"include_usage": null}
    }))
    .expect("null stream option");
    assert!(!stream_usage_requested(&null_request));
    let true_request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": true,
        "stream_options": {"include_usage": true}
    }))
    .expect("stream options true");
    assert!(stream_usage_requested(&true_request));
    validate_chat_request(&false_request, "leone").expect("false include_usage is valid");
}

#[test]
fn stream_usage_wire_matches_the_requested_flag() {
    let request = |include_usage| {
        serde_json::from_value(json!({
            "model": "leone",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true,
            "stream_options": {"include_usage": include_usage}
        }))
        .expect("usage request")
    };
    let with_usage = usage_stream_wire(request(true), None);
    let without_usage = usage_stream_wire(request(false), None);
    let default_usage = usage_stream_wire(
        serde_json::from_value(json!({
            "model": "leone",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true
        }))
        .expect("default usage request"),
        None,
    );
    let choices = with_usage.find("\"choices\":[]").expect("usage choices");
    let usage = with_usage
        .find("\"usage\":{\"completion_tokens\"")
        .expect("usage field");
    assert!(choices < usage);
    assert!(usage < with_usage.find("[DONE]").expect("usage done"));
    assert!(with_usage.contains("\"usage\":null"));
    assert!(with_usage.contains("\"usage\":{\"completion_tokens\""));
    assert!(without_usage.contains("\"usage\":null"));
    assert!(default_usage.contains("\"usage\":null"));
    assert!(!without_usage.contains("\"usage\":{\"completion_tokens\""));
    assert!(!default_usage.contains("\"usage\":{\"completion_tokens\""));
}

#[test]
fn pending_utf8_stream_chunks_include_null_usage() {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": true
    }))
    .expect("stream request");
    let context = ChatResponseContext {
        output: ChoiceOutput::default(),
        request: &request,
        session_id: "session".to_owned(),
        completion_id: "chatcmpl-pending".to_owned(),
        created: 1,
        request_sha256: String::new(),
        seed: 0,
        model_id: "leone".to_owned(),
        cors_origin: None,
    };
    let mut streamed = Utf8Stream::default();
    assert!(streamed.push(&[0xf0]).is_empty());
    let mut output = Vec::new();
    write_stream_pending(&mut output, &context, &mut streamed).expect("pending chunk");
    let output = String::from_utf8(output).expect("SSE UTF-8");
    assert!(output.contains("\"content\":\"�\""));
    assert!(output.contains("\"usage\":null"));
}

#[test]
fn nonstream_utf8_decode_replaces_incomplete_bytes() {
    assert_eq!(decode_utf8_lossy(vec![0xc3]), "�");
    assert_eq!(decode_utf8_lossy("Ålesund".as_bytes().to_vec()), "Ålesund");
}

#[test]
fn stream_errors_finish_the_existing_sse_response() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind test listener");
    let mut client = TcpStream::connect(listener.local_addr().expect("listener address"))
        .expect("connect test client");
    let (mut server, _) = listener.accept().expect("accept test client");
    write_chat_headers_io(&mut server, "session", "chatcmpl-test", 1, "leone", None)
        .expect("headers");
    write_stream_error(&mut server, true, 200, "malformed tool call", None).expect("stream error");
    drop(server);
    let mut response = String::new();
    client.read_to_string(&mut response).expect("read stream");
    assert_eq!(response.matches("HTTP/1.1 200").count(), 1);
    assert!(response.contains("malformed tool call"));
    assert!(response.contains("data: [DONE]\n\n"));
}

#[test]
fn stream_headers_return_one_validated_session_id() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind header listener");
    let mut client = TcpStream::connect(listener.local_addr().expect("header address"))
        .expect("connect header client");
    let (mut server, _) = listener.accept().expect("accept header client");
    write_chat_headers_io(
        &mut server,
        "client-session",
        "chatcmpl-header",
        1,
        "leone",
        Some("https://client.example"),
    )
    .expect("headers");
    drop(server);
    let mut response = String::new();
    client.read_to_string(&mut response).expect("read headers");
    assert_eq!(response.matches("X-Leone-Session:").count(), 1);
    assert!(response.contains("X-Leone-Session: client-session\r\n"));
    assert!(response.contains("Access-Control-Expose-Headers: X-Leone-Session\r\n"));
}
