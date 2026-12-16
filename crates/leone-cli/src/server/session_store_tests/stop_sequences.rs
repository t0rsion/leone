use super::*;

#[test]
fn stop_matcher_handles_utf8_and_token_boundaries() {
    let mut matcher = StopMatcher::new(vec!["🙂END".as_bytes().to_vec()]);
    let first = matcher.push("prefix🙂".as_bytes());
    assert_eq!(String::from_utf8(first).expect("UTF-8 prefix"), "prefix");
    let second = matcher.push("ENDsuffix".as_bytes());
    assert!(second.is_empty());
    assert!(matcher.hit());
    assert!(matcher.finish().is_empty());
}

#[test]
fn stop_matcher_prefers_the_earliest_overlapping_match() {
    let mut matcher = StopMatcher::new(vec![b"ABCDE".to_vec(), b"ABC".to_vec()]);
    assert!(matcher.push(b"AB").is_empty());
    assert!(matcher.push(b"CDEx").is_empty());
    assert!(matcher.hit());
    assert!(matcher.finish().is_empty());

    let mut trailing = StopMatcher::new(vec![b"END".to_vec()]);
    assert_eq!(trailing.push(b"prefixENDtail"), b"prefix");
    assert!(trailing.hit());
    assert!(trailing.push(b"ignored").is_empty());
}

#[test]
fn stop_sequences_accept_string_and_bounded_arrays() {
    let string: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "stop": "END"
    }))
    .expect("string stop");
    assert_eq!(
        request_stop_sequences(&string).expect("stop sequence"),
        vec![b"END".to_vec()]
    );

    let array: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "stop": ["END", "DONE"]
    }))
    .expect("array stop");
    assert_eq!(
        request_stop_sequences(&array)
            .expect("stop sequences")
            .len(),
        2
    );

    let mut too_many = array;
    too_many.stop = Some(json!(["1", "2", "3", "4", "5"]));
    assert!(request_stop_sequences(&too_many).is_err());

    let mut empty = string;
    empty.stop = Some(json!(""));
    assert!(request_stop_sequences(&empty).is_err());
}

#[test]
fn stop_truncation_reports_a_terminal_match() {
    let mut matcher = StopMatcher::new(vec![b"END".to_vec(), b"DONE".to_vec()]);
    assert_eq!(matcher.push(b"before-E"), b"before-");
    assert_eq!(matcher.reason(), None);
    assert!(matcher.push(b"ND-after").is_empty());
    assert_eq!(
        matcher.reason(),
        Some(ChatStop::Sequence {
            hidden_bytes: b"END-after".len()
        })
    );
    let mut matcher = StopMatcher::new(vec![b"END".to_vec()]);
    assert_eq!(matcher.push(b"without marker"), b"without marker");
    assert_eq!(matcher.reason(), None);
}

#[test]
fn finish_reason_reports_stop_before_cancellation() {
    let generation = ChatGeneration {
        audit: None,
        prompt_tokens: Vec::new(),
        tokens: vec![7],
        request_replay: Some(leone::SessionReplay {
            reuse_class: leone::SessionReuseClass::Cold,
            cached_tokens: 0,
            reused_tokens: 0,
            replayed_tokens: 0,
            computed_tokens: 0,
        }),
        cancelled: false,
        stop: Some(ChatStop::Sequence { hidden_bytes: 1 }),
        eos: true,
        prefill: Default::default(),
        telemetry: ChatTelemetry {
            prefill_chunks: 0,
            prefill_tokens: 0,
            decode_quanta: 1,
            phase_trace: vec![DispatchKind::Decode],
        },
    };
    assert_eq!(chat_finish_reason(&generation, false), "stop");

    let mut cancelled = generation;
    cancelled.stop = None;
    cancelled.eos = false;
    cancelled.cancelled = true;
    assert_eq!(chat_finish_reason(&cancelled, false), "cancelled");
    assert_eq!(chat_finish_reason(&cancelled, true), "cancelled");
}

#[test]
fn stop_bytes_are_bounded_and_tool_stops_are_rejected() {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "stop": "x".repeat(MAX_STOP_BYTES + 1)
    }))
    .expect("long stop request");
    assert!(request_stop_sequences(&request).is_err());
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Call weather"}],
        "stop": "</tool_call>",
        "tools": [{"type": "function", "function": {"name": "weather"}}]
    }))
    .expect("tool stop request");
    assert!(validate_chat_request(&request, "leone").is_err());
}
