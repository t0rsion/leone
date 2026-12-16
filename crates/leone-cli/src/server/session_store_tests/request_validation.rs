use super::*;

#[test]
fn context_limits_reject_output_overflow() {
    let request: super::ChatRequest =
        serde_json::from_str(r#"{"model":"test","messages":[],"max_tokens":4}"#).unwrap();
    assert_eq!(super::chat_output_budget(&request, 5, 8).unwrap(), 4);
    assert!(super::chat_output_budget(&request, 6, 8).is_err());
    assert!(super::chat_output_budget(&request, 9, 8).is_err());
    assert_eq!(super::serve_context_limit(Some(8), 16).unwrap(), 8);
    assert!(super::serve_context_limit(Some(17), 16).is_err());
    assert!(super::serve_context_limit(Some(0), 16).is_err());
}

#[test]
fn chat_rejects_unknown_controls_and_invalid_sampling_before_execution() {
    let base = json!({"model": "leone", "messages": [{"role": "user", "content": "Hello"}]});
    let mut unknown = base.clone();
    unknown["ignored_control"] = json!(true);
    assert!(serde_json::from_value::<ChatRequest>(unknown).is_err());
    for (field, value) in [("top_p", 0.0), ("min_p", 1.1), ("repetition_penalty", -1.0)] {
        let mut body = base.clone();
        body[field] = json!(value);
        let request: ChatRequest = serde_json::from_value(body).unwrap();
        assert!(validate_chat_request(&request, "leone").is_err(), "{field}");
    }
}

#[test]
fn registry_model_id_requires_verified_context() {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "qwen3.5:9b-atomicchat",
        "messages": [{"role": "user", "content": "Hello"}]
    }))
    .unwrap();
    assert!(validate_chat_request_with_registry_id(
        &request,
        "Qwen3.5-9B-official-c2022362-Q4_K_M",
        Some("qwen3.5:9b-atomicchat")
    )
    .is_ok());
    assert!(validate_chat_request(&request, "Qwen3.5-9B-official-c2022362-Q4_K_M").is_err());
}

#[test]
fn nested_json_duplicate_fields_are_rejected_before_deserialization() {
    assert!(reject_duplicate_json_keys(
        br#"{"response_format":{"type":"text","type":"json_object"}}"#
    )
    .is_err());
    assert!(reject_duplicate_json_keys(
        br#"{"tool_choice":{"type":"function","function":{"name":"weather"}}}"#
    )
    .is_ok());
}

#[test]
fn chat_template_mode_is_explicit_and_defaults_to_model_policy() {
    let base = json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}]
    });
    let request: ChatRequest = serde_json::from_value(base.clone()).expect("default mode");
    assert_eq!(request.leone_template, ChatTemplateMode::ModelDefault);
    let mut legacy = base.clone();
    legacy["leone_template"] = json!("legacy");
    let request: ChatRequest = serde_json::from_value(legacy).expect("legacy mode");
    assert_eq!(request.leone_template, ChatTemplateMode::Legacy);
    let mut official = base;
    official["leone_template"] = json!("official");
    let request: ChatRequest = serde_json::from_value(official).expect("official mode");
    assert_eq!(request.leone_template, ChatTemplateMode::Official);
    let mut invalid = json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "leone_template": "model_default"
    });
    assert!(serde_json::from_value::<ChatRequest>(invalid.take()).is_err());
}

#[test]
fn session_identifiers_are_bounded_and_header_safe() {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "leone_session": "client-session",
        "leone_fork_session": "parent-session",
        "user": "ordinary-user"
    }))
    .expect("session request");
    let mut headers = BTreeMap::new();
    headers.insert("x-leone-session".to_owned(), "client-session".to_owned());
    let http = HttpRequest {
        method: "POST".to_owned(),
        path: "/v1/chat/completions".to_owned(),
        headers: headers.clone(),
        body: Vec::new(),
    };
    validate_session_identifiers(&request, &http).expect("valid identifiers");
    assert_eq!(
        requested_chat_session(&request, &http),
        Some("client-session")
    );
    headers.insert("x-leone-session".to_owned(), "header-session".to_owned());
    let conflicting = HttpRequest {
        method: "POST".to_owned(),
        path: "/v1/chat/completions".to_owned(),
        headers,
        body: Vec::new(),
    };
    assert!(validate_session_identifiers(&request, &conflicting).is_err());
    let user_only: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "user": "ordinary-user"
    }))
    .expect("user metadata request");
    let no_session_http = HttpRequest {
        method: "POST".to_owned(),
        path: "/v1/chat/completions".to_owned(),
        headers: BTreeMap::new(),
        body: Vec::new(),
    };
    assert_eq!(requested_chat_session(&user_only, &no_session_http), None);

    let mut injected = request;
    injected.leone_session = Some("ok\r\nX-Injected: yes".to_owned());
    assert!(validate_session_identifiers(&injected, &http).is_err());
    injected.leone_session = Some("x".repeat(MAX_SESSION_ID_BYTES + 1));
    assert!(validate_session_identifiers(&injected, &http).is_err());

    let mut empty_header = http;
    injected.leone_session = Some("valid-session".to_owned());
    empty_header
        .headers
        .insert("x-leone-session".to_owned(), String::new());
    assert!(validate_session_identifiers(&injected, &empty_header).is_err());
    injected.leone_session = Some(" padded".to_owned());
    assert!(validate_session_identifiers(&injected, &no_session_http).is_err());
    injected.leone_session = Some("comma,id".to_owned());
    assert!(validate_session_identifiers(&injected, &no_session_http).is_err());
}

#[test]
fn chat_sampling_controls_reach_the_runtime_policy() {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "leone", "messages": [{"role": "user", "content": "Hello"}],
        "top_k": 8, "top_p": 0.9, "min_p": 0.1, "top_a": 0.2,
        "tfs_z": 0.8, "typical_p": 0.7,
        "repetition_penalty": 1.2, "repetition_window": 64
    }))
    .unwrap();
    let observed = sampler(&request).unwrap();
    assert_eq!(
        observed.truncations,
        vec![
            Truncation::TopK(NonZeroUsize::new(8).unwrap()),
            Truncation::TopP(0.9),
            Truncation::MinP(0.1),
            Truncation::TopA(0.2),
            Truncation::TailFree(0.8),
            Truncation::Typical(0.7),
        ]
    );
    let observed = penalties(&request).unwrap();
    assert_eq!(observed.repetition, 1.2);
    assert_eq!(observed.window, PenaltyWindow::from_size(64));
}

#[test]
fn openai_penalties_accept_only_the_documented_range() {
    for field in ["presence_penalty", "frequency_penalty"] {
        for value in [-2.0, 2.0] {
            let request: ChatRequest = serde_json::from_value(json!({
                "model": "leone",
                "messages": [{"role": "user", "content": "Hello"}],
                field: value
            }))
            .expect("penalty request");
            validate_chat_request(&request, "leone").expect("boundary penalty");
        }
        for value in [-2.01, 2.01] {
            let request: ChatRequest = serde_json::from_value(json!({
                "model": "leone",
                "messages": [{"role": "user", "content": "Hello"}],
                field: value
            }))
            .expect("penalty request");
            assert!(validate_chat_request(&request, "leone").is_err());
        }
    }
}

#[test]
fn response_format_maps_json_object_to_the_runtime_constraint() {
    assert_eq!(
        response_constraint(Some(&json!({"type": "json_object"})))
            .expect("supported response format"),
        Some(OutputConstraint::JsonObject)
    );
    assert!(response_constraint(Some(&json!({"type": "json_schema"}))).is_err());
}

#[test]
fn zero_repetition_window_disables_counting_penalties() {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "repetition_penalty": 1.2,
        "repetition_window": 0
    }))
    .expect("penalty request");
    assert_eq!(
        penalties(&request).expect("penalties").window,
        PenaltyWindow::Disabled
    );
}

#[test]
fn mirostat_rejects_adaptive_speculation() {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Hello"}],
        "mirostat_tau": 5.0,
        "mirostat_eta": 0.1,
        "adaptive_speculation": true
    }))
    .expect("sampling request");
    let error = validate_chat_sampling(&request).expect_err("conflicting controls");
    assert!(error
        .to_string()
        .contains("Mirostat cannot be combined with adaptive_speculation"));
}

#[test]
fn content_parts_preserve_text_and_type_image_failures() {
    assert_eq!(
        message_text(&json!([
            {"type": "text", "text": "one"},
            {"type": "text", "text": " two"}
        ]))
        .expect("text parts"),
        "one two"
    );
    let error = message_text(&json!([{
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}
    }]))
    .expect_err("no vision backend");
    assert!(error.to_string().contains("no vision backend"));
}

#[test]
fn openai_user_does_not_become_a_session_identity() {
    let request: super::ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [],
        "user": "caller"
    }))
    .expect("chat request");
    let http = super::HttpRequest {
        method: "POST".to_owned(),
        path: "/v1/chat/completions".to_owned(),
        headers: BTreeMap::new(),
        body: Vec::new(),
    };
    assert_eq!(super::requested_chat_session(&request, &http), None);
}
