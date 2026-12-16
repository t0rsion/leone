use super::*;

fn request(extra: Value) -> ChatRequest {
    let mut value = json!({
        "model": "fixture",
        "messages": [{"role": "user", "content": "a"}],
        "max_tokens": 1
    });
    value
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(value).unwrap()
}

#[test]
fn dense_requests_reject_reasoning_controls_before_session_selection() {
    let fixture = cpu_fixture();
    let server = cpu_server(fixture.path());
    for extra in [
        json!({"enable_thinking": false}),
        json!({"reasoning_effort": "low"}),
        json!({"preserve_thinking": false}),
        json!({"messages": [{"role": "assistant", "content": "a", "reasoning_content": "b"}]}),
    ] {
        let mut body = extra;
        body["model"] = json!("fixture");
        if body.get("messages").is_none() {
            body["messages"] = json!([{"role": "user", "content": "a"}]);
        }
        body["leone_fork_session"] = json!("missing-parent");
        let http = HttpRequest {
            method: "POST".to_owned(),
            path: "/v1/chat/completions".to_owned(),
            headers: BTreeMap::new(),
            body: serde_json::to_vec(&body).unwrap(),
        };
        let error = prepare_chat_plan(&server, &http, "completion".to_owned(), |_| false)
            .err()
            .expect("reasoning controls require a hybrid model");
        assert!(error.to_string().contains("Qwen3.5"));
    }
    assert!(server.sessions.is_empty());
    assert!(server.persisted.entries.is_empty());
}

#[test]
fn qwen35_selector_rejects_legacy_and_unknown_profiles_before_tokenization() {
    let fixture = cpu_fixture();
    let server = cpu_server(fixture.path());
    let model = server.runtime.model();
    let mut config = model.config().clone();
    config.architecture = leone::ModelArchitecture::Qwen35;
    let legacy = request(json!({"leone_template": "legacy"}));
    let error = request_prompt_tokens(model.tokenizer(), &config, &legacy).unwrap_err();
    assert!(error
        .to_string()
        .contains("requires the official chat template"));
    for extra in [json!({}), json!({"leone_template": "official"})] {
        let error = request_prompt_tokens(model.tokenizer(), &config, &request(extra)).unwrap_err();
        assert!(error
            .to_string()
            .contains("Qwen3.5 chat template is unsupported"));
    }
}

#[test]
fn model_policy_disables_hybrid_speculation_and_rejects_graph_overrides() {
    let architecture = leone::ModelArchitecture::Qwen35;
    let requested = request(json!({"adaptive_speculation": true}));
    assert_eq!(
        chat_speculation_blocker(&requested, architecture, None).unwrap(),
        Some(SpeculationDisabledReason::ModelArchitecture)
    );
    let mut response = json!({});
    append_speculation_notice(
        &mut response,
        Some(SpeculationDisabledReason::ModelArchitecture),
    );
    assert_eq!(
        response["leone_speculation"]["disabled_reason"],
        "model-architecture"
    );
    assert!(validate_chat_decode_execution(architecture, DecodeExecution::Eager).is_ok());
    assert!(validate_chat_decode_execution(architecture, DecodeExecution::Graph).is_err());
    assert!(validate_chat_decode_execution(
        leone::ModelArchitecture::Qwen3,
        DecodeExecution::Graph
    )
    .is_ok());
}

#[test]
fn generated_tool_parser_selects_the_model_grammar() {
    let request = request(json!({
        "tools": [{"type": "function", "function": {"name": "weather"}}]
    }));
    let xml = "<tool_call>\n<function=weather>\n</function>\n</tool_call>";
    let json = "<tool_call>{\"name\":\"weather\",\"arguments\":{}}</tool_call>";
    for (architecture, accepted, rejected) in [
        (leone::ModelArchitecture::Qwen35, xml, json),
        (leone::ModelArchitecture::Qwen3, json, xml),
    ] {
        let calls = parse_model_tool_calls(architecture, accepted, &request)
            .unwrap()
            .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "weather");
        assert!(parse_model_tool_calls(architecture, rejected, &request).is_err());
    }
}
