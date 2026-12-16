use super::*;

fn request(extra: Value) -> ChatRequest {
    let mut value = json!({"model": "leone", "messages": [], "max_tokens": 1});
    value
        .as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(value).expect("chat request")
}

#[test]
fn requested_speculation_reports_the_policy_that_disables_it() {
    let fixture = cpu_fixture();
    let server = cpu_server(fixture.path());
    let cases = [
        (
            json!({"draft_tokens": 2, "response_format": {"type": "json_object"}}),
            SpeculationDisabledReason::OutputConstraint,
        ),
        (
            json!({"adaptive_speculation": true, "stop": ["END"]}),
            SpeculationDisabledReason::StopSequences,
        ),
    ];
    for (extra, expected) in cases {
        let request = request(extra);
        let options = chat_plan_options(&server, &request, &[1]).unwrap();
        assert!(matches!(options.speculation, Speculation::Disabled));
        assert_eq!(
            chat_speculation_notice(&server, &request).unwrap(),
            Some(expected)
        );
    }
}

#[test]
fn unrequested_or_enabled_speculation_has_no_disable_notice() {
    let fixture = cpu_fixture();
    let server = cpu_server(fixture.path());
    for extra in [
        json!({"stop": "END"}),
        json!({"adaptive_speculation": false, "response_format": {"type": "json_object"}}),
        json!({"draft_tokens": 2, "stop": [], "response_format": {"type": "text"}}),
        json!({"adaptive_speculation": true}),
    ] {
        assert_eq!(
            chat_speculation_notice(&server, &request(extra)).unwrap(),
            None
        );
    }
}

#[test]
fn policy_preserves_invalid_draft_validation_before_stop_suppression() {
    let fixture = cpu_fixture();
    let server = cpu_server(fixture.path());
    let stop = request(json!({"draft_tokens": 0, "stop": "END"}));
    let error = chat_plan_options(&server, &stop, &[1]).unwrap_err();
    assert!(error.to_string().contains("draft_tokens must be in [1, 7]"));
    let constrained = request(json!({
        "draft_tokens": 0, "response_format": {"type": "json_object"}
    }));
    let options = chat_plan_options(&server, &constrained, &[1]).unwrap();
    assert!(matches!(options.speculation, Speculation::Disabled));
}

#[test]
fn speculation_notice_is_an_optional_response_extension() {
    let mut ordinary = json!({"choices": [], "leone_receipt": {"claim": {}}});
    let original = ordinary.clone();
    append_speculation_notice(&mut ordinary, None);
    assert_eq!(ordinary, original);
    append_speculation_notice(
        &mut ordinary,
        Some(SpeculationDisabledReason::ToolTermination),
    );
    assert_eq!(
        ordinary["leone_speculation"],
        json!({"disabled_reason": "tool-termination"})
    );
    assert_eq!(ordinary["leone_receipt"], original["leone_receipt"]);
}

#[test]
fn tool_termination_notice_requires_the_official_llama_header() {
    let mut request = request(json!({
        "adaptive_speculation": true,
        "leone_template": "official",
        "tools": [{"type": "function", "function": {"name": "weather"}}]
    }));
    let reason = chat_speculation_blocker(&request, leone::ModelArchitecture::Llama, Some(41));
    assert_eq!(
        reason.unwrap(),
        Some(SpeculationDisabledReason::ToolTermination)
    );
    assert_eq!(
        chat_speculation_blocker(&request, leone::ModelArchitecture::Llama, None).unwrap(),
        None
    );
    assert_eq!(
        chat_speculation_blocker(&request, leone::ModelArchitecture::Qwen3, Some(41)).unwrap(),
        None
    );
    request.tool_choice = Some(json!("none"));
    assert_eq!(
        chat_speculation_blocker(&request, leone::ModelArchitecture::Llama, Some(41)).unwrap(),
        None
    );
}

#[test]
fn terminal_stream_event_carries_the_disable_notice() {
    let request = request(json!({"stream": true, "draft_tokens": 2, "stop": "END"}));
    let wire = usage_stream_wire(request, Some(SpeculationDisabledReason::StopSequences));
    let notices: Vec<Value> = wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|event| event.get("leone_speculation").is_some())
        .collect();
    assert_eq!(notices.len(), 1);
    assert_eq!(
        notices[0]["leone_speculation"]["disabled_reason"],
        "stop-sequences"
    );
    assert_eq!(notices[0]["choices"][0]["finish_reason"], "stop");
    assert!(notices[0].get("leone_receipt").is_some());
}
