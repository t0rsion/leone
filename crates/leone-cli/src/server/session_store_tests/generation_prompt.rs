use super::*;

#[test]
fn generation_prompt_invalid_requests_return_http_400() {
    let fixture = cpu_fixture();
    let server = cpu_server(fixture.path());
    for (role, flag) in [
        ("assistant", json!(false)),
        ("user", json!("false")),
        ("user", json!(0)),
    ] {
        let http = HttpRequest {
            method: "POST".to_owned(),
            path: "/v1/chat/completions".to_owned(),
            headers: BTreeMap::new(),
            body: serde_json::to_vec(&json!({
                "model": "fixture",
                "messages": [{"role": role, "content": "a"}],
                "add_generation_prompt": flag
            }))
            .unwrap(),
        };
        let result = prepare_chat_plan(&server, &http, new_completion_id(), |_| false);
        let mut wire = Vec::new();
        assert!(scheduled_request_or_error(&mut wire, result, None)
            .unwrap()
            .is_none());
        let wire = String::from_utf8(wire).unwrap();
        assert!(wire.starts_with("HTTP/1.1 400 "));
        let response: Value = serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(response["error"]["type"], "invalid_request_error");
        if role == "assistant" {
            assert_eq!(response["error"]["message"],
                "add_generation_prompt=false requires a final non-assistant message; use the default for assistant continuation");
        }
    }
}

#[test]
fn generation_prompt_defaults_allow_assistant_continuation() {
    for flag in [Value::Null, json!(true)] {
        let request: ChatRequest = serde_json::from_value(json!({
            "model": "fixture",
            "messages": [{"role": "assistant", "content": "Ok."}],
            "add_generation_prompt": flag
        }))
        .unwrap();
        validate_chat_request(&request, "fixture").unwrap();
    }
}
