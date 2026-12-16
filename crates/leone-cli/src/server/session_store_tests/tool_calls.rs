use super::*;

#[test]
fn tool_prompt_and_response_use_typed_function_calls() {
    let tools = vec![ToolDefinition {
        kind: "function".to_owned(),
        function: ToolFunction {
            name: "weather".to_owned(),
            description: Some("Read the weather".to_owned()),
            parameters: Some(json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            })),
            strict: None,
        },
    }];
    let prompt = tool_system_prompt(Some(&tools), Some(&json!("required")))
        .expect("tool prompt")
        .expect("enabled tools");
    assert!(prompt.contains("# Tools"));
    assert!(prompt.contains("<tool_call>\n{\"name\": <function-name>"));
    assert!(prompt.contains("\"name\": \"weather\""));

    let calls = parse_generated_tool_calls(
        r#"<tool_call>{"name":"weather","arguments":{"city":"Oslo"}}</tool_call>"#,
        Some(&tools),
        Some(&json!("required")),
    )
    .expect("valid generated call")
    .expect("tool calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.name, "weather");
    assert_eq!(calls[0].function.arguments, r#"{"city":"Oslo"}"#);
    let native = parse_generated_tool_calls(
        r#"{"name":"weather","parameters":{"city":"Oslo"}}"#,
        Some(&tools),
        Some(&json!({"type": "function", "function": {"name": "weather"}})),
    )
    .expect("native generated call")
    .expect("native tool call");
    assert_eq!(native[0].function.name, "weather");
    assert_eq!(native[0].function.arguments, r#"{"city":"Oslo"}"#);
    let ordinary = parse_generated_tool_calls(
        r#"{"name":"Alice","city":"Oslo"}"#,
        Some(&tools),
        Some(&json!("auto")),
    )
    .expect("ordinary JSON content");
    assert!(ordinary.is_none());
    let truncated = parse_generated_tool_calls(
        r#"{"name":"Alice","city":"Oslo""#,
        Some(&tools),
        Some(&json!("auto")),
    )
    .expect("truncated ordinary JSON content");
    assert!(truncated.is_none());
    assert!(parse_generated_tool_calls(
        r#"{"name":"weather","arguments":{},"parameters":{}}"#,
        Some(&tools),
        Some(&json!({"type":"function", "function":{"name":"weather"}})),
    )
    .is_err());
    assert!(parse_generated_tool_calls(
        r#"{"name":"bad","name":"weather","arguments":{}}"#,
        Some(&tools),
        Some(&json!("required")),
    )
    .is_err());
    assert!(parse_generated_tool_calls(
        r#"<tool_call>{"name":"weather","arguments":{},"arguments":{}}</tool_call>"#,
        Some(&tools),
        Some(&json!("required")),
    )
    .is_err());
    assert!(parse_generated_tool_calls(
        r#"<tool_call>{"name":"weather","arguments":{},"extra":1}</tool_call>"#,
        Some(&tools),
        Some(&json!("required")),
    )
    .is_err());
    assert!(parse_generated_tool_calls(
        r#"<tool_call>{"name":"unknown","arguments":{}}</tool_call>"#,
        Some(&tools),
        Some(&json!("auto")),
    )
    .is_err());
    let rendered = render_request_tool_calls(
        "",
        &[RequestToolCall {
            id: "call_request".to_owned(),
            kind: "function".to_owned(),
            function: RequestToolCallFunction {
                name: "weather".to_owned(),
                arguments: r#"{"city":"Oslo"}"#.to_owned(),
            },
        }],
    )
    .expect("render request tool call");
    assert_eq!(
        rendered,
        "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\":\"Oslo\"}}\n</tool_call>"
    );

    let assistant = Message {
        role: "assistant".to_owned(),
        content: Value::Null,
        name: None,
        tool_calls: Some(vec![RequestToolCall {
            id: "call_request".to_owned(),
            kind: "function".to_owned(),
            function: RequestToolCallFunction {
                name: "weather".to_owned(),
                arguments: r#"{"city":"Oslo"}"#.to_owned(),
            },
        }]),
        tool_call_id: None,
        refusal: None,
        annotations: None,
        audio: None,
        function_call: None,
        reasoning_content: None,
    };
    assert_eq!(
        render_message_content(&assistant, "assistant").expect("assistant tool message"),
        rendered
    );
    let escaped = render_request_tool_calls(
        "",
        &[RequestToolCall {
            id: "call_escaped".to_owned(),
            kind: "function".to_owned(),
            function: RequestToolCallFunction {
                name: "weather\"quoted".to_owned(),
                arguments: "{}".to_owned(),
            },
        }],
    )
    .expect("escape request tool name");
    assert!(escaped.contains("weather\\\"quoted"));
    serde_json::from_str::<Value>(
        escaped
            .strip_prefix("<tool_call>\n")
            .and_then(|value| value.strip_suffix("\n</tool_call>"))
            .expect("tool wrapper"),
    )
    .expect("escaped tool JSON");
}

#[test]
fn official_llama_tool_stop_is_token_scoped() {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Call weather"}],
        "leone_template": "official",
        "tools": [{"type": "function", "function": {"name": "weather"}}]
    }))
    .expect("tool request");
    assert_eq!(
        official_llama_tool_header_token(&request, leone::ModelArchitecture::Llama, Some(41)),
        Some(41)
    );
    assert_eq!(
        official_llama_tool_header_token(&request, leone::ModelArchitecture::Qwen3, Some(41)),
        None
    );
    let auto_request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Call weather"}],
        "leone_template": "official",
        "tools": [{"type": "function", "function": {"name": "weather"}}],
        "tool_choice": "auto"
    }))
    .expect("auto tool request");
    assert_eq!(
        official_llama_tool_header_token(&auto_request, leone::ModelArchitecture::Llama, Some(41)),
        Some(41)
    );
}

#[test]
fn tool_header_token_stays_in_usage_but_not_content() {
    let generation = ChatGeneration {
        audit: None,
        prompt_tokens: vec![1, 2],
        tokens: vec![7, 41],
        request_replay: Some(leone::SessionReplay {
            reuse_class: leone::SessionReuseClass::Cold,
            cached_tokens: 0,
            reused_tokens: 0,
            replayed_tokens: 0,
            computed_tokens: 2,
        }),
        cancelled: false,
        stop: Some(ChatStop::ToolHeader),
        eos: true,
        prefill: Default::default(),
        telemetry: ChatTelemetry {
            prefill_chunks: 0,
            prefill_tokens: 0,
            decode_quanta: 1,
            phase_trace: vec![DispatchKind::Decode],
        },
    };
    assert_eq!(generated_content_tokens(&generation), &[7]);
    assert_eq!(generation.tokens.len(), 2);
}

#[test]
fn stream_tool_chunks_use_openai_tool_delta_fields() {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Call weather"}],
        "stream": true,
        "tools": [{"type": "function", "function": {"name": "weather"}}]
    }))
    .expect("tool request");
    let context = ChatResponseContext {
        output: ChoiceOutput::default(),
        request: &request,
        session_id: "session".to_owned(),
        completion_id: "chatcmpl-test".to_owned(),
        created: 1,
        request_sha256: "request".to_owned(),
        seed: 0,
        model_id: "leone".to_owned(),
        cors_origin: None,
    };
    let call = GeneratedToolCall {
        id: "call_test".to_owned(),
        kind: "function",
        function: GeneratedToolCallFunction {
            name: "weather".to_owned(),
            arguments: "{\"city\":\"Oslo\"}".to_owned(),
        },
    };
    let chunk = tool_call_chunk(&context, 0, &call);
    assert_eq!(chunk["choices"][0]["delta"]["tool_calls"][0]["index"], 0);
    assert_eq!(
        chunk["choices"][0]["delta"]["tool_calls"][0]["id"],
        "call_test"
    );
    assert_eq!(
        chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
        "weather"
    );
}

#[test]
fn tool_choice_and_history_fields_are_strictly_enforced() {
    let base = json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Call weather"}],
        "tools": [{"type": "function", "function": {"name": "weather"}},
                   {"type": "function", "function": {"name": "time"}}]
    });
    let mut none = base.clone();
    none["tool_choice"] = json!("none");
    let none: ChatRequest = serde_json::from_value(none).expect("none choice");
    validate_chat_request(&none, "leone").expect("none choice");
    assert!(!effective_tool_mode(&none));
    assert!(validate_generated_tool_choice(Some(&json!("none")), true).is_err());

    let mut required = base.clone();
    required["tool_choice"] = json!("required");
    let required: ChatRequest = serde_json::from_value(required).expect("required choice");
    validate_chat_request(&required, "leone").expect("required choice");
    assert!(validate_generated_tool_choice(Some(&json!("required")), false).is_err());

    let mut named = base;
    named["tool_choice"] = json!({"type":"function", "function":{"name":"weather"}});
    let named: ChatRequest = serde_json::from_value(named).expect("named choice");
    validate_chat_request(&named, "leone").expect("named choice");
    assert!(parse_generated_tool_calls(
        r#"<tool_call>{"name":"time","arguments":{}}</tool_call>"#,
        named.tools.as_deref(),
        named.tool_choice.as_ref(),
    )
    .is_err());
    let mut unknown_choice = named;
    unknown_choice.tool_choice = Some(json!({
        "type": "function",
        "function": {"name": "weather", "unexpected": true}
    }));
    assert!(validate_chat_request(&unknown_choice, "leone").is_err());
    assert!(response_constraint(Some(&json!({
        "type": "text",
        "unexpected": true
    })))
    .is_err());

    let json_response: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Return JSON"}],
        "tools": [{"type": "function", "function": {"name": "weather"}}],
        "response_format": {"type": "json_object"}
    }))
    .expect("JSON response request");
    assert!(validate_chat_request(&json_response, "leone").is_err());

    assert!(
        parse_generated_tool_calls(r#"{"name":"Alice","city":"Oslo"}"#, None, None,)
            .expect("ordinary JSON response")
            .is_none()
    );
    assert!(parse_generated_tool_calls(
        r#"{"name":"Alice","city":"Oslo"}"#,
        Some(&[]),
        Some(&json!("none")),
    )
    .expect("ordinary JSON with disabled tools")
    .is_none());

    let empty_required: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Call"}],
        "tools": [],
        "tool_choice": "required"
    }))
    .expect("empty required request");
    assert!(validate_chat_request(&empty_required, "leone").is_err());

    let assistant: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [
            {"role": "assistant", "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "weather", "arguments": "{}"}
            }]},
            {"role": "tool", "tool_call_id": "call_1", "name": "weather", "content": "{}"}
        ]
    }))
    .expect("assistant tool history without content");
    validate_chat_request(&assistant, "leone").expect("assistant tool history");

    let mut invalid_role = assistant;
    invalid_role.messages[0].role = "user".to_owned();
    assert!(validate_chat_request(&invalid_role, "leone").is_err());
    assert!(serde_json::from_value::<ChatRequest>(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "x", "unexpected": true}]
    }))
    .is_err());
}

#[test]
fn tool_history_rejects_orphans_duplicates_and_missing_results() {
    let call = json!({
        "id": "call_1", "type": "function",
        "function": {"name": "weather", "arguments": "{}"}
    });
    let assistant = json!({"role": "assistant", "tool_calls": [call]});
    let valid = json!({
        "model": "leone",
        "messages": [assistant.clone(), {
            "role": "tool", "tool_call_id": "call_1", "name": "weather", "content": "{}"
        }]
    });
    let request: ChatRequest = serde_json::from_value(valid).expect("valid tool history");
    validate_chat_request(&request, "leone").expect("matching tool result");

    for messages in [
        json!([{"role": "tool", "tool_call_id": "call_1", "content": "{}"}]),
        json!([assistant.clone()]),
        json!([assistant.clone(), {
            "role": "tool", "tool_call_id": "call_other", "content": "{}"
        }]),
        json!([{
            "role": "assistant", "tool_calls": [call.clone(), call.clone()]
        }]),
        json!([assistant.clone(), {
            "role": "tool", "tool_call_id": "call_1", "name": "time", "content": "{}"
        }]),
        json!([assistant.clone(), {
            "role": "tool", "tool_call_id": "call_1", "name": "weather", "content": "{}"
        }, assistant.clone(), {
            "role": "tool", "tool_call_id": "call_1", "name": "weather", "content": "{}"
        }]),
    ] {
        let request: ChatRequest = serde_json::from_value(json!({
            "model": "leone",
            "messages": messages
        }))
        .expect("well-formed tool history");
        assert!(validate_chat_request(&request, "leone").is_err());
    }
}

#[test]
fn tool_history_rejects_non_object_and_duplicate_arguments() {
    for arguments in ["[]", r#"{"city":"Oslo","city":"Bergen"}"#] {
        let request: ChatRequest = serde_json::from_value(json!({
            "model": "leone",
            "messages": [{
                "role": "assistant",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": arguments}
                }]
            }, {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "{}"
            }]
        }))
        .expect("well-formed encoded tool history");
        assert!(validate_chat_request(&request, "leone").is_err());
    }
}

#[test]
fn official_llama_history_rejects_multiple_tool_calls() {
    let messages: Vec<Message> = serde_json::from_value(json!([{
        "role": "assistant",
        "tool_calls": [
            {"id": "call_1", "type": "function", "function": {
                "name": "weather", "arguments": "{}"
            }},
            {"id": "call_2", "type": "function", "function": {
                "name": "time", "arguments": "{}"
            }}
        ]
    }]))
    .expect("tool history");
    assert!(validate_official_llama_tool_history(&messages).is_err());
    let single: Vec<Message> = serde_json::from_value(json!([{
        "role": "assistant",
        "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "weather", "arguments": "{}"
        }}]
    }]))
    .expect("single tool history");
    validate_official_llama_tool_history(&single).expect("single tool call");
}

#[test]
fn sdk_response_null_fields_round_trip_and_strict_tools_fail_explicitly() {
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{
            "role": "assistant", "content": "answer",
            "refusal": null, "annotations": null, "audio": null,
            "function_call": null
        }],
        "tools": [{"type": "function", "function": {
            "name": "weather", "strict": false
        }}]
    }))
    .expect("OpenAI SDK response fields");
    validate_chat_request(&request, "leone").expect("nullable response fields");

    let mut invalid = request;
    invalid.messages[0].refusal = Some(json!("refused"));
    assert!(validate_chat_request(&invalid, "leone").is_err());

    let strict: ChatRequest = serde_json::from_value(json!({
        "model": "leone",
        "messages": [{"role": "user", "content": "Call weather"}],
        "tools": [{"type": "function", "function": {
            "name": "weather", "strict": true
        }}]
    }))
    .expect("strict tool request");
    let error = validate_chat_request(&strict, "leone").expect_err("strict rejection");
    assert!(error.to_string().contains("strict=true is unsupported"));
}
