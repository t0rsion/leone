use super::*;

const LIMIT: usize = 8;
const PROMPT: &[u32] = &[1, 2, 3];

pub(super) fn fixture() -> tempfile::NamedTempFile {
    let mut bytes = cpu_fixture_support::bytes();
    let count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    bytes[16..24].copy_from_slice(&(count + 2).to_le_bytes());
    let mut metadata = Vec::new();
    put_string(&mut metadata, "tokenizer.ggml.eos_token_id");
    put_u32(&mut metadata, 4);
    put_u32(&mut metadata, 0);
    put_string(&mut metadata, "general.name");
    put_u32(&mut metadata, 8);
    let padding = (32 - (metadata.len() + 8) % 32) % 32;
    put_string(&mut metadata, &"x".repeat(padding));
    // Whole alignment units preserve every existing tensor offset.
    bytes.splice(24..24, metadata);
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&bytes).unwrap();
    file
}

fn request(extra: Value) -> ChatRequest {
    let mut body = json!({
        "model": "fixture", "messages": [{"role": "user", "content": "a"}],
        "max_tokens": LIMIT, "temperature": 1.0
    });
    body.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    serde_json::from_value(body).unwrap()
}

pub(super) fn early_eos(runtime: &mut Runtime<CpuBackend>) -> (GenerateOptions, Vec<u32>) {
    let mut options = cpu_options(LIMIT);
    options.sampler = sampler(&request(json!({}))).unwrap();
    for seed in 0..4096 {
        options.seed = seed;
        let tokens = isolated_cpu_tokens(runtime, PROMPT, &options);
        if tokens.len() > 1 && tokens.len() < LIMIT && tokens.last() == Some(&0) {
            return (options, tokens);
        }
    }
    panic!("deterministic seed search found no early EOS");
}

fn continued_tokens(runtime: &mut Runtime<CpuBackend>, options: &GenerateOptions) -> Vec<u32> {
    let mut session = GenerationSession::new();
    let mut transcript = PROMPT.to_vec();
    while transcript.len() < PROMPT.len() + LIMIT {
        let mut next = options.clone();
        next.max_tokens = PROMPT.len() + LIMIT - transcript.len();
        let output = runtime
            .generate_session_tokens(&mut session, &transcript, next, |_| Ok(()), || false)
            .unwrap();
        assert!(!output.tokens.is_empty());
        transcript.extend(output.tokens);
    }
    transcript[PROMPT.len()..].to_vec()
}

fn plan(options: GenerateOptions, extra: Value) -> ChatPlan {
    let mut plan = test_chat_plan("parent", ChatPlanSource::Continue, PROMPT, options);
    plan.request = request(extra.clone());
    plan.stop_sequences = request_stop_sequences(&plan.request).unwrap();
    plan.request.seed = Some(plan.options.seed);
    plan.completion_id = new_completion_id();
    plan.request_sha256 = sha256_bytes(&serde_json::to_vec(&extra).unwrap());
    plan
}

fn run(service: &mut ChatService<CpuBackend>, plan: ChatPlan) -> (Value, Vec<u32>) {
    let mut chat = branch_group::admit_group_plan(service, plan);
    let wire = run_queued_chat(service, &mut chat);
    let tokens = service.output(chat.request_id).unwrap().to_vec();
    (
        serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap(),
        tokens,
    )
}

#[test]
fn ignore_eos_fixture_continues_after_a_deterministically_found_eos() {
    let fixture = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
    let (options, default) = early_eos(&mut runtime);
    let continued = continued_tokens(&mut runtime, &options);
    assert_eq!(continued.len(), LIMIT);
    assert_eq!(&continued[..default.len()], default);
}

#[test]
fn ignore_eos_preserves_other_quantum_end_conditions() {
    let eos = leone::StopTokenSet::Pair([0, 1]);
    for token in [0, 1] {
        assert!(!choice_reached_eos(
            false,
            &[token],
            LIMIT,
            eos,
            false,
            true
        ));
        assert!(!choice_reached_eos(false, &[token], 1, eos, false, true));
        assert!(choice_reached_eos(true, &[token], LIMIT, eos, false, true));
        assert!(choice_reached_eos(
            false,
            &[token],
            LIMIT,
            eos,
            false,
            false
        ));
    }
    assert!(choice_reached_eos(false, &[2], LIMIT, eos, false, true));
    assert!(!choice_reached_eos(false, &[2], LIMIT, eos, true, true));
    assert!(!choice_reached_eos(false, &[], LIMIT, eos, true, true));
}

#[test]
fn ignore_eos_serial_quanta_match_runtime_continuation() {
    let fixture = fixture();
    let root = test_server_root("ignore-eos-serial");
    let mut service = cpu_chat_service(&root, fixture.path());
    let executor = service.executor_mut();
    let (options, _) = early_eos(&mut executor.server.runtime);
    let expected = continued_tokens(&mut executor.server.runtime, &options);
    let (_transport, _client, incoming) = test_server_incoming();
    let request_id = RequestId(incoming.request_id);
    let admission = ChatAdmission {
        host_bytes: 0,
        pending: RefCell::new(Some(PendingChat {
            plan: plan(options, json!({"ignore_eos": true})),
            stream: incoming.output,
            cancellation: incoming.cancellation,
            deadline: incoming.deadline,
        })),
    };
    executor.begin(request_id, &admission).unwrap();
    for _ in 0..LIMIT {
        let output = executor.execute(request_id, LIMIT as u32).unwrap();
        assert!(!output.cancelled);
        if output.eos {
            break;
        }
    }
    let task = &executor.tasks[&request_id];
    assert_eq!(task.tokens, expected);
    assert_eq!(task.remaining_tokens, 0);
    assert!(!task.eos);
    assert_eq!(&task.transcript[PROMPT.len()..], expected);
    remove_test_server_root(root);
}

#[test]
fn ignore_eos_matches_runtime_continuation_and_retains_the_session() {
    let fixture = fixture();
    let root = test_server_root("ignore-eos-oracle");
    let mut service = cpu_chat_service(&root, fixture.path());
    let (options, expected_default) = early_eos(&mut service.executor_mut().server.runtime);
    let expected = continued_tokens(&mut service.executor_mut().server.runtime, &options);
    let (default, default_tokens) = run(&mut service, plan(options.clone(), json!({})));
    assert_eq!(default_tokens, expected_default);
    assert_eq!(default["choices"][0]["finish_reason"], "stop");
    let (explicit, explicit_tokens) = run(
        &mut service,
        plan(options.clone(), json!({"ignore_eos": false})),
    );
    assert_eq!(explicit_tokens, default_tokens);
    assert_eq!(explicit["choices"], default["choices"]);
    let (continued, tokens) = run(&mut service, plan(options, json!({"ignore_eos": true})));
    assert_eq!(tokens, expected);
    assert_eq!(&tokens[..default_tokens.len()], default_tokens);
    assert_eq!(continued["usage"]["completion_tokens"], LIMIT);
    assert_eq!(continued["choices"][0]["finish_reason"], "length");
    let tokenizer = service.executor().server.runtime.model().tokenizer();
    let suffix = tokenizer.decode(&tokens[default_tokens.len()..]).unwrap();
    assert_eq!(
        continued["choices"][0]["message"]["content"],
        format!(
            "{}{suffix}",
            default["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
        )
    );
    let evaluated = service.executor().server.sessions["parent"]
        .generation
        .evaluated_tokens();
    let mut transcript = PROMPT.to_vec();
    transcript.extend_from_slice(&tokens[..tokens.len() - 1]);
    assert_eq!(evaluated, transcript);
    remove_test_server_root(root);
}

#[test]
fn ignore_eos_stream_matches_nonstreaming_content_and_length() {
    let fixture = fixture();
    let root = test_server_root("ignore-eos-stream");
    let mut service = cpu_chat_service(&root, fixture.path());
    let (options, _) = early_eos(&mut service.executor_mut().server.runtime);
    let (plain, _) = run(
        &mut service,
        plan(options.clone(), json!({"ignore_eos": true})),
    );
    let mut chat = branch_group::admit_group_plan(
        &mut service,
        plan(options, json!({"ignore_eos": true, "stream": true})),
    );
    let wire = run_queued_chat(&mut service, &mut chat);
    let events: Vec<Value> = wire
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let content: String = events
        .iter()
        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        content,
        plain["choices"][0]["message"]["content"].as_str().unwrap()
    );
    assert_eq!(
        events.last().unwrap()["choices"][0]["finish_reason"],
        "length"
    );
    assert_eq!(service.output(chat.request_id).unwrap().len(), LIMIT);
    remove_test_server_root(root);
}

#[test]
fn ignore_eos_applies_to_each_choice() {
    let fixture = fixture();
    let root = test_server_root("ignore-eos-choices");
    let mut service = cpu_chat_service(&root, fixture.path());
    service.executor_mut().server.max_choices = NonZeroUsize::new(2).unwrap();
    let (options, _) = early_eos(&mut service.executor_mut().server.runtime);
    let (response, _) = run(
        &mut service,
        plan(options, json!({"ignore_eos": true, "n": 2})),
    );
    let choices = response["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 2);
    for choice in choices {
        assert_eq!(choice["leone_receipt"]["claim"]["generated_tokens"], LIMIT);
        assert_eq!(choice["finish_reason"], "length");
    }
    assert_eq!(response["usage"]["completion_tokens"], LIMIT * 2);
    remove_test_server_root(root);
}

#[test]
fn stop_sequence_ends_nonstreaming_generation_with_or_without_ignore_eos() {
    for (ignore_eos, fixture) in [(false, cpu_fixture()), (true, fixture())] {
        let root = test_server_root("ignore-eos-stop");
        let mut service = cpu_chat_service(&root, fixture.path());
        let (response, tokens) = run(
            &mut service,
            plan(
                cpu_options(LIMIT),
                json!({"ignore_eos": ignore_eos, "stop": "aa"}),
            ),
        );
        assert_eq!(tokens, [0, 0]);
        assert_eq!(response["usage"]["completion_tokens"], tokens.len());
        assert_eq!(response["choices"][0]["message"]["content"], "");
        assert_eq!(response["choices"][0]["finish_reason"], "stop");
        remove_test_server_root(root);
    }
}

#[test]
fn ignore_eos_rejects_non_boolean_values() {
    for value in [json!(1), json!("true"), Value::Null, json!([])] {
        let body = json!({"model": "fixture", "messages": [], "ignore_eos": value});
        assert!(serde_json::from_value::<ChatRequest>(body).is_err());
    }
}

#[test]
fn ignore_eos_rejects_constrained_output() {
    for extra in [
        json!({"response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object"}}}}),
        json!({"response_format": {"type": "json_object"}}),
        json!({"tools": [{"type": "function", "function": {"name": "answer"}}], "tool_choice": "required"}),
        json!({"tools": [{"type": "function", "function": {"name": "answer"}}], "tool_choice": {"type": "function", "function": {"name": "answer"}}}),
    ] {
        let mut extra = extra;
        extra["ignore_eos"] = json!(true);
        let error = validate_chat_request(&request(extra), "fixture").unwrap_err();
        assert_eq!(
            error.to_string(),
            "ignore_eos is not supported with constrained output"
        );
    }
}

#[test]
fn ignore_eos_invalid_requests_return_http_400() {
    let fixture = fixture();
    let server = cpu_server(fixture.path());
    for extra in [
        json!({"ignore_eos": "true"}),
        json!({"ignore_eos": true, "response_format": {"type": "json_schema"}}),
    ] {
        let mut body = json!({"model": "fixture", "messages": [{"role": "user", "content": "a"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        let http = HttpRequest {
            method: "POST".to_owned(),
            path: "/v1/chat/completions".to_owned(),
            headers: BTreeMap::new(),
            body: serde_json::to_vec(&body).unwrap(),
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
        if extra["ignore_eos"] == true {
            assert_eq!(
                response["error"]["message"],
                "ignore_eos is not supported with constrained output"
            );
        }
    }
}

#[test]
fn stop_sequence_does_not_match_repaired_utf8() {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&cpu_fixture_support::bytes_with_tokens(&vec![
        "Ã".into();
        256
    ]))
    .unwrap();
    let root = test_server_root("stop-repaired-utf8");
    let mut service = cpu_chat_service(&root, file.path());
    let request = plan(cpu_options(1), json!({"stop": "�", "max_tokens": 1}));
    let (plain, tokens) = run(&mut service, request);
    assert_eq!(tokens.len(), 1);
    assert_eq!(plain["choices"][0]["finish_reason"], "length");
    assert_eq!(plain["choices"][0]["message"]["content"], "�");
    remove_test_server_root(root);
}
