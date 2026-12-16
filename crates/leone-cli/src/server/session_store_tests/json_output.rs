use super::*;

fn fixture() -> tempfile::NamedTempFile {
    let mut tokens = vec!["a".to_owned(); 256];
    for (index, value) in ["{", "}", "Ġ"].into_iter().enumerate() {
        tokens[index] = value.to_owned();
    }
    let mut file = tempfile::NamedTempFile::new().expect("JSON GGUF fixture");
    file.write_all(&super::super::cpu_fixture_support::bytes_with_tokens(
        &tokens,
    ))
    .expect("write JSON GGUF fixture");
    file
}

fn options() -> GenerateOptions {
    let mut options = cpu_options(8);
    options.output_constraint = Some(OutputConstraint::JsonObject);
    options
}

fn completed_json(
    service: &mut ChatService<CpuBackend>,
    chat: &mut QueuedChat,
    expected: &[u32],
) -> Value {
    let wire = run_queued_chat(service, chat);
    assert_eq!(
        service.status(chat.request_id),
        Some(RequestStatus::Finished)
    );
    assert_eq!(service.output(chat.request_id).unwrap(), expected);
    let response: Value = serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert!(
        response["leone_telemetry"]["decode_quanta"]
            .as_u64()
            .unwrap()
            > 1
    );
    let text = response["choices"][0]["message"]["content"]
        .as_str()
        .unwrap();
    assert_eq!(serde_json::from_str::<Value>(text).unwrap(), json!({}));
    let receipt = response_receipt(&wire);
    receipt.verify().expect("signed JSON response");
    assert_eq!(
        receipt.claim.response_tokens_sha256,
        token_stream_sha256(expected)
    );
    response
}

#[test]
fn json_grammar_continues_across_service_quanta_and_resets_for_the_next_completion() {
    let fixture = fixture();
    let root = test_server_root("json-output");
    let mut service = cpu_chat_service(&root, fixture.path());
    let mut prompt = vec![3];
    let options = options();
    let control = isolated_cpu_tokens(
        &mut service.executor_mut().server.runtime,
        &prompt,
        &options,
    );
    assert_eq!(control, [0, 1, 2, 2, 2, 2, 2, 2]);
    let mut first = admit_planned_chat(&mut service, Some("json"), None, &prompt, &options);
    completed_json(&mut service, &mut first, &control);
    prompt.extend_from_slice(&control);
    prompt.push(3);
    let mut next = admit_planned_chat(&mut service, Some("json"), None, &prompt, &options);
    let response = completed_json(&mut service, &mut next, &control);
    assert!(
        response["leone_receipt"]["claim"]["session"]["reused_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );
    remove_test_server_root(root);
}

#[test]
fn interleaved_json_requests_keep_separate_output_boundaries() {
    let fixture = fixture();
    let root = test_server_root("json-interleave");
    let mut service = cpu_chat_service(&root, fixture.path());
    let options = options();
    let prompt = [3];
    let control = isolated_cpu_tokens(
        &mut service.executor_mut().server.runtime,
        &prompt,
        &options,
    );
    let mut first = admit_planned_chat(&mut service, Some("first"), None, &prompt, &options);
    let mut second = admit_planned_chat(&mut service, Some("second"), None, &[3, 3], &options);
    let mut decode_order = Vec::new();
    for _ in 0..8 {
        for quantum in service
            .tick_batch(scheduler_now_ns())
            .expect("JSON quantum")
        {
            if quantum.kind == DispatchKind::Decode {
                decode_order.push(quantum.completion.request_id);
            }
        }
        if decode_order.len() == 2 {
            break;
        }
    }
    assert_eq!(decode_order.len(), 2);
    assert_ne!(decode_order[0], decode_order[1]);
    assert_eq!(service.output(first.request_id).unwrap().len(), 4);
    assert_eq!(service.output(second.request_id).unwrap().len(), 4);
    completed_json(&mut service, &mut first, &control);
    completed_json(&mut service, &mut second, &control);
    remove_test_server_root(root);
}

#[test]
fn cancelled_json_request_does_not_supply_grammar_to_its_replacement() {
    let fixture = fixture();
    let root = test_server_root("json-cancel");
    let mut service = cpu_chat_service(&root, fixture.path());
    let options = options();
    let prompt = [3];
    let control = isolated_cpu_tokens(
        &mut service.executor_mut().server.runtime,
        &prompt,
        &options,
    );
    let mut cancelled = admit_planned_chat(&mut service, Some("json"), None, &prompt, &options);
    for _ in 0..4 {
        service
            .tick_batch(scheduler_now_ns())
            .expect("JSON quantum");
        if service
            .output(cancelled.request_id)
            .is_some_and(|tokens| !tokens.is_empty())
        {
            break;
        }
    }
    let emitted = service.output(cancelled.request_id).unwrap();
    assert!(!emitted.is_empty() && emitted.len() < options.max_tokens);
    assert!(service
        .executor_mut()
        .cancel_requested(cancelled.request_id));
    service
        .cancel(cancelled.request_id)
        .expect("cancel JSON request");
    let wire = run_queued_chat(&mut service, &mut cancelled);
    assert_eq!(
        service.status(cancelled.request_id),
        Some(RequestStatus::Cancelled)
    );
    let receipt = response_receipt(&wire);
    receipt.verify().expect("signed partial JSON response");
    assert!(receipt.claim.cancelled);
    assert_eq!(receipt.claim.finish_reason, "cancelled");
    assert!(!service.executor().server.sessions.contains_key("json"));
    let mut next = admit_planned_chat(&mut service, Some("json"), None, &prompt, &options);
    completed_json(&mut service, &mut next, &control);
    remove_test_server_root(root);
}
