use super::*;

#[test]
fn quantum_completion_accepts_each_model_stop_token_at_the_budget_boundary() {
    let eos = leone::StopTokenSet::Pair([248046, 248044]);
    assert!(choice_reached_eos(false, &[248046], 1, eos, false, false));
    assert!(choice_reached_eos(false, &[248044], 1, eos, false, false));
    assert!(!choice_reached_eos(false, &[7], 1, eos, false, false));
    assert!(!choice_reached_eos(
        false,
        &[],
        1,
        leone::StopTokenSet::Disabled,
        true,
        false
    ));
}

#[test]
fn cancelled_prefill_has_explicit_zero_progress() {
    let output = super::batch_prefill_progress(super::DispatchKind::Prefill, None, true).unwrap();
    assert_eq!(output.processed_tokens, 0);
    assert!(!output.ready);
    assert!(super::batch_prefill_progress(super::DispatchKind::Decode, None, true).is_none());
}

#[test]
fn cold_response_preserves_prefill_replay_and_counts_one_decode_dispatch() {
    let (root, mut executor) = test_server_fixture("request-replay", None);
    let (transport, mut client, incoming) = test_server_incoming();
    let mut task = test_chat_task(incoming, false, "cold");
    task.prompt_tokens = vec![0, 1, 0, 1];
    task.transcript = task.prompt_tokens.clone();
    task.request_replay = None;
    task.tokens.clear();
    task.remaining_tokens = 1;
    task.eos = false;
    executor.tasks.insert(RequestId(1), task);
    let output = executor
        .execute_prefill(&Dispatch {
            request_id: RequestId(1),
            token_budget: 4,
            dispatch_ns: 0,
            kind: DispatchKind::Prefill,
        })
        .expect("cold prefill");
    assert!(output.prefill.expect("prefill result").ready);
    let decoded = executor.execute(RequestId(1), 1).expect("decode dispatch");
    assert_eq!(decoded.tokens.len(), 1);
    let task = &executor.tasks[&RequestId(1)];
    assert_eq!(task.telemetry.decode_quanta, 1);
    assert_eq!(
        task.telemetry.phase_trace,
        [DispatchKind::Prefill, DispatchKind::Decode]
    );
    assert_eq!(task.stored.generation.last_replay().reused_tokens, 4);
    assert_eq!(
        task.request_replay.expect("request replay").computed_tokens,
        4
    );
    executor
        .finish(RequestId(1), RequestStatus::Finished)
        .expect("response");
    let response = read_test_response(&mut client);
    let (_, body) = response.split_once("\r\n\r\n").expect("HTTP response");
    let response: Value = serde_json::from_str(body).expect("response JSON");
    let receipt: ResponseReceipt =
        serde_json::from_value(response["leone_receipt"].clone()).expect("response receipt");
    receipt.verify().expect("signed response");
    assert_eq!(receipt.claim.session.reuse_class, "cold");
    assert_eq!(receipt.claim.session.computed_tokens, 4);
    assert_eq!(receipt.claim.session.reused_tokens, 0);
    drop(transport);
    remove_test_server_root(root);
}

#[test]
fn fully_reused_requests_keep_their_class_without_a_prefill_dispatch() {
    for class in [
        SessionReuseClass::ExactRepeat,
        SessionReuseClass::DeviceFork,
        SessionReuseClass::HostWake,
    ] {
        let (root, mut executor) = test_server_fixture("reused-request", None);
        let prompt = [0, 1, 0, 1];
        let mut source = GenerationSession::new();
        executor
            .server
            .runtime
            .generate_session_tokens(
                &mut source,
                &prompt,
                GenerateOptions::greedy(1),
                |_| Ok(()),
                || false,
            )
            .expect("source generation");
        let generation = match class {
            SessionReuseClass::DeviceFork => {
                executor.server.runtime.fork_session(&source).expect("fork")
            }
            SessionReuseClass::HostWake => {
                let snapshot = executor
                    .server
                    .runtime
                    .hibernate_session(&mut source)
                    .expect("hibernate");
                executor
                    .server
                    .runtime
                    .wake_session(&snapshot)
                    .expect("wake")
            }
            _ => source,
        };
        let (transport, mut client, incoming) = test_server_incoming();
        let mut task = test_chat_task(incoming, false, "reused");
        task.audit = Some(ChoiceAudit::new(&executor.server.runtime, &task));
        task.stored.generation = generation;
        task.prompt_tokens = prompt.to_vec();
        task.transcript = prompt.to_vec();
        task.request_replay = None;
        task.tokens.clear();
        task.remaining_tokens = 1;
        task.eos = false;
        executor.tasks.insert(RequestId(1), task);
        assert_eq!(
            executor
                .execute(RequestId(1), 1)
                .expect("decode")
                .tokens
                .len(),
            1
        );
        let task = &executor.tasks[&RequestId(1)];
        assert_eq!(task.telemetry.phase_trace, [DispatchKind::Decode]);
        assert_eq!(
            task.request_replay.expect("request replay").reuse_class,
            class
        );
        executor
            .finish(RequestId(1), RequestStatus::Finished)
            .expect("response");
        let response = read_test_response(&mut client);
        let (_, body) = response.split_once("\r\n\r\n").expect("HTTP response");
        let response: Value = serde_json::from_str(body).expect("response JSON");
        let receipt: ResponseReceipt =
            serde_json::from_value(response["leone_receipt"].clone()).expect("response receipt");
        receipt.verify().expect("signed response");
        let prefill = receipt.claim.prefill.as_ref().expect("v2 prefill");
        assert_eq!(prefill.wall_ns, 0);
        assert_eq!(prefill.quanta, 0);
        assert_eq!(prefill.computed_tokens, 0);
        assert_eq!(prefill.clock, "monotonic");
        assert_eq!(receipt.claim.session.reuse_class, reuse_class_name(class));
        assert_eq!(receipt.claim.session.computed_tokens, 0);
        assert_eq!(receipt.claim.session.reused_tokens, 4);
        drop(transport);
        remove_test_server_root(root);
    }
}

#[test]
fn prefill_receipt_counts_interleaved_request_quanta() {
    let root = test_server_root("prefill-interleaved");
    let fixture = cpu_fixture();
    let mut service = cpu_chat_service_with_batch(&root, fixture.path(), 2);
    service.executor_mut().server.audit_digests = true;
    let long_prompt: Vec<u32> = (0..12).collect();
    let short_prompt = [12, 13, 14, 15];
    let options = cpu_options(1);
    let mut long = admit_planned_chat(
        &mut service,
        Some("long-prefill"),
        None,
        &long_prompt,
        &options,
    );
    let mut short = admit_planned_chat(
        &mut service,
        Some("short-prefill"),
        None,
        &short_prompt,
        &options,
    );

    let started = std::time::Instant::now();
    while service.has_runnable_requests() {
        service
            .tick_batch(scheduler_now_ns())
            .expect("service tick");
    }
    let service_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let long_receipt = response_receipt(&read_test_response(&mut long.client));
    let short_receipt = response_receipt(&read_test_response(&mut short.client));
    let prefill = long_receipt.claim.prefill.as_ref().expect("v2 prefill");
    let short_prefill = short_receipt.claim.prefill.as_ref().expect("v2 prefill");
    assert_eq!(
        long_receipt.claim.schema_version,
        leone_receipt::RESPONSE_SCHEMA_V2
    );
    assert_eq!(
        short_receipt.claim.schema_version,
        leone_receipt::RESPONSE_SCHEMA_V2
    );
    assert_eq!(prefill.quanta, 3);
    assert_eq!(prefill.computed_tokens, long_prompt.len() as u64);
    assert!(prefill.wall_ns > 0);
    assert!(prefill.wall_ns <= service_ns);
    assert_eq!(prefill.clock, "monotonic");
    assert_eq!(short_prefill.quanta, 1);
    assert_eq!(short_prefill.computed_tokens, short_prompt.len() as u64);
    assert!(short_prefill.wall_ns > 0);
    assert_eq!(short_prefill.clock, "monotonic");
    assert!(service.scheduler().stats().max_batch_width >= 2);
    assert!(service.executor().trace.events.iter().any(|event| matches!(
        event,
        ServiceTraceEvent::ResidentDecodeProgress {
            request_id,
            during_prefill_request_id: Some(prefill_request_id),
            ..
        } if *request_id == short.request_id.0 && *prefill_request_id == long.request_id.0
    )));
    drop((long, short));
    remove_test_server_root(root);
}

#[test]
fn uncommitted_prefill_cannot_publish_a_success_receipt() {
    let (root, mut executor) = test_server_fixture("uncommitted-prefill", None);
    let receipts = root.join("receipts");
    let (transport, mut client, incoming) = test_server_incoming();
    let mut task = test_chat_task(incoming, false, "uncommitted");
    task.request_replay = None;
    executor.tasks.insert(RequestId(1), task);
    executor
        .finish(RequestId(1), RequestStatus::Cancelled)
        .expect("typed response");
    let response = read_test_response(&mut client);
    assert!(!response.contains("\"leone_receipt\""));
    assert!(response.contains("\"error\""));
    assert!(!executor.server.sessions.contains_key("uncommitted"));
    assert!(!receipts.exists());
    drop(transport);
    remove_test_server_root(root);
}
