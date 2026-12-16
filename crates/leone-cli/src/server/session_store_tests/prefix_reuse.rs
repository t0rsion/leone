use super::*;

#[test]
fn implicit_prefix_selection_prefers_positive_credit() {
    assert!(super::prefix_candidate_is_better(
        (4, 1, "resident"),
        (0, 99, "incompatible")
    ),);
    assert!(!super::prefix_candidate_is_better(
        (0, 100, "wrong-dtype"),
        (1, 0, "resident")
    ));
}

#[test]
fn implicit_prefix_selection_has_a_stable_identifier_tie_break() {
    assert!(super::prefix_candidate_is_better(
        (4, 7, "a-session"),
        (4, 7, "z-session")
    ));
    assert!(!super::prefix_candidate_is_better(
        (4, 7, "z-session"),
        (4, 7, "a-session")
    ));
    assert!(super::prefix_candidate_is_better(
        (4, 8, "z-session"),
        (4, 7, "a-session")
    ));
}

#[test]
fn cpu_prefix_selection_propagates_request_validation_errors() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    resident_cpu_source(&mut server, "source", cpu_options(1));
    assert!(matches!(
        server.select_session(&[], &cpu_options(1)),
        Err(RuntimeError::EmptyPrompt)
    ));
}

#[test]
fn cpu_prefix_reuse_preserves_source_and_clears_child_controller() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    let mut source_options = cpu_options(1);
    source_options.mirostat = Some(MirostatConfig::new(5.0, 0.1).expect("Mirostat config"));
    resident_cpu_source(&mut server, "source", source_options);
    let prompt = [1, 2, 3, 5];
    let options = cpu_options(1);

    let (first_id, first_source) = super::chat_plan_session(&server, None, None, &prompt, &options)
        .expect("implicit prefix plan");
    let (second_id, second_source) =
        super::chat_plan_session(&server, None, None, &prompt, &options)
            .expect("second implicit prefix plan");
    assert_ne!(first_id, second_id);
    assert!(
        matches!(first_source, ChatPlanSource::PrefixReuse { ref source_id } if source_id == "source")
    );
    assert!(
        matches!(second_source, ChatPlanSource::PrefixReuse { ref source_id } if source_id == "source")
    );
    let credit =
        super::scheduler_prefix_reused_tokens(&server, &first_id, &first_source, &prompt, &options)
            .expect("prefix credit");
    assert!(credit > 0);

    let source_tokens = server
        .sessions
        .get("source")
        .expect("source resident")
        .generation
        .evaluated_tokens()
        .to_vec();
    let mut child = server
        .lease_session(&test_chat_plan(
            &first_id,
            first_source,
            &prompt,
            options.clone(),
        ))
        .expect("prefix lease");
    let source_checkpoint = server
        .sessions
        .get("source")
        .expect("source remains resident")
        .generation
        .checkpoint();
    assert!(source_checkpoint.mirostat().is_some());
    assert!(child.generation.checkpoint().mirostat().is_none());
    assert!(child.metadata_allocation.is_some());
    assert!(server
        .sessions
        .get("source")
        .and_then(|stored| stored.metadata_allocation.as_ref())
        .is_some());
    server
        .runtime
        .generate_session_tokens(
            &mut child.generation,
            &prompt,
            options,
            |_| Ok(()),
            || false,
        )
        .expect("continue child");
    assert_eq!(child.generation.last_replay().reused_tokens, credit);
    assert!(server
        .sessions
        .get("source")
        .expect("source remains after child continuation")
        .generation
        .checkpoint()
        .mirostat()
        .is_some());
    assert_eq!(
        server
            .sessions
            .get("source")
            .expect("source remains after child continuation")
            .generation
            .evaluated_tokens(),
        source_tokens
    );
}

fn metrics_json(server: &Server<CpuBackend>) -> Value {
    let mut bytes = Vec::new();
    server
        .metrics
        .write_response(&mut bytes)
        .expect("metrics response");
    let text = String::from_utf8(bytes).expect("metrics text");
    let (_, body) = text.split_once("\r\n\r\n").expect("metrics body");
    serde_json::from_str(body).expect("metrics JSON")
}

#[test]
fn queued_prefix_child_matches_the_isolated_oracle_after_its_source_moves() {
    let moves: [fn(&mut Server<CpuBackend>); 2] = [
        |server| {
            server.max_sessions = 0;
            server.hibernate_until_capacity().expect("hibernate source");
            assert!(server.hibernated.contains_key("source"));
        },
        |server| server.discard_session("source").expect("discard source"),
    ];
    for move_source in moves {
        let fixture = cpu_fixture();
        let root = test_server_root("prefix-queue");
        let mut service = cpu_chat_service(&root, fixture.path());
        let host_baseline = service.executor().server.memory.host.snapshot().live_bytes;
        resident_cpu_source(&mut service.executor_mut().server, "source", cpu_options(1));
        let prompt = [1, 2, 3, 5];
        let options = cpu_options(2);

        let mut chat = admit_planned_chat(&mut service, None, None, &prompt, &options);
        let executor = service.executor();
        let task = &executor.tasks[&chat.request_id];
        let credit = task.planned_prefix_tokens;
        assert!(credit > 0, "the plan names the live source");
        assert!(executor.server.sessions.contains_key("source"));
        assert!(task.stored.metadata_allocation.is_some());

        move_source(&mut service.executor_mut().server);
        assert!(!service.executor().server.sessions.contains_key("source"));
        let receipt = response_receipt(&run_queued_chat(&mut service, &mut chat));

        receipt.verify().expect("signed response");
        let session = &receipt.claim.session;
        assert_eq!(session.reused_tokens, credit as u64);
        assert_eq!(session.replayed_tokens, 0);
        assert_eq!(session.computed_tokens, (prompt.len() - credit) as u64);
        let oracle = isolated_cpu_tokens(
            &mut service.executor_mut().server.runtime,
            &prompt,
            &options,
        );
        assert_eq!(
            receipt.claim.response_tokens_sha256,
            token_stream_sha256(&oracle)
        );
        let metrics = metrics_json(&service.executor().server);
        assert_eq!(metrics["prefix_reuse_sources"]["reused_tokens"], credit);
        let realized = &metrics["realized_prompt_tokens"];
        assert_eq!(realized["requests"], 1);
        assert_eq!(realized["prompt_tokens"], prompt.len());
        assert_eq!(realized["reused_tokens"], credit);
        assert_eq!(realized["computed_tokens"], prompt.len() - credit);
        assert_eq!(realized["credit_shortfall_tokens"], 0);

        let server = &mut service.executor_mut().server;
        server.sessions.clear();
        server.hibernated.clear();
        service.prune_terminal();
        assert_eq!(
            service.executor().server.memory.host.snapshot().live_bytes,
            host_baseline
        );
        drop(chat);
        remove_test_server_root(root);
    }
}

#[test]
fn cancelled_prefill_keeps_its_planned_credit_and_realizes_no_reuse() {
    let fixture = cpu_fixture();
    let root = test_server_root("prefix-cancel");
    let mut service = cpu_chat_service(&root, fixture.path());
    resident_cpu_source(&mut service.executor_mut().server, "source", cpu_options(1));
    let prompt = [1, 2, 3, 5, 6, 7, 8, 9, 10];
    let options = cpu_options(1);
    let mut chat = admit_planned_chat(&mut service, None, None, &prompt, &options);
    let credit = service.executor().tasks[&chat.request_id].planned_prefix_tokens;

    service.tick_batch(scheduler_now_ns()).expect("first chunk");
    let task = &service.executor().tasks[&chat.request_id];
    assert!(task.pending_prefill.is_some(), "prefill is mid-flight");
    assert!(task.request_replay.is_none());
    chat.cancellation.cancel();
    let response = run_queued_chat(&mut service, &mut chat);

    assert!(!response.contains("\"leone_receipt\""));
    let metrics = metrics_json(&service.executor().server);
    assert_eq!(metrics["prefix_reuse_sources"]["reused_tokens"], credit);
    assert!(credit > 0);
    let realized = &metrics["realized_prompt_tokens"];
    assert_eq!(realized["requests"], 0);
    assert_eq!(realized["reused_tokens"], 0);
    assert_eq!(realized["planned_credit_tokens"], 0);
    remove_test_server_root(root);
}

#[test]
fn fork_of_a_hibernated_parent_realizes_reuse_the_plan_did_not_credit() {
    let fixture = cpu_fixture();
    let root = test_server_root("fork-realized");
    let mut service = cpu_chat_service(&root, fixture.path());
    let server = &mut service.executor_mut().server;
    resident_cpu_source(server, "parent", cpu_options(1));
    server.max_sessions = 0;
    server.hibernate_until_capacity().expect("hibernate parent");
    server.max_sessions = 8;
    let prompt = [1, 2, 3, 4, 5];
    let options = cpu_options(1);

    let mut chat = admit_planned_chat(
        &mut service,
        Some("child"),
        Some("parent"),
        &prompt,
        &options,
    );
    let task = &service.executor().tasks[&chat.request_id];
    assert_eq!(
        task.planned_prefix_tokens, 0,
        "host wake has no plan credit"
    );
    let receipt = response_receipt(&run_queued_chat(&mut service, &mut chat));

    let reused = receipt.claim.session.reused_tokens;
    assert!(reused > 0);
    let metrics = metrics_json(&service.executor().server);
    assert_eq!(metrics["prefix_reuse_sources"]["reused_tokens"], 0);
    let realized = &metrics["realized_prompt_tokens"];
    assert_eq!(realized["reused_tokens"], reused);
    assert_eq!(realized["planned_credit_tokens"], 0);
    assert_eq!(realized["credit_shortfall_tokens"], 0);
    remove_test_server_root(root);
}

#[test]
fn cpu_prefix_reuse_rejects_changed_dtype_and_continuation_keeps_identity() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    let mut source_options = cpu_options(1);
    source_options.mirostat = Some(MirostatConfig::new(5.0, 0.1).expect("Mirostat config"));
    resident_cpu_source(&mut server, "source", source_options);
    let prompt = [1, 2, 3, 5];
    let mut incompatible = cpu_options(1);
    incompatible.kv_cache_dtype = KvCacheDtype::Q8;
    assert_eq!(
        super::scheduler_prefix_reused_tokens(
            &server,
            "source",
            &ChatPlanSource::Continue,
            &prompt,
            &incompatible,
        )
        .expect("incompatible prefix credit"),
        0
    );
    let (cold_id, cold_source) =
        super::chat_plan_session(&server, None, None, &prompt, &incompatible)
            .expect("cold implicit plan");
    assert!(matches!(cold_source, ChatPlanSource::Continue));
    assert_ne!(cold_id, "source");

    let continued = server
        .lease_session(&test_chat_plan(
            "source",
            ChatPlanSource::Continue,
            &prompt,
            cpu_options(1),
        ))
        .expect("explicit continuation");
    assert!(continued.generation.checkpoint().mirostat().is_some());
    assert!(!server.sessions.contains_key("source"));
}

#[test]
fn cpu_explicit_fork_keeps_parent_and_request_controls() {
    let fixture = cpu_fixture();
    let mut server = cpu_server(fixture.path());
    let mut source_options = cpu_options(1);
    source_options.mirostat = Some(MirostatConfig::new(5.0, 0.1).expect("Mirostat config"));
    resident_cpu_source(&mut server, "source", source_options);
    let prompt = [1, 2, 3, 5];
    let (child_id, source) = super::chat_plan_session(
        &server,
        Some("fork"),
        Some("source"),
        &prompt,
        &cpu_options(1),
    )
    .expect("explicit fork plan");
    assert_eq!(child_id, "fork");
    assert!(
        matches!(source, ChatPlanSource::ExplicitFork { ref parent_id } if parent_id == "source")
    );
    let child = server
        .lease_session(&test_chat_plan(&child_id, source, &prompt, cpu_options(1)))
        .expect("explicit fork lease");
    assert!(server.sessions.contains_key("source"));
    assert!(child.generation.checkpoint().mirostat().is_some());
}
