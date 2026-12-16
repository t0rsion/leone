use super::*;

#[test]
fn one_token_calls_preserve_temperature_tokens_and_content() {
    let fixture = cpu_fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
    let mut options = cpu_options(8);
    let request: ChatRequest = serde_json::from_value(json!({
        "model": "fixture", "messages": [], "temperature": 0.8, "seed": 17
    }))
    .unwrap();
    options.sampler = sampler(&request).unwrap();
    options.seed = 17;
    let expected = isolated_cpu_tokens(&mut runtime, &[1, 2, 3], &options);
    let (actual, digests) = replay(fixture.path(), &[1, 2, 3], &options);
    assert_eq!(actual, expected);
    assert_eq!(digests.len(), actual.len());
    let tokenizer = runtime.model().tokenizer();
    assert_eq!(
        tokenizer.decode(&actual).unwrap(),
        tokenizer.decode(&expected).unwrap()
    );
}

fn replay(path: &Path, prompt: &[u32], options: &GenerateOptions) -> (Vec<u32>, Vec<[u8; 32]>) {
    let mut runtime = Runtime::load(CpuBackend::new(), path).unwrap();
    let mut session = GenerationSession::new();
    let mut transcript = prompt.to_vec();
    let mut digests = Vec::new();
    let mut row = vec![0.0; runtime.vocab_size()];
    for _ in 0..options.max_tokens {
        let mut step = options.clone();
        step.max_tokens = 1;
        let result = runtime
            .generate_session_tokens(&mut session, &transcript, step, |_| Ok(()), || false)
            .unwrap();
        assert_eq!(result.tokens.len(), 1);
        runtime.read_session_logits(&session, &mut row).unwrap();
        digests.push(leone::backend::fallback::logit_digest(&row));
        transcript.extend_from_slice(&result.tokens);
        if runtime.model().stop_tokens().contains(result.tokens[0]) {
            break;
        }
    }
    (transcript[prompt.len()..].to_vec(), digests)
}

fn plan(stream: bool, n: usize) -> ChatPlan {
    let mut options = cpu_options(8);
    options.sampler = Sampler::temperature(0.8);
    options.seed = 17;
    let mut plan = test_chat_plan("audit", ChatPlanSource::Continue, &[1, 2, 3], options);
    plan.completion_id = new_completion_id();
    plan.request_sha256 = sha256_bytes(b"audit request fixture");
    plan.request.stream = stream;
    plan.request.n = Some(n);
    plan
}

fn run_request(path: &Path, root: &Path, audit: bool, plan: ChatPlan) -> (Vec<Value>, Vec<u32>) {
    let stream = plan.request.stream;
    let mut service = audit_service(path, root, audit);
    let mut chat = branch_group::admit_group_plan(&mut service, plan);
    let wire = run_queued_chat(&mut service, &mut chat);
    if !audit {
        assert!(service
            .executor()
            .server
            .sessions
            .values()
            .all(|stored| { stored.generation.logit_digests().is_empty() }));
    }
    let tokens = service.output(chat.request_id).unwrap().to_vec();
    let values = if stream {
        wire.lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect()
    } else {
        vec![serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap()]
    };
    (values, tokens)
}

fn audit_service(path: &Path, root: &Path, audit: bool) -> ChatService<CpuBackend> {
    let mut service = cpu_chat_service(root, path);
    service.executor_mut().server.audit_digests = audit;
    service.executor_mut().server.model_sha256 = Some(leone_receipt::sha256_file(path).unwrap());
    service.executor_mut().server.max_choices = NonZeroUsize::new(2).unwrap();
    service
}

fn content(values: &[Value], stream: bool) -> String {
    if !stream {
        return values[0]["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
            .to_owned();
    }
    values
        .iter()
        .filter_map(|v| v["choices"][0]["delta"]["content"].as_str())
        .collect()
}

fn receipt(values: &[Value]) -> ResponseReceipt {
    serde_json::from_value(
        values
            .iter()
            .find_map(|v| v.get("leone_receipt"))
            .unwrap()
            .clone(),
    )
    .unwrap()
}

fn check_oracle(path: &Path, root: &Path, receipt: &ResponseReceipt, options: &GenerateOptions) {
    let record =
        leone_receipt::read_audit_transcript(root.join("receipts"), receipt.claim.receipt_id)
            .unwrap();
    record.validate().unwrap();
    assert_eq!(&record.response, receipt);
    assert_eq!(record.execution_record.backend, "cpu");
    assert_eq!(
        record.execution_record.kv_dtype,
        crate::kv_dtype_name(options.kv_cache_dtype)
    );
    assert_eq!(record.execution_record.seed, options.seed);
    assert_eq!(
        record.execution_record.prefill.chunks,
        vec![record.prompt_tokens.len() as u64]
    );
    assert_eq!(
        record.execution_record.controller.penalty_tokens,
        record.prompt_tokens
    );
    assert_eq!(
        record
            .execution_record
            .decode
            .iter()
            .map(|run| run.steps)
            .sum::<u64>(),
        record.generated_tokens.len() as u64
    );

    let (tokens, digests) = replay(path, &record.prompt_tokens, options);
    assert_eq!(record.generated_tokens, tokens);
    let hex: Vec<_> = digests
        .iter()
        .map(|digest| {
            digest
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>()
        })
        .collect();
    assert_eq!(record.logit_digests, hex);
    assert_eq!(receipt.claim.schema_version, 2);
    assert!(receipt.claim.audit.is_some());
}

#[test]
fn audit_nonstream_and_stream_match_default_and_replay() {
    let fixture = cpu_fixture();
    for stream in [false, true] {
        let root = test_server_root("audit-on");
        let off = test_server_root("audit-off");
        let options = plan(stream, 1).options;
        let (expected, expected_tokens) = run_request(fixture.path(), &off, false, plan(stream, 1));
        let (actual, tokens) = run_request(fixture.path(), &root, true, plan(stream, 1));
        assert_eq!(tokens, expected_tokens);
        assert_eq!(content(&actual, stream), content(&expected, stream));
        let default_receipt = receipt(&expected);
        assert_eq!(default_receipt.claim.schema_version, 1);
        assert!(default_receipt.claim.audit.is_none());
        assert!(!off.join("receipts/audit").exists());
        check_oracle(fixture.path(), &root, &receipt(&actual), &options);
        remove_test_server_root(root);
        remove_test_server_root(off);
    }
}

#[test]
fn audit_two_choices_have_separate_bound_transcripts() {
    let fixture = cpu_fixture();
    let root = test_server_root("audit-group");
    let (values, _) = run_request(fixture.path(), &root, true, plan(false, 2));
    let choices = values[0]["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 2);
    let mut ids = Vec::new();
    for (index, choice) in choices.iter().enumerate() {
        let receipt: ResponseReceipt =
            serde_json::from_value(choice["leone_receipt"].clone()).unwrap();
        assert_eq!(
            receipt.claim.branch_group.as_ref().unwrap().choice,
            index as u32
        );
        let mut options = plan(false, 2).options;
        options.seed += index as u64;
        check_oracle(fixture.path(), &root, &receipt, &options);
        ids.push(receipt.claim.receipt_id);
    }
    assert_ne!(ids[0], ids[1]);
    remove_test_server_root(root);
}

#[test]
fn audit_stop_sequence_keeps_terminal_digest() {
    let fixture = cpu_fixture();
    let baseline = plan(false, 1);
    let (tokens, _) = replay(fixture.path(), &baseline.prompt_tokens, &baseline.options);
    assert!(tokens.len() > 2);
    for (stop, count) in [("a", 1), ("aa", 2)] {
        for stream in [true, false] {
            let root = test_server_root("audit-stop");
            let mut plan = plan(stream, 1);
            plan.request.stop = Some(json!(stop));
            plan.stop_sequences = request_stop_sequences(&plan.request).unwrap();
            let (values, generated) = run_request(fixture.path(), &root, true, plan);
            assert_eq!(generated, tokens[..count], "stream={stream}");
            assert_eq!(content(&values, stream), "");
            let terminal = values.last().unwrap();
            assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
            if !stream {
                assert_eq!(terminal["usage"]["completion_tokens"], count);
            }
            let receipt = receipt(&values);
            assert_eq!(receipt.claim.finish_reason, "stop");
            assert_eq!(receipt.claim.generated_tokens, count as u64);
            let mut expected = baseline.options.clone();
            expected.max_tokens = count;
            check_oracle(fixture.path(), &root, &receipt, &expected);
            remove_test_server_root(root);
        }
    }
}

#[test]
fn one_token_calls_retain_eos_and_stop_rows() {
    let fixture = ignore_eos::fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
    let (options, expected) = ignore_eos::early_eos(&mut runtime);
    let (tokens, digests) = replay(fixture.path(), &[1, 2, 3], &options);
    assert_eq!(tokens, expected);
    assert_eq!(tokens.last(), Some(&0));
    assert_eq!(digests.len(), tokens.len());
    let mut session = GenerationSession::new();
    let mut step = options;
    step.max_tokens = 1;
    let stopped = Cell::new(false);
    let result = runtime
        .generate_session_tokens_with_output_context(
            &mut session,
            &[1, 2, 3],
            step,
            &leone::GenerationOutputContext::new(3, None),
            |_| {
                stopped.set(true);
                Ok(())
            },
            || false,
            || stopped.get(),
        )
        .unwrap();
    assert_eq!(result.termination, GenerationTermination::Stopped);
    assert_eq!(result.tokens, tokens[..1]);
    let mut row = vec![0.0; runtime.vocab_size()];
    runtime.read_session_logits(&session, &mut row).unwrap();
    assert_eq!(leone::backend::fallback::logit_digest(&row), digests[0]);
}

#[test]
fn audit_eos_response_has_terminal_digest() {
    let fixture = ignore_eos::fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
    let (options, expected) = ignore_eos::early_eos(&mut runtime);
    let root = test_server_root("audit-eos");
    let mut plan = plan(false, 1);
    plan.options = options.clone();
    let (values, tokens) = run_request(fixture.path(), &root, true, plan);
    assert_eq!(tokens, expected);
    assert_eq!(tokens.last(), Some(&0));
    check_oracle(fixture.path(), &root, &receipt(&values), &options);
    remove_test_server_root(root);
}

#[test]
fn audit_flag_defaults_off_and_parses_on() {
    let base = vec![
        "-m".into(),
        "fixture.gguf".into(),
        "--signing-key".into(),
        "fixture.key".into(),
    ];
    assert!(!args::parse(&base).unwrap().audit_digests);
    let mut enabled = base;
    enabled.push("--audit-digests".into());
    assert!(args::parse(&enabled).unwrap().audit_digests);
}

#[test]
fn runtime_logit_digest_matches_receipt_reference() {
    assert_eq!(
        leone::backend::fallback::LOGIT_DIGEST_DEFINITION,
        leone_receipt::LOGIT_DIGEST_DEFINITION
    );
    let mut state = 0x6a09_e667_f3bc_c909_u64;
    for length in [0, 1, 17, 1023, 1024, 1025, 8193, 248_320] {
        let row: Vec<f32> = (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                f32::from_bits(state as u32)
            })
            .collect();
        assert_eq!(
            leone::backend::fallback::logit_digest(&row),
            leone::digest::logit_digest_sha256_tree(&row),
            "length {length}"
        );
    }
}

fn audit_endpoint(
    service: &mut ChatService<CpuBackend>,
    method: &str,
    path: &str,
    body: Value,
) -> (u16, Value) {
    let (_transport, mut client, incoming) =
        test_server_request(method, path, serde_json::to_vec(&body).unwrap());
    admit_incoming_request(service, incoming).unwrap();
    let wire = read_test_response(&mut client);
    let status = wire.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
    (status, body)
}

#[test]
fn served_response_audit_waits_for_runnable_chat_and_matches_cli() {
    let fixture = cpu_fixture();
    let root = tempfile::tempdir().unwrap();
    let mut service = cpu_chat_service(root.path(), fixture.path());
    service.executor_mut().server.audit_digests = true;
    service.executor_mut().server.model_sha256 =
        Some(leone_receipt::sha256_file(fixture.path()).unwrap());
    let mut chat = branch_group::admit_group_plan(&mut service, plan(false, 1));
    let response = response_receipt(&run_queued_chat(&mut service, &mut chat));
    let mut expected = crate::audit::tests::cli_record(
        &mut service.executor_mut().server.runtime,
        &response,
        root.path(),
    );
    expected.wall_time_ms = 0.0;
    let request = json!({"receipt": response, "kind": "served-output", "reference": "sequential"});
    let (status, queued) = audit_endpoint(&mut service, "POST", "/v1/leone/audits", request);
    assert_eq!(status, 202);
    let path = format!("/v1/leone/audits/{}", queued["audit_id"].as_str().unwrap());
    let mut busy = plan(false, 1);
    busy.session_id = "audit-competing-chat".into();
    let mut held = branch_group::admit_group_plan(&mut service, busy);
    assert!(service.has_runnable_requests());
    tick_serve_requests(&mut service).unwrap();
    assert_eq!(
        audit_endpoint(&mut service, "GET", &path, Value::Null).1["status"],
        "queued"
    );
    run_queued_chat(&mut service, &mut held);
    for _ in 0..128 {
        tick_serve_requests(&mut service).unwrap();
        audits::fixture_provenance(service.executor_mut());
        let value = audit_endpoint(&mut service, "GET", &path, Value::Null).1;
        if value["status"] == "done" {
            let receipt = leone_receipt::QualityReceipt::from_json(
                &serde_json::to_vec(&value["quality_receipt"]).unwrap(),
            )
            .unwrap();
            let mut audit = receipt.audit.unwrap();
            audit.wall_time_ms = 0.0;
            assert_eq!(audit, expected);
            assert_eq!(audit.digests.matched, response.claim.generated_tokens);
            assert_eq!(audit.digests.compared, response.claim.generated_tokens);
            assert_eq!(
                audit.sampling_check.checked,
                response.claim.generated_tokens
            );
            assert_eq!(audit.sampling_check.mismatched, 0);
            assert!(audit.per_position_kld_nats.iter().all(|&kld| kld == 0.0));
            return;
        }
        assert_ne!(value["status"], "failed", "{value}");
    }
    panic!("audit did not complete");
}

#[test]
fn served_audit_reproduces_penalized_and_mirostat_samples() {
    let fixture = cpu_fixture();
    for mirostat in [None, Some(MirostatConfig::new(3.0, 0.5).unwrap())] {
        let root = tempfile::tempdir().unwrap();
        let mut plan = plan(false, 1);
        plan.options.sampler = Sampler::temperature(1.2)
            .then(Truncation::TopK(NonZeroUsize::new(12).unwrap()))
            .then(Truncation::TopP(0.9));
        // The DRY window exceeds the counting window, so both read the full history.
        plan.options.penalties = Penalties {
            repetition: 1.3,
            presence: 0.2,
            frequency: 0.4,
            window: PenaltyWindow::Finite(NonZeroUsize::new(4).unwrap()),
            dry: leone::Dry {
                multiplier: 0.8,
                base: 1.75,
                allowed_length: 2,
                window: 16,
                breakers: Vec::new(),
            },
        };
        plan.options.mirostat = mirostat;
        let (values, _) = run_request(fixture.path(), root.path(), true, plan);
        let response = receipt(&values);
        let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
        let audit = crate::audit::tests::cli_record(&mut runtime, &response, root.path());
        assert!(response.claim.generated_tokens > 0);
        assert_eq!(audit.digests.matched, response.claim.generated_tokens);
        assert_eq!(
            audit.sampling_check.checked,
            response.claim.generated_tokens
        );
        assert_eq!(audit.sampling_check.mismatched, 0);
    }
}

#[test]
fn audit_check_replays_signed_json_turns_with_mirostat() {
    let fixture = cpu_chat_fixture();
    let root = tempfile::tempdir().unwrap();
    let mut service = audit_service(fixture.path(), root.path(), true);
    let mut messages = Vec::new();
    let mut cached = 0;
    for content in ["a", "b"] {
        messages.push(json!({"role": "user", "content": content}));
        let request = json!({
            "model": "fixture", "messages": messages, "leone_session": "json",
            "response_format": {"type": "json_object"}, "max_tokens": 8,
            "seed": 36, "temperature": 0.8, "top_k": 2, "top_p": 0.95,
            "frequency_penalty": 0.4, "mirostat_tau": 1.0, "mirostat_eta": 0.5
        });
        let body = session_fork::http_chat(&mut service, serde_json::to_vec(&request).unwrap());
        let message = &body["choices"][0]["message"];
        assert_eq!(message["content"].as_str().unwrap().trim(), "{}");
        messages.push(message.clone());
        let response = receipt(&[body]);
        let claim = &response.claim;
        let record =
            leone_receipt::read_audit_transcript(root.path().join("receipts"), claim.receipt_id)
                .unwrap()
                .execution_record;
        assert_eq!(
            record.sampler.output_constraint.as_deref(),
            Some("json-object")
        );
        if cached > 0 {
            assert_ne!(record.controller.mirostat_mu.unwrap(), 2.0);
        }
        assert_eq!(claim.session.reused_tokens, cached);
        assert_eq!(claim.generated_tokens, 8);
        cached = claim.prompt_tokens + claim.generated_tokens - 1;
        let audit = crate::audit::tests::cli_record(
            &mut service.executor_mut().server.runtime,
            &response,
            root.path(),
        );
        assert_eq!(audit.digests.matched, claim.generated_tokens);
        assert_eq!(audit.sampling_check.checked, claim.generated_tokens);
        assert_eq!(audit.sampling_check.mismatched, 0);
    }
    crate::audit::run(&[
        "check".into(),
        "-m".into(),
        fixture.path().display().to_string(),
        root.path().join("receipts/audit").display().to_string(),
    ])
    .unwrap();
}

#[test]
fn hybrid_served_two_choices_and_cli_replay_match_stop_row_reference() {
    let fixture = crate::logit_digest::fixture::hybrid_model(Some(7));
    let root = tempfile::tempdir().unwrap();
    let mut request = plan(false, 2);
    request.prompt_tokens = vec![1, 7, 3, 9];
    request.options = cpu_options(4);
    let options = request.options.clone();
    let mut service = audit_service(fixture.path(), root.path(), true);
    let baseline = service
        .executor()
        .server
        .runtime
        .backend()
        .memory_accounting();
    let choices = run_recorded_group(&mut service, request, root.path());
    assert_group_admission(&service, &baseline);
    for (index, (response, history)) in choices.iter().enumerate() {
        assert_eq!(history.len(), 1);
        let record = leone_receipt::read_audit_transcript(
            root.path().join("receipts"),
            response.claim.receipt_id,
        )
        .unwrap();
        assert_eq!(record.generated_tokens, [7]);
        let mut options = options.clone();
        options.seed += index as u64;
        check_oracle(fixture.path(), root.path(), response, &options);
        let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
        let audit = crate::audit::tests::cli_record(&mut runtime, response, root.path());
        assert_eq!(audit.digests.matched, 1);
        assert_eq!(audit.digests.mismatched, 0);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires the Qwen3.5 model and a CUDA GPU"]
fn cuda_qwen35_served_audit_digests_match_host_reference() {
    let path = std::env::var_os("LEONE_CUDA_DIAGNOSTIC_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf")
        });
    let root = tempfile::tempdir().unwrap();
    let backend = leone_cuda::CudaBackend::new(0).unwrap();
    let mut server = fixture_server(Runtime::load(backend, &path).unwrap());
    server.model_sha256 = Some(leone_receipt::sha256_file(&path).unwrap());
    server.audit_digests = true;
    server.max_choices = NonZeroUsize::new(2).unwrap();
    server.receipt_signer = Some(ReceiptSigner::new(
        root.path().join("receipts"),
        SigningKey::from_bytes(&[0; 32]),
    ));
    let plans: Vec<_> = (1..=3).map(cuda_audit_group_plan).collect();
    configure_audit_group_memory(&mut server, &plans);
    let baseline = server.runtime.backend().memory_accounting();
    let executor = test_server_executor_from_server(server);
    let policy = server_scheduler_policy(&executor.server, 4, 2).unwrap();
    let mut service = ScheduledService::new(policy, executor).unwrap();
    let mut previous: Vec<Vec<[u8; 32]>> = Vec::new();
    for request in plans {
        let steps = request.options.max_tokens;
        let choices = run_recorded_group(&mut service, request, root.path());
        assert_group_admission(&service, &baseline);
        for ((_, history), prefix) in choices.iter().zip(&previous) {
            assert_eq!(&history[..prefix.len()], prefix);
        }
        previous = choices.into_iter().map(|(_, history)| history).collect();
        assert!(previous.iter().all(|history| history.len() == steps));
    }
}

#[cfg(feature = "cuda")]
fn cuda_audit_group_plan(steps: usize) -> ChatPlan {
    let mut request = plan(false, 2);
    request.session_id = format!("audit-{steps}");
    request.prompt_tokens = vec![1, 7, 3, 9];
    request.options = cpu_options(steps);
    request
}

#[cfg(feature = "cuda")]
fn configure_audit_group_memory<B: Backend>(server: &mut Server<B>, plans: &[ChatPlan]) {
    server.context_limit =
        serve_context_limit(None, server.runtime.model().config().context_length).unwrap();
    let copy_slots = plans
        .iter()
        .map(|plan| usize::try_from(scheduled_state_copies(server, plan).unwrap().get()).unwrap())
        .sum();
    server.memory.policy =
        shared_test_server_memory(server.memory.policy.pools().combined_bytes()).policy;
    server.memory.logical_kv_reservation = server
        .memory
        .resolve_logical_kv(
            &server.runtime,
            server.kv_cache_dtype,
            server.context_limit,
            copy_slots,
        )
        .unwrap();
}

fn assert_group_admission<B: Backend>(
    service: &ChatService<B>,
    baseline: &leone::MemoryAccounting,
) {
    let server = &service.executor().server;
    let actual = server.runtime.backend().memory_accounting();
    let ledger = &server.memory.session_memory;
    assert!(
        ledger.total_bytes()
            >= actual.live_bytes + actual.reserved_bytes
                - baseline.live_bytes
                - baseline.reserved_bytes
    );
    assert!(ledger.peak_bytes() >= actual.peak_live_bytes - baseline.live_bytes);
}

fn run_recorded_group<B: Backend>(
    service: &mut ChatService<B>,
    request: ChatPlan,
    root: &Path,
) -> Vec<(ResponseReceipt, Vec<[u8; 32]>)> {
    let mut chat = branch_group::admit_group_plan(service, request);
    let wire = run_queued_chat(service, &mut chat);
    let value: Value = serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
    let choices = value["choices"]
        .as_array()
        .unwrap_or_else(|| panic!("wire response: {wire}"));
    assert_eq!(choices.len(), 2);
    choices
        .iter()
        .map(|choice| {
            let response: ResponseReceipt =
                serde_json::from_value(choice["leone_receipt"].clone()).unwrap();
            let history =
                check_recorded_choice(&mut service.executor_mut().server, root, &response);
            (response, history)
        })
        .collect()
}

fn check_recorded_choice<B: Backend>(
    server: &mut Server<B>,
    root: &Path,
    response: &ResponseReceipt,
) -> Vec<[u8; 32]> {
    let record =
        leone_receipt::read_audit_transcript(root.join("receipts"), response.claim.receipt_id)
            .unwrap();
    record.validate().unwrap();
    let session = &server.sessions[&response.claim.session.session_id].generation;
    let history = session.logit_digests().to_vec();
    assert_eq!(history.len(), record.generated_tokens.len());
    let hex: Vec<String> = history
        .iter()
        .map(|digest| digest.iter().map(|byte| format!("{byte:02x}")).collect())
        .collect();
    assert_eq!(hex, record.logit_digests);
    let mut row = vec![0.0; server.runtime.vocab_size()];
    server
        .runtime
        .read_session_logits(session, &mut row)
        .unwrap();
    let expected = leone::backend::fallback::logit_digest(&row);
    assert_eq!(history.last(), Some(&expected));
    let selected = crate::logit_digest::session_logit_digest(
        &mut server.runtime,
        session,
        true,
        Some(&[f32::NAN]),
    )
    .unwrap();
    assert_eq!(selected, expected);
    history
}

#[test]
fn audit_runtime_errors_preserve_session_failure_effects() {
    for effect in [
        SessionFailureEffect::Unchanged,
        SessionFailureEffect::Quarantine,
    ] {
        let (_transport, _client, incoming) = test_server_incoming();
        let mut task = test_chat_task(incoming, false, "audit-error");
        let runtime_error = RuntimeError::SessionFailure {
            effect,
            source: Box::new(RuntimeError::SizeOverflow),
        };
        let expected = runtime_error.to_string();
        let error = crate::logit_digest::AuditError::Runtime(runtime_error);
        let result = quantum_error(&mut task, error);
        assert!(result.cancelled);
        assert_eq!(task.failure_effect, Some(effect));
        assert_eq!(task.failure.as_deref(), Some(expected.as_str()));
    }
}

#[test]
fn audit_invariant_error_has_no_runtime_failure_effect() {
    let (_transport, _client, incoming) = test_server_incoming();
    let mut task = test_chat_task(incoming, false, "audit-error");
    let result = quantum_error(
        &mut task,
        crate::logit_digest::AuditError::Invariant("audit batch did not emit one token"),
    );
    assert!(result.cancelled);
    assert_eq!(task.failure_effect, None);
    assert_eq!(
        task.failure.as_deref(),
        Some("audit batch did not emit one token")
    );
}
