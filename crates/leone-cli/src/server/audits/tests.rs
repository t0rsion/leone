use super::*;
use crate::server::session_store_tests::{cpu_chat_service, cpu_fixture_model, fill_host_budget};

pub(super) fn setup() -> (tempfile::TempDir, ChatService<CpuBackend>, ResponseReceipt) {
    let root = tempfile::tempdir().unwrap();
    let model = cpu_fixture_model(root.path());
    let mut service = cpu_chat_service(root.path(), &model);
    let server = &mut service.executor_mut().server;
    server.model_sha256 = Some(leone_receipt::sha256_file(&model).unwrap());
    let transcript = crate::audit::tests::transcript(&mut server.runtime);
    leone_receipt::write_audit_transcript(root.path().join("receipts"), &transcript).unwrap();
    (root, service, transcript.response)
}

pub(super) fn body(receipt: &ResponseReceipt) -> Vec<u8> {
    serde_json::to_vec(
        &json!({"receipt": receipt, "kind": "served-output", "reference": "sequential"}),
    )
    .unwrap()
}

fn decode_response(output: &[u8]) -> (u16, Value) {
    let wire = std::str::from_utf8(output).unwrap();
    let status = wire.split_whitespace().nth(1).unwrap().parse().unwrap();
    let value = serde_json::from_str(wire.split_once("\r\n\r\n").unwrap().1).unwrap();
    (status, value)
}

pub(super) fn submit(service: &mut ChatService<CpuBackend>, body: &[u8]) -> (u16, Value) {
    let mut output = Vec::new();
    post(service.executor_mut(), body, &mut output, None).unwrap();
    decode_response(&output)
}

pub(super) fn poll(service: &ChatService<CpuBackend>, id: &str) -> Value {
    let mut output = Vec::new();
    assert!(get(
        service,
        &mut output,
        &format!("/v1/leone/audits/{id}"),
        None
    )
    .unwrap());
    let (status, value) = decode_response(&output);
    assert_eq!(status, 200);
    value
}

#[test]
fn endpoint_queues_and_polls_the_shared_cli_job() {
    let (root, mut service, response) = setup();
    let request = body(&response);
    let cli_audit = crate::audit::tests::cli_record(
        &mut service.executor_mut().server.runtime,
        &response,
        root.path(),
    );
    let (status, queued) = submit(&mut service, &request);
    assert_eq!(status, 202);
    let id = queued["audit_id"].as_str().unwrap();
    assert_eq!(poll(&service, id)["status"], "queued");
    for _ in 0..32 {
        tick_serve_requests(&mut service).unwrap();
        fixture_provenance(service.executor_mut());
        if poll(&service, id)["status"] == "done" {
            break;
        }
    }
    let result = poll(&service, id);
    assert_eq!(result["status"], "done", "{result}");
    let receipt =
        QualityReceipt::from_json(&serde_json::to_vec(&result["quality_receipt"]).unwrap())
            .unwrap();
    let mut actual = receipt.audit.unwrap();
    let mut expected = cli_audit;
    actual.wall_time_ms = 0.0;
    expected.wall_time_ms = 0.0;
    assert_eq!(actual, expected);
}

#[test]
fn endpoint_rejects_bad_signatures_unknown_fields_and_duplicate_keys() {
    let (_root, mut service, mut receipt) = setup();
    let valid = body(&receipt);
    receipt.signature_ed25519 = "00".repeat(64);
    assert_eq!(submit(&mut service, &body(&receipt)).0, 400);
    let mut unknown: Value = serde_json::from_slice(&valid).unwrap();
    unknown["extra"] = json!(1);
    assert_eq!(
        submit(&mut service, &serde_json::to_vec(&unknown).unwrap()).0,
        400
    );
    let duplicate =
        String::from_utf8(valid)
            .unwrap()
            .replacen("\"kind\":", "\"kind\":\"replay\",\"kind\":", 1);
    assert_eq!(submit(&mut service, duplicate.as_bytes()).0, 400);
}

#[test]
fn endpoint_rejects_a_valid_receipt_from_an_untrusted_key() {
    let (_root, mut service, receipt) = setup();
    let receipt = ResponseReceipt::sign(
        receipt.claim,
        &ed25519_dalek::SigningKey::from_bytes(&[7; 32]),
    )
    .unwrap();
    receipt.verify().expect("alternate signature is valid");
    let (status, value) = submit(&mut service, &body(&receipt));
    assert_eq!(status, 400);
    assert_eq!(
        value["error"]["message"],
        "receipt validation failed: response signer does not match the trusted public key"
    );
}

#[test]
fn queue_limit_returns_429() {
    let (_root, mut service, receipt) = setup();
    for _ in 0..MAX_QUEUED_AUDITS {
        assert_eq!(submit(&mut service, &body(&receipt)).0, 202);
    }
    assert_eq!(submit(&mut service, &body(&receipt)).0, 429);
}

#[test]
fn endpoint_positions_default_to_all_and_reject_excess() {
    let (_root, mut service, receipt) = setup();
    let mut request: Value = serde_json::from_slice(&body(&receipt)).unwrap();
    request["positions"] = json!(receipt.claim.generated_tokens + 1);
    let (status, error) = submit(&mut service, &serde_json::to_vec(&request).unwrap());
    assert_eq!(status, 400);
    assert!(error["error"]["message"]
        .as_str()
        .unwrap()
        .contains("positions"));
    assert!(service.executor().audits.pending.is_empty());
    for positions in [None, Some(0), Some(receipt.claim.generated_tokens)] {
        request.as_object_mut().unwrap().remove("positions");
        if let Some(positions) = positions {
            request["positions"] = json!(positions);
        }
        let (status, queued) = submit(&mut service, &serde_json::to_vec(&request).unwrap());
        assert_eq!(status, 202);
        let value = poll(&service, queued["audit_id"].as_str().unwrap());
        assert_eq!(
            value["positions_total"],
            positions.unwrap_or(receipt.claim.generated_tokens)
        );
    }
}

#[test]
fn memory_capacity_failure_is_reported_by_the_job() {
    let (_root, mut service, receipt) = setup();
    let (status, queued) = submit(&mut service, &body(&receipt));
    assert_eq!(status, 202);
    let _allocation = fill_host_budget(&service.executor().server);
    assert!(tick_serve_requests(&mut service).unwrap());
    let value = poll(&service, queued["audit_id"].as_str().unwrap());
    assert_eq!(value["status"], "failed");
    assert_eq!(value["error"]["type"], "memory_capacity");
}

#[test]
fn queued_inputs_hold_a_host_allocation() {
    let (_root, mut service, receipt) = setup();
    let before = service.executor().server.memory.host.snapshot().live_bytes;
    assert_eq!(submit(&mut service, &body(&receipt)).0, 202);
    let executor = service.executor();
    let entry = &executor.audits.pending.front().unwrap().1;
    let bytes = entry
        .allocation
        .as_ref()
        .expect("queued host allocation")
        .bytes();
    assert!(bytes > 0);
    assert_eq!(
        executor.server.memory.host.snapshot().live_bytes,
        before + bytes
    );
    service.executor_mut().audits.pending.clear();
    assert_eq!(
        service.executor().server.memory.host.snapshot().live_bytes,
        before
    );
}

#[test]
fn admission_rejects_inputs_without_host_capacity() {
    let (_root, mut service, receipt) = setup();
    let _allocation = fill_host_budget(&service.executor().server);
    let before = service.executor().server.memory.host.snapshot().live_bytes;
    let (status, value) = submit(&mut service, &body(&receipt));
    assert_eq!(status, 503, "{value}");
    assert_eq!(value["error"]["type"], "memory_capacity");
    assert!(service.executor().audits.pending.is_empty());
    assert_eq!(
        service.executor().server.memory.host.snapshot().live_bytes,
        before
    );
}

fn complete_audit(service: &mut ChatService<CpuBackend>, receipt: &ResponseReceipt) -> String {
    let (status, queued) = submit(service, &body(receipt));
    assert_eq!(status, 202);
    let id = queued["audit_id"].as_str().unwrap().to_owned();
    for _ in 0..32 {
        tick_serve_requests(service).unwrap();
        fixture_provenance(service.executor_mut());
        if poll(service, &id)["status"] == "done" {
            return id;
        }
    }
    panic!("audit did not finish: {}", poll(service, &id));
}

#[test]
fn completed_results_hold_host_memory_until_history_eviction() {
    let (_root, mut service, receipt) = setup();
    let first = complete_audit(&mut service, &receipt);
    let entry = &service.executor().audits.finished.front().unwrap().1;
    let bytes = entry
        .allocation
        .as_ref()
        .expect("completed host allocation")
        .bytes();
    let baseline = service.executor().server.memory.host.snapshot().live_bytes - bytes;
    let value = poll(&service, &first);
    assert_eq!(
        bytes,
        serde_json::to_vec(&value["quality_receipt"]).unwrap().len() as u64
    );
    assert_eq!(
        value["quality_receipt"]["audit"]["per_position_kld_nats"]
            .as_array()
            .unwrap()
            .len(),
        3
    );
    for _ in 0..MAX_FINISHED_AUDITS {
        complete_audit(&mut service, &receipt);
    }
    let executor = service.executor();
    assert_eq!(executor.audits.finished.len(), MAX_FINISHED_AUDITS);
    assert!(executor.audits.finished.iter().all(|(id, _)| id != &first));
    let retained: u64 = executor
        .audits
        .finished
        .iter()
        .map(|(_, entry)| {
            entry
                .allocation
                .as_ref()
                .expect("retained host allocation")
                .bytes()
        })
        .sum();
    let before = executor.server.memory.host.snapshot().live_bytes;
    assert_eq!(before, baseline + retained);
    service.executor_mut().audits.finished.clear();
    assert_eq!(
        service.executor().server.memory.host.snapshot().live_bytes,
        before - retained
    );
}

#[test]
fn backend_session_budget_failure_is_typed() {
    let (_root, mut service, receipt) = setup();
    let runtime = &mut service.executor_mut().server.runtime;
    let accounting = runtime.backend().memory_accounting();
    runtime
        .set_memory_budget(
            MemoryBudget::limited(accounting.live_bytes + accounting.reserved_bytes).unwrap(),
        )
        .unwrap();
    let (status, queued) = submit(&mut service, &body(&receipt));
    assert_eq!(status, 202);
    assert!(tick_serve_requests(&mut service).unwrap());
    assert!(tick_serve_requests(&mut service).unwrap());
    let value = poll(&service, queued["audit_id"].as_str().unwrap());
    assert_eq!(value["status"], "failed", "{value}");
    assert_eq!(value["error"]["type"], "memory_capacity", "{value}");
}

#[test]
fn replay_endpoint_uses_an_evaluated_session_prefix() {
    let (_root, mut service, receipt) = setup();
    let mut session = GenerationSession::new();
    let runtime = &mut service.executor_mut().server.runtime;
    let record = crate::audit::tests::transcript(runtime);
    let mut prefix: Vec<u32> = record
        .prompt_tokens
        .iter()
        .chain(&record.generated_tokens)
        .copied()
        .collect();
    prefix.push(7);
    let pending = runtime
        .begin_prefill(&mut session, &prefix, GenerateOptions::greedy(1))
        .unwrap();
    let leone::PrefillProgress::Ready(ready) = runtime
        .advance_prefill(pending, NonZeroUsize::new(7).unwrap(), || false)
        .unwrap()
    else {
        panic!("ready fixture");
    };
    runtime.finish_prefill(ready, &mut session).unwrap();
    service.executor_mut().server.sessions.insert(
        receipt.claim.session.session_id.clone(),
        StoredSession {
            generation: session,
            metadata_allocation: None,
            reference_lease: None,
            last_used: 0,
        },
    );
    let request = serde_json::to_vec(
        &json!({"receipt": receipt, "kind": "replay", "reference": "sequential"}),
    )
    .unwrap();
    let (status, queued) = submit(&mut service, &request);
    assert_eq!(status, 202);
    for _ in 0..16 {
        tick_serve_requests(&mut service).unwrap();
        fixture_provenance(service.executor_mut());
    }
    let value = poll(&service, queued["audit_id"].as_str().unwrap());
    assert_eq!(value["status"], "done", "{value}");
    assert_eq!(value["quality_receipt"]["audit"]["digests"]["compared"], 0);
    assert_eq!(value["quality_receipt"]["audit"]["scored_positions"], 3);
}

#[test]
fn audit_endpoints_name_the_receipt_flag_when_receipts_are_disabled() {
    let (_root, mut service, receipt) = setup();
    service.executor_mut().server.receipt_signer = None;
    let (status, value) = submit(&mut service, &body(&receipt));
    assert_eq!(status, 400);
    assert_eq!(value["error"]["code"], "receipts-disabled");
    assert_eq!(value["error"]["type"], "invalid_request_error");
    assert!(value["error"]["message"]
        .as_str()
        .unwrap()
        .contains("--receipt-dir"));
    assert!(service.executor().audits.pending.is_empty());
    let mut output = Vec::new();
    assert!(get(&service, &mut output, "/v1/leone/audits/audit-1", None).unwrap());
    let (status, value) = decode_response(&output);
    assert_eq!(status, 400);
    assert_eq!(value["error"]["code"], "receipts-disabled");
}
