use super::tests::{poll, setup, submit};
use super::*;

fn oracle_body(receipt: &ResponseReceipt) -> Vec<u8> {
    serde_json::to_vec(&json!({"receipt": receipt, "kind": "served-output", "reference": "oracle"}))
        .unwrap()
}

fn write_oracle_files(
    service: &ChatService<CpuBackend>,
    receipt: &ResponseReceipt,
    metadata: Option<&[u8]>,
) -> std::path::PathBuf {
    let server = &service.executor().server;
    let receipts = server
        .receipt_signer
        .as_ref()
        .unwrap()
        .directory()
        .to_owned();
    let model_sha256 = server.bound_model_sha256().unwrap().to_owned();
    let vocab = server.runtime.vocab_size();
    let transcript =
        leone_receipt::read_audit_transcript(&receipts, receipt.claim.receipt_id).unwrap();
    let tokens: Vec<u32> = transcript
        .prompt_tokens
        .iter()
        .chain(&transcript.generated_tokens)
        .copied()
        .collect();
    let directory = receipts.join("oracle");
    fs::create_dir_all(&directory).unwrap();
    let stem = directory.join(model_sha256);
    fs::write(
        stem.with_extension("tokens"),
        tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let logits = vec![0_u8; (tokens.len() - 1) * vocab * std::mem::size_of::<f32>()];
    let logits_path = stem.with_extension("f32");
    fs::write(&logits_path, logits).unwrap();
    if let Some(metadata) = metadata {
        fs::write(stem.with_extension("json"), metadata).unwrap();
    }
    logits_path
}

fn finish(service: &mut ChatService<CpuBackend>, id: &str) -> Value {
    for _ in 0..32 {
        tick_serve_requests(service).unwrap();
        fixture_provenance(service.executor_mut());
        if poll(service, id)["status"] == "done" {
            break;
        }
    }
    poll(service, id)
}

#[test]
fn oracle_endpoint_requires_metadata_before_enqueue() {
    let (_root, mut service, receipt) = setup();
    write_oracle_files(&service, &receipt, None);
    let (status, value) = submit(&mut service, &oracle_body(&receipt));
    assert_eq!(status, 400, "{value}");
    assert!(value["error"]["message"]
        .as_str()
        .unwrap()
        .contains("oracle metadata binding"));
    assert!(service.executor().audits.pending.is_empty());
}

#[test]
fn oracle_endpoint_records_supplied_provenance_and_logits_hash() {
    let (_root, mut service, receipt) = setup();
    let metadata = br#"{"description":"external reference","engine":{"name":"reference-engine","git_commit":"abc123"},"dtype":"bf16"}"#;
    let logits = write_oracle_files(&service, &receipt, Some(metadata));
    let expected_hash = leone_receipt::sha256_file(&logits).unwrap();
    let (status, queued) = submit(&mut service, &oracle_body(&receipt));
    assert_eq!(status, 202, "{queued}");
    let value = finish(&mut service, queued["audit_id"].as_str().unwrap());
    assert_eq!(value["status"], "done", "{value}");
    let quality =
        QualityReceipt::from_json(&serde_json::to_vec(&value["quality_receipt"]).unwrap()).unwrap();
    assert_eq!(quality.oracle.description, "external reference");
    assert_eq!(quality.oracle.engine.name, "reference-engine");
    assert_eq!(quality.oracle.engine.git_commit, "abc123");
    assert_eq!(quality.oracle.dtype, "bf16");
    assert_eq!(quality.oracle.artifact_sha256, expected_hash);
}

#[test]
fn oracle_endpoint_rejects_unknown_metadata_fields() {
    let metadata_cases = [
        br#"{"description":"external reference","engine":{"name":"reference-engine","git_commit":"abc123"},"dtype":"bf16","extra":true}"#
            .as_slice(),
        br#"{"description":"external reference","engine":{"name":"reference-engine","git_commit":"abc123","extra":true},"dtype":"bf16"}"#
            .as_slice(),
    ];
    for metadata in metadata_cases {
        let (_root, mut service, receipt) = setup();
        write_oracle_files(&service, &receipt, Some(metadata));
        let (status, value) = submit(&mut service, &oracle_body(&receipt));
        assert_eq!(status, 400, "{value}");
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("unknown field"));
        assert!(service.executor().audits.pending.is_empty());
    }
}
