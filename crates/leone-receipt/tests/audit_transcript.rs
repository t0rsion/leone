use ed25519_dalek::SigningKey;
use leone_receipt::{
    read_audit_transcript, token_stream_sha256, write_audit_transcript, AuditBinding,
    AuditTranscript, ExecutionRecord, ResponseReceipt,
};
use serde_json::json;

fn fixture() -> AuditTranscript {
    let execution_record: ExecutionRecord = serde_json::from_value(json!({
        "schema_version": 1, "backend": "cpu", "kv_dtype": "f32",
        "prefill": {"method": "chunked", "chunks": [1]},
        "decode": [{"steps": 2, "members": [0], "shared_tokens": 0}],
        "spans": [{"logical_start": 0, "tokens": 3, "shared": false}],
        "sampler": {"definition": leone_receipt::SAMPLER_DEFINITION, "temperature": 0.8, "truncations": [],
            "penalties": {"repetition": 1.0, "presence": 0.0, "frequency": 0.0,
                "window": {"kind": "finite", "tokens": 64},
                "dry": {"multiplier": 0.0, "base": 1.75, "allowed_length": 2, "window": 64, "breakers": []}},
            "mirostat": null, "output_constraint": null},
        "seed": 0, "controller": {"penalty_tokens": [1], "mirostat_mu": null}
    }))
    .unwrap();
    let mut claim = ResponseReceipt::from_json(include_bytes!("fixtures/response-v1.json"))
        .unwrap()
        .claim;
    claim.schema_version = 2;
    claim.sampler_definition = Some(leone_receipt::SAMPLER_DEFINITION.to_owned());
    claim.prefill = Some(leone_receipt::ResponsePrefillRecord {
        wall_ns: 1,
        quanta: 1,
        computed_tokens: 1,
        clock: "monotonic".to_owned(),
    });
    claim.generated_tokens = 2;
    claim.prompt_tokens_sha256 = token_stream_sha256(&[1]);
    claim.response_tokens_sha256 = token_stream_sha256(&[2, 3]);
    claim.transcript_sha256 = token_stream_sha256(&[1, 2, 3]);
    claim.audit = Some(AuditBinding::from_digests(&[[1; 32], [2; 32]], &execution_record).unwrap());
    AuditTranscript {
        schema_version: 1,
        response: ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).unwrap(),
        prompt_tokens: vec![1],
        generated_tokens: vec![2, 3],
        logit_digests: vec!["01".repeat(32), "02".repeat(32)],
        execution_record,
    }
}

#[test]
fn audit_transcript_round_trip_and_stable_fixture() {
    let record = fixture();
    let bytes = record.to_json().unwrap();
    assert_eq!(AuditTranscript::from_json(&bytes).unwrap(), record);
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/audit-transcript-v1.json");
    if std::env::var_os("UPDATE_AUDIT_FIXTURE").is_some() {
        std::fs::write(&path, &bytes).unwrap();
    }
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}

#[test]
fn audit_transcript_rejects_tampered_payload_bindings() {
    let original = serde_json::to_value(fixture()).unwrap();
    for (pointer, replacement) in [
        ("/schema_version", json!(2)),
        ("/prompt_tokens/0", json!(9)),
        ("/generated_tokens/0", json!(9)),
        ("/logit_digests", json!(["01".repeat(32)])),
        ("/logit_digests/0", json!("03".repeat(32))),
        ("/logit_digests/0", json!("AB".repeat(32))),
        ("/logit_digests/0", json!("gg".repeat(32))),
        ("/logit_digests/0", json!("0")),
        ("/execution_record/seed", json!(5)),
        ("/response/signature_ed25519", json!("00".repeat(64))),
    ] {
        let mut copy = original.clone();
        *copy.pointer_mut(pointer).unwrap() = replacement;
        assert!(
            AuditTranscript::from_json(&serde_json::to_vec(&copy).unwrap()).is_err(),
            "{pointer}"
        );
    }
}

#[test]
fn audit_transcript_checks_signed_claim_bindings() {
    for field in [
        "prompt_tokens_sha256",
        "response_tokens_sha256",
        "transcript_sha256",
    ] {
        let mut record = fixture();
        let mut claim = serde_json::to_value(&record.response.claim).unwrap();
        claim[field] = json!("f".repeat(64));
        record.response = ResponseReceipt::sign(
            serde_json::from_value(claim).unwrap(),
            &SigningKey::from_bytes(&[7; 32]),
        )
        .unwrap();
        assert!(record.validate().is_err(), "{field}");
    }
    let mut record = fixture();
    record.response.claim.audit = None;
    record.response.claim.schema_version = 1;
    record.response.claim.prefill = None;
    record.response.claim.sampler_definition = None;
    record.response =
        ResponseReceipt::sign(record.response.claim, &SigningKey::from_bytes(&[7; 32])).unwrap();
    assert!(record.validate().is_err());
}

#[test]
fn audit_transcript_checks_signed_digest_bindings() {
    for field in [
        "digest_count",
        "logit_digests_sha256",
        "execution_record_sha256",
    ] {
        let mut record = fixture();
        let mut claim = serde_json::to_value(&record.response.claim).unwrap();
        if field == "digest_count" {
            claim["audit"][field] = json!(3);
            claim["generated_tokens"] = json!(3);
        } else {
            claim["audit"][field] = json!("f".repeat(64));
        }
        record.response = ResponseReceipt::sign(
            serde_json::from_value(claim).unwrap(),
            &SigningKey::from_bytes(&[7; 32]),
        )
        .unwrap();
        assert!(record.validate().is_err(), "{field}");
    }
}

#[test]
fn audit_transcript_storage_is_exclusive_and_has_no_index() {
    let root = std::env::temp_dir().join(format!("leone-audit-{}", uuid::Uuid::new_v4()));
    let record = fixture();
    let id = record.response.claim.receipt_id;
    let path = write_audit_transcript(&root, &record).unwrap();
    assert_eq!(path, root.join("audit").join(format!("{id}.json")));
    assert_eq!(read_audit_transcript(&root, id).unwrap(), record);
    assert!(write_audit_transcript(&root, &record).is_err());
    assert!(!root.join("INDEX.md").exists());
    let mut value = serde_json::to_value(&record).unwrap();
    value["unknown"] = json!(true);
    assert!(AuditTranscript::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
    std::fs::remove_dir_all(root).unwrap();
}
