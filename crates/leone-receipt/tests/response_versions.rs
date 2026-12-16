use ed25519_dalek::{Signer, SigningKey};
use leone_receipt::{
    response_schema_version, sha256_bytes, AuditBinding, BranchGroupBinding, ExecutionRecord,
    ResponseClaim, ResponsePrefillRecord, ResponseReceipt, SessionReplayRecord,
};
use std::num::NonZeroU32;
use uuid::Uuid;

#[test]
fn n1_digests_off_keeps_version_1_bytes() {
    let version = response_schema_version(NonZeroU32::new(1).unwrap(), false);
    assert_eq!(version, 1);
    let claim = ResponseClaim {
        schema_version: version,
        receipt_id: Uuid::nil(),
        created_utc: "2026-09-01T00:00:00Z".parse().unwrap(),
        engine_version: "fixture".to_owned(),
        model_sha256: "a".repeat(64),
        request_sha256: "b".repeat(64),
        prompt_tokens_sha256: "c".repeat(64),
        response_tokens_sha256: "d".repeat(64),
        transcript_sha256: "e".repeat(64),
        seed: 0,
        prompt_tokens: 1,
        generated_tokens: 1,
        finish_reason: "length".to_owned(),
        cancelled: false,
        prefill: None,
        sampler_definition: None,
        branch_group: None,
        audit: None,
        session: SessionReplayRecord {
            session_id: "fixture".to_owned(),
            reuse_class: "cold".to_owned(),
            cached_tokens: 0,
            reused_tokens: 0,
            replayed_tokens: 0,
            computed_tokens: 1,
        },
    };
    let receipt = ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).unwrap();
    let fixture = include_bytes!("fixtures/response-v1.json");
    assert_eq!(receipt.to_json().unwrap(), fixture);
    assert_eq!(ResponseReceipt::from_json(fixture).unwrap(), receipt);
}

#[test]
fn n1_digests_on_selects_version_2() {
    let choices = NonZeroU32::new(1).unwrap();
    assert_eq!(response_schema_version(choices, true), 2);
    let bytes = version_2_response(choices, true);
    let receipt: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(receipt["claim"]["schema_version"], 2);
    assert!(receipt["claim"].get("branch_group").is_none());
    assert!(!receipt["claim"]["audit"].is_null());
}

#[test]
fn n_many_digests_off_selects_version_2() {
    let choices = NonZeroU32::new(5).unwrap();
    assert_eq!(response_schema_version(choices, false), 2);
    let bytes = version_2_response(choices, false);
    let receipt: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(receipt["claim"]["schema_version"], 2);
    assert!(!receipt["claim"]["branch_group"].is_null());
    assert!(receipt["claim"].get("audit").is_none());
}

#[test]
fn n_many_digests_on_selects_version_2() {
    let choices = NonZeroU32::new(5).unwrap();
    assert_eq!(response_schema_version(choices, true), 2);
    let bytes = version_2_response(choices, true);
    let receipt: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(receipt["claim"]["schema_version"], 2);
    assert!(!receipt["claim"]["branch_group"].is_null());
    assert!(!receipt["claim"]["audit"].is_null());
}

fn version_2_response(choices: NonZeroU32, audit_digests: bool) -> Vec<u8> {
    let mut claim = ResponseReceipt::from_json(include_bytes!("fixtures/response-v1.json"))
        .unwrap()
        .claim;
    claim.schema_version = response_schema_version(choices, audit_digests);
    claim.prefill = Some(ResponsePrefillRecord {
        wall_ns: 1,
        quanta: 1,
        computed_tokens: 1,
        clock: "monotonic".to_owned(),
    });
    claim.sampler_definition = Some(leone_receipt::SAMPLER_DEFINITION.to_owned());
    claim.generated_tokens = 2;
    claim.branch_group = (choices.get() > 1).then(|| BranchGroupBinding {
        group_id: "completion-fixture".to_owned(),
        parent_session: "parent".to_owned(),
        choice: 0,
        choices: choices.get(),
    });
    claim.audit = audit_digests
        .then(|| AuditBinding::from_digests(&[[1; 32], [2; 32]], &execution_record()).unwrap());
    ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32]))
        .unwrap()
        .to_json()
        .unwrap()
}

fn execution_record() -> ExecutionRecord {
    serde_json::from_value(serde_json::json!({
        "schema_version": 1, "backend": "cpu", "kv_dtype": "f32",
        "prefill": {"method": "chunked", "chunks": [1]},
        "decode": [{"steps": 2, "members": [0], "shared_tokens": 0}],
        "spans": [{"logical_start": 0, "tokens": 3, "shared": false}],
        "sampler": {"definition": leone_receipt::SAMPLER_DEFINITION, "temperature": null, "truncations": [],
            "penalties": {"repetition": 1.0, "presence": 0.0, "frequency": 0.0,
                "window": {"kind": "finite", "tokens": 64},
                "dry": {"multiplier": 0.0, "base": 1.75, "allowed_length": 2, "window": 64, "breakers": []}},
            "mirostat": null, "output_constraint": null},
        "seed": 0, "controller": {"penalty_tokens": [], "mirostat_mu": null}
    }))
    .unwrap()
}

#[test]
fn version_2_round_trip_and_fixture() {
    let bytes = version_2_response(NonZeroU32::new(2).unwrap(), true);
    let receipt = ResponseReceipt::from_json(&bytes).unwrap();
    assert_eq!(
        ResponseReceipt::from_json(&receipt.to_json().unwrap()).unwrap(),
        receipt
    );
    assert_eq!(bytes, include_bytes!("fixtures/response-v2.json"));
}

#[test]
fn response_signatures_use_whole_groups_of_fractional_digits() {
    let key = SigningKey::from_bytes(&[7; 32]);
    let fixtures: [&[u8]; 2] = [
        include_bytes!("fixtures/response-v1.json"),
        include_bytes!("fixtures/response-v2.json"),
    ];
    for bytes in fixtures {
        let mut claim = ResponseReceipt::from_json(bytes).unwrap().claim;
        for (input, expected) in [
            ("03:00:00.12+03:00", "00:00:00.120Z"),
            ("00:00:00.00001-05:30", "05:30:00.000010Z"),
            ("00:00:00.010000010Z", "00:00:00.010000010Z"),
        ] {
            claim.created_utc = format!("2026-09-01T{input}").parse().unwrap();
            let receipt = ResponseReceipt::sign(claim.clone(), &key).unwrap();
            let signed = receipt.to_json().unwrap();
            let mut value: serde_json::Value = serde_json::from_slice(&signed).unwrap();
            assert_eq!(
                value["claim"]["created_utc"],
                format!("2026-09-01T{expected}")
            );
            value["claim"]["created_utc"] = format!("2026-09-01T{input}").into();
            let equivalent = serde_json::to_vec(&value).unwrap();
            assert_eq!(ResponseReceipt::from_json(&equivalent).unwrap(), receipt);
        }
    }
}

#[test]
fn signed_version_2_rejects_tampering() {
    let bytes = version_2_response(NonZeroU32::new(2).unwrap(), true);
    let original: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    for (pointer, replacement) in [
        ("/claim/branch_group/choice", serde_json::json!(1)),
        ("/claim/branch_group/choices", serde_json::json!(3)),
        (
            "/claim/audit/logit_digests_sha256",
            serde_json::json!("f".repeat(64)),
        ),
        (
            "/claim/audit/execution_record_sha256",
            serde_json::json!("f".repeat(64)),
        ),
        ("/claim/prefill/wall_ns", serde_json::json!(2)),
        ("/claim/schema_version", serde_json::json!(1)),
        ("/claim/sampler_definition", serde_json::json!("unknown")),
    ] {
        let mut value = original.clone();
        *value.pointer_mut(pointer).unwrap() = replacement;
        assert!(
            ResponseReceipt::from_json(&serde_json::to_vec(&value).unwrap()).is_err(),
            "{pointer}"
        );
    }
    let mut value = original;
    value["claim"].as_object_mut().unwrap().remove("audit");
    value["claim"]
        .as_object_mut()
        .unwrap()
        .remove("branch_group");
    assert!(ResponseReceipt::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
}

#[test]
fn version_1_rejects_audit_before_signing() {
    let mut claim = ResponseReceipt::from_json(include_bytes!("fixtures/response-v1.json"))
        .unwrap()
        .claim;
    claim.audit = Some(AuditBinding::from_digests(&[[1; 32]], &execution_record()).unwrap());
    assert!(ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).is_err());
}

#[test]
fn audit_binding_hashes_ordered_digests_and_execution() {
    let digests = [[1; 32], [2; 32]];
    let mut concatenated = Vec::new();
    concatenated.extend_from_slice(&digests[0]);
    concatenated.extend_from_slice(&digests[1]);
    let record = execution_record();
    let binding = AuditBinding::from_digests(&digests, &record).unwrap();
    assert_eq!(binding.logit_digests_sha256, sha256_bytes(&concatenated));
    assert_eq!(binding.digest_count, digests.len() as u64);
    assert_eq!(
        binding.execution_record_sha256,
        sha256_bytes(&record.canonical_bytes().unwrap())
    );
    assert_ne!(
        binding.logit_digests_sha256,
        sha256_bytes(&[digests[1], digests[0]].concat())
    );
}

#[test]
fn served_version_1_receipt_still_verifies() {
    let receipt =
        ResponseReceipt::from_json(include_bytes!("fixtures/response-v1-served.json")).unwrap();
    assert_eq!(receipt.claim.schema_version, 1);
    assert_eq!(
        receipt.to_json().unwrap(),
        include_bytes!("fixtures/response-v1-served.json")
    );
}

#[test]
fn response_rejects_leap_second_timestamps_before_verification() {
    let mut value: serde_json::Value =
        serde_json::from_slice(include_bytes!("fixtures/response-v1.json")).unwrap();
    value["claim"]["created_utc"] =
        serde_json::Value::String("2016-12-31T23:59:60.123Z".to_owned());
    assert!(ResponseReceipt::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
}

#[test]
fn version_2_rejects_invalid_bindings_before_signing() {
    let bytes = version_2_response(NonZeroU32::new(2).unwrap(), true);
    let original: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    for (pointer, replacement) in [
        ("/claim/sampler_definition", serde_json::json!("unknown")),
        ("/claim/sampler_definition", serde_json::Value::Null),
        ("/claim/branch_group/group_id", serde_json::json!("")),
        ("/claim/branch_group/parent_session", serde_json::json!("")),
        (
            "/claim/branch_group/parent_session",
            serde_json::json!("fixture"),
        ),
        ("/claim/branch_group/choices", serde_json::json!(1)),
        ("/claim/branch_group/choice", serde_json::json!(2)),
        (
            "/claim/audit/digest_definition",
            serde_json::json!("unknown"),
        ),
        ("/claim/audit/digest_count", serde_json::json!(1)),
        (
            "/claim/audit/logit_digests_sha256",
            serde_json::json!("A".repeat(64)),
        ),
        (
            "/claim/audit/execution_record_sha256",
            serde_json::json!("g".repeat(64)),
        ),
        (
            "/claim/audit/execution_record_sha256",
            serde_json::json!("a".repeat(63)),
        ),
    ] {
        let mut value = original.clone();
        *value.pointer_mut(pointer).unwrap() = replacement;
        let claim = serde_json::from_value(value["claim"].clone()).unwrap();
        assert!(
            ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).is_err(),
            "{pointer}"
        );
    }
}

#[test]
fn version_2_requires_consistent_prefill() {
    let bytes = version_2_response(NonZeroU32::new(2).unwrap(), true);
    let original: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    for wall_zero in [false, true] {
        for quanta_zero in [false, true] {
            for tokens_zero in [false, true] {
                let mut value = original.clone();
                value["claim"]["prefill"]["wall_ns"] =
                    serde_json::json!(if wall_zero { 0 } else { 1 });
                value["claim"]["prefill"]["quanta"] =
                    serde_json::json!(if quanta_zero { 0 } else { 1 });
                value["claim"]["prefill"]["computed_tokens"] =
                    serde_json::json!(if tokens_zero { 0 } else { 1 });
                let claim = serde_json::from_value(value["claim"].clone()).unwrap();
                let result = ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32]));
                assert_eq!(
                    result.is_ok(),
                    wall_zero == quanta_zero && quanta_zero == tokens_zero,
                    "wall_zero={wall_zero}, quanta_zero={quanta_zero}, tokens_zero={tokens_zero}"
                );
            }
        }
    }
    let mut value = original.clone();
    value["claim"]["prefill"]["clock"] = serde_json::json!("wall");
    let claim = serde_json::from_value(value["claim"].clone()).unwrap();
    assert!(ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).is_err());

    let mut value = original;
    value["claim"].as_object_mut().unwrap().remove("prefill");
    let claim = serde_json::from_value(value["claim"].clone()).unwrap();
    assert!(ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).is_err());
}

#[test]
fn version_2_rejects_more_prefill_quanta_than_tokens() {
    assert_impossible_prefill_rejected(2, 1);
}

#[test]
fn version_2_rejects_more_prefill_tokens_than_prompt() {
    assert_impossible_prefill_rejected(1, 2);
}

fn assert_impossible_prefill_rejected(quanta: u64, computed_tokens: u64) {
    let bytes = version_2_response(NonZeroU32::new(2).unwrap(), true);
    let mut receipt = ResponseReceipt::from_json(&bytes).unwrap();
    let prefill = receipt.claim.prefill.as_mut().unwrap();
    prefill.quanta = quanta;
    prefill.computed_tokens = computed_tokens;
    let key = SigningKey::from_bytes(&[7; 32]);
    let signing = ResponseReceipt::sign(receipt.claim.clone(), &key);
    receipt.signature_ed25519 = key
        .sign(&serde_json::to_vec(&receipt.claim).unwrap())
        .to_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let verification = ResponseReceipt::from_json(&serde_json::to_vec(&receipt).unwrap());
    assert!(signing.is_err(), "impossible prefill was signed");
    assert!(verification.is_err(), "impossible prefill was verified");
}

#[test]
fn version_2_accepts_prefill_count_bounds() {
    let bytes = version_2_response(NonZeroU32::new(2).unwrap(), true);
    for (quanta, computed_tokens, prompt_tokens) in [(1, 2, 3), (u64::MAX, u64::MAX, u64::MAX)] {
        let mut claim = ResponseReceipt::from_json(&bytes).unwrap().claim;
        let prefill = claim.prefill.as_mut().unwrap();
        prefill.quanta = quanta;
        prefill.computed_tokens = computed_tokens;
        claim.prompt_tokens = prompt_tokens;
        let receipt = ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).unwrap();
        receipt.verify().unwrap();
    }
}

#[test]
fn version_2_accepts_fully_reused_prefill() {
    let bytes = version_2_response(NonZeroU32::new(2).unwrap(), true);
    let mut value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    value["claim"]["prefill"] = serde_json::json!({
        "wall_ns": 0,
        "quanta": 0,
        "computed_tokens": 0,
        "clock": "monotonic"
    });
    let claim = serde_json::from_value(value["claim"].clone()).unwrap();
    let receipt = ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).unwrap();
    assert_eq!(
        ResponseReceipt::from_json(&receipt.to_json().unwrap()).unwrap(),
        receipt
    );
}

#[test]
fn version_1_forbids_prefill() {
    let mut claim = ResponseReceipt::from_json(include_bytes!("fixtures/response-v1.json"))
        .unwrap()
        .claim;
    claim.prefill = Some(ResponsePrefillRecord::default());
    assert!(ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).is_err());
}

#[test]
fn unsupported_response_version_names_the_version() {
    let mut claim = ResponseReceipt::from_json(include_bytes!("fixtures/response-v1.json"))
        .unwrap()
        .claim;
    claim.schema_version = 99;
    claim.sampler_definition = Some(leone_receipt::SAMPLER_DEFINITION.to_owned());
    let error = ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).unwrap_err();
    assert!(error.to_string().contains("99"));
}

#[test]
fn cancelled_and_failed_responses_bind_every_emitted_token() {
    let bytes = version_2_response(NonZeroU32::new(1).unwrap(), true);
    for reason in ["cancelled", "failed"] {
        let mut claim = ResponseReceipt::from_json(&bytes).unwrap().claim;
        claim.finish_reason = reason.to_owned();
        claim.cancelled = reason == "cancelled";
        ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32]))
            .unwrap()
            .verify()
            .unwrap();
    }
}

#[test]
fn audit_binding_rejects_invalid_execution() {
    let mut record = execution_record();
    record.schema_version = 99;
    assert!(AuditBinding::from_digests(&[], &record).is_err());
}

#[test]
fn version_1_forbids_sampler_definition() {
    let mut claim = ResponseReceipt::from_json(include_bytes!("fixtures/response-v1.json"))
        .unwrap()
        .claim;
    claim.sampler_definition = Some(leone_receipt::SAMPLER_DEFINITION.to_owned());
    assert!(ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).is_err());
}

#[test]
fn version_2_requires_sampler_definition() {
    let bytes = version_2_response(NonZeroU32::new(2).unwrap(), true);
    let mut value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    value["claim"]
        .as_object_mut()
        .unwrap()
        .remove("sampler_definition");
    let claim = serde_json::from_value(value["claim"].clone()).unwrap();
    assert!(ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).is_err());
}
