use leone_receipt::{
    AuditKind, AuditOutcome, AuditReference, AuditThreshold, QualityReceipt, Telemetry,
};
use serde_json::{json, Value};

fn served() -> QualityReceipt {
    QualityReceipt::from_json(include_bytes!("fixtures/quality-v5-audit.json")).unwrap()
}

fn replay() -> QualityReceipt {
    let mut receipt = served();
    let audit = receipt.audit.as_mut().unwrap();
    audit.kind = AuditKind::Replay;
    audit.reference = AuditReference::Sequential;
    audit.threshold = AuditThreshold::FirstTop1Disagreement;
    audit.top1_disagreement_positions = vec![2];
    audit.first_crossing_position = Some(2);
    audit.outcome = AuditOutcome::ThresholdCrossed;
    receipt.metrics.as_mut().unwrap().top1_agreement = 0.5;
    receipt
}

fn zero_coverage() -> QualityReceipt {
    let mut receipt = served();
    let audit = receipt.audit.as_mut().unwrap();
    audit.outcome = AuditOutcome::DigestMismatchBeforeScoring;
    audit.scored_positions = 0;
    audit.unscored_positions = audit.scope.positions;
    audit.per_position_kld_nats.clear();
    audit.digests.matched = 0;
    audit.digests.mismatched = audit.digests.compared;
    audit.digests.first_mismatch_position = Some(audit.scope.first_position);
    audit.sampling_check.checked = 0;
    receipt.metrics = None;
    receipt.sample_count = 0;
    receipt.corpus.n_tokens_scored = 0;
    receipt
}

fn rejects(receipt: &QualityReceipt, pointer: &str, replacement: Value) {
    let mut value = serde_json::to_value(receipt).unwrap();
    let (parent, field) = pointer.rsplit_once('/').unwrap();
    value
        .pointer_mut(parent)
        .unwrap()
        .as_object_mut()
        .unwrap()
        .insert(field.to_owned(), replacement);
    assert!(
        QualityReceipt::from_json(&serde_json::to_vec(&value).unwrap()).is_err(),
        "{pointer}"
    );
}

#[test]
fn valid_audits_round_trip() {
    for receipt in [served(), replay(), zero_coverage()] {
        assert_eq!(
            QualityReceipt::from_json(&receipt.to_json().unwrap()).unwrap(),
            receipt
        );
    }
    let mut receipt = served();
    receipt.audit.as_mut().unwrap().threshold = AuditThreshold::FirstTop1Disagreement;
    receipt.audit.as_mut().unwrap().gpu_time_ms = Telemetry::Measured { value: 0.0 };
    receipt.validate().unwrap();
    let mut receipt = replay();
    receipt.audit.as_mut().unwrap().reference = AuditReference::Oracle;
    receipt.validate().unwrap();
    receipt.audit.as_mut().unwrap().threshold = AuditThreshold::KldNats { value: 0.25 };
    receipt.validate().unwrap();
}

#[test]
fn rejects_inconsistent_coverage() {
    let receipt = served();
    for (pointer, value) in [
        ("/audit/scope/positions", json!(3)),
        ("/audit/unscored_positions", json!(u64::MAX)),
        ("/audit/scope/first_position", json!(u64::MAX)),
        ("/audit/per_position_kld_nats", json!([0.0])),
        ("/sample_count", json!(1)),
        ("/audit/per_position_kld_nats", json!([-0.1, 0.5])),
    ] {
        rejects(&receipt, pointer, value);
    }
}

#[test]
fn rejects_invalid_disagreement_positions() {
    let receipt = replay();
    for positions in [json!([2, 1]), json!([2, 2]), json!([0]), json!([3])] {
        rejects(&receipt, "/audit/top1_disagreement_positions", positions);
    }
}

#[test]
fn rejects_inconsistent_digest_and_sampling_counts() {
    let receipt = served();
    for (pointer, value) in [
        ("/audit/digests/compared", json!(3)),
        ("/audit/digests/matched", json!(u64::MAX)),
        ("/audit/digests/first_mismatch_position", json!(1)),
        ("/audit/sampling_check/mismatched", json!(3)),
        ("/audit/sampling_check/checked", json!(3)),
    ] {
        rejects(&receipt, pointer, value);
    }
    rejects(
        &zero_coverage(),
        "/audit/digests/first_mismatch_position",
        Value::Null,
    );
    let mut overflow = zero_coverage();
    overflow.audit.as_mut().unwrap().digests.matched = u64::MAX;
    assert!(overflow.validate().is_err());
}

#[test]
fn rejects_invalid_zero_coverage_outcome() {
    let receipt = zero_coverage();
    rejects(
        &receipt,
        "/metrics",
        serde_json::to_value(served().metrics).unwrap(),
    );
    rejects(&receipt, "/audit/first_crossing_position", json!(1));
    let mut no_mismatch = receipt;
    let audit = no_mismatch.audit.as_mut().unwrap();
    audit.digests.mismatched = 0;
    audit.digests.matched = audit.digests.compared;
    audit.digests.first_mismatch_position = None;
    assert!(no_mismatch.validate().is_err());
    let mut scored = served();
    let audit = scored.audit.as_mut().unwrap();
    audit.outcome = AuditOutcome::DigestMismatchBeforeScoring;
    audit.digests.mismatched = 1;
    audit.digests.matched = 1;
    audit.digests.first_mismatch_position = Some(1);
    audit.sampling_check.checked = 1;
    scored.metrics = None;
    assert!(scored.validate().is_err());
}

#[test]
fn rejects_inconsistent_metrics() {
    let receipt = served();
    for (pointer, value) in [
        ("/metrics", Value::Null),
        ("/metrics/kld/mean", json!(0.4)),
        ("/metrics/kld/max", json!(0.75)),
        ("/metrics/kld/max", Value::Null),
        ("/metrics/top1_agreement", json!(0.5)),
    ] {
        rejects(&receipt, pointer, value);
    }
}

#[test]
fn rejects_inconsistent_crossing() {
    rejects(&served(), "/audit/first_crossing_position", json!(2));
    rejects(&served(), "/audit/outcome", json!("threshold-crossed"));
    rejects(&replay(), "/audit/first_crossing_position", Value::Null);
    rejects(&replay(), "/audit/first_crossing_position", json!(1));
    rejects(&replay(), "/audit/outcome", json!("no-crossing"));
    let mut receipt = replay();
    receipt.audit.as_mut().unwrap().threshold = AuditThreshold::KldNats { value: 0.25 };
    rejects(&receipt, "/audit/first_crossing_position", Value::Null);
    rejects(&receipt, "/audit/first_crossing_position", json!(1));
}

#[test]
fn rejects_incompatible_references() {
    rejects(&served(), "/audit/reference", json!("sequential-unknown"));
    rejects(&served(), "/audit/reference", json!("oracle-unknown"));
    rejects(&replay(), "/audit/reference", json!("served-digests"));
}

#[test]
fn rejects_invalid_numeric_values() {
    for value in [-1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let mut receipt = served();
        receipt.audit.as_mut().unwrap().wall_time_ms = value;
        assert!(receipt.validate().is_err());
        let mut receipt = served();
        receipt.audit.as_mut().unwrap().gpu_time_ms = Telemetry::Measured { value };
        assert!(receipt.validate().is_err());
        let mut receipt = served();
        receipt.audit.as_mut().unwrap().per_position_kld_nats[0] = value;
        assert!(receipt.validate().is_err());
        let mut receipt = served();
        receipt.audit.as_mut().unwrap().threshold = AuditThreshold::KldNats { value };
        assert!(receipt.validate().is_err());
    }
}

#[test]
fn legacy_versions_reject_audit() {
    for version in 1..=4 {
        let mut receipt = served();
        receipt.schema_version = version;
        let audit = receipt.audit.take();
        if version < 4 {
            receipt.execution = None;
        }
        if version == 1 {
            let kld = &mut receipt.metrics.as_mut().unwrap().kld;
            kld.p50 = None;
            kld.max = None;
        } else {
            receipt.subject.logits_artifact = Some(receipt.subject.model_artifact.clone());
        }
        receipt.validate().unwrap();
        receipt.audit = audit;
        assert!(receipt
            .validate()
            .unwrap_err()
            .to_string()
            .contains("audit requires quality schema v5"));
    }
}

#[test]
fn audit_uses_version_4_execution_rules() {
    rejects(&served(), "/execution", Value::Null);
    rejects(&served(), "/execution/source_tree_dirty", json!(true));
    rejects(&served(), "/execution/source_commit", json!("bad"));
}

#[test]
fn v5_rejects_v6_generated_coverage() {
    let mut receipt = served();
    receipt.audit.as_mut().unwrap().total_generated_positions = Some(2);
    assert!(receipt.validate().is_err());
    receipt.audit.as_mut().unwrap().total_generated_positions = None;
    receipt.audit.as_mut().unwrap().out_of_scope_positions = Some(0);
    assert!(receipt.validate().is_err());
}

#[test]
fn v6_audits_require_explicit_generated_coverage() {
    let mut receipt = served();
    receipt.schema_version = 6;
    receipt.execution.as_mut().unwrap().source_tree_sha256 = Some("a".repeat(64));
    let audit = receipt.audit.as_mut().unwrap();
    audit.total_generated_positions = Some(2);
    audit.out_of_scope_positions = Some(0);
    receipt.validate().unwrap();

    let mut missing_total = receipt.clone();
    missing_total
        .audit
        .as_mut()
        .unwrap()
        .total_generated_positions = None;
    assert!(missing_total.validate().is_err());

    let mut inconsistent = receipt;
    inconsistent.audit.as_mut().unwrap().out_of_scope_positions = Some(1);
    assert!(inconsistent.validate().is_err());
}

#[test]
fn existing_quality_fixtures_still_validate() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut count = 0;
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy();
        if !name.contains("quality") || !name.ends_with(".json") {
            continue;
        }
        let bytes = std::fs::read(&path).unwrap();
        if let Ok(receipt) = serde_json::from_slice::<QualityReceipt>(&bytes) {
            receipt
                .validate()
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            count += 1;
        }
    }
    assert!(count > 0);
}

#[test]
fn audit_rejects_unknown_fields_at_every_level() {
    for pointer in [
        "/audit",
        "/audit/branch",
        "/audit/scope",
        "/audit/threshold",
        "/audit/digests",
        "/audit/sampling_check",
    ] {
        let mut value = serde_json::to_value(served()).unwrap();
        value
            .pointer_mut(pointer)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("unknown".to_owned(), json!(true));
        assert!(
            serde_json::from_value::<QualityReceipt>(value).is_err(),
            "{pointer}"
        );
    }
}

#[test]
fn storage_uses_audit_headlines_with_and_without_metrics() {
    for (receipt, expected) in [
        (
            served(),
            "served-output audit: 2/2 digests matched, first crossing none",
        ),
        (
            replay(),
            "replay audit: 2/2 digests matched, first crossing 2",
        ),
        (
            zero_coverage(),
            "served-output audit: 0/2 digests matched, first crossing none",
        ),
    ] {
        let directory = tempfile::tempdir().unwrap();
        leone_receipt::write_quality_receipt(directory.path(), &receipt).unwrap();
        let index = std::fs::read_to_string(directory.path().join("INDEX.md")).unwrap();
        assert!(index.contains(expected));
    }
}

#[test]
fn served_output_accepts_replayed_references() {
    for reference in [AuditReference::Sequential, AuditReference::Oracle] {
        let mut receipt = served();
        receipt.audit.as_mut().unwrap().reference = reference;
        receipt.validate().unwrap();
    }
}
