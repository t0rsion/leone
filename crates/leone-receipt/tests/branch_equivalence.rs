use leone_receipt::{write_quality_receipt, BranchRow, QualityReceipt};
use serde_json::{json, Value};

fn receipt() -> QualityReceipt {
    QualityReceipt::from_json(include_bytes!(
        "fixtures/quality-v5-branch-equivalence.json"
    ))
    .unwrap()
}

fn rejects(pointer: &str, replacement: Value) {
    let mut value = serde_json::to_value(receipt()).unwrap();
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
fn branch_equivalence_round_trips_with_or_without_mismatches() {
    let mut receipt = receipt();
    assert_eq!(
        QualityReceipt::from_json(&receipt.to_json().unwrap()).unwrap(),
        receipt
    );
    let metric = receipt.branch_equivalence.as_mut().unwrap();
    metric.mismatching_rows = 1;
    metric.first_mismatch = Some(BranchRow { branch: 1, step: 2 });
    receipt.validate().unwrap();
    let metric = receipt.branch_equivalence.as_mut().unwrap();
    metric.mismatching_rows = 0;
    metric.token_mismatches = 1;
    receipt.validate().unwrap();
}

#[test]
fn branch_equivalence_rejects_invalid_definition_and_dimensions() {
    for (field, value) in [
        ("definition", json!("wrong")),
        ("digest_definition", json!("wrong")),
        ("branches", json!(1)),
        ("context_tokens", json!(0)),
        ("decode_tokens", json!(0)),
        ("compared_rows", json!(5)),
        ("branches", json!(u64::MAX)),
        ("mismatching_rows", json!(7)),
        ("token_mismatches", json!(7)),
        ("first_mismatch", json!({"branch": 0, "step": 0})),
        ("mismatching_rows", json!(1)),
        ("token_mismatches", json!(1)),
    ] {
        rejects(&format!("/branch_equivalence/{field}"), value);
    }
    rejects("/sample_count", json!(5));
    rejects("/corpus/n_tokens_scored", json!(5));
}

#[test]
fn branch_equivalence_rejects_out_of_range_first_mismatch() {
    for row in [
        BranchRow { branch: 2, step: 0 },
        BranchRow { branch: 0, step: 3 },
    ] {
        let mut receipt = receipt();
        let metric = receipt.branch_equivalence.as_mut().unwrap();
        metric.mismatching_rows = 1;
        metric.first_mismatch = Some(row);
        assert!(receipt.validate().is_err());
    }
}

#[test]
fn branch_equivalence_checks_mismatch_presence_without_sum_overflow() {
    let mut receipt = receipt();
    let rows = u64::MAX - 1;
    let metric = receipt.branch_equivalence.as_mut().unwrap();
    metric.decode_tokens = rows / metric.branches;
    metric.compared_rows = rows;
    metric.mismatching_rows = rows;
    metric.token_mismatches = rows;
    metric.first_mismatch = Some(BranchRow { branch: 0, step: 0 });
    receipt.sample_count = rows;
    receipt.corpus.n_tokens_scored = rows;
    receipt.validate().unwrap();
}

#[test]
fn branch_equivalence_is_exclusive_with_other_families_and_audit() {
    let audit: Value =
        serde_json::from_slice(include_bytes!("fixtures/quality-v5-audit.json")).unwrap();
    rejects("/metrics", audit["metrics"].clone());
    rejects("/audit", audit["audit"].clone());
    rejects(
        "/batch_invariance",
        json!({
            "definition": "synthetic", "compared_floats": 6, "mismatching_floats": 0,
            "widths": [2], "context_depths": [8], "kv_cache": "f32"
        }),
    );
    rejects("/branch_equivalence", Value::Null);
}

#[test]
fn version_4_rejects_branch_equivalence() {
    let mut receipt = receipt();
    receipt.schema_version = 4;
    receipt.subject.logits_artifact = Some(receipt.subject.model_artifact.clone());
    let error = receipt.validate().unwrap_err();
    assert!(error
        .to_string()
        .contains("branch_equivalence requires quality schema v5"));
}

#[test]
fn branch_equivalence_storage_headline() {
    let directory = tempfile::tempdir().unwrap();
    let receipt = receipt();
    let path = write_quality_receipt(directory.path(), &receipt).unwrap();
    assert_eq!(
        QualityReceipt::from_json(&std::fs::read(path).unwrap()).unwrap(),
        receipt
    );
    let index = std::fs::read_to_string(directory.path().join("INDEX.md")).unwrap();
    assert!(index.contains("0 mismatching rows over 6 branch rows"));
}
