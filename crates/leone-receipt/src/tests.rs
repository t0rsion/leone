use super::*;
use jiff::Timestamp;
use std::fs;
use uuid::Uuid;

fn quality_receipt() -> QualityReceipt {
    QualityReceipt {
        schema_version: QUALITY_VERIFY_SCHEMA_VERSION,
        receipt_id: Uuid::parse_str("6ba7b810-9dad-41d1-80b4-00c04fd430c8").unwrap(),
        created_utc: "2026-08-21T13:00:00Z".parse::<Timestamp>().unwrap(),
        corpus: Corpus {
            name: "fixed-corpus-v1".to_owned(),
            sha256: "b".repeat(64),
            n_prompts: 8,
            n_tokens_scored: 4_096,
        },
        oracle: Oracle {
            description: "llama.cpp F16 execution".to_owned(),
            artifact_sha256: "c".repeat(64),
            engine: EngineRef {
                name: "llama.cpp".to_owned(),
                git_commit: "0123456789abcdef".to_owned(),
            },
            dtype: "F16".to_owned(),
        },
        subject: Subject {
            model_artifact: ArtifactRef {
                sha256: "d".repeat(64),
                path: "models/Qwen3-8B-Q4_K_M.gguf".to_owned(),
            },
            logits_artifact: Some(ArtifactRef {
                sha256: "e".repeat(64),
                path: "receipts/raw/subject.f32".to_owned(),
            }),
            engine: EngineRef {
                name: "llama.cpp".to_owned(),
                git_commit: "0".repeat(40),
            },
        },
        execution: Some(QualityExecution {
            backend: "cuda".to_owned(),
            platform: "linux-x86_64".to_owned(),
            target: "x86_64-unknown-linux-gnu".to_owned(),
            profile: "release".to_owned(),
            source_tree_dirty: false,
            source_commit: "0".repeat(40),
            source_tree_sha256: None,
            purpose: None,
        }),
        metrics: Some(Metrics {
            kld: KldMetric {
                mean: 0.01,
                p50: Some(0.005),
                p99: 0.05,
                max: Some(0.1),
                definition: KLD_DEFINITION.to_owned(),
            },
            top1_agreement: 0.98,
        }),
        batch_invariance: None,
        branch_equivalence: None,
        row_selection: None,
        audit: None,
        sample_count: 4_096,
    }
}

#[test]
fn quality_round_trip_is_byte_identical() {
    let first = quality_receipt().to_json().unwrap();
    let parsed = QualityReceipt::from_json(&first).unwrap();
    let second = parsed.to_json().unwrap();
    assert_eq!(first, second);
}

fn long_row_quality_receipt() -> QualityReceipt {
    let mut receipt = quality_receipt();
    receipt.corpus.n_tokens_scored = 256;
    receipt.sample_count = 256;
    let metrics = receipt.metrics.as_mut().unwrap();
    metrics.kld.mean = 0.01;
    metrics.kld.p50 = Some(0.01);
    metrics.kld.p99 = 0.01;
    metrics.kld.max = Some(0.01);
    receipt.row_selection = Some(QualityRowSelection {
        schema_version: 1,
        token_stream_sha256: "f".repeat(64),
        input_token_count: 8192,
        available_logit_rows: 8191,
        window_tokens: 8192,
        stride_tokens: 8191,
        scored_row_first: 7935,
        scored_row_last: 8190,
        row_meaning: QUALITY_ROW_MEANING.to_owned(),
        per_position_kld_nats: vec![0.01; 256],
    });
    receipt
}

#[test]
fn quality_row_selection_preserves_full_input_and_scored_count() {
    let receipt = long_row_quality_receipt();
    validate(&receipt).unwrap();
    let json = receipt.to_json().unwrap();
    let parsed = QualityReceipt::from_json(&json).unwrap();
    assert_eq!(parsed, receipt);
}

#[test]
fn quality_row_selection_rejects_wrong_window_and_bounds() {
    let mut receipt = long_row_quality_receipt();
    receipt.row_selection.as_mut().unwrap().window_tokens = 512;
    assert!(validate(&receipt).is_err());
    receipt.row_selection.as_mut().unwrap().window_tokens = 8192;
    receipt.row_selection.as_mut().unwrap().scored_row_last = 8191;
    assert!(validate(&receipt).is_err());
}

#[test]
fn quality_row_selection_rejects_wrong_scored_count() {
    let mut receipt = long_row_quality_receipt();
    receipt.sample_count = 257;
    receipt.corpus.n_tokens_scored = 257;
    assert!(validate(&receipt).is_err());
}

#[test]
fn quality_row_selection_rejects_changed_per_position_values() {
    let mut receipt = long_row_quality_receipt();
    receipt
        .row_selection
        .as_mut()
        .unwrap()
        .per_position_kld_nats[0] = 0.02;
    assert!(validate(&receipt).is_err());
    receipt
        .row_selection
        .as_mut()
        .unwrap()
        .per_position_kld_nats[0] = f64::NAN;
    assert!(validate(&receipt).is_err());
    receipt
        .row_selection
        .as_mut()
        .unwrap()
        .per_position_kld_nats[0] = 0.01;
    receipt
        .row_selection
        .as_mut()
        .unwrap()
        .per_position_kld_nats
        .pop();
    assert!(validate(&receipt).is_err());
}

#[test]
fn quality_row_selection_rejects_changed_aggregate() {
    let mut receipt = long_row_quality_receipt();
    receipt.metrics.as_mut().unwrap().kld.p99 = 0.02;
    assert!(validate(&receipt).is_err());
}

#[test]
fn quality_row_selection_uses_interpolated_percentiles() {
    let mut receipt = long_row_quality_receipt();
    receipt
        .row_selection
        .as_mut()
        .unwrap()
        .per_position_kld_nats = (0..256).rev().map(|row| f64::from(row) / 1000.0).collect();
    let metrics = receipt.metrics.as_mut().unwrap();
    metrics.kld.mean = 0.1275;
    metrics.kld.p50 = Some(0.1275);
    metrics.kld.p99 = 0.25245;
    metrics.kld.max = Some(0.255);
    validate(&receipt).unwrap();
    receipt.metrics.as_mut().unwrap().kld.p50 = Some(0.127);
    assert!(validate(&receipt).is_err());
}

#[test]
fn quality_row_selection_rejects_nonfinite_recomputed_mean() {
    let mut receipt = long_row_quality_receipt();
    receipt
        .row_selection
        .as_mut()
        .unwrap()
        .per_position_kld_nats = vec![f64::MAX; 256];
    let metrics = receipt.metrics.as_mut().unwrap();
    metrics.kld.mean = f64::MAX;
    metrics.kld.p50 = Some(f64::MAX);
    metrics.kld.p99 = f64::MAX;
    metrics.kld.max = Some(f64::MAX);
    assert!(validate(&receipt).is_err());
}

#[test]
fn frozen_quality_v3_fixture_stays_byte_identical() {
    let bytes = include_bytes!("../tests/fixtures/quality-qwen3-8b.json");
    let receipt = QualityReceipt::from_json(bytes).unwrap();
    assert_eq!(receipt.to_json().unwrap(), bytes);
}

#[test]
fn quality_receipt_rejects_leap_second_timestamp() {
    let mut value: serde_json::Value =
        serde_json::from_slice(include_bytes!("../tests/fixtures/quality-qwen3-8b.json")).unwrap();
    value["created_utc"] = serde_json::Value::String("2016-12-31T23:59:60.123Z".to_owned());
    assert!(QualityReceipt::from_json(&serde_json::to_vec(&value).unwrap()).is_err());
}

#[test]
fn load_rejects_unknown_schema_versions() {
    let mut quality = quality_receipt();
    quality.schema_version = QUALITY_SCHEMA_VERSION + 1;
    let bytes = serde_json::to_vec(&quality).unwrap();
    assert!(QualityReceipt::from_json(&bytes).is_err());
}

#[test]
fn quality_schema_v6_requires_source_tree_digest_for_dirty_builds() {
    let mut receipt = QualityReceipt::from_json(include_bytes!(
        "../tests/fixtures/quality-v5-branch-equivalence.json"
    ))
    .unwrap();
    receipt.schema_version = QUALITY_SCHEMA_VERSION;
    assert!(receipt.validate().is_err());
    receipt.execution.as_mut().unwrap().source_tree_dirty = true;
    assert!(receipt.validate().is_err());
    receipt.execution.as_mut().unwrap().source_tree_sha256 = Some("a".repeat(64));
    receipt.execution.as_mut().unwrap().purpose = Some(QualityPurpose::Smoke);
    receipt.validate().unwrap();
    receipt.execution.as_mut().unwrap().source_tree_sha256 = Some("g".repeat(64));
    assert!(receipt.validate().is_err());
}

#[test]
fn quality_schema_v1_remains_readable() {
    let mut receipt = quality_receipt();
    receipt.schema_version = 1;
    receipt.subject.logits_artifact = None;
    receipt.execution = None;
    receipt.metrics.as_mut().unwrap().kld.p50 = None;
    receipt.metrics.as_mut().unwrap().kld.max = None;
    let encoded = receipt.to_json().unwrap();
    assert_eq!(QualityReceipt::from_json(&encoded).unwrap(), receipt);
}

#[test]
fn quality_schema_v2_and_v3_remain_readable_without_execution() {
    for schema_version in [2, 3] {
        let mut receipt = quality_receipt();
        receipt.schema_version = schema_version;
        receipt.execution = None;
        let encoded = receipt.to_json().unwrap();
        assert_eq!(QualityReceipt::from_json(&encoded).unwrap(), receipt);
    }
}

#[test]
fn quality_schema_v3_without_logits_remains_readable() {
    let mut receipt = quality_receipt();
    receipt.schema_version = 3;
    receipt.execution = None;
    receipt.subject.logits_artifact = None;
    let encoded = receipt.to_json().unwrap();
    assert_eq!(QualityReceipt::from_json(&encoded).unwrap(), receipt);
}

#[test]
fn quality_schema_v4_accepts_batch_invariance_without_logits() {
    let mut receipt = quality_receipt();
    receipt.subject.logits_artifact = None;
    receipt.metrics = None;
    receipt.batch_invariance = Some(BatchInvarianceMetric {
        definition: "raw f32 logits are equal by to_bits".to_owned(),
        compared_floats: receipt.sample_count,
        mismatching_floats: 0,
        widths: vec![1],
        context_depths: vec![32],
        kv_cache: "f16".to_owned(),
    });
    let encoded = receipt.to_json().unwrap();
    assert_eq!(QualityReceipt::from_json(&encoded).unwrap(), receipt);
}

#[test]
fn sha256_helpers_match_known_digest() {
    let expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    assert_eq!(sha256_bytes(b"abc"), expected);

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("data");
    fs::write(&path, b"abc").unwrap();
    assert_eq!(sha256_file(path).unwrap(), expected);
}

#[test]
fn storage_uses_versioned_names_and_appends_index_lines() {
    let directory = tempfile::tempdir().unwrap();
    let quality_path = write_quality_receipt(directory.path(), &quality_receipt()).unwrap();

    assert_eq!(
        quality_path.file_name().unwrap(),
        "2026-08-21T13:00:00Z-quality-6ba7b810.json"
    );
    let index = fs::read_to_string(directory.path().join("INDEX.md")).unwrap();
    assert!(index.contains("| 2026-08-21 | quality |"));
    assert!(index.contains("0.010000 mean KLD nats"));
}

#[test]
fn storage_normalizes_created_offset_to_utc() {
    let directory = tempfile::tempdir().unwrap();
    let mut receipt = quality_receipt();
    receipt.created_utc = "2026-08-21T15:00:00.000010+02:00".parse().unwrap();
    let path = write_quality_receipt(directory.path(), &receipt).unwrap();
    assert_eq!(
        path.file_name().unwrap(),
        "2026-08-21T13:00:00Z-quality-6ba7b810.json"
    );
    let bytes = fs::read(path).unwrap();
    assert!(String::from_utf8(bytes)
        .unwrap()
        .contains("\"created_utc\": \"2026-08-21T13:00:00.000010Z\""));
}

#[test]
fn quality_validation_enforces_kld_definition() {
    let mut receipt = quality_receipt();
    receipt.metrics.as_mut().unwrap().kld.definition = "a different definition".to_owned();
    assert!(receipt.validate().is_err());
}
