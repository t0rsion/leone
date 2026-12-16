use super::*;
use crate::{CpuBackend, MemoryBudget, MemoryError};
use leone_gguf::{MetadataArray, MetadataValue};
use sha2::{Digest, Sha256};

#[test]
fn classifies_canonical_gguf_tensor_names() {
    let cases = [
        ("token_embd.weight", TensorClass::Embed),
        ("position_embd.weight", TensorClass::Embed),
        ("output.weight", TensorClass::Head),
        ("blk.0.attn_q.weight", TensorClass::Attn),
        ("blk.0.attn_kv_b.weight", TensorClass::Attn),
        ("blk.0.ffn_down.weight", TensorClass::Ffn),
        ("kv.layer.0", TensorClass::Kv),
        ("cache_k.layer.0", TensorClass::Kv),
        ("blk.0.ssm_a", TensorClass::Other),
    ];
    for (name, expected) in cases {
        assert_eq!(TensorClass::from_gguf_name(name), expected, "{name}");
    }
}

#[test]
fn runtime_architecture_names_are_exact() {
    for name in ["qwen3", "qwen35", "llama", "llama2", "llama3"] {
        assert!(ModelArchitecture::from_gguf(name).is_ok(), "{name}");
    }
    for name in [
        "llama4",
        "llama-malformed",
        "qwen3moe",
        "qwen3vl",
        "qwen3next",
    ] {
        assert!(
            matches!(
                ModelArchitecture::from_gguf(name),
                Err(ModelLoadError::UnsupportedArchitecture(_))
            ),
            "{name}"
        );
    }
}

use crate::test_support::cpu_fixture as cpu_fixture_support;

#[test]
fn verified_model_identity_follows_the_uploaded_fixture() {
    let bytes = cpu_fixture_support::bytes();
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("leone-verified-model-{unique}.gguf"));
    std::fs::write(&path, &bytes).unwrap();
    let ordinary = LoadedModel::load(&mut CpuBackend::new(), &path).unwrap();
    assert!(ordinary.verified_artifact_identity().is_none());
    let verified = LoadedModel::load_verified_with_host_staging(
        &mut CpuBackend::new(),
        &path,
        &HostStaging::unlimited(),
    )
    .unwrap();
    let identity = verified.verified_artifact_identity().unwrap();
    assert_eq!(
        identity.artifact_sha256(),
        <[u8; 32]>::from(Sha256::digest(&bytes))
    );
    assert_eq!(identity.file_bytes(), bytes.len() as u64);
    drop(verified);
    drop(ordinary);
    std::fs::remove_file(path).unwrap();
}

fn hybrid_stop_metadata(types: [i32; 3], eos: u32) -> BTreeMap<String, MetadataValue> {
    BTreeMap::from([
        (
            "tokenizer.ggml.model".to_owned(),
            MetadataValue::String("gpt2".to_owned()),
        ),
        (
            "tokenizer.ggml.pre".to_owned(),
            MetadataValue::String("qwen35".to_owned()),
        ),
        (
            "tokenizer.ggml.tokens".to_owned(),
            MetadataValue::Array(MetadataArray::String(vec![
                "a".to_owned(),
                "<|endoftext|>".to_owned(),
                "<|im_end|>".to_owned(),
            ])),
        ),
        (
            "tokenizer.ggml.token_type".to_owned(),
            MetadataValue::Array(MetadataArray::Int32(types.to_vec())),
        ),
        (
            "tokenizer.ggml.merges".to_owned(),
            MetadataValue::Array(MetadataArray::String(Vec::new())),
        ),
        (
            "tokenizer.ggml.eos_token_id".to_owned(),
            MetadataValue::Uint32(eos),
        ),
    ])
}

#[test]
fn hybrid_stops_follow_checked_control_tokens() {
    let metadata = hybrid_stop_metadata([1, 3, 3], 2);
    let tokenizer = Tokenizer::from_metadata(&metadata).unwrap();
    let stops = StopTokenSet::from_qwen35_tokenizer(&tokenizer, 3).unwrap();
    assert_eq!(stops, StopTokenSet::Pair([2, 1]));
    assert!(stops.contains(2));
    assert!(stops.contains(1));
    assert!(!stops.contains(0));
    assert!(matches!(
        StopTokenSet::from_qwen35_tokenizer(&tokenizer, 4),
        Err(ModelLoadError::DimensionRelation { .. })
    ));
}

#[test]
fn hybrid_stops_reject_wrong_type_and_eos() {
    let wrong_type = Tokenizer::from_metadata(&hybrid_stop_metadata([1, 1, 3], 2)).unwrap();
    assert!(matches!(
        StopTokenSet::from_qwen35_tokenizer(&wrong_type, 3),
        Err(ModelLoadError::StopTokenType {
            token: "<|endoftext|>",
            actual: TokenType::Normal
        })
    ));
    let wrong_eos = Tokenizer::from_metadata(&hybrid_stop_metadata([1, 3, 3], 1)).unwrap();
    assert!(matches!(
        StopTokenSet::from_qwen35_tokenizer(&wrong_eos, 3),
        Err(ModelLoadError::StopTokenEos {
            actual: Some(1),
            expected: 2
        })
    ));
}

#[test]
fn q8_zero_gguf_type_maps_to_model_weight_storage() {
    let format = quant_format(GgmlType::Q8_0, "blk.0.attn_qkv.weight").unwrap();
    assert_eq!(format, QuantFormat::Q8Zero);
    assert_eq!(format.storage(), crate::BufferStorage::Q8Zero);
}

#[test]
fn loaded_tensor_set_holds_exact_marker_storage() {
    let staging = HostStaging::new(MemoryBudget::limited(1).unwrap());
    let loaded = LoadedTensorSet::new(1, &staging).unwrap();
    let snapshot = staging.snapshot();
    assert_eq!(snapshot.live_bytes, 1);
    assert_eq!(snapshot.reserved_bytes, 0);
    drop(loaded);
    assert_eq!(staging.snapshot().live_bytes, 0);
}

#[test]
fn loaded_tensor_set_denial_precedes_marker_storage() {
    let staging = HostStaging::new(MemoryBudget::limited(1).unwrap());
    assert!(matches!(
        LoadedTensorSet::new(2, &staging),
        Err(ModelLoadError::Backend(BackendError::Memory(
            MemoryError::BudgetExceeded { .. }
        )))
    ));
    assert_eq!(staging.snapshot().reserved_bytes, 0);
    assert_eq!(staging.snapshot().live_bytes, 0);
}

#[test]
fn staged_vector_releases_storage_after_values_drop() {
    let staging = HostStaging::new(MemoryBudget::limited(8).unwrap());
    let reservation = staging.reserve(8).unwrap();
    let values = vec![0_u8; 8];
    let staged = StagedVec {
        values,
        _allocation: Some(reservation.commit().unwrap()),
    };
    assert_eq!(staging.snapshot().live_bytes, 8);
    drop(staged);
    assert_eq!(staging.snapshot().live_bytes, 0);
}
