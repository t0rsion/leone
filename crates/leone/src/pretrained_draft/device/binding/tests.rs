use super::*;
use crate::model::{LayerSet, StagedVec};
use crate::{BufferLayout, CpuBackend, MemoryBudget, QuantFormat, QuantMatrix, Tokenizer};
use leone_gguf::{MetadataArray, MetadataValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn config_bytes(family: TargetFamily) -> &'static [u8] {
    match family {
        TargetFamily::Qwen3Eight => {
            include_bytes!("../../../../../../research/model_configs/qwen3-8b-dflash-config.json")
        }
        TargetFamily::Qwen35Nine => {
            include_bytes!("../../../../../../research/model_configs/qwen3.5-9b-dflash-config.json")
        }
        TargetFamily::Qwen38TwentySeven => include_bytes!(
            "../../../../../../research/model_configs/qwen3.8-27b-dflash2-config.json"
        ),
    }
}

fn manifest(family: TargetFamily) -> Value {
    let pin = family.published();
    let registered = family
        .registered()
        .unwrap_or_else(|_| TargetFamily::Qwen35Nine.registered().unwrap());
    let provenance = match registered.provenance {
        TargetProvenance::VerifiedConversion => "verified_conversion",
        TargetProvenance::OfficialPublishedArtifact => "official_published_artifact",
    };
    json!({
        "target": {"family": pin.target, "provenance": provenance, "source": {"repository": registered.repository, "revision": registered.revision},
            "artifact_sha256": registered.artifact, "tokenizer_sha256": registered.tokenizer},
        "draft": {"source": {"repository": pin.repository, "revision": pin.revision},
            "checkpoint_sha256": pin.checkpoint, "config_sha256": pin.config}
    })
}

fn observed() -> TargetIdentity {
    TargetIdentity {
        artifact_sha256: decode_sha256(trusted::ARTIFACT_SHA256).unwrap(),
        tokenizer_sha256: decode_sha256(trusted::TOKENIZER_SHA256).unwrap(),
    }
}

fn tokenizer() -> Tokenizer {
    let metadata = BTreeMap::from([
        (
            "tokenizer.ggml.model".into(),
            MetadataValue::String("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".into(),
            MetadataValue::String("qwen2".into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            MetadataValue::Array(MetadataArray::String(vec!["a".into()])),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            MetadataValue::Array(MetadataArray::Int32(vec![1])),
        ),
        (
            "tokenizer.ggml.merges".into(),
            MetadataValue::Array(MetadataArray::String(Vec::new())),
        ),
    ]);
    Tokenizer::from_metadata(&metadata).unwrap()
}

fn target_metadata(backend: &mut CpuBackend, tied: bool) -> LoadedModel<CpuBackend> {
    let draft = DraftConfig::from_json(config_bytes(TargetFamily::Qwen3Eight)).unwrap();
    let dims = draft.dimensions();
    let config = ModelConfig {
        architecture: ModelArchitecture::Qwen3,
        n_layer: dims.target_layers,
        n_head: dims.heads,
        n_head_kv: dims.kv_heads,
        n_embd: dims.hidden,
        n_ff: dims.feed_forward,
        head_dim: dims.head_dim,
        vocab_size: dims.vocabulary,
        context_length: draft.maximum_context(),
        rope_theta: draft.theta,
        rope_frequency_factors: None,
        rms_epsilon: draft.epsilon,
    };
    let mut buffer = || {
        backend
            .upload(BufferLayout::f32(1).unwrap(), &1_f32.to_le_bytes())
            .unwrap()
    };
    // Binding reads checked matrix metadata. These placeholders never reach arithmetic.
    let shape = QuantMatrix::new(dims.vocabulary, dims.hidden, QuantFormat::Q8Zero).unwrap();
    let token_embedding = QuantWeight {
        buffer: buffer(),
        shape,
    };
    let output_norm = buffer();
    let output = if tied {
        OutputWeight::Tied
    } else {
        OutputWeight::Separate(QuantWeight {
            buffer: buffer(),
            shape,
        })
    };
    LoadedModel::from_test_parts(
        config,
        tokenizer(),
        ModelWeights {
            token_embedding,
            output_norm,
            output,
            layers: LayerSet::Dense(StagedVec::empty()),
        },
    )
}

#[test]
fn target_binding_borrows_tied_and_separate_target_weights() {
    let family = TargetFamily::Qwen3Eight;
    for tied in [false, true] {
        let mut backend = CpuBackend::default();
        let target = target_metadata(&mut backend, tied);
        let before = backend.memory_accounting().live_bytes;
        let config = DraftConfig::from_json(config_bytes(family)).unwrap();
        let (embedding, head) = bind_weights(&target.weights, &config).unwrap();
        assert!(std::ptr::eq(embedding, &target.weights.token_embedding));
        let output = match &target.weights.output {
            OutputWeight::Separate(output) => output,
            OutputWeight::Tied => &target.weights.token_embedding,
        };
        assert!(std::ptr::eq(head, output));
        assert_eq!(config.dimensions().hidden, target.config().n_embd);
        assert_eq!(backend.memory_accounting().live_bytes, before);
    }
}

#[test]
fn pairing_requires_artifact_tokenizer_config_and_publisher_pins() {
    let family = TargetFamily::Qwen35Nine;
    let original = manifest(family);
    for pointer in [
        "/target/artifact_sha256",
        "/target/tokenizer_sha256",
        "/draft/config_sha256",
        "/draft/checkpoint_sha256",
        "/draft/source/revision",
        "/target/source/revision",
    ] {
        let mut value = original.clone();
        *value.pointer_mut(pointer).unwrap() = json!("bad");
        let manifest: PairingManifest = serde_json::from_value(value).unwrap();
        assert!(manifest
            .check(observed(), config_bytes(family), &HostStaging::unlimited())
            .is_err());
    }
    let manifest: PairingManifest = serde_json::from_value(original).unwrap();
    let mut wrong_observed = observed();
    wrong_observed.tokenizer_sha256 = [0; 32];
    assert!(manifest
        .check(
            wrong_observed,
            config_bytes(family),
            &HostStaging::unlimited()
        )
        .is_err());
    assert!(manifest
        .check(observed(), b"{}", &HostStaging::unlimited())
        .is_err());
}

#[test]
fn published_pairing_pins_match_the_inspected_checkpoint_manifest() {
    let inspected: Value = serde_json::from_slice(include_bytes!(
        "../../../../../../research/model_configs/dflash-checkpoint-headers.json"
    ))
    .unwrap();
    for (family, key) in [
        (TargetFamily::Qwen3Eight, "qwen3-8b-dflash"),
        (TargetFamily::Qwen35Nine, "qwen3.5-9b-dflash"),
        (TargetFamily::Qwen38TwentySeven, "qwen3.8-27b-dflash2"),
    ] {
        let pin = family.published();
        let recorded = &inspected["checkpoints"][key];
        assert_eq!(pin.checkpoint, recorded["source"]["publisher_sha256"]);
        assert_eq!(pin.config, recorded["config"]["sha256"]);
        assert_eq!(pin.revision, recorded["revision"]);
    }
}

#[test]
fn pairing_parsing_and_retained_config_are_admitted() {
    let family = TargetFamily::Qwen35Nine;
    let manifest: PairingManifest = serde_json::from_value(manifest(family)).unwrap();
    let staging = HostStaging::new(MemoryBudget::limited(1).unwrap());
    assert!(matches!(
        manifest.check(observed(), config_bytes(family), &staging),
        Err(DeviceDraftError::Memory(_))
    ));
    assert_eq!(staging.snapshot().live_bytes, 0);
}

#[test]
fn pairing_rejects_unverified_models_and_unregistered_lineage() {
    let mut backend = CpuBackend::default();
    let target = target_metadata(&mut backend, false);
    let family = TargetFamily::Qwen35Nine;
    let pairing = PairingManifest::registered(family, family.registered().unwrap());
    assert!(PairingManifest::for_verified_target(&target).is_err());
    assert!(pairing
        .bind(
            &target,
            config_bytes(TargetFamily::Qwen35Nine),
            &HostStaging::unlimited()
        )
        .is_err());
    let pairing: PairingManifest =
        serde_json::from_value(manifest(TargetFamily::Qwen38TwentySeven)).unwrap();
    assert!(pairing.check_sources().is_err());
    let mut forged = manifest(TargetFamily::Qwen35Nine);
    forged["target"]["source"]["revision"] = json!("0".repeat(40));
    let pairing: PairingManifest = serde_json::from_value(forged).unwrap();
    assert!(pairing.check_sources().is_err());
}

#[test]
fn official_artifact_pairing_preserves_its_provenance_limit() {
    let family = TargetFamily::Qwen3Eight;
    let registered = family.registered().unwrap();
    let identity = TargetIdentity {
        artifact_sha256: decode_sha256(registered.artifact).unwrap(),
        tokenizer_sha256: decode_sha256(registered.tokenizer).unwrap(),
    };
    let pairing: PairingManifest = serde_json::from_value(manifest(family)).unwrap();
    assert_eq!(
        pairing.target.provenance,
        TargetProvenance::OfficialPublishedArtifact
    );
    pairing
        .check(identity, config_bytes(family), &HostStaging::unlimited())
        .unwrap();
    let mut forged = manifest(family);
    forged["target"]["provenance"] = json!("verified_conversion");
    let forged: PairingManifest = serde_json::from_value(forged).unwrap();
    assert!(forged.check_sources().is_err());
    let record: Value = serde_json::from_slice(include_bytes!(
        "../../../../../../research/model_quality/qwen3-8b-publisher-record.json"
    ))
    .unwrap();
    let target = &record["official_published_target"];
    assert_eq!(registered.repository, target["repository"]);
    assert_eq!(registered.revision, target["revision"]);
    assert_eq!(registered.artifact, target["publisher_lfs_sha256"]);
    assert_eq!(
        registered.tokenizer,
        target["gguf_identity"]["tokenizer_sha256"]
    );
}

#[test]
fn trusted_target_registry_links_the_recorded_conversion() {
    let registry: Value = serde_json::from_slice(include_bytes!(
        "../../../../../../research/model_quality/qwen35-dflash-target.json"
    ))
    .unwrap();
    let conversion =
        include_bytes!("../../../../../../research/model_quality/qwen35-conversion-manifest.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(conversion)),
        registry["conversion_manifest_sha256"]
    );
    assert_eq!(registry["artifact_sha256"], trusted::ARTIFACT_SHA256);
    assert_eq!(registry["tokenizer_sha256"], trusted::TOKENIZER_SHA256);
    assert_eq!(registry["target_revision"], trusted::TARGET_REVISION);
    assert_eq!(registry["target_repository"], trusted::TARGET_REPOSITORY);
    let conversion: Value = serde_json::from_slice(conversion).unwrap();
    assert_eq!(
        registry["artifact_sha256"],
        conversion["subject_model"]["sha256"]
    );
    assert_eq!(
        registry["target_revision"],
        conversion["source"]["revision"]
    );
    assert_eq!(
        registry["target_repository"],
        conversion["source"]["repository"]
    );
    let generator = include_bytes!("../../../../../../scripts/generate-dflash-target-registry.py");
    assert_eq!(
        format!("{:x}", Sha256::digest(generator)),
        registry["generator_sha256"]
    );
}

#[test]
fn published_load_limits_match_pinned_headers_and_resident_weights() {
    let headers: Value = serde_json::from_slice(include_bytes!(
        "../../../../../../research/model_configs/dflash-checkpoint-headers.json"
    ))
    .unwrap();
    for (family, key) in [
        (TargetFamily::Qwen3Eight, "qwen3-8b-dflash"),
        (TargetFamily::Qwen35Nine, "qwen3.5-9b-dflash"),
        (TargetFamily::Qwen38TwentySeven, "qwen3.8-27b-dflash2"),
    ] {
        let config = DraftConfig::from_json(config_bytes(family)).unwrap();
        let limits = family.published().load_limits(&config).unwrap();
        assert_eq!(
            limits.header_bytes.get() as u64,
            headers["checkpoints"][key]["header_requests"][1]["response_bytes"]
                .as_u64()
                .unwrap()
        );
        assert_eq!(
            limits.resident_weight_bytes.get(),
            super::super::memory::weight_bytes(&config).unwrap().1
        );
    }
}
