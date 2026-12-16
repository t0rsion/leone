use super::fixture::{self, Fixture};
use half::bf16;
use leone::pretrained_draft::reference::CpuDraftModel;
use leone::pretrained_draft::{DraftConfig, DraftError, DraftLoadLimits, DraftWeights};
use serde_json::{json, Value};
use std::io::Cursor;

fn checkpoint(fixture: &Fixture, dtype: &str) -> (Value, Vec<u8>) {
    let mut metadata = serde_json::Map::new();
    let mut bytes = Vec::new();
    for (name, tensor) in &fixture.weights {
        let start = bytes.len();
        for &value in &tensor.values {
            if dtype == "BF16" {
                bytes.extend_from_slice(&bf16::from_f32(value).to_bits().to_le_bytes());
            } else {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        metadata.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": tensor.shape, "data_offsets": [start, bytes.len()]}),
        );
    }
    (Value::Object(metadata), bytes)
}

fn serialize(metadata: &Value, data: &[u8]) -> Vec<u8> {
    let header = serde_json::to_vec(metadata).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend_from_slice(data);
    bytes
}

fn limits() -> DraftLoadLimits {
    DraftLoadLimits {
        max_header_bytes: 1 << 20,
        max_decoded_bytes: 1 << 20,
    }
}

#[test]
fn f32_and_bf16_checkpoints_preserve_complete_draft_outputs() {
    for dtype in ["F32", "BF16"] {
        let mut fixture = Fixture::read("dflash2");
        let (metadata, payload) = checkpoint(&fixture, dtype);
        if dtype == "BF16" {
            for tensor in fixture.weights.values_mut() {
                for value in &mut tensor.values {
                    *value = bf16::from_f32(*value).to_f32();
                }
            }
        }
        let config = fixture.config();
        let weights = DraftWeights::load(
            &config,
            &mut Cursor::new(serialize(&metadata, &payload)),
            limits(),
        )
        .unwrap();
        let loaded = CpuDraftModel::new(config, weights).unwrap();
        compare_loaded(&fixture, &loaded);
    }
}

fn compare_loaded(fixture: &Fixture, loaded: &CpuDraftModel) {
    let direct = fixture.model();
    let call = &fixture.calls[0];
    let features = call.features(loaded.config());
    let mut outputs = Vec::new();
    for model in [&direct, loaded] {
        let cache = model.cache(fixture::nonzero(128)).unwrap();
        let round = model
            .forward(&cache, &features, fixture.input(call, model.config()))
            .unwrap();
        outputs.push(round.logits().to_vec());
    }
    assert_eq!(outputs[0], outputs[1]);
}

#[test]
fn loading_rejects_a_decoded_weight_budget_before_payload_reads() {
    let fixture = Fixture::read("dflash2");
    let (metadata, payload) = checkpoint(&fixture, "BF16");
    let mut bounds = limits();
    bounds.max_decoded_bytes = payload.len() * 2 - 1;
    let result = DraftWeights::load(
        &fixture.config(),
        &mut Cursor::new(serialize(&metadata, &payload)),
        bounds,
    );
    assert!(matches!(result, Err(DraftError::WeightBudget)));
}

#[test]
fn loading_rejects_large_layouts_before_reading_the_checkpoint() {
    let mut config = Fixture::read("dflash_full").config;
    config["num_hidden_layers"] = json!(1024);
    config["layer_types"] = json!(vec!["full_attention"; 1024]);
    let config = DraftConfig::from_json(&serde_json::to_vec(&config).unwrap()).unwrap();
    let bounds = DraftLoadLimits {
        max_header_bytes: 16,
        max_decoded_bytes: 1,
    };
    let result = DraftWeights::load(&config, &mut Cursor::new(Vec::<u8>::new()), bounds);
    assert!(matches!(result, Err(DraftError::WeightBudget)));
}

#[test]
fn loading_rejects_missing_extra_or_misshaped_tensors() {
    let fixture = Fixture::read("dflash_full");
    let (original, payload) = checkpoint(&fixture, "F32");
    let mut missing = original.clone();
    missing.as_object_mut().unwrap().remove("fc.weight");
    let mut extra = original.clone();
    extra["lm_head.weight"] = original["fc.weight"].clone();
    let mut wrong_shape = original.clone();
    wrong_shape["fc.weight"]["shape"] = json!([1, 1]);
    for metadata in [missing, extra, wrong_shape] {
        assert!(DraftWeights::load(
            &fixture.config(),
            &mut Cursor::new(serialize(&metadata, &payload)),
            limits()
        )
        .is_err());
    }
}

#[test]
fn loading_rejects_invalid_payload_spans_and_nonfinite_weights() {
    let fixture = Fixture::read("dflash2");
    let (metadata, payload) = checkpoint(&fixture, "F32");
    let mut overlap = metadata.clone();
    overlap["fc.weight"]["data_offsets"] =
        json!([0, fixture.weights["fc.weight"].values.len() * 4]);
    assert!(DraftWeights::load(
        &fixture.config(),
        &mut Cursor::new(serialize(&overlap, &payload)),
        limits()
    )
    .is_err());
    let mut nonfinite = payload.clone();
    nonfinite[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let mut trailing = payload.clone();
    trailing.push(0);
    for data in [&nonfinite[..], &trailing[..], &payload[..payload.len() - 1]] {
        assert!(DraftWeights::load(
            &fixture.config(),
            &mut Cursor::new(serialize(&metadata, data)),
            limits()
        )
        .is_err());
    }
}

#[test]
fn loading_rejects_duplicate_names_and_excess_header_lengths() {
    let fixture = Fixture::read("dflash_full");
    let entry = r#""norm.weight":{"dtype":"F32","shape":[8],"data_offsets":[0,32]}"#;
    let header = format!("{{{entry},{entry}}}");
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.bytes());
    assert!(DraftWeights::load(&fixture.config(), &mut Cursor::new(bytes), limits()).is_err());
    assert!(DraftWeights::load(
        &fixture.config(),
        &mut Cursor::new(u64::MAX.to_le_bytes()),
        limits()
    )
    .is_err());
}

#[test]
fn numeric_defaults_reject_explicit_null_at_either_config_level() {
    let original = Fixture::read("dflash_full").config;
    for field in ["block_size", "input_embedding_scale", "output_multiplier"] {
        for nested in [false, true] {
            let mut config = original.clone();
            let scope = if nested {
                &mut config["dflash_config"]
            } else {
                &mut config
            };
            scope[field] = Value::Null;
            assert!(DraftConfig::from_json(&serde_json::to_vec(&config).unwrap()).is_err());
        }
    }
}

#[test]
fn source_nullable_fields_keep_their_declared_defaults() {
    let mut config = Fixture::read("dflash_full").config;
    for field in [
        "rope_scaling",
        "is_causal",
        "sliding_window",
        "final_logit_softcapping",
    ] {
        config[field] = Value::Null;
    }
    config["dflash_config"]["final_logit_softcapping"] = Value::Null;
    DraftConfig::from_json(&serde_json::to_vec(&config).unwrap()).unwrap();
}
