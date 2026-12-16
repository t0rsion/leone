use super::weights::{self, DeviceLoadLimits, DeviceWeights};
use crate::pretrained_draft::DraftConfig;
use crate::{Backend, HostStaging};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::Cursor;
use std::num::NonZeroUsize;

pub(super) fn fixture(kind: &str) -> Value {
    serde_json::from_slice(fixture_bytes(kind)).unwrap()
}

pub(super) fn fixture_bytes(kind: &str) -> &'static [u8] {
    match kind {
        "full" => include_bytes!("../../../../../research/oracle/fixtures/dflash_full_bf16.json"),
        "mixed" => include_bytes!("../../../../../research/oracle/fixtures/dflash_mixed_bf16.json"),
        "second" => include_bytes!("../../../../../research/oracle/fixtures/dflash2_bf16.json"),
        _ => panic!("unknown frozen fixture"),
    }
}

pub(super) fn config(fixture: &Value) -> DraftConfig {
    DraftConfig::from_json(&serde_json::to_vec(&fixture["config"]).unwrap()).unwrap()
}

pub(super) fn identity(fixture: &Value) -> super::DraftFeatureIdentity {
    super::DraftFeatureIdentity {
        checkpoint_sha256: Sha256::digest(checkpoint(fixture)).into(),
        config_sha256: Sha256::digest(serde_json::to_vec(&fixture["config"]).unwrap()).into(),
    }
}

pub(super) fn raw(tensor: &Value) -> Vec<u8> {
    tensor["bf16_le_hex"]
        .as_str()
        .unwrap()
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

pub(super) fn checkpoint(fixture: &Value) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, tensor) in fixture["weights"].as_object().unwrap() {
        let start = payload.len();
        payload.extend(raw(tensor));
        header.insert(
            name.clone(),
            json!({
                "dtype": "BF16", "shape": tensor["shape"], "data_offsets": [start, payload.len()]
            }),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut result = (header.len() as u64).to_le_bytes().to_vec();
    result.extend(header);
    result.extend(payload);
    result
}

pub(super) fn limits(config: &DraftConfig) -> DeviceLoadLimits {
    DeviceLoadLimits {
        header_bytes: NonZeroUsize::new(1 << 20).unwrap(),
        resident_weight_bytes: NonZeroUsize::new(super::memory::weight_bytes(config).unwrap().1)
            .unwrap(),
    }
}

pub(super) fn load<B: Backend>(
    backend: &mut B,
    staging: &HostStaging,
    fixture: &Value,
) -> DeviceWeights<B::Buffer> {
    let config = config(fixture);
    let bytes = checkpoint(fixture);
    let digest = Sha256::digest(&bytes).into();
    weights::load(
        backend,
        &config,
        &mut Cursor::new(bytes),
        limits(&config),
        digest,
        staging,
    )
    .unwrap()
}
