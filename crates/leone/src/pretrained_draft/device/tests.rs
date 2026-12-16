use super::fixtures::{checkpoint, config, fixture, fixture_bytes, limits, load, raw};
use super::memory::{DraftMemoryPlan, DraftPolicy};
use super::weights::{self, DeviceWeights, Matrix};
use super::DeviceDraftError;
use crate::pretrained_draft::DraftError;
use crate::{
    Backend, BufferStorage, CpuBackend, CpuBuffer, HostStaging, MemoryBudget, MemoryClass,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::Cursor;
use std::num::NonZeroUsize;

#[test]
fn bf16_oracle_artifacts_match_the_frozen_manifest() {
    let manifest: Value = serde_json::from_slice(include_bytes!(
        "../../../../../research/oracle/fixtures/dflash-bf16-manifest.json"
    ))
    .unwrap();
    assert_eq!(manifest["status"], "executed");
    assert_eq!(manifest["quality"], "unverified");
    for entry in manifest["fixtures"].as_array().unwrap() {
        let bytes: &[u8] = match entry["file"].as_str().unwrap() {
            "dflash_full_bf16.json" => fixture_bytes("full"),
            "dflash_mixed_bf16.json" => fixture_bytes("mixed"),
            "dflash2_bf16.json" => fixture_bytes("second"),
            "dflash_bf16_components.json" => include_bytes!(
                "../../../../../research/oracle/fixtures/dflash_bf16_components.json"
            ),
            _ => panic!("unknown frozen fixture"),
        };
        assert_eq!(format!("{:x}", Sha256::digest(bytes)), entry["sha256"]);
        assert_eq!(bytes.len(), entry["bytes"].as_u64().unwrap() as usize);
    }
    let source = include_bytes!("../../../../../research/oracle/fixtures/dflash-manifest.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(source)),
        manifest["source_manifest_sha256"]
    );
    assert_script_hashes(&manifest);
}

fn assert_script_hashes(manifest: &Value) {
    let scripts: [(&str, &[u8]); 5] = [
        (
            "generate_dflash_bf16.py",
            include_bytes!("../../../../../research/oracle/generate_dflash_bf16.py"),
        ),
        (
            "dflash_cases.py",
            include_bytes!("../../../../../research/oracle/dflash_cases.py"),
        ),
        (
            "dflash_source.py",
            include_bytes!("../../../../../research/oracle/dflash_source.py"),
        ),
        (
            "test_dflash_feature_ingest.py",
            include_bytes!("../../../../../research/oracle/test_dflash_feature_ingest.py"),
        ),
        (
            "dflash_bf16_traces.py",
            include_bytes!("../../../../../research/oracle/dflash_bf16_traces.py"),
        ),
    ];
    for (name, bytes) in scripts {
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            manifest["scripts"][name]
        );
    }
}

fn nonzero(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

#[test]
fn native_loader_keeps_source_bf16_and_charges_resident_weights() {
    for kind in ["full", "mixed", "second"] {
        let fixture = fixture(kind);
        let config = config(&fixture);
        let mut backend = CpuBackend::default();
        let staging = HostStaging::unlimited();
        let loaded = load(&mut backend, &staging, &fixture);
        assert_weights(&mut backend, &loaded, &fixture);
        assert_eq!(
            backend
                .memory_accounting()
                .class(MemoryClass::ModelWeight)
                .live_bytes,
            super::memory::weight_bytes(&config).unwrap().1 as u64
        );
        assert_eq!(
            staging.snapshot().live_bytes,
            DeviceWeights::<CpuBuffer>::metadata_bytes(config.dimensions().layers).unwrap() as u64
        );
        drop(loaded);
        assert_eq!(backend.memory_accounting().live_bytes, 0);
        assert_eq!(staging.snapshot().live_bytes, 0);
    }
}

fn assert_matrix(backend: &mut CpuBackend, matrix: &Matrix<CpuBuffer>, tensor: &Value) {
    let snapshot = backend.download_buffer(&matrix.buffer).unwrap();
    assert_eq!(snapshot.layout().storage(), BufferStorage::BF16);
    assert_eq!(snapshot.bytes(), raw(tensor));
    let shape = matrix.projection(3).unwrap();
    assert_eq!(shape.batch_rows(), 3);
    assert_eq!(
        shape.matrix().rows(),
        tensor["shape"][0].as_u64().unwrap() as usize
    );
}

fn assert_norm(backend: &mut CpuBackend, buffer: &CpuBuffer, tensor: &Value) {
    let snapshot = backend.download_buffer(buffer).unwrap();
    assert_eq!(snapshot.layout().storage(), BufferStorage::F32);
    let expected = raw(tensor)
        .chunks_exact(2)
        .flat_map(|pair| (u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16).to_le_bytes())
        .collect::<Vec<_>>();
    assert_eq!(snapshot.bytes(), expected);
}

fn assert_weights(backend: &mut CpuBackend, loaded: &DeviceWeights<CpuBuffer>, fixture: &Value) {
    let tensors = &fixture["weights"];
    assert_matrix(backend, &loaded.feature_projection, &tensors["fc.weight"]);
    assert_norm(
        backend,
        &loaded.feature_norm,
        &tensors["hidden_norm.weight"],
    );
    assert_norm(backend, &loaded.output_norm, &tensors["norm.weight"]);
    for (index, layer) in loaded.layers.iter().enumerate() {
        assert_layer(backend, layer, tensors, index);
    }
    if let Some(selector) = &loaded.selector {
        assert_matrix(
            backend,
            &selector.projection,
            &tensors["candidate_selector.hidden_projection.weight"],
        );
        assert_matrix(
            backend,
            &selector.predecessor,
            &tensors["candidate_selector.predecessor_codebook"],
        );
        assert_matrix(
            backend,
            &selector.successor,
            &tensors["candidate_selector.successor_codebook"],
        );
    }
}

fn assert_layer(
    backend: &mut CpuBackend,
    layer: &super::weights::LayerWeights<CpuBuffer>,
    tensors: &Value,
    index: usize,
) {
    let prefix = format!("layers.{index}");
    for (suffix, matrix) in [
        ("self_attn.q_proj", &layer.attention.query),
        ("self_attn.k_proj", &layer.attention.key),
        ("self_attn.v_proj", &layer.attention.value),
        ("self_attn.o_proj", &layer.attention.output),
        ("mlp.gate_proj", &layer.feed_forward.gate),
        ("mlp.up_proj", &layer.feed_forward.up),
        ("mlp.down_proj", &layer.feed_forward.down),
    ] {
        assert_matrix(
            backend,
            matrix,
            &tensors[format!("{prefix}.{suffix}.weight")],
        );
    }
    for (suffix, norm) in [
        ("self_attn.q_norm", &layer.attention.query_norm),
        ("self_attn.k_norm", &layer.attention.key_norm),
        ("input_layernorm", &layer.input_norm),
        ("post_attention_layernorm", &layer.post_attention_norm),
    ] {
        assert_norm(backend, norm, &tensors[format!("{prefix}.{suffix}.weight")]);
    }
    assert_convolution(backend, layer, tensors, &prefix);
}

fn assert_convolution(
    backend: &mut CpuBackend,
    layer: &super::weights::LayerWeights<CpuBuffer>,
    tensors: &Value,
    prefix: &str,
) {
    if let Some(convolutions) = &layer.convolution {
        for (name, convolution) in ["attention_conv", "mlp_conv"].into_iter().zip(convolutions) {
            let base = backend.download_buffer(&convolution.base).unwrap();
            assert_eq!(base.layout().storage(), BufferStorage::BF16);
            assert_eq!(
                base.bytes(),
                raw(&tensors[format!("{prefix}.{name}.base_kernel")])
            );
            assert_matrix(
                backend,
                &convolution.projection,
                &tensors[format!("{prefix}.{name}.kernel_projection.weight")],
            );
        }
    }
}

#[test]
fn native_loader_rejects_weight_bound_before_header_read() {
    let config = config(&fixture("full"));
    let mut bounds = limits(&config);
    bounds.resident_weight_bytes = nonzero(bounds.resident_weight_bytes.get() - 1);
    let result = weights::load(
        &mut CpuBackend::default(),
        &config,
        &mut Cursor::new([]),
        bounds,
        [0; 32],
        &HostStaging::unlimited(),
    );
    assert!(matches!(
        result,
        Err(DeviceDraftError::Draft(DraftError::WeightBudget))
    ));
}

#[test]
fn norm_upload_peak_includes_backend_fp32_staging() {
    let mut value = fixture("full");
    let shape = &mut value["config"];
    for (key, number) in [
        ("hidden_size", 2),
        ("intermediate_size", 1),
        ("num_hidden_layers", 1),
        ("num_target_layers", 1),
        ("num_attention_heads", 1),
        ("num_key_value_heads", 1),
        ("head_dim", 2),
    ] {
        shape[key] = json!(number);
    }
    shape["layer_types"] = json!(["full_attention"]);
    shape["dflash_config"]["target_layer_ids"] = json!([0]);
    let config = config(&value);
    let policy = DraftPolicy::new(&config, nonzero(8), nonzero(1), nonzero(1)).unwrap();
    assert_eq!(
        DraftMemoryPlan::new(&config, policy).unwrap().upload_peak,
        20
    );
}

#[test]
fn native_loader_releases_every_allocation_after_digest_or_budget_failure() {
    let fixture = fixture("second");
    let config = config(&fixture);
    let bytes = checkpoint(&fixture);
    for correct_digest in [true, false] {
        let mut backend = CpuBackend::default();
        let target_bytes = [1.0_f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        let target = backend
            .upload(crate::BufferLayout::f32(4).unwrap(), &target_bytes)
            .unwrap();
        let target_resident = backend.memory_accounting().live_bytes;
        let staging = HostStaging::unlimited();
        let digest = if correct_digest {
            backend
                .set_memory_budget(MemoryBudget::limited(64).unwrap())
                .unwrap();
            Sha256::digest(&bytes).into()
        } else {
            [0; 32]
        };
        let result = weights::load(
            &mut backend,
            &config,
            &mut Cursor::new(&bytes),
            limits(&config),
            digest,
            &staging,
        );
        assert!(result.is_err());
        assert_eq!(backend.memory_accounting().live_bytes, target_resident);
        assert_eq!(
            backend.download_buffer(&target).unwrap().bytes(),
            target_bytes
        );
        assert_eq!(staging.snapshot().live_bytes, 0);
        assert_eq!(staging.snapshot().reserved_bytes, 0);
    }
}

#[test]
fn native_loader_charges_header_before_parsing_or_uploading() {
    let fixture = fixture("full");
    let config = config(&fixture);
    let mut backend = CpuBackend::default();
    let staging = HostStaging::new(MemoryBudget::limited(1).unwrap());
    let result = weights::load(
        &mut backend,
        &config,
        &mut Cursor::new(checkpoint(&fixture)),
        limits(&config),
        [0; 32],
        &staging,
    );
    assert!(matches!(result, Err(DeviceDraftError::Memory(_))));
    assert_eq!(backend.memory_accounting().peak_live_bytes, 0);
    assert_eq!(staging.snapshot().live_bytes, 0);
}

#[test]
fn admission_counts_full_and_sliding_features_and_rejects_implicit_width_changes() {
    for kind in ["full", "mixed", "second"] {
        let config = config(&fixture(kind));
        let policy = DraftPolicy::new(&config, nonzero(32), nonzero(7), nonzero(4)).unwrap();
        let plan = DraftMemoryPlan::new(&config, policy).unwrap();
        let dims = config.dimensions();
        let rows = config
            .attention()
            .iter()
            .map(|mode| policy.feature_capacity(*mode).unwrap())
            .sum::<usize>();
        assert_eq!(
            plan.committed_features,
            rows * 2 * dims.kv_heads * dims.head_dim * 4
        );
        assert_eq!(
            plan.candidate_features,
            dims.layers * 7 * 2 * dims.kv_heads * dims.head_dim * 4
        );
        assert!(plan.resident_weights > plan.source_weights);
        assert!(plan.upload_peak > 0);
        assert!(plan.host_load_peak::<CpuBuffer>(&config, 8192).unwrap() > plan.upload_peak);
        assert_eq!(
            plan.combined_bytes(13, 17, 19).unwrap(),
            plan.resident_bytes().unwrap() + 49
        );
        assert!(policy.block(30, nonzero(3)).is_err());
        assert!(policy.block(0, nonzero(5)).is_err());
        policy.block(30, nonzero(2)).unwrap();
        assert!(DraftPolicy::new(&config, nonzero(32), nonzero(7), nonzero(9)).is_err());
    }
}
