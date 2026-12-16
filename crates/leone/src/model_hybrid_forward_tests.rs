use super::rows::{
    forward_rows, verify_rows, verify_rows_capture, HybridFeatureCapture, RowPlan, RowWorkspace,
};
use super::*;
use crate::backend::LogitRows;
use crate::hybrid_sequence::{HybridSequence, HybridStateError};
use crate::model::{
    hybrid::load_layers, load_f32, load_quant, validate_unexpected_tensors, HybridModelConfig,
    LayerSet, LoadedTensorSet, QuantWeight,
};
use crate::model::{ModelWeights, OutputWeight};
use crate::HostStaging;
use crate::{Backend, BackendError};
use crate::{BufferLayout, MemoryClass};
use crate::{CpuBackend, KvCacheDtype};
use leone_gguf::Gguf;
use serde_json::Value;
use std::num::NonZeroUsize;

fn fixture_bytes() -> Vec<u8> {
    include_str!("../../../research/oracle/fixtures/qwen35-four-layer-gguf.hex")
        .trim()
        .as_bytes()
        .chunks_exact(2)
        .map(|digits| u8::from_str_radix(std::str::from_utf8(digits).unwrap(), 16).unwrap())
        .collect()
}

pub(crate) fn with_fixture(action: impl FnOnce(&Gguf)) {
    with_fixture_bytes(&fixture_bytes(), action);
}

/// Runs `action` on the fixture with its `qwen35.context_length` set to `tokens`.
pub(crate) fn with_context_fixture(tokens: u32, action: impl FnOnce(&Gguf)) {
    let mut bytes = fixture_bytes();
    let key = b"qwen35.context_length\x04\x00\x00\x00";
    let offset = bytes
        .windows(key.len())
        .position(|window| window == key)
        .expect("the fixture stores a u32 context length")
        + key.len();
    bytes[offset..offset + 4].copy_from_slice(&tokens.to_le_bytes());
    with_fixture_bytes(&bytes, action);
}

fn with_fixture_bytes(bytes: &[u8], action: impl FnOnce(&Gguf)) {
    let path = std::env::temp_dir().join(format!(
        "leone-hybrid-forward-{}-{}.gguf",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&path, bytes).unwrap();
    let gguf = Gguf::open(&path).unwrap();
    action(&gguf);
    drop(gguf);
    std::fs::remove_file(path).unwrap();
}

fn quant_weight(
    backend: &mut CpuBackend,
    gguf: &Gguf,
    loaded: &mut LoadedTensorSet,
    staging: &HostStaging,
    name: &str,
    rows: usize,
    columns: usize,
) -> QuantWeight<CpuBackend> {
    load_quant(backend, gguf, name, rows, columns, loaded, staging).unwrap()
}

pub(crate) fn fixture_model(
    backend: &mut CpuBackend,
    gguf: &Gguf,
    staging: &HostStaging,
) -> ModelWeights<CpuBackend> {
    let source = Qwen35Config::from_metadata(gguf.metadata()).unwrap();
    source.validate_tensors(gguf.tensors()).unwrap();
    let dimensions = source.dimensions();
    let vocab = usize::try_from(gguf.tensor("token_embd.weight").unwrap().shape[1]).unwrap();
    let mut loaded = LoadedTensorSet::new(gguf.tensors().len(), staging).unwrap();
    let layers = load_layers(backend, gguf, &source, &mut loaded, staging).unwrap();
    let token_embedding = quant_weight(
        backend,
        gguf,
        &mut loaded,
        staging,
        "token_embd.weight",
        vocab,
        dimensions.hidden,
    );
    let output_norm = load_f32(
        backend,
        gguf,
        "output_norm.weight",
        dimensions.hidden,
        &mut loaded,
        staging,
    )
    .unwrap();
    let output = quant_weight(
        backend,
        gguf,
        &mut loaded,
        staging,
        "output.weight",
        vocab,
        dimensions.hidden,
    );
    validate_unexpected_tensors(gguf, &loaded, None).unwrap();
    ModelWeights {
        token_embedding,
        output_norm,
        output: OutputWeight::Separate(output),
        layers: LayerSet::Hybrid {
            config: HybridModelConfig::new(source, staging).unwrap(),
            layers,
        },
    }
}

fn oracle() -> Value {
    serde_json::from_str(include_str!(
        "../../../research/oracle/fixtures/qwen35-four-layer-oracle.json"
    ))
    .unwrap()
}

fn assert_oracle_values(actual: &[f32], expected: &Value, tolerance: &Value) {
    let values: Vec<f64> = expected["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect();
    assert_values(actual, &values, tolerance);
}

fn assert_values(actual: &[f32], expected: &[f64], tolerance: &Value) {
    assert_eq!(actual.len(), expected.len());
    let absolute = tolerance["absolute"].as_f64().unwrap();
    let relative = tolerance["relative"].as_f64().unwrap();
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(actual) - expected).abs();
        assert!(
            error <= absolute + relative * expected.abs(),
            "oracle element {index}: actual {actual}, expected {expected}, error {error}"
        );
    }
}

fn read_values(backend: &mut CpuBackend, buffer: &crate::CpuBuffer, count: usize) -> Vec<f32> {
    let mut values = vec![0.0_f32; count];
    backend.read_f32(buffer, &mut values).unwrap();
    values
}

fn assert_logits(
    backend: &mut CpuBackend,
    logits: &crate::CpuBuffer,
    frame: &Value,
    tolerance: &Value,
) {
    let actual = read_values(
        backend,
        logits,
        frame["logits"]["values"].as_array().unwrap().len(),
    );
    assert_oracle_values(&actual, &frame["logits"], tolerance);
}

fn tiled_history(expected: &Value) -> Vec<f64> {
    let grouped: Vec<f64> = expected["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect();
    let mut tiled = grouped.clone();
    for grouped_head in 0..4 {
        let tiled_head = (grouped_head % 2) * 2 + grouped_head / 2;
        let from = (32 + grouped_head * 8) * 4;
        let to = (32 + tiled_head * 8) * 4;
        tiled[to..to + 32].copy_from_slice(&grouped[from..from + 32]);
    }
    tiled
}

fn assert_recurrent_states(
    backend: &mut CpuBackend,
    sequence: &HybridSequence<CpuBackend>,
    frame: &Value,
    tolerance: &Value,
) {
    for index in 0..3 {
        let layout = sequence.slab().layout();
        let values = read_values(backend, sequence.slab().buffer(), layout.elements());
        let expected = &frame["states"][index];
        let matrix = &values[layout.matrix_offset(index).unwrap()..][..256];
        assert_oracle_values(matrix, &expected["matrix"], tolerance);
        let history = &values[layout.window_offset(index).unwrap()..][..256];
        assert_values(history, &tiled_history(&expected["history"]), tolerance);
    }
}

fn assert_attention_state(
    backend: &mut CpuBackend,
    sequence: &HybridSequence<CpuBackend>,
    frame: &Value,
    tolerance: &Value,
) {
    let spans = sequence.attention().read_spans(0).unwrap();
    let expected = &frame["states"][3];
    for (name, key) in [("keys", true), ("values", false)] {
        let mut actual = Vec::new();
        for span in &spans {
            let buffer = if key { span.key() } else { span.value() };
            let values = read_values(backend, buffer, span.capacity_token_count() * 32);
            actual.extend_from_slice(&values[..span.token_count() * 32]);
        }
        assert_oracle_values(&actual, &expected[name], tolerance);
    }
}

#[test]
fn packed_q8_four_layer_text_decode_matches_executed_oracle() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let staging = HostStaging::unlimited();
        let weights = fixture_model(&mut backend, gguf, &staging);
        let (config, _) = weights.hybrid_layers().unwrap();
        let mut sequence = HybridSequence::new(
            &mut backend,
            config.slots(),
            config.attention_shape().unwrap(),
            config.attention_shape().unwrap().max_context(),
            config.recurrent_shape().unwrap(),
            KvCacheDtype::F32,
            staging,
        )
        .unwrap();
        let mut scratch = RowWorkspace::new(
            &mut backend,
            &weights,
            &HostStaging::unlimited(),
            NonZeroUsize::MIN,
            LogitRows::All,
        )
        .unwrap();
        let oracle = oracle();
        let tokens = oracle["tokens"].as_array().unwrap();
        let frames = oracle["decode"].as_array().unwrap();
        for (token, frame) in tokens.iter().zip(frames) {
            let token = u32::try_from(token.as_u64().unwrap()).unwrap();
            let logits =
                decode(&mut backend, &weights, &mut sequence, &mut scratch, token).unwrap();
            assert_logits(&mut backend, logits, frame, &oracle["tolerance"]);
            assert_recurrent_states(&mut backend, &sequence, frame, &oracle["tolerance"]);
            assert_attention_state(&mut backend, &sequence, frame, &oracle["tolerance"]);
        }
        assert_eq!(sequence.position(), tokens.len());
    });
}

struct FixtureFeatures {
    selected: [usize; 2],
    buffers: [crate::CpuBuffer; 2],
    rows: usize,
    hidden: usize,
}

impl FixtureFeatures {
    fn new(backend: &mut CpuBackend, rows: usize, hidden: usize) -> Self {
        let layout = BufferLayout::f32(rows * hidden).unwrap();
        Self {
            selected: [1, 3],
            buffers: [
                backend
                    .allocate_classified(layout, MemoryClass::Activation)
                    .unwrap(),
                backend
                    .allocate_classified(layout, MemoryClass::Activation)
                    .unwrap(),
            ],
            rows,
            hidden,
        }
    }
}

impl HybridFeatureCapture<CpuBackend> for FixtureFeatures {
    fn selected_layers(&self) -> &[usize] {
        &self.selected
    }

    fn capture(
        &mut self,
        backend: &mut CpuBackend,
        layer: usize,
        hidden_rows: &crate::CpuBuffer,
    ) -> Result<(), BackendError> {
        let slot = self
            .selected
            .iter()
            .position(|selected| *selected == layer)
            .ok_or(BackendError::operation(
                "capture fixture features",
                "layer is not selected",
            ))?;
        backend.copy_f32_rows(
            hidden_rows,
            &mut self.buffers[slot],
            crate::backend::F32RowCopy::new(
                self.rows,
                self.hidden,
                0,
                self.hidden,
                0,
                self.hidden,
            )?,
        )
    }
}

#[test]
fn packed_q8_four_layer_block_matches_executed_oracle() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let staging = HostStaging::unlimited();
        let weights = fixture_model(&mut backend, gguf, &staging);
        let (config, _) = weights.hybrid_layers().unwrap();
        let mut sequence = HybridSequence::new(
            &mut backend,
            config.slots(),
            config.attention_shape().unwrap(),
            config.attention_shape().unwrap().max_context(),
            config.recurrent_shape().unwrap(),
            KvCacheDtype::F32,
            staging,
        )
        .unwrap();
        let oracle = oracle();
        let tokens: Vec<u32> = oracle["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|token| u32::try_from(token.as_u64().unwrap()).unwrap())
            .collect();
        let width = NonZeroUsize::new(tokens.len()).unwrap();
        let mut scratch = RowWorkspace::new(
            &mut backend,
            &weights,
            &HostStaging::unlimited(),
            width,
            LogitRows::All,
        )
        .unwrap();
        let mut features = FixtureFeatures::new(
            &mut backend,
            tokens.len(),
            config.descriptor().dimensions().hidden,
        );
        verify_rows_capture(
            &mut backend,
            &weights,
            &mut sequence,
            &mut scratch,
            &tokens,
            |_| tokens.len(),
            Some(&mut features),
        )
        .unwrap();
        let vocab = weights.token_embedding.shape.rows();
        let actual = read_values(
            &mut backend,
            scratch.logits(tokens.len()).unwrap().buffer(),
            tokens.len() * vocab,
        );
        for (index, frame) in oracle["decode"].as_array().unwrap().iter().enumerate() {
            assert_oracle_values(
                &actual[index * vocab..(index + 1) * vocab],
                &frame["logits"],
                &oracle["tolerance"],
            );
        }
        let last = oracle["decode"].as_array().unwrap().last().unwrap();
        assert_recurrent_states(&mut backend, &sequence, last, &oracle["tolerance"]);
        assert_attention_state(&mut backend, &sequence, last, &oracle["tolerance"]);
        for (slot, layer) in features.selected.iter().copied().enumerate() {
            let values = read_values(
                &mut backend,
                &features.buffers[slot],
                tokens.len() * features.hidden,
            );
            for (index, frame) in oracle["decode"].as_array().unwrap().iter().enumerate() {
                assert_oracle_values(
                    &values[index * features.hidden..(index + 1) * features.hidden],
                    &frame["layer_outputs"][layer],
                    &oracle["tolerance"],
                );
            }
        }
    });
}

#[test]
fn packed_q8_block_widths_match_scalar_decode_and_next_token() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let staging = HostStaging::unlimited();
        let weights = fixture_model(&mut backend, gguf, &staging);
        let (config, _) = weights.hybrid_layers().unwrap();
        let vocab = weights.token_embedding.shape.rows();
        let tokens = [1, 7, 3, 9, 1, 7, 3, 9, 1];
        let tolerance = oracle()["tolerance"].clone();
        for width in 1..=8 {
            let mut scalar = HybridSequence::new(
                &mut backend,
                config.slots(),
                config.attention_shape().unwrap(),
                config.attention_shape().unwrap().max_context(),
                config.recurrent_shape().unwrap(),
                KvCacheDtype::F32,
                staging.clone(),
            )
            .unwrap();
            let mut blocked = HybridSequence::new(
                &mut backend,
                config.slots(),
                config.attention_shape().unwrap(),
                config.attention_shape().unwrap().max_context(),
                config.recurrent_shape().unwrap(),
                KvCacheDtype::F32,
                staging.clone(),
            )
            .unwrap();
            let mut scalar_scratch = RowWorkspace::new(
                &mut backend,
                &weights,
                &HostStaging::unlimited(),
                NonZeroUsize::MIN,
                LogitRows::All,
            )
            .unwrap();
            let mut expected = Vec::new();
            for &token in &tokens[..width] {
                let logits = decode(
                    &mut backend,
                    &weights,
                    &mut scalar,
                    &mut scalar_scratch,
                    token,
                )
                .unwrap();
                expected.extend(read_values(&mut backend, logits, vocab));
            }
            let rows = NonZeroUsize::new(width).unwrap();
            let mut scratch = RowWorkspace::new(
                &mut backend,
                &weights,
                &HostStaging::unlimited(),
                rows,
                LogitRows::All,
            )
            .unwrap();
            let actual = verify_rows(
                &mut backend,
                &weights,
                &mut blocked,
                &mut scratch,
                &tokens[..width],
                |_| width,
            )
            .map(|_| {
                read_values(
                    &mut backend,
                    scratch.logits(width).unwrap().buffer(),
                    width * vocab,
                )
            })
            .unwrap();
            let expected_f64: Vec<f64> = expected.into_iter().map(f64::from).collect();
            assert_values(&actual, &expected_f64, &tolerance);
            assert_eq!(blocked.position(), width);
            let scalar_next = decode(
                &mut backend,
                &weights,
                &mut scalar,
                &mut scalar_scratch,
                tokens[width],
            )
            .map(|logits| read_values(&mut backend, logits, vocab))
            .unwrap();
            let block_next = decode(
                &mut backend,
                &weights,
                &mut blocked,
                &mut scalar_scratch,
                tokens[width],
            )
            .map(|logits| read_values(&mut backend, logits, vocab))
            .unwrap();
            let expected_f64: Vec<f64> = scalar_next.into_iter().map(f64::from).collect();
            assert_values(&block_next, &expected_f64, &tolerance);
        }
    });
}

fn decode<'a>(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
    sequence: &mut HybridSequence<CpuBackend>,
    work: &'a mut RowWorkspace<CpuBackend>,
    token: u32,
) -> Result<&'a crate::CpuBuffer, HybridStateError> {
    forward_rows(
        backend,
        weights,
        RowPlan::Decode {
            sequences: &mut [sequence],
        },
        work,
        &[token],
    )?;
    Ok(work.logits(1)?.buffer())
}
