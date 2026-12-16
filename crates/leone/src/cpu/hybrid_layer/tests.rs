use super::*;
use crate::cpu::draft_ops::buffer;
use crate::{AttentionShape, GatedDeltaShape, RecurrentShape, RecurrentWrite};
use serde::Deserialize;
use std::collections::HashMap;

const RECURRENT: &str =
    include_str!("../../../../../research/oracle/fixtures/qwen35-recurrent.json");
const ATTENTION: &str =
    include_str!("../../../../../research/oracle/fixtures/qwen35-full-attention.json");
const HEAD256: &str = include_str!("../../../../../research/oracle/fixtures/qwen35-head256.json");

#[derive(Deserialize)]
struct Tensor {
    shape: Vec<usize>,
    values: Vec<f32>,
}

#[derive(Deserialize)]
struct Fixture {
    config: Config,
    weights: HashMap<String, Tensor>,
    tolerance: Tolerance,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Tolerance {
    absolute: f32,
    relative: f32,
}

#[derive(Deserialize)]
struct Config {
    hidden_size: usize,
    intermediate_size: usize,
    rms_norm_eps: f32,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rope_parameters: RopeConfig,
}

#[derive(Deserialize)]
struct RopeConfig {
    rope_theta: f32,
    partial_rotary_factor: f32,
    mrope_section: [usize; 3],
}

#[derive(Deserialize)]
struct Case {
    initial_state: HashMap<String, Tensor>,
    calls: Vec<Call>,
}

#[derive(Deserialize)]
struct Call {
    input: Tensor,
    positions: Tensor,
    output: Tensor,
    trace: HashMap<String, Tensor>,
    state: HashMap<String, Tensor>,
}

impl Config {
    fn decoder(&self) -> DecoderShape {
        DecoderShape::new(self.hidden_size, self.intermediate_size, self.rms_norm_eps).unwrap()
    }

    fn recurrent(&self) -> RecurrentLayerShape {
        let delta = GatedDeltaShape::new(
            self.linear_num_key_heads,
            self.linear_num_value_heads,
            self.linear_key_head_dim,
            self.linear_value_head_dim,
        )
        .unwrap();
        let state = RecurrentShape::new(delta, self.linear_conv_kernel_dim).unwrap();
        RecurrentLayerShape::new(self.decoder(), state).unwrap()
    }

    fn attention(&self, capacity: usize) -> FullAttentionShape {
        let attention = AttentionShape::new(
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            capacity,
        )
        .unwrap();
        let rotary = PartialRotary::new(
            self.head_dim,
            (self.head_dim as f32 * self.rope_parameters.partial_rotary_factor) as usize,
            self.rope_parameters.rope_theta,
            self.rope_parameters.mrope_section,
        )
        .unwrap();
        FullAttentionShape::new(self.decoder(), attention, rotary).unwrap()
    }
}

impl Fixture {
    fn weight(&self, backend: &mut CpuBackend, name: &str) -> CpuBuffer {
        buffer(backend, &self.weights[name].values)
    }

    fn norm(&self, backend: &mut CpuBackend, name: &str) -> CpuBuffer {
        let values: Vec<_> = self.weights[name]
            .values
            .iter()
            .map(|value| value + 1.0)
            .collect();
        buffer(backend, &values)
    }

    fn common(&self, backend: &mut CpuBackend) -> DecoderWeights {
        DecoderWeights {
            input_norm: self.norm(backend, "input_layernorm.weight"),
            post_norm: self.norm(backend, "post_attention_layernorm.weight"),
            gate: self.weight(backend, "mlp.gate_proj.weight"),
            up: self.weight(backend, "mlp.up_proj.weight"),
            down: self.weight(backend, "mlp.down_proj.weight"),
        }
    }

    fn recurrent_layer(&self, backend: &mut CpuBackend) -> RecurrentLayer {
        let common = self.common(backend);
        let weights = RecurrentWeights {
            qkv: self.weight(backend, "linear_attn.in_proj_qkv.weight"),
            z: self.weight(backend, "linear_attn.in_proj_z.weight"),
            a: self.weight(backend, "linear_attn.in_proj_a.weight"),
            b: self.weight(backend, "linear_attn.in_proj_b.weight"),
            convolution: self.weight(backend, "linear_attn.conv1d.weight"),
            a_log: self.weight(backend, "linear_attn.A_log"),
            dt_bias: self.weight(backend, "linear_attn.dt_bias"),
            norm: self.weight(backend, "linear_attn.norm.weight"),
            output: self.weight(backend, "linear_attn.out_proj.weight"),
        };
        RecurrentLayer::new(self.config.recurrent(), common, weights).unwrap()
    }

    fn attention_layer(&self, backend: &mut CpuBackend, capacity: usize) -> FullAttentionLayer {
        let common = self.common(backend);
        let weights = FullAttentionWeights {
            query_gate: self.weight(backend, "self_attn.q_proj.weight"),
            key: self.weight(backend, "self_attn.k_proj.weight"),
            value: self.weight(backend, "self_attn.v_proj.weight"),
            query_norm: self.norm(backend, "self_attn.q_norm.weight"),
            key_norm: self.norm(backend, "self_attn.k_norm.weight"),
            output: self.weight(backend, "self_attn.o_proj.weight"),
        };
        FullAttentionLayer::new(self.config.attention(capacity), common, weights).unwrap()
    }

    fn close(&self, actual: &[f32], expected: &[f32], name: &str) {
        assert_eq!(actual.len(), expected.len(), "{name}");
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let tolerance = self.tolerance.absolute + self.tolerance.relative * expected.abs();
            assert!(
                (actual - expected).abs() <= tolerance,
                "{name}[{index}] actual={actual} expected={expected} tolerance={tolerance}"
            );
        }
    }
}

fn initial(backend: &mut CpuBackend, case: &Case, name: &str, size: usize) -> CpuBuffer {
    match case.initial_state.get(name) {
        Some(value) => buffer(backend, &value.values),
        None => allocate(backend, size).unwrap(),
    }
}

fn row(tensor: &Tensor, token: usize, width: usize) -> &[f32] {
    &tensor.values[token * width..(token + 1) * width]
}

fn trace_row(fixture: &Fixture, call: &Call, token: usize, name: &str, actual: &CpuBuffer) {
    let actual = actual.f32().unwrap();
    fixture.close(actual, row(&call.trace[name], token, actual.len()), name);
}

fn common_trace(fixture: &Fixture, call: &Call, token: usize, scratch: &common::DecoderScratch) {
    trace_row(fixture, call, token, "input_layernorm", &scratch.normalized);
    trace_row(
        fixture,
        call,
        token,
        "post_attention_layernorm",
        &scratch.post_norm,
    );
    trace_row(fixture, call, token, "mlp.down_proj", &scratch.down);
}

fn recurrent_trace(
    fixture: &Fixture,
    call: &Call,
    token: usize,
    scratch: &recurrent::RecurrentScratch,
) {
    common_trace(fixture, call, token, &scratch.common);
    trace_row(
        fixture,
        call,
        token,
        "linear_attn.in_proj_qkv",
        &scratch.mixed,
    );
    trace_row(fixture, call, token, "linear_attn.in_proj_z", &scratch.z);
    trace_row(fixture, call, token, "delta_output", &scratch.delta);
    trace_row(fixture, call, token, "linear_attn.norm", &scratch.gated);
    trace_row(
        fixture,
        call,
        token,
        "linear_attn.out_proj",
        &scratch.common.mixer_output,
    );
    let name = if call.trace.contains_key("causal_conv1d_fn:0") {
        "causal_conv1d_fn:0"
    } else {
        "causal_conv1d_update:0"
    };
    let tensor = &call.trace[name];
    let columns = tensor.shape[2];
    let position = columns - call.input.shape[1] + token;
    let expected: Vec<_> = tensor
        .values
        .chunks_exact(columns)
        .map(|channel| channel[position])
        .collect();
    fixture.close(
        scratch.convolved.f32().unwrap(),
        &expected,
        "causal convolution",
    );
}

fn run_recurrent_case(
    fixture: &Fixture,
    backend: &mut CpuBackend,
    layer: &RecurrentLayer,
    case: &Case,
) {
    let shape = layer.shape();
    let mut scratch = RecurrentScratch::new(backend, shape).unwrap();
    let mut matrix = initial(
        backend,
        case,
        "matrix",
        shape.state().delta().state_elements(),
    );
    let mut history = initial(
        backend,
        case,
        "history",
        shape.state().convolution().state_elements(),
    );
    let mut output = allocate(backend, shape.decoder().hidden()).unwrap();
    for call in &case.calls {
        for token in 0..call.input.shape[1] {
            let input = buffer(backend, row(&call.input, token, shape.decoder().hidden()));
            layer
                .decode(
                    &input,
                    RecurrentWrite {
                        matrix: &mut matrix,
                        history: &mut history,
                    },
                    &mut scratch,
                    &mut output,
                )
                .unwrap();
            fixture.close(
                output.f32().unwrap(),
                row(&call.output, token, shape.decoder().hidden()),
                "recurrent output",
            );
            recurrent_trace(fixture, call, token, &scratch);
        }
        fixture.close(
            matrix.f32().unwrap(),
            &call.state["matrix"].values,
            "recurrent matrix",
        );
        fixture.close(
            history.f32().unwrap(),
            &call.state["history"].values,
            "convolution history",
        );
    }
}

#[test]
fn recurrent_decoder_matches_executed_upstream_layers() {
    let fixture: Fixture = serde_json::from_str(RECURRENT).unwrap();
    let mut backend = CpuBackend::new();
    let layer = fixture.recurrent_layer(&mut backend);
    for case in &fixture.cases {
        run_recurrent_case(&fixture, &mut backend, &layer, case);
    }
}

fn attention_initial(
    backend: &mut CpuBackend,
    case: &Case,
    shape: AttentionShape,
) -> FullAttentionState {
    if case.initial_state.is_empty() {
        return FullAttentionState::new(backend, shape).unwrap();
    }
    let keys = &case.initial_state["keys"];
    FullAttentionState::from_prefix(
        backend,
        shape,
        keys.shape[2],
        &keys.values,
        &case.initial_state["values"].values,
    )
    .unwrap()
}

fn attention_rows(tensor: &Tensor, token: usize) -> Vec<f32> {
    let positions = tensor.shape[2];
    let width = tensor.shape[3];
    tensor
        .values
        .chunks_exact(positions * width)
        .flat_map(|head| head[token * width..(token + 1) * width].iter().copied())
        .collect()
}

fn attention_trace(
    fixture: &Fixture,
    call: &Call,
    token: usize,
    scratch: &full_attention::FullAttentionScratch,
) {
    common_trace(fixture, call, token, &scratch.common);
    trace_row(
        fixture,
        call,
        token,
        "self_attn.q_proj",
        &scratch.query_gate,
    );
    trace_row(
        fixture,
        call,
        token,
        "self_attn.o_proj",
        &scratch.common.mixer_output,
    );
    trace_row(
        fixture,
        call,
        token,
        "eager_attention_forward:0",
        &scratch.attended,
    );
    fixture.close(
        scratch.query.f32().unwrap(),
        &attention_rows(&call.trace["apply_rotary_pos_emb:0"], token),
        "rotated query",
    );
    fixture.close(
        scratch.key.f32().unwrap(),
        &attention_rows(&call.trace["apply_rotary_pos_emb:1"], token),
        "rotated key",
    );
}

fn state_prefix(buffer: &CpuBuffer, shape: AttentionShape, positions: usize) -> Vec<f32> {
    buffer
        .f32()
        .unwrap()
        .chunks_exact(shape.max_context() * shape.head_dim())
        .flat_map(|head| head[..positions * shape.head_dim()].iter().copied())
        .collect()
}

fn run_attention_case(
    fixture: &Fixture,
    backend: &mut CpuBackend,
    layer: &FullAttentionLayer,
    case: &Case,
) {
    let shape = layer.shape();
    let mut scratch = FullAttentionScratch::new(backend, shape).unwrap();
    let mut state = attention_initial(backend, case, shape.attention());
    let mut output = allocate(backend, shape.decoder().hidden()).unwrap();
    for call in &case.calls {
        for token in 0..call.input.shape[1] {
            let input = buffer(backend, row(&call.input, token, shape.decoder().hidden()));
            let positions = std::array::from_fn(|axis| {
                call.positions.values[axis * call.input.shape[1] + token] as usize
            });
            layer
                .decode(&input, positions, &mut state, &mut scratch, &mut output)
                .unwrap();
            fixture.close(
                output.f32().unwrap(),
                row(&call.output, token, shape.decoder().hidden()),
                "attention output",
            );
            attention_trace(fixture, call, token, &scratch);
        }
        let (keys, values) = state.buffers();
        fixture.close(
            &state_prefix(keys, shape.attention(), state.position()),
            &call.state["keys"].values,
            "cached keys",
        );
        fixture.close(
            &state_prefix(values, shape.attention(), state.position()),
            &call.state["values"].values,
            "cached values",
        );
    }
}

fn run_attention_fixture(source: &str) {
    let fixture: Fixture = serde_json::from_str(source).unwrap();
    let mut backend = CpuBackend::new();
    let layer = fixture.attention_layer(&mut backend, 8);
    for case in &fixture.cases {
        run_attention_case(&fixture, &mut backend, &layer, case);
    }
}

#[test]
fn full_attention_matches_executed_upstream_layers() {
    run_attention_fixture(ATTENTION);
}

#[test]
fn full_attention_head256_matches_executed_upstream_layers() {
    run_attention_fixture(HEAD256);
}

#[test]
fn fixture_hashes_match_executed_manifest() {
    use sha2::{Digest, Sha256};
    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../research/oracle/fixtures/qwen35-layer-manifest.json"
    ))
    .unwrap();
    assert_eq!(manifest["status"], "executed");
    for (source, record) in [RECURRENT, ATTENTION, HEAD256]
        .iter()
        .zip(manifest["fixtures"].as_array().unwrap())
    {
        assert_eq!(
            format!("{:x}", Sha256::digest(source.as_bytes())),
            record["sha256"].as_str().unwrap()
        );
    }
}

#[test]
fn malformed_recurrent_output_preserves_both_states() {
    let fixture: Fixture = serde_json::from_str(RECURRENT).unwrap();
    let mut backend = CpuBackend::new();
    let layer = fixture.recurrent_layer(&mut backend);
    let shape = layer.shape();
    let case = &fixture.cases[3];
    let mut matrix = initial(
        &mut backend,
        case,
        "matrix",
        shape.state().delta().state_elements(),
    );
    let mut history = initial(
        &mut backend,
        case,
        "history",
        shape.state().convolution().state_elements(),
    );
    let before = (
        matrix.f32().unwrap().to_vec(),
        history.f32().unwrap().to_vec(),
    );
    let mut scratch = RecurrentScratch::new(&mut backend, shape).unwrap();
    let input = buffer(&mut backend, &case.calls[0].input.values);
    let mut output = allocate(&mut backend, shape.decoder().hidden() - 1).unwrap();
    assert!(layer
        .decode(
            &input,
            RecurrentWrite {
                matrix: &mut matrix,
                history: &mut history
            },
            &mut scratch,
            &mut output
        )
        .is_err());
    assert_eq!(matrix.f32().unwrap(), before.0);
    assert_eq!(history.f32().unwrap(), before.1);
}

#[test]
fn recurrent_layer_round_accepts_only_the_requested_prefix() {
    use crate::{HostStaging, RecurrentSequence};
    use std::num::NonZeroUsize;
    let fixture: Fixture = serde_json::from_str(RECURRENT).unwrap();
    let mut backend = CpuBackend::new();
    let layer = fixture.recurrent_layer(&mut backend);
    let mut scratch = RecurrentScratch::new(&mut backend, layer.shape()).unwrap();
    let mut sequence = RecurrentSequence::new(
        &mut backend,
        layer.shape().state(),
        NonZeroUsize::new(8).unwrap(),
        HostStaging::unlimited(),
    )
    .unwrap();
    let mut output = allocate(&mut backend, fixture.config.hidden_size).unwrap();
    let mut round = sequence.begin_round(NonZeroUsize::new(2).unwrap()).unwrap();
    for call in &fixture.cases[1].calls[..2] {
        let input = buffer(&mut backend, &call.input.values);
        round
            .append(&mut backend, |_backend, state| {
                layer.decode(&input, state, &mut scratch, &mut output)
            })
            .unwrap();
    }
    round.commit(1).unwrap();
    drop(round);
    assert_eq!(sequence.position(), 1);
    fixture.close(
        sequence.buffers().matrix.f32().unwrap(),
        &fixture.cases[1].calls[0].state["matrix"].values,
        "accepted matrix",
    );
    fixture.close(
        sequence.buffers().history.f32().unwrap(),
        &fixture.cases[1].calls[0].state["history"].values,
        "accepted history",
    );
}

#[test]
fn recurrent_scratch_failure_releases_prior_allocations() {
    let fixture: Fixture = serde_json::from_str(RECURRENT).unwrap();
    for count in [0, 1, 5, 10] {
        let mut backend = CpuBackend::new();
        backend.fail_allocations_after(count);
        assert!(RecurrentScratch::new(&mut backend, fixture.config.recurrent()).is_err());
        assert_eq!(backend.memory_accounting().live_bytes, 0);
        assert_eq!(backend.memory_accounting().reserved_bytes, 0);
    }
}

#[test]
fn attention_scratch_failure_releases_prior_allocations() {
    let fixture: Fixture = serde_json::from_str(ATTENTION).unwrap();
    for count in [0, 1, 5, 10] {
        let mut backend = CpuBackend::new();
        backend.fail_allocations_after(count);
        assert!(FullAttentionScratch::new(&mut backend, fixture.config.attention(8)).is_err());
        assert_eq!(backend.memory_accounting().live_bytes, 0);
        assert_eq!(backend.memory_accounting().reserved_bytes, 0);
    }
}

#[test]
fn full_attention_rejects_capacity_without_publishing_kv() {
    let fixture: Fixture = serde_json::from_str(ATTENTION).unwrap();
    let mut backend = CpuBackend::new();
    let layer = fixture.attention_layer(&mut backend, 1);
    let mut scratch = FullAttentionScratch::new(&mut backend, layer.shape()).unwrap();
    let mut state = FullAttentionState::new(&mut backend, layer.shape().attention()).unwrap();
    let mut output = allocate(&mut backend, fixture.config.hidden_size).unwrap();
    let input = buffer(&mut backend, &fixture.cases[1].calls[0].input.values);
    layer
        .decode(&input, [0, 1, 2], &mut state, &mut scratch, &mut output)
        .unwrap();
    let keys = state.buffers().0.f32().unwrap().to_vec();
    let values = state.buffers().1.f32().unwrap().to_vec();
    assert!(layer
        .decode(&input, [1, 3, 5], &mut state, &mut scratch, &mut output)
        .is_err());
    assert_eq!(state.position(), 1);
    assert_eq!(state.buffers().0.f32().unwrap(), keys);
    assert_eq!(state.buffers().1.f32().unwrap(), values);
}

#[test]
fn failed_attention_fork_releases_partial_copy() {
    let fixture: Fixture = serde_json::from_str(ATTENTION).unwrap();
    let mut backend = CpuBackend::new();
    let state = attention_initial(
        &mut backend,
        &fixture.cases[2],
        fixture.config.attention(8).attention(),
    );
    let before = backend.memory_accounting().live_bytes;
    backend
        .memory_tracker_root()
        .set_budget(crate::MemoryBudget::limited(before + before / 2).unwrap())
        .unwrap();
    assert!(state.fork(&mut backend).is_err());
    assert_eq!(backend.memory_accounting().live_bytes, before);
    assert_eq!(backend.memory_accounting().reserved_bytes, 0);
    drop(state);
    assert_eq!(backend.memory_accounting().live_bytes, 0);
}

#[test]
fn decoder_shapes_reject_empty_and_overflowing_dimensions() {
    assert!(DecoderShape::new(0, 14, 1e-6).is_err());
    assert!(DecoderShape::new(usize::MAX, 14, 1e-6).is_err());
    assert!(DecoderShape::new(10, 14, f32::NAN).is_err());
    assert!(PartialRotary::new(24, 7, 10000.0, [1, 1, 1]).is_err());
    assert!(PartialRotary::new(24, 6, 10000.0, [0, 2, 1]).is_err());
}

#[test]
fn layer_weights_reject_nonfinite_norms() {
    let fixture: Fixture = serde_json::from_str(RECURRENT).unwrap();
    let mut backend = CpuBackend::new();
    let mut weights = fixture.common(&mut backend);
    weights.input_norm.f32_mut().unwrap()[0] = f32::NAN;
    assert!(weights.validate(fixture.config.decoder()).is_err());
}

#[test]
fn empty_attention_prefix_has_position_zero() {
    let mut backend = CpuBackend::new();
    let shape = AttentionShape::new(4, 2, 24, 8).unwrap();
    let state = FullAttentionState::from_prefix(&mut backend, shape, 0, &[], &[]).unwrap();
    assert_eq!(state.position(), 0);
    assert!(state
        .buffers()
        .0
        .f32()
        .unwrap()
        .iter()
        .all(|value| *value == 0.0));
}

#[test]
fn full_attention_decode_reuses_every_allocation() {
    let fixture: Fixture = serde_json::from_str(ATTENTION).unwrap();
    let mut backend = CpuBackend::new();
    let layer = fixture.attention_layer(&mut backend, 8);
    let mut scratch = FullAttentionScratch::new(&mut backend, layer.shape()).unwrap();
    let mut state = FullAttentionState::new(&mut backend, layer.shape().attention()).unwrap();
    let mut output = allocate(&mut backend, fixture.config.hidden_size).unwrap();
    let input = buffer(&mut backend, &fixture.cases[1].calls[0].input.values);
    let before = backend.memory_accounting();
    layer
        .decode(&input, [0, 1, 2], &mut state, &mut scratch, &mut output)
        .unwrap();
    assert_eq!(backend.memory_accounting(), before);
}

#[test]
fn recurrent_decode_reuses_every_allocation() {
    let fixture: Fixture = serde_json::from_str(RECURRENT).unwrap();
    let mut backend = CpuBackend::new();
    let layer = fixture.recurrent_layer(&mut backend);
    let shape = layer.shape();
    let mut scratch = RecurrentScratch::new(&mut backend, shape).unwrap();
    let mut matrix = allocate(&mut backend, shape.state().delta().state_elements()).unwrap();
    let mut history = allocate(&mut backend, shape.state().convolution().state_elements()).unwrap();
    let mut output = allocate(&mut backend, fixture.config.hidden_size).unwrap();
    let input = buffer(&mut backend, &fixture.cases[1].calls[0].input.values);
    let before = backend.memory_accounting();
    layer
        .decode(
            &input,
            RecurrentWrite {
                matrix: &mut matrix,
                history: &mut history,
            },
            &mut scratch,
            &mut output,
        )
        .unwrap();
    assert_eq!(backend.memory_accounting(), before);
}
