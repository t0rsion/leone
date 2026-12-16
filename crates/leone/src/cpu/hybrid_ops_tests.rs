use super::*;
use crate::backend::{HeadOrder, MropePosition};
use crate::cpu::draft_ops::{buffer, count, floats};
use crate::{Backend, BufferLayout, CpuBackend, GatedDeltaShape, Position};
use serde_json::Value;

const RECURRENT: &str = include_str!("../../../../research/oracle/fixtures/qwen35-recurrent.json");
const ATTENTION: &str =
    include_str!("../../../../research/oracle/fixtures/qwen35-full-attention.json");
const HEAD256: &str = include_str!("../../../../research/oracle/fixtures/qwen35-head256.json");

#[test]
fn cpu_reports_hybrid_activation_support() {
    let backend = CpuBackend::new();
    assert!(backend.hybrid_activation_supported());
    for format in [
        crate::QuantFormat::Q4K,
        crate::QuantFormat::Q6K,
        crate::QuantFormat::Q8Zero,
    ] {
        assert!(backend.quantized_gemv_supported(format));
        assert!(backend.quantized_embedding_supported(format));
    }
    let shape = crate::AttentionShape::new(24, 4, 256, 512).unwrap();
    for dtype in [
        crate::KvCacheDtype::F32,
        crate::KvCacheDtype::F16,
        crate::KvCacheDtype::Q8,
    ] {
        assert!(backend.hybrid_attention_supported(shape, dtype));
    }
    let shape = crate::AttentionShape::new(1, 1, 256, usize::MAX / 256).unwrap();
    assert!(!backend.hybrid_attention_supported(shape, crate::KvCacheDtype::F32));
    let shape = crate::AttentionShape::new(4, 2, 24, 512).unwrap();
    assert!(!backend.hybrid_attention_supported(shape, crate::KvCacheDtype::Q8));
    assert!(backend.hybrid_attention_supported(shape, crate::KvCacheDtype::F16));
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let bound = 3e-5 + expected.abs() * 3e-5;
        assert!(
            (actual - expected).abs() <= bound,
            "index={index} actual={actual} expected={expected}"
        );
    }
}

fn matrix_oracle(weights: &[f32], values: &[f32]) -> Vec<f32> {
    weights
        .chunks_exact(values.len())
        .map(|row| {
            row.iter()
                .zip(values)
                .map(|(weight, value)| f64::from(*weight) * f64::from(*value))
                .sum::<f64>() as f32
        })
        .collect()
}

fn direct_norm(fixture: &Value, name: &str) -> Vec<f32> {
    floats(&fixture["weights"][name])
        .iter()
        .map(|value| value + 1.0)
        .collect()
}

fn rope_shape(config: &Value, heads: usize) -> HeadNormRopeShape {
    let width = count(&config["head_dim"]);
    let rope = &config["rope_parameters"];
    let rotary = (width as f64 * rope["partial_rotary_factor"].as_f64().unwrap()) as usize;
    let sections = std::array::from_fn(|axis| count(&rope["mrope_section"][axis]));
    HeadNormRopeShape::new(
        heads,
        width,
        rotary,
        rope["rope_theta"].as_f64().unwrap() as f32,
        sections,
        config["rms_norm_eps"].as_f64().unwrap() as f32,
    )
    .unwrap()
}

fn fixture_norm_rope(
    backend: &mut CpuBackend,
    raw: &CpuBuffer,
    norm: &[f32],
    expected: &Value,
    shape: HeadNormRopeShape,
    positions: [usize; 3],
) {
    let weights = buffer(backend, norm);
    let mut result = buffer(backend, &vec![0.0; shape.vectors().elements().unwrap()]);
    backend
        .head_norm_rope(
            raw,
            &weights,
            &mut result,
            shape,
            MropePosition::Axes(positions),
        )
        .unwrap();
    close(result.f32().unwrap(), &floats(expected));
}

fn attention_step(fixture: &Value, call: &Value) {
    let mut backend = CpuBackend::new();
    let cfg = &fixture["config"];
    let width = count(&cfg["head_dim"]);
    let heads = count(&cfg["num_attention_heads"]);
    let kv_heads = count(&cfg["num_key_value_heads"]);
    let traces = &call["trace"];
    let packed = buffer(&mut backend, &floats(&traces["self_attn.q_proj"]));
    let mut query = buffer(&mut backend, &vec![0.0; heads * width]);
    let mut gate = buffer(&mut backend, &vec![0.0; heads * width]);
    backend
        .split_query_gate(
            &packed,
            &mut query,
            &mut gate,
            QueryGateShape::new(heads, width).unwrap(),
        )
        .unwrap();
    let positions = std::array::from_fn(|axis| count(&call["positions"]["values"][axis]));
    fixture_norm_rope(
        &mut backend,
        &query,
        &direct_norm(fixture, "self_attn.q_norm.weight"),
        &traces["apply_rotary_pos_emb:0"],
        rope_shape(cfg, heads),
        positions,
    );
    let key = buffer(&mut backend, &floats(&traces["self_attn.k_proj"]));
    fixture_norm_rope(
        &mut backend,
        &key,
        &direct_norm(fixture, "self_attn.k_norm.weight"),
        &traces["apply_rotary_pos_emb:1"],
        rope_shape(cfg, kv_heads),
        positions,
    );
    attention_gate(fixture, traces, &mut backend, &gate);
}

fn attention_gate(fixture: &Value, traces: &Value, backend: &mut CpuBackend, gate: &CpuBuffer) {
    let attended = buffer(backend, &floats(&traces["eager_attention_forward:0"]));
    let mut gated = buffer(backend, &vec![0.0; gate.f32().unwrap().len()]);
    let shape = VectorShape::new(1, gate.f32().unwrap().len()).unwrap();
    backend
        .sigmoid_gate(&attended, gate, &mut gated, shape)
        .unwrap();
    let output = matrix_oracle(
        &floats(&fixture["weights"]["self_attn.o_proj.weight"]),
        gated.f32().unwrap(),
    );
    close(&output, &floats(&traces["self_attn.o_proj"]));
}

#[test]
fn attention_operations_match_executed_layer_fixtures() {
    for source in [ATTENTION, HEAD256] {
        let fixture: Value = serde_json::from_str(source).unwrap();
        for index in [1, 3] {
            for call in fixture["cases"][index]["calls"].as_array().unwrap() {
                attention_step(&fixture, call);
            }
        }
    }
}

fn recurrent_layout(config: &Value, order: HeadOrder) -> HeadLayout {
    let delta = GatedDeltaShape::new(
        count(&config["linear_num_key_heads"]),
        count(&config["linear_num_value_heads"]),
        count(&config["linear_key_head_dim"]),
        count(&config["linear_value_head_dim"]),
    )
    .unwrap();
    HeadLayout::new(delta, order).unwrap()
}

fn tiled(grouped: &[f32], key_heads: usize, ratio: usize, width: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(grouped.len());
    for repetition in 0..ratio {
        for key in 0..key_heads {
            let start = (key * ratio + repetition) * width;
            values.extend_from_slice(&grouped[start..start + width]);
        }
    }
    values
}

fn stored(values: &[f32], layout: HeadLayout, width: usize) -> Vec<f32> {
    match layout.order() {
        HeadOrder::Grouped => values.to_vec(),
        HeadOrder::GgufTiled => tiled(
            values,
            layout.delta().key_heads(),
            layout.delta().value_heads() / layout.delta().key_heads(),
            width,
        ),
    }
}

fn fixture_qkv(call: &Value, layout: HeadLayout) -> Vec<f32> {
    let traces = &call["trace"];
    let name = if traces.get("causal_conv1d_fn:0").is_some() {
        "causal_conv1d_fn:0"
    } else {
        "causal_conv1d_update:0"
    };
    let tensor = &traces[name];
    let columns = count(&tensor["shape"][2]);
    let convolved: Vec<_> = floats(tensor)
        .chunks_exact(columns)
        .map(|row| row[columns - 1])
        .collect();
    let offset = 2 * layout.delta().query_elements();
    let mut packed = convolved[..offset].to_vec();
    packed.extend(stored(
        &convolved[offset..],
        layout,
        layout.delta().value_dim(),
    ));
    packed
}

fn fixture_gates(
    fixture: &Value,
    call: &Value,
    backend: &mut CpuBackend,
    layout: HeadLayout,
) -> (CpuBuffer, CpuBuffer) {
    let traces = &call["trace"];
    let alpha = buffer(
        backend,
        &stored(&floats(&traces["linear_attn.in_proj_a"]), layout, 1),
    );
    let beta = buffer(
        backend,
        &stored(&floats(&traces["linear_attn.in_proj_b"]), layout, 1),
    );
    let negative: Vec<_> = floats(&fixture["weights"]["linear_attn.A_log"])
        .iter()
        .map(|value| -value.exp())
        .collect();
    let negative_exp_a = buffer(backend, &stored(&negative, layout, 1));
    let bias = buffer(
        backend,
        &stored(
            &floats(&fixture["weights"]["linear_attn.dt_bias"]),
            layout,
            1,
        ),
    );
    let mut decay_output = buffer(backend, &vec![0.0; layout.delta().value_heads()]);
    let mut beta_output = buffer(backend, &vec![0.0; layout.delta().value_heads()]);
    backend
        .recurrent_gates(
            RecurrentGateInputs {
                alpha: &alpha,
                beta: &beta,
                negative_exp_a: &negative_exp_a,
                dt_bias: &bias,
            },
            &mut decay_output,
            &mut beta_output,
            layout,
        )
        .unwrap();
    (decay_output, beta_output)
}

fn recurrent_step(
    fixture: &Value,
    call: &Value,
    backend: &mut CpuBackend,
    matrix: &mut CpuBuffer,
    layout: HeadLayout,
) {
    let delta = layout.delta();
    let packed = buffer(backend, &fixture_qkv(call, layout));
    let mut query = buffer(backend, &vec![0.0; delta.query_elements()]);
    let mut key = buffer(backend, &vec![0.0; delta.query_elements()]);
    let mut value = buffer(backend, &vec![0.0; delta.value_elements()]);
    backend
        .unpack_recurrent_qkv(&packed, &mut query, &mut key, &mut value, layout)
        .unwrap();
    let (decay, beta) = fixture_gates(fixture, call, backend, layout);
    let mut result = buffer(backend, &vec![0.0; delta.value_elements()]);
    backend
        .recurrent_gated_delta(
            crate::GatedDeltaStep {
                query: &query,
                key: &key,
                value: &value,
                log_decay: &decay,
                beta: &beta,
            },
            matrix,
            &mut result,
            delta,
        )
        .unwrap();
    close(
        result.f32().unwrap(),
        &floats(&call["trace"]["delta_output"]),
    );
    close(matrix.f32().unwrap(), &floats(&call["state"]["matrix"]));
    recurrent_output(fixture, call, backend, &result, layout);
}

fn recurrent_output(
    fixture: &Value,
    call: &Value,
    backend: &mut CpuBackend,
    delta_output: &CpuBuffer,
    layout: HeadLayout,
) {
    let z = floats(&call["trace"]["linear_attn.in_proj_z"]);
    let tiled_z = buffer(backend, &stored(&z, layout, layout.delta().value_dim()));
    let mut grouped_z = buffer(backend, &vec![0.0; z.len()]);
    backend
        .reorder_recurrent_values(
            &tiled_z,
            &mut grouped_z,
            layout,
            HeadDirection::StoredToGrouped,
        )
        .unwrap();
    assert_eq!(grouped_z.f32().unwrap(), z);
    let norm = buffer(
        backend,
        &floats(&fixture["weights"]["linear_attn.norm.weight"]),
    );
    let mut gated = buffer(backend, &vec![0.0; z.len()]);
    let shape = VectorShape::new(layout.delta().value_heads(), layout.delta().value_dim()).unwrap();
    backend
        .gated_rms_norm(delta_output, &grouped_z, &norm, &mut gated, shape, 1e-6)
        .unwrap();
    close(
        gated.f32().unwrap(),
        &floats(&call["trace"]["linear_attn.norm"]),
    );
    let mut tiled_output = buffer(backend, &vec![0.0; z.len()]);
    backend
        .reorder_recurrent_values(
            &gated,
            &mut tiled_output,
            layout,
            HeadDirection::GroupedToStored,
        )
        .unwrap();
    let original = floats(&fixture["weights"]["linear_attn.out_proj.weight"]);
    let weights: Vec<_> = original
        .chunks_exact(z.len())
        .flat_map(|row| stored(row, layout, layout.delta().value_dim()))
        .collect();
    close(
        &matrix_oracle(&weights, tiled_output.f32().unwrap()),
        &floats(&call["trace"]["linear_attn.out_proj"]),
    );
}

#[test]
fn recurrent_operations_match_executed_layer_fixtures_in_both_orders() {
    let fixture: Value = serde_json::from_str(RECURRENT).unwrap();
    for order in [HeadOrder::Grouped, HeadOrder::GgufTiled] {
        let layout = recurrent_layout(&fixture["config"], order);
        for index in [1, 3] {
            recurrent_case(&fixture, &fixture["cases"][index], layout);
        }
    }
}

fn recurrent_case(fixture: &Value, case: &Value, layout: HeadLayout) {
    let mut backend = CpuBackend::new();
    let initial = match case["initial_state"].get("matrix") {
        Some(record) => floats(record),
        None => vec![0.0; layout.delta().state_elements()],
    };
    let mut matrix = buffer(&mut backend, &initial);
    for call in case["calls"].as_array().unwrap() {
        recurrent_step(fixture, call, &mut backend, &mut matrix, layout);
    }
}

#[test]
fn text_device_position_matches_explicit_equal_axes() {
    let mut backend = CpuBackend::new();
    let values = buffer(
        &mut backend,
        &(0..48).map(|i| i as f32 / 50.0).collect::<Vec<_>>(),
    );
    let norm = buffer(&mut backend, &[1.0; 24]);
    let mut left = buffer(&mut backend, &[0.0; 48]);
    let mut right = buffer(&mut backend, &[0.0; 48]);
    let mut position = backend.allocate(BufferLayout::u32(1).unwrap()).unwrap();
    backend.write_u32(&mut position, &[7]).unwrap();
    let shape = HeadNormRopeShape::new(2, 24, 6, 10000000.0, [1, 1, 1], 1e-6).unwrap();
    backend
        .head_norm_rope(
            &values,
            &norm,
            &mut left,
            shape,
            MropePosition::Text(Position::Device(&position)),
        )
        .unwrap();
    backend
        .head_norm_rope(
            &values,
            &norm,
            &mut right,
            shape,
            MropePosition::Axes([7; 3]),
        )
        .unwrap();
    assert_eq!(left.f32().unwrap(), right.f32().unwrap());
}

fn scalar_layout(heads: usize) -> HeadLayout {
    HeadLayout::new(
        GatedDeltaShape::new(1, heads, 1, 1).unwrap(),
        HeadOrder::Grouped,
    )
    .unwrap()
}

fn gate_result(
    alpha: &[f32],
    beta: &[f32],
    negative: &[f32],
    bias: &[f32],
) -> (Result<(), BackendError>, Vec<f32>, Vec<f32>) {
    let mut backend = CpuBackend::new();
    let alpha = buffer(&mut backend, alpha);
    let beta = buffer(&mut backend, beta);
    let negative = buffer(&mut backend, negative);
    let bias = buffer(&mut backend, bias);
    let count = alpha.f32().unwrap().len();
    let mut decay = buffer(&mut backend, &vec![17.0; count]);
    let mut beta_output = buffer(&mut backend, &vec![19.0; count]);
    let result = backend.recurrent_gates(
        RecurrentGateInputs {
            alpha: &alpha,
            beta: &beta,
            negative_exp_a: &negative,
            dt_bias: &bias,
        },
        &mut decay,
        &mut beta_output,
        scalar_layout(count),
    );
    (
        result,
        decay.f32().unwrap().to_vec(),
        beta_output.f32().unwrap().to_vec(),
    )
}

#[test]
fn recurrent_gate_formula_matches_fp64() {
    let alpha = [-90.0, -20.0, -0.2, 0.8, 30.0, 90.0];
    let beta = [-100.0, -3.0, -1.0, 0.0, 4.0, 100.0];
    let negative = [-0.01, -0.4, -1.0, -3.0, -30.0, -0.7];
    let bias = [0.5, -0.3, 0.0, 0.6, 0.9, -0.6];
    let (result, decay, actual_beta) = gate_result(&alpha, &beta, &negative, &bias);
    result.unwrap();
    let expected_decay: Vec<_> = alpha
        .iter()
        .zip(bias)
        .zip(negative)
        .map(|((alpha, bias), negative)| {
            let value = f64::from(*alpha) + f64::from(bias);
            (f64::from(negative) * (value.max(0.0) + (-value.abs()).exp().ln_1p())) as f32
        })
        .collect();
    let expected_beta: Vec<_> = beta
        .iter()
        .map(|value| (1.0 / (1.0 + (-f64::from(*value)).exp())) as f32)
        .collect();
    close(&decay, &expected_decay);
    close(&actual_beta, &expected_beta);
}

#[test]
fn recurrent_gate_invalid_inputs_preserve_both_outputs() {
    for negative in [f32::NAN, f32::INFINITY, 1.0] {
        let (result, decay, beta) =
            gate_result(&[0.1, 0.2], &[0.3, 0.4], &[-1.0, negative], &[0.0, 0.0]);
        assert!(result.is_err());
        assert_eq!(decay, [17.0, 17.0]);
        assert_eq!(beta, [19.0, 19.0]);
    }
}

#[test]
fn recurrent_gate_nan_from_finite_inputs_preserves_outputs() {
    let (result, decay, beta) = gate_result(
        &[0.0, f32::MAX],
        &[0.0, 0.0],
        &[-1.0, 0.0],
        &[0.0, f32::MAX],
    );
    assert!(result.is_err());
    assert_eq!(decay, [17.0, 17.0]);
    assert_eq!(beta, [19.0, 19.0]);
}

#[test]
fn recurrent_gate_accepts_negative_infinite_decay() {
    let (result, decay, beta) = gate_result(&[f32::MAX], &[0.0], &[-1.0], &[f32::MAX]);
    result.unwrap();
    assert_eq!(decay, [f32::NEG_INFINITY]);
    assert_eq!(beta, [0.5]);
}

#[test]
fn head_permutations_preserve_every_bit_and_use_no_allocations() {
    for (keys, heads, width) in [(1, 4, 3), (2, 4, 8), (2, 6, 5), (16, 48, 128)] {
        head_permutation(keys, heads, width);
    }
}

fn head_permutation(keys: usize, heads: usize, width: usize) {
    let mut backend = CpuBackend::new();
    let layout = HeadLayout::new(
        GatedDeltaShape::new(keys, heads, 3, width).unwrap(),
        HeadOrder::GgufTiled,
    )
    .unwrap();
    let values: Vec<_> = (0..heads * width)
        .map(|value| f32::from_bits(0x7f800001 + value as u32))
        .collect();
    let source = buffer(&mut backend, &values);
    let mut stored = buffer(&mut backend, &vec![0.0; values.len()]);
    let mut recovered = buffer(&mut backend, &vec![0.0; values.len()]);
    let before = backend.memory_accounting();
    backend.fail_allocations_after(0);
    backend
        .reorder_recurrent_values(&source, &mut stored, layout, HeadDirection::GroupedToStored)
        .unwrap();
    backend
        .reorder_recurrent_values(
            &stored,
            &mut recovered,
            layout,
            HeadDirection::StoredToGrouped,
        )
        .unwrap();
    assert_eq!(backend.memory_accounting(), before);
    let expected = tiled(&values, keys, heads / keys, width);
    assert!(stored
        .f32()
        .unwrap()
        .iter()
        .zip(expected)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(recovered
        .f32()
        .unwrap()
        .iter()
        .zip(values)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn query_gate_checks_every_output_before_writing() {
    let mut backend = CpuBackend::new();
    let source = buffer(&mut backend, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let mut query = buffer(&mut backend, &[17.0; 4]);
    let mut gate = buffer(&mut backend, &[19.0; 3]);
    assert!(backend
        .split_query_gate(
            &source,
            &mut query,
            &mut gate,
            QueryGateShape::new(2, 2).unwrap()
        )
        .is_err());
    assert_eq!(query.f32().unwrap(), [17.0; 4]);
    assert_eq!(gate.f32().unwrap(), [19.0; 3]);
}

#[test]
fn packed_qkv_checks_every_output_before_writing() {
    let mut backend = CpuBackend::new();
    let layout = scalar_layout(2);
    let source = buffer(&mut backend, &[1.0, 2.0, 3.0, 4.0]);
    let mut query = buffer(&mut backend, &[17.0]);
    let mut key = buffer(&mut backend, &[19.0]);
    let mut value = buffer(&mut backend, &[23.0]);
    assert!(backend
        .unpack_recurrent_qkv(&source, &mut query, &mut key, &mut value, layout)
        .is_err());
    assert_eq!(query.f32().unwrap(), [17.0]);
    assert_eq!(key.f32().unwrap(), [19.0]);
    assert_eq!(value.f32().unwrap(), [23.0]);
}

#[test]
fn checked_shapes_reject_unbounded_or_invalid_layouts() {
    assert!(QueryGateShape::new(usize::MAX / 4, 1).is_err());
    let delta = GatedDeltaShape::new(usize::MAX / 8, usize::MAX / 8, 1, 1).unwrap();
    assert!(HeadLayout::new(delta, HeadOrder::Grouped).is_err());
    assert!(scalar_layout(2).stored_head(2).is_err());
    assert!(HeadNormRopeShape::new(1, 256, 65, 1e7, [11, 11, 10], 1e-6).is_err());
    assert!(HeadNormRopeShape::new(1, 24, 6, 1e7, [0, 2, 1], 1e-6).is_err());
    assert!(HeadNormRopeShape::new(1, 24, 6, f32::INFINITY, [1, 1, 1], 1e-6).is_err());
}

#[test]
fn sigmoid_gate_rejects_nonfinite_input_before_writing() {
    let mut backend = CpuBackend::new();
    let values = buffer(&mut backend, &[1.0, 2.0]);
    let gate = buffer(&mut backend, &[0.0, f32::NAN]);
    let mut output = buffer(&mut backend, &[17.0, 19.0]);
    assert!(backend
        .sigmoid_gate(&values, &gate, &mut output, VectorShape::new(1, 2).unwrap())
        .is_err());
    assert_eq!(output.f32().unwrap(), [17.0, 19.0]);
}

fn gated_norm_oracle(values: &[f32], gate: &[f32], weights: &[f32], epsilon: f64) -> Vec<f32> {
    let width = weights.len();
    values
        .chunks_exact(width)
        .zip(gate.chunks_exact(width))
        .flat_map(|(row, gate)| {
            let mean = row
                .iter()
                .map(|value| f64::from(*value).powi(2))
                .sum::<f64>()
                / width as f64;
            row.iter()
                .zip(gate)
                .zip(weights)
                .map(move |((value, gate), weight)| {
                    let normalized = f64::from(*value) / (mean + epsilon).sqrt();
                    (normalized * f64::from(*weight) * f64::from(*gate)
                        / (1.0 + (-f64::from(*gate)).exp())) as f32
                })
        })
        .collect()
}

#[test]
fn gated_norm_matches_fp64_with_shared_head_weights() {
    let mut backend = CpuBackend::new();
    let values: Vec<_> = (0..15).map(|i| (i as f32 - 7.0) / 9.0).collect();
    let gates: Vec<_> = (0..15).map(|i| (i as f32 - 5.0) / 4.0).collect();
    let weights = [0.5, 1.5, -0.4, 0.0, 1.0];
    let input = buffer(&mut backend, &values);
    let gate = buffer(&mut backend, &gates);
    let norm = buffer(&mut backend, &weights);
    let mut output = buffer(&mut backend, &[0.0; 15]);
    let before = backend.memory_accounting();
    backend.fail_allocations_after(0);
    backend
        .gated_rms_norm(
            &input,
            &gate,
            &norm,
            &mut output,
            VectorShape::new(3, 5).unwrap(),
            1e-6,
        )
        .unwrap();
    close(
        output.f32().unwrap(),
        &gated_norm_oracle(&values, &gates, &weights, 1e-6),
    );
    assert_eq!(backend.memory_accounting(), before);
}

#[test]
fn head_norm_rope_rejects_nonfinite_weights_before_writing() {
    let mut backend = CpuBackend::new();
    let input = buffer(&mut backend, &[1.0; 24]);
    let mut values = [1.0; 24];
    values[23] = f32::NAN;
    let weights = buffer(&mut backend, &values);
    let mut output = buffer(&mut backend, &[17.0; 24]);
    let shape = HeadNormRopeShape::new(1, 24, 6, 1e7, [1, 1, 1], 1e-6).unwrap();
    assert!(backend
        .head_norm_rope(
            &input,
            &weights,
            &mut output,
            shape,
            MropePosition::Axes([0, 1, 2])
        )
        .is_err());
    assert_eq!(output.f32().unwrap(), [17.0; 24]);
}

#[test]
fn head_norm_rope_rejects_phase_overflow_before_writing() {
    let mut backend = CpuBackend::new();
    let input = buffer(&mut backend, &[1.0; 24]);
    let weights = buffer(&mut backend, &[1.0; 24]);
    let mut output = buffer(&mut backend, &[17.0; 24]);
    let shape = HeadNormRopeShape::new(1, 24, 6, 1e-30, [1, 1, 1], 1e-6).unwrap();
    assert!(backend
        .head_norm_rope(
            &input,
            &weights,
            &mut output,
            shape,
            MropePosition::Axes([usize::MAX; 3])
        )
        .is_err());
    assert_eq!(output.f32().unwrap(), [17.0; 24]);
}

#[test]
fn head_norm_rope_rejects_bad_device_position_storage_before_writing() {
    let mut backend = CpuBackend::new();
    let input = buffer(&mut backend, &[1.0; 24]);
    let weights = buffer(&mut backend, &[1.0; 24]);
    let mut output = buffer(&mut backend, &[17.0; 24]);
    let position = buffer(&mut backend, &[0.0]);
    let shape = HeadNormRopeShape::new(1, 24, 6, 1e7, [1, 1, 1], 1e-6).unwrap();
    assert!(backend
        .head_norm_rope(
            &input,
            &weights,
            &mut output,
            shape,
            MropePosition::Text(Position::Device(&position))
        )
        .is_err());
    assert_eq!(output.f32().unwrap(), [17.0; 24]);
}

#[test]
fn gated_norm_normalizes_before_multiplying_weights() {
    let mut backend = CpuBackend::new();
    let input = buffer(&mut backend, &[f32::MAX; 4]);
    let weights = buffer(&mut backend, &[2.0; 4]);
    let gate = buffer(&mut backend, &[1.0; 4]);
    let mut output = buffer(&mut backend, &[17.0; 4]);
    backend
        .gated_rms_norm(
            &input,
            &gate,
            &weights,
            &mut output,
            VectorShape::new(1, 4).unwrap(),
            1e-6,
        )
        .unwrap();
    assert_eq!(output.f32().unwrap(), [0.0; 4]);
}
