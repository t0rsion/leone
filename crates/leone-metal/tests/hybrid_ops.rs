mod oracle_support;

use leone::backend::{
    HeadDirection, HeadLayout, HeadNormRopeShape, HeadOrder, MropePosition, QueryGateShape,
    RecurrentGateInputs,
};
use leone::{Backend, GatedDeltaShape, Position, VectorShape};
use leone_metal::{MetalBackend, MetalBuffer};
use oracle_support::{metal_backend, read_f32, seeded_values, upload_f32, upload_u32};

#[path = "hybrid_ops/fixtures.rs"]
mod fixtures;
#[path = "hybrid_ops/validation.rs"]
mod validation;

fn layout(order: HeadOrder, width: usize) -> HeadLayout {
    HeadLayout::new(GatedDeltaShape::new(2, 6, 3, width).unwrap(), order).unwrap()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn unusual_values(count: usize) -> Vec<f32> {
    let words = [
        0_u32,
        0x8000_0000,
        0x7fc0_1234,
        0x7f80_0000,
        0xff80_0000,
        1,
        0x3f80_0000,
    ];
    (0..count)
        .map(|index| f32::from_bits(words[index % words.len()]))
        .collect()
}

fn stored(values: &[f32], layout: HeadLayout, width: usize) -> Vec<f32> {
    if layout.order() == HeadOrder::Grouped {
        return values.to_vec();
    }
    let shape = layout.delta();
    let ratio = shape.value_heads() / shape.key_heads();
    let mut result = Vec::with_capacity(values.len());
    for repetition in 0..ratio {
        for key in 0..shape.key_heads() {
            let start = (key * ratio + repetition) * width;
            result.extend_from_slice(&values[start..start + width]);
        }
    }
    result
}

fn close64(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let bound = 3e-6 + expected.abs() * 3e-6;
        assert!(actual.is_finite() && expected.is_finite());
        assert!(
            (f64::from(*actual) - expected).abs() <= bound,
            "index={index}, actual={actual}, expected={expected}, bound={bound}"
        );
    }
}

#[test]
fn split_query_gate_preserves_scalar_bits_and_head_boundaries() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    assert!(backend.hybrid_activation_supported());
    for width in [1, 3, 129, 257] {
        let shape = QueryGateShape::new(3, width).unwrap();
        let values = unusual_values(shape.packed_elements());
        let input = upload_f32(&mut backend, &values);
        let mut query = upload_f32(&mut backend, &vec![42.0; shape.elements()]);
        let mut gate = upload_f32(&mut backend, &vec![42.0; shape.elements()]);
        backend
            .split_query_gate(&input, &mut query, &mut gate, shape)
            .unwrap();
        let expected_query: Vec<_> = values
            .chunks_exact(2 * width)
            .flat_map(|row| row[..width].iter().copied())
            .collect();
        let expected_gate: Vec<_> = values
            .chunks_exact(2 * width)
            .flat_map(|row| row[width..].iter().copied())
            .collect();
        assert_eq!(
            bits(&read_f32(&mut backend, &query, shape.elements())),
            bits(&expected_query)
        );
        assert_eq!(
            bits(&read_f32(&mut backend, &gate, shape.elements())),
            bits(&expected_gate)
        );
        let capacity = shape.heads() + 2;
        let row_width = shape.head_dim();
        let packed_row = 2 * row_width;
        let sentinel = 19.0;
        let mut capacity_input = values.clone();
        capacity_input.resize(capacity * packed_row, sentinel);
        let capacity_input = upload_f32(&mut backend, &capacity_input);
        let mut capacity_query = upload_f32(&mut backend, &vec![sentinel; capacity * row_width]);
        let mut capacity_gate = upload_f32(&mut backend, &vec![sentinel; capacity * row_width]);
        backend
            .split_query_gate(
                &capacity_input,
                &mut capacity_query,
                &mut capacity_gate,
                shape,
            )
            .unwrap();
        let capacity_query_values = read_f32(&mut backend, &capacity_query, capacity * row_width);
        let capacity_gate_values = read_f32(&mut backend, &capacity_gate, capacity * row_width);
        assert_eq!(
            bits(&capacity_query_values[..shape.elements()]),
            bits(&expected_query)
        );
        assert_eq!(
            bits(&capacity_gate_values[..shape.elements()]),
            bits(&expected_gate)
        );
        assert_eq!(
            capacity_query_values[shape.elements()..],
            vec![sentinel; 2 * row_width]
        );
        assert_eq!(
            capacity_gate_values[shape.elements()..],
            vec![sentinel; 2 * row_width]
        );
        assert_eq!(
            read_f32(&mut backend, &capacity_input, capacity * packed_row)[values.len()..],
            vec![sentinel; 2 * packed_row]
        );
    }
}

#[test]
fn recurrent_permutations_preserve_bits_in_both_head_orders() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    for order in [HeadOrder::Grouped, HeadOrder::GgufTiled] {
        for width in [1, 5, 257] {
            permutation_case(&mut backend, layout(order, width));
        }
    }
}

fn permutation_case(backend: &mut MetalBackend, layout: HeadLayout) {
    let shape = layout.delta();
    let query_values = unusual_values(shape.query_elements());
    let key_values = unusual_values(shape.query_elements())
        .into_iter()
        .rev()
        .collect::<Vec<_>>();
    let value_values = unusual_values(shape.value_elements());
    let stored_values = stored(&value_values, layout, shape.value_dim());
    let packed = [
        query_values.clone(),
        key_values.clone(),
        stored_values.clone(),
    ]
    .concat();
    let input = upload_f32(backend, &packed);
    let mut query = upload_f32(backend, &vec![42.0; shape.query_elements()]);
    let mut key = upload_f32(backend, &vec![42.0; shape.query_elements()]);
    let mut value = upload_f32(backend, &vec![42.0; shape.value_elements()]);
    backend
        .unpack_recurrent_qkv(&input, &mut query, &mut key, &mut value, layout)
        .unwrap();
    assert_eq!(
        bits(&read_f32(backend, &query, query_values.len())),
        bits(&query_values)
    );
    assert_eq!(
        bits(&read_f32(backend, &key, key_values.len())),
        bits(&key_values)
    );
    assert_eq!(
        bits(&read_f32(backend, &value, value_values.len())),
        bits(&value_values)
    );
    permutation_round_trip(backend, &value, &stored_values, &value_values, layout);
}

fn permutation_round_trip(
    backend: &mut MetalBackend,
    input: &MetalBuffer,
    stored: &[f32],
    grouped: &[f32],
    layout: HeadLayout,
) {
    let mut tiled = upload_f32(backend, &vec![42.0; stored.len()]);
    let mut result = upload_f32(backend, &vec![42.0; stored.len()]);
    backend
        .reorder_recurrent_values(input, &mut tiled, layout, HeadDirection::GroupedToStored)
        .unwrap();
    backend
        .reorder_recurrent_values(&tiled, &mut result, layout, HeadDirection::StoredToGrouped)
        .unwrap();
    assert_eq!(bits(&read_f32(backend, &tiled, stored.len())), bits(stored));
    assert_eq!(
        bits(&read_f32(backend, &result, grouped.len())),
        bits(grouped)
    );
}

fn rms64(values: &[f32], weights: &[f32], epsilon: f32) -> Vec<f64> {
    let square_sum: f64 = values.iter().map(|value| f64::from(*value).powi(2)).sum();
    let divisor = (square_sum / values.len() as f64 + f64::from(epsilon)).sqrt();
    values
        .iter()
        .zip(weights)
        .map(|(value, weight)| f64::from(*value) / divisor * f64::from(*weight))
        .collect()
}

fn rope64(values: &mut [f64], shape: HeadNormRopeShape, positions: [usize; 3]) {
    let half = shape.rotary_dim() / 2;
    let mut axes = vec![0; half];
    for axis in [1, 2] {
        for index in 0..shape.sections()[axis] {
            axes[axis + index * 3] = axis;
        }
    }
    for pair in 0..half {
        let phase = positions[axes[pair]] as f64
            * f64::from(shape.theta()).powf(-2.0 * pair as f64 / shape.rotary_dim() as f64);
        let left = values[pair];
        let right = values[pair + half];
        values[pair] = left * phase.cos() - right * phase.sin();
        values[pair + half] = left * phase.sin() + right * phase.cos();
    }
}

#[test]
fn head_norm_partial_mrope_matches_fp64_for_axes_and_tail() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    for (width, rotary, sections) in [
        (24, 6, [1, 1, 1]),
        (256, 64, [11, 11, 10]),
        (257, 64, [11, 11, 10]),
    ] {
        let shape = HeadNormRopeShape::new(3, width, rotary, 1e7, sections, 1e-6).unwrap();
        norm_rope_case(&mut backend, shape);
    }
}

fn norm_rope_case(backend: &mut MetalBackend, shape: HeadNormRopeShape) {
    let values = seeded_values(shape.vectors().elements().unwrap(), 37);
    let weights = seeded_values(shape.head_dim(), 93);
    let positions = [4, 7, 13];
    let expected: Vec<_> = values
        .chunks_exact(shape.head_dim())
        .flat_map(|row| {
            let mut normalized = rms64(row, &weights, shape.epsilon());
            rope64(&mut normalized, shape, positions);
            normalized
        })
        .collect();
    let input = upload_f32(backend, &values);
    let norm = upload_f32(backend, &weights);
    let mut output = upload_f32(backend, &vec![42.0; values.len()]);
    backend
        .head_norm_rope(
            &input,
            &norm,
            &mut output,
            shape,
            MropePosition::Axes(positions),
        )
        .unwrap();
    close64(&read_f32(backend, &output, values.len()), &expected);
    norm_device_position_case(backend, &input, &norm, &mut output, shape);
}

fn norm_device_position_case(
    backend: &mut MetalBackend,
    input: &MetalBuffer,
    norm: &MetalBuffer,
    output: &mut MetalBuffer,
    shape: HeadNormRopeShape,
) {
    let count = shape.vectors().elements().unwrap();
    for position in [0, 17, 65_537] {
        let device = upload_u32(backend, &[position]);
        backend
            .head_norm_rope(
                input,
                norm,
                output,
                shape,
                MropePosition::Text(Position::Host(position as usize)),
            )
            .unwrap();
        let host = read_f32(backend, output, count);
        backend
            .head_norm_rope(
                input,
                norm,
                output,
                shape,
                MropePosition::Text(Position::Device(&device)),
            )
            .unwrap();
        assert_eq!(bits(&read_f32(backend, output, count)), bits(&host));
    }
}

#[test]
fn sigmoid_and_gated_norm_match_fp64() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    for width in [1, 5, 128, 257] {
        let shape = VectorShape::new(3, width).unwrap();
        let values = seeded_values(shape.elements().unwrap(), 81);
        let gates = seeded_values(values.len(), 63)
            .iter()
            .map(|value| value * 80.0)
            .collect::<Vec<_>>();
        let input = upload_f32(&mut backend, &values);
        let gate = upload_f32(&mut backend, &gates);
        let mut output = upload_f32(&mut backend, &vec![42.0; values.len()]);
        backend
            .sigmoid_gate(&input, &gate, &mut output, shape)
            .unwrap();
        let expected: Vec<_> = values
            .iter()
            .zip(&gates)
            .map(|(value, gate)| f64::from(*value) / (1.0 + (-f64::from(*gate)).exp()))
            .collect();
        let actual = read_f32(&mut backend, &output, values.len());
        close64(&actual, &expected);
        let capacity = shape.rows() + 2;
        let sentinel = 19.0;
        let mut capacity_values = values.clone();
        capacity_values.resize(capacity * shape.columns(), sentinel);
        let mut capacity_gates = gates.clone();
        capacity_gates.resize(capacity * shape.columns(), sentinel);
        let capacity_input = upload_f32(&mut backend, &capacity_values);
        let capacity_gate = upload_f32(&mut backend, &capacity_gates);
        let mut capacity_output =
            upload_f32(&mut backend, &vec![sentinel; capacity * shape.columns()]);
        backend
            .sigmoid_gate(&capacity_input, &capacity_gate, &mut capacity_output, shape)
            .unwrap();
        let capacity_actual = read_f32(&mut backend, &capacity_output, capacity * shape.columns());
        assert_eq!(bits(&capacity_actual[..values.len()]), bits(&actual));
        assert_eq!(
            capacity_actual[values.len()..],
            vec![sentinel; 2 * shape.columns()]
        );
        assert_eq!(
            read_f32(&mut backend, &capacity_input, capacity * shape.columns())[values.len()..],
            vec![sentinel; 2 * shape.columns()]
        );
        assert_eq!(
            read_f32(&mut backend, &capacity_gate, capacity * shape.columns())[gates.len()..],
            vec![sentinel; 2 * shape.columns()]
        );
        gated_norm_case(&mut backend, &values, &gates, shape);
    }
}

fn gated_norm_case(backend: &mut MetalBackend, values: &[f32], gates: &[f32], shape: VectorShape) {
    let weights = seeded_values(shape.columns(), 35);
    let expected = values
        .chunks_exact(shape.columns())
        .flat_map(|row| rms64(row, &weights, 1e-6))
        .zip(gates)
        .map(|(value, gate)| value * f64::from(*gate) / (1.0 + (-f64::from(*gate)).exp()))
        .collect::<Vec<_>>();
    let input = upload_f32(backend, values);
    let gate = upload_f32(backend, gates);
    let norm = upload_f32(backend, &weights);
    let mut output = upload_f32(backend, &vec![42.0; values.len()]);
    backend
        .gated_rms_norm(&input, &gate, &norm, &mut output, shape, 1e-6)
        .unwrap();
    let actual = read_f32(backend, &output, values.len());
    close64(&actual, &expected);
    let capacity = shape.rows() + 2;
    let sentinel = 19.0;
    let mut capacity_values = values.to_vec();
    capacity_values.resize(capacity * shape.columns(), sentinel);
    let mut capacity_gates = gates.to_vec();
    capacity_gates.resize(capacity * shape.columns(), sentinel);
    let capacity_input = upload_f32(backend, &capacity_values);
    let capacity_gate = upload_f32(backend, &capacity_gates);
    let mut capacity_output = upload_f32(backend, &vec![sentinel; capacity * shape.columns()]);
    backend
        .gated_rms_norm(
            &capacity_input,
            &capacity_gate,
            &norm,
            &mut capacity_output,
            shape,
            1e-6,
        )
        .unwrap();
    let capacity_actual = read_f32(backend, &capacity_output, capacity * shape.columns());
    assert_eq!(bits(&capacity_actual[..values.len()]), bits(&actual));
    assert_eq!(
        capacity_actual[values.len()..],
        vec![sentinel; 2 * shape.columns()]
    );
    assert_eq!(
        read_f32(backend, &capacity_input, capacity * shape.columns())[values.len()..],
        vec![sentinel; 2 * shape.columns()]
    );
    assert_eq!(
        read_f32(backend, &capacity_gate, capacity * shape.columns())[gates.len()..],
        vec![sentinel; 2 * shape.columns()]
    );
}

#[test]
fn recurrent_gates_match_fp64_across_softplus_range_and_head_orders() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    for order in [HeadOrder::Grouped, HeadOrder::GgufTiled] {
        let delta = GatedDeltaShape::new(3, 804, 1, 1).unwrap();
        let layout = HeadLayout::new(delta, order).unwrap();
        gate_range_case(&mut backend, layout);
    }
}

fn gate_range_case(backend: &mut MetalBackend, layout: HeadLayout) {
    let count = layout.delta().value_heads();
    let alpha: Vec<_> = (0..count).map(|i| i as f32 / 4.0 - 100.0).collect();
    let beta: Vec<_> = alpha.iter().copied().rev().collect();
    let negative: Vec<_> = (0..count).map(|i| -0.5 - (i % 7) as f32).collect();
    let bias = vec![0.125; count];
    let expected_decay: Vec<_> = alpha
        .iter()
        .zip(&negative)
        .map(|(alpha, negative)| {
            let value = f64::from(*alpha) + 0.125;
            f64::from(*negative) * value.exp().ln_1p()
        })
        .collect();
    let expected_beta: Vec<_> = beta
        .iter()
        .map(|value| 1.0 / (1.0 + (-f64::from(*value)).exp()))
        .collect();
    let inputs = GateBuffers::new(backend, [&alpha, &beta, &negative, &bias], layout);
    let mut decay = upload_f32(backend, &vec![42.0; count]);
    let mut probability = upload_f32(backend, &vec![42.0; count]);
    backend
        .recurrent_gates(inputs.borrow(), &mut decay, &mut probability, layout)
        .unwrap();
    close64(&read_f32(backend, &decay, count), &expected_decay);
    close64(&read_f32(backend, &probability, count), &expected_beta);
}

struct GateBuffers {
    alpha: MetalBuffer,
    beta: MetalBuffer,
    negative: MetalBuffer,
    bias: MetalBuffer,
}

impl GateBuffers {
    fn new(backend: &mut MetalBackend, values: [&[f32]; 4], layout: HeadLayout) -> Self {
        Self {
            alpha: upload_f32(backend, &stored(values[0], layout, 1)),
            beta: upload_f32(backend, &stored(values[1], layout, 1)),
            negative: upload_f32(backend, &stored(values[2], layout, 1)),
            bias: upload_f32(backend, &stored(values[3], layout, 1)),
        }
    }

    fn borrow(&self) -> RecurrentGateInputs<'_, MetalBuffer> {
        RecurrentGateInputs {
            alpha: &self.alpha,
            beta: &self.beta,
            negative_exp_a: &self.negative,
            dt_bias: &self.bias,
        }
    }
}
