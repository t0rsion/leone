use super::*;
use crate::test_support::upload_f32 as upload;
use crate::{Backend, BufferLayout, CpuBackend};
use proptest::prelude::*;

#[path = "recurrent_transition_tests.rs"]
mod transition;

fn values(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|index| ((index * 37 + seed * 13) % 101) as f32 / 50.0 - 1.0)
        .collect()
}

struct Inputs {
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    decay: Vec<f32>,
    beta: Vec<f32>,
}

impl Inputs {
    fn new(shape: GatedDeltaShape, seed: usize) -> Self {
        Self {
            query: values(shape.query_elements(), seed),
            key: values(shape.query_elements(), seed + 1),
            value: values(shape.value_elements(), seed + 2),
            decay: values(shape.value_heads(), seed + 3)
                .iter()
                .map(|value| -value.abs())
                .collect(),
            beta: values(shape.value_heads(), seed + 4)
                .iter()
                .map(|value| value.abs())
                .collect(),
        }
    }

    fn run(
        &self,
        backend: &mut CpuBackend,
        state: &mut CpuBuffer,
        shape: GatedDeltaShape,
    ) -> CpuBuffer {
        let query = upload(backend, &self.query);
        let key = upload(backend, &self.key);
        let value = upload(backend, &self.value);
        let log_decay = upload(backend, &self.decay);
        let beta = upload(backend, &self.beta);
        let mut output = backend
            .allocate(BufferLayout::f32(shape.value_elements()).unwrap())
            .unwrap();
        backend
            .recurrent_gated_delta(
                GatedDeltaStep {
                    query: &query,
                    key: &key,
                    value: &value,
                    log_decay: &log_decay,
                    beta: &beta,
                },
                state,
                &mut output,
                shape,
            )
            .unwrap();
        output
    }
}

fn normalized(values: &[f32]) -> Vec<f64> {
    let denominator = (values
        .iter()
        .map(|value| f64::from(*value).powi(2))
        .sum::<f64>()
        + 1e-6)
        .sqrt();
    values
        .iter()
        .map(|value| f64::from(*value) / denominator)
        .collect()
}

// The oracle multiplies the dense affine transition matrix in FP64.
// It does not use the implementation's decayed-state prediction or delta.
fn affine_oracle(
    inputs: &Inputs,
    previous: &[f64],
    shape: GatedDeltaShape,
) -> (Vec<f64>, Vec<f64>) {
    let mut state = vec![0.0; previous.len()];
    let mut output = vec![0.0; shape.value_elements()];
    for head in 0..shape.value_heads() {
        let key_head = head / (shape.value_heads() / shape.key_heads());
        let key_range = key_head * shape.key_dim()..(key_head + 1) * shape.key_dim();
        let key = normalized(&inputs.key[key_range.clone()]);
        let query = normalized(&inputs.query[key_range]);
        let beta = f64::from(inputs.beta[head]);
        let decay = f64::from(inputs.decay[head]).exp();
        let start = head * shape.key_dim() * shape.value_dim();
        let before = &previous[start..start + shape.key_dim() * shape.value_dim()];
        let after = &mut state[start..start + before.len()];
        affine_head(
            &key,
            &inputs.value[head * shape.value_dim()..(head + 1) * shape.value_dim()],
            before,
            after,
            beta,
            decay,
        );
        for column in 0..shape.value_dim() {
            output[head * shape.value_dim() + column] = query
                .iter()
                .enumerate()
                .map(|(row, value)| value * after[row * shape.value_dim() + column])
                .sum::<f64>()
                / (shape.key_dim() as f64).sqrt();
        }
    }
    (state, output)
}

fn affine_head(
    key: &[f64],
    value: &[f32],
    before: &[f64],
    after: &mut [f64],
    beta: f64,
    decay: f64,
) {
    for row in 0..key.len() {
        for column in 0..value.len() {
            let transformed = (0..key.len())
                .map(|inner| {
                    let identity = f64::from(row == inner);
                    let transition = decay * (identity - beta * key[row] * key[inner]);
                    transition * before[inner * value.len() + column]
                })
                .sum::<f64>();
            after[row * value.len() + column] =
                transformed + beta * key[row] * f64::from(value[column]);
        }
    }
}

fn assert_near(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (f64::from(*actual) - expected).abs() <= 1e-5 * expected.abs().max(1.0),
            "{actual} vs {expected}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn gated_delta_matches_independent_affine_oracle(
        key_heads in 1_usize..4,
        group in 1_usize..4,
        key_dim in 1_usize..5,
        value_dim in 1_usize..5,
        tokens in 1_usize..9,
        seed in 0_usize..100,
    ) {
        let shape = GatedDeltaShape::new(key_heads, key_heads * group, key_dim, value_dim).unwrap();
        let mut backend = CpuBackend::new();
        let initial = values(shape.state_elements(), seed + 7);
        let mut state = upload(&mut backend, &initial);
        let mut reference: Vec<f64> = initial.iter().copied().map(f64::from).collect();
        for token in 0..tokens {
            let inputs = Inputs::new(shape, seed + token);
            let output = inputs.run(&mut backend, &mut state, shape);
            let (expected_state, expected_output) = affine_oracle(&inputs, &reference, shape);
            assert_near(state.f32().unwrap(), &expected_state);
            assert_near(output.f32().unwrap(), &expected_output);
            reference = expected_state;
        }
    }
}

#[test]
fn zero_keys_and_gate_extremes_match_affine_oracle() {
    let shape = GatedDeltaShape::new(1, 3, 2, 2).unwrap();
    let mut inputs = Inputs::new(shape, 17);
    inputs.query.fill(0.0);
    inputs.key.fill(0.0);
    inputs.beta = vec![0.0, 0.5, 1.0];
    inputs.decay = vec![0.0, -1.0, f32::NEG_INFINITY];
    let initial = values(shape.state_elements(), 9);
    let expected = affine_oracle(
        &inputs,
        &initial.iter().copied().map(f64::from).collect::<Vec<_>>(),
        shape,
    );
    let mut backend = CpuBackend::new();
    let mut state = upload(&mut backend, &initial);
    let output = inputs.run(&mut backend, &mut state, shape);
    assert_near(state.f32().unwrap(), &expected.0);
    assert_near(output.f32().unwrap(), &expected.1);
}

#[test]
fn invalid_gate_does_not_modify_state_or_output() {
    let mut backend = CpuBackend::new();
    let one = upload(&mut backend, &[1.0]);
    let invalid = upload(&mut backend, &[f32::NAN]);
    let mut state = upload(&mut backend, &[7.0]);
    let mut output = upload(&mut backend, &[11.0]);
    let shape = GatedDeltaShape::new(1, 1, 1, 1).unwrap();
    let result = backend.recurrent_gated_delta(
        GatedDeltaStep {
            query: &one,
            key: &one,
            value: &one,
            log_decay: &invalid,
            beta: &one,
        },
        &mut state,
        &mut output,
        shape,
    );
    assert!(result.is_err());
    assert_eq!(state.f32().unwrap(), &[7.0]);
    assert_eq!(output.f32().unwrap(), &[11.0]);
}

#[test]
fn wrong_output_shape_does_not_modify_state() {
    let mut backend = CpuBackend::new();
    let one = upload(&mut backend, &[1.0]);
    let zero = upload(&mut backend, &[0.0]);
    let mut state = upload(&mut backend, &[7.0]);
    let mut output = upload(&mut backend, &[11.0, 13.0]);
    let shape = GatedDeltaShape::new(1, 1, 1, 1).unwrap();
    let result = backend.recurrent_gated_delta(
        GatedDeltaStep {
            query: &one,
            key: &one,
            value: &one,
            log_decay: &zero,
            beta: &one,
        },
        &mut state,
        &mut output,
        shape,
    );
    assert!(result.is_err());
    assert_eq!(state.f32().unwrap(), &[7.0]);
    assert_eq!(output.f32().unwrap(), &[11.0, 13.0]);
}

#[test]
fn invalid_beta_and_positive_decay_are_rejected() {
    for beta in [f32::NAN, f32::INFINITY, -0.01, 1.01] {
        assert!(validate_gates(&[0.0], &[beta]).is_err());
    }
    for decay in [f32::NAN, f32::INFINITY, 0.01] {
        assert!(validate_gates(&[decay], &[0.5]).is_err());
    }
}

#[test]
fn invalid_convolution_output_preserves_history() {
    let mut backend = CpuBackend::new();
    let shape = CausalConvShape::new(2, 2).unwrap();
    let input = upload(&mut backend, &[1.0, 2.0]);
    let weights = upload(&mut backend, &[1.0, 1.0, 1.0, 1.0]);
    let mut history = upload(&mut backend, &[3.0, 4.0, 5.0, 6.0]);
    let mut output = upload(&mut backend, &[11.0]);
    assert!(backend
        .causal_conv_silu(&input, &weights, &mut history, &mut output, shape)
        .is_err());
    assert_eq!(history.f32().unwrap(), &[3.0, 4.0, 5.0, 6.0]);
    assert_eq!(output.f32().unwrap(), &[11.0]);
}

#[test]
fn causal_convolution_matches_direct_finite_sum() {
    for width in [1, 2, 4] {
        check_convolution(width);
    }
}

fn check_convolution(width: usize) {
    let shape = CausalConvShape::new(3, width).unwrap();
    let mut backend = CpuBackend::new();
    let weights = values(shape.state_elements(), 3);
    let kernel = upload(&mut backend, &weights);
    let rows: Vec<_> = (0..9).map(|seed| values(shape.channels(), seed)).collect();
    let mut history = backend
        .allocate(BufferLayout::f32(shape.state_elements()).unwrap())
        .unwrap();
    let mut output = backend
        .allocate(BufferLayout::f32(shape.channels()).unwrap())
        .unwrap();
    for time in 0..rows.len() {
        let input = upload(&mut backend, &rows[time]);
        backend
            .causal_conv_silu(&input, &kernel, &mut history, &mut output, shape)
            .unwrap();
        let expected = convolution_oracle(&rows, &weights, time, shape);
        assert_near(output.f32().unwrap(), &expected);
    }
}

fn convolution_oracle(
    rows: &[Vec<f32>],
    weights: &[f32],
    time: usize,
    shape: CausalConvShape,
) -> Vec<f64> {
    (0..shape.channels())
        .map(|channel| {
            let sum = (0..shape.kernel_width())
                .map(|lag| {
                    let input = time
                        .checked_sub(lag)
                        .map_or(0.0, |position| f64::from(rows[position][channel]));
                    let weight =
                        weights[channel * shape.kernel_width() + shape.kernel_width() - 1 - lag];
                    input * f64::from(weight)
                })
                .sum::<f64>();
            sum / (1.0 + (-sum).exp())
        })
        .collect()
}
