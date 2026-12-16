use super::CpuBuffer;
use crate::backend::{
    exact_len, validate_positive, HeadDirection, HeadLayout, HeadNormRopeShape, QueryGateShape,
    RecurrentGateInputs,
};
use crate::cpu::math;
use crate::{BackendError, VectorShape};

fn input(buffer: &CpuBuffer, elements: usize) -> Result<&[f32], BackendError> {
    let values = buffer.f32()?;
    exact_len("hybrid activation buffer", elements, values.len())?;
    Ok(values)
}

fn output(buffer: &mut CpuBuffer, elements: usize) -> Result<&mut [f32], BackendError> {
    let values = buffer.f32_mut()?;
    exact_len("hybrid activation output", elements, values.len())?;
    Ok(values)
}

fn finite_inputs(inputs: &[&[f32]]) -> Result<(), BackendError> {
    if inputs
        .iter()
        .any(|values| values.iter().any(|value| !value.is_finite()))
    {
        return Err(BackendError::operation(
            "hybrid activation validation",
            "arithmetic inputs must be finite",
        ));
    }
    Ok(())
}

fn finite_output(values: &[f32]) -> Result<(), BackendError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(BackendError::operation(
            "hybrid activation validation",
            "arithmetic output must be finite",
        ));
    }
    Ok(())
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + math::exp(-value))
}

pub(super) fn split_query_gate(
    packed: &CpuBuffer,
    query: &mut CpuBuffer,
    gate: &mut CpuBuffer,
    shape: QueryGateShape,
) -> Result<(), BackendError> {
    let packed = input(packed, shape.packed_elements())?;
    let query = output(query, shape.elements())?;
    let gate = output(gate, shape.elements())?;
    let width = shape.head_dim();
    for ((packed, query), gate) in packed
        .chunks_exact(2 * width)
        .zip(query.chunks_exact_mut(width))
        .zip(gate.chunks_exact_mut(width))
    {
        query.copy_from_slice(&packed[..width]);
        gate.copy_from_slice(&packed[width..]);
    }
    Ok(())
}

pub(super) fn sigmoid_gate(
    values: &CpuBuffer,
    gate: &CpuBuffer,
    destination: &mut CpuBuffer,
    shape: VectorShape,
) -> Result<(), BackendError> {
    let count = shape.elements()?;
    let values = input(values, count)?;
    let gate = input(gate, count)?;
    let destination = output(destination, count)?;
    finite_inputs(&[values, gate])?;
    for ((value, gate), output) in values.iter().zip(gate).zip(destination) {
        *output = value * sigmoid(*gate);
    }
    Ok(())
}

pub(super) fn head_norm_rope(
    values: &CpuBuffer,
    weights: &CpuBuffer,
    destination: &mut CpuBuffer,
    shape: HeadNormRopeShape,
    positions: [usize; 3],
) -> Result<(), BackendError> {
    let values = input(values, shape.vectors().elements()?)?;
    let weights = input(weights, shape.head_dim())?;
    let destination = output(destination, values.len())?;
    finite_inputs(&[values, weights])?;
    validate_phases(shape, positions)?;
    norm_rows(
        values,
        weights,
        destination,
        shape.vectors(),
        shape.epsilon(),
    );
    rotate(destination, shape, positions);
    finite_output(destination)
}

fn phase(shape: HeadNormRopeShape, pair: usize, positions: [usize; 3]) -> f32 {
    let axis = pair % 3;
    let axis = if axis > 0 && pair / 3 < shape.sections()[axis] {
        axis
    } else {
        0
    };
    let exponent = 2.0 * pair as f32 / shape.rotary_dim() as f32;
    let inverse_frequency = math::rope_pow(shape.theta(), exponent).recip();
    positions[axis] as f32 * inverse_frequency
}

fn validate_phases(shape: HeadNormRopeShape, positions: [usize; 3]) -> Result<(), BackendError> {
    if (0..shape.rotary_dim() / 2).any(|pair| !phase(shape, pair, positions).is_finite()) {
        return Err(BackendError::operation(
            "hybrid head norm rotary",
            "rotary phase must be finite",
        ));
    }
    Ok(())
}

fn rotate(values: &mut [f32], shape: HeadNormRopeShape, positions: [usize; 3]) {
    let half = shape.rotary_dim() / 2;
    for head in values.chunks_exact_mut(shape.head_dim()) {
        for pair in 0..half {
            let angle = phase(shape, pair, positions);
            let (sin, cos) = math::sin_cos(angle);
            let left = head[pair];
            let right = head[pair + half];
            head[pair] = left * cos - right * sin;
            head[pair + half] = right * cos + left * sin;
        }
    }
}

fn norm_rows(
    values: &[f32],
    weights: &[f32],
    destination: &mut [f32],
    shape: VectorShape,
    epsilon: f32,
) {
    let width = shape.columns();
    for (row, output) in values
        .chunks_exact(width)
        .zip(destination.chunks_exact_mut(width))
    {
        let mean = row.iter().map(|value| value * value).sum::<f32>() / width as f32;
        let inverse = (mean + epsilon).sqrt().recip();
        for ((value, weight), output) in row.iter().zip(weights).zip(output) {
            // Normalization precedes scale multiplication, including square-sum overflow.
            *output = (*value * inverse) * weight;
        }
    }
}

pub(super) fn unpack_recurrent_qkv(
    packed: &CpuBuffer,
    query: &mut CpuBuffer,
    key: &mut CpuBuffer,
    value: &mut CpuBuffer,
    layout: HeadLayout,
) -> Result<(), BackendError> {
    let packed = input(packed, layout.packed_qkv_elements())?;
    let width = layout.delta().query_elements();
    let query = output(query, width)?;
    let key = output(key, width)?;
    let value = output(value, layout.delta().value_elements())?;
    query.copy_from_slice(&packed[..width]);
    key.copy_from_slice(&packed[width..2 * width]);
    reorder_values(
        &packed[2 * width..],
        value,
        layout,
        HeadDirection::StoredToGrouped,
    )
}

pub(super) fn reorder_recurrent_values(
    values: &CpuBuffer,
    destination: &mut CpuBuffer,
    layout: HeadLayout,
    direction: HeadDirection,
) -> Result<(), BackendError> {
    let values = input(values, layout.delta().value_elements())?;
    let destination = output(destination, values.len())?;
    reorder_values(values, destination, layout, direction)
}

fn reorder_values(
    values: &[f32],
    destination: &mut [f32],
    layout: HeadLayout,
    direction: HeadDirection,
) -> Result<(), BackendError> {
    let width = layout.delta().value_dim();
    for grouped in 0..layout.delta().value_heads() {
        let stored = layout.stored_head(grouped)?;
        let (source, target) = match direction {
            HeadDirection::StoredToGrouped => (stored, grouped),
            HeadDirection::GroupedToStored => (grouped, stored),
        };
        destination[target * width..(target + 1) * width]
            .copy_from_slice(&values[source * width..(source + 1) * width]);
    }
    Ok(())
}

struct GateInputs<'a> {
    alpha: &'a [f32],
    beta: &'a [f32],
    negative_exp_a: &'a [f32],
    dt_bias: &'a [f32],
}

impl<'a> GateInputs<'a> {
    fn new(inputs: RecurrentGateInputs<'a, CpuBuffer>, count: usize) -> Result<Self, BackendError> {
        Ok(Self {
            alpha: input(inputs.alpha, count)?,
            beta: input(inputs.beta, count)?,
            negative_exp_a: input(inputs.negative_exp_a, count)?,
            dt_bias: input(inputs.dt_bias, count)?,
        })
    }

    fn validate(&self) -> Result<(), BackendError> {
        finite_inputs(&[self.alpha, self.beta, self.negative_exp_a, self.dt_bias])?;
        if self.negative_exp_a.iter().any(|value| *value > 0.0) {
            return Err(BackendError::operation(
                "form recurrent gates",
                "negative exponential entries must be nonpositive",
            ));
        }
        if (0..self.alpha.len()).any(|head| self.decay(head).is_nan()) {
            return Err(BackendError::operation(
                "form recurrent gates",
                "computed log decay contains NaN",
            ));
        }
        Ok(())
    }

    fn decay(&self, stored: usize) -> f32 {
        let value = self.alpha[stored] + self.dt_bias[stored];
        let softplus = value.max(0.0) + math::ln_1p(math::exp(-value.abs()));
        self.negative_exp_a[stored] * softplus
    }
}

pub(super) fn recurrent_gates(
    inputs: RecurrentGateInputs<'_, CpuBuffer>,
    log_decay: &mut CpuBuffer,
    beta: &mut CpuBuffer,
    layout: HeadLayout,
) -> Result<(), BackendError> {
    let count = layout.delta().value_heads();
    let inputs = GateInputs::new(inputs, count)?;
    let log_decay = output(log_decay, count)?;
    let beta = output(beta, count)?;
    inputs.validate()?;
    for grouped in 0..count {
        let stored = layout.stored_head(grouped)?;
        log_decay[grouped] = inputs.decay(stored);
        beta[grouped] = sigmoid(inputs.beta[stored]);
    }
    Ok(())
}

pub(super) fn gated_rms_norm(
    values: &CpuBuffer,
    gate: &CpuBuffer,
    weights: &CpuBuffer,
    destination: &mut CpuBuffer,
    shape: VectorShape,
    epsilon: f32,
) -> Result<(), BackendError> {
    validate_positive("hybrid RMSNorm epsilon", epsilon)?;
    let count = shape.elements()?;
    let values = input(values, count)?;
    let gate = input(gate, count)?;
    let weights = input(weights, shape.columns())?;
    let destination = output(destination, count)?;
    finite_inputs(&[values, gate, weights])?;
    norm_rows(values, weights, destination, shape, epsilon);
    for (output, gate) in destination.iter_mut().zip(gate) {
        *output *= gate * sigmoid(*gate);
    }
    finite_output(destination)
}

#[cfg(test)]
#[path = "hybrid_ops_tests.rs"]
mod tests;
