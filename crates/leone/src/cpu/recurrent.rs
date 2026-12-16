use super::CpuBuffer;
use crate::backend::exact_len;
use crate::cpu::math;
use crate::{BackendError, CausalConvShape, GatedDeltaShape, GatedDeltaStep};

mod transition;
pub(super) use transition::{causal_conv_silu_into, gated_delta_into};

pub(super) fn gated_delta(
    step: GatedDeltaStep<'_, CpuBuffer>,
    state: &mut CpuBuffer,
    output: &mut CpuBuffer,
    shape: GatedDeltaShape,
) -> Result<(), BackendError> {
    let inputs = DeltaInputs::new(step, shape)?;
    let state = state.f32_mut()?;
    let output = output.f32_mut()?;
    exact_len("gated delta state", shape.state_elements(), state.len())?;
    exact_len("gated delta output", shape.value_elements(), output.len())?;
    let state_head_elements = shape.key_dim() * shape.value_dim();
    for head in 0..shape.value_heads() {
        let start = head * state_head_elements;
        let state = &mut state[start..start + state_head_elements];
        let output = &mut output[head * shape.value_dim()..(head + 1) * shape.value_dim()];
        update_head(inputs.head(head, shape), state, output);
    }
    Ok(())
}

struct DeltaInputs<'a> {
    query: &'a [f32],
    key: &'a [f32],
    value: &'a [f32],
    log_decay: &'a [f32],
    beta: &'a [f32],
}

impl<'a> DeltaInputs<'a> {
    fn new(
        step: GatedDeltaStep<'a, CpuBuffer>,
        shape: GatedDeltaShape,
    ) -> Result<Self, BackendError> {
        let inputs = Self {
            query: step.query.f32()?,
            key: step.key.f32()?,
            value: step.value.f32()?,
            log_decay: step.log_decay.f32()?,
            beta: step.beta.f32()?,
        };
        inputs.validate(shape)?;
        Ok(inputs)
    }

    fn validate(&self, shape: GatedDeltaShape) -> Result<(), BackendError> {
        exact_len(
            "gated delta query",
            shape.query_elements(),
            self.query.len(),
        )?;
        exact_len("gated delta key", shape.query_elements(), self.key.len())?;
        exact_len(
            "gated delta value",
            shape.value_elements(),
            self.value.len(),
        )?;
        exact_len(
            "gated delta decay",
            shape.value_heads(),
            self.log_decay.len(),
        )?;
        exact_len("gated delta beta", shape.value_heads(), self.beta.len())?;
        validate_gates(self.log_decay, self.beta)
    }

    fn head(&self, head: usize, shape: GatedDeltaShape) -> DeltaHead<'_> {
        let group = shape.value_heads() / shape.key_heads();
        let start = (head / group) * shape.key_dim();
        let query = &self.query[start..start + shape.key_dim()];
        let key = &self.key[start..start + shape.key_dim()];
        DeltaHead {
            query,
            key,
            value: &self.value[head * shape.value_dim()..(head + 1) * shape.value_dim()],
            decay: math::exp(self.log_decay[head]),
            beta: self.beta[head],
            query_scale: inverse_norm(query) / (shape.key_dim() as f32).sqrt(),
            key_scale: inverse_norm(key),
        }
    }
}

fn validate_gates(log_decay: &[f32], beta: &[f32]) -> Result<(), BackendError> {
    if log_decay.iter().any(|value| value.is_nan() || *value > 0.0) {
        return Err(BackendError::operation(
            "gated delta update",
            "log decay entries must be nonpositive",
        ));
    }
    if beta.iter().any(|value| !(0.0..=1.0).contains(value)) {
        return Err(BackendError::operation(
            "gated delta update",
            "beta entries must lie in [0, 1]",
        ));
    }
    Ok(())
}

fn inverse_norm(values: &[f32]) -> f32 {
    (values.iter().map(|value| value * value).sum::<f32>() + 1e-6)
        .sqrt()
        .recip()
}

struct DeltaHead<'a> {
    query: &'a [f32],
    key: &'a [f32],
    value: &'a [f32],
    decay: f32,
    beta: f32,
    query_scale: f32,
    key_scale: f32,
}

fn update_head(head: DeltaHead<'_>, state: &mut [f32], output: &mut [f32]) {
    let width = head.value.len();
    for (column, output) in output.iter_mut().enumerate() {
        let predicted = decay_and_predict(&head, state, column, width);
        let correction = (head.value[column] - predicted) * head.beta;
        *output = update_and_read(&head, state, column, width, correction);
    }
}

fn decay_and_predict(head: &DeltaHead<'_>, state: &mut [f32], column: usize, width: usize) -> f32 {
    let mut predicted = 0.0;
    for (row, key) in head.key.iter().enumerate() {
        let cell = &mut state[row * width + column];
        *cell *= head.decay;
        predicted += *cell * (*key * head.key_scale);
    }
    predicted
}

fn update_and_read(
    head: &DeltaHead<'_>,
    state: &mut [f32],
    column: usize,
    width: usize,
    correction: f32,
) -> f32 {
    let mut output = 0.0;
    for (row, (key, query)) in head.key.iter().zip(head.query).enumerate() {
        let cell = &mut state[row * width + column];
        *cell += (*key * head.key_scale) * correction;
        output += *cell * (*query * head.query_scale);
    }
    output
}

pub(super) fn causal_conv_silu(
    input: &CpuBuffer,
    weights: &CpuBuffer,
    history: &mut CpuBuffer,
    output: &mut CpuBuffer,
    shape: CausalConvShape,
) -> Result<(), BackendError> {
    let ConvolutionBuffers {
        input,
        weights,
        history,
        output,
    } = ConvolutionBuffers::new(input, weights, history, output, shape)?;
    let width = shape.kernel_width();
    for (channel, row) in history.chunks_exact_mut(width).enumerate() {
        row.copy_within(1.., 0);
        row[width - 1] = input[channel];
        let weights = &weights[channel * width..(channel + 1) * width];
        let sum = row
            .iter()
            .zip(weights)
            .map(|(value, weight)| value * weight)
            .sum::<f32>();
        output[channel] = sum / (1.0 + math::exp(-sum));
    }
    Ok(())
}

struct ConvolutionBuffers<'a> {
    input: &'a [f32],
    weights: &'a [f32],
    history: &'a mut [f32],
    output: &'a mut [f32],
}

impl<'a> ConvolutionBuffers<'a> {
    fn new(
        input: &'a CpuBuffer,
        weights: &'a CpuBuffer,
        history: &'a mut CpuBuffer,
        output: &'a mut CpuBuffer,
        shape: CausalConvShape,
    ) -> Result<Self, BackendError> {
        let input = input.f32()?;
        let weights = weights.f32()?;
        let history = history.f32_mut()?;
        let output = output.f32_mut()?;
        exact_len("causal convolution input", shape.channels(), input.len())?;
        exact_len(
            "causal convolution weights",
            shape.state_elements(),
            weights.len(),
        )?;
        exact_len(
            "causal convolution history",
            shape.state_elements(),
            history.len(),
        )?;
        exact_len("causal convolution output", shape.channels(), output.len())?;
        Ok(Self {
            input,
            weights,
            history,
            output,
        })
    }
}

#[cfg(test)]
#[path = "recurrent_tests.rs"]
mod tests;
