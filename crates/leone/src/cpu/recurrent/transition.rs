use super::{CpuBuffer, DeltaHead, DeltaInputs};
use crate::backend::exact_len;
use crate::cpu::math;
use crate::{BackendError, CausalConvShape, GatedDeltaShape, GatedDeltaStep};

fn input<'a>(
    buffer: &'a CpuBuffer,
    elements: usize,
    field: &'static str,
) -> Result<&'a [f32], BackendError> {
    let values = buffer.f32()?;
    exact_len(field, elements, values.len())?;
    Ok(values)
}

fn output<'a>(
    buffer: &'a mut CpuBuffer,
    elements: usize,
    field: &'static str,
) -> Result<&'a mut [f32], BackendError> {
    let values = buffer.f32_mut()?;
    exact_len(field, elements, values.len())?;
    Ok(values)
}

pub(in crate::cpu) fn gated_delta_into(
    step: GatedDeltaStep<'_, CpuBuffer>,
    previous: &CpuBuffer,
    next: &mut CpuBuffer,
    destination: &mut CpuBuffer,
    shape: GatedDeltaShape,
) -> Result<(), BackendError> {
    let inputs = DeltaInputs::new(step, shape)?;
    let previous = input(
        previous,
        shape.state_elements(),
        "previous gated delta state",
    )?;
    let next = output(next, shape.state_elements(), "next gated delta state")?;
    let destination = output(destination, shape.value_elements(), "gated delta output")?;
    let head_elements = shape.key_dim() * shape.value_dim();
    for (head, (before, after)) in previous
        .chunks_exact(head_elements)
        .zip(next.chunks_exact_mut(head_elements))
        .enumerate()
    {
        let start = head * shape.value_dim();
        update_head(
            inputs.head(head, shape),
            before,
            after,
            &mut destination[start..start + shape.value_dim()],
        );
    }
    Ok(())
}

fn update_head(head: DeltaHead<'_>, previous: &[f32], next: &mut [f32], output: &mut [f32]) {
    let width = head.value.len();
    for (column, output) in output.iter_mut().enumerate() {
        let predicted = predict(&head, previous, column, width);
        let correction = (head.value[column] - predicted) * head.beta;
        *output = update_and_read(&head, previous, next, column, correction);
    }
}

fn predict(head: &DeltaHead<'_>, previous: &[f32], column: usize, width: usize) -> f32 {
    let mut predicted = 0.0;
    for (row, key) in head.key.iter().enumerate() {
        let decayed = previous[row * width + column] * head.decay;
        predicted += decayed * (*key * head.key_scale);
    }
    predicted
}

fn update_and_read(
    head: &DeltaHead<'_>,
    previous: &[f32],
    next: &mut [f32],
    column: usize,
    correction: f32,
) -> f32 {
    let width = head.value.len();
    let mut output = 0.0;
    for (row, (key, query)) in head.key.iter().zip(head.query).enumerate() {
        let index = row * width + column;
        let decayed = previous[index] * head.decay;
        next[index] = decayed + (*key * head.key_scale) * correction;
        output += next[index] * (*query * head.query_scale);
    }
    output
}

pub(in crate::cpu) fn causal_conv_silu_into(
    values: &CpuBuffer,
    weights: &CpuBuffer,
    previous: &CpuBuffer,
    next: &mut CpuBuffer,
    destination: &mut CpuBuffer,
    shape: CausalConvShape,
) -> Result<(), BackendError> {
    let values = input(values, shape.channels(), "causal convolution input")?;
    let weights = input(
        weights,
        shape.state_elements(),
        "causal convolution weights",
    )?;
    let previous = input(
        previous,
        shape.state_elements(),
        "previous convolution history",
    )?;
    let next = output(next, shape.state_elements(), "next convolution history")?;
    let destination = output(destination, shape.channels(), "causal convolution output")?;
    let width = shape.kernel_width();
    for (channel, row) in next.chunks_exact_mut(width).enumerate() {
        let start = channel * width;
        row[..width - 1].copy_from_slice(&previous[start + 1..start + width]);
        row[width - 1] = values[channel];
        let sum = row
            .iter()
            .zip(&weights[start..start + width])
            .map(|(value, weight)| value * weight)
            .sum::<f32>();
        destination[channel] = sum / (1.0 + math::exp(-sum));
    }
    Ok(())
}
