mod selector;
pub(in crate::cpu) use selector::{conditional_selector, selector_top_k};

use super::{bf16, finite, finite_bf16, finite_output, input, output};
use crate::backend::{DraftConvPhase, GroupedConvInputs, GroupedConvShape};
use crate::cpu::{check_layout, CpuBuffer};
use crate::BackendError;

pub(in crate::cpu) fn grouped_dynamic_convolution(
    inputs: GroupedConvInputs<'_, CpuBuffer>,
    destination: &mut CpuBuffer,
    shape: GroupedConvShape,
    phase: DraftConvPhase,
) -> Result<(), BackendError> {
    let values = input(inputs.input, shape.activation_layout())?;
    let dynamic = input(inputs.dynamic, shape.dynamic_layout())?;
    let base = base_weights(inputs.base, shape)?;
    let destination = output(destination, shape.activation_layout())?;
    finite(values)?;
    finite(dynamic)?;
    convolve(values, dynamic, base, destination, shape, phase);
    finite_output(destination)
}

fn base_weights(base: &CpuBuffer, shape: GroupedConvShape) -> Result<&[u8], BackendError> {
    check_layout(
        "draft convolution base weights",
        shape.base_layout(),
        base.layout,
    )?;
    let bytes = base.bytes()?;
    finite_bf16(bytes)?;
    Ok(bytes)
}

fn convolve(
    values: &[f32],
    dynamic: &[f32],
    base: &[u8],
    destination: &mut [f32],
    shape: GroupedConvShape,
    phase: DraftConvPhase,
) {
    for (row, destination) in destination.chunks_exact_mut(shape.hidden()).enumerate() {
        for (channel, output) in destination.iter_mut().enumerate() {
            *output = convolve_channel(values, dynamic, base, shape, phase, row, channel);
        }
    }
}

fn convolve_channel(
    values: &[f32],
    dynamic: &[f32],
    base: &[u8],
    shape: GroupedConvShape,
    phase: DraftConvPhase,
    row: usize,
    channel: usize,
) -> f32 {
    let mut result = 0.0;
    for offset in 0..shape.kernel().min(row + 1) {
        let value = values[(row - offset) * shape.hidden() + channel];
        let base_index = (phase.index() * shape.kernel() + offset) * shape.hidden() + channel;
        let dynamic_index = ((row * 2 + phase.index()) * shape.kernel() + offset) * shape.groups()
            + channel / shape.group_size();
        result += bf16(&base[base_index * 2..base_index * 2 + 2]) * value;
        result = dynamic[dynamic_index].mul_add(value, result);
    }
    result
}
