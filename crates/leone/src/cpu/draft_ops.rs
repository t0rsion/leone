use crate::cpu::math;
mod attention;
pub(super) use attention::block_attention;
mod dflash2;
pub(super) use dflash2::{conditional_selector, grouped_dynamic_convolution, selector_top_k};

use super::{check_layout, CpuBackend, CpuBuffer};
use crate::backend::{
    DenseProjection, DraftExecutionPlan, DraftExecutionSpec, DraftRotaryBatch, F32RowCopy,
};
use crate::{Backend, BackendError, BufferLayout, MemoryClass};

fn input(buffer: &CpuBuffer, layout: BufferLayout) -> Result<&[f32], BackendError> {
    check_layout("draft FP32 input", layout, buffer.layout)?;
    buffer.f32()
}

fn output(buffer: &mut CpuBuffer, layout: BufferLayout) -> Result<&mut [f32], BackendError> {
    check_layout("draft FP32 output", layout, buffer.layout)?;
    buffer.f32_mut()
}

fn finite(values: &[f32]) -> Result<(), BackendError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(BackendError::operation(
            "draft activation validation",
            "arithmetic inputs must be finite",
        ));
    }
    Ok(())
}

fn finite_output(values: &[f32]) -> Result<(), BackendError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(BackendError::operation(
            "draft activation validation",
            "arithmetic output must be finite",
        ));
    }
    Ok(())
}

fn bf16(value: &[u8]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([value[0], value[1]])) << 16)
}

fn finite_bf16(values: &[u8]) -> Result<(), BackendError> {
    if values.chunks_exact(2).any(|word| !bf16(word).is_finite()) {
        return Err(BackendError::operation(
            "draft activation validation",
            "arithmetic inputs must be finite",
        ));
    }
    Ok(())
}

pub(super) fn dense_project(
    weights: &CpuBuffer,
    values: &CpuBuffer,
    destination: &mut CpuBuffer,
    shape: DenseProjection,
) -> Result<(), BackendError> {
    check_layout("draft BF16 matrix", shape.matrix().layout(), weights.layout)?;
    let weights = weights.bytes()?;
    let values = input(values, shape.input_layout())?;
    let destination = output(destination, shape.output_layout())?;
    finite(values)?;
    finite_bf16(weights)?;
    project_rows(weights, values, destination, shape);
    finite_output(destination)
}

fn project_rows(weights: &[u8], values: &[f32], destination: &mut [f32], shape: DenseProjection) {
    let width = shape.matrix().columns();
    for (row, output) in values
        .chunks_exact(width)
        .zip(destination.chunks_exact_mut(shape.matrix().rows()))
    {
        for (weights, output) in weights.chunks_exact(width * 2).zip(output) {
            *output = weights
                .chunks_exact(2)
                .zip(row)
                .map(|(weight, value)| bf16(weight) * value)
                .sum();
        }
    }
}

pub(super) fn copy_f32_rows(
    source: &CpuBuffer,
    destination: &mut CpuBuffer,
    copy: F32RowCopy,
) -> Result<(), BackendError> {
    let source = source.f32()?;
    let destination = destination.f32_mut()?;
    check_extent(
        "draft row copy source",
        source.len(),
        copy.source_elements(),
    )?;
    check_extent(
        "draft row copy destination",
        destination.len(),
        copy.destination_elements(),
    )?;
    for row in 0..copy.rows() {
        let source_start = copy.source_offset() + row * copy.source_stride();
        let destination_start = copy.destination_offset() + row * copy.destination_stride();
        destination[destination_start..destination_start + copy.width()]
            .copy_from_slice(&source[source_start..source_start + copy.width()]);
    }
    Ok(())
}

fn check_extent(name: &'static str, actual: usize, expected: usize) -> Result<(), BackendError> {
    if actual < expected {
        return Err(BackendError::SizeMismatch {
            name,
            expected,
            actual,
        });
    }
    Ok(())
}

fn inverse(spec: DraftExecutionSpec, pair: usize) -> f32 {
    math::rope_pow(spec.theta(), 2.0 * pair as f32 / spec.head_dim() as f32).recip()
}

fn frequency_error() -> BackendError {
    BackendError::operation(
        "prepare draft rotary",
        "frequencies must be finite and positive",
    )
}

pub(super) fn prepare_execution(
    backend: &mut CpuBackend,
    spec: DraftExecutionSpec,
) -> Result<DraftExecutionPlan<CpuBuffer>, BackendError> {
    let count = spec.frequency_layout().elements();
    if (0..count).any(|pair| !inverse(spec, pair).is_finite() || inverse(spec, pair) <= 0.0) {
        return Err(frequency_error());
    }
    let mut buffer =
        backend.allocate_classified(spec.frequency_layout(), MemoryClass::ModelWeight)?;
    for (pair, value) in buffer.f32_mut()?.iter_mut().enumerate() {
        *value = inverse(spec, pair);
    }
    let validation =
        backend.allocate_classified(BufferLayout::u32(1)?, MemoryClass::BackendScratch)?;
    Ok(DraftExecutionPlan::from_buffers(spec, buffer, validation))
}

pub(super) fn validate_plan(
    backend: &CpuBackend,
    plan: &DraftExecutionPlan<CpuBuffer>,
) -> Result<(), BackendError> {
    check_layout(
        "draft validation binding",
        BufferLayout::u32(1)?,
        plan.validation().layout,
    )?;
    if !plan.validation().allocation.belongs_to(&backend.memory)
        || !plan.frequencies().allocation.belongs_to(&backend.memory)
    {
        return Err(BackendError::operation(
            "draft execution",
            "execution plan belongs to a different backend",
        ));
    }
    input(plan.frequencies(), plan.spec().frequency_layout())?;
    Ok(())
}

pub(super) fn rotary(
    values: &mut CpuBuffer,
    plan: &DraftExecutionPlan<CpuBuffer>,
    batch: DraftRotaryBatch,
) -> Result<(), BackendError> {
    batch.validate_plan(plan)?;
    let frequencies = input(plan.frequencies(), plan.spec().frequency_layout())?;
    let values = output(values, batch.layout())?;
    finite(values)?;
    if frequencies
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(frequency_error());
    }
    validate_phases(frequencies, batch)?;
    rotate(values, frequencies, batch);
    finite_output(values)
}

fn validate_phases(frequencies: &[f32], batch: DraftRotaryBatch) -> Result<(), BackendError> {
    let invalid = (batch.start()..batch.start() + batch.rows()).any(|position| {
        frequencies
            .iter()
            .any(|frequency| !(position as f32 * frequency).is_finite())
    });
    if invalid {
        return Err(BackendError::operation(
            "apply draft rotary",
            "rotary phase must be finite",
        ));
    }
    Ok(())
}

fn rotate(values: &mut [f32], frequencies: &[f32], batch: DraftRotaryBatch) {
    let width = batch.spec().head_dim();
    for (row, values) in values.chunks_exact_mut(batch.heads() * width).enumerate() {
        for head in values.chunks_exact_mut(width) {
            rotate_head(head, frequencies, batch.start() + row);
        }
    }
}

fn rotate_head(head: &mut [f32], frequencies: &[f32], position: usize) {
    let half = frequencies.len();
    for (pair, frequency) in frequencies.iter().enumerate() {
        let (sin, cos) = math::sin_cos(position as f32 * frequency);
        let (left, right) = (head[pair], head[pair + half]);
        head[pair] = left * cos - right * sin;
        head[pair + half] = right * cos + left * sin;
    }
}

#[cfg(test)]
#[path = "draft_ops_tests.rs"]
mod tests;

#[cfg(test)]
pub(super) use tests::{buffer, count, floats};
