use super::*;

/// The residual width, FFN width, and RMSNorm epsilon of one decoder layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecoderShape {
    hidden: usize,
    intermediate: usize,
    epsilon: f32,
}

impl DecoderShape {
    pub fn new(hidden: usize, intermediate: usize, epsilon: f32) -> Result<Self, BackendError> {
        nonzero("decoder hidden width", hidden)?;
        nonzero("decoder FFN width", intermediate)?;
        validate_positive("decoder RMSNorm epsilon", epsilon)?;
        product(hidden, intermediate)?;
        Ok(Self {
            hidden,
            intermediate,
            epsilon,
        })
    }

    pub const fn hidden(self) -> usize {
        self.hidden
    }
    pub const fn intermediate(self) -> usize {
        self.intermediate
    }
    pub const fn epsilon(self) -> f32 {
        self.epsilon
    }
}

/// Owns direct RMSNorm scales and row-major FFN matrices.
///
/// Gate and up matrices use `[intermediate][hidden]`. Down uses
/// `[hidden][intermediate]`. Layer construction checks every buffer.
#[derive(Debug)]
pub struct DecoderWeights {
    pub input_norm: CpuBuffer,
    pub post_norm: CpuBuffer,
    pub gate: CpuBuffer,
    pub up: CpuBuffer,
    pub down: CpuBuffer,
}

impl DecoderWeights {
    pub(super) fn validate(&self, shape: DecoderShape) -> Result<(), BackendError> {
        let matrix = product(shape.hidden, shape.intermediate)?;
        check_weights(&[
            (&self.input_norm, shape.hidden),
            (&self.post_norm, shape.hidden),
            (&self.gate, matrix),
            (&self.up, matrix),
            (&self.down, matrix),
        ])
    }
}

#[derive(Debug)]
pub(super) struct DecoderScratch {
    pub normalized: CpuBuffer,
    pub mixer_output: CpuBuffer,
    pub residual: CpuBuffer,
    pub post_norm: CpuBuffer,
    pub gate: CpuBuffer,
    pub up: CpuBuffer,
    pub down: CpuBuffer,
}

impl DecoderScratch {
    pub fn new(backend: &mut CpuBackend, shape: DecoderShape) -> Result<Self, BackendError> {
        Ok(Self {
            normalized: allocate(backend, shape.hidden)?,
            mixer_output: allocate(backend, shape.hidden)?,
            residual: allocate(backend, shape.hidden)?,
            post_norm: allocate(backend, shape.hidden)?,
            gate: allocate(backend, shape.intermediate)?,
            up: allocate(backend, shape.intermediate)?,
            down: allocate(backend, shape.hidden)?,
        })
    }

    pub fn finish(
        &mut self,
        input: &CpuBuffer,
        weights: &DecoderWeights,
        shape: DecoderShape,
        output: &mut CpuBuffer,
    ) -> Result<(), BackendError> {
        add(input, &self.mixer_output, &mut self.residual)?;
        norm(
            &self.residual,
            &weights.post_norm,
            &mut self.post_norm,
            shape.hidden,
            shape.epsilon,
        )?;
        project(&weights.gate, &self.post_norm, &mut self.gate)?;
        project(&weights.up, &self.post_norm, &mut self.up)?;
        for (gate, up) in self.gate.f32_mut()?.iter_mut().zip(self.up.f32()?) {
            *gate = silu(*gate) * up;
        }
        project(&weights.down, &self.gate, &mut self.down)?;
        add(&self.residual, &self.down, output)
    }
}

pub(super) fn project(
    weights: &CpuBuffer,
    input: &CpuBuffer,
    output: &mut CpuBuffer,
) -> Result<(), BackendError> {
    let input = input.f32()?;
    let output = output.f32_mut()?;
    let weights = weights.f32()?;
    exact_len(
        "FP32 projection matrix",
        product(input.len(), output.len())?,
        weights.len(),
    )?;
    for (row, destination) in weights.chunks_exact(input.len()).zip(output) {
        *destination = row
            .iter()
            .zip(input)
            .map(|(weight, value)| weight * value)
            .sum();
    }
    Ok(())
}

pub(super) fn norm(
    input: &CpuBuffer,
    weights: &CpuBuffer,
    output: &mut CpuBuffer,
    width: usize,
    epsilon: f32,
) -> Result<(), BackendError> {
    let input = input.f32()?;
    let output = output.f32_mut()?;
    let weights = weights.f32()?;
    for (row, destination) in input
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(width))
    {
        let scale = (row.iter().map(|value| value * value).sum::<f32>() / width as f32 + epsilon)
            .sqrt()
            .recip();
        for ((value, weight), output) in row.iter().zip(weights).zip(destination) {
            *output = (*value * scale) * weight;
        }
    }
    Ok(())
}

fn add(left: &CpuBuffer, right: &CpuBuffer, output: &mut CpuBuffer) -> Result<(), BackendError> {
    for ((left, right), output) in left.f32()?.iter().zip(right.f32()?).zip(output.f32_mut()?) {
        *output = left + right;
    }
    Ok(())
}
