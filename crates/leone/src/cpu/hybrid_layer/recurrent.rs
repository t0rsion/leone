use super::common::{norm, project, DecoderScratch};
use super::*;
use crate::cpu::math;
use crate::{GatedDeltaStep, RecurrentShape, RecurrentWrite};

/// The decoder and canonical grouped-head recurrent dimensions of one layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecurrentLayerShape {
    decoder: DecoderShape,
    state: RecurrentShape,
}

impl RecurrentLayerShape {
    pub fn new(decoder: DecoderShape, state: RecurrentShape) -> Result<Self, BackendError> {
        product(decoder.hidden(), state.convolution().channels())?;
        product(decoder.hidden(), state.delta().value_elements())?;
        product(decoder.hidden(), state.delta().value_heads())?;
        Ok(Self { decoder, state })
    }

    pub const fn decoder(self) -> DecoderShape {
        self.decoder
    }
    pub const fn state(self) -> RecurrentShape {
        self.state
    }
}

/// Owns FP32 recurrent projections, convolution weights, and head norm scales.
///
/// Projections are row-major. QKV rows contain Q, K, then V. `a_log` contains
/// the upstream logarithm, before the converter's negative exponential.
#[derive(Debug)]
pub struct RecurrentWeights {
    pub qkv: CpuBuffer,
    pub z: CpuBuffer,
    pub a: CpuBuffer,
    pub b: CpuBuffer,
    pub convolution: CpuBuffer,
    pub a_log: CpuBuffer,
    pub dt_bias: CpuBuffer,
    pub norm: CpuBuffer,
    pub output: CpuBuffer,
}

impl RecurrentWeights {
    fn validate(&self, shape: RecurrentLayerShape) -> Result<(), BackendError> {
        let hidden = shape.decoder.hidden();
        let delta = shape.state.delta();
        let value_matrix = product(hidden, delta.value_elements())?;
        let gate_matrix = product(hidden, delta.value_heads())?;
        check_weights(&[
            (
                &self.qkv,
                product(hidden, shape.state.convolution().channels())?,
            ),
            (&self.z, value_matrix),
            (&self.a, gate_matrix),
            (&self.b, gate_matrix),
            (
                &self.convolution,
                shape.state.convolution().state_elements(),
            ),
            (&self.a_log, delta.value_heads()),
            (&self.dt_bias, delta.value_heads()),
            (&self.norm, delta.value_dim()),
            (&self.output, value_matrix),
        ])
    }
}

/// Owns preallocated FP32 storage for one recurrent decoder step.
#[derive(Debug)]
pub struct RecurrentScratch {
    pub(super) shape: RecurrentLayerShape,
    pub(super) common: DecoderScratch,
    pub(super) mixed: CpuBuffer,
    pub(super) convolved: CpuBuffer,
    pub(super) query: CpuBuffer,
    pub(super) key: CpuBuffer,
    pub(super) value: CpuBuffer,
    pub(super) z: CpuBuffer,
    pub(super) decay: CpuBuffer,
    pub(super) beta: CpuBuffer,
    pub(super) delta: CpuBuffer,
    pub(super) gated: CpuBuffer,
}

impl RecurrentScratch {
    pub fn new(backend: &mut CpuBackend, shape: RecurrentLayerShape) -> Result<Self, BackendError> {
        let delta = shape.state.delta();
        let (mixed, convolved) = allocate_pair(backend, shape.state.convolution().channels())?;
        let (query, key) = allocate_pair(backend, delta.query_elements())?;
        let (value, z) = allocate_pair(backend, delta.value_elements())?;
        let (decay, beta) = allocate_pair(backend, delta.value_heads())?;
        let (delta, gated) = allocate_pair(backend, delta.value_elements())?;
        Ok(Self {
            shape,
            common: DecoderScratch::new(backend, shape.decoder)?,
            mixed,
            convolved,
            query,
            key,
            value,
            z,
            decay,
            beta,
            delta,
            gated,
        })
    }

    fn split_qkv(&mut self) -> Result<(), BackendError> {
        let count = self.shape.state.delta().query_elements();
        let values = self.convolved.f32()?;
        self.query.f32_mut()?.copy_from_slice(&values[..count]);
        self.key
            .f32_mut()?
            .copy_from_slice(&values[count..2 * count]);
        self.value.f32_mut()?.copy_from_slice(&values[2 * count..]);
        Ok(())
    }
}

/// Executes one FP32 recurrent decoder layer against caller-owned candidate state.
#[derive(Debug)]
pub struct RecurrentLayer {
    shape: RecurrentLayerShape,
    common: DecoderWeights,
    weights: RecurrentWeights,
}

impl RecurrentLayer {
    pub fn new(
        shape: RecurrentLayerShape,
        common: DecoderWeights,
        weights: RecurrentWeights,
    ) -> Result<Self, BackendError> {
        common.validate(shape.decoder)?;
        weights.validate(shape)?;
        Ok(Self {
            shape,
            common,
            weights,
        })
    }

    pub const fn shape(&self) -> RecurrentLayerShape {
        self.shape
    }

    /// Evaluates one token into private state supplied by `RecurrentRound::append`.
    ///
    /// Shape and storage errors leave state untouched. A model transaction must
    /// retain this candidate until every layer succeeds.
    pub fn decode(
        &self,
        input: &CpuBuffer,
        state: RecurrentWrite<'_, CpuBuffer>,
        scratch: &mut RecurrentScratch,
        output: &mut CpuBuffer,
    ) -> Result<(), BackendError> {
        self.validate_step(input, &state, scratch, output)?;
        self.project_inputs(input, scratch)?;
        super::super::recurrent::causal_conv_silu(
            &scratch.mixed,
            &self.weights.convolution,
            state.history,
            &mut scratch.convolved,
            self.shape.state.convolution(),
        )?;
        scratch.split_qkv()?;
        super::super::recurrent::gated_delta(
            GatedDeltaStep {
                query: &scratch.query,
                key: &scratch.key,
                value: &scratch.value,
                log_decay: &scratch.decay,
                beta: &scratch.beta,
            },
            state.matrix,
            &mut scratch.delta,
            self.shape.state.delta(),
        )?;
        self.finish(input, scratch, output)
    }

    fn validate_step(
        &self,
        input: &CpuBuffer,
        state: &RecurrentWrite<'_, CpuBuffer>,
        scratch: &RecurrentScratch,
        output: &CpuBuffer,
    ) -> Result<(), BackendError> {
        if self.shape != scratch.shape {
            return Err(mismatch());
        }
        check(input, self.shape.decoder.hidden())?;
        check(output, self.shape.decoder.hidden())?;
        check(state.matrix, self.shape.state.delta().state_elements())?;
        check(
            state.history,
            self.shape.state.convolution().state_elements(),
        )?;
        finite(input)?;
        finite(state.matrix)?;
        finite(state.history)
    }

    fn project_inputs(
        &self,
        input: &CpuBuffer,
        scratch: &mut RecurrentScratch,
    ) -> Result<(), BackendError> {
        let decoder = self.shape.decoder;
        norm(
            input,
            &self.common.input_norm,
            &mut scratch.common.normalized,
            decoder.hidden(),
            decoder.epsilon(),
        )?;
        let normalized = &scratch.common.normalized;
        project(&self.weights.qkv, normalized, &mut scratch.mixed)?;
        project(&self.weights.z, normalized, &mut scratch.z)?;
        project(&self.weights.a, normalized, &mut scratch.decay)?;
        project(&self.weights.b, normalized, &mut scratch.beta)?;
        gates(&self.weights, &mut scratch.decay, &mut scratch.beta)
    }

    fn finish(
        &self,
        input: &CpuBuffer,
        scratch: &mut RecurrentScratch,
        output: &mut CpuBuffer,
    ) -> Result<(), BackendError> {
        norm(
            &scratch.delta,
            &self.weights.norm,
            &mut scratch.gated,
            self.shape.state.delta().value_dim(),
            self.shape.decoder.epsilon(),
        )?;
        for (value, gate) in scratch.gated.f32_mut()?.iter_mut().zip(scratch.z.f32()?) {
            *value *= silu(*gate);
        }
        project(
            &self.weights.output,
            &scratch.gated,
            &mut scratch.common.mixer_output,
        )?;
        scratch
            .common
            .finish(input, &self.common, self.shape.decoder, output)
    }
}

fn gates(
    weights: &RecurrentWeights,
    decay: &mut CpuBuffer,
    beta: &mut CpuBuffer,
) -> Result<(), BackendError> {
    for ((value, a_log), bias) in decay
        .f32_mut()?
        .iter_mut()
        .zip(weights.a_log.f32()?)
        .zip(weights.dt_bias.f32()?)
    {
        let input = *value + bias;
        let softplus = input.max(0.0) + math::ln_1p(math::exp(-input.abs()));
        *value = -math::exp(*a_log) * softplus;
    }
    for value in beta.f32_mut()? {
        *value = sigmoid(*value);
    }
    if decay.f32()?.iter().any(|value| value.is_nan()) {
        return Err(BackendError::operation(
            "CPU recurrent layer",
            "computed decay contains NaN",
        ));
    }
    finite(beta)
}
