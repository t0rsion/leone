use super::common::{norm, project, DecoderScratch};
use super::*;
use crate::cpu::math;
use crate::AttentionShape;

/// Selects partial half-split rotary pairs and interleaved T/H/W frequencies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartialRotary {
    head_dim: usize,
    rotary_dim: usize,
    theta: f32,
    sections: [usize; 3],
}

impl PartialRotary {
    pub fn new(
        head_dim: usize,
        rotary_dim: usize,
        theta: f32,
        sections: [usize; 3],
    ) -> Result<Self, BackendError> {
        nonzero("rotary dimension", rotary_dim)?;
        validate_positive("rotary theta", theta)?;
        if rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
            return Err(BackendError::operation(
                "partial rotary",
                "rotary width must be even and fit the head",
            ));
        }
        validate_sections(rotary_dim / 2, sections)?;
        Ok(Self {
            head_dim,
            rotary_dim,
            theta,
            sections,
        })
    }

    pub const fn rotary_dim(self) -> usize {
        self.rotary_dim
    }

    fn axis(self, pair: usize) -> usize {
        let axis = pair % 3;
        if axis > 0 && pair / 3 < self.sections[axis] {
            axis
        } else {
            0
        }
    }

    fn apply(self, buffer: &mut CpuBuffer, positions: [usize; 3]) -> Result<(), BackendError> {
        let half = self.rotary_dim / 2;
        for head in buffer.f32_mut()?.chunks_exact_mut(self.head_dim) {
            for pair in 0..half {
                let inverse_frequency =
                    math::rope_pow(self.theta, 2.0 * pair as f32 / self.rotary_dim as f32).recip();
                let angle = positions[self.axis(pair)] as f32 * inverse_frequency;
                let (sin, cos) = math::sin_cos(angle);
                let left = head[pair];
                let right = head[pair + half];
                head[pair] = left * cos - right * sin;
                head[pair + half] = right * cos + left * sin;
            }
        }
        Ok(())
    }
}

fn validate_sections(half: usize, sections: [usize; 3]) -> Result<(), BackendError> {
    let sum = sections
        .iter()
        .try_fold(0_usize, |sum, value| sum.checked_add(*value));
    if sum != Some(half) || sections[1] > (half + 1) / 3 || sections[2] > half / 3 {
        return Err(BackendError::operation(
            "partial rotary",
            "T/H/W sections do not fit interleaved frequencies",
        ));
    }
    Ok(())
}

/// Checks independent residual and attention widths with a finite context bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FullAttentionShape {
    decoder: DecoderShape,
    attention: AttentionShape,
    rotary: PartialRotary,
}

impl FullAttentionShape {
    pub fn new(
        decoder: DecoderShape,
        attention: AttentionShape,
        rotary: PartialRotary,
    ) -> Result<Self, BackendError> {
        if attention.head_dim() != rotary.head_dim {
            return Err(mismatch());
        }
        product(decoder.hidden(), product(attention.query_elements()?, 2)?)?;
        product(decoder.hidden(), attention.projected_kv_elements()?)?;
        BufferLayout::f32(attention.cache_elements()?)?;
        Ok(Self {
            decoder,
            attention,
            rotary,
        })
    }

    pub const fn decoder(self) -> DecoderShape {
        self.decoder
    }
    pub const fn attention(self) -> AttentionShape {
        self.attention
    }
    pub const fn rotary(self) -> PartialRotary {
        self.rotary
    }
}

/// Owns FP32 full-attention matrices and direct per-head Q/K norm scales.
///
/// Query-gate rows use `[query_head][query_then_gate][head_dim][hidden]`.
/// Key and value use KV heads. Output uses `[hidden][query_head * head_dim]`.
#[derive(Debug)]
pub struct FullAttentionWeights {
    pub query_gate: CpuBuffer,
    pub key: CpuBuffer,
    pub value: CpuBuffer,
    pub query_norm: CpuBuffer,
    pub key_norm: CpuBuffer,
    pub output: CpuBuffer,
}

impl FullAttentionWeights {
    fn validate(&self, shape: FullAttentionShape) -> Result<(), BackendError> {
        let hidden = shape.decoder.hidden();
        let query = product(hidden, shape.attention.query_elements()?)?;
        let kv = product(hidden, shape.attention.projected_kv_elements()?)?;
        check_weights(&[
            (&self.query_gate, product(query, 2)?),
            (&self.key, kv),
            (&self.value, kv),
            (&self.query_norm, shape.attention.head_dim()),
            (&self.key_norm, shape.attention.head_dim()),
            (&self.output, query),
        ])
    }
}

/// Owns bounded FP32 head-major KV buffers for the CPU reference layer.
#[derive(Debug)]
pub struct FullAttentionState {
    shape: AttentionShape,
    keys: CpuBuffer,
    values: CpuBuffer,
    position: usize,
}

impl FullAttentionState {
    pub fn new(backend: &mut CpuBackend, shape: AttentionShape) -> Result<Self, BackendError> {
        let layout = BufferLayout::f32(shape.cache_elements()?)?;
        Ok(Self {
            shape,
            keys: backend.allocate_classified(layout, MemoryClass::KvCache)?,
            values: backend.allocate_classified(layout, MemoryClass::KvCache)?,
            position: 0,
        })
    }

    /// Copies a head-major prefix after checking both source lengths.
    pub fn from_prefix(
        backend: &mut CpuBackend,
        shape: AttentionShape,
        positions: usize,
        keys: &[f32],
        values: &[f32],
    ) -> Result<Self, BackendError> {
        validate_prefix(shape, positions, keys, values)?;
        let mut state = Self::new(backend, shape)?;
        copy_prefix(keys, state.keys.f32_mut()?, shape, positions);
        copy_prefix(values, state.values.f32_mut()?, shape, positions);
        finite(&state.keys)?;
        finite(&state.values)?;
        state.position = positions;
        Ok(state)
    }

    pub const fn position(&self) -> usize {
        self.position
    }
    pub fn buffers(&self) -> (&CpuBuffer, &CpuBuffer) {
        (&self.keys, &self.values)
    }

    /// Copies one private candidate, charging both KV buffers before return.
    pub fn fork(&self, backend: &mut CpuBackend) -> Result<Self, BackendError> {
        Ok(Self {
            shape: self.shape,
            position: self.position,
            keys: backend.clone_buffer(&self.keys)?,
            values: backend.clone_buffer(&self.values)?,
        })
    }

    fn append(&mut self, key: &CpuBuffer, value: &CpuBuffer) -> Result<(), BackendError> {
        let keys = self.keys.f32_mut()?;
        let values = self.values.f32_mut()?;
        append_row(key.f32()?, keys, self.shape, self.position);
        append_row(value.f32()?, values, self.shape, self.position);
        self.position += 1;
        Ok(())
    }
}

fn validate_prefix(
    shape: AttentionShape,
    positions: usize,
    keys: &[f32],
    values: &[f32],
) -> Result<(), BackendError> {
    if positions > shape.max_context() {
        return Err(BackendError::PositionOutOfBounds {
            position: positions - 1,
            max_context: shape.max_context(),
        });
    }
    let count = shape
        .projected_kv_elements()?
        .checked_mul(positions)
        .ok_or(BackendError::SizeOverflow {
            field: "attention prefix elements",
        })?;
    exact_len("attention prefix keys", count, keys.len())?;
    exact_len("attention prefix values", count, values.len())
}

fn copy_prefix(source: &[f32], output: &mut [f32], shape: AttentionShape, positions: usize) {
    let count = positions * shape.head_dim();
    for head in 0..shape.n_head_kv() {
        let start = head * shape.max_context() * shape.head_dim();
        output[start..start + count].copy_from_slice(&source[head * count..(head + 1) * count]);
    }
}

fn append_row(source: &[f32], output: &mut [f32], shape: AttentionShape, position: usize) {
    let width = shape.head_dim();
    for (head, row) in source.chunks_exact(width).enumerate() {
        let start = (head * shape.max_context() + position) * width;
        output[start..start + width].copy_from_slice(row);
    }
}

/// Owns all FP32 temporaries, including bounded attention scores.
#[derive(Debug)]
pub struct FullAttentionScratch {
    pub(super) shape: FullAttentionShape,
    pub(super) common: DecoderScratch,
    pub(super) query_gate: CpuBuffer,
    pub(super) query_raw: CpuBuffer,
    pub(super) query: CpuBuffer,
    pub(super) key_raw: CpuBuffer,
    pub(super) key: CpuBuffer,
    pub(super) value: CpuBuffer,
    pub(super) attended: CpuBuffer,
    pub(super) gated: CpuBuffer,
    pub(super) scores: CpuBuffer,
}

impl FullAttentionScratch {
    pub fn new(backend: &mut CpuBackend, shape: FullAttentionShape) -> Result<Self, BackendError> {
        let query = shape.attention.query_elements()?;
        let kv = shape.attention.projected_kv_elements()?;
        let (query_raw, query_buffer) = allocate_pair(backend, query)?;
        let (key_raw, key) = allocate_pair(backend, kv)?;
        let (attended, gated) = allocate_pair(backend, query)?;
        Ok(Self {
            shape,
            common: DecoderScratch::new(backend, shape.decoder)?,
            query_gate: allocate(backend, query * 2)?,
            query_raw,
            query: query_buffer,
            key_raw,
            key,
            attended,
            gated,
            value: allocate(backend, kv)?,
            scores: allocate(backend, shape.attention.max_context())?,
        })
    }

    fn split_query(&mut self) -> Result<(), BackendError> {
        let width = self.shape.attention.head_dim();
        for (packed, query) in self
            .query_gate
            .f32()?
            .chunks_exact(2 * width)
            .zip(self.query_raw.f32_mut()?.chunks_exact_mut(width))
        {
            query.copy_from_slice(&packed[..width]);
        }
        Ok(())
    }

    fn gate(&mut self) -> Result<(), BackendError> {
        let width = self.shape.attention.head_dim();
        let attended = self.attended.f32()?.chunks_exact(width);
        let gates = self.query_gate.f32()?.chunks_exact(2 * width);
        for ((values, packed), output) in attended
            .zip(gates)
            .zip(self.gated.f32_mut()?.chunks_exact_mut(width))
        {
            for ((value, gate), output) in values.iter().zip(&packed[width..]).zip(output) {
                *output = value * sigmoid(*gate);
            }
        }
        Ok(())
    }
}

/// Executes one sigmoid-gated FP32 full-attention decoder layer.
#[derive(Debug)]
pub struct FullAttentionLayer {
    shape: FullAttentionShape,
    common: DecoderWeights,
    weights: FullAttentionWeights,
}

impl FullAttentionLayer {
    pub fn new(
        shape: FullAttentionShape,
        common: DecoderWeights,
        weights: FullAttentionWeights,
    ) -> Result<Self, BackendError> {
        common.validate(shape.decoder)?;
        weights.validate(shape)?;
        Ok(Self {
            shape,
            common,
            weights,
        })
    }

    pub const fn shape(&self) -> FullAttentionShape {
        self.shape
    }

    /// Evaluates one token, then appends KV after the complete layer succeeds.
    ///
    /// Positions contain separate temporal, height, and width coordinates.
    /// Model execution must pass private candidate state until every layer succeeds.
    pub fn decode(
        &self,
        input: &CpuBuffer,
        positions: [usize; 3],
        state: &mut FullAttentionState,
        scratch: &mut FullAttentionScratch,
        output: &mut CpuBuffer,
    ) -> Result<(), BackendError> {
        self.validate_step(input, state, scratch, output)?;
        self.project_inputs(input, positions, scratch)?;
        attend(state, scratch)?;
        scratch.gate()?;
        project(
            &self.weights.output,
            &scratch.gated,
            &mut scratch.common.mixer_output,
        )?;
        scratch
            .common
            .finish(input, &self.common, self.shape.decoder, output)?;
        state.append(&scratch.key, &scratch.value)
    }

    fn validate_step(
        &self,
        input: &CpuBuffer,
        state: &FullAttentionState,
        scratch: &FullAttentionScratch,
        output: &CpuBuffer,
    ) -> Result<(), BackendError> {
        if self.shape != scratch.shape || self.shape.attention != state.shape {
            return Err(mismatch());
        }
        if state.position >= state.shape.max_context() {
            return Err(BackendError::PositionOutOfBounds {
                position: state.position,
                max_context: state.shape.max_context(),
            });
        }
        check(input, self.shape.decoder.hidden())?;
        check(output, self.shape.decoder.hidden())?;
        finite(input)
    }

    fn project_inputs(
        &self,
        input: &CpuBuffer,
        positions: [usize; 3],
        scratch: &mut FullAttentionScratch,
    ) -> Result<(), BackendError> {
        let decoder = self.shape.decoder;
        norm(
            input,
            &self.common.input_norm,
            &mut scratch.common.normalized,
            decoder.hidden(),
            decoder.epsilon(),
        )?;
        project(
            &self.weights.query_gate,
            &scratch.common.normalized,
            &mut scratch.query_gate,
        )?;
        project(
            &self.weights.key,
            &scratch.common.normalized,
            &mut scratch.key_raw,
        )?;
        project(
            &self.weights.value,
            &scratch.common.normalized,
            &mut scratch.value,
        )?;
        scratch.split_query()?;
        norm(
            &scratch.query_raw,
            &self.weights.query_norm,
            &mut scratch.query,
            self.shape.attention.head_dim(),
            decoder.epsilon(),
        )?;
        norm(
            &scratch.key_raw,
            &self.weights.key_norm,
            &mut scratch.key,
            self.shape.attention.head_dim(),
            decoder.epsilon(),
        )?;
        self.shape.rotary.apply(&mut scratch.query, positions)?;
        self.shape.rotary.apply(&mut scratch.key, positions)
    }
}

struct AttentionRows<'a> {
    shape: AttentionShape,
    prefix: usize,
    keys: &'a [f32],
    values: &'a [f32],
    key: &'a [f32],
    value: &'a [f32],
}

impl AttentionRows<'_> {
    fn row<'a>(
        &self,
        cache: &'a [f32],
        current: &'a [f32],
        head: usize,
        position: usize,
    ) -> &'a [f32] {
        let width = self.shape.head_dim();
        if position == self.prefix {
            return &current[head * width..(head + 1) * width];
        }
        let start = (head * self.shape.max_context() + position) * width;
        &cache[start..start + width]
    }

    fn head(&self, head: usize, query: &[f32], scores: &mut [f32], output: &mut [f32]) {
        let scale = (self.shape.head_dim() as f32).sqrt().recip();
        for (position, score) in scores.iter_mut().enumerate() {
            let key = self.row(self.keys, self.key, head, position);
            *score = query
                .iter()
                .zip(key)
                .map(|(query, key)| query * key)
                .sum::<f32>()
                * scale;
        }
        softmax(scores);
        output.fill(0.0);
        for (position, score) in scores.iter().enumerate() {
            let value = self.row(self.values, self.value, head, position);
            for (output, value) in output.iter_mut().zip(value) {
                *output += score * value;
            }
        }
    }
}

fn attend(
    state: &FullAttentionState,
    scratch: &mut FullAttentionScratch,
) -> Result<(), BackendError> {
    let rows = AttentionRows {
        shape: state.shape,
        prefix: state.position,
        keys: state.keys.f32()?,
        values: state.values.f32()?,
        key: scratch.key.f32()?,
        value: scratch.value.f32()?,
    };
    let scores = &mut scratch.scores.f32_mut()?[..=state.position];
    let width = state.shape.head_dim();
    let group = state.shape.n_head() / state.shape.n_head_kv();
    for (head, (query, output)) in scratch
        .query
        .f32()?
        .chunks_exact(width)
        .zip(scratch.attended.f32_mut()?.chunks_exact_mut(width))
        .enumerate()
    {
        rows.head(head / group, query, scores, output);
    }
    Ok(())
}

fn softmax(values: &mut [f32]) {
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for value in values.iter_mut() {
        *value = math::exp(*value - maximum);
        sum += *value;
    }
    for value in values {
        *value /= sum;
    }
}

#[cfg(test)]
#[path = "attention_oracle_tests.rs"]
mod oracle_tests;
