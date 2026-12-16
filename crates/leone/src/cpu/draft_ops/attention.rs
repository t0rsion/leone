use super::{finite, finite_output, input, output};
use crate::backend::{BlockAttentionInputs, BlockAttentionShape, DraftKvSpan};
use crate::cpu::math;
use crate::{BackendError, CpuBuffer};

#[derive(Clone, Copy)]
struct KvRows<'a> {
    keys: &'a [f32],
    values: &'a [f32],
    start: usize,
}

impl<'a> KvRows<'a> {
    fn feature(
        span: DraftKvSpan<'a, CpuBuffer>,
        shape: BlockAttentionShape,
    ) -> Result<Self, BackendError> {
        let range = span.range();
        let layout = range.layout(shape)?;
        let begin = range.offset() * shape.kv_width();
        let end = begin + range.rows() * shape.kv_width();
        let keys = &input(span.keys(), layout)?[begin..end];
        let values = &input(span.values(), layout)?[begin..end];
        finite(keys)?;
        finite(values)?;
        Ok(Self {
            keys,
            values,
            start: range.start(),
        })
    }

    fn noise(
        keys: &'a CpuBuffer,
        values: &'a CpuBuffer,
        shape: BlockAttentionShape,
    ) -> Result<Self, BackendError> {
        let keys = input(keys, shape.noise_layout())?;
        let values = input(values, shape.noise_layout())?;
        finite(keys)?;
        finite(values)?;
        Ok(Self {
            keys,
            values,
            start: shape.query_start(),
        })
    }
}

struct Attention<'a> {
    query: &'a [f32],
    spans: [Option<KvRows<'a>>; 3],
    shape: BlockAttentionShape,
}

impl<'a> Attention<'a> {
    fn new(
        inputs: BlockAttentionInputs<'a, CpuBuffer>,
        shape: BlockAttentionShape,
    ) -> Result<Self, BackendError> {
        inputs.features.validate(shape)?;
        let query = input(inputs.query, shape.query_layout())?;
        finite(query)?;
        let [first, second] = inputs.features.spans();
        let first = first.map(|span| KvRows::feature(span, shape)).transpose()?;
        let second = second
            .map(|span| KvRows::feature(span, shape))
            .transpose()?;
        let noise = KvRows::noise(inputs.noise_keys, inputs.noise_values, shape)?;
        Ok(Self {
            query,
            spans: [first, second, Some(noise)],
            shape,
        })
    }

    fn keys(&self) -> impl Iterator<Item = (usize, &'a [f32], &'a [f32])> + '_ {
        let width = self.shape.kv_width();
        self.spans.iter().flatten().flat_map(move |span| {
            span.keys
                .chunks_exact(width)
                .zip(span.values.chunks_exact(width))
                .enumerate()
                .map(move |(row, (key, value))| (span.start + row, key, value))
        })
    }
}

pub(in crate::cpu) fn block_attention(
    inputs: BlockAttentionInputs<'_, CpuBuffer>,
    destination: &mut CpuBuffer,
    shape: BlockAttentionShape,
) -> Result<(), BackendError> {
    let attention = Attention::new(inputs, shape)?;
    let destination = output(destination, shape.query_layout())?;
    let width = shape.head_dim();
    for (index, (query, output)) in attention
        .query
        .chunks_exact(width)
        .zip(destination.chunks_exact_mut(width))
        .enumerate()
    {
        let head = Head {
            query,
            position: shape.query_start() + index / shape.query_heads(),
            offset: (index % shape.query_heads()) / (shape.query_heads() / shape.kv_heads())
                * width,
        };
        attend_head(&attention, head, output)?;
    }
    finite_output(destination)
}

#[derive(Clone, Copy)]
struct Head<'a> {
    query: &'a [f32],
    position: usize,
    offset: usize,
}

impl Head<'_> {
    fn score(self, key: &[f32]) -> f32 {
        let key = &key[self.offset..self.offset + self.query.len()];
        let dot = self
            .query
            .iter()
            .zip(key)
            .map(|(query, key)| query * key)
            .sum::<f32>();
        dot * (self.query.len() as f32).sqrt().recip()
    }
}

fn maximum_score(attention: &Attention<'_>, head: Head<'_>) -> Result<f32, BackendError> {
    let mut maximum = f32::NEG_INFINITY;
    for (position, key, _) in attention.keys() {
        if attention.shape.mask().visible(head.position, position) {
            let score = head.score(key);
            if !score.is_finite() {
                return Err(BackendError::operation(
                    "draft block attention",
                    "attention scores must be finite",
                ));
            }
            maximum = maximum.max(score);
        }
    }
    Ok(maximum)
}

fn attend_head(
    attention: &Attention<'_>,
    head: Head<'_>,
    output: &mut [f32],
) -> Result<(), BackendError> {
    let maximum = maximum_score(attention, head)?;
    let mass = probability_mass(attention, head, maximum);
    output.fill(0.0);
    for (position, key, value) in attention.keys() {
        if attention.shape.mask().visible(head.position, position) {
            let probability = math::exp(head.score(key) - maximum) / mass;
            let values = &value[head.offset..head.offset + output.len()];
            for (output, value) in output.iter_mut().zip(values) {
                *output += probability * value;
            }
        }
    }
    Ok(())
}

fn probability_mass(attention: &Attention<'_>, head: Head<'_>, maximum: f32) -> f32 {
    attention
        .keys()
        .filter(|(position, _, _)| attention.shape.mask().visible(head.position, *position))
        .map(|(_, key, _)| math::exp(head.score(key) - maximum))
        .sum()
}
