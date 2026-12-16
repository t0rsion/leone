use super::super::state::LayerCache;
use super::super::{product, zeros, DraftAttention, DraftConfig, DraftError, DraftWeights};
use super::math;
use crate::cpu::math as ref_math;

pub(super) struct Input<'a> {
    pub config: &'a DraftConfig,
    pub weights: &'a DraftWeights,
    pub layer: usize,
    pub hidden: &'a [f32],
    pub context: &'a [f32],
    pub start: usize,
    pub cache: &'a LayerCache,
}

pub(super) fn forward(input: Input<'_>) -> Result<(Vec<f32>, LayerCache), DraftError> {
    let dims = input.config.dimensions;
    let context_rows = input.context.len() / dims.hidden;
    let query_start = input.start + context_rows;
    let prefix = format!("layers.{}.self_attn", input.layer);
    let query = project_query(&input, &prefix, query_start)?;
    let (keys, values) = project_kv(&input, &prefix)?;
    let mode = input.config.attention[input.layer];
    let output = attend(&input, &query, &keys, &values, query_start, mode)?;
    let retained = retain(&input, &keys, &values, query_start, mode)?;
    Ok((
        math::linear(
            &output,
            input.weights.get(&format!("{prefix}.o_proj.weight")),
        )?,
        retained,
    ))
}

fn project_query(
    input: &Input<'_>,
    prefix: &str,
    query_start: usize,
) -> Result<Vec<f32>, DraftError> {
    let dims = input.config.dimensions;
    let mut query = projection(input, prefix, "q", input.hidden)?;
    query = math::rms(
        &query,
        &input.weights.get(&format!("{prefix}.q_norm.weight")).values,
        input.config.epsilon,
    )?;
    math::rotary(
        &mut query,
        dims.heads,
        dims.head_dim,
        input.config.theta,
        query_start,
    );
    Ok(query)
}

fn project_kv(input: &Input<'_>, prefix: &str) -> Result<(Vec<f32>, Vec<f32>), DraftError> {
    let dims = input.config.dimensions;
    let current = concatenate(input.context, input.hidden)?;
    let mut keys = projection(input, prefix, "k", &current)?;
    keys = math::rms(
        &keys,
        &input.weights.get(&format!("{prefix}.k_norm.weight")).values,
        input.config.epsilon,
    )?;
    math::rotary(
        &mut keys,
        dims.kv_heads,
        dims.head_dim,
        input.config.theta,
        input.start,
    );
    let values = projection(input, prefix, "v", &current)?;
    let keys = concatenate(&input.cache.keys, &keys)?;
    let values = concatenate(&input.cache.values, &values)?;
    Ok((keys, values))
}

fn projection(
    input: &Input<'_>,
    prefix: &str,
    kind: &str,
    values: &[f32],
) -> Result<Vec<f32>, DraftError> {
    math::linear(
        values,
        input.weights.get(&format!("{prefix}.{kind}_proj.weight")),
    )
}

fn concatenate(left: &[f32], right: &[f32]) -> Result<Vec<f32>, DraftError> {
    let mut output = zeros(
        left.len()
            .checked_add(right.len())
            .ok_or(DraftError::Overflow)?,
    )?;
    output[..left.len()].copy_from_slice(left);
    output[left.len()..].copy_from_slice(right);
    Ok(output)
}

fn retain(
    input: &Input<'_>,
    keys: &[f32],
    values: &[f32],
    position: usize,
    mode: DraftAttention,
) -> Result<LayerCache, DraftError> {
    let width = input.config.dimensions.kv_heads * input.config.dimensions.head_dim;
    let rows = position - input.cache.start;
    let retained = mode.retained(rows);
    let begin = product(&[rows - retained, width])?;
    let end = product(&[rows, width])?;
    Ok(LayerCache {
        start: position - retained,
        keys: keys[begin..end].to_vec(),
        values: values[begin..end].to_vec(),
    })
}

fn attend(
    input: &Input<'_>,
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    start: usize,
    mode: DraftAttention,
) -> Result<Vec<f32>, DraftError> {
    let dims = input.config.dimensions;
    let width = dims.heads * dims.head_dim;
    let mut output = zeros(query.len())?;
    for (row, (query, output)) in query
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(width))
        .enumerate()
    {
        for (head, (query, output)) in query
            .chunks_exact(dims.head_dim)
            .zip(output.chunks_exact_mut(dims.head_dim))
            .enumerate()
        {
            attend_head(
                input,
                query,
                keys,
                values,
                Head {
                    position: start + row,
                    head,
                    mode,
                },
                output,
            )?;
        }
    }
    Ok(output)
}

struct Head {
    position: usize,
    head: usize,
    mode: DraftAttention,
}

fn attend_head(
    input: &Input<'_>,
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    head: Head,
    output: &mut [f32],
) -> Result<(), DraftError> {
    let dims = input.config.dimensions;
    let width = dims.kv_heads * dims.head_dim;
    let offset = head.head / (dims.heads / dims.kv_heads) * dims.head_dim;
    let mut scores = zeros(keys.len() / width)?;
    for (index, (row, score)) in keys.chunks_exact(width).zip(&mut scores).enumerate() {
        *score = if head.mode.visible(head.position, input.cache.start + index) {
            query
                .iter()
                .zip(&row[offset..offset + dims.head_dim])
                .map(|(q, k)| q * k)
                .sum::<f32>()
                / (dims.head_dim as f32).sqrt()
        } else {
            f32::NEG_INFINITY
        };
    }
    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mass = scores
        .iter()
        .map(|score| ref_math::exp64(f64::from(*score - maximum)))
        .sum::<f64>();
    for (row, score) in values.chunks_exact(width).zip(scores) {
        let probability = (ref_math::exp64(f64::from(score - maximum)) / mass) as f32;
        for (output, value) in output.iter_mut().zip(&row[offset..offset + dims.head_dim]) {
            *output += probability * value;
        }
    }
    Ok(())
}
