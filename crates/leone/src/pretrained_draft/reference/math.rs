use super::super::{
    product, zeros, DFlash2Config, DraftArchitecture, DraftConfig, DraftError, DraftTensor,
    DraftWeights,
};

pub(super) fn linear(input: &[f32], weight: &DraftTensor) -> Result<Vec<f32>, DraftError> {
    linear_values(input, &weight.values, weight.shape[0], weight.shape[1])
}

pub(super) fn linear_values(
    input: &[f32],
    weights: &[f32],
    rows: usize,
    columns: usize,
) -> Result<Vec<f32>, DraftError> {
    let mut output = zeros(product(&[input.len() / columns, rows])?)?;
    for (input, output) in input
        .chunks_exact(columns)
        .zip(output.chunks_exact_mut(rows))
    {
        for (weight, output) in weights.chunks_exact(columns).zip(output) {
            *output = input
                .iter()
                .zip(weight)
                .map(|(value, weight)| value * weight)
                .sum();
        }
    }
    Ok(output)
}

pub(super) fn rms(input: &[f32], weight: &[f32], epsilon: f32) -> Result<Vec<f32>, DraftError> {
    let mut output = zeros(input.len())?;
    for (input, output) in input
        .chunks_exact(weight.len())
        .zip(output.chunks_exact_mut(weight.len()))
    {
        let inverse = (input.iter().map(|value| value * value).sum::<f32>() / weight.len() as f32
            + epsilon)
            .sqrt()
            .recip();
        for ((value, weight), output) in input.iter().zip(weight).zip(output) {
            *output = value * inverse * weight;
        }
    }
    Ok(output)
}

pub(super) fn add(left: &[f32], right: &[f32]) -> Result<Vec<f32>, DraftError> {
    let mut values = zeros(left.len())?;
    for ((left, right), output) in left.iter().zip(right).zip(&mut values) {
        *output = left + right;
    }
    Ok(values)
}

pub(super) fn mlp(
    weights: &DraftWeights,
    prefix: &str,
    input: &[f32],
) -> Result<Vec<f32>, DraftError> {
    let gate = linear(
        input,
        weights.get(&format!("{prefix}.mlp.gate_proj.weight")),
    )?;
    let mut up = linear(input, weights.get(&format!("{prefix}.mlp.up_proj.weight")))?;
    for (gate, value) in gate.iter().zip(&mut up) {
        *value *= gate / (1.0 + crate::cpu::math::exp(-gate));
    }
    linear(&up, weights.get(&format!("{prefix}.mlp.down_proj.weight")))
}

pub(super) fn prepare_conv(
    config: &DraftConfig,
    weights: &DraftWeights,
    prefix: &str,
    input: &[f32],
) -> Result<(Vec<f32>, Option<Vec<f32>>), DraftError> {
    let DraftArchitecture::DFlash2(second) = config.architecture else {
        return Ok((input.to_vec(), None));
    };
    let dynamic = linear(
        input,
        weights.get(&format!("{prefix}.kernel_projection.weight")),
    )?;
    let base = &weights.get(&format!("{prefix}.base_kernel")).values;
    let output = convolve(input, &dynamic, base, config.dimensions.hidden, second, 0)?;
    Ok((output, Some(dynamic)))
}

pub(super) fn finish_conv(
    config: &DraftConfig,
    weights: &DraftWeights,
    prefix: &str,
    input: &[f32],
    dynamic: Option<&[f32]>,
) -> Result<Vec<f32>, DraftError> {
    match (config.architecture, dynamic) {
        (DraftArchitecture::DFlash2(second), Some(dynamic)) => convolve(
            input,
            dynamic,
            &weights.get(&format!("{prefix}.base_kernel")).values,
            config.dimensions.hidden,
            second,
            1,
        ),
        _ => Ok(input.to_vec()),
    }
}

fn convolve(
    input: &[f32],
    dynamic: &[f32],
    base: &[f32],
    hidden: usize,
    config: DFlash2Config,
    phase: usize,
) -> Result<Vec<f32>, DraftError> {
    let mut output = zeros(input.len())?;
    let groups = hidden / config.group;
    for (row, output) in output.chunks_exact_mut(hidden).enumerate() {
        for (channel, output) in output.iter_mut().enumerate() {
            for offset in 0..config.kernel.min(row + 1) {
                let value = input[(row - offset) * hidden + channel];
                let kernel = base[(phase * config.kernel + offset) * hidden + channel];
                let dynamic = dynamic[((row * 2 + phase) * config.kernel + offset) * groups
                    + channel / config.group];
                *output += kernel * value;
                *output = dynamic.mul_add(value, *output);
            }
        }
    }
    Ok(output)
}

pub(super) fn rotary(values: &mut [f32], heads: usize, head_dim: usize, theta: f32, start: usize) {
    for (token, row) in values.chunks_exact_mut(heads * head_dim).enumerate() {
        for head in row.chunks_exact_mut(head_dim) {
            rotate_head(head, theta, start + token);
        }
    }
}

fn rotate_head(head: &mut [f32], theta: f32, position: usize) {
    let half = head.len() / 2;
    for index in 0..half {
        let frequency = crate::cpu::math::rope_pow(theta, index as f32 / half as f32).recip();
        let (sin, cos) = crate::cpu::math::sin_cos(position as f32 * frequency);
        let (left, right) = (head[index], head[index + half]);
        head[index] = left * cos - right * sin;
        head[index + half] = right * cos + left * sin;
    }
}
