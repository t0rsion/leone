use super::{check_layout, CpuBuffer};
use crate::backend::exact_len;
use crate::{BackendError, QuantFormat, QuantMatrix};
use half::f16;

struct VerifyBuffers<'a> {
    weights: &'a [u8],
    input: &'a [f32],
    residual: Option<&'a [f32]>,
    output: &'a mut [f32],
}

pub(super) fn gemv(
    weights: &CpuBuffer,
    input: &CpuBuffer,
    residual: Option<&CpuBuffer>,
    output: &mut CpuBuffer,
    shape: QuantMatrix,
    positions: usize,
    quantize_input: bool,
) -> Result<(), BackendError> {
    crate::backend::validate_gemm_rows_admission(shape, positions)?;
    let VerifyBuffers {
        weights,
        input,
        residual,
        output,
    } = checked_buffers(weights, input, residual, output, shape, positions)?;
    project_rows(weights, input, output, shape, positions, quantize_input);
    if let Some(residual) = residual {
        for (value, addend) in output.iter_mut().zip(residual) {
            *value += addend;
        }
    }
    Ok(())
}

fn checked_buffers<'a>(
    weights: &'a CpuBuffer,
    input: &'a CpuBuffer,
    residual: Option<&'a CpuBuffer>,
    output: &'a mut CpuBuffer,
    shape: QuantMatrix,
    positions: usize,
) -> Result<VerifyBuffers<'a>, BackendError> {
    check_layout("verifier GEMV weights", shape.layout()?, weights.layout)?;
    let weights = weights.bytes()?;
    let input = input.f32()?;
    let residual = residual.map(CpuBuffer::f32).transpose()?;
    let output = output.f32_mut()?;
    validate_lengths(input, residual, output, shape, positions)?;
    Ok(VerifyBuffers {
        weights,
        input,
        residual,
        output,
    })
}

fn validate_lengths(
    input: &[f32],
    residual: Option<&[f32]>,
    output: &[f32],
    shape: QuantMatrix,
    positions: usize,
) -> Result<(), BackendError> {
    exact_len(
        "verifier GEMV input",
        positions * shape.columns(),
        input.len(),
    )?;
    exact_len(
        "verifier GEMV output",
        positions * shape.rows(),
        output.len(),
    )?;
    if let Some(residual) = residual {
        exact_len("verifier GEMV residual", output.len(), residual.len())?;
    }
    Ok(())
}

fn project_rows(
    weights: &[u8],
    input: &[f32],
    output: &mut [f32],
    shape: QuantMatrix,
    positions: usize,
    quantize_input: bool,
) {
    let block_elements = shape.format().block_elements();
    let row_bytes = shape.row_bytes().expect("validated matrix row size");
    let mut decoded = [0.0_f32; 256];
    let mut quantized = [0.0_f32; 256];
    for (row, weight_row) in weights.chunks_exact(row_bytes).enumerate() {
        for position in 0..positions {
            output[position * shape.rows() + row] = 0.0;
        }
        for (block_index, block) in weight_row
            .chunks_exact(shape.format().block_bytes())
            .enumerate()
        {
            decode_block(shape.format(), block, &mut decoded);
            for position in 0..positions {
                let start = position * shape.columns() + block_index * block_elements;
                let values = &input[start..start + block_elements];
                let values = if quantize_input {
                    quantize_q8_1_block(values, &mut quantized[..block_elements]);
                    &quantized[..block_elements]
                } else {
                    values
                };
                let destination = &mut output[position * shape.rows() + row];
                for (weight, value) in decoded[..block_elements].iter().zip(values) {
                    *destination = weight.mul_add(*value, *destination);
                }
            }
        }
    }
}

fn quantize_q8_1_block(input: &[f32], output: &mut [f32]) {
    for (source, destination) in input.chunks_exact(32).zip(output.chunks_exact_mut(32)) {
        let maximum = source
            .iter()
            .fold(0.0_f32, |maximum, value| maximum.max(value.abs()));
        let scale = maximum / 127.0;
        let stored_scale = f16::from_f32(scale).to_f32();
        for (value, destination) in source.iter().zip(destination) {
            let quantized = if maximum == 0.0 {
                0.0
            } else {
                (*value / scale).round_ties_even()
            };
            *destination = quantized * stored_scale;
        }
    }
}

pub(super) fn decode_block(format: QuantFormat, block: &[u8], output: &mut [f32; 256]) {
    match format {
        QuantFormat::Q4K => decode_q4_k(block, output),
        QuantFormat::Q6K => decode_q6_k(block, output),
        QuantFormat::Q8Zero => decode_q8_0(block, output),
    }
}

fn decode_q8_0(block: &[u8], output: &mut [f32; 256]) {
    let scale = half(block, 0);
    for (destination, quant) in output.iter_mut().zip(&block[2..34]) {
        *destination = f32::from(*quant as i8) * scale;
    }
}

fn decode_q4_k(block: &[u8], output: &mut [f32; 256]) {
    let scale = half(block, 0);
    let minimum = half(block, 2);
    let scales = &block[4..16];
    for (chunk_index, chunk) in block[16..144].chunks_exact(32).enumerate() {
        let (scale_low, minimum_low) = scale_min(chunk_index * 2, scales);
        let (scale_high, minimum_high) = scale_min(chunk_index * 2 + 1, scales);
        let low_scale = scale * f32::from(scale_low);
        let high_scale = scale * f32::from(scale_high);
        let low_minimum = minimum * f32::from(minimum_low);
        let high_minimum = minimum * f32::from(minimum_high);
        let base = chunk_index * 64;
        for (index, quant) in chunk.iter().copied().enumerate() {
            output[base + index] = low_scale * f32::from(quant & 0x0f) - low_minimum;
            output[base + index + 32] = high_scale * f32::from(quant >> 4) - high_minimum;
        }
    }
}

fn decode_q6_k(block: &[u8], output: &mut [f32; 256]) {
    let low = &block[0..128];
    let high = &block[128..192];
    let scales = &block[192..208];
    let scale = half(block, 208);
    for half_index in 0..2 {
        decode_q6_half(
            &low[half_index * 64..][..64],
            &high[half_index * 32..][..32],
            &scales[half_index * 8..][..8],
            scale,
            &mut output[half_index * 128..][..128],
        );
    }
}

fn decode_q6_half(low: &[u8], high: &[u8], scales: &[u8], scale: f32, output: &mut [f32]) {
    for index in 0..32 {
        let scale_index = index / 16;
        let q0 = ((low[index] & 0x0f) | ((high[index] & 3) << 4)) as i8 - 32;
        let q1 = ((low[index + 32] & 0x0f) | (((high[index] >> 2) & 3) << 4)) as i8 - 32;
        let q2 = ((low[index] >> 4) | (((high[index] >> 4) & 3) << 4)) as i8 - 32;
        let q3 = ((low[index + 32] >> 4) | (((high[index] >> 6) & 3) << 4)) as i8 - 32;
        output[index] = scale * f32::from(scales[scale_index] as i8) * f32::from(q0);
        output[index + 32] = scale * f32::from(scales[scale_index + 2] as i8) * f32::from(q1);
        output[index + 64] = scale * f32::from(scales[scale_index + 4] as i8) * f32::from(q2);
        output[index + 96] = scale * f32::from(scales[scale_index + 6] as i8) * f32::from(q3);
    }
}

fn half(bytes: &[u8], offset: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[offset], bytes[offset + 1]])).to_f32()
}

fn scale_min(index: usize, packed: &[u8]) -> (u8, u8) {
    if index < 4 {
        (packed[index] & 63, packed[index + 4] & 63)
    } else {
        (
            (packed[index + 4] & 0x0f) | ((packed[index - 4] >> 6) << 4),
            (packed[index + 4] >> 4) | ((packed[index] >> 6) << 4),
        )
    }
}

#[cfg(test)]
#[path = "verify_ops_tests.rs"]
mod tests;
