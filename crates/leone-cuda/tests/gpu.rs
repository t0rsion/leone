use support::{f32_bytes, snapshot_f32};
#[path = "gpu/argmax.rs"]
mod argmax;
#[path = "gpu/attention.rs"]
mod attention;
#[path = "gpu/elementwise.rs"]
mod elementwise;
#[path = "gpu/embedding.rs"]
mod embedding;
#[path = "gpu/gemv.rs"]
mod gemv;
#[path = "gpu/kv_append.rs"]
mod kv_append;
#[path = "gpu/memory.rs"]
mod memory;
#[path = "gpu/native_batch.rs"]
mod native_batch;
#[path = "gpu/norm_rope.rs"]
mod norm_rope;
#[path = "gpu/prefill.rs"]
mod prefill;
#[path = "gpu/request_batch.rs"]
mod request_batch;
mod support;
use attention::*;
use kv_append::*;
use prefill::*;

use half::f16;
use leone::{
    AttentionDecodeRow, AttentionShape, Backend, BatchSession, BufferLayout, DecodeExecution,
    GenerateOptions, GenerationSession, KvCacheDtype, KvReadSpan, KvReadView, KvWriteSpan,
    Position, PrefillPlan, Runtime, Sampler,
};
use leone_cuda::{
    argmax, attention_decode, attention_prefill_f16, attention_prefill_q8, dequantize_k_f16,
    embedding_gather_q4_k, embedding_gather_q6_k, embedding_gather_q8_0, gemv_q4_k,
    gemv_q4_k_residual, gemv_q6_k, gemv_q6_k_residual, gemv_q8_0, gemv_q8_0_residual, kv_append,
    kv_append_chunk_q8, qk_norm_rope, qk_norm_rope_kv_append_f16, qkv_gemv, repack_q4_k,
    residual_add, rms_norm, rms_norm_q8_parallel, rms_norm_residual, rms_norm_residual_store,
    rms_norm_rope, rope_at_frequencies, rope_neox, swiglu, swiglu_q8, ArgmaxScratch,
    AttentionScratch, Context, CublasLt, CudaAttentionBatchPath, CudaAttentionBatchStats,
    CudaBackend, DeviceBuffer, GemvScratch, KvCacheMut, KvCacheRef, PrefillScratch, QuantFormat,
    QuantizedMatrixShape, RopeScratch, RopeShape, Stream, VectorShape,
};
use leone_gguf::ref_dequant;
use leone_gguf::{GgmlType, Gguf};
use rand::rngs::SmallRng;
use rand::{Rng, RngCore, SeedableRng};
use std::error::Error;
use std::path::PathBuf;
use support::{llama_model_path, model_path};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

struct GemvBuffers {
    weights: DeviceBuffer<u8>,
    input: DeviceBuffer<f32>,
    output: DeviceBuffer<f32>,
    scratch: GemvScratch,
}

fn assert_f32_bitwise_equal(left: &[f32], right: &[f32], label: &str) {
    assert_eq!(left.len(), right.len(), "{label} length");
    if let Some((index, (left_value, right_value))) = left
        .iter()
        .zip(right)
        .enumerate()
        .find(|(_, (left_value, right_value))| left_value.to_bits() != right_value.to_bits())
    {
        let mismatch_count = left
            .iter()
            .zip(right)
            .filter(|(left_value, right_value)| left_value.to_bits() != right_value.to_bits())
            .count();
        panic!(
            "{label} changed at {index}: {left_value:e} != {right_value:e}; {mismatch_count} mismatches"
        );
    }
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn fixed_reductions_are_bitwise_deterministic() -> TestResult {
    let shape = QuantizedMatrixShape::new(4_096, 4_096, QuantFormat::Q4K)?;
    let weights = quantized_bytes(shape, 0x6465_7465_726d_5f77);
    let input = random_f32(shape.columns(), 0x6465_7465_726d_5f78, -0.25..0.25);
    let first = run_gemv(&weights, &input, shape)?;
    let second = run_gemv(&weights, &input, shape)?;
    for (index, (left, right)) in first.iter().zip(&second).enumerate() {
        assert_eq!(left.to_bits(), right.to_bits(), "GEMV output {index}");
    }
    eprintln!("determinism: 4096 GEMV outputs match bitwise");
    Ok(())
}

fn run_gemv(
    weights: &[u8],
    input: &[f32],
    shape: QuantizedMatrixShape,
) -> Result<Vec<f32>, Box<dyn Error>> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let device_weights = device_weight_bytes(weights, shape)?;
    let GemvBuffers {
        weights: d_weights,
        input: d_input,
        output: mut d_output,
        mut scratch,
    } = run_gemv_buffers(&context, &device_weights, input, shape)?;
    run_gemv_launch(
        &stream,
        &d_weights,
        &d_input,
        &mut d_output,
        &mut scratch,
        shape,
    )?;
    stream.synchronize()?;
    let mut output = vec![0.0; shape.rows()];
    d_output.copy_to(&mut output)?;
    Ok(output)
}

fn run_gemv_buffers(
    context: &Context,
    weights: &[u8],
    input: &[f32],
    shape: QuantizedMatrixShape,
) -> TestResult<GemvBuffers> {
    Ok(GemvBuffers {
        weights: context.copy_to_device(weights)?,
        input: context.copy_to_device(input)?,
        output: context.alloc(shape.rows())?,
        scratch: GemvScratch::new(context, shape)?,
    })
}

fn run_gemv_launch(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: QuantizedMatrixShape,
) -> TestResult {
    match shape.format() {
        QuantFormat::Q4K => gemv_q4_k(stream, weights, input, output, scratch, shape)?,
        QuantFormat::Q6K => gemv_q6_k(stream, weights, input, output, scratch, shape)?,
        QuantFormat::Q8Zero => gemv_q8_0(stream, weights, input, output, scratch, shape)?,
    }
    Ok(())
}

fn quantized_bytes(shape: QuantizedMatrixShape, seed: u64) -> Vec<u8> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut bytes = vec![0; shape.bytes()];
    rng.fill_bytes(&mut bytes);
    for row in bytes.chunks_exact_mut(shape.row_bytes()) {
        for block in row.chunks_exact_mut(shape.format().block_bytes()) {
            match shape.format() {
                QuantFormat::Q4K => {
                    set_half(block, 0, rng.random_range(0.001_f32..0.05));
                    set_half(block, 2, rng.random_range(0.001_f32..0.05));
                }
                QuantFormat::Q6K => {
                    set_half(block, 208, rng.random_range(0.001_f32..0.05));
                }
                QuantFormat::Q8Zero => {
                    set_half(block, 0, rng.random_range(0.001_f32..0.05));
                }
            }
        }
    }
    bytes
}

fn device_weight_bytes(
    bytes: &[u8],
    shape: QuantizedMatrixShape,
) -> Result<Vec<u8>, Box<dyn Error>> {
    match shape.format() {
        QuantFormat::Q4K => Ok(repack_q4_k(bytes)?),
        QuantFormat::Q6K | QuantFormat::Q8Zero => Ok(bytes.to_vec()),
    }
}

fn random_f32(elements: usize, seed: u64, range: std::ops::Range<f32>) -> Vec<f32> {
    let mut rng = SmallRng::seed_from_u64(seed);
    (0..elements)
        .map(|_| rng.random_range(range.clone()))
        .collect()
}

fn gemv_oracle(
    weights: &[u8],
    input: &[f32],
    shape: QuantizedMatrixShape,
) -> Result<Vec<f64>, Box<dyn Error>> {
    (0..shape.rows())
        .map(|row| gemv_row_oracle(weights, input, shape, row))
        .collect()
}

fn gemv_spot_oracle(
    weights: &[u8],
    input: &[f32],
    shape: QuantizedMatrixShape,
    rows: &[usize],
) -> Result<Vec<f64>, Box<dyn Error>> {
    rows.iter()
        .map(|row| gemv_row_oracle(weights, input, shape, *row))
        .collect()
}

fn gemv_row_oracle(
    weights: &[u8],
    input: &[f32],
    shape: QuantizedMatrixShape,
    row: usize,
) -> Result<f64, Box<dyn Error>> {
    let start = row * shape.row_bytes();
    let values = dequant_row(
        shape.format(),
        &weights[start..start + shape.row_bytes()],
        shape.columns(),
    )?;
    Ok(values
        .iter()
        .zip(input)
        .map(|(weight, input)| f64::from(*weight) * f64::from(*input))
        .sum())
}

fn dequant_row(
    format: QuantFormat,
    bytes: &[u8],
    elements: usize,
) -> ref_dequant::Result<Vec<f32>> {
    match format {
        QuantFormat::Q4K => ref_dequant::q4_k::dequant_row(bytes, elements),
        QuantFormat::Q6K => ref_dequant::q6_k::dequant_row(bytes, elements),
        QuantFormat::Q8Zero => ref_dequant::q8_0::dequant_row(bytes, elements),
    }
}

fn rms_oracle(
    left: &[f32],
    right: Option<&[f32]>,
    weight: &[f32],
    shape: VectorShape,
    epsilon: f32,
) -> Vec<f64> {
    let mut output = Vec::with_capacity(shape.elements());
    for row in 0..shape.rows() {
        let base = row * shape.columns();
        let square_sum = (0..shape.columns())
            .map(|column| {
                let mut value = f64::from(left[base + column]);
                if let Some(right) = right {
                    value += f64::from(right[base + column]);
                }
                value * value
            })
            .sum::<f64>();
        let inverse = 1.0 / (square_sum / shape.columns() as f64 + f64::from(epsilon)).sqrt();
        for column in 0..shape.columns() {
            let mut value = f64::from(left[base + column]);
            if let Some(right) = right {
                value += f64::from(right[base + column]);
            }
            output.push(value * f64::from(weight[column]) * inverse);
        }
    }
    output
}

fn rms_rope_oracle(
    input: &[f32],
    weight: &[f32],
    shape: VectorShape,
    position: usize,
    epsilon: f32,
    theta: f32,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let normalized = rms_oracle(input, None, weight, shape, epsilon)
        .into_iter()
        .map(|value| value as f32)
        .collect::<Vec<_>>();
    let rope_shape = RopeShape::new(1, shape.rows(), shape.columns())?;
    Ok(rope_oracle(
        &normalized,
        &[position as u32],
        rope_shape,
        theta,
    ))
}

fn rope_oracle(input: &[f32], positions: &[u32], shape: RopeShape, theta: f32) -> Vec<f64> {
    let mut output = input.iter().copied().map(f64::from).collect::<Vec<_>>();
    let half = shape.head_dim() / 2;
    for (token, position) in positions.iter().copied().enumerate() {
        for head in 0..shape.heads() {
            let base = (token * shape.heads() + head) * shape.head_dim();
            for pair in 0..half {
                let angle = f64::from(position)
                    * f64::from(theta).powf(-2.0 * pair as f64 / shape.head_dim() as f64);
                let (sine, cosine) = angle.sin_cos();
                let first = f64::from(input[base + pair]);
                let second = f64::from(input[base + pair + half]);
                output[base + pair] = first * cosine - second * sine;
                output[base + pair + half] = first * sine + second * cosine;
            }
        }
    }
    output
}

fn rope_adjacent_oracle(
    input: &[f32],
    position: usize,
    shape: RopeShape,
    theta: f32,
    factors: &[f32],
) -> Vec<f64> {
    let mut output = input.iter().copied().map(f64::from).collect::<Vec<_>>();
    let half = shape.head_dim() / 2;
    for token in 0..shape.tokens() {
        for head in 0..shape.heads() {
            let base = (token * shape.heads() + head) * shape.head_dim();
            for (pair, &factor) in factors.iter().take(half).enumerate() {
                let inverse = f64::from(theta).powf(-2.0 * pair as f64 / shape.head_dim() as f64)
                    / f64::from(factor);
                let angle = (position + token) as f64 * inverse;
                let (sine, cosine) = angle.sin_cos();
                let first_index = base + pair * 2;
                let second_index = first_index + 1;
                let first = f64::from(input[first_index]);
                let second = f64::from(input[second_index]);
                output[first_index] = first * cosine - second * sine;
                output[second_index] = first * sine + second * cosine;
            }
        }
    }
    output
}

fn attention_oracle(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    shape: leone_cuda::AttentionShape,
    context_length: usize,
) -> Vec<f64> {
    let mut output = vec![0.0; shape.query_elements()];
    let group_size = shape.n_head() / shape.n_head_kv();
    let scale = 1.0 / (shape.head_dim() as f64).sqrt();
    for query_head in 0..shape.n_head() {
        let kv_head = query_head / group_size;
        let scores = (0..context_length)
            .map(|position| {
                let cache_base = (kv_head * shape.max_context() + position) * shape.head_dim();
                let dot = (0..shape.head_dim())
                    .map(|dimension| {
                        f64::from(query[query_head * shape.head_dim() + dimension])
                            * f64::from(keys[cache_base + dimension])
                    })
                    .sum::<f64>();
                dot * scale
            })
            .collect::<Vec<_>>();
        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let denominator = scores
            .iter()
            .map(|score| (score - maximum).exp())
            .sum::<f64>();
        for dimension in 0..shape.head_dim() {
            let numerator = scores
                .iter()
                .enumerate()
                .map(|(position, score)| {
                    let cache_index =
                        (kv_head * shape.max_context() + position) * shape.head_dim() + dimension;
                    (score - maximum).exp() * f64::from(values[cache_index])
                })
                .sum::<f64>();
            output[query_head * shape.head_dim() + dimension] = numerator / denominator;
        }
    }
    output
}

fn q8_kv_encode(values: &[f32], shape: leone_cuda::AttentionShape) -> Vec<u8> {
    assert_eq!(values.len(), shape.cache_elements());
    let blocks_per_row = shape.head_dim() / 32;
    let mut encoded = vec![0_u8; shape.cache_elements() / 32 * 34];
    for head in 0..shape.n_head_kv() {
        for position in 0..shape.max_context() {
            for block in 0..blocks_per_row {
                let logical_start =
                    (head * shape.max_context() + position) * shape.head_dim() + block * 32;
                let source = &values[logical_start..logical_start + 32];
                let maximum = source
                    .iter()
                    .fold(0.0_f32, |current, value| current.max(value.abs()));
                let scale = f16::from_f32(maximum / 127.0);
                let stored_scale = scale.to_f32();
                let byte_start =
                    ((head * shape.max_context() + position) * blocks_per_row + block) * 34;
                encoded[byte_start..byte_start + 2].copy_from_slice(&scale.to_bits().to_le_bytes());
                for (code, value) in encoded[byte_start + 2..byte_start + 34]
                    .iter_mut()
                    .zip(source)
                {
                    let quantized = if stored_scale == 0.0 {
                        0
                    } else {
                        (*value / stored_scale)
                            .round_ties_even()
                            .clamp(-127.0, 127.0) as i8
                    };
                    *code = quantized as u8;
                }
            }
        }
    }
    encoded
}

fn q8_kv_decode(encoded: &[u8], shape: leone_cuda::AttentionShape) -> Vec<f32> {
    assert_eq!(encoded.len(), shape.cache_elements() / 32 * 34);
    (0..shape.cache_elements())
        .map(|logical_index| {
            let block_start = (logical_index / 32) * 34;
            let scale = f16::from_bits(u16::from_le_bytes([
                encoded[block_start],
                encoded[block_start + 1],
            ]))
            .to_f32();
            let code = encoded[block_start + 2 + logical_index % 32] as i8;
            scale * f32::from(code)
        })
        .collect()
}

fn prefill_attention_oracle(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    shape: leone_cuda::AttentionShape,
    start_position: usize,
    tokens: usize,
) -> Vec<f64> {
    let mut output = Vec::with_capacity(tokens * shape.query_elements());
    for token in 0..tokens {
        let base = token * shape.query_elements();
        let rounded_query = query[base..base + shape.query_elements()]
            .iter()
            .map(|value| f16::from_f32(*value).to_f32())
            .collect::<Vec<_>>();
        output.extend(attention_oracle(
            &rounded_query,
            keys,
            values,
            shape,
            start_position + token + 1,
        ));
    }
    output
}

#[derive(Debug, Clone, Copy)]
struct ErrorStats {
    max_abs: f64,
    max_rel: f64,
    max_rel_above_floor: f64,
    max_reference_abs: f64,
}

impl ErrorStats {
    fn relative_l_inf(self) -> f64 {
        if self.max_reference_abs == 0.0 {
            self.max_abs
        } else {
            self.max_abs / self.max_reference_abs
        }
    }
}

impl std::fmt::Display for ErrorStats {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "max_abs={:.6e}, rel_l_inf={:.6e}, max_rel={:.6e}, max_rel_ref_ge_1e-2={:.6e}",
            self.max_abs,
            self.relative_l_inf(),
            self.max_rel,
            self.max_rel_above_floor
        )
    }
}

fn assert_close(
    name: &str,
    actual: &[f32],
    expected: &[f64],
    absolute_tolerance: f64,
    relative_tolerance: f64,
) -> ErrorStats {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    let mut stats = ErrorStats {
        max_abs: 0.0,
        max_rel: 0.0,
        max_rel_above_floor: 0.0,
        max_reference_abs: 0.0,
    };
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let actual = f64::from(*actual);
        let absolute = (actual - expected).abs();
        let relative = if *expected == 0.0 {
            if absolute == 0.0 {
                0.0
            } else {
                f64::INFINITY
            }
        } else {
            absolute / expected.abs()
        };
        stats.max_abs = stats.max_abs.max(absolute);
        stats.max_rel = stats.max_rel.max(relative);
        stats.max_reference_abs = stats.max_reference_abs.max(expected.abs());
        if expected.abs() >= 1e-2 {
            stats.max_rel_above_floor = stats.max_rel_above_floor.max(relative);
        }
        let bound = absolute_tolerance + relative_tolerance * expected.abs();
        assert!(
            absolute <= bound,
            "{name} differs at {index}: actual={actual:.9e}, expected={expected:.9e}, abs={absolute:.9e}, bound={bound:.9e}"
        );
    }
    stats
}

fn set_half(block: &mut [u8], offset: usize, value: f32) {
    block[offset..offset + 2].copy_from_slice(&f16::from_f32(value).to_bits().to_le_bytes());
}
