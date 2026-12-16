#![allow(dead_code)]

use half::f16;
use leone::backend::{LogitRows, RowWorkspacePlan};
use leone::{
    AttentionShape, Backend, BufferLayout, GatedDeltaShape, GenerateOptions, GenerationSession,
    PrefillProgress, QuantFormat, RecurrentShape, Runtime,
};
use leone_gguf::ref_dequant;
use leone_metal::MetalBackend;
use rand::{rngs::SmallRng, Rng};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fs::File;
use std::io::{self, Read};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

pub fn qwen35_model() -> Option<PathBuf> {
    std::env::var_os("LEONE_METAL_QWEN35_MODEL").map(PathBuf::from)
}

pub fn qwen35_prompt_tokens(count: usize) -> Vec<u32> {
    (0..count)
        .map(|index| 1000 + (index * 37 % 5000) as u32)
        .collect()
}

pub fn complete_prefill(
    runtime: &mut Runtime<MetalBackend>,
    session: &mut GenerationSession<MetalBackend>,
    prompt: &[u32],
    options: GenerateOptions,
) -> Result<(), Box<dyn Error>> {
    let mut pending = runtime.begin_prefill(session, prompt, options)?;
    loop {
        let budget = pending.minimum_budget();
        match runtime.advance_prefill(pending, budget, || false)? {
            PrefillProgress::Pending(next) => pending = next,
            PrefillProgress::Ready(ready) => {
                runtime.finish_prefill(ready, session)?;
                return Ok(());
            }
            PrefillProgress::Cancelled(_) => {
                return Err(std::io::Error::other("prefill was cancelled").into());
            }
        }
    }
}

pub fn metal_backend() -> Option<MetalBackend> {
    match MetalBackend::new() {
        Ok(backend) => Some(backend),
        Err(error) => {
            #[cfg(target_os = "macos")]
            panic!("Metal initialization failed on macOS: {error}");
            #[cfg(not(target_os = "macos"))]
            {
                let _ = error;
                None
            }
        }
    }
}

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_bits().to_le_bytes())
        .collect()
}

pub fn u32_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub fn upload_f32<B: Backend>(backend: &mut B, values: &[f32]) -> B::Buffer {
    let layout = BufferLayout::f32(values.len()).expect("f32 layout");
    backend
        .upload(layout, &f32_bytes(values))
        .expect("upload f32 values")
}

pub fn upload_u32<B: Backend>(backend: &mut B, values: &[u32]) -> B::Buffer {
    let layout = BufferLayout::u32(values.len()).expect("u32 layout");
    backend
        .upload(layout, &u32_bytes(values))
        .expect("upload u32 values")
}

pub fn read_f32<B: Backend>(backend: &mut B, buffer: &B::Buffer, len: usize) -> Vec<f32> {
    let mut values = vec![0.0; len];
    backend
        .read_f32(buffer, &mut values)
        .expect("read f32 values");
    values
}

pub fn read_f16<B: Backend>(backend: &mut B, buffer: &B::Buffer, len: usize) -> Vec<f32> {
    let mut bits = vec![0_u16; len];
    backend
        .read_f16(buffer, &mut bits)
        .expect("read f16 values");
    bits.into_iter()
        .map(f16::from_bits)
        .map(f32::from)
        .collect()
}

pub fn seeded_values(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|index| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = (state >> 8) as f32 / 16_777_215.0;
            (unit * 2.0 - 1.0) * (1.0 + (index % 5) as f32 * 0.07)
        })
        .collect()
}

pub fn set_f16(bytes: &mut [u8], offset: usize, value: f32) {
    bytes[offset..offset + 2].copy_from_slice(&f16::from_f32(value).to_bits().to_le_bytes());
}

pub fn decode_rows(format: QuantFormat, bytes: &[u8], rows: usize, columns: usize) -> Vec<f32> {
    let row_bytes = columns / format.block_elements() * format.block_bytes();
    (0..rows)
        .flat_map(|row| {
            let start = row * row_bytes;
            let row_bytes = &bytes[start..start + row_bytes];
            match format {
                QuantFormat::Q4K => ref_dequant::q4_k::dequant_row(row_bytes, columns),
                QuantFormat::Q6K => ref_dequant::q6_k::dequant_row(row_bytes, columns),
                QuantFormat::Q8Zero => ref_dequant::q8_0::dequant_row(row_bytes, columns),
            }
            .expect("reference row decodes")
        })
        .collect()
}

pub fn q8_zero_matrix(rows: usize, columns: usize) -> Vec<u8> {
    let format = QuantFormat::Q8Zero;
    assert!(columns.is_multiple_of(format.block_elements()));
    let blocks_per_row = columns / format.block_elements();
    let mut bytes = vec![0_u8; rows * blocks_per_row * format.block_bytes()];
    for (block_index, block) in bytes.chunks_exact_mut(format.block_bytes()).enumerate() {
        let row = block_index / blocks_per_row;
        let scale = 0.03125 * (1 + block_index % 8) as f32;
        set_f16(block, 0, scale);
        for (index, byte) in block[2..].iter_mut().enumerate() {
            *byte = (index * 29 + block_index * 17 + row * 3) as u8;
        }
    }
    bytes
}

pub fn assert_close(name: &str, actual: &[f32], expected: &[f32], absolute: f32, relative: f32) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.is_finite(),
            "{name} at {index} is not finite: {actual}"
        );
        assert!(
            expected.is_finite(),
            "{name} oracle at {index} is not finite: {expected}"
        );
        let error = (*actual - *expected).abs();
        let bound = absolute + relative * expected.abs();
        assert!(
            error <= bound,
            "{name} differs at {index}: actual={actual:e}, expected={expected:e}, error={error:e}, bound={bound:e}"
        );
    }
}

pub fn matrix_dot(decoded: &[f32], rows: usize, columns: usize, input: &[f32]) -> Vec<f32> {
    assert_eq!(decoded.len(), rows * columns);
    assert_eq!(input.len(), columns);
    decoded
        .chunks_exact(columns)
        .map(|row| {
            row.iter()
                .zip(input)
                .fold(0.0_f32, |sum, (weight, value)| weight.mul_add(*value, sum))
        })
        .collect()
}

pub fn matrix_gemm(
    decoded: &[f32],
    rows: usize,
    columns: usize,
    input: &[f32],
    tokens: usize,
) -> Vec<f32> {
    assert_eq!(decoded.len(), rows * columns);
    assert_eq!(input.len(), tokens * columns);
    input
        .chunks_exact(columns)
        .flat_map(|input_row| matrix_dot(decoded, rows, columns, input_row))
        .collect()
}

pub fn random(rng: &mut SmallRng, count: usize, low: f32, high: f32) -> Vec<f32> {
    (0..count).map(|_| rng.random_range(low..=high)).collect()
}

pub fn bits_equal(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "element {i}: {a} vs {e}");
    }
}

pub fn assert_scaled_logit_close(actual: f32, expected: f32, name: &str) {
    let scale = actual.abs().max(expected.abs()).max(1.0);
    let difference = (actual - expected).abs();
    assert!(
        difference <= 5e-3 * scale,
        "{name} differs by {difference:e}"
    );
}

pub fn max_scaled_error(actual: &[f32], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(&a, &e)| {
            assert!(
                a.is_finite() && e.is_finite(),
                "non-finite comparison: {a} vs {e}"
            );
            (f64::from(a) - e).abs() / e.abs().max(1.0)
        })
        .fold(0.0, f64::max)
}

/// Prepares a row workspace for `rows` attention rows of `attention` with minimal other shapes.
pub fn prepare_rows_workspace<B: Backend>(backend: &mut B, attention: AttentionShape, rows: usize) {
    let recurrent = RecurrentShape::new(GatedDeltaShape::new(1, 1, 1, 1).unwrap(), 1).unwrap();
    backend
        .prepare_row_workspace(RowWorkspacePlan {
            rows: NonZeroUsize::new(rows).unwrap(),
            logits: LogitRows::Last,
            vocabulary: 1,
            hidden: 1,
            recurrent,
            attention,
        })
        .unwrap();
}

/// Returns the SHA-256 of the Q4_K_M model file that full-model tests accept for a GGUF
/// architecture name, or `None` for an architecture without a pinned file.
pub fn pinned_model_sha256(architecture: &str) -> Option<&'static str> {
    match architecture {
        "qwen3" => Some("d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"),
        "llama" => Some("1d0e9419ec4e12aef73ccf4ffd122703e94c48344a96bc7c5f0f2772c2152ce3"),
        _ => None,
    }
}

/// Returns the lowercase hexadecimal SHA-256 of the file at `path`.
pub fn file_sha256(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(format!("{:x}", digest.finalize()));
        }
        digest.update(&buffer[..read]);
    }
}
