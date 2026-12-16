#![allow(dead_code)]

use leone::{Backend, BufferLayout};
use leone_cuda::{CudaBackend, CudaBuffer};
use std::error::Error;
use std::path::PathBuf;

pub fn model_path() -> PathBuf {
    if let Some(path) = std::env::var_os("LEONE_TEST_QWEN3_MODEL") {
        return PathBuf::from(path);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|path| path.parent())
        .expect("crate is under workspace/crates")
        .join("models/Qwen3-8B-Q4_K_M.gguf")
}

pub fn llama_model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|path| path.parent())
        .expect("crate is under workspace/crates")
        .join("models/Llama-3.2-1B-Instruct-Q4_K_M.gguf")
}

pub fn qwen35_model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf")
}

type TestResult<T> = Result<T, Box<dyn Error>>;

pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub fn upload_f32<B: Backend>(backend: &mut B, values: &[f32]) -> TestResult<B::Buffer> {
    Ok(backend.upload(BufferLayout::f32(values.len())?, &f32_bytes(values))?)
}

pub fn read_f32(
    backend: &mut CudaBackend,
    buffer: &CudaBuffer,
    elements: usize,
) -> TestResult<Vec<f32>> {
    let mut values = vec![0.0; elements];
    backend.read_f32(buffer, &mut values)?;
    Ok(values)
}

pub fn snapshot_f32(backend: &mut CudaBackend, buffer: &CudaBuffer) -> TestResult<Vec<f32>> {
    Ok(backend
        .download_buffer(buffer)?
        .bytes()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect())
}

pub fn f16_codes(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|value| half::f16::from_f32(*value).to_bits())
        .collect()
}

pub fn q8_bytes(values: &[f32]) -> Vec<u8> {
    values
        .chunks_exact(32)
        .flat_map(|block| {
            let mut bytes = half::f16::from_f32(1.0 / 256.0).to_le_bytes().to_vec();
            bytes.extend(block.iter().map(|value| (*value * 256.0) as i8 as u8));
            bytes
        })
        .collect()
}

pub fn bits_equal(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "element {i}: {a} vs {e}");
    }
}
