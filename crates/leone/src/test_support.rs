//! Provides fixtures for tests in this crate and in the crates that depend on it.
//!
//! The module is compiled in every build because integration tests and other
//! crates link the normal library. It is not part of the documented API.

use crate::{Backend, BufferLayout, CpuBackend, CpuBuffer};

pub mod cpu_fixture;

/// Encodes `values` as little-endian `f32` bytes.
pub fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Uploads `values` as one `f32` buffer and panics when the upload fails.
pub fn upload_f32(backend: &mut CpuBackend, values: &[f32]) -> CpuBuffer {
    backend
        .upload(BufferLayout::f32(values.len()).unwrap(), &f32_bytes(values))
        .unwrap()
}
