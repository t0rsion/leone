use super::*;

fn zeroed<T: Default + Clone>(len: usize, operation: &'static str) -> Result<Vec<T>, BackendError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|error| BackendError::operation(operation, error))?;
    values.resize(len, T::default());
    Ok(values)
}

fn clone_values<T: Copy>(values: &[T], operation: &'static str) -> Result<Vec<T>, BackendError> {
    let mut clone = Vec::new();
    clone
        .try_reserve_exact(values.len())
        .map_err(|error| BackendError::operation(operation, error))?;
    clone.extend_from_slice(values);
    Ok(clone)
}

pub(super) fn clone_cpu_storage(storage: &CpuStorage) -> Result<CpuStorage, BackendError> {
    match storage {
        CpuStorage::Bytes(values) => Ok(CpuStorage::Bytes(clone_values(
            values,
            "clone quantized bytes",
        )?)),
        CpuStorage::F16(values) => Ok(CpuStorage::F16(clone_values(values, "clone f16")?)),
        CpuStorage::F32(values) => Ok(CpuStorage::F32(clone_values(values, "clone f32")?)),
        CpuStorage::U32(values) => Ok(CpuStorage::U32(clone_values(values, "clone u32")?)),
    }
}

fn encode_values<T, const N: usize, F: FnMut(&T) -> [u8; N]>(
    values: &[T],
    bytes: usize,
    mut encode: F,
) -> Result<Vec<u8>, BackendError> {
    let mut encoded = Vec::new();
    encoded
        .try_reserve_exact(bytes)
        .map_err(|error| BackendError::operation("encode CPU buffer", error))?;
    for value in values {
        encoded.extend_from_slice(&encode(value));
    }
    Ok(encoded)
}

pub(super) fn parse_cpu_storage(
    layout: BufferLayout,
    bytes: &[u8],
) -> Result<CpuStorage, BackendError> {
    match layout.storage() {
        BufferStorage::F16 => parse_f16(bytes).map(CpuStorage::F16),
        BufferStorage::F32 => parse_f32(bytes).map(CpuStorage::F32),
        BufferStorage::U32 => parse_u32(bytes).map(CpuStorage::U32),
        BufferStorage::BF16
        | BufferStorage::Q8Kv
        | BufferStorage::Q8Zero
        | BufferStorage::Q4K
        | BufferStorage::Q6K => clone_values(bytes, "copy stored bytes").map(CpuStorage::Bytes),
    }
}

pub(super) fn encode_cpu_storage(
    storage: &CpuStorage,
    bytes: usize,
) -> Result<Vec<u8>, BackendError> {
    match storage {
        CpuStorage::Bytes(values) => clone_values(values, "download quantized bytes"),
        CpuStorage::F16(values) => {
            encode_values(values, bytes, |value| value.to_bits().to_le_bytes())
        }
        CpuStorage::F32(values) => {
            encode_values(values, bytes, |value| value.to_bits().to_le_bytes())
        }
        CpuStorage::U32(values) => encode_values(values, bytes, |value| value.to_le_bytes()),
    }
}

fn parse_f16(bytes: &[u8]) -> Result<Vec<f16>, BackendError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 2)
        .map_err(|error| BackendError::operation("parse f16", error))?;
    values.extend(
        bytes
            .chunks_exact(2)
            .map(|value| f16::from_bits(u16::from_le_bytes([value[0], value[1]]))),
    );
    Ok(values)
}

fn parse_f32(bytes: &[u8]) -> Result<Vec<f32>, BackendError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 4)
        .map_err(|error| BackendError::operation("parse f32", error))?;
    values.extend(
        bytes
            .chunks_exact(4)
            .map(|value| f32::from_le_bytes([value[0], value[1], value[2], value[3]])),
    );
    Ok(values)
}

fn parse_u32(bytes: &[u8]) -> Result<Vec<u32>, BackendError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 4)
        .map_err(|error| BackendError::operation("parse u32", error))?;
    values.extend(
        bytes
            .chunks_exact(4)
            .map(|value| u32::from_le_bytes([value[0], value[1], value[2], value[3]])),
    );
    Ok(values)
}

pub(super) fn dequant(
    bytes: &[u8],
    elements: usize,
    format: QuantFormat,
) -> Result<Vec<f32>, BackendError> {
    match format {
        QuantFormat::Q4K => ref_dequant::q4_k::dequant_row(bytes, elements),
        QuantFormat::Q6K => ref_dequant::q6_k::dequant_row(bytes, elements),
        QuantFormat::Q8Zero => ref_dequant::q8_0::dequant_row(bytes, elements),
    }
    .map_err(|error| BackendError::operation("dequantize matrix row", error))
}

pub(super) fn emulate_q8_1(input: &[f32]) -> Vec<f32> {
    input
        .chunks(32)
        .flat_map(|block| {
            let maximum = block
                .iter()
                .fold(0.0_f32, |maximum, value| maximum.max(value.abs()));
            let scale = maximum / 127.0;
            let stored_scale = f16::from_f32(scale).to_f32();
            block.iter().map(move |value| {
                let quantized = if maximum == 0.0 {
                    0.0
                } else {
                    (*value / scale).round_ties_even()
                };
                quantized * stored_scale
            })
        })
        .collect()
}

pub(super) fn allocate_cpu_storage(layout: BufferLayout) -> Result<CpuStorage, BackendError> {
    match layout.storage() {
        BufferStorage::F16 => zeroed(layout.elements(), "allocate f16").map(CpuStorage::F16),
        BufferStorage::F32 => zeroed(layout.elements(), "allocate f32").map(CpuStorage::F32),
        BufferStorage::U32 => zeroed(layout.elements(), "allocate u32").map(CpuStorage::U32),
        BufferStorage::BF16
        | BufferStorage::Q8Kv
        | BufferStorage::Q8Zero
        | BufferStorage::Q4K
        | BufferStorage::Q6K => {
            zeroed(layout.bytes(), "allocate stored bytes").map(CpuStorage::Bytes)
        }
    }
}

pub(super) fn q8_kv_store(cache: &mut [u8], logical_start: usize, values: &[f32]) {
    for (block_offset, block) in values.chunks_exact(32).enumerate() {
        let maximum = block
            .iter()
            .fold(0.0_f32, |value, next| value.max(next.abs()));
        let scale = if maximum == 0.0 { 0.0 } else { maximum / 127.0 };
        let block_index = logical_start / 32 + block_offset;
        let byte_start = block_index * 34;
        cache[byte_start..byte_start + 2]
            .copy_from_slice(&f16::from_f32(scale).to_bits().to_le_bytes());
        let stored_scale = f16::from_f32(scale).to_f32();
        for (code, value) in cache[byte_start + 2..byte_start + 34].iter_mut().zip(block) {
            let quantized = if stored_scale == 0.0 {
                0
            } else {
                (*value / stored_scale).round().clamp(-127.0, 127.0) as i8
            };
            *code = quantized as u8;
        }
    }
}

pub(super) fn q8_kv_load(cache: &[u8], logical_index: usize) -> f32 {
    let byte_start = (logical_index / 32) * 34;
    let scale = f16::from_bits(u16::from_le_bytes([
        cache[byte_start],
        cache[byte_start + 1],
    ]))
    .to_f32();
    let code = cache[byte_start + 2 + logical_index % 32] as i8;
    f32::from(code) * scale
}
