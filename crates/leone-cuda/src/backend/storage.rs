use super::*;
use leone::backend::hybrid_readback_words;

pub(super) fn hybrid_readback_bytes(rows: usize) -> Result<usize, BackendError> {
    hybrid_readback_words(rows)?
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or(BackendError::SizeOverflow {
            field: "hybrid readback bytes",
        })
}

pub(super) fn validate_u32_read_range(
    buffer: &CudaBuffer,
    offset: usize,
    elements: usize,
) -> Result<(), BackendError> {
    let end = offset
        .checked_add(elements)
        .ok_or(BackendError::SizeOverflow {
            field: "u32 read range",
        })?;
    if end > buffer.layout.elements() {
        return Err(BackendError::SizeMismatch {
            name: "u32 read range",
            expected: end,
            actual: buffer.layout.elements(),
        });
    }
    Ok(())
}

/// An opaque buffer owned by the CUDA backend.
#[derive(Debug)]
pub struct CudaBuffer {
    pub(super) layout: BufferLayout,
    pub(super) storage: CudaStorage,
}

impl CudaBuffer {
    pub(super) fn memory_class(&self) -> MemoryClass {
        match &self.storage {
            CudaStorage::Bytes(buffer) => buffer.memory_class(),
            CudaStorage::F16(buffer) => buffer.memory_class(),
            CudaStorage::F32(buffer) => buffer.memory_class(),
            CudaStorage::U32(buffer) => buffer.memory_class(),
        }
    }

    pub(super) fn reclassify(&self, class: MemoryClass) {
        match &self.storage {
            CudaStorage::Bytes(buffer) => buffer.reclassify(class),
            CudaStorage::F16(buffer) => buffer.reclassify(class),
            CudaStorage::F32(buffer) => buffer.reclassify(class),
            CudaStorage::U32(buffer) => buffer.reclassify(class),
        }
    }

    pub(super) fn graph_keepalive(&self) -> DeviceAllocationKeepalive {
        match &self.storage {
            CudaStorage::Bytes(buffer) => buffer.keepalive(),
            CudaStorage::F16(buffer) => buffer.keepalive(),
            CudaStorage::F32(buffer) => buffer.keepalive(),
            CudaStorage::U32(buffer) => buffer.keepalive(),
        }
    }
}

pub(super) fn cuda_storage_device(storage: &CudaStorage) -> i32 {
    match storage {
        CudaStorage::Bytes(buffer) => buffer.device(),
        CudaStorage::F16(buffer) => buffer.device(),
        CudaStorage::F32(buffer) => buffer.device(),
        CudaStorage::U32(buffer) => buffer.device(),
    }
}

#[derive(Debug)]
pub(super) enum CudaStorage {
    Bytes(DeviceBuffer<u8>),
    F16(DeviceBuffer<u16>),
    F32(DeviceBuffer<f32>),
    U32(DeviceBuffer<u32>),
}

impl CudaBuffer {
    pub(super) fn f16(&self) -> Result<&DeviceBuffer<u16>, BackendError> {
        match &self.storage {
            CudaStorage::F16(buffer) => Ok(buffer),
            _ => Err(storage_error("read f16", self.layout.storage())),
        }
    }

    pub(super) fn f16_mut(&mut self) -> Result<&mut DeviceBuffer<u16>, BackendError> {
        match &mut self.storage {
            CudaStorage::F16(buffer) => Ok(buffer),
            _ => Err(storage_error("write f16", self.layout.storage())),
        }
    }

    pub(super) fn bytes(&self) -> Result<&DeviceBuffer<u8>, BackendError> {
        match &self.storage {
            CudaStorage::Bytes(buffer) => Ok(buffer),
            _ => Err(storage_error("read quantized bytes", self.layout.storage())),
        }
    }

    pub(super) fn bytes_mut(&mut self) -> Result<&mut DeviceBuffer<u8>, BackendError> {
        match &mut self.storage {
            CudaStorage::Bytes(buffer) => Ok(buffer),
            _ => Err(storage_error(
                "write quantized bytes",
                self.layout.storage(),
            )),
        }
    }

    pub(super) fn f32(&self) -> Result<&DeviceBuffer<f32>, BackendError> {
        match &self.storage {
            CudaStorage::F32(buffer) => Ok(buffer),
            _ => Err(storage_error("read f32", self.layout.storage())),
        }
    }

    pub(super) fn f32_mut(&mut self) -> Result<&mut DeviceBuffer<f32>, BackendError> {
        match &mut self.storage {
            CudaStorage::F32(buffer) => Ok(buffer),
            _ => Err(storage_error("write f32", self.layout.storage())),
        }
    }

    pub(super) fn u32(&self) -> Result<&DeviceBuffer<u32>, BackendError> {
        match &self.storage {
            CudaStorage::U32(buffer) => Ok(buffer),
            _ => Err(storage_error("read u32", self.layout.storage())),
        }
    }

    pub(super) fn u32_mut(&mut self) -> Result<&mut DeviceBuffer<u32>, BackendError> {
        match &mut self.storage {
            CudaStorage::U32(buffer) => Ok(buffer),
            _ => Err(storage_error("write u32", self.layout.storage())),
        }
    }
}

pub(super) fn upload_backend(
    backend: &mut CudaBackend,
    layout: BufferLayout,
    bytes: &[u8],
    staging: Option<&HostStaging>,
) -> Result<CudaBuffer, BackendError> {
    if bytes.len() != layout.bytes() {
        return Err(BackendError::SizeMismatch {
            name: "uploaded bytes",
            expected: layout.bytes(),
            actual: bytes.len(),
        });
    }
    let storage = upload_storage(backend, layout.storage(), bytes, staging)?;
    Ok(CudaBuffer { layout, storage })
}

fn upload_storage(
    backend: &mut CudaBackend,
    storage: BufferStorage,
    bytes: &[u8],
    staging: Option<&HostStaging>,
) -> Result<CudaStorage, BackendError> {
    match storage {
        BufferStorage::F16 | BufferStorage::F32 | BufferStorage::U32 => {
            upload_dense_storage(backend, storage, bytes, staging)
        }
        BufferStorage::BF16
        | BufferStorage::Q4K
        | BufferStorage::Q8Kv
        | BufferStorage::Q6K
        | BufferStorage::Q8Zero => upload_byte_storage(backend, storage, bytes, staging),
    }
}

pub(super) fn allocate_storage(
    context: &Context,
    layout: BufferLayout,
    class: MemoryClass,
) -> Result<CudaStorage, BackendError> {
    match layout.storage() {
        BufferStorage::F16 | BufferStorage::F32 | BufferStorage::U32 => {
            allocate_dense_storage(context, layout, class)
        }
        BufferStorage::BF16
        | BufferStorage::Q8Kv
        | BufferStorage::Q4K
        | BufferStorage::Q6K
        | BufferStorage::Q8Zero => allocate_byte_storage(context, layout, class),
    }
}

fn allocate_dense_storage(
    context: &Context,
    layout: BufferLayout,
    class: MemoryClass,
) -> Result<CudaStorage, BackendError> {
    match layout.storage() {
        BufferStorage::F16 => map_cuda_result(
            context.alloc_class(layout.elements(), class),
            "allocate f16 buffer",
        )
        .map(CudaStorage::F16),
        BufferStorage::F32 => map_cuda_result(
            context.alloc_class(layout.elements(), class),
            "allocate f32 buffer",
        )
        .map(CudaStorage::F32),
        BufferStorage::U32 => map_cuda_result(
            context.alloc_class(layout.elements(), class),
            "allocate u32 buffer",
        )
        .map(CudaStorage::U32),
        _ => unreachable!("allocate_dense_storage receives dense storage"),
    }
}

fn allocate_byte_storage(
    context: &Context,
    layout: BufferLayout,
    class: MemoryClass,
) -> Result<CudaStorage, BackendError> {
    map_cuda_result(
        context.alloc_class(layout.bytes(), class),
        "allocate byte buffer",
    )
    .map(CudaStorage::Bytes)
}

pub(super) fn clone_storage(
    stream: &Stream,
    source: &CudaStorage,
    destination: &mut CudaStorage,
) -> Result<(), BackendError> {
    match (source, destination) {
        (CudaStorage::Bytes(source), CudaStorage::Bytes(destination)) => destination
            .copy_from_device_async(stream, source)
            .map_err(|error| cuda_error("clone byte buffer", error)),
        (CudaStorage::F16(source), CudaStorage::F16(destination)) => destination
            .copy_from_device_async(stream, source)
            .map_err(|error| cuda_error("clone f16 buffer", error)),
        (CudaStorage::F32(source), CudaStorage::F32(destination)) => destination
            .copy_from_device_async(stream, source)
            .map_err(|error| cuda_error("clone f32 buffer", error)),
        (CudaStorage::U32(source), CudaStorage::U32(destination)) => destination
            .copy_from_device_async(stream, source)
            .map_err(|error| cuda_error("clone u32 buffer", error)),
        _ => Err(BackendError::operation(
            "clone buffer",
            "allocated storage does not match its source",
        )),
    }
}

pub(super) fn download_storage(
    storage: &CudaStorage,
    layout: BufferLayout,
) -> Result<Vec<u8>, BackendError> {
    if cfg!(target_endian = "big") {
        return Err(BackendError::operation(
            "download buffer",
            "raw CUDA snapshots require a little-endian host",
        ));
    }
    match storage {
        CudaStorage::Bytes(buffer) => download_raw(buffer, layout, "download byte snapshot"),
        CudaStorage::F16(buffer) => download_raw(buffer, layout, "download f16 snapshot"),
        CudaStorage::F32(buffer) => download_raw(buffer, layout, "download f32 snapshot"),
        CudaStorage::U32(buffer) => download_raw(buffer, layout, "download u32 snapshot"),
    }
}

fn download_raw<T: crate::cuda::DeviceCopy>(
    buffer: &DeviceBuffer<T>,
    layout: BufferLayout,
    operation: &'static str,
) -> Result<Vec<u8>, BackendError> {
    let bytes = layout.bytes();
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes)
        .map_err(|error| BackendError::operation(operation, error))?;
    values.resize(bytes, 0);
    map_cuda_result(buffer.copy_bytes_to(&mut values), operation)?;
    Ok(values)
}

pub(super) fn restore_storage(
    stream: &Stream,
    storage: &mut CudaStorage,
    bytes: &[u8],
) -> Result<(), BackendError> {
    match storage {
        CudaStorage::Bytes(buffer) => buffer
            .copy_bytes_from_async(stream, bytes)
            .map_err(|error| cuda_error("restore byte snapshot", error)),
        CudaStorage::F16(buffer) => buffer
            .copy_bytes_from_async(stream, bytes)
            .map_err(|error| cuda_error("restore f16 snapshot", error)),
        CudaStorage::F32(buffer) => buffer
            .copy_bytes_from_async(stream, bytes)
            .map_err(|error| cuda_error("restore f32 snapshot", error)),
        CudaStorage::U32(buffer) => buffer
            .copy_bytes_from_async(stream, bytes)
            .map_err(|error| cuda_error("restore u32 snapshot", error)),
    }
}

fn upload_dense_storage(
    backend: &mut CudaBackend,
    storage: BufferStorage,
    bytes: &[u8],
    staging: Option<&HostStaging>,
) -> Result<CudaStorage, BackendError> {
    match storage {
        BufferStorage::F16 => upload_f16_storage(backend, bytes, staging),
        BufferStorage::F32 => upload_f32_storage(backend, bytes, staging),
        BufferStorage::U32 => upload_u32_storage(backend, bytes, staging),
        _ => unreachable!("upload_dense_storage receives dense storage"),
    }
}

fn upload_f16_storage(
    backend: &CudaBackend,
    bytes: &[u8],
    staging: Option<&HostStaging>,
) -> Result<CudaStorage, BackendError> {
    let reservation = reserve_host_bytes(staging, bytes.len())?;
    let values = parse_f16(bytes)?;
    let staged = StagedHost::commit(reservation, values)?;
    map_cuda_result(
        backend
            .context
            .copy_to_device_class(&staged.value, MemoryClass::ModelWeight),
        "upload f16 buffer",
    )
    .map(CudaStorage::F16)
}

fn upload_f32_storage(
    backend: &CudaBackend,
    bytes: &[u8],
    staging: Option<&HostStaging>,
) -> Result<CudaStorage, BackendError> {
    let reservation = reserve_host_bytes(staging, bytes.len())?;
    let values = parse_f32(bytes)?;
    let staged = StagedHost::commit(reservation, values)?;
    map_cuda_result(
        backend
            .context
            .copy_to_device_class(&staged.value, MemoryClass::ModelWeight),
        "upload f32 buffer",
    )
    .map(CudaStorage::F32)
}

fn upload_u32_storage(
    backend: &CudaBackend,
    bytes: &[u8],
    staging: Option<&HostStaging>,
) -> Result<CudaStorage, BackendError> {
    let reservation = reserve_host_bytes(staging, bytes.len())?;
    let values = parse_u32(bytes)?;
    let staged = StagedHost::commit(reservation, values)?;
    map_cuda_result(
        backend
            .context
            .copy_to_device_class(&staged.value, MemoryClass::ModelWeight),
        "upload u32 buffer",
    )
    .map(CudaStorage::U32)
}

fn upload_byte_storage(
    backend: &mut CudaBackend,
    storage: BufferStorage,
    bytes: &[u8],
    staging: Option<&HostStaging>,
) -> Result<CudaStorage, BackendError> {
    match storage {
        BufferStorage::Q4K => upload_q4_k_storage(backend, bytes, staging),
        BufferStorage::BF16 | BufferStorage::Q8Kv | BufferStorage::Q6K | BufferStorage::Q8Zero => {
            Ok(CudaStorage::Bytes(
                backend
                    .context
                    .copy_to_device_class(bytes, MemoryClass::ModelWeight)
                    .map_err(|error| cuda_error("upload byte buffer", error))?,
            ))
        }
        _ => unreachable!("upload_byte_storage receives byte storage"),
    }
}

fn upload_q4_k_storage(
    backend: &mut CudaBackend,
    bytes: &[u8],
    staging: Option<&HostStaging>,
) -> Result<CudaStorage, BackendError> {
    let started = Instant::now();
    let reservation = reserve_host_bytes(staging, bytes.len())?;
    let repacked = repack_q4_k(bytes)
        .map_err(|error| BackendError::operation("repack Q4_K weights", error.to_string()))?;
    let staged = StagedHost::commit(reservation, repacked)?;
    backend.q4_repack_duration += started.elapsed();
    backend.q4_repack_source_bytes = backend
        .q4_repack_source_bytes
        .checked_add(
            u64::try_from(bytes.len()).map_err(|_| BackendError::SizeOverflow {
                field: "Q4_K repack source bytes",
            })?,
        )
        .ok_or(BackendError::SizeOverflow {
            field: "Q4_K repack source bytes",
        })?;
    Ok(CudaStorage::Bytes(
        backend
            .context
            .copy_to_device_class(&staged.value, MemoryClass::RepackedWeight)
            .map_err(|error| cuda_error("upload repacked Q4_K buffer", error))?,
    ))
}

struct StagedHost<T> {
    value: T,
    _allocation: Option<MemoryAllocation>,
}

impl<T> StagedHost<T> {
    fn commit(reservation: Option<MemoryReservation>, value: T) -> Result<Self, BackendError> {
        let allocation = match reservation {
            Some(reservation) => match reservation.commit() {
                Ok(allocation) => Some(allocation),
                Err(error) => {
                    drop(value);
                    return Err(error.into());
                }
            },
            None => None,
        };
        Ok(Self {
            value,
            _allocation: allocation,
        })
    }
}

fn reserve_host_bytes(
    staging: Option<&HostStaging>,
    bytes: usize,
) -> Result<Option<MemoryReservation>, BackendError> {
    let Some(staging) = staging else {
        return Ok(None);
    };
    let bytes = u64::try_from(bytes).map_err(|_| BackendError::SizeOverflow {
        field: "host staging bytes",
    })?;
    staging.reserve(bytes).map(Some).map_err(BackendError::from)
}

fn parse_f32(bytes: &[u8]) -> Result<Vec<f32>, BackendError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 4)
        .map_err(|error| BackendError::operation("parse f32 upload", error))?;
    values.extend(
        bytes
            .chunks_exact(4)
            .map(|value| f32::from_le_bytes([value[0], value[1], value[2], value[3]])),
    );
    Ok(values)
}

fn parse_f16(bytes: &[u8]) -> Result<Vec<u16>, BackendError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 2)
        .map_err(|error| BackendError::operation("parse f16 upload", error))?;
    values.extend(
        bytes
            .chunks_exact(2)
            .map(|value| u16::from_le_bytes([value[0], value[1]])),
    );
    Ok(values)
}

fn parse_u32(bytes: &[u8]) -> Result<Vec<u32>, BackendError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes.len() / 4)
        .map_err(|error| BackendError::operation("parse u32 upload", error))?;
    values.extend(
        bytes
            .chunks_exact(4)
            .map(|value| u32::from_le_bytes([value[0], value[1], value[2], value[3]])),
    );
    Ok(values)
}

impl CudaBackend {
    fn reserve_u32_readback(&mut self, elements: usize) -> Result<(), BackendError> {
        if self
            .readback_u32
            .as_ref()
            .is_some_and(|buffer| buffer.len() >= elements)
        {
            return Ok(());
        }
        if self.readback_u32.is_some() {
            if let Some(profiler) = &mut self.decode_profiler {
                profiler.stream_synchronizations += 1;
            }
            self.stream
                .synchronize()
                .map_err(|error| cuda_error("fence CUDA readback storage", error))?;
        }
        let buffer = self
            .context
            .alloc_mapped_class::<u32>(elements, MemoryClass::BackendScratch)
            .map_err(|error| cuda_error("allocate CUDA readback storage", error))?;
        self.readback_u32 = Some(buffer);
        Ok(())
    }

    pub(super) fn ensure_hybrid_readback(&mut self, rows: usize) -> Result<(), BackendError> {
        let elements = hybrid_readback_words(rows)?;
        self.reserve_u32_readback(elements)
    }

    fn u32_readback(&self) -> Result<&DeviceBuffer<u32>, BackendError> {
        self.readback_u32.as_ref().ok_or_else(|| {
            BackendError::operation("find CUDA readback storage", "storage is missing")
        })
    }

    pub(super) fn read_u32_range(
        &mut self,
        source: &DeviceBuffer<u32>,
        offset: usize,
        values: &mut [u32],
    ) -> Result<(), BackendError> {
        // Host reads remain valid at a full budget; only workspace admission grows staging.
        if self
            .readback_u32
            .as_ref()
            .is_some_and(|buffer| buffer.len() >= values.len())
        {
            self.read_u32_mapped(source, offset, values)?;
        } else {
            self.finish_device_work("finish u32 read")?;
            source
                .copy_range_to(offset, values)
                .map_err(|error| cuda_error("copy u32 range read", error))?;
        }
        self.context.record_device_to_host_transfer();
        Ok(())
    }

    fn read_u32_mapped(
        &mut self,
        source: &DeviceBuffer<u32>,
        offset: usize,
        values: &mut [u32],
    ) -> Result<(), BackendError> {
        source
            .copy_range_to_mapped_async(&self.stream, offset, self.u32_readback()?, values.len())
            .map_err(|error| cuda_error("enqueue u32 range read", error))?;
        self.finish_device_work("finish u32 read")?;
        self.u32_readback()?
            .read_host_range(values)
            .map_err(|error| cuda_error("read mapped u32 range", error))
    }
}
