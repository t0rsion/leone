use super::*;

#[derive(Debug)]
pub(super) struct SpanTableInput {
    pub(super) descriptors: Vec<KvSpanDescriptor>,
    pub(super) allocations: Vec<KvSpanAllocation>,
    pub(super) owners: Vec<KvSpanOwners>,
    pub(super) mapped_tokens: usize,
}

pub(super) fn span_descriptor(
    key: &CudaBuffer,
    value: &CudaBuffer,
    logical_start: usize,
    mapped_tokens: usize,
    capacity_tokens: usize,
    shape: AttentionShape,
) -> Result<(KvSpanDescriptor, KvSpanAllocation, KvSpanOwners), BackendError> {
    validate_span_descriptor_range(
        logical_start,
        mapped_tokens,
        capacity_tokens,
        shape,
        key.layout.elements(),
        value.layout.elements(),
    )?;
    let storage = span_storage(key, value)?;
    let descriptor = span_descriptor_for_storage(
        key,
        value,
        storage,
        logical_start,
        mapped_tokens,
        capacity_tokens,
    )?;
    let allocations = span_allocation_for_storage(key, value, storage)?;
    let owners = span_owners_for_storage(key, value, storage)?;
    Ok((descriptor, allocations, owners))
}

fn validate_span_descriptor_range(
    logical_start: usize,
    mapped_tokens: usize,
    capacity_tokens: usize,
    shape: AttentionShape,
    key_elements: usize,
    value_elements: usize,
) -> Result<(), BackendError> {
    if mapped_tokens == 0 || capacity_tokens == 0 || mapped_tokens > capacity_tokens {
        return Err(BackendError::operation(
            "build KV span descriptor",
            "mapped tokens must fit a nonempty span capacity",
        ));
    }
    let physical_end =
        logical_start
            .checked_add(capacity_tokens)
            .ok_or(BackendError::SizeOverflow {
                field: "KV span physical end",
            })?;
    if physical_end > shape.max_context() {
        return Err(BackendError::PositionOutOfBounds {
            position: physical_end - 1,
            max_context: shape.max_context(),
        });
    }
    let elements = capacity_tokens
        .checked_mul(shape.projected_kv_elements()?)
        .ok_or(BackendError::SizeOverflow {
            field: "KV span physical elements",
        })?;
    if key_elements != elements || value_elements != elements {
        return Err(BackendError::SizeMismatch {
            name: "KV span physical elements",
            expected: elements,
            actual: key_elements.min(value_elements),
        });
    }
    Ok(())
}

fn span_storage(key: &CudaBuffer, value: &CudaBuffer) -> Result<BufferStorage, BackendError> {
    if cuda_storage_device(&key.storage) != cuda_storage_device(&value.storage) {
        return Err(BackendError::operation(
            "build KV span descriptor",
            "key and value buffers use different CUDA devices",
        ));
    }
    let key_storage = key.layout.storage();
    let value_storage = value.layout.storage();
    if key_storage != value_storage {
        return Err(BackendError::operation(
            "build KV span descriptor",
            "key and value buffers must use matching FP32, FP16, or q8 KV storage",
        ));
    }
    match key_storage {
        BufferStorage::F32 | BufferStorage::F16 | BufferStorage::Q8Kv => Ok(key_storage),
        _ => Err(BackendError::operation(
            "build KV span descriptor",
            "key and value buffers must use matching FP32, FP16, or q8 KV storage",
        )),
    }
}

fn span_descriptor_for_storage(
    key: &CudaBuffer,
    value: &CudaBuffer,
    storage: BufferStorage,
    logical_start: usize,
    mapped_tokens: usize,
    capacity_tokens: usize,
) -> Result<KvSpanDescriptor, BackendError> {
    match (storage, &key.storage, &value.storage) {
        (BufferStorage::F32, CudaStorage::F32(key), CudaStorage::F32(value)) => {
            Ok(crate::cuda::kv_span_descriptor(
                key,
                value,
                logical_start,
                mapped_tokens,
                capacity_tokens,
            ))
        }
        (BufferStorage::F16, CudaStorage::F16(key), CudaStorage::F16(value)) => {
            Ok(crate::cuda::kv_span_descriptor(
                key,
                value,
                logical_start,
                mapped_tokens,
                capacity_tokens,
            ))
        }
        (BufferStorage::Q8Kv, CudaStorage::Bytes(key), CudaStorage::Bytes(value)) => {
            Ok(crate::cuda::kv_span_descriptor(
                key,
                value,
                logical_start,
                mapped_tokens,
                capacity_tokens,
            ))
        }
        _ => Err(BackendError::operation(
            "build KV span descriptor",
            "storage variant does not match KV span storage",
        )),
    }
}

fn span_allocation_for_storage(
    key: &CudaBuffer,
    value: &CudaBuffer,
    storage: BufferStorage,
) -> Result<KvSpanAllocation, BackendError> {
    match (storage, &key.storage, &value.storage) {
        (BufferStorage::F32, CudaStorage::F32(key), CudaStorage::F32(value)) => {
            Ok(kv_span_allocation(key, value))
        }
        (BufferStorage::F16, CudaStorage::F16(key), CudaStorage::F16(value)) => {
            Ok(kv_span_allocation(key, value))
        }
        (BufferStorage::Q8Kv, CudaStorage::Bytes(key), CudaStorage::Bytes(value)) => {
            Ok(kv_span_allocation(key, value))
        }
        _ => Err(BackendError::operation(
            "build KV span descriptor",
            "storage variant does not match KV span storage",
        )),
    }
}

fn span_owners_for_storage(
    key: &CudaBuffer,
    value: &CudaBuffer,
    storage: BufferStorage,
) -> Result<KvSpanOwners, BackendError> {
    match (storage, &key.storage, &value.storage) {
        (BufferStorage::F32, CudaStorage::F32(key), CudaStorage::F32(value)) => {
            Ok(kv_span_owners(key, value))
        }
        (BufferStorage::F16, CudaStorage::F16(key), CudaStorage::F16(value)) => {
            Ok(kv_span_owners(key, value))
        }
        (BufferStorage::Q8Kv, CudaStorage::Bytes(key), CudaStorage::Bytes(value)) => {
            Ok(kv_span_owners(key, value))
        }
        _ => Err(BackendError::operation(
            "build KV span descriptor",
            "storage variant does not match KV span storage",
        )),
    }
}

pub(super) fn read_span_descriptors(
    cache: KvReadView<'_, CudaBuffer>,
    shape: AttentionShape,
) -> Result<SpanTableInput, BackendError> {
    if cache.spans().is_empty() {
        return Err(BackendError::Zero {
            field: "KV read spans",
        });
    }
    let mut descriptors = Vec::with_capacity(cache.spans().len());
    let mut allocations = Vec::with_capacity(cache.spans().len());
    let mut owners = Vec::with_capacity(cache.spans().len());
    for span in cache.spans() {
        let (descriptor, allocation, owner) = span_descriptor(
            span.key(),
            span.value(),
            span.logical_start(),
            span.token_count(),
            span.capacity_token_count(),
            shape,
        )?;
        descriptors.push(descriptor);
        allocations.push(allocation);
        owners.push(owner);
    }
    Ok(SpanTableInput {
        descriptors,
        allocations,
        owners,
        mapped_tokens: cache.mapped_tokens(),
    })
}

fn span_table_matches_view(
    table: &KvSpanTable,
    cache: KvReadView<'_, CudaBuffer>,
    shape: AttentionShape,
) -> Result<bool, BackendError> {
    if table.entries().len() != cache.spans().len() {
        return Ok(false);
    }
    for (span, (expected, identity)) in cache.spans().iter().zip(table.entries()) {
        let (descriptor, allocation, _) = span_descriptor(
            span.key(),
            span.value(),
            span.logical_start(),
            span.token_count(),
            span.capacity_token_count(),
            shape,
        )?;
        if descriptor != *expected || allocation != *identity {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) fn write_span_descriptor(
    target: KvWriteSpan<'_, CudaBuffer>,
    shape: AttentionShape,
) -> Result<
    (
        KvSpanDescriptor,
        KvSpanAllocation,
        KvSpanOwners,
        &mut CudaBuffer,
        &mut CudaBuffer,
    ),
    BackendError,
> {
    let (key, value, logical_start, capacity) = target.into_parts();
    let capacity = capacity.get();
    let (descriptor, allocation, owners) =
        span_descriptor(key, value, logical_start, capacity, capacity, shape)?;
    Ok((descriptor, allocation, owners, key, value))
}

pub(super) fn matching_span_storage(
    operation: &'static str,
    key: &CudaBuffer,
    value: &CudaBuffer,
) -> Result<BufferStorage, BackendError> {
    let storage = key.layout.storage();
    if value.layout.storage() != storage {
        return Err(BackendError::operation(
            operation,
            "key and value cache storage differs",
        ));
    }
    match storage {
        BufferStorage::F32 | BufferStorage::F16 | BufferStorage::Q8Kv => Ok(storage),
        _ => Err(storage_error(operation, storage)),
    }
}

pub(super) fn validate_span_host_position(
    target: &KvWriteSpan<'_, CudaBuffer>,
    shape: AttentionShape,
    position: Position<'_, CudaBuffer>,
) -> Result<(), BackendError> {
    if let Position::Host(position) = position {
        if position >= shape.max_context() {
            return Err(BackendError::PositionOutOfBounds {
                position,
                max_context: shape.max_context(),
            });
        }
        let span_end = target
            .logical_start()
            .checked_add(target.capacity_token_count())
            .ok_or(BackendError::SizeOverflow {
                field: "KV span logical end",
            })?;
        if position < target.logical_start() || position >= span_end {
            return Err(BackendError::PositionOutsideSpan {
                position,
                start: target.logical_start(),
                end: span_end,
            });
        }
    }
    Ok(())
}

pub(super) fn validate_span_range(
    target: &KvWriteSpan<'_, CudaBuffer>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
    field: &'static str,
) -> Result<usize, BackendError> {
    if tokens == 0 {
        return Err(BackendError::Zero { field });
    }
    let end_position = start_position
        .checked_add(tokens)
        .ok_or(BackendError::SizeOverflow {
            field: "KV span append end position",
        })?;
    if end_position > shape.max_context() {
        return Err(BackendError::PositionOutOfBounds {
            position: end_position - 1,
            max_context: shape.max_context(),
        });
    }
    target.local_range(start_position, tokens)?;
    Ok(end_position)
}

pub(super) fn validate_q8_span_shape(
    storage: BufferStorage,
    shape: AttentionShape,
) -> Result<(), BackendError> {
    if storage == BufferStorage::Q8Kv && !shape.head_dim().is_multiple_of(32) {
        return Err(BackendError::NotDivisible {
            field: "q8 KV head dimension",
            value: shape.head_dim(),
            divisor: 32,
        });
    }
    Ok(())
}

pub(super) fn cleared_span_error(context: &Context) -> Result<DeviceBuffer<u32>, BackendError> {
    let mut span_error = context
        .alloc_mapped_class::<u32>(SPAN_ERROR_WORDS, MemoryClass::BackendScratch)
        .map_err(|error| cuda_error("allocate CUDA span error state", error))?;
    span_error
        .write_host(&[0_u32; SPAN_ERROR_WORDS])
        .map_err(|error| cuda_error("initialize CUDA span error state", error))?;
    Ok(span_error)
}

pub(super) fn span_error_from_status(
    status: [u32; SPAN_ERROR_WORDS],
    max_context: usize,
) -> BackendError {
    let (position, start, end, kind) = match decode_span_error_status(status) {
        Ok(values) => values,
        Err(error) => return error,
    };
    if kind == 1 {
        return BackendError::PositionOutsideSpan {
            position,
            start,
            end,
        };
    }
    if kind == 0 {
        return BackendError::PositionOutOfBounds {
            position,
            max_context: span_read_bound(position, max_context, end),
        };
    }
    legacy_span_error(position, start, end, max_context)
}

fn legacy_span_error(
    position: usize,
    start: usize,
    end: usize,
    max_context: usize,
) -> BackendError {
    if start == 0 && start < end {
        return BackendError::PositionOutOfBounds {
            position,
            max_context: span_read_bound(position, max_context, end),
        };
    }
    if start < end {
        return BackendError::PositionOutsideSpan {
            position,
            start,
            end,
        };
    }
    BackendError::PositionOutOfBounds {
        position,
        max_context,
    }
}

fn decode_span_error_status(
    status: [u32; SPAN_ERROR_WORDS],
) -> Result<(usize, usize, usize, u32), BackendError> {
    let position = usize::try_from(status[1]).map_err(|_| BackendError::SizeOverflow {
        field: "CUDA span error position",
    })?;
    let start = u64::from(status[2]) | (u64::from(status[3]) << 32);
    let start = usize::try_from(start).map_err(|_| BackendError::SizeOverflow {
        field: "CUDA span error start",
    })?;
    let end = u64::from(status[4]) | (u64::from(status[5]) << 32);
    let end = usize::try_from(end).map_err(|_| BackendError::SizeOverflow {
        field: "CUDA span error end",
    })?;
    Ok((position, start, end, status[6]))
}

pub(super) fn span_cache_kind(
    cache: KvReadView<'_, CudaBuffer>,
    shape: AttentionShape,
) -> Result<BufferStorage, BackendError> {
    let first = cache.spans().first().ok_or(BackendError::Zero {
        field: "KV read spans",
    })?;
    let storage = first.key().layout.storage();
    if first.value().layout.storage() != storage {
        return Err(BackendError::operation(
            "read KV spans",
            "key and value cache storage differs",
        ));
    }
    for span in cache.spans().iter().skip(1) {
        if span.key().layout.storage() != storage || span.value().layout.storage() != storage {
            return Err(BackendError::operation(
                "read KV spans",
                "all spans must use one cache storage",
            ));
        }
    }
    validate_q8_span_shape(storage, shape)?;
    match storage {
        BufferStorage::F32 | BufferStorage::F16 | BufferStorage::Q8Kv => Ok(storage),
        storage => Err(storage_error("read KV spans", storage)),
    }
}

fn span_read_bound(position: usize, capacity: usize, mapped_tokens: usize) -> usize {
    if position >= capacity {
        capacity
    } else {
        mapped_tokens
    }
}

pub(super) fn validate_span_read_position(
    cache: KvReadView<'_, CudaBuffer>,
    shape: AttentionShape,
    position: Position<'_, CudaBuffer>,
) -> Result<(), BackendError> {
    match position {
        Position::Host(position) => {
            let end = position.checked_add(1).ok_or(BackendError::SizeOverflow {
                field: "KV span attention context length",
            })?;
            if end > shape.max_context() || end > cache.mapped_tokens() {
                return Err(BackendError::PositionOutOfBounds {
                    position,
                    max_context: span_read_bound(
                        position,
                        shape.max_context(),
                        cache.mapped_tokens(),
                    ),
                });
            }
        }
        Position::Device(position) => {
            position.u32()?;
        }
    }
    Ok(())
}

pub(super) fn prepare_attention_decode_span(
    backend: &mut CudaBackend,
    cache: KvReadView<'_, CudaBuffer>,
    shape: AttentionShape,
    position: Position<'_, CudaBuffer>,
) -> Result<(crate::AttentionShape, BufferStorage, usize, usize), BackendError> {
    let cuda_shape = attention_shape(shape)?;
    validate_span_read_position(cache, shape, position)?;
    let cache_kind = span_cache_kind(cache, shape)?;
    let table_input = read_span_descriptors(cache, shape)?;
    let table_index = backend.retain_span_table_input(&table_input)?;
    Ok((
        cuda_shape,
        cache_kind,
        table_index,
        table_input.mapped_tokens,
    ))
}

pub(super) fn validate_span_attention_range(
    shape: AttentionShape,
    mapped_tokens: usize,
    start_position: usize,
    positions: usize,
    field: &'static str,
) -> Result<(), BackendError> {
    if positions == 0 {
        return Err(BackendError::Zero { field });
    }
    let end_position = start_position
        .checked_add(positions)
        .ok_or(BackendError::SizeOverflow {
            field: "span attention end position",
        })?;
    if end_position > shape.max_context() || end_position > mapped_tokens {
        return Err(BackendError::PositionOutOfBounds {
            position: end_position - 1,
            max_context: span_read_bound(end_position - 1, shape.max_context(), mapped_tokens),
        });
    }
    Ok(())
}

pub(super) fn span_table_from_parts<'a>(
    graph_capture_active: bool,
    graph_tables: &'a [KvSpanTable],
    eager_tables: &'a [KvSpanTable],
    table_index: usize,
) -> Result<&'a DeviceBuffer<KvSpanDescriptor>, BackendError> {
    let tables = if graph_capture_active {
        graph_tables
    } else {
        eager_tables
    };
    tables
        .get(table_index)
        .map(KvSpanTable::device)
        .ok_or_else(|| BackendError::operation("find retained KV span table", "missing entry"))
}

pub(super) fn retained_span_table_with_error<'a>(
    graph_capture_active: bool,
    graph_span_tables: &'a [KvSpanTable],
    eager_span_tables: &'a [KvSpanTable],
    span_error: &'a mut DeviceBuffer<u32>,
    table_index: usize,
) -> Result<
    (
        &'a DeviceBuffer<KvSpanDescriptor>,
        &'a mut DeviceBuffer<u32>,
    ),
    BackendError,
> {
    let tables = if graph_capture_active {
        graph_span_tables
    } else {
        eager_span_tables
    };
    let table = tables
        .get(table_index)
        .map(KvSpanTable::device)
        .ok_or_else(|| BackendError::operation("find retained KV span table", "missing entry"))?;
    Ok((table, span_error))
}

impl CudaBackend {
    pub(super) fn arm_span_error(&mut self, max_context: usize) {
        self.span_error_max_context = Some(max_context);
        if self.graph_capture_active {
            self.decode_graph_span_max_context = Some(max_context);
        }
    }

    pub(super) fn ensure_span_execution_allowed(&self) -> Result<(), BackendError> {
        if self.graph_preflight_active {
            return Err(BackendError::operation(
                "execute KV span operation",
                "descriptor preflight is active",
            ));
        }
        Ok(())
    }

    pub(super) fn finish_span_error(&mut self) -> Result<(), BackendError> {
        let Some(max_context) = self.span_error_max_context else {
            return Ok(());
        };
        let mut status = [0_u32; SPAN_ERROR_WORDS];
        self.span_error
            .read_host(&mut status)
            .map_err(|error| cuda_error("read CUDA span error state", error))?;
        if status[0] == 0 {
            self.span_error_max_context = None;
            return Ok(());
        }
        self.span_error
            .write_host(&[0_u32; SPAN_ERROR_WORDS])
            .map_err(|error| cuda_error("clear CUDA span error state", error))?;
        self.span_error_max_context = None;
        Err(span_error_from_status(status, max_context))
    }

    pub(super) fn clear_span_error(&mut self) -> Result<(), BackendError> {
        self.span_error
            .write_host(&[0_u32; SPAN_ERROR_WORDS])
            .map_err(|error| cuda_error("clear CUDA span error state", error))?;
        self.span_error_max_context = None;
        Ok(())
    }

    pub(super) fn retain_span_table(
        &mut self,
        descriptors: &[KvSpanDescriptor],
        allocations: &[KvSpanAllocation],
        owners: &[KvSpanOwners],
    ) -> Result<usize, BackendError> {
        self.validate_span_table_devices(allocations)?;
        if self.graph_capture_active {
            return self.graph_span_table_index(descriptors, allocations);
        }
        if self.graph_preflight_active {
            if let Some(index) = self
                .pending_graph_span_tables
                .iter()
                .position(|table| table.matches(descriptors, allocations))
            {
                return Ok(index);
            }
            return self.allocate_pending_graph_span_table(descriptors, allocations, owners);
        }
        if let Some(index) = self
            .eager_span_tables
            .iter()
            .position(|table| table.matches(descriptors, allocations))
        {
            return Ok(index);
        }
        self.allocate_eager_span_table(descriptors, allocations, owners)
    }

    fn validate_span_table_devices(
        &self,
        allocations: &[KvSpanAllocation],
    ) -> Result<(), BackendError> {
        if allocations
            .iter()
            .any(|allocation| allocation.device != self.context.device())
        {
            return Err(BackendError::operation(
                "retain KV span table",
                "KV buffers use a different CUDA device",
            ));
        }
        Ok(())
    }

    fn graph_span_table_index(
        &self,
        descriptors: &[KvSpanDescriptor],
        allocations: &[KvSpanAllocation],
    ) -> Result<usize, BackendError> {
        self.graph_span_tables
            .iter()
            .position(|table| table.matches(descriptors, allocations))
            .ok_or_else(|| {
                BackendError::operation(
                    "retain KV span table",
                    "span table was not prepared before graph capture",
                )
            })
    }

    fn allocate_eager_span_table(
        &mut self,
        descriptors: &[KvSpanDescriptor],
        allocations: &[KvSpanAllocation],
        owners: &[KvSpanOwners],
    ) -> Result<usize, BackendError> {
        if self.eager_span_tables.len() >= MAX_EAGER_SPAN_TABLES {
            self.stream
                .synchronize()
                .map_err(|error| cuda_error("retire KV span tables", error))?;
            self.retire_eager_decode_workspaces();
        }
        let table = KvSpanTable::new(&self.context, descriptors, allocations, owners)
            .map_err(|error| cuda_error("allocate KV span table", error))?;
        self.eager_span_tables.push(table);
        Ok(self.eager_span_tables.len() - 1)
    }

    fn allocate_pending_graph_span_table(
        &mut self,
        descriptors: &[KvSpanDescriptor],
        allocations: &[KvSpanAllocation],
        owners: &[KvSpanOwners],
    ) -> Result<usize, BackendError> {
        if self.pending_graph_span_tables.len() >= MAX_GRAPH_SPAN_TABLES {
            return Err(BackendError::operation(
                "prepare decode graph",
                "descriptor table retention limit reached",
            ));
        }
        let table = KvSpanTable::new(&self.context, descriptors, allocations, owners)
            .map_err(|error| cuda_error("allocate KV graph span table", error))?;
        self.pending_graph_span_tables.push(table);
        Ok(self.pending_graph_span_tables.len() - 1)
    }

    pub(super) fn retain_span_table_input(
        &mut self,
        input: &SpanTableInput,
    ) -> Result<usize, BackendError> {
        self.retain_span_table(&input.descriptors, &input.allocations, &input.owners)
    }

    pub(super) fn retain_read_span_table(
        &mut self,
        cache: KvReadView<'_, CudaBuffer>,
        shape: AttentionShape,
    ) -> Result<usize, BackendError> {
        let tables = if self.graph_capture_active {
            &self.graph_span_tables
        } else {
            &self.eager_span_tables
        };
        for (index, table) in tables.iter().enumerate() {
            if span_table_matches_view(table, cache, shape)? {
                return Ok(index);
            }
        }
        let input = read_span_descriptors(cache, shape)?;
        self.retain_span_table_input(&input)
    }

    pub(super) fn has_retained_span_table(&self, input: &SpanTableInput) -> bool {
        if self.graph_preflight_active {
            return self
                .pending_graph_span_tables
                .iter()
                .any(|table| table.matches(&input.descriptors, &input.allocations));
        }
        self.eager_span_tables
            .iter()
            .chain(&self.graph_span_tables)
            .any(|table| table.matches(&input.descriptors, &input.allocations))
    }

    pub(super) fn retained_span_table(
        &self,
        table_index: usize,
    ) -> Result<&DeviceBuffer<KvSpanDescriptor>, BackendError> {
        let tables = if self.graph_capture_active {
            &self.graph_span_tables
        } else {
            &self.eager_span_tables
        };
        tables
            .get(table_index)
            .map(KvSpanTable::device)
            .ok_or_else(|| BackendError::operation("find retained KV span table", "missing entry"))
    }
}
