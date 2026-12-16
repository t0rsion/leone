use super::*;

/// An opaque shared-storage `MTLBuffer` owned by the Metal backend.
pub struct MetalBuffer {
    pub(super) layout: BufferLayout,
    pub(super) handle: Rc<crate::ffi::Buffer>,
    pub(super) allocation: Rc<MemoryAllocation>,
    pub(super) span_scratch: Rc<RefCell<Option<Rc<SpanScratchLease>>>>,
    pub(super) owner: u64,
}

impl MetalBuffer {
    pub(super) fn shared_handle(&self) -> Self {
        Self {
            layout: self.layout,
            handle: Rc::clone(&self.handle),
            allocation: Rc::clone(&self.allocation),
            span_scratch: Rc::clone(&self.span_scratch),
            owner: self.owner,
        }
    }
}

impl fmt::Debug for MetalBuffer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MetalBuffer")
            .field("layout", &self.layout)
            .field("bytes", &self.layout.bytes())
            .field("class", &self.allocation.class())
            .finish()
    }
}

impl MetalBackend {
    pub(super) fn allocate_inner(
        &mut self,
        layout: BufferLayout,
        class: MemoryClass,
    ) -> Result<MetalBuffer, BackendError> {
        let bytes = layout.bytes();
        if u64::try_from(bytes).map_err(|_| BackendError::SizeOverflow {
            field: "Metal buffer bytes",
        })? > self.device.max_buffer_length
        {
            return Err(BackendError::operation(
                "allocate Metal buffer",
                "buffer exceeds MTLDevice maxBufferLength",
            ));
        }
        let tracked_bytes = u64::try_from(bytes).map_err(|_| BackendError::SizeOverflow {
            field: "Metal buffer bytes",
        })?;
        let reservation = self.memory.reserve(class, tracked_bytes)?;
        let handle = self
            .context
            .alloc(bytes)
            .map_err(|error| BackendError::operation("allocate Metal buffer", error))?;
        Ok(MetalBuffer {
            layout,
            handle: Rc::new(handle),
            allocation: Rc::new(reservation.commit()?),
            span_scratch: Rc::default(),
            owner: self.owner,
        })
    }

    pub(super) fn allocate_precharged(
        &mut self,
        layouts: &[BufferLayout],
        class: MemoryClass,
    ) -> Result<Vec<MetalBuffer>, BackendError> {
        let reservations = self.reserve_layouts(layouts, class)?;
        self.materialize_reserved(reservations)
    }

    fn reserve_layouts(
        &self,
        layouts: &[BufferLayout],
        class: MemoryClass,
    ) -> Result<Vec<(BufferLayout, MemoryReservation)>, BackendError> {
        let mut reservations = Vec::new();
        reservations.try_reserve_exact(layouts.len()).map_err(|_| {
            BackendError::operation(
                "prepare Metal attention workspace",
                "descriptor allocation failed",
            )
        })?;
        for layout in layouts {
            self.check_buffer_limit(*layout)?;
            let bytes = u64::try_from(layout.bytes()).map_err(|_| BackendError::SizeOverflow {
                field: "Metal workspace bytes",
            })?;
            reservations.push((
                *layout,
                self.memory
                    .reserve(class, bytes)
                    .map_err(BackendError::from)?,
            ));
        }
        Ok(reservations)
    }

    fn materialize_reserved(
        &mut self,
        reservations: Vec<(BufferLayout, MemoryReservation)>,
    ) -> Result<Vec<MetalBuffer>, BackendError> {
        let mut buffers = Vec::new();
        buffers.try_reserve_exact(reservations.len()).map_err(|_| {
            BackendError::operation(
                "prepare Metal attention workspace",
                "buffer list allocation failed",
            )
        })?;
        for (layout, reservation) in reservations {
            let handle = self.context.alloc(layout.bytes()).map_err(|error| {
                BackendError::operation("allocate Metal attention workspace", error)
            })?;
            buffers.push(MetalBuffer {
                layout,
                handle: Rc::new(handle),
                allocation: Rc::new(reservation.commit()?),
                span_scratch: Rc::default(),
                owner: self.owner,
            });
        }
        Ok(buffers)
    }

    fn check_buffer_limit(&self, layout: BufferLayout) -> Result<(), BackendError> {
        if u64::try_from(layout.bytes()).map_err(|_| BackendError::SizeOverflow {
            field: "Metal workspace bytes",
        })? > self.device.max_buffer_length
        {
            return Err(BackendError::operation(
                "prepare Metal attention workspace",
                "buffer exceeds MTLDevice maxBufferLength",
            ));
        }
        Ok(())
    }

    pub(super) fn check_storage(
        buffer: &MetalBuffer,
        expected: BufferStorage,
        name: &'static str,
    ) -> Result<(), BackendError> {
        if buffer.layout.storage() == expected {
            Ok(())
        } else {
            Err(BackendError::operation(
                name,
                format!("expected {expected:?}, found {:?}", buffer.layout.storage()),
            ))
        }
    }

    pub(super) fn check_typed_buffer(
        &self,
        buffer: &MetalBuffer,
        storage: BufferStorage,
        operation: &'static str,
    ) -> Result<(), BackendError> {
        self.check_owner(buffer, operation)?;
        Self::check_storage(buffer, storage, operation)
    }

    pub(super) fn download_bytes(source: &MetalBuffer) -> Result<Vec<u8>, BackendError> {
        let byte_count = source.layout.bytes();
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(byte_count).map_err(|error| {
            BackendError::operation(
                "download Metal buffer",
                format!("host allocation failed: {error}"),
            )
        })?;
        bytes.resize(byte_count, 0);
        source
            .handle
            .read(&mut bytes)
            .map_err(|error| BackendError::operation("download Metal buffer", error))?;
        Ok(bytes)
    }

    pub(super) fn check_elements(
        buffer: &MetalBuffer,
        expected: usize,
        name: &'static str,
    ) -> Result<(), BackendError> {
        if buffer.layout.elements() == expected {
            Ok(())
        } else {
            Err(BackendError::SizeMismatch {
                name,
                expected,
                actual: buffer.layout.elements(),
            })
        }
    }

    pub(super) fn f32_prefix(
        &self,
        buffer: &MetalBuffer,
        elements: usize,
        name: &'static str,
    ) -> Result<MetalBuffer, BackendError> {
        self.buffer_prefix(buffer, BufferLayout::f32(elements)?, name)
    }

    pub(super) fn buffer_prefix(
        &self,
        buffer: &MetalBuffer,
        layout: BufferLayout,
        name: &'static str,
    ) -> Result<MetalBuffer, BackendError> {
        self.check_extent(buffer, layout.storage(), layout.elements(), name)?;
        let mut prefix = buffer.shared_handle();
        prefix.layout = layout;
        Ok(prefix)
    }

    pub(super) fn check_extent(
        &self,
        buffer: &MetalBuffer,
        storage: BufferStorage,
        elements: usize,
        name: &'static str,
    ) -> Result<(), BackendError> {
        self.check_typed_buffer(buffer, storage, name)?;
        if buffer.layout.elements() < elements {
            return Err(BackendError::SizeMismatch {
                name,
                expected: elements,
                actual: buffer.layout.elements(),
            });
        }
        as_u32(name, elements)?;
        Ok(())
    }

    pub(super) fn as_f32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect()
    }

    pub(super) fn as_u32_bytes(values: &[u32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }
}
