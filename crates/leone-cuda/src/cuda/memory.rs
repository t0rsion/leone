use super::*;
use std::any::TypeId;
use std::cell::Cell;
use std::rc::Weak;

pub(super) mod sealed {
    pub trait Sealed {}

    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// A plain scalar type that CUDA may copy by value.
pub trait DeviceCopy: sealed::Sealed + Copy + 'static {}

impl DeviceCopy for u8 {}
impl DeviceCopy for u16 {}
impl DeviceCopy for u32 {}
impl DeviceCopy for f32 {}
impl DeviceCopy for f64 {}

/// Describes one contiguous logical KV span for device indexing.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvSpanDescriptor {
    pub(crate) key: *const c_void,
    pub(crate) value: *const c_void,
    pub(crate) logical_start: usize,
    pub(crate) mapped_tokens: usize,
    pub(crate) capacity_tokens: usize,
}

pub(crate) const SPAN_ERROR_WORDS: usize = 7;

impl sealed::Sealed for KvSpanDescriptor {}

impl DeviceCopy for KvSpanDescriptor {}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchDecodeRow {
    pub(crate) query: *const f32,
    pub(crate) output: *mut f32,
    pub(crate) position: *const u32,
    pub(crate) host_position: u32,
    pub(crate) spans_offset: u32,
    pub(crate) span_count: u32,
    pub(crate) device_position: u32,
}

impl sealed::Sealed for BatchDecodeRow {}

impl DeviceCopy for BatchDecodeRow {}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchDecodeGroup {
    pub(crate) row_offset: u32,
    pub(crate) row_count: u32,
    pub(crate) shared_span_offset: u32,
    pub(crate) shared_span_count: u32,
    pub(crate) query_head: u32,
    pub(crate) kv_head: u32,
}

impl sealed::Sealed for BatchDecodeGroup {}

impl DeviceCopy for BatchDecodeGroup {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvSpanAllocation {
    pub(crate) key: u64,
    pub(crate) value: u64,
    pub(crate) device: i32,
}

#[derive(Debug)]
pub(super) struct DeviceAllocationOwner {
    pub(super) pointer: NonNull<c_void>,
    pub(super) device: i32,
    pub(super) host_pointer: Option<NonNull<c_void>>,
    pub(super) allocation: MemoryAllocation,
    pub(super) write_revision: Cell<u64>,
}

impl DeviceAllocationOwner {
    fn mark_written(&self) {
        let revision = self.write_revision.get();
        if revision != 0 {
            self.write_revision.set(revision.saturating_add(1));
        }
    }
}

impl Drop for DeviceAllocationOwner {
    fn drop(&mut self) {
        // SAFETY: The pointers came from the CUDA allocation wrappers and are
        // freed after every buffer and descriptor-table keepalive releases it.
        unsafe {
            let _ = ffi::ie_cuda_set_device(self.device);
            if let Some(host_pointer) = self.host_pointer {
                let _ = ffi::ie_cuda_free_host(host_pointer.as_ptr());
            } else {
                let _ = ffi::ie_cuda_free(self.pointer.as_ptr());
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DeviceAllocationKeepalive(Rc<DeviceAllocationOwner>);

impl DeviceAllocationKeepalive {
    pub(crate) fn same_allocation(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }

    pub(super) fn mark_written(&self) {
        self.0.mark_written();
    }
}

#[derive(Clone, Debug)]
pub(crate) struct KvSpanOwners {
    key: DeviceAllocationKeepalive,
    value: DeviceAllocationKeepalive,
    f32: bool,
}

impl KvSpanOwners {
    pub(crate) fn mark_f32_written(&self) {
        if self.f32 {
            self.key.mark_written();
            self.value.mark_written();
        }
    }
}

/// Identifies the contents of one device buffer view at submission time.
///
/// The weak owner keeps its identity unique without retaining device memory.
#[derive(Debug)]
pub(crate) struct DeviceBufferRevision {
    owner: Weak<DeviceAllocationOwner>,
    pointer: NonNull<c_void>,
    bytes: usize,
    revision: u64,
}

/// An owned device allocation with a fixed scalar type and element count.
#[derive(Debug)]
pub struct DeviceBuffer<T: DeviceCopy> {
    pub(super) pointer: NonNull<c_void>,
    pub(super) len: usize,
    pub(super) bytes: usize,
    pub(super) device: i32,
    pub(super) host_accessible: bool,
    pub(super) marker: PhantomData<T>,
    pub(super) owner: Rc<DeviceAllocationOwner>,
}

impl<T: DeviceCopy> DeviceBuffer<T> {
    /// Returns the typed element count.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always false. `alloc` rejects a zero-length buffer.
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Returns the exact byte count reserved for this allocation.
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    pub(crate) const fn device(&self) -> i32 {
        self.device
    }

    /// Returns the current accounting class for this allocation.
    pub fn memory_class(&self) -> MemoryClass {
        self.owner.allocation.class()
    }

    /// Moves this allocation to another accounting class.
    pub fn reclassify(&self, class: MemoryClass) {
        self.owner.allocation.reclassify(class);
    }

    pub(crate) fn identity(&self) -> u64 {
        self.owner.allocation.identity()
    }

    pub(crate) fn revision(&self) -> Option<DeviceBufferRevision> {
        let mut revision = self.owner.write_revision.get();
        if revision == 0 {
            revision = 1;
            self.owner.write_revision.set(revision);
        }
        // A saturated revision cannot distinguish later writes.
        (revision < u64::MAX).then(|| DeviceBufferRevision {
            owner: Rc::downgrade(&self.owner),
            pointer: self.pointer,
            bytes: self.bytes,
            revision,
        })
    }

    pub(crate) fn matches_revision(&self, expected: &DeviceBufferRevision) -> bool {
        expected.owner.as_ptr() == Rc::as_ptr(&self.owner)
            && expected.pointer == self.pointer
            && expected.bytes == self.bytes
            && expected.revision == self.owner.write_revision.get()
    }

    pub(crate) fn mark_written(&self) {
        self.owner.mark_written();
    }

    pub(crate) fn keepalive(&self) -> DeviceAllocationKeepalive {
        DeviceAllocationKeepalive(Rc::clone(&self.owner))
    }

    pub(crate) fn shared_handle(&self) -> Self {
        Self {
            pointer: self.pointer,
            len: self.len,
            bytes: self.bytes,
            device: self.device,
            host_accessible: self.host_accessible,
            marker: PhantomData,
            owner: Rc::clone(&self.owner),
        }
    }

    /// Reads mapped host values after the stream that writes them has completed.
    pub(crate) fn read_host(&self, values: &mut [T]) -> Result<()> {
        exact_len("mapped host destination", self.len, values.len())?;
        self.read_host_range(values)
    }

    pub(crate) fn read_host_range(&self, values: &mut [T]) -> Result<()> {
        if values.len() > self.len {
            return Err(Error::SizeMismatch {
                name: "mapped host destination range",
                expected: values.len(),
                actual: self.len,
            });
        }
        if !self.host_accessible {
            return Err(Error::Runtime {
                operation: "read mapped host memory",
                code: -1,
                message: "allocation is not host accessible".to_owned(),
            });
        }
        // SAFETY: The mapped allocation remains live, and the caller reads it
        // only after synchronizing every stream that may write it.
        let pointer = self.owner.host_pointer.unwrap_or(self.pointer);
        let source =
            unsafe { std::slice::from_raw_parts(pointer.as_ptr().cast::<T>(), values.len()) };
        values.copy_from_slice(source);
        Ok(())
    }

    /// Writes mapped host values after all device users have completed.
    pub(crate) fn write_host(&mut self, values: &[T]) -> Result<()> {
        exact_len("mapped host source", self.len, values.len())?;
        if !self.host_accessible {
            return Err(Error::Runtime {
                operation: "write mapped host memory",
                code: -1,
                message: "allocation is not host accessible".to_owned(),
            });
        }
        self.mark_written();
        // SAFETY: This allocation was created with cudaHostAllocMapped and the
        // caller ensures no stream writes it while this host slice is updated.
        let pointer = self.owner.host_pointer.unwrap_or(self.pointer);
        let destination =
            unsafe { std::slice::from_raw_parts_mut(pointer.as_ptr().cast::<T>(), self.len) };
        destination.copy_from_slice(values);
        Ok(())
    }

    pub(crate) fn belongs_to(&self, context: &Context) -> bool {
        self.device == context.device && self.owner.allocation.belongs_to(&context.tracker)
    }

    pub(crate) fn same_allocation(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.owner, &other.owner)
    }

    /// Copies an exact host slice into the device allocation.
    pub fn copy_from(&mut self, values: &[T]) -> Result<()> {
        exact_len("host source", self.len, values.len())?;
        activate_device(self.device)?;
        self.mark_written();
        // SAFETY: Both pointers cover `self.bytes`. The synchronous copy ends
        // before `values` can be released or changed.
        check(
            unsafe {
                ffi::ie_cuda_copy_h2d(
                    self.pointer.as_ptr(),
                    values.as_ptr().cast::<c_void>(),
                    self.bytes,
                )
            },
            "copy host to device",
        )
    }

    /// Enqueues exact physical host bytes into this allocation.
    ///
    /// The caller keeps `bytes` live and unchanged until `stream` completes.
    pub fn copy_bytes_from_async(&mut self, stream: &Stream, bytes: &[u8]) -> Result<()> {
        exact_len("host source bytes", self.bytes, bytes.len())?;
        same_device(self.device, stream.device)?;
        activate_device(self.device)?;
        self.mark_written();
        // SAFETY: Both pointers cover `self.bytes`. The caller keeps the host
        // slice live until the stream completes.
        check(
            unsafe {
                ffi::ie_cuda_copy_h2d_async(
                    self.pointer.as_ptr(),
                    bytes.as_ptr().cast::<c_void>(),
                    self.bytes,
                    stream.raw(),
                )
            },
            "enqueue host bytes to device",
        )
    }

    /// Copies the complete device allocation into an exact host slice.
    pub fn copy_to(&self, values: &mut [T]) -> Result<()> {
        exact_len("host destination", self.len, values.len())?;
        activate_device(self.device)?;
        // SAFETY: Both pointers cover `self.bytes`. The synchronous copy ends
        // before this function returns the initialized host slice.
        check(
            unsafe {
                ffi::ie_cuda_copy_d2h(
                    values.as_mut_ptr().cast::<c_void>(),
                    self.pointer.as_ptr(),
                    self.bytes,
                )
            },
            "copy device to host",
        )
    }

    /// Copies the allocation bytes into an exact host byte slice.
    pub fn copy_bytes_to(&self, bytes: &mut [u8]) -> Result<()> {
        exact_len("host destination bytes", self.bytes, bytes.len())?;
        activate_device(self.device)?;
        // SAFETY: Both pointers cover `self.bytes`. The synchronous copy ends
        // before this function returns the initialized host slice.
        check(
            unsafe {
                ffi::ie_cuda_copy_d2h(
                    bytes.as_mut_ptr().cast::<c_void>(),
                    self.pointer.as_ptr(),
                    self.bytes,
                )
            },
            "copy device bytes to host",
        )
    }

    /// Copies a checked device range into a host slice before returning.
    pub(crate) fn copy_range_to(&self, offset: usize, values: &mut [T]) -> Result<()> {
        let end = offset
            .checked_add(values.len())
            .ok_or(Error::SizeOverflow {
                field: "device read range",
            })?;
        if end > self.len {
            return Err(Error::SizeMismatch {
                name: "device read range",
                expected: end,
                actual: self.len,
            });
        }
        let bytes = values
            .len()
            .checked_mul(mem::size_of::<T>())
            .ok_or(Error::SizeOverflow {
                field: "device read range bytes",
            })?;
        activate_device(self.device)?;
        // SAFETY: Both live pointers cover `bytes`, and the checked source range
        // stays within its allocation. The synchronous copy completes before
        // the destination borrow ends.
        check(
            unsafe {
                let source = self.pointer.as_ptr().cast::<T>().add(offset);
                ffi::ie_cuda_copy_d2h(
                    values.as_mut_ptr().cast::<c_void>(),
                    source.cast::<c_void>(),
                    bytes,
                )
            },
            "copy device range to host",
        )
    }

    /// Enqueues a device-to-mapped-host range for backend-owned readback.
    pub(crate) fn copy_range_to_mapped_async(
        &self,
        stream: &Stream,
        offset: usize,
        destination: &DeviceBuffer<T>,
        elements: usize,
    ) -> Result<()> {
        let end = offset.checked_add(elements).ok_or(Error::SizeOverflow {
            field: "device read range",
        })?;
        if end > self.len {
            return Err(Error::SizeMismatch {
                name: "device read range",
                expected: end,
                actual: self.len,
            });
        }
        if elements > destination.len {
            return Err(Error::SizeMismatch {
                name: "mapped readback destination",
                expected: elements,
                actual: destination.len,
            });
        }
        if !destination.host_accessible {
            return Err(Error::Runtime {
                operation: "enqueue mapped host copy",
                code: -1,
                message: "destination is not mapped host memory".to_owned(),
            });
        }
        let destination_device = destination.device;
        let host_destination = destination.owner.host_pointer.ok_or(Error::Runtime {
            operation: "enqueue mapped host copy",
            code: -1,
            message: "mapped host pointer is missing".to_owned(),
        })?;
        same_device(self.device, stream.device)?;
        same_device(self.device, destination_device)?;
        activate_device(self.device)?;
        let bytes = elements
            .checked_mul(mem::size_of::<T>())
            .ok_or(Error::SizeOverflow {
                field: "device read range bytes",
            })?;
        destination.mark_written();
        // SAFETY: The checked range stays within the live, T-aligned source
        // allocation. The pinned destination is backend-owned and retained
        // until stream completion.
        let source = unsafe { self.pointer.as_ptr().cast::<T>().add(offset) };
        check(
            unsafe {
                ffi::ie_cuda_copy_d2h_async(
                    host_destination.as_ptr(),
                    source.cast::<c_void>(),
                    bytes,
                    stream.raw(),
                )
            },
            "enqueue mapped host range copy",
        )
    }

    /// Enqueues a complete copy from another device allocation.
    pub fn copy_from_device_async(&mut self, stream: &Stream, source: &Self) -> Result<()> {
        exact_len("device source", self.len, source.len)?;
        same_device(self.device, source.device)?;
        same_device(self.device, stream.device)?;
        activate_device(self.device)?;
        self.mark_written();
        // SAFETY: Both live allocations cover `self.bytes`. The shared stream
        // orders the copy before either allocation is reused.
        check(
            unsafe {
                ffi::ie_cuda_copy_d2d_async(
                    self.pointer.as_ptr(),
                    source.pointer.as_ptr(),
                    self.bytes,
                    stream.raw(),
                )
            },
            "enqueue device to device copy",
        )
    }

    pub(crate) fn const_ptr(&self) -> *const T {
        self.pointer.as_ptr().cast::<T>()
    }

    /// Returns a typed subrange of this allocation.
    ///
    /// The view keeps the owning allocation alive and does not create a second
    /// accounting record. `byte_offset` is aligned for `U` and the range stays
    /// inside this buffer. A nonzero offset is not host-mapped: mapped reads
    /// address the allocation base.
    pub(crate) fn view_bytes<U: DeviceCopy>(
        &self,
        byte_offset: usize,
        len: usize,
    ) -> Result<DeviceBuffer<U>> {
        if len == 0 {
            return Err(Error::Zero {
                field: "device buffer view",
            });
        }
        let align = mem::align_of::<U>();
        if !byte_offset.is_multiple_of(align) {
            return Err(Error::NotDivisible {
                field: "device buffer view offset",
                value: byte_offset,
                divisor: align,
            });
        }
        let bytes = byte_len::<U>(len, "device buffer view bytes")?;
        let end = byte_offset.checked_add(bytes).ok_or(Error::SizeOverflow {
            field: "device buffer view",
        })?;
        if end > self.bytes {
            return Err(Error::SizeMismatch {
                name: "device buffer view",
                expected: end,
                actual: self.bytes,
            });
        }
        // SAFETY: `byte_offset + bytes` is inside this allocation and `byte_offset`
        // is a multiple of `align_of::<U>()`. The allocation base is non-null.
        let pointer = NonNull::new(unsafe { self.pointer.as_ptr().byte_add(byte_offset) }).ok_or(
            Error::Allocation {
                field: "device buffer view",
                bytes,
            },
        )?;
        Ok(DeviceBuffer {
            pointer,
            len,
            bytes,
            device: self.device,
            host_accessible: self.host_accessible && byte_offset == 0,
            marker: PhantomData,
            owner: Rc::clone(&self.owner),
        })
    }

    pub(super) fn mut_ptr(&mut self) -> *mut T {
        self.mark_written();
        self.pointer.as_ptr().cast::<T>()
    }
}

pub(crate) fn kv_span_descriptor<T: DeviceCopy>(
    key: &DeviceBuffer<T>,
    value: &DeviceBuffer<T>,
    logical_start: usize,
    mapped_tokens: usize,
    capacity_tokens: usize,
) -> KvSpanDescriptor {
    KvSpanDescriptor {
        key: key.const_ptr().cast(),
        value: value.const_ptr().cast(),
        logical_start,
        mapped_tokens,
        capacity_tokens,
    }
}

pub(crate) fn kv_span_allocation<T: DeviceCopy>(
    key: &DeviceBuffer<T>,
    value: &DeviceBuffer<T>,
) -> KvSpanAllocation {
    KvSpanAllocation {
        key: key.identity(),
        value: value.identity(),
        device: key.device(),
    }
}

pub(crate) fn kv_span_owners<T: DeviceCopy>(
    key: &DeviceBuffer<T>,
    value: &DeviceBuffer<T>,
) -> KvSpanOwners {
    KvSpanOwners {
        key: key.keepalive(),
        value: value.keepalive(),
        f32: TypeId::of::<T>() == TypeId::of::<f32>(),
    }
}

/// Owns a bounded device table of KV span descriptors.
#[derive(Debug)]
pub(crate) struct KvSpanTable {
    descriptors: DeviceBuffer<KvSpanDescriptor>,
    host: Box<[KvSpanDescriptor]>,
    allocations: Box<[KvSpanAllocation]>,
    owners: Box<[KvSpanOwners]>,
}

impl KvSpanTable {
    /// Allocates and initializes one descriptor table.
    pub(crate) fn new(
        context: &Context,
        descriptors: &[KvSpanDescriptor],
        allocations: &[KvSpanAllocation],
        owners: &[KvSpanOwners],
    ) -> Result<Self> {
        if descriptors.is_empty() {
            return Err(Error::Zero {
                field: "KV span descriptors",
            });
        }
        if descriptors.len() != allocations.len() {
            return Err(Error::SizeMismatch {
                name: "KV span allocation identities",
                expected: descriptors.len(),
                actual: allocations.len(),
            });
        }
        if descriptors.len() != owners.len() {
            return Err(Error::SizeMismatch {
                name: "KV span allocation owners",
                expected: descriptors.len(),
                actual: owners.len(),
            });
        }
        let host = descriptors.to_vec().into_boxed_slice();
        let device = context.alloc_class(host.len(), MemoryClass::GraphBuffer)?;
        let mut table = Self {
            descriptors: device,
            host,
            allocations: allocations.to_vec().into_boxed_slice(),
            owners: owners.to_vec().into_boxed_slice(),
        };
        table.descriptors.copy_from(&table.host)?;
        Ok(table)
    }

    /// Returns the descriptor allocation used by CUDA launches.
    pub(crate) fn device(&self) -> &DeviceBuffer<KvSpanDescriptor> {
        &self.descriptors
    }

    pub(crate) fn matches(
        &self,
        descriptors: &[KvSpanDescriptor],
        allocations: &[KvSpanAllocation],
    ) -> bool {
        self.host.as_ref() == descriptors && self.allocations.as_ref() == allocations
    }

    pub(crate) fn entries(
        &self,
    ) -> impl ExactSizeIterator<Item = (&KvSpanDescriptor, &KvSpanAllocation)> {
        self.host.iter().zip(self.allocations.iter())
    }

    pub(crate) fn has_f32_owners(&self) -> bool {
        self.owners.iter().any(|owners| owners.f32)
    }

    pub(crate) fn mark_f32_owners_written(&self) {
        for owners in &self.owners {
            owners.mark_f32_written();
        }
    }
}
