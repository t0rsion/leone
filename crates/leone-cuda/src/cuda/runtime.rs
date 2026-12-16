use super::*;
use std::cell::Cell;

/// A nested NVTX host range that closes on the thread that opened it.
#[must_use]
pub struct NvtxRange(PhantomData<Rc<()>>);

impl NvtxRange {
    /// Opens a range. NVTX copies the name before this call returns.
    pub fn new(name: &CStr) -> Self {
        // SAFETY: name is a live NUL-terminated string for the duration of the call.
        unsafe { ffi::ie_nvtx_push(name.as_ptr()) };
        Self(PhantomData)
    }
}

impl Drop for NvtxRange {
    fn drop(&mut self) {
        // SAFETY: the Rc marker prevents moving this matching pop to another thread.
        unsafe { ffi::ie_nvtx_pop() };
    }
}

/// Selects and initializes one CUDA runtime device.
#[derive(Debug, Clone)]
pub struct Context {
    pub(super) device: i32,
    pub(super) tracker: MemoryTracker,
}

/// Reports device identity from the active CUDA runtime device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub name: String,
    pub total_global_mem: usize,
    pub compute_major: i32,
    pub compute_minor: i32,
    /// Number of streaming multiprocessors reported by CUDA.
    pub sm_count: i32,
    pub driver_version: i32,
    pub runtime_version: i32,
}

impl PartialEq for Context {
    fn eq(&self, other: &Self) -> bool {
        self.device == other.device
    }
}

impl Eq for Context {}

impl Context {
    /// Initializes the CUDA runtime on `device`.
    pub fn new(device: i32) -> Result<Self> {
        Self::with_memory_budget(device, MemoryBudget::Unlimited)
    }

    /// Initializes the CUDA runtime with an owned-allocation budget.
    pub fn with_memory_budget(device: i32, budget: MemoryBudget) -> Result<Self> {
        Self::with_memory_tracker(device, MemoryTracker::new(budget))
    }

    /// Initializes the CUDA runtime with a caller-owned allocation tracker.
    pub fn with_memory_tracker(device: i32, tracker: MemoryTracker) -> Result<Self> {
        activate_device(device)?;
        // SAFETY: The C wrapper takes no pointers and initializes the current device.
        check(unsafe { ffi::ie_cuda_initialize() }, "initialize")?;
        Ok(Self { device, tracker })
    }

    /// Returns the CUDA runtime device index.
    pub const fn device(&self) -> i32 {
        self.device
    }

    /// Queries identity and capacity for this context's device.
    pub fn device_info(&self) -> Result<CudaDeviceInfo> {
        activate_device(self.device)?;
        let mut name = [0_i8; 256];
        let mut total_global_mem = 0;
        let mut compute_major = 0;
        let mut compute_minor = 0;
        let mut sm_count = 0;
        let mut driver_version = 0;
        let mut runtime_version = 0;
        // SAFETY: All output pointers refer to live buffers with the sizes
        // required by the CUDA wrapper, including the writable SM-count integer.
        // The device index belongs to this context.
        check(
            unsafe {
                ffi::ie_cuda_device_info(
                    self.device,
                    name.as_mut_ptr(),
                    name.len(),
                    &mut total_global_mem,
                    &mut compute_major,
                    &mut compute_minor,
                    &mut sm_count,
                    &mut driver_version,
                    &mut runtime_version,
                )
            },
            "query CUDA device information",
        )?;
        // SAFETY: CUDA writes a null-terminated name into the fixed buffer.
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(CudaDeviceInfo {
            name,
            total_global_mem,
            compute_major,
            compute_minor,
            sm_count,
            driver_version,
            runtime_version,
        })
    }

    /// Returns exact bytes tracked by this context's device allocations.
    pub fn memory_accounting(&self) -> MemoryAccounting {
        self.tracker.snapshot()
    }

    pub(crate) fn allocation_context(&mut self) -> &mut AllocationContext {
        self.tracker.allocation_context()
    }

    /// Records one completed device-to-host transfer in the context ledger.
    pub fn record_device_to_host_transfer(&self) {
        self.tracker.record_device_to_host_transfer();
    }

    /// Returns the number of successful device-to-host transfers.
    pub fn device_to_host_transfers(&self) -> u64 {
        self.tracker.device_to_host_transfers()
    }

    /// Returns the parent ledger charged by this context's tracker.
    pub fn memory_tracker_root(&self) -> MemoryTrackerRoot {
        self.tracker.root()
    }

    /// Changes the owned-allocation budget shared by all context buffers.
    pub fn set_memory_budget(&self, budget: MemoryBudget) -> Result<()> {
        self.tracker.set_budget(budget)?;
        Ok(())
    }

    /// Replaces the tracker before any context buffer is allocated.
    pub fn set_memory_tracker(&mut self, tracker: MemoryTracker) -> Result<()> {
        self.tracker.replace_if_empty(tracker)?;
        Ok(())
    }

    /// Returns the canonical narrow-head attention split count for one graph bucket.
    ///
    /// Head dimensions through 128 use this schedule. The split count depends
    /// on KV format, head count, and context capacity, not the device.
    pub fn attention_split_count(
        &self,
        shape: AttentionShape,
        cache_dtype: leone::KvCacheDtype,
    ) -> Result<usize> {
        activate_device(self.device)?;
        let format = match cache_dtype {
            leone::KvCacheDtype::F32 => 0,
            leone::KvCacheDtype::F16 => 1,
            leone::KvCacheDtype::Q8 => 2,
        };
        let mut split_count = 0;
        // SAFETY: `split_count` is a live host value. The shape has checked
        // nonzero dimensions, and the format tag matches the C wrapper.
        check(
            unsafe {
                ffi::ie_attention_split_count(
                    format,
                    shape.n_head(),
                    shape.max_context(),
                    &mut split_count,
                )
            },
            "query attention split count",
        )?;
        Ok(split_count)
    }

    /// Returns the current free and total device memory in bytes.
    pub fn memory_info(&self) -> Result<(usize, usize)> {
        activate_device(self.device)?;
        let mut free_bytes = 0;
        let mut total_bytes = 0;
        // SAFETY: Both output pointers refer to live host `usize` values.
        check(
            unsafe { ffi::ie_cuda_mem_get_info(&mut free_bytes, &mut total_bytes) },
            "query device memory",
        )?;
        Ok((free_bytes, total_bytes))
    }

    /// Allocates an uninitialized device buffer with a typed element count.
    pub fn alloc<T: DeviceCopy>(&self, len: usize) -> Result<DeviceBuffer<T>> {
        self.alloc_class(len, MemoryClass::ContractBuffer)
    }

    /// Allocates a typed device buffer in one accounting class.
    pub fn alloc_class<T: DeviceCopy>(
        &self,
        len: usize,
        class: MemoryClass,
    ) -> Result<DeviceBuffer<T>> {
        if len == 0 {
            return Err(Error::Zero {
                field: "device buffer length",
            });
        }
        let bytes = byte_len::<T>(len, "device buffer bytes")?;
        let tracked_bytes = u64::try_from(bytes).map_err(|_| Error::SizeOverflow {
            field: "tracked device buffer bytes",
        })?;
        let reservation = self.tracker.reserve(class, tracked_bytes)?;
        let pointer = self.allocate_raw(bytes)?;
        let allocation = self.commit_allocation(reservation, pointer, None)?;
        let owner = Rc::new(DeviceAllocationOwner {
            pointer,
            device: self.device,
            host_pointer: None,
            allocation,
            write_revision: Cell::new(0),
        });
        Ok(DeviceBuffer {
            pointer: owner.pointer,
            len,
            bytes,
            device: self.device,
            host_accessible: false,
            marker: PhantomData,
            owner,
        })
    }

    /// Allocates one mapped host allocation accessible by CUDA and the host.
    pub(crate) fn alloc_mapped_class<T: DeviceCopy>(
        &self,
        len: usize,
        class: MemoryClass,
    ) -> Result<DeviceBuffer<T>> {
        let (bytes, tracked_bytes) = mapped_buffer_sizes::<T>(len)?;
        let reservation = self.tracker.reserve(class, tracked_bytes)?;
        let (pointer, host_pointer) = self.allocate_mapped_raw(bytes)?;
        let allocation = self.commit_allocation(reservation, pointer, Some(host_pointer))?;
        let owner = Rc::new(DeviceAllocationOwner {
            pointer,
            device: self.device,
            host_pointer: Some(host_pointer),
            allocation,
            write_revision: Cell::new(0),
        });
        Ok(DeviceBuffer {
            pointer,
            len,
            bytes,
            device: self.device,
            host_accessible: true,
            marker: PhantomData,
            owner,
        })
    }

    fn allocate_mapped_raw(&self, bytes: usize) -> Result<(NonNull<c_void>, NonNull<c_void>)> {
        let mut device_pointer = ptr::null_mut();
        let mut host_pointer = ptr::null_mut();
        activate_device(self.device)?;
        // SAFETY: Both output pointers are live, and `bytes` is nonzero.
        check(
            unsafe {
                ffi::ie_cuda_malloc_mapped_host(&mut device_pointer, &mut host_pointer, bytes)
            },
            "allocate mapped host memory",
        )?;
        let pointer = NonNull::new(device_pointer).ok_or_else(|| Error::Runtime {
            operation: "allocate mapped host memory",
            code: -1,
            message: "CUDA returned a null mapped device pointer".to_owned(),
        })?;
        let host_pointer = NonNull::new(host_pointer).ok_or_else(|| Error::Runtime {
            operation: "allocate mapped host memory",
            code: -1,
            message: "CUDA returned a null mapped host pointer".to_owned(),
        })?;
        Ok((pointer, host_pointer))
    }

    fn allocate_raw(&self, bytes: usize) -> Result<NonNull<c_void>> {
        activate_device(self.device)?;
        let mut raw = ptr::null_mut();
        // SAFETY: `raw` is a valid output pointer, and `bytes` is nonzero.
        check(
            unsafe { ffi::ie_cuda_malloc(&mut raw, bytes) },
            "allocate device memory",
        )?;
        let pointer = NonNull::new(raw).ok_or_else(|| Error::Runtime {
            operation: "allocate device memory",
            code: -1,
            message: "CUDA returned a null pointer".to_owned(),
        })?;
        Ok(pointer)
    }

    fn commit_allocation(
        &self,
        reservation: MemoryReservation,
        pointer: NonNull<c_void>,
        host_pointer: Option<NonNull<c_void>>,
    ) -> Result<MemoryAllocation> {
        match reservation.commit() {
            Ok(allocation) => Ok(allocation),
            Err(error) => {
                // SAFETY: The pointers came from the CUDA allocation wrappers.
                unsafe {
                    if let Some(host_pointer) = host_pointer {
                        let _ = ffi::ie_cuda_free_host(host_pointer.as_ptr());
                    } else {
                        let _ = ffi::ie_cuda_free(pointer.as_ptr());
                    }
                }
                Err(error.into())
            }
        }
    }

    /// Allocates a buffer and copies all host elements into it.
    pub fn copy_to_device<T: DeviceCopy>(&self, values: &[T]) -> Result<DeviceBuffer<T>> {
        self.copy_to_device_class(values, MemoryClass::ContractBuffer)
    }

    /// Allocates a device buffer and copies host elements into one class.
    pub fn copy_to_device_class<T: DeviceCopy>(
        &self,
        values: &[T],
        class: MemoryClass,
    ) -> Result<DeviceBuffer<T>> {
        let mut buffer = self.alloc_class(values.len(), class)?;
        buffer.copy_from(values)?;
        Ok(buffer)
    }
}

/// An owned cuBLASLt handle for FP16 prefill matrix products.
#[derive(Debug)]
pub struct CublasLt {
    raw: NonNull<c_void>,
    pub(super) device: i32,
}

impl CublasLt {
    /// Creates one cuBLASLt handle on the context device.
    pub fn new(context: &Context) -> Result<Self> {
        activate_device(context.device)?;
        let mut raw = ptr::null_mut();
        // SAFETY: `raw` is a valid output pointer for one cuBLASLt handle.
        check_cublas(
            unsafe { ffi::ie_cublaslt_create(&mut raw) },
            "create cuBLASLt handle",
        )?;
        let raw = NonNull::new(raw).ok_or_else(|| Error::Runtime {
            operation: "create cuBLASLt handle",
            code: -1,
            message: "cuBLASLt returned a null handle".to_owned(),
        })?;
        Ok(Self {
            raw,
            device: context.device,
        })
    }

    pub(super) fn raw(&self) -> *mut c_void {
        self.raw.as_ptr()
    }
}

impl Drop for CublasLt {
    fn drop(&mut self) {
        // SAFETY: `raw` is a live handle released exactly once here.
        unsafe {
            let _ = ffi::ie_cuda_set_device(self.device);
            let _ = ffi::ie_cublaslt_destroy(self.raw.as_ptr());
        }
    }
}

/// An owned CUDA stream for ordered asynchronous kernel launches.
#[derive(Debug)]
pub struct Stream {
    raw: NonNull<c_void>,
    pub(super) device: i32,
}

impl Stream {
    /// Creates a nonblocking stream on the context device.
    pub fn new(context: &Context) -> Result<Self> {
        activate_device(context.device)?;
        let mut raw = ptr::null_mut();
        // SAFETY: `raw` is a valid output pointer for the created stream.
        check(
            unsafe { ffi::ie_cuda_stream_create(&mut raw) },
            "create stream",
        )?;
        let raw = NonNull::new(raw).ok_or_else(|| Error::Runtime {
            operation: "create stream",
            code: -1,
            message: "CUDA returned a null stream".to_owned(),
        })?;
        Ok(Self {
            raw,
            device: context.device,
        })
    }

    /// Waits until every prior operation in this stream completes.
    pub fn synchronize(&self) -> Result<()> {
        activate_device(self.device)?;
        // SAFETY: `raw` is a live stream owned by this value.
        check(
            unsafe { ffi::ie_cuda_stream_synchronize(self.raw.as_ptr()) },
            "synchronize stream",
        )
    }

    /// Orders this stream after completion of `event` without a host wait.
    pub fn wait_event(&self, event: &Event) -> Result<()> {
        same_device(self.device, event.device)?;
        activate_device(self.device)?;
        // SAFETY: Both handles are live CUDA objects on the same device.
        check(
            unsafe { ffi::ie_cuda_stream_wait_event(self.raw.as_ptr(), event.raw.as_ptr()) },
            "wait for event",
        )
    }

    /// Starts thread-local CUDA graph capture on this stream.
    pub fn begin_graph_capture(&self) -> Result<()> {
        activate_device(self.device)?;
        // SAFETY: `raw` is a live nonblocking stream on the current device.
        check(
            unsafe { ffi::ie_cuda_graph_capture_begin(self.raw.as_ptr()) },
            "begin graph capture",
        )
    }

    /// Finishes capture and instantiates an executable graph.
    pub fn end_graph_capture(&self) -> Result<Graph> {
        self.end_graph_capture_with_owners(Vec::new())
    }

    pub(crate) fn end_graph_capture_with_owners(
        &self,
        owners: Vec<DeviceAllocationKeepalive>,
    ) -> Result<Graph> {
        activate_device(self.device)?;
        let mut raw = ptr::null_mut();
        // SAFETY: `raw` receives one graph captured on this live stream.
        check(
            unsafe { ffi::ie_cuda_graph_capture_end(self.raw.as_ptr(), &mut raw) },
            "end graph capture",
        )?;
        let raw = NonNull::new(raw).ok_or_else(|| Error::Runtime {
            operation: "end graph capture",
            code: -1,
            message: "CUDA returned a null graph".to_owned(),
        })?;
        Ok(Graph {
            raw,
            device: self.device,
            owners,
        })
    }

    pub(super) fn raw(&self) -> *mut c_void {
        self.raw.as_ptr()
    }
}

/// An executable CUDA graph owned by one device.
#[derive(Debug)]
pub struct Graph {
    raw: NonNull<c_void>,
    device: i32,
    owners: Vec<DeviceAllocationKeepalive>,
}

impl Graph {
    /// Enqueues one graph replay on `stream`.
    pub fn launch(&self, stream: &Stream) -> Result<()> {
        same_device(self.device, stream.device)?;
        activate_device(self.device)?;
        // Replay writes retained buffers without calling their launch wrappers.
        for owner in &self.owners {
            owner.mark_written();
        }
        // SAFETY: The graph and stream are live and use the current device.
        check(
            unsafe { ffi::ie_cuda_graph_launch(self.raw.as_ptr(), stream.raw()) },
            "launch graph",
        )
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: `raw` is a live executable graph released once here.
        unsafe {
            let _ = ffi::ie_cuda_set_device(self.device);
            let _ = ffi::ie_cuda_graph_destroy(self.raw.as_ptr());
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: `raw` is a live stream and this destructor releases it once.
        unsafe {
            let _ = ffi::ie_cuda_set_device(self.device);
            let _ = ffi::ie_cuda_stream_destroy(self.raw.as_ptr());
        }
    }
}

/// An owned CUDA event for stream completion and elapsed time queries.
#[derive(Debug)]
pub struct Event {
    raw: NonNull<c_void>,
    device: i32,
}

impl Event {
    /// Creates an event with CUDA timing enabled.
    pub fn new(context: &Context) -> Result<Self> {
        Self::new_with_flags(context.device, false)
    }

    /// Creates an event without timing state for stream dependencies.
    pub fn new_timing_disabled(context: &Context) -> Result<Self> {
        Self::new_timing_disabled_on_device(context.device)
    }

    pub(super) fn new_timing_disabled_on_device(device: i32) -> Result<Self> {
        Self::new_with_flags(device, true)
    }

    fn new_with_flags(device: i32, disable_timing: bool) -> Result<Self> {
        activate_device(device)?;
        let mut raw = ptr::null_mut();
        let status = if disable_timing {
            // SAFETY: `raw` is a valid output pointer for the created event.
            unsafe { ffi::ie_cuda_event_create_disabled(&mut raw) }
        } else {
            // SAFETY: `raw` is a valid output pointer for the created event.
            unsafe { ffi::ie_cuda_event_create(&mut raw) }
        };
        check(status, "create event")?;
        let raw = NonNull::new(raw).ok_or_else(|| Error::Runtime {
            operation: "create event",
            code: -1,
            message: "CUDA returned a null event".to_owned(),
        })?;
        Ok(Self { raw, device })
    }

    /// Records this event after all earlier work in `stream`.
    pub fn record(&mut self, stream: &Stream) -> Result<()> {
        same_device(self.device, stream.device)?;
        activate_device(self.device)?;
        // SAFETY: The event and stream are live and belong to the current device.
        check(
            unsafe { ffi::ie_cuda_event_record(self.raw.as_ptr(), stream.raw()) },
            "record event",
        )
    }

    /// Returns whether this event has completed without waiting for it.
    pub(crate) fn is_complete(&self) -> Result<bool> {
        const NOT_READY: i32 = 600;
        activate_device(self.device)?;
        // SAFETY: `raw` is a live event owned by this value.
        let status = unsafe { ffi::ie_cuda_event_query(self.raw.as_ptr()) };
        if status == NOT_READY {
            return Ok(false);
        }
        check(status, "query event")?;
        Ok(true)
    }

    /// Waits until this event completes.
    pub fn synchronize(&self) -> Result<()> {
        activate_device(self.device)?;
        // SAFETY: `raw` is a live event owned by this value.
        check(
            unsafe { ffi::ie_cuda_event_synchronize(self.raw.as_ptr()) },
            "synchronize event",
        )
    }

    /// Returns elapsed milliseconds between two completed event records.
    pub fn elapsed_ms(start: &Self, end: &Self) -> Result<f32> {
        same_device(start.device, end.device)?;
        activate_device(start.device)?;
        let mut milliseconds = 0.0;
        // SAFETY: Both events are live, and `milliseconds` is a valid output.
        check(
            unsafe {
                ffi::ie_cuda_event_elapsed_ms(
                    &mut milliseconds,
                    start.raw.as_ptr(),
                    end.raw.as_ptr(),
                )
            },
            "measure event elapsed time",
        )?;
        Ok(milliseconds)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: `raw` is a live event and this destructor releases it once.
        unsafe {
            let _ = ffi::ie_cuda_set_device(self.device);
            let _ = ffi::ie_cuda_event_destroy(self.raw.as_ptr());
        }
    }
}
