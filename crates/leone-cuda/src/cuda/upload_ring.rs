//! Pinned host ring for small asynchronous host-to-device uploads.
use super::*;
use std::collections::VecDeque;
use std::ffi::c_int;

pub(crate) const ALIGNMENT: usize = 16;
const INITIAL_BYTES: usize = 1024 * 1024;
const MAX_FENCES: usize = 512;
const CAPTURE_UNSUPPORTED: i32 = 900;

/// One host slice bound to the prefix of a device buffer.
///
/// `allocation` is the destination's owning allocation. `offset` is the
/// destination's byte offset from that allocation's base. Coalescing uses
/// those fields and does not infer a shared allocation from addresses.
/// The borrows keep the source and the destination allocation live until
/// [`UploadRing::upload`] has copied the source into pinned memory.
pub(crate) struct RingUpload<'a> {
    destination: NonNull<c_void>,
    device: i32,
    source: *const u8,
    bytes: usize,
    allocation: DeviceAllocationKeepalive,
    offset: usize,
    _borrows: PhantomData<(&'a mut c_void, &'a [u8])>,
}

impl<'a> RingUpload<'a> {
    /// Binds `values` to the first `values.len()` elements of `destination`.
    pub(crate) fn new<T: DeviceCopy>(
        destination: &'a mut DeviceBuffer<T>,
        values: &'a [T],
    ) -> Result<Self> {
        if destination.len() < values.len() {
            return Err(Error::SizeMismatch {
                name: "host upload destination",
                expected: values.len(),
                actual: destination.len(),
            });
        }
        Ok(Self {
            destination: destination.pointer,
            device: destination.device,
            source: values.as_ptr().cast(),
            bytes: size_of_val(values),
            allocation: destination.keepalive(),
            offset: allocation_offset(destination)?,
            _borrows: PhantomData,
        })
    }
}

#[derive(Debug)]
struct Fence {
    start: usize,
    end: usize,
    event: Event,
}

impl Fence {
    fn overlaps(&self, start: usize, end: usize) -> bool {
        self.start < end && start < self.end
    }
}

#[derive(Debug)]
struct PinnedRing {
    pointer: NonNull<u8>,
    bytes: usize,
}

impl PinnedRing {
    fn new(device: i32, bytes: usize) -> Result<Self> {
        activate_device(device)?;
        let mut raw = ptr::null_mut();
        // SAFETY: `raw` is a valid output pointer and `bytes` is nonzero.
        check(
            unsafe { ffi::ie_cuda_host_alloc(&mut raw, bytes) },
            "allocate pinned upload ring",
        )?;
        let pointer = NonNull::new(raw.cast()).ok_or(Error::Allocation {
            field: "pinned upload ring",
            bytes,
        })?;
        Ok(Self { pointer, bytes })
    }
}

impl Drop for PinnedRing {
    fn drop(&mut self) {
        // SAFETY: UploadRing drops this allocation only after every copy completes.
        // It leaks the allocation if recovery or a fence wait fails. This frees it once.
        unsafe {
            let _ = ffi::ie_cuda_host_free(self.pointer.as_ptr().cast());
        }
    }
}

/// Pinned host ring that stages uploads on a stream without a stream synchronization.
///
/// Each [`upload`](Self::upload) copies its sources into one ring region and
/// records one fence after the copies. Consecutive sources in one device
/// allocation share one asynchronous copy when each destination's byte offset
/// from the first destination equals its staged offset from the first staged
/// byte. That copy includes the ring padding between those sources. Callers
/// reserve the same padding in the destination. The allocation identity proves
/// the shared destination; adjacent addresses do not. A later upload retires
/// completed fences without waiting. It waits only for pending fences of
/// regions it reuses, or for the oldest pending fence when [`MAX_FENCES`] are
/// occupied. A capturing stream is rejected: a graph replay would read whatever
/// the ring holds at replay time. The first upload allocates the ring. The
/// ring creates fence events up to the peak number of pending uploads.
#[derive(Debug)]
pub(crate) struct UploadRing {
    device: i32,
    ring: Option<PinnedRing>,
    head: usize,
    fences: VecDeque<Fence>,
    spare: Vec<Event>,
    poisoned: bool,
    copy_count: usize,
    #[cfg(test)]
    blocking_waits: usize,
}

impl UploadRing {
    /// Creates an empty ring on the context device.
    pub(crate) fn new(context: &Context) -> Self {
        Self {
            device: context.device,
            ring: None,
            head: 0,
            poisoned: false,
            copy_count: 0,
            #[cfg(test)]
            blocking_waits: 0,
            fences: VecDeque::with_capacity(MAX_FENCES),
            spare: Vec::with_capacity(MAX_FENCES),
        }
    }

    /// Enqueues every upload on `stream` and returns once the sources are staged.
    ///
    /// The destinations must stay allocated until `stream` reaches the copies.
    /// An enqueue or fence-recording error drains the stream. Failed recovery
    /// poisons the ring: later uploads fail and drop leaks the pinned allocation.
    pub(crate) fn upload(&mut self, stream: &Stream, uploads: &[RingUpload<'_>]) -> Result<()> {
        self.validate_upload(stream, uploads)?;
        let bytes = staged_bytes(uploads)?;
        if bytes == 0 {
            return Ok(());
        }
        let start = self.reserve(bytes)?;
        self.submit_upload(stream, uploads, start, bytes)
    }

    /// Reserves enough pinned host memory for one staged upload batch.
    ///
    /// The caller uses this before dispatch when it has a bound for every upload in the batch.
    /// A later upload can still grow the ring if the bound is wrong.
    pub(crate) fn prepare_capacity(&mut self, bytes: usize) -> Result<()> {
        self.ensure_healthy()?;
        let bytes = bytes
            .checked_next_multiple_of(ALIGNMENT)
            .ok_or(Error::SizeOverflow {
                field: "pinned upload ring",
            })?;
        if bytes == 0 || self.ring.as_ref().is_some_and(|ring| ring.bytes >= bytes) {
            return Ok(());
        }
        self.grow(bytes)
    }

    fn validate_upload(&self, stream: &Stream, uploads: &[RingUpload<'_>]) -> Result<()> {
        self.ensure_healthy()?;
        same_device(self.device, stream.device)?;
        for upload in uploads {
            same_device(upload.device, stream.device)?;
        }
        reject_capture(stream)
    }

    /// Returns the number of host-to-device copies this ring has enqueued.
    pub(crate) const fn copy_count(&self) -> usize {
        self.copy_count
    }

    fn ensure_healthy(&self) -> Result<()> {
        if self.poisoned {
            return Err(Error::UploadRingPoisoned);
        }
        Ok(())
    }

    fn check_completion<T>(&mut self, completion: Result<T>) -> Result<T> {
        if completion.is_err() {
            self.poisoned = true;
        }
        completion
    }

    fn reserve(&mut self, bytes: usize) -> Result<usize> {
        self.retire_completed()?;
        self.prepare_capacity(bytes)?;
        let capacity = self.ring.as_ref().map_or(0, |ring| ring.bytes);
        let start = if bytes > capacity - self.head {
            0
        } else {
            self.head
        };
        self.wait_for_region(start, start + bytes)?;
        Ok(start)
    }

    fn grow(&mut self, bytes: usize) -> Result<()> {
        self.wait_for_all()?;
        let bytes = bytes
            .checked_next_power_of_two()
            .ok_or(Error::SizeOverflow {
                field: "pinned upload ring",
            })?
            .max(INITIAL_BYTES);
        self.ring = Some(PinnedRing::new(self.device, bytes)?);
        self.head = 0;
        Ok(())
    }

    fn wait_for_region(&mut self, start: usize, end: usize) -> Result<()> {
        if self.fences.len() >= MAX_FENCES {
            self.retire(0)?;
        }
        let mut index = 0;
        while index < self.fences.len() {
            if self.fences[index].overlaps(start, end) {
                self.retire(index)?;
            } else {
                index += 1;
            }
        }
        Ok(())
    }

    fn wait_for_all(&mut self) -> Result<()> {
        while !self.fences.is_empty() {
            self.retire(0)?;
        }
        Ok(())
    }

    fn retire(&mut self, index: usize) -> Result<()> {
        if !self.check_completion(self.fences[index].event.is_complete())? {
            #[cfg(test)]
            {
                self.blocking_waits += 1;
            }
            self.check_completion(self.fences[index].event.synchronize())?;
        }
        self.recycle(index);
        Ok(())
    }

    fn retire_completed(&mut self) -> Result<()> {
        while let Some(fence) = self.fences.front() {
            if !self.check_completion(fence.event.is_complete())? {
                break;
            }
            self.recycle(0);
        }
        Ok(())
    }

    fn recycle(&mut self, index: usize) {
        let fence = self.fences.remove(index).expect("retired fence exists");
        self.spare.push(fence.event);
    }

    fn submit_upload(
        &mut self,
        stream: &Stream,
        uploads: &[RingUpload<'_>],
        start: usize,
        bytes: usize,
    ) -> Result<()> {
        let mut event = match self.spare.pop() {
            Some(event) => event,
            None => Event::new_timing_disabled_on_device(self.device)?,
        };
        let result = self
            .enqueue_copies(stream, uploads, start, bytes)
            .and_then(|()| event.record(stream));
        if let Err(error) = result {
            self.spare.push(event);
            self.check_completion(stream.synchronize())?;
            return Err(error);
        }
        let end = start + bytes;
        self.fences.push_back(Fence { start, end, event });
        self.head = end;
        Ok(())
    }

    fn enqueue_copies(
        &mut self,
        stream: &Stream,
        uploads: &[RingUpload<'_>],
        start: usize,
        bytes: usize,
    ) -> Result<()> {
        let ring = self
            .ring
            .as_ref()
            .ok_or(Error::Allocation {
                field: "pinned upload ring",
                bytes,
            })?
            .pointer;
        activate_device(stream.device)?;
        stage_sources(ring, uploads, start)?;
        self.copy_staged_runs(stream, ring, uploads, start)
    }
}

impl Drop for UploadRing {
    fn drop(&mut self) {
        if self.poisoned || self.wait_for_all().is_err() {
            if let Some(ring) = self.ring.take() {
                std::mem::forget(ring);
            }
        }
    }
}

fn allocation_offset<T: DeviceCopy>(buffer: &DeviceBuffer<T>) -> Result<usize> {
    let base = buffer.owner.pointer.as_ptr().addr();
    let pointer = buffer.pointer.as_ptr().addr();
    pointer.checked_sub(base).ok_or(Error::SizeOverflow {
        field: "upload destination offset",
    })
}

fn aligned_end(offset: usize, bytes: usize) -> Result<usize> {
    bytes
        .checked_next_multiple_of(ALIGNMENT)
        .and_then(|stride| offset.checked_add(stride))
        .ok_or(Error::SizeOverflow {
            field: "pinned upload ring",
        })
}

fn stage_sources(ring: NonNull<u8>, uploads: &[RingUpload<'_>], start: usize) -> Result<()> {
    let mut offset = start;
    for upload in uploads {
        if upload.bytes == 0 {
            continue;
        }
        // SAFETY: `reserve` placed this region in the ring and retired every
        // fence that overlaps it. The source borrow covers `upload.bytes`.
        // Padding after the source stays unmodified until the upload fence completes.
        unsafe {
            ptr::copy_nonoverlapping(upload.source, ring.as_ptr().add(offset), upload.bytes);
        }
        offset = aligned_end(offset, upload.bytes)?;
    }
    Ok(())
}

fn next_nonzero(uploads: &[RingUpload<'_>], mut index: usize) -> Option<usize> {
    while index < uploads.len() {
        if uploads[index].bytes != 0 {
            return Some(index);
        }
        index += 1;
    }
    None
}

fn same_staged_destination(
    first: &RingUpload<'_>,
    staged_base: usize,
    staged: usize,
    upload: &RingUpload<'_>,
) -> bool {
    let Some(staged_delta) = staged.checked_sub(staged_base) else {
        return false;
    };
    let Some(destination_delta) = upload.offset.checked_sub(first.offset) else {
        return false;
    };
    upload.allocation.same_allocation(&first.allocation) && staged_delta == destination_delta
}

struct StagedRun {
    copy_bytes: usize,
    next_staged: usize,
    next_index: usize,
}

fn take_run(uploads: &[RingUpload<'_>], first: usize, staged: usize) -> Result<StagedRun> {
    let mut last = first;
    let mut cursor = aligned_end(staged, uploads[first].bytes)?;
    let mut index = first + 1;
    while let Some(next) = next_nonzero(uploads, index) {
        if !same_staged_destination(&uploads[first], staged, cursor, &uploads[next]) {
            return finish_run(staged, cursor, uploads[last].bytes, next);
        }
        last = next;
        cursor = aligned_end(cursor, uploads[next].bytes)?;
        index = next + 1;
    }
    finish_run(staged, cursor, uploads[last].bytes, uploads.len())
}

fn finish_run(
    staged: usize,
    cursor: usize,
    last_bytes: usize,
    next_index: usize,
) -> Result<StagedRun> {
    let stride = last_bytes
        .checked_next_multiple_of(ALIGNMENT)
        .ok_or(Error::SizeOverflow {
            field: "pinned upload ring",
        })?;
    let pad = stride.checked_sub(last_bytes).ok_or(Error::SizeOverflow {
        field: "pinned upload ring",
    })?;
    let end = cursor.checked_sub(pad).ok_or(Error::SizeOverflow {
        field: "pinned upload ring",
    })?;
    let copy_bytes = end.checked_sub(staged).ok_or(Error::SizeOverflow {
        field: "pinned upload ring",
    })?;
    Ok(StagedRun {
        copy_bytes,
        next_staged: cursor,
        next_index,
    })
}

impl UploadRing {
    fn copy_staged_runs(
        &mut self,
        stream: &Stream,
        ring: NonNull<u8>,
        uploads: &[RingUpload<'_>],
        start: usize,
    ) -> Result<()> {
        let mut index = 0;
        let mut staged = start;
        while let Some(first) = next_nonzero(uploads, index) {
            let run = take_run(uploads, first, staged)?;
            self.enqueue_copy(stream, ring, &uploads[first], staged, run.copy_bytes)?;
            staged = run.next_staged;
            index = run.next_index;
        }
        Ok(())
    }

    fn enqueue_copy(
        &mut self,
        stream: &Stream,
        ring: NonNull<u8>,
        upload: &RingUpload<'_>,
        staged: usize,
        bytes: usize,
    ) -> Result<()> {
        upload.allocation.mark_written();
        // SAFETY: `staged` and `bytes` lie in the reserved ring region. Each
        // coalesced destination offset matches its staged offset, so the span
        // is one contiguous range in that upload's allocation. The copy may
        // include ring padding between those sources. That padding is allocated
        // ring storage and is not read as a Rust value. Kernels do not use the
        // matching destination padding. The staged bytes stay unchanged until
        // the fence recorded by the caller completes.
        check(
            unsafe {
                ffi::ie_cuda_copy_h2d_async(
                    upload.destination.as_ptr(),
                    ring.as_ptr().add(staged).cast(),
                    bytes,
                    stream.raw(),
                )
            },
            "enqueue staged host upload",
        )?;
        self.copy_count += 1;
        Ok(())
    }
}

fn staged_bytes(uploads: &[RingUpload<'_>]) -> Result<usize> {
    uploads.iter().try_fold(0_usize, |total, upload| {
        upload
            .bytes
            .checked_next_multiple_of(ALIGNMENT)
            .and_then(|bytes| total.checked_add(bytes))
            .ok_or(Error::SizeOverflow {
                field: "pinned upload ring",
            })
    })
}

fn reject_capture(stream: &Stream) -> Result<()> {
    activate_device(stream.device)?;
    let mut capturing: c_int = 0;
    // SAFETY: The stream is live on the active device and `capturing` is a valid output.
    check(
        unsafe { ffi::ie_cuda_stream_is_capturing(stream.raw(), &mut capturing) },
        "query stream capture",
    )?;
    if capturing != 0 {
        return Err(Error::Runtime {
            operation: "stage host upload",
            code: CAPTURE_UNSUPPORTED,
            message: "a captured graph would read reused upload ring bytes".to_owned(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROUND_ELEMENTS: usize = 1000;

    fn round_values(round: usize, elements: usize) -> Vec<u32> {
        let first = round * elements;
        (first..first + elements)
            .map(|value| value as u32)
            .collect()
    }

    fn upload_round(
        stream: &Stream,
        ring: &mut UploadRing,
        buffer: &mut DeviceBuffer<u32>,
        round: usize,
    ) -> Result<()> {
        ring.upload(
            stream,
            &[RingUpload::new(buffer, &round_values(round, buffer.len()))?],
        )
    }

    fn check_buffers(buffers: &[DeviceBuffer<u32>]) -> Result<()> {
        for (round, buffer) in buffers.iter().enumerate() {
            let mut values = vec![0; buffer.len()];
            buffer.copy_to(&mut values)?;
            assert_eq!(values, round_values(round, buffer.len()));
        }
        Ok(())
    }

    struct BusyCopies {
        source: DeviceBuffer<u8>,
        destination: DeviceBuffer<u8>,
        done: Event,
    }

    impl BusyCopies {
        fn new(context: &Context) -> Result<Self> {
            let values = vec![0xa5; 256 * 1024 * 1024];
            Ok(Self {
                source: context.copy_to_device(&values)?,
                destination: context.alloc(values.len())?,
                done: Event::new(context)?,
            })
        }

        fn enqueue(&mut self, stream: &Stream) -> Result<()> {
            for _ in 0..256 {
                self.destination
                    .copy_from_device_async(stream, &self.source)?;
            }
            self.done.record(stream)
        }

        fn assert_pending(&self) {
            assert!(!self.done.is_complete().unwrap());
        }

        fn check(&self) -> Result<()> {
            let mut values = vec![0; self.destination.len()];
            self.destination.copy_to(&mut values)?;
            assert!(values.iter().all(|&value| value == 0xa5));
            Ok(())
        }
    }

    struct PendingUploads {
        stream: Stream,
        ring: UploadRing,
        buffers: Vec<DeviceBuffer<u32>>,
        busy: BusyCopies,
    }

    impl PendingUploads {
        fn new(sizes: &[usize]) -> Result<Self> {
            let context = Context::new(0)?;
            let stream = Stream::new(&context)?;
            let mut ring = UploadRing::new(&context);
            ring.grow(INITIAL_BYTES)?;
            let buffers = sizes
                .iter()
                .map(|&size| context.alloc(size))
                .collect::<Result<_>>()?;
            let busy = BusyCopies::new(&context)?;
            Ok(Self {
                stream,
                ring,
                buffers,
                busy,
            })
        }

        fn submit(&mut self, round: usize) -> Result<()> {
            upload_round(
                &self.stream,
                &mut self.ring,
                &mut self.buffers[round],
                round,
            )
        }

        fn check(&self) -> Result<()> {
            self.stream.synchronize()?;
            check_buffers(&self.buffers)?;
            self.busy.check()
        }
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn ring_reuse_keeps_every_upload_intact() -> Result<()> {
        let rounds = 3 * INITIAL_BYTES / (4 * ROUND_ELEMENTS) + 5;
        let mut pending = PendingUploads::new(&vec![ROUND_ELEMENTS; rounds])?;
        pending.busy.enqueue(&pending.stream)?;
        for round in 0..rounds {
            pending.submit(round)?;
        }
        assert!(pending.ring.blocking_waits > 0);
        pending.check()
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn idle_batches_never_block_retirement() -> Result<()> {
        let context = Context::new(0)?;
        let stream = Stream::new(&context)?;
        let mut ring = UploadRing::new(&context);
        let mut buffers = (0..2000)
            .map(|_| context.alloc::<u32>(ROUND_ELEMENTS))
            .collect::<Result<Vec<_>>>()?;
        for (batch, buffers) in buffers.chunks_mut(32).enumerate() {
            for (index, buffer) in buffers.iter_mut().enumerate() {
                upload_round(&stream, &mut ring, buffer, batch * 32 + index)?;
            }
            stream.synchronize()?;
        }
        assert_eq!(ring.blocking_waits, 0);
        assert_eq!(ring.copy_count(), buffers.len());
        check_buffers(&buffers)
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn fence_exhaustion_keeps_every_upload_intact() -> Result<()> {
        let mut pending = PendingUploads::new(&[32; MAX_FENCES + 8])?;
        pending.busy.enqueue(&pending.stream)?;
        for round in 0..MAX_FENCES {
            pending.submit(round)?;
        }
        assert_eq!(pending.ring.fences.len(), MAX_FENCES);
        pending.busy.assert_pending();
        for round in MAX_FENCES..pending.buffers.len() {
            pending.submit(round)?;
        }
        assert!(pending.ring.blocking_waits > 0);
        assert_eq!(pending.ring.copy_count(), pending.buffers.len());
        pending.check()
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn larger_upload_grows_the_ring_with_pending_regions() -> Result<()> {
        let mut pending = PendingUploads::new(&[ROUND_ELEMENTS, ROUND_ELEMENTS, INITIAL_BYTES])?;
        pending.busy.enqueue(&pending.stream)?;
        pending.submit(0)?;
        pending.submit(1)?;
        assert_eq!(pending.ring.fences.len(), 2);
        pending.busy.assert_pending();
        pending.submit(2)?;
        assert!(pending.ring.ring.as_ref().unwrap().bytes > INITIAL_BYTES);
        pending.check()
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn prepared_capacity_prevents_upload_growth() -> Result<()> {
        let context = Context::new(0)?;
        let stream = Stream::new(&context)?;
        let mut ring = UploadRing::new(&context);
        ring.prepare_capacity(INITIAL_BYTES)?;
        assert!(ring.fences.is_empty() && ring.spare.is_empty());
        let capacity = ring.ring.as_ref().map(|ring| ring.bytes);
        let mut buffer = context.alloc::<u8>(1024)?;
        let source = vec![0xa5; buffer.len()];
        for _ in 0..2 {
            ring.upload(&stream, &[RingUpload::new(&mut buffer, &source)?])?;
            stream.synchronize()?;
            assert_eq!(ring.fences.len() + ring.spare.len(), 1);
        }
        assert_eq!(ring.ring.as_ref().map(|ring| ring.bytes), capacity);
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn dropping_ring_waits_for_pending_copies() -> Result<()> {
        let mut pending = PendingUploads::new(&[ROUND_ELEMENTS; 8])?;
        pending.busy.enqueue(&pending.stream)?;
        for round in 0..pending.buffers.len() {
            pending.submit(round)?;
        }
        pending.busy.assert_pending();
        drop(pending.ring);
        pending.stream.synchronize()?;
        check_buffers(&pending.buffers)?;
        pending.busy.check()
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn failed_recovery_poison_rejects_uploads_and_preserves_pending_copies() -> Result<()> {
        let mut pending = PendingUploads::new(&[ROUND_ELEMENTS])?;
        pending.busy.enqueue(&pending.stream)?;
        pending.submit(0)?;
        pending.busy.assert_pending();
        let fence = pending.ring.fences.pop_back().unwrap();
        pending.ring.spare.push(fence.event);
        assert!(pending
            .ring
            .check_completion(Err::<(), _>(Error::DeviceMismatch))
            .is_err());
        for _ in 0..2 {
            assert_eq!(
                pending.ring.upload(&pending.stream, &[]),
                Err(Error::UploadRingPoisoned)
            );
        }
        drop(pending.ring);
        pending.busy.assert_pending();
        pending.stream.synchronize()?;
        check_buffers(&pending.buffers)?;
        pending.busy.check()
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn capturing_stream_is_rejected() -> Result<()> {
        let context = Context::new(0)?;
        let stream = Stream::new(&context)?;
        let mut ring = UploadRing::new(&context);
        let mut buffer = context.alloc::<u32>(1)?;
        stream.begin_graph_capture()?;
        let result = ring.upload(&stream, &[RingUpload::new(&mut buffer, &[7])?]);
        let _ = stream.end_graph_capture_with_owners(Vec::new());
        assert!(matches!(
            result,
            Err(Error::Runtime {
                code: CAPTURE_UNSUPPORTED,
                ..
            })
        ));
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn one_upload_counts_each_source_copy() -> Result<()> {
        let context = Context::new(0)?;
        let stream = Stream::new(&context)?;
        let mut ring = UploadRing::new(&context);
        let mut first = context.alloc::<u32>(2)?;
        let mut second = context.alloc::<u32>(3)?;
        ring.upload(
            &stream,
            &[
                RingUpload::new(&mut first, &[1, 2])?,
                RingUpload::new(&mut second, &[3, 4, 5])?,
            ],
        )?;
        stream.synchronize()?;
        assert_eq!(ring.copy_count(), 2);
        Ok(())
    }

    fn upload_views(
        stream: &Stream,
        ring: &mut UploadRing,
        first: &mut DeviceBuffer<u32>,
        second: &mut DeviceBuffer<u32>,
        first_value: u32,
        second_value: u32,
    ) -> Result<()> {
        ring.upload(
            stream,
            &[
                RingUpload::new(first, &[first_value])?,
                RingUpload::new(second, &[second_value])?,
            ],
        )
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn contiguous_same_allocation_uploads_share_one_copy() -> Result<()> {
        let context = Context::new(0)?;
        let stream = Stream::new(&context)?;
        let mut ring = UploadRing::new(&context);
        let arena = context.alloc::<u8>(32)?;
        let mut first = arena.view_bytes::<u32>(0, 1)?;
        let mut second = arena.view_bytes::<u32>(16, 1)?;
        let revision = first.revision().unwrap();
        assert!(first.matches_revision(&revision));
        assert!(!second.matches_revision(&revision));
        upload_views(
            &stream,
            &mut ring,
            &mut first,
            &mut second,
            0x0102_0304,
            0x0506_0708,
        )?;
        stream.synchronize()?;
        assert!(!first.matches_revision(&revision));
        assert_eq!(ring.copy_count(), 1);
        let mut bytes = vec![0; arena.len()];
        arena.copy_to(&mut bytes)?;
        assert_eq!(&bytes[..4], &0x0102_0304u32.to_le_bytes());
        assert_eq!(&bytes[16..20], &0x0506_0708u32.to_le_bytes());
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn different_allocations_stay_separate_copies() -> Result<()> {
        let context = Context::new(0)?;
        let stream = Stream::new(&context)?;
        let mut ring = UploadRing::new(&context);
        let mut first = context.alloc::<u32>(1)?;
        let mut second = context.alloc::<u32>(1)?;
        upload_views(&stream, &mut ring, &mut first, &mut second, 1, 2)?;
        stream.synchronize()?;
        assert_eq!(ring.copy_count(), 2);
        let mut left = [0];
        let mut right = [0];
        first.copy_to(&mut left)?;
        second.copy_to(&mut right)?;
        assert_eq!((left, right), ([1], [2]));
        Ok(())
    }

    fn check_unmatched_offsets(
        context: &Context,
        stream: &Stream,
        ring: &mut UploadRing,
    ) -> Result<()> {
        let mut arena = context.alloc::<u8>(64)?;
        arena.copy_from(&vec![0xa5; arena.len()])?;
        let mut first = arena.view_bytes::<u32>(0, 1)?;
        let mut second = arena.view_bytes::<u32>(32, 1)?;
        upload_views(
            stream,
            ring,
            &mut first,
            &mut second,
            0x1111_1111,
            0x2222_2222,
        )?;
        stream.synchronize()?;
        assert_eq!(ring.copy_count(), 2);
        let mut bytes = vec![0; arena.len()];
        arena.copy_to(&mut bytes)?;
        assert_preserved_gap(&bytes);
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn unmatched_offsets_in_one_allocation_stay_separate_copies() -> Result<()> {
        let context = Context::new(0)?;
        let stream = Stream::new(&context)?;
        let mut ring = UploadRing::new(&context);
        check_unmatched_offsets(&context, &stream, &mut ring)
    }

    fn assert_preserved_gap(bytes: &[u8]) {
        assert_eq!(&bytes[..4], &0x1111_1111u32.to_le_bytes());
        assert!(bytes[4..32].iter().all(|byte| *byte == 0xa5));
        assert_eq!(&bytes[32..36], &0x2222_2222u32.to_le_bytes());
        assert!(bytes[36..].iter().all(|byte| *byte == 0xa5));
    }
}
