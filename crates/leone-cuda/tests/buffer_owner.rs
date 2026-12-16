use leone::{
    Backend, BackendError, BufferLayout, MemoryBudget, MemoryTopology, MemoryTracker,
    MemoryTrackerRoot, QuantFormat,
};
use leone_cuda::{CudaBackend, CudaBuffer};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn layouts() -> Result<[BufferLayout; 8], BackendError> {
    Ok([
        BufferLayout::f32(4)?,
        BufferLayout::f16(4)?,
        BufferLayout::bf16(4)?,
        BufferLayout::u32(4)?,
        BufferLayout::q8_kv(32)?,
        BufferLayout::quantized(256, QuantFormat::Q4K)?,
        BufferLayout::quantized(256, QuantFormat::Q6K)?,
        BufferLayout::quantized(32, QuantFormat::Q8Zero)?,
    ])
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn ownership_checks_accept_shared_tracker_and_reject_sibling_without_allocation() -> TestResult {
    let mut case = OwnershipCase::new()?;
    case.limit_allocations()?;
    assert_eq!(case.owner.memory_topology(), MemoryTopology::Discrete);
    let before = case.root.snapshot();
    assert_ownership(&case.owner, &case.buffers, Ok(()));
    assert_ownership(&case.alias, &case.buffers, Ok(()));
    assert_ownership(
        &case.sibling,
        &case.buffers,
        Err(BackendError::operation(
            "validate buffer owner",
            "buffer belongs to another backend",
        )),
    );
    assert_eq!(case.root.snapshot(), before);
    Ok(())
}

struct OwnershipCase {
    owner: CudaBackend,
    alias: CudaBackend,
    sibling: CudaBackend,
    root: MemoryTrackerRoot,
    buffers: Vec<CudaBuffer>,
}

impl OwnershipCase {
    fn new() -> TestResult<Self> {
        let budget = MemoryBudget::limited(1 << 20)?;
        let root = MemoryTrackerRoot::new(budget);
        let tracker = MemoryTracker::child(budget, root.clone());
        let mut owner = CudaBackend::with_memory_tracker(0, tracker.clone())?;
        let alias = CudaBackend::with_memory_tracker(0, tracker)?;
        let sibling =
            CudaBackend::with_memory_tracker(0, MemoryTracker::child(budget, root.clone()))?;
        let buffers = layouts()?
            .into_iter()
            .map(|layout| owner.allocate(layout))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            owner,
            alias,
            sibling,
            root,
            buffers,
        })
    }

    fn limit_allocations(&mut self) -> TestResult {
        for backend in [&mut self.owner, &mut self.alias, &mut self.sibling] {
            backend.set_memory_budget(MemoryBudget::limited(
                backend.memory_accounting().live_bytes,
            )?)?;
        }
        Ok(())
    }
}

fn assert_ownership(
    backend: &CudaBackend,
    buffers: &[CudaBuffer],
    expected: Result<(), BackendError>,
) {
    let before = backend.memory_accounting();
    for buffer in buffers {
        assert_eq!(backend.validate_buffer_owner(buffer), expected);
    }
    assert_eq!(backend.memory_accounting(), before);
}
