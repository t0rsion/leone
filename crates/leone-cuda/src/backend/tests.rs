use super::*;

#[test]
fn span_status_preserves_zero_based_position() {
    for position in [0, 64, 65, u32::MAX] {
        for kind in [0, 2] {
            let status = [1, position, 0, 0, 64, 0, kind];
            assert_eq!(
                span_error_from_status(status, 256),
                BackendError::PositionOutOfBounds {
                    position: position as usize,
                    max_context: if position >= 256 { 256 } else { 64 },
                }
            );
        }
    }
    assert_eq!(
        span_error_from_status([1, 65, 32, 0, 64, 0, 1], 256),
        BackendError::PositionOutsideSpan {
            position: 65,
            start: 32,
            end: 64
        }
    );
}

#[test]
fn span_ranges_report_the_last_zero_based_position() {
    let shape = AttentionShape::new(4, 1, 128, 64).unwrap();
    for tokens in [1, 2] {
        assert_eq!(
            validate_span_attention_range(shape, 64, 64, tokens, "test positions"),
            Err(BackendError::PositionOutOfBounds {
                position: 64 + tokens - 1,
                max_context: 64,
            })
        );
    }
}

#[test]
fn cuda_attention_paths_keep_eight_row_runtime_limit() {
    for path in [
        CudaAttentionBatchPath::PerRow,
        CudaAttentionBatchPath::FixedTilePerRow,
        CudaAttentionBatchPath::SharedReadUnconstrained,
        CudaAttentionBatchPath::SharedReadFixedReduction,
    ] {
        assert_eq!(max_batch_size_for(path), RESEARCH_BATCH_SIZE);
    }
}

#[test]
fn memory_budget_errors_remain_typed_at_backend_boundary() {
    let memory = leone::MemoryError::BudgetExceeded {
        requested: 8,
        budget: 16,
        owned: 16,
        reserved: 0,
    };
    let error = cuda_error("allocate buffer", crate::Error::Memory(memory.clone()));
    assert_eq!(error, BackendError::Memory(memory));
}

#[test]
fn graph_owner_staging_deduplicates_duplicate_candidates() {
    let pending: [usize; 0] = [];
    let mut candidates = std::array::from_fn(|_| None);
    let mut count = 0;
    let same = |left: &usize, right: &usize| left == right;
    assert!(!CudaBackend::stage_graph_owner(
        &pending,
        &mut candidates,
        &mut count,
        7,
        same,
    ));
    assert!(!CudaBackend::stage_graph_owner(
        &pending,
        &mut candidates,
        &mut count,
        7,
        same,
    ));
    assert_eq!(count, 1);
    assert_eq!(candidates[0], Some(7));
}

#[test]
fn graph_owner_staging_rejects_distinct_owner_at_limit() {
    let pending: [usize; MAX_DECODE_GRAPH_BUFFERS] = std::array::from_fn(|index| index);
    let mut candidates = std::array::from_fn(|_| None);
    let mut count = 0;
    let same = |left: &usize, right: &usize| left == right;
    assert!(!CudaBackend::stage_graph_owner(
        &pending,
        &mut candidates,
        &mut count,
        0,
        same,
    ));
    assert!(CudaBackend::stage_graph_owner(
        &pending,
        &mut candidates,
        &mut count,
        MAX_DECODE_GRAPH_BUFFERS,
        same,
    ));
    assert_eq!(count, 0);
    assert!(candidates.iter().all(Option::is_none));
}

#[test]
fn graph_owner_staging_fills_only_bounded_slots() {
    let pending: [usize; MAX_DECODE_GRAPH_BUFFERS - 1] = std::array::from_fn(|index| index);
    let mut candidates = std::array::from_fn(|_| None);
    let mut count = 0;
    let same = |left: &usize, right: &usize| left == right;
    assert!(!CudaBackend::stage_graph_owner(
        &pending,
        &mut candidates,
        &mut count,
        MAX_DECODE_GRAPH_BUFFERS - 1,
        same,
    ));
    assert!(CudaBackend::stage_graph_owner(
        &pending,
        &mut candidates,
        &mut count,
        MAX_DECODE_GRAPH_BUFFERS,
        same,
    ));
    assert_eq!(count, 1);
    assert_eq!(candidates[0], Some(MAX_DECODE_GRAPH_BUFFERS - 1));
    assert!(candidates[1..].iter().all(Option::is_none));
}

#[test]
fn graph_owner_reservation_uses_vec_length_not_capacity() {
    let mut owners = Vec::with_capacity(200);
    owners.resize(100, 0_usize);
    let additional = CudaBackend::graph_owner_reservation(owners.len(), 120).unwrap();
    assert_eq!(additional, 120);
    owners.try_reserve_exact(additional).unwrap();
    assert!(owners.capacity() >= 220);
}

#[test]
#[ignore = "requires a CUDA device"]
fn graph_owner_limit_preserves_the_previous_graph() -> Result<(), BackendError> {
    let mut backend = CudaBackend::new(0)?;
    let layout = BufferLayout::u32(1)?;
    let mut counter = backend.allocate(layout)?;
    backend.write_u32(&mut counter, &[0])?;
    backend.retain_decode_graph_buffers(&[&counter])?;
    backend.begin_decode_graph()?;
    backend.increment_u32(&mut counter)?;
    backend.end_decode_graph()?;

    let buffers = (0..MAX_DECODE_GRAPH_BUFFERS)
        .map(|_| backend.allocate(layout))
        .collect::<Result<Vec<_>, _>>()?;
    let owners = buffers.iter().collect::<Vec<_>>();
    backend.retain_decode_graph_buffers(&owners)?;
    assert_eq!(
        backend.begin_decode_graph(),
        Err(BackendError::operation(
            "retain decode graph buffers",
            "captured buffer retention limit reached",
        )),
    );

    backend.replay_decode_graph()?;
    let mut actual = [0];
    backend.read_u32(&counter, &mut actual)?;
    assert_eq!(actual, [1]);
    backend.drop_decode_graph()
}

struct ScalarGemvCase {
    shape: VectorShape,
    matrix: QuantMatrix,
    ones: CudaBuffer,
    zeros: CudaBuffer,
    weights: CudaBuffer,
    input: CudaBuffer,
    output: CudaBuffer,
}

impl ScalarGemvCase {
    fn new(backend: &mut CudaBackend) -> Result<Self, BackendError> {
        let columns = 32;
        let layout = BufferLayout::f32(columns)?;
        let matrix = QuantMatrix::new(1, columns, QuantFormat::Q8Zero)?;
        let ones = [1.0_f32.to_le_bytes(); 32];
        let mut block = [1; 34];
        block[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        Ok(Self {
            shape: VectorShape::new(1, columns)?,
            matrix,
            ones: backend.upload(layout, ones.as_flattened())?,
            zeros: backend.upload(layout, &[0; 32 * 4])?,
            weights: backend.upload(matrix.layout()?, &block)?,
            input: backend.allocate(layout)?,
            output: backend.allocate(BufferLayout::f32(1)?)?,
        })
    }

    fn normalize(&mut self, backend: &mut CudaBackend) -> Result<(), BackendError> {
        backend.rms_norm(&self.ones, &self.ones, &mut self.input, self.shape, 1e-5)
    }

    fn zero(&mut self, backend: &mut CudaBackend) -> Result<(), BackendError> {
        backend.copy_f32_row(&self.zeros, 0, self.shape.columns(), &mut self.input)
    }

    fn gemv(&mut self, backend: &mut CudaBackend) -> Result<(), BackendError> {
        backend.gemv(&self.weights, &self.input, &mut self.output, self.matrix)
    }

    fn result(&self, backend: &mut CudaBackend) -> Result<f32, BackendError> {
        let mut result = [f32::NAN];
        backend.read_f32(&self.output, &mut result)?;
        Ok(result[0])
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn gemv_uses_current_input_after_row_copy() -> Result<(), BackendError> {
    let mut backend = CudaBackend::new(0)?;
    let mut case = ScalarGemvCase::new(&mut backend)?;
    case.normalize(&mut backend)?;
    case.zero(&mut backend)?;
    case.gemv(&mut backend)?;
    let first = case.result(&mut backend)?;
    case.gemv(&mut backend)?;
    let second = case.result(&mut backend)?;

    case.normalize(&mut backend)?;
    case.gemv(&mut backend)?;
    let control = case.result(&mut backend)?;
    assert!(control > 0.0, "unmodified RMSNorm output: {control}");
    assert_eq!([first, second], [0.0; 2], "unmodified control: {control}");
    Ok(())
}

#[test]
#[ignore = "requires a CUDA device"]
fn gemv_uses_current_input_across_graph_boundaries() -> Result<(), BackendError> {
    let mut backend = CudaBackend::new(0)?;
    let mut case = ScalarGemvCase::new(&mut backend)?;
    case.normalize(&mut backend)?;
    backend.retain_decode_graph_buffers(&[&case.weights, &case.input, &case.output])?;
    backend.begin_decode_graph()?;
    case.gemv(&mut backend)?;
    backend.end_decode_graph()?;
    case.zero(&mut backend)?;
    backend.replay_decode_graph()?;
    assert_eq!(case.result(&mut backend)?, 0.0, "captured GEMV");

    backend.retain_decode_graph_buffers(&[&case.input, &case.zeros])?;
    backend.begin_decode_graph()?;
    case.zero(&mut backend)?;
    backend.end_decode_graph()?;
    case.normalize(&mut backend)?;
    backend.replay_decode_graph()?;
    case.gemv(&mut backend)?;
    assert_eq!(case.result(&mut backend)?, 0.0, "eager GEMV after replay");
    backend.drop_decode_graph()
}

#[test]
#[ignore = "requires a CUDA device"]
fn gemv_uses_current_input_after_foreign_f32_span_writes() -> Result<(), BackendError> {
    let mut backend = CudaBackend::new(0)?;
    let mut writer = CudaBackend::new(0)?;
    let mut case = ScalarGemvCase::new(&mut backend)?;
    let shape = AttentionShape::new(1, 1, case.shape.columns(), 1)?;
    let mut companion = writer.allocate(BufferLayout::f32(case.shape.columns())?)?;

    case.normalize(&mut backend)?;
    backend.synchronize()?;
    let target = KvWriteSpan::new(&mut case.input, &mut companion, 0, 1)?;
    writer.kv_append_span(&case.zeros, &case.zeros, target, shape, Position::Host(0))?;
    writer.synchronize()?;
    case.gemv(&mut backend)?;
    assert_eq!(case.result(&mut backend)?, 0.0, "eager FP32 span write");

    let target = KvWriteSpan::new(&mut case.input, &mut companion, 0, 1)?;
    writer.prepare_kv_write_span(target, shape)?;
    writer.retain_decode_graph_buffers(&[&case.zeros])?;
    writer.begin_decode_graph()?;
    let target = KvWriteSpan::new(&mut case.input, &mut companion, 0, 1)?;
    writer.kv_append_span(&case.zeros, &case.zeros, target, shape, Position::Host(0))?;
    writer.end_decode_graph()?;
    case.normalize(&mut backend)?;
    backend.synchronize()?;
    writer.replay_decode_graph()?;
    writer.synchronize()?;
    case.gemv(&mut backend)?;
    assert_eq!(case.result(&mut backend)?, 0.0, "replayed FP32 span write");
    writer.drop_decode_graph()
}
