use super::*;
use leone::{KvCacheDtype, MemoryBudget, MemoryClass};

struct VerifierRows {
    query: CudaBuffer,
    output: CudaBuffer,
    expected: Vec<f64>,
}

impl VerifierRows {
    fn new(backend: &mut CudaBackend, case: &Case, positions: usize) -> TestResult<Self> {
        let query = values(case.query.len() * positions, 8);
        let expected = query
            .chunks_exact(case.query.len())
            .enumerate()
            .flat_map(|(row, query)| oracle(query, &case.keys, &case.values, case.shape, 190 + row))
            .collect();
        Ok(Self {
            query: upload(backend, &query, BufferStorage::F32)?,
            output: allocate(backend, query.len())?,
            expected,
        })
    }
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn prepared_verifier_attention_matches_fp64_without_dispatch_allocations() -> TestResult {
    for (heads, kv_heads, width) in [(4, 2, 128), (24, 4, 256)] {
        let case = Case::new(heads, kv_heads, width)?;
        for positions in 1..=8 {
            for (storage, dtype) in [
                (BufferStorage::F32, KvCacheDtype::F32),
                (BufferStorage::F16, KvCacheDtype::F16),
            ] {
                prepared_case(&case, positions, storage, dtype)?;
            }
        }
    }
    Ok(())
}

fn prepared_case(
    case: &Case,
    positions: usize,
    storage: BufferStorage,
    dtype: KvCacheDtype,
) -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let buffers = Buffers::new(&mut backend, case, storage)?;
    let mut rows = VerifierRows::new(&mut backend, case, positions)?;
    check_scratch_bound(&mut backend, case.shape, dtype, positions)?;
    let spans = spans(&buffers.spans)?;
    let view = KvReadView::new(&spans)?;
    backend.prepare_kv_read_view(view, case.shape)?;
    fixed_budget_dispatch(
        &mut backend,
        &buffers,
        &mut rows,
        view,
        case.shape,
        positions,
    )
}

fn check_scratch_bound(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    dtype: KvCacheDtype,
    positions: usize,
) -> TestResult {
    assert!(backend.verify_attention_supported(shape, dtype, positions));
    let rows = shape.n_head() * shape.max_context().div_ceil(192).min(64) * positions;
    let partial_bytes = rows * (shape.head_dim() + 2) * 4;
    let epilogue_bytes = if shape.head_dim() == 128 {
        shape.query_elements()? / 32 * positions * 44
    } else {
        0
    };
    let bound = backend.verify_attention_scratch_bytes(shape, dtype, positions)?;
    assert_eq!(bound, partial_bytes + epilogue_bytes);
    let before = backend
        .memory_accounting()
        .class(MemoryClass::BackendScratch)
        .live_bytes;
    backend.prepare_verify_attention(shape, dtype, positions)?;
    let after = backend
        .memory_accounting()
        .class(MemoryClass::BackendScratch)
        .live_bytes;
    assert_eq!(after - before, bound as u64);
    let accounting = backend.memory_accounting();
    backend.prepare_verify_attention(shape, KvCacheDtype::F16, positions)?;
    assert_eq!(backend.memory_accounting(), accounting);
    Ok(())
}

fn fixed_budget_dispatch(
    backend: &mut CudaBackend,
    buffers: &Buffers,
    rows: &mut VerifierRows,
    view: KvReadView<'_, CudaBuffer>,
    shape: AttentionShape,
    positions: usize,
) -> TestResult {
    backend.set_memory_budget(MemoryBudget::limited(
        backend.memory_accounting().live_bytes,
    )?)?;
    let before = backend.memory_accounting();
    for _ in 0..2 {
        backend.verify_attention(
            &rows.query,
            &buffers.keys,
            &buffers.values,
            &mut rows.output,
            shape,
            189,
            positions,
        )?;
        backend.verify_attention_spans(
            &rows.query,
            view,
            &mut rows.output,
            shape,
            189,
            positions,
        )?;
    }
    assert_eq!(backend.memory_accounting(), before);
    close(
        &read(backend, &rows.output, rows.expected.len())?,
        &rows.expected,
        3e-6,
    );
    assert_eq!(backend.memory_accounting().allocations, before.allocations);
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn verifier_attention_rejects_q8_and_invalid_bounds_before_preparation() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let shape = AttentionShape::new(24, 4, 256, 769)?;
    let before = backend.memory_accounting();
    assert!(!backend.verify_attention_supported(shape, KvCacheDtype::Q8, 8));
    assert!(backend
        .verify_attention_scratch_bytes(shape, KvCacheDtype::Q8, 8)
        .is_err());
    assert!(backend
        .prepare_verify_attention(shape, KvCacheDtype::Q8, 8)
        .is_err());
    for positions in [0, 9] {
        assert!(!backend.verify_attention_supported(shape, KvCacheDtype::F32, positions));
        assert!(backend
            .verify_attention_scratch_bytes(shape, KvCacheDtype::F32, positions)
            .is_err());
        assert!(backend
            .prepare_verify_attention(shape, KvCacheDtype::F16, positions)
            .is_err());
    }
    let too_wide = AttentionShape::new(1, 1, 257, 1)?;
    assert!(!backend.verify_attention_supported(too_wide, KvCacheDtype::F32, 1));
    assert!(backend
        .prepare_verify_attention(too_wide, KvCacheDtype::F32, 1)
        .is_err());
    assert_eq!(backend.memory_accounting(), before);
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn direct_contiguous_verifier_rejects_q8_before_allocating() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let case = Case::new(4, 2, 128)?;
    let query = upload(&mut backend, &case.query, BufferStorage::F32)?;
    let mut output = upload(&mut backend, &case.query, BufferStorage::F32)?;
    let keys = upload(&mut backend, &case.keys, BufferStorage::Q8Kv)?;
    let f16_keys = upload(&mut backend, &case.keys, BufferStorage::F16)?;
    let values = upload(&mut backend, &case.values, BufferStorage::Q8Kv)?;
    backend.set_memory_budget(MemoryBudget::limited(
        backend.memory_accounting().live_bytes,
    )?)?;
    let before = backend.memory_accounting();
    for (key, operation) in [(&keys, "read verifier KV cache"), (&f16_keys, "read f16")] {
        assert_eq!(
            backend.verify_attention(&query, key, &values, &mut output, case.shape, 193, 1),
            Err(leone::BackendError::operation(
                operation,
                "buffer storage is Q8Kv"
            ))
        );
        assert_eq!(backend.memory_accounting(), before);
        assert_eq!(read(&mut backend, &output, case.query.len())?, case.query);
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn direct_span_verifier_rejects_q8_before_allocating() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let case = Case::new(4, 2, 128)?;
    let buffers = span_buffers(&mut backend, &case, BufferStorage::Q8Kv)?;
    let spans = spans(&buffers)?;
    let query = upload(&mut backend, &case.query, BufferStorage::F32)?;
    let mut output = upload(&mut backend, &case.query, BufferStorage::F32)?;
    let before = backend.memory_accounting();
    let result = backend.verify_attention_spans(
        &query,
        KvReadView::new(&spans)?,
        &mut output,
        case.shape,
        193,
        1,
    );
    assert_eq!(
        result,
        Err(leone::BackendError::operation(
            "read verifier KV cache",
            "buffer storage is Q8Kv"
        ))
    );
    assert_eq!(backend.memory_accounting(), before);
    assert_eq!(read(&mut backend, &output, case.query.len())?, case.query);
    Ok(())
}
