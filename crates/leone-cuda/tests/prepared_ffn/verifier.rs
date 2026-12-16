use super::*;
use leone::{MemoryBudget, MemoryClass};

#[test]
#[ignore = "requires an idle CUDA device"]
fn prepared_verifier_runs_every_admitted_width_without_allocating() -> Result {
    for (columns, positions) in (1..=8)
        .map(|rows| (256, rows))
        .chain([(4096, 1), (4096, 8)])
    {
        for format in [QuantFormat::Q4K, QuantFormat::Q6K, QuantFormat::Q8Zero] {
            verifier_case(QuantMatrix::new(37, columns, format)?, positions)?;
        }
    }
    Ok(())
}

fn verifier_case(shape: QuantMatrix, positions: usize) -> Result {
    let bytes = weights(shape, 53)?;
    let input: Vec<_> = (0..shape.columns() * positions)
        .map(|i| ((i * 23) % 127) as f32 / 137.0 - 0.5)
        .collect();
    let expected = reference_rows(shape, &bytes, &input)?;
    let mut backend = CudaBackend::new(0)?;
    let weights = matrix(&mut backend, shape, &bytes)?;
    let input = upload(&mut backend, &input)?;
    let mut output = allocate(&mut backend, shape.rows() * positions)?;
    check_preparation(&mut backend, shape, positions)?;
    check_dispatch(
        &mut backend,
        &weights,
        &input,
        &mut output,
        shape,
        positions,
        &expected,
    )
}

fn check_dispatch(
    backend: &mut CudaBackend,
    weights: &leone_cuda::CudaBuffer,
    input: &leone_cuda::CudaBuffer,
    output: &mut leone_cuda::CudaBuffer,
    shape: QuantMatrix,
    positions: usize,
    expected: &[f32],
) -> Result {
    backend.set_memory_budget(MemoryBudget::limited(
        backend.memory_accounting().live_bytes,
    )?)?;
    let accounting = backend.memory_accounting();
    let mut actual = vec![0.0; expected.len()];
    for _ in 0..2 {
        backend.gemm_rows(weights, input, output, shape, positions)?;
        backend.read_f32(output, &mut actual)?;
        close(&actual, expected);
    }
    assert_eq!(backend.memory_accounting(), accounting);
    Ok(())
}

fn check_preparation(backend: &mut CudaBackend, shape: QuantMatrix, positions: usize) -> Result {
    let bound = backend.gemm_rows_scratch_bytes(shape, positions)?;
    assert_eq!(bound, shape.columns() / 32 * positions * 44);
    let before = backend
        .memory_accounting()
        .class(MemoryClass::BackendScratch)
        .live_bytes;
    backend.prepare_gemm_rows(shape, positions)?;
    let after = backend
        .memory_accounting()
        .class(MemoryClass::BackendScratch)
        .live_bytes;
    assert_eq!(after - before, bound as u64);
    let accounting = backend.memory_accounting();
    let shared = QuantMatrix::new(5, shape.columns(), QuantFormat::Q8Zero)?;
    backend.prepare_gemm_rows(shared, positions)?;
    assert_eq!(backend.memory_accounting(), accounting);
    Ok(())
}

fn reference_rows(shape: QuantMatrix, bytes: &[u8], input: &[f32]) -> Result<Vec<f32>> {
    let mut backend = CpuBackend::with_q8_1_activations();
    let weights = matrix(&mut backend, shape, bytes)?;
    let mut output = allocate(&mut backend, shape.rows())?;
    let mut expected = Vec::new();
    for row in input.chunks_exact(shape.columns()) {
        let input = upload(&mut backend, row)?;
        backend.gemv(&weights, &input, &mut output, shape)?;
        let start = expected.len();
        expected.resize(start + shape.rows(), 0.0);
        backend.read_f32(&output, &mut expected[start..])?;
    }
    Ok(expected)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn verifier_preparation_rejects_width_and_fp32_byte_overflow_before_allocating() -> Result {
    let mut backend = CudaBackend::new(0)?;
    let shape = QuantMatrix::new(37, 256, QuantFormat::Q4K)?;
    let accounting = backend.memory_accounting();
    for positions in [0, 9] {
        assert!(backend.gemm_rows_scratch_bytes(shape, positions).is_err());
        assert!(backend.prepare_gemm_rows(shape, positions).is_err());
    }
    let columns = (usize::MAX / 2) / 256 * 256;
    let shape = QuantMatrix::new(1, columns, QuantFormat::Q4K)?;
    assert!(backend.gemm_rows_scratch_bytes(shape, 1).is_err());
    assert!(backend.prepare_gemm_rows(shape, 1).is_err());
    assert_eq!(backend.memory_accounting(), accounting);
    Ok(())
}
