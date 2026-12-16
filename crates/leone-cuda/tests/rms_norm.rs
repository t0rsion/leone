mod support;
use leone::{Backend, BufferLayout, MemoryBudget, VectorShape};
use leone_cuda::{CudaBackend, CudaBuffer};
use std::error::Error;
use support::upload_f32 as upload;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

#[test]
#[ignore = "requires an idle CUDA device"]
fn generic_norm_supports_dense_rows_and_tails_without_scratch() -> TestResult {
    for (rows, columns) in [(1, 8), (1, 37), (3, 128), (3, 4096)] {
        check_shape(VectorShape::new(rows, columns)?)?;
    }
    Ok(())
}

fn check_shape(shape: VectorShape) -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let input = samples(shape.elements()?, 7);
    let weights = samples(shape.columns(), 19);
    let expected = reference(&input, &weights);
    let input = upload(&mut backend, &input)?;
    let weights = upload(&mut backend, &weights)?;
    check_output(&mut backend, shape, &input, &weights, &expected)
}

fn check_output(
    backend: &mut CudaBackend,
    shape: VectorShape,
    input: &CudaBuffer,
    weights: &CudaBuffer,
    expected: &[f64],
) -> TestResult {
    let mut output = backend.allocate(BufferLayout::f32(expected.len())?)?;
    backend.set_memory_budget(MemoryBudget::limited(
        backend.memory_accounting().live_bytes,
    )?)?;
    let before = backend.memory_accounting();
    backend.rms_norm(input, weights, &mut output, shape, 1e-6)?;
    let mut actual = vec![0.0; expected.len()];
    backend.read_f32(&output, &mut actual)?;
    assert_eq!(backend.memory_accounting(), before);
    compare(&actual, expected);
    Ok(())
}

fn samples(elements: usize, seed: usize) -> Vec<f32> {
    (0..elements)
        .map(|index| ((index * 13 + seed * 31) % 251) as f32 / 127.0 - 1.0)
        .collect()
}

fn reference(input: &[f32], weights: &[f32]) -> Vec<f64> {
    input
        .chunks_exact(weights.len())
        .flat_map(|row| {
            let sum: f64 = row.iter().map(|value| f64::from(*value).powi(2)).sum();
            let inverse = (sum / row.len() as f64 + f64::from(1e-6_f32))
                .sqrt()
                .recip();
            row.iter()
                .zip(weights)
                .map(move |(input, weight)| f64::from(*input) * inverse * f64::from(*weight))
        })
        .collect()
}

fn compare(actual: &[f32], expected: &[f64]) {
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let limit = 3e-6 + 2e-5 * expected.abs();
        assert!(
            (f64::from(actual) - expected).abs() <= limit,
            "index {index}: actual {actual}, FP64 {expected}, limit {limit}"
        );
    }
}
