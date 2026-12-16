use super::*;
use draft_oracle::{allocation_limit, close, plan, read, samples, upload, validation};
use leone::backend::DraftExecutionPlan;
use leone::{Backend, BufferLayout, MemoryBudget};
use leone_metal::MetalBuffer;

#[test]
fn production_output_head_preparation_needs_no_scratch_and_matches_fp64() -> TestResult {
    let Some(mut backend) = oracle_support::metal_backend() else {
        return Ok(());
    };
    assert!(!backend.verify_supported());
    for positions in 1..=8 {
        output_head_case(&mut backend, positions)?;
    }
    Ok(())
}

fn output_head_case(backend: &mut MetalBackend, positions: usize) -> TestResult {
    let shape = leone::QuantMatrix::new(3, 32, leone::QuantFormat::Q8Zero)?;
    let bytes: Vec<_> = (0..3)
        .flat_map(|row| {
            let mut block = vec![0x00, 0x3c];
            block.extend((0..32).map(|column| (column as i8 - 16 + row) as u8));
            block
        })
        .collect();
    let weights = backend.upload(shape.layout()?, &bytes)?;
    let input_values = samples(positions * 32, 5);
    let input = upload(backend, &input_values)?;
    let mut output = backend.allocate(BufferLayout::f32(positions * 3)?)?;
    execute_output_head(backend, &weights, &input, &mut output, shape, positions)?;
    check_output_head(backend, &output, &bytes, &input_values)
}

fn execute_output_head(
    backend: &mut MetalBackend,
    weights: &MetalBuffer,
    input: &MetalBuffer,
    output: &mut MetalBuffer,
    shape: leone::QuantMatrix,
    positions: usize,
) -> TestResult {
    assert_eq!(backend.gemm_rows_scratch_bytes(shape, positions)?, 0);
    backend.prepare_gemm_rows(shape, positions)?;
    let before = allocation_limit(backend)?;
    backend.gemm_rows(weights, input, output, shape, positions)?;
    backend.synchronize()?;
    assert_eq!(backend.memory_accounting(), before);
    backend.set_memory_budget(MemoryBudget::Unlimited)?;
    Ok(())
}

fn check_output_head(
    backend: &mut MetalBackend,
    output: &MetalBuffer,
    bytes: &[u8],
    input: &[f32],
) -> TestResult {
    let actual = read(backend, output)?;
    let weights = leone_gguf::ref_dequant::q8_0::dequant_row(bytes, 96)?;
    let expected: Vec<_> = input
        .chunks_exact(32)
        .flat_map(|values| {
            weights.chunks_exact(32).map(move |row| {
                row.iter()
                    .zip(values)
                    .map(|(weight, value)| f64::from(*weight) * f64::from(*value))
                    .sum::<f64>() as f32
            })
        })
        .collect();
    close(&actual, &expected);
    Ok(())
}

#[test]
fn preparation_rejects_unbounded_matrices_and_unprepared_attention() -> TestResult {
    let Some(mut backend) = oracle_support::metal_backend() else {
        return Ok(());
    };
    let shape = leone::QuantMatrix::new(3, 32, leone::QuantFormat::Q8Zero)?;
    let attention = leone::AttentionShape::new(2, 1, 256, 32)?;
    let before = backend.memory_accounting();
    for positions in [0, 9] {
        assert!(backend.gemm_rows_scratch_bytes(shape, positions).is_err());
        assert!(backend.prepare_gemm_rows(shape, positions).is_err());
    }
    backend.set_research_batch_size();
    for dtype in [
        leone::KvCacheDtype::F32,
        leone::KvCacheDtype::F16,
        leone::KvCacheDtype::Q8,
    ] {
        assert!(backend
            .verify_attention_scratch_bytes(attention, dtype, 4)
            .is_err());
        assert!(backend
            .prepare_verify_attention(attention, dtype, 4)
            .is_err());
    }
    assert_eq!(backend.memory_accounting(), before);
    Ok(())
}

#[test]
fn forged_execution_status_is_rejected_before_projection_writes() -> TestResult {
    let Some(mut backend) = oracle_support::metal_backend() else {
        return Ok(());
    };
    let prepared = plan(&mut backend, 4, 1)?;
    let frequencies = upload(&mut backend, &[1.0, 0.01])?;
    let unrelated = backend.upload(BufferLayout::u32(1)?, &0_u32.to_le_bytes())?;
    let forged = DraftExecutionPlan::from_buffers(prepared.spec(), frequencies, unrelated);
    validation::foreign_projection_and_attention(&mut backend, &forged)
}
