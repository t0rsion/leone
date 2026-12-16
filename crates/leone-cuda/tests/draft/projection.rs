use super::*;

use draft_oracle::projection as cases;
use draft_oracle::read;
use leone::{Backend, BufferLayout, MemoryBudget};

#[test]
#[ignore = "requires an idle CUDA device"]
fn norm_upload_accounts_source_expansion_and_cuda_staging_at_the_budget_boundary() -> TestResult {
    let elements = 4096;
    let staging = leone::HostStaging::new(MemoryBudget::limited((10 * elements - 1) as u64)?);
    let source_charge = staging.allocate((2 * elements) as u64)?;
    let source: Vec<_> = (0..elements)
        .map(|i| half::bf16::from_f32(0.75 + i as f32 / 8192.0))
        .collect();
    let expanded_charge = staging.allocate((4 * elements) as u64)?;
    let expanded: Vec<_> = source
        .iter()
        .flat_map(|value| value.to_f32().to_le_bytes())
        .collect();
    check_norm_upload_budget(&staging, &source, &expanded)?;
    drop((expanded, expanded_charge, source, source_charge));
    assert_eq!(staging.snapshot().live_bytes, 0);
    Ok(())
}

fn check_norm_upload_budget(
    staging: &leone::HostStaging,
    source: &[half::bf16],
    expanded: &[u8],
) -> TestResult {
    let elements = source.len();
    let mut backend = CudaBackend::new(0)?;
    let before = backend.memory_accounting();
    let layout = BufferLayout::f32(elements)?;
    assert!(backend
        .upload_with_host_staging(layout, expanded, staging)
        .is_err());
    assert_eq!(backend.memory_accounting(), before);
    assert_eq!(staging.snapshot().live_bytes, (6 * elements) as u64);
    assert_eq!(staging.snapshot().reserved_bytes, 0);
    staging.set_budget(MemoryBudget::limited((10 * elements) as u64)?)?;
    let uploaded = backend.upload_with_host_staging(layout, expanded, staging)?;
    let expected: Vec<_> = source.iter().map(|value| value.to_f32()).collect();
    assert_eq!(read(&mut backend, &uploaded)?, expected);
    assert_eq!(staging.snapshot().peak_live_bytes, (10 * elements) as u64);
    assert_eq!(staging.snapshot().live_bytes, (6 * elements) as u64);
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn bf16_projection_matches_pinned_source_traces_without_allocating() -> TestResult {
    cases::bf16_projection_matches_pinned_source_traces_without_allocating(&mut CudaBackend::new(
        0,
    )?)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn bf16_all_finite_codes_and_raw_payloads_are_preserved() -> TestResult {
    cases::bf16_all_finite_codes_and_raw_payloads_are_preserved(&mut CudaBackend::new(0)?)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn bf16_rectangular_projection_matches_fp64_and_keeps_fp32_inputs() -> TestResult {
    cases::bf16_rectangular_projection_matches_fp64_and_keeps_fp32_inputs(&mut CudaBackend::new(0)?)
}
