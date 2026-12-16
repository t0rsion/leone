use super::*;

use draft_oracle::upload;
use draft_oracle::validation as cases;
use leone::Backend;

#[test]
#[ignore = "requires an idle CUDA device"]
fn row_copy_preserves_payload_bits_and_checked_extents() -> TestResult {
    cases::row_copy_preserves_payload_bits_and_checked_extents(&mut CudaBackend::new(0)?)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn projection_numeric_errors_are_sticky_and_preserve_all_outputs() -> TestResult {
    cases::projection_numeric_errors_are_sticky_and_preserve_all_outputs(&mut CudaBackend::new(0)?)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn execution_preparation_and_plan_drop_preserve_pending_errors() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let spec = cases::small_spec()?;
    let invalid = cases::pending_rotary_error(&mut backend, spec)?;
    let replacement = backend.prepare_draft_execution(spec)?;
    let mut valid = upload(&mut backend, &[1.0, 2.0, 3.0, 4.0])?;
    cases::assert_pending_rotary_error(&mut backend, &replacement, &mut valid, &invalid)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn foreign_execution_plan_rejects_arithmetic_before_writes() -> TestResult {
    let mut first = CudaBackend::new(0)?;
    let mut second = CudaBackend::new(0)?;
    cases::foreign_execution_plan_rejects_arithmetic_before_writes(&mut first, &mut second)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn failed_execution_preparation_releases_partial_allocations() -> TestResult {
    cases::failed_execution_preparation_releases_partial_allocations(&mut CudaBackend::new(0)?)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn attention_rejects_invalid_inputs_and_scores_then_recovers() -> TestResult {
    cases::attention_rejects_invalid_inputs_and_scores_then_recovers(&mut CudaBackend::new(0)?)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn prepared_bounds_and_rotary_spec_reject_before_writes() -> TestResult {
    cases::prepared_bounds_and_rotary_spec_reject_before_writes(&mut CudaBackend::new(0)?)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn rotary_phase_overflow_preserves_input_and_reports_at_sync() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    cases::rotary_phase_overflow_preserves_input_and_reports_at_sync(&mut backend, 4, usize::MAX)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn projection_overflow_is_deferred_and_cleared_at_sync() -> TestResult {
    cases::projection_overflow_is_deferred_and_cleared_at_sync(&mut CudaBackend::new(0)?)
}
