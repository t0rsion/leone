use super::*;

use draft_oracle::upload;
use draft_oracle::validation as cases;
use leone::Backend;

#[test]
fn row_copy_preserves_payload_bits_and_checked_extents() -> TestResult {
    with_backend(cases::row_copy_preserves_payload_bits_and_checked_extents)
}

#[test]
fn projection_numeric_errors_are_sticky_and_preserve_all_outputs() -> TestResult {
    with_backend(cases::projection_numeric_errors_are_sticky_and_preserve_all_outputs)
}

#[test]
fn execution_preparation_and_plan_drop_preserve_pending_errors() -> TestResult {
    with_backend(|backend| {
        let spec = cases::small_spec()?;
        let mut valid = upload(backend, &[1.0, 2.0, 3.0, 4.0])?;
        let invalid = cases::pending_rotary_error(backend, spec)?;
        let replacement = backend.prepare_draft_execution(spec)?;
        cases::assert_pending_rotary_error(backend, &replacement, &mut valid, &invalid)
    })
}

#[test]
fn foreign_execution_plan_rejects_arithmetic_before_writes() -> TestResult {
    with_backend(|first| {
        let mut second = MetalBackend::new()?;
        cases::foreign_execution_plan_rejects_arithmetic_before_writes(first, &mut second)
    })
}

#[test]
fn failed_execution_preparation_releases_partial_allocations() -> TestResult {
    with_backend(cases::failed_execution_preparation_releases_partial_allocations)
}

#[test]
fn attention_rejects_invalid_inputs_and_scores_then_recovers() -> TestResult {
    with_backend(cases::attention_rejects_invalid_inputs_and_scores_then_recovers)
}

#[test]
fn prepared_bounds_and_rotary_spec_reject_before_writes() -> TestResult {
    with_backend(cases::prepared_bounds_and_rotary_spec_reject_before_writes)
}

#[test]
fn rotary_phase_overflow_preserves_input_and_reports_at_sync() -> TestResult {
    with_backend(|backend| {
        cases::rotary_phase_overflow_preserves_input_and_reports_at_sync(
            backend,
            8,
            u32::MAX as usize,
        )
    })
}

#[test]
fn projection_overflow_is_deferred_and_cleared_at_sync() -> TestResult {
    with_backend(cases::projection_overflow_is_deferred_and_cleared_at_sync)
}
