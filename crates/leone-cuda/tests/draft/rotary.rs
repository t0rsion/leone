use super::*;

use draft_oracle::rotary as cases;

#[test]
#[ignore = "requires an idle CUDA device"]
fn draft_rotary_matches_pinned_head128_long_positions() -> TestResult {
    cases::draft_rotary_matches_pinned_head128_long_positions(&mut CudaBackend::new(0)?)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn draft_rotary_plans_preserve_target_configuration_and_share_charged_status() -> TestResult {
    cases::draft_rotary_plans_preserve_target_configuration_and_share_charged_status(
        &mut CudaBackend::new(0)?,
    )
}
