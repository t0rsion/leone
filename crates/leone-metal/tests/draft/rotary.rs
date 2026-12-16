use super::*;

use draft_oracle::rotary as cases;

#[test]
fn draft_rotary_matches_pinned_head128_long_positions() -> TestResult {
    with_backend(cases::draft_rotary_matches_pinned_head128_long_positions)
}

#[test]
fn draft_rotary_plans_preserve_target_configuration_and_share_charged_status() -> TestResult {
    with_backend(cases::draft_rotary_plans_preserve_target_configuration_and_share_charged_status)
}
