use super::*;

use draft_oracle::attention as cases;

#[test]
fn draft_attention_matches_pinned_masks_and_wrapped_features() -> TestResult {
    with_backend(cases::draft_attention_matches_pinned_masks_and_wrapped_features)
}

#[test]
fn draft_attention_matches_fp64_at_real_heads_and_dimension_tails() -> TestResult {
    with_backend(cases::draft_attention_matches_fp64_at_real_heads_and_dimension_tails)
}
