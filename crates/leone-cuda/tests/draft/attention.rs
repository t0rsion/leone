use super::*;

use draft_oracle::attention as cases;

#[test]
#[ignore = "requires an idle CUDA device"]
fn draft_attention_matches_pinned_masks_and_wrapped_features() -> TestResult {
    cases::draft_attention_matches_pinned_masks_and_wrapped_features(&mut CudaBackend::new(0)?)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn draft_attention_matches_fp64_at_real_heads_and_dimension_tails() -> TestResult {
    cases::draft_attention_matches_fp64_at_real_heads_and_dimension_tails(&mut CudaBackend::new(0)?)
}
