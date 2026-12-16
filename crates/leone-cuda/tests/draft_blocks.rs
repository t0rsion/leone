#![cfg(feature = "draft-fixtures")]

use leone::pretrained_draft::device::diagnostics::{assert_frozen_dflash, FrozenDraftFixture};
use leone_cuda::CudaBackend;

#[path = "draft_blocks/trained.rs"]
mod trained;

#[test]
#[ignore = "requires an idle CUDA device"]
fn full_dflash_blocks_match_frozen_bf16_upstream() {
    assert_frozen_dflash(&mut CudaBackend::new(0).unwrap(), FrozenDraftFixture::Full);
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn mixed_dflash_blocks_match_frozen_bf16_upstream() {
    assert_frozen_dflash(&mut CudaBackend::new(0).unwrap(), FrozenDraftFixture::Mixed);
}
