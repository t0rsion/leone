use draft_oracle::TestResult;
use leone_metal::MetalBackend;

#[path = "../../leone/tests/support/draft_oracle/mod.rs"]
mod draft_oracle;
mod oracle_support;

fn with_backend(test: impl FnOnce(&mut MetalBackend) -> TestResult) -> TestResult {
    let Some(mut backend) = oracle_support::metal_backend() else {
        return Ok(());
    };
    test(&mut backend)
}

#[path = "draft/attention.rs"]
mod attention;
#[path = "draft/preparation.rs"]
mod preparation;
#[path = "draft/projection.rs"]
mod projection;
#[path = "draft/rotary.rs"]
mod rotary;
#[path = "draft/validation.rs"]
mod validation;
