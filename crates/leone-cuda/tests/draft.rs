use draft_oracle::TestResult;
use leone_cuda::CudaBackend;

#[path = "../../leone/tests/support/draft_oracle/mod.rs"]
mod draft_oracle;

#[path = "draft/attention.rs"]
mod attention;
#[path = "draft/projection.rs"]
mod projection;
#[path = "draft/rotary.rs"]
mod rotary;
#[path = "draft/validation.rs"]
mod validation;
