#![deny(unsafe_code)]

//! Receipt schemas, validation, and storage.

mod audit_transcript;
mod error;
mod execution;
mod response;
mod schema;
mod storage;
mod timestamp;
mod validate;

pub use audit_transcript::{token_stream_sha256, AuditTranscript};
pub use error::{Error, Result};
pub use execution::{
    ControllerState, DecodeRun, DrySettings, ExecutionRecord, MirostatSettings, PenaltySettings,
    PenaltyWindowSettings, PrefillRecord, SamplerSettings, SpanRecord, TruncationStage,
    EXECUTION_RECORD_VERSION,
};
pub use response::{
    response_schema_version, AuditBinding, BranchGroupBinding, ResponseClaim,
    ResponsePrefillRecord, ResponseReceipt, SessionReplayRecord, LOGIT_DIGEST_DEFINITION,
    RESPONSE_SCHEMA_V1, RESPONSE_SCHEMA_V2,
};
pub use schema::{
    ArtifactRef, AuditBranch, AuditKind, AuditOutcome, AuditRecord, AuditReference, AuditScope,
    AuditThreshold, BatchInvarianceMetric, BranchEquivalenceMetric, BranchRow, Corpus,
    DigestComparison, EngineRef, KldMetric, Metrics, Oracle, QualityExecution, QualityPurpose,
    QualityReceipt, QualityRowSelection, SamplingCheck, Subject, Telemetry,
};
pub use storage::{
    read_audit_transcript, write_audit_transcript, write_quality_receipt, write_response_receipt,
};
pub use validate::{validate, validate_quality_gate_eligibility, ValidateReceipt};

use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// The current quality receipt schema version.
pub const QUALITY_SCHEMA_VERSION: u32 = 6;

/// The quality schema version that `leone quality` KLD receipts use.
pub const QUALITY_KLD_SCHEMA_VERSION: u32 = 3;
/// The quality schema version that `leone verify` receipts use.
pub const QUALITY_VERIFY_SCHEMA_VERSION: u32 = 4;

/// The quality schema version that audit receipts use.
pub const QUALITY_AUDIT_SCHEMA_VERSION: u32 = 6;

/// The sampler whose bits depend only on logits, seed, and settings.
///
/// Uses correctly rounded `exp` and exact sums.
pub const SAMPLER_DEFINITION: &str = "leone-sampler-2";

pub(crate) fn validate_sampler_definition(definition: &str) -> Result<()> {
    if definition != SAMPLER_DEFINITION {
        return Err(Error::validation(
            "sampler definition differs from leone-sampler-2",
        ));
    }
    Ok(())
}

/// The required KLD definition for quality receipts.
pub const KLD_DEFINITION: &str =
    "mean over scored positions of KL(P_oracle || P_subject) in nats, full softmax over full vocab";

/// The required definition for N-branch equivalence receipts.
pub const BRANCH_EQUIVALENCE_DEFINITION: &str = "N-branch decode from one shared prefix against each branch decoded alone through the same engine: per-row sha256-tree-4k-1 equality and sampled-token equality";

/// The prediction row indexed by a quality row selection.
pub const QUALITY_ROW_MEANING: &str = "row i predicts target token i+1";

/// Returns the lowercase SHA-256 digest of a byte slice.
pub fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Returns the lowercase SHA-256 digest of a file.
pub fn sha256_file(path: impl AsRef<Path>) -> Result<String> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];

    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }

    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests;
