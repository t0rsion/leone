use crate::{validate, Result};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// A measured value or a typed reason for missing telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "kebab-case")]
#[serde(deny_unknown_fields)]
pub enum Telemetry<T> {
    Measured { value: T },
    Unavailable { reason: String },
}

/// A versioned quality measurement.
///
/// Versions 1 through 4 forbid audit records; version 5 supports audits with version 4 execution provenance.
/// Version 6 records the source tree digest when a build is dirty.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualityReceipt {
    pub schema_version: u32,
    pub receipt_id: Uuid,
    #[serde(with = "crate::timestamp")]
    pub created_utc: Timestamp,
    pub corpus: Corpus,
    pub oracle: Oracle,
    pub subject: Subject,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<QualityExecution>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<Metrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_invariance: Option<BatchInvarianceMetric>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_equivalence: Option<BranchEquivalenceMetric>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub row_selection: Option<QualityRowSelection>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<AuditRecord>,
    pub sample_count: u64,
}

/// An audit of the logit rows that predict transcript tokens at each position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuditRecord {
    pub kind: AuditKind,
    pub outcome: AuditOutcome,
    pub branch: AuditBranch,
    pub scope: AuditScope,
    pub reference: AuditReference,
    pub threshold: AuditThreshold,
    pub first_crossing_position: Option<u64>,
    pub digests: DigestComparison,
    pub sampling_check: SamplingCheck,
    pub scored_positions: u64,
    pub unscored_positions: u64,
    pub per_position_kld_nats: Vec<f64>,
    pub top1_disagreement_positions: Vec<u64>,
    pub wall_time_ms: f64,
    pub gpu_time_ms: Telemetry<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_generated_positions: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out_of_scope_positions: Option<u64>,
}

/// The execution whose output an audit checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub enum AuditKind {
    ServedOutput,
    Replay,
}

/// The threshold or binding result of an audit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub enum AuditOutcome {
    NoCrossing,
    ThresholdCrossed,
    DigestMismatchBeforeScoring,
}

/// The reference rows or digests used by an audit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
pub enum AuditReference {
    Sequential,
    Oracle,
    ServedDigests,
}

/// The response and transcript bound to an audited branch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuditBranch {
    pub response_receipt_id: Uuid,
    pub response_claim_sha256: String,
    pub transcript_sha256: String,
    pub execution_record_sha256: Option<String>,
    pub session_id: String,
    pub choice: Option<u32>,
}

/// The half-open interval of transcript token positions covered by an audit.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuditScope {
    pub first_position: u64,
    pub positions: u64,
}

/// The rule that identifies an audit's first crossing position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "kebab-case")]
pub enum AuditThreshold {
    FirstTop1Disagreement,
    KldNats { value: f64 },
}

/// Counts and the first mismatch from an ordered digest comparison.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DigestComparison {
    pub compared: u64,
    pub matched: u64,
    pub mismatched: u64,
    pub first_mismatch_position: Option<u64>,
}

/// Counts of sampled tokens checked against matched logit rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingCheck {
    pub sampler_definition: String,
    pub checked: u64,
    pub mismatched: u64,
}

/// The scored rows in one cold-context full-vocabulary logit artifact.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualityRowSelection {
    pub schema_version: u32,
    pub token_stream_sha256: String,
    pub input_token_count: u64,
    pub available_logit_rows: u64,
    pub window_tokens: u64,
    pub stride_tokens: u64,
    pub scored_row_first: u64,
    pub scored_row_last: u64,
    pub row_meaning: String,
    pub per_position_kld_nats: Vec<f64>,
}

/// The build identity of a quality subject execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualityExecution {
    pub backend: String,
    pub platform: String,
    pub target: String,
    pub profile: String,
    pub source_tree_dirty: bool,
    pub source_commit: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_tree_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub purpose: Option<QualityPurpose>,
}

/// The declared scope of a quality execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum QualityPurpose {
    /// Evidence eligible for normal gate validation.
    Gate,
    /// Evidence produced for an explicitly requested smoke run.
    Smoke,
}

/// Bitwise verifier agreement against consecutive one-position decode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BatchInvarianceMetric {
    pub definition: String,
    pub compared_floats: u64,
    pub mismatching_floats: u64,
    pub widths: Vec<u64>,
    pub context_depths: Vec<u64>,
    pub kv_cache: String,
}

/// Digest and sampled-token agreement against each branch decoded alone.
/// The receipt's oracle describes the single-branch reference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchEquivalenceMetric {
    pub sampler_definition: String,
    pub definition: String,
    pub digest_definition: String,
    pub branches: u64,
    pub context_tokens: u64,
    pub decode_tokens: u64,
    pub compared_rows: u64,
    pub mismatching_rows: u64,
    pub token_mismatches: u64,
    pub first_mismatch: Option<BranchRow>,
}

/// A decode row identified by its branch and step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchRow {
    pub branch: u64,
    pub step: u64,
}

/// The fixed corpus scored by a quality measurement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Corpus {
    pub name: String,
    pub sha256: String,
    pub n_prompts: u64,
    pub n_tokens_scored: u64,
}

/// The reference execution used by a quality measurement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Oracle {
    pub description: String,
    pub artifact_sha256: String,
    pub engine: EngineRef,
    pub dtype: String,
}

/// The model and engine being evaluated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Subject {
    pub model_artifact: ArtifactRef,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logits_artifact: Option<ArtifactRef>,
    pub engine: EngineRef,
}

/// A model artifact reference used by a quality receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArtifactRef {
    pub sha256: String,
    pub path: String,
}

/// An engine reference used by a quality receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineRef {
    pub name: String,
    pub git_commit: String,
}

/// Quality metrics for a subject execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metrics {
    pub kld: KldMetric,
    pub top1_agreement: f64,
}

/// KLD statistics and their fixed definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KldMetric {
    pub mean: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p50: Option<f64>,
    pub p99: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    pub definition: String,
}

impl QualityReceipt {
    /// Parses and validates a quality receipt from JSON.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let receipt: Self = serde_json::from_slice(bytes)?;
        receipt.validate()?;
        Ok(receipt)
    }

    /// Serializes a validated quality receipt as stable, pretty JSON.
    pub fn to_json(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut bytes = serde_json::to_vec_pretty(self)?;
        bytes.push(b'\n');
        Ok(bytes)
    }

    /// Validates the quality receipt and its metric definition.
    pub fn validate(&self) -> Result<()> {
        validate(self)
    }
}

pub(crate) fn filename_timestamp(created_utc: Timestamp) -> String {
    format!("{created_utc:.0}")
}
