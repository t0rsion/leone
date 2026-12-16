use crate::{
    ArtifactRef, AuditKind, AuditOutcome, AuditRecord, AuditReference, AuditThreshold,
    BatchInvarianceMetric, Error, Metrics, QualityExecution, QualityPurpose, QualityReceipt,
    QualityRowSelection, Result, Telemetry, KLD_DEFINITION, QUALITY_AUDIT_SCHEMA_VERSION,
    QUALITY_ROW_MEANING, QUALITY_SCHEMA_VERSION,
};
use uuid::{Uuid, Version};

const RELATIVE_TOLERANCE: f64 = 1e-9;

/// A receipt that can check its schema and field invariants.
pub trait ValidateReceipt {
    /// Checks the receipt and every derived value.
    fn validate_receipt(&self) -> Result<()>;
}

/// Validates a quality receipt.
pub fn validate(receipt: &(impl ValidateReceipt + ?Sized)) -> Result<()> {
    receipt.validate_receipt()
}

/// Validates quality evidence before a benchmark uses its metrics.
///
/// Smoke and dirty execution are ineligible. Legacy schemas keep their original
/// provenance rules; schema v6 requires explicit gate purpose.
pub fn validate_quality_gate_eligibility(receipt: &QualityReceipt) -> Result<()> {
    receipt.validate()?;
    let Some(execution) = receipt.execution.as_ref() else {
        return Ok(());
    };
    if execution.purpose == Some(QualityPurpose::Smoke) {
        return Err(Error::validation(
            "smoke quality is excluded from every gate; use --allow-smoke to inspect it",
        ));
    }
    if execution.source_tree_dirty {
        return Err(Error::validation(
            "quality evidence from a dirty source tree is gate-ineligible",
        ));
    }
    if receipt.schema_version >= QUALITY_SCHEMA_VERSION
        && execution.purpose != Some(QualityPurpose::Gate)
    {
        return Err(Error::validation(
            "quality schema v6 gate evidence requires gate purpose",
        ));
    }
    Ok(())
}

impl ValidateReceipt for QualityReceipt {
    fn validate_receipt(&self) -> Result<()> {
        validate_quality_identity(self)?;
        validate_quality_subject(self)?;
        validate_quality_audit(self)?;
        let Some(metrics) = validate_quality_metric_family(self)? else {
            return Ok(());
        };
        validate_quality_metrics(self, metrics)
    }
}

fn validate_quality_identity(receipt: &QualityReceipt) -> Result<()> {
    validate_quality_schema_and_id(receipt)?;
    validate_quality_execution(receipt)?;
    validate_quality_source_link(receipt)?;
    validate_quality_corpus(receipt)?;
    validate_quality_row_selection(receipt)?;
    validate_quality_oracle(receipt)?;
    validate_quality_model(receipt)
}

fn validate_quality_row_selection(receipt: &QualityReceipt) -> Result<()> {
    let Some(selection) = receipt.row_selection.as_ref() else {
        return Ok(());
    };
    let Some(metrics) = receipt.metrics.as_ref() else {
        return Err(Error::validation(
            "row_selection requires a quality KLD receipt with schema v3 or later",
        ));
    };
    if receipt.schema_version < 3 {
        return Err(Error::validation(
            "row_selection requires a quality KLD receipt with schema v3 or later",
        ));
    }
    validate_quality_row_selection_identity(selection)?;
    validate_quality_row_selection_dimensions(selection, receipt.sample_count)?;
    validate_quality_row_values(selection, receipt.sample_count, metrics)
}

fn validate_quality_row_selection_identity(selection: &QualityRowSelection) -> Result<()> {
    if selection.schema_version != 1 {
        return Err(Error::validation("row_selection.schema_version must be 1"));
    }
    validate_sha256(
        &selection.token_stream_sha256,
        "row_selection.token_stream_sha256",
    )?;
    if selection.row_meaning != QUALITY_ROW_MEANING {
        return Err(Error::validation("row_selection.row_meaning differs"));
    }
    Ok(())
}

fn validate_quality_row_selection_dimensions(
    selection: &QualityRowSelection,
    sample_count: u64,
) -> Result<()> {
    if selection.input_token_count < 2
        || selection.available_logit_rows != selection.input_token_count - 1
    {
        return Err(Error::validation(
            "row_selection input and logit rows differ",
        ));
    }
    if selection.window_tokens != selection.input_token_count
        || selection.stride_tokens != selection.available_logit_rows
    {
        return Err(Error::validation("row_selection is not one cold context"));
    }
    if selection.scored_row_first > selection.scored_row_last
        || selection.scored_row_last >= selection.available_logit_rows
    {
        return Err(Error::validation("row_selection scored rows exceed logits"));
    }
    if selection.scored_row_last - selection.scored_row_first + 1 != sample_count {
        return Err(Error::validation("row_selection scored row count differs"));
    }
    Ok(())
}

fn validate_quality_row_values(
    selection: &QualityRowSelection,
    sample_count: u64,
    metrics: &Metrics,
) -> Result<()> {
    if u64::try_from(selection.per_position_kld_nats.len()).ok() != Some(sample_count) {
        return Err(Error::validation("row_selection KLD row count differs"));
    }
    for &value in &selection.per_position_kld_nats {
        validate_nonnegative(value, "row_selection.per_position_kld_nats")?;
    }
    let mut sorted = selection.per_position_kld_nats.clone();
    sorted.sort_by(f64::total_cmp);
    validate_quality_row_aggregate(&sorted, metrics)
}

fn validate_quality_row_aggregate(sorted: &[f64], metrics: &Metrics) -> Result<()> {
    let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
    validate_nonnegative(mean, "row_selection mean KLD")?;
    validate_derived(metrics.kld.mean, mean, "metrics.kld.mean")?;
    let p50 = metrics
        .kld
        .p50
        .ok_or_else(|| Error::validation("row_selection requires metrics.kld.p50"))?;
    validate_derived(p50, percentile(sorted, 0.50), "metrics.kld.p50")?;
    validate_derived(metrics.kld.p99, percentile(sorted, 0.99), "metrics.kld.p99")?;
    let max = metrics
        .kld
        .max
        .ok_or_else(|| Error::validation("row_selection requires metrics.kld.max"))?;
    validate_derived(max, sorted[sorted.len() - 1], "metrics.kld.max")
}

fn validate_quality_source_link(receipt: &QualityReceipt) -> Result<()> {
    if let Some(execution) = receipt.execution.as_ref() {
        if execution.source_commit != receipt.subject.engine.git_commit {
            return Err(Error::validation(
                "quality execution source commit differs from subject.engine.git_commit",
            ));
        }
    }
    Ok(())
}

fn validate_quality_execution(receipt: &QualityReceipt) -> Result<()> {
    match receipt.schema_version {
        1..=3 => validate_legacy_quality_execution(receipt.execution.as_ref()),
        4..=QUALITY_SCHEMA_VERSION => {
            validate_current_quality_execution(receipt.schema_version, receipt.execution.as_ref())
        }
        _ => Err(Error::validation(format!(
            "quality schema version {} has no execution rule in this validator",
            receipt.schema_version
        ))),
    }
}

fn validate_legacy_quality_execution(execution: Option<&QualityExecution>) -> Result<()> {
    if execution.is_some() {
        return Err(Error::validation(
            "quality execution provenance is only valid in quality schema v4 or later",
        ));
    }
    Ok(())
}

fn validate_current_quality_execution(
    schema_version: u32,
    execution: Option<&QualityExecution>,
) -> Result<()> {
    let Some(execution) = execution else {
        return Err(Error::validation(
            "quality schema v4 or later requires execution provenance",
        ));
    };
    validate_quality_source_tree(schema_version, execution)?;
    validate_quality_execution_fields(execution)
}

fn validate_quality_source_tree(schema_version: u32, execution: &QualityExecution) -> Result<()> {
    if schema_version < 6 && execution.source_tree_dirty {
        return Err(Error::validation(
            "quality execution was built from a dirty source tree",
        ));
    }
    if schema_version < 6 && execution.source_tree_sha256.is_some() {
        return Err(Error::validation(
            "source_tree_sha256 is only valid in quality schema v6",
        ));
    }
    validate_quality_purpose(schema_version, execution)?;
    if schema_version >= 6 {
        let source_tree_sha256 = execution
            .source_tree_sha256
            .as_deref()
            .ok_or_else(|| Error::validation("quality schema v6 requires source_tree_sha256"))?;
        validate_sha256(source_tree_sha256, "execution.source_tree_sha256")?;
    }
    Ok(())
}

fn validate_quality_purpose(schema_version: u32, execution: &QualityExecution) -> Result<()> {
    if schema_version < 6 && execution.purpose.is_some() {
        return Err(Error::validation(
            "quality purpose is only valid in quality schema v6",
        ));
    }
    if schema_version >= 6
        && execution.source_tree_dirty
        && execution.purpose != Some(QualityPurpose::Smoke)
    {
        return Err(Error::validation(
            "dirty quality schema v6 execution requires smoke purpose",
        ));
    }
    Ok(())
}

fn validate_quality_execution_fields(execution: &QualityExecution) -> Result<()> {
    validate_nonempty(&execution.backend, "execution.backend")?;
    validate_nonempty(&execution.platform, "execution.platform")?;
    validate_nonempty(&execution.target, "execution.target")?;
    validate_nonempty(&execution.profile, "execution.profile")?;
    validate_full_commit(&execution.source_commit, "execution.source_commit")
}

fn validate_quality_schema_and_id(receipt: &QualityReceipt) -> Result<()> {
    if !matches!(receipt.schema_version, 1..=QUALITY_SCHEMA_VERSION) {
        return Err(Error::validation(format!(
            "quality schema_version must be between 1 and {QUALITY_SCHEMA_VERSION}, got {}",
            receipt.schema_version
        )));
    }
    validate_v4(receipt.receipt_id, "receipt_id")?;
    Ok(())
}

fn validate_quality_corpus(receipt: &QualityReceipt) -> Result<()> {
    validate_nonempty(&receipt.corpus.name, "corpus.name")?;
    validate_sha256(&receipt.corpus.sha256, "corpus.sha256")?;
    validate_positive_u64(receipt.corpus.n_prompts, "corpus.n_prompts")?;
    if receipt.audit.is_some() {
        return Ok(());
    }
    validate_positive_u64(receipt.corpus.n_tokens_scored, "corpus.n_tokens_scored")
}

fn validate_quality_oracle(receipt: &QualityReceipt) -> Result<()> {
    validate_nonempty(&receipt.oracle.description, "oracle.description")?;
    validate_sha256(&receipt.oracle.artifact_sha256, "oracle.artifact_sha256")?;
    validate_engine_ref(
        &receipt.oracle.engine.name,
        &receipt.oracle.engine.git_commit,
        "oracle.engine",
    )?;
    validate_nonempty(&receipt.oracle.dtype, "oracle.dtype")
}

fn validate_quality_model(receipt: &QualityReceipt) -> Result<()> {
    validate_sha256(
        &receipt.subject.model_artifact.sha256,
        "subject.model_artifact.sha256",
    )?;
    validate_nonempty(
        &receipt.subject.model_artifact.path,
        "subject.model_artifact.path",
    )
}

fn validate_quality_subject(receipt: &QualityReceipt) -> Result<()> {
    validate_quality_logits(receipt)?;
    validate_engine_ref(
        &receipt.subject.engine.name,
        &receipt.subject.engine.git_commit,
        "subject.engine",
    )
}

fn validate_quality_logits(receipt: &QualityReceipt) -> Result<()> {
    if has_branch_quality(receipt) {
        return validate_audit_logits(receipt.subject.logits_artifact.as_ref());
    }
    if receipt.schema_version == 1 {
        return validate_v1_quality_logits(receipt.subject.logits_artifact.as_ref());
    }
    if let Some(artifact) = receipt.subject.logits_artifact.as_ref() {
        return validate_quality_logits_artifact(receipt.schema_version, artifact);
    }
    if receipt.schema_version == 2 && receipt.batch_invariance.is_none() {
        return Err(Error::validation(
            "subject.logits_artifact is required by quality schema v2",
        ));
    }
    if receipt.schema_version == 3
        || (receipt.schema_version >= 4 && receipt.batch_invariance.is_some())
    {
        return Ok(());
    }
    Err(Error::validation(format!(
        "quality schema version {} is not handled by this validator",
        receipt.schema_version
    )))
}

fn has_branch_quality(receipt: &QualityReceipt) -> bool {
    receipt.schema_version >= 5 && (receipt.audit.is_some() || receipt.branch_equivalence.is_some())
}

fn validate_audit_logits(artifact: Option<&ArtifactRef>) -> Result<()> {
    if let Some(artifact) = artifact {
        validate_quality_logits_artifact(QUALITY_AUDIT_SCHEMA_VERSION, artifact)?;
    }
    Ok(())
}

fn validate_v1_quality_logits(artifact: Option<&ArtifactRef>) -> Result<()> {
    if artifact.is_some() {
        return Err(Error::validation(
            "subject.logits_artifact is only valid in quality schema v2",
        ));
    }
    Ok(())
}

fn validate_quality_logits_artifact(schema_version: u32, artifact: &ArtifactRef) -> Result<()> {
    if schema_version < 2 {
        return Err(Error::validation(format!(
            "quality schema version {} is not handled by this validator",
            schema_version
        )));
    }
    validate_sha256(&artifact.sha256, "subject.logits_artifact.sha256")?;
    validate_nonempty(&artifact.path, "subject.logits_artifact.path")
}

fn validate_quality_metric_family(receipt: &QualityReceipt) -> Result<Option<&Metrics>> {
    match (
        &receipt.metrics,
        &receipt.batch_invariance,
        &receipt.branch_equivalence,
    ) {
        (Some(metrics), None, None) => Ok(Some(metrics)),
        (None, None, None) if receipt.audit.is_some() => Ok(None),
        (None, Some(metric), None) => {
            validate_batch_invariance(receipt, metric)?;
            Ok(None)
        }
        (None, None, Some(metric)) => {
            validate_branch_equivalence(receipt, metric)?;
            Ok(None)
        }
        _ => Err(Error::validation(
            "quality receipt must carry exactly one metric family",
        )),
    }
}

fn validate_batch_invariance(
    receipt: &QualityReceipt,
    metric: &BatchInvarianceMetric,
) -> Result<()> {
    if receipt.schema_version < 3 {
        return Err(Error::validation(
            "batch_invariance is only valid in quality schema v3 or later",
        ));
    }
    validate_batch_metadata(metric)?;
    validate_batch_dimensions(metric)?;
    validate_batch_sample_count(receipt, metric)
}

fn validate_batch_metadata(metric: &BatchInvarianceMetric) -> Result<()> {
    validate_nonempty(&metric.definition, "batch_invariance.definition")?;
    validate_nonempty(&metric.kv_cache, "batch_invariance.kv_cache")?;
    validate_positive_u64(metric.compared_floats, "batch_invariance.compared_floats")?;
    if metric.mismatching_floats > metric.compared_floats {
        return Err(Error::validation(
            "batch_invariance.mismatching_floats exceeds compared_floats",
        ));
    }
    Ok(())
}

fn validate_batch_dimensions(metric: &BatchInvarianceMetric) -> Result<()> {
    if metric.widths.is_empty() || metric.context_depths.is_empty() {
        return Err(Error::validation(
            "batch_invariance widths and context_depths must be nonempty",
        ));
    }
    for width in &metric.widths {
        validate_positive_u64(*width, "batch_invariance.widths")?;
    }
    for depth in &metric.context_depths {
        validate_positive_u64(*depth, "batch_invariance.context_depths")?;
    }
    Ok(())
}

fn validate_batch_sample_count(
    receipt: &QualityReceipt,
    metric: &BatchInvarianceMetric,
) -> Result<()> {
    if receipt.sample_count != metric.compared_floats {
        return Err(Error::validation(
            "sample_count must equal batch_invariance.compared_floats",
        ));
    }
    Ok(())
}

fn validate_quality_metrics(receipt: &QualityReceipt, metrics: &Metrics) -> Result<()> {
    validate_nonnegative(metrics.kld.mean, "metrics.kld.mean")?;
    validate_nonnegative(metrics.kld.p99, "metrics.kld.p99")?;
    validate_quality_kld(receipt.schema_version, metrics)?;
    let expected_definition = kld_definition(receipt.schema_version).ok_or_else(|| {
        Error::validation(format!(
            "quality schema version {} has no KLD definition",
            receipt.schema_version
        ))
    })?;
    if metrics.kld.definition != expected_definition {
        return Err(Error::validation(format!(
            "metrics.kld.definition does not match the definition for quality schema v{}",
            receipt.schema_version
        )));
    }
    validate_fraction(metrics.top1_agreement, "metrics.top1_agreement")?;
    if receipt.sample_count != receipt.corpus.n_tokens_scored {
        return Err(Error::validation(format!(
            "sample_count must equal corpus.n_tokens_scored, got {} and {}",
            receipt.sample_count, receipt.corpus.n_tokens_scored
        )));
    }
    if receipt.audit.is_some() {
        return Ok(());
    }
    validate_positive_u64(receipt.sample_count, "sample_count")
}

fn validate_quality_kld(schema_version: u32, metrics: &Metrics) -> Result<()> {
    match (schema_version, metrics.kld.p50, metrics.kld.max) {
        (1, None, None) => Ok(()),
        (1, _, _) => Err(Error::validation(
            "metrics.kld.p50 and metrics.kld.max are only valid in quality schema v2",
        )),
        (2..=QUALITY_SCHEMA_VERSION, Some(p50), Some(max)) => {
            validate_nonnegative(p50, "metrics.kld.p50")?;
            validate_nonnegative(max, "metrics.kld.max")?;
            if p50 > metrics.kld.p99 || metrics.kld.p99 > max {
                return Err(Error::validation(
                    "metrics KLD percentiles must satisfy p50 <= p99 <= max",
                ));
            }
            Ok(())
        }
        (2..=QUALITY_SCHEMA_VERSION, _, _) => Err(Error::validation(
            "metrics.kld.p50 and metrics.kld.max are required by quality schema v2",
        )),
        _ => Err(Error::validation(format!(
            "quality schema version {} is not handled by this validator",
            schema_version
        ))),
    }
}

fn percentile(sorted: &[f64], percentile: f64) -> f64 {
    let rank = percentile * (sorted.len() - 1) as f64;
    let lower = rank.floor() as usize;
    let upper = rank.ceil() as usize;
    let fraction = rank - lower as f64;
    sorted[lower] + (sorted[upper] - sorted[lower]) * fraction
}

pub(crate) fn validate_v4(value: Uuid, field: &str) -> Result<()> {
    if value.get_version() != Some(Version::Random) {
        return Err(Error::validation(format!("{field} must be a UUID v4")));
    }
    Ok(())
}

pub(crate) fn validate_nonempty(value: &str, field: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(Error::validation(format!("{field} must not be empty")));
    }
    Ok(())
}

pub(crate) fn validate_sha256(value: &str, field: &str) -> Result<()> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(Error::validation(format!(
            "{field} must be a lowercase SHA-256 digest"
        )));
    }
    Ok(())
}

fn validate_nonnegative(value: f64, field: &str) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(Error::validation(format!(
            "{field} must be finite and nonnegative"
        )));
    }
    Ok(())
}

fn validate_fraction(value: f64, field: &str) -> Result<()> {
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(Error::validation(format!(
            "{field} must be between zero and one"
        )));
    }
    Ok(())
}

pub(crate) fn validate_positive_u64(value: u64, field: &str) -> Result<()> {
    if value == 0 {
        return Err(Error::validation(format!(
            "{field} must be greater than zero"
        )));
    }
    Ok(())
}

pub(crate) fn validate_derived(stored: f64, expected: f64, field: &str) -> Result<()> {
    if !stored.is_finite() || relative_error(stored, expected) > RELATIVE_TOLERANCE {
        return Err(Error::validation(format!(
            "{field} differs from its recomputed value: stored {stored}, expected {expected}"
        )));
    }
    Ok(())
}

fn relative_error(stored: f64, expected: f64) -> f64 {
    if expected == 0.0 {
        stored.abs()
    } else {
        (stored - expected).abs() / expected.abs()
    }
}

pub(crate) fn validate_engine_ref(name: &str, git_commit: &str, field: &str) -> Result<()> {
    validate_nonempty(name, &format!("{field}.name"))?;
    validate_nonempty(git_commit, &format!("{field}.git_commit"))
}

fn validate_full_commit(value: &str, field: &str) -> Result<()> {
    if value.len() != 40 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Error::validation(format!(
            "{field} must be a 40-character hexadecimal hash"
        )));
    }
    Ok(())
}

/// Returns the KLD definition one quality schema version requires.
///
/// Every version shares one definition today. A version that redefines KLD
/// adds an arm here rather than changing `KLD_DEFINITION`. Receipts written
/// under the old definition keep validating.
const fn kld_definition(schema_version: u32) -> Option<&'static str> {
    match schema_version {
        1..=QUALITY_SCHEMA_VERSION => Some(KLD_DEFINITION),
        _ => None,
    }
}

fn validate_quality_audit(receipt: &QualityReceipt) -> Result<()> {
    let Some(audit) = &receipt.audit else {
        return Ok(());
    };
    validate_audit_schema(receipt)?;
    validate_audit_identity(audit)?;
    validate_audit_positions(receipt.schema_version, audit, receipt.sample_count)?;
    validate_audit_digests(audit)?;
    validate_audit_outcome(audit, receipt.metrics.as_ref())?;
    validate_nonnegative(audit.wall_time_ms, "audit.wall_time_ms")?;
    if let Telemetry::Measured { value } = audit.gpu_time_ms {
        validate_nonnegative(value, "audit.gpu_time_ms")?;
    }
    Ok(())
}

fn validate_audit_schema(receipt: &QualityReceipt) -> Result<()> {
    if !matches!(receipt.schema_version, 5 | QUALITY_AUDIT_SCHEMA_VERSION) {
        return Err(Error::validation("audit requires quality schema v5 or v6"));
    }
    if receipt.batch_invariance.is_some() || receipt.branch_equivalence.is_some() {
        return Err(Error::validation(
            "audit cannot carry batch_invariance or branch_equivalence",
        ));
    }
    Ok(())
}

fn validate_audit_identity(audit: &AuditRecord) -> Result<()> {
    match (audit.kind, audit.reference) {
        (
            AuditKind::ServedOutput,
            AuditReference::ServedDigests | AuditReference::Sequential | AuditReference::Oracle,
        )
        | (AuditKind::Replay, AuditReference::Sequential | AuditReference::Oracle) => {}
        _ => return Err(Error::validation("audit reference differs from its kind")),
    }
    validate_sha256(
        &audit.branch.response_claim_sha256,
        "audit.branch.response_claim_sha256",
    )?;
    validate_sha256(
        &audit.branch.transcript_sha256,
        "audit.branch.transcript_sha256",
    )?;
    if let Some(digest) = &audit.branch.execution_record_sha256 {
        validate_sha256(digest, "audit.branch.execution_record_sha256")?;
    }
    validate_nonempty(&audit.branch.session_id, "audit.branch.session_id")?;
    if let AuditThreshold::KldNats { value } = audit.threshold {
        validate_nonnegative(value, "audit.threshold.value")?;
    }
    Ok(())
}

fn validate_audit_positions(
    schema_version: u32,
    audit: &AuditRecord,
    sample_count: u64,
) -> Result<()> {
    if audit.scored_positions.checked_add(audit.unscored_positions) != Some(audit.scope.positions) {
        return Err(Error::validation(
            "audit scope differs from scored and unscored positions",
        ));
    }
    if audit.scored_positions != sample_count
        || u64::try_from(audit.per_position_kld_nats.len()).ok() != Some(audit.scored_positions)
    {
        return Err(Error::validation(
            "audit KLD count, scored_positions, and sample_count differ",
        ));
    }
    audit
        .scope
        .first_position
        .checked_add(audit.scope.positions)
        .ok_or_else(|| Error::validation("audit scope end exceeds u64"))?;
    validate_audit_coverage(audit, schema_version)?;
    for &value in &audit.per_position_kld_nats {
        validate_nonnegative(value, "audit.per_position_kld_nats")?;
    }
    validate_audit_disagreements(audit)
}

fn validate_audit_coverage(audit: &AuditRecord, schema_version: u32) -> Result<()> {
    if schema_version >= QUALITY_AUDIT_SCHEMA_VERSION {
        return validate_audit_generated_positions(audit);
    }
    if audit.total_generated_positions.is_some() || audit.out_of_scope_positions.is_some() {
        return Err(Error::validation(
            "total generated and out-of-scope positions require quality schema v6",
        ));
    }
    Ok(())
}

fn validate_audit_generated_positions(audit: &AuditRecord) -> Result<()> {
    let total = audit
        .total_generated_positions
        .ok_or_else(|| Error::validation("quality schema v6 requires total generated positions"))?;
    let out_of_scope = audit
        .out_of_scope_positions
        .ok_or_else(|| Error::validation("quality schema v6 requires out-of-scope positions"))?;
    if audit.scope.positions > total || out_of_scope != total - audit.scope.positions {
        return Err(Error::validation(
            "audit total and out-of-scope positions differ",
        ));
    }
    Ok(())
}

fn validate_audit_disagreements(audit: &AuditRecord) -> Result<()> {
    let end = audit.scope.first_position + audit.scored_positions;
    let range = audit.scope.first_position..end;
    if audit
        .top1_disagreement_positions
        .iter()
        .any(|p| !range.contains(p))
    {
        return Err(Error::validation(
            "audit top1 disagreement is outside scored positions",
        ));
    }
    if audit
        .top1_disagreement_positions
        .windows(2)
        .any(|pair| pair[0] >= pair[1])
    {
        return Err(Error::validation(
            "audit top1 disagreements must be strictly ascending",
        ));
    }
    Ok(())
}

fn validate_audit_digests(audit: &AuditRecord) -> Result<()> {
    crate::validate_sampler_definition(&audit.sampling_check.sampler_definition)?;
    let digests = &audit.digests;
    if digests.matched.checked_add(digests.mismatched) != Some(digests.compared) {
        return Err(Error::validation("audit digest counts differ"));
    }
    if digests.first_mismatch_position.is_some() != (digests.mismatched > 0) {
        return Err(Error::validation(
            "audit first mismatch differs from mismatch count",
        ));
    }
    if audit.sampling_check.mismatched > audit.sampling_check.checked
        || audit.sampling_check.checked > digests.matched
    {
        return Err(Error::validation(
            "audit sampling counts exceed checked or matched rows",
        ));
    }
    Ok(())
}

fn validate_audit_outcome(audit: &AuditRecord, metrics: Option<&Metrics>) -> Result<()> {
    if audit.outcome == AuditOutcome::DigestMismatchBeforeScoring {
        return validate_audit_zero_coverage(audit, metrics);
    }
    if audit.scored_positions > 0 {
        let metrics = metrics.ok_or_else(|| Error::validation("scored audit requires metrics"))?;
        validate_audit_metrics(audit, metrics)?;
    }
    validate_audit_crossing(audit)
}

fn validate_audit_zero_coverage(audit: &AuditRecord, metrics: Option<&Metrics>) -> Result<()> {
    if audit.scored_positions != 0 || audit.digests.mismatched == 0 {
        return Err(Error::validation(
            "digest mismatch before scoring requires zero coverage and a mismatch",
        ));
    }
    if metrics.is_some() || audit.first_crossing_position.is_some() {
        return Err(Error::validation(
            "digest mismatch before scoring forbids metrics and crossing",
        ));
    }
    Ok(())
}

fn validate_audit_metrics(audit: &AuditRecord, metrics: &Metrics) -> Result<()> {
    let mut sorted = audit.per_position_kld_nats.clone();
    sorted.sort_by(f64::total_cmp);
    validate_quality_row_aggregate(&sorted, metrics)?;
    let agreement =
        1.0 - audit.top1_disagreement_positions.len() as f64 / audit.scored_positions as f64;
    validate_derived(
        metrics.top1_agreement,
        agreement,
        "audit metrics.top1_agreement",
    )
}

fn validate_audit_crossing(audit: &AuditRecord) -> Result<()> {
    let expected = match audit.threshold {
        AuditThreshold::FirstTop1Disagreement => audit.top1_disagreement_positions.first().copied(),
        AuditThreshold::KldNats { value } => audit
            .per_position_kld_nats
            .iter()
            .position(|&kld| kld > value)
            .map(|offset| audit.scope.first_position + offset as u64),
    };
    if audit.first_crossing_position != expected {
        return Err(Error::validation(
            "audit first crossing differs from threshold result",
        ));
    }
    let outcome = if expected.is_some() {
        AuditOutcome::ThresholdCrossed
    } else {
        AuditOutcome::NoCrossing
    };
    if audit.outcome != outcome {
        return Err(Error::validation(
            "audit outcome differs from first crossing",
        ));
    }
    Ok(())
}

fn validate_branch_equivalence(
    receipt: &QualityReceipt,
    metric: &crate::BranchEquivalenceMetric,
) -> Result<()> {
    if receipt.schema_version < 5 {
        return Err(Error::validation(
            "branch_equivalence requires quality schema v5 or later",
        ));
    }
    if metric.definition != crate::BRANCH_EQUIVALENCE_DEFINITION
        || metric.digest_definition != crate::LOGIT_DIGEST_DEFINITION
    {
        return Err(Error::validation("branch_equivalence definition differs"));
    }
    crate::validate_sampler_definition(&metric.sampler_definition)?;
    validate_branch_dimensions(metric)?;
    validate_branch_mismatches(metric)?;
    if receipt.sample_count != metric.compared_rows
        || receipt.corpus.n_tokens_scored != metric.compared_rows
    {
        return Err(Error::validation(
            "branch_equivalence sample_count and corpus count must equal compared_rows",
        ));
    }
    Ok(())
}

fn validate_branch_dimensions(metric: &crate::BranchEquivalenceMetric) -> Result<()> {
    if metric.branches < 2 {
        return Err(Error::validation(
            "branch_equivalence requires at least two branches",
        ));
    }
    validate_positive_u64(metric.context_tokens, "branch_equivalence.context_tokens")?;
    validate_positive_u64(metric.decode_tokens, "branch_equivalence.decode_tokens")?;
    if metric.branches.checked_mul(metric.decode_tokens) != Some(metric.compared_rows) {
        return Err(Error::validation(
            "branch_equivalence compared_rows differs from branches * decode_tokens",
        ));
    }
    Ok(())
}

fn validate_branch_mismatches(metric: &crate::BranchEquivalenceMetric) -> Result<()> {
    if metric.mismatching_rows > metric.compared_rows
        || metric.token_mismatches > metric.compared_rows
    {
        return Err(Error::validation(
            "branch_equivalence mismatches exceed compared_rows",
        ));
    }
    let mismatched = metric.mismatching_rows != 0 || metric.token_mismatches != 0;
    if metric.first_mismatch.is_some() != mismatched {
        return Err(Error::validation(
            "branch_equivalence first_mismatch differs from mismatch counts",
        ));
    }
    if let Some(row) = &metric.first_mismatch {
        if row.branch >= metric.branches || row.step >= metric.decode_tokens {
            return Err(Error::validation(
                "branch_equivalence first_mismatch is out of range",
            ));
        }
    }
    Ok(())
}
