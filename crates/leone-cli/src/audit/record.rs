use super::*;

pub(super) fn audit_record(inputs: &AuditInputs) -> AuditRecord {
    let claim = &inputs.response.claim;
    AuditRecord {
        kind: inputs.config.kind,
        outcome: AuditOutcome::NoCrossing,
        branch: AuditBranch {
            response_receipt_id: claim.receipt_id,
            response_claim_sha256: sha256_bytes(
                &serde_json::to_vec(claim).expect("validated response claim"),
            ),
            transcript_sha256: claim.transcript_sha256.clone(),
            execution_record_sha256: claim
                .audit
                .as_ref()
                .map(|binding| binding.execution_record_sha256.clone()),
            session_id: claim.session.session_id.clone(),
            choice: claim.branch_group.as_ref().map(|group| group.choice),
        },
        scope: AuditScope {
            first_position: inputs.prompt as u64,
            positions: inputs.positions as u64,
        },
        reference: match inputs.config.reference {
            ReferenceSource::Sequential => AuditReference::Sequential,
            ReferenceSource::Oracle { .. } => AuditReference::Oracle,
        },
        threshold: inputs.config.threshold.clone(),
        first_crossing_position: None,
        digests: DigestComparison {
            compared: 0,
            matched: 0,
            mismatched: 0,
            first_mismatch_position: None,
        },
        sampling_check: SamplingCheck {
            sampler_definition: SAMPLER_DEFINITION.into(),
            checked: 0,
            mismatched: 0,
        },
        scored_positions: 0,
        unscored_positions: inputs.positions as u64,
        per_position_kld_nats: Vec::new(),
        top1_disagreement_positions: Vec::new(),
        wall_time_ms: 0.0,
        gpu_time_ms: Telemetry::Unavailable {
            reason: "Runtime replay does not expose per-job GPU timing".into(),
        },
        total_generated_positions: Some(claim.generated_tokens),
        out_of_scope_positions: Some(claim.generated_tokens - inputs.positions as u64),
    }
}

pub(super) fn quality_receipt(
    inputs: AuditInputs,
    audit: AuditRecord,
    execution: QualityExecution,
) -> Result<QualityReceipt> {
    let engine = EngineRef {
        name: "leone".into(),
        git_commit: execution.source_commit.clone(),
    };
    let oracle = match inputs.oracle {
        Some(oracle) => oracle.metadata,
        None => Oracle {
            description: format!(
                "Sequential replay of the same model with {} KV",
                crate::kv_dtype_name(inputs.config.kv)
            ),
            artifact_sha256: inputs.model.sha256.clone(),
            engine: engine.clone(),
            dtype: "f32".into(),
        },
    };
    Ok(QualityReceipt {
        schema_version: QUALITY_AUDIT_SCHEMA_VERSION,
        receipt_id: uuid::Uuid::new_v4(),
        created_utc: jiff::Timestamp::now(),
        corpus: Corpus {
            name: "transcript".into(),
            sha256: inputs.response.claim.transcript_sha256,
            n_prompts: 1,
            n_tokens_scored: audit.scored_positions,
        },
        oracle,
        subject: Subject {
            model_artifact: inputs.model,
            logits_artifact: None,
            engine,
        },
        execution: Some(execution),
        metrics: metrics(&audit),
        sample_count: audit.scored_positions,
        audit: Some(audit),
        batch_invariance: None,
        branch_equivalence: None,
        row_selection: None,
    })
}

fn metrics(audit: &AuditRecord) -> Option<Metrics> {
    let mut sorted = audit.per_position_kld_nats.clone();
    #[cfg(test)]
    observe_metric_storage(audit, sorted.capacity());
    if sorted.is_empty() {
        return None;
    }
    // In-place sorting keeps finalization scratch limited to the KLD copy.
    sorted.sort_unstable_by(f64::total_cmp);
    Some(Metrics {
        kld: KldMetric {
            mean: sorted.iter().sum::<f64>() / sorted.len() as f64,
            p50: Some(crate::quality::percentile(&sorted, 0.5)),
            p99: crate::quality::percentile(&sorted, 0.99),
            max: sorted.last().copied(),
            definition: KLD_DEFINITION.into(),
        },
        top1_agreement: 1.0
            - audit.top1_disagreement_positions.len() as f64 / audit.scored_positions as f64,
    })
}

#[cfg(test)]
thread_local! {
    pub(super) static METRIC_STORAGE_PEAK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn observe_metric_storage(audit: &AuditRecord, scratch_capacity: usize) {
    let bytes = (audit.per_position_kld_nats.capacity() + scratch_capacity)
        * std::mem::size_of::<f64>()
        + audit.top1_disagreement_positions.capacity() * std::mem::size_of::<u64>();
    METRIC_STORAGE_PEAK.set(METRIC_STORAGE_PEAK.get().max(bytes));
}
