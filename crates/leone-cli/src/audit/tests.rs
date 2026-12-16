use super::*;
use leone::digest::logit_digest_sha256_tree;
use leone::{CpuBackend, GenerateOptions};
use std::io::Write;

fn hex_digest(row: &[f32]) -> String {
    logit_digest_sha256_tree(row)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[test]
fn constrained_hybrid_replay_uses_host_digest() {
    let model = crate::logit_digest::fixture::hybrid_model(None);
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let mut session = GenerationSession::new();
    let prompt = [1, 7, 3, 9];
    let options = GenerateOptions {
        decode_execution: leone::DecodeExecution::Eager,
        ..GenerateOptions::greedy(1)
    };
    runtime
        .generate_session_tokens(&mut session, &prompt, options.clone(), |_| Ok(()), || false)
        .unwrap();
    assert!(runtime.retained_session_ready(&session, &prompt, &options));
    let mut row = vec![0.0; runtime.vocab_size()];
    runtime.read_session_logits(&session, &mut row).unwrap();
    let actual = super::hex_digest(
        &mut runtime,
        &mut session,
        &prompt,
        &row,
        options.kv_cache_dtype,
        true,
    )
    .unwrap();
    assert_eq!(actual, hex_digest(&row));
    assert!(session.logit_digests().is_empty());
}

pub(crate) fn fixture() -> tempfile::NamedTempFile {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&crate::server::cpu_fixture_support::bytes())
        .unwrap();
    file
}

/// Builds a greedy served transcript whose tokens are the argmax of each replayed row.
pub(crate) fn transcript(runtime: &mut Runtime<CpuBackend>) -> AuditTranscript {
    let mut record: AuditTranscript = serde_json::from_slice(include_bytes!(
        "../../../leone-receipt/tests/fixtures/audit-transcript-v1.json"
    ))
    .unwrap();
    record.prompt_tokens = vec![1, 2, 3];
    record.execution_record.backend = "cpu".into();
    record.execution_record.kv_dtype = "f16".into();
    record.execution_record.prefill.chunks = vec![3];
    record.execution_record.sampler.temperature = None;
    record.execution_record.controller.mirostat_mu = None;
    let mut session = GenerationSession::new();
    let mut tokens = record.prompt_tokens.clone();
    let mut row = vec![0.0; runtime.vocab_size()];
    record.logit_digests.clear();
    record.generated_tokens.clear();
    for _ in 0..3 {
        prefill(runtime, &mut session, &tokens, tokens.len());
        runtime.read_session_logits(&session, &mut row).unwrap();
        record.logit_digests.push(hex_digest(&row));
        let token = crate::quality::argmax(&row).unwrap() as u32;
        record.generated_tokens.push(token);
        tokens.push(token);
    }
    record.response.claim.model_sha256 = sha256_file(runtime.model().path()).unwrap();
    bind_tokens(&mut record);
    record
}

/// Rebinds the signed claim to the record's prompt and generated tokens.
fn bind_tokens(record: &mut AuditTranscript) {
    let tokens: Vec<u32> = record
        .prompt_tokens
        .iter()
        .chain(&record.generated_tokens)
        .copied()
        .collect();
    let claim = &mut record.response.claim;
    claim.prompt_tokens = record.prompt_tokens.len() as u64;
    claim.generated_tokens = record.generated_tokens.len() as u64;
    claim.session.reused_tokens = 0;
    claim.prompt_tokens_sha256 = token_stream_sha256(&record.prompt_tokens);
    claim.response_tokens_sha256 = token_stream_sha256(&record.generated_tokens);
    claim.transcript_sha256 = token_stream_sha256(&tokens);
    resign(record);
}

fn resign(record: &mut AuditTranscript) {
    let bytes: Vec<[u8; 32]> = record
        .logit_digests
        .iter()
        .map(|value| {
            std::array::from_fn(|i| u8::from_str_radix(&value[i * 2..i * 2 + 2], 16).unwrap())
        })
        .collect();
    record.response.claim.audit =
        Some(AuditBinding::from_digests(&bytes, &record.execution_record).unwrap());
    record.response = ResponseReceipt::sign(
        record.response.claim.clone(),
        &ed25519_dalek::SigningKey::from_bytes(&[0; 32]),
    )
    .unwrap();
    record.validate().unwrap();
}

fn prefill(
    runtime: &mut Runtime<CpuBackend>,
    session: &mut GenerationSession<CpuBackend>,
    tokens: &[u32],
    chunk: usize,
) {
    let mut options = GenerateOptions::greedy(1);
    options.prefill_chunk_tokens = chunk;
    let mut pending = runtime.begin_prefill(session, tokens, options).unwrap();
    loop {
        match runtime
            .advance_prefill(pending, std::num::NonZeroUsize::new(chunk).unwrap(), || {
                false
            })
            .unwrap()
        {
            leone::PrefillProgress::Pending(next) => pending = next,
            leone::PrefillProgress::Ready(ready) => {
                runtime.finish_prefill(ready, session).unwrap();
                break;
            }
            _ => panic!("unexpected cancellation"),
        }
    }
}

fn inputs(
    runtime: &Runtime<CpuBackend>,
    record: &AuditTranscript,
    config: AuditConfig,
) -> Result<AuditInputs> {
    AuditInputs::bind(
        record.response.clone(),
        None,
        Some(record.clone()),
        crate::quality::public_model_artifact(runtime.model().path())?,
        config,
    )
}

fn complete(runtime: &mut Runtime<CpuBackend>, inputs: AuditInputs) -> QualityReceipt {
    let mut job = AuditJob::new(inputs);
    while !job.step(runtime, 1).unwrap().done {}
    let mut receipt = job.finish().unwrap();
    // Fixture validation uses synthetic provenance independently of the local build state.
    receipt.execution.as_mut().unwrap().source_tree_dirty = false;
    QualityReceipt::from_json(&receipt.to_json().unwrap()).unwrap()
}

#[test]
fn served_rows_match_and_cpu_sequential_kld_is_zero() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let record = transcript(&mut runtime);
    let bound = inputs(&runtime, &record, AuditConfig::served()).unwrap();
    let receipt = complete(&mut runtime, bound);
    let audit = receipt.audit.unwrap();
    assert_eq!(audit.outcome, AuditOutcome::NoCrossing);
    assert_eq!(audit.digests.matched, 3);
    assert_eq!(audit.digests.compared, 3);
    assert_eq!(audit.sampling_check.checked, 3);
    assert_eq!(audit.sampling_check.mismatched, 0);
    assert_eq!(audit.per_position_kld_nats, vec![0.0; 3]);
    assert_eq!(audit.total_generated_positions, Some(3));
    assert_eq!(audit.out_of_scope_positions, Some(0));
    assert!(audit.wall_time_ms >= 0.0);
    assert!(matches!(
        &audit.gpu_time_ms,
        Telemetry::Unavailable { reason }
            if reason == "Runtime replay does not expose per-job GPU timing"
    ));
}

#[test]
fn served_token_that_the_sampler_did_not_select_is_a_sampling_mismatch() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let mut record = transcript(&mut runtime);
    let last = record.generated_tokens.len() - 1;
    record.generated_tokens[last] =
        (record.generated_tokens[last] + 1) % runtime.vocab_size() as u32;
    bind_tokens(&mut record);
    let bound = inputs(&runtime, &record, AuditConfig::served()).unwrap();
    let audit = complete(&mut runtime, bound).audit.unwrap();
    assert_eq!(audit.digests.matched, 3);
    assert_eq!(audit.sampling_check.checked, 3);
    assert_eq!(audit.sampling_check.mismatched, 1);
}

#[test]
fn unknown_output_constraint_leaves_sampling_unchecked() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let mut record = transcript(&mut runtime);
    record.execution_record.sampler.output_constraint = Some("unknown".into());
    resign(&mut record);
    let bound = inputs(&runtime, &record, AuditConfig::served()).unwrap();
    let audit = complete(&mut runtime, bound).audit.unwrap();
    assert_eq!(audit.digests.matched, 3);
    assert_eq!(audit.sampling_check.checked, 0);
}

#[test]
fn json_replay_checks_legal_tokens_without_masking_the_raw_rows() {
    let mut pieces = vec!["a".to_owned(); 256];
    pieces[11] = "{".to_owned();
    pieces[15] = "}".to_owned();
    pieces[37] = "Ġ".to_owned();
    let mut model = tempfile::NamedTempFile::new().unwrap();
    model
        .write_all(&crate::server::cpu_fixture_support::bytes_with_tokens(
            &pieces,
        ))
        .unwrap();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let mut record = transcript(&mut runtime);
    assert_eq!(record.generated_tokens, [0, 0, 0]);
    // All logits tie. The first legal IDs spell an object and a space.
    record.generated_tokens = vec![11, 15, 37];
    record.execution_record.sampler.output_constraint = Some("json-object".into());
    record.execution_record.decode[0].steps = 3;
    bind_tokens(&mut record);
    let verify = |runtime: &mut Runtime<_>, record: &AuditTranscript| {
        let bound = inputs(runtime, record, AuditConfig::served())?;
        check::run(runtime, bound, std::iter::empty())
    };
    verify(&mut runtime, &record).unwrap();
    let score = |runtime: &mut Runtime<_>, record: &AuditTranscript, count| {
        let mut config = AuditConfig::served();
        config.positions = AuditPositions::AtMost(count);
        let bound = inputs(runtime, record, config).unwrap();
        complete(runtime, bound).audit.unwrap()
    };
    let partial = score(&mut runtime, &record, 1);
    assert_eq!(partial.sampling_check.checked, 1);
    assert_eq!(partial.sampling_check.mismatched, 0);

    // A space after the opening brace is legal but loses to the closing brace.
    record.generated_tokens[1] = 37;
    bind_tokens(&mut record);
    let error = verify(&mut runtime, &record).unwrap_err().to_string();
    assert!(
        error.contains("step 1") && error.contains("token 37"),
        "{error}"
    );
    let audit = score(&mut runtime, &record, 3);
    assert_eq!(audit.digests.matched, 3);
    assert_eq!(audit.sampling_check.checked, 2);
    assert_eq!(audit.sampling_check.mismatched, 1);
    assert_eq!(audit.per_position_kld_nats, vec![0.0; 3]);

    record.logit_digests[1] = "00".repeat(32);
    resign(&mut record);
    let audit = score(&mut runtime, &record, 3);
    assert_eq!(audit.digests.matched, 2);
    assert_eq!(audit.sampling_check.checked, 1);
    assert_eq!(audit.sampling_check.mismatched, 0);
}

#[test]
fn tampered_digest_fails_binding_and_signed_mismatch_is_counted() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let mut record = transcript(&mut runtime);
    record.logit_digests[1] = "00".repeat(32);
    assert!(inputs(&runtime, &record, AuditConfig::served()).is_err());
    resign(&mut record);
    let bound = inputs(&runtime, &record, AuditConfig::served()).unwrap();
    let audit = complete(&mut runtime, bound).audit.unwrap();
    assert_eq!(audit.digests.first_mismatch_position, Some(4));
    assert_eq!(audit.digests.mismatched, 1);
    assert_eq!(audit.digests.compared, 3);
}

#[test]
fn replay_tokens_have_metrics_without_digest_checks() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let record = transcript(&mut runtime);
    let tokens = record
        .prompt_tokens
        .iter()
        .chain(&record.generated_tokens)
        .copied()
        .collect();
    let mut config = AuditConfig::served();
    config.kind = AuditKind::Replay;
    let bound = AuditInputs::bind(
        record.response,
        Some(tokens),
        None,
        crate::quality::public_model_artifact(model.path()).unwrap(),
        config,
    )
    .unwrap();
    let audit = complete(&mut runtime, bound).audit.unwrap();
    assert_eq!(audit.digests.compared, 0);
    assert_eq!(audit.sampling_check.checked, 0);
    assert_eq!(audit.scored_positions, 3);
}

#[test]
fn partial_oracle_scores_only_covered_positions_and_crosses_threshold() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let record = transcript(&mut runtime);
    let directory = tempfile::tempdir().unwrap();
    let logits = directory.path().join("oracle.f32");
    let tokens = directory.path().join("oracle.tokens");
    let metadata = oracle_metadata(directory.path());
    let mut bytes = Vec::new();
    for _ in 0..3 {
        for token in 0..runtime.vocab_size() {
            bytes.extend_from_slice(&(if token == 0 { 20.0_f32 } else { -20.0_f32 }).to_le_bytes());
        }
    }
    std::fs::write(&logits, bytes).unwrap();
    std::fs::write(
        &tokens,
        record.prompt_tokens[..]
            .iter()
            .chain(&record.generated_tokens[..1])
            .flat_map(|t| t.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut config = AuditConfig::served();
    config.reference = ReferenceSource::Oracle {
        logits,
        tokens,
        metadata,
    };
    config.threshold = AuditThreshold::KldNats { value: 1e-12 };
    let bound = inputs(&runtime, &record, config).unwrap();
    let audit = complete(&mut runtime, bound).audit.unwrap();
    assert_eq!(audit.scored_positions, 1);
    assert_eq!(audit.unscored_positions, 2);
    assert_eq!(audit.outcome, AuditOutcome::ThresholdCrossed);
    assert_eq!(audit.first_crossing_position, Some(3));
}

#[test]
fn replay_digest_matches_receipt_digest() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let mut session = GenerationSession::new();
    prefill(&mut runtime, &mut session, &[1, 2, 3], 3);
    let mut row = vec![0.0; runtime.vocab_size()];
    runtime.read_session_logits(&session, &mut row).unwrap();
    assert_eq!(
        leone::backend::fallback::logit_digest(&row),
        logit_digest_sha256_tree(&row)
    );
}

#[test]
fn cli_tokens_file_binds_and_bounds_replay_coverage() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let record = transcript(&mut runtime);
    let root = tempfile::tempdir().unwrap();
    let response = root.path().join("response.json");
    let tokens = root.path().join("tokens.json");
    std::fs::write(&response, record.response.to_json().unwrap()).unwrap();
    let transcript: Vec<u32> = record
        .prompt_tokens
        .iter()
        .chain(&record.generated_tokens)
        .copied()
        .collect();
    std::fs::write(&tokens, serde_json::to_vec(&transcript).unwrap()).unwrap();
    let arguments = vec![
        "-m".into(),
        model.path().display().to_string(),
        "--receipt".into(),
        response.display().to_string(),
        "--tokens".into(),
        tokens.display().to_string(),
        "--kind".into(),
        "replay".into(),
        "--backend".into(),
        "cpu".into(),
        "--positions".into(),
        "2".into(),
    ];
    let bound = args::parse(&arguments).unwrap().bind().unwrap();
    let audit = complete(&mut runtime, bound).audit.unwrap();
    assert_eq!(
        audit.scope,
        AuditScope {
            first_position: 3,
            positions: 2
        }
    );
    assert_eq!(audit.scored_positions, 2);
    assert_eq!(audit.total_generated_positions, Some(3));
    assert_eq!(audit.out_of_scope_positions, Some(1));
    assert!(audit.wall_time_ms >= 0.0);
    assert_eq!(audit.digests.compared, 0);
}

#[test]
fn each_binding_failure_names_its_input() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let record = transcript(&mut runtime);
    let mut tampered = record.clone();
    tampered.prompt_tokens[0] += 1;
    assert!(inputs(&runtime, &tampered, AuditConfig::served())
        .err()
        .unwrap()
        .to_string()
        .contains("prompt_tokens_sha256"));
    let mut tampered = record.clone();
    tampered.execution_record.seed += 1;
    assert!(inputs(&runtime, &tampered, AuditConfig::served())
        .err()
        .unwrap()
        .to_string()
        .contains("execution_record_sha256"));
    let wrong_model = ArtifactRef {
        path: "different.gguf".into(),
        sha256: "00".repeat(32),
    };
    let error = AuditInputs::bind(
        record.response.clone(),
        None,
        Some(record),
        wrong_model,
        AuditConfig::served(),
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("model_sha256"));
}

#[test]
fn reused_prompt_chunks_and_retained_parent_replay_identically() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let mut record = transcript(&mut runtime);
    record.response.claim.session.reused_tokens = 1;
    record.execution_record.prefill.chunks = vec![1, 1];
    resign(&mut record);
    let bound = inputs(&runtime, &record, AuditConfig::served()).unwrap();
    let expected = complete(&mut runtime, bound).audit.unwrap();
    let mut parent = GenerationSession::new();
    prefill(&mut runtime, &mut parent, &record.prompt_tokens, 1);
    let mut job = AuditJob::new(inputs(&runtime, &record, AuditConfig::served()).unwrap());
    job.retain_parent(&mut runtime, &parent).unwrap();
    while !job.step(&mut runtime, 1).unwrap().done {}
    let actual = job.finish().unwrap().audit.unwrap();
    assert_eq!(actual.digests, expected.digests);
    assert_eq!(actual.per_position_kld_nats, expected.per_position_kld_nats);
    assert_eq!(parent.evaluated_tokens(), record.prompt_tokens);
}

#[test]
fn branch_replay_binds_the_inherited_prefill_count() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let mut record = transcript(&mut runtime);
    let prompt = record.prompt_tokens.len() as u64;
    record.response.claim.session.reused_tokens = prompt;
    record.response.claim.branch_group = Some(BranchGroupBinding {
        group_id: "group".into(),
        parent_session: "parent".into(),
        choice: 0,
        choices: 2,
    });
    record
        .response
        .claim
        .prefill
        .as_mut()
        .unwrap()
        .computed_tokens = prompt;
    resign(&mut record);
    let bound = inputs(&runtime, &record, AuditConfig::served()).unwrap();
    assert_eq!(
        complete(&mut runtime, bound).audit.unwrap().digests.matched,
        3
    );
    record
        .response
        .claim
        .prefill
        .as_mut()
        .unwrap()
        .computed_tokens -= 1;
    resign(&mut record);
    let error = inputs(&runtime, &record, AuditConfig::served())
        .err()
        .unwrap();
    assert!(error.to_string().contains("prefill chunks binding"));
}

fn oracle_metadata(root: &std::path::Path) -> std::path::PathBuf {
    let metadata = root.join("oracle.json");
    std::fs::write(
        &metadata,
        br#"{"description":"test oracle","engine":{"name":"test","git_commit":"test"},"dtype":"f32"}"#,
    )
    .unwrap();
    metadata
}

fn empty_oracle(root: &std::path::Path) -> ReferenceSource {
    let logits = root.join("empty.f32");
    let tokens = root.join("empty.tokens");
    let metadata = oracle_metadata(root);
    std::fs::write(&logits, []).unwrap();
    std::fs::write(&tokens, 1_u32.to_le_bytes()).unwrap();
    ReferenceSource::Oracle {
        logits,
        tokens,
        metadata,
    }
}

#[test]
fn empty_oracle_coverage_reports_mismatch_without_metrics() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let mut record = transcript(&mut runtime);
    record.logit_digests[0] = "00".repeat(32);
    resign(&mut record);
    let root = tempfile::tempdir().unwrap();
    let mut config = AuditConfig::served();
    config.reference = empty_oracle(root.path());
    let bound = inputs(&runtime, &record, config).unwrap();
    let receipt = complete(&mut runtime, bound);
    assert!(receipt.metrics.is_none());
    let audit = receipt.audit.unwrap();
    assert_eq!(audit.outcome, AuditOutcome::DigestMismatchBeforeScoring);
    assert_eq!(audit.unscored_positions, 3);
    assert_eq!(audit.digests.first_mismatch_position, Some(3));
}

#[test]
fn zero_position_limit_does_not_evaluate_the_prompt() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let record = transcript(&mut runtime);
    let mut config = AuditConfig::served();
    config.positions = AuditPositions::AtMost(0);
    let bound = inputs(&runtime, &record, config).unwrap();
    let receipt = complete(&mut runtime, bound);
    assert!(receipt.metrics.is_none());
    let audit = receipt.audit.unwrap();
    assert_eq!(audit.scope.positions, 0);
    assert_eq!(audit.total_generated_positions, Some(3));
    assert_eq!(audit.out_of_scope_positions, Some(3));
    assert!(audit.wall_time_ms >= 0.0);
    assert_eq!(audit.digests.compared, 0);
    assert_eq!(audit.outcome, AuditOutcome::NoCrossing);
}

#[test]
fn position_limit_above_generated_tokens_is_rejected() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let record = transcript(&mut runtime);
    let mut config = AuditConfig::served();
    config.positions = AuditPositions::AtMost(record.generated_tokens.len() + 1);
    let error = inputs(&runtime, &record, config).err().unwrap();
    assert!(error
        .to_string()
        .contains("audit positions exceed generated token count"));
}

#[test]
fn host_bytes_accounts_for_all_running_job_buffers() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let record = transcript(&mut runtime);
    let bound = inputs(&runtime, &record, AuditConfig::served()).unwrap();
    let vocab = 17;
    let bytes_per_vocab = 3 * std::mem::size_of::<f32>()
        + std::mem::size_of::<f64>()
        + std::mem::size_of::<usize>()
        + std::mem::size_of::<f64>()
        + 2 * std::mem::size_of::<(usize, f64)>()
        + 4 * std::mem::size_of::<usize>()
        + std::mem::size_of::<f64>();
    let base = bound.host_bytes(0).unwrap();
    assert_eq!(
        bound.host_bytes(vocab).unwrap(),
        base + u64::try_from(vocab * bytes_per_vocab).unwrap()
    );
    assert!(bound.host_bytes(usize::MAX).is_err());
}

pub(crate) fn cli_inputs(
    model: &std::path::Path,
    response: &ResponseReceipt,
    root: &std::path::Path,
) -> AuditInputs {
    let receipt_path = root.join("response.json");
    std::fs::write(&receipt_path, response.to_json().unwrap()).unwrap();
    let transcript_path = root
        .join("receipts/audit")
        .join(format!("{}.json", response.claim.receipt_id));
    let arguments = vec![
        "-m".into(),
        model.display().to_string(),
        "--receipt".into(),
        receipt_path.display().to_string(),
        "--transcript".into(),
        transcript_path.display().to_string(),
        "--kind".into(),
        "served-output".into(),
        "--reference".into(),
        "sequential".into(),
        "--backend".into(),
        "cpu".into(),
    ];
    args::parse(&arguments).unwrap().bind().unwrap()
}

#[test]
fn final_prediction_at_context_capacity_needs_no_extra_forward() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let mut record = transcript(&mut runtime);
    record.prompt_tokens = vec![1; runtime.model().config().context_length];
    record.generated_tokens = vec![2];
    record.execution_record.prefill.chunks = vec![record.prompt_tokens.len() as u64];
    let mut session = GenerationSession::new();
    prefill(
        &mut runtime,
        &mut session,
        &record.prompt_tokens,
        record.prompt_tokens.len(),
    );
    let mut row = vec![0.0; runtime.vocab_size()];
    runtime.read_session_logits(&session, &mut row).unwrap();
    record.logit_digests = vec![hex_digest(&row)];
    let mut tokens = record.prompt_tokens.clone();
    tokens.extend_from_slice(&record.generated_tokens);
    let claim = &mut record.response.claim;
    claim.prompt_tokens = record.prompt_tokens.len() as u64;
    claim.generated_tokens = record.generated_tokens.len() as u64;
    claim.prompt_tokens_sha256 = token_stream_sha256(&record.prompt_tokens);
    claim.response_tokens_sha256 = token_stream_sha256(&record.generated_tokens);
    claim.transcript_sha256 = token_stream_sha256(&tokens);
    resign(&mut record);
    let bound = inputs(&runtime, &record, AuditConfig::served()).unwrap();
    let audit = complete(&mut runtime, bound).audit.unwrap();
    assert_eq!(audit.digests.matched, 1);
    assert_eq!(audit.per_position_kld_nats, vec![0.0]);
}

pub(crate) fn cli_record(
    runtime: &mut Runtime<CpuBackend>,
    response: &ResponseReceipt,
    root: &std::path::Path,
) -> AuditRecord {
    let inputs = cli_inputs(runtime.model().path(), response, root);
    complete(runtime, inputs).audit.unwrap()
}

#[test]
fn check_replays_signed_rows_and_locates_the_first_difference() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let mut record = transcript(&mut runtime);
    record.execution_record.decode[0].steps = record.generated_tokens.len() as u64;
    resign(&mut record);
    let input = tempfile::NamedTempFile::new().unwrap();
    let run_check = |record: &AuditTranscript| {
        std::fs::write(input.path(), serde_json::to_vec(record).unwrap()).unwrap();
        super::run(&[
            "check".into(),
            "-m".into(),
            model.path().to_str().unwrap().into(),
            input.path().to_str().unwrap().into(),
        ])
    };
    run_check(&record).unwrap();

    #[cfg(not(all(feature = "cuda", feature = "metal")))]
    {
        let unavailable = if cfg!(feature = "cuda") {
            "metal"
        } else {
            "cuda"
        };
        let mut other = record.clone();
        other.execution_record.backend = unavailable.into();
        resign(&mut other);
        let error = run_check(&other).unwrap_err().to_string();
        assert!(
            error.contains(unavailable) && error.contains("replay"),
            "{error}"
        );
        assert!(!error.contains("--backend"), "{error}");
    }

    let mut wrong = record.clone();
    wrong.logit_digests[1] = "01".repeat(32);
    let error = run_check(&wrong).unwrap_err().to_string();
    assert!(error.contains("binding"), "{error}");
    resign(&mut wrong);
    let error = run_check(&wrong).unwrap_err().to_string();
    assert!(
        error.contains("logit") && error.contains("step 1"),
        "{error}"
    );

    let mut wrong = record.clone();
    wrong.generated_tokens[2] ^= 1;
    bind_tokens(&mut wrong);
    let error = run_check(&wrong).unwrap_err().to_string();
    assert!(
        error.contains("token") && error.contains("step 2"),
        "{error}"
    );

    let mut constrained = record.clone();
    constrained.execution_record.sampler.output_constraint = Some("unknown".into());
    resign(&mut constrained);
    let error = run_check(&constrained).unwrap_err().to_string();
    assert!(error.contains("unknown"), "{error}");

    let mut wrong = record.clone();
    wrong.execution_record.seed ^= 1;
    resign(&mut wrong);
    let error = run_check(&wrong).unwrap_err().to_string();
    assert!(error.contains("seed"), "{error}");

    let mut empty = record.clone();
    empty.generated_tokens.clear();
    empty.logit_digests.clear();
    empty.execution_record.decode.clear();
    bind_tokens(&mut empty);
    let error = run_check(&empty).unwrap_err().to_string();
    assert!(error.contains("at least one"), "{error}");

    record.execution_record.decode[0].steps -= 1;
    resign(&mut record);
    let error = run_check(&record).unwrap_err().to_string();
    assert!(error.contains("decode"), "{error}");
}

#[test]
fn check_accepts_each_recorded_kv_type() {
    use leone::KvCacheDtype::{F16, F32, Q8};
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let mut record = transcript(&mut runtime);
    record.execution_record.decode[0].steps = record.generated_tokens.len() as u64;
    let input = tempfile::NamedTempFile::new().unwrap();
    for kv in [F16, F32, Q8] {
        record.execution_record.kv_dtype = crate::kv_dtype_name(kv).into();
        resign(&mut record);
        std::fs::write(input.path(), serde_json::to_vec(&record).unwrap()).unwrap();
        let args = [
            "-m".into(),
            model.path().to_str().unwrap().to_owned(),
            input.path().to_str().unwrap().to_owned(),
        ];
        let (_, command) = check::prepare(&args).unwrap();
        assert_eq!(command.inputs.config.kv, kv);
    }
}

#[test]
fn replay_requires_the_same_signer_session_and_evaluated_prefix() {
    let model = fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let record = transcript(&mut runtime);
    let previous = inputs(&runtime, &record, AuditConfig::served()).unwrap();
    let prefix = &previous.tokens[..previous.tokens.len() - 1];
    let mut next = inputs(&runtime, &record, AuditConfig::served()).unwrap();
    next.prompt = next.tokens.len();
    let count = prefix.len() as u64;
    let follows = |next: &AuditInputs| check::continues(&previous, next, prefix);
    next.response.claim.session.cached_tokens = count;
    next.response.claim.session.reused_tokens = count;
    assert!(follows(&next));
    next.response.claim.session.reused_tokens = 0;
    next.response.claim.session.replayed_tokens = count;
    assert!(follows(&next));
    next.response.claim.session.replayed_tokens -= 1;
    assert!(!follows(&next));
    next.response.claim.session.replayed_tokens = count;
    next.tokens[0] ^= 1;
    assert!(!follows(&next));
    next.tokens[0] ^= 1;
    next.response.claim.session.session_id.push('x');
    assert!(!follows(&next));
    next.response.claim.session.session_id.pop();
    next.response.public_key_ed25519.clear();
    assert!(!follows(&next));
}

fn turns(model: &std::path::Path) -> [AuditTranscript; 3] {
    let mut runtime = Runtime::load(CpuBackend::new(), model).unwrap();
    let full = transcript(&mut runtime);
    std::array::from_fn(|i| {
        let mut turn = full.clone();
        turn.response.claim.receipt_id = uuid::Uuid::from_u128(i as u128 + 1);
        turn.prompt_tokens.extend(&full.generated_tokens[..i]);
        turn.generated_tokens = vec![full.generated_tokens[i]];
        turn.logit_digests = vec![full.logit_digests[i].clone()];
        turn.execution_record.decode[0].steps = 1;
        bind_tokens(&mut turn);
        let session = &mut turn.response.claim.session;
        (session.reused_tokens, session.replayed_tokens) = [(0, 0), (3, 0), (0, 4)][i];
        session.cached_tokens = session.reused_tokens + session.replayed_tokens;
        turn.execution_record.prefill.chunks =
            vec![turn.response.claim.prompt_tokens - session.reused_tokens];
        resign(&mut turn);
        turn
    })
}

#[test]
fn check_orders_directory_turns_and_preserves_explicit_order() {
    let model = fixture();
    let [first, live, mut restart] = turns(model.path());
    let root = tempfile::tempdir().unwrap();
    let path = |name: &str| root.path().join(name).to_str().unwrap().to_string();
    let write = |name, turn: &AuditTranscript| {
        std::fs::write(path(name), serde_json::to_vec(turn).unwrap()).unwrap()
    };
    let args = |names: &[&str]| {
        let mut args = vec!["-m".into(), model.path().to_str().unwrap().into()];
        args.extend(names.iter().map(|name| path(name)));
        args
    };
    let run = |names: &[&str]| {
        let mut args = args(names);
        args.insert(0, "check".into());
        super::run(&args)
    };
    std::fs::create_dir(path("nested.json")).unwrap();
    std::fs::write(path("temp"), b"unfinished").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(path("temp"), path("link.json")).unwrap();
    assert!(run(&[""]).unwrap_err().to_string().contains("no .json"));
    write("z.json", &first);
    write("x.json", &live);
    write("a.json", &restart);
    let mut other = first.clone();
    other.response.claim.receipt_id = uuid::Uuid::from_u128(4);
    other.response.claim.session.session_id = "other".into();
    resign(&mut other);
    write("y.json", &other);
    let first_id = |names: &[&str]| {
        let (_, command) = check::prepare(&args(names)).unwrap();
        command.inputs.response.claim.receipt_id
    };
    assert_eq!(first_id(&[""]), first.response.claim.receipt_id);
    assert_eq!(
        first_id(&["a.json", "z.json"]),
        restart.response.claim.receipt_id
    );
    run(&[""]).unwrap();
    let mut cold = live.clone();
    cold.response.claim.receipt_id = uuid::Uuid::from_u128(5);
    cold.response.claim.session.reused_tokens = 0;
    cold.response.claim.session.cached_tokens = 0;
    cold.execution_record.prefill.chunks = vec![cold.response.claim.prompt_tokens];
    resign(&mut cold);
    write("cold.json", &cold);
    let error = run(&[""]).unwrap_err().to_string();
    assert!(
        error.contains("ambiguous") && error.contains("cold.json") && error.contains("x.json"),
        "{error}"
    );
    std::fs::remove_file(path("a.json")).unwrap();
    run(&[""]).unwrap();
    std::fs::remove_file(path("cold.json")).unwrap();
    write("a.json", &restart);
    write("retry.json", &live);
    let error = run(&[""]).unwrap_err().to_string();
    assert!(
        error.contains("ambiguous") && error.contains("retry.json") && error.contains("x.json"),
        "{error}"
    );
    std::fs::remove_file(path("retry.json")).unwrap();

    std::fs::remove_file(path("x.json")).unwrap();
    let error = run(&[""]).unwrap_err().to_string();
    assert!(
        error.contains("missing") && error.contains("4 cached tokens"),
        "{error}"
    );
    write("x.json", &live);
    let (backend, prepared) = check::prepare(&args(&[""])).unwrap();
    let digest = restart.logit_digests[0].clone();
    restart.logit_digests[0] = "01".repeat(32);
    resign(&mut restart);
    write("a.json", &restart);
    let error = backend.run(prepared).unwrap_err().to_string();
    assert!(error.contains("changed after directory scan"), "{error}");
    let error = run(&["a.json"]).unwrap_err().to_string();
    for expected in [
        "step 0",
        &restart.response.claim.receipt_id.to_string(),
        &digest,
        &"01".repeat(32),
        "4 cached tokens",
        "earlier",
    ] {
        assert!(error.contains(expected), "{error}");
    }
    let error = run(&[""]).unwrap_err().to_string();
    assert!(
        error.contains("step 0") && !error.contains("earlier"),
        "{error}"
    );
    std::fs::write(path("bad.json"), b"{}").unwrap();
    assert!(run(&[""]).unwrap_err().to_string().contains("bad.json"));
}
