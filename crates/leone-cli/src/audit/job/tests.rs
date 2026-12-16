use super::*;
use leone::CpuBackend;

fn long_oracle_inputs(
    runtime: &mut Runtime<CpuBackend>,
    directory: &std::path::Path,
    positions: usize,
) -> AuditInputs {
    let transcript = crate::audit::tests::transcript(runtime);
    let mut tokens = transcript.prompt_tokens.clone();
    tokens.resize(tokens.len() + positions, 1);
    let mut claim = transcript.response.claim;
    claim.generated_tokens = positions as u64;
    claim.response_tokens_sha256 = token_stream_sha256(&tokens[claim.prompt_tokens as usize..]);
    claim.transcript_sha256 = token_stream_sha256(&tokens);
    claim.audit.as_mut().unwrap().digest_count = positions as u64;
    let response =
        ResponseReceipt::sign(claim, &ed25519_dalek::SigningKey::from_bytes(&[0; 32])).unwrap();
    let mut config = AuditConfig::served();
    config.kind = AuditKind::Replay;
    config.reference = oracle_files(directory, &tokens, runtime.vocab_size());
    AuditInputs::bind(
        response,
        Some(tokens),
        None,
        crate::quality::public_model_artifact(runtime.model().path()).unwrap(),
        config,
    )
    .unwrap()
}

fn oracle_files(directory: &std::path::Path, stream: &[u32], vocab: usize) -> ReferenceSource {
    let logits = directory.join("oracle.f32");
    let tokens = directory.join("oracle.tokens");
    let metadata = directory.join("oracle.json");
    std::fs::File::create(&logits)
        .unwrap()
        .set_len(((stream.len() - 1) * vocab * std::mem::size_of::<f32>()) as u64)
        .unwrap();
    std::fs::write(
        &tokens,
        stream
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    std::fs::write(&metadata, br#"{"description":"memory test oracle","engine":{"name":"test","git_commit":"test"},"dtype":"f32"}"#).unwrap();
    ReferenceSource::Oracle {
        logits,
        tokens,
        metadata,
    }
}

#[test]
fn long_oracle_reservation_covers_observed_metric_peak() {
    let model = crate::audit::tests::fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let positions = (1 << 13) + 1;
    let inputs = long_oracle_inputs(&mut runtime, directory.path(), positions);
    let reserved =
        inputs.host_bytes(runtime.vocab_size()).unwrap() - inputs.queued_host_bytes().unwrap();
    let mut job = AuditJob::new(inputs);
    job.step(&mut runtime, 0).unwrap();
    assert!(job.advance_prompt(&mut runtime).unwrap());
    assert_eq!(job.subject.position(), job.inputs.prompt);
    // Fixed rows isolate metric growth from the fixture model's context limit.
    job.rows.reference[0] = 1.0;
    job.rows.subject[1] = 1.0;
    let replay_bytes =
        (job.rows.subject.capacity() + job.rows.reference.capacity()) * std::mem::size_of::<f32>();
    super::super::record::METRIC_STORAGE_PEAK.set(0);
    for offset in 0..positions {
        job.score_rows(job.inputs.prompt + offset).unwrap();
    }
    let growth_peak = super::super::record::METRIC_STORAGE_PEAK.get();
    assert_eq!(job.record.top1_disagreement_positions.len(), positions);
    job.positions_done = positions;
    let receipt = job.finish().unwrap();
    let final_peak = super::super::record::METRIC_STORAGE_PEAK.get();
    assert!(
        final_peak > growth_peak,
        "finalization must observe the KLD copy"
    );
    assert_eq!(receipt.audit.unwrap().scored_positions, positions as u64);
    assert!(
        (final_peak + replay_bytes) as u64 <= reserved,
        "observed metric and replay storage {} exceeds reserved {reserved}",
        final_peak + replay_bytes
    );
}
