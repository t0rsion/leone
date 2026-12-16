use super::scalar_admission_tests::tracked_bytes;
use super::*;
use crate::model::hybrid_forward::tests::with_fixture;
use crate::scheduler::{RequestId, SessionMemoryLedger};
use crate::CpuBackend;

fn bind_sessions(sessions: &mut [GenerationSession<CpuBackend>]) -> SessionMemoryLedger {
    let ledger = SessionMemoryLedger::new();
    for (index, session) in sessions.iter_mut().enumerate() {
        session.bind_memory_reservation(ledger.test_reservation(RequestId(index as u64)));
    }
    ledger
}

fn rows<'a>(
    sessions: &'a mut [GenerationSession<CpuBackend>],
    transcripts: &'a [Vec<u32>],
    options: &'a GenerateOptions,
) -> Vec<BatchSession<'a, CpuBackend>> {
    sessions
        .iter_mut()
        .zip(transcripts)
        .map(|(session, transcript)| BatchSession {
            session,
            transcript,
            options,
        })
        .collect()
}

#[test]
fn batch_position_clones_charge_each_owner_without_an_ambient_scope() {
    let mut runtime = super::batch_attention_tests::attention_runtime(1, false);
    let source = super::batch_attention_tests::prefix_session(&mut runtime);
    let mut sessions = [
        runtime.fork_session(&source).unwrap(),
        runtime.fork_session(&source).unwrap(),
    ];
    let ledgers = sessions
        .iter_mut()
        .map(|session| bind_sessions(std::slice::from_mut(session)))
        .collect::<Vec<_>>();
    let transcripts = [vec![0, 1, 2, 3], vec![0, 1, 2, 3]];
    let options = GenerateOptions::greedy(1);
    let mut inputs = rows(&mut sessions, &transcripts, &options);
    let before = runtime.backend.memory_accounting();
    let positions = runtime.take_batch_capture_positions(&mut inputs).unwrap();
    let peak = runtime.backend.memory_accounting();
    assert!(ledgers.iter().all(|ledger| ledger.total_bytes() > 0));
    assert_eq!(
        ledgers
            .iter()
            .map(SessionMemoryLedger::total_bytes)
            .sum::<u64>(),
        peak.live_bytes - before.live_bytes
    );
    runtime.restore_batch_capture_positions(&mut inputs, positions);
    assert!(ledgers.iter().all(|ledger| ledger.total_bytes() == 0));
    assert_eq!(
        runtime.backend.memory_accounting().live_bytes,
        before.live_bytes
    );
}

#[test]
fn hybrid_batch_charge_matches_workspace_and_recurrent_row_allocation_peak() {
    with_fixture(|gguf| {
        let mut runtime = super::hybrid_session_tests::fixture_runtime(gguf);
        runtime.backend.set_test_batch_size(3);
        let parent = super::batch_hybrid_tests::prefill_parent(&mut runtime);
        let mut sessions = (0..3)
            .map(|_| runtime.fork_session(&parent).unwrap())
            .collect::<Vec<_>>();
        let ledger = bind_sessions(&mut sessions);
        let baseline = tracked_bytes(&runtime);
        let device_baseline = runtime.backend.memory_accounting().live_bytes;
        let mut transcripts = vec![parent.evaluated_tokens().to_vec(); sessions.len()];
        let options = GenerateOptions {
            kv_cache_dtype: KvCacheDtype::F16,
            decode_execution: DecodeExecution::Eager,
            ..GenerateOptions::greedy(1)
        };
        let tokens = runtime
            .sample_session_batch_retained(&mut rows(&mut sessions, &transcripts, &options))
            .unwrap();
        assert_batch_charge(&runtime, &ledger, baseline, device_baseline);
        for (transcript, token) in transcripts.iter_mut().zip(tokens) {
            transcript.push(token.id);
        }
        runtime
            .generate_session_batch_token(&mut rows(&mut sessions, &transcripts, &options))
            .unwrap();
        assert_batch_charge(&runtime, &ledger, baseline, device_baseline);
        let before_drop = tracked_bytes(&runtime);
        let charge = ledger.total_bytes();
        runtime.hybrid_batch_workspaces.clear();
        assert_eq!(
            charge - ledger.total_bytes(),
            before_drop - tracked_bytes(&runtime)
        );
        drop(sessions);
        assert_eq!(ledger.total_bytes(), 0);
    });
}

#[test]
fn sampled_digest_batch_splits_workspace_charge_across_distinct_requests() {
    with_fixture(|gguf| {
        let mut runtime = super::hybrid_session_tests::fixture_runtime(gguf);
        runtime.backend.set_test_batch_size(3);
        let parent = super::batch_hybrid_tests::prefill_parent(&mut runtime);
        let mut sessions = (0..3)
            .map(|_| runtime.fork_session(&parent).unwrap())
            .collect::<Vec<_>>();
        let ledgers = sessions
            .iter_mut()
            .enumerate()
            .map(|(index, session)| {
                let ledger = SessionMemoryLedger::new();
                session.bind_memory_reservation(ledger.test_reservation(RequestId(index as u64)));
                session.set_logit_digests(LogitDigests::Enabled);
                ledger
            })
            .collect::<Vec<_>>();
        let baseline = tracked_bytes(&runtime);
        let device_baseline = runtime.backend.memory_accounting().live_bytes;
        let mut transcripts = vec![parent.evaluated_tokens().to_vec(); sessions.len()];
        let options = GenerateOptions {
            sampler: Sampler::temperature(0.8),
            kv_cache_dtype: KvCacheDtype::F16,
            decode_execution: DecodeExecution::Eager,
            ..GenerateOptions::greedy(1)
        };

        let mut logits = vec![0.0; runtime.vocab_size()];
        runtime.read_session_logits(&parent, &mut logits).unwrap();
        let first = crate::backend::fallback::logit_digest(&logits);
        let tokens = {
            let mut inputs = rows(&mut sessions, &transcripts, &options);
            runtime.sample_session_batch_retained(&mut inputs).unwrap()
        };
        assert_distinct_batch_charge(&runtime, &ledgers, baseline, device_baseline);
        let before = tracked_bytes(&runtime);
        let transfers = runtime.backend.device_to_host_transfers();
        for session in &sessions {
            assert_eq!(session.logit_digests(), [first]);
        }
        assert_eq!(tracked_bytes(&runtime), before);
        assert_eq!(runtime.backend.device_to_host_transfers(), transfers);

        for (transcript, token) in transcripts.iter_mut().zip(tokens) {
            transcript.push(token.id);
        }
        {
            let mut inputs = rows(&mut sessions, &transcripts, &options);
            runtime.generate_session_batch_token(&mut inputs).unwrap();
        }
        assert_distinct_batch_charge(&runtime, &ledgers, baseline, device_baseline);
        let mut histories = Vec::new();
        for session in &sessions {
            runtime.read_session_logits(session, &mut logits).unwrap();
            let history = [first, crate::backend::fallback::logit_digest(&logits)];
            assert_eq!(session.logit_digests(), history);
            histories.push(history);
        }

        let before_drop = tracked_bytes(&runtime);
        let charge = ledgers
            .iter()
            .map(SessionMemoryLedger::total_bytes)
            .sum::<u64>();
        runtime.hybrid_batch_workspaces.clear();
        for (session, history) in sessions.iter().zip(histories) {
            assert_eq!(session.logit_digests(), history);
        }
        assert_distinct_batch_charge(&runtime, &ledgers, baseline, device_baseline);
        assert_eq!(
            charge
                - ledgers
                    .iter()
                    .map(SessionMemoryLedger::total_bytes)
                    .sum::<u64>(),
            before_drop - tracked_bytes(&runtime)
        );
        drop(sessions);
        assert!(ledgers.iter().all(|ledger| ledger.total_bytes() == 0));
    });
}

fn assert_batch_charge(
    runtime: &Runtime<CpuBackend>,
    ledger: &SessionMemoryLedger,
    baseline: u64,
    device_baseline: u64,
) {
    let actual = runtime.backend.memory_accounting();
    assert_eq!(ledger.total_bytes(), tracked_bytes(runtime) - baseline);
    assert!(ledger.peak_bytes() >= actual.peak_live_bytes - device_baseline);
}

fn assert_distinct_batch_charge(
    runtime: &Runtime<CpuBackend>,
    ledgers: &[SessionMemoryLedger],
    baseline: u64,
    device_baseline: u64,
) {
    let actual = runtime.backend.memory_accounting();
    let charge = ledgers
        .iter()
        .map(SessionMemoryLedger::total_bytes)
        .sum::<u64>();
    assert_eq!(charge, tracked_bytes(runtime) - baseline);
    assert!(ledgers.iter().all(|ledger| ledger.total_bytes() > 0));
    assert!(
        ledgers
            .iter()
            .map(SessionMemoryLedger::peak_bytes)
            .sum::<u64>()
            >= actual.peak_live_bytes - device_baseline
    );
}
