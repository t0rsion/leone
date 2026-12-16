use super::*;
use leone::{BatchSession, CpuBackend, GenerateOptions, LogitDigests, PrefillProgress};
use std::num::NonZeroUsize;

fn prefill<B: Backend>(runtime: &mut Runtime<B>, prompt: &[u32]) -> GenerationSession<B> {
    let mut session = GenerationSession::new();
    let pending = runtime
        .begin_prefill(&mut session, prompt, options())
        .unwrap();
    let PrefillProgress::Ready(ready) = runtime
        .advance_prefill(pending, NonZeroUsize::new(prompt.len()).unwrap(), || false)
        .unwrap()
    else {
        panic!("complete fixture prefill");
    };
    runtime.finish_prefill(ready, &mut session).unwrap();
    session.set_logit_digests(LogitDigests::Enabled);
    session
}

fn options() -> GenerateOptions {
    GenerateOptions {
        decode_execution: leone::DecodeExecution::Eager,
        ..GenerateOptions::greedy(1)
    }
}

fn assert_host<B: Backend>(runtime: &mut Runtime<B>, session: &GenerationSession<B>) {
    let mut row = vec![0.0; runtime.vocab_size()];
    runtime.read_session_logits(session, &mut row).unwrap();
    let digest = session_logit_digest(runtime, session, false, Some(&row)).unwrap();
    assert_eq!(digest, leone::backend::fallback::logit_digest(&row));
    assert_eq!(digest, leone::digest::logit_digest_sha256_tree(&row));
    assert!(session.logit_digests().is_empty());
    let supplied = [f32::NAN];
    let supplied_digest = session_logit_digest(runtime, session, false, Some(&supplied)).unwrap();
    assert_eq!(
        supplied_digest,
        leone::backend::fallback::logit_digest(&supplied)
    );
    assert_ne!(supplied_digest, digest);
    assert_eq!(
        session_logit_digest(runtime, session, false, None).unwrap(),
        digest
    );
}

#[test]
fn dense_first_token_after_prefill_uses_host_reference() {
    let model = crate::audit::tests::fixture();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let prompt = [1, 2, 3];
    let mut session = prefill(&mut runtime, &prompt);
    assert!(!runtime.retained_session_ready(&session, &prompt, &options()));
    runtime
        .generate_session_tokens(&mut session, &prompt, options(), |_| Ok(()), || false)
        .unwrap();
    assert!(session.logit_digests().is_empty());
    assert_host(&mut runtime, &session);
}

#[test]
fn replay_at_context_capacity_uses_host_reference() {
    let model = fixture::hybrid_model(None);
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let prompt = vec![1; runtime.model().config().context_length];
    let session = prefill(&mut runtime, &prompt);
    assert!(!runtime.retained_session_ready(&session, &prompt, &options()));
    assert!(session.logit_digests().is_empty());
    assert_host(&mut runtime, &session);
}

#[test]
fn constrained_request_uses_host_reference() {
    use std::io::Write;
    let mut tokens = vec!["a".to_owned(); 256];
    tokens[0] = "{".into();
    tokens[1] = "}".into();
    let mut model = tempfile::NamedTempFile::new().unwrap();
    model
        .write_all(&crate::server::cpu_fixture_support::bytes_with_tokens(
            &tokens,
        ))
        .unwrap();
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let prompt = [3];
    let mut session = prefill(&mut runtime, &prompt);
    let constrained = GenerateOptions {
        output_constraint: Some(leone::OutputConstraint::JsonObject),
        ..options()
    };
    assert!(!runtime.retained_session_ready(&session, &prompt, &constrained));
    let result = runtime
        .generate_session_tokens(
            &mut session,
            &prompt,
            constrained.clone(),
            |_| Ok(()),
            || false,
        )
        .unwrap();
    assert_eq!(result.tokens, [0]);
    assert!(!runtime.batch_session_ready(&session, &[3, 0], &constrained));
    assert!(session.logit_digests().is_empty());
    assert_host(&mut runtime, &session);
}

fn check_batch<B: Backend>(runtime: &mut Runtime<B>, steps: usize) -> Vec<u32> {
    let prompt = [1, 7, 3];
    let parent = prefill(runtime, &prompt);
    let mut sessions = runtime
        .fork_branches(
            &parent,
            NonZeroUsize::new(2).unwrap(),
            NonZeroUsize::new(steps).unwrap(),
        )
        .unwrap();
    let mut transcripts = vec![prompt.to_vec(); 2];
    let mut emitted = Vec::new();
    let options = options();
    for step in 0..steps {
        let output = batch_tokens(runtime, &mut sessions, &transcripts, &options, step == 0);
        for ((session, transcript), token) in sessions.iter().zip(&mut transcripts).zip(output) {
            check_recorded_row(runtime, session, step + 1);
            transcript.push(token.id);
            emitted.push(token.id);
        }
    }
    emitted
}

fn batch_tokens<B: Backend>(
    runtime: &mut Runtime<B>,
    sessions: &mut [GenerationSession<B>],
    transcripts: &[Vec<u32>],
    options: &GenerateOptions,
    retained: bool,
) -> Vec<leone::GeneratedToken> {
    let width = runtime.backend().max_batch_size().get();
    let mut output = Vec::new();
    for (sessions, transcripts) in sessions.chunks_mut(width).zip(transcripts.chunks(width)) {
        let mut inputs: Vec<_> = sessions
            .iter_mut()
            .zip(transcripts)
            .map(|(session, transcript)| BatchSession {
                session,
                transcript,
                options,
            })
            .collect();
        output.extend(if retained {
            runtime.sample_session_batch_retained(&mut inputs).unwrap()
        } else {
            runtime.generate_session_batch_token(&mut inputs).unwrap()
        });
    }
    output
}

fn check_recorded_row<B: Backend>(
    runtime: &mut Runtime<B>,
    session: &GenerationSession<B>,
    count: usize,
) {
    let mut row = vec![0.0; runtime.vocab_size()];
    runtime.read_session_logits(session, &mut row).unwrap();
    let actual = session_logit_digest(runtime, session, true, Some(&[f32::NAN])).unwrap();
    assert_eq!(actual, leone::backend::fallback::logit_digest(&row));
    assert_eq!(actual, leone::digest::logit_digest_sha256_tree(&row));
    assert_eq!(session.logit_digests().len(), count);
}

#[test]
fn hybrid_two_choice_digests_match_every_row_and_stop_token() {
    let model = fixture::hybrid_model(None);
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let tokens = check_batch(&mut runtime, 4);
    let stop = tokens[0];
    let model = fixture::hybrid_model(Some(stop));
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    assert!(runtime.model().stop_tokens().contains(stop));
    assert_eq!(check_batch(&mut runtime, 4), tokens);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires the Qwen3.5 model and a CUDA GPU"]
fn cuda_qwen35_two_choice_digests_match_host_reference() {
    let path = std::env::var_os("LEONE_CUDA_DIAGNOSTIC_MODEL")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf")
        });
    let backend = leone_cuda::CudaBackend::new(0).unwrap();
    let mut runtime = Runtime::load(backend, path).unwrap();
    assert_eq!(check_batch(&mut runtime, 4).len(), 8);
}

#[test]
fn missing_recorded_digest_is_a_cli_invariant_error() {
    let model = fixture::hybrid_model(None);
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let session = prefill(&mut runtime, &[1, 7, 3]);
    let error = session_logit_digest(&mut runtime, &session, true, None).unwrap_err();
    assert!(matches!(
        error,
        AuditError::Invariant("batched token has no recorded logit digest")
    ));
    assert!(session.logit_digests().is_empty());
}

#[test]
fn digest_capture_forwards_runtime_error() {
    let model = fixture::hybrid_model(None);
    let mut runtime = Runtime::load(CpuBackend::new(), model.path()).unwrap();
    let session = GenerationSession::new();
    let expected = runtime
        .read_session_logits(&session, &mut vec![0.0; runtime.vocab_size()])
        .unwrap_err();
    let error = session_logit_digest(&mut runtime, &session, false, None).unwrap_err();
    let AuditError::Runtime(actual) = error else {
        panic!("runtime error must stay typed");
    };
    assert_eq!(actual.to_string(), expected.to_string());
    assert_eq!(
        actual.session_failure_effect(),
        expected.session_failure_effect()
    );
}
