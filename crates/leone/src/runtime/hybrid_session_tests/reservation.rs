use super::*;

fn logit_bits(logits: &[Logit]) -> Vec<(u32, u32)> {
    logits
        .iter()
        .map(|entry| (entry.token, entry.value.to_bits()))
        .collect()
}

fn assert_reserved_spans(session: &GenerationSession<CpuBackend>, capacity: usize) {
    let attention = session.state.as_ref().unwrap().attention();
    let spans = attention.read_spans(0).unwrap();
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].capacity_token_count(), capacity);
}

#[test]
fn reserved_generation_matches_scalar_tokens_and_logits_bits() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let prompt = [1, 7, 3];
        let mut scalar = fixture_session(&mut runtime, &prompt);
        let mut expected_tokens = Vec::new();
        let mut expected_logits = Vec::new();
        let mut row = vec![0.0; runtime.vocab_size()];
        for _ in 0..5 {
            runtime.read_session_logits(&scalar, &mut row).unwrap();
            let ranked = top_logits(&row, row.len()).unwrap();
            let token = ranked[0].token;
            expected_tokens.push(token);
            expected_logits.push(logit_bits(&ranked));
            advance(&mut runtime, &mut scalar, &[token]);
        }
        let mut session = GenerationSession::new();
        let result = runtime
            .generate_session_tokens(
                &mut session,
                &prompt,
                GenerateOptions {
                    logit_capture: LogitCapture::Top(NonZeroUsize::new(row.len()).unwrap()),
                    ..options(5)
                },
                |_| Ok(()),
                || false,
            )
            .unwrap();
        assert_eq!(result.tokens, expected_tokens);
        let actual_logits: Vec<_> = result
            .logits
            .iter()
            .map(|snapshot| logit_bits(&snapshot.top))
            .collect();
        assert_eq!(actual_logits, expected_logits);
        assert_reserved_spans(&session, prompt.len() + 5);
    });
}

#[test]
fn resumable_prefill_reserves_only_prompt_capacity() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let prompt = [1, 7, 3, 9, 4];
        let mut session = GenerationSession::new();
        let ready = ready_prefill(&mut runtime, &mut session, &prompt);
        runtime.finish_prefill(ready, &mut session).unwrap();
        assert_reserved_spans(&session, prompt.len());
    });
}

/// Returns the rows a continuation reserve allocates for `tokens` with `remaining` context.
fn continuation_rows(tokens: usize, remaining: usize) -> usize {
    tokens
        .max(crate::hybrid_sequence::HYBRID_KV_GROWTH_TOKENS)
        .min(remaining)
}

#[test]
fn prompt_parent_and_private_children_fit_rounded_kv_charge() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let token_bytes = kv_token_bytes(&runtime);
        let baseline = kv_live_bytes(&runtime);
        let prompt = [1, 7, 3, 9, 4];
        let mut parent = GenerationSession::new();
        let ready = ready_prefill(&mut runtime, &mut parent, &prompt);
        runtime.finish_prefill(ready, &mut parent).unwrap();
        assert_eq!(
            kv_live_bytes(&runtime) - baseline,
            prompt.len() as u64 * token_bytes + 4
        );
        let children = NonZeroUsize::new(3).unwrap();
        let output = NonZeroUsize::new(4).unwrap();
        let mut branches = runtime.fork_branches(&parent, children, output).unwrap();
        for child in &mut branches {
            runtime.reserve_hybrid_decode(child, output).unwrap();
            advance(&mut runtime, child, &[1, 2, 3, 4]);
        }
        let positions = (1 + children.get()) as u64 * 4;
        let context = parent
            .state
            .as_ref()
            .unwrap()
            .attention()
            .shape
            .max_context();
        let child_rows = continuation_rows(output.get(), context - prompt.len());
        let private_tokens = prompt.len() + children.get() * child_rows;
        let actual = kv_live_bytes(&runtime) - baseline - positions;
        assert_eq!(actual, private_tokens as u64 * token_bytes);
        let charge =
            (prompt.len().div_ceil(256) + children.get() * output.get().div_ceil(256)) * 256;
        assert!(actual <= charge as u64 * token_bytes);
        assert_reserved_spans(&parent, prompt.len());
    });
}

#[test]
fn reused_prefix_reserves_only_new_prompt_and_leaf_output_bytes() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let token_bytes = kv_token_bytes(&runtime);
        let prompt = [1, 7, 3, 9];
        let mut parent = GenerationSession::new();
        let ready = ready_prefill(&mut runtime, &mut parent, &prompt[..2]);
        runtime.finish_prefill(ready, &mut parent).unwrap();
        let mut child = runtime.fork_session(&parent).unwrap();
        let before = kv_live_bytes(&runtime);
        let ready = ready_prefill(&mut runtime, &mut child, &prompt);
        runtime.finish_prefill(ready, &mut child).unwrap();
        assert_eq!(child.last_replay.reused_tokens, 2);
        let context = child
            .state
            .as_ref()
            .unwrap()
            .attention()
            .shape
            .max_context();
        let rows = continuation_rows(2, context - 2) as u64;
        assert_eq!(kv_live_bytes(&runtime) - before, rows * token_bytes);
        runtime
            .reserve_hybrid_decode(&mut child, NonZeroUsize::new(3).unwrap())
            .unwrap();
        assert_eq!(kv_live_bytes(&runtime) - before, rows * token_bytes);
    });
}

#[test]
fn public_prefill_and_shortened_prefix_keep_growing_after_reservation() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut parent = GenerationSession::new();
        let ready = ready_prefill(&mut runtime, &mut parent, &[1, 7, 3, 9]);
        runtime.finish_prefill(ready, &mut parent).unwrap();
        let mut prefix = runtime.fork_session_prefix(&parent, 2).unwrap();
        runtime
            .advance_hybrid_greedy_session(&mut prefix, 4, LogitDigests::Disabled)
            .unwrap();
        assert_eq!(prefix.evaluated_tokens(), &[1, 7, 4]);
        runtime
            .advance_hybrid_greedy_session(&mut parent, 4, LogitDigests::Disabled)
            .unwrap();
        assert_eq!(parent.evaluated_tokens(), &[1, 7, 3, 9, 4]);
        assert_eq!(
            runtime
                .verify_hybrid_session_rows(&mut parent, &[2, 8], |_| 0)
                .unwrap(),
            0
        );
        assert_eq!(parent.evaluated_tokens(), &[1, 7, 3, 9, 4]);
    });
}

#[test]
fn verified_session_prefix_matches_independent_decode_and_retained_logits() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        for accepted in 0..=3 {
            let mut actual = fixture_session(&mut runtime, &[1, 7]);
            let mut expected = fixture_session(&mut runtime, &[1, 7]);
            let tokens = [3, 9, 2];
            let elements = tokens.len() * runtime.vocab_size();
            assert_eq!(
                runtime
                    .verify_hybrid_session_rows(&mut actual, &tokens, |logits| {
                        assert_eq!(logits.len(), elements);
                        accepted
                    })
                    .unwrap(),
                accepted
            );
            advance(&mut runtime, &mut expected, &tokens[..accepted]);
            assert_eq!(actual.evaluated_tokens(), expected.evaluated_tokens());
            assert_eq!(
                fingerprint(&mut runtime, &actual),
                fingerprint(&mut runtime, &expected)
            );
        }
    });
}

fn hybrid_segments(session: &GenerationSession<CpuBackend>) -> usize {
    let state = session.state.as_ref().unwrap().attention();
    state.committed_spans().count()
}

/// Runs one-token generate calls and records each token with its retained-logit digest.
///
/// Every call must leave at most `segments` committed KV segments.
fn one_token_transcript(
    runtime: &mut Runtime<CpuBackend>,
    session: &mut GenerationSession<CpuBackend>,
    calls: usize,
    segments: usize,
) -> Vec<(u32, [u8; 32])> {
    let mut prompt = session.evaluated_tokens().to_vec();
    let mut transcript = Vec::new();
    for _ in 0..calls {
        let token = generate(runtime, session, &prompt, 1).tokens[0];
        transcript.push((token, session_digest(runtime, session)));
        prompt.push(token);
        assert!(hybrid_segments(session) <= segments);
    }
    transcript
}

/// Records the same transcript by stepping decode rows directly, without generate calls.
fn stepped_transcript(
    runtime: &mut Runtime<CpuBackend>,
    session: &mut GenerationSession<CpuBackend>,
    calls: usize,
) -> Vec<(u32, [u8; 32])> {
    let mut row = vec![0.0; runtime.vocab_size()];
    let mut transcript = Vec::new();
    for _ in 0..calls {
        runtime.read_session_logits(session, &mut row).unwrap();
        let token = top_logits(&row, 1).unwrap()[0].token;
        transcript.push((token, crate::backend::fallback::logit_digest(&row)));
        advance(runtime, session, &[token]);
    }
    transcript
}

/// The forked and fresh one-token transcripts that release 641afc69 produces.
const RELEASE_ONE_TOKEN_TRANSCRIPT_SHA256: &str =
    "f3c1e7ea7c65021d08f3c77559abbebf50a6467259d3446e2f6a5f20e64b5920";

#[test]
fn one_token_hybrid_calls_fill_one_private_kv_segment() {
    with_context_fixture(128, |gguf| {
        let mut runtime = fixture_runtime(gguf);
        let parent = fixture_session(&mut runtime, &[1, 7]);
        let parent_state = fingerprint(&mut runtime, &parent);
        let mut stepped = runtime.fork_session(&parent).unwrap();
        let expected = stepped_transcript(&mut runtime, &mut stepped, 64);
        let mut child = runtime.fork_session(&parent).unwrap();
        assert_eq!(hybrid_segments(&child), 1);
        let forked = one_token_transcript(&mut runtime, &mut child, 64, 2);
        assert_eq!(forked, expected);
        assert_eq!(hybrid_segments(&child), 2);
        assert_eq!(fingerprint(&mut runtime, &parent), parent_state);
        assert_eq!(parent.kv_spans().len(), 1);

        let mut fresh = GenerationSession::new();
        generate(&mut runtime, &mut fresh, &[1, 7], 1);
        assert_eq!(hybrid_segments(&fresh), 1);
        let unforked = one_token_transcript(&mut runtime, &mut fresh, 63, 2);
        assert_eq!(hybrid_segments(&fresh), 2);
        assert_eq!(
            transcript_sha256(&[&forked, &unforked]),
            RELEASE_ONE_TOKEN_TRANSCRIPT_SHA256
        );
    });
}

#[test]
fn failed_one_token_call_returns_the_lent_kv_tail() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let parent = fixture_session(&mut runtime, &[1, 7]);
        let mut child = runtime.fork_session(&parent).unwrap();
        let mut prompt = child.evaluated_tokens().to_vec();
        for (token, _) in one_token_transcript(&mut runtime, &mut child, 4, 2) {
            prompt.push(token);
        }
        let before = fingerprint(&mut runtime, &child);
        let spans = child.kv_spans();
        let failure = runtime
            .generate_session_tokens(
                &mut child,
                &prompt,
                options(2),
                |_| Err(RuntimeError::token_callback("injected callback failure")),
                || false,
            )
            .unwrap_err();
        assert_eq!(
            failure.session_failure_effect(),
            Some(SessionFailureEffect::Unchanged)
        );
        assert_eq!(fingerprint(&mut runtime, &child), before);
        assert_eq!(child.kv_spans(), spans);
        assert_eq!(hybrid_segments(&child), 2);
        let mut reference = runtime.fork_session(&child).unwrap();
        let expected = stepped_transcript(&mut runtime, &mut reference, 4);
        drop(reference);
        assert_eq!(
            one_token_transcript(&mut runtime, &mut child, 4, 2),
            expected
        );
    });
}
