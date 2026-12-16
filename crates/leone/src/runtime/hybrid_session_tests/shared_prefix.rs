use super::*;

#[test]
fn five_forked_sessions_share_parent_prefix_and_match_isolated_bits() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let parent = fixture_session(&mut runtime, &[1, 7, 3, 4]);
        let prefix = hybrid_position(&parent);
        let mut children: Vec<_> = (0..5)
            .map(|_| runtime.fork_session(&parent).unwrap())
            .collect();
        let mut isolated: Vec<_> = (0..5)
            .map(|_| runtime.fork_session(&parent).unwrap())
            .collect();
        let mut work = batch_workspace(&mut runtime, 5);
        for step in 0..3 {
            check_shared_batch_step(
                &mut runtime,
                &mut children,
                &mut isolated,
                &mut work,
                prefix,
                step,
            );
        }
    });
}

fn hybrid_position(session: &GenerationSession<CpuBackend>) -> usize {
    match session.state.as_ref() {
        Some(SequenceState::Hybrid(state)) => state.position(),
        _ => panic!("hybrid state"),
    }
}

fn check_shared_batch_step(
    runtime: &mut Runtime<CpuBackend>,
    children: &mut [GenerationSession<CpuBackend>],
    isolated: &mut [GenerationSession<CpuBackend>],
    work: &mut RowWorkspace<CpuBackend>,
    prefix: usize,
    step: usize,
) {
    let tokens: Vec<u32> = (0..5).map(|row| (row + step + 1) as u32).collect();
    let expected = isolated_logits(runtime, isolated, &tokens);
    decode_sessions(runtime, children, work, &tokens);
    assert_eq!(last_decode_shared_tokens(), prefix);
    assert_eq!(work.shared_tokens(), prefix);
    let actual = workspace_logits(runtime, work, 5);
    assert_eq!(actual, expected);
    assert_eq!(row_digests(&actual), row_digests(&expected));
}

fn isolated_logits(
    runtime: &mut Runtime<CpuBackend>,
    sessions: &mut [GenerationSession<CpuBackend>],
    tokens: &[u32],
) -> Vec<f32> {
    let mut expected = Vec::new();
    for (session, &token) in sessions.iter_mut().zip(tokens) {
        advance(runtime, session, &[token]);
        expected.extend(session_logits(runtime, session));
    }
    expected
}

fn decode_sessions(
    runtime: &mut Runtime<CpuBackend>,
    sessions: &mut [GenerationSession<CpuBackend>],
    work: &mut RowWorkspace<CpuBackend>,
    tokens: &[u32],
) {
    let mut sequences: Vec<_> = sessions
        .iter_mut()
        .map(|session| match session.state.as_mut() {
            Some(SequenceState::Hybrid(state)) => state,
            _ => panic!("hybrid state"),
        })
        .collect();
    forward_rows(
        &mut runtime.backend,
        &runtime.model.weights,
        RowPlan::Decode {
            sequences: &mut sequences,
        },
        work,
        tokens,
    )
    .unwrap();
}

fn session_logits(
    runtime: &mut Runtime<CpuBackend>,
    session: &GenerationSession<CpuBackend>,
) -> Vec<f32> {
    let mut values = vec![0.0; runtime.vocab_size()];
    runtime.read_session_logits(session, &mut values).unwrap();
    values
}

fn workspace_logits(
    runtime: &mut Runtime<CpuBackend>,
    work: &RowWorkspace<CpuBackend>,
    rows: usize,
) -> Vec<f32> {
    let mut values = vec![0.0; rows * work.plan().vocabulary];
    runtime
        .backend
        .read_f32(work.logits(rows).unwrap().buffer(), &mut values)
        .unwrap();
    values
}

fn row_digests(logits: &[f32]) -> Vec<[u8; 32]> {
    let vocab = logits.len() / 5;
    (0..5)
        .map(|row| crate::backend::fallback::logit_digest(&logits[row * vocab..(row + 1) * vocab]))
        .collect()
}
