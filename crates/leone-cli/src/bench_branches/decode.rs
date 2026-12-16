use super::{args::Arguments, Result, SingleStreamPath};
use crate::cli_args::invalid_input;
use crate::logit_digest::session_logit_digest;
use leone::{Backend, BatchSession, GenerateOptions, GenerationSession, LogitDigests, Runtime};
use std::num::NonZeroUsize;
use std::time::Instant;

struct Branch<B: Backend> {
    session: GenerationSession<B>,
    transcript: Vec<u32>,
    options: GenerateOptions,
}

#[derive(Debug, PartialEq)]
struct Row {
    token: u32,
    digest: [u8; 32],
}

fn fork<B: Backend>(
    runtime: &mut Runtime<B>,
    parent: &GenerationSession<B>,
    prefix: &[u32],
    args: &Arguments,
    count: usize,
    first_seed: usize,
) -> Result<Vec<Branch<B>>> {
    let sessions = runtime.fork_branches(
        parent,
        NonZeroUsize::new(count).unwrap(),
        args.decode_tokens,
    )?;
    Ok(sessions
        .into_iter()
        .enumerate()
        .map(|(index, session)| Branch {
            session,
            transcript: prefix.to_vec(),
            options: args.options(runtime, first_seed + index),
        })
        .collect())
}

#[derive(Clone, Copy)]
pub(super) enum Arm {
    Single(SingleStreamPath),
    Group,
}

pub(super) struct ArmTiming {
    pub ms: f64,
    pub tokens: Vec<Vec<u32>>,
    pub batched_steps: u64,
    pub serial_steps: u64,
}

pub(super) fn timed<B: Backend>(
    runtime: &mut Runtime<B>,
    parent: &GenerationSession<B>,
    prefix: &[u32],
    args: &Arguments,
    arm: Arm,
) -> Result<ArmTiming> {
    let count = match arm {
        Arm::Single(_) => 1,
        Arm::Group => args.branches,
    };
    let steps = args.decode_tokens.get();
    let mut branches = fork(runtime, parent, prefix, args, count, 0)?;
    runtime.synchronize()?;
    let start = Instant::now();
    let batched = match arm {
        Arm::Single(path) => single_stream(runtime, &mut branches, path, steps),
        Arm::Group => grouped_steps(runtime, &mut branches, steps),
    };
    runtime.synchronize()?;
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    let batched_steps = batched?;
    let tokens = branches
        .iter_mut()
        .map(|b| b.transcript.split_off(prefix.len()))
        .collect();
    Ok(ArmTiming {
        ms,
        tokens,
        batched_steps,
        serial_steps: steps as u64 - batched_steps,
    })
}

fn grouped_steps<B: Backend>(
    runtime: &mut Runtime<B>,
    branches: &mut [Branch<B>],
    steps: usize,
) -> Result<u64> {
    let mut batched = 0;
    for _ in 0..steps {
        batched += u64::from(step(runtime, branches)?);
    }
    Ok(batched)
}

#[derive(Debug)]
pub(super) struct SingleStreamUnavailable {
    pub step: usize,
}
impl std::fmt::Display for SingleStreamUnavailable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "batch-width-one unavailable: session is not batch-ready at decode step {}",
            self.step
        )
    }
}
impl std::error::Error for SingleStreamUnavailable {}

fn single_stream<B: Backend>(
    runtime: &mut Runtime<B>,
    branches: &mut [Branch<B>],
    path: SingleStreamPath,
    tokens: usize,
) -> Result<u64> {
    match path {
        SingleStreamPath::RunCall => run_call(runtime, &mut branches[0], tokens).map(|()| 0),
        SingleStreamPath::StepCalls => {
            for _ in 0..tokens {
                serial_step(runtime, branches)?;
            }
            Ok(0)
        }
        SingleStreamPath::BatchWidthOne => {
            for step in 0..tokens {
                width_one_step(runtime, branches, step)?;
            }
            Ok(tokens as u64)
        }
    }
}

fn width_one_step<B: Backend>(
    runtime: &mut Runtime<B>,
    branches: &mut [Branch<B>],
    step: usize,
) -> Result<()> {
    let branch = &branches[0];
    if !runtime.batch_session_ready(&branch.session, &branch.transcript, &branch.options) {
        return Err(Box::new(SingleStreamUnavailable { step }));
    }
    batch_step_chunk(runtime, branches)
}

fn run_call<B: Backend>(
    runtime: &mut Runtime<B>,
    branch: &mut Branch<B>,
    tokens: usize,
) -> Result<()> {
    let end = branch.transcript.len() + tokens;
    while branch.transcript.len() < end {
        let mut options = branch.options.clone();
        options.max_tokens = end - branch.transcript.len();
        let result = runtime.generate_session_tokens(
            &mut branch.session,
            &branch.transcript,
            options,
            |_| Ok(()),
            || false,
        )?;
        validate_run_result(runtime, &result, end - branch.transcript.len())?;
        branch.transcript.extend_from_slice(&result.tokens);
    }
    Ok(())
}

fn validate_run_result<B: Backend>(
    runtime: &Runtime<B>,
    result: &leone::GenerationResult,
    remaining: usize,
) -> Result<()> {
    if result.termination != leone::GenerationTermination::Completed
        || result.tokens.is_empty()
        || result.tokens.len() > remaining
    {
        return Err(invalid_input("run-call ended without completing decode").into());
    }
    if result.tokens.len() < remaining
        && !runtime
            .model()
            .stop_tokens()
            .contains(*result.tokens.last().unwrap())
    {
        return Err(invalid_input("short run-call did not end with a stop token").into());
    }
    Ok(())
}

/// Selects the shared batch path for a decode step.
///
/// The single stream uses the path selected by `--single-stream-path`.
pub(super) fn shared_step(count: usize, limit: usize, ready: bool) -> bool {
    count > 1 && count <= limit && ready
}

fn step<B: Backend>(runtime: &mut Runtime<B>, branches: &mut [Branch<B>]) -> Result<bool> {
    let ready = branches.iter().all(|branch| {
        runtime.batch_session_ready(&branch.session, &branch.transcript, &branch.options)
    });
    let recorded = shared_step(
        branches.len(),
        runtime.backend().max_batch_size().get(),
        ready,
    );
    if recorded {
        batch_step_chunk(runtime, branches)?;
    } else {
        serial_step(runtime, branches)?;
    }
    Ok(recorded)
}

fn batch_step_chunk<B: Backend>(
    runtime: &mut Runtime<B>,
    branches: &mut [Branch<B>],
) -> Result<()> {
    let mut inputs: Vec<_> = branches
        .iter_mut()
        .map(|branch| BatchSession {
            session: &mut branch.session,
            transcript: &branch.transcript,
            options: &branch.options,
        })
        .collect();
    let tokens = runtime.generate_session_batch_token(&mut inputs)?;
    if tokens.len() != branches.len() {
        return Err(invalid_input("batch decode did not emit one token per branch").into());
    }
    for (branch, token) in branches.iter_mut().zip(tokens) {
        branch.transcript.push(token.id);
    }
    Ok(())
}

fn serial_step<B: Backend>(runtime: &mut Runtime<B>, branches: &mut [Branch<B>]) -> Result<()> {
    for branch in branches {
        let result = runtime.generate_session_tokens(
            &mut branch.session,
            &branch.transcript,
            branch.options.clone(),
            |_| Ok(()),
            || false,
        )?;
        if result.tokens.len() != 1 {
            return Err(invalid_input("decode step did not emit exactly one token").into());
        }
        branch.transcript.push(result.tokens[0]);
    }
    Ok(())
}

fn digest_run<B: Backend>(
    runtime: &mut Runtime<B>,
    branches: &mut [Branch<B>],
    steps: usize,
) -> Result<Vec<Vec<Row>>> {
    let mut rows: Vec<Vec<Row>> = (0..branches.len()).map(|_| Vec::new()).collect();
    for branch in branches.iter_mut() {
        branch.session.set_logit_digests(LogitDigests::Enabled);
    }
    for _ in 0..steps {
        let recorded = step(runtime, branches)?;
        capture_rows(runtime, branches, &mut rows, recorded)?;
    }
    Ok(rows)
}

fn reference_run<B: Backend>(
    runtime: &mut Runtime<B>,
    branches: &mut [Branch<B>],
    steps: usize,
) -> Result<Vec<Vec<Row>>> {
    let mut rows: Vec<Vec<Row>> = (0..branches.len()).map(|_| Vec::new()).collect();
    for _ in 0..steps {
        serial_step(runtime, branches)?;
        capture_rows(runtime, branches, &mut rows, false)?;
    }
    Ok(rows)
}

fn capture_rows<B: Backend>(
    runtime: &mut Runtime<B>,
    branches: &[Branch<B>],
    rows: &mut [Vec<Row>],
    recorded: bool,
) -> Result<()> {
    for (branch, rows) in branches.iter().zip(rows) {
        let token = branch
            .transcript
            .last()
            .copied()
            .ok_or_else(|| invalid_input("decode step emitted no token"))?;
        rows.push(Row {
            token,
            digest: session_logit_digest(runtime, &branch.session, recorded, None)?,
        });
    }
    Ok(())
}

/// N2 result: each branch of an N-branch decode against the same branch decoded alone.
///
/// A row matches when its sampled token and its `sha256-tree-4k-1` logit digest are equal.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Equivalence {
    pub compared_rows: u64,
    pub mismatching_rows: u64,
    pub token_mismatches: u64,
    /// Branch index and decode step of the first mismatching row.
    pub first_mismatch: Option<(usize, usize)>,
}

pub(super) fn equivalence<B: Backend>(
    runtime: &mut Runtime<B>,
    parent: &GenerationSession<B>,
    prefix: &[u32],
    args: &Arguments,
    timed_tokens: &[Vec<u32>],
) -> Result<Equivalence> {
    let mut branches = fork(runtime, parent, prefix, args, args.branches, 0)?;
    let rows = digest_run(runtime, &mut branches, args.decode_tokens.get())?;
    drop(branches);
    if rows.len() != timed_tokens.len() {
        return Err(invalid_input("timing and digest runs emitted different branch counts").into());
    }
    let mut metric = Equivalence::default();
    for (index, rows) in rows.iter().enumerate() {
        check_tokens(
            index,
            &timed_tokens[index],
            rows.iter().map(|row| row.token),
        )?;
        let mut alone = fork(runtime, parent, prefix, args, 1, index)?;
        let reference = reference_run(runtime, &mut alone, args.decode_tokens.get())?;
        compare(&mut metric, index, rows, &reference[0]);
    }
    Ok(metric)
}

pub(super) fn check_tokens(
    branch: usize,
    timed: &[u32],
    expected: impl Iterator<Item = u32>,
) -> Result<()> {
    let mut actual = timed.iter().copied();
    for (step, token) in expected.enumerate() {
        if actual.next() != Some(token) {
            return Err(invalid_input(format!(
                "timed token mismatch at branch {branch} step {step}"
            ))
            .into());
        }
    }
    if actual.next().is_some() {
        return Err(invalid_input(format!("extra timed tokens at branch {branch}")).into());
    }
    Ok(())
}

fn compare(metric: &mut Equivalence, branch: usize, rows: &[Row], reference: &[Row]) {
    for step in 0..rows.len().max(reference.len()) {
        let actual = rows.get(step);
        let expected = reference.get(step);
        metric.compared_rows += 1;
        if actual != expected {
            metric.mismatching_rows += 1;
            metric.token_mismatches +=
                u64::from(actual.map(|r| r.token) != expected.map(|r| r.token));
            metric.first_mismatch.get_or_insert((branch, step));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logit_digest::fixture::hybrid_model;
    use leone::{CpuBackend, GenerateOptions, PrefillProgress, Sampler, Truncation};

    const PROMPT: &[u32] = &[1, 7, 3, 9];
    const STOP_TOKEN: u32 = 7;
    const STEPS: usize = 3;

    #[test]
    fn timed_streams_must_match_the_digest_pass_including_length() {
        for actual in [&[9, 7][..], &[9, 7, 4], &[9, 7, 3, 5]] {
            let error = check_tokens(4, actual, [9, 7, 3].into_iter()).unwrap_err();
            assert!(error.to_string().contains("branch 4"));
        }
        check_tokens(4, &[9, 7, 3], [9, 7, 3].into_iter()).unwrap();
    }

    #[test]
    fn n2_counts_bad_tokens_even_when_the_logits_match() {
        let row = |token| Row {
            token,
            digest: [0; 32],
        };
        let mut metric = Equivalence::default();
        compare(&mut metric, 2, &[row(0), row(1)], &[row(0), row(9)]);
        assert_eq!(metric.compared_rows, 2);
        assert_eq!(metric.mismatching_rows, 1);
        assert_eq!(metric.token_mismatches, 1);
        assert_eq!(metric.first_mismatch, Some((2, 1)));
    }

    #[test]
    fn n2_counts_a_row_once_when_both_token_and_digest_differ() {
        let row = |token, word| Row {
            token,
            digest: [word; 32],
        };
        let mut metric = Equivalence::default();
        compare(
            &mut metric,
            0,
            &[row(0, 1), row(1, 2)],
            &[row(0, 2), row(9, 3)],
        );
        assert_eq!(metric.mismatching_rows, 2);
        assert_eq!(metric.token_mismatches, 1);
        assert_eq!(metric.first_mismatch, Some((0, 0)));
    }

    #[test]
    fn n2_rejects_a_missing_row_on_either_side() {
        let row = [Row {
            token: 7,
            digest: [0; 32],
        }];
        for (observed, expected) in [(&row[..], &[][..]), (&[][..], &row[..])] {
            let mut metric = Equivalence::default();
            compare(&mut metric, 1, observed, expected);
            assert_eq!(metric.first_mismatch, Some((1, 0)));
        }
    }

    #[test]
    fn single_stream_paths_match_through_stop_token() {
        for options in [options(), sampled_options()] {
            assert_paths_through_stop(options);
        }
    }

    fn first_token(options: &GenerateOptions) -> u32 {
        let fixture = hybrid_model(None);
        let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
        let parent = prefetched(&mut runtime, PROMPT);
        let mut branches = branch_group(&mut runtime, &parent, options, 1);
        serial_step(&mut runtime, &mut branches).unwrap();
        branches[0].transcript[PROMPT.len()]
    }

    fn assert_paths_through_stop(options: GenerateOptions) {
        let stop = first_token(&options);
        let fixture = hybrid_model(Some(stop));
        let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
        let parent = prefetched(&mut runtime, PROMPT);
        let mut streams = Vec::new();
        for path in SingleStreamPath::ALL {
            let mut branches = branch_group(&mut runtime, &parent, &options, 1);
            // A fresh fork has no pending decode token for the batch API.
            serial_step(&mut runtime, &mut branches).unwrap();
            assert_eq!(branches[0].transcript[PROMPT.len()], stop);
            single_stream(&mut runtime, &mut branches, path, STEPS - 1).unwrap();
            streams.push(branches.remove(0).transcript);
        }
        assert_eq!(streams[0], streams[1]);
        assert_eq!(streams[0], streams[2]);
    }

    #[test]
    fn run_call_matches_steps_from_prefilled_parent() {
        let fixture = hybrid_model(Some(STOP_TOKEN));
        let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
        let parent = prefetched(&mut runtime, PROMPT);
        for options in [options(), sampled_options()] {
            let mut expected = branch_group(&mut runtime, &parent, &options, 1);
            let mut actual = branch_group(&mut runtime, &parent, &options, 1);
            single_stream(
                &mut runtime,
                &mut expected,
                SingleStreamPath::StepCalls,
                STEPS,
            )
            .unwrap();
            single_stream(&mut runtime, &mut actual, SingleStreamPath::RunCall, STEPS).unwrap();
            assert_eq!(actual[0].transcript, expected[0].transcript);
            assert_eq!(actual[0].transcript.len(), PROMPT.len() + STEPS);
        }
    }

    #[test]
    fn width_one_unready_is_typed_and_does_not_emit() {
        let fixture = hybrid_model(Some(STOP_TOKEN));
        let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
        let parent = prefetched(&mut runtime, PROMPT);
        let mut branches = branch_group(&mut runtime, &parent, &options(), 1);
        let error = single_stream(
            &mut runtime,
            &mut branches,
            super::super::SingleStreamPath::BatchWidthOne,
            STEPS,
        )
        .unwrap_err();
        assert!(error.downcast_ref::<SingleStreamUnavailable>().is_some());
        assert_eq!(branches[0].transcript, PROMPT);
    }

    #[test]
    fn hybrid_branch_digests_match_host_rows_through_stop_token() {
        let fixture = hybrid_model(Some(STOP_TOKEN));
        let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
        let parent = prefetched(&mut runtime, PROMPT);
        let options = options();
        let mut branches = branch_group(&mut runtime, &parent, &options, 2);
        let actual = digest_run(&mut runtime, &mut branches, STEPS).unwrap();
        assert!(actual.iter().all(|rows| rows.len() == STEPS));
        assert!(actual.iter().all(|rows| rows[0].token == STOP_TOKEN));
        let expected = host_rows(&mut runtime, &parent, &options, 2, STEPS);
        assert_eq!(actual, expected);
        assert!(branches
            .iter()
            .all(|branch| branch.session.logit_digests().is_empty()));
        drop(branches);
    }

    #[test]
    fn n2_reference_uses_serial_seeded_sampler() {
        let fixture = hybrid_model(Some(STOP_TOKEN));
        let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
        let parent = prefetched(&mut runtime, PROMPT);
        let options = sampled_options();
        let mut branches = branch_group(&mut runtime, &parent, &options, 1);
        for branch in &mut branches {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        let rows = reference_run(&mut runtime, &mut branches, STEPS).unwrap();
        assert_eq!(rows[0].len(), STEPS);
        assert_eq!(rows, host_rows(&mut runtime, &parent, &options, 1, STEPS));
        assert!(branches
            .iter()
            .all(|branch| branch.session.logit_digests().is_empty()));
    }

    #[test]
    fn grouped_step_policy_reports_first_oversized_and_fallback_routes() {
        assert!(!shared_step(2, 4, false));
        assert!(!shared_step(5, 4, true));
        assert!(shared_step(2, 4, true));
    }

    #[test]
    fn cpu_step_uses_serial_digest_fallback_for_each_route() {
        let fixture = hybrid_model(Some(STOP_TOKEN));
        let mut runtime = Runtime::load(CpuBackend::new(), fixture.path()).unwrap();
        let parent = prefetched(&mut runtime, PROMPT);
        let options = options();

        let mut first = branch_group(&mut runtime, &parent, &options, 2);
        assert!(!first.iter().all(|branch| {
            runtime.batch_session_ready(&branch.session, &branch.transcript, &branch.options)
        }));
        for branch in &mut first {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        assert!(!step(&mut runtime, &mut first).unwrap());
        assert!(first
            .iter()
            .all(|branch| branch.session.logit_digests().is_empty()));

        let mut oversized = branch_group(&mut runtime, &parent, &options, 2);
        assert!(!step(&mut runtime, &mut oversized).unwrap());
        assert!(oversized.iter().all(|branch| {
            runtime.batch_session_ready(&branch.session, &branch.transcript, &branch.options)
        }));
        for branch in &mut oversized {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        assert!(!step(&mut runtime, &mut oversized).unwrap());
        assert!(oversized
            .iter()
            .all(|branch| branch.session.logit_digests().is_empty()));

        let mut fallback = branch_group(&mut runtime, &parent, &options, 2);
        assert!(!step(&mut runtime, &mut fallback).unwrap());
        assert!(fallback.iter().all(|branch| {
            runtime.batch_session_ready(&branch.session, &branch.transcript, &branch.options)
        }));
        for branch in &mut fallback {
            branch.options.logit_capture = leone::LogitCapture::Top(NonZeroUsize::MIN);
        }
        assert!(!fallback.iter().all(|branch| {
            runtime.batch_session_ready(&branch.session, &branch.transcript, &branch.options)
        }));
        for branch in &mut fallback {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        assert!(!step(&mut runtime, &mut fallback).unwrap());
        let mut rows = (0..fallback.len()).map(|_| Vec::new()).collect::<Vec<_>>();
        capture_rows(&mut runtime, &fallback, &mut rows, false).unwrap();
        assert!(fallback
            .iter()
            .all(|branch| branch.session.logit_digests().is_empty()));
        let expected = host_rows(&mut runtime, &parent, &options, 2, 2);
        for (actual, expected) in rows.iter().zip(&expected) {
            assert_eq!(&actual[0], &expected[1]);
        }
    }

    fn prefetched(
        runtime: &mut Runtime<CpuBackend>,
        prompt: &[u32],
    ) -> GenerationSession<CpuBackend> {
        let mut session = GenerationSession::new();
        let mut options = options();
        options.prefill_chunk_tokens = prompt.len();
        let mut pending = runtime
            .begin_prefill(&mut session, prompt, options)
            .unwrap();
        loop {
            let budget = pending.minimum_budget();
            pending = match runtime.advance_prefill(pending, budget, || false).unwrap() {
                PrefillProgress::Pending(next) => next,
                PrefillProgress::Ready(ready) => {
                    runtime.finish_prefill(ready, &mut session).unwrap();
                    return session;
                }
                PrefillProgress::Cancelled(_) => panic!("fixture prefill was cancelled"),
            };
        }
    }

    fn branch_group(
        runtime: &mut Runtime<CpuBackend>,
        parent: &GenerationSession<CpuBackend>,
        options: &GenerateOptions,
        count: usize,
    ) -> Vec<Branch<CpuBackend>> {
        runtime
            .fork_branches(
                parent,
                NonZeroUsize::new(count).unwrap(),
                NonZeroUsize::new(STEPS).unwrap(),
            )
            .unwrap()
            .into_iter()
            .map(|session| Branch {
                session,
                transcript: PROMPT.to_vec(),
                options: options.clone(),
            })
            .collect()
    }

    fn options() -> GenerateOptions {
        GenerateOptions {
            decode_execution: leone::DecodeExecution::Eager,
            ..GenerateOptions::greedy(1)
        }
    }

    fn sampled_options() -> GenerateOptions {
        GenerateOptions {
            sampler: Sampler::temperature(0.8).then(Truncation::TopP(0.95)),
            seed: 0,
            ..options()
        }
    }

    fn host_rows(
        runtime: &mut Runtime<CpuBackend>,
        parent: &GenerationSession<CpuBackend>,
        options: &GenerateOptions,
        count: usize,
        steps: usize,
    ) -> Vec<Vec<Row>> {
        let mut branches = branch_group(runtime, parent, options, count);
        let mut output: Vec<Vec<Row>> = (0..count).map(|_| Vec::new()).collect();
        let mut logits = vec![0.0; runtime.vocab_size()];
        for (branch, rows) in branches.iter_mut().zip(&mut output) {
            for _ in 0..steps {
                let result = runtime
                    .generate_session_tokens(
                        &mut branch.session,
                        &branch.transcript,
                        branch.options.clone(),
                        |_| Ok(()),
                        || false,
                    )
                    .unwrap();
                assert_eq!(result.tokens.len(), 1);
                branch.transcript.push(result.tokens[0]);
                runtime
                    .read_session_logits(&branch.session, &mut logits)
                    .unwrap();
                rows.push(Row {
                    token: result.tokens[0],
                    digest: leone::backend::fallback::logit_digest(&logits),
                });
            }
        }
        output
    }
}
