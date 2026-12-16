use super::hybrid_session_tests::fixture_runtime;
use super::*;
use crate::cpu::SamplingEvent;
use crate::model::hybrid_forward::tests::with_fixture;
use crate::{CpuBackend, Truncation};

const PROMPT: &[u32] = &[1, 7, 3];
const STEPS: usize = 8;

#[test]
fn device_sampling_gate_chain_matches_each_single_stream() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let policies = (0..5)
            .map(|seed| GenerateOptions {
                sampler: Sampler::temperature(0.8)
                    .then(Truncation::TopK(NonZeroUsize::new(40).unwrap()))
                    .then(Truncation::TopP(0.95))
                    .then(Truncation::MinP(0.05)),
                ..options(seed)
            })
            .collect();
        let (_parent, mut branches) = branches(&mut runtime, policies);
        for branch in &mut branches {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        let mut expected = vec![Vec::new(); branches.len()];
        for _ in 0..STEPS {
            runtime.backend.sampling_events = Some(Vec::new());
            let before = runtime.backend.device_to_host_transfers();
            step(&mut runtime, &mut branches);
            // The CPU sampler reads the destination and each row before selection readback.
            assert_eq!(
                runtime.backend.device_to_host_transfers() - before,
                branches.len() as u64 + 2
            );
            let events = runtime.backend.sampling_events.take().unwrap();
            assert_eq!(
                events.last(),
                Some(&SamplingEvent::ReadU32(10 * branches.len()))
            );
            check_current_digests(&mut runtime, &branches, &mut expected);
        }
        assert!(runtime.sampler_workers.is_none());
    });
}

#[test]
fn greedy_batch_commits_raw_digests_in_one_readback() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let policies = (0..5)
            .map(|seed| GenerateOptions {
                sampler: Sampler::greedy(),
                ..options(seed)
            })
            .collect();
        let (_parent, mut branches) = branches(&mut runtime, policies);
        for branch in &mut branches {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        let mut expected = vec![Vec::new(); branches.len()];
        for _ in 0..2 {
            for (branch, history) in branches.iter().zip(&mut expected) {
                history.push(independent_digest(&mut runtime, branch));
            }
            let before = runtime.backend.device_to_host_transfers();
            step(&mut runtime, &mut branches);
            for (branch, history) in branches.iter().zip(&expected) {
                assert_eq!(branch.session.logit_digests(), history.as_slice());
            }
            assert_eq!(runtime.backend.device_to_host_transfers() - before, 1);
        }
    });
}

struct Branch {
    session: GenerationSession<CpuBackend>,
    transcript: Vec<u32>,
    options: GenerateOptions,
    expected: Vec<u32>,
}

fn options(seed: u64) -> GenerateOptions {
    GenerateOptions {
        sampler: Sampler::temperature(0.8).then(Truncation::TopP(0.95)),
        seed,
        kv_cache_dtype: KvCacheDtype::F16,
        decode_execution: DecodeExecution::Eager,
        ..GenerateOptions::greedy(1)
    }
}

fn generate(
    runtime: &mut Runtime<CpuBackend>,
    session: &mut GenerationSession<CpuBackend>,
    transcript: &[u32],
    options: &GenerateOptions,
    count: usize,
) -> Vec<u32> {
    runtime
        .generate_session_tokens(
            session,
            transcript,
            GenerateOptions {
                max_tokens: count,
                ..options.clone()
            },
            |_| Ok(()),
            || false,
        )
        .unwrap()
        .tokens
}

fn branches(
    runtime: &mut Runtime<CpuBackend>,
    policies: Vec<GenerateOptions>,
) -> (GenerationSession<CpuBackend>, Vec<Branch>) {
    let (parent, mut branches) = retained_branches(runtime, policies);
    sample_retained(runtime, &mut branches);
    (parent, branches)
}

pub(super) fn prefill_parent(runtime: &mut Runtime<CpuBackend>) -> GenerationSession<CpuBackend> {
    let mut parent = GenerationSession::new();
    let pending = runtime
        .begin_prefill(&mut parent, PROMPT, options(0))
        .unwrap();
    let budget = NonZeroUsize::new(PROMPT.len()).unwrap();
    let PrefillProgress::Ready(ready) = runtime.advance_prefill(pending, budget, || false).unwrap()
    else {
        panic!("complete parent prefill");
    };
    runtime.finish_prefill(ready, &mut parent).unwrap();
    parent
}

fn retained_branches(
    runtime: &mut Runtime<CpuBackend>,
    policies: Vec<GenerateOptions>,
) -> (GenerationSession<CpuBackend>, Vec<Branch>) {
    runtime.backend.set_test_batch_size(8);
    let parent = prefill_parent(runtime);
    let children = runtime
        .fork_branches(
            &parent,
            NonZeroUsize::new(policies.len()).unwrap(),
            NonZeroUsize::new(STEPS).unwrap(),
        )
        .unwrap();
    let branches = children
        .into_iter()
        .zip(policies)
        .map(|(session, options)| {
            let mut oracle = runtime.fork_session(&parent).unwrap();
            let expected = generate(runtime, &mut oracle, PROMPT, &options, STEPS + 1);
            let mut first_oracle = runtime.fork_session(&parent).unwrap();
            assert_eq!(
                generate(runtime, &mut first_oracle, PROMPT, &options, 1),
                expected[..1]
            );
            Branch {
                session,
                transcript: PROMPT.to_vec(),
                options,
                expected,
            }
        })
        .collect();
    (parent, branches)
}

fn batch_inputs(branches: &mut [Branch]) -> Vec<BatchSession<'_, CpuBackend>> {
    branches
        .iter_mut()
        .map(|branch| BatchSession {
            session: &mut branch.session,
            transcript: &branch.transcript,
            options: &branch.options,
        })
        .collect()
}

fn sample_retained(runtime: &mut Runtime<CpuBackend>, branches: &mut [Branch]) -> Vec<u32> {
    let before = branches
        .iter()
        .map(|branch| fingerprints(runtime, &branch.session))
        .collect::<Vec<_>>();
    let mut inputs = batch_inputs(branches);
    for input in &inputs {
        assert!(runtime.retained_session_ready(input.session, input.transcript, input.options));
    }
    let tokens = runtime.sample_session_batch_retained(&mut inputs).unwrap();
    for (branch, before) in branches.iter().zip(before) {
        assert_eq!(fingerprints(runtime, &branch.session), before);
        assert_eq!(
            branch.session.retained_logits_position,
            Some(branch.transcript.len())
        );
    }
    record_tokens(branches, tokens)
}

fn step(runtime: &mut Runtime<CpuBackend>, branches: &mut [Branch]) -> Vec<u32> {
    let mut inputs = batch_inputs(branches);
    for input in &inputs {
        assert!(runtime.batch_session_ready(input.session, input.transcript, input.options));
    }
    let tokens = runtime.generate_session_batch_token(&mut inputs).unwrap();
    record_tokens(branches, tokens)
}

fn record_tokens(branches: &mut [Branch], tokens: Vec<GeneratedToken>) -> Vec<u32> {
    assert_eq!(tokens.len(), branches.len());
    for (branch, token) in branches.iter_mut().zip(&tokens) {
        let index = branch.transcript.len() - PROMPT.len();
        assert_eq!(
            token.id, branch.expected[index],
            "seed {}, step {index}",
            branch.options.seed
        );
        assert_eq!(branch.session.evaluated_tokens(), branch.transcript);
        branch.transcript.push(token.id);
    }
    tokens.into_iter().map(|token| token.id).collect()
}

#[test]
fn five_sampled_branches_equal_single_streams() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = branches(&mut runtime, (0..5).map(options).collect());
        for _ in 0..STEPS {
            step(&mut runtime, &mut branches);
        }
    });
}

#[test]
fn mixed_greedy_and_sampled_branches_equal_single_streams() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut policies = (0..5).map(options).collect::<Vec<_>>();
        policies[2].sampler = Sampler::greedy();
        policies[3].penalties.repetition = 1.2;
        policies[3].penalties.presence = 0.3;
        let (_parent, mut branches) = branches(&mut runtime, policies);
        for _ in 0..STEPS {
            step(&mut runtime, &mut branches);
        }
    });
}

#[test]
fn shrinking_batch_and_parent_eviction_preserve_children() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (parent, mut branches) = branches(&mut runtime, (0..5).map(options).collect());
        for branch in &mut branches {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        let mut narrow = branches
            .iter()
            .map(|branch| fork_branch(&mut runtime, branch))
            .collect::<Vec<_>>();
        for _ in 0..3 {
            step(&mut runtime, &mut branches);
            step_each(&mut runtime, &mut narrow);
        }
        drop(parent);
        drop(branches.remove(2));
        drop(narrow.remove(2));
        for _ in 3..STEPS {
            step(&mut runtime, &mut branches);
            step_each(&mut runtime, &mut narrow);
        }
        assert_same_digests(&branches, &narrow);
    });
}

fn check_current_digests(
    runtime: &mut Runtime<CpuBackend>,
    branches: &[Branch],
    expected: &mut [Vec<[u8; 32]>],
) {
    assert_eq!(branches.len(), expected.len());
    for (branch, history) in branches.iter().zip(expected) {
        history.push(retained_digest(runtime, branch));
        assert_eq!(branch.session.logit_digests(), history.as_slice());
    }
}

fn fork_branch(runtime: &mut Runtime<CpuBackend>, branch: &Branch) -> Branch {
    Branch {
        session: runtime.fork_session(&branch.session).unwrap(),
        transcript: branch.transcript.clone(),
        options: branch.options.clone(),
        expected: branch.expected.clone(),
    }
}

fn independent_digest(runtime: &mut Runtime<CpuBackend>, branch: &Branch) -> [u8; 32] {
    let mut session = runtime.fork_session(&branch.session).unwrap();
    let Some(SequenceState::Hybrid(state)) = session.state.as_mut() else {
        panic!("hybrid state");
    };
    let Some(SessionBuffers::Hybrid(buffers)) = session.activations.as_mut() else {
        panic!("hybrid buffers");
    };
    crate::model::hybrid_forward::rows::forward_rows(
        &mut runtime.backend,
        &runtime.model.weights,
        crate::model::hybrid_forward::rows::RowPlan::Decode {
            sequences: &mut [state],
        },
        buffers,
        &[*branch.transcript.last().unwrap()],
    )
    .unwrap();
    let mut row = vec![0.0; runtime.model.config.vocab_size];
    runtime
        .backend
        .read_f32(buffers.logits(1).unwrap().buffer(), &mut row)
        .unwrap();
    crate::backend::fallback::logit_digest(&row)
}

#[test]
fn digests_equal_width_one_and_independent_raw_rows() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut wide) = branches(&mut runtime, (0..5).map(options).collect());
        for branch in &mut wide {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        let mut narrow = wide
            .iter()
            .map(|branch| fork_branch(&mut runtime, branch))
            .collect::<Vec<_>>();
        let first = wide
            .iter()
            .map(|branch| independent_digest(&mut runtime, branch))
            .collect::<Vec<_>>();
        for _ in 0..STEPS {
            step(&mut runtime, &mut wide);
            step_each(&mut runtime, &mut narrow);
        }
        for ((wide, narrow), first) in wide.iter().zip(&narrow).zip(first) {
            assert_eq!(wide.transcript, narrow.transcript);
            assert_eq!(wide.session.logit_digests(), narrow.session.logit_digests());
            assert_eq!(wide.session.logit_digests().len(), STEPS);
            assert_eq!(wide.session.logit_digests()[0], first);
        }
    });
}

#[test]
fn greedy_device_paths_agree_with_digests_enabled() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let policies = (0..5)
            .map(|seed| GenerateOptions {
                sampler: Sampler::greedy(),
                ..options(seed)
            })
            .collect();
        let (_parent, mut device) = branches(&mut runtime, policies);
        let mut host = device
            .iter()
            .map(|branch| fork_branch(&mut runtime, branch))
            .collect::<Vec<_>>();
        for branch in &mut host {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        for _ in 0..STEPS {
            assert_eq!(
                step(&mut runtime, &mut device),
                step(&mut runtime, &mut host)
            );
        }
        assert!(runtime.sampler_workers.is_none());
        assert!(device
            .iter()
            .all(|branch| branch.session.logit_digests().is_empty()));
        assert!(host
            .iter()
            .all(|branch| branch.session.logit_digests().len() == STEPS));
    });
}

#[test]
fn nested_fork_preserves_history_and_single_stream_tokens() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = branches(&mut runtime, (0..5).map(options).collect());
        branches[1].session.set_logit_digests(LogitDigests::Enabled);
        for _ in 0..3 {
            step(&mut runtime, &mut branches);
        }
        let child = fork_branch(&mut runtime, &branches[1]);
        assert_eq!(
            child.session.logit_digests(),
            branches[1].session.logit_digests()
        );
        let mut oracle = runtime.fork_session(&child.session).unwrap();
        let expected = generate(
            &mut runtime,
            &mut oracle,
            &child.transcript,
            &child.options,
            STEPS - 3,
        );
        assert_eq!(expected, child.expected[4..]);
        branches.push(child);
        for _ in 3..STEPS {
            step(&mut runtime, &mut branches);
        }
        assert_eq!(branches[1].transcript, branches[5].transcript);
        assert_eq!(
            branches[1].session.logit_digests(),
            branches[5].session.logit_digests()
        );
    });
}

#[test]
fn penalties_and_mirostat_remain_per_row() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut policies = (0..5).map(options).collect::<Vec<_>>();
        policies[0].penalties.repetition = 1.2;
        policies[0].penalties.presence = 0.3;
        policies[1].penalties.frequency = 0.1;
        policies[2].mirostat = Some(MirostatConfig::new(2.0, 0.1).unwrap());
        policies[3].mirostat = Some(MirostatConfig::new(3.0, 0.2).unwrap());
        policies[4].sampler = Sampler::greedy();
        policies[4].penalties.repetition = 1.1;
        let (_parent, mut branches) = branches(&mut runtime, policies);
        let raw = independent_digest(&mut runtime, &branches[0]);
        branches[0].session.set_logit_digests(LogitDigests::Enabled);
        let mut expected = [Vec::new()];
        for _ in 0..STEPS {
            let before = runtime.backend.device_to_host_transfers();
            step(&mut runtime, &mut branches);
            assert_eq!(runtime.backend.device_to_host_transfers() - before, 1);
            check_current_digests(&mut runtime, &branches[..1], &mut expected);
            assert!(branches[1..]
                .iter()
                .all(|branch| branch.session.logit_digests().is_empty()));
        }
        assert_eq!(branches[0].session.logit_digests()[0], raw);
        assert!(runtime.sampler_workers.is_some());
    });
}

fn fingerprints(
    runtime: &mut Runtime<CpuBackend>,
    session: &GenerationSession<CpuBackend>,
) -> Vec<BufferSnapshot> {
    let mut snapshots = Vec::new();
    let state = session.state.as_ref().unwrap();
    if let SequenceState::Hybrid(state) = state {
        snapshots.push(
            runtime
                .backend
                .download_buffer(state.slab().buffer())
                .unwrap(),
        );
        for span in state.attention().read_spans(0).unwrap() {
            snapshots.push(runtime.backend.download_buffer(span.key()).unwrap());
            snapshots.push(runtime.backend.download_buffer(span.value()).unwrap());
        }
    }
    snapshots.push(
        runtime
            .backend
            .download_buffer(session.activations.as_ref().unwrap().logits())
            .unwrap(),
    );
    snapshots
}

fn assert_cohort_rejected(runtime: &mut Runtime<CpuBackend>, branches: &mut [Branch]) {
    let before = branches
        .iter()
        .map(|branch| {
            (
                branch.session.checkpoint(),
                fingerprints(runtime, &branch.session),
                branch.session.retained_logits_position,
            )
        })
        .collect::<Vec<_>>();
    let mut inputs = batch_inputs(branches);
    let error = runtime
        .generate_session_batch_token(&mut inputs)
        .unwrap_err();
    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Unchanged)
    );
    assert!(
        matches!(error, RuntimeError::SessionFailure { source, .. } if matches!(*source, RuntimeError::BatchUnavailable(_)))
    );
    for (branch, (checkpoint, buffers, position)) in branches.iter().zip(before) {
        assert_eq!(branch.session.checkpoint(), checkpoint);
        assert_eq!(fingerprints(runtime, &branch.session), buffers);
        assert_eq!(branch.session.retained_logits_position, position);
    }
}

#[test]
fn dense_and_hybrid_cohort_rejection_changes_no_state() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = branches(&mut runtime, vec![options(0)]);
        let mut dense = super::tests::cycle_runtime();
        let mut session = GenerationSession::new();
        let options = GenerateOptions {
            decode_execution: DecodeExecution::Eager,
            ..GenerateOptions::greedy(1)
        };
        let mut transcript = vec![0, 1, 2, 3];
        transcript.extend(generate(
            &mut dense,
            &mut session,
            &transcript.clone(),
            &options,
            1,
        ));
        branches.push(Branch {
            session,
            transcript,
            options,
            expected: Vec::new(),
        });
        assert_cohort_rejected(&mut runtime, &mut branches);
        branches.reverse();
        assert_cohort_rejected(&mut runtime, &mut branches);
    });
}

#[test]
fn hybrid_kv_dtype_cohort_rejection_changes_no_state() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = branches(&mut runtime, vec![options(0)]);
        let options = GenerateOptions {
            kv_cache_dtype: KvCacheDtype::F32,
            ..options(1)
        };
        let mut session = GenerationSession::new();
        let mut transcript = PROMPT.to_vec();
        transcript.extend(generate(&mut runtime, &mut session, PROMPT, &options, 1));
        branches.push(Branch {
            session,
            transcript,
            options,
            expected: Vec::new(),
        });
        assert_cohort_rejected(&mut runtime, &mut branches);
    });
}

#[test]
fn failed_capacity_fork_creates_no_children() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (parent, _branches) = branches(&mut runtime, vec![options(0)]);
        let before = fingerprints(&mut runtime, &parent);
        let memory = runtime.backend.memory_accounting();
        let capacity = parent
            .state
            .as_ref()
            .unwrap()
            .attention()
            .shape
            .max_context();
        let error = runtime
            .fork_branches(
                &parent,
                NonZeroUsize::new(5).unwrap(),
                NonZeroUsize::new(capacity).unwrap(),
            )
            .unwrap_err();
        assert!(matches!(error, RuntimeError::ContextCapacity { .. }));
        assert_eq!(
            runtime.backend.memory_accounting().allocations,
            memory.allocations
        );
        assert_eq!(
            runtime.backend.memory_accounting().live_bytes,
            memory.live_bytes
        );
        assert_eq!(fingerprints(&mut runtime, &parent), before);
    });
}

#[test]
fn forward_error_quarantines_every_hybrid_row() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (parent, mut branches) = branches(&mut runtime, (0..5).map(options).collect());
        let before = fingerprints(&mut runtime, &parent);
        *branches[2].transcript.last_mut().unwrap() = runtime.vocab_size() as u32;
        let mut inputs = batch_inputs(&mut branches);
        let error = runtime
            .generate_session_batch_token(&mut inputs)
            .unwrap_err();
        assert_eq!(
            error.session_failure_effect(),
            Some(SessionFailureEffect::Quarantine)
        );
        for branch in &branches {
            assert!(!runtime.batch_session_ready(
                &branch.session,
                &branch.transcript,
                &branch.options
            ));
            assert!(runtime.fork_session(&branch.session).is_err());
            assert!(branch.session.is_empty());
        }
        assert_eq!(fingerprints(&mut runtime, &parent), before);
    });
}

#[test]
fn digests_and_retained_logits_survive_fork_and_snapshots() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let policy = GenerateOptions {
            sampler: Sampler::greedy(),
            ..options(0)
        };
        let (_parent, mut branches) = branches(&mut runtime, vec![policy]);
        branches[0].session.set_logit_digests(LogitDigests::Enabled);
        step(&mut runtime, &mut branches);
        let branch = &mut branches[0];
        let before = fingerprints(&mut runtime, &branch.session);
        let mut child = runtime.fork_session(&branch.session).unwrap();
        let history = branch.session.logit_digests().to_vec();
        assert_eq!(child.logit_digests(), history);
        assert_eq!(fingerprints(&mut runtime, &child), before);
        let mut row = vec![0.0; runtime.vocab_size()];
        let position = runtime.read_session_logits(&child, &mut row).unwrap();
        assert_eq!(position, child.evaluated_tokens().len());
        assert_eq!(crate::backend::fallback::logit_digest(&row), history[0]);
        let transcript = child.evaluated_tokens().to_vec();
        assert_eq!(
            generate(&mut runtime, &mut child, &transcript, &branch.options, 1),
            branch.transcript[PROMPT.len() + 1..]
        );
        let checkpoint = branch.session.checkpoint();
        let mut restored = GenerationSession::<CpuBackend>::new();
        restored.restore(checkpoint);
        assert_eq!(restored.logit_digests(), history);
        assert_eq!(restored.logit_digest_mode, LogitDigests::Enabled);
        let hibernated = runtime.hibernate_session(&mut branch.session).unwrap();
        branch.session = runtime.wake_session(&hibernated).unwrap();
        assert_eq!(branch.session.logit_digests(), history);
        assert_eq!(branch.session.logit_digest_mode, LogitDigests::Enabled);
        assert_eq!(fingerprints(&mut runtime, &branch.session), before);
        step(&mut runtime, &mut branches);
        assert_eq!(branches[0].session.logit_digests().len(), 2);
    });
}

#[test]
fn failed_later_fork_releases_earlier_children() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (parent, _branches) = branches(&mut runtime, vec![options(0)]);
        let before = fingerprints(&mut runtime, &parent);
        let allocations = runtime.backend.memory_accounting().allocations;
        let child = runtime.fork_session(&parent).unwrap();
        let per_fork = runtime.backend.memory_accounting().allocations - allocations;
        drop(child);
        let live = runtime.backend.memory_accounting().live_bytes;
        runtime.backend.fail_allocations_after(per_fork as usize);
        let result = runtime.fork_branches(
            &parent,
            NonZeroUsize::new(5).unwrap(),
            NonZeroUsize::new(STEPS).unwrap(),
        );
        runtime.backend.clear_allocation_failure();
        assert!(result.is_err());
        assert_eq!(runtime.backend.memory_accounting().live_bytes, live);
        assert_eq!(fingerprints(&mut runtime, &parent), before);
    });
}

#[test]
fn ignored_stop_token_keeps_one_read_per_step_and_ordered_digests() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let policies = (0..3)
            .map(|seed| GenerateOptions {
                sampler: Sampler::greedy(),
                ..options(seed)
            })
            .collect();
        let (_parent, mut branches) = branches(&mut runtime, policies);
        step(&mut runtime, &mut branches[1..]);
        for branch in &mut branches {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        let mut expected = vec![Vec::new(); branches.len()];
        for index in 0..3 {
            if index == 1 {
                runtime
                    .model
                    .set_test_stop_tokens(StopTokenSet::Single(branches[0].expected[index + 1]));
            }
            let before = runtime.backend.device_to_host_transfers();
            let tokens = step(&mut runtime, &mut branches);
            assert_eq!(runtime.backend.device_to_host_transfers() - before, 1);
            assert_eq!(tokens.len(), branches.len());
            if index == 1 {
                assert!(runtime.model.stop_tokens().contains(tokens[0]));
            }
            check_current_digests(&mut runtime, &branches, &mut expected);
        }
    });
}

#[test]
fn stop_tokens_have_digests_and_disabling_preserves_history() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = branches(&mut runtime, vec![options(0)]);
        let expected = branches[0].expected[1];
        let digest = independent_digest(&mut runtime, &branches[0]);
        runtime.model.set_test_stop_tokens(StopTokenSet::Pair([
            expected,
            (expected + 1) % runtime.vocab_size() as u32,
        ]));
        branches[0].session.set_logit_digests(LogitDigests::Enabled);
        assert_eq!(step(&mut runtime, &mut branches), [expected]);
        assert_eq!(branches[0].session.logit_digests(), [digest]);
        branches[0]
            .session
            .set_logit_digests(LogitDigests::Disabled);
        step(&mut runtime, &mut branches);
        assert_eq!(branches[0].session.logit_digests(), [digest]);
        branches[0].session.set_logit_digests(LogitDigests::Enabled);
        let next = independent_digest(&mut runtime, &branches[0]);
        step(&mut runtime, &mut branches);
        assert_eq!(branches[0].session.logit_digests(), [digest, next]);
    });
}

#[test]
fn digest_mode_survives_initial_generation_and_checkpoint_replay() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut session = GenerationSession::new();
        session.set_logit_digests(LogitDigests::Enabled);
        let policy = options(2);
        let first = generate(&mut runtime, &mut session, PROMPT, &policy, 1);
        assert_eq!(session.logit_digest_mode, LogitDigests::Enabled);
        let mut oracle = runtime.fork_session(&session).unwrap();
        let expected = generate(&mut runtime, &mut oracle, PROMPT, &policy, STEPS + 1);
        let mut transcript = PROMPT.to_vec();
        transcript.extend(first);
        let mut branch = Branch {
            session,
            transcript,
            options: policy,
            expected,
        };
        step(&mut runtime, std::slice::from_mut(&mut branch));
        let history = branch.session.logit_digests().to_vec();
        let mut child = runtime.fork_session(&branch.session).unwrap();
        for prompt in [&branch.transcript[..], &[2, 7, 3]] {
            generate(&mut runtime, &mut child, prompt, &branch.options, 1);
            assert_eq!(child.logit_digests(), history);
            assert_eq!(child.logit_digest_mode, LogitDigests::Enabled);
        }
        let checkpoint = branch.session.checkpoint();
        branch.session.restore(checkpoint);
        let next = generate(
            &mut runtime,
            &mut branch.session,
            &branch.transcript,
            &branch.options,
            1,
        );
        assert_eq!(next, branch.expected[2..3]);
        assert_eq!(branch.session.logit_digests(), history);
        branch.transcript.extend(next);
        step(&mut runtime, std::slice::from_mut(&mut branch));
        assert_eq!(branch.session.logit_digests().len(), 2);
    });
}

#[test]
fn hybrid_readiness_checks_buffers_history_and_options() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = branches(&mut runtime, vec![options(0)]);
        let branch = &mut branches[0];
        let buffers = branch.session.activations.take();
        assert!(!runtime.batch_session_ready(&branch.session, &branch.transcript, &branch.options));
        branch.session.activations = buffers;
        let mut wrong_prefix = branch.transcript.clone();
        wrong_prefix[0] += 1;
        assert!(!runtime.batch_session_ready(&branch.session, &wrong_prefix, &branch.options));
        assert!(!runtime.batch_session_ready(&branch.session, PROMPT, &branch.options));
        let capture = GenerateOptions {
            logit_capture: LogitCapture::Top(NonZeroUsize::MIN),
            ..branch.options.clone()
        };
        assert!(!runtime.batch_session_ready(&branch.session, &branch.transcript, &capture));
        assert!(runtime.batch_session_ready(&branch.session, &branch.transcript, &branch.options));
    });
}

#[test]
fn retained_digest_starts_at_prefill_and_matches_width_one_through_stop() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (parent, mut wide) = retained_branches(&mut runtime, (0..5).map(options).collect());
        let mut logits = vec![0.0; runtime.vocab_size()];
        assert_eq!(
            runtime.read_session_logits(&parent, &mut logits).unwrap(),
            PROMPT.len()
        );
        let digest = crate::backend::fallback::logit_digest(&logits);
        for branch in &mut wide {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        let mut narrow = wide
            .iter()
            .map(|branch| fork_branch(&mut runtime, branch))
            .collect::<Vec<_>>();
        runtime.model.set_test_stop_tokens(StopTokenSet::Pair([
            wide[0].expected[0],
            wide[0].expected[STEPS],
        ]));
        sample_retained(&mut runtime, &mut wide);
        for branch in &wide {
            assert_eq!(branch.session.logit_digests(), [digest]);
        }
        for branch in &mut narrow {
            sample_retained(&mut runtime, std::slice::from_mut(branch));
            assert_eq!(branch.session.logit_digests(), [digest]);
        }
        for _ in 0..STEPS {
            step(&mut runtime, &mut wide);
            step_each(&mut runtime, &mut narrow);
        }
        for (wide, narrow) in wide.iter().zip(narrow) {
            assert_eq!(wide.session.logit_digests(), narrow.session.logit_digests());
            assert_eq!(wide.session.logit_digests().len(), STEPS + 1);
            assert_eq!(wide.session.logit_digests()[0], digest);
        }
    });
}

#[test]
fn retained_greedy_argmax_agrees_with_digests_enabled() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let policies = (0..5)
            .map(|seed| GenerateOptions {
                sampler: Sampler::greedy(),
                ..options(seed)
            })
            .collect();
        let (_parent, mut device) = retained_branches(&mut runtime, policies);
        let mut host = device
            .iter()
            .map(|branch| fork_branch(&mut runtime, branch))
            .collect::<Vec<_>>();
        for branch in &mut host {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        runtime.backend.sampling_events = Some(Vec::new());
        let device_tokens = sample_retained(&mut runtime, &mut device);
        let events = runtime.backend.sampling_events.take().unwrap();
        assert_greedy_readback(&events, device.len(), device.len());
        runtime.backend.sampling_events = Some(Vec::new());
        assert_eq!(sample_retained(&mut runtime, &mut host), device_tokens);
        let events = runtime.backend.sampling_events.take().unwrap();
        assert_greedy_readback(&events, host.len(), 9 * host.len());
        for branch in &host {
            assert_eq!(
                branch.session.logit_digests(),
                [retained_digest(&mut runtime, branch)]
            );
        }
        assert!(runtime.sampler_workers.is_none());
        assert_eq!(
            step(&mut runtime, &mut device),
            step(&mut runtime, &mut host)
        );
    });
}

fn assert_greedy_readback(events: &[SamplingEvent], rows: usize, words: usize) {
    assert_eq!(events.len(), rows + 1);
    assert!(events[..rows]
        .iter()
        .all(|event| *event == SamplingEvent::Argmax));
    assert_eq!(events[rows], SamplingEvent::ReadU32(words));
}

fn assert_retained_unchanged_error(
    runtime: &mut Runtime<CpuBackend>,
    branches: &mut [Branch],
) -> RuntimeError {
    let before = branches
        .iter()
        .map(|branch| {
            (
                branch.session.checkpoint(),
                fingerprints(runtime, &branch.session),
                branch.session.retained_logits_position,
            )
        })
        .collect::<Vec<_>>();
    let error = runtime
        .sample_session_batch_retained(&mut batch_inputs(branches))
        .unwrap_err();
    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Unchanged)
    );
    for (branch, (checkpoint, buffers, position)) in branches.iter().zip(before) {
        assert_eq!(branch.session.checkpoint(), checkpoint);
        assert_eq!(fingerprints(runtime, &branch.session), buffers);
        assert_eq!(branch.session.retained_logits_position, position);
    }
    error
}

fn assert_retained_unavailable(runtime: &mut Runtime<CpuBackend>, branches: &mut [Branch]) {
    let error = assert_retained_unchanged_error(runtime, branches);
    assert!(
        matches!(error, RuntimeError::SessionFailure { source, .. } if matches!(*source, RuntimeError::BatchUnavailable(_)))
    );
}

#[test]
fn retained_readiness_rejects_pending_missing_and_mismatched_rows() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = retained_branches(&mut runtime, vec![options(0), options(1)]);
        branches[1].transcript.push(0);
        assert!(!runtime.retained_session_ready(
            &branches[1].session,
            &branches[1].transcript,
            &branches[1].options
        ));
        assert_retained_unavailable(&mut runtime, &mut branches);
        branches[1].transcript.pop();
        branches[1].session.retained_logits_position = None;
        assert_retained_unavailable(&mut runtime, &mut branches);
        branches[1].session.retained_logits_position = Some(PROMPT.len() - 1);
        assert_retained_unavailable(&mut runtime, &mut branches);
        branches[1].session.retained_logits_position = Some(PROMPT.len());
        branches[1].transcript[0] += 1;
        assert_retained_unavailable(&mut runtime, &mut branches);
        branches[1].transcript.clear();
        assert_retained_unavailable(&mut runtime, &mut branches);
    });
}

#[test]
fn retained_rejects_dense_sessions_and_mixed_kv_dtypes() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = retained_branches(&mut runtime, vec![options(0)]);
        let mut dense = super::tests::cycle_runtime();
        let mut session = GenerationSession::new();
        let policy = GenerateOptions {
            decode_execution: DecodeExecution::Eager,
            ..GenerateOptions::greedy(1)
        };
        generate(&mut dense, &mut session, &[0, 1, 2, 3], &policy, 1);
        branches.push(Branch {
            session,
            transcript: vec![0, 1, 2, 3],
            options: policy,
            expected: Vec::new(),
        });
        assert_retained_unavailable(&mut runtime, &mut branches);
        assert_retained_unavailable(&mut dense, &mut branches[1..]);
        branches.pop();
        let policy = GenerateOptions {
            kv_cache_dtype: KvCacheDtype::F32,
            ..options(1)
        };
        let mut session = GenerationSession::new();
        generate(&mut runtime, &mut session, PROMPT, &policy, 1);
        branches.push(Branch {
            session,
            transcript: PROMPT.to_vec(),
            options: policy,
            expected: Vec::new(),
        });
        assert_retained_unavailable(&mut runtime, &mut branches);
    });
}

fn replace_logits(
    runtime: &mut Runtime<CpuBackend>,
    session: &mut GenerationSession<CpuBackend>,
    value: f32,
) {
    let values = vec![value; runtime.vocab_size()];
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let Some(SessionBuffers::Hybrid(buffers)) = session.activations.as_mut() else {
        panic!("hybrid scratch");
    };
    let source = runtime
        .backend
        .upload(BufferLayout::f32(values.len()).unwrap(), &bytes)
        .unwrap();
    let rows = crate::backend::Rows::new(&source, 1, values.len()).unwrap();
    buffers
        .retain_logit_row(&mut runtime.backend, rows, 0)
        .unwrap();
}

#[test]
fn retained_sampler_failure_restores_all_mirostat_feedback() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let config = MirostatConfig::new(2.0, 0.1).unwrap();
        let policies = (0..2)
            .map(|seed| GenerateOptions {
                mirostat: Some(config),
                ..options(seed)
            })
            .collect();
        let (_parent, mut branches) = retained_branches(&mut runtime, policies);
        for branch in &mut branches {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        let mut first = fork_branch(&mut runtime, &branches[0]);
        sample_retained(&mut runtime, std::slice::from_mut(&mut first));
        assert_ne!(first.session.mirostat, branches[0].session.mirostat);
        replace_logits(&mut runtime, &mut branches[1].session, f32::NAN);
        let error = assert_retained_unchanged_error(&mut runtime, &mut branches);
        assert!(
            matches!(error, RuntimeError::SessionFailure { source, .. } if matches!(*source, RuntimeError::Sampler(_)))
        );
        branches[0].session.mirostat = first.session.mirostat;
        assert_retained_unchanged_error(&mut runtime, &mut branches);
        assert!(runtime.retained_session_ready(
            &branches[0].session,
            &branches[0].transcript,
            &branches[0].options
        ));
    });
}

#[test]
fn kv_spans_report_the_shared_prefix_and_private_suffixes() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (parent, mut branches) = branches(&mut runtime, (0..2).map(options).collect());
        let prompt = PROMPT.len();
        let span = |logical_start, tokens, shared| KvSpan {
            logical_start,
            tokens,
            shared,
        };
        assert_eq!(parent.kv_spans(), [span(0, prompt, true)]);
        assert_eq!(parent.shared_kv_tokens(), prompt);
        for branch in &branches {
            assert_eq!(branch.session.kv_spans(), [span(0, prompt, true)]);
        }
        step(&mut runtime, &mut branches);
        for branch in &branches {
            assert_eq!(
                branch.session.kv_spans(),
                [span(0, prompt, true), span(prompt, 1, false)]
            );
            assert_eq!(branch.session.shared_kv_tokens(), prompt);
        }
        drop(parent);
        drop(branches.remove(1));
        assert_eq!(branches[0].session.kv_spans(), [span(0, prompt + 1, false)]);
        assert_eq!(branches[0].session.shared_kv_tokens(), 0);
        assert!(GenerationSession::<CpuBackend>::new().kv_spans().is_empty());
    });
}

fn retained_digest(runtime: &mut Runtime<CpuBackend>, branch: &Branch) -> [u8; 32] {
    let mut logits = vec![0.0; runtime.vocab_size()];
    runtime
        .read_session_logits(&branch.session, &mut logits)
        .unwrap();
    crate::backend::fallback::logit_digest(&logits)
}

#[test]
fn sampled_status_words_handle_host_and_nonfinite_rows() {
    use crate::backend::SampleStatus;
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = retained_branches(&mut runtime, vec![options(3)]);
        let expected = branches[0].expected[0];
        branches[0].session.retained_logits_position = None;
        let mut host = vec![0.0; runtime.vocab_size()];
        let mut inputs = batch_inputs(&mut branches);
        let before = runtime.backend.device_to_host_transfers();
        let actual = runtime
            .hybrid_sample_status(
                &mut inputs[0],
                &[u32::MAX, SampleStatus::Host as u32],
                &mut host,
            )
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(runtime.backend.device_to_host_transfers() - before, 1);
        let actual = runtime
            .hybrid_sample_status(
                &mut inputs[0],
                &[expected, SampleStatus::Sampled as u32],
                &mut host,
            )
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(runtime.backend.device_to_host_transfers() - before, 1);
        let error = runtime
            .hybrid_sample_status(
                &mut inputs[0],
                &[u32::MAX, SampleStatus::NoFiniteLogit as u32],
                &mut host,
            )
            .unwrap_err();
        assert!(matches!(
            error,
            RuntimeError::Sampler(crate::SamplerError::AllNaN)
        ));
        assert!(runtime
            .hybrid_sample_status(&mut inputs[0], &[0, u32::MAX], &mut host)
            .is_err());
    });
}

#[test]
fn nonfinite_device_row_does_not_commit_digests() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        for sampler in [options(0).sampler, Sampler::greedy()] {
            let policies = (0..2)
                .map(|seed| GenerateOptions {
                    sampler: sampler.clone(),
                    ..options(seed)
                })
                .collect();
            let (_parent, mut branches) = retained_branches(&mut runtime, policies);
            for branch in &mut branches {
                branch.session.set_logit_digests(LogitDigests::Enabled);
            }
            replace_logits(&mut runtime, &mut branches[1].session, f32::NAN);
            let error = assert_retained_unchanged_error(&mut runtime, &mut branches);
            assert!(
                matches!(error, RuntimeError::SessionFailure { source, .. } if matches!(*source, RuntimeError::Sampler(crate::SamplerError::AllNaN)))
            );
            assert!(branches
                .iter()
                .all(|branch| branch.session.logit_digests().is_empty()));
        }
    });
}

#[test]
fn failed_retained_reads_preserve_history_and_retry_once_per_row() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) =
            retained_branches(&mut runtime, (0..3).map(options).collect());
        for branch in &mut branches {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        let mut expected = vec![Vec::new(); branches.len()];
        runtime
            .sample_session_batch_retained(&mut batch_inputs(&mut branches))
            .unwrap();
        check_current_digests(&mut runtime, &branches, &mut expected);
        replace_logits(&mut runtime, &mut branches[0].session, 1.0);
        replace_logits(&mut runtime, &mut branches[2].session, -1.0);
        for _ in 0..2 {
            runtime.backend.fail_next_read_u32_at = true;
            let error = assert_retained_unchanged_error(&mut runtime, &mut branches);
            assert!(error.to_string().contains("injected read failure"));
        }
        replace_logits(&mut runtime, &mut branches[1].session, f32::NAN);
        let error = assert_retained_unchanged_error(&mut runtime, &mut branches);
        assert!(
            matches!(error, RuntimeError::SessionFailure { source, .. } if matches!(*source, RuntimeError::Sampler(crate::SamplerError::AllNaN)))
        );
        let mut removed = branches.remove(1);
        let removed_history = expected.remove(1);
        branches.reverse();
        expected.reverse();
        runtime
            .sample_session_batch_retained(&mut batch_inputs(&mut branches))
            .unwrap();
        check_current_digests(&mut runtime, &branches, &mut expected);
        assert_eq!(removed.session.logit_digests(), removed_history);
        replace_logits(&mut runtime, &mut removed.session, 0.0);
        branches.push(removed);
        expected.push(removed_history);
        runtime
            .sample_session_batch_retained(&mut batch_inputs(&mut branches))
            .unwrap();
        check_current_digests(&mut runtime, &branches, &mut expected);
    });
}

#[test]
fn failed_selection_read_quarantines_every_decode_row() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (parent, mut branches) = branches(&mut runtime, (0..3).map(options).collect());
        let before = fingerprints(&mut runtime, &parent);
        for branch in &mut branches {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        step(&mut runtime, &mut branches);
        let peer = branches.pop().unwrap();
        let digest = retained_digest(&mut runtime, &peer);
        runtime.backend.fail_next_read_u32_at = true;
        let error = runtime
            .generate_session_batch_token(&mut batch_inputs(&mut branches))
            .unwrap_err();
        assert!(error.to_string().contains("injected read failure"));
        assert_eq!(
            error.session_failure_effect(),
            Some(SessionFailureEffect::Quarantine)
        );
        for branch in &branches {
            assert!(branch.session.is_empty());
            assert!(branch.session.logit_digests().is_empty());
            assert!(runtime.fork_session(&branch.session).is_err());
        }
        assert_eq!(peer.session.logit_digests(), [digest]);
        assert_eq!(fingerprints(&mut runtime, &parent), before);
    });
}

#[test]
fn digests_follow_sessions_across_row_reordering_and_width_changes() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = branches(&mut runtime, (0..3).map(options).collect());
        for branch in &mut branches {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        let mut expected = vec![Vec::new(); branches.len()];
        step(&mut runtime, &mut branches);
        check_current_digests(&mut runtime, &branches, &mut expected);
        branches.swap(0, 2);
        expected.swap(0, 2);
        step(&mut runtime, &mut branches);
        check_current_digests(&mut runtime, &branches, &mut expected);
        let removed = branches.remove(1);
        let removed_history = expected.remove(1);
        step(&mut runtime, &mut branches);
        check_current_digests(&mut runtime, &branches, &mut expected);
        assert_eq!(removed.session.logit_digests(), removed_history);
        branches.push(removed);
        expected.push(removed_history);
        step(&mut runtime, &mut branches);
        check_current_digests(&mut runtime, &branches, &mut expected);
    });
}

#[derive(Clone, Copy)]
enum DigestLifecycle {
    Checkpoint,
    Fork,
    PrefixFork,
    Hibernate,
    Cancel,
}

fn finish_digest_lifecycle(
    runtime: &mut Runtime<CpuBackend>,
    branches: &mut [Branch],
    lifecycle: DigestLifecycle,
) {
    match lifecycle {
        DigestLifecycle::Checkpoint => {
            let mut restored = GenerationSession::<CpuBackend>::new();
            restored.restore(branches[0].session.checkpoint());
            assert!(restored.logit_digests().is_empty());
        }
        DigestLifecycle::Fork => {
            runtime.fork_session(&branches[0].session).unwrap();
        }
        DigestLifecycle::PrefixFork => {
            let prefix = branches[0].session.evaluated_tokens().len() - 1;
            let child = runtime
                .fork_session_prefix(&branches[0].session, prefix)
                .unwrap();
            assert_eq!(
                child.evaluated_tokens(),
                &branches[0].session.evaluated_tokens()[..prefix]
            );
        }
        DigestLifecycle::Hibernate => {
            let image = runtime.hibernate_session(&mut branches[0].session).unwrap();
            branches[0].session = runtime.wake_session(&image).unwrap();
        }
        DigestLifecycle::Cancel => runtime.discard_session(&mut branches[0].session).unwrap(),
    }
}

#[test]
fn lifecycle_of_a_disabled_row_preserves_peer_digests() {
    with_fixture(|gguf| {
        for lifecycle in [
            DigestLifecycle::Checkpoint,
            DigestLifecycle::Fork,
            DigestLifecycle::PrefixFork,
            DigestLifecycle::Hibernate,
            DigestLifecycle::Cancel,
        ] {
            let mut runtime = fixture_runtime(gguf);
            let (_parent, mut branches) = branches(&mut runtime, (0..3).map(options).collect());
            for branch in &mut branches[1..] {
                branch.session.set_logit_digests(LogitDigests::Enabled);
            }
            step(&mut runtime, &mut branches);
            let mut expected = vec![Vec::new(); branches.len() - 1];
            assert!(branches[0].session.logit_digests().is_empty());
            check_current_digests(&mut runtime, &branches[1..], &mut expected);
            finish_digest_lifecycle(&mut runtime, &mut branches, lifecycle);
            let before = runtime.backend.device_to_host_transfers();
            assert!(branches[0].session.logit_digests().is_empty());
            for (branch, history) in branches[1..].iter().zip(&expected) {
                assert_eq!(branch.session.logit_digests(), history.as_slice());
            }
            assert_eq!(runtime.backend.device_to_host_transfers(), before);
            step(&mut runtime, &mut branches[1..]);
            check_current_digests(&mut runtime, &branches[1..], &mut expected);
        }
    });
}

#[test]
fn hibernation_reserves_digest_capacity_for_session_and_snapshot() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = branches(&mut runtime, (0..3).map(options).collect());
        for branch in &mut branches[1..] {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        for count in 1..=STEPS {
            step(&mut runtime, &mut branches);
            let baseline = runtime
                .hibernation_metadata_bytes(&branches[0].session)
                .unwrap();
            for branch in &branches[1..] {
                let session = &branch.session;
                assert_eq!(session.logit_digests().len(), count);
                let bytes = session.logit_digests.capacity() * std::mem::size_of::<[u8; 32]>();
                assert_eq!(
                    runtime.hibernation_metadata_bytes(session).unwrap(),
                    baseline + 2 * bytes as u64
                );
            }
        }
    });
}

fn invalid_batch_sampler_error(
    runtime: &mut Runtime<CpuBackend>,
    branches: &mut [Branch],
    retained: bool,
) -> crate::SamplerError {
    let before = runtime.backend.device_to_host_transfers();
    let mut inputs = batch_inputs(branches);
    let error = if retained {
        runtime
            .sample_session_batch_retained(&mut inputs)
            .unwrap_err()
    } else {
        runtime
            .generate_session_batch_token(&mut inputs)
            .unwrap_err()
    };
    assert_eq!(runtime.backend.device_to_host_transfers(), before);
    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Unchanged)
    );
    match error {
        RuntimeError::SessionFailure { source, .. } => match *source {
            RuntimeError::Sampler(error) => error,
            error => panic!("expected sampler error, got {error:?}"),
        },
        error => panic!("expected session failure, got {error:?}"),
    }
}

#[test]
fn invalid_device_sampler_parameters_match_host_errors_before_work() {
    with_fixture(|gguf| {
        for retained in [true, false] {
            let mut runtime = fixture_runtime(gguf);
            let (_parent, mut branches) =
                retained_branches(&mut runtime, vec![options(0), options(1)]);
            if !retained {
                sample_retained(&mut runtime, &mut branches);
            }
            for truncation in [Truncation::TopP(0.0), Truncation::MinP(-0.1)] {
                branches[0].options.sampler = Sampler::temperature(0.8).then(truncation);
                assert!(crate::sampler::device_eligible(
                    &branches[0].options.sampler
                ));
                let expected = branches[0].options.sampler.validate().unwrap_err();
                assert_eq!(
                    invalid_batch_sampler_error(&mut runtime, &mut branches, retained),
                    expected
                );
                branches[1].options.penalties.repetition = 1.1;
                assert_eq!(
                    invalid_batch_sampler_error(&mut runtime, &mut branches, retained),
                    expected
                );
                branches[1].options.penalties.repetition = 1.0;
            }
        }
    });
}

#[test]
fn digest_slices_can_be_borrowed_together_across_checkpoints() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = branches(&mut runtime, vec![options(0), options(1)]);
        for branch in &mut branches {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        step(&mut runtime, &mut branches);
        let expected: Vec<_> = branches
            .iter()
            .map(|branch| retained_digest(&mut runtime, branch))
            .collect();
        let before = runtime.backend.device_to_host_transfers();
        let session = &branches[1].session;
        let first: &[[u8; 32]] = session.logit_digests();
        let second: &[[u8; 32]] = session.logit_digests();
        let mut restored = GenerationSession::<CpuBackend>::new();
        restored.restore(session.checkpoint());
        assert_eq!(branches[0].session.logit_digests(), [expected[0]]);
        assert_eq!(first, [expected[1]]);
        assert_eq!(second, restored.logit_digests());
        assert!(std::ptr::eq(first, second));
        assert_eq!(runtime.backend.device_to_host_transfers(), before);
    });
}

/// Steps every branch alone, as the isolated decode reference.
fn step_each(runtime: &mut Runtime<CpuBackend>, branches: &mut [Branch]) {
    for branch in branches {
        step(runtime, std::slice::from_mut(branch));
    }
}

/// Fails the next batch step at row 1's KV growth and checks that no session changed.
fn reject_row_one(runtime: &mut Runtime<CpuBackend>, branches: &mut [Branch]) {
    // The fork shares row 1's KV tail, so only row 1 must allocate on the next step.
    let _shared_tail = fork_branch(runtime, &branches[1]);
    let before = branches
        .iter()
        .map(|branch| fingerprints(runtime, &branch.session))
        .collect::<Vec<_>>();
    runtime.backend.fail_allocations_after(0);
    let error = runtime
        .generate_session_batch_token(&mut batch_inputs(branches))
        .unwrap_err();
    runtime.backend.clear_allocation_failure();
    assert_eq!(error.batch_kv_admission_row(), Some(1));
    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Unchanged)
    );
    for (branch, before) in branches.iter().zip(before) {
        assert!(runtime.batch_session_ready(&branch.session, &branch.transcript, &branch.options));
        assert_eq!(fingerprints(runtime, &branch.session), before);
    }
}

fn assert_same_digests(actual: &[Branch], expected: &[Branch]) {
    assert_eq!(actual.len(), expected.len());
    for (branch, reference) in actual.iter().zip(expected) {
        assert_eq!(branch.transcript, reference.transcript);
        assert_eq!(
            branch.session.logit_digests(),
            reference.session.logit_digests()
        );
    }
}

#[test]
fn kv_admission_failure_removes_one_row_and_peers_equal_single_streams() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let (_parent, mut branches) = branches(&mut runtime, (0..3).map(options).collect());
        for branch in &mut branches {
            branch.session.set_logit_digests(LogitDigests::Enabled);
        }
        let mut isolated = branches
            .iter()
            .map(|branch| fork_branch(&mut runtime, branch))
            .collect::<Vec<_>>();
        for _ in 0..3 {
            step(&mut runtime, &mut branches);
            step_each(&mut runtime, &mut isolated);
        }
        reject_row_one(&mut runtime, &mut branches);
        assert_same_digests(&branches, &isolated);
        let mut rejected = vec![branches.remove(1)];
        let mut rejected_reference = vec![isolated.remove(1)];
        for _ in 3..STEPS {
            step(&mut runtime, &mut branches);
            step(&mut runtime, &mut rejected);
            step(&mut runtime, &mut rejected_reference);
            step_each(&mut runtime, &mut isolated);
        }
        assert_same_digests(&branches, &isolated);
        assert_same_digests(&rejected, &rejected_reference);
    });
}
