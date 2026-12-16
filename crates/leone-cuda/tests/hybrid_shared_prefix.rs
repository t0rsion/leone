mod support;
use leone::{
    BatchSession, DecodeExecution, GenerateOptions, GeneratedToken, GenerationSession,
    KvCacheDtype, LogitDigests, PendingPrefill, PrefillProgress, Runtime, Sampler, Truncation,
};
use leone_cuda::{CudaBackend, CudaDecodeRowStats};
use std::error::Error;
use std::io;
use std::num::NonZeroUsize;
use support::qwen35_model_path as model_path;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const BRANCHES: usize = 5;
const STEPS: usize = 16;
const PREFIX: usize = 32768;
const ATTENTION_LAYER_LOWER_BOUND: u64 = 1;

struct Branch {
    session: GenerationSession<CudaBackend>,
    transcript: Vec<u32>,
    options: GenerateOptions,
    tokens: Vec<u32>,
}

#[derive(Debug, PartialEq, Eq)]
struct RowTrace {
    tokens: Vec<u32>,
    digests: Vec<[u8; 32]>,
}

#[test]
#[ignore = "requires models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf and an idle CUDA device"]
fn qwen35_9b_cuda_hybrid_batch_uses_shared_prefix() -> TestResult {
    let mut runtime = Runtime::load(CudaBackend::new(0)?, model_path())?;
    let parent = prefill_parent(&mut runtime)?;
    let isolated_before = stats(&runtime);
    let isolated = decode_isolated(&mut runtime, &parent)?;
    let isolated_after = stats(&runtime);
    assert_eq!(
        isolated_after.shared_dispatches,
        isolated_before.shared_dispatches
    );
    let batch_before = stats(&runtime);
    let batched = decode_batch(&mut runtime, &parent)?;
    let batch_after = stats(&runtime);
    assert_eq!(batched, isolated);
    assert_shared_path(batch_before, batch_after);
    Ok(())
}

fn prompt_tokens(vocabulary: usize) -> Vec<u32> {
    (0..PREFIX)
        .map(|index| u32::try_from((index * 37 + 1) % vocabulary).unwrap())
        .collect()
}

fn prefill_options() -> GenerateOptions {
    GenerateOptions {
        decode_execution: DecodeExecution::Eager,
        kv_cache_dtype: KvCacheDtype::F16,
        prefill_chunk_tokens: 4096,
        ..GenerateOptions::greedy(1)
    }
}

fn decode_options(seed: u64) -> GenerateOptions {
    GenerateOptions {
        sampler: Sampler::temperature(0.8).then(Truncation::TopP(0.95)),
        seed,
        kv_cache_dtype: KvCacheDtype::F16,
        decode_execution: DecodeExecution::Eager,
        ..GenerateOptions::greedy(1)
    }
}

fn prefill_parent(
    runtime: &mut Runtime<CudaBackend>,
) -> TestResult<GenerationSession<CudaBackend>> {
    let prompt = prompt_tokens(runtime.vocab_size());
    let mut parent = GenerationSession::new();
    let pending = runtime.begin_prefill(&mut parent, &prompt, prefill_options())?;
    finish_prefill(runtime, &mut parent, pending)?;
    assert_eq!(parent.evaluated_tokens(), prompt);
    Ok(parent)
}

fn finish_prefill(
    runtime: &mut Runtime<CudaBackend>,
    session: &mut GenerationSession<CudaBackend>,
    mut pending: PendingPrefill<CudaBackend>,
) -> TestResult {
    loop {
        let budget = pending.minimum_budget();
        match runtime.advance_prefill(pending, budget, || false)? {
            PrefillProgress::Pending(next) => pending = next,
            PrefillProgress::Ready(ready) => {
                runtime.finish_prefill(ready, session)?;
                return Ok(());
            }
            PrefillProgress::Cancelled(_) => {
                return Err(io::Error::other("unexpected prefill cancellation").into());
            }
        }
    }
}

fn decode_isolated(
    runtime: &mut Runtime<CudaBackend>,
    parent: &GenerationSession<CudaBackend>,
) -> TestResult<Vec<RowTrace>> {
    let mut traces = Vec::with_capacity(BRANCHES);
    for seed in 0..BRANCHES {
        let mut branches = fork_cohort(runtime, parent, seed as u64, 1)?;
        run_steps(runtime, &mut branches)?;
        traces.push(row_trace(&branches[0]));
    }
    Ok(traces)
}

fn decode_batch(
    runtime: &mut Runtime<CudaBackend>,
    parent: &GenerationSession<CudaBackend>,
) -> TestResult<Vec<RowTrace>> {
    let mut branches = fork_cohort(runtime, parent, 0, BRANCHES)?;
    assert_eq!(branches[0].session.shared_kv_tokens(), PREFIX);
    run_steps(runtime, &mut branches)?;
    Ok(branches.iter().map(row_trace).collect())
}

fn fork_cohort(
    runtime: &mut Runtime<CudaBackend>,
    parent: &GenerationSession<CudaBackend>,
    start_seed: u64,
    count: usize,
) -> TestResult<Vec<Branch>> {
    let prompt = parent.evaluated_tokens().to_vec();
    let sessions = runtime.fork_branches(
        parent,
        NonZeroUsize::new(count).unwrap(),
        NonZeroUsize::new(STEPS).unwrap(),
    )?;
    Ok(sessions
        .into_iter()
        .enumerate()
        .map(|(index, mut session)| {
            session.set_logit_digests(LogitDigests::Enabled);
            Branch {
                session,
                transcript: prompt.clone(),
                options: decode_options(start_seed + index as u64),
                tokens: Vec::with_capacity(STEPS),
            }
        })
        .collect())
}

fn run_steps(runtime: &mut Runtime<CudaBackend>, branches: &mut [Branch]) -> TestResult {
    for index in 0..STEPS {
        emit(runtime, branches, index)?;
    }
    Ok(())
}

fn emit(runtime: &mut Runtime<CudaBackend>, branches: &mut [Branch], index: usize) -> TestResult {
    check_ready(runtime, branches, index);
    let tokens = take_tokens(runtime, branches, index)?;
    assert_eq!(tokens.len(), branches.len());
    for (branch, token) in branches.iter_mut().zip(tokens) {
        assert_eq!(branch.session.logit_digests().len(), index + 1);
        branch.tokens.push(token.id);
        branch.transcript.push(token.id);
    }
    Ok(())
}

fn check_ready(runtime: &Runtime<CudaBackend>, branches: &[Branch], index: usize) {
    for branch in branches {
        let ready = if index == 0 {
            runtime.retained_session_ready(&branch.session, &branch.transcript, &branch.options)
        } else {
            runtime.batch_session_ready(&branch.session, &branch.transcript, &branch.options)
        };
        assert!(ready);
    }
}

fn take_tokens(
    runtime: &mut Runtime<CudaBackend>,
    branches: &mut [Branch],
    index: usize,
) -> TestResult<Vec<GeneratedToken>> {
    let mut inputs: Vec<_> = branches
        .iter_mut()
        .map(|branch| BatchSession {
            session: &mut branch.session,
            transcript: &branch.transcript,
            options: &branch.options,
        })
        .collect();
    if index == 0 {
        Ok(runtime.sample_session_batch_retained(&mut inputs)?)
    } else {
        Ok(runtime.generate_session_batch_token(&mut inputs)?)
    }
}

fn row_trace(branch: &Branch) -> RowTrace {
    let digests = branch.session.logit_digests().to_vec();
    assert_eq!(branch.tokens.len(), STEPS);
    assert_eq!(digests.len(), STEPS);
    RowTrace {
        tokens: branch.tokens.clone(),
        digests,
    }
}

fn stats(runtime: &Runtime<CudaBackend>) -> CudaDecodeRowStats {
    runtime.backend().decode_row_attention_stats()
}

fn assert_shared_path(before: CudaDecodeRowStats, after: CudaDecodeRowStats) {
    assert!(after.shared_dispatches > before.shared_dispatches);
    // Step 0 samples retained prefill logits. Later steps run decode-row attention.
    let decode_steps = u64::try_from(STEPS.saturating_sub(1)).unwrap();
    let prefix = u64::try_from(PREFIX).unwrap();
    let min_shared = decode_steps
        .saturating_mul(ATTENTION_LAYER_LOWER_BOUND)
        .saturating_mul(prefix);
    assert!(after.shared_tokens.saturating_sub(before.shared_tokens) >= min_shared);
}
