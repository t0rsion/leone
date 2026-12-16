//! Steady-step upload-ring copy count for batched Qwen3.5-9B decode.
mod support;
use leone::{
    BatchSession, DecodeExecution, GenerateOptions, GeneratedToken, GenerationSession,
    KvCacheDtype, PendingPrefill, PrefillProgress, Runtime,
};
use leone_cuda::CudaBackend;
use leone_gguf::qwen35::{LayerSlot, Qwen35Config};
use leone_gguf::Gguf;
use std::error::Error;
use std::num::NonZeroUsize;
use std::path::Path;
use support::qwen35_model_path as model_path;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const WIDTH: usize = 5;
const PROMPT_TOKENS: usize = 64;

struct Branch {
    session: GenerationSession<CudaBackend>,
    transcript: Vec<u32>,
    options: GenerateOptions,
}

fn attention_layers(path: &Path) -> TestResult<usize> {
    let gguf = Gguf::open(path)?;
    let config = Qwen35Config::from_metadata(gguf.metadata())?;
    Ok(config
        .slots()
        .iter()
        .filter(|slot| matches!(slot, LayerSlot::FullAttention { .. }))
        .count())
}

fn eager_greedy() -> GenerateOptions {
    GenerateOptions {
        decode_execution: DecodeExecution::Eager,
        kv_cache_dtype: KvCacheDtype::F16,
        ..GenerateOptions::greedy(1)
    }
}

fn prompt(vocabulary: usize) -> Vec<u32> {
    (0..PROMPT_TOKENS)
        .map(|index| u32::try_from((index * 37 + 1) % vocabulary).unwrap())
        .collect()
}

/// Upload-ring copies for one steady step.
///
/// Each full-attention layer uploads its row tables as one copy and its KV
/// append tables as one copy. Query and key positions are the same bytes in
/// one buffer. `prepare_row_workspace` clears that cache once per forward, so
/// the step copies positions once. The embed token write goes through
/// `write_u32`, outside the ring, and is not counted.
fn expected_copies(attention_layers: usize) -> usize {
    attention_layers
        .checked_mul(2)
        .and_then(|copies| copies.checked_add(1))
        .expect("attention layer count fits")
}

fn finish_prefill(
    runtime: &mut Runtime<CudaBackend>,
    session: &mut GenerationSession<CudaBackend>,
    mut pending: PendingPrefill<CudaBackend>,
) -> TestResult {
    let budget = NonZeroUsize::new(PROMPT_TOKENS).unwrap();
    loop {
        match runtime.advance_prefill(pending, budget, || false)? {
            PrefillProgress::Pending(next) => pending = next,
            PrefillProgress::Ready(ready) => {
                runtime.finish_prefill(ready, session)?;
                return Ok(());
            }
            PrefillProgress::Cancelled(_) => panic!("unexpected prefill cancellation"),
        }
    }
}

fn prefill(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
    options: &GenerateOptions,
) -> TestResult<GenerationSession<CudaBackend>> {
    let mut session = GenerationSession::new();
    let pending = runtime.begin_prefill(&mut session, prompt, options.clone())?;
    finish_prefill(runtime, &mut session, pending)?;
    assert_eq!(session.evaluated_tokens(), prompt);
    Ok(session)
}

fn fork_batch(
    runtime: &mut Runtime<CudaBackend>,
    parent: &GenerationSession<CudaBackend>,
    prompt: &[u32],
    options: &GenerateOptions,
) -> TestResult<Vec<Branch>> {
    let sessions = runtime.fork_branches(
        parent,
        NonZeroUsize::new(WIDTH).unwrap(),
        NonZeroUsize::new(4).unwrap(),
    )?;
    Ok(sessions
        .into_iter()
        .map(|session| Branch {
            session,
            transcript: prompt.to_vec(),
            options: options.clone(),
        })
        .collect())
}

fn batch_inputs(branches: &mut [Branch]) -> Vec<BatchSession<'_, CudaBackend>> {
    branches
        .iter_mut()
        .map(|branch| BatchSession {
            session: &mut branch.session,
            transcript: &branch.transcript,
            options: &branch.options,
        })
        .collect()
}

fn push_tokens(branches: &mut [Branch], tokens: &[GeneratedToken]) {
    for (branch, token) in branches.iter_mut().zip(tokens) {
        branch.transcript.push(token.id);
    }
}

fn retained_step(runtime: &mut Runtime<CudaBackend>, branches: &mut [Branch]) -> TestResult {
    let tokens = {
        let mut inputs = batch_inputs(branches);
        runtime.sample_session_batch_retained(&mut inputs)?
    };
    push_tokens(branches, &tokens);
    Ok(())
}

fn decode_step(runtime: &mut Runtime<CudaBackend>, branches: &mut [Branch]) -> TestResult {
    let tokens = {
        let mut inputs = batch_inputs(branches);
        runtime.generate_session_batch_token(&mut inputs)?
    };
    push_tokens(branches, &tokens);
    Ok(())
}

fn profiled_copies(
    runtime: &mut Runtime<CudaBackend>,
    branches: &mut [Branch],
) -> TestResult<usize> {
    let before = runtime.backend().upload_ring_copies();
    decode_step(runtime, branches)?;
    Ok(runtime.backend().upload_ring_copies() - before)
}

#[test]
#[ignore = "requires models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf and an idle CUDA device"]
fn qwen35_9b_w5_steady_step_upload_copies() -> TestResult {
    let path = model_path();
    let attention = attention_layers(&path)?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &path)?;
    let options = eager_greedy();
    let prompt = prompt(runtime.vocab_size());
    let parent = prefill(&mut runtime, &prompt, &options)?;
    let mut branches = fork_batch(&mut runtime, &parent, &prompt, &options)?;
    retained_step(&mut runtime, &mut branches)?;
    decode_step(&mut runtime, &mut branches)?;
    let copies = profiled_copies(&mut runtime, &mut branches)?;
    let expected = expected_copies(attention);
    assert_eq!(
        copies, expected,
        "steady upload-ring copies for {attention} full-attention layers"
    );
    Ok(())
}
