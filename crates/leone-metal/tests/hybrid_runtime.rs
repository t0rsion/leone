mod oracle_support;

use leone::{
    Backend, BatchSession, DecodeExecution, GenerateOptions, GeneratedToken, GenerationSession,
    KvCacheDtype, PendingPrefill, PrefillMethod, PrefillProgress, ReadyPrefill, Runtime,
    RuntimeError, Sampler, SessionFailureEffect, Truncation,
};
use leone_metal::MetalBackend;
use oracle_support::{
    assert_scaled_logit_close, metal_backend, qwen35_model, qwen35_prompt_tokens,
};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::error::Error;
use std::io;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const HEX: &str =
    include_str!("../../../research/oracle/fixtures/qwen35-head256-four-layer-gguf.hex");
const ORACLE: &str =
    include_str!("../../../research/oracle/fixtures/qwen35-head256-four-layer-oracle.json");
const MANIFEST: &str =
    include_str!("../../../research/oracle/fixtures/qwen35-head256-four-layer-manifest.json");
const PROMPT: [u32; 4] = [1, 7, 3, 9];
const BRANCHES: usize = 5;
const BATCH_STEPS: usize = 8;

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> TestResult<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let bytes = decode_hex()?;
        let manifest: Value = serde_json::from_str(MANIFEST)?;
        assert_eq!(
            bytes.len(),
            manifest["fixtures"][0]["bytes"].as_u64().unwrap() as usize
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            manifest["fixtures"][0]["sha256"].as_str().unwrap()
        );
        let path = std::env::temp_dir().join(format!(
            "leone-metal-head256-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes)?;
        Ok(Self(path))
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn decode_hex() -> TestResult<Vec<u8>> {
    assert!(HEX.trim().len().is_multiple_of(2));
    HEX.trim()
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| Ok(u8::from_str_radix(std::str::from_utf8(pair)?, 16)?))
        .collect()
}

fn options(dtype: KvCacheDtype, max_tokens: usize) -> GenerateOptions {
    let mut options = GenerateOptions::greedy(max_tokens);
    options.decode_execution = DecodeExecution::Eager;
    options.kv_cache_dtype = dtype;
    options
}

fn chunked_prefill(
    runtime: &mut Runtime<MetalBackend>,
    prompt: &[u32],
    dtype: KvCacheDtype,
    budget: usize,
) -> TestResult<GenerationSession<MetalBackend>> {
    let mut session = GenerationSession::new();
    let pending = runtime.begin_prefill(&mut session, prompt, options(dtype, 1))?;
    let budget = NonZeroUsize::new(budget).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "prefill budget must be nonzero",
        )
    })?;
    let ready = advance_to_ready(runtime, pending, budget, |_, _| Ok(()))?;
    runtime.finish_prefill(ready, &mut session)?;
    Ok(session)
}

fn advance_to_ready<C>(
    runtime: &mut Runtime<MetalBackend>,
    mut pending: PendingPrefill<MetalBackend>,
    budget: NonZeroUsize,
    mut check: C,
) -> TestResult<ReadyPrefill<MetalBackend>>
where
    C: FnMut(u64, u64) -> TestResult,
{
    loop {
        let before = runtime.backend().memory_accounting().allocations;
        let progress = runtime.advance_prefill(pending, budget, || false)?;
        let after = runtime.backend().memory_accounting().allocations;
        check(before, after)?;
        match progress {
            PrefillProgress::Pending(next) => pending = next,
            PrefillProgress::Ready(ready) => return Ok(ready),
            PrefillProgress::Cancelled(_) => {
                return Err(io::Error::other("unexpected prefill cancellation").into());
            }
        }
    }
}

fn retained_logits(
    runtime: &mut Runtime<MetalBackend>,
    session: &GenerationSession<MetalBackend>,
) -> TestResult<Vec<f32>> {
    let mut logits = vec![0.0; runtime.vocab_size()];
    let position = runtime.read_session_logits(session, &mut logits)?;
    assert_eq!(position, session.evaluated_tokens().len());
    Ok(logits)
}

fn logit_bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|value| value.to_bits()).collect()
}

fn oracle_rows() -> TestResult<(Vec<Vec<f32>>, f32, f32)> {
    let oracle: Value = serde_json::from_str(ORACLE)?;
    let absolute = oracle["tolerance"]["absolute"].as_f64().unwrap() as f32;
    let relative = oracle["tolerance"]["relative"].as_f64().unwrap() as f32;
    let rows = oracle["decode"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row["logits"]["values"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_f64().unwrap() as f32)
                .collect()
        })
        .collect();
    Ok((rows, absolute, relative))
}

fn assert_oracle_rows(actual: &[Vec<f32>]) -> TestResult {
    let (expected, absolute, relative) = oracle_rows()?;
    assert_eq!(actual.len(), expected.len());
    for (row_index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(
            actual.len(),
            expected.len(),
            "prefix {row_index} vocabulary"
        );
        for (column, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            let limit = absolute + relative * expected.abs();
            assert!(
                (actual - expected).abs() <= limit,
                "prefix {row_index}, column {column}: actual {actual}, upstream {expected}, limit {limit}"
            );
        }
    }
    Ok(())
}

fn prefill_rows(
    runtime: &mut Runtime<MetalBackend>,
    dtype: KvCacheDtype,
    budget: usize,
) -> TestResult<Vec<Vec<f32>>> {
    let mut rows = Vec::with_capacity(PROMPT.len());
    for end in 1..=PROMPT.len() {
        let session = chunked_prefill(runtime, &PROMPT[..end], dtype, budget)?;
        rows.push(retained_logits(runtime, &session)?);
    }
    Ok(rows)
}

fn reported_prefill_method(
    runtime: &mut Runtime<MetalBackend>,
    prompt: &[u32],
    dtype: KvCacheDtype,
) -> TestResult<PrefillMethod> {
    let mut session = GenerationSession::new();
    let result = runtime.generate_session_tokens_with_stop(
        &mut session,
        prompt,
        options(dtype, 1),
        |_| Ok(()),
        || false,
        || true,
    )?;
    Ok(result.stats.prefill_method)
}

fn generate(
    runtime: &mut Runtime<MetalBackend>,
    session: &mut GenerationSession<MetalBackend>,
    prompt: &[u32],
    dtype: KvCacheDtype,
) -> TestResult<Vec<u32>> {
    Ok(runtime
        .generate_session_tokens(session, prompt, options(dtype, 4), |_| Ok(()), || false)?
        .tokens)
}

fn assert_scaled_rows(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_scaled_logit_close(actual, expected, &format!("{label} value {index}"));
    }
}

fn assert_continuation(
    runtime: &mut Runtime<MetalBackend>,
    prompt: &[u32],
    dtype: KvCacheDtype,
    budgets: &[usize],
) -> TestResult {
    let mut extended = prompt.to_vec();
    extended.push(2);
    let source = chunked_prefill(runtime, &extended, dtype, extended.len())?;
    let mut sequential = runtime.fork_session_prefix(&source, prompt.len())?;
    let sequential_logits = retained_logits(runtime, &sequential)?;
    let expected = generate(runtime, &mut sequential, prompt, dtype)?;
    assert_eq!(expected.len(), 4, "sequential continuation length");
    for &budget in budgets {
        let mut chunked = chunked_prefill(runtime, prompt, dtype, budget)?;
        let chunked_logits = retained_logits(runtime, &chunked)?;
        assert_scaled_rows(
            &chunked_logits,
            &sequential_logits,
            &format!("{dtype:?} budget {budget} retained logits"),
        );
        assert_eq!(
            generate(runtime, &mut chunked, prompt, dtype)?,
            expected,
            "{dtype:?} budget {budget} continuation"
        );
    }
    Ok(())
}

fn assert_chunk_invariance(
    runtime: &mut Runtime<MetalBackend>,
    prompt: &[u32],
    dtype: KvCacheDtype,
    budgets: &[usize],
) -> TestResult {
    let mut expected = None;
    for &budget in budgets {
        let session = chunked_prefill(runtime, prompt, dtype, budget)?;
        let actual = logit_bits(&retained_logits(runtime, &session)?);
        if let Some(expected) = &expected {
            assert_eq!(actual, *expected, "{dtype:?} budget {budget}");
        } else {
            expected = Some(actual);
        }
    }
    Ok(())
}

struct BranchSample {
    token: u32,
    logits: Vec<u32>,
}

struct Branch {
    session: GenerationSession<MetalBackend>,
    transcript: Vec<u32>,
    options: GenerateOptions,
    samples: Vec<BranchSample>,
}

fn batch_inputs(branches: &mut [Branch]) -> Vec<BatchSession<'_, MetalBackend>> {
    branches
        .iter_mut()
        .map(|branch| BatchSession {
            session: &mut branch.session,
            transcript: &branch.transcript,
            options: &branch.options,
        })
        .collect()
}

fn record_branch_samples(
    runtime: &mut Runtime<MetalBackend>,
    branches: &mut [Branch],
    tokens: Vec<GeneratedToken>,
) -> TestResult {
    assert_eq!(tokens.len(), BRANCHES);
    for (branch, token) in branches.iter_mut().zip(tokens) {
        assert_eq!(branch.session.evaluated_tokens(), branch.transcript);
        branch.samples.push(BranchSample {
            token: token.id,
            logits: logit_bits(&retained_logits(runtime, &branch.session)?),
        });
        branch.transcript.push(token.id);
    }
    Ok(())
}

fn batched_branches(
    runtime: &mut Runtime<MetalBackend>,
    parent: &GenerationSession<MetalBackend>,
    prompt: &[u32],
    sampler: Sampler,
) -> TestResult<Vec<Branch>> {
    let children = runtime.fork_branches(
        parent,
        NonZeroUsize::new(BRANCHES).unwrap(),
        NonZeroUsize::new(BATCH_STEPS).unwrap(),
    )?;
    assert_eq!(children.len(), BRANCHES);
    let mut branches = children
        .into_iter()
        .enumerate()
        .map(|(seed, session)| Branch {
            session,
            transcript: prompt.to_vec(),
            options: GenerateOptions {
                sampler: sampler.clone(),
                seed: seed as u64,
                ..options(KvCacheDtype::F16, 1)
            },
            samples: Vec::new(),
        })
        .collect::<Vec<_>>();
    let first = runtime.sample_session_batch_retained(&mut batch_inputs(&mut branches))?;
    record_branch_samples(runtime, &mut branches, first)?;
    for _ in 0..BATCH_STEPS {
        let mut inputs = batch_inputs(&mut branches);
        for input in &inputs {
            assert!(runtime.batch_session_ready(input.session, input.transcript, input.options));
        }
        let before = runtime.backend().attention_rows_stats();
        let tokens = runtime.generate_session_batch_token(&mut inputs)?;
        let after = runtime.backend().attention_rows_stats();
        let dispatches = after.dispatches - before.dispatches;
        assert!(dispatches > 0, "hybrid decode must call attention rows");
        assert_eq!(after.rows - before.rows, dispatches * BRANCHES);
        record_branch_samples(runtime, &mut branches, tokens)?;
    }
    Ok(branches)
}

fn assert_isolated_branch(
    runtime: &mut Runtime<MetalBackend>,
    parent: &GenerationSession<MetalBackend>,
    prompt: &[u32],
    branch: Branch,
) -> TestResult {
    let Branch {
        mut session,
        options,
        samples,
        ..
    } = branch;
    runtime.discard_session(&mut session)?;
    let mut isolated = runtime.fork_session(parent)?;
    let mut transcript = prompt.to_vec();
    assert_eq!(samples.len(), BATCH_STEPS + 1);
    for (step, expected) in samples.into_iter().enumerate() {
        let result = runtime.generate_session_tokens(
            &mut isolated,
            &transcript,
            options.clone(),
            |_| Ok(()),
            || false,
        )?;
        assert_eq!(isolated.evaluated_tokens(), transcript);
        assert_eq!(
            result.tokens,
            [expected.token],
            "seed {}, step {step}",
            options.seed
        );
        // Row GEMV, attention, recurrent, and elementwise kernels preserve each row's
        // arithmetic order. Equal parent state and tokens therefore require equal logit bits.
        assert_eq!(
            logit_bits(&retained_logits(runtime, &isolated)?),
            expected.logits,
            "seed {}, step {step} raw logits",
            options.seed
        );
        transcript.extend(result.tokens);
    }
    runtime.discard_session(&mut isolated)?;
    Ok(())
}

fn assert_batched_branches_match_isolated(
    runtime: &mut Runtime<MetalBackend>,
    prompt: &[u32],
) -> TestResult {
    let mut parent = chunked_prefill(runtime, prompt, KvCacheDtype::F16, prompt.len())?;
    let parent_logits = logit_bits(&retained_logits(runtime, &parent)?);
    for sampler in [
        Sampler::greedy(),
        Sampler::temperature(0.8).then(Truncation::TopP(0.95)),
    ] {
        let branches = batched_branches(runtime, &parent, prompt, sampler)?;
        for branch in branches {
            assert_isolated_branch(runtime, &parent, prompt, branch)?;
        }
        assert_eq!(parent.evaluated_tokens(), prompt);
        assert_eq!(
            logit_bits(&retained_logits(runtime, &parent)?),
            parent_logits
        );
    }
    runtime.discard_session(&mut parent)?;
    Ok(())
}

#[test]
fn head256_metal_batched_branches_match_isolated() -> TestResult {
    let Some(backend) = metal_backend() else {
        return Ok(());
    };
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(backend, &fixture.0)?;
    assert_eq!(runtime.backend().max_batch_size().get(), 8);
    assert_batched_branches_match_isolated(&mut runtime, &PROMPT)
}

#[test]
fn head256_metal_runtime_matches_pinned_upstream() -> TestResult {
    let Some(backend) = metal_backend() else {
        return Ok(());
    };
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(backend, &fixture.0)?;
    assert_eq!(runtime.backend().max_batch_size().get(), 8);
    assert!(!runtime.backend().verify_supported());
    let mut tokens = PROMPT.to_vec();
    tokens.push(0);
    let mut rows = Vec::new();
    runtime.evaluate_logits(&tokens, tokens.len(), KvCacheDtype::F16, |_, logits| {
        rows.push(logits.to_vec());
        Ok(())
    })?;
    assert_oracle_rows(&rows)
}

#[test]
fn head256_metal_chunked_prefill_matches_pinned_upstream() -> TestResult {
    let Some(backend) = metal_backend() else {
        return Ok(());
    };
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(backend, &fixture.0)?;
    let dtype = KvCacheDtype::F16;
    assert_eq!(
        reported_prefill_method(&mut runtime, &PROMPT, dtype)?,
        PrefillMethod::ChunkedGpu,
        "{dtype:?} prefill method"
    );
    for budget in [3, PROMPT.len()] {
        assert_oracle_rows(&prefill_rows(&mut runtime, dtype, budget)?)?;
    }
    Ok(())
}

#[test]
fn head256_metal_chunked_prefill_is_chunk_invariant() -> TestResult {
    let Some(backend) = metal_backend() else {
        return Ok(());
    };
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(backend, &fixture.0)?;
    let dtype = KvCacheDtype::F16;
    assert_chunk_invariance(&mut runtime, &PROMPT, dtype, &[1, 2, 3, 8, PROMPT.len()])?;
    Ok(())
}

#[test]
fn head256_metal_chunked_prefill_continuation_matches_sequential() -> TestResult {
    let Some(backend) = metal_backend() else {
        return Ok(());
    };
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(backend, &fixture.0)?;
    assert_continuation(&mut runtime, &PROMPT, KvCacheDtype::F16, &[3, PROMPT.len()])?;
    Ok(())
}

#[test]
fn head256_metal_prefill_reuses_allocations_between_quanta() -> TestResult {
    let Some(backend) = metal_backend() else {
        return Ok(());
    };
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(backend, &fixture.0)?;
    let dtype = KvCacheDtype::F16;
    let mut session = GenerationSession::new();
    let pending = runtime.begin_prefill(&mut session, &PROMPT, options(dtype, 1))?;
    let baseline = runtime.backend().memory_accounting().allocations;
    let budget = NonZeroUsize::new(3).unwrap();
    let ready = advance_to_ready(&mut runtime, pending, budget, |before, after| {
        assert_eq!(before, baseline, "{dtype:?} before advance");
        assert_eq!(after, before, "{dtype:?} advance");
        Ok(())
    })?;
    runtime.finish_prefill(ready, &mut session)?;
    Ok(())
}

fn is_unsupported_hybrid_dtype(error: &RuntimeError) -> bool {
    let RuntimeError::SessionFailure { effect, source } = error else {
        return false;
    };
    *effect == SessionFailureEffect::Unchanged
        && matches!(
            **source,
            RuntimeError::HybridExecutionUnsupported("requested attention shape or KV storage")
        )
}

#[test]
fn head256_metal_hybrid_rejects_unsupported_kv_without_state_changes() -> TestResult {
    let Some(backend) = metal_backend() else {
        return Ok(());
    };
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(backend, &fixture.0)?;
    let mut session = chunked_prefill(&mut runtime, &PROMPT, KvCacheDtype::F16, PROMPT.len())?;
    let tokens = session.evaluated_tokens().to_vec();
    let logits = logit_bits(&retained_logits(&mut runtime, &session)?);
    let accounting = runtime.backend().memory_accounting();
    for dtype in [KvCacheDtype::F32, KvCacheDtype::Q8] {
        let error = match runtime.begin_prefill(&mut session, &PROMPT, options(dtype, 1)) {
            Ok(_) => return Err("unsupported hybrid KV dtype was accepted".into()),
            Err(error) => error,
        };
        assert!(
            is_unsupported_hybrid_dtype(&error),
            "{dtype:?} returned unexpected error: {error}"
        );
        assert_eq!(session.evaluated_tokens(), tokens.as_slice());
        assert_eq!(runtime.backend().memory_accounting(), accounting);
        assert_eq!(
            logit_bits(&retained_logits(&mut runtime, &session)?),
            logits
        );
        assert_eq!(runtime.backend().memory_accounting(), accounting);
    }
    Ok(())
}

#[test]
#[ignore = "requires LEONE_METAL_QWEN35_MODEL and an Apple GPU"]
fn qwen35_metal_chunked_prefill_matches_sequential() -> TestResult {
    let Some(backend) = metal_backend() else {
        return Ok(());
    };
    let path = qwen35_model().ok_or("LEONE_METAL_QWEN35_MODEL is required")?;
    let mut runtime = Runtime::load(backend, &path)?;
    let prompt = qwen35_prompt_tokens(300);
    let budgets = [64, 256, prompt.len()];
    assert_chunk_invariance(&mut runtime, &prompt, KvCacheDtype::F16, &budgets)?;
    assert_continuation(&mut runtime, &prompt, KvCacheDtype::F16, &budgets)?;
    Ok(())
}

#[test]
#[ignore = "requires LEONE_METAL_QWEN35_MODEL and an Apple GPU"]
fn qwen35_metal_batched_branches_match_isolated() -> TestResult {
    let Some(backend) = metal_backend() else {
        return Ok(());
    };
    let path = qwen35_model().ok_or("LEONE_METAL_QWEN35_MODEL is required")?;
    let mut runtime = Runtime::load(backend, &path)?;
    assert_eq!(runtime.backend().max_batch_size().get(), 8);
    assert_batched_branches_match_isolated(&mut runtime, &qwen35_prompt_tokens(300))
}
