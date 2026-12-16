use leone::{
    Backend, CpuBackend, DecodeExecution, GenerateOptions, GenerationSession, KvCacheDtype,
    LogitDigests, PendingPrefill, PrefillProgress, Runtime,
};
use leone_cuda::CudaBackend;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::error::Error;
use std::io;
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
const CANDIDATES: [u32; 8] = [2, 4, 6, 8, 10, 12, 14, 16];
const CONTINUATION: [u32; 3] = [17, 18, 19];
// Fixed before CUDA execution. CUDA GEMV rounds activations to q8_1;
// the pinned upstream oracle uses FP32 activations and exact Q8_0 weights.
const CUDA_ABSOLUTE: f32 = 1e-3;
const CUDA_RELATIVE: f32 = 1e-3;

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
            "leone-head256-{}-{}.gguf",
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

fn assert_model_shape<B: Backend>(runtime: &Runtime<B>) {
    let config = runtime.model().config();
    assert_eq!(config.n_embd, 32);
    assert_eq!(config.head_dim, 256);
    assert_eq!(config.n_head * config.head_dim, 512);
    assert_eq!(config.n_layer, 4);
}

fn evaluate<B: Backend>(
    runtime: &mut Runtime<B>,
    dtype: KvCacheDtype,
) -> TestResult<Vec<Vec<f32>>> {
    let mut tokens = PROMPT.to_vec();
    tokens.push(0);
    let mut rows = Vec::new();
    let scored = runtime.evaluate_logits(&tokens, tokens.len(), dtype, |position, logits| {
        assert_eq!(position, rows.len() + 1);
        rows.push(logits.to_vec());
        Ok(())
    })?;
    assert_eq!(scored, PROMPT.len());
    Ok(rows)
}

fn assert_rows(rows: &[Vec<f32>], absolute: f32, relative: f32) -> TestResult {
    let oracle: Value = serde_json::from_str(ORACLE)?;
    let expected = oracle["decode"].as_array().unwrap();
    assert_eq!(rows.len(), expected.len());
    for (row, expected) in rows.iter().zip(expected) {
        let values = expected["logits"]["values"].as_array().unwrap();
        assert_eq!(row.len(), values.len());
        for (column, (&actual, expected)) in row.iter().zip(values).enumerate() {
            let expected = expected.as_f64().unwrap() as f32;
            let limit = absolute + relative * expected.abs();
            assert!(
                (actual - expected).abs() <= limit,
                "column {column}: actual {actual}, upstream {expected}, limit {limit}"
            );
        }
    }
    Ok(())
}

#[test]
fn head256_cpu_runtime_matches_pinned_upstream() -> TestResult {
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(CpuBackend::new(), &fixture.0)?;
    assert_model_shape(&runtime);
    let oracle: Value = serde_json::from_str(ORACLE)?;
    let absolute = oracle["tolerance"]["absolute"].as_f64().unwrap() as f32;
    let relative = oracle["tolerance"]["relative"].as_f64().unwrap() as f32;
    assert_rows(
        &evaluate(&mut runtime, KvCacheDtype::F32)?,
        absolute,
        relative,
    )
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_cuda_runtime_matches_pinned_upstream() -> TestResult {
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    assert_model_shape(&runtime);
    for dtype in [KvCacheDtype::F32, KvCacheDtype::F16, KvCacheDtype::Q8] {
        assert_rows(
            &evaluate(&mut runtime, dtype)?,
            CUDA_ABSOLUTE,
            CUDA_RELATIVE,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_greedy_decode_with_digests_uses_one_transfer_per_step() -> TestResult {
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    let mut session = GenerationSession::new();
    prefill(&mut runtime, &mut session, &PROMPT, KvCacheDtype::F16)?;
    assert_eq!(
        runtime
            .backend()
            .memory_accounting()
            .untracked
            .execution_streams,
        1
    );
    let mut token = CANDIDATES[0];
    let mut steady = None;
    let modes = [LogitDigests::Enabled; 6]
        .into_iter()
        .chain([LogitDigests::Disabled, LogitDigests::Enabled]);
    for mode in modes {
        let before = runtime.backend().device_to_host_transfers();
        let (next, digest) = runtime.advance_hybrid_greedy_session(&mut session, token, mode)?;
        let after = runtime.backend().device_to_host_transfers();
        assert_eq!(after - before, 1);
        // Step 0 may size decode workspaces. With two query heads this fixture
        // decodes through fallback attention, which frees its row scratch and
        // span tables within each step, so only live memory stays fixed.
        let live = live_memory(runtime.backend());
        assert_eq!(*steady.get_or_insert(live), live);
        let logits = retained_logits(&mut runtime, &session)?;
        assert_eq!(Some(next as usize), leone::argmax(&logits));
        let expected = (mode == LogitDigests::Enabled)
            .then(|| leone::backend::fallback::logit_digest(&logits));
        assert_eq!(digest, expected);
        token = next;
    }
    let before = runtime.backend().device_to_host_transfers();
    runtime.discard_session(&mut session)?;
    assert_eq!(runtime.backend().device_to_host_transfers(), before);
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_greedy_digests_match_live_decode_after_hibernate_wake() -> TestResult {
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    let mut session = GenerationSession::new();
    prefill(&mut runtime, &mut session, &PROMPT, KvCacheDtype::F16)?;

    let mut live = runtime.fork_session(&session)?;
    let mut token = CANDIDATES[0];
    for index in 0..3 {
        if index > 0 {
            let snapshot = runtime.hibernate_session(&mut session)?;
            assert!(session.is_empty());
            session = runtime.wake_session(&snapshot)?;
        }
        let actual = advance_digest_step(&mut runtime, &mut session, token)?;
        let expected = advance_digest_step(&mut runtime, &mut live, token)?;
        assert_eq!(actual, expected);
        assert_eq!(session.evaluated_tokens(), live.evaluated_tokens());
        token = expected.0;
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_greedy_digests_match_source_after_fork() -> TestResult {
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    let mut session = GenerationSession::new();
    prefill(&mut runtime, &mut session, &PROMPT, KvCacheDtype::F16)?;
    let (mut token, _) = advance_digest_step(&mut runtime, &mut session, CANDIDATES[0])?;
    for _ in 0..2 {
        let before = runtime.backend().device_to_host_transfers();
        let mut child = runtime.fork_session(&session)?;
        assert_eq!(runtime.backend().device_to_host_transfers(), before);
        let actual = advance_digest_step(&mut runtime, &mut child, token)?;
        let expected = advance_digest_step(&mut runtime, &mut session, token)?;
        assert_eq!(actual, expected);
        token = expected.0;
    }
    Ok(())
}

fn advance_digest_step(
    runtime: &mut Runtime<CudaBackend>,
    session: &mut GenerationSession<CudaBackend>,
    token: u32,
) -> TestResult<(u32, [u8; 32])> {
    let before = runtime.backend().device_to_host_transfers();
    let (next, digest) =
        runtime.advance_hybrid_greedy_session(session, token, LogitDigests::Enabled)?;
    assert_eq!(runtime.backend().device_to_host_transfers() - before, 1);
    let logits = retained_logits(runtime, session)?;
    assert_eq!(Some(next as usize), leone::argmax(&logits));
    let expected = leone::backend::fallback::logit_digest(&logits);
    assert_eq!(digest, Some(expected));
    Ok((next, expected))
}

fn generate<B: Backend>(
    runtime: &mut Runtime<B>,
    session: &mut GenerationSession<B>,
    prompt: &[u32],
    count: usize,
    dtype: KvCacheDtype,
) -> TestResult<Vec<u32>> {
    let mut options = GenerateOptions::greedy(count);
    options.decode_execution = DecodeExecution::Eager;
    options.kv_cache_dtype = dtype;
    Ok(runtime
        .generate_session_tokens(session, prompt, options, |_| Ok(()), || false)?
        .tokens)
}

fn prefill(
    runtime: &mut Runtime<CudaBackend>,
    session: &mut GenerationSession<CudaBackend>,
    prompt: &[u32],
    dtype: KvCacheDtype,
) -> TestResult {
    let mut options = GenerateOptions::greedy(1);
    options.decode_execution = DecodeExecution::Eager;
    options.kv_cache_dtype = dtype;
    let pending = runtime.begin_prefill(session, prompt, options)?;
    finish_pending_prefill(runtime, session, pending, None)
}

fn finish_pending_prefill(
    runtime: &mut Runtime<CudaBackend>,
    session: &mut GenerationSession<CudaBackend>,
    mut pending: PendingPrefill<CudaBackend>,
    budget: Option<std::num::NonZeroUsize>,
) -> TestResult {
    // The first chunk may allocate decode scratch for each matrix and attention shape.
    let mut check_allocations = false;
    loop {
        let chunk_budget = budget.unwrap_or_else(|| pending.minimum_budget());
        let allocations = non_graph_allocations(runtime.backend());
        let progress = runtime.advance_prefill(pending, chunk_budget, || false)?;
        if check_allocations {
            assert_eq!(non_graph_allocations(runtime.backend()), allocations);
        }
        check_allocations = budget.is_some();
        match progress {
            PrefillProgress::Pending(next) => pending = next,
            PrefillProgress::Ready(ready) => {
                runtime.finish_prefill(ready, session)?;
                return Ok(());
            }
            PrefillProgress::Cancelled(_) => {
                return Err(io::Error::other("unexpected prefill cancellation").into())
            }
        }
    }
}

fn live_memory(backend: &CudaBackend) -> (u64, u64) {
    let accounting = backend.memory_accounting();
    (accounting.live_allocations, accounting.live_bytes)
}

fn non_graph_allocations(backend: &CudaBackend) -> u64 {
    let accounting = backend.memory_accounting();
    // KV span descriptor uploads use GraphBuffer.
    accounting.allocations
        - accounting
            .class(leone::MemoryClass::GraphBuffer)
            .allocations
}

fn retained_logits<B: Backend>(
    runtime: &mut Runtime<B>,
    session: &GenerationSession<B>,
) -> TestResult<Vec<f32>> {
    let mut logits = vec![0.0; runtime.vocab_size()];
    assert_eq!(
        runtime.read_session_logits(session, &mut logits)?,
        session.evaluated_tokens().len()
    );
    Ok(logits)
}

fn logit_bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().map(|value| value.to_bits()).collect()
}

fn prefill_token(
    runtime: &mut Runtime<CudaBackend>,
    session: &mut GenerationSession<CudaBackend>,
    transcript: &mut Vec<u32>,
    token: u32,
    dtype: KvCacheDtype,
) -> TestResult<Vec<u32>> {
    transcript.push(token);
    prefill(runtime, session, transcript, dtype)?;
    Ok(logit_bits(&retained_logits(runtime, session)?))
}

fn continue_fork<B: Backend>(
    runtime: &mut Runtime<B>,
    source: &mut GenerationSession<B>,
    transcript: &[u32],
    dtype: KvCacheDtype,
) -> TestResult<Vec<u32>> {
    let before = retained_logits(runtime, source)?;
    let positions = source.evaluated_tokens().to_vec();
    let mut child = runtime.fork_session(source)?;
    assert_eq!(retained_logits(runtime, &child)?, before);
    let suffix = generate(runtime, &mut child, transcript, 2, dtype)?;
    assert_eq!(retained_logits(runtime, source)?, before);
    assert_eq!(source.evaluated_tokens(), positions);
    assert_eq!(generate(runtime, source, transcript, 2, dtype)?, suffix);
    Ok(suffix)
}

fn session_tokens<B: Backend>(
    runtime: &mut Runtime<B>,
    dtype: KvCacheDtype,
) -> TestResult<Vec<u32>> {
    let cold = generate(runtime, &mut GenerationSession::new(), &PROMPT, 4, dtype)?;
    let mut source = GenerationSession::new();
    let mut tokens = generate(runtime, &mut source, &PROMPT, 2, dtype)?;
    let mut transcript = PROMPT.to_vec();
    transcript.extend_from_slice(&tokens);
    tokens.extend(continue_fork(runtime, &mut source, &transcript, dtype)?);
    assert_eq!(tokens, cold);
    Ok(tokens)
}

fn verify_rows_width(
    runtime: &mut Runtime<CudaBackend>,
    base: &GenerationSession<CudaBackend>,
    candidates: &[u32],
    width: usize,
    dtype: KvCacheDtype,
) -> TestResult {
    let mut verified = runtime.fork_session(base)?;
    let mut expected = Vec::new();
    let accepted =
        runtime.verify_hybrid_session_rows(&mut verified, &candidates[..width], |logits| {
            expected.extend_from_slice(logits);
            0
        })?;
    assert_eq!(accepted, 0);
    let vocabulary = runtime.vocab_size();
    assert_eq!(expected.len(), width * vocabulary);

    let mut decoded = runtime.fork_session(base)?;
    let mut transcript = PROMPT.to_vec();
    for (row, token) in candidates[..width].iter().copied().enumerate() {
        let actual = prefill_token(runtime, &mut decoded, &mut transcript, token, dtype)?;
        let start = row * vocabulary;
        let expected = &expected[start..start + vocabulary];
        assert_eq!(actual, logit_bits(expected), "candidate row {row}");
    }
    Ok(())
}

fn verify_rows_continuation(
    runtime: &mut Runtime<CudaBackend>,
    base: &GenerationSession<CudaBackend>,
    candidates: &[u32],
    accepted: usize,
    dtype: KvCacheDtype,
) -> TestResult {
    let mut verified = runtime.fork_session(base)?;
    assert_eq!(
        runtime.verify_hybrid_session_rows(&mut verified, candidates, |_| accepted)?,
        accepted
    );

    let mut plain = runtime.fork_session(base)?;
    let mut plain_transcript = PROMPT.to_vec();
    for token in candidates[..accepted].iter().copied() {
        prefill_token(runtime, &mut plain, &mut plain_transcript, token, dtype)?;
    }
    let mut verified_transcript = PROMPT.to_vec();
    verified_transcript.extend_from_slice(&candidates[..accepted]);
    assert_eq!(
        verified.evaluated_tokens(),
        plain.evaluated_tokens(),
        "accepted rows {accepted}"
    );
    assert_eq!(
        verified.evaluated_tokens(),
        verified_transcript.as_slice(),
        "accepted rows {accepted}"
    );
    assert_eq!(
        plain.evaluated_tokens(),
        plain_transcript.as_slice(),
        "accepted rows {accepted}"
    );
    let actual_logits = logit_bits(&retained_logits(runtime, &verified)?);
    let expected_logits = logit_bits(&retained_logits(runtime, &plain)?);
    assert_eq!(actual_logits, expected_logits, "accepted rows {accepted}");

    for (step, token) in CONTINUATION.iter().copied().enumerate() {
        let expected = prefill_token(runtime, &mut plain, &mut plain_transcript, token, dtype)?;
        let actual = prefill_token(
            runtime,
            &mut verified,
            &mut verified_transcript,
            token,
            dtype,
        )?;
        assert_eq!(actual, expected, "accepted rows {accepted}, step {step}");
        assert_eq!(
            verified_transcript, plain_transcript,
            "accepted rows {accepted}, step {step}"
        );
        assert_eq!(
            verified.evaluated_tokens(),
            verified_transcript.as_slice(),
            "accepted rows {accepted}, step {step}"
        );
        assert_eq!(
            plain.evaluated_tokens(),
            plain_transcript.as_slice(),
            "accepted rows {accepted}, step {step}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_cuda_continuation_and_fork_match_cpu() -> TestResult {
    let fixture = Fixture::new()?;
    let mut cpu = Runtime::load(CpuBackend::new(), &fixture.0)?;
    let mut cuda = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    for dtype in [KvCacheDtype::F32, KvCacheDtype::F16, KvCacheDtype::Q8] {
        assert_eq!(
            session_tokens(&mut cuda, dtype)?,
            session_tokens(&mut cpu, dtype)?
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_cuda_verify_rows_match_token_decode_logits() -> TestResult {
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    let dtype = KvCacheDtype::F16;
    let mut base = GenerationSession::new();
    prefill(&mut runtime, &mut base, &PROMPT, dtype)?;
    assert_eq!(base.evaluated_tokens(), &PROMPT);

    for width in 1..=CANDIDATES.len() {
        verify_rows_width(&mut runtime, &base, &CANDIDATES, width, dtype)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_cuda_verify_rows_continuation_matches_plain_decode() -> TestResult {
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    let dtype = KvCacheDtype::F16;
    let mut base = GenerationSession::new();
    prefill(&mut runtime, &mut base, &PROMPT, dtype)?;

    for accepted in 0..=CANDIDATES.len() {
        verify_rows_continuation(&mut runtime, &base, &CANDIDATES, accepted, dtype)?;
    }
    Ok(())
}

fn chunked_prefill(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
    dtype: KvCacheDtype,
    budget: usize,
) -> TestResult<GenerationSession<CudaBackend>> {
    let mut session = GenerationSession::new();
    let mut options = GenerateOptions::greedy(1);
    options.decode_execution = DecodeExecution::Eager;
    options.kv_cache_dtype = dtype;
    let pending = runtime.begin_prefill(&mut session, prompt, options)?;
    assert_eq!(pending.minimum_budget().get(), prompt.len());
    let budget = std::num::NonZeroUsize::new(budget).unwrap();
    finish_pending_prefill(runtime, &mut session, pending, Some(budget))?;
    Ok(session)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_cuda_chunked_prefill_matches_pinned_upstream() -> TestResult {
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    for dtype in [KvCacheDtype::F32, KvCacheDtype::F16, KvCacheDtype::Q8] {
        for budget in [3, PROMPT.len()] {
            let mut rows = Vec::new();
            for end in 1..=PROMPT.len() {
                let session = chunked_prefill(&mut runtime, &PROMPT[..end], dtype, budget)?;
                rows.push(retained_logits(&mut runtime, &session)?);
            }
            assert_rows(&rows, CUDA_ABSOLUTE, CUDA_RELATIVE)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_cuda_chunked_prefill_continuation_matches_sequential() -> TestResult {
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    for dtype in [KvCacheDtype::F32, KvCacheDtype::F16, KvCacheDtype::Q8] {
        let mut extended = PROMPT.to_vec();
        extended.push(CANDIDATES[0]);
        let source = chunked_prefill(&mut runtime, &extended, dtype, extended.len())?;
        // A shorter hybrid prefix replays every token through decode.
        let mut sequential = runtime.fork_session_prefix(&source, PROMPT.len())?;
        let mut restored = GenerationSession::new();
        restored.restore(sequential.checkpoint());
        let expected = generate(&mut runtime, &mut sequential, &PROMPT, 4, dtype)?;
        assert_eq!(
            generate(&mut runtime, &mut restored, &PROMPT, 4, dtype)?,
            expected
        );
        assert_eq!(
            logit_bits(&retained_logits(&mut runtime, &restored)?),
            logit_bits(&retained_logits(&mut runtime, &sequential)?)
        );
        for budget in [3, PROMPT.len()] {
            let mut chunked = chunked_prefill(&mut runtime, &PROMPT, dtype, budget)?;
            assert_eq!(
                generate(&mut runtime, &mut chunked, &PROMPT, 4, dtype)?,
                expected
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_cuda_restored_session_matches_live_session_bitwise() -> TestResult {
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    for dtype in [KvCacheDtype::F32, KvCacheDtype::F16, KvCacheDtype::Q8] {
        let mut live = GenerationSession::new();
        let tokens = generate(&mut runtime, &mut live, &PROMPT, 4, dtype)?;
        let checkpoint = live.checkpoint();
        assert_eq!(checkpoint.prefill_boundary(), PROMPT.len());
        let mut transcript = PROMPT.to_vec();
        transcript.extend_from_slice(&tokens);
        let mut restored = GenerationSession::new();
        restored.restore(checkpoint.clone());
        let mut pending = GenerationSession::new();
        pending.restore(checkpoint);
        let live_tokens = generate(&mut runtime, &mut live, &transcript, 3, dtype)?;
        let expected = logit_bits(&retained_logits(&mut runtime, &live)?);
        assert_eq!(
            generate(&mut runtime, &mut restored, &transcript, 3, dtype)?,
            live_tokens
        );
        assert_eq!(
            logit_bits(&retained_logits(&mut runtime, &restored)?),
            expected
        );
        let mut live_transcript = transcript.clone();
        live_transcript.extend_from_slice(&live_tokens[..2]);
        prefill(&mut runtime, &mut pending, &live_transcript, dtype)?;
        assert_eq!(
            logit_bits(&retained_logits(&mut runtime, &pending)?),
            expected
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_cuda_restored_branch_matches_cold_session_bitwise() -> TestResult {
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    for dtype in [KvCacheDtype::F32, KvCacheDtype::F16, KvCacheDtype::Q8] {
        let mut live = GenerationSession::new();
        generate(&mut runtime, &mut live, &PROMPT, 4, dtype)?;
        let checkpoint = live.checkpoint();
        let mut branch = checkpoint.evaluated_tokens()[..PROMPT.len() + 1].to_vec();
        branch.extend_from_slice(&CONTINUATION);
        assert_ne!(
            branch[PROMPT.len() + 1],
            checkpoint.evaluated_tokens()[PROMPT.len() + 1]
        );
        let mut cold = GenerationSession::new();
        let cold_tokens = generate(&mut runtime, &mut cold, &branch, 2, dtype)?;
        let mut restored = GenerationSession::new();
        restored.restore(checkpoint);
        assert_eq!(
            generate(&mut runtime, &mut restored, &branch, 2, dtype)?,
            cold_tokens
        );
        assert_eq!(
            logit_bits(&retained_logits(&mut runtime, &restored)?),
            logit_bits(&retained_logits(&mut runtime, &cold)?)
        );
    }
    Ok(())
}

fn long_prompt() -> Vec<u32> {
    LONG_PATTERN.iter().copied().cycle().take(48).collect()
}

const LONG_PATTERN: [u32; 12] = [1, 7, 3, 9, 2, 4, 6, 8, 10, 12, 14, 16];

fn assert_restore_matches_live(
    runtime: &mut Runtime<CudaBackend>,
    live: &mut GenerationSession<CudaBackend>,
    transcript: &[u32],
    dtype: KvCacheDtype,
) -> TestResult {
    let mut restored = GenerationSession::new();
    restored.restore(live.checkpoint());
    let live_tokens = generate(runtime, live, transcript, 2, dtype)?;
    assert_eq!(
        generate(runtime, &mut restored, transcript, 2, dtype)?,
        live_tokens
    );
    assert_eq!(
        logit_bits(&retained_logits(runtime, &restored)?),
        logit_bits(&retained_logits(runtime, live)?)
    );
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_cuda_restore_replays_the_live_prompt_chunk_layout() -> TestResult {
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    let long = long_prompt();
    for dtype in [KvCacheDtype::F32, KvCacheDtype::F16, KvCacheDtype::Q8] {
        let mut small_chunks = GenerationSession::new();
        let mut options = GenerateOptions::greedy(3);
        options.decode_execution = DecodeExecution::Eager;
        options.kv_cache_dtype = dtype;
        options.prefill_chunk_tokens = 8;
        let tokens = runtime
            .generate_session_tokens(&mut small_chunks, &long, options, |_| Ok(()), || false)?
            .tokens;
        assert_eq!(
            small_chunks.checkpoint().prefill_chunks(),
            [8, 8, 8, 8, 8, 8]
        );
        let mut transcript = long.clone();
        transcript.extend_from_slice(&tokens);
        assert_restore_matches_live(&mut runtime, &mut small_chunks, &transcript, dtype)?;

        let mut budgeted = GenerationSession::new();
        let mut options = GenerateOptions::greedy(1);
        options.decode_execution = DecodeExecution::Eager;
        options.kv_cache_dtype = dtype;
        let pending = runtime.begin_prefill(&mut budgeted, &long, options)?;
        finish_pending_prefill(
            &mut runtime,
            &mut budgeted,
            pending,
            std::num::NonZeroUsize::new(8),
        )?;
        assert_eq!(budgeted.checkpoint().prefill_chunks(), [8, 8, 8, 8, 8, 8]);
        let tokens = generate(&mut runtime, &mut budgeted, &long, 3, dtype)?;
        let mut transcript = long.clone();
        transcript.extend_from_slice(&tokens);
        let mut replayed = GenerationSession::new();
        replayed.restore(budgeted.checkpoint());
        let mut options = GenerateOptions::greedy(1);
        options.decode_execution = DecodeExecution::Eager;
        options.kv_cache_dtype = dtype;
        let mut pending = runtime.begin_prefill(&mut replayed, &transcript, options)?;
        let budget = std::num::NonZeroUsize::new(12).expect("budget");
        let ready = loop {
            match runtime.advance_prefill(pending, budget, || false)? {
                PrefillProgress::Pending(next) => pending = next,
                PrefillProgress::Ready(ready) => break ready,
                PrefillProgress::Cancelled(_) => {
                    return Err(io::Error::other("unexpected prefill cancellation").into())
                }
            }
        };
        runtime.finish_prefill(ready, &mut replayed)?;
        assert_eq!(
            replayed.checkpoint().prefill_chunks(),
            budgeted.checkpoint().prefill_chunks()
        );
        assert_restore_matches_live(&mut runtime, &mut budgeted, &transcript, dtype)?;
        assert_later_turn_keeps_the_record(&mut runtime, &long, dtype)?;
    }
    Ok(())
}

/// A second turn reuses the session and runs through decode rows, so the record still ends at
/// the first turn's prompt and the session archives.
fn assert_later_turn_keeps_the_record(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
    dtype: KvCacheDtype,
) -> TestResult {
    let mut session = GenerationSession::new();
    let mut options = GenerateOptions::greedy(3);
    options.decode_execution = DecodeExecution::Eager;
    options.kv_cache_dtype = dtype;
    options.prefill_chunk_tokens = 8;
    let tokens = runtime
        .generate_session_tokens(&mut session, prompt, options.clone(), |_| Ok(()), || false)?
        .tokens;
    let mut transcript = prompt.to_vec();
    transcript.extend_from_slice(&tokens);
    transcript.extend_from_slice(&LONG_PATTERN[..8]);
    options.max_tokens = 1;
    runtime.generate_session_tokens(&mut session, &transcript, options, |_| Ok(()), || false)?;
    let checkpoint = session.checkpoint();
    assert_eq!(checkpoint.prefill_boundary(), prompt.len());
    assert_eq!(checkpoint.prefill_chunks(), [8, 8, 8, 8, 8, 8]);
    leone::SessionArchive::new("0".repeat(64), &checkpoint)?;
    Ok(())
}
