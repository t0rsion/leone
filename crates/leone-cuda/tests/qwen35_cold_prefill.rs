use leone::backend::Backend as _;
use leone::{
    DecodeExecution, GenerateOptions, GenerationSession, KvCacheDtype, LogitDigests,
    PendingPrefill, PrefillProgress, Runtime,
};
use leone_cuda::CudaBackend;
use std::error::Error;
use std::num::NonZeroUsize;
use std::path::PathBuf;

type TestResult = Result<(), Box<dyn Error>>;

#[test]
#[ignore = "requires models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf and an idle CUDA device"]
fn qwen35_9b_cuda_cold_chunked_prefill() -> TestResult {
    let mut runtime = Runtime::load(CudaBackend::new(0)?, model_path())?;
    let vocabulary = runtime.vocab_size();
    let prompt: Vec<u32> = (0..8192)
        .map(|index| u32::try_from((index * 37 + 1) % vocabulary).unwrap())
        .collect();
    let mut session = GenerationSession::new();
    let pending = runtime.begin_prefill(&mut session, &prompt, eager_f16(4096))?;
    finish_prefill(&mut runtime, &mut session, pending)?;
    assert_eq!(session.evaluated_tokens(), prompt);
    let mut logits = vec![0.0; vocabulary];
    assert_eq!(
        runtime.read_session_logits(&session, &mut logits)?,
        prompt.len()
    );
    assert!(logits.iter().all(|value| value.is_finite()));
    Ok(())
}

#[test]
#[ignore = "requires models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf and an idle CUDA device"]
fn qwen35_9b_cuda_steady_greedy_decode_allocates_nothing() -> TestResult {
    let mut runtime = Runtime::load(CudaBackend::new(0)?, model_path())?;
    let vocabulary = runtime.vocab_size();
    let prompt: Vec<u32> = (0..64)
        .map(|index| u32::try_from((index * 37 + 1) % vocabulary).unwrap())
        .collect();
    let mut session = GenerationSession::new();
    let pending = runtime.begin_prefill(&mut session, &prompt, eager_f16(prompt.len()))?;
    finish_prefill(&mut runtime, &mut session, pending)?;
    let mut token = prompt[0];
    let mut steady = None;
    for _ in 0..6 {
        let before = runtime.backend().device_to_host_transfers();
        let (next, digest) =
            runtime.advance_hybrid_greedy_session(&mut session, token, LogitDigests::Enabled)?;
        assert!(digest.is_some());
        assert_eq!(runtime.backend().device_to_host_transfers() - before, 1);
        // Step 0 may size decode workspaces. Later steps reuse them.
        let memory = runtime.backend().memory_accounting();
        let counts = (memory.allocations, memory.live_bytes);
        assert_eq!(*steady.get_or_insert(counts), counts);
        token = next;
    }
    Ok(())
}

fn model_path() -> PathBuf {
    std::env::var_os("LEONE_TEST_QWEN35_MODEL").map_or_else(
        || {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf")
        },
        PathBuf::from,
    )
}

#[test]
#[ignore = "requires the Qwen3.5 9B GGUF (LEONE_TEST_QWEN35_MODEL) and an idle CUDA device"]
fn qwen35_9b_restore_replays_a_non_default_prompt_chunk_layout_bitwise() -> TestResult {
    let path = model_path();
    if !path.is_file() {
        eprintln!(
            "skipped: {} is absent; set LEONE_TEST_QWEN35_MODEL",
            path.display()
        );
        return Ok(());
    }
    let mut runtime = Runtime::load(CudaBackend::new(0)?, path)?;
    let vocabulary = runtime.vocab_size();
    let prompt: Vec<u32> = (0..5000)
        .map(|index| u32::try_from((index * 37 + 1) % vocabulary).unwrap())
        .collect();

    let mut small_chunks = GenerationSession::new();
    let tokens = runtime
        .generate_session_tokens(
            &mut small_chunks,
            &prompt,
            eager_f16(1024),
            |_| Ok(()),
            || false,
        )?
        .tokens;
    assert_eq!(
        small_chunks.checkpoint().prefill_chunks(),
        [1024, 1024, 1024, 1024, 904]
    );
    assert_restore_matches_live(&mut runtime, &mut small_chunks, &prompt, &tokens)?;

    let mut small_budget = GenerationSession::new();
    prefill_with_budget(&mut runtime, &mut small_budget, &prompt, 1000)?;
    assert_eq!(small_budget.checkpoint().prefill_chunks(), [1000; 5]);
    let tokens = runtime
        .generate_session_tokens(
            &mut small_budget,
            &prompt,
            eager_f16(4096),
            |_| Ok(()),
            || false,
        )?
        .tokens;
    assert_restore_matches_live(&mut runtime, &mut small_budget, &prompt, &tokens)
}

/// Restores a copy of `live`, replays the transcript in 4096-token budget steps as the server
/// does, continues both sessions, and compares tokens and retained logits bitwise.
fn assert_restore_matches_live(
    runtime: &mut Runtime<CudaBackend>,
    live: &mut GenerationSession<CudaBackend>,
    prompt: &[u32],
    generated: &[u32],
) -> TestResult {
    let mut transcript = prompt.to_vec();
    transcript.extend_from_slice(generated);
    let mut restored = GenerationSession::new();
    restored.restore(live.checkpoint());
    prefill_with_budget(runtime, &mut restored, &transcript, 4096)?;
    let mut continued = Vec::new();
    let mut logits = Vec::new();
    for session in [live, &mut restored] {
        let mut options = eager_f16(4096);
        options.max_tokens = 2;
        continued.push(
            runtime
                .generate_session_tokens(session, &transcript, options, |_| Ok(()), || false)?
                .tokens,
        );
        let mut retained = vec![0.0f32; runtime.vocab_size()];
        runtime.read_session_logits(session, &mut retained)?;
        logits.push(
            retained
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
        );
    }
    assert_eq!(continued[0], continued[1]);
    let differ = logits[0]
        .iter()
        .zip(&logits[1])
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        differ,
        0,
        "{differ} of {} retained logits differ",
        logits[0].len()
    );
    Ok(())
}

fn prefill_with_budget(
    runtime: &mut Runtime<CudaBackend>,
    session: &mut GenerationSession<CudaBackend>,
    prompt: &[u32],
    budget: usize,
) -> TestResult {
    let mut pending = runtime.begin_prefill(session, prompt, eager_f16(4096))?;
    let budget = NonZeroUsize::new(budget).unwrap();
    loop {
        match runtime.advance_prefill(pending, budget, || false)? {
            PrefillProgress::Pending(next) => pending = next,
            PrefillProgress::Ready(ready) => return Ok(runtime.finish_prefill(ready, session)?),
            PrefillProgress::Cancelled(_) => panic!("unexpected prefill cancellation"),
        }
    }
}

fn eager_f16(prefill_chunk_tokens: usize) -> GenerateOptions {
    GenerateOptions {
        decode_execution: DecodeExecution::Eager,
        kv_cache_dtype: KvCacheDtype::F16,
        prefill_chunk_tokens,
        ..GenerateOptions::greedy(1)
    }
}

fn finish_prefill(
    runtime: &mut Runtime<CudaBackend>,
    session: &mut GenerationSession<CudaBackend>,
    mut pending: PendingPrefill<CudaBackend>,
) -> TestResult {
    let budget = NonZeroUsize::new(4096).unwrap();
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
