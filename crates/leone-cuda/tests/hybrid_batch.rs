use leone::backend::fallback::logit_digest;
use leone::{
    Backend, BatchSession, DecodeExecution, GenerateOptions, GeneratedToken, GenerationSession,
    KvCacheDtype, LogitCapture, LogitDigests, LogitSnapshot, MemoryClass, ModelArchitecture,
    PrefillProgress, Runtime, Sampler, SessionFailureEffect, Truncation,
};
use leone_cuda::CudaBackend;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::error::Error;
use std::io;
use std::num::NonZeroUsize;
use std::path::PathBuf;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const HEX: &str =
    include_str!("../../../research/oracle/fixtures/qwen35-head256-four-layer-gguf.hex");
const MANIFEST: &str =
    include_str!("../../../research/oracle/fixtures/qwen35-head256-four-layer-manifest.json");
const PROMPT: [u32; 4] = [1, 7, 3, 9];
const BRANCHES: usize = 5;

struct Fixture(PathBuf);

impl Fixture {
    fn new(case: &str) -> TestResult<Self> {
        assert!(HEX.trim().len().is_multiple_of(2));
        let bytes = HEX
            .trim()
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| Ok(u8::from_str_radix(std::str::from_utf8(pair)?, 16)?))
            .collect::<TestResult<Vec<_>>>()?;
        let manifest: Value = serde_json::from_str(MANIFEST)?;
        assert_eq!(
            bytes.len(),
            manifest["fixtures"][0]["bytes"].as_u64().unwrap() as usize
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            manifest["fixtures"][0]["sha256"].as_str().unwrap()
        );
        let fixture = Self(std::env::temp_dir().join(format!(
            "leone-hybrid-batch-head256-{case}-{}.gguf",
            std::process::id()
        )));
        std::fs::write(&fixture.0, bytes)?;
        Ok(fixture)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct Branch {
    session: GenerationSession<CudaBackend>,
    reference: Vec<ReferenceToken>,
    transcript: Vec<u32>,
    options: GenerateOptions,
}

struct ReferenceToken {
    id: u32,
    logits: Vec<f32>,
    digest: [u8; 32],
}

fn sampler_options(seed: u64, sampler: Sampler) -> GenerateOptions {
    GenerateOptions {
        sampler,
        seed,
        kv_cache_dtype: KvCacheDtype::F16,
        decode_execution: DecodeExecution::Eager,
        ..GenerateOptions::greedy(1)
    }
}

fn top_p_sampler() -> Sampler {
    Sampler::temperature(0.8).then(Truncation::TopP(0.95))
}

fn gate_sampler() -> Sampler {
    Sampler::temperature(0.8)
        .then(Truncation::TopK(NonZeroUsize::new(40).unwrap()))
        .then(Truncation::TopP(0.95))
        .then(Truncation::MinP(0.05))
}

fn options(seed: u64) -> GenerateOptions {
    sampler_options(seed, top_p_sampler())
}

fn prefill_parent(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
) -> TestResult<GenerationSession<CudaBackend>> {
    let mut parent = GenerationSession::new();
    parent.set_logit_digests(LogitDigests::Enabled);
    let mut pending = runtime.begin_prefill(&mut parent, prompt, options(0))?;
    loop {
        let budget = pending.minimum_budget();
        match runtime.advance_prefill(pending, budget, || false)? {
            PrefillProgress::Pending(next) => pending = next,
            PrefillProgress::Ready(ready) => {
                runtime.finish_prefill(ready, &mut parent)?;
                assert_eq!(parent.evaluated_tokens(), prompt);
                assert!(parent.logit_digests().is_empty());
                return Ok(parent);
            }
            PrefillProgress::Cancelled(_) => {
                return Err(io::Error::other("unexpected prefill cancellation").into());
            }
        }
    }
}

fn branches(
    runtime: &mut Runtime<CudaBackend>,
    parent: &GenerationSession<CudaBackend>,
    steps: usize,
    sampler: &Sampler,
    mixed: bool,
) -> TestResult<Vec<Branch>> {
    runtime
        .fork_branches(
            parent,
            NonZeroUsize::new(BRANCHES).unwrap(),
            NonZeroUsize::new(steps).unwrap(),
        )?
        .into_iter()
        .enumerate()
        .map(|(seed, mut session)| {
            let mut policy = sampler_options(seed as u64, sampler.clone());
            if mixed && seed == 2 {
                policy.sampler = Sampler::greedy();
            }
            let reference = single_stream(runtime, parent, &policy, steps)?;
            session.set_logit_digests(LogitDigests::Enabled);
            Ok(Branch {
                session,
                reference,
                transcript: parent.evaluated_tokens().to_vec(),
                options: policy,
            })
        })
        .collect()
}

fn single_stream(
    runtime: &mut Runtime<CudaBackend>,
    parent: &GenerationSession<CudaBackend>,
    options: &GenerateOptions,
    steps: usize,
) -> TestResult<Vec<ReferenceToken>> {
    let mut session = runtime.fork_session(parent)?;
    session.set_logit_digests(LogitDigests::Enabled);
    let vocabulary = runtime.vocab_size();
    let result = runtime.generate_session_tokens(
        &mut session,
        parent.evaluated_tokens(),
        GenerateOptions {
            max_tokens: steps,
            logit_capture: LogitCapture::Top(NonZeroUsize::new(vocabulary).unwrap()),
            ..options.clone()
        },
        |_| Ok(()),
        || false,
    )?;
    assert_eq!(
        result.tokens.len(),
        steps,
        "seed {}: single-stream generation ended early",
        options.seed
    );
    assert_eq!(result.logits.len(), steps);
    assert_eq!(result.stats.decode_evaluations, steps - 1);
    Ok(result
        .tokens
        .into_iter()
        .zip(result.logits)
        .enumerate()
        .map(|(index, (id, snapshot))| {
            assert_eq!(snapshot.sampled_token, id);
            assert_eq!(
                snapshot.input_position,
                parent.evaluated_tokens().len() + index - 1
            );
            let logits = raw_logits(snapshot, vocabulary);
            ReferenceToken {
                id,
                digest: logit_digest(&logits),
                logits,
            }
        })
        .collect())
}

fn raw_logits(mut snapshot: LogitSnapshot, vocabulary: usize) -> Vec<f32> {
    assert_eq!(
        snapshot.top.len(),
        vocabulary,
        "incomplete raw-logit capture"
    );
    snapshot.top.sort_unstable_by_key(|logit| logit.token);
    snapshot
        .top
        .into_iter()
        .enumerate()
        .map(|(column, logit)| {
            assert_eq!(logit.token as usize, column);
            logit.value
        })
        .collect()
}

fn emit(
    runtime: &mut Runtime<CudaBackend>,
    inputs: &mut [BatchSession<'_, CudaBackend>],
    index: usize,
) -> TestResult<(Vec<GeneratedToken>, u64)> {
    if index == 0 {
        for input in inputs.iter() {
            assert!(runtime.retained_session_ready(input.session, input.transcript, input.options));
        }
    } else {
        for input in inputs.iter() {
            assert!(runtime.batch_session_ready(input.session, input.transcript, input.options));
        }
    }
    let before = runtime.backend().device_to_host_transfers();
    let tokens = if index == 0 {
        runtime.sample_session_batch_retained(inputs)?
    } else {
        runtime.generate_session_batch_token(inputs)?
    };
    Ok((
        tokens,
        runtime.backend().device_to_host_transfers() - before,
    ))
}

fn retained_logits(
    runtime: &mut Runtime<CudaBackend>,
    session: &GenerationSession<CudaBackend>,
) -> TestResult<Vec<f32>> {
    let mut logits = vec![0.0; runtime.vocab_size()];
    assert_eq!(
        runtime.read_session_logits(session, &mut logits)?,
        session.evaluated_tokens().len()
    );
    Ok(logits)
}

fn logit_difference(batch: &[f32], single: &[f32]) -> String {
    let maximum = batch
        .iter()
        .zip(single)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .fold(0.0_f64, f64::max);
    match batch
        .iter()
        .zip(single)
        .enumerate()
        .find(|(_, (a, b))| a.to_bits() != b.to_bits())
    {
        Some((column, (&a, &b))) => format!(
            "first differing logit {column}: batch={a:?}, single={b:?}, \
             abs_diff={:e}, max_abs_diff={maximum:e}",
            (f64::from(a) - f64::from(b)).abs()
        ),
        None => format!("raw logits are bit-identical; max_abs_diff={maximum:e}"),
    }
}

fn compare_branch(
    runtime: &mut Runtime<CudaBackend>,
    branch: &mut Branch,
    token: GeneratedToken,
    index: usize,
    mixed: bool,
) -> TestResult {
    let expected = &branch.reference[index];
    let digests = branch.session.logit_digests();
    assert_eq!(digests.len(), index + 1);
    let digests_equal = digests[index] == expected.digest;
    if token.id != expected.id || !digests_equal {
        let batch = retained_logits(runtime, &branch.session)?;
        return Err(io::Error::other(format!(
            "mixed={mixed}, seed={}, token index {index} (zero-based): \
             batch token={}, single token={}, digests_equal={digests_equal}; {}",
            branch.options.seed,
            token.id,
            expected.id,
            logit_difference(&batch, &expected.logits)
        ))
        .into());
    }
    assert_eq!(branch.session.evaluated_tokens(), branch.transcript);
    branch.transcript.push(token.id);
    Ok(())
}

fn check_cohort(
    runtime: &mut Runtime<CudaBackend>,
    parent: &GenerationSession<CudaBackend>,
    steps: usize,
    sampler: &Sampler,
    mixed: bool,
) -> TestResult {
    let mut branches = branches(runtime, parent, steps, sampler, mixed)?;
    for index in 0..steps {
        let mut inputs = branches
            .iter_mut()
            .map(|branch| BatchSession {
                session: &mut branch.session,
                transcript: &branch.transcript,
                options: &branch.options,
            })
            .collect::<Vec<_>>();
        let (tokens, transfers) = emit(runtime, &mut inputs, index)?;
        if !mixed {
            assert_eq!(
                transfers, 1,
                "device-supported digest step {index} used {transfers} host transfers"
            );
        }
        assert_eq!(tokens.len(), BRANCHES);
        for (branch, token) in branches.iter_mut().zip(tokens) {
            compare_branch(runtime, branch, token, index, mixed)?;
        }
    }
    check_final_digests(&branches);
    Ok(())
}

fn check_final_digests(branches: &[Branch]) {
    for branch in branches {
        let expected = branch
            .reference
            .iter()
            .map(|token| token.digest)
            .collect::<Vec<_>>();
        assert_eq!(branch.session.logit_digests(), expected.as_slice());
    }
}

fn check_oracle(runtime: &mut Runtime<CudaBackend>, prompt: &[u32], steps: usize) -> TestResult {
    assert_eq!(
        runtime.model().config().architecture,
        ModelArchitecture::Qwen35
    );
    let parent = prefill_parent(runtime, prompt)?;
    let before = retained_logits(runtime, &parent)?;
    let cases = [
        (top_p_sampler(), false),
        (top_p_sampler(), true),
        (Sampler::greedy(), false),
        (gate_sampler(), false),
    ];
    for (sampler, mixed) in cases {
        check_cohort(runtime, &parent, steps, &sampler, mixed)?;
        assert_eq!(parent.evaluated_tokens(), prompt);
        assert!(parent.logit_digests().is_empty());
        let after = retained_logits(runtime, &parent)?;
        assert!(before
            .iter()
            .zip(&after)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_cuda_batch_branches_equal_single_streams() -> TestResult {
    let fixture = Fixture::new("oracle")?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    let config = runtime.model().config();
    assert_eq!(config.n_embd, 32);
    assert_eq!(config.head_dim, 256);
    assert_eq!(config.n_head * config.head_dim, 512);
    assert_eq!(config.n_layer, 4);
    check_oracle(&mut runtime, &PROMPT, 9)
}

#[test]
#[ignore = "requires models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf and an idle CUDA device"]
fn qwen35_9b_cuda_batch_branches_equal_single_streams() -> TestResult {
    let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf");
    let mut runtime = Runtime::load(CudaBackend::new(0)?, model)?;
    let prompt = runtime
        .model()
        .tokenizer()
        .encode("Explain why the sky is blue in a few sentences.")?;
    check_oracle(&mut runtime, &prompt, 33)
}

fn greedy_capture(runtime: &Runtime<CudaBackend>, max_tokens: usize) -> GenerateOptions {
    GenerateOptions {
        max_tokens,
        logit_capture: LogitCapture::Top(NonZeroUsize::new(runtime.vocab_size()).unwrap()),
        ..sampler_options(0, Sampler::greedy())
    }
}

/// Runs greedy generate calls on `prompt` and records each token with its raw-logit digest.
///
/// Each emitted token extends `prompt`, so the next call continues the same transcript.
fn greedy_transcript(
    runtime: &mut Runtime<CudaBackend>,
    session: &mut GenerationSession<CudaBackend>,
    prompt: &mut Vec<u32>,
    calls: usize,
    tokens_per_call: usize,
) -> TestResult<Vec<(u32, [u8; 32])>> {
    let vocabulary = runtime.vocab_size();
    let mut transcript = Vec::new();
    for _ in 0..calls {
        let options = greedy_capture(runtime, tokens_per_call);
        let result =
            runtime.generate_session_tokens(session, prompt, options, |_| Ok(()), || false)?;
        assert_eq!(result.tokens.len(), tokens_per_call);
        for (token, snapshot) in result.tokens.into_iter().zip(result.logits) {
            transcript.push((token, logit_digest(&raw_logits(snapshot, vocabulary))));
            prompt.push(token);
        }
    }
    Ok(transcript)
}

fn live_kv_allocations(runtime: &Runtime<CudaBackend>) -> u64 {
    let accounting = runtime.backend().memory_accounting();
    accounting.class(MemoryClass::KvCache).live_allocations
}

/// Generates a parent session over a prompt of at least 1024 tokens.
fn long_prefix_parent(
    runtime: &mut Runtime<CudaBackend>,
) -> TestResult<(GenerationSession<CudaBackend>, Vec<u32>)> {
    let text = "Explain why the sky is blue in a few sentences. ".repeat(96);
    let prompt = runtime.model().tokenizer().encode(&text)?;
    assert!(prompt.len() >= 1024);
    let mut parent = GenerationSession::new();
    let options = greedy_capture(runtime, 1);
    runtime.generate_session_tokens(&mut parent, &prompt, options, |_| Ok(()), || false)?;
    Ok((parent, prompt))
}

fn assert_same_transcript(actual: &[(u32, [u8; 32])], expected: &[(u32, [u8; 32])]) {
    let mismatch = actual
        .iter()
        .zip(expected)
        .position(|(left, right)| left != right);
    assert_eq!(mismatch, None, "first differing token index");
    assert_eq!(actual.len(), expected.len());
}

#[test]
#[ignore = "requires models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf and an idle CUDA device"]
fn qwen35_9b_cuda_one_token_calls_fill_one_private_kv_segment() -> TestResult {
    const CALLS: usize = 64;
    let model = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf");
    let mut runtime = Runtime::load(CudaBackend::new(0)?, model)?;
    let (parent, mut prompt) = long_prefix_parent(&mut runtime)?;
    let mut reference = runtime.fork_session(&parent)?;
    let expected = greedy_transcript(&mut runtime, &mut reference, &mut prompt.clone(), 1, CALLS)?;
    drop(reference);
    let mut child = runtime.fork_session(&parent)?;
    let mut actual = greedy_transcript(&mut runtime, &mut child, &mut prompt, 1, 1)?;
    let allocations = live_kv_allocations(&runtime);
    let rest = greedy_transcript(&mut runtime, &mut child, &mut prompt, CALLS - 1, 1)?;
    actual.extend(rest);
    assert_eq!(live_kv_allocations(&runtime), allocations);
    let shared: Vec<_> = child.kv_spans().iter().map(|span| span.shared).collect();
    assert_eq!(shared, [true, false]);
    assert_same_transcript(&actual, &expected);
    Ok(())
}

/// Token whose Q8_0 embedding scale the poisoned fixture sets to NaN.
const POISONED_TOKEN: u32 = 30;

/// Writes a copy of the fixture whose `POISONED_TOKEN` embedding row is NaN.
///
/// Each Q8_0 row of 32 values is one 34-byte block that starts with its F16 scale.
fn poisoned_fixture(fixture: &Fixture) -> TestResult<Fixture> {
    let gguf = leone_gguf::Gguf::open(&fixture.0)?;
    let embedding = gguf
        .tensor("token_embd.weight")
        .ok_or("no token embedding")?;
    assert_eq!(embedding.shape, [32, 32]);
    let row =
        usize::try_from(gguf.data_offset() + embedding.offset)? + POISONED_TOKEN as usize * 34;
    let mut bytes = std::fs::read(&fixture.0)?;
    bytes[row..row + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
    let poisoned = Fixture(fixture.0.with_extension("poisoned.gguf"));
    std::fs::write(&poisoned.0, bytes)?;
    Ok(poisoned)
}

/// A greedy step whose read surfaces a numerical error poisons its session.
///
/// The forward commits KV and token history before that read, so the next step must fail.
#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_failed_greedy_step_poisons_the_session() -> TestResult {
    let fixture = Fixture::new("greedy-failure")?;
    let poisoned = poisoned_fixture(&fixture)?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &poisoned.0)?;
    for mode in [LogitDigests::Disabled, LogitDigests::Enabled] {
        let mut session = prefill_parent(&mut runtime, &PROMPT)?;
        let error = runtime
            .advance_hybrid_greedy_session(&mut session, POISONED_TOKEN, mode)
            .unwrap_err();
        assert!(error.to_string().contains("must be finite"), "{error}");
        let error = runtime
            .advance_hybrid_greedy_session(&mut session, PROMPT[0], mode)
            .unwrap_err();
        assert!(error.to_string().contains("poisoned"), "{error}");
    }
    runtime.synchronize()?;
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn head256_failed_batch_steps_publish_no_digest() -> TestResult {
    let fixture = Fixture::new("batch-failure")?;
    let poisoned = poisoned_fixture(&fixture)?;
    let mut runtime = Runtime::load(CudaBackend::new(0)?, &poisoned.0)?;
    let parent = prefill_parent(&mut runtime, &PROMPT)?;
    let expected = [logit_digest(&retained_logits(&mut runtime, &parent)?)];
    let mut sessions = runtime.fork_branches(
        &parent,
        NonZeroUsize::new(2).unwrap(),
        NonZeroUsize::new(2).unwrap(),
    )?;
    let mut options = [
        sampler_options(0, Sampler::greedy()),
        sampler_options(1, Sampler::greedy()),
    ];
    let mut transcripts = [PROMPT.to_vec(), PROMPT.to_vec()];
    for session in &mut sessions {
        session.set_logit_digests(LogitDigests::Enabled);
        assert!(session.logit_digests().is_empty());
    }
    let mut batch = batch_inputs(&mut sessions, &transcripts, &options);
    let (tokens, transfers) = emit(&mut runtime, &mut batch, 0)?;
    assert_eq!(tokens.len(), sessions.len());
    assert_eq!(transfers, 1);
    for session in &sessions {
        assert_eq!(session.logit_digests(), expected.as_slice());
    }

    options[1].penalties.presence = f64::NAN;
    let mut batch = batch_inputs(&mut sessions, &transcripts, &options);
    let before = runtime.backend().device_to_host_transfers();
    let error = runtime
        .sample_session_batch_retained(&mut batch)
        .unwrap_err();
    assert_eq!(runtime.backend().device_to_host_transfers() - before, 1);
    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Unchanged)
    );
    assert!(
        error
            .to_string()
            .contains("presence penalty must be finite"),
        "{error}"
    );
    for session in &sessions {
        assert_eq!(session.logit_digests(), expected.as_slice());
    }

    options[1].penalties.presence = 0.0;
    transcripts[0].push(PROMPT[0]);
    transcripts[1].push(POISONED_TOKEN);
    let mut batch = batch_inputs(&mut sessions, &transcripts, &options);
    let error = runtime
        .generate_session_batch_token(&mut batch)
        .unwrap_err();
    assert_eq!(
        error.session_failure_effect(),
        Some(SessionFailureEffect::Quarantine)
    );
    assert!(error.to_string().contains("must be finite"), "{error}");
    for session in &sessions {
        assert!(session.is_empty());
        assert!(session.logit_digests().is_empty());
    }
    runtime.synchronize()?;
    Ok(())
}

fn batch_inputs<'a>(
    sessions: &'a mut [GenerationSession<CudaBackend>],
    transcripts: &'a [Vec<u32>],
    options: &'a [GenerateOptions],
) -> Vec<BatchSession<'a, CudaBackend>> {
    assert_eq!(sessions.len(), transcripts.len());
    assert_eq!(sessions.len(), options.len());
    sessions
        .iter_mut()
        .zip(transcripts)
        .zip(options)
        .map(|((session, transcript), options)| BatchSession {
            session,
            transcript,
            options,
        })
        .collect()
}
