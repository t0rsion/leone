//! Model-level exactness on CUDA: session restore, fork, hibernation, and batched verify.
//!
//! Each check runs on a dense model (Qwen3 8B, `LEONE_TEST_QWEN3_MODEL`) and a hybrid
//! model (Qwen3.5 9B, `LEONE_CUDA_DIAGNOSTIC_MODEL`). Both default to files under
//! `<workspace>/models/`. A test whose model file is absent prints `skipped:` and returns.
//!
//! A hybrid session cannot rewind recurrent state. A fork or wake whose new prompt does
//! not extend the session tokens therefore runs cold; the tests assert that route.

use leone::{
    DecodeExecution, GenerateOptions, GenerationSession, KvCacheDtype, MirostatConfig,
    ModelArchitecture, Runtime, RuntimeError, Sampler, SessionReuseClass,
};
use leone_cuda::CudaBackend;
use std::io::Write;
use std::path::PathBuf;

const DENSE: ModelFile = ModelFile {
    variable: "LEONE_TEST_QWEN3_MODEL",
    default_name: "Qwen3-8B-Q4_K_M.gguf",
};
const HYBRID: ModelFile = ModelFile {
    variable: "LEONE_CUDA_DIAGNOSTIC_MODEL",
    default_name: "Qwen3.5-9B-official-c2022362-Q4_K_M.gguf",
};

const SESSION_CUTS: usize = 32;
const SESSION_TOKENS: usize = 64;
const SESSION_SEED: u64 = 0x4c65_6f6e_652d_7633;
const BRANCH_CUTS: usize = 32;
const BRANCH_TOKENS: usize = 8;
const DEPTH_CONTINUATION: usize = 32;
const DEEP_PREFIX: usize = 3584;
const FORK_SEED: u64 = 0x4c65_6f6e_652d_7635;
const HIBERNATE_SEED: u64 = 0x4c65_6f6e_652d_7636;

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

struct ModelFile {
    variable: &'static str,
    default_name: &'static str,
}

impl ModelFile {
    fn path(&self) -> PathBuf {
        std::env::var_os(self.variable).map_or_else(
            || workspace().join("models").join(self.default_name),
            PathBuf::from,
        )
    }

    /// Loads the model, or prints `skipped:` and returns `None` when the file is absent.
    fn load(&self) -> TestResult<Option<Runtime<CudaBackend>>> {
        let path = self.path();
        if !path.is_file() {
            // libtest captures `eprintln!` from passing tests; a direct write stays visible.
            std::io::stderr().write_all(
                format!(
                    "skipped: {} is absent; set {} to the model path\n",
                    path.display(),
                    self.variable
                )
                .as_bytes(),
            )?;
            return Ok(None);
        }
        Ok(Some(Runtime::load(CudaBackend::new(0)?, &path)?))
    }
}

fn workspace() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn is_hybrid(runtime: &Runtime<CudaBackend>) -> bool {
    runtime.model().config().architecture == ModelArchitecture::Qwen35
}

fn eager(tokens: usize) -> GenerateOptions {
    let mut options = GenerateOptions::greedy(tokens);
    options.decode_execution = DecodeExecution::Eager;
    options.kv_cache_dtype = KvCacheDtype::F16;
    options
}

fn generate(
    runtime: &mut Runtime<CudaBackend>,
    session: &mut GenerationSession<CudaBackend>,
    prompt: &[u32],
    options: GenerateOptions,
) -> TestResult<Vec<u32>> {
    Ok(runtime
        .generate_session_tokens(session, prompt, options, |_| Ok(()), || false)?
        .tokens)
}

fn stateless(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
    options: GenerateOptions,
) -> TestResult<Vec<u32>> {
    Ok(runtime
        .generate_tokens(prompt, options, |_| Ok(()), || false)?
        .tokens)
}

/// Draws the next value of the gates' cut sequence.
fn next_draw(draw: u64) -> u64 {
    draw.wrapping_add(0x9e37_79b9_7f4a_7c15)
        .rotate_left(17)
        .wrapping_mul(0xbf58_476d_1ce4_e5b9)
}

fn assert_no_failures(check: &str, cases: usize, failures: &[String]) {
    println!("{check}: {cases} cases, {} failures", failures.len());
    assert!(
        failures.is_empty(),
        "{check}: {} failures over {cases} cases:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Sampler policy for the session restore check.
struct Policy {
    name: &'static str,
    temperature: Option<f64>,
    mirostat: Option<MirostatConfig>,
}

impl Policy {
    fn all() -> TestResult<[Self; 3]> {
        Ok([
            Self {
                name: "greedy",
                temperature: None,
                mirostat: None,
            },
            Self {
                name: "seeded",
                temperature: Some(1.0),
                mirostat: None,
            },
            Self {
                name: "mirostat-v2",
                temperature: Some(1.0),
                mirostat: Some(MirostatConfig::new(5.0, 0.1)?),
            },
        ])
    }

    fn options(&self, tokens: usize) -> GenerateOptions {
        let mut options = GenerateOptions::greedy(tokens);
        options.decode_execution = DecodeExecution::Eager;
        if let Some(temperature) = self.temperature {
            options.sampler = Sampler::temperature(temperature);
        }
        options.seed = SESSION_SEED;
        options.mirostat = self.mirostat;
        options
    }
}

/// A session restored from a checkpoint continues like the live session and like one
/// uninterrupted generation, for every policy and every randomized cut.
fn session_restore_matches_live(model: &ModelFile) -> TestResult {
    let Some(mut runtime) = model.load()? else {
        return Ok(());
    };
    let prompt = runtime.model().tokenizer().encode(
        "Explain why exact replay matters for a local inference server. Use short sentences.",
    )?;
    let mut failures = Vec::new();
    let policies = Policy::all()?;
    for policy in &policies {
        session_policy(&mut runtime, &prompt, policy, &mut failures)?;
    }
    assert_no_failures("session restore", policies.len() * SESSION_CUTS, &failures);
    assert_cancelled_session_is_empty(&mut runtime, &prompt)
}

fn session_policy(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
    policy: &Policy,
    failures: &mut Vec<String>,
) -> TestResult {
    let baseline = stateless(runtime, prompt, policy.options(SESSION_TOKENS))?;
    assert!(
        baseline.len() >= 2,
        "{}: baseline stopped before two tokens",
        policy.name
    );
    let mut draw = SESSION_SEED;
    for _ in 0..SESSION_CUTS {
        draw = next_draw(draw);
        let cut = 1 + draw as usize % (baseline.len() - 1);
        let (live, restored) = session_cut(runtime, prompt, policy, baseline.len(), cut)?;
        for (kind, tokens) in [("live", live), ("restored", restored)] {
            if tokens != baseline {
                failures.push(format!(
                    "policy {} cut {cut}: {kind} transcript differs from the uninterrupted one",
                    policy.name
                ));
            }
        }
    }
    Ok(())
}

/// Returns the live and restored transcripts for one checkpoint after `cut` tokens.
fn session_cut(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
    policy: &Policy,
    limit: usize,
    cut: usize,
) -> TestResult<(Vec<u32>, Vec<u32>)> {
    let mut live = GenerationSession::new();
    let prefix = generate(runtime, &mut live, prompt, policy.options(cut))?;
    let checkpoint = live.checkpoint();
    let mut continuation = prompt.to_vec();
    continuation.extend_from_slice(&prefix);
    let live_tail = generate(
        runtime,
        &mut live,
        &continuation,
        policy.options(limit - cut),
    )?;
    let mut restored = GenerationSession::new();
    restored.restore(checkpoint);
    let restored_tail = generate(
        runtime,
        &mut restored,
        &continuation,
        policy.options(limit - cut),
    )?;
    Ok((
        [prefix.as_slice(), &live_tail].concat(),
        [prefix.as_slice(), &restored_tail].concat(),
    ))
}

fn assert_cancelled_session_is_empty(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
) -> TestResult {
    let mut session = GenerationSession::new();
    let emitted = std::cell::Cell::new(0_usize);
    let result = runtime.generate_session_tokens(
        &mut session,
        prompt,
        eager(SESSION_TOKENS),
        |_| {
            emitted.set(emitted.get() + 1);
            Ok(())
        },
        || emitted.get() >= 3,
    )?;
    assert!(
        result.stats.cancelled,
        "cancellation: generation was not cancelled"
    );
    assert!(
        session.is_empty(),
        "cancellation: cancelled session kept state"
    );
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device and models/Qwen3-8B-Q4_K_M.gguf"]
fn cuda_qwen3_8b_session_restore_matches_live() -> TestResult {
    session_restore_matches_live(&DENSE)
}

#[test]
#[ignore = "requires an idle CUDA device and models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf"]
fn cuda_qwen35_9b_session_restore_matches_live() -> TestResult {
    session_restore_matches_live(&HYBRID)
}

/// Branch prompt kind for the randomized fork and hibernation cases.
#[derive(Clone, Copy, PartialEq)]
enum Branch {
    ExactRepeat,
    AppendOnly,
    Arbitrary,
}

impl Branch {
    fn for_case(index: usize) -> Self {
        [Self::ExactRepeat, Self::AppendOnly, Self::Arbitrary][index % 3]
    }

    fn name(self) -> &'static str {
        match self {
            Self::ExactRepeat => "exact-repeat",
            Self::AppendOnly => "append-only",
            Self::Arbitrary => "arbitrary-branch",
        }
    }

    /// Builds the branch prompt; append-only adds and arbitrary-branch changes the last token.
    fn prompt(self, prefix: &[u32], vocab: usize) -> Vec<u32> {
        let mut tokens = prefix.to_vec();
        let last = *prefix.last().expect("prefix is nonempty");
        let alternate = ((last as usize + 1) % vocab) as u32;
        match self {
            Self::ExactRepeat => {}
            Self::AppendOnly => tokens.push(alternate),
            Self::Arbitrary => *tokens.last_mut().expect("prefix is nonempty") = alternate,
        }
        tokens
    }
}

/// What a resumed session (fork child or woken session) produced for one branch prompt.
struct Resumed {
    tokens: Vec<u32>,
    replay: leone::SessionReplay,
}

/// Checks one resumed branch against its oracle and its expected reuse route.
///
/// A hybrid arbitrary branch must run cold from a stateless oracle; every other case
/// must match a prepared-session oracle through `reuse`.
fn check_branch(
    runtime: &mut Runtime<CudaBackend>,
    prefix: &[u32],
    branch: Branch,
    prompt: &[u32],
    resumed: &Resumed,
    reuse: SessionReuseClass,
) -> TestResult<Vec<String>> {
    let cold = is_hybrid(runtime) && branch == Branch::Arbitrary;
    let oracle = if cold {
        stateless(runtime, prompt, eager(BRANCH_TOKENS))?
    } else {
        let mut session = prepare(runtime, prefix)?;
        generate(runtime, &mut session, prompt, eager(BRANCH_TOKENS))?
    };
    let mut failures = Vec::new();
    if resumed.tokens != oracle {
        failures.push("tokens differ from the oracle".to_owned());
    }
    let replay = &resumed.replay;
    let route = if cold {
        replay.reuse_class == SessionReuseClass::Cold
            && replay.reused_tokens == 0
            && replay.computed_tokens == prompt.len()
    } else {
        replay.reuse_class == reuse
    };
    if !route {
        failures.push(format!(
            "reuse {:?} reused {} computed {} (expected {})",
            replay.reuse_class,
            replay.reused_tokens,
            replay.computed_tokens,
            if cold {
                "Cold, 0 reused, all computed"
            } else {
                "the resumed route"
            }
        ));
    }
    Ok(failures)
}

fn prepare(
    runtime: &mut Runtime<CudaBackend>,
    prefix: &[u32],
) -> TestResult<GenerationSession<CudaBackend>> {
    let mut session = GenerationSession::new();
    generate(runtime, &mut session, prefix, eager(1))?;
    Ok(session)
}

fn seed_corpus(runtime: &Runtime<CudaBackend>, text: &str) -> TestResult<Vec<u32>> {
    let seed = runtime.model().tokenizer().encode(text)?;
    assert!(!seed.is_empty(), "seed text produced no tokens");
    Ok(seed.iter().copied().cycle().take(DEEP_PREFIX).collect())
}

/// Runs `case` for each randomized cut and collects its labelled failures.
fn randomized_cases(
    runtime: &mut Runtime<CudaBackend>,
    corpus: &[u32],
    seed: u64,
    mut case: impl FnMut(&mut Runtime<CudaBackend>, &[u32], Branch) -> TestResult<Vec<String>>,
) -> TestResult<Vec<String>> {
    let mut draw = seed;
    let mut failures = Vec::new();
    for index in 0..BRANCH_CUTS {
        draw = next_draw(draw);
        let cut = 65 + draw as usize % 32;
        let branch = Branch::for_case(index);
        for failure in case(runtime, &corpus[..cut], branch)? {
            failures.push(format!(
                "case {index} cut {cut} {}: {failure}",
                branch.name()
            ));
        }
    }
    Ok(failures)
}

fn fork_case(
    runtime: &mut Runtime<CudaBackend>,
    prefix: &[u32],
    branch: Branch,
) -> TestResult<Vec<String>> {
    let vocab = runtime.model().config().vocab_size;
    let mut parent = prepare(runtime, prefix)?;
    let mut child = runtime.fork_session(&parent)?;
    let prompt = branch.prompt(prefix, vocab);
    let tokens = generate(runtime, &mut child, &prompt, eager(BRANCH_TOKENS))?;
    let resumed = Resumed {
        tokens,
        replay: child.last_replay(),
    };
    let mut failures = check_branch(
        runtime,
        prefix,
        branch,
        &prompt,
        &resumed,
        SessionReuseClass::DeviceFork,
    )?
    .into_iter()
    .map(|failure| format!("child {failure}"))
    .collect::<Vec<_>>();
    if !parent_unchanged(runtime, &mut parent, prefix, BRANCH_TOKENS)? {
        failures.push("parent tokens changed after the fork".to_owned());
    }
    Ok(failures)
}

/// Compares the parent's continuation with a freshly prepared session's continuation.
fn parent_unchanged(
    runtime: &mut Runtime<CudaBackend>,
    parent: &mut GenerationSession<CudaBackend>,
    prefix: &[u32],
    tokens: usize,
) -> TestResult<bool> {
    let parent_tokens = generate(runtime, parent, prefix, eager(tokens))?;
    let mut oracle = prepare(runtime, prefix)?;
    Ok(parent_tokens == generate(runtime, &mut oracle, prefix, eager(tokens))?)
}

/// Forks a prepared prefix, continues the child on the same prompt, and checks the route.
fn fork_depth(runtime: &mut Runtime<CudaBackend>, prefix: &[u32]) -> TestResult<Vec<String>> {
    let mut parent = prepare(runtime, prefix)?;
    let mut child = runtime.fork_session(&parent)?;
    let child_tokens = generate(runtime, &mut child, prefix, eager(DEPTH_CONTINUATION))?;
    let replay = child.last_replay();
    let mut oracle = prepare(runtime, prefix)?;
    let oracle_tokens = generate(runtime, &mut oracle, prefix, eager(DEPTH_CONTINUATION))?;
    let parent_tokens = generate(runtime, &mut parent, prefix, eager(DEPTH_CONTINUATION))?;
    let mut failures = Vec::new();
    if child_tokens != oracle_tokens {
        failures.push("child tokens differ from the oracle".to_owned());
    }
    if parent_tokens != oracle_tokens {
        failures.push("parent tokens differ from the oracle".to_owned());
    }
    failures.extend(full_reuse_failure(
        &replay,
        SessionReuseClass::DeviceFork,
        prefix.len(),
    ));
    Ok(failures)
}

fn full_reuse_failure(
    replay: &leone::SessionReplay,
    reuse: SessionReuseClass,
    prefix: usize,
) -> Option<String> {
    let full = replay.reuse_class == reuse
        && replay.reused_tokens == prefix
        && replay.replayed_tokens == 0;
    (!full).then(|| {
        format!(
            "reuse {:?} reused {} replayed {} (expected {reuse:?}, {prefix} reused, 0 replayed)",
            replay.reuse_class, replay.reused_tokens, replay.replayed_tokens
        )
    })
}

fn depth_failures(
    runtime: &mut Runtime<CudaBackend>,
    corpus: &[u32],
    depth: fn(&mut Runtime<CudaBackend>, &[u32]) -> TestResult<Vec<String>>,
) -> TestResult<Vec<String>> {
    let mut failures = Vec::new();
    for length in [32, DEEP_PREFIX] {
        for failure in depth(runtime, &corpus[..length])? {
            failures.push(format!("depth {length}: {failure}"));
        }
    }
    Ok(failures)
}

fn fork_matches_cold_oracle(model: &ModelFile) -> TestResult {
    let Some(mut runtime) = model.load()? else {
        return Ok(());
    };
    let corpus = seed_corpus(
        &runtime,
        "Exact session forks preserve a shared prefix while independent branches continue.",
    )?;
    let mut failures = randomized_cases(&mut runtime, &corpus, FORK_SEED, fork_case)?;
    failures.extend(depth_failures(&mut runtime, &corpus, fork_depth)?);
    failures.extend(fork_cancellation(&mut runtime, &corpus[..96])?);
    assert_no_failures("fork", BRANCH_CUTS + 3, &failures);
    Ok(())
}

fn fork_cancellation(
    runtime: &mut Runtime<CudaBackend>,
    prefix: &[u32],
) -> TestResult<Vec<String>> {
    let mut parent = prepare(runtime, prefix)?;
    let mut child = runtime.fork_session(&parent)?;
    let cancelled = runtime.generate_session_tokens(
        &mut child,
        prefix,
        eager(BRANCH_TOKENS),
        |_| Ok(()),
        || true,
    )?;
    let mut failures = Vec::new();
    if !cancelled.stats.cancelled || !child.is_empty() {
        failures.push("cancellation: cancelled child kept state".to_owned());
    }
    if !parent_unchanged(runtime, &mut parent, prefix, BRANCH_TOKENS)? {
        failures.push("cancellation: parent tokens changed".to_owned());
    }
    Ok(failures)
}

fn hibernate_case(
    runtime: &mut Runtime<CudaBackend>,
    prefix: &[u32],
    branch: Branch,
) -> TestResult<Vec<String>> {
    let vocab = runtime.model().config().vocab_size;
    let mut source = prepare(runtime, prefix)?;
    let snapshot = runtime.hibernate_session(&mut source)?;
    let mut failures = Vec::new();
    if !source.is_empty() {
        failures.push("source session kept device state after hibernation".to_owned());
    }
    let mut woken = runtime.wake_session(&snapshot)?;
    let prompt = branch.prompt(prefix, vocab);
    let tokens = generate(runtime, &mut woken, &prompt, eager(BRANCH_TOKENS))?;
    let resumed = Resumed {
        tokens,
        replay: woken.last_replay(),
    };
    failures.extend(check_branch(
        runtime,
        prefix,
        branch,
        &prompt,
        &resumed,
        SessionReuseClass::HostWake,
    )?);
    Ok(failures)
}

/// Hibernates a prepared prefix, wakes it, continues on the same prompt, and checks the route.
fn hibernate_depth(runtime: &mut Runtime<CudaBackend>, prefix: &[u32]) -> TestResult<Vec<String>> {
    let mut source = prepare(runtime, prefix)?;
    let snapshot = runtime.hibernate_session(&mut source)?;
    let mut woken = runtime.wake_session(&snapshot)?;
    let woken_tokens = generate(runtime, &mut woken, prefix, eager(DEPTH_CONTINUATION))?;
    let replay = woken.last_replay();
    let mut oracle = prepare(runtime, prefix)?;
    let oracle_tokens = generate(runtime, &mut oracle, prefix, eager(DEPTH_CONTINUATION))?;
    let mut failures = Vec::new();
    if !source.is_empty() {
        failures.push("source session kept device state after hibernation".to_owned());
    }
    if woken_tokens != oracle_tokens {
        failures.push("woken tokens differ from the oracle".to_owned());
    }
    failures.extend(full_reuse_failure(
        &replay,
        SessionReuseClass::HostWake,
        prefix.len(),
    ));
    Ok(failures)
}

fn hibernate_cancellation(
    runtime: &mut Runtime<CudaBackend>,
    prefix: &[u32],
) -> TestResult<Vec<String>> {
    let mut source = prepare(runtime, prefix)?;
    let snapshot = runtime.hibernate_session(&mut source)?;
    let mut woken = runtime.wake_session(&snapshot)?;
    let cancelled = runtime.generate_session_tokens(
        &mut woken,
        prefix,
        eager(BRANCH_TOKENS),
        |_| Ok(()),
        || true,
    )?;
    let empty = source.is_empty() && cancelled.stats.cancelled && woken.is_empty();
    Ok((!empty)
        .then(|| "cancellation: source or cancelled woken session kept state".to_owned())
        .into_iter()
        .collect())
}

fn hibernate_matches_cold_oracle(model: &ModelFile) -> TestResult {
    let Some(mut runtime) = model.load()? else {
        return Ok(());
    };
    let corpus = seed_corpus(
        &runtime,
        "Exact host hibernation releases device memory and restores an unchanged continuation.",
    )?;
    let mut failures = randomized_cases(&mut runtime, &corpus, HIBERNATE_SEED, hibernate_case)?;
    failures.extend(depth_failures(&mut runtime, &corpus, hibernate_depth)?);
    failures.extend(hibernate_cancellation(&mut runtime, &corpus[..96])?);
    assert_no_failures("hibernate", BRANCH_CUTS + 3, &failures);
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device and models/Qwen3-8B-Q4_K_M.gguf"]
fn cuda_qwen3_8b_fork_matches_cold_oracle() -> TestResult {
    fork_matches_cold_oracle(&DENSE)
}

#[test]
#[ignore = "requires an idle CUDA device and models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf"]
fn cuda_qwen35_9b_fork_matches_cold_oracle() -> TestResult {
    fork_matches_cold_oracle(&HYBRID)
}

#[test]
#[ignore = "requires an idle CUDA device and models/Qwen3-8B-Q4_K_M.gguf"]
fn cuda_qwen3_8b_hibernate_matches_cold_oracle() -> TestResult {
    hibernate_matches_cold_oracle(&DENSE)
}

#[test]
#[ignore = "requires an idle CUDA device and models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf"]
fn cuda_qwen35_9b_hibernate_matches_cold_oracle() -> TestResult {
    hibernate_matches_cold_oracle(&HYBRID)
}

/// Reads real corpus tokens; `gpu/gemv.rs` covers constant token 1 with F16 and F32 KV.
fn corpus_tokens(runtime: &Runtime<CudaBackend>, count: usize) -> TestResult<Vec<u32>> {
    let text = std::fs::read_to_string(workspace().join("corpus/quality-long-v3.txt"))?;
    let tokens = runtime.model().tokenizer().encode(&text)?;
    assert!(
        tokens.len() >= count,
        "corpus has fewer than {count} tokens"
    );
    Ok(tokens[..count].to_vec())
}

#[test]
#[ignore = "requires an idle CUDA device and models/Qwen3-8B-Q4_K_M.gguf"]
fn cuda_qwen3_8b_batched_verify_matches_one_token_decode_bitwise() -> TestResult {
    let Some(mut runtime) = DENSE.load()? else {
        return Ok(());
    };
    let tokens = corpus_tokens(&runtime, 512 + 8)?;
    for dtype in [KvCacheDtype::F16, KvCacheDtype::F32] {
        for depth in [32, 512] {
            for width in [1, 2, 4, 8] {
                let result = runtime.characterize_verify(
                    &tokens[..depth],
                    &tokens[depth..depth + width],
                    dtype,
                )?;
                println!(
                    "{dtype:?} depth {depth} width {width}: {} of {} floats differ",
                    result.mismatching_floats, result.compared_floats
                );
                assert!(result.compared_floats > 0, "{dtype:?} compared no floats");
                assert_eq!(
                    result.mismatching_floats, 0,
                    "{dtype:?} depth {depth} width {width}"
                );
            }
        }
    }
    Ok(())
}

/// The CUDA verifier has no Q8 KV append; the characterization must fail, not compare.
#[test]
#[ignore = "requires an idle CUDA device and models/Qwen3-8B-Q4_K_M.gguf"]
fn cuda_qwen3_8b_batched_verify_refuses_q8_kv() -> TestResult {
    let Some(mut runtime) = DENSE.load()? else {
        return Ok(());
    };
    let tokens = corpus_tokens(&runtime, 40)?;
    let result = runtime.characterize_verify(&tokens[..32], &tokens[32..], KvCacheDtype::Q8);
    let error = result.expect_err("Q8 KV verify characterization must fail until supported");
    println!("Q8 KV verify: {error}");
    assert!(
        matches!(error, RuntimeError::Backend(_)) && error.to_string().contains("Q8Kv"),
        "Q8 KV verify must fail on Q8 storage, got {error:?}"
    );
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device and models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf"]
fn cuda_qwen35_9b_batched_verify_is_refused() -> TestResult {
    let Some(mut runtime) = HYBRID.load()? else {
        return Ok(());
    };
    let tokens = corpus_tokens(&runtime, 40)?;
    let result = runtime.characterize_verify(&tokens[..32], &tokens[32..], KvCacheDtype::F16);
    assert!(
        matches!(
            result,
            Err(RuntimeError::HybridExecutionUnsupported(
                "verifier characterization"
            ))
        ),
        "hybrid verify characterization must be refused, got {result:?}"
    );
    Ok(())
}
