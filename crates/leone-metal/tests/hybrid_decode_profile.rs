mod oracle_support;

use leone::{
    BatchSession, DecodeExecution, GenerateOptions, GeneratedToken, GenerationSession,
    KvCacheDtype, Runtime, Sampler, Truncation,
};
use leone_metal::{DispatchLatencyProfile, MetalBackend};
use oracle_support::{complete_prefill, metal_backend, qwen35_model, qwen35_prompt_tokens};
use std::collections::BTreeMap;
use std::error::Error;
use std::num::NonZeroUsize;
use std::time::Instant;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const PREFIX_TOKENS: usize = 1024;
const BRANCHES: usize = 5;
const WARMUP_STEPS: usize = 4;
const TIMED_STEPS: usize = 32;

struct Branch {
    session: GenerationSession<MetalBackend>,
    transcript: Vec<u32>,
    options: GenerateOptions,
}

struct TimedArm {
    wall_nanoseconds: u128,
    profile: DispatchLatencyProfile,
}

#[derive(Clone, Copy, Default)]
struct OpTotals {
    dispatches: u64,
    nanoseconds: u128,
}

fn decode_options(seed: u64) -> GenerateOptions {
    // One-token calls and direct batch steps continue for the fixed loop even if a token is EOS.
    let mut options = GenerateOptions::greedy(1);
    options.decode_execution = DecodeExecution::Eager;
    options.kv_cache_dtype = KvCacheDtype::F16;
    options.sampler = Sampler::temperature(0.8).then(Truncation::TopP(0.95));
    options.seed = seed;
    options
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

fn branch_group(
    runtime: &mut Runtime<MetalBackend>,
    parent: &GenerationSession<MetalBackend>,
    prompt: &[u32],
    count: usize,
) -> TestResult<Vec<Branch>> {
    let suffix_capacity = NonZeroUsize::new(WARMUP_STEPS + TIMED_STEPS + 1).unwrap();
    let children =
        runtime.fork_branches(parent, NonZeroUsize::new(count).unwrap(), suffix_capacity)?;
    let mut branches = children
        .into_iter()
        .enumerate()
        .map(|(seed, session)| Branch {
            session,
            transcript: prompt.to_vec(),
            options: decode_options(seed as u64),
        })
        .collect::<Vec<_>>();
    // Both arms sample retained logits so every warmup call evaluates one new position.
    prime_batch(runtime, &mut branches)?;
    Ok(branches)
}

fn prime_batch(runtime: &mut Runtime<MetalBackend>, branches: &mut [Branch]) -> TestResult {
    let mut inputs = batch_inputs(branches);
    for input in &inputs {
        assert!(runtime.retained_session_ready(input.session, input.transcript, input.options));
    }
    let tokens = runtime.sample_session_batch_retained(&mut inputs)?;
    drop(inputs);
    record_tokens(branches, tokens);
    Ok(())
}

fn record_tokens(branches: &mut [Branch], tokens: Vec<GeneratedToken>) {
    assert_eq!(tokens.len(), branches.len());
    for (branch, token) in branches.iter_mut().zip(tokens) {
        assert_eq!(branch.session.evaluated_tokens(), branch.transcript);
        branch.transcript.push(token.id);
    }
}

fn single_step(runtime: &mut Runtime<MetalBackend>, branch: &mut Branch) -> TestResult {
    let result = runtime.generate_session_tokens(
        &mut branch.session,
        &branch.transcript,
        branch.options.clone(),
        |_| Ok(()),
        || false,
    )?;
    assert_eq!(result.tokens.len(), 1);
    assert_eq!(branch.session.evaluated_tokens(), branch.transcript);
    branch.transcript.push(result.tokens[0]);
    Ok(())
}

fn batch_step(runtime: &mut Runtime<MetalBackend>, branches: &mut [Branch]) -> TestResult {
    let mut inputs = batch_inputs(branches);
    for input in &inputs {
        assert!(runtime.batch_session_ready(input.session, input.transcript, input.options));
    }
    let tokens = runtime.generate_session_batch_token(&mut inputs)?;
    drop(inputs);
    record_tokens(branches, tokens);
    Ok(())
}

fn set_profile(runtime: &Runtime<MetalBackend>, enabled: bool) {
    let mut profile = runtime.backend().dispatch_latency_profile_handle();
    profile.set_enabled(enabled);
}

fn take_profile(runtime: &Runtime<MetalBackend>) -> DispatchLatencyProfile {
    let mut profile = runtime.backend().dispatch_latency_profile_handle();
    profile.take()
}

fn run_step(runtime: &mut Runtime<MetalBackend>, branches: &mut [Branch]) -> TestResult {
    if branches.len() == 1 {
        single_step(runtime, &mut branches[0])
    } else {
        batch_step(runtime, branches)
    }
}

fn run_steps(
    runtime: &mut Runtime<MetalBackend>,
    branches: &mut [Branch],
    steps: usize,
) -> TestResult {
    for _ in 0..steps {
        run_step(runtime, branches)?;
    }
    Ok(())
}

fn prepare_arm(
    runtime: &mut Runtime<MetalBackend>,
    parent: &GenerationSession<MetalBackend>,
    prompt: &[u32],
    branch_count: usize,
    profiled: bool,
) -> TestResult<Vec<Branch>> {
    runtime.synchronize()?;
    set_profile(runtime, false);
    let mut branches = branch_group(runtime, parent, prompt, branch_count)?;
    if profiled {
        set_profile(runtime, true);
    }
    run_steps(runtime, &mut branches, WARMUP_STEPS)?;
    runtime.synchronize()?;
    let _ = take_profile(runtime);
    Ok(branches)
}

fn measure_steps(
    runtime: &mut Runtime<MetalBackend>,
    branches: &mut [Branch],
) -> TestResult<TimedArm> {
    let start = Instant::now();
    run_steps(runtime, branches, TIMED_STEPS)?;
    runtime.synchronize()?;
    let wall_nanoseconds = start.elapsed().as_nanos();
    let profile = take_profile(runtime);
    Ok(TimedArm {
        wall_nanoseconds,
        profile,
    })
}

fn discard_branches(runtime: &mut Runtime<MetalBackend>, branches: &mut [Branch]) -> TestResult {
    set_profile(runtime, false);
    for branch in branches.iter_mut() {
        runtime.discard_session(&mut branch.session)?;
    }
    Ok(())
}

fn timed_arm(
    runtime: &mut Runtime<MetalBackend>,
    parent: &GenerationSession<MetalBackend>,
    prompt: &[u32],
    branch_count: usize,
    profiled: bool,
) -> TestResult<TimedArm> {
    let mut branches = prepare_arm(runtime, parent, prompt, branch_count, profiled)?;
    let measured = measure_steps(runtime, &mut branches)?;
    discard_branches(runtime, &mut branches)?;
    Ok(measured)
}

fn profile_totals(profile: &DispatchLatencyProfile) -> BTreeMap<String, OpTotals> {
    let mut totals: BTreeMap<String, OpTotals> = BTreeMap::new();
    for entry in &profile.entries {
        let totals_entry = totals.entry(entry.op.to_string()).or_default();
        totals_entry.dispatches += entry.dispatch_count;
        totals_entry.nanoseconds += entry.total_nanoseconds;
    }
    totals
}

fn op_total(totals: &BTreeMap<String, OpTotals>, op: &str) -> OpTotals {
    totals.get(op).copied().unwrap_or_default()
}

fn milliseconds(nanoseconds: u128) -> f64 {
    nanoseconds as f64 / 1_000_000.0
}

fn print_arm_totals(label: &str, off: &TimedArm, profiled: &TimedArm) {
    let profiled_sum = profiled
        .profile
        .entries
        .iter()
        .map(|entry| entry.total_nanoseconds)
        .sum::<u128>();
    let wall = milliseconds(profiled.wall_nanoseconds);
    let dispatch_sum = milliseconds(profiled_sum);
    println!(
        "{label:<12} wall off {:>10.3} ms/step, profiled op sum {:>10.3} ms/step, profiled wall {:>10.3} ms/step, host remainder {:>10.3} ms/step",
        milliseconds(off.wall_nanoseconds) / TIMED_STEPS as f64,
        dispatch_sum / TIMED_STEPS as f64,
        wall / TIMED_STEPS as f64,
        (wall - dispatch_sum) / TIMED_STEPS as f64,
    );
}

fn print_report(
    single_off: &TimedArm,
    single_on: &TimedArm,
    batch_off: &TimedArm,
    batch_on: &TimedArm,
) {
    let single = profile_totals(&single_on.profile);
    let batch = profile_totals(&batch_on.profile);
    let mut ops = single
        .keys()
        .chain(batch.keys())
        .cloned()
        .collect::<Vec<_>>();
    ops.sort();
    ops.dedup();
    ops.sort_by_key(|op| {
        let single_time = op_total(&single, op).nanoseconds;
        let batch_time = op_total(&batch, op).nanoseconds;
        std::cmp::Reverse(single_time.max(batch_time))
    });

    let op_width = ops.iter().map(String::len).max().unwrap_or(2).max(2);
    println!("hybrid decode dispatch latency profile, {TIMED_STEPS} timed steps");
    println!("operations sorted by the larger arm time; sequence counts include each kernel, copy entries count calls");
    println!(
        "{:<op_width$}  1-row dispatch/step  ms/step    5-row dispatch/step  ms/step",
        "op"
    );
    for op in ops {
        let single = op_total(&single, &op);
        let batch = op_total(&batch, &op);
        println!(
            "{op:<op_width$}  {:>18.3} {:>8.3} {:>20.3} {:>8.3}",
            single.dispatches as f64 / TIMED_STEPS as f64,
            milliseconds(single.nanoseconds) / TIMED_STEPS as f64,
            batch.dispatches as f64 / TIMED_STEPS as f64,
            milliseconds(batch.nanoseconds) / TIMED_STEPS as f64,
        );
    }
    print_arm_totals("1-row", single_off, single_on);
    print_arm_totals("5-row", batch_off, batch_on);
    println!(
        "profile latency is host-observed serialized dispatch time; sequence entries group one encoded sequence"
    );
    println!(
        "host remainder includes profile bookkeeping, sampling, readback, standalone waits, and other host work"
    );
}

#[test]
#[ignore = "requires LEONE_METAL_QWEN35_MODEL and an Apple GPU"]
fn profile_hybrid_batch_decode_ops() -> TestResult {
    let Some(path) = qwen35_model() else {
        return Ok(());
    };
    let prompt = qwen35_prompt_tokens(PREFIX_TOKENS);

    let Some(backend) = metal_backend() else {
        return Ok(());
    };
    let mut runtime = Runtime::load(backend, &path)?;
    set_profile(&runtime, false);
    let mut parent = GenerationSession::new();
    complete_prefill(&mut runtime, &mut parent, &prompt, decode_options(0))?;
    let single_off = timed_arm(&mut runtime, &parent, &prompt, 1, false)?;
    let single_on = timed_arm(&mut runtime, &parent, &prompt, 1, true)?;
    let batch_off = timed_arm(&mut runtime, &parent, &prompt, BRANCHES, false)?;
    let batch_on = timed_arm(&mut runtime, &parent, &prompt, BRANCHES, true)?;
    print_report(&single_off, &single_on, &batch_off, &batch_on);
    Ok(())
}
