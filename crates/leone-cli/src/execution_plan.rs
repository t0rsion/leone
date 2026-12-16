use crate::bench_table::BenchHeader;
use crate::cli_args::{invalid_input, parse_flags_with_error, validate_plan_flags, FlagCursor};
use leone::{
    DecodeExecution, GenerateOptions, KvCacheDtype, MeasuredRate, Runtime,
    DEFAULT_PREFILL_CHUNK_TOKENS,
};
use leone_cuda::CudaBackend;
use leone_receipt::sha256_file;
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

const PLAN_SCHEMA_VERSION: u32 = 2;
const DEFAULT_REPETITIONS: usize = 9;
const DEFAULT_PROMPT_TOKENS: usize = 4_096;
const DEFAULT_DECODE_TOKENS: usize = 64;
const MINIMUM_RELATIVE_IMPROVEMENT: f64 = 0.01;
const SIGN_TEST_ALPHA: f64 = 0.05;
const MAX_GPU_MEMORY_MIB: u64 = 24_564;
const MAX_GPU_POWER_W: f64 = 500.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlanDecode {
    Eager,
    Graph,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlanKv {
    Q8,
    F16,
    F32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanSelection {
    pub decode: PlanDecode,
    pub kv: PlanKv,
    pub prefill_chunk_tokens: usize,
}

impl PlanSelection {
    const fn new(decode: PlanDecode, kv: PlanKv, prefill_chunk_tokens: usize) -> Self {
        Self {
            decode,
            kv,
            prefill_chunk_tokens,
        }
    }

    pub fn apply(self, options: &mut GenerateOptions) {
        options.decode_execution = self.decode_execution();
        options.kv_cache_dtype = self.kv_dtype();
        options.prefill_chunk_tokens = self.prefill_chunk_tokens;
    }

    /// Returns the KV cache type selected by this plan.
    pub const fn kv_dtype(self) -> KvCacheDtype {
        match self.kv {
            PlanKv::Q8 => KvCacheDtype::Q8,
            PlanKv::F16 => KvCacheDtype::F16,
            PlanKv::F32 => KvCacheDtype::F32,
        }
    }

    const fn decode_execution(self) -> DecodeExecution {
        match self.decode {
            PlanDecode::Eager => DecodeExecution::Eager,
            PlanDecode::Graph => DecodeExecution::Graph,
        }
    }

    fn id(self) -> String {
        format!(
            "{}-{}-c{}",
            match self.decode {
                PlanDecode::Eager => "eager",
                PlanDecode::Graph => "graph",
            },
            match self.kv {
                PlanKv::Q8 => "q8",
                PlanKv::F16 => "f16",
                PlanKv::F32 => "f32",
            },
            self.prefill_chunk_tokens
        )
    }
}

/// A `leone tune` selection bound to one model file and one CUDA compute capability.
///
/// Schema 2 carries no search record. The loader refuses the plan for another model
/// SHA-256, backend, or compute capability with [`PlanBindingError`].
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExecutionPlan {
    schema_version: u32,
    model: PlanModel,
    hardware: PlanHardware,
    selection: PlanSelection,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanModel {
    architecture: String,
    sha256: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanHardware {
    backend: String,
    compute_cap: String,
}

struct CandidateEvidence {
    selection: PlanSelection,
    candidate_median_total_ms: f64,
    relative_improvement: f64,
    wins: usize,
    non_ties: usize,
    sign_test_p: f64,
    gate: CandidateGate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CandidateGate {
    Pass,
    RejectPerformance,
    RejectSignificance,
    RejectTranscript,
    RejectResources,
}

struct TuneArgs {
    model: PathBuf,
    output: PathBuf,
    repetitions: usize,
    prompt_tokens: usize,
    decode_tokens: usize,
}

#[derive(Clone, Copy)]
struct HardwareSample {
    memory_mib: u64,
    power_w: f64,
}

struct Trial {
    total_ms: f64,
    transcript_sha256: String,
}

pub(crate) fn load_optional(
    explicit: Option<&Path>,
    model: &Path,
    backend: &str,
    model_sha256: Option<&str>,
    requested_kv: Option<KvCacheDtype>,
    eager_decode: bool,
) -> Result<Option<PlanSelection>, Box<dyn Error>> {
    let path = optional_plan_path(explicit);
    let Some(path) = path else {
        return Ok(None);
    };
    let plan = read_plan(&path)?;
    validate_plan(&plan)?;
    validate_plan_binding(&plan, model, backend, model_sha256)?;
    validate_plan_flags(
        requested_kv,
        eager_decode,
        plan.selection.kv_dtype(),
        plan.selection.decode_execution(),
    )?;
    eprintln!("plan: {} ({})", path.display(), plan.selection.id());
    Ok(Some(plan.selection))
}

fn optional_plan_path(explicit: Option<&Path>) -> Option<PathBuf> {
    explicit
        .map(Path::to_owned)
        .or_else(|| std::env::var_os("LEONE_PLAN").map(PathBuf::from))
}

fn read_plan(path: &Path) -> Result<ExecutionPlan, Box<dyn Error>> {
    let bytes = fs::read(path)?;
    Ok(serde_json::from_slice(&bytes)
        .map_err(|error| invalid_input(format!("execution plan is invalid: {error}")))?)
}

/// A plan that does not bind to this run.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum PlanBindingError {
    #[error("execution plan requires backend {required}, found {found}")]
    Backend { required: String, found: String },
    #[error("execution plan model SHA-256 is {required}, found {found}")]
    ModelSha256 { required: String, found: String },
    #[error("execution plan requires compute capability {required}, found {found}")]
    ComputeCapability { required: String, found: String },
}

fn validate_plan_binding(
    plan: &ExecutionPlan,
    model: &Path,
    backend: &str,
    model_sha256: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    check_backend(plan, backend)?;
    validate_model_binding(plan, model, model_sha256)?;
    check_compute_capability(plan, &hardware_identity()?.compute_cap)?;
    Ok(())
}

fn validate_model_binding(
    plan: &ExecutionPlan,
    model: &Path,
    model_sha256: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    match model_sha256 {
        Some(model_sha256) => check_model(plan, model_sha256)?,
        None => check_model(plan, &sha256_file(model)?)?,
    }
    Ok(())
}

fn check_backend(plan: &ExecutionPlan, backend: &str) -> Result<(), PlanBindingError> {
    if backend != plan.hardware.backend {
        return Err(PlanBindingError::Backend {
            required: plan.hardware.backend.clone(),
            found: backend.to_owned(),
        });
    }
    Ok(())
}

fn check_model(plan: &ExecutionPlan, model_sha256: &str) -> Result<(), PlanBindingError> {
    if model_sha256 != plan.model.sha256 {
        return Err(PlanBindingError::ModelSha256 {
            required: plan.model.sha256.clone(),
            found: model_sha256.to_owned(),
        });
    }
    Ok(())
}

fn check_compute_capability(
    plan: &ExecutionPlan,
    compute_cap: &str,
) -> Result<(), PlanBindingError> {
    if compute_cap != plan.hardware.compute_cap {
        return Err(PlanBindingError::ComputeCapability {
            required: plan.hardware.compute_cap.clone(),
            found: compute_cap.to_owned(),
        });
    }
    Ok(())
}

pub fn inspect(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let [path] = arguments else {
        return Err(invalid_input("inspect plan requires one JSON path").into());
    };
    let plan: ExecutionPlan = serde_json::from_slice(&fs::read(path)?)?;
    validate_plan(&plan)?;
    println!("schema: {}", plan.schema_version);
    println!("model: {} {}", plan.model.architecture, plan.model.sha256);
    println!(
        "target: {} sm{}",
        plan.hardware.backend,
        plan.hardware.compute_cap.replace('.', "")
    );
    println!("selection: {}", plan.selection.id());
    Ok(())
}

pub fn tune(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let arguments = parse_tune(arguments)?;
    let TuneSetup {
        hardware,
        model_sha256,
        mut runtime,
        architecture,
    } = tune_setup(&arguments)?;
    validate_tune_context(&runtime, &arguments)?;
    BenchHeader {
        model_sha256: model_sha256.clone(),
        hardware: format!(
            "{}, compute capability {}",
            hardware.gpu_name, hardware.compute_cap
        ),
    }
    .print();
    let prompt = vec![1_u32; arguments.prompt_tokens];
    let (baseline, evidence) = run_tune_trials(&mut runtime, &prompt, &arguments)?;
    let selected = select_candidate(&evidence, baseline);
    let plan = ExecutionPlan {
        schema_version: PLAN_SCHEMA_VERSION,
        model: PlanModel {
            architecture,
            sha256: model_sha256,
        },
        hardware: PlanHardware {
            backend: "cuda".to_owned(),
            compute_cap: hardware.compute_cap,
        },
        selection: selected,
    };
    atomic_write(&arguments.output, &pretty_json(&plan)?)?;
    println!("selected: {}", selected.id());
    println!("plan: {}", arguments.output.display());
    Ok(())
}

fn validate_tune_context(
    runtime: &Runtime<CudaBackend>,
    arguments: &TuneArgs,
) -> Result<(), Box<dyn Error>> {
    let requested_context = arguments
        .prompt_tokens
        .checked_add(arguments.decode_tokens)
        .ok_or_else(|| invalid_input("tune context length overflowed"))?;
    if requested_context > runtime.model().config().context_length {
        return Err(invalid_input(format!(
            "tune needs {requested_context} positions but the model supports {}",
            runtime.model().config().context_length
        ))
        .into());
    }
    Ok(())
}

fn run_tune_trials(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
    arguments: &TuneArgs,
) -> Result<(PlanSelection, Vec<CandidateEvidence>), Box<dyn Error>> {
    let baseline = PlanSelection::new(PlanDecode::Eager, PlanKv::F16, DEFAULT_PREFILL_CHUNK_TOKENS);
    let candidates = candidate_selections();
    println!("baseline: {}", baseline.id());
    let _ = run_trial(runtime, prompt, arguments.decode_tokens, baseline)?;
    let evidence = measure_candidates(
        runtime,
        prompt,
        arguments.decode_tokens,
        arguments.repetitions,
        baseline,
        &candidates,
    )?;
    Ok((baseline, evidence))
}

struct TuneSetup {
    hardware: HardwareIdentity,
    model_sha256: String,
    runtime: Runtime<CudaBackend>,
    architecture: String,
}

fn tune_setup(arguments: &TuneArgs) -> Result<TuneSetup, Box<dyn Error>> {
    let hardware = hardware_identity()?;
    if hardware.compute_cap != "8.9" {
        return Err(invalid_input(format!(
            "tuning requires compute capability 8.9, found {}",
            hardware.compute_cap
        ))
        .into());
    }
    let model_sha256 = sha256_file(&arguments.model)?;
    let runtime = Runtime::load(CudaBackend::new(0)?, &arguments.model)?;
    let architecture = runtime.model().config().architecture.name().to_owned();
    Ok(TuneSetup {
        hardware,
        model_sha256,
        runtime,
        architecture,
    })
}

fn candidate_selections() -> [PlanSelection; 6] {
    [
        PlanSelection::new(PlanDecode::Graph, PlanKv::F16, 1_024),
        PlanSelection::new(PlanDecode::Graph, PlanKv::F16, 2_048),
        PlanSelection::new(PlanDecode::Graph, PlanKv::F16, 4_096),
        PlanSelection::new(PlanDecode::Graph, PlanKv::Q8, 2_048),
        PlanSelection::new(PlanDecode::Graph, PlanKv::Q8, 4_096),
        PlanSelection::new(PlanDecode::Graph, PlanKv::F32, 4_096),
    ]
}

fn measure_candidates(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
    decode_tokens: usize,
    repetitions: usize,
    baseline: PlanSelection,
    candidates: &[PlanSelection],
) -> Result<Vec<CandidateEvidence>, Box<dyn Error>> {
    let mut evidence = Vec::with_capacity(candidates.len());
    for &candidate in candidates {
        println!("candidate: {}", candidate.id());
        let _ = run_trial(runtime, prompt, decode_tokens, candidate)?;
        let result = measure_candidate(
            runtime,
            prompt,
            decode_tokens,
            repetitions,
            baseline,
            candidate,
        )?;
        println!(
            "  median {:.3} ms, improvement {:.3}%, wins {}/{}, p {:.6}, {:?}",
            result.candidate_median_total_ms,
            result.relative_improvement * 100.0,
            result.wins,
            result.non_ties,
            result.sign_test_p,
            result.gate,
        );
        evidence.push(result);
    }
    Ok(evidence)
}

fn select_candidate(evidence: &[CandidateEvidence], baseline: PlanSelection) -> PlanSelection {
    evidence
        .iter()
        .filter(|candidate| candidate.gate == CandidateGate::Pass)
        .min_by(|left, right| {
            left.candidate_median_total_ms
                .total_cmp(&right.candidate_median_total_ms)
        })
        .map(|candidate| candidate.selection)
        .unwrap_or(baseline)
}

fn measure_candidate(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
    decode_tokens: usize,
    repetitions: usize,
    baseline: PlanSelection,
    candidate: PlanSelection,
) -> Result<CandidateEvidence, Box<dyn Error>> {
    let samples = collect_candidate_samples(
        runtime,
        prompt,
        decode_tokens,
        repetitions,
        baseline,
        candidate,
    )?;
    let CandidateSamples {
        baseline_samples,
        candidate_samples,
        exact_transcript,
        max_memory,
        max_power,
        ..
    } = samples;
    let baseline_median = median(&baseline_samples)?;
    let candidate_median = median(&candidate_samples)?;
    let relative_improvement = (baseline_median - candidate_median) / baseline_median;
    let wins = baseline_samples
        .iter()
        .zip(&candidate_samples)
        .filter(|(baseline, candidate)| candidate < baseline)
        .count();
    let non_ties = baseline_samples
        .iter()
        .zip(&candidate_samples)
        .filter(|(baseline, candidate)| candidate != baseline)
        .count();
    let sign_test_p = sign_test_p(wins, non_ties)?;
    let gate = candidate_gate(
        exact_transcript,
        max_memory,
        max_power,
        relative_improvement,
        sign_test_p,
    );
    Ok(CandidateEvidence {
        selection: candidate,
        candidate_median_total_ms: candidate_median,
        relative_improvement,
        wins,
        non_ties,
        sign_test_p,
        gate,
    })
}

struct CandidateSamples {
    baseline_samples: Vec<f64>,
    candidate_samples: Vec<f64>,
    transcript: Option<String>,
    exact_transcript: bool,
    max_memory: u64,
    max_power: f64,
}

fn collect_candidate_samples(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
    decode_tokens: usize,
    repetitions: usize,
    baseline: PlanSelection,
    candidate: PlanSelection,
) -> Result<CandidateSamples, Box<dyn Error>> {
    let mut samples = CandidateSamples {
        baseline_samples: Vec::with_capacity(repetitions),
        candidate_samples: Vec::with_capacity(repetitions),
        transcript: None,
        exact_transcript: true,
        max_memory: 0,
        max_power: 0.0,
    };
    for repetition in 0..repetitions {
        let (baseline_run, candidate_run) = if repetition.is_multiple_of(2) {
            (
                run_trial(runtime, prompt, decode_tokens, baseline)?,
                run_trial(runtime, prompt, decode_tokens, candidate)?,
            )
        } else {
            let candidate_run = run_trial(runtime, prompt, decode_tokens, candidate)?;
            let baseline_run = run_trial(runtime, prompt, decode_tokens, baseline)?;
            (baseline_run, candidate_run)
        };
        let expected = samples
            .transcript
            .get_or_insert_with(|| baseline_run.transcript_sha256.clone());
        samples.exact_transcript &= baseline_run.transcript_sha256 == *expected
            && candidate_run.transcript_sha256 == *expected;
        samples.baseline_samples.push(baseline_run.total_ms);
        samples.candidate_samples.push(candidate_run.total_ms);
        let sample = hardware_sample()?;
        samples.max_memory = samples.max_memory.max(sample.memory_mib);
        samples.max_power = samples.max_power.max(sample.power_w);
    }
    Ok(samples)
}

fn candidate_gate(
    exact_transcript: bool,
    max_memory: u64,
    max_power: f64,
    relative_improvement: f64,
    sign_test_p: f64,
) -> CandidateGate {
    if !exact_transcript {
        CandidateGate::RejectTranscript
    } else if max_memory > MAX_GPU_MEMORY_MIB || max_power > MAX_GPU_POWER_W {
        CandidateGate::RejectResources
    } else if relative_improvement < MINIMUM_RELATIVE_IMPROVEMENT {
        CandidateGate::RejectPerformance
    } else if sign_test_p > SIGN_TEST_ALPHA {
        CandidateGate::RejectSignificance
    } else {
        CandidateGate::Pass
    }
}

fn run_trial(
    runtime: &mut Runtime<CudaBackend>,
    prompt: &[u32],
    decode_tokens: usize,
    selection: PlanSelection,
) -> Result<Trial, Box<dyn Error>> {
    let run = runtime.benchmark_decode_with_prefill_chunk(
        prompt,
        decode_tokens,
        selection.kv_dtype(),
        selection.decode_execution(),
        selection.prefill_chunk_tokens,
    )?;
    let prefill = rate(run.prefill_rate(), "prefill")?;
    let decode = rate(run.decode_rate(), "decode")?;
    let total_seconds = prompt.len() as f64 / prefill + decode_tokens as f64 / decode;
    Ok(Trial {
        total_ms: total_seconds * 1_000.0,
        transcript_sha256: run.transcript_sha256,
    })
}

fn parse_tune(arguments: &[String]) -> Result<TuneArgs, io::Error> {
    let mut parsed = TuneBuilder::default();
    parse_flags_with_error(
        arguments,
        |name| invalid_input(format!("tune argument is invalid: {name}")),
        |flags| parsed.parse(flags),
    )?;
    parsed.finish()
}

#[derive(Default)]
struct TuneBuilder {
    model: Option<PathBuf>,
    output: Option<PathBuf>,
    repetitions: Option<usize>,
    prompt_tokens: Option<usize>,
    decode_tokens: Option<usize>,
}

impl TuneBuilder {
    fn parse(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        let (target, name) = match flags.name() {
            "-m" | "--model" => (&mut self.model, "tune model"),
            "--out" => (&mut self.output, "plan output"),
            _ => return self.parse_count(flags),
        };
        *target = Some(tune_value(flags, name)?.into());
        Ok(true)
    }

    fn parse_count(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        let (target, name) = match flags.name() {
            "--repetitions" => (&mut self.repetitions, "repetitions"),
            "--prompt-tokens" => (&mut self.prompt_tokens, "prompt tokens"),
            "--decode-tokens" => (&mut self.decode_tokens, "decode tokens"),
            _ => return Ok(false),
        };
        let value = tune_value(flags, name)?;
        *target = Some(
            value
                .parse()
                .map_err(|_| invalid_input(format!("{name} is invalid: {value}")))?,
        );
        Ok(true)
    }

    fn finish(self) -> Result<TuneArgs, io::Error> {
        let repetitions = self.repetitions.unwrap_or(DEFAULT_REPETITIONS);
        let prompt_tokens = self.prompt_tokens.unwrap_or(DEFAULT_PROMPT_TOKENS);
        let decode_tokens = self.decode_tokens.unwrap_or(DEFAULT_DECODE_TOKENS);
        if !(5..=31).contains(&repetitions) || repetitions.is_multiple_of(2) {
            return Err(invalid_input(
                "tune repetitions must be an odd value from 5 through 31",
            ));
        }
        if prompt_tokens == 0 || decode_tokens < 2 {
            return Err(invalid_input(
                "tune needs a nonzero prompt and at least two decode tokens",
            ));
        }
        let model = self
            .model
            .ok_or_else(|| invalid_input("tune requires -m <gguf>"))?;
        let output = self.output.unwrap_or_else(|| {
            let stem = model
                .file_stem()
                .and_then(|value| value.to_str())
                .unwrap_or("model");
            Path::new("plans").join(format!("{stem}-sm89.json"))
        });
        Ok(TuneArgs {
            model,
            output,
            repetitions,
            prompt_tokens,
            decode_tokens,
        })
    }
}

fn tune_value<'a>(flags: &mut FlagCursor<'a>, name: &str) -> io::Result<&'a str> {
    flags
        .value()
        .map_err(|_| invalid_input(format!("{name} is missing")))
}

fn validate_plan(plan: &ExecutionPlan) -> Result<(), io::Error> {
    validate_plan_version(plan)?;
    validate_plan_hardware(plan)?;
    validate_plan_model(plan)?;
    validate_plan_selection(plan)?;
    Ok(())
}

fn validate_plan_version(plan: &ExecutionPlan) -> Result<(), io::Error> {
    if plan.schema_version != PLAN_SCHEMA_VERSION {
        return Err(invalid_input(format!(
            "execution plan schema {} is unsupported",
            plan.schema_version
        )));
    }
    Ok(())
}

fn validate_plan_hardware(plan: &ExecutionPlan) -> Result<(), io::Error> {
    if plan.hardware.backend != "cuda" || plan.hardware.compute_cap.is_empty() {
        return Err(invalid_input("execution plan hardware target is invalid"));
    }
    Ok(())
}

fn validate_plan_model(plan: &ExecutionPlan) -> Result<(), io::Error> {
    if plan.model.architecture.is_empty()
        || plan.model.sha256.len() != 64
        || !plan
            .model
            .sha256
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(invalid_input("execution plan model identity is invalid"));
    }
    Ok(())
}

fn validate_plan_selection(plan: &ExecutionPlan) -> Result<(), io::Error> {
    if plan.selection.prefill_chunk_tokens == 0 {
        return Err(invalid_input(
            "execution plan prefill chunk must be nonzero",
        ));
    }
    Ok(())
}

struct HardwareIdentity {
    gpu_name: String,
    compute_cap: String,
}

fn hardware_identity() -> Result<HardwareIdentity, io::Error> {
    let output = command_text(
        "nvidia-smi",
        &[
            "--query-gpu=name,compute_cap",
            "--format=csv,noheader,nounits",
            "--id=0",
        ],
    )?;
    let (gpu_name, compute_cap) = output
        .split_once(',')
        .ok_or_else(|| invalid_input("nvidia-smi returned an invalid GPU identity"))?;
    Ok(HardwareIdentity {
        gpu_name: gpu_name.trim().to_owned(),
        compute_cap: compute_cap.trim().to_owned(),
    })
}

fn hardware_sample() -> Result<HardwareSample, io::Error> {
    let output = command_text(
        "nvidia-smi",
        &[
            "--query-gpu=memory.used,power.draw",
            "--format=csv,noheader,nounits",
            "--id=0",
        ],
    )?;
    let (memory, power) = output
        .split_once(',')
        .ok_or_else(|| invalid_input("nvidia-smi returned an invalid resource sample"))?;
    Ok(HardwareSample {
        memory_mib: memory
            .trim()
            .parse()
            .map_err(|_| invalid_input("nvidia-smi memory sample is invalid"))?,
        power_w: power
            .trim()
            .parse()
            .map_err(|_| invalid_input("nvidia-smi power sample is invalid"))?,
    })
}

fn command_text(program: &str, arguments: &[&str]) -> Result<String, io::Error> {
    let output = Command::new(program).args(arguments).output()?;
    if !output.status.success() {
        return Err(invalid_input(format!(
            "{program} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    String::from_utf8(output.stdout)
        .map(|value| value.trim().to_owned())
        .map_err(|_| invalid_input(format!("{program} output is not UTF-8")))
}

fn rate(value: MeasuredRate, name: &str) -> Result<f64, io::Error> {
    match value {
        MeasuredRate::TokensPerSecond(value) if value.is_finite() && value > 0.0 => Ok(value),
        _ => Err(invalid_input(format!("{name} rate is unavailable"))),
    }
}

fn median(values: &[f64]) -> Result<f64, io::Error> {
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(invalid_input("median needs finite samples"));
    }
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    Ok(values[values.len() / 2])
}

fn sign_test_p(wins: usize, trials: usize) -> Result<f64, io::Error> {
    if wins > trials || trials > 63 {
        return Err(invalid_input("sign-test counts are invalid"));
    }
    let numerator = (wins..=trials)
        .map(|successes| binomial(trials, successes))
        .sum::<u128>();
    let denominator = 1_u128 << trials;
    Ok(numerator as f64 / denominator as f64)
}

fn binomial(n: usize, k: usize) -> u128 {
    let k = k.min(n - k);
    (0..k).fold(1_u128, |value, index| {
        value * (n - index) as u128 / (index + 1) as u128
    })
}

fn pretty_json(value: &impl Serialize) -> Result<Vec<u8>, serde_json::Error> {
    let mut bytes = serde_json::to_vec_pretty(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), io::Error> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut file = File::create(&temporary)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    fs::rename(&temporary, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli_args::test_flags;

    #[test]
    fn tune_flag_order_and_diagnostics() {
        let parsed = parse_tune(&test_flags(
            "-m first.gguf --repetitions 5 --model models/second.gguf --repetitions 7",
        ))
        .unwrap();
        assert_eq!(parsed.model, Path::new("models/second.gguf"));
        assert_eq!(parsed.output, Path::new("plans/second-sm89.json"));
        assert_eq!(parsed.repetitions, 7);

        for (args, message) in [
            ("", "tune requires -m <gguf>"),
            ("--out", "plan output is missing"),
            ("--prompt-tokens", "prompt tokens is missing"),
            ("--decode-tokens no", "decode tokens is invalid: no"),
            ("--other", "tune argument is invalid: --other"),
            (
                "--repetitions 6 --prompt-tokens 0",
                "tune repetitions must be an odd value from 5 through 31",
            ),
        ] {
            let error = parse_tune(&test_flags(args)).err().unwrap();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput, "{args}");
            assert_eq!(error.to_string(), message, "{args}");
        }
    }

    #[test]
    fn sign_test_requires_eight_of_nine_wins() {
        assert!(sign_test_p(8, 9).unwrap() <= SIGN_TEST_ALPHA);
        assert!(sign_test_p(7, 9).unwrap() > SIGN_TEST_ALPHA);
    }

    #[test]
    fn selection_identifiers_are_stable() {
        assert_eq!(
            PlanSelection {
                decode: PlanDecode::Graph,
                kv: PlanKv::Q8,
                prefill_chunk_tokens: 2_048,
            }
            .id(),
            "graph-q8-c2048"
        );
    }

    fn shipped_plan(json: &str) -> ExecutionPlan {
        let plan: ExecutionPlan = serde_json::from_str(json).unwrap();
        validate_plan(&plan).unwrap();
        plan
    }

    #[test]
    fn shipped_plans_parse_at_the_current_schema() {
        let qwen = shipped_plan(include_str!("../../../plans/qwen3-8b-sm89.json"));
        assert_eq!(qwen.selection.id(), "graph-f16-c2048");
        let llama = shipped_plan(include_str!("../../../plans/llama3.2-1b-sm89.json"));
        assert_eq!(llama.selection.id(), "graph-f16-c4096");
    }

    #[test]
    fn schema_one_plan_is_refused() {
        let mut plan: serde_json::Value =
            serde_json::from_str(include_str!("../../../plans/qwen3-8b-sm89.json")).unwrap();
        plan["schema_version"] = 1.into();
        let parsed: ExecutionPlan = serde_json::from_value(plan.clone()).unwrap();
        assert!(validate_plan(&parsed).is_err());
        plan["evidence"] = serde_json::json!({"receipt_path": "receipts/search.json"});
        assert!(serde_json::from_value::<ExecutionPlan>(plan).is_err());
    }

    #[test]
    fn plan_for_another_model_or_compute_capability_is_refused() {
        let plan = shipped_plan(include_str!("../../../plans/qwen3-8b-sm89.json"));
        let model = plan.model.sha256.clone();
        assert_eq!(check_model(&plan, &model), Ok(()));
        assert_eq!(check_compute_capability(&plan, "8.9"), Ok(()));
        assert_eq!(check_backend(&plan, "cuda"), Ok(()));
        let other = "0".repeat(64);
        assert_eq!(
            check_model(&plan, &other),
            Err(PlanBindingError::ModelSha256 {
                required: model,
                found: other,
            })
        );
        assert_eq!(
            check_compute_capability(&plan, "12.0"),
            Err(PlanBindingError::ComputeCapability {
                required: "8.9".to_owned(),
                found: "12.0".to_owned(),
            })
        );
        assert_eq!(
            check_backend(&plan, "metal"),
            Err(PlanBindingError::Backend {
                required: "cuda".to_owned(),
                found: "metal".to_owned(),
            })
        );
    }

    #[test]
    fn supplied_model_sha256_does_not_open_model() {
        let plan = shipped_plan(include_str!("../../../plans/qwen3-8b-sm89.json"));
        assert!(validate_model_binding(
            &plan,
            Path::new("missing-model.gguf"),
            Some(&plan.model.sha256),
        )
        .is_ok());
    }
}
