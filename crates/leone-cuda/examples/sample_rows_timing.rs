//! Measures five-row sampling calls with CUDA events on captured logits.
//!
//! Run under `flock /tmp/leone-gpu.lock taskset -c 0-3,12-15`.
//! `LEONE_E4_LOGITS` names little-endian FP32 rows with 248320 columns.
//! `--top-p` or `--top-k` selects one workload. `--out` writes a JSON receipt.
//! `--candidate-stats` runs only on the CPU.
use leone::backend::Rows;
use leone::{Backend, BufferLayout, DecodeOp, SampleRow, Sampler, Truncation};
use leone_cuda::{CudaBackend, CudaBuffer};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::io::{Read, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[path = "sample_rows_timing/candidates.rs"]
mod candidates;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

const ROW_COUNT: usize = 5;
const VOCAB_SIZE: usize = 248_320;
const WARMUP_CALLS: usize = 20;
const MEASURED_CALLS: usize = 200;
const HARDWARE_QUERY: &str = "name,driver_version,memory.total";
const CLOCK_QUERY: &str = "name,clocks.sm,clocks.mem";

#[derive(Clone, Copy)]
enum WorkloadSelection {
    Both,
    TopP,
    TopK,
}

#[derive(Clone, Copy)]
enum WorkloadStage {
    TopP(f64),
    TopK(NonZeroUsize),
}

#[derive(Clone, Copy)]
struct Workload {
    temperature: f64,
    stage: WorkloadStage,
}

impl Workload {
    fn sampler(self) -> Sampler {
        let stage = match self.stage {
            WorkloadStage::TopP(fraction) => Truncation::TopP(fraction),
            WorkloadStage::TopK(count) => Truncation::TopK(count),
        };
        Sampler::temperature(self.temperature).then(stage)
    }

    fn name(self) -> String {
        match self.stage {
            WorkloadStage::TopP(fraction) => format!("top-p {fraction}"),
            WorkloadStage::TopK(count) => format!("top-k {count}"),
        }
    }

    fn definition(self) -> Value {
        let stage = match self.stage {
            WorkloadStage::TopP(fraction) => json!({"kind": "top-p", "fraction": fraction}),
            WorkloadStage::TopK(count) => json!({"kind": "top-k", "count": count.get()}),
        };
        json!({"temperature": self.temperature, "stages": [stage]})
    }
}

struct Options {
    candidate_stats: bool,
    selection: WorkloadSelection,
    output: Option<PathBuf>,
    command: Vec<String>,
}

struct Measurement {
    event_median_ms: f64,
    event_p99_ms: f64,
    wall_median_ms: f64,
    wall_p99_ms: f64,
}

struct TimingContext {
    byte_length: usize,
    uniforms: Vec<f64>,
    input_hash: String,
    source_hash: Option<String>,
    hardware: Option<String>,
    clocks_before: Option<String>,
    clocks_after: Option<String>,
    host_load: Option<String>,
}

fn main() -> Result<()> {
    let options = parse_options()?;
    if options.candidate_stats {
        return candidates::report();
    }
    benchmark(&options)
}

fn parse_options() -> Result<Options> {
    let command: Vec<_> = std::env::args().collect();
    let mut args = command.iter().skip(1);
    let mut candidate_stats = false;
    let mut selection = WorkloadSelection::Both;
    let mut output = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--candidate-stats" => candidate_stats = true,
            "--top-p" => selection = WorkloadSelection::TopP,
            "--top-k" => selection = WorkloadSelection::TopK,
            "--out" => {
                let path = args.next().ok_or("--out requires a path")?;
                output = Some(PathBuf::from(path));
            }
            _ => return Err(format!("unknown argument: {arg}").into()),
        }
    }
    Ok(Options {
        candidate_stats,
        selection,
        output,
        command,
    })
}

fn benchmark(options: &Options) -> Result<()> {
    let host_load = ps_snapshot();
    let bytes = captured_bytes()?;
    let hardware = nvidia_smi(HARDWARE_QUERY);
    let clocks_before = nvidia_smi(CLOCK_QUERY);
    let mut backend = CudaBackend::new(0)?;
    let (logits, mut output) = prepare_buffers(&mut backend, &bytes)?;
    let uniforms: Vec<_> = (0..ROW_COUNT)
        .map(|i| (i as f64 + 0.5) / ROW_COUNT as f64)
        .collect();
    let reports = run_workloads(
        &mut backend,
        &logits,
        &uniforms,
        &mut output,
        options.selection,
    )?;
    backend.synchronize()?;
    let clocks_after = nvidia_smi(CLOCK_QUERY);
    let context = TimingContext {
        byte_length: bytes.len(),
        uniforms,
        input_hash: content_hash(&bytes),
        source_hash: executable_hash(),
        hardware,
        clocks_before,
        clocks_after,
        host_load,
    };
    finish_report(options, &context, reports)?;
    Ok(())
}

fn prepare_buffers(backend: &mut CudaBackend, bytes: &[u8]) -> Result<(CudaBuffer, CudaBuffer)> {
    let logits = backend.upload(BufferLayout::f32(ROW_COUNT * VOCAB_SIZE)?, bytes)?;
    let output = backend.allocate(BufferLayout::u32(2 * ROW_COUNT)?)?;
    Ok((logits, output))
}

fn finish_report(options: &Options, context: &TimingContext, workloads: Vec<Value>) -> Result<()> {
    if let Some(path) = &options.output {
        write_report(path, timing_report(options, context, workloads))?;
        println!("timing receipt: {}", path.display());
    }
    Ok(())
}

fn run_workloads(
    backend: &mut CudaBackend,
    logits: &CudaBuffer,
    uniforms: &[f64],
    output: &mut CudaBuffer,
    selection: WorkloadSelection,
) -> Result<Vec<Value>> {
    let mut reports = Vec::new();
    for workload in workloads(selection) {
        let measurement = bench_workload(backend, logits, uniforms, output, workload)?;
        print_measurement(&workload.name(), &measurement);
        reports.push(workload_report(workload, measurement));
    }
    Ok(reports)
}

fn workloads(selection: WorkloadSelection) -> Vec<Workload> {
    let top_p = Workload {
        temperature: 0.8,
        stage: WorkloadStage::TopP(0.95),
    };
    let top_k = Workload {
        temperature: top_p.temperature,
        stage: WorkloadStage::TopK(NonZeroUsize::new(40).unwrap()),
    };
    match selection {
        WorkloadSelection::Both => vec![top_p, top_k],
        WorkloadSelection::TopP => vec![top_p],
        WorkloadSelection::TopK => vec![top_k],
    }
}

fn bench_workload(
    backend: &mut CudaBackend,
    logits: &CudaBuffer,
    uniforms: &[f64],
    output: &mut CudaBuffer,
    workload: Workload,
) -> Result<Measurement> {
    let sampler = workload.sampler();
    let rows: Vec<_> = uniforms
        .iter()
        .map(|&uniform| SampleRow {
            sampler: &sampler,
            uniform,
        })
        .collect();
    measure(backend, logits, &rows, output)
}

fn captured_bytes() -> Result<Vec<u8>> {
    let path = std::env::var_os("LEONE_E4_LOGITS")
        .ok_or("LEONE_E4_LOGITS must name captured FP32 logits with 248320 columns")?;
    let path = PathBuf::from(path);
    let mut bytes = vec![0; ROW_COUNT * VOCAB_SIZE * 4];
    std::fs::File::open(&path)?.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn measure(
    backend: &mut CudaBackend,
    logits: &CudaBuffer,
    rows: &[SampleRow<'_>],
    output: &mut CudaBuffer,
) -> Result<Measurement> {
    let input = Rows::new(logits, rows.len(), VOCAB_SIZE)?;
    for _ in 0..WARMUP_CALLS {
        backend.sample_rows(input, rows, output, 0)?;
    }
    backend.synchronize()?;
    let mut elapsed = Vec::with_capacity(MEASURED_CALLS);
    let mut wall = Vec::with_capacity(MEASURED_CALLS);
    for _ in 0..MEASURED_CALLS {
        let (event_ms, wall_ms) = timed_call(backend, input, rows, output)?;
        elapsed.push(event_ms);
        wall.push(wall_ms);
    }
    elapsed.sort_by(f64::total_cmp);
    wall.sort_by(f64::total_cmp);
    Ok(Measurement {
        event_median_ms: percentile(&elapsed, 50),
        event_p99_ms: percentile(&elapsed, 99),
        wall_median_ms: percentile(&wall, 50),
        wall_p99_ms: percentile(&wall, 99),
    })
}

fn timed_call(
    backend: &mut CudaBackend,
    input: Rows<'_, CudaBuffer>,
    rows: &[SampleRow<'_>],
    output: &mut CudaBuffer,
) -> Result<(f64, f64)> {
    backend.begin_decode_profile(1)?;
    // The existing argmax profiling slot supplies two events on the backend stream.
    backend.profile_decode_op(DecodeOp::Argmax)?;
    let start = Instant::now();
    backend.sample_rows(input, rows, output, 0)?;
    let submitted = start.elapsed();
    let profile = backend
        .end_decode_profile(1, submitted)?
        .ok_or("CUDA event profile is missing")?;
    Ok((
        profile.gpu_duration().as_secs_f64() * 1000.0,
        start.elapsed().as_secs_f64() * 1000.0,
    ))
}

fn percentile(values: &[f64], percent: usize) -> f64 {
    values[(values.len() * percent).div_ceil(100) - 1]
}

fn print_measurement(name: &str, measurement: &Measurement) {
    println!(
        "{name}: calls={MEASURED_CALLS} rows={ROW_COUNT} event_median_ms={} event_p99_ms={} wall_median_ms={} wall_p99_ms={} quality: unverified",
        measurement.event_median_ms,
        measurement.event_p99_ms,
        measurement.wall_median_ms,
        measurement.wall_p99_ms,
    );
}

fn workload_report(workload: Workload, measurement: Measurement) -> Value {
    json!({
        "name": workload.name(),
        "definition": workload.definition(),
        "rows_per_call": ROW_COUNT,
        "warmup_calls": WARMUP_CALLS,
        "repetitions": MEASURED_CALLS,
        "event_median_ms": measurement.event_median_ms,
        "event_p99_ms": measurement.event_p99_ms,
        "wall_median_ms": measurement.wall_median_ms,
        "wall_p99_ms": measurement.wall_p99_ms,
        "quality": "unverified",
    })
}

fn timing_report(options: &Options, context: &TimingContext, workloads: Vec<Value>) -> Value {
    let available = context.hardware.is_some()
        || context.clocks_before.is_some()
        || context.clocks_after.is_some();
    json!({
        "schema_version": "leone.cuda.sample_rows_timing.v1",
        "experiment": "CUDA sampler",
        "command": &options.command,
        "hardware": {
            "nvidia_smi_available": available,
            "query": HARDWARE_QUERY,
            "value": &context.hardware,
        },
        "clocks": {
            "query": CLOCK_QUERY,
            "before": &context.clocks_before,
            "after": &context.clocks_after,
        },
        "host_load": {
            "command": ["ps", "-eo", "pid,psr,pcpu,comm", "--sort=-pcpu"],
            "raw": &context.host_load,
        },
        "source": {
            "example_binary_sha256": &context.source_hash,
        },
        "input": {
            "byte_length": context.byte_length,
            "sha256": &context.input_hash,
            "width": VOCAB_SIZE,
            "row_indices": (0..context.uniforms.len()).collect::<Vec<_>>(),
            "uniforms": &context.uniforms,
        },
        "workloads": workloads,
    })
}

fn content_hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn executable_hash() -> Option<String> {
    let path = std::env::current_exe().ok()?;
    let bytes = std::fs::read(path).ok()?;
    Some(content_hash(&bytes))
}

fn nvidia_smi(query: &str) -> Option<String> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu", query, "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8(output.stdout).ok()?;
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

fn ps_snapshot() -> Option<String> {
    let output = Command::new("ps")
        .args(["-eo", "pid,psr,pcpu,comm", "--sort=-pcpu"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8(output.stdout).ok()?;
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

fn write_report(path: &Path, report: Value) -> Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    serde_json::to_writer_pretty(&mut file, &report)?;
    file.write_all(b"\n")?;
    Ok(())
}
