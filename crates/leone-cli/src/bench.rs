use super::*;

const SINGLE_STREAM_BENCH_MANIFEST: &str = "benchmarks/single-stream-prefill-v1.toml";

#[derive(Debug, Clone, Copy)]
pub(super) struct BenchArgs {
    capacity_only: bool,
    eager_decode: bool,
    kv_cache_dtype: KvCacheDtype,
    prefill_context: Option<usize>,
    prefill_chunk: usize,
}

pub(super) fn parse_bench(arguments: &[String]) -> Result<BenchArgs, io::Error> {
    let mut parsed = BenchArgs {
        capacity_only: false,
        eager_decode: false,
        kv_cache_dtype: KvCacheDtype::F16,
        prefill_context: None,
        prefill_chunk: DEFAULT_PREFILL_CHUNK_TOKENS,
    };
    parse_flags("bench", arguments, |flags| parsed.parse(flags))?;
    Ok(parsed)
}

impl BenchArgs {
    fn parse(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        match flags.name() {
            "--capacity-only" => self.capacity_only = true,
            "--eager-decode" => self.eager_decode = true,
            _ => return self.parse_value(flags),
        }
        Ok(true)
    }

    fn parse_value(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        match flags.name() {
            "--prefill-context" => {
                self.prefill_context = Some(flags.parse_value("prefill context")?)
            }
            "--prefill-chunk" => self.prefill_chunk = flags.parse_value("prefill chunk size")?,
            "--kv" => self.kv_cache_dtype = cli_args::parse_kv_dtype(flags.value()?)?,
            _ => return Ok(false),
        }
        Ok(true)
    }
}

#[derive(Debug, Deserialize)]
struct BenchManifest {
    model: BenchModel,
    workload: BenchWorkload,
}

#[derive(Debug, Deserialize)]
struct BenchModel {
    filename: String,
    sha256: String,
}

#[derive(Debug, Deserialize)]
struct BenchWorkload {
    prefill_tokens: Vec<usize>,
    decode_tokens: Vec<usize>,
    context_cap_tokens: usize,
    batch: usize,
    reps: usize,
}

pub(super) fn run_bench(arguments: BenchArgs) -> Result<(), Box<dyn Error>> {
    let root = std::env::current_dir()?;
    let (manifest, prompt_tokens, decode_tokens) = load_bench_manifest(&root)?;
    validate_bench_request(&arguments, &manifest, prompt_tokens, decode_tokens)?;
    let model_sha256 = verified_bench_model_sha256(&root, &manifest)?;
    let (mut runtime, decode_execution) = load_bench_runtime(&root, &manifest, &arguments)?;
    bench_table::BenchHeader {
        model_sha256,
        hardware: bench_table::cuda_hardware(runtime.backend())?,
    }
    .print();
    if arguments.capacity_only {
        probe_bench_capacity(&mut runtime, &arguments)?;
    } else {
        measure_bench(
            &mut runtime,
            prompt_tokens,
            decode_tokens,
            &manifest,
            &arguments,
            decode_execution,
        )?;
    }
    println!("quality: unverified");
    Ok(())
}

fn verified_bench_model_sha256(
    root: &Path,
    manifest: &BenchManifest,
) -> Result<String, Box<dyn Error>> {
    let model_path = resolve_model_path(root, Path::new(&manifest.model.filename))?;
    let model_sha256 = sha256_file(&model_path)?;
    validate_bench_model(&model_sha256, &manifest.model.sha256)?;
    Ok(model_sha256)
}

fn probe_bench_capacity(
    runtime: &mut Runtime<CudaBackend>,
    arguments: &BenchArgs,
) -> Result<(), Box<dyn Error>> {
    let context = arguments
        .prefill_context
        .ok_or_else(|| invalid_data("bench --capacity-only requires --prefill-context <tokens>"))?;
    probe_capacity(runtime, context, arguments.kv_cache_dtype)
}

fn measure_bench(
    runtime: &mut Runtime<CudaBackend>,
    prompt_tokens: usize,
    decode_tokens: usize,
    manifest: &BenchManifest,
    arguments: &BenchArgs,
    decode_execution: DecodeExecution,
) -> Result<(), Box<dyn Error>> {
    let BenchDecodeEvidence {
        decode_samples,
        prefill_samples,
        detokenized_bytes,
        method,
        workspace,
        ttft_samples_ms,
    } = measure_decode(
        runtime,
        prompt_tokens,
        decode_tokens,
        manifest,
        arguments,
        decode_execution,
    )?;
    let decode_summary = bench_table::percentiles(&decode_samples)?;
    let prefill_summary = bench_table::percentiles(&prefill_samples)?;
    println!(
        "decode median {:.3} tok/s, p10 {:.3}, p90 {:.3}",
        decode_summary.median, decode_summary.p10, decode_summary.p90
    );
    println!(
        "pp512 median {:.3} tok/s, p10 {:.3}, p90 {:.3}",
        prefill_summary.median, prefill_summary.p10, prefill_summary.p90
    );
    let BenchTtftEvidence {
        context: ttft_context,
        samples: ttft_samples_ms,
        method,
        workspace,
    } = measure_ttft(
        runtime,
        prompt_tokens,
        method,
        workspace,
        ttft_samples_ms,
        manifest,
        arguments,
    )?;
    let ttft_summary = bench_table::percentiles(&ttft_samples_ms)?;
    println!(
        "TTFT at {ttft_context} tokens: median {:.3} ms, p10 {:.3}, p90 {:.3}",
        ttft_summary.median, ttft_summary.p10, ttft_summary.p90
    );
    println!("prefill method: {}", method.name());
    println!("prefill workspace: {} bytes", workspace.total_bytes);
    println!("detokenized bytes: {detokenized_bytes}");
    Ok(())
}

fn load_bench_manifest(root: &Path) -> Result<(BenchManifest, usize, usize), Box<dyn Error>> {
    let manifest: BenchManifest = toml::from_str(&fs::read_to_string(
        root.join(SINGLE_STREAM_BENCH_MANIFEST),
    )?)?;
    let prompt_tokens = one_manifest_value(&manifest.workload.prefill_tokens, "prefill_tokens")?;
    let decode_tokens = one_manifest_value(&manifest.workload.decode_tokens, "decode_tokens")?;
    Ok((manifest, prompt_tokens, decode_tokens))
}

fn load_bench_runtime(
    root: &Path,
    manifest: &BenchManifest,
    arguments: &BenchArgs,
) -> Result<(Runtime<CudaBackend>, DecodeExecution), Box<dyn Error>> {
    let model_path = resolve_model_path(root, Path::new(&manifest.model.filename))?;
    let runtime = Runtime::load(CudaBackend::new(0)?, &model_path)?;
    let decode_execution = decode_execution_for_runtime(&runtime, arguments.eager_decode);
    Ok((runtime, decode_execution))
}

fn validate_bench_request(
    arguments: &BenchArgs,
    manifest: &BenchManifest,
    prompt_tokens: usize,
    decode_tokens: usize,
) -> Result<(), io::Error> {
    if manifest.workload.batch != 1 {
        return Err(invalid_data("bench requires batch = 1"));
    }
    if manifest.workload.reps == 0 {
        return Err(invalid_data("bench requires at least one repetition"));
    }
    if arguments.prefill_chunk == 0 {
        return Err(invalid_data("prefill chunk size must be nonzero"));
    }
    if arguments.prefill_context == Some(0) {
        return Err(invalid_data("prefill context must be nonzero"));
    }
    let requested_context = prompt_tokens
        .checked_add(decode_tokens)
        .ok_or_else(|| invalid_data("bench context length overflowed"))?;
    if requested_context > manifest.workload.context_cap_tokens {
        return Err(invalid_data("bench workload exceeds its context cap"));
    }
    if arguments
        .prefill_context
        .is_some_and(|context| context > manifest.workload.context_cap_tokens)
    {
        return Err(invalid_data(
            "prefill context exceeds the manifest context cap",
        ));
    }
    Ok(())
}

fn validate_bench_model(actual_sha256: &str, expected_sha256: &str) -> Result<(), Box<dyn Error>> {
    if actual_sha256 != expected_sha256 {
        return Err(invalid_data(format!(
            "model SHA-256 is {actual_sha256}, expected {expected_sha256}"
        ))
        .into());
    }
    Ok(())
}

fn probe_capacity(
    runtime: &mut Runtime<CudaBackend>,
    context: usize,
    dtype: KvCacheDtype,
) -> Result<(), Box<dyn Error>> {
    let probe = runtime.probe_kv_capacity(context, dtype)?;
    println!("capacity_probe=pass");
    println!("kv_dtype={}", kv_dtype_name(probe.dtype));
    println!(
        "requested_context_tokens={}",
        probe.requested_context_tokens
    );
    println!(
        "allocated_context_tokens={}",
        probe.allocated_context_tokens
    );
    println!("kv_cache_bytes={}", probe.cache_bytes);
    Ok(())
}

struct BenchDecodeEvidence {
    decode_samples: Vec<f64>,
    prefill_samples: Vec<f64>,
    detokenized_bytes: usize,
    method: leone::PrefillMethod,
    workspace: PrefillWorkspace,
    ttft_samples_ms: Vec<f64>,
}

fn measure_decode(
    runtime: &mut Runtime<CudaBackend>,
    prompt_tokens: usize,
    decode_tokens: usize,
    manifest: &BenchManifest,
    arguments: &BenchArgs,
    decode_execution: DecodeExecution,
) -> Result<BenchDecodeEvidence, Box<dyn Error>> {
    let prompt = vec![1_u32; prompt_tokens];
    let mut decode_samples = Vec::with_capacity(manifest.workload.reps);
    let mut prefill_samples = Vec::with_capacity(manifest.workload.reps);
    let mut detokenized_bytes = 0_usize;
    println!("warmup");
    let warmup = runtime.benchmark_decode_with_prefill_chunk(
        &prompt,
        decode_tokens,
        arguments.kv_cache_dtype,
        decode_execution,
        arguments.prefill_chunk,
    )?;
    let method = warmup.prefill_method;
    let workspace = warmup.prefill_workspace;
    let transcript = warmup.transcript_sha256.clone();
    let mut ttft_samples_ms = Vec::with_capacity(manifest.workload.reps);
    println!("rep  prefill tok/s  decode tok/s");
    for repetition in 0..manifest.workload.reps {
        let sample = measure_decode_repetition(
            runtime,
            BenchDecodeRepetitionInput {
                prompt: &prompt,
                decode_tokens,
                arguments,
                decode_execution,
                transcript: &transcript,
                method,
                workspace,
            },
        )?;
        detokenized_bytes = detokenized_bytes
            .checked_add(sample.detokenized_bytes)
            .ok_or_else(|| invalid_data("detokenized byte count overflowed"))?;
        prefill_samples.push(sample.prefill);
        decode_samples.push(sample.decode);
        ttft_samples_ms.push(sample.ttft_ms);
        println!(
            "{:>3}  {:>13.3}  {:>12.3}",
            repetition + 1,
            sample.prefill,
            sample.decode
        );
    }
    Ok(BenchDecodeEvidence {
        decode_samples,
        prefill_samples,
        detokenized_bytes,
        method,
        workspace,
        ttft_samples_ms,
    })
}

struct BenchDecodeSample {
    prefill: f64,
    decode: f64,
    ttft_ms: f64,
    detokenized_bytes: usize,
}

struct BenchDecodeRepetitionInput<'a> {
    prompt: &'a [u32],
    decode_tokens: usize,
    arguments: &'a BenchArgs,
    decode_execution: DecodeExecution,
    transcript: &'a str,
    method: leone::PrefillMethod,
    workspace: PrefillWorkspace,
}

fn measure_decode_repetition(
    runtime: &mut Runtime<CudaBackend>,
    input: BenchDecodeRepetitionInput<'_>,
) -> Result<BenchDecodeSample, Box<dyn Error>> {
    let BenchDecodeRepetitionInput {
        prompt,
        decode_tokens,
        arguments,
        decode_execution,
        transcript,
        method,
        workspace,
    } = input;
    let run = runtime.benchmark_decode_with_prefill_chunk(
        prompt,
        decode_tokens,
        arguments.kv_cache_dtype,
        decode_execution,
        arguments.prefill_chunk,
    )?;
    let prefill = required_rate(run.prefill_rate(), "prefill")?;
    let decode = required_rate(run.decode_rate(), "decode")?;
    if run.transcript_sha256 != transcript {
        return Err(invalid_data(
            "decode transcript changed between benchmark repetitions, so the run is not \
         reproducible",
        )
        .into());
    }
    if run.prefill_method != method || run.prefill_workspace != workspace {
        return Err(invalid_data("prefill plan changed between benchmark repetitions").into());
    }
    Ok(BenchDecodeSample {
        prefill,
        decode,
        ttft_ms: run.ttft_duration.as_secs_f64() * 1_000.0,
        detokenized_bytes: run.detokenized_bytes,
    })
}

struct BenchTtftEvidence {
    context: usize,
    samples: Vec<f64>,
    method: leone::PrefillMethod,
    workspace: PrefillWorkspace,
}

fn measure_ttft(
    runtime: &mut Runtime<CudaBackend>,
    prompt_tokens: usize,
    method: leone::PrefillMethod,
    workspace: PrefillWorkspace,
    samples: Vec<f64>,
    manifest: &BenchManifest,
    arguments: &BenchArgs,
) -> Result<BenchTtftEvidence, Box<dyn Error>> {
    let Some(context) = arguments.prefill_context else {
        return Ok(BenchTtftEvidence {
            context: prompt_tokens,
            samples,
            method,
            workspace,
        });
    };
    measure_prefill_context(runtime, context, manifest.workload.reps, arguments)
}

fn measure_prefill_context(
    runtime: &mut Runtime<CudaBackend>,
    context: usize,
    repetitions: usize,
    arguments: &BenchArgs,
) -> Result<BenchTtftEvidence, Box<dyn Error>> {
    let prompt = vec![1_u32; context];
    println!("prefill warmup at {context} tokens");
    let warmup =
        runtime.benchmark_prefill(&prompt, arguments.kv_cache_dtype, arguments.prefill_chunk)?;
    let method = warmup.prefill_method;
    let workspace = warmup.prefill_workspace;
    let mut samples = Vec::with_capacity(repetitions);
    println!("rep  prompt tok/s       TTFT ms");
    for repetition in 0..repetitions {
        let run = runtime.benchmark_prefill(
            &prompt,
            arguments.kv_cache_dtype,
            arguments.prefill_chunk,
        )?;
        let rate = required_rate(run.prefill_rate(), "prefill")?;
        let ttft_ms = run.ttft_duration.as_secs_f64() * 1_000.0;
        samples.push(ttft_ms);
        if run.prefill_method != method || run.prefill_workspace != workspace {
            return Err(invalid_data("prefill plan changed between benchmark repetitions").into());
        }
        println!("{:>3}  {:>12.3}  {:>12.3}", repetition + 1, rate, ttft_ms);
    }
    Ok(BenchTtftEvidence {
        context,
        samples,
        method,
        workspace,
    })
}

fn one_manifest_value(values: &[usize], name: &'static str) -> Result<usize, io::Error> {
    match values {
        [value] if *value > 0 => Ok(*value),
        [_] => Err(invalid_data(format!("{name} must be nonzero"))),
        _ => Err(invalid_data(format!("{name} must contain one value"))),
    }
}

fn required_rate(rate: MeasuredRate, name: &'static str) -> Result<f64, io::Error> {
    match rate {
        MeasuredRate::TokensPerSecond(value) => Ok(value),
        MeasuredRate::Unavailable => Err(invalid_data(format!("{name} rate is unavailable"))),
    }
}

fn logical_model_path(path: &Path) -> Result<String, io::Error> {
    let names = logical_model_components(path)?;
    let name = logical_model_filename(&names)?;
    Ok(format!("models/{name}"))
}

fn logical_model_components(path: &Path) -> Result<Vec<&str>, io::Error> {
    path.components()
        .map(|component| match component {
            Component::Normal(name) => name
                .to_str()
                .ok_or_else(|| invalid_data("benchmark model path is not UTF-8")),
            _ => Err(invalid_data(
                "benchmark model path must be relative and contain no parent components",
            )),
        })
        .collect()
}

fn logical_model_filename<'a>(names: &'a [&str]) -> Result<&'a str, io::Error> {
    let name = match names {
        [name] => *name,
        ["models", name] => *name,
        _ => {
            return Err(invalid_data(
                "benchmark model path must be a model filename or models/<filename>",
            ));
        }
    };
    if name.is_empty() || name == "." || name == ".." || name.contains('\\') {
        return Err(invalid_data("benchmark model filename is invalid"));
    }
    Ok(name)
}

fn resolve_model_path(root: &Path, path: &Path) -> Result<PathBuf, io::Error> {
    Ok(root.join(logical_model_path(path)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_input_paths_must_stay_within_the_models_label() {
        assert_eq!(
            logical_model_path(Path::new("Qwen3.gguf")).unwrap(),
            "models/Qwen3.gguf"
        );
        assert_eq!(
            logical_model_path(Path::new("models/Qwen3.gguf")).unwrap(),
            "models/Qwen3.gguf"
        );
        assert!(logical_model_path(Path::new("/tmp/Qwen3.gguf")).is_err());
        assert!(logical_model_path(Path::new("models/../Qwen3.gguf")).is_err());
    }

    #[test]
    fn checked_in_benchmark_manifest_matches_the_cli_schema() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let (_, prompt_tokens, decode_tokens) = load_bench_manifest(&root).unwrap();
        assert_eq!(prompt_tokens, 512);
        assert_eq!(decode_tokens, 128);
    }

    #[test]
    fn parses_explicit_prefill_benchmark_shape() {
        let arguments = [
            "--prefill-context".to_owned(),
            "2048".to_owned(),
            "--prefill-chunk".to_owned(),
            "512".to_owned(),
        ];
        let parsed = parse_bench(&arguments).unwrap();
        assert_eq!(parsed.prefill_context, Some(2_048));
        assert_eq!(parsed.prefill_chunk, 512);
    }

    #[test]
    fn bench_flag_order_and_diagnostics() {
        let parsed = parse_bench(&cli_args::test_flags(
            "--prefill-chunk 128 --capacity-only --prefill-chunk 512 --kv q8 --eager-decode",
        ))
        .unwrap();
        assert_eq!(parsed.prefill_chunk, 512);
        assert!(parsed.capacity_only && parsed.eager_decode);
        assert_eq!(parsed.kv_cache_dtype, KvCacheDtype::Q8);

        for (args, message) in [
            ("--kv", "command flag is missing its value"),
            ("--other", "bench argument is invalid: --other"),
            (
                "--prefill-context --capacity-only",
                "prefill context is invalid: --capacity-only",
            ),
        ] {
            let error = parse_bench(&cli_args::test_flags(args)).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{args}");
            assert_eq!(error.to_string(), message, "{args}");
        }
    }
}
