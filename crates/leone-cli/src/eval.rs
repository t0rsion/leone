use crate::backend_choice::{default_backend, BackendChoice as NativeBackendChoice};
use crate::cli_args::{
    invalid_data_error as invalid, parse_backend as parse_native_backend, parse_flags, FlagCursor,
};
use crate::token_io::read_tokens;
use leone::{Backend, CpuBackend, KvCacheDtype, Runtime, RuntimeError, Tokenizer};
#[cfg(feature = "cuda")]
use leone_cuda::CudaBackend;
use leone_gguf::Gguf;
#[cfg(feature = "metal")]
use leone_metal::MetalBackend;
use leone_receipt::{sha256_bytes, sha256_file};
use std::error::Error;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

const DEFAULT_WINDOW_TOKENS: usize = 512;

#[derive(Debug, Clone, Copy)]
enum BackendChoice {
    Cuda,
    Cpu,
    Metal,
    CpuQ8_1,
}

impl From<NativeBackendChoice> for BackendChoice {
    fn from(backend: NativeBackendChoice) -> Self {
        match backend {
            NativeBackendChoice::Cuda => Self::Cuda,
            NativeBackendChoice::Cpu => Self::Cpu,
            NativeBackendChoice::Metal => Self::Metal,
        }
    }
}

#[derive(Debug)]
enum TokenSource {
    Corpus { path: PathBuf, limit: usize },
    Binary(PathBuf),
}

#[derive(Debug, Clone, Copy)]
enum PositionScope {
    All,
    First(usize),
}

#[derive(Debug)]
struct EvalArgs {
    model: PathBuf,
    source: TokenSource,
    tokens_out: Option<PathBuf>,
    logits: Option<PathBuf>,
    metadata: Option<PathBuf>,
    backend: BackendChoice,
    window_tokens: usize,
    positions: PositionScope,
    prefill_chunk: Option<usize>,
}

pub(crate) fn run(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let arguments = parse(arguments)?;
    if arguments.logits.is_some() {
        validate_backend_for_logits(arguments.backend)?;
    }
    validate_metadata_output(&arguments.metadata)?;
    let tokens = load_tokens(&arguments)?;
    if let Some(path) = &arguments.tokens_out {
        write_token_output(path, &tokens)?;
    }
    if let Some(path) = &arguments.logits {
        dump_logits_for_backend(&arguments, &tokens, path)?;
    }
    Ok(())
}

fn validate_metadata_output(path: &Option<PathBuf>) -> Result<(), io::Error> {
    let Some(path) = path else {
        return Ok(());
    };
    if fs::symlink_metadata(path).is_ok() {
        return Err(invalid("eval --metadata refuses an existing path"));
    }
    if !path.parent().is_some_and(Path::exists) {
        return Err(invalid("eval --metadata parent is missing"));
    }
    Ok(())
}

fn validate_backend_for_logits(backend: BackendChoice) -> Result<(), io::Error> {
    match backend {
        BackendChoice::Cpu | BackendChoice::CpuQ8_1 => Ok(()),
        BackendChoice::Cuda => crate::backend_choice::validate_compiled(NativeBackendChoice::Cuda),
        BackendChoice::Metal => {
            crate::backend_choice::validate_compiled(NativeBackendChoice::Metal)
        }
    }
}

fn load_tokens(arguments: &EvalArgs) -> Result<Vec<u32>, Box<dyn Error>> {
    let mut tokens = match &arguments.source {
        TokenSource::Corpus { path, limit } => tokenize(&arguments.model, path, *limit)?,
        TokenSource::Binary(path) => read_eval_tokens(path)?,
    };
    apply_position_limit(&mut tokens, arguments.positions)?;
    Ok(tokens)
}

fn apply_position_limit(tokens: &mut Vec<u32>, scope: PositionScope) -> Result<(), io::Error> {
    let PositionScope::First(positions) = scope else {
        return Ok(());
    };
    let required = positions
        .checked_add(1)
        .ok_or_else(|| invalid("position limit overflowed"))?;
    if tokens.len() < required {
        return Err(invalid(format!(
            "position limit {positions} needs {required} tokens, but the file has {}",
            tokens.len()
        )));
    }
    tokens.truncate(required);
    Ok(())
}

fn write_token_output(path: &Path, tokens: &[u32]) -> Result<(), io::Error> {
    write_tokens(path, tokens)?;
    println!("tokens: {} ({})", path.display(), tokens.len());
    Ok(())
}

fn dump_logits_for_backend(
    arguments: &EvalArgs,
    tokens: &[u32],
    path: &Path,
) -> Result<(), Box<dyn Error>> {
    match arguments.backend {
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda => dump_cuda_logits(arguments, tokens, path),
        #[cfg(not(feature = "cuda"))]
        BackendChoice::Cuda => {
            crate::backend_choice::validate_compiled(NativeBackendChoice::Cuda).map_err(Into::into)
        }
        #[cfg(feature = "metal")]
        BackendChoice::Metal => dump_metal_logits(arguments, tokens, path),
        #[cfg(not(feature = "metal"))]
        BackendChoice::Metal => {
            crate::backend_choice::validate_compiled(NativeBackendChoice::Metal).map_err(Into::into)
        }
        BackendChoice::Cpu => dump_cpu_logits(arguments, tokens, path, false),
        BackendChoice::CpuQ8_1 => dump_cpu_logits(arguments, tokens, path, true),
    }
}

#[cfg(feature = "cuda")]
fn dump_cuda_logits(
    arguments: &EvalArgs,
    tokens: &[u32],
    path: &Path,
) -> Result<(), Box<dyn Error>> {
    let backend = CudaBackend::new(0)?;
    let info = backend.device_info()?;
    dump_logits(backend, arguments, tokens, path, cuda_execution(&info))
}

#[cfg(feature = "metal")]
fn dump_metal_logits(
    arguments: &EvalArgs,
    tokens: &[u32],
    path: &Path,
) -> Result<(), Box<dyn Error>> {
    let backend = MetalBackend::new()?;
    let device = backend.device_info();
    let metadata = backend.device_metadata()?;
    dump_logits(
        backend,
        arguments,
        tokens,
        path,
        metal_execution(&device, &metadata),
    )
}

fn dump_cpu_logits(
    arguments: &EvalArgs,
    tokens: &[u32],
    path: &Path,
    q8_1_activations: bool,
) -> Result<(), Box<dyn Error>> {
    if q8_1_activations {
        return dump_logits(
            CpuBackend::with_q8_1_activations(),
            arguments,
            tokens,
            path,
            cpu_execution(arguments),
        );
    }
    dump_logits(
        CpuBackend::new(),
        arguments,
        tokens,
        path,
        cpu_execution(arguments),
    )
}

#[derive(Debug, Clone)]
struct EvalExecution {
    device: &'static str,
    backend: &'static str,
    backend_registry: &'static str,
    device_type: &'static str,
    device_name: String,
    device_description: String,
}

fn cpu_execution(arguments: &EvalArgs) -> EvalExecution {
    let backend = match arguments.backend {
        BackendChoice::CpuQ8_1 => "cpu-q8_1",
        _ => "cpu",
    };
    EvalExecution {
        device: "cpu",
        backend,
        backend_registry: "CPU",
        device_type: "cpu",
        device_name: "host-cpu".to_owned(),
        device_description: "scalar CPU backend".to_owned(),
    }
}

#[cfg(feature = "cuda")]
fn cuda_execution(info: &leone_cuda::CudaDeviceInfo) -> EvalExecution {
    EvalExecution {
        device: "cuda",
        backend: "cuda",
        backend_registry: "CUDA",
        device_type: "gpu",
        device_name: info.name.clone(),
        device_description: format!(
            "SM {}{} with {} bytes, driver {}, runtime {}",
            info.compute_major,
            info.compute_minor,
            info.total_global_mem,
            info.driver_version,
            info.runtime_version
        ),
    }
}

#[cfg(feature = "metal")]
fn metal_execution(
    device: &leone_metal::MetalDeviceInfo,
    metadata: &leone_metal::MetalDeviceMetadata,
) -> EvalExecution {
    EvalExecution {
        device: "metal",
        backend: "metal",
        backend_registry: "metal",
        device_type: "gpu",
        device_name: metadata.device_name.clone(),
        device_description: format!(
            "{} {}, max buffer {}, recommended working set {}, fast math {}",
            metadata.architecture_name,
            metadata.os_version,
            device.max_buffer_length,
            device.recommended_working_set,
            metadata.fast_math_enabled
        ),
    }
}

fn parse(arguments: &[String]) -> io::Result<EvalArgs> {
    let mut parsed = EvalBuilder::default();
    parse_flags("eval", arguments, |flags| parsed.parse(flags))?;
    let source = eval_source(parsed.corpus, parsed.tokens, parsed.token_limit)?;
    validate_eval_outputs(&parsed.tokens_out, &parsed.logits, &parsed.metadata)?;
    validate_eval_position(
        &source,
        parsed.position_limit,
        &parsed.metadata,
        &parsed.tokens_out,
    )?;
    validate_eval_input_output_paths(&source, &parsed.tokens_out)?;
    Ok(EvalArgs {
        model: parsed
            .model
            .ok_or_else(|| invalid("eval requires -m <gguf>"))?,
        source,
        tokens_out: parsed.tokens_out,
        logits: parsed.logits,
        metadata: parsed.metadata,
        backend: parsed.backend.unwrap_or_else(|| default_backend().into()),
        window_tokens: parsed.window_tokens.unwrap_or(DEFAULT_WINDOW_TOKENS),
        positions: parsed
            .position_limit
            .map_or(PositionScope::All, PositionScope::First),
        prefill_chunk: parsed.prefill_chunk,
    })
}

#[derive(Default)]
struct EvalBuilder {
    model: Option<PathBuf>,
    corpus: Option<PathBuf>,
    tokens: Option<PathBuf>,
    token_limit: Option<usize>,
    tokens_out: Option<PathBuf>,
    logits: Option<PathBuf>,
    metadata: Option<PathBuf>,
    backend: Option<BackendChoice>,
    window_tokens: Option<usize>,
    position_limit: Option<usize>,
    prefill_chunk: Option<usize>,
}

impl EvalBuilder {
    fn parse(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        let target = match flags.name() {
            "-m" | "--model" => &mut self.model,
            "--corpus" => &mut self.corpus,
            "--tokens" => &mut self.tokens,
            "--tokens-out" => &mut self.tokens_out,
            "--logits" => &mut self.logits,
            "--metadata" => &mut self.metadata,
            _ => return self.parse_settings(flags),
        };
        *target = Some(flags.value()?.into());
        Ok(true)
    }

    fn parse_settings(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        let (target, name) = match flags.name() {
            "--token-limit" => (&mut self.token_limit, "token limit"),
            "--window" => (&mut self.window_tokens, "window"),
            "--position-limit" => (&mut self.position_limit, "position limit"),
            "--prefill-chunk" => (&mut self.prefill_chunk, "prefill chunk"),
            "--backend" => {
                self.backend = Some(eval_backend(flags)?);
                return Ok(true);
            }
            _ => return Ok(false),
        };
        *target = Some(parse_positive(flags.value()?, name)?);
        Ok(true)
    }
}

fn eval_backend(flags: &mut FlagCursor<'_>) -> io::Result<BackendChoice> {
    let value = flags.value()?;
    if value == "cpu-q8_1" {
        Ok(BackendChoice::CpuQ8_1)
    } else {
        parse_native_backend(value).map(BackendChoice::from)
    }
}

fn eval_source(
    corpus: Option<PathBuf>,
    tokens: Option<PathBuf>,
    token_limit: Option<usize>,
) -> Result<TokenSource, io::Error> {
    match (corpus, tokens, token_limit) {
        (Some(path), None, Some(limit)) => Ok(TokenSource::Corpus { path, limit }),
        (Some(_), None, None) => Err(invalid("eval --corpus requires --token-limit")),
        (None, Some(path), None) => Ok(TokenSource::Binary(path)),
        (None, Some(_), Some(_)) => Err(invalid("eval --token-limit is only valid with --corpus")),
        (Some(_), Some(_), _) => Err(invalid(
            "eval accepts either --corpus or --tokens, not both",
        )),
        (None, None, _) => Err(invalid("eval requires --corpus or --tokens")),
    }
}

fn validate_eval_outputs(
    tokens_out: &Option<PathBuf>,
    logits: &Option<PathBuf>,
    metadata: &Option<PathBuf>,
) -> Result<(), io::Error> {
    if tokens_out.is_none() && logits.is_none() && metadata.is_none() {
        return Err(invalid(
            "eval requires --tokens-out, --logits, or --metadata",
        ));
    }
    if metadata.is_some() && logits.is_none() {
        return Err(invalid("eval --metadata requires --logits"));
    }
    validate_eval_output_paths(tokens_out, logits, metadata)
}

fn validate_eval_output_paths(
    tokens_out: &Option<PathBuf>,
    logits: &Option<PathBuf>,
    metadata: &Option<PathBuf>,
) -> Result<(), io::Error> {
    let pairs = [
        (
            tokens_out,
            logits,
            "eval --tokens-out must differ from --logits",
        ),
        (
            metadata,
            logits,
            "eval --metadata must differ from --logits",
        ),
        (
            metadata,
            tokens_out,
            "eval --metadata must differ from --tokens-out",
        ),
    ];
    for (first, second, message) in pairs {
        if let (Some(first), Some(second)) = (first, second) {
            if first == second {
                return Err(invalid(message));
            }
        }
    }
    Ok(())
}

fn validate_eval_position(
    source: &TokenSource,
    position_limit: Option<usize>,
    metadata: &Option<PathBuf>,
    tokens_out: &Option<PathBuf>,
) -> Result<(), io::Error> {
    if matches!(source, TokenSource::Corpus { .. }) && position_limit.is_some() {
        return Err(invalid(
            "eval --position-limit is only valid with a binary token input",
        ));
    }
    if metadata.is_some() && position_limit.is_some() && tokens_out.is_none() {
        return Err(invalid(
            "eval --metadata with --position-limit requires --tokens-out",
        ));
    }
    Ok(())
}

fn validate_eval_input_output_paths(
    source: &TokenSource,
    tokens_out: &Option<PathBuf>,
) -> Result<(), io::Error> {
    if let (TokenSource::Binary(source), Some(output)) = (source, tokens_out) {
        if source == output {
            return Err(invalid("eval --tokens-out must differ from --tokens"));
        }
    }
    Ok(())
}

fn tokenize(model: &Path, corpus: &Path, limit: usize) -> Result<Vec<u32>, Box<dyn Error>> {
    let gguf = Gguf::open(model)?;
    let tokenizer = Tokenizer::from_metadata(gguf.metadata())?;
    let encoded = tokenizer.encode(&fs::read_to_string(corpus)?)?;
    if encoded.len() < limit {
        return Err(invalid(format!(
            "corpus produced {} tokens, fewer than the required {limit}",
            encoded.len()
        ))
        .into());
    }
    Ok(encoded.into_iter().take(limit).collect())
}

fn dump_logits<B: Backend>(
    backend: B,
    arguments: &EvalArgs,
    tokens: &[u32],
    path: &Path,
    execution: EvalExecution,
) -> Result<(), Box<dyn Error>> {
    let mut runtime = Runtime::load(backend, &arguments.model)?;
    let mut output = BufWriter::new(File::create(path)?);
    let token_count = tokens.len();
    let mut write_row = |position: usize, logits: &[f32]| {
        write_logit_row(&mut output, position, token_count, logits)
    };
    let scored = evaluate_logits(&mut runtime, arguments, tokens, &mut write_row)?;
    output.flush()?;
    if let Some(metadata) = &arguments.metadata {
        write_eval_metadata(
            arguments,
            tokens,
            path,
            scored,
            runtime.model().config(),
            execution,
            metadata,
        )?;
    }
    println!(
        "logits: {} ({scored} positions, vocab {})",
        path.display(),
        runtime.model().config().vocab_size
    );
    Ok(())
}

fn write_eval_metadata(
    arguments: &EvalArgs,
    tokens: &[u32],
    logits_path: &Path,
    rows: usize,
    model: &leone::ModelConfig,
    execution: EvalExecution,
    metadata_path: &Path,
) -> Result<(), Box<dyn Error>> {
    let body = eval_metadata_body(arguments, tokens, logits_path, rows, model, execution)?;
    fs::write(metadata_path, serde_json::to_vec_pretty(&body)?)?;
    Ok(())
}

fn eval_metadata_body(
    arguments: &EvalArgs,
    tokens: &[u32],
    logits_path: &Path,
    rows: usize,
    model: &leone::ModelConfig,
    execution: EvalExecution,
) -> Result<serde_json::Value, Box<dyn Error>> {
    let build_info = crate::build_info::value();
    let source_commit = build_info["source_commit"]
        .as_str()
        .ok_or_else(|| invalid("build info source commit is missing"))?;
    let executable_path = std::env::current_exe()?;
    let executable_name = stable_file_name(&executable_path, "executable")?;
    let model_path = stable_file_name(&arguments.model, "model")?;
    let logits_name = stable_file_name(logits_path, "logits")?;
    let token_record = token_record(arguments, tokens)?;
    let prefill = metadata_prefill(arguments.prefill_chunk);
    let body = serde_json::json!({
        "schema_version": "leone.native-eval.v1",
        "source_commit": source_commit,
        "executable": {
            "name": executable_name,
            "sha256": sha256_file(&executable_path)?,
            "build_info": build_info,
        },
        "model": {
            "path": model_path,
            "sha256": sha256_file(&arguments.model)?,
            "architecture": model.architecture.name(),
            "vocab_size": model.vocab_size,
        },
        "input": {
            "tokens": token_record,
            "window_tokens": arguments.window_tokens,
            "stride_tokens": arguments.window_tokens.saturating_sub(1),
            "rows": rows,
            "vocab_size": model.vocab_size,
        },
        "execution": {
            "engine": "leone",
            "backend": execution.backend,
            "backend_registry": execution.backend_registry,
            "device_type": execution.device_type,
            "device": execution.device,
            "device_name": execution.device_name,
            "device_description": execution.device_description,
            "kv_cache_dtype": "F16",
            "logits_dtype": "f32",
            "prefill": prefill,
        },
        "logits": {
            "path": logits_name,
            "sha256": sha256_file(logits_path)?,
            "bytes": fs::metadata(logits_path)?.len(),
            "encoding": "row-major-f32-le",
        },
    });
    Ok(body)
}

fn metadata_prefill(chunk: Option<usize>) -> serde_json::Value {
    match chunk {
        Some(chunk) => serde_json::json!({"path": "chunked", "chunk_tokens": chunk}),
        None => serde_json::json!({"path": "sequential", "chunk_tokens": null}),
    }
}

fn token_record(arguments: &EvalArgs, tokens: &[u32]) -> Result<serde_json::Value, io::Error> {
    let (path, sha256) = match (&arguments.tokens_out, &arguments.source) {
        (Some(path), _) | (None, TokenSource::Binary(path)) => (
            stable_file_name(path, "tokens")?,
            sha256_file(path).map_err(io::Error::other)?,
        ),
        (None, TokenSource::Corpus { .. }) => (
            "generated.tokens.u32le".to_owned(),
            sha256_bytes(&token_bytes(tokens)),
        ),
    };
    Ok(serde_json::json!({
        "path": path,
        "sha256": sha256,
        "bytes": tokens.len() * 4,
        "count": tokens.len(),
        "encoding": "u32le",
    }))
}

fn token_bytes(tokens: &[u32]) -> Vec<u8> {
    tokens
        .iter()
        .flat_map(|token| token.to_le_bytes())
        .collect()
}

fn stable_file_name(path: &Path, label: &str) -> Result<String, io::Error> {
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .ok_or_else(|| invalid(format!("{label} path has no stable file name")))?;
    if name.is_empty() || name == "." || name == ".." {
        return Err(invalid(format!("{label} path has no stable file name")));
    }
    Ok(name.to_owned())
}

fn evaluate_logits<B: Backend>(
    runtime: &mut Runtime<B>,
    arguments: &EvalArgs,
    tokens: &[u32],
    write_row: &mut impl FnMut(usize, &[f32]) -> Result<(), RuntimeError>,
) -> Result<usize, RuntimeError> {
    match arguments.prefill_chunk {
        Some(chunk) => runtime.evaluate_logits_chunked(
            tokens,
            arguments.window_tokens,
            chunk,
            KvCacheDtype::F16,
            write_row,
        ),
        None => runtime.evaluate_logits(
            tokens,
            arguments.window_tokens,
            KvCacheDtype::F16,
            write_row,
        ),
    }
}

fn write_logit_row(
    output: &mut BufWriter<File>,
    position: usize,
    token_count: usize,
    logits: &[f32],
) -> Result<(), RuntimeError> {
    for logit in logits {
        output
            .write_all(&logit.to_le_bytes())
            .map_err(RuntimeError::logit_callback)?;
    }
    if position.is_multiple_of(128) {
        eprintln!("scored position {position}/{}", token_count - 1);
    }
    Ok(())
}

fn read_eval_tokens(path: &Path) -> Result<Vec<u32>, io::Error> {
    let tokens = read_tokens(path)?;
    if tokens.len() < 2 {
        return Err(invalid("token file must contain at least two tokens"));
    }
    Ok(tokens)
}

fn write_tokens(path: &Path, tokens: &[u32]) -> Result<(), io::Error> {
    let mut output = BufWriter::new(File::create(path)?);
    for token in tokens {
        output.write_all(&token.to_le_bytes())?;
    }
    output.flush()
}

fn parse_positive(value: &str, field: &str) -> Result<usize, io::Error> {
    value
        .parse()
        .ok()
        .filter(|value| *value > 0)
        .ok_or_else(|| invalid(format!("{field} must be a positive integer")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_flags_keep_cpu_q8_and_explicit_limits() {
        let args = crate::cli_args::test_flags(
            "--model model --tokens input --logits output --backend cpu-q8_1 \
            --window 8 --window 4 --position-limit 2 --prefill-chunk 1",
        );
        let parsed = parse(&args).unwrap();
        assert!(matches!(parsed.backend, BackendChoice::CpuQ8_1));
        assert_eq!(parsed.window_tokens, 4);
        assert!(matches!(parsed.positions, PositionScope::First(2)));
        assert_eq!(parsed.prefill_chunk, Some(1));
    }

    #[test]
    fn eval_flags_check_values_then_source_before_model() {
        let error = parse(&["--window", "0", "--window", "1"].map(str::to_owned)).unwrap_err();
        assert_eq!(error.to_string(), "window must be a positive integer");
        let error = parse(&["--corpus", "input"].map(str::to_owned)).unwrap_err();
        assert_eq!(error.to_string(), "eval --corpus requires --token-limit");
    }

    #[test]
    fn corpus_source_requires_an_explicit_limit() {
        let arguments = vec![
            "-m".to_owned(),
            "model.gguf".to_owned(),
            "--corpus".to_owned(),
            "corpus.txt".to_owned(),
            "--tokens-out".to_owned(),
            "tokens.bin".to_owned(),
        ];
        assert!(parse(&arguments).is_err());
    }

    #[test]
    fn token_source_rejects_a_limit() {
        let arguments = vec![
            "-m".to_owned(),
            "model.gguf".to_owned(),
            "--tokens".to_owned(),
            "tokens.bin".to_owned(),
            "--token-limit".to_owned(),
            "64".to_owned(),
            "--logits".to_owned(),
            "logits.f32".to_owned(),
        ];
        assert!(parse(&arguments).is_err());
    }

    #[test]
    fn metadata_requires_the_logits_output() {
        let arguments = vec![
            "-m".to_owned(),
            "model.gguf".to_owned(),
            "--tokens".to_owned(),
            "tokens.bin".to_owned(),
            "--metadata".to_owned(),
            "eval.json".to_owned(),
        ];
        assert!(parse(&arguments).is_err());
    }

    #[test]
    fn metadata_is_parsed_with_logits() {
        let arguments = vec![
            "-m".to_owned(),
            "model.gguf".to_owned(),
            "--tokens".to_owned(),
            "tokens.bin".to_owned(),
            "--logits".to_owned(),
            "logits.f32".to_owned(),
            "--metadata".to_owned(),
            "eval.json".to_owned(),
        ];
        let parsed = parse(&arguments).expect("metadata options parse");
        assert_eq!(parsed.metadata, Some(PathBuf::from("eval.json")));
    }

    #[test]
    fn metadata_rejects_an_output_collision() {
        let arguments = vec![
            "-m".to_owned(),
            "model.gguf".to_owned(),
            "--tokens".to_owned(),
            "tokens.bin".to_owned(),
            "--logits".to_owned(),
            "eval.json".to_owned(),
            "--metadata".to_owned(),
            "eval.json".to_owned(),
        ];
        assert!(parse(&arguments).is_err());
    }

    #[test]
    fn limited_metadata_requires_an_effective_token_artifact() {
        let arguments = [
            "-m",
            "model.gguf",
            "--tokens",
            "source.u32le",
            "--position-limit",
            "1",
            "--logits",
            "logits.f32",
            "--metadata",
            "eval.json",
        ]
        .map(str::to_owned);
        let error = parse(&arguments).expect_err("limited metadata needs emitted tokens");
        assert!(error.to_string().contains("requires --tokens-out"));
    }

    #[test]
    fn limited_metadata_binds_the_emitted_token_artifact() {
        let directory = tempfile::tempdir().expect("temporary directory");
        let source = directory.path().join("source.u32le");
        let output = directory.path().join("effective.u32le");
        write_tokens(&source, &[1, 2, 3]).expect("source tokens");
        write_tokens(&output, &[1, 2]).expect("effective tokens");
        let arguments = EvalArgs {
            model: PathBuf::from("model.gguf"),
            source: TokenSource::Binary(source.clone()),
            tokens_out: Some(output.clone()),
            logits: Some(PathBuf::from("logits.f32")),
            metadata: Some(PathBuf::from("eval.json")),
            backend: BackendChoice::Cpu,
            window_tokens: 512,
            positions: PositionScope::First(1),
            prefill_chunk: None,
        };
        let record = token_record(&arguments, &[1, 2]).expect("effective token record");
        assert_eq!(record["path"], "effective.u32le");
        assert_eq!(record["sha256"], sha256_file(&output).unwrap());
        assert_ne!(record["sha256"], sha256_file(&source).unwrap());
        assert_eq!(record["bytes"], 8);
        assert_eq!(record["count"], 2);
    }

    #[test]
    fn token_output_rejects_the_input_path() {
        let arguments = [
            "-m",
            "model.gguf",
            "--tokens",
            "tokens.u32le",
            "--tokens-out",
            "tokens.u32le",
        ]
        .map(str::to_owned);
        let error = parse(&arguments).expect_err("output must preserve input tokens");
        assert!(error.to_string().contains("must differ from --tokens"));
    }

    #[test]
    fn token_output_rejects_the_logits_path() {
        let arguments = [
            "-m",
            "model.gguf",
            "--tokens",
            "tokens.u32le",
            "--tokens-out",
            "output.bin",
            "--logits",
            "output.bin",
        ]
        .map(str::to_owned);
        let error = parse(&arguments).expect_err("logits must preserve output tokens");
        assert!(error.to_string().contains("must differ from --logits"));
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn logits_reject_an_uncompiled_cuda_backend() {
        assert!(validate_backend_for_logits(BackendChoice::Cuda).is_err());
        assert!(validate_backend_for_logits(BackendChoice::Cpu).is_ok());
    }
}
