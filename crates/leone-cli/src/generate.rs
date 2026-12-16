use super::*;
use leone::{GenerationTermination, OutputConstraint};

#[derive(Debug)]
pub(super) struct GenerateArgs {
    model: PathBuf,
    prompt: String,
    tokens: usize,
    backend: BackendChoice,
    output_constraint: Option<OutputConstraint>,
    profile_decode: bool,
    eager_decode: bool,
    kv_cache_dtype: Option<KvCacheDtype>,
    debug_tokens: Option<PathBuf>,
    debug_logits: Option<PathBuf>,
    sampler: Sampler,
    penalties: Penalties,
    seed: u64,
    speculation: Speculation,
    correctable: bool,
    plan: Option<PathBuf>,
}

pub(super) fn parse_generate(arguments: &[String]) -> io::Result<GenerateArgs> {
    let mut parsed = GenerateFlags::default();
    parse_flags("generate", arguments, |flags| parsed.parse(flags))?;
    parsed.finish()
}

#[derive(Default)]
struct GenerateFlags {
    common: DecodeFlags,
    prompt: Option<String>,
    output_constraint: Option<OutputConstraint>,
    profile_decode: bool,
    debug_tokens: Option<PathBuf>,
    debug_logits: Option<PathBuf>,
    adaptive_draft: bool,
    correctable: bool,
}

impl GenerateFlags {
    fn parse(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        match flags.name() {
            "-p" | "--prompt" => self.prompt = Some(flags.value()?.to_owned()),
            "--debug-tokens" => self.debug_tokens = Some(flags.value()?.into()),
            "--debug-logits" => self.debug_logits = Some(flags.value()?.into()),
            _ => return self.parse_switch(flags),
        }
        Ok(true)
    }

    fn parse_switch(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        match flags.name() {
            "--json-object" => self.output_constraint = Some(OutputConstraint::JsonObject),
            "--profile-decode" => self.profile_decode = true,
            "--adaptive-draft" => self.adaptive_draft = true,
            "--correctable" => self.correctable = true,
            _ => return self.common.parse(flags, SamplingCommand::Generate),
        }
        Ok(true)
    }

    fn validate_modes(&self) -> io::Result<()> {
        let draft_modes = usize::from(self.common.draft.is_some())
            + usize::from(self.adaptive_draft)
            + usize::from(self.correctable);
        if draft_modes > 1 {
            return Err(invalid_data(
                "set only one of --draft, --adaptive-draft, or --correctable",
            ));
        }
        if self.output_constraint.is_some() && draft_modes > 0 {
            return Err(invalid_data(
                "--json-object conflicts with --draft, --adaptive-draft, and --correctable",
            ));
        }
        if self.output_constraint.is_some() && self.common.tokens == Some(0) {
            return Err(invalid_data(
                "--json-object requires a positive token limit",
            ));
        }
        Ok(())
    }

    fn finish(self) -> io::Result<GenerateArgs> {
        self.validate_modes()?;
        let common = self.common;
        Ok(GenerateArgs {
            model: common
                .model
                .ok_or_else(|| invalid_data("generate requires -m <gguf|registry-id>"))?,
            prompt: self
                .prompt
                .ok_or_else(|| invalid_data("generate requires -p <prompt>"))?,
            tokens: common
                .tokens
                .ok_or_else(|| invalid_data("generate requires -n <tokens>"))?,
            backend: common.backend.unwrap_or_else(default_backend),
            output_constraint: self.output_constraint,
            profile_decode: self.profile_decode,
            eager_decode: common.eager_decode,
            kv_cache_dtype: common.kv_cache_dtype,
            debug_tokens: self.debug_tokens,
            debug_logits: self.debug_logits,
            sampler: common.sampling.sampler,
            penalties: common.sampling.penalties,
            seed: common.sampling.seed,
            speculation: build_speculation(common.draft, self.adaptive_draft)?,
            correctable: self.correctable,
            plan: common.plan,
        })
    }
}

pub(super) fn generate_text(arguments: GenerateArgs) -> Result<(), Box<dyn Error>> {
    validate_generation_options(&arguments)?;
    arguments.backend.run(GenerateCommand {
        arguments,
        interrupted: crate::install_interrupt_handler()?,
    })
}

struct GenerateCommand {
    arguments: GenerateArgs,
    interrupted: Arc<AtomicBool>,
}

fn validate_generation_options(arguments: &GenerateArgs) -> Result<(), Box<dyn Error>> {
    if arguments.profile_decode && arguments.backend != BackendChoice::Cuda {
        return Err(invalid_data("generate --profile-decode requires the CUDA backend").into());
    }
    if arguments.plan.is_some() && arguments.backend != BackendChoice::Cuda {
        return Err(invalid_data("--plan requires the CUDA backend").into());
    }
    backend_choice::validate_compiled(arguments.backend)?;
    backend_choice::validate_kv_dtype(
        arguments.backend,
        arguments.kv_cache_dtype.unwrap_or(KvCacheDtype::F16),
    )?;
    Ok(())
}

impl crate::backend_choice::BackendCommand for GenerateCommand {
    fn execute<B: Backend>(self, backend: B) -> Result<(), Box<dyn Error>> {
        let Self {
            arguments,
            interrupted,
        } = self;
        let model = crate::registry::ModelFile::resolve(&arguments.model)?;
        #[cfg(feature = "cuda")]
        let plan = execution_plan::load_optional(
            arguments.plan.as_deref(),
            model.path(),
            backend.name(),
            model.verified_sha256(),
            arguments.kv_cache_dtype,
            arguments.eager_decode,
        )?;
        let mut runtime = Runtime::load(backend, model.path())?;
        let options = generation_options(&runtime, &arguments, |_options| {
            #[cfg(feature = "cuda")]
            if let Some(plan) = plan {
                plan.apply(_options);
            }
        })?;
        run_generation(&mut runtime, &arguments, options, &interrupted)
    }
}

fn generation_options<B: Backend, F: FnOnce(&mut GenerateOptions)>(
    runtime: &Runtime<B>,
    arguments: &GenerateArgs,
    apply_plan: F,
) -> Result<GenerateOptions, Box<dyn Error>> {
    let speculation = generation_speculation(runtime, arguments)?;
    let logit_capture = if arguments.debug_logits.is_some() {
        LogitCapture::Top(NonZeroUsize::new(5).expect("five is nonzero"))
    } else {
        LogitCapture::Disabled
    };
    let mut options = GenerateOptions {
        max_tokens: arguments.tokens,
        prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK_TOKENS,
        logit_capture,
        decode_profile: if arguments.profile_decode {
            DecodeProfileMode::Steps(NonZeroUsize::new(64).expect("64 is nonzero"))
        } else {
            DecodeProfileMode::Disabled
        },
        decode_execution: decode_execution_for_runtime(runtime, arguments.eager_decode),
        kv_cache_dtype: arguments.kv_cache_dtype.unwrap_or(KvCacheDtype::F16),
        sampler: arguments.sampler.clone(),
        penalties: arguments.penalties.clone(),
        seed: arguments.seed,
        speculation,
        mirostat: None,
        output_constraint: arguments.output_constraint,
    };
    apply_plan(&mut options);
    Ok(options)
}

fn generation_speculation<B: Backend>(
    runtime: &Runtime<B>,
    arguments: &GenerateArgs,
) -> Result<Speculation, Box<dyn Error>> {
    if !arguments.correctable {
        return Ok(arguments.speculation);
    }
    Ok(Speculation::Correctable(CorrectableDrafter::new(
        runtime.vocab_size(),
        NonZeroUsize::new(7).expect("seven is nonzero"),
    )?))
}

fn run_generation<B: Backend>(
    runtime: &mut Runtime<B>,
    arguments: &GenerateArgs,
    options: GenerateOptions,
    interrupted: &Arc<AtomicBool>,
) -> Result<(), Box<dyn Error>> {
    let mut stdout = io::stdout().lock();
    let mut json = options
        .output_constraint
        .map(|OutputConstraint::JsonObject| Vec::new());
    let stops = runtime.model().stop_tokens();
    let result = runtime.generate(
        &arguments.prompt,
        options,
        |token| {
            if let Some(bytes) = &mut json {
                if !stops.contains(token.id) {
                    bytes.extend_from_slice(&token.bytes);
                }
                return Ok(());
            }
            stdout
                .write_all(&token.bytes)
                .and_then(|()| stdout.flush())
                .map_err(RuntimeError::token_callback)
        },
        || interrupted.load(Ordering::Relaxed),
    )?;
    report_generation(arguments, &result)?;
    if let Some(bytes) = json {
        return write_json_object(&mut stdout, bytes, result.termination).map_err(Into::into);
    }
    Ok(())
}

fn write_json_object(
    stdout: &mut impl Write,
    mut bytes: Vec<u8>,
    termination: GenerationTermination,
) -> io::Result<()> {
    if termination != GenerationTermination::Completed {
        return Err(invalid_data("JSON generation interrupted"));
    }
    match serde_json::from_slice(&bytes) {
        Ok(serde_json::Value::Object(_)) => {}
        Err(error) if error.is_eof() => {
            return Err(invalid_data(
                "incomplete JSON object at the token limit. Increase -n",
            ));
        }
        _ => return Err(invalid_data("expected one JSON object")),
    }
    bytes.push(b'\n');
    stdout.write_all(&bytes)?;
    stdout.flush()
}

fn report_generation(
    arguments: &GenerateArgs,
    result: &GenerationResult,
) -> Result<(), Box<dyn Error>> {
    if let Some(path) = &arguments.debug_tokens {
        let mut bytes = serde_json::to_vec(&result.tokens)?;
        bytes.push(b'\n');
        fs::write(path, bytes)?;
    }
    if let Some(path) = &arguments.debug_logits {
        write_logits(path, result)?;
    }
    print_generation_footer(result);
    if let Some(profile) = &result.decode_profile {
        print_decode_profile(profile)?;
    }
    Ok(())
}

fn print_decode_profile(profile: &leone::DecodeProfile) -> Result<(), Box<dyn Error>> {
    let steps = profile.steps as f64;
    let gpu = profile.gpu_duration();
    eprintln!();
    eprintln!("decode profile: {} evaluations", profile.steps);
    eprintln!(
        "  {:<16} {:>12} {:>14} {:>9}",
        "operation", "total ms", "us/token", "GPU share"
    );
    for operation in DecodeOp::all() {
        let duration = profile
            .gpu_duration_by_op
            .get(&operation)
            .copied()
            .unwrap_or_default();
        let share = if gpu.is_zero() {
            0.0
        } else {
            duration.as_secs_f64() / gpu.as_secs_f64() * 100.0
        };
        eprintln!(
            "  {:<16} {:>12.3} {:>14.3} {:>8.2}%",
            operation.name(),
            duration.as_secs_f64() * 1_000.0,
            duration.as_secs_f64() * 1_000_000.0 / steps,
            share,
        );
    }
    let host_gap = profile.host_gap();
    eprintln!(
        "  {:<16} {:>12.3} {:>14.3} {:>9}",
        "host gap",
        host_gap.as_secs_f64() * 1_000.0,
        host_gap.as_secs_f64() * 1_000_000.0 / steps,
        "",
    );
    eprintln!(
        "  {:<16} {:>12.3} {:>14.3}",
        "wall",
        profile.wall_duration.as_secs_f64() * 1_000.0,
        profile.wall_duration.as_secs_f64() * 1_000_000.0 / steps,
    );
    eprintln!();
    eprintln!("GEMV weight traffic");
    eprintln!(
        "  {:>6} {:>9} {:>9} {:>7} {:>9} {:>12}",
        "format", "rows", "columns", "calls", "total ms", "weight GB/s"
    );
    for (shape, timing) in &profile.gemv_by_shape {
        let bytes = shape
            .layout()?
            .bytes()
            .checked_mul(timing.calls)
            .ok_or_else(|| invalid_data("profile GEMV bytes overflowed"))?;
        let bandwidth = bytes as f64 / timing.gpu_duration.as_secs_f64() / 1e9;
        eprintln!(
            "  {:>6?} {:>9} {:>9} {:>7} {:>9.3} {:>12.1}",
            shape.format(),
            shape.rows(),
            shape.columns(),
            timing.calls,
            timing.gpu_duration.as_secs_f64() * 1_000.0,
            bandwidth,
        );
    }
    eprintln!();
    eprintln!(
        "kernel launches/token: {:.3}",
        profile.kernel_launches as f64 / steps
    );
    eprintln!("H2D copies/token: {:.3}", profile.h2d_copies as f64 / steps);
    eprintln!("D2H copies/token: {:.3}", profile.d2h_copies as f64 / steps);
    eprintln!(
        "stream synchronizations/token: {:.3}",
        profile.stream_synchronizations as f64 / steps
    );
    Ok(())
}

fn write_logits(path: &Path, result: &GenerationResult) -> Result<(), io::Error> {
    let mut output = String::new();
    for snapshot in &result.logits {
        write!(
            output,
            "position={} sampled={} top=",
            snapshot.input_position, snapshot.sampled_token
        )
        .map_err(|_| invalid_data("failed to format logit output"))?;
        for (index, logit) in snapshot.top.iter().enumerate() {
            if index > 0 {
                output.push(',');
            }
            write!(
                output,
                "{}:{:.9}:0x{:08x}",
                logit.token,
                logit.value,
                logit.value.to_bits()
            )
            .map_err(|_| invalid_data("failed to format logit output"))?;
        }
        output.push('\n');
    }
    fs::write(path, output)
}

fn print_generation_footer(result: &GenerationResult) {
    eprintln!();
    print_rate("decode", result.stats.decode_rate());
    print_rate("prefill", result.stats.prefill_rate());
    eprintln!("tokens emitted: {}", result.stats.emitted_tokens);
    let speculation = result.stats.speculation;
    if speculation.proposed > 0 {
        let accepted = speculation.accepted as f64 / speculation.proposed as f64;
        let decoded = result.stats.emitted_tokens.saturating_sub(1);
        let per_pass = decoded as f64 / result.stats.decode_evaluations as f64;
        eprintln!(
            "speculation: {} of {} proposals accepted over {} rounds ({:.3} accepted, \
             {:.3} tokens per forward pass)",
            speculation.accepted, speculation.proposed, speculation.rounds, accepted, per_pass
        );
        if speculation.verify_passes > 0 {
            eprintln!(
                "verifier: {} positions over {} passes in {:.3} ms",
                speculation.verified_positions,
                speculation.verify_passes,
                result.stats.verify_duration.as_secs_f64() * 1_000.0,
            );
        }
    }
    if speculation.adaptive_plain_rounds != 0 || speculation.adaptive_speculative_rounds != 0 {
        eprintln!(
            "adaptive: {} plain rounds, {} speculative rounds, {} below gate, {} regret-limited, \
             {} suffix proposals, {} recycling proposals, {:.3} ms controller",
            speculation.adaptive_plain_rounds,
            speculation.adaptive_speculative_rounds,
            speculation.adaptive_below_gate_rounds,
            speculation.adaptive_regret_limited_rounds,
            speculation.adaptive_suffix_proposals,
            speculation.adaptive_recycling_proposals,
            speculation.adaptive_controller_duration.as_secs_f64() * 1_000.0,
        );
        eprintln!("adaptive widths: {:?}", speculation.adaptive_width_rounds);
    }
    if speculation.correctable_plain_rounds != 0 || speculation.correctable_speculative_rounds != 0
    {
        let overlap = if speculation.correctable_overlap_proposals == 0 {
            0.0
        } else {
            speculation.correctable_overlap_sum / speculation.correctable_overlap_proposals as f64
        };
        eprintln!(
            "correctable: {} plain rounds, {} speculative rounds, {} below gate, {} regret-limited, \
             {:.6} mean target overlap, {:.3} ms controller",
            speculation.correctable_plain_rounds,
            speculation.correctable_speculative_rounds,
            speculation.correctable_below_gate_rounds,
            speculation.correctable_regret_limited_rounds,
            overlap,
            speculation.correctable_controller_duration.as_secs_f64() * 1_000.0,
        );
        eprintln!(
            "correctable plans [suffix, unigram, bigram, fourgram]: {:?}",
            speculation.correctable_plan_rounds
        );
        eprintln!(
            "correctable widths: {:?}",
            speculation.correctable_width_rounds
        );
    }
    eprintln!("quality: unverified");
}

fn print_rate(label: &str, rate: MeasuredRate) {
    match rate {
        MeasuredRate::TokensPerSecond(value) => eprintln!("{label}: {value:.3} tok/s"),
        MeasuredRate::Unavailable => eprintln!("{label}: unavailable"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_flags_consume_literal_values_and_keep_truncation_order() {
        let args = crate::cli_args::test_flags(
            "-m model -p --kv -n 0 --top-p 0.8 --min-p 0.1 --top-p 0.7",
        );
        let parsed = parse_generate(&args).unwrap();
        assert_eq!(parsed.prompt, "--kv");
        assert_eq!(parsed.tokens, 0);
        assert_eq!(parsed.kv_cache_dtype, None);
        use leone::Truncation::{MinP, TopP};
        assert_eq!(
            parsed.sampler.truncations,
            [TopP(0.8), MinP(0.1), TopP(0.7)]
        );
    }

    #[test]
    fn generate_flags_distinguish_unknown_and_missing_values() {
        for (flag, message) in [
            ("--no-draft", "generate argument is invalid: --no-draft"),
            ("--debug-logits", "command flag is missing its value"),
        ] {
            let error = parse_generate(&[flag.to_owned()]).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert_eq!(error.to_string(), message);
        }
    }

    #[test]
    fn generate_preserves_explicit_plan_flags() {
        let mut arguments = ["-m", "model.gguf", "-p", "prompt", "-n", "1"]
            .map(str::to_owned)
            .to_vec();
        let defaults = parse_generate(&arguments).expect("generate arguments");
        assert_eq!(defaults.kv_cache_dtype, None);
        assert!(!defaults.eager_decode);

        arguments.extend(["--kv", "f16", "--eager-decode"].map(str::to_owned));
        let explicit = parse_generate(&arguments).expect("generate arguments with plan flags");
        assert_eq!(explicit.kv_cache_dtype, Some(KvCacheDtype::F16));
        assert!(explicit.eager_decode);
    }

    #[test]
    fn json_object_rejects_zero_tokens_and_draft_modes_before_load() {
        let zero = crate::cli_args::test_flags("-m model -p prompt -n 0 --json-object");
        assert!(parse_generate(&zero).is_err());
        for draft in ["--draft 2", "--adaptive-draft", "--correctable"] {
            let args = crate::cli_args::test_flags(&format!(
                "-m model -p prompt -n 8 --json-object {draft}"
            ));
            let error = parse_generate(&args).unwrap_err();
            assert!(error.to_string().contains("--json-object conflicts"));
        }
    }

    #[test]
    fn json_object_withholds_invalid_or_interrupted_output() {
        use GenerationTermination::{Cancelled, Completed, Stopped};
        for (text, termination) in [
            ("null", Completed),
            ("[]", Completed),
            ("{}{}", Completed),
            ("{}", Cancelled),
            ("{}", Stopped),
        ] {
            let mut output = Vec::new();
            assert!(write_json_object(&mut output, text.into(), termination).is_err());
            assert!(output.is_empty());
        }
    }

    #[test]
    fn generate_rejects_combined_draft_modes() {
        let arguments = ["--draft", "2", "--adaptive-draft"].map(str::to_owned);
        assert_eq!(
            parse_generate(&arguments).unwrap_err().to_string(),
            "set only one of --draft, --adaptive-draft, or --correctable"
        );
    }

    #[test]
    #[cfg(any(not(feature = "cuda"), not(feature = "metal")))]
    fn generation_preflight_rejects_an_uncompiled_backend() {
        let missing_backend = if cfg!(feature = "cuda") {
            "metal"
        } else {
            "cuda"
        };
        let arguments = [
            "-m",
            "model.gguf",
            "-p",
            "prompt",
            "-n",
            "1",
            "--backend",
            missing_backend,
        ]
        .map(str::to_owned);
        let parsed = parse_generate(&arguments).expect("valid generation arguments");
        let error = validate_generation_options(&parsed).expect_err("uncompiled backend");
        assert!(error.to_string().contains(&format!(
            "the {missing_backend} backend is unavailable in this build"
        )));
    }
}
