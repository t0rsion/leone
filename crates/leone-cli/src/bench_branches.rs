mod args;
mod decode;
#[cfg(test)]
pub(crate) mod fixture;
mod single_stream;
use single_stream::SingleStreamPath;

use crate::backend_choice::{validate_compiled, BackendChoice};
use crate::bench_table::{percentiles, BenchHeader};
use crate::cli_args::invalid_input;
use args::Arguments;
use decode::{Arm, Equivalence};
use leone::{Backend, CpuBackend, GenerationSession, PrefillProgress, Runtime};
use std::error::Error;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const SUFFIX: &str = "Continue.";

pub(super) const HELP: &str = "Usage: leone bench branches -m <gguf> [options]
Measure decode from a resident shared prefix and N2 branch equivalence.
  --backend cuda|cpu|metal     Build default backend
  --context <tokens>           Repeatable; default 8192, 32768, 131072
  --branches <n>               Default 5, minimum 2
  --decode-tokens <n>          Default 1024 per branch; EOS ignored
  --repetitions <n>            Default 5
  --kv f16|f32|q8              Default f16
  --prefill-chunk <n>          Runtime default
  --single-stream-path <name>  run-call (default), step-calls, batch-width-one
  --eager-decode               Disable decode graph replay
  --corpus <path>              Default corpus/quality-long-v3.txt
";

pub(crate) fn run(arguments: &[String]) -> Result<()> {
    let args = args::parse(arguments)?;
    validate_compiled(args.backend)?;
    match args.backend {
        BackendChoice::Cpu => execute(CpuBackend::new(), crate::bench_table::cpu_hardware()?, args),
        #[cfg(feature = "cuda")]
        BackendChoice::Cuda => execute_cuda(args),
        #[cfg(feature = "metal")]
        BackendChoice::Metal => execute_metal(args),
        #[allow(unreachable_patterns)]
        _ => Err(invalid_input("requested backend is unavailable").into()),
    }
}

#[cfg(feature = "cuda")]
fn execute_cuda(args: Arguments) -> Result<()> {
    let backend = leone_cuda::CudaBackend::new(0)?;
    let hardware = crate::bench_table::cuda_hardware(&backend)?;
    execute(backend, hardware, args)
}

#[cfg(feature = "metal")]
fn execute_metal(args: Arguments) -> Result<()> {
    let backend = leone_metal::MetalBackend::new()?;
    let hardware = crate::bench_table::metal_hardware(&backend)?;
    execute(backend, hardware, args)
}

struct Prefix {
    corpus: Vec<u32>,
    suffix: Vec<u32>,
}

impl Prefix {
    fn load<B: Backend>(runtime: &Runtime<B>, args: &Arguments) -> Result<Self> {
        let text = std::fs::read_to_string(&args.corpus)?;
        let tokenizer = runtime.model().tokenizer();
        Ok(Self {
            corpus: tokenizer.encode(&text)?,
            suffix: tokenizer.encode(SUFFIX)?,
        })
    }

    fn tokens(&self, context: usize) -> Result<Vec<u32>> {
        construct_prefix(&self.corpus, &self.suffix, context)
    }
}

fn construct_prefix(corpus: &[u32], suffix: &[u32], context: usize) -> Result<Vec<u32>> {
    if corpus.is_empty() || suffix.is_empty() || context < suffix.len() {
        return Err(invalid_input("prefix requires corpus tokens and room for the suffix").into());
    }
    let mut tokens: Vec<_> = corpus
        .iter()
        .copied()
        .cycle()
        .take(context - suffix.len())
        .collect();
    tokens.extend_from_slice(suffix);
    Ok(tokens)
}

fn execute<B: Backend>(backend: B, hardware: String, args: Arguments) -> Result<()> {
    let model_sha256 = leone_receipt::sha256_file(&args.model)?;
    let mut runtime = Runtime::load(backend, &args.model)?;
    let prefix = Prefix::load(&runtime, &args)?;
    BenchHeader {
        model_sha256,
        hardware,
    }
    .print();
    println!(
        "single stream: {}, repetitions: {}",
        args.single_stream_path.name(),
        args.repetitions
    );
    let mut mismatched = false;
    for &context in &args.contexts {
        let result = measure_context(&mut runtime, &args, &prefix.tokens(context)?)?;
        print_context(&result, &args)?;
        mismatched |= result.equivalence.first_mismatch.is_some();
    }
    if mismatched {
        return Err(invalid_input("N2 branch equivalence failed").into());
    }
    Ok(())
}

/// Decode step counts summed over repetitions. A serial step decodes each branch alone.
#[derive(Debug, Default, PartialEq)]
struct DecodeSteps {
    one_branch_serial: u64,
    branches_batched: u64,
    branches_serial: u64,
}

/// Wall-time samples in milliseconds and the N2 result for one context.
struct ContextResult {
    context_tokens: usize,
    one_branch_ms: Vec<f64>,
    branches_ms: Vec<f64>,
    cold_prefill_ms: f64,
    warm_prefill_ms: Vec<f64>,
    tokens_emitted: u64,
    decode_steps: DecodeSteps,
    equivalence: Equivalence,
}

fn measure_context<B: Backend>(
    runtime: &mut Runtime<B>,
    args: &Arguments,
    tokens: &[u32],
) -> Result<ContextResult> {
    let (parent, cold_prefill_ms, warm_prefill_ms) = measure_prefills(runtime, args, tokens)?;
    let mut result = ContextResult {
        context_tokens: tokens.len(),
        one_branch_ms: Vec::new(),
        branches_ms: Vec::new(),
        cold_prefill_ms,
        warm_prefill_ms,
        tokens_emitted: 0,
        decode_steps: DecodeSteps::default(),
        equivalence: Equivalence::default(),
    };
    let mut timed_tokens: Vec<Vec<u32>> = Vec::new();
    for _ in 0..args.repetitions {
        let single = decode::timed(
            runtime,
            &parent,
            tokens,
            args,
            Arm::Single(args.single_stream_path),
        )?;
        let branches = decode::timed(runtime, &parent, tokens, args, Arm::Group)?;
        decode::check_tokens(0, &single.tokens[0], branches.tokens[0].iter().copied())?;
        for (index, previous) in timed_tokens.iter().enumerate() {
            decode::check_tokens(index, &branches.tokens[index], previous.iter().copied())?;
        }
        timed_tokens = branches.tokens;
        result.tokens_emitted += single.tokens[0].len() as u64
            + timed_tokens.iter().map(|t| t.len() as u64).sum::<u64>();
        result.decode_steps.one_branch_serial += single.serial_steps;
        result.decode_steps.branches_batched += branches.batched_steps;
        result.decode_steps.branches_serial += branches.serial_steps;
        result.one_branch_ms.push(single.ms);
        result.branches_ms.push(branches.ms);
    }
    result.equivalence = decode::equivalence(runtime, &parent, tokens, args, &timed_tokens)?;
    Ok(result)
}

fn measure_prefills<B: Backend>(
    runtime: &mut Runtime<B>,
    args: &Arguments,
    tokens: &[u32],
) -> Result<(GenerationSession<B>, f64, Vec<f64>)> {
    let (mut parent, cold) = prefill(runtime, args, tokens)?;
    let mut warm = Vec::new();
    for _ in 0..args.repetitions {
        drop(parent);
        let (session, elapsed) = prefill(runtime, args, tokens)?;
        parent = session;
        warm.push(elapsed);
    }
    Ok((parent, cold, warm))
}

fn prefill<B: Backend>(
    runtime: &mut Runtime<B>,
    args: &Arguments,
    tokens: &[u32],
) -> Result<(GenerationSession<B>, f64)> {
    let mut session = GenerationSession::new();
    let mut options = args.options(runtime, 0);
    options.max_tokens = args.decode_tokens.get();
    runtime.synchronize()?;
    let start = Instant::now();
    let pending = runtime.begin_prefill(&mut session, tokens, options)?;
    finish_prefill(runtime, &mut session, pending, args.prefill_chunk)?;
    runtime.synchronize()?;
    Ok((session, start.elapsed().as_secs_f64() * 1000.0))
}

fn finish_prefill<B: Backend>(
    runtime: &mut Runtime<B>,
    session: &mut GenerationSession<B>,
    mut pending: leone::PendingPrefill<B>,
    chunk: std::num::NonZeroUsize,
) -> Result<()> {
    loop {
        match runtime.advance_prefill(pending, chunk, || false)? {
            PrefillProgress::Pending(next) => pending = next,
            PrefillProgress::Ready(ready) => {
                runtime.finish_prefill(ready, session)?;
                return Ok(());
            }
            PrefillProgress::Cancelled(_) => return Err(invalid_input("prefill cancelled").into()),
        }
    }
}

fn print_context(result: &ContextResult, args: &Arguments) -> Result<()> {
    let one = percentiles(&result.one_branch_ms)?.median;
    let many = percentiles(&result.branches_ms)?.median;
    let warm = percentiles(&result.warm_prefill_ms)?.median;
    let steps = &result.decode_steps;
    let n2 = &result.equivalence;
    println!(
        "context {}: one {one:.3} ms, N {many:.3} ms, ratio {:.3}, cold prefill {:.3} ms, warm prefill {warm:.3} ms, tokens emitted {}, N steps {} batched {} serial, quality: N2 {}/{} rows ({} branches x {} steps)",
        result.context_tokens,
        many / one,
        result.cold_prefill_ms,
        result.tokens_emitted,
        steps.branches_batched,
        steps.branches_serial,
        n2.compared_rows - n2.mismatching_rows,
        n2.compared_rows,
        args.branches,
        args.decode_tokens,
    );
    if let Some((branch, step)) = n2.first_mismatch {
        println!(
            "quality: N2 mismatch at branch {branch} step {step}, {} token mismatches",
            n2.token_mismatches
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use leone_receipt::sha256_bytes;

    fn arguments(extra: &[&str]) -> Vec<String> {
        ["-m", "fixture.gguf"]
            .into_iter()
            .chain(extra.iter().copied())
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn prefix_length_suffix_and_hash() {
        let prefix = construct_prefix(&[1, 2, 3], &[7, 8], 7).unwrap();
        assert_eq!(prefix, [1, 2, 3, 1, 2, 7, 8]);
        let bytes: Vec<_> = prefix
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        assert_eq!(leone::token_stream_sha256(&prefix), sha256_bytes(&bytes));
        assert_eq!(prefix, construct_prefix(&[1, 2, 3], &[7, 8], 7).unwrap());
        assert!(construct_prefix(&[], &[1], 4).is_err());
        assert!(construct_prefix(&[1], &[2, 3], 1).is_err());
    }

    #[test]
    fn argument_defaults_and_repeated_contexts() {
        let defaults = args::parse(&arguments(&[])).unwrap();
        assert_eq!(defaults.contexts, [8192, 32768, 131072]);
        assert_eq!(
            (
                defaults.branches,
                defaults.decode_tokens.get(),
                defaults.repetitions
            ),
            (5, 1024, 5)
        );
        assert_eq!(defaults.kv, leone::KvCacheDtype::F16);
        assert_eq!(defaults.single_stream_path, SingleStreamPath::RunCall);
        assert!(!defaults.eager_decode);
        let parsed = args::parse(&arguments(&["--context", "64", "--context", "32"])).unwrap();
        assert_eq!(parsed.contexts, [32, 64]);
    }

    #[test]
    fn eager_decode_switch_accepts_no_value() {
        let parsed = args::parse(&arguments(&["--eager-decode", "--context", "32"])).unwrap();
        assert!(parsed.eager_decode);
        assert_eq!(parsed.contexts, [32]);
    }

    #[test]
    fn single_stream_path_flag_accepts_known_names_only() {
        for path in SingleStreamPath::ALL {
            let args = args::parse(&arguments(&["--single-stream-path", path.name()])).unwrap();
            assert_eq!(args.single_stream_path, path);
        }
        assert!(args::parse(&arguments(&["--single-stream-path", "unknown"])).is_err());
    }

    #[test]
    fn argument_rejections() {
        for flag in [
            "--context",
            "--branches",
            "--decode-tokens",
            "--repetitions",
            "--prefill-chunk",
        ] {
            assert!(args::parse(&arguments(&[flag, "0"])).is_err());
        }
        assert!(args::parse(&arguments(&["--branches", "1"])).is_err());
        assert!(args::parse(&arguments(&["--context", "32", "--context", "32"])).is_err());
        assert!(args::parse(&arguments(&["--context"])).is_err());
        assert!(args::parse(&arguments(&["--backend", "other"])).is_err());
        assert!(args::parse(&arguments(&["--unknown", "1"])).is_err());
    }

    #[test]
    fn batch_limit_one_selects_serial() {
        assert!(!decode::shared_step(3, 1, true));
        assert!(!decode::shared_step(3, 4, false));
        assert!(decode::shared_step(3, 4, true));
        assert!(!decode::shared_step(1, 4, true));
    }

    #[test]
    fn cpu_harness_reports_equal_branches_and_token_counts() {
        let temp = tempfile::tempdir().unwrap();
        let model = temp.path().join("fixture.gguf");
        fixture::write_model(&model);
        let corpus = temp.path().join("corpus.txt");
        std::fs::write(&corpus, "A small corpus.").unwrap();
        let argv = [
            "-m",
            model.to_str().unwrap(),
            "--backend",
            "cpu",
            "--context",
            "32",
            "--branches",
            "3",
            "--decode-tokens",
            "4",
            "--repetitions",
            "2",
            "--corpus",
            corpus.to_str().unwrap(),
        ];
        let args = args::parse(&argv.map(str::to_owned)).unwrap();
        let mut runtime = Runtime::load(CpuBackend::new(), &args.model).unwrap();
        let tokens = Prefix::load(&runtime, &args).unwrap().tokens(32).unwrap();
        let result = measure_context(&mut runtime, &args, &tokens).unwrap();
        assert_serial_decode_steps(&result, 4, 2);
        assert_eq!(result.tokens_emitted, (1 + 3) * 4 * 2);
        assert_eq!(result.warm_prefill_ms.len(), 2);
        assert!(result.cold_prefill_ms > 0.0);
        assert_eq!(
            result.equivalence,
            Equivalence {
                compared_rows: 3 * 4,
                ..Equivalence::default()
            }
        );
        execute(CpuBackend::new(), "fixture CPU".to_owned(), args).unwrap();
    }

    #[test]
    fn cpu_dense_counts_first_emission_and_oversized_branches() {
        let model = tempfile::NamedTempFile::new().unwrap();
        fixture::write_model(model.path());
        assert_cpu_context_counts(model.path());
    }

    #[test]
    fn cpu_hybrid_counts_first_emission_and_oversized_branches() {
        let model = crate::logit_digest::fixture::hybrid_model(None);
        assert_cpu_context_counts(model.path());
    }

    fn assert_cpu_context_counts(model: &std::path::Path) {
        let mut runtime = Runtime::load(CpuBackend::new(), model).unwrap();
        let mut args =
            args::parse(&arguments(&["--backend", "cpu", "--repetitions", "2"])).unwrap();
        args.model = model.to_owned();
        args.branches = runtime.backend().max_batch_size().get() + 1;
        let prefix = Prefix {
            corpus: vec![1, 7, 3],
            suffix: vec![9],
        };
        let tokens = prefix.tokens(4).unwrap();
        for steps in [1, 3] {
            args.decode_tokens = std::num::NonZeroUsize::new(steps).unwrap();
            let result = measure_context(&mut runtime, &args, &tokens).unwrap();
            assert_serial_decode_steps(&result, steps as u64, args.repetitions as u64);
            assert_eq!(
                result.tokens_emitted,
                ((args.branches + 1) * steps * args.repetitions) as u64
            );
            assert_eq!(
                result.equivalence,
                Equivalence {
                    compared_rows: (args.branches * steps) as u64,
                    ..Equivalence::default()
                }
            );
        }
    }

    fn assert_serial_decode_steps(result: &ContextResult, steps: u64, repetitions: u64) {
        assert_eq!(
            result.decode_steps,
            DecodeSteps {
                one_branch_serial: steps * repetitions,
                branches_batched: 0,
                branches_serial: steps * repetitions,
            }
        );
    }

    /// Run-call emits the step-calls token stream; batch-width-one emits it or is typed unavailable.
    #[cfg(feature = "cuda")]
    fn assert_cuda_single_stream_paths_match(model: &str) {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model = root.join("models").join(model);
        let corpus = root.join("corpus/quality-long-v3.txt");
        let argv = [
            "-m",
            model.to_str().unwrap(),
            "--corpus",
            corpus.to_str().unwrap(),
            "--decode-tokens",
            "64",
        ];
        let args = args::parse(&argv.map(str::to_owned)).unwrap();
        let mut runtime =
            Runtime::load(leone_cuda::CudaBackend::new(0).unwrap(), &args.model).unwrap();
        let tokens = Prefix::load(&runtime, &args).unwrap().tokens(2048).unwrap();
        let (parent, _) = prefill(&mut runtime, &args, &tokens).unwrap();
        let reference = decode::timed(
            &mut runtime,
            &parent,
            &tokens,
            &args,
            Arm::Single(SingleStreamPath::StepCalls),
        )
        .unwrap();
        assert_eq!(reference.tokens[0].len(), 64);
        let run_call = decode::timed(
            &mut runtime,
            &parent,
            &tokens,
            &args,
            Arm::Single(SingleStreamPath::RunCall),
        )
        .unwrap();
        assert_eq!(run_call.tokens, reference.tokens);
        match decode::timed(
            &mut runtime,
            &parent,
            &tokens,
            &args,
            Arm::Single(SingleStreamPath::BatchWidthOne),
        ) {
            Ok(emitted) => assert_eq!(emitted.tokens, reference.tokens),
            Err(error) => assert!(error.is::<decode::SingleStreamUnavailable>(), "{error}"),
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires models/Qwen3-8B-Q4_K_M.gguf and an idle CUDA device"]
    fn cuda_qwen3_8b_single_stream_paths_match_step_calls() {
        assert_cuda_single_stream_paths_match("Qwen3-8B-Q4_K_M.gguf");
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf and an idle CUDA device"]
    fn cuda_qwen35_9b_single_stream_paths_match_step_calls() {
        assert_cuda_single_stream_paths_match("Qwen3.5-9B-official-c2022362-Q4_K_M.gguf");
    }
}
