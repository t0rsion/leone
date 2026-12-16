use super::{Result, SingleStreamPath};
use crate::backend_choice::{default_backend, BackendChoice};
use crate::cli_args::{flag_value, invalid_input};
use leone::{
    Backend, GenerateOptions, KvCacheDtype, Runtime, Sampler, Truncation,
    DEFAULT_PREFILL_CHUNK_TOKENS,
};
use std::num::NonZeroUsize;
use std::path::PathBuf;

#[derive(Debug)]
pub(super) struct Arguments {
    pub model: PathBuf,
    pub backend: BackendChoice,
    pub contexts: Vec<usize>,
    pub branches: usize,
    pub decode_tokens: NonZeroUsize,
    pub repetitions: usize,
    pub kv: KvCacheDtype,
    pub prefill_chunk: NonZeroUsize,
    pub corpus: PathBuf,
    pub eager_decode: bool,
    pub single_stream_path: SingleStreamPath,
}

impl Arguments {
    pub fn options<B: Backend>(&self, runtime: &Runtime<B>, seed: usize) -> GenerateOptions {
        let mut options = GenerateOptions::greedy(1);
        options.decode_execution = crate::decode_execution_for_runtime(runtime, self.eager_decode);
        options.sampler = Sampler::temperature(0.8).then(Truncation::TopP(0.95));
        options.seed = seed as u64;
        options.kv_cache_dtype = self.kv;
        options.prefill_chunk_tokens = self.prefill_chunk.get();
        options
    }

    pub fn tokens_emitted(&self) -> Result<u64> {
        (self.branches as u64)
            .checked_add(1)
            .and_then(|n| n.checked_mul(self.decode_tokens.get() as u64))
            .and_then(|n| n.checked_mul(self.repetitions as u64))
            .ok_or_else(|| invalid_input("branch token count overflowed").into())
    }
}

pub(super) fn parse(arguments: &[String]) -> Result<Arguments> {
    let mut parsed = Arguments {
        model: PathBuf::new(),
        backend: default_backend(),
        contexts: Vec::new(),
        branches: 5,
        decode_tokens: NonZeroUsize::new(1024).unwrap(),
        repetitions: 5,
        kv: KvCacheDtype::F16,
        prefill_chunk: NonZeroUsize::new(DEFAULT_PREFILL_CHUNK_TOKENS).unwrap(),
        corpus: "corpus/quality-long-v3.txt".into(),
        eager_decode: false,
        single_stream_path: SingleStreamPath::RunCall,
    };
    let mut index = 0;
    while index < arguments.len() {
        let flag = arguments[index].as_str();
        if flag == "--eager-decode" {
            parsed.eager_decode = true;
            index += 1;
            continue;
        }
        let raw = flag_value(arguments, &mut index)?;
        if !parse_path(&mut parsed, flag, raw)? && !parse_count(&mut parsed, flag, raw)? {
            return Err(
                invalid_input(format!("bench branches argument is invalid: {flag}")).into(),
            );
        }
        index += 1;
    }
    finish(parsed)
}

fn parse_path(parsed: &mut Arguments, flag: &str, raw: &str) -> Result<bool> {
    match flag {
        "-m" | "--model" => parsed.model = raw.into(),
        "--corpus" => parsed.corpus = raw.into(),
        _ => return parse_settings(parsed, flag, raw),
    }
    Ok(true)
}

fn parse_settings(parsed: &mut Arguments, flag: &str, raw: &str) -> Result<bool> {
    match flag {
        "--single-stream-path" => parsed.single_stream_path = raw.parse()?,
        "--backend" => parsed.backend = backend(raw)?,
        "--kv" => parsed.kv = crate::cli_args::parse_kv_dtype(raw)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn parse_count(parsed: &mut Arguments, flag: &str, raw: &str) -> Result<bool> {
    if ![
        "--context",
        "--branches",
        "--decode-tokens",
        "--repetitions",
        "--prefill-chunk",
    ]
    .contains(&flag)
    {
        return Ok(false);
    }
    let count = positive(raw)?;
    match flag {
        "--context" => parsed.contexts.push(count.get()),
        "--branches" => parsed.branches = count.get(),
        "--decode-tokens" => parsed.decode_tokens = count,
        "--repetitions" => parsed.repetitions = count.get(),
        _ => parsed.prefill_chunk = count,
    }
    Ok(true)
}

fn positive(raw: &str) -> Result<NonZeroUsize> {
    Ok(raw
        .parse()
        .map_err(|_| invalid_input(format!("expected a positive integer: {raw}")))?)
}

fn backend(raw: &str) -> Result<BackendChoice> {
    match raw {
        "cpu" => Ok(BackendChoice::Cpu),
        "cuda" => Ok(BackendChoice::Cuda),
        "metal" => Ok(BackendChoice::Metal),
        _ => Err(invalid_input(format!("backend is invalid: {raw}")).into()),
    }
}

fn finish(mut parsed: Arguments) -> Result<Arguments> {
    if parsed.model.as_os_str().is_empty() || parsed.branches < 2 {
        return Err(
            invalid_input("bench branches requires -m <gguf> and at least two branches").into(),
        );
    }
    if parsed.contexts.is_empty() {
        parsed.contexts = vec![8192, 32768, 131072];
    }
    parsed.contexts.sort_unstable();
    if parsed.contexts.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(invalid_input("duplicate contexts are invalid").into());
    }
    parsed.tokens_emitted()?;
    for context in &parsed.contexts {
        context
            .checked_add(parsed.decode_tokens.get())
            .ok_or_else(|| invalid_input("context capacity overflowed"))?;
    }
    Ok(parsed)
}
