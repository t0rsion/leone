mod oracle_support;

use leone::{
    BatchSession, DecodeExecution, GenerateOptions, GenerationSession, KvCacheDtype, Runtime,
    Sampler, Truncation,
};
use leone_metal::{DispatchLatencyProfile, MetalBackend};
use oracle_support::{complete_prefill, metal_backend};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::num::NonZeroUsize;
use std::path::PathBuf;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;
const BRANCHES: usize = 5;
const PROMPT: [u32; 4] = [1, 7, 3, 9];
const HEX: &str =
    include_str!("../../../research/oracle/fixtures/qwen35-head256-four-layer-gguf.hex");
const MANIFEST: &str =
    include_str!("../../../research/oracle/fixtures/qwen35-head256-four-layer-manifest.json");

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> TestResult<Self> {
        let bytes: Vec<_> = HEX
            .trim()
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| Ok(u8::from_str_radix(std::str::from_utf8(pair)?, 16)?))
            .collect::<TestResult<_>>()?;
        let manifest: serde_json::Value = serde_json::from_str(MANIFEST)?;
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            manifest["fixtures"][0]["sha256"].as_str().unwrap()
        );
        let path = std::env::temp_dir().join(format!(
            "leone-metal-dispatch-counts-{}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, bytes)?;
        Ok(Self(path))
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn options() -> GenerateOptions {
    let mut options = GenerateOptions::greedy(1);
    options.decode_execution = DecodeExecution::Eager;
    options.kv_cache_dtype = KvCacheDtype::F16;
    options.sampler = Sampler::temperature(0.8).then(Truncation::TopP(0.95));
    options
}

fn inputs<'a>(
    sessions: &'a mut [GenerationSession<MetalBackend>],
    transcripts: &'a [Vec<u32>],
    options: &'a GenerateOptions,
) -> Vec<BatchSession<'a, MetalBackend>> {
    sessions
        .iter_mut()
        .zip(transcripts)
        .map(|(session, transcript)| BatchSession {
            session,
            transcript,
            options,
        })
        .collect()
}

fn dispatches(profile: &DispatchLatencyProfile, op: &str) -> u64 {
    profile
        .entries
        .iter()
        .filter(|entry| entry.op == op)
        .map(|entry| entry.dispatch_count)
        .sum()
}

#[test]
fn fixture_batched_step_groups_rope_and_eliminates_kv_staging_copies() -> TestResult {
    let Some(backend) = metal_backend() else {
        return Ok(());
    };
    let fixture = Fixture::new()?;
    let mut runtime = Runtime::load(backend, &fixture.0)?;
    let options = options();
    let mut parent = GenerationSession::new();
    complete_prefill(&mut runtime, &mut parent, &PROMPT, options.clone())?;
    let mut sessions = runtime.fork_branches(
        &parent,
        NonZeroUsize::new(BRANCHES).unwrap(),
        NonZeroUsize::new(2).unwrap(),
    )?;
    let mut transcripts = vec![PROMPT.to_vec(); BRANCHES];
    let first = runtime.sample_session_batch_retained(&mut inputs(
        &mut sessions,
        &transcripts,
        &options,
    ))?;
    for (transcript, token) in transcripts.iter_mut().zip(first) {
        transcript.push(token.id);
    }
    let mut handle = runtime.backend().dispatch_latency_profile_handle();
    handle.take();
    handle.set_enabled(true);
    runtime.generate_session_batch_token(&mut inputs(&mut sessions, &transcripts, &options))?;
    handle.set_enabled(false);
    let profile = handle.take();
    // This fixture has one attention layer. Q and K each validate and compute.
    assert_eq!(
        dispatches(&profile, "sequence[head_norm_rope + head_norm_rope]"),
        4
    );
    assert_eq!(dispatches(&profile, "head_norm_rope"), 0);
    assert_eq!(dispatches(&profile, "kv_append"), BRANCHES as u64);
    // Each row retains logits and stages host sampling. KV contributes no copies.
    assert_eq!(dispatches(&profile, "copy_row"), 2 * BRANCHES as u64);
    Ok(())
}
