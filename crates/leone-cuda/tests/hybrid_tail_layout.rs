use leone::{HybridTailLogitArm, KvCacheDtype, Runtime};
use leone_cuda::CudaBackend;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use std::error::Error;
use std::path::{Path, PathBuf};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const HEX: &str =
    include_str!("../../../research/oracle/fixtures/qwen35-head256-four-layer-gguf.hex");
const CONTEXT_KEY: &[u8] = b"qwen35.context_length";
const GGUF_U32: u32 = 4;
const TOKENS: usize = 8192;
const TAIL_ROWS: usize = 512;
// Chosen after the first run measured at most 3.7e-4 on every tail row. The
// fixture's logits are nearly flat, so this checks row order, chunk layout, and
// state handoff; it does not bound arithmetic error at real model shapes.
const ROW_LIMIT: f32 = 1e-3;

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Writes the head-256 fixture with its context length raised to `context`.
fn fixture(context: u32) -> TestResult<Fixture> {
    let mut bytes = HEX
        .trim()
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair)?, 16).map_err(Into::into))
        .collect::<TestResult<Vec<u8>>>()?;
    let key = bytes
        .windows(CONTEXT_KEY.len())
        .position(|window| window == CONTEXT_KEY)
        .ok_or("fixture has no context length")?;
    let at = key + CONTEXT_KEY.len();
    assert_eq!(bytes[at..at + 4], GGUF_U32.to_le_bytes());
    bytes[at + 4..at + 8].copy_from_slice(&context.to_le_bytes());
    let path = std::env::temp_dir().join(format!("leone-tail-layout-{}.gguf", std::process::id()));
    std::fs::write(&path, bytes)?;
    Ok(Fixture(path))
}

fn tokens() -> Vec<u32> {
    let mut rng = SmallRng::seed_from_u64(7794);
    (0..TOKENS).map(|_| rng.random_range(0..32)).collect()
}

fn run_arm(
    path: &Path,
    tokens: &[u32],
    arm: HybridTailLogitArm,
) -> TestResult<(Vec<f32>, Vec<usize>)> {
    let mut runtime = Runtime::load(CudaBackend::new(0)?, path)?;
    let report = runtime.evaluate_hybrid_tail_logits(tokens, TAIL_ROWS, KvCacheDtype::F16, arm)?;
    Ok((report.logits, report.chunk_sizes))
}

fn row_errors(sequential: &[f32], chunked: &[f32]) -> Vec<f32> {
    let vocabulary = sequential.len() / TAIL_ROWS;
    sequential
        .chunks_exact(vocabulary)
        .zip(chunked.chunks_exact(vocabulary))
        .map(|(s, c)| {
            s.iter()
                .zip(c)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max)
        })
        .collect()
}

/// The N4 8K layout: prefix chunks [4096, 3583], then one 512-row tail chunk.
#[test]
#[ignore = "requires an idle CUDA device"]
fn n4_8k_layout_tail_rows_track_sequential() -> TestResult {
    let fixture = fixture(TOKENS as u32)?;
    let tokens = tokens();
    let (sequential, _) = run_arm(&fixture.0, &tokens, HybridTailLogitArm::Sequential)?;
    let (chunked, chunks) = run_arm(&fixture.0, &tokens, HybridTailLogitArm::Chunked)?;
    assert_eq!(chunks[chunks.len() - 3..], [4096, 3583, TAIL_ROWS]);
    let errors = row_errors(&sequential, &chunked);
    for (row, error) in errors.iter().enumerate() {
        assert!(
            *error <= ROW_LIMIT,
            "tail row {row}: max logit error {error}"
        );
    }
    let (repeated, _) = run_arm(&fixture.0, &tokens, HybridTailLogitArm::Chunked)?;
    assert_eq!(bits(&chunked), bits(&repeated));
    Ok(())
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}
