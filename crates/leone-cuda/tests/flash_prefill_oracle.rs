mod support;

use leone::{
    AttentionShape, Backend, BackendError, BufferLayout, KvReadSpan, KvReadView, PrefillPlan,
};
use leone_cuda::{
    Context, CublasLt, CudaBackend, CudaBuffer, DeviceBuffer, PrefillScratch, Stream,
};
use support::{f16_codes, f32_bytes, snapshot_f32, upload_f32};

// Bounds use unrounded FP32 queries and F16 K,V in [-1, 1]. They cover every path
// that rounds the query and the probabilities to F16: flash and the F16-cache cuBLASLt
// fallback. Rounding P alone moves an output by up to 2^-11 * max|v| (about 4.9e-4),
// and the cuBLASLt algorithm, so the accumulation order, depends on the device.
const MAX_ABS_ERROR: f64 = 2e-3;
const MEAN_ABS_ERROR: f64 = 1e-4;
const MATERIALIZED_MAX_ABS_DIFFERENCE: f64 = 2e-3;
// Matches attention_wide.rs for the F32-cache prefill path.
const F32_PREFILL_TOLERANCE: f64 = 3e-4;
type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

struct Case {
    shape: AttentionShape,
    start: usize,
    tokens: usize,
    query: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    f16: bool,
}

// Span capacities extend past the last mapped token and must stay within max_context.
const CAPACITY_SLACK: usize = 64;
impl Case {
    fn new(
        heads: usize,
        kv_heads: usize,
        start: usize,
        tokens: usize,
        f16: bool,
    ) -> TestResult<Self> {
        let dim = if f16 { 256 } else { 64 };
        let shape = AttentionShape::new(heads, kv_heads, dim, start + tokens + CAPACITY_SLACK)?;
        let query = (0..tokens * shape.query_elements()?)
            .map(|i| {
                let amplitude = if f16 && (i / dim) % heads % 2 == 1 {
                    6.0
                } else {
                    0.5
                };
                signed(i, 7) * amplitude
            })
            .collect();
        let cache = |seed| {
            (0..shape.cache_elements().unwrap())
                .map(|i| {
                    let value = signed(i, seed);
                    if f16 {
                        half::f16::from_f32(value).to_f32()
                    } else {
                        value
                    }
                })
                .collect()
        };
        Ok(Self {
            shape,
            start,
            tokens,
            query,
            keys: cache(19),
            values: cache(31),
            f16,
        })
    }

    fn plan(&self) -> TestResult<PrefillPlan> {
        Ok(PrefillPlan::new(
            self.tokens,
            self.shape.max_context(),
            self.shape.n_head(),
            self.shape.n_head_kv(),
            self.shape.head_dim(),
            self.shape.query_elements()?,
            self.shape.query_elements()?,
            self.tokens,
        )?)
    }
}

fn signed(index: usize, seed: u64) -> f32 {
    let mut value = (index as u64)
        .wrapping_add(seed)
        .wrapping_mul(0x9e3779b97f4a7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    ((value ^ (value >> 31)) >> 40) as f32 / 8_388_608.0 - 1.0
}

struct Span {
    key: CudaBuffer,
    value: CudaBuffer,
    start: usize,
    mapped: usize,
    capacity: usize,
}

fn span_values(
    case: &Case,
    values: &[f32],
    start: usize,
    mapped: usize,
    capacity: usize,
) -> Vec<f32> {
    let dim = case.shape.head_dim();
    let mut output = vec![f32::NAN; case.shape.n_head_kv() * capacity * dim];
    for head in 0..case.shape.n_head_kv() {
        let source = (head * case.shape.max_context() + start) * dim;
        let target = head * capacity * dim;
        output[target..target + mapped * dim]
            .copy_from_slice(&values[source..source + mapped * dim]);
    }
    output
}

fn upload_cache(backend: &mut CudaBackend, values: &[f32], half: bool) -> TestResult<CudaBuffer> {
    if !half {
        return upload_f32(backend, values);
    }
    let layout = BufferLayout::f16(values.len())?;
    let bytes: Vec<_> = f16_codes(values)
        .iter()
        .flat_map(|code| code.to_le_bytes())
        .collect();
    Ok(backend.upload(layout, &bytes)?)
}

fn upload_spans(
    backend: &mut CudaBackend,
    case: &Case,
    specs: &[(usize, usize)],
) -> TestResult<Vec<Span>> {
    let mut start = 0;
    let mut result = Vec::new();
    for &(mapped, capacity) in specs {
        let key = upload_cache(
            backend,
            &span_values(case, &case.keys, start, mapped, capacity),
            case.f16,
        )?;
        let value = upload_cache(
            backend,
            &span_values(case, &case.values, start, mapped, capacity),
            case.f16,
        )?;
        result.push(Span {
            key,
            value,
            start,
            mapped,
            capacity,
        });
        start += mapped;
    }
    Ok(result)
}

fn view_spans(spans: &[Span]) -> TestResult<Vec<KvReadSpan<'_, CudaBuffer>>> {
    spans
        .iter()
        .map(|s| {
            Ok(KvReadSpan::new(
                &s.key, &s.value, s.start, s.mapped, s.capacity,
            )?)
        })
        .collect()
}

struct DeviceCase {
    backend: CudaBackend,
    storage: Vec<Span>,
    query: CudaBuffer,
    output: CudaBuffer,
}

impl DeviceCase {
    fn new(case: &Case, specs: &[(usize, usize)]) -> TestResult<Self> {
        let mut backend = CudaBackend::new(0)?;
        if !case.f16 || specs.len() > 64 {
            backend.prepare_prefill(case.plan()?)?;
        }
        let storage = upload_spans(&mut backend, case, specs)?;
        let query = upload_cache(&mut backend, &case.query, false)?;
        let output = backend.allocate(BufferLayout::f32(case.query.len())?)?;
        Ok(Self {
            backend,
            storage,
            query,
            output,
        })
    }
}

fn run(case: &Case, specs: &[(usize, usize)]) -> TestResult<Vec<f32>> {
    run_device(case, &mut DeviceCase::new(case, specs)?)
}

fn run_device(case: &Case, device: &mut DeviceCase) -> TestResult<Vec<f32>> {
    let DeviceCase {
        backend,
        storage,
        query,
        output,
    } = device;
    let spans = view_spans(storage)?;
    Backend::attention_prefill_spans(
        backend,
        query,
        KvReadView::new(&spans)?,
        output,
        case.shape,
        case.start,
        case.tokens,
    )?;
    backend.synchronize()?;
    snapshot_f32(backend, output)
}

fn run_partitioned(case: &Case, partition: usize) -> TestResult<Vec<f32>> {
    assert!(partition > 0);
    let row_elements = case.shape.query_elements()?;
    let mut result = vec![0.0; case.query.len()];
    let mut chunk = Case {
        shape: case.shape,
        start: case.start,
        tokens: 0,
        query: Vec::new(),
        keys: case.keys.clone(),
        values: case.values.clone(),
        f16: case.f16,
    };
    for row in (0..case.tokens).step_by(partition) {
        chunk.start = case.start + row;
        chunk.tokens = (case.tokens - row).min(partition);
        chunk.query.clear();
        chunk.query.extend_from_slice(
            &case.query[row * row_elements..(row + chunk.tokens) * row_elements],
        );
        let mapped = chunk.start + chunk.tokens;
        let output = run(&chunk, &[(mapped, mapped)])?;
        let result_start = row * row_elements;
        result[result_start..result_start + output.len()].copy_from_slice(&output);
    }
    Ok(result)
}

fn assert_bitwise_equal(expected: &[f32], actual: &[f32]) {
    assert_eq!(expected.len(), actual.len());
    for (i, (&expected, &actual)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(
            expected.to_bits(),
            actual.to_bits(),
            "element {i}: whole {expected:?}, partitioned {actual:?}"
        );
    }
}

fn oracle_head(case: &Case, row: usize, head: usize) -> Vec<f64> {
    let dim = case.shape.head_dim();
    let kv_head = head / (case.shape.n_head() / case.shape.n_head_kv());
    let base = kv_head * case.shape.max_context() * dim;
    let query_start = (row * case.shape.n_head() + head) * dim;
    let query = &case.query[query_start..query_start + dim];
    let scores: Vec<f64> = (0..=case.start + row)
        .map(|token| {
            query
                .iter()
                .zip(&case.keys[base + token * dim..base + (token + 1) * dim])
                .map(|(&q, &k)| f64::from(q) * f64::from(k))
                .sum::<f64>()
                / (dim as f64).sqrt()
        })
        .collect();
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<_> = scores.iter().map(|score| (score - maximum).exp()).collect();
    let denominator: f64 = weights.iter().sum();
    let mut output = vec![0.0; dim];
    for (token, weight) in weights.iter().enumerate() {
        for (d, value) in output.iter_mut().enumerate() {
            *value += weight * f64::from(case.values[base + token * dim + d]);
        }
    }
    output.iter_mut().for_each(|value| *value /= denominator);
    output
}

fn oracle(case: &Case) -> Vec<f64> {
    (0..case.tokens)
        .flat_map(|row| (0..case.shape.n_head()).flat_map(move |head| oracle_head(case, row, head)))
        .collect()
}

fn assert_oracle(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    let mut sum = 0.0;
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(actual) - expected).abs();
        assert!(
            error <= MAX_ABS_ERROR,
            "element {i}: {actual} vs {expected}, error {error}"
        );
        sum += error;
    }
    assert!(
        sum / actual.len() as f64 <= MEAN_ABS_ERROR,
        "mean error {}",
        sum / actual.len() as f64
    );
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn one_span_all_rows_match_fp64_without_prefill_preparation() -> TestResult {
    let case = Case::new(16, 4, 0, 1000, true)?;
    assert_oracle(&run(&case, &[(1000, 1000)])?, &oracle(&case));
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn flash_prefill_is_bitwise_partition_independent() -> TestResult {
    // The whole call crosses the 32-token key tiles and 64-token query tiles;
    // the comparison calls the same rows in four-token partitions.
    let case = Case::new(16, 4, 0, 131, true)?;
    let whole = run(&case, &[(case.tokens, case.tokens)])?;
    let partitioned = run_partitioned(&case, 4)?;
    assert_bitwise_equal(&whole, &partitioned);
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn two_span_chunk_ignores_nan_capacity_tail() -> TestResult {
    let case = Case::new(16, 4, 700, 300, true)?;
    assert_oracle(&run(&case, &[(500, 530), (500, 520)])?, &oracle(&case));
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn short_chunk_uses_live_rows_in_capacity_buffers() -> TestResult {
    let mut case = Case::new(2, 1, 3, 3, true)?;
    let expected = oracle(&case);
    let live = case.query.len();
    case.query
        .resize(4 * case.shape.query_elements()?, f32::NAN);
    let mut device = DeviceCase::new(&case, &[(6, 9)])?;
    let sentinel = vec![42.0; case.query.len()];
    device.output = upload_cache(&mut device.backend, &sentinel, false)?;
    let actual = run_device(&case, &mut device)?;
    assert_oracle(&actual[..live], &expected);
    assert_eq!(&actual[live..], &sentinel[live..]);
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn unwritten_mapped_tokens_do_not_contaminate_prefill() -> TestResult {
    for (start, tokens, mapped) in [
        (0, 1, 4),
        (0, 3, 4),
        (3, 1, 6),
        (3, 3, 8),
        (0, 33, 36),
        (0, 65, 72),
        (65, 3, 72),
    ] {
        let mut case = Case::new(2, 1, start, tokens, true)?;
        let end = (start + tokens) * case.shape.head_dim();
        case.keys[end..].fill(f32::NAN);
        case.values[end..].fill(f32::NAN);
        let expected = oracle(&case);
        for specs in [
            vec![(mapped, mapped + 3)],
            vec![(2, 5), (mapped - 2, mapped)],
        ] {
            assert_oracle(&run(&case, &specs)?, &expected);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn general_gqa_matches_fp64() -> TestResult {
    for (heads, kv_heads) in [(8, 2), (16, 16)] {
        let case = Case::new(heads, kv_heads, 0, 129, true)?;
        assert_oracle(&run(&case, &[(129, 137)])?, &oracle(&case));
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn one_row_and_tile_tails_across_64_spans_match_fp64() -> TestResult {
    let mut specs = vec![(1, 4); 32];
    specs.extend(vec![(2, 5); 32]);
    for tokens in [1, 63, 64, 65] {
        let case = Case::new(3, 1, 96 - tokens, tokens, true)?;
        assert_oracle(&run(&case, &specs)?, &oracle(&case));
    }
    Ok(())
}

struct MaterializedBuffers {
    query: DeviceBuffer<f32>,
    keys: DeviceBuffer<u16>,
    values: DeviceBuffer<u16>,
    output: DeviceBuffer<f32>,
}

impl MaterializedBuffers {
    fn new(context: &Context, case: &Case) -> TestResult<Self> {
        let query = context.copy_to_device(&case.query)?;
        let keys = context.copy_to_device(&f16_codes(&case.keys))?;
        let values = context.copy_to_device(&f16_codes(&case.values))?;
        let output = context.alloc::<f32>(case.query.len())?;
        Ok(Self {
            query,
            keys,
            values,
            output,
        })
    }

    fn run(
        &mut self,
        case: &Case,
        handle: &CublasLt,
        stream: &Stream,
        scratch: &mut PrefillScratch,
    ) -> TestResult<Vec<f32>> {
        let shape = leone_cuda::AttentionShape::new(
            case.shape.n_head(),
            case.shape.n_head_kv(),
            case.shape.head_dim(),
            case.shape.max_context(),
        )?;
        leone_cuda::attention_prefill_f16(
            handle,
            stream,
            &self.query,
            &self.keys,
            &self.values,
            &mut self.output,
            shape,
            case.start,
            case.tokens,
            scratch,
        )?;
        stream.synchronize()?;
        let mut result = vec![0.0; case.query.len()];
        self.output.copy_to(&mut result)?;
        Ok(result)
    }
}

fn materialized(case: &Case) -> TestResult<Vec<f32>> {
    let context = Context::new(0)?;
    let stream = Stream::new(&context)?;
    let handle = CublasLt::new(&context)?;
    let mut buffers = MaterializedBuffers::new(&context, case)?;
    let mut scratch = PrefillScratch::new(&context, case.plan()?)?;
    buffers.run(case, &handle, &stream, &mut scratch)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn flash_matches_materialized_at_2048_tokens() -> TestResult {
    let case = Case::new(16, 4, 0, 2048, true)?;
    let actual = run(&case, &[(2048, 2048)])?;
    let expected = materialized(&case)?;
    for (i, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (f64::from(actual) - f64::from(expected)).abs() <= MATERIALIZED_MAX_ABS_DIFFERENCE,
            "element {i}: {actual} vs {expected}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn f32_fallback_matches_fp64_across_query_tiles() -> TestResult {
    let case = Case::new(4, 2, 3, 1050, false)?;
    let actual = run(&case, &[(501, 530), (552, 570)])?;
    assert_f32_fallback_oracle(&actual, &oracle(&case));
    Ok(())
}

fn assert_f32_fallback_oracle(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(actual) - expected).abs() <= F32_PREFILL_TOLERANCE * expected.abs().max(1.0),
            "element {i}: {actual} vs {expected}"
        );
    }
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn above_flash_span_limit_falls_back_to_fp64_checked_prefill() -> TestResult {
    let case = Case::new(4, 1, 3, 127, true)?;
    let specs = vec![(2, 3); 65];
    assert_oracle(&run(&case, &specs)?, &oracle(&case));
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn mapped_end_rejected_before_launch() -> TestResult {
    let case = Case::new(16, 4, 700, 300, true)?;
    let DeviceCase {
        mut backend,
        storage,
        query,
        ..
    } = DeviceCase::new(&case, &[(500, 530), (499, 520)])?;
    let spans = view_spans(&storage)?;
    let sentinel = vec![42.0; case.query.len()];
    let mut output = upload_cache(&mut backend, &sentinel, false)?;
    let error = Backend::attention_prefill_spans(
        &mut backend,
        &query,
        KvReadView::new(&spans)?,
        &mut output,
        case.shape,
        case.start,
        case.tokens,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        BackendError::PositionOutOfBounds {
            position: 999,
            max_context: 999
        }
    ));
    backend.synchronize()?;
    assert_eq!(
        backend.download_buffer(&output)?.bytes(),
        f32_bytes(&sentinel)
    );
    Ok(())
}

// N4 8K tail chunk: 7,679 prefix rows, then 512 query rows; row 115 is position 7,794.
const N4_START: usize = 7679;
const N4_TOKENS: usize = 512;
const N4_ROWS: [usize; 15] = [
    0, 1, 63, 64, 114, 115, 116, 127, 128, 255, 256, 383, 384, 510, 511,
];

fn max_row_error(case: &Case, reference: &Case, actual: &[f32]) -> (f64, usize) {
    let dim = case.shape.head_dim();
    let mut worst = (0.0, 0);
    for row in N4_ROWS {
        for head in 0..case.shape.n_head() {
            let start = (row * case.shape.n_head() + head) * dim;
            let expected = oracle_head(reference, row, head);
            for (&actual, expected) in actual[start..start + dim].iter().zip(expected) {
                let error = (f64::from(actual) - expected).abs();
                if error > worst.0 {
                    worst = (error, row);
                }
            }
        }
    }
    worst
}

fn f16_rounded_query(case: &Case, start: usize) -> Case {
    Case {
        shape: case.shape,
        start,
        tokens: case.tokens,
        query: case
            .query
            .iter()
            .map(|&q| half::f16::from_f32(q).to_f32())
            .collect(),
        keys: case.keys.clone(),
        values: case.values.clone(),
        f16: case.f16,
    }
}

/// Points the first future key of each checked row at that row's query.
///
/// Key `start + row + 1` of KV head `h` becomes `sign(q[row, h * group])`, so a
/// kernel that leaks it into `row` moves that head's output toward it.
fn plant_future_keys(case: &mut Case) {
    let dim = case.shape.head_dim();
    let group = case.shape.n_head() / case.shape.n_head_kv();
    for row in N4_ROWS.iter().copied().filter(|&row| row + 1 < case.tokens) {
        for kv_head in 0..case.shape.n_head_kv() {
            let query = (row * case.shape.n_head() + kv_head * group) * dim;
            let key = (kv_head * case.shape.max_context() + case.start + row + 1) * dim;
            for d in 0..dim {
                case.keys[key + d] = case.query[query + d].signum();
            }
        }
    }
}

/// Scales queries past the documented magnitude 6 to make scores peaked.
///
/// Against an FP64 oracle that uses the F16-rounded query, the residual is the
/// F16 probability rounding (about 2^-11 * max|v|), so a mask, tile, or row error
/// exceeds `MAX_ABS_ERROR`. The unrounded-oracle error is printed: it is the
/// designed query rounding and grows with the score magnitude.
#[test]
#[ignore = "requires an idle CUDA device"]
fn n4_tail_layout_matches_fp64_with_peaked_scores() -> TestResult {
    for scale in [1.0_f32, 4.0, 16.0, 64.0] {
        let mut case = Case::new(16, 4, N4_START, N4_TOKENS, true)?;
        case.query.iter_mut().for_each(|q| *q *= scale);
        plant_future_keys(&mut case);
        let mapped = N4_START + N4_TOKENS;
        let actual = run(&case, &[(mapped, mapped)])?;
        let rounded = f16_rounded_query(&case, N4_START);
        let leaked = f16_rounded_query(&case, N4_START + 1);
        let (residual, residual_row) = max_row_error(&case, &rounded, &actual);
        let (designed, designed_row) = max_row_error(&case, &case, &actual);
        let (leak, leak_row) = max_row_error(&case, &leaked, &actual);
        eprintln!(
            "scale {scale}: rounded-query oracle max {residual:.3e} (row {residual_row}), \
             FP32-query oracle max {designed:.3e} (row {designed_row}), \
             one-key-leak oracle max {leak:.3e} (row {leak_row})"
        );
        assert!(
            residual <= MAX_ABS_ERROR,
            "scale {scale} row {residual_row}"
        );
        assert!(
            leak > MAX_ABS_ERROR,
            "scale {scale}: a one-key leak is undetectable"
        );
    }
    Ok(())
}
