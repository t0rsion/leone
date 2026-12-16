mod support;
use half::f16;
use leone::{
    AttentionShape, Backend, BufferLayout, BufferStorage, KvReadSpan, KvReadView, Position,
    PrefillPlan,
};
use leone_cuda::{CudaBackend, CudaBuffer};
use std::error::Error;
use support::{q8_bytes, read_f32 as read};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

#[path = "attention_wide/prepared.rs"]
mod prepared;

fn upload(
    backend: &mut CudaBackend,
    values: &[f32],
    storage: BufferStorage,
) -> TestResult<CudaBuffer> {
    let layout = match storage {
        BufferStorage::F32 => BufferLayout::f32,
        BufferStorage::F16 => BufferLayout::f16,
        BufferStorage::Q8Kv => BufferLayout::q8_kv,
        _ => unreachable!("test uses KV formats"),
    };
    Ok(backend.upload(layout(values.len())?, &cache_bytes(values, storage))?)
}

fn cache_bytes(values: &[f32], storage: BufferStorage) -> Vec<u8> {
    match storage {
        BufferStorage::F32 => values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        BufferStorage::F16 => values
            .iter()
            .flat_map(|x| f16::from_f32(*x).to_le_bytes())
            .collect(),
        BufferStorage::Q8Kv => q8_bytes(values),
        _ => unreachable!("test uses KV formats"),
    }
}

fn allocate(backend: &mut CudaBackend, elements: usize) -> TestResult<CudaBuffer> {
    Ok(backend.allocate(BufferLayout::f32(elements)?)?)
}

fn values(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| (((i * 37 + seed * 13) % 255) as i32 - 127) as f32 / 256.0)
        .collect()
}

struct Case {
    shape: AttentionShape,
    query: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

impl Case {
    fn new(heads: usize, kv_heads: usize, dim: usize) -> TestResult<Self> {
        let shape = AttentionShape::new(heads, kv_heads, dim, 769)?;
        Ok(Self {
            shape,
            query: values(shape.query_elements()?, 1),
            keys: values(shape.cache_elements()?, 2),
            values: values(shape.cache_elements()?, 3),
        })
    }
}

struct Buffers {
    query: CudaBuffer,
    keys: CudaBuffer,
    values: CudaBuffer,
    output: CudaBuffer,
    spans: [CudaBuffer; 4],
}

impl Buffers {
    fn new(backend: &mut CudaBackend, case: &Case, storage: BufferStorage) -> TestResult<Self> {
        Ok(Self {
            query: upload(backend, &case.query, BufferStorage::F32)?,
            keys: upload(backend, &case.keys, storage)?,
            values: upload(backend, &case.values, storage)?,
            output: allocate(backend, case.query.len())?,
            spans: span_buffers(backend, case, storage)?,
        })
    }
}

fn span_buffers(
    backend: &mut CudaBackend,
    case: &Case,
    storage: BufferStorage,
) -> TestResult<[CudaBuffer; 4]> {
    Ok([
        upload(
            backend,
            &span_values(&case.keys, case.shape, 0, 193, 211),
            storage,
        )?,
        upload(
            backend,
            &span_values(&case.values, case.shape, 0, 193, 211),
            storage,
        )?,
        upload(
            backend,
            &span_values(&case.keys, case.shape, 193, 576, 576),
            storage,
        )?,
        upload(
            backend,
            &span_values(&case.values, case.shape, 193, 576, 576),
            storage,
        )?,
    ])
}

fn span_values(
    source: &[f32],
    shape: AttentionShape,
    start: usize,
    count: usize,
    capacity: usize,
) -> Vec<f32> {
    let mut values = vec![0.0; shape.n_head_kv() * capacity * shape.head_dim()];
    for head in 0..shape.n_head_kv() {
        let input = (head * shape.max_context() + start) * shape.head_dim();
        let output = head * capacity * shape.head_dim();
        values[output..output + count * shape.head_dim()]
            .copy_from_slice(&source[input..input + count * shape.head_dim()]);
    }
    values
}

fn spans(buffers: &[CudaBuffer; 4]) -> TestResult<[KvReadSpan<'_, CudaBuffer>; 2]> {
    Ok([
        KvReadSpan::new(&buffers[0], &buffers[1], 0, 193, 211)?,
        KvReadSpan::new(&buffers[2], &buffers[3], 193, 576, 576)?,
    ])
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn wide_attention_f32_f16_q8_matches_f64_for_host_device_and_spans() -> TestResult {
    for storage in [BufferStorage::F32, BufferStorage::F16, BufferStorage::Q8Kv] {
        decode_case(&Case::new(24, 4, 256)?, storage)?;
    }
    decode_case(&Case::new(3, 1, 129)?, BufferStorage::F32)
}

fn decode_case(case: &Case, storage: BufferStorage) -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let mut buffers = Buffers::new(&mut backend, case, storage)?;
    for context in [1, 17, 192, 193, 769] {
        decode_context(&mut backend, &mut buffers, case, context)?;
    }
    Ok(())
}

fn decode_context(
    backend: &mut CudaBackend,
    buffers: &mut Buffers,
    case: &Case,
    context: usize,
) -> TestResult {
    let expected = oracle(&case.query, &case.keys, &case.values, case.shape, context);
    let position = backend.upload(BufferLayout::u32(1)?, &((context - 1) as u32).to_le_bytes())?;
    for position in [Position::Host(context - 1), Position::Device(&position)] {
        backend.attention_decode(
            &buffers.query,
            &buffers.keys,
            &buffers.values,
            &mut buffers.output,
            case.shape,
            position,
        )?;
        let contiguous = read(backend, &buffers.output, case.query.len())?;
        close(&contiguous, &expected, 3e-6);
        let spans = spans(&buffers.spans)?;
        backend.attention_decode_spans(
            &buffers.query,
            KvReadView::new(&spans)?,
            &mut buffers.output,
            case.shape,
            position,
        )?;
        assert_eq!(
            read(backend, &buffers.output, case.query.len())?,
            contiguous
        );
    }
    Ok(())
}

fn oracle(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    shape: AttentionShape,
    context: usize,
) -> Vec<f64> {
    let mut result = vec![0.0; query.len()];
    for head in 0..shape.n_head() {
        let kv_head = head / (shape.n_head() / shape.n_head_kv());
        let q = &query[head * shape.head_dim()..(head + 1) * shape.head_dim()];
        let weights = probabilities(q, keys, kv_head, shape, context);
        for dim in 0..shape.head_dim() {
            result[head * shape.head_dim() + dim] = weights
                .iter()
                .enumerate()
                .map(|(position, p)| {
                    p * f64::from(
                        values[(kv_head * shape.max_context() + position) * shape.head_dim() + dim],
                    )
                })
                .sum();
        }
    }
    result
}

fn probabilities(
    query: &[f32],
    keys: &[f32],
    head: usize,
    shape: AttentionShape,
    context: usize,
) -> Vec<f64> {
    let scores: Vec<_> = (0..context)
        .map(|position| {
            let base = (head * shape.max_context() + position) * shape.head_dim();
            query
                .iter()
                .zip(&keys[base..base + shape.head_dim()])
                .map(|(q, k)| f64::from(*q) * f64::from(*k))
                .sum::<f64>()
                / (shape.head_dim() as f64).sqrt()
        })
        .collect();
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut weights: Vec<_> = scores.iter().map(|x| (x - maximum).exp()).collect();
    let sum: f64 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= sum;
    }
    weights
}

fn close(actual: &[f32], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(actual) - expected).abs() <= tolerance * expected.abs().max(1.0),
            "element {i}: {actual} vs {expected}"
        );
    }
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn wide_attention_verifier_and_prefill_match_causal_f64_oracle() -> TestResult {
    let case = Case::new(4, 2, 256)?;
    for storage in [BufferStorage::F32, BufferStorage::F16, BufferStorage::Q8Kv] {
        multi_case(&case, storage)?;
    }
    Ok(())
}

fn multi_case(case: &Case, storage: BufferStorage) -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let buffers = Buffers::new(&mut backend, case, storage)?;
    let tokens = 8;
    let query = values(tokens * case.query.len(), 8);
    let query_device = upload(&mut backend, &query, BufferStorage::F32)?;
    let mut output = allocate(&mut backend, query.len())?;
    let plan = PrefillPlan::new(
        tokens,
        case.shape.max_context(),
        case.shape.n_head(),
        case.shape.n_head_kv(),
        case.shape.head_dim(),
        256,
        256,
        256,
    )?;
    backend.prepare_prefill(plan)?;
    check_multi_modes(
        &mut backend,
        &buffers,
        &query_device,
        &mut output,
        &query,
        case,
        storage,
    )
}

fn check_multi_modes(
    backend: &mut CudaBackend,
    buffers: &Buffers,
    query_device: &CudaBuffer,
    output: &mut CudaBuffer,
    query: &[f32],
    case: &Case,
    storage: BufferStorage,
) -> TestResult {
    let start = 189;
    let tokens = 8;
    let spans = spans(&buffers.spans)?;
    let expected: Vec<_> = query
        .chunks_exact(case.query.len())
        .enumerate()
        .flat_map(|(i, q)| oracle(q, &case.keys, &case.values, case.shape, start + i + 1))
        .collect();
    if storage != BufferStorage::Q8Kv {
        check_verify(
            backend,
            buffers,
            query_device,
            output,
            case.shape,
            &expected,
        )?;
    }
    backend.attention_prefill(
        query_device,
        &buffers.keys,
        &buffers.values,
        output,
        case.shape,
        start,
        tokens,
    )?;
    close(&read(backend, output, query.len())?, &expected, 3e-4);
    backend.attention_prefill_spans(
        query_device,
        KvReadView::new(&spans)?,
        output,
        case.shape,
        start,
        tokens,
    )?;
    close(&read(backend, output, query.len())?, &expected, 3e-4);
    Ok(())
}

fn check_verify(
    backend: &mut CudaBackend,
    buffers: &Buffers,
    query: &CudaBuffer,
    output: &mut CudaBuffer,
    shape: AttentionShape,
    expected: &[f64],
) -> TestResult {
    backend.verify_attention(query, &buffers.keys, &buffers.values, output, shape, 189, 8)?;
    close(&read(backend, output, expected.len())?, expected, 3e-6);
    let spans = spans(&buffers.spans)?;
    backend.verify_attention_spans(query, KvReadView::new(&spans)?, output, shape, 189, 8)?;
    close(&read(backend, output, expected.len())?, expected, 3e-6);
    Ok(())
}
