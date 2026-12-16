mod support;
use half::f16;
use leone::backend::{KvAppendRow, KvAppendRows, Rows};
use leone::{Backend, BufferLayout, KvWriteSpan, Position, QuantFormat};
use leone_cuda::{
    increment_u32_scalar, kv_append, AttentionShape, Context, CudaBackend, CudaBuffer,
    DeviceBuffer, DeviceCopy, Error, KvCacheMut, Stream,
};
use std::fmt::Debug;
use support::f16_codes;

type CachePair<T> = for<'a> fn(&'a mut DeviceBuffer<T>, &'a mut DeviceBuffer<T>) -> KvCacheMut<'a>;

#[test]
#[ignore = "requires an idle CUDA device"]
fn contiguous_append_formats_match_scalar_oracles_with_graph_positions() {
    for dimension in [32, 96, 128, 256] {
        for heads in [1, 3] {
            let shape = AttentionShape::new(heads * 2, heads, dimension, 5).unwrap();
            check_cache_case(shape, <[f32]>::to_vec, |key, value| {
                KvCacheMut::F32(key, value)
            });
            check_cache_case(shape, f16_codes, |key, value| KvCacheMut::F16(key, value));
            check_cache_case(shape, q8_codes, |key, value| KvCacheMut::Q8(key, value));
        }
    }
}

fn check_cache_case<T: DeviceCopy + Debug + PartialEq>(
    shape: AttentionShape,
    encode: fn(&[f32]) -> Vec<T>,
    pair: CachePair<T>,
) {
    let context = Context::new(0).unwrap();
    let stream = Stream::new(&context).unwrap();
    let keys = projected_values(shape.projected_kv_elements().unwrap(), 7);
    let values = projected_values(keys.len(), 41);
    let initial = encode(&vec![0.3125; shape.cache_elements()]);
    let key = context.copy_to_device(&keys).unwrap();
    let value = context.copy_to_device(&values).unwrap();
    let mut key_cache = context.copy_to_device(&initial).unwrap();
    let mut value_cache = context.copy_to_device(&initial).unwrap();
    let mut position = context.copy_to_device(&[2_u32]).unwrap();
    kv_append(
        &stream,
        &key,
        &value,
        pair(&mut key_cache, &mut value_cache),
        shape,
        Position::Host(1),
    )
    .unwrap();
    stream.begin_graph_capture().unwrap();
    kv_append(
        &stream,
        &key,
        &value,
        pair(&mut key_cache, &mut value_cache),
        shape,
        Position::Device(&position),
    )
    .unwrap();
    increment_u32_scalar(&stream, &mut position).unwrap();
    let graph = stream.end_graph_capture().unwrap();
    graph.launch(&stream).unwrap();
    graph.launch(&stream).unwrap();
    stream.synchronize().unwrap();
    let mut final_position = [0_u32];
    position.copy_to(&mut final_position).unwrap();
    assert_eq!(final_position, [4]);
    assert_cache(&key_cache, &encode(&expected_cache(shape, &keys)));
    assert_cache(&value_cache, &encode(&expected_cache(shape, &values)));
}

fn projected_values(elements: usize, seed: usize) -> Vec<f32> {
    (0..elements)
        .map(|index| ((index * 37 + seed) % 251) as f32 / 113.0 - 1.0)
        .collect()
}

fn expected_cache(shape: AttentionShape, row: &[f32]) -> Vec<f32> {
    let mut cache = vec![0.3125; shape.cache_elements()];
    for position in [1, 2, 3] {
        for head in 0..shape.n_head_kv() {
            let start = (head * shape.max_context() + position) * shape.head_dim();
            let source = head * shape.head_dim();
            cache[start..start + shape.head_dim()]
                .copy_from_slice(&row[source..source + shape.head_dim()]);
        }
    }
    cache
}

fn assert_cache<T: DeviceCopy + Debug + PartialEq>(cache: &DeviceBuffer<T>, expected: &[T]) {
    let mut actual = expected.to_vec();
    cache.copy_to(&mut actual).unwrap();
    assert_eq!(actual, expected);
}

fn q8_codes(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len() % 32, 0);
    let mut encoded = Vec::with_capacity(values.len() / 32 * 34);
    for block in values.chunks_exact(32) {
        let maximum = block
            .iter()
            .map(|value| f64::from(*value).abs())
            .fold(0.0, f64::max);
        let scale = f16::from_f64(maximum / 127.0);
        encoded.extend_from_slice(&scale.to_bits().to_le_bytes());
        for value in block {
            let code = if scale.to_f64() == 0.0 {
                0
            } else {
                (f64::from(*value) / scale.to_f64())
                    .round_ties_even()
                    .clamp(-127.0, 127.0) as i8
            };
            encoded.push(code as u8);
        }
    }
    encoded
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn contiguous_append_rejects_malformed_rows_caches_and_position_buffers() {
    check_invalid_lengths(<[f32]>::to_vec, |key, value| KvCacheMut::F32(key, value));
    check_invalid_lengths(f16_codes, |key, value| KvCacheMut::F16(key, value));
    check_invalid_lengths(q8_codes, |key, value| KvCacheMut::Q8(key, value));
}

fn check_invalid_lengths<T: DeviceCopy>(encode: fn(&[f32]) -> Vec<T>, pair: CachePair<T>) {
    let context = Context::new(0).unwrap();
    let stream = Stream::new(&context).unwrap();
    let shape = AttentionShape::new(2, 1, 32, 5).unwrap();
    let row = context.copy_to_device(&[1.0_f32; 32]).unwrap();
    let short_row = context.copy_to_device(&[1.0_f32; 31]).unwrap();
    let initial = encode(&vec![0.0; shape.cache_elements()]);
    let mut keys = context.copy_to_device(&initial).unwrap();
    let mut values = context.copy_to_device(&initial).unwrap();
    let mut short_cache = context
        .copy_to_device(&initial[..initial.len() - 1])
        .unwrap();
    let position = context.copy_to_device(&[0_u32]).unwrap();
    let long_position = context.copy_to_device(&[0_u32, 1]).unwrap();
    for position in [Position::Host(0), Position::Device(&position)] {
        assert_size_error(kv_append(
            &stream,
            &short_row,
            &row,
            pair(&mut keys, &mut values),
            shape,
            position,
        ));
        assert_size_error(kv_append(
            &stream,
            &row,
            &short_row,
            pair(&mut keys, &mut values),
            shape,
            position,
        ));
        assert_size_error(kv_append(
            &stream,
            &row,
            &row,
            pair(&mut short_cache, &mut values),
            shape,
            position,
        ));
        assert_size_error(kv_append(
            &stream,
            &row,
            &row,
            pair(&mut keys, &mut short_cache),
            shape,
            position,
        ));
    }
    assert_eq!(
        kv_append(
            &stream,
            &row,
            &row,
            pair(&mut keys, &mut values),
            shape,
            Position::Device(&long_position)
        ),
        Err(Error::SizeMismatch {
            name: "KV position",
            expected: 1,
            actual: 2
        })
    );
    assert_eq!(
        kv_append(
            &stream,
            &row,
            &row,
            pair(&mut keys, &mut values),
            shape,
            Position::Host(5)
        ),
        Err(Error::ContextLength {
            context_length: 6,
            max_context: 5
        })
    );
    assert_eq!(
        kv_append(
            &stream,
            &row,
            &row,
            pair(&mut keys, &mut values),
            shape,
            Position::Host(usize::MAX)
        ),
        Err(Error::SizeOverflow {
            field: "KV position context length"
        })
    );
}

fn assert_size_error(result: leone_cuda::Result<()>) {
    assert!(matches!(result, Err(Error::SizeMismatch { .. })));
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn contiguous_q8_append_rejects_incomplete_blocks() {
    let context = Context::new(0).unwrap();
    let stream = Stream::new(&context).unwrap();
    let shape = AttentionShape::new(2, 1, 48, 2).unwrap();
    let row = context.copy_to_device(&[1.0_f32; 48]).unwrap();
    let mut keys = context.copy_to_device(&[0_u8; 102]).unwrap();
    let mut values = context.copy_to_device(&[0_u8; 102]).unwrap();
    let position = context.copy_to_device(&[0_u32]).unwrap();
    for position in [Position::Host(0), Position::Device(&position)] {
        assert_eq!(
            kv_append(
                &stream,
                &row,
                &row,
                KvCacheMut::Q8(&mut keys, &mut values),
                shape,
                position
            ),
            Err(Error::NotDivisible {
                field: "q8 KV head dimension",
                value: 48,
                divisor: 32
            })
        );
    }
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn contiguous_append_backend_rejects_mixed_cache_storage() {
    let mut backend = CudaBackend::new(0).unwrap();
    let row = backend.allocate(BufferLayout::f32(32).unwrap()).unwrap();
    let q8_cache = BufferLayout::q8_kv(64).unwrap();
    let q8_weights = BufferLayout::quantized(64, QuantFormat::Q8Zero).unwrap();
    assert_eq!(q8_cache.bytes(), q8_weights.bytes());
    let shape = leone::AttentionShape::new(2, 1, 32, 2).unwrap();
    for (key_layout, value_layout) in [
        (
            BufferLayout::f32(64).unwrap(),
            BufferLayout::f16(64).unwrap(),
        ),
        (q8_cache, q8_weights),
    ] {
        let mut keys = backend.allocate(key_layout).unwrap();
        let mut values = backend.allocate(value_layout).unwrap();
        assert!(backend
            .kv_append(&row, &row, &mut keys, &mut values, shape, Position::Host(0))
            .is_err());
    }
}

struct AppendLifetimeCase {
    backend: CudaBackend,
    shape: leone::AttentionShape,
    source: CudaBuffer,
    _warm_cache: [CudaBuffer; 2],
}

impl AppendLifetimeCase {
    fn new() -> Self {
        let mut backend = CudaBackend::new(0).unwrap();
        let shape = leone::AttentionShape::new(4, 1, 128, 8).unwrap();
        let source = support::upload_f32(
            &mut backend,
            &vec![1.5; shape.projected_kv_elements().unwrap()],
        )
        .unwrap();
        let layout = BufferLayout::f16(shape.cache_elements().unwrap()).unwrap();
        let mut warm_cache = [
            backend.allocate(layout).unwrap(),
            backend.allocate(layout).unwrap(),
        ];
        append_lifetime_rows(&mut backend, shape, &source, &mut warm_cache);
        backend.synchronize().unwrap();
        Self {
            backend,
            shape,
            source,
            _warm_cache: warm_cache,
        }
    }

    fn allocate_cache(&mut self) -> [CudaBuffer; 2] {
        let layout = BufferLayout::f16(self.shape.cache_elements().unwrap()).unwrap();
        [
            self.backend.allocate(layout).unwrap(),
            self.backend.allocate(layout).unwrap(),
        ]
    }

    fn live_and_charged_bytes(&self) -> (u64, u64) {
        let live = self.backend.memory_accounting().live_bytes;
        let root = self.backend.memory_tracker_root().snapshot();
        (live, root.live_bytes + root.reserved_bytes)
    }

    fn append(&mut self, cache: &mut [CudaBuffer; 2]) {
        append_lifetime_rows(&mut self.backend, self.shape, &self.source, cache);
    }
}

fn append_lifetime_rows(
    backend: &mut CudaBackend,
    shape: leone::AttentionShape,
    source: &CudaBuffer,
    cache: &mut [CudaBuffer; 2],
) {
    let [key, value] = cache;
    let mut rows = [KvAppendRow {
        target: KvWriteSpan::new(key, value, 0, shape.max_context()).unwrap(),
        position: Position::Host(0),
    }];
    let width = shape.projected_kv_elements().unwrap();
    backend
        .kv_append_rows(KvAppendRows {
            key: Rows::new(source, 1, width).unwrap(),
            value: Rows::new(source, 1, width).unwrap(),
            rows: &mut rows,
            shape,
        })
        .unwrap();
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn append_rows_dropped_cache_retires_at_synchronize() {
    let mut case = AppendLifetimeCase::new();
    let baseline = case.live_and_charged_bytes();
    let mut cache = case.allocate_cache();
    case.append(&mut cache);
    drop(cache);
    case.backend.synchronize().unwrap();
    assert_eq!(case.live_and_charged_bytes(), baseline);
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn append_rows_pending_owners_preserve_accounting_and_sentinel() {
    let mut case = AppendLifetimeCase::new();
    let baseline = case.live_and_charged_bytes();
    let mut cache = case.allocate_cache();
    let allocated = case.live_and_charged_bytes();
    assert!(allocated.0 > baseline.0);
    assert!(allocated.1 > baseline.1);
    case.append(&mut cache);
    drop(cache);
    assert_eq!(case.live_and_charged_bytes(), allocated);

    let elements = case.shape.cache_elements().unwrap();
    let layout = BufferLayout::f16(elements).unwrap();
    let expected: Vec<_> = (0..elements)
        .flat_map(|index| f16::from_f32(-1.0 - (index % 16) as f32).to_le_bytes())
        .collect();
    let sentinel = case.backend.upload(layout, &expected).unwrap();
    let with_sentinel = case.live_and_charged_bytes();
    let sentinel_bytes = (with_sentinel.0 - allocated.0, with_sentinel.1 - allocated.1);
    case.backend.synchronize().unwrap();
    assert_eq!(
        case.live_and_charged_bytes(),
        (baseline.0 + sentinel_bytes.0, baseline.1 + sentinel_bytes.1)
    );
    assert_eq!(
        case.backend.download_buffer(&sentinel).unwrap().bytes(),
        expected
    );
    drop(sentinel);
    assert_eq!(case.live_and_charged_bytes(), baseline);
}
