mod support;
use leone::{Backend, BackendError, BufferLayout, Position, QuantFormat};
use leone_cuda::{
    attention_decode, increment_u32_scalar, AttentionScratch, AttentionShape, Context, CudaBackend,
    DeviceBuffer, DeviceCopy, Error, GemvScratch, KvCacheRef, Stream,
};
use support::f16_codes;

type CachePair<T> = for<'a> fn(&'a DeviceBuffer<T>, &'a DeviceBuffer<T>) -> KvCacheRef<'a>;

#[test]
#[ignore = "requires an idle CUDA device"]
fn contiguous_attention_formats_and_graph_positions_match_fp64_without_allocating() {
    for dimension in [64, 128, 256] {
        check_formats(dimension, false);
    }
    check_formats(128, true);
}

fn check_formats(dimension: usize, prepared: bool) {
    check_attention_case(dimension, prepared, <[f32]>::to_vec, |key, value| {
        KvCacheRef::F32(key, value)
    });
    check_attention_case(dimension, prepared, f16_codes, |key, value| {
        KvCacheRef::F16(key, value)
    });
    check_attention_case(dimension, prepared, q8_codes, |key, value| {
        KvCacheRef::Q8(key, value)
    });
}

fn check_attention_case<T: DeviceCopy>(
    dimension: usize,
    prepare: bool,
    encode: fn(&[f32]) -> Vec<T>,
    pair: CachePair<T>,
) {
    let context = Context::new(0).unwrap();
    let stream = Stream::new(&context).unwrap();
    let shape = AttentionShape::new(4, 2, dimension, 257).unwrap();
    let query = values(shape.query_elements(), 7);
    let keys = values(shape.cache_elements(), 41);
    let values = values(shape.cache_elements(), 83);
    let d_query = context.copy_to_device(&query).unwrap();
    let d_keys = context.copy_to_device(&encode(&keys)).unwrap();
    let d_values = context.copy_to_device(&encode(&values)).unwrap();
    let mut output = context.alloc::<f32>(query.len()).unwrap();
    let mut scratch = AttentionScratch::new(&context, shape).unwrap();
    let mut prepared = prepare.then(|| GemvScratch::new_multi(&context, query.len(), 1).unwrap());
    let mut position = context.copy_to_device(&[0_u32]).unwrap();
    let accounting = context.memory_accounting();
    for position in [0, 63, 191, 256] {
        attention_decode(
            &stream,
            &d_query,
            pair(&d_keys, &d_values),
            &mut output,
            &mut scratch,
            prepared.as_mut(),
            shape,
            Position::Host(position),
        )
        .unwrap();
        stream.synchronize().unwrap();
        assert_attention(
            &output,
            &fp64_attention(&query, &keys, &values, shape, position + 1),
        );
    }
    stream.begin_graph_capture().unwrap();
    attention_decode(
        &stream,
        &d_query,
        pair(&d_keys, &d_values),
        &mut output,
        &mut scratch,
        prepared.as_mut(),
        shape,
        Position::Device(&position),
    )
    .unwrap();
    increment_u32_scalar(&stream, &mut position).unwrap();
    let graph = stream.end_graph_capture().unwrap();
    for start in [0, 63, 191, 255] {
        position.copy_from(&[start as u32]).unwrap();
        for offset in 0..2 {
            graph.launch(&stream).unwrap();
            stream.synchronize().unwrap();
            let expected = fp64_attention(&query, &keys, &values, shape, start + offset + 1);
            assert_attention(&output, &expected);
        }
        let mut current = [0_u32];
        position.copy_to(&mut current).unwrap();
        assert_eq!(current, [(start + 2) as u32]);
    }
    assert_eq!(context.memory_accounting(), accounting);
}

fn values(elements: usize, seed: usize) -> Vec<f32> {
    (0..elements)
        .map(|index| (((index * 37 + seed) % 255) as i32 - 127) as f32 / 256.0)
        .collect()
}

fn q8_codes(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len() % 32, 0);
    support::q8_bytes(values)
}

fn fp64_attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    shape: AttentionShape,
    context: usize,
) -> Vec<f64> {
    let mut output = vec![0.0; shape.query_elements()];
    let group = shape.n_head() / shape.n_head_kv();
    for head in 0..shape.n_head() {
        let query_start = head * shape.head_dim();
        let cache_start = (head / group) * shape.max_context() * shape.head_dim();
        let query = &query[query_start..query_start + shape.head_dim()];
        let keys = &keys[cache_start..cache_start + context * shape.head_dim()];
        let values = &values[cache_start..cache_start + context * shape.head_dim()];
        let result = fp64_attention_head(query, keys, values);
        output[query_start..query_start + shape.head_dim()].copy_from_slice(&result);
    }
    output
}

fn fp64_attention_head(query: &[f32], keys: &[f32], values: &[f32]) -> Vec<f64> {
    let scores: Vec<f64> = keys
        .chunks_exact(query.len())
        .map(|key| {
            key.iter()
                .zip(query)
                .map(|(key, query)| f64::from(*key) * f64::from(*query))
                .sum::<f64>()
                / (query.len() as f64).sqrt()
        })
        .collect();
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = scores.iter().map(|score| (score - maximum).exp()).collect();
    let denominator: f64 = weights.iter().sum();
    (0..query.len())
        .map(|column| {
            values
                .chunks_exact(query.len())
                .zip(&weights)
                .map(|(row, weight)| f64::from(row[column]) * weight)
                .sum::<f64>()
                / denominator
        })
        .collect()
}

fn assert_attention(output: &DeviceBuffer<f32>, expected: &[f64]) {
    let mut actual = vec![f32::NAN; expected.len()];
    output.copy_to(&mut actual).unwrap();
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (f64::from(*actual) - expected).abs();
        assert!(
            error <= 3e-5 + 3e-4 * expected.abs(),
            "element {index}: {actual} versus {expected}"
        );
    }
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn contiguous_attention_rejects_invalid_lengths_shapes_and_positions() {
    let context = Context::new(0).unwrap();
    let stream = Stream::new(&context).unwrap();
    let shape = AttentionShape::new(2, 1, 64, 3).unwrap();
    let query = context.alloc::<f32>(shape.query_elements()).unwrap();
    let short_query = context.alloc::<f32>(shape.query_elements() - 1).unwrap();
    let cache = context.alloc::<f32>(shape.cache_elements()).unwrap();
    let short_cache = context.alloc::<f32>(shape.cache_elements() - 1).unwrap();
    let mut output = context.alloc::<f32>(shape.query_elements()).unwrap();
    let mut short_output = context.alloc::<f32>(shape.query_elements() - 1).unwrap();
    let mut scratch = AttentionScratch::new(&context, shape).unwrap();
    let position = context.copy_to_device(&[0_u32]).unwrap();
    for position in [Position::Host(0), Position::Device(&position)] {
        assert_size_error(attention_decode(
            &stream,
            &short_query,
            KvCacheRef::F32(&cache, &cache),
            &mut output,
            &mut scratch,
            None,
            shape,
            position,
        ));
        assert_size_error(attention_decode(
            &stream,
            &query,
            KvCacheRef::F32(&short_cache, &cache),
            &mut output,
            &mut scratch,
            None,
            shape,
            position,
        ));
        assert_size_error(attention_decode(
            &stream,
            &query,
            KvCacheRef::F32(&cache, &short_cache),
            &mut output,
            &mut scratch,
            None,
            shape,
            position,
        ));
        assert_size_error(attention_decode(
            &stream,
            &query,
            KvCacheRef::F32(&cache, &cache),
            &mut short_output,
            &mut scratch,
            None,
            shape,
            position,
        ));
    }
    let long_position = context.copy_to_device(&[0_u32, 1]).unwrap();
    assert_size_error(attention_decode(
        &stream,
        &query,
        KvCacheRef::F32(&cache, &cache),
        &mut output,
        &mut scratch,
        None,
        shape,
        Position::Device(&long_position),
    ));
    let other_shape = AttentionShape::new(2, 1, 64, 4).unwrap();
    assert_size_error(attention_decode(
        &stream,
        &query,
        KvCacheRef::F32(&cache, &cache),
        &mut output,
        &mut scratch,
        None,
        other_shape,
        Position::Host(0),
    ));
    assert_eq!(
        attention_decode(
            &stream,
            &query,
            KvCacheRef::F32(&cache, &cache),
            &mut output,
            &mut scratch,
            None,
            shape,
            Position::Host(3)
        ),
        Err(Error::ContextLength {
            context_length: 4,
            max_context: 3
        })
    );
    assert_eq!(
        attention_decode(
            &stream,
            &query,
            KvCacheRef::F32(&cache, &cache),
            &mut output,
            &mut scratch,
            None,
            shape,
            Position::Host(usize::MAX)
        ),
        Err(Error::SizeOverflow {
            field: "attention context length"
        })
    );
}

fn assert_size_error(result: leone_cuda::Result<()>) {
    assert!(matches!(result, Err(Error::SizeMismatch { .. })));
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn contiguous_attention_rejects_unsupported_prepared_output_and_partial_q8_blocks() {
    let context = Context::new(0).unwrap();
    let stream = Stream::new(&context).unwrap();
    let shape = AttentionShape::new(2, 1, 48, 2).unwrap();
    let query = context.alloc::<f32>(shape.query_elements()).unwrap();
    let cache = context.alloc::<f32>(shape.cache_elements()).unwrap();
    let quantized_cache = context
        .alloc::<u8>(shape.cache_elements() / 32 * 34)
        .unwrap();
    let mut output = context.alloc::<f32>(shape.query_elements()).unwrap();
    let mut scratch = AttentionScratch::new(&context, shape).unwrap();
    let mut prepared = GemvScratch::new_multi(&context, shape.query_elements(), 1).unwrap();
    assert_size_error(attention_decode(
        &stream,
        &query,
        KvCacheRef::F32(&cache, &cache),
        &mut output,
        &mut scratch,
        Some(&mut prepared),
        shape,
        Position::Host(0),
    ));
    assert_eq!(
        attention_decode(
            &stream,
            &query,
            KvCacheRef::Q8(&quantized_cache, &quantized_cache),
            &mut output,
            &mut scratch,
            None,
            shape,
            Position::Host(0)
        ),
        Err(Error::NotDivisible {
            field: "q8 KV head dimension",
            value: 48,
            divisor: 32
        })
    );
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn contiguous_attention_backend_checks_cache_layout_and_host_position_overflow() {
    let mut backend = CudaBackend::new(0).unwrap();
    let shape = leone::AttentionShape::new(2, 1, 64, 2).unwrap();
    let query = backend.allocate(BufferLayout::f32(128).unwrap()).unwrap();
    let mut output = backend.allocate(BufferLayout::f32(128).unwrap()).unwrap();
    let q8_cache = BufferLayout::q8_kv(128).unwrap();
    let q8_weights = BufferLayout::quantized(128, QuantFormat::Q8Zero).unwrap();
    assert_eq!(q8_cache.bytes(), q8_weights.bytes());
    for (key_layout, value_layout) in [
        (
            BufferLayout::f32(128).unwrap(),
            BufferLayout::f16(128).unwrap(),
        ),
        (q8_cache, q8_weights),
    ] {
        let keys = backend.allocate(key_layout).unwrap();
        let values = backend.allocate(value_layout).unwrap();
        assert!(backend
            .attention_decode(
                &query,
                &keys,
                &values,
                &mut output,
                shape,
                Position::Host(0)
            )
            .is_err());
    }
    let cache = backend.allocate(BufferLayout::f32(128).unwrap()).unwrap();
    assert_eq!(
        backend.attention_decode(
            &query,
            &cache,
            &cache,
            &mut output,
            shape,
            Position::Host(usize::MAX)
        ),
        Err(BackendError::SizeOverflow {
            field: "attention context length"
        })
    );
}
