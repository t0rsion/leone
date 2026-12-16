mod oracle_support;

use leone::backend::{DecodeRow, DecodeRows, Rows, RowsMut};
use leone::{AttentionShape, Backend, BufferLayout, KvReadSpan, KvReadView, KvWriteSpan, Position};
use leone_metal::{MetalAttentionRowsStats, MetalBackend, MetalBuffer};
use oracle_support::{metal_backend, prepare_rows_workspace, upload_f32, upload_u32};

#[test]
fn attention_rows_stats_counts_only_native_multirow_decode() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = native_shape();
    prepare_rows_workspace(&mut backend, shape, 4);
    let single = append_span(&mut backend, shape, 0, 8, 8);
    let single_span = KvReadSpan::new(&single.0, &single.1, 0, 8, 8).unwrap();
    let single_view = KvReadView::new(std::slice::from_ref(&single_span)).unwrap();
    backend.prepare_kv_read_view(single_view, shape).unwrap();

    decode_host_rows(&mut backend, shape, single_view, &[0, 1]).unwrap();
    assert_eq!(
        backend.attention_rows_stats(),
        MetalAttentionRowsStats {
            dispatches: 1,
            rows: 2,
        }
    );
    decode_host_rows(&mut backend, shape, single_view, &[0, 1, 2]).unwrap();
    assert_eq!(
        backend.attention_rows_stats(),
        MetalAttentionRowsStats {
            dispatches: 2,
            rows: 5,
        }
    );
    let native = backend.attention_rows_stats();

    decode_host_rows(&mut backend, shape, single_view, &[0]).unwrap();
    assert_eq!(backend.attention_rows_stats(), native, "singleton decode");

    decode_scalar_rows(&mut backend, shape, single_view, &[0, 1]).unwrap();
    assert_eq!(
        backend.attention_rows_stats(),
        native,
        "serial scalar decode"
    );

    let unsupported = AttentionShape::new(2, 1, 31, 8).unwrap();
    let unsupported_cache = append_span(&mut backend, unsupported, 0, 8, 8);
    let unsupported_span =
        KvReadSpan::new(&unsupported_cache.0, &unsupported_cache.1, 0, 8, 8).unwrap();
    let unsupported_view = KvReadView::new(std::slice::from_ref(&unsupported_span)).unwrap();
    decode_host_rows(&mut backend, unsupported, unsupported_view, &[0, 1]).unwrap();
    assert_eq!(
        backend.attention_rows_stats(),
        native,
        "unsupported shape fallback"
    );

    let gathered_caches: Vec<_> = (0..5)
        .map(|position| append_span(&mut backend, shape, position, 1, 1))
        .collect();
    let gathered_spans: Vec<_> = gathered_caches
        .iter()
        .enumerate()
        .map(|(position, cache)| KvReadSpan::new(&cache.0, &cache.1, position, 1, 1).unwrap())
        .collect();
    let gathered_view = KvReadView::new(&gathered_spans).unwrap();
    backend.prepare_kv_read_view(gathered_view, shape).unwrap();
    decode_host_rows(&mut backend, shape, gathered_view, &[0, 1]).unwrap();
    assert_eq!(
        backend.attention_rows_stats(),
        MetalAttentionRowsStats {
            dispatches: 3,
            rows: 7,
        },
        "more-than-four-span native gather"
    );
    let native_with_gathered = backend.attention_rows_stats();

    let device_position = upload_u32(&mut backend, &[1]);
    decode_device_rows(&mut backend, shape, single_view, &device_position, 2).unwrap();
    assert_eq!(
        backend.attention_rows_stats(),
        native_with_gathered,
        "device-position fallback"
    );

    decode_prefill(&mut backend, shape, single_view).unwrap();
    assert_eq!(
        backend.attention_rows_stats(),
        native_with_gathered,
        "prefill"
    );
}

fn native_shape() -> AttentionShape {
    AttentionShape::new(2, 1, 32, 8).unwrap()
}

fn append_span(
    backend: &mut MetalBackend,
    shape: AttentionShape,
    logical_start: usize,
    tokens: usize,
    capacity: usize,
) -> (MetalBuffer, MetalBuffer) {
    let projected = shape.projected_kv_elements().unwrap();
    let physical = AttentionShape::new(
        shape.n_head(),
        shape.n_head_kv(),
        shape.head_dim(),
        capacity,
    )
    .unwrap();
    let layout = BufferLayout::f16(physical.cache_elements().unwrap()).unwrap();
    let mut key_cache = backend.allocate(layout).unwrap();
    let mut value_cache = backend.allocate(layout).unwrap();
    let key = upload_f32(backend, &vec![0.25; tokens * projected]);
    let value = upload_f32(backend, &vec![0.5; tokens * projected]);
    backend
        .kv_append_chunk_span(
            &key,
            &value,
            KvWriteSpan::new(&mut key_cache, &mut value_cache, logical_start, capacity).unwrap(),
            shape,
            logical_start,
            tokens,
        )
        .unwrap();
    (key_cache, value_cache)
}

fn decode_host_rows(
    backend: &mut MetalBackend,
    shape: AttentionShape,
    view: KvReadView<'_, MetalBuffer>,
    positions: &[usize],
) -> Result<(), leone::BackendError> {
    let width = shape.query_elements().unwrap();
    let query = upload_f32(backend, &vec![0.125; positions.len() * width]);
    let mut output = upload_f32(backend, &vec![0.0; positions.len() * width]);
    let rows: Vec<_> = positions
        .iter()
        .copied()
        .map(|position| DecodeRow {
            cache: view,
            position: Position::Host(position),
        })
        .collect();
    let result = backend.attention_decode_rows(DecodeRows {
        query: Rows::new(&query, positions.len(), width).unwrap(),
        output: RowsMut::new(&mut output, positions.len(), width).unwrap(),
        rows: &rows,
        shared_tokens: 0,
        shape,
    });
    backend.synchronize()?;
    result
}

fn decode_scalar_rows(
    backend: &mut MetalBackend,
    shape: AttentionShape,
    view: KvReadView<'_, MetalBuffer>,
    positions: &[usize],
) -> Result<(), leone::BackendError> {
    let width = shape.query_elements().unwrap();
    for &position in positions {
        let query = upload_f32(backend, &vec![0.125; width]);
        let mut output = upload_f32(backend, &vec![0.0; width]);
        backend.attention_decode_spans(
            &query,
            view,
            &mut output,
            shape,
            Position::Host(position),
        )?;
        backend.synchronize()?;
    }
    Ok(())
}

fn decode_device_rows(
    backend: &mut MetalBackend,
    shape: AttentionShape,
    view: KvReadView<'_, MetalBuffer>,
    device_position: &MetalBuffer,
    rows: usize,
) -> Result<(), leone::BackendError> {
    let width = shape.query_elements().unwrap();
    let query = upload_f32(backend, &vec![0.125; rows * width]);
    let mut output = upload_f32(backend, &vec![0.0; rows * width]);
    let rows: Vec<_> = (0..rows)
        .map(|_| DecodeRow {
            cache: view,
            position: Position::Device(device_position),
        })
        .collect();
    let result = backend.attention_decode_rows(DecodeRows {
        query: Rows::new(&query, rows.len(), width).unwrap(),
        output: RowsMut::new(&mut output, rows.len(), width).unwrap(),
        rows: &rows,
        shared_tokens: 0,
        shape,
    });
    backend.synchronize()?;
    result
}

fn decode_prefill(
    backend: &mut MetalBackend,
    shape: AttentionShape,
    view: KvReadView<'_, MetalBuffer>,
) -> Result<(), leone::BackendError> {
    let width = shape.query_elements().unwrap();
    let query = upload_f32(backend, &vec![0.125; 2 * width]);
    let mut output = upload_f32(backend, &vec![0.0; 2 * width]);
    backend.attention_prefill_spans(&query, view, &mut output, shape, 0, 2)?;
    backend.synchronize()
}
