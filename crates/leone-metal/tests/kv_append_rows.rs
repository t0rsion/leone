mod oracle_support;

use half::f16;
use leone::backend::{fallback, KvAppendRow, KvAppendRows, Rows};
use leone::{AttentionShape, Backend, BufferLayout, KvWriteSpan, Position};

use oracle_support::{f32_bytes, metal_backend};

#[derive(Clone, Copy)]
struct SpanSpec {
    logical_start: usize,
    capacity: usize,
    position: usize,
}

#[test]
fn native_kv_append_rows_matches_fallback_for_permuted_spans() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(4, 2, 2, 16).expect("attention shape");
    let width = shape.projected_kv_elements().expect("projected KV width");
    let base_specs = [
        SpanSpec {
            logical_start: 0,
            capacity: 3,
            position: 2,
        },
        SpanSpec {
            logical_start: 5,
            capacity: 2,
            position: 5,
        },
        SpanSpec {
            logical_start: 2,
            capacity: 5,
            position: 4,
        },
        SpanSpec {
            logical_start: 8,
            capacity: 4,
            position: 11,
        },
        SpanSpec {
            logical_start: 13,
            capacity: 3,
            position: 13,
        },
    ];
    let permutations = [[0, 1, 2, 3, 4], [3, 0, 4, 1, 2], [2, 4, 1, 3, 0]];
    for permutation in permutations {
        let specs = permutation.map(|index| base_specs[index]);
        let (key_values, value_values) = source_values(&permutation, width);
        let native = run_append(
            &mut backend,
            shape,
            &key_values,
            &value_values,
            &specs,
            true,
        );
        let fallback = run_append(
            &mut backend,
            shape,
            &key_values,
            &value_values,
            &specs,
            false,
        );
        assert_eq!(native, fallback);
        assert_untouched(&native, shape, &specs, &permutation);
    }
}

#[test]
fn native_kv_append_rows_rejects_foreign_buffers_before_writes() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let Some(mut foreign) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(2, 1, 4, 8).expect("attention shape");
    let width = shape.projected_kv_elements().expect("projected KV width");
    let source = backend
        .upload(
            BufferLayout::f32(width * 2).expect("source layout"),
            &f32_bytes(&vec![1.0; width * 2]),
        )
        .expect("source");
    let sentinel = 0x3555_u16;
    let valid_layout = BufferLayout::f16(shape.cache_elements().expect("cache elements"))
        .expect("valid cache layout");
    let sentinel_bytes = f16_fill(valid_layout.elements(), sentinel);
    let mut valid_key = backend
        .upload(valid_layout, &sentinel_bytes)
        .expect("valid key cache");
    let mut valid_value = backend
        .upload(valid_layout, &sentinel_bytes)
        .expect("valid value cache");
    let mut foreign_key = foreign
        .upload(valid_layout, &sentinel_bytes)
        .expect("foreign key cache");
    let mut foreign_value = foreign
        .upload(valid_layout, &sentinel_bytes)
        .expect("foreign value cache");
    let mut targets = vec![
        KvAppendRow {
            target: KvWriteSpan::new(&mut valid_key, &mut valid_value, 0, 8).expect("valid target"),
            position: Position::Host(0),
        },
        KvAppendRow {
            target: KvWriteSpan::new(&mut foreign_key, &mut foreign_value, 0, 8)
                .expect("foreign target"),
            position: Position::Host(1),
        },
    ];
    let result = backend.kv_append_rows(KvAppendRows {
        key: Rows::new(&source, 2, width).expect("key rows"),
        value: Rows::new(&source, 2, width).expect("value rows"),
        rows: &mut targets,
        shape,
    });
    assert!(matches!(
        result,
        Err(leone::BackendError::Operation {
            operation: "write Metal KV rows",
            ..
        })
    ));
    drop(targets);
    assert_eq!(
        read_f16_bits(&mut backend, &valid_key),
        vec![sentinel; valid_layout.elements()]
    );
    assert_eq!(
        read_f16_bits(&mut backend, &valid_value),
        vec![sentinel; valid_layout.elements()]
    );
    assert_eq!(
        read_f16_bits(&mut foreign, &foreign_key),
        vec![sentinel; valid_layout.elements()]
    );
    assert_eq!(
        read_f16_bits(&mut foreign, &foreign_value),
        vec![sentinel; valid_layout.elements()]
    );

    let foreign_source = foreign
        .upload(
            BufferLayout::f32(width).expect("foreign source layout"),
            &f32_bytes(&vec![2.0; width]),
        )
        .expect("foreign source");
    let mut target_key = backend
        .upload(valid_layout, &sentinel_bytes)
        .expect("source test key cache");
    let mut target_value = backend
        .upload(valid_layout, &sentinel_bytes)
        .expect("source test value cache");
    let mut source_targets = vec![KvAppendRow {
        target: KvWriteSpan::new(&mut target_key, &mut target_value, 0, 8)
            .expect("source test target"),
        position: Position::Host(0),
    }];
    let result = backend.kv_append_rows(KvAppendRows {
        key: Rows::new(&foreign_source, 1, width).expect("foreign key rows"),
        value: Rows::new(&foreign_source, 1, width).expect("foreign value rows"),
        rows: &mut source_targets,
        shape,
    });
    assert!(matches!(
        result,
        Err(leone::BackendError::Operation {
            operation: "KV append row key",
            ..
        })
    ));
    drop(source_targets);
    assert_eq!(
        read_f16_bits(&mut backend, &target_key),
        vec![sentinel; valid_layout.elements()]
    );
    assert_eq!(
        read_f16_bits(&mut backend, &target_value),
        vec![sentinel; valid_layout.elements()]
    );
}

#[test]
fn native_kv_append_rows_validates_late_targets_before_writes() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(2, 1, 4, 8).expect("attention shape");
    let width = shape.projected_kv_elements().expect("projected KV width");
    let source = backend
        .upload(
            BufferLayout::f32(width * 2).expect("source layout"),
            &f32_bytes(&vec![1.0; width * 2]),
        )
        .expect("source");
    let sentinel = 0x3555_u16;
    let valid_layout = BufferLayout::f16(shape.cache_elements().expect("cache elements"))
        .expect("valid cache layout");
    let small_layout =
        BufferLayout::f16(2 * shape.n_head_kv() * shape.head_dim()).expect("small cache layout");
    let sentinel_bytes = f16_fill(valid_layout.elements(), sentinel);
    let small_sentinel_bytes = f16_fill(small_layout.elements(), sentinel);
    let mut first_key = backend
        .upload(valid_layout, &sentinel_bytes)
        .expect("first key cache");
    let mut first_value = backend
        .upload(valid_layout, &sentinel_bytes)
        .expect("first value cache");
    let mut late_key = backend
        .upload(small_layout, &small_sentinel_bytes)
        .expect("late key cache");
    let mut late_value = backend
        .upload(small_layout, &small_sentinel_bytes)
        .expect("late value cache");
    let mut targets = vec![
        KvAppendRow {
            target: KvWriteSpan::new(&mut first_key, &mut first_value, 0, 8).expect("first target"),
            position: Position::Host(0),
        },
        KvAppendRow {
            target: KvWriteSpan::new(&mut late_key, &mut late_value, 4, 2).expect("late target"),
            position: Position::Host(0),
        },
    ];
    let result = backend.kv_append_rows(KvAppendRows {
        key: Rows::new(&source, 2, width).expect("key rows"),
        value: Rows::new(&source, 2, width).expect("value rows"),
        rows: &mut targets,
        shape,
    });
    assert!(result.is_err());
    drop(targets);
    assert_eq!(
        read_f16_bits(&mut backend, &first_key),
        vec![sentinel; valid_layout.elements()]
    );
    assert_eq!(
        read_f16_bits(&mut backend, &first_value),
        vec![sentinel; valid_layout.elements()]
    );
    assert_eq!(
        read_f16_bits(&mut backend, &late_key),
        vec![sentinel; small_layout.elements()]
    );
    assert_eq!(
        read_f16_bits(&mut backend, &late_value),
        vec![sentinel; small_layout.elements()]
    );
}

fn run_append(
    backend: &mut leone_metal::MetalBackend,
    shape: AttentionShape,
    key_values: &[f32],
    value_values: &[f32],
    specs: &[SpanSpec],
    native: bool,
) -> Vec<(Vec<u16>, Vec<u16>)> {
    let width = shape.projected_kv_elements().expect("projected KV width");
    let key = backend
        .upload(
            BufferLayout::f32(key_values.len()).expect("key layout"),
            &f32_bytes(key_values),
        )
        .expect("key source");
    let value = backend
        .upload(
            BufferLayout::f32(value_values.len()).expect("value layout"),
            &f32_bytes(value_values),
        )
        .expect("value source");
    let mut key_caches = Vec::new();
    let mut value_caches = Vec::new();
    for spec in specs {
        let layout = BufferLayout::f16(spec.capacity * shape.n_head_kv() * shape.head_dim())
            .expect("cache layout");
        let bytes = f16_bits_bytes(&span_sentinel_bits(shape, *spec));
        key_caches.push(backend.upload(layout, &bytes).expect("key cache"));
        value_caches.push(backend.upload(layout, &bytes).expect("value cache"));
    }
    let mut rows = Vec::new();
    for (spec, (key_cache, value_cache)) in specs
        .iter()
        .zip(key_caches.iter_mut().zip(value_caches.iter_mut()))
    {
        rows.push(KvAppendRow {
            target: KvWriteSpan::new(key_cache, value_cache, spec.logical_start, spec.capacity)
                .expect("write span"),
            position: Position::Host(spec.position),
        });
    }
    let batch = KvAppendRows {
        key: Rows::new(&key, specs.len(), width).expect("key rows"),
        value: Rows::new(&value, specs.len(), width).expect("value rows"),
        rows: &mut rows,
        shape,
    };
    if native {
        backend.kv_append_rows(batch).expect("native append");
    } else {
        fallback::kv_append_rows(backend, batch).expect("fallback append");
    }
    drop(rows);
    key_caches
        .iter()
        .zip(&value_caches)
        .map(|(key, value)| (read_f16_bits(backend, key), read_f16_bits(backend, value)))
        .collect()
}

fn assert_untouched(
    caches: &[(Vec<u16>, Vec<u16>)],
    shape: AttentionShape,
    specs: &[SpanSpec],
    source_ids: &[usize],
) {
    for (row, ((actual_key, actual_value), spec)) in caches.iter().zip(specs).enumerate() {
        let mut expected_key = span_sentinel_bits(shape, *spec);
        let mut expected_value = expected_key.clone();
        let local = spec.position - spec.logical_start;
        let source_id = source_ids[row];
        for head in 0..shape.n_head_kv() {
            for column in 0..shape.head_dim() {
                let destination = (head * spec.capacity + local) * shape.head_dim() + column;
                let source = head * shape.head_dim() + column;
                expected_key[destination] = f16::from_f32(key_value(source_id, source)).to_bits();
                expected_value[destination] =
                    f16::from_f32(value_value(source_id, source)).to_bits();
            }
        }
        assert_eq!(*actual_key, expected_key);
        assert_eq!(*actual_value, expected_value);
    }
}

fn source_values(order: &[usize], width: usize) -> (Vec<f32>, Vec<f32>) {
    let mut key_values = Vec::new();
    let mut value_values = Vec::new();
    for &source_id in order {
        for column in 0..width {
            key_values.push(key_value(source_id, column));
            value_values.push(value_value(source_id, column));
        }
    }
    (key_values, value_values)
}

fn key_value(source_id: usize, column: usize) -> f32 {
    if source_id == 0 && column == 0 {
        -0.0
    } else {
        ((source_id * 17 + column * 3) as f32 + 0.25) / 7.0 - 2.0
    }
}

fn value_value(source_id: usize, column: usize) -> f32 {
    if source_id == 1 && column == 0 {
        1.0e-8
    } else {
        ((source_id * 23 + column * 5) as f32 + 0.375) * -0.0375 + 1.0
    }
}

fn span_sentinel_bits(shape: AttentionShape, spec: SpanSpec) -> Vec<u16> {
    let local = spec.position - spec.logical_start;
    let mut bits = vec![0_u16; spec.capacity * shape.n_head_kv() * shape.head_dim()];
    for head in 0..shape.n_head_kv() {
        for token in 0..spec.capacity {
            let value = if token < local {
                0x2a11
            } else if token > local {
                0x4a22
            } else {
                0x3555
            };
            let start = (head * spec.capacity + token) * shape.head_dim();
            bits[start..start + shape.head_dim()].fill(value);
        }
    }
    bits
}

fn f16_fill(elements: usize, bits: u16) -> Vec<u8> {
    (0..elements).flat_map(|_| bits.to_le_bytes()).collect()
}

fn f16_bits_bytes(bits: &[u16]) -> Vec<u8> {
    bits.iter().flat_map(|bits| bits.to_le_bytes()).collect()
}

fn read_f16_bits(
    backend: &mut leone_metal::MetalBackend,
    buffer: &leone_metal::MetalBuffer,
) -> Vec<u16> {
    let mut bits = vec![0_u16; backend.buffer_layout(buffer).elements()];
    backend.read_f16(buffer, &mut bits).expect("read F16 cache");
    bits
}
