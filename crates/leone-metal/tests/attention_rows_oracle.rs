#[path = "../../leone/tests/support/constant_attention.rs"]
mod constant_attention;
mod oracle_support;

use half::f16;
use leone::backend::{DecodeRow, DecodeRows, Rows, RowsMut};
use leone::{
    AttentionShape, Backend, BackendError, BufferLayout, KvReadSpan, KvReadView, KvWriteSpan,
    Position, PrefillNumerics, PrefillPlan,
};
use leone_metal::{MetalBackend, MetalBuffer};
use oracle_support::{
    assert_close, metal_backend, prepare_rows_workspace, read_f32, seeded_values, upload_f32,
};
use rand::{rngs::SmallRng, seq::SliceRandom, SeedableRng};
use std::time::Instant;

const SENTINEL: f32 = 19.0;
const ABSOLUTE: f32 = 3e-5;
const RELATIVE: f32 = 3e-5;

#[test]
fn long_uniform_attention_preserves_constant_values() -> Result<(), BackendError> {
    let Some(mut backend) = metal_backend() else {
        return Ok(());
    };
    constant_attention::check_long_uniform_attention(&mut backend)
}

/// Logical KV rows of one sequence and the span layout that stores them.
struct Sequence {
    keys: Vec<f32>,
    values: Vec<f32>,
    caches: Vec<(MetalBuffer, MetalBuffer)>,
    layout: Vec<(usize, usize, usize)>,
}

impl Sequence {
    /// Appends `layout` segments of (logical start, tokens, capacity).
    fn new(
        backend: &mut MetalBackend,
        shape: AttentionShape,
        seed: u32,
        layout: &[(usize, usize, usize)],
    ) -> Self {
        let projected = shape.projected_kv_elements().unwrap();
        let tokens = layout
            .iter()
            .map(|(start, len, _)| start + len)
            .max()
            .unwrap();
        let keys = seeded_values(tokens * projected, seed);
        let values = seeded_values(tokens * projected, seed ^ 0x5a5a_5a5a);
        let caches = layout
            .iter()
            .map(|&(start, len, capacity)| {
                let range = start * projected..(start + len) * projected;
                append_segment(
                    backend,
                    shape,
                    &keys[range.clone()],
                    &values[range],
                    start,
                    len,
                    capacity,
                )
            })
            .collect();
        Self {
            keys,
            values,
            caches,
            layout: layout.to_vec(),
        }
    }

    fn spans(&self) -> Vec<KvReadSpan<'_, MetalBuffer>> {
        self.caches
            .iter()
            .zip(&self.layout)
            .map(|((key, value), &(start, len, capacity))| {
                KvReadSpan::new(key, value, start, len, capacity).unwrap()
            })
            .collect()
    }
}

fn append_segment(
    backend: &mut MetalBackend,
    shape: AttentionShape,
    keys: &[f32],
    values: &[f32],
    logical_start: usize,
    tokens: usize,
    capacity: usize,
) -> (MetalBuffer, MetalBuffer) {
    let key = upload_f32(backend, keys);
    let value = upload_f32(backend, values);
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
    let target =
        KvWriteSpan::new(&mut key_cache, &mut value_cache, logical_start, capacity).unwrap();
    backend
        .kv_append_chunk_span(&key, &value, target, shape, logical_start, tokens)
        .unwrap();
    (key_cache, value_cache)
}

/// One query row: its sequence view index, position, and query values.
struct Query {
    view: usize,
    position: usize,
    values: Vec<f32>,
}

fn queries(
    shape: AttentionShape,
    view: usize,
    positions: std::ops::Range<usize>,
    seed: u32,
) -> Vec<Query> {
    let width = shape.query_elements().unwrap();
    positions
        .map(|position| Query {
            view,
            position,
            values: seeded_values(width, seed ^ position as u32)
                .into_iter()
                .map(|value| value * 0.25)
                .collect(),
        })
        .collect()
}

/// Runs `attention_decode_rows` over `queries` in order and returns every output row.
fn run_rows(
    backend: &mut MetalBackend,
    shape: AttentionShape,
    views: &[KvReadView<'_, MetalBuffer>],
    queries: &[&Query],
    shared_tokens: usize,
) -> Result<Vec<f32>, BackendError> {
    let width = shape.query_elements().unwrap();
    let mut flat: Vec<f32> = queries
        .iter()
        .flat_map(|query| query.values.clone())
        .collect();
    let active = flat.len();
    flat.extend(std::iter::repeat_n(f32::NAN, width));
    let input = upload_f32(backend, &flat);
    let mut output = upload_f32(backend, &vec![SENTINEL; active + 2 * width]);
    let rows: Vec<_> = queries
        .iter()
        .map(|query| DecodeRow {
            cache: views[query.view],
            position: Position::Host(query.position),
        })
        .collect();
    let result = backend.attention_decode_rows(DecodeRows {
        query: Rows::new(&input, queries.len(), width).unwrap(),
        output: RowsMut::new(&mut output, queries.len(), width).unwrap(),
        rows: &rows,
        shared_tokens,
        shape,
    });
    let mut values = read_f32(backend, &output, active + 2 * width);
    assert!(
        values[active..].iter().all(|value| *value == SENTINEL),
        "rows past the active rows changed"
    );
    values.truncate(active);
    if let Err(error) = &result {
        assert!(
            values.iter().all(|value| *value == SENTINEL),
            "{error} wrote output"
        );
    }
    result.map(|()| values)
}

fn run_prepared_rows(
    backend: &mut MetalBackend,
    shape: AttentionShape,
    query: &MetalBuffer,
    output: &mut MetalBuffer,
    view: KvReadView<'_, MetalBuffer>,
    queries: &[Query],
) -> Result<Vec<f32>, BackendError> {
    let width = shape.query_elements()?;
    let rows: Vec<_> = queries
        .iter()
        .map(|query| DecodeRow {
            cache: view,
            position: Position::Host(query.position),
        })
        .collect();
    let result = backend.attention_decode_rows(DecodeRows {
        query: Rows::new(query, rows.len(), width)?,
        output: RowsMut::new(output, rows.len(), width)?,
        rows: &rows,
        shared_tokens: 0,
        shape,
    });
    backend.synchronize()?;
    result?;
    Ok(read_f32(backend, output, rows.len() * width))
}

/// Runs `attention_decode_spans` for one query.
fn single_span_row(
    backend: &mut MetalBackend,
    shape: AttentionShape,
    view: KvReadView<'_, MetalBuffer>,
    query: &Query,
) -> Vec<f32> {
    let input = upload_f32(backend, &query.values);
    let mut output = upload_f32(backend, &vec![SENTINEL; query.values.len()]);
    backend
        .attention_decode_spans(
            &input,
            view,
            &mut output,
            shape,
            Position::Host(query.position),
        )
        .unwrap();
    read_f32(backend, &output, query.values.len())
}

/// Causal attention in FP64 over f16-rounded keys and values.
fn oracle(shape: AttentionShape, sequence: &Sequence, query: &Query) -> Vec<f32> {
    let group = shape.n_head() / shape.n_head_kv();
    let dim = shape.head_dim();
    let projected = shape.projected_kv_elements().unwrap();
    let rounded = |values: &[f32], index: usize| f64::from(f16::from_f32(values[index]).to_f32());
    let mut output = Vec::with_capacity(query.values.len());
    for head in 0..shape.n_head() {
        let base = (head / group) * dim;
        let scores: Vec<f64> = (0..=query.position)
            .map(|position| {
                (0..dim)
                    .map(|d| {
                        f64::from(query.values[head * dim + d])
                            * rounded(&sequence.keys, position * projected + base + d)
                    })
                    .sum::<f64>()
                    / (dim as f64).sqrt()
            })
            .collect();
        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|score| (score - maximum).exp()).collect();
        let denominator: f64 = weights.iter().sum();
        output.extend((0..dim).map(|d| {
            let total: f64 = weights
                .iter()
                .enumerate()
                .map(|(position, weight)| {
                    weight * rounded(&sequence.values, position * projected + base + d)
                })
                .sum();
            (total / denominator) as f32
        }));
    }
    output
}

fn row(values: &[f32], shape: AttentionShape, index: usize) -> &[f32] {
    let width = shape.query_elements().unwrap();
    &values[index * width..(index + 1) * width]
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

const ONE_SPAN: [(usize, usize, usize); 1] = [(0, 75, 80)];
const THREE_SPANS: [(usize, usize, usize); 3] = [(0, 20, 24), (20, 33, 40), (53, 22, 22)];
const FOUR_SPANS: [(usize, usize, usize); 4] =
    [(0, 20, 24), (20, 17, 20), (37, 18, 20), (55, 20, 24)];
const FIVE_SPANS: [(usize, usize, usize); 5] = [
    (0, 9, 9),
    (9, 16, 20),
    (25, 15, 16),
    (40, 17, 17),
    (57, 18, 30),
];
const BOUNDARY_ONE_SPAN: [(usize, usize, usize); 1] = [(0, 1025, 1025)];
const BOUNDARY_FOUR_SPANS: [(usize, usize, usize); 4] =
    [(0, 128, 160), (128, 384, 400), (512, 1, 4), (513, 512, 520)];
const BOUNDARY_FIVE_SPANS: [(usize, usize, usize); 5] = [
    (0, 128, 160),
    (128, 384, 400),
    (512, 1, 4),
    (513, 256, 300),
    (769, 256, 280),
];
const BOUNDARY_EIGHT_SPANS: [(usize, usize, usize); 8] = [
    (0, 128, 160),
    (128, 128, 144),
    (256, 128, 144),
    (384, 128, 144),
    (512, 1, 4),
    (513, 128, 144),
    (641, 128, 144),
    (769, 256, 280),
];

fn boundary_layouts() -> [&'static [(usize, usize, usize)]; 4] {
    [
        &BOUNDARY_ONE_SPAN,
        &BOUNDARY_FOUR_SPANS,
        &BOUNDARY_FIVE_SPANS,
        &BOUNDARY_EIGHT_SPANS,
    ]
}

/// Runs backend-preferred span prefill and checks the unused row capacity.
fn run_prefill(
    backend: &mut MetalBackend,
    shape: AttentionShape,
    view: KvReadView<'_, MetalBuffer>,
    queries: &[&Query],
) -> Vec<f32> {
    assert!(!queries.is_empty());
    assert!(queries
        .windows(2)
        .all(|pair| pair[1].position == pair[0].position + 1));
    let width = shape.query_elements().unwrap();
    let active = queries.len() * width;
    let mut query_values: Vec<f32> = queries
        .iter()
        .flat_map(|query| query.values.iter().copied())
        .collect();
    query_values.extend(std::iter::repeat_n(f32::NAN, width));
    let query = upload_f32(backend, &query_values);
    let mut output = upload_f32(backend, &vec![SENTINEL; active + 2 * width]);
    backend.prepare_kv_read_view(view, shape).unwrap();
    let allocations = backend.memory_accounting().allocations;
    backend
        .attention_prefill_spans(
            &query,
            view,
            &mut output,
            shape,
            queries[0].position,
            queries.len(),
        )
        .unwrap();
    backend.synchronize().unwrap();
    assert_eq!(backend.memory_accounting().allocations, allocations);
    let mut values = read_f32(backend, &output, active + 2 * width);
    assert!(values[active..]
        .iter()
        .all(|value| value.to_bits() == SENTINEL.to_bits()));
    values.truncate(active);
    let query_after = read_f32(backend, &query, query_values.len());
    assert!(query_after[active..].iter().all(|value| value.is_nan()));
    values
}

#[test]
fn prepared_prefill_attention_scratch_follows_cache_lifetime() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(2, 1, 256, 1025).unwrap();
    let baseline = backend.memory_accounting();
    let layouts = [
        vec![(0, 1025, 1025)],
        vec![
            (0, 16, 16),
            (16, 495, 495),
            (511, 1, 1),
            (512, 1, 1),
            (513, 512, 512),
        ],
    ];
    for layout in layouts {
        {
            let sequence = Sequence::new(&mut backend, shape, 0x6a, &layout);
            let spans = sequence.spans();
            let view = KvReadView::new(&spans).unwrap();
            let chunk = queries(shape, 0, 1017..1025, 0xa6);
            let refs: Vec<_> = chunk.iter().collect();
            for count in [1, 7, 8] {
                run_prefill(&mut backend, shape, view, &refs[..count]);
            }
        }
        backend.synchronize().unwrap();
        let released = backend.memory_accounting();
        assert_eq!(released.live_allocations, baseline.live_allocations);
        assert_eq!(released.live_bytes, baseline.live_bytes);
    }
}

#[test]
fn unprepared_prefill_attention_scratch_follows_cache_lifetime() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(2, 1, 256, 513).unwrap();
    let width = shape.query_elements().unwrap();
    let query = upload_f32(&mut backend, &seeded_values(2 * width, 0xb6));
    let mut output = upload_f32(&mut backend, &vec![0.0; 2 * width]);
    let baseline = backend.memory_accounting();
    {
        let sequence = Sequence::new(&mut backend, shape, 0x6b, &[(0, 513, 513)]);
        let spans = sequence.spans();
        let view = KvReadView::new(&spans).unwrap();
        backend
            .attention_prefill_spans(&query, view, &mut output, shape, 511, 2)
            .unwrap();
        backend.synchronize().unwrap();
        let allocations = backend.memory_accounting().allocations;
        backend
            .attention_prefill_spans(&query, view, &mut output, shape, 512, 1)
            .unwrap();
        backend.synchronize().unwrap();
        assert_eq!(backend.memory_accounting().allocations, allocations);
    }
    backend.synchronize().unwrap();
    let released = backend.memory_accounting();
    assert_eq!(released.live_allocations, baseline.live_allocations);
    assert_eq!(released.live_bytes, baseline.live_bytes);
}

#[test]
fn backend_preferred_span_prefill_matches_f64_oracle_and_span_layouts() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(16, 4, 256, 96).unwrap();
    let reference = Sequence::new(&mut backend, shape, 0x74, &ONE_SPAN);
    let chunk = queries(shape, 0, 67..75, 0xb4);
    let refs: Vec<_> = chunk.iter().collect();
    let expected: Vec<Vec<f32>> = chunk
        .iter()
        .map(|query| oracle(shape, &reference, query))
        .collect();
    let cases = [
        ("one span", &ONE_SPAN[..]),
        ("three spans", &THREE_SPANS[..]),
        ("four spans", &FOUR_SPANS[..]),
        ("five spans", &FIVE_SPANS[..]),
    ];
    let mut baseline = None;
    for &(label, layout) in &cases {
        let sequence = Sequence::new(&mut backend, shape, 0x74, layout);
        let spans = sequence.spans();
        let actual = run_prefill(&mut backend, shape, KvReadView::new(&spans).unwrap(), &refs);
        for (index, expected) in expected.iter().enumerate() {
            assert_close(
                &format!("{label} row {index}"),
                row(&actual, shape, index),
                expected,
                ABSOLUTE,
                RELATIVE,
            );
        }
        let actual_bits = bits(&actual);
        if let Some(reference_bits) = &baseline {
            assert_eq!(&actual_bits, reference_bits, "{label} arithmetic");
        } else {
            baseline = Some(actual_bits);
        }
    }
}

#[test]
fn rows_and_prefill_are_bitwise_invariant_across_boundary_span_layouts() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(2, 1, 256, 1025).unwrap();
    let width = shape.query_elements().unwrap();
    let plan = PrefillPlan::new(
        8,
        shape.max_context(),
        shape.n_head(),
        shape.n_head_kv(),
        shape.head_dim(),
        width,
        width,
        width,
    )
    .unwrap();
    assert_eq!(plan.numerics(), PrefillNumerics::BackendPreferred);
    backend.prepare_prefill(plan).unwrap();

    let reference = Sequence::new(&mut backend, shape, 0x7b, &BOUNDARY_ONE_SPAN);
    let mut decode = queries(shape, 0, 509..515, 0xc7);
    decode.extend(queries(shape, 0, 1023..1025, 0xc7));
    let decode_refs: Vec<_> = decode.iter().collect();
    let partition = queries(shape, 0, 509..515, 0xc7);
    let tail = queries(shape, 0, 1023..1025, 0xc7);
    let partition_refs: Vec<_> = partition.iter().collect();
    let tail_refs: Vec<_> = tail.iter().collect();
    let mut decode_baseline = None;
    let mut prefill_baseline = None;

    for (layout_index, layout) in boundary_layouts().into_iter().enumerate() {
        let sequence = Sequence::new(&mut backend, shape, 0x7b, layout);
        let spans = sequence.spans();
        let view = KvReadView::new(&spans).unwrap();
        backend.prepare_kv_read_view(view, shape).unwrap();
        let views = [view];
        let actual = run_rows(&mut backend, shape, &views, &decode_refs, 0).unwrap();
        for &index in &[2, 3, 4, 6, 7] {
            assert_close(
                &format!(
                    "decode layout {layout_index} position {}",
                    decode[index].position
                ),
                row(&actual, shape, index),
                &oracle(shape, &reference, &decode[index]),
                ABSOLUTE,
                RELATIVE,
            );
        }
        let actual_bits = bits(&actual);
        if let Some(expected) = &decode_baseline {
            assert_eq!(&actual_bits, expected, "decode layout {layout_index}");
        } else {
            decode_baseline = Some(actual_bits);
        }

        let mut prefill = run_prefill(&mut backend, shape, view, &partition_refs);
        prefill.extend(run_prefill(&mut backend, shape, view, &tail_refs));
        for &index in &[2, 3, 4, 6, 7] {
            let query = if index < partition.len() {
                &partition[index]
            } else {
                &tail[index - partition.len()]
            };
            assert_close(
                &format!("prefill layout {layout_index} position {}", query.position),
                row(&prefill, shape, index),
                &oracle(shape, &reference, query),
                ABSOLUTE,
                RELATIVE,
            );
        }
        let actual_bits = bits(&prefill);
        if let Some(expected) = &prefill_baseline {
            assert_eq!(&actual_bits, expected, "prefill layout {layout_index}");
        } else {
            prefill_baseline = Some(actual_bits);
        }
    }
}

fn check_prepared_gathered_case(
    backend: &mut MetalBackend,
    shape: AttentionShape,
    sequence: &Sequence,
    full_view: KvReadView<'_, MetalBuffer>,
    prepared_view: KvReadView<'_, MetalBuffer>,
    label: &str,
) {
    let width = shape.query_elements().unwrap();
    let boundary = queries(shape, 0, 511..514, 0xd1);
    let endpoint = queries(shape, 0, 1024..1025, 0xd1);
    let query_values: Vec<_> = boundary
        .iter()
        .flat_map(|query| query.values.iter().copied())
        .collect();
    let query = upload_f32(backend, &query_values);
    let endpoint_query = upload_f32(backend, &endpoint[0].values);
    let mut output = upload_f32(backend, &vec![SENTINEL; 3 * width]);
    let mut endpoint_output = upload_f32(backend, &vec![SENTINEL; width]);

    backend.prepare_kv_read_view(prepared_view, shape).unwrap();
    backend.synchronize().unwrap();
    let prepared = backend.memory_accounting();
    let actual =
        run_prepared_rows(backend, shape, &query, &mut output, full_view, &boundary).unwrap();
    let after_multirow = backend.memory_accounting();
    assert_eq!(
        after_multirow.allocations, prepared.allocations,
        "{label} multirow gathered decode allocated"
    );
    assert_eq!(
        after_multirow.live_bytes, prepared.live_bytes,
        "{label} multirow gathered decode changed live bytes"
    );
    for &index in &[0, 1, 2] {
        assert_close(
            &format!("{label} row position {}", boundary[index].position),
            row(&actual, shape, index),
            &oracle(shape, sequence, &boundary[index]),
            ABSOLUTE,
            RELATIVE,
        );
    }

    let endpoint_actual = run_prepared_rows(
        backend,
        shape,
        &endpoint_query,
        &mut endpoint_output,
        full_view,
        &endpoint,
    )
    .unwrap();
    let after_singleton = backend.memory_accounting();
    assert_eq!(
        after_singleton.allocations, prepared.allocations,
        "{label} singleton gathered decode allocated"
    );
    assert_eq!(
        after_singleton.live_bytes, prepared.live_bytes,
        "{label} singleton gathered decode changed live bytes"
    );
    assert_close(
        &format!("{label} gathered endpoint"),
        &endpoint_actual,
        &oracle(shape, sequence, &endpoint[0]),
        ABSOLUTE,
        RELATIVE,
    );
}

#[test]
fn prepared_gathered_decode_rows_reuse_scratch() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(2, 1, 256, 1025).unwrap();
    prepare_rows_workspace(&mut backend, shape, 3);
    let baseline = backend.memory_accounting();

    for layout in [&BOUNDARY_FIVE_SPANS[..], &BOUNDARY_EIGHT_SPANS[..]] {
        {
            let sequence = Sequence::new(&mut backend, shape, 0x7d, layout);
            let spans = sequence.spans();
            let full_view = KvReadView::new(&spans).unwrap();
            assert!(spans.len() > 4);

            let direct_view = KvReadView::new(&spans[..4]).unwrap();
            assert!(direct_view.mapped_tokens() < full_view.mapped_tokens());
            check_prepared_gathered_case(
                &mut backend,
                shape,
                &sequence,
                full_view,
                direct_view,
                "direct preparation",
            );

            let mut prepared_spans = spans.clone();
            let last = *prepared_spans.last().unwrap();
            let last = KvReadSpan::new(
                last.key(),
                last.value(),
                last.logical_start(),
                1,
                last.capacity_token_count(),
            )
            .unwrap();
            *prepared_spans.last_mut().unwrap() = last;
            let prepared_view = KvReadView::new(&prepared_spans).unwrap();
            assert!(prepared_view.mapped_tokens() < full_view.mapped_tokens());
            check_prepared_gathered_case(
                &mut backend,
                shape,
                &sequence,
                full_view,
                prepared_view,
                "shortened gathered preparation",
            );
        }
        backend.synchronize().unwrap();
        let released = backend.memory_accounting();
        assert_eq!(released.live_allocations, baseline.live_allocations);
        assert_eq!(released.live_bytes, baseline.live_bytes);
    }
}

#[test]
fn backend_preferred_span_prefill_chunk_lengths_match_f64_oracle() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(2, 1, 256, 32768).unwrap();
    let sequence = Sequence::new(
        &mut backend,
        shape,
        0x78,
        &[(0, shape.max_context(), shape.max_context())],
    );
    let spans = sequence.spans();
    let view = KvReadView::new(&spans).unwrap();
    let width = shape.query_elements().unwrap();
    let plan = PrefillPlan::new(
        8,
        shape.max_context(),
        shape.n_head(),
        shape.n_head_kv(),
        shape.head_dim(),
        width,
        width,
        width,
    )
    .unwrap();
    assert_eq!(plan.numerics(), PrefillNumerics::BackendPreferred);
    backend.prepare_prefill(plan).unwrap();

    for &(tokens, label) in &[(1, "single row"), (7, "partial tile"), (8, "full tile")] {
        let chunk = queries(shape, 0, 512..512 + tokens, 0xb8);
        let refs: Vec<_> = chunk.iter().collect();
        let actual = run_prefill(&mut backend, shape, view, &refs);
        for (index, query) in chunk.iter().enumerate() {
            assert_close(
                &format!("{label} position {}", query.position),
                row(&actual, shape, index),
                &oracle(shape, &sequence, query),
                ABSOLUTE,
                RELATIVE,
            );
        }
    }
}

#[test]
fn backend_preferred_span_prefill_split_runs_are_bitwise_invariant() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    for context in [8192, 32768] {
        let shape = AttentionShape::new(2, 1, 256, context).unwrap();
        let sequence = Sequence::new(
            &mut backend,
            shape,
            0x75 ^ context as u32,
            &[(0, context, context)],
        );
        let spans = sequence.spans();
        let view = KvReadView::new(&spans).unwrap();
        for &(start, tokens) in &[(509, 6), (context - 3, 3)] {
            let chunk = queries(shape, 0, start..start + tokens, 0xc5 ^ start as u32);
            let refs: Vec<_> = chunk.iter().collect();
            let whole = run_prefill(&mut backend, shape, view, &refs);
            let mut split = Vec::with_capacity(whole.len());
            for query in &refs {
                split.extend(run_prefill(
                    &mut backend,
                    shape,
                    view,
                    std::slice::from_ref(query),
                ));
            }
            assert_eq!(
                bits(&whole),
                bits(&split),
                "context {context}, start {start}"
            );
            for index in if start == 509 { vec![2, 3, 4] } else { vec![2] } {
                assert_close(
                    &format!("context {context} position {}", chunk[index].position),
                    row(&whole, shape, index),
                    &oracle(shape, &sequence, &chunk[index]),
                    ABSOLUTE,
                    RELATIVE,
                );
            }
        }
        if context == 32768 {
            check_prefill_sub_runs(&mut backend, shape, &sequence, view);
        }
    }
}

fn check_prefill_sub_runs(
    backend: &mut MetalBackend,
    shape: AttentionShape,
    sequence: &Sequence,
    view: KvReadView<'_, MetalBuffer>,
) {
    let end = shape.max_context();
    let chunk = queries(shape, 0, end - 513..end, 0xe5);
    let refs: Vec<_> = chunk.iter().collect();
    let whole = run_prefill(backend, shape, view, &refs);
    // This shape holds 504 rows per sub-run at 32K keys.
    for index in [0, 1, 503, 504, 512] {
        let alone = run_prefill(backend, shape, view, &refs[index..=index]);
        assert_eq!(bits(row(&whole, shape, index)), bits(&alone), "row {index}");
    }
    for index in [0, 512] {
        assert_close(
            &format!("sub-run position {}", chunk[index].position),
            row(&whole, shape, index),
            &oracle(shape, sequence, &chunk[index]),
            ABSOLUTE,
            RELATIVE,
        );
    }
}

fn profile_prefill_case(backend: &mut MetalBackend, context: usize) {
    let shape = AttentionShape::new(16, 4, 256, context).unwrap();
    let rows = 256;
    let sequence = Sequence::new(
        backend,
        shape,
        0x76 ^ context as u32,
        &[(0, context, context)],
    );
    let spans = sequence.spans();
    let view = KvReadView::new(&spans).unwrap();
    let chunk = queries(shape, 0, context - rows..context, 0xd6 ^ context as u32);
    let query_values: Vec<f32> = chunk
        .iter()
        .flat_map(|query| query.values.iter().copied())
        .collect();
    let query = upload_f32(backend, &query_values);
    let mut output = backend
        .allocate(BufferLayout::f32(query_values.len()).unwrap())
        .unwrap();
    backend.prepare_kv_read_view(view, shape).unwrap();
    for _ in 0..2 {
        backend.synchronize().unwrap();
        backend
            .attention_prefill_spans(&query, view, &mut output, shape, context - rows, rows)
            .unwrap();
        backend.synchronize().unwrap();
    }
    let allocations = backend.memory_accounting().allocations;
    let mut samples = Vec::with_capacity(5);
    for _ in 0..5 {
        backend.synchronize().unwrap();
        let started = Instant::now();
        backend
            .attention_prefill_spans(&query, view, &mut output, shape, context - rows, rows)
            .unwrap();
        backend.synchronize().unwrap();
        samples.push(started.elapsed());
    }
    assert_eq!(backend.memory_accounting().allocations, allocations);
    samples.sort_unstable();
    println!(
        "profile_head256_prefill_attention rows={rows} spans=1 context={context} median_ms={:.3}",
        samples[2].as_secs_f64() * 1_000.0
    );
}

#[test]
#[ignore = "requires an Apple GPU"]
fn profile_head256_prefill_attention() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    for context in [1024, 8192, 32768] {
        profile_prefill_case(&mut backend, context);
    }
}

#[test]
fn chunk_rows_match_f64_oracle_and_are_view_layout_invariant() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    for (heads, kv_heads, dim) in [(16, 4, 256), (8, 2, 128), (4, 4, 64), (8, 1, 96)] {
        let shape = AttentionShape::new(heads, kv_heads, dim, 96).unwrap();
        let one = Sequence::new(&mut backend, shape, 0x51, &ONE_SPAN);
        let three = Sequence::new(&mut backend, shape, 0x51, &THREE_SPANS);
        let (one_spans, three_spans) = (one.spans(), three.spans());
        let views = [
            KvReadView::new(&one_spans).unwrap(),
            KvReadView::new(&three_spans).unwrap(),
        ];
        let chunk = queries(shape, 0, 37..75, 0x77);
        let refs: Vec<_> = chunk.iter().collect();
        let actual = run_rows(&mut backend, shape, &views, &refs, 0).unwrap();
        for (index, query) in chunk.iter().enumerate() {
            let name = format!("{heads}x{kv_heads}x{dim} position {}", query.position);
            assert_close(
                &name,
                row(&actual, shape, index),
                &oracle(shape, &one, query),
                ABSOLUTE,
                RELATIVE,
            );
        }
        let moved: Vec<_> = chunk
            .iter()
            .map(|query| Query {
                view: 1,
                position: query.position,
                values: query.values.clone(),
            })
            .collect();
        let moved_refs: Vec<_> = moved.iter().collect();
        let three_actual = run_rows(&mut backend, shape, &views, &moved_refs, 0).unwrap();
        assert_eq!(
            bits(&actual),
            bits(&three_actual),
            "{heads}x{kv_heads}x{dim} span layout"
        );
    }
}

#[test]
fn rows_are_bitwise_independent_of_batch_composition() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(16, 4, 256, 96).unwrap();
    let first = Sequence::new(&mut backend, shape, 0x61, &THREE_SPANS);
    let second = Sequence::new(&mut backend, shape, 0x62, &ONE_SPAN);
    let five_spans = Sequence::new(&mut backend, shape, 0x63, &FIVE_SPANS);
    let reference = Sequence::new(&mut backend, shape, 0x63, &ONE_SPAN);
    let spans = [
        first.spans(),
        second.spans(),
        five_spans.spans(),
        reference.spans(),
    ];
    let views: Vec<_> = spans
        .iter()
        .map(|spans| KvReadView::new(spans).unwrap())
        .collect();
    let mut all = queries(shape, 0, 30..75, 0x81);
    all.extend(queries(shape, 1, 0..75, 0x82));
    all.extend(queries(shape, 2, 70..75, 0x83));
    let alone: Vec<Vec<f32>> = all
        .iter()
        .map(|query| run_rows(&mut backend, shape, &views, &[query], 0).unwrap())
        .collect();
    for (query, alone) in all.iter().zip(&alone).filter(|(query, _)| query.view == 2) {
        let expected = oracle(shape, &reference, query);
        let layout_query = Query {
            view: 3,
            position: query.position,
            values: query.values.clone(),
        };
        let layout = run_rows(&mut backend, shape, &views, &[&layout_query], 0).unwrap();
        assert_close(
            &format!("five-span native row {}", query.position),
            alone,
            &expected,
            ABSOLUTE,
            RELATIVE,
        );
        assert_eq!(
            bits(alone),
            bits(&layout),
            "five-span native layout row {}",
            query.position
        );
    }
    let mut rng = SmallRng::seed_from_u64(0x91);
    let mut orders: Vec<Vec<usize>> = vec![(0..all.len()).collect()];
    for _ in 0..4 {
        let mut order: Vec<usize> = (0..all.len()).collect();
        order.shuffle(&mut rng);
        orders.push(order);
    }
    orders.push((0..45).chain(120..125).chain(45..120).collect());
    for order in &orders {
        let refs: Vec<_> = order.iter().map(|&index| &all[index]).collect();
        let actual = run_rows(&mut backend, shape, &views, &refs, 0).unwrap();
        for (slot, &index) in order.iter().enumerate() {
            assert_eq!(
                bits(row(&actual, shape, slot)),
                bits(&alone[index]),
                "row {index} in slot {slot}"
            );
        }
    }
}

#[test]
fn long_chunk_split_runs_match_one_run_and_oracle() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(16, 4, 256, 1200).unwrap();
    let sequence = Sequence::new(&mut backend, shape, 0x71, &[(0, 1100, 1200)]);
    let spans = sequence.spans();
    let views = [KvReadView::new(&spans).unwrap()];
    let chunk = queries(shape, 0, 76..1100, 0xa1);
    let refs: Vec<_> = chunk.iter().collect();
    let whole = run_rows(&mut backend, shape, &views, &refs, 0).unwrap();
    let mut split = run_rows(&mut backend, shape, &views, &refs[..333], 0).unwrap();
    split.extend(run_rows(&mut backend, shape, &views, &refs[333..], 0).unwrap());
    assert_eq!(bits(&whole), bits(&split), "split runs");
    for index in [0, 1, 7, 8, 332, 333, 511, 1023] {
        let name = format!("long chunk row {index}");
        let expected = oracle(shape, &sequence, &chunk[index]);
        assert_close(
            &name,
            row(&whole, shape, index),
            &expected,
            ABSOLUTE,
            RELATIVE,
        );
    }
}

#[test]
fn shared_prefix_claim_and_positions_are_checked_before_writes() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(8, 2, 128, 96).unwrap();
    let first = Sequence::new(&mut backend, shape, 0x41, &THREE_SPANS);
    let other = Sequence::new(&mut backend, shape, 0x42, &THREE_SPANS);
    let first_spans = first.spans();
    let mut shared = first_spans[..2].to_vec();
    let suffix = other.spans();
    shared.push(suffix[2]);
    let other_spans = other.spans();
    let views = [
        KvReadView::new(&first_spans).unwrap(),
        KvReadView::new(&shared).unwrap(),
        KvReadView::new(&other_spans).unwrap(),
    ];
    let mut rows = queries(shape, 0, 60..64, 0xb1);
    rows.extend(queries(shape, 1, 60..64, 0xb2));
    let refs: Vec<_> = rows.iter().collect();
    let plain = run_rows(&mut backend, shape, &views, &refs, 0).unwrap();
    for tokens in [1, 20, 53] {
        let claimed = run_rows(&mut backend, shape, &views, &refs, tokens).unwrap();
        assert_eq!(bits(&plain), bits(&claimed), "shared_tokens {tokens}");
    }
    for tokens in [54, 76] {
        let error = run_rows(&mut backend, shape, &views, &refs, tokens).unwrap_err();
        assert!(matches!(error, BackendError::Operation { .. }), "{error}");
    }
    let mut mixed = queries(shape, 0, 60..62, 0xb3);
    mixed.extend(queries(shape, 2, 60..62, 0xb4));
    let mixed_refs: Vec<_> = mixed.iter().collect();
    let error = run_rows(&mut backend, shape, &views, &mixed_refs, 1).unwrap_err();
    assert!(matches!(error, BackendError::Operation { .. }), "{error}");
    let mut late = queries(shape, 0, 70..76, 0xb5);
    late.rotate_right(1);
    let late_refs: Vec<_> = late.iter().collect();
    let error = run_rows(&mut backend, shape, &views, &late_refs, 0).unwrap_err();
    assert!(
        matches!(error, BackendError::PositionOutOfBounds { .. }),
        "{error}"
    );
}

#[test]
fn unsupported_shapes_match_single_row_span_attention() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    for (heads, kv_heads, dim) in [(4, 2, 40), (16, 1, 64), (2, 1, 288)] {
        let shape = AttentionShape::new(heads, kv_heads, dim, 96).unwrap();
        let sequence = Sequence::new(&mut backend, shape, 0x31, &THREE_SPANS);
        let spans = sequence.spans();
        let views = [KvReadView::new(&spans).unwrap()];
        let chunk = queries(shape, 0, 50..60, 0xc1);
        let refs: Vec<_> = chunk.iter().collect();
        let actual = run_rows(&mut backend, shape, &views, &refs, 0).unwrap();
        for (index, query) in chunk.iter().enumerate() {
            let expected = single_span_row(&mut backend, shape, views[0], query);
            assert_eq!(
                bits(row(&actual, shape, index)),
                bits(&expected),
                "{heads}x{kv_heads}x{dim} row {index}"
            );
        }
    }
}

#[test]
fn sub_runs_and_partitions_keep_single_row_bits() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = AttentionShape::new(16, 4, 256, 8200).unwrap();
    let sequence = Sequence::new(
        &mut backend,
        shape,
        0x72,
        &[(0, 4000, 4000), (4000, 4200, 4200)],
    );
    let spans = sequence.spans();
    let views = [KvReadView::new(&spans).unwrap()];
    let chunk = queries(shape, 0, 7900..8200, 0xa2);
    let refs: Vec<_> = chunk.iter().collect();
    let whole = run_rows(&mut backend, shape, &views, &refs, 0).unwrap();
    for index in [0, 1, 231, 232, 233, 299] {
        let alone = run_rows(&mut backend, shape, &views, &refs[index..=index], 0).unwrap();
        assert_eq!(bits(row(&whole, shape, index)), bits(&alone), "row {index}");
        let expected = oracle(shape, &sequence, &chunk[index]);
        assert_close(
            &format!("8K row {index}"),
            &alone,
            &expected,
            ABSOLUTE,
            RELATIVE,
        );
    }
    for position in [511, 512, 1023, 1024, 3999, 4000] {
        let query = queries(shape, 0, position..position + 1, 0xa3);
        let alone = run_rows(&mut backend, shape, &views, &[&query[0]], 0).unwrap();
        let expected = oracle(shape, &sequence, &query[0]);
        assert_close(
            &format!("decode {position}"),
            &alone,
            &expected,
            ABSOLUTE,
            RELATIVE,
        );
    }
}
