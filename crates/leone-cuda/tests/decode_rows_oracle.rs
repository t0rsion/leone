#[path = "../../leone/tests/support/span_position_cases.rs"]
mod span_position_cases;

mod support;

use half::f16;
use leone::backend::{DecodeRow, DecodeRows, LogitRows, RowWorkspacePlan, Rows, RowsMut};
use leone::{
    AttentionShape, Backend, BackendError, BufferLayout, GatedDeltaShape, KvReadSpan, KvReadView,
    Position, RecurrentShape,
};
use leone_cuda::{CudaBackend, CudaBuffer, CudaDecodeRowStats};
use support::{read_f32 as read, upload_f32};

// F16 K,V lie in [-1,1]; FP32 queries alternate heads in [-0.5,0.5] and [-6,6].
const MAX_ABS_ERROR: f64 = 1e-5;
type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

struct Span {
    start: usize,
    tokens: usize,
    capacity: usize,
    key: CudaBuffer,
    value: CudaBuffer,
    host_key: Vec<f64>,
    host_value: Vec<f64>,
}

struct Case {
    shape: AttentionShape,
    spans: Vec<Span>,
    views: Vec<Vec<usize>>,
    positions: Vec<usize>,
    queries: Vec<f32>,
    shared: usize,
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn length(&mut self, limit: usize) -> usize {
        1 + self.next() as usize % limit
    }

    fn value(&mut self) -> f32 {
        (self.next() >> 8) as f32 / 8_388_608.0 - 1.0
    }
}

fn cache_values(
    shape: AttentionShape,
    tokens: usize,
    capacity: usize,
    rng: &mut Random,
) -> Vec<f16> {
    let mut values = vec![f16::from_bits(0x7e00); shape.n_head_kv() * capacity * shape.head_dim()];
    for head in 0..shape.n_head_kv() {
        for token in 0..tokens {
            for dim in 0..shape.head_dim() {
                values[(head * capacity + token) * shape.head_dim() + dim] =
                    f16::from_f32(rng.value());
            }
        }
    }
    values
}

fn upload_cache(backend: &mut CudaBackend, values: &[f16]) -> TestResult<CudaBuffer> {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    Ok(backend.upload(BufferLayout::f16(values.len())?, &bytes)?)
}

fn span(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    start: usize,
    tokens: usize,
    rng: &mut Random,
) -> TestResult<Span> {
    span_with_capacity(backend, shape, start, tokens, tokens + 64, rng)
}

fn span_with_capacity(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    start: usize,
    tokens: usize,
    capacity: usize,
    rng: &mut Random,
) -> TestResult<Span> {
    let key = cache_values(shape, tokens, capacity, rng);
    let value = cache_values(shape, tokens, capacity, rng);
    Ok(Span {
        start,
        tokens,
        capacity,
        key: upload_cache(backend, &key)?,
        value: upload_cache(backend, &value)?,
        host_key: key.iter().map(|v| v.to_f64()).collect(),
        host_value: value.iter().map(|v| v.to_f64()).collect(),
    })
}

fn queries(shape: AttentionShape, rows: usize, rng: &mut Random) -> Vec<f32> {
    (0..rows * shape.n_head() * shape.head_dim())
        .map(|index| {
            let scale = if (index / shape.head_dim()).is_multiple_of(2) {
                0.5
            } else {
                6.0
            };
            scale * rng.value()
        })
        .collect()
}

fn make_case(
    backend: &mut CudaBackend,
    rows: usize,
    dim: usize,
    heads: usize,
    seed: u64,
) -> TestResult<Case> {
    let shape = AttentionShape::new(heads, heads / 4, dim, 4096)?;
    let mut rng = Random(seed);
    let first = rng.length(530);
    let second = rng.length(80);
    let shared = first + second;
    let mut spans = vec![
        span(backend, shape, 0, first, &mut rng)?,
        span(backend, shape, first, second, &mut rng)?,
    ];
    let mut views = Vec::new();
    let mut positions = Vec::new();
    for row in 0..rows {
        let mut view = vec![0, 1];
        let suffix = rng.length(350);
        let tail = rng.length(95);
        view.push(spans.len());
        spans.push(span(backend, shape, shared, suffix, &mut rng)?);
        view.push(spans.len());
        spans.push(span(backend, shape, shared + suffix, tail, &mut rng)?);
        // Early rows leave entire suffix tiles empty; odd rows stop inside the last span.
        let position = match row % 3 {
            0 => shared - 1,
            1 => shared + suffix + tail / 2,
            _ => shared + suffix + tail - 1,
        };
        views.push(view);
        positions.push(position);
    }
    Ok(Case {
        shape,
        spans,
        views,
        positions,
        queries: queries(shape, rows, &mut rng),
        shared,
    })
}

impl Case {
    fn width(&self) -> usize {
        self.shape.n_head() * self.shape.head_dim()
    }

    fn selected_queries(&self, selection: &[usize]) -> Vec<f32> {
        selection
            .iter()
            .flat_map(|&r| {
                self.queries[r * self.width()..(r + 1) * self.width()]
                    .iter()
                    .copied()
            })
            .collect()
    }

    fn views(&self, selection: &[usize]) -> TestResult<Vec<Vec<KvReadSpan<'_, CudaBuffer>>>> {
        selection
            .iter()
            .map(|&row| {
                self.views[row]
                    .iter()
                    .map(|&id| {
                        let span = &self.spans[id];
                        Ok(KvReadSpan::new(
                            &span.key,
                            &span.value,
                            span.start,
                            span.tokens,
                            span.capacity,
                        )?)
                    })
                    .collect()
            })
            .collect()
    }

    fn device_positions(
        &self,
        backend: &mut CudaBackend,
        selection: &[usize],
    ) -> TestResult<Vec<CudaBuffer>> {
        selection
            .iter()
            .map(|&row| {
                Ok(backend.upload(
                    BufferLayout::u32(1)?,
                    &(self.positions[row] as u32).to_le_bytes(),
                )?)
            })
            .collect()
    }

    fn decode_rows<'a>(
        &self,
        selection: &[usize],
        views: &'a [Vec<KvReadSpan<'a, CudaBuffer>>],
        positions: &'a [CudaBuffer],
        device: bool,
    ) -> Result<Vec<DecodeRow<'a, CudaBuffer>>, BackendError> {
        selection
            .iter()
            .enumerate()
            .map(|(index, &row)| {
                Ok(DecodeRow {
                    cache: KvReadView::new(&views[index])?,
                    position: if device {
                        Position::Device(&positions[index])
                    } else {
                        Position::Host(self.positions[row])
                    },
                })
            })
            .collect()
    }

    fn launch(
        &self,
        backend: &mut CudaBackend,
        selection: &[usize],
        shared: usize,
        device: bool,
        output: &mut CudaBuffer,
    ) -> TestResult {
        let query = upload_f32(backend, &self.selected_queries(selection))?;
        let views = self.views(selection)?;
        let positions = self.device_positions(backend, selection)?;
        let rows = self.decode_rows(selection, &views, &positions, device)?;
        backend.attention_decode_rows(DecodeRows {
            query: Rows::new(&query, rows.len(), self.width())?,
            output: RowsMut::new(output, rows.len(), self.width())?,
            rows: &rows,
            shared_tokens: shared,
            shape: self.shape,
        })?;
        // Inputs remain live until the checked stream completes.
        backend.synchronize()?;
        Ok(())
    }

    fn run(
        &self,
        backend: &mut CudaBackend,
        selection: &[usize],
        shared: usize,
        device: bool,
    ) -> TestResult<Vec<f32>> {
        let elements = selection.len() * self.width();
        let mut output = upload_f32(backend, &vec![17.0; elements])?;
        self.launch(backend, selection, shared, device, &mut output)?;
        read(backend, &output, elements)
    }

    fn logical_kv(&self, row: usize, head: usize) -> (Vec<&[f64]>, Vec<&[f64]>) {
        let dim = self.shape.head_dim();
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for &id in &self.views[row] {
            let span = &self.spans[id];
            for token in 0..span.tokens {
                if span.start + token > self.positions[row] {
                    break;
                }
                let start = (head * span.capacity + token) * dim;
                keys.push(&span.host_key[start..start + dim]);
                values.push(&span.host_value[start..start + dim]);
            }
        }
        (keys, values)
    }

    fn oracle(&self, row: usize) -> Vec<f64> {
        let mut result = Vec::with_capacity(self.width());
        let dim = self.shape.head_dim();
        for head in 0..self.shape.n_head() {
            let start = row * self.width() + head * dim;
            let query = &self.queries[start..start + dim];
            let (keys, values) = self.logical_kv(row, head / 4);
            result.extend(oracle_head(query, &keys, &values));
        }
        result
    }
}

fn oracle_head(query: &[f32], keys: &[&[f64]], values: &[&[f64]]) -> Vec<f64> {
    let scale = (query.len() as f64).sqrt().recip();
    let scores: Vec<_> = keys
        .iter()
        .map(|key| {
            query
                .iter()
                .zip(*key)
                .map(|(&q, &k)| f64::from(q) * k)
                .sum::<f64>()
                * scale
        })
        .collect();
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<_> = scores.iter().map(|score| (score - maximum).exp()).collect();
    let sum: f64 = weights.iter().sum();
    (0..query.len())
        .map(|dim| {
            weights
                .iter()
                .zip(values)
                .map(|(weight, value)| weight * value[dim])
                .sum::<f64>()
                / sum
        })
        .collect()
}

fn assert_oracle(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && (f64::from(a) - e).abs() <= MAX_ABS_ERROR,
            "element {index}: actual {a}, FP64 {e}, tolerance {MAX_ABS_ERROR}"
        );
    }
}

fn assert_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "element {index}: {a} != {e}");
    }
}

fn subspan_with_capacity(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    source: &Span,
    source_start: usize,
    start: usize,
    tokens: usize,
    extra_capacity: usize,
) -> TestResult<Span> {
    let capacity = tokens + extra_capacity;
    let dim = shape.head_dim();
    let mut key = vec![f16::from_bits(0x7e00); shape.n_head_kv() * capacity * dim];
    let mut value = vec![f16::from_bits(0x7e00); shape.n_head_kv() * capacity * dim];
    for head in 0..shape.n_head_kv() {
        for token in 0..tokens {
            let source_index = (head * source.capacity + source_start + token) * dim;
            let target_start = (head * capacity + token) * dim;
            for dimension in 0..dim {
                key[target_start + dimension] =
                    f16::from_f64(source.host_key[source_index + dimension]);
                value[target_start + dimension] =
                    f16::from_f64(source.host_value[source_index + dimension]);
            }
        }
    }
    Ok(Span {
        start,
        tokens,
        capacity,
        key: upload_cache(backend, &key)?,
        value: upload_cache(backend, &value)?,
        host_key: key.iter().map(|v| v.to_f64()).collect(),
        host_value: value.iter().map(|v| v.to_f64()).collect(),
    })
}

fn span_partition_case(
    backend: &mut CudaBackend,
    dim: usize,
    boundaries: &[usize],
    seed: u64,
) -> TestResult<Case> {
    let shape = AttentionShape::new(16, 4, dim, 16_384)?;
    let mut rng = Random(seed);
    let mut spans = Vec::new();
    let mut views = Vec::new();
    let mut positions = Vec::new();
    let mut query_values = Vec::new();
    for (index, &boundary) in boundaries.iter().enumerate() {
        let (full_tokens, partition_tokens, position) = if boundary == 12 {
            (44, 4, 12)
        } else if boundary == 200 {
            (300, 4, 200)
        } else {
            let tokens = boundary + 37;
            (tokens, 37, tokens - 1)
        };
        let full = span(backend, shape, 0, full_tokens, &mut rng)?;
        let first_id = spans.len();
        let first = subspan_with_capacity(backend, shape, &full, 0, 0, boundary, 13 + index)?;
        let second_id = first_id + 1;
        let second = subspan_with_capacity(
            backend,
            shape,
            &full,
            boundary,
            boundary,
            partition_tokens,
            91 + index,
        )?;
        let full_id = first_id + 2;
        spans.extend([first, second, full]);
        views.push(vec![full_id]);
        views.push(vec![first_id, second_id]);
        positions.extend([position, position]);
        let query = queries(shape, 1, &mut rng);
        query_values.extend_from_slice(&query);
        query_values.extend_from_slice(&query);
    }
    Ok(Case {
        shape,
        spans,
        views,
        positions,
        queries: query_values,
        shared: 0,
    })
}

struct LayoutCase {
    whole: Case,
    many: Case,
    shared_boundaries: Vec<usize>,
}

fn many_layout_positions(rows: usize) -> Vec<usize> {
    (0..rows)
        .map(|row| {
            let tail = 64 + row * 8;
            match row % 3 {
                0 => 199,
                1 => 543 + tail / 2,
                _ => 543 + tail - 1,
            }
        })
        .collect()
}

fn append_common_many_spans(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    source: &Span,
) -> TestResult<(Vec<Span>, Vec<usize>, usize)> {
    let common_lengths = [200, 56, 257];
    let mut many_spans = Vec::new();
    let mut common_views = Vec::new();
    let mut start = 0;
    for (index, &tokens) in common_lengths.iter().enumerate() {
        let id = many_spans.len();
        many_spans.push(subspan_with_capacity(
            backend,
            shape,
            source,
            start,
            start,
            tokens,
            7 + index * 11,
        )?);
        common_views.push(id);
        start += tokens;
    }
    for index in 0..30 {
        let id = many_spans.len();
        many_spans.push(subspan_with_capacity(
            backend,
            shape,
            source,
            start,
            start,
            1,
            13 + index,
        )?);
        common_views.push(id);
        start += 1;
    }
    Ok((many_spans, common_views, start))
}

fn append_many_tail_spans(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    source: &Span,
    spans: &mut Vec<Span>,
    rows: usize,
    common_end: usize,
    common_views: &[usize],
) -> TestResult<Vec<Vec<usize>>> {
    let mut views = Vec::with_capacity(rows);
    for row in 0..rows {
        let tail = 64 + row * 8;
        let tail_id = spans.len();
        spans.push(subspan_with_capacity(
            backend,
            shape,
            source,
            common_end,
            common_end,
            tail,
            19 + row * 3,
        )?);
        let mut view = common_views.to_vec();
        view.push(tail_id);
        views.push(view);
    }
    Ok(views)
}

fn push_source_subspan(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    source: &Span,
    spans: &mut Vec<Span>,
    view: &mut Vec<usize>,
    spec: (usize, usize, usize),
) -> TestResult {
    let (start, tokens, extra_capacity) = spec;
    let id = spans.len();
    spans.push(subspan_with_capacity(
        backend,
        shape,
        source,
        start,
        start,
        tokens,
        extra_capacity,
    )?);
    view.push(id);
    Ok(())
}

fn targeted_many_layout(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    source: &Span,
) -> TestResult<(Vec<Span>, Vec<usize>)> {
    let mut spans = Vec::new();
    let mut view = Vec::new();
    let mut start = 0;
    for &(tokens, extra_capacity) in &[(200, 7), (56, 11), (257, 15), (487, 19), (3097, 23)] {
        push_source_subspan(
            backend,
            shape,
            source,
            &mut spans,
            &mut view,
            (start, tokens, extra_capacity),
        )?;
        start += tokens;
    }
    for index in 0..30 {
        push_source_subspan(
            backend,
            shape,
            source,
            &mut spans,
            &mut view,
            (start, 1, 31 + index),
        )?;
        start += 1;
    }
    push_source_subspan(
        backend,
        shape,
        source,
        &mut spans,
        &mut view,
        (start, 8192 - start, 37),
    )?;
    start += 8192 - start;
    assert_eq!(start, 8192);
    Ok((spans, view))
}

fn targeted_whole_layout(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    source: &Span,
    mapped_ends: &[usize],
) -> TestResult<(Vec<Span>, Vec<Vec<usize>>)> {
    let mut spans = Vec::new();
    let mut views = Vec::with_capacity(mapped_ends.len());
    for &end in mapped_ends {
        let mut view = Vec::new();
        push_source_subspan(backend, shape, source, &mut spans, &mut view, (0, end, 0))?;
        views.push(view);
    }
    Ok((spans, views))
}

fn targeted_tree_layout_case(backend: &mut CudaBackend) -> TestResult<LayoutCase> {
    let shape = AttentionShape::new(16, 4, 256, 131_072)?;
    let mut rng = Random(0x72a1_4e39);
    let source = span_with_capacity(backend, shape, 0, 131_072, 131_072, &mut rng)?;
    let positions = vec![255, 256, 1023, 4095, 8191, 4095, 8191, 4095];
    let mapped_ends = [
        8192, 16_384, 32_768, 65_536, 131_072, 65_536, 131_072, 65_536,
    ];
    let (whole_spans, whole_views) = targeted_whole_layout(backend, shape, &source, &mapped_ends)?;
    let (many_spans, many_view) = targeted_many_layout(backend, shape, &source)?;
    let queries = queries(shape, positions.len(), &mut rng);
    Ok(LayoutCase {
        whole: Case {
            shape,
            spans: whole_spans,
            views: whole_views,
            positions: positions.clone(),
            queries: queries.clone(),
            shared: 0,
        },
        many: Case {
            shape,
            spans: many_spans,
            views: vec![many_view; positions.len()],
            positions,
            queries,
            shared: 0,
        },
        shared_boundaries: vec![513, 1000, 4097],
    })
}

fn many_span_layout_case(
    backend: &mut CudaBackend,
    rows: usize,
    dim: usize,
    seed: u64,
) -> TestResult<LayoutCase> {
    let shape = AttentionShape::new(16, 4, dim, 4096)?;
    let mut rng = Random(seed);
    let total_tokens = 1024;
    let source = span(backend, shape, 0, total_tokens, &mut rng)?;
    let positions = many_layout_positions(rows);
    let query_values = queries(shape, rows, &mut rng);
    let whole = Case {
        shape,
        spans: vec![source],
        views: vec![vec![0]; rows],
        positions: positions.clone(),
        queries: query_values.clone(),
        shared: 0,
    };
    let (mut many_spans, common_views, common_end) =
        append_common_many_spans(backend, shape, &whole.spans[0])?;
    let many_views = append_many_tail_spans(
        backend,
        shape,
        &whole.spans[0],
        &mut many_spans,
        rows,
        common_end,
        &common_views,
    )?;
    Ok(LayoutCase {
        whole,
        many: Case {
            shape,
            spans: many_spans,
            views: many_views,
            positions,
            queries: query_values,
            shared: 0,
        },
        shared_boundaries: vec![200, 256, 513, common_end],
    })
}

fn check_rows(
    case: &Case,
    backend: &mut CudaBackend,
    selection: &[usize],
    actual: &[f32],
) -> TestResult {
    for (index, &row) in selection.iter().enumerate() {
        let output = &actual[index * case.width()..(index + 1) * case.width()];
        assert_oracle(output, &case.oracle(row));
        let alone = case.run(backend, &[row], case.shared, false)?;
        assert_bits(output, &alone);
    }
    Ok(())
}

fn check_span_partition_group(case: &Case, backend: &mut CudaBackend, rows: usize) -> TestResult {
    let whole_rows: Vec<_> = (0..rows).map(|row| row * 2).collect();
    let partitioned_rows: Vec<_> = whole_rows.iter().map(|row| row + 1).collect();
    let whole = case.run(backend, &whole_rows, 0, false)?;
    let partitioned = case.run(backend, &partitioned_rows, 0, false)?;
    let partitioned_device = case.run(backend, &partitioned_rows, 0, true)?;
    assert_bits(&partitioned, &partitioned_device);
    for (index, (&whole_row, &partitioned_row)) in
        whole_rows.iter().zip(&partitioned_rows).enumerate()
    {
        let whole_output = &whole[index * case.width()..(index + 1) * case.width()];
        let partitioned_output = &partitioned[index * case.width()..(index + 1) * case.width()];
        assert_oracle(whole_output, &case.oracle(whole_row));
        assert_oracle(partitioned_output, &case.oracle(partitioned_row));
        assert_bits(partitioned_output, whole_output);
    }
    Ok(())
}

fn check_many_layout_rows(
    backend: &mut CudaBackend,
    layout: &LayoutCase,
    rows: usize,
) -> TestResult {
    let selection: Vec<_> = (0..rows).collect();
    let whole = layout.whole.run(backend, &selection, 0, false)?;
    let many = layout.many.run(backend, &selection, 0, false)?;
    let many_device = layout.many.run(backend, &selection, 0, true)?;
    assert_bits(&many, &whole);
    assert_bits(&many_device, &many);
    assert_layout_oracles(&layout.many, &selection, &many);
    for &shared in &layout.shared_boundaries {
        let shared_output = layout.many.run(backend, &selection, shared, false)?;
        let shared_device = layout.many.run(backend, &selection, shared, true)?;
        assert_bits(&shared_output, &many);
        assert_bits(&shared_device, &many);
        assert_layout_oracles(&layout.many, &selection, &shared_output);
    }
    Ok(())
}

fn check_many_layout_dimension(backend: &mut CudaBackend, layout: &LayoutCase) -> TestResult {
    assert!(layout.many.views.iter().all(|view| view.len() > 32));
    for rows in 1..=8 {
        check_many_layout_rows(backend, layout, rows)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn random_rows_match_fp64_and_single_rows_for_both_head_dimensions() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    for dim in [128, 256] {
        for heads in [8, 16] {
            for rows in 1..=8 {
                let case = make_case(&mut backend, rows, dim, heads, 0x5eeda771 + rows as u64)?;
                let selection: Vec<_> = (0..rows).collect();
                let actual = case.run(&mut backend, &selection, case.shared, false)?;
                check_rows(&case, &mut backend, &selection, &actual)?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn span_partition_preserves_single_decode_row_bits() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let boundaries = [12, 31, 32, 33, 200, 255, 256, 257, 513, 9000];
    for dim in [128, 256] {
        for (index, group) in boundaries.chunks(4).enumerate() {
            let case =
                span_partition_case(&mut backend, dim, group, 0x51a7_0b1e + (dim + index) as u64)?;
            check_span_partition_group(&case, &mut backend, group.len())?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn many_span_layouts_match_one_span_tree_for_rows_one_through_eight() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    for dim in [128, 256] {
        let layout = many_span_layout_case(&mut backend, 8, dim, 0x4f31_9a27 + dim as u64)?;
        check_many_layout_dimension(&mut backend, &layout)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn tree_partition_matches_widely_different_mapped_ends() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let layout = targeted_tree_layout_case(&mut backend)?;
    assert!(layout.many.views.iter().all(|view| view.len() > 32));
    for rows in 1..=8 {
        check_many_layout_rows(&mut backend, &layout, rows)?;
    }
    Ok(())
}

struct LogicalKv {
    shape: AttentionShape,
    source: Span,
    positions: Vec<usize>,
    queries: Vec<f32>,
}

fn make_logical_kv(
    backend: &mut CudaBackend,
    dim: usize,
    tokens: usize,
    rows: usize,
    seed: u64,
) -> TestResult<LogicalKv> {
    let shape = AttentionShape::new(16, 4, dim, tokens * 2)?;
    let mut rng = Random(seed);
    let source = span_with_capacity(backend, shape, 0, tokens, tokens, &mut rng)?;
    let positions = (0..rows)
        .map(|row| tokens - 1 - row * (tokens / (2 * rows.max(1))))
        .collect();
    Ok(LogicalKv {
        shape,
        source,
        positions,
        queries: queries(shape, rows, &mut rng),
    })
}

fn span_extra(index: usize, start: usize, tokens: usize, max_context: usize) -> usize {
    max_context
        .saturating_sub(start.saturating_add(tokens))
        .min(7 + index % 23)
}

fn random_partition(
    rng: &mut Random,
    total: usize,
    min_spans: usize,
    max_len: usize,
) -> Vec<usize> {
    let mut lengths = Vec::new();
    let mut remaining = total;
    while remaining > 0 {
        let reserved = min_spans.saturating_sub(lengths.len() + 1);
        let limit = remaining.saturating_sub(reserved).min(max_len).max(1);
        let tokens = rng.length(limit).min(remaining);
        lengths.push(tokens);
        remaining -= tokens;
    }
    lengths
}

fn split_layout(
    backend: &mut CudaBackend,
    logical: &LogicalKv,
    lengths: &[usize],
    max_extra: usize,
) -> TestResult<Case> {
    let mut spans = Vec::with_capacity(lengths.len());
    let mut view = Vec::with_capacity(lengths.len());
    let mut start = 0;
    for (index, &tokens) in lengths.iter().enumerate() {
        let extra = span_extra(index, start, tokens, logical.shape.max_context()).min(max_extra);
        push_source_subspan(
            backend,
            logical.shape,
            &logical.source,
            &mut spans,
            &mut view,
            (start, tokens, extra),
        )?;
        start += tokens;
    }
    assert_eq!(start, logical.source.tokens);
    Ok(Case {
        shape: logical.shape,
        spans,
        views: vec![view; logical.positions.len()],
        positions: logical.positions.clone(),
        queries: logical.queries.clone(),
        shared: 0,
    })
}

fn contiguous_layout(logical: LogicalKv) -> Case {
    let rows = logical.positions.len();
    Case {
        shape: logical.shape,
        spans: vec![logical.source],
        views: vec![vec![0]; rows],
        positions: logical.positions,
        queries: logical.queries,
        shared: 0,
    }
}

fn check_repartition_layouts(
    backend: &mut CudaBackend,
    contiguous: &Case,
    layouts: &[&Case],
) -> TestResult {
    let selection: Vec<_> = (0..contiguous.positions.len()).collect();
    let reference = contiguous.run(backend, &selection, 0, false)?;
    assert_layout_oracles(contiguous, &selection, &reference);
    for layout in layouts {
        let actual = layout.run(backend, &selection, 0, false)?;
        assert_bits(&actual, &reference);
    }
    Ok(())
}

fn check_repartition_dimension(backend: &mut CudaBackend, dim: usize, seed: u64) -> TestResult {
    let logical = make_logical_kv(backend, dim, 4096, 2, seed)?;
    let mut rng = Random(seed ^ 0xa5a5_a5a5);
    let tokens = logical.source.tokens;
    let many_lengths = random_partition(&mut rng, tokens, 33, 96);
    let random_lengths = random_partition(&mut rng, tokens, 40, 48);
    let tiny_lengths = random_partition(&mut rng, tokens, 2048, 3);
    assert!(many_lengths.len() > 32);
    assert!(tiny_lengths.len() >= 2048);
    let many = split_layout(backend, &logical, &many_lengths, 32)?;
    let random = split_layout(backend, &logical, &random_lengths, 32)?;
    let tiny = split_layout(backend, &logical, &tiny_lengths, 0)?;
    let contiguous = contiguous_layout(logical);
    check_repartition_layouts(backend, &contiguous, &[&many, &random, &tiny])
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn seeded_repartition_layouts_match_contiguous_bits() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    for dim in [128, 256] {
        check_repartition_dimension(&mut backend, dim, 0x9c31_e5a0 + dim as u64)?;
    }
    Ok(())
}

fn long_tree_case(backend: &mut CudaBackend, dim: usize, seed: u64) -> TestResult<Case> {
    let tokens = 16_384;
    let shape = AttentionShape::new(16, 4, dim, 32_768)?;
    let mut rng = Random(seed);
    let source = span_with_capacity(backend, shape, 0, tokens, tokens, &mut rng)?;
    let positions = vec![16_383, 14_335, 12_287, 10_239, 8_191, 6_143, 5_119, 16_383];
    assert!(positions.iter().all(|&position| position + 1 > 16 * 256));
    Ok(Case {
        shape,
        spans: vec![source],
        views: vec![vec![0]; positions.len()],
        positions,
        queries: queries(shape, 8, &mut rng),
        shared: 0,
    })
}

fn check_long_tree_reorderings(
    backend: &mut CudaBackend,
    case: &Case,
    isolated: &[Vec<f32>],
) -> TestResult {
    let width = case.width();
    let orders: [[usize; 8]; 2] = [[7, 6, 5, 4, 3, 2, 1, 0], [3, 0, 7, 1, 6, 2, 5, 4]];
    for order in orders {
        let actual = case.run(backend, &order, 0, false)?;
        for (index, &row) in order.iter().enumerate() {
            assert_bits(&actual[index * width..(index + 1) * width], &isolated[row]);
        }
    }
    Ok(())
}

fn check_long_tree_dimension(backend: &mut CudaBackend, case: &Case) -> TestResult {
    let width = case.width();
    let mut isolated = Vec::with_capacity(8);
    for row in 0..8 {
        let output = case.run(backend, &[row], 0, false)?;
        assert_oracle(&output, &case.oracle(row));
        isolated.push(output);
    }
    let mut batches = Vec::with_capacity(8);
    for rows in 1..=8 {
        let selection: Vec<_> = (0..rows).collect();
        batches.push(case.run(backend, &selection, 0, false)?);
    }
    for (index, batched) in batches.iter().enumerate() {
        let rows = index + 1;
        for row in 0..rows {
            assert_bits(&batched[row * width..(row + 1) * width], &isolated[row]);
        }
    }
    check_long_tree_reorderings(backend, case, &isolated)
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn long_tree_batch_sizes_match_isolated_rows() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    for dim in [128, 256] {
        let case = long_tree_case(&mut backend, dim, 0x4b17_82d6 + dim as u64)?;
        check_long_tree_dimension(&mut backend, &case)?;
    }
    Ok(())
}

fn assert_layout_oracles(case: &Case, selection: &[usize], actual: &[f32]) {
    for (index, &row) in selection.iter().enumerate() {
        let output = &actual[index * case.width()..(index + 1) * case.width()];
        assert_oracle(output, &case.oracle(row));
    }
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn partial_tiles_unequal_positions_and_poisoned_capacity_match_fp64() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    for dim in [128, 256] {
        let mut case = make_case(&mut backend, 8, dim, 16, 7919)?;
        case.positions[0] = 0;
        case.positions[1] = 31.min(case.shared - 1);
        case.positions[2] = case.shared;
        let selection: Vec<_> = (0..8).collect();
        let actual = case.run(&mut backend, &selection, case.shared, false)?;
        check_rows(&case, &mut backend, &selection, &actual)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn reorder_and_removal_preserve_every_row_bitwise() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    for dim in [128, 256] {
        let case = make_case(&mut backend, 8, dim, 16, 101)?;
        let baseline = case.run(&mut backend, &[0, 1, 2, 3, 4, 5, 6, 7], case.shared, false)?;
        for selection in [vec![7, 6, 5, 4, 3, 2, 1, 0], vec![0, 3, 7], vec![6, 1]] {
            let actual = case.run(&mut backend, &selection, case.shared, false)?;
            let expected: Vec<_> = selection
                .iter()
                .flat_map(|&r| {
                    baseline[r * case.width()..(r + 1) * case.width()]
                        .iter()
                        .copied()
                })
                .collect();
            assert_bits(&actual, &expected);
            check_rows(&case, &mut backend, &selection, &actual)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn sharing_and_device_positions_preserve_every_row_bitwise() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    for dim in [128, 256] {
        let case = make_case(&mut backend, 8, dim, 8, 65537)?;
        let selection: Vec<_> = (0..8).collect();
        let baseline = case.run(&mut backend, &selection, case.shared, false)?;
        for (shared, device) in [(0, false), (case.shared, true), (0, true)] {
            let actual = case.run(&mut backend, &selection, shared, device)?;
            assert_bits(&actual, &baseline);
            check_rows(&case, &mut backend, &selection, &actual)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn false_shared_claim_is_typed_and_leaves_output_untouched() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let case = make_case(&mut backend, 2, 256, 16, 104729)?;
    let elements = 2 * case.width();
    let sentinel = vec![17.0; elements];
    let mut output = upload_f32(&mut backend, &sentinel)?;
    let private_end = case.shared + case.spans[case.views[0][2]].tokens;
    let error = case
        .launch(&mut backend, &[0, 1], private_end, false, &mut output)
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<BackendError>(),
        Some(BackendError::SizeMismatch { .. })
    ));
    assert_bits(&read(&mut backend, &output, elements)?, &sentinel);
    let actual = case.run(&mut backend, &[0, 1], case.shared, false)?;
    check_rows(&case, &mut backend, &[0, 1], &actual)
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn invalid_device_position_surfaces_through_span_error() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let mut case = make_case(&mut backend, 2, 128, 8, 17)?;
    let last = &case.spans[*case.views[1].last().unwrap()];
    let end = last.start + last.tokens;
    case.positions[1] = end;
    let mut output = upload_f32(&mut backend, &vec![17.0; 2 * case.width()])?;
    let error = case
        .launch(&mut backend, &[0, 1], case.shared, true, &mut output)
        .unwrap_err();
    assert!(
        matches!(error.downcast_ref::<BackendError>(), Some(BackendError::PositionOutOfBounds { position, max_context }) if *position == end && *max_context == end)
    );
    let actual = read(&mut backend, &output, 2 * case.width())?;
    assert!(actual[case.width()..].iter().all(|value| value.is_nan()));
    check_invalid_alone(&case, &mut backend, &actual[case.width()..])?;
    let alone = case.run(&mut backend, &[0], case.shared, false)?;
    assert_bits(&actual[..case.width()], &alone);
    assert_oracle(&alone, &case.oracle(0));
    Ok(())
}

fn check_invalid_alone(case: &Case, backend: &mut CudaBackend, expected: &[f32]) -> TestResult {
    let mut output = upload_f32(backend, &vec![17.0; case.width()])?;
    let error = case
        .launch(backend, &[1], case.shared, true, &mut output)
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<BackendError>(),
        Some(BackendError::PositionOutOfBounds { .. })
    ));
    assert_bits(&read(backend, &output, case.width())?, expected);
    Ok(())
}

fn unmapped_position_case(
    backend: &mut CudaBackend,
    span_count: usize,
    position: usize,
) -> TestResult<Case> {
    let shape = AttentionShape::new(4, 1, 128, 256)?;
    let mut rng = Random(17);
    let mut spans = Vec::new();
    for start in 0..span_count - 1 {
        spans.push(span(backend, shape, start, 1, &mut rng)?);
    }
    spans.push(span(
        backend,
        shape,
        span_count - 1,
        65 - span_count,
        &mut rng,
    )?);
    Ok(Case {
        shape,
        spans,
        views: vec![(0..span_count).collect(); 2],
        positions: vec![63, position],
        queries: queries(shape, 2, &mut rng),
        shared: 0,
    })
}

fn check_unmapped_device_position(position: usize) -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let mut results = Vec::new();
    for span_count in [32, 33] {
        let case = unmapped_position_case(&mut backend, span_count, position)?;
        let tail = case.spans.last().unwrap();
        assert_eq!(tail.start + tail.tokens, 64);
        assert!(tail.tokens < tail.capacity);
        let mut output = upload_f32(&mut backend, &vec![17.0; 2 * case.width()])?;
        let error = case
            .launch(&mut backend, &[0, 1], 0, true, &mut output)
            .expect_err("device position must remain within mapped tokens");
        let error = *error.downcast::<BackendError>().unwrap();
        let actual = read(&mut backend, &output, 2 * case.width())?;
        assert!(actual[case.width()..].iter().all(|value| value.is_nan()));
        let alone = case.run(&mut backend, &[0], 0, true)?;
        assert_bits(&actual[..case.width()], &alone);
        assert_oracle(&alone, &case.oracle(0));
        results.push(error);
    }
    assert_eq!(results[0], results[1], "32-span and 33-span errors");
    for error in results {
        assert_eq!(
            error,
            BackendError::PositionOutOfBounds {
                position,
                max_context: 64,
            }
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn device_position_at_mapped_tokens_preserves_valid_rows_for_both_span_counts() -> TestResult {
    check_unmapped_device_position(64)
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn device_position_past_mapped_tokens_preserves_valid_rows_for_both_span_counts() -> TestResult {
    check_unmapped_device_position(65)
}

fn segmented_case(backend: &mut CudaBackend, rows: usize, seed: u64) -> TestResult<Case> {
    let shape = AttentionShape::new(16, 4, 256, 32_768)?;
    let mut rng = Random(seed);
    let mut spans = Vec::new();
    let mut shared = 0;
    for _ in 0..40 {
        let tokens = rng.length(256);
        spans.push(span(backend, shape, shared, tokens, &mut rng)?);
        shared += tokens;
    }
    let mut views = Vec::new();
    let mut positions = Vec::new();
    for row in 0..rows {
        let mut view: Vec<_> = (0..40).collect();
        let mut end = shared;
        for _ in 0..30 + row {
            let tokens = rng.length(64);
            view.push(spans.len());
            spans.push(span(backend, shape, end, tokens, &mut rng)?);
            end += tokens;
        }
        positions.push(if row % 2 == 0 { end - 1 } else { end - 40 });
        views.push(view);
    }
    Ok(Case {
        shape,
        spans,
        views,
        positions,
        queries: queries(shape, rows, &mut rng),
        shared,
    })
}

fn live_and_charged_bytes(backend: &CudaBackend) -> (u64, u64) {
    let live = backend.memory_accounting().live_bytes;
    let root = backend.memory_tracker_root().snapshot();
    (live, root.live_bytes + root.reserved_bytes)
}

fn prepare_segmented_workspace(case: &Case, backend: &mut CudaBackend) -> TestResult<(u64, u64)> {
    let plan = RowWorkspacePlan {
        rows: case.views.len().try_into()?,
        logits: LogitRows::All,
        vocabulary: case.width(),
        hidden: case.width(),
        recurrent: RecurrentShape::new(GatedDeltaShape::new(2, 4, 8, 8)?, 4)?,
        attention: case.shape,
    };
    // Warm common workspace without allocating canonical row-attention storage.
    backend.prepare_row_workspace(RowWorkspacePlan {
        attention: AttentionShape::new(2, 1, 8, case.shape.max_context())?,
        ..plan
    })?;
    backend.synchronize()?;
    let baseline = live_and_charged_bytes(backend);
    let admitted = u64::try_from(backend.row_workspace_bytes(plan)?)?;
    backend.prepare_row_workspace(plan)?;
    Ok((baseline.0 + admitted, baseline.1 + admitted))
}

fn assert_workspace_bound(backend: &CudaBackend, limit: (u64, u64)) {
    let actual = live_and_charged_bytes(backend);
    assert!(
        actual.0 <= limit.0,
        "live bytes {} exceed admitted {}",
        actual.0,
        limit.0
    );
    assert!(
        actual.1 <= limit.1,
        "charged bytes {} exceed admitted {}",
        actual.1,
        limit.1
    );
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn rows_beyond_32_spans_fit_admission_and_match_fp64() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let case = segmented_case(&mut backend, 8, 33)?;
    let selection: Vec<_> = (0..8).collect();
    let limit = prepare_segmented_workspace(&case, &mut backend)?;
    let baseline = case.run(&mut backend, &selection, case.shared, false)?;
    assert_workspace_bound(&backend, limit);
    check_rows(&case, &mut backend, &selection, &baseline)?;
    let unshared = case.run(&mut backend, &selection, 0, true)?;
    assert_workspace_bound(&backend, limit);
    assert_bits(&unshared, &baseline);
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn nine_rows_use_the_fallback_and_match_fp64() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let case = segmented_case(&mut backend, 9, 9)?;
    let selection: Vec<_> = (0..9).collect();
    let actual = case.run(&mut backend, &selection, 0, false)?;
    for row in selection {
        assert_oracle(
            &actual[row * case.width()..(row + 1) * case.width()],
            &case.oracle(row),
        );
    }
    Ok(())
}

struct AppendCase {
    shape: AttentionShape,
    positions: Vec<usize>,
    spans: Vec<AppendSpan>,
    keys: Vec<f32>,
    values: Vec<f32>,
}

struct AppendSpan {
    key: CudaBuffer,
    value: CudaBuffer,
    start: usize,
    capacity: usize,
}

impl AppendCase {
    fn new(
        backend: &mut CudaBackend,
        rows: usize,
        shape: AttentionShape,
        storage: leone::BufferStorage,
    ) -> TestResult<Self> {
        let mut rng = Random(0xb3a991 + rows as u64);
        let mut spans = Vec::new();
        let mut positions = Vec::new();
        for _ in 0..rows {
            let start = rng.length(13);
            let capacity = rng.length(17);
            let elements = shape.projected_kv_elements()? * capacity;
            let layout = append_layout(storage, elements)?;
            let bytes: Vec<_> = (0..layout.bytes()).map(|_| rng.next() as u8).collect();
            spans.push(AppendSpan {
                key: backend.upload(layout, &bytes)?,
                value: backend.upload(layout, &bytes)?,
                start,
                capacity,
            });
            positions.push(start + rng.length(capacity) - 1);
        }
        let elements = rows * shape.projected_kv_elements()?;
        Ok(Self {
            shape,
            spans,
            positions,
            keys: (0..elements).map(|_| rng.value()).collect(),
            values: (0..elements).map(|_| rng.value()).collect(),
        })
    }

    fn copy_spans(&self, backend: &mut CudaBackend) -> TestResult<Vec<AppendSpan>> {
        self.spans
            .iter()
            .map(|span| {
                Ok(AppendSpan {
                    key: backend.clone_buffer(&span.key)?,
                    value: backend.clone_buffer(&span.value)?,
                    start: span.start,
                    capacity: span.capacity,
                })
            })
            .collect()
    }

    fn launch(&mut self, backend: &mut CudaBackend, device: bool, fallback: bool) -> TestResult {
        let key = upload_f32(backend, &self.keys)?;
        let value = upload_f32(backend, &self.values)?;
        let positions = append_device_positions(backend, &self.positions)?;
        let mut rows = append_rows(&mut self.spans, &self.positions, &positions, device)?;
        run_append_batch(backend, &key, &value, &mut rows, self.shape, fallback)?;
        backend.synchronize()?;
        Ok(())
    }

    fn reference(&self, backend: &mut CudaBackend, spans: &mut [AppendSpan]) -> TestResult {
        let width = self.shape.projected_kv_elements()?;
        for (row, span) in spans.iter_mut().enumerate() {
            let key = upload_f32(backend, &self.keys[row * width..(row + 1) * width])?;
            let value = upload_f32(backend, &self.values[row * width..(row + 1) * width])?;
            backend.kv_append_span(
                &key,
                &value,
                leone::KvWriteSpan::new(&mut span.key, &mut span.value, span.start, span.capacity)?,
                self.shape,
                Position::Host(self.positions[row]),
            )?;
            backend.synchronize()?;
        }
        Ok(())
    }
}

fn append_device_positions(
    backend: &mut CudaBackend,
    positions: &[usize],
) -> TestResult<Vec<CudaBuffer>> {
    positions
        .iter()
        .map(|&position| {
            Ok(backend.upload(BufferLayout::u32(1)?, &(position as u32).to_le_bytes())?)
        })
        .collect()
}

fn run_append_batch<'a>(
    backend: &mut CudaBackend,
    key: &'a CudaBuffer,
    value: &'a CudaBuffer,
    rows: &mut [leone::backend::KvAppendRow<'a, CudaBuffer>],
    shape: AttentionShape,
    fallback: bool,
) -> TestResult {
    let width = shape.projected_kv_elements()?;
    let batch = leone::backend::KvAppendRows {
        key: Rows::new(key, rows.len(), width)?,
        value: Rows::new(value, rows.len(), width)?,
        rows,
        shape,
    };
    if fallback {
        leone::backend::fallback::kv_append_rows(backend, batch)?;
    } else {
        backend.kv_append_rows(batch)?;
    }
    Ok(())
}

fn append_layout(
    storage: leone::BufferStorage,
    elements: usize,
) -> Result<BufferLayout, BackendError> {
    match storage {
        leone::BufferStorage::F16 => BufferLayout::f16(elements),
        leone::BufferStorage::Q8Kv => BufferLayout::q8_kv(elements),
        leone::BufferStorage::F32 => BufferLayout::f32(elements),
        _ => unreachable!(),
    }
}

fn append_rows<'a>(
    spans: &'a mut [AppendSpan],
    positions: &[usize],
    device_positions: &'a [CudaBuffer],
    device: bool,
) -> TestResult<Vec<leone::backend::KvAppendRow<'a, CudaBuffer>>> {
    spans
        .iter_mut()
        .enumerate()
        .map(|(row, span)| {
            Ok(leone::backend::KvAppendRow {
                target: leone::KvWriteSpan::new(
                    &mut span.key,
                    &mut span.value,
                    span.start,
                    span.capacity,
                )?,
                position: if device {
                    Position::Device(&device_positions[row])
                } else {
                    Position::Host(positions[row])
                },
            })
        })
        .collect()
}

fn append_bytes(backend: &mut CudaBackend, spans: &[AppendSpan]) -> TestResult<Vec<[Vec<u8>; 2]>> {
    spans
        .iter()
        .map(|span| {
            Ok([
                backend.download_buffer(&span.key)?.bytes().to_vec(),
                backend.download_buffer(&span.value)?.bytes().to_vec(),
            ])
        })
        .collect()
}

fn assert_append_untouched(case: &AppendCase, before: &[[Vec<u8>; 2]], after: &[[Vec<u8>; 2]]) {
    for (row, span) in case.spans.iter().enumerate() {
        for kind in 0..2 {
            let token_bytes = case.shape.head_dim() * 2;
            for (slot, (old, new)) in before[row][kind]
                .chunks_exact(token_bytes)
                .zip(after[row][kind].chunks_exact(token_bytes))
                .enumerate()
            {
                let token = slot % span.capacity;
                if span.start + token != case.positions[row] {
                    assert_eq!(old, new, "row {row}, cache {kind}, slot {slot}");
                }
            }
        }
    }
}

fn compare_append(backend: &mut CudaBackend, rows: usize, shape: AttentionShape) -> TestResult {
    let mut case = AppendCase::new(backend, rows, shape, leone::BufferStorage::F16)?;
    let before = append_bytes(backend, &case.spans)?;
    let mut reference = case.copy_spans(backend)?;
    case.reference(backend, &mut reference)?;
    case.launch(backend, false, false)?;
    let actual = append_bytes(backend, &case.spans)?;
    assert_eq!(actual, append_bytes(backend, &reference)?);
    assert_append_untouched(&case, &before, &actual);
    let mut device_case = AppendCase::new(backend, rows, shape, leone::BufferStorage::F16)?;
    device_case.launch(backend, true, false)?;
    assert_eq!(actual, append_bytes(backend, &device_case.spans)?);
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn append_rows_match_separate_appends_and_device_positions_bitwise() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    for dim in [128, 256, 7] {
        for (heads, kv_heads) in [(8, 2), (6, 2), (3, 3)] {
            for rows in 1..=8 {
                compare_append(
                    &mut backend,
                    rows,
                    AttentionShape::new(heads, kv_heads, dim, 64)?,
                )?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn append_invalid_device_position_preserves_only_invalid_row() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    for before_start in [false, true] {
        check_invalid_append_device_position(&mut backend, before_start)?;
    }
    Ok(())
}

fn check_invalid_append_device_position(
    backend: &mut CudaBackend,
    before_start: bool,
) -> TestResult {
    let shape = AttentionShape::new(6, 2, 128, 64)?;
    let mut case = AppendCase::new(backend, 3, shape, leone::BufferStorage::F16)?;
    let before = append_bytes(backend, &case.spans)?;
    let mut reference = case.copy_spans(backend)?;
    case.reference(backend, &mut reference)?;
    let mut expected = append_bytes(backend, &reference)?;
    expected[1] = before[1].clone();
    let start = case.spans[1].start;
    let end = start + case.spans[1].capacity;
    case.positions[1] = if before_start { start - 1 } else { end };
    let error = case.launch(backend, true, false).unwrap_err();
    assert_span_append_error(error, case.positions[1], start, end);
    assert_eq!(append_bytes(backend, &case.spans)?, expected);
    Ok(())
}

fn assert_span_append_error(
    error: Box<dyn std::error::Error>,
    position: usize,
    start: usize,
    end: usize,
) {
    assert!(matches!(error.downcast_ref::<BackendError>(),
        Some(BackendError::PositionOutsideSpan { position: p, start: s, end: e })
            if (*p, *s, *e) == (position, start, end)));
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn append_host_position_errors_leave_all_rows_unchanged() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let shape = AttentionShape::new(8, 2, 128, 64)?;
    for invalid in [0, 1, 2] {
        let mut case = AppendCase::new(&mut backend, 2, shape, leone::BufferStorage::F16)?;
        let before = append_bytes(&mut backend, &case.spans)?;
        let span = &case.spans[1];
        case.positions[1] = match invalid {
            0 => span.start - 1,
            1 => span.start + span.capacity,
            _ => shape.max_context(),
        };
        let error = case.launch(&mut backend, false, false).unwrap_err();
        assert_host_append_error(error, invalid, case.positions[1], shape.max_context());
        assert_eq!(append_bytes(&mut backend, &case.spans)?, before);
    }
    Ok(())
}

fn assert_host_append_error(
    error: Box<dyn std::error::Error>,
    invalid: usize,
    position: usize,
    max_context: usize,
) {
    if invalid == 2 {
        assert!(matches!(error.downcast_ref::<BackendError>(),
            Some(BackendError::PositionOutOfBounds { position: actual, max_context: limit })
                if *actual == position && *limit == max_context));
    } else {
        assert!(matches!(error.downcast_ref::<BackendError>(),
            Some(BackendError::PositionOutsideSpan { position: actual, .. }) if *actual == position));
    }
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn append_q8_and_f32_match_fallback_for_every_row_count() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    for storage in [leone::BufferStorage::Q8Kv, leone::BufferStorage::F32] {
        for rows in (1..=8).chain([9, 64]) {
            let shape = AttentionShape::new(8, 2, 128, 64)?;
            let mut case = AppendCase::new(&mut backend, rows, shape, storage)?;
            let mut reference = AppendCase::new(&mut backend, rows, shape, storage)?;
            case.launch(&mut backend, false, false)?;
            reference.launch(&mut backend, false, true)?;
            assert_eq!(
                append_bytes(&mut backend, &case.spans)?,
                append_bytes(&mut backend, &reference.spans)?
            );
        }
    }
    Ok(())
}

const LONG_CONTEXT: usize = 131_072;

struct LongCache {
    shape: AttentionShape,
    key: Vec<f16>,
    value: Vec<f16>,
}

impl LongCache {
    fn new(rng: &mut Random) -> TestResult<Self> {
        let shape = AttentionShape::new(16, 4, 256, LONG_CONTEXT)?;
        Ok(Self {
            shape,
            key: cache_values(shape, LONG_CONTEXT, LONG_CONTEXT, rng),
            value: cache_values(shape, LONG_CONTEXT, LONG_CONTEXT, rng),
        })
    }

    fn slice(&self, source: &[f16], start: usize, tokens: usize) -> Vec<f16> {
        let dim = self.shape.head_dim();
        (0..self.shape.n_head_kv())
            .flat_map(|head| {
                let first = (head * LONG_CONTEXT + start) * dim;
                source[first..first + tokens * dim].iter().copied()
            })
            .collect()
    }

    fn upload(&self, backend: &mut CudaBackend, lengths: &[usize]) -> TestResult<LongLayout> {
        let mut start = 0;
        let mut spans = Vec::with_capacity(lengths.len());
        for &tokens in lengths {
            let key = upload_cache(backend, &self.slice(&self.key, start, tokens))?;
            let value = upload_cache(backend, &self.slice(&self.value, start, tokens))?;
            spans.push((start, tokens, key, value));
            start += tokens;
        }
        assert_eq!(start, LONG_CONTEXT);
        Ok(spans)
    }
}

fn decode_long(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    spans: &[(usize, usize, CudaBuffer, CudaBuffer)],
    query: &CudaBuffer,
    position: usize,
) -> TestResult<Vec<f32>> {
    let elements = shape.n_head() * shape.head_dim();
    let read_spans = spans
        .iter()
        .map(|(start, tokens, key, value)| KvReadSpan::new(key, value, *start, *tokens, *tokens))
        .collect::<Result<Vec<_>, _>>()?;
    let mut output = upload_f32(backend, &vec![17.0; elements])?;
    backend.attention_decode_spans(
        query,
        KvReadView::new(&read_spans)?,
        &mut output,
        shape,
        Position::Host(position),
    )?;
    backend.synchronize()?;
    read(backend, &output, elements)
}

fn random_lengths(rng: &mut Random) -> Vec<usize> {
    let mut lengths = Vec::new();
    let mut total = 0;
    while total < LONG_CONTEXT {
        let tokens = rng.length(700).min(LONG_CONTEXT - total);
        lengths.push(tokens);
        total += tokens;
    }
    lengths
}

type LongLayout = Vec<(usize, usize, CudaBuffer, CudaBuffer)>;

fn assert_layouts_match(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    layouts: &[LongLayout],
    query: &CudaBuffer,
    position: usize,
) -> TestResult {
    let expected = decode_long(backend, shape, &layouts[0], query, position)?;
    for spans in &layouts[1..] {
        assert_bits(
            &decode_long(backend, shape, spans, query, position)?,
            &expected,
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn span_lookup_at_128k_tokens_matches_one_span_bitwise() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let mut rng = Random(128);
    let cache = LongCache::new(&mut rng)?;
    let query = upload_f32(&mut backend, &queries(cache.shape, 1, &mut rng))?;
    let mut layouts = Vec::new();
    for lengths in [
        vec![LONG_CONTEXT],
        vec![256; LONG_CONTEXT / 256],
        random_lengths(&mut rng),
    ] {
        layouts.push(cache.upload(&mut backend, &lengths)?);
    }
    for position in [LONG_CONTEXT - 1, LONG_CONTEXT / 2 + 37, 300] {
        assert_layouts_match(&mut backend, cache.shape, &layouts, &query, position)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn cuda_span_positions_report_capacity_bound() -> Result<(), leone::BackendError> {
    let mut backend = CudaBackend::new(0)?;
    span_position_cases::check_cases(&mut backend, span_position_cases::CAPACITY_BOUND_CASES)
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn cuda_span_positions_report_mapped_bound() -> Result<(), leone::BackendError> {
    let mut backend = CudaBackend::new(0)?;
    span_position_cases::check_cases(&mut backend, span_position_cases::MAPPED_BOUND_CASES)
}

// 100 is a span boundary and a multiple of neither 32 nor 256.
const PARTIAL_SHARED_TOKENS: usize = 100;
// 17 chunks passes one full 16-chunk tree node and is a multiple of 256.
const ALIGNED_SHARED_TOKENS: usize = 17 * 256;

#[derive(Clone, Copy)]
struct RowSpec {
    tokens: usize,
    min_spans: usize,
    back: usize,
}

const ZERO_SHARED_ROWS: [RowSpec; 8] = [
    RowSpec {
        tokens: 300,
        min_spans: 1,
        back: 4,
    },
    RowSpec {
        tokens: 640,
        min_spans: 1,
        back: 0,
    },
    RowSpec {
        tokens: 180,
        min_spans: 40,
        back: 7,
    },
    RowSpec {
        tokens: 256,
        min_spans: 1,
        back: 1,
    },
    RowSpec {
        tokens: 90,
        min_spans: 1,
        back: 0,
    },
    RowSpec {
        tokens: 800,
        min_spans: 1,
        back: 20,
    },
    RowSpec {
        tokens: 333,
        min_spans: 1,
        back: 3,
    },
    RowSpec {
        tokens: 1024,
        min_spans: 1,
        back: 15,
    },
];

const PARTIAL_SHARED_ROWS: [RowSpec; 8] = [
    RowSpec {
        tokens: 0,
        min_spans: 1,
        back: 0,
    },
    RowSpec {
        tokens: 13,
        min_spans: 1,
        back: 0,
    },
    RowSpec {
        tokens: 37,
        min_spans: 1,
        back: 5,
    },
    RowSpec {
        tokens: 64,
        min_spans: 1,
        back: 0,
    },
    RowSpec {
        tokens: 128,
        min_spans: 1,
        back: 17,
    },
    RowSpec {
        tokens: 200,
        min_spans: 1,
        back: 1,
    },
    RowSpec {
        tokens: 511,
        min_spans: 1,
        back: 30,
    },
    RowSpec {
        tokens: 90,
        min_spans: 40,
        back: 0,
    },
];

const ALIGNED_SHARED_ROWS: [RowSpec; 8] = [
    RowSpec {
        tokens: 0,
        min_spans: 1,
        back: 0,
    },
    RowSpec {
        tokens: 1,
        min_spans: 1,
        back: 0,
    },
    RowSpec {
        tokens: 17,
        min_spans: 1,
        back: 0,
    },
    RowSpec {
        tokens: 31,
        min_spans: 1,
        back: 3,
    },
    RowSpec {
        tokens: 63,
        min_spans: 1,
        back: 0,
    },
    RowSpec {
        tokens: 128,
        min_spans: 1,
        back: 8,
    },
    RowSpec {
        tokens: 256,
        min_spans: 1,
        back: 1,
    },
    RowSpec {
        tokens: 320,
        min_spans: 40,
        back: 11,
    },
];

struct SpanRun {
    start: usize,
    tokens: usize,
    min_spans: usize,
}

fn push_partition(
    backend: &mut CudaBackend,
    shape: AttentionShape,
    spans: &mut Vec<Span>,
    view: &mut Vec<usize>,
    run: SpanRun,
    rng: &mut Random,
) -> TestResult<usize> {
    if run.tokens == 0 {
        return Ok(run.start);
    }
    let mut cursor = run.start;
    let max_len = run.tokens.clamp(1, 96);
    for length in random_partition(rng, run.tokens, run.min_spans.max(1), max_len) {
        view.push(spans.len());
        spans.push(span(backend, shape, cursor, length, rng)?);
        cursor += length;
    }
    assert_eq!(cursor, run.start + run.tokens);
    Ok(cursor)
}

fn build_prefix_case(
    backend: &mut CudaBackend,
    dim: usize,
    shared_tokens: usize,
    shared_min_spans: usize,
    specs: &[RowSpec],
    seed: u64,
) -> TestResult<Case> {
    let shape = AttentionShape::new(4, 1, dim, 16_384)?;
    let mut rng = Random(seed);
    let mut spans = Vec::new();
    let mut shared_view = Vec::new();
    push_partition(
        backend,
        shape,
        &mut spans,
        &mut shared_view,
        SpanRun {
            start: 0,
            tokens: shared_tokens,
            min_spans: shared_min_spans,
        },
        &mut rng,
    )?;
    let mut views = Vec::with_capacity(specs.len());
    let mut positions = Vec::with_capacity(specs.len());
    for spec in specs {
        let mut view = shared_view.clone();
        let end = push_partition(
            backend,
            shape,
            &mut spans,
            &mut view,
            SpanRun {
                start: shared_tokens,
                tokens: spec.tokens,
                min_spans: spec.min_spans,
            },
            &mut rng,
        )?;
        assert!(spec.back < end);
        views.push(view);
        positions.push(end - 1 - spec.back);
    }
    Ok(Case {
        shape,
        spans,
        views,
        positions,
        queries: queries(shape, specs.len(), &mut rng),
        shared: shared_tokens,
    })
}

fn shared_span_count(case: &Case, view: &[usize]) -> usize {
    if case.shared == 0 {
        return 0;
    }
    let mut end = 0;
    let mut count = 0;
    for &id in view {
        let span = &case.spans[id];
        if span.start != end || end >= case.shared {
            break;
        }
        end += span.tokens;
        count += 1;
        if end == case.shared {
            break;
        }
    }
    count
}

fn shared_prefix_end(case: &Case, view: &[usize], count: usize) -> usize {
    if count == 0 {
        return 0;
    }
    let span = &case.spans[view[count - 1]];
    span.start + span.tokens
}

fn assert_same_shared_prefix(case: &Case) {
    let count = shared_span_count(case, &case.views[0]);
    assert_eq!(shared_prefix_end(case, &case.views[0], count), case.shared);
    for view in &case.views[1..] {
        assert_eq!(shared_span_count(case, view), count);
        assert_eq!(&view[..count], &case.views[0][..count]);
    }
}

fn assert_private_spans_are_distinct(case: &Case) {
    let shared = shared_span_count(case, &case.views[0]);
    let mut seen = Vec::new();
    for view in &case.views {
        for &id in &view[shared..] {
            assert!(!seen.contains(&id));
            seen.push(id);
        }
    }
}

fn assert_varied_rows(case: &Case) {
    let first_len = case.views[0].len();
    let first_position = case.positions[0];
    let varied_len = case.views.iter().any(|view| view.len() != first_len);
    let varied_position = case
        .positions
        .iter()
        .any(|position| *position != first_position);
    assert!(varied_len || varied_position);
}

fn assert_case_contract(case: &Case, minimum_context: usize) {
    assert!(!case.positions.is_empty());
    assert_eq!(case.positions.len(), case.views.len());
    assert!(case
        .positions
        .iter()
        .any(|position| position + 1 >= minimum_context));
    assert_varied_rows(case);
    assert_same_shared_prefix(case);
    assert_private_spans_are_distinct(case);
    if case.shared == 0 {
        return;
    }
    assert!(case
        .positions
        .iter()
        .any(|position| position + 1 == case.shared));
    assert!(case
        .positions
        .iter()
        .any(|position| *position >= case.shared));
}

fn assert_oracle_rows(case: &Case, rows: &[Vec<f32>]) {
    for (row, output) in rows.iter().enumerate() {
        assert_oracle(output, &case.oracle(row));
    }
}

fn isolated_rows(backend: &mut CudaBackend, case: &Case) -> TestResult<Vec<Vec<f32>>> {
    let mut rows = Vec::with_capacity(case.positions.len());
    for row in 0..case.positions.len() {
        let host = case.run(backend, &[row], 0, false)?;
        let device = case.run(backend, &[row], 0, true)?;
        assert_bits(&device, &host);
        rows.push(host);
    }
    assert_oracle_rows(case, &rows);
    Ok(rows)
}

fn assert_stats_delta(
    backend: &CudaBackend,
    before: CudaDecodeRowStats,
    dispatches: u64,
    shared_dispatches: u64,
    shared_tokens: u64,
) {
    let after = backend.decode_row_attention_stats();
    assert_eq!(after.dispatches - before.dispatches, dispatches);
    assert_eq!(
        after.shared_dispatches - before.shared_dispatches,
        shared_dispatches
    );
    assert_eq!(after.shared_tokens - before.shared_tokens, shared_tokens);
}

fn assert_batch_matches_isolated(batch: &[f32], isolated: &[Vec<f32>], width: usize, rows: usize) {
    for row in 0..rows {
        assert_bits(&batch[row * width..(row + 1) * width], &isolated[row]);
    }
}

fn match_shared_batches(
    backend: &mut CudaBackend,
    case: &Case,
    selection: &[usize],
    unshared: &[f32],
) -> TestResult<u64> {
    if case.shared == 0 {
        return Ok(0);
    }
    let shared = case.run(backend, selection, case.shared, false)?;
    let device = case.run(backend, selection, case.shared, true)?;
    assert_bits(&shared, unshared);
    assert_bits(&device, unshared);
    Ok(2)
}

fn check_shared_prefix_rows(
    backend: &mut CudaBackend,
    case: &Case,
    isolated: &[Vec<f32>],
    rows: usize,
) -> TestResult {
    let selection: Vec<_> = (0..rows).collect();
    let before = backend.decode_row_attention_stats();
    let unshared = case.run(backend, &selection, 0, false)?;
    let device = case.run(backend, &selection, 0, true)?;
    assert_bits(&device, &unshared);
    let shared_launches = match_shared_batches(backend, case, &selection, &unshared)?;
    assert_batch_matches_isolated(&unshared, isolated, case.width(), rows);
    let shared_tokens = shared_launches * u64::try_from(case.shared).unwrap_or(u64::MAX);
    assert_stats_delta(
        backend,
        before,
        2 + shared_launches,
        shared_launches,
        shared_tokens,
    );
    Ok(())
}

fn check_shared_prefix_case(backend: &mut CudaBackend, case: &Case) -> TestResult {
    let before = backend.decode_row_attention_stats();
    let isolated = isolated_rows(backend, case)?;
    let isolated_launches = u64::try_from(case.positions.len()).unwrap_or(u64::MAX) * 2;
    assert_stats_delta(backend, before, isolated_launches, 0, 0);
    for rows in 1..=case.positions.len() {
        check_shared_prefix_rows(backend, case, &isolated, rows)?;
    }
    Ok(())
}

fn check_zero_shared(backend: &mut CudaBackend, dim: usize) -> TestResult {
    let case = build_prefix_case(
        backend,
        dim,
        0,
        1,
        &ZERO_SHARED_ROWS,
        0x5100_0000 + dim as u64,
    )?;
    assert_eq!(case.shared, 0);
    assert_case_contract(&case, 512);
    check_shared_prefix_case(backend, &case)
}

fn check_partial_shared(backend: &mut CudaBackend, dim: usize) -> TestResult {
    let case = build_prefix_case(
        backend,
        dim,
        PARTIAL_SHARED_TOKENS,
        40,
        &PARTIAL_SHARED_ROWS,
        0x5100_1000 + dim as u64,
    )?;
    assert_ne!(case.shared % 32, 0);
    assert_ne!(case.shared % 256, 0);
    assert!(shared_span_count(&case, &case.views[0]) > 32);
    assert_case_contract(&case, 512);
    check_shared_prefix_case(backend, &case)
}

fn check_aligned_shared(backend: &mut CudaBackend, dim: usize) -> TestResult {
    let case = build_prefix_case(
        backend,
        dim,
        ALIGNED_SHARED_TOKENS,
        40,
        &ALIGNED_SHARED_ROWS,
        0x5100_2000 + dim as u64,
    )?;
    assert_eq!(case.shared % 256, 0);
    assert!(case.shared > 16 * 256);
    assert!(shared_span_count(&case, &case.views[0]) > 32);
    assert_case_contract(&case, 16 * 256 + 1);
    check_shared_prefix_case(backend, &case)
}

fn assert_rejected_prefix_skips_stats(backend: &mut CudaBackend) -> TestResult {
    let specs = [
        RowSpec {
            tokens: 4,
            min_spans: 1,
            back: 0,
        },
        RowSpec {
            tokens: 9,
            min_spans: 1,
            back: 0,
        },
    ];
    let case = build_prefix_case(backend, 128, 8, 1, &specs, 0x51a1_1bad)?;
    let before = backend.decode_row_attention_stats();
    let mut output = upload_f32(backend, &vec![17.0; 2 * case.width()])?;
    let error = case
        .launch(
            backend,
            &[0, 1],
            case.shape.max_context(),
            false,
            &mut output,
        )
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<BackendError>(),
        Some(BackendError::SizeMismatch {
            name: "decode row shared tokens boundary",
            ..
        })
    ));
    assert_eq!(backend.decode_row_attention_stats(), before);
    Ok(())
}

fn assert_fallback_skips_stats(backend: &mut CudaBackend) -> TestResult {
    let specs = [RowSpec {
        tokens: 1,
        min_spans: 1,
        back: 0,
    }; 9];
    let case = build_prefix_case(backend, 128, 0, 1, &specs, 0x51a1_1bac)?;
    let before = backend.decode_row_attention_stats();
    let selection: Vec<_> = (0..specs.len()).collect();
    let _output = case.run(backend, &selection, 0, false)?;
    assert_eq!(backend.decode_row_attention_stats(), before);
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn shared_prefix_matrix_matches_unshared_rows_and_counts_launches() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    assert_eq!(
        backend.decode_row_attention_stats(),
        CudaDecodeRowStats::default()
    );
    for dim in [128, 256] {
        check_zero_shared(&mut backend, dim)?;
        check_partial_shared(&mut backend, dim)?;
        check_aligned_shared(&mut backend, dim)?;
    }
    assert_rejected_prefix_skips_stats(&mut backend)?;
    assert_fallback_skips_stats(&mut backend)?;
    Ok(())
}
