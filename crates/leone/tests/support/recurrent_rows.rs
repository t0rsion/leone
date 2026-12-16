use super::row_checks::{bits_equal, max_scaled_error, random, read, upload};
use leone::backend::{
    Backend, BackendError, GatedDeltaShape, HeadLayout, HeadOrder, RecurrentRowInputs,
    RecurrentRows, RecurrentShape, RecurrentSlabLayout, Rows, RowsMut,
};
use rand::{rngs::SmallRng, seq::SliceRandom, SeedableRng};
use std::{num::NonZeroUsize, ops::Range};

pub(crate) const ORDERS: [HeadOrder; 2] = [HeadOrder::Grouped, HeadOrder::GgufTiled];
const TOLERANCE_1_ROW: f64 = 1e-6;
const TOLERANCE_7_ROWS: f64 = 1e-6;
const TOLERANCE_64_ROWS: f64 = 2e-6;
pub(crate) const LAYER: usize = 1;

pub(crate) fn shapes() -> [(&'static str, GatedDeltaShape); 3] {
    [
        ("qwen", GatedDeltaShape::new(16, 32, 128, 128).unwrap()),
        ("small", GatedDeltaShape::new(2, 4, 8, 8).unwrap()),
        ("odd", GatedDeltaShape::new(2, 6, 3, 5).unwrap()),
    ]
}

#[derive(Clone)]
pub(crate) struct RecurrentData {
    pub(crate) layout: HeadLayout,
    pub(crate) slab: RecurrentSlabLayout,
    qkv: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    convolution: Vec<f32>,
    negative_exp_a: Vec<f32>,
    dt_bias: Vec<f32>,
}

impl RecurrentData {
    pub(crate) fn new(
        rng: &mut SmallRng,
        delta: GatedDeltaShape,
        order: HeadOrder,
        rows: usize,
    ) -> Self {
        let layout = HeadLayout::new(delta, order).unwrap();
        let slab = RecurrentSlabLayout::new(RecurrentShape::new(delta, 4).unwrap(), 3).unwrap();
        Self {
            layout,
            slab,
            qkv: random(rng, rows * layout.packed_qkv_elements(), -2.0, 2.0),
            alpha: random(rng, rows * delta.value_heads(), -3.0, 3.0),
            beta: random(rng, rows * delta.value_heads(), -4.0, 4.0),
            convolution: random(rng, slab.shape().convolution().state_elements(), -0.5, 0.5),
            negative_exp_a: random(rng, delta.value_heads(), -2.0, -0.01),
            dt_bias: random(rng, delta.value_heads(), -1.0, 1.0),
        }
    }

    pub(crate) fn initial_slab(&self, rng: &mut SmallRng) -> Vec<f32> {
        let matrices = self.slab.layers() * self.layout.delta().state_elements();
        let mut values = random(rng, matrices, -0.1, 0.1);
        values.extend(random(rng, self.slab.elements() - matrices, -2.0, 2.0));
        values
    }

    pub(crate) fn buffers<B: Backend>(
        &self,
        backend: &mut B,
        range: Range<usize>,
    ) -> RecurrentBuffers<B> {
        let capacity = range.len();
        self.buffers_with_capacity(backend, range, capacity, 0.0)
    }

    pub(crate) fn buffers_with_capacity<B: Backend>(
        &self,
        backend: &mut B,
        range: Range<usize>,
        capacity: usize,
        sentinel: f32,
    ) -> RecurrentBuffers<B> {
        let width = self.layout.packed_qkv_elements();
        let heads = self.layout.delta().value_heads();
        let mut upload_rows = |values: &[f32], stride| {
            let values = &values[range.start * stride..range.end * stride];
            if capacity == range.len() {
                upload(backend, values)
            } else {
                let mut padded = values.to_vec();
                padded.resize(capacity * stride, sentinel);
                upload(backend, &padded)
            }
        };
        RecurrentBuffers {
            qkv: upload_rows(&self.qkv, width),
            alpha: upload_rows(&self.alpha, heads),
            beta: upload_rows(&self.beta, heads),
            convolution: upload(backend, &self.convolution),
            negative_exp_a: upload(backend, &self.negative_exp_a),
            dt_bias: upload(backend, &self.dt_bias),
            rows: range.len(),
            width,
            heads,
        }
    }

    fn reordered(&self, ranges: &[Range<usize>]) -> Self {
        Self {
            qkv: reorder(&self.qkv, self.layout.packed_qkv_elements(), ranges),
            alpha: reorder(&self.alpha, self.layout.delta().value_heads(), ranges),
            beta: reorder(&self.beta, self.layout.delta().value_heads(), ranges),
            ..self.clone()
        }
    }
}

fn reorder(values: &[f32], width: usize, ranges: &[Range<usize>]) -> Vec<f32> {
    ranges
        .iter()
        .flat_map(|r| values[r.start * width..r.end * width].iter().copied())
        .collect()
}

type RowOperation<B> = fn(
    &mut B,
    RecurrentRowInputs<'_, <B as Backend>::Buffer>,
    &mut [RecurrentRows<'_, <B as Backend>::Buffer>],
    RowsMut<'_, <B as Backend>::Buffer>,
    RecurrentSlabLayout,
    HeadLayout,
) -> Result<(), BackendError>;

type BatchOracle<B> = fn(&mut B, &mut Batch<B>, &RecurrentData) -> Result<(), BackendError>;

pub(crate) struct RecurrentBuffers<B: Backend> {
    pub(crate) qkv: B::Buffer,
    pub(crate) alpha: B::Buffer,
    pub(crate) beta: B::Buffer,
    convolution: B::Buffer,
    negative_exp_a: B::Buffer,
    dt_bias: B::Buffer,
    rows: usize,
    pub(crate) width: usize,
    pub(crate) heads: usize,
}

impl<B: Backend> RecurrentBuffers<B> {
    pub(crate) fn inputs(&self) -> RecurrentRowInputs<'_, B::Buffer> {
        RecurrentRowInputs {
            qkv: Rows::new(&self.qkv, self.rows, self.width).unwrap(),
            alpha: Rows::new(&self.alpha, self.rows, self.heads).unwrap(),
            beta: Rows::new(&self.beta, self.rows, self.heads).unwrap(),
            convolution: &self.convolution,
            negative_exp_a: &self.negative_exp_a,
            dt_bias: &self.dt_bias,
        }
    }
}

pub(crate) struct Batch<B: Backend> {
    pub(crate) buffers: RecurrentBuffers<B>,
    pub(crate) states: Vec<B::Buffer>,
    pub(crate) ranges: Vec<(usize, usize, usize)>,
    pub(crate) output: B::Buffer,
}

impl<B: Backend> Batch<B> {
    pub(crate) fn new(
        backend: &mut B,
        data: &RecurrentData,
        initial: &[Vec<f32>],
        ranges: Vec<(usize, usize, usize)>,
        rows: Range<usize>,
    ) -> Self {
        let output = upload(
            backend,
            &vec![0.0; rows.len() * data.layout.delta().value_elements()],
        );
        Self {
            buffers: data.buffers(backend, rows),
            states: initial.iter().map(|s| upload(backend, s)).collect(),
            ranges,
            output,
        }
    }

    pub(crate) fn call(
        &mut self,
        backend: &mut B,
        data: &RecurrentData,
    ) -> Result<(), BackendError> {
        self.call_with(backend, data, B::recurrent_rows)
    }

    pub(crate) fn call_with(
        &mut self,
        backend: &mut B,
        data: &RecurrentData,
        operation: RowOperation<B>,
    ) -> Result<(), BackendError> {
        let mut sequences: Vec<_> = self
            .states
            .iter_mut()
            .zip(&self.ranges)
            .map(|(state, &(first_row, rows, layer))| RecurrentRows {
                state,
                first_row,
                rows: NonZeroUsize::new(rows).unwrap(),
                layer,
            })
            .collect();
        let output = RowsMut::new(
            &mut self.output,
            self.buffers.rows,
            data.layout.delta().value_elements(),
        )?;
        operation(
            backend,
            self.buffers.inputs(),
            &mut sequences,
            output,
            data.slab,
            data.layout,
        )
    }

    pub(crate) fn output(&self, backend: &mut B, data: &RecurrentData) -> Vec<f32> {
        read(
            backend,
            &self.output,
            self.buffers.rows * data.layout.delta().value_elements(),
        )
    }

    pub(crate) fn slabs(&self, backend: &mut B, data: &RecurrentData) -> Vec<Vec<f32>> {
        self.states
            .iter()
            .map(|s| read(backend, s, data.slab.elements()))
            .collect()
    }
}

pub(crate) fn compare_oracle<B: Backend>(
    backend: &mut B,
    data: &RecurrentData,
    initial: Vec<f32>,
    rows: usize,
    run_oracle: BatchOracle<B>,
) -> (Vec<f32>, Vec<f32>) {
    let initial = [initial];
    let mut actual = Batch::new(backend, data, &initial, vec![(0, rows, LAYER)], 0..rows);
    let mut oracle = Batch::new(backend, data, &initial, vec![(0, rows, LAYER)], 0..rows);
    actual.call(backend, data).unwrap();
    backend.synchronize().unwrap();
    run_oracle(backend, &mut oracle, data).unwrap();
    backend.synchronize().unwrap();
    let expected_output = oracle.output(backend, data);
    let expected_slab = oracle.slabs(backend, data).remove(0);
    bits_equal(&actual.output(backend, data), &expected_output);
    bits_equal(&actual.slabs(backend, data)[0], &expected_slab);
    (expected_output, expected_slab)
}

pub(crate) fn compare_long_chunk<B: Backend>(
    backend: &mut B,
    rng: &mut SmallRng,
    shape: GatedDeltaShape,
    order: HeadOrder,
    run_oracle: BatchOracle<B>,
) {
    let data = RecurrentData::new(rng, shape, order, 4096);
    let initial = data.initial_slab(rng);
    let (expected_output, expected_slab) =
        compare_oracle(backend, &data, initial.clone(), 4096, run_oracle);
    let mut split = Batch::new(backend, &data, &[initial], vec![(0, 1537, LAYER)], 0..1537);
    split.call(backend, &data).unwrap();
    let mut output = split.output(backend, &data);
    split.buffers = data.buffers(backend, 1537..4096);
    split.output = upload(backend, &vec![0.0; (4096 - 1537) * shape.value_elements()]);
    split.ranges = vec![(0, 4096 - 1537, LAYER)];
    split.call(backend, &data).unwrap();
    backend.synchronize().unwrap();
    output.extend(split.output(backend, &data));
    bits_equal(&output, &expected_output);
    bits_equal(&split.slabs(backend, &data)[0], &expected_slab);
}

pub(crate) fn check_row_independence<B: Backend>(backend: &mut B) {
    let mut rng = SmallRng::seed_from_u64(0xb1a02);
    for (_, shape) in shapes().into_iter().take(2) {
        for order in ORDERS {
            for n in 1..=8 {
                independence_case(backend, &mut rng, shape, order, &vec![1; n]);
            }
            independence_case(backend, &mut rng, shape, order, &[3, 1, 7]);
        }
    }
}

fn independence_case<B: Backend>(
    backend: &mut B,
    rng: &mut SmallRng,
    shape: GatedDeltaShape,
    order: HeadOrder,
    counts: &[usize],
) {
    let total = counts.iter().sum();
    let data = RecurrentData::new(rng, shape, order, total);
    let initial: Vec<_> = counts.iter().map(|_| data.initial_slab(rng)).collect();
    let layers: Vec<_> = (0..counts.len()).map(|i| i % 3).collect();
    let mut start = 0;
    let original: Vec<_> = counts
        .iter()
        .map(|&count| {
            let range = start..start + count;
            start += count;
            range
        })
        .collect();
    let mut permutation: Vec<_> = (0..counts.len()).collect();
    permutation.shuffle(rng);
    let reordered: Vec<_> = permutation.iter().map(|&i| original[i].clone()).collect();
    let batched_data = data.reordered(&reordered);
    let batched_initial: Vec<_> = permutation.iter().map(|&i| initial[i].clone()).collect();
    start = 0;
    let ranges = permutation
        .iter()
        .map(|&i| {
            let spec = (start, counts[i], layers[i]);
            start += counts[i];
            spec
        })
        .collect();
    let mut batch = Batch::new(backend, &batched_data, &batched_initial, ranges, 0..total);
    batch.call(backend, &batched_data).unwrap();
    let output = batch.output(backend, &batched_data);
    let slabs = batch.slabs(backend, &batched_data);
    for (slot, &i) in permutation.iter().enumerate() {
        let mut alone = Batch::new(
            backend,
            &data,
            &initial[i..i + 1],
            vec![(0, counts[i], layers[i])],
            original[i].clone(),
        );
        alone.call(backend, &data).unwrap();
        let first = batch.ranges[slot].0 * shape.value_elements();
        let end = first + counts[i] * shape.value_elements();
        bits_equal(&output[first..end], &alone.output(backend, &data));
        bits_equal(&slabs[slot], &alone.slabs(backend, &data)[0]);
    }
}

struct Reference {
    matrix: Vec<f64>,
    window: Vec<f64>,
    output: Vec<f64>,
}

fn reference(data: &RecurrentData, initial: &[f32], rows: usize) -> Reference {
    let matrix_start = data.slab.matrix_offset(LAYER).unwrap();
    let window_start = data.slab.window_offset(LAYER).unwrap();
    let mut result = Reference {
        matrix: initial[matrix_start..matrix_start + data.layout.delta().state_elements()]
            .iter()
            .map(|&x| f64::from(x))
            .collect(),
        window: initial
            [window_start..window_start + data.slab.shape().convolution().state_elements()]
            .iter()
            .map(|&x| f64::from(x))
            .collect(),
        output: Vec::new(),
    };
    for row in 0..rows {
        let convolved = convolve_reference(data, &mut result.window, row);
        result
            .output
            .extend(delta_reference(data, &mut result.matrix, &convolved, row));
    }
    result
}

fn convolve_reference(data: &RecurrentData, window: &mut [f64], row: usize) -> Vec<f64> {
    let width = data.slab.shape().convolution().kernel_width();
    let channels = data.layout.packed_qkv_elements();
    window
        .chunks_exact_mut(width)
        .enumerate()
        .map(|(channel, history)| {
            history.copy_within(1.., 0);
            history[width - 1] = f64::from(data.qkv[row * channels + channel]);
            let sum: f64 = history
                .iter()
                .zip(&data.convolution[channel * width..(channel + 1) * width])
                .map(|(x, w)| x * f64::from(*w))
                .sum();
            sum / (1.0 + (-sum).exp())
        })
        .collect()
}

fn stored_head(layout: HeadLayout, head: usize) -> usize {
    let shape = layout.delta();
    let ratio = shape.value_heads() / shape.key_heads();
    match layout.order() {
        HeadOrder::Grouped => head,
        HeadOrder::GgufTiled => (head % ratio) * shape.key_heads() + head / ratio,
    }
}

fn gates_reference(data: &RecurrentData, row: usize, stored: usize) -> (f64, f64) {
    let index = row * data.layout.delta().value_heads() + stored;
    let a = f64::from(data.alpha[index]) + f64::from(data.dt_bias[stored]);
    let softplus = a.max(0.0) + (-a.abs()).exp().ln_1p();
    let log_decay = f64::from(data.negative_exp_a[stored]) * softplus;
    (
        log_decay.exp(),
        1.0 / (1.0 + (-f64::from(data.beta[index])).exp()),
    )
}

fn delta_reference(
    data: &RecurrentData,
    matrix: &mut [f64],
    convolved: &[f64],
    row: usize,
) -> Vec<f64> {
    let shape = data.layout.delta();
    let mut output = vec![0.0; shape.value_elements()];
    for head in 0..shape.value_heads() {
        let stored = stored_head(data.layout, head);
        let key_head = head / (shape.value_heads() / shape.key_heads());
        let first = key_head * shape.key_dim();
        let query = &convolved[first..first + shape.key_dim()];
        let key = &convolved
            [shape.query_elements() + first..shape.query_elements() + first + shape.key_dim()];
        let value_first = 2 * shape.query_elements() + stored * shape.value_dim();
        let value = &convolved[value_first..value_first + shape.value_dim()];
        let state_first = head * shape.key_dim() * shape.value_dim();
        let state = &mut matrix[state_first..state_first + shape.key_dim() * shape.value_dim()];
        let result = update_reference(state, query, key, value, gates_reference(data, row, stored));
        output[stored * shape.value_dim()..(stored + 1) * shape.value_dim()]
            .copy_from_slice(&result);
    }
    output
}

fn update_reference(
    state: &mut [f64],
    query: &[f64],
    key: &[f64],
    value: &[f64],
    gates: (f64, f64),
) -> Vec<f64> {
    let (g, b) = gates;
    let sq =
        1.0 / (query.iter().map(|q| q * q).sum::<f64>() + 1e-6).sqrt() / (key.len() as f64).sqrt();
    let sk = 1.0 / (key.iter().map(|k| k * k).sum::<f64>() + 1e-6).sqrt();
    let columns = value.len();
    let mut output = vec![0.0; columns];
    for (c, &v) in value.iter().enumerate() {
        let pred: f64 = key
            .iter()
            .enumerate()
            .map(|(r, k)| state[r * columns + c] * g * k * sk)
            .sum();
        for (r, (&k, &q)) in key.iter().zip(query).enumerate() {
            let entry = &mut state[r * columns + c];
            *entry = *entry * g + k * sk * (v - pred) * b;
            output[c] += *entry * q * sq;
        }
    }
    output
}

pub(crate) fn check_fp64_reference<B: Backend>(backend: &mut B) {
    let mut rng = SmallRng::seed_from_u64(0xb1a03);
    for (name, shape) in shapes() {
        for order in ORDERS {
            for (rows, tolerance) in [
                (1, TOLERANCE_1_ROW),
                (7, TOLERANCE_7_ROWS),
                (64, TOLERANCE_64_ROWS),
            ] {
                let data = RecurrentData::new(&mut rng, shape, order, rows);
                let initial = data.initial_slab(&mut rng);
                let error = fp64_case(backend, &data, initial, rows);
                eprintln!("{name} {order:?} rows={rows}: max scaled error={error:.9e}, tolerance={tolerance:.9e}");
                assert!(
                    error <= tolerance,
                    "{name} {order:?} rows={rows}: {error} > {tolerance}"
                );
            }
        }
    }
}

fn fp64_case<B: Backend>(
    backend: &mut B,
    data: &RecurrentData,
    initial: Vec<f32>,
    rows: usize,
) -> f64 {
    let expected = reference(data, &initial, rows);
    let mut batch = Batch::new(backend, data, &[initial], vec![(0, rows, LAYER)], 0..rows);
    batch.call(backend, data).unwrap();
    backend.synchronize().unwrap();
    let slab = batch.slabs(backend, data).remove(0);
    let matrix_start = data.slab.matrix_offset(LAYER).unwrap();
    let window_start = data.slab.window_offset(LAYER).unwrap();
    let output_error = max_scaled_error(&batch.output(backend, data), &expected.output);
    let matrix_error = max_scaled_error(
        &slab[matrix_start..matrix_start + expected.matrix.len()],
        &expected.matrix,
    );
    let window_error = max_scaled_error(
        &slab[window_start..window_start + expected.window.len()],
        &expected.window,
    );
    output_error.max(matrix_error).max(window_error)
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum InvalidGate {
    Alpha(f32),
    Beta(f32),
    Bias(f32),
    NegativeExp(f32),
    PositiveExp,
    PositiveExpZeroSoftplus,
    NanLogDecay,
}

impl InvalidGate {
    pub(crate) fn apply(self, data: &mut RecurrentData) {
        let head = 7;
        let index = 3 * data.layout.delta().value_heads() + head;
        match self {
            Self::Alpha(x) => data.alpha[index] = x,
            Self::Beta(x) => data.beta[index] = x,
            Self::Bias(x) => data.dt_bias[head] = x,
            Self::NegativeExp(x) => data.negative_exp_a[head] = x,
            Self::PositiveExp => data.negative_exp_a[head] = 1.0,
            Self::PositiveExpZeroSoftplus => {
                data.negative_exp_a[head] = 1.0;
                data.dt_bias[head] = 0.0;
                // Every row must underflow so another row cannot mask a missing sign check.
                for row in data
                    .alpha
                    .chunks_exact_mut(data.layout.delta().value_heads())
                {
                    row[head] = -200.0;
                }
            }
            Self::NanLogDecay => {
                data.negative_exp_a[head] = 0.0;
                data.alpha[index] = 3e38;
                data.dt_bias[head] = 3e38;
            }
        }
    }
}

pub(crate) fn invalid_gates() -> Vec<InvalidGate> {
    let mut cases = vec![
        InvalidGate::PositiveExp,
        InvalidGate::PositiveExpZeroSoftplus,
        InvalidGate::NanLogDecay,
    ];
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        cases.extend([
            InvalidGate::Alpha(value),
            InvalidGate::Beta(value),
            InvalidGate::Bias(value),
            InvalidGate::NegativeExp(value),
        ]);
    }
    cases
}

pub(crate) fn check_recovery<B: Backend>(
    backend: &mut B,
    batch: &mut Batch<B>,
    invalid: &RecurrentData,
    valid: &RecurrentData,
    before: &[Vec<f32>],
    case: InvalidGate,
) {
    let after = batch.slabs(backend, invalid);
    for (actual, expected) in after.iter().zip(before) {
        bits_equal(actual, expected);
    }
    batch.buffers = valid.buffers(backend, 0..5);
    batch.call(backend, valid).unwrap();
    backend.synchronize().unwrap();
    for (actual, expected) in batch.slabs(backend, valid).iter().zip(before) {
        assert!(
            actual
                .iter()
                .zip(expected)
                .any(|(a, e)| a.to_bits() != e.to_bits()),
            "{case:?}: recovery did not change slab"
        );
    }
}

pub(crate) fn check_extreme_finite_gates<B: Backend>(backend: &mut B, run_oracle: BatchOracle<B>) {
    let mut rng = SmallRng::seed_from_u64(0xb1a05);
    for order in ORDERS {
        for extreme in 0..3 {
            let mut data = RecurrentData::new(&mut rng, shapes()[0].1, order, 7);
            match extreme {
                0 => data.beta.fill(3e38),
                1 => data.beta.fill(-3e38),
                _ => {
                    data.negative_exp_a.fill(-1.0);
                    data.alpha.fill(3e38);
                    data.dt_bias.fill(3e38);
                }
            }
            let initial = data.initial_slab(&mut rng);
            compare_oracle(backend, &data, initial, 7, run_oracle);
        }
    }
}
