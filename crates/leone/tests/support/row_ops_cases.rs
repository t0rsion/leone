use super::row_checks::{bits_equal, max_scaled_error, random, read, upload};
use leone::backend::{
    Backend, BackendError, BufferLayout, HeadNormRopeShape, MropePosition, QueryGateShape,
    RowPositions, Rows, RowsMut,
};
use leone::{CpuBackend, Position, VectorShape};
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use std::num::NonZeroUsize;

pub(crate) const ROW_COUNTS: [usize; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 64];
const ROW_NORM_EPSILON: f32 = 1e-6;
const RMS_NORM_ROWS_TOLERANCE: f64 = 2e-6;
const HEAD_NORM_ROPE_ROWS_TOLERANCE: f64 = 1e-6;
// The FP32 rotary phase `position * frequency` carries an error that grows with the position.
const HEAD_NORM_ROPE_PHASE_ULPS: f64 = 2.0;

pub(crate) fn upload_words<B: Backend>(backend: &mut B, values: &[u32]) -> B::Buffer {
    let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
    backend
        .upload(BufferLayout::u32(values.len()).unwrap(), &bytes)
        .unwrap()
}

fn single_argmax<B: Backend>(backend: &mut B, values: &[f32]) -> u32 {
    let input = upload(backend, values);
    let mut output = upload_words(backend, &[0]);
    backend.argmax(&input, &mut output).unwrap();
    backend.synchronize().unwrap();
    let mut result = [0];
    backend.read_u32(&output, &mut result).unwrap();
    result[0]
}

fn argmax_data(rng: &mut SmallRng, rows: usize, width: usize) -> Vec<f32> {
    let mut data = random(rng, rows * width, -2.0, 2.0);
    for (index, row) in data.chunks_exact_mut(width).enumerate() {
        match index % 8 {
            1 => {
                row[width / 4] = 9.0;
                row[width / 2] = 9.0;
                row[width - 1] = 9.0;
            }
            2 => row.fill(-3.0),
            3 => {
                row[0] = f32::NAN;
                row[width / 2] = f32::NAN;
                row[width - 1] = f32::NAN;
            }
            4 => {
                row[0] = f32::NEG_INFINITY;
                row[width / 2] = f32::NEG_INFINITY;
                row[width - 1] = f32::NEG_INFINITY;
            }
            5 => row[width - 1] = 10.0,
            6 => row.fill(f32::NAN),
            7 => row.fill(f32::NEG_INFINITY),
            _ => {}
        }
    }
    shuffle_rows(rng, &data, width)
}

fn shuffle_rows(rng: &mut SmallRng, data: &[f32], width: usize) -> Vec<f32> {
    let mut rows: Vec<_> = data.chunks_exact(width).collect();
    rows.shuffle(rng);
    rows.into_iter().flatten().copied().collect()
}

pub(crate) struct ArgmaxOutput {
    pub(crate) backend_name: &'static str,
    pub(crate) offsets: &'static [usize],
    pub(crate) tail: usize,
    pub(crate) check_allocations: bool,
}

pub(crate) fn argmax_rows_equal_single_row_argmax<B: Backend>(
    backend: &mut B,
    output: ArgmaxOutput,
) {
    let mut cpu = CpuBackend::new();
    let mut rng = SmallRng::seed_from_u64(0xb2a01);
    for width in [1, 31, 4096, 248_320] {
        for rows in ROW_COUNTS {
            let data = argmax_data(&mut rng, rows, width);
            for &offset in output.offsets {
                check_argmax_rows(backend, &mut cpu, &data, width, &output, offset);
            }
        }
    }
}

fn check_argmax_rows<B: Backend>(
    backend: &mut B,
    cpu: &mut CpuBackend,
    data: &[f32],
    width: usize,
    output: &ArgmaxOutput,
    output_offset: usize,
) {
    let rows = data.len() / width;
    let input = upload(backend, data);
    let end = output_offset + rows;
    let initial: Vec<_> = (0..end + output.tail)
        .map(|r| 0xa5a5_0000 + r as u32)
        .collect();
    let mut indices = upload_words(backend, &initial);
    let allocations = output
        .check_allocations
        .then(|| backend.memory_accounting().allocations);
    backend
        .argmax_rows(
            Rows::new(&input, rows, width).unwrap(),
            &mut indices,
            output_offset,
        )
        .unwrap();
    backend.synchronize().unwrap();
    if let Some(allocations) = allocations {
        assert_eq!(backend.memory_accounting().allocations, allocations);
    }
    let mut actual = vec![0; initial.len()];
    backend.read_u32(&indices, &mut actual).unwrap();
    for (r, row) in data.chunks_exact(width).enumerate() {
        assert_eq!(
            actual[output_offset + r],
            single_argmax(backend, row),
            "{} argmax width={width} rows={rows} row={r}",
            output.backend_name
        );
        assert_eq!(
            actual[output_offset + r],
            single_argmax(cpu, row),
            "CPU argmax width={width} rows={rows} row={r}"
        );
    }
    assert_eq!(&actual[..output_offset], &initial[..output_offset]);
    assert_eq!(&actual[end..], &initial[end..]);
}

fn norm_data(rng: &mut SmallRng, rows: usize, width: usize) -> Vec<f32> {
    let mut data = random(rng, rows * width, -2.0, 2.0);
    for (r, row) in data.chunks_exact_mut(width).enumerate() {
        let scale = [1.0, 1e-4, 0.0, 8.0][r % 4];
        for value in row {
            *value *= scale;
        }
    }
    shuffle_rows(rng, &data, width)
}

fn row_norm_reference(input: &[f32], weights: &[f32], epsilon: f32) -> Vec<f64> {
    let mut output = Vec::with_capacity(input.len());
    for row in input.chunks_exact(weights.len()) {
        let mean = row.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / row.len() as f64;
        let denominator = (mean + f64::from(epsilon)).sqrt();
        output.extend(
            row.iter()
                .zip(weights)
                .map(|(&x, &w)| f64::from(x) * f64::from(w) / denominator),
        );
    }
    output
}

fn report_row_error(label: &str, width: usize, rows: usize, error: f64, tolerance: f64) {
    eprintln!(
        "{label} width={width} rows={rows}: max scaled error={error:.9e}, tolerance={tolerance:.9e}"
    );
    assert!(error <= tolerance, "{label}: {error} > {tolerance}");
}

pub(crate) fn rms_norm_rows_q8_equal_single_row_rms_norm<B: Backend>(backend: &mut B) {
    let mut rng = SmallRng::seed_from_u64(0xb2a02);
    for width in [4096, 12_288, 32, 100] {
        for rows in ROW_COUNTS {
            let data = norm_data(&mut rng, rows, width);
            let weights = random(&mut rng, width, -1.5, 1.5);
            check_rms_rows(backend, &data, &weights);
        }
    }
}

fn check_rms_rows<B: Backend>(backend: &mut B, data: &[f32], weights: &[f32]) {
    let width = weights.len();
    let rows = data.len() / width;
    let input = upload(backend, data);
    let weight = upload(backend, weights);
    let mut output = upload(backend, &vec![19.0; (rows + 2) * width]);
    backend
        .rms_norm_rows_q8(
            Rows::new(&input, rows, width).unwrap(),
            &weight,
            RowsMut::new(&mut output, rows, width).unwrap(),
            ROW_NORM_EPSILON,
        )
        .unwrap();
    backend.synchronize().unwrap();
    let actual = read(backend, &output, (rows + 2) * width);
    let mut expected = upload(backend, &vec![0.0; width]);
    for (r, row) in data.chunks_exact(width).enumerate() {
        let one = upload(backend, row);
        backend
            .rms_norm(
                &one,
                &weight,
                &mut expected,
                VectorShape::new(1, width).unwrap(),
                ROW_NORM_EPSILON,
            )
            .unwrap();
        backend.synchronize().unwrap();
        bits_equal(
            &actual[r * width..(r + 1) * width],
            &read(backend, &expected, width),
        );
    }
    bits_equal(&actual[data.len()..], &vec![19.0; 2 * width]);
    let reference = row_norm_reference(data, weights, ROW_NORM_EPSILON);
    report_row_error(
        "rms_norm_rows_q8",
        width,
        rows,
        max_scaled_error(&actual[..data.len()], &reference),
        RMS_NORM_ROWS_TOLERANCE,
    );
}

pub(crate) fn row_rope_shapes() -> [HeadNormRopeShape; 3] {
    [
        HeadNormRopeShape::new(16, 256, 64, 10_000_000.0, [12, 10, 10], ROW_NORM_EPSILON).unwrap(),
        HeadNormRopeShape::new(4, 256, 64, 10_000_000.0, [12, 10, 10], ROW_NORM_EPSILON).unwrap(),
        HeadNormRopeShape::new(3, 9, 6, 10_000.0, [1, 1, 1], ROW_NORM_EPSILON).unwrap(),
    ]
}

fn shuffled_positions(rng: &mut SmallRng, rows: usize) -> Vec<usize> {
    let mut positions: Vec<_> = [0, 1, 131_071].into_iter().take(rows).collect();
    while positions.len() < rows {
        let position = rng.random_range(2..131_071);
        if !positions.contains(&position) {
            positions.push(position);
        }
    }
    positions.shuffle(rng);
    positions
}

#[allow(dead_code, reason = "Each test binary uses one RoPE capacity case")]
#[derive(Clone, Copy)]
pub(crate) enum RopeCapacity {
    PaddedOutput,
    ExactAndPadded,
}

pub(crate) struct RopeRowsCase {
    pub(crate) shape: HeadNormRopeShape,
    pub(crate) data: Vec<f32>,
    pub(crate) weights: Vec<f32>,
    pub(crate) positions: Vec<usize>,
}

impl RopeRowsCase {
    pub(crate) fn new(rng: &mut SmallRng, shape: HeadNormRopeShape, rows: usize) -> Self {
        Self {
            shape,
            data: norm_data(rng, rows, shape.vectors().elements().unwrap()),
            weights: random(rng, shape.head_dim(), -1.5, 1.5),
            positions: shuffled_positions(rng, rows),
        }
    }

    pub(crate) fn check<B: Backend>(&self, backend: &mut B, capacity: RopeCapacity) {
        let width = self.shape.vectors().elements().unwrap();
        let rows = self.positions.len();
        let input = upload(backend, &self.data);
        let weight = upload(backend, &self.weights);
        let mut words: Vec<_> = self.positions.iter().map(|&p| p as u32).collect();
        words.push(u32::MAX);
        let device_positions = upload_words(backend, &words);
        for (label, positions) in [
            (
                "head_norm_rope_rows host",
                RowPositions::Host(&self.positions),
            ),
            (
                "head_norm_rope_rows device",
                RowPositions::Device {
                    positions: &device_positions,
                    rows: NonZeroUsize::new(rows).unwrap(),
                },
            ),
        ] {
            let output_rows = match capacity {
                RopeCapacity::PaddedOutput => rows + 2,
                RopeCapacity::ExactAndPadded => rows,
            };
            let mut output = upload(backend, &vec![19.0; output_rows * width]);
            self.run_rows(backend, &input, &weight, &mut output, positions);
            let actual = read(backend, &output, output_rows * width);
            let active = &actual[..self.data.len()];
            self.check_single_rows(backend, &weight, active);
            match capacity {
                RopeCapacity::PaddedOutput => {
                    bits_equal(&actual[self.data.len()..], &vec![19.0; 2 * width]);
                }
                RopeCapacity::ExactAndPadded => {
                    self.check_padded_input_output(backend, &weight, positions, active);
                }
            }
            let reference = self.reference();
            for (r, &position) in self.positions.iter().enumerate() {
                let span = r * width..(r + 1) * width;
                report_row_error(
                    &format!("{label} position={position}"),
                    width,
                    rows,
                    max_scaled_error(&actual[span.clone()], &reference[span]),
                    rope_tolerance(position),
                );
            }
        }
    }

    fn run_rows<B: Backend>(
        &self,
        backend: &mut B,
        input: &B::Buffer,
        weight: &B::Buffer,
        output: &mut B::Buffer,
        positions: RowPositions<'_, B::Buffer>,
    ) {
        let width = self.shape.vectors().elements().unwrap();
        let rows = self.positions.len();
        backend
            .head_norm_rope_rows(
                Rows::new(input, rows, width).unwrap(),
                weight,
                RowsMut::new(output, rows, width).unwrap(),
                self.shape,
                positions,
            )
            .unwrap();
        backend.synchronize().unwrap();
    }

    fn check_padded_input_output<B: Backend>(
        &self,
        backend: &mut B,
        weight: &B::Buffer,
        positions: RowPositions<'_, B::Buffer>,
        expected: &[f32],
    ) {
        let width = self.shape.vectors().elements().unwrap();
        let capacity = (self.positions.len() + 2) * width;
        let mut input_values = self.data.clone();
        input_values.resize(capacity, 19.0);
        let capacity_input = upload(backend, &input_values);
        let mut capacity_output = upload(backend, &vec![19.0; capacity]);
        self.run_rows(
            backend,
            &capacity_input,
            weight,
            &mut capacity_output,
            positions,
        );
        let capacity_actual = read(backend, &capacity_output, capacity);
        bits_equal(&capacity_actual[..self.data.len()], expected);
        bits_equal(&capacity_actual[self.data.len()..], &vec![19.0; 2 * width]);
        let capacity_input_actual = read(backend, &capacity_input, capacity);
        bits_equal(
            &capacity_input_actual[self.data.len()..],
            &vec![19.0; 2 * width],
        );
    }

    fn check_single_rows<B: Backend>(&self, backend: &mut B, weight: &B::Buffer, actual: &[f32]) {
        let width = self.shape.vectors().elements().unwrap();
        for (r, row) in self.data.chunks_exact(width).enumerate() {
            let one = upload(backend, row);
            let device_position = upload_words(backend, &[self.positions[r] as u32]);
            let mut expected = upload(backend, &vec![0.0; width]);
            for position in [
                Position::Host(self.positions[r]),
                Position::Device(&device_position),
            ] {
                backend
                    .head_norm_rope(
                        &one,
                        weight,
                        &mut expected,
                        self.shape,
                        MropePosition::Text(position),
                    )
                    .unwrap();
                backend.synchronize().unwrap();
                bits_equal(
                    &actual[r * width..(r + 1) * width],
                    &read(backend, &expected, width),
                );
            }
        }
    }

    fn reference(&self) -> Vec<f64> {
        let mut output = row_norm_reference(&self.data, &self.weights, self.shape.epsilon());
        let width = self.shape.vectors().elements().unwrap();
        for (row, &position) in output.chunks_exact_mut(width).zip(&self.positions) {
            rotate_text_reference(row, self.shape, position);
        }
        output
    }
}

fn rope_tolerance(position: usize) -> f64 {
    HEAD_NORM_ROPE_ROWS_TOLERANCE
        + HEAD_NORM_ROPE_PHASE_ULPS * position as f64 * f64::from(f32::EPSILON)
}

fn rotate_text_reference(values: &mut [f64], shape: HeadNormRopeShape, position: usize) {
    let half = shape.rotary_dim() / 2;
    for head in values.chunks_exact_mut(shape.head_dim()) {
        for pair in 0..half {
            let phase = position as f64
                / f64::from(shape.theta()).powf(2.0 * pair as f64 / shape.rotary_dim() as f64);
            let (sin, cos) = phase.sin_cos();
            let (left, right) = (head[pair], head[pair + half]);
            head[pair] = left * cos - right * sin;
            head[pair + half] = right * cos + left * sin;
        }
    }
}

pub(crate) fn head_norm_rope_rows_equal_single_row_calls<B: Backend>(
    backend: &mut B,
    capacity: RopeCapacity,
) {
    let mut rng = SmallRng::seed_from_u64(0xb2a03);
    for shape in row_rope_shapes() {
        for rows in ROW_COUNTS {
            RopeRowsCase::new(&mut rng, shape, rows).check(backend, capacity);
        }
    }
}

fn check_row_status(
    result: Result<(), BackendError>,
    completion: Result<(), BackendError>,
    invalid: bool,
) {
    if invalid {
        assert!(result.is_err() || completion.is_err());
    } else {
        result.unwrap();
        completion.unwrap();
    }
}

pub(crate) fn head_norm_rope_rows_report_non_finite_inputs<B: Backend>(backend: &mut B) {
    let mut rng = SmallRng::seed_from_u64(0xb2a04);
    let case = RopeRowsCase::new(&mut rng, row_rope_shapes()[0], 3);
    let width = case.shape.vectors().elements().unwrap();
    let mut invalid = case.data.clone();
    invalid[width + width / 2] = f32::NAN;
    let weight = upload(backend, &case.weights);
    let mut output = upload(backend, &vec![0.0; case.data.len()]);
    for (data, invalid) in [(&invalid, true), (&case.data, false)] {
        let input = upload(backend, data);
        let result = backend.head_norm_rope_rows(
            Rows::new(&input, 3, width).unwrap(),
            &weight,
            RowsMut::new(&mut output, 3, width).unwrap(),
            case.shape,
            RowPositions::Host(&case.positions),
        );
        check_row_status(result, backend.synchronize(), invalid);
    }
}

const HEAD_OP_SHAPES: [(usize, usize); 3] = [(16, 256), (32, 128), (3, 7)];
const HEAD_OP_ROWS: [usize; 3] = [1, 7, 64];

struct QueryGateOutputs {
    query: Vec<f32>,
    gate: Vec<f32>,
    gated: Vec<f32>,
}

fn query_gate_ops<B: Backend>(
    backend: &mut B,
    packed: &[f32],
    heads: usize,
    dim: usize,
) -> QueryGateOutputs {
    let elements = heads * dim;
    let input = upload(backend, packed);
    let mut query = upload(backend, &vec![0.0; elements]);
    let mut gate = upload(backend, &vec![0.0; elements]);
    let mut gated = upload(backend, &vec![0.0; elements]);
    let shape = QueryGateShape::new(heads, dim).unwrap();
    backend
        .split_query_gate(&input, &mut query, &mut gate, shape)
        .unwrap();
    let vectors = VectorShape::new(heads, dim).unwrap();
    backend
        .sigmoid_gate(&query, &gate, &mut gated, vectors)
        .unwrap();
    backend.synchronize().unwrap();
    QueryGateOutputs {
        query: read(backend, &query, elements),
        gate: read(backend, &gate, elements),
        gated: read(backend, &gated, elements),
    }
}

fn check_query_gate_rows<B: Backend>(
    backend: &mut B,
    rng: &mut SmallRng,
    shape: (usize, usize),
    rows: usize,
) {
    let (heads, dim) = shape;
    let width = heads * dim;
    let packed = random(rng, rows * 2 * width, -8.0, 8.0);
    let all = query_gate_ops(backend, &packed, rows * heads, dim);
    for (row, chunk) in packed.chunks(2 * width).enumerate() {
        let single = query_gate_ops(backend, chunk, heads, dim);
        let span = row * width..(row + 1) * width;
        bits_equal(&all.query[span.clone()], &single.query);
        bits_equal(&all.gate[span.clone()], &single.gate);
        bits_equal(&all.gated[span], &single.gated);
    }
}

fn gated_norm_op<B: Backend>(
    backend: &mut B,
    input: &[f32],
    gate: &[f32],
    weights: &[f32],
    heads: usize,
) -> Vec<f32> {
    let buffers = [
        upload(backend, input),
        upload(backend, gate),
        upload(backend, weights),
    ];
    let mut output = upload(backend, &vec![0.0; input.len()]);
    let shape = VectorShape::new(heads, weights.len()).unwrap();
    backend
        .gated_rms_norm(
            &buffers[0],
            &buffers[1],
            &buffers[2],
            &mut output,
            shape,
            1e-6,
        )
        .unwrap();
    backend.synchronize().unwrap();
    read(backend, &output, input.len())
}

fn check_gated_norm_rows<B: Backend>(
    backend: &mut B,
    rng: &mut SmallRng,
    shape: (usize, usize),
    rows: usize,
) {
    let (heads, dim) = shape;
    let width = heads * dim;
    let input = random(rng, rows * width, -4.0, 4.0);
    let gate = random(rng, rows * width, -8.0, 8.0);
    let weights = random(rng, dim, 0.5, 1.5);
    let all = gated_norm_op(backend, &input, &gate, &weights, rows * heads);
    for row in 0..rows {
        let span = row * width..(row + 1) * width;
        let single = gated_norm_op(
            backend,
            &input[span.clone()],
            &gate[span.clone()],
            &weights,
            heads,
        );
        bits_equal(&all[span], &single);
    }
}

pub(crate) fn head_ops_over_rows_equal_single_row_calls<B: Backend>(backend: &mut B) {
    let mut rng = SmallRng::seed_from_u64(0xb2a05);
    for shape in HEAD_OP_SHAPES {
        for rows in HEAD_OP_ROWS {
            check_query_gate_rows(backend, &mut rng, shape, rows);
            check_gated_norm_rows(backend, &mut rng, shape, rows);
        }
    }
}
