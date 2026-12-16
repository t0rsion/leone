mod support;
use leone::backend::{
    HeadNormRopeShape, LogitRows, MropePosition, QueryGateShape, RecurrentShape, RowWorkspacePlan,
};
use leone::{
    AttentionShape, Backend, BackendError, BufferLayout, GatedDeltaShape, Position, VectorShape,
};
use leone_cuda::{CudaBackend, CudaBuffer};
use std::error::Error;
use std::num::NonZeroUsize;
use support::{bits_equal, upload_f32 as upload};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn allocate(backend: &mut CudaBackend, elements: usize) -> TestResult<CudaBuffer> {
    Ok(backend.allocate(BufferLayout::f32(elements)?)?)
}

fn read(backend: &mut CudaBackend, buffer: &CudaBuffer, count: usize) -> TestResult<Vec<f32>> {
    let mut output = vec![0.0; count];
    backend.read_f32(buffer, &mut output)?;
    Ok(output)
}

fn values(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 23 + seed * 11) % 113) as f32 / 23.0 - 2.0)
        .collect()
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
fn query_gate_split_and_sigmoid_match_scalar_oracle() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    assert!(backend.hybrid_activation_supported());
    for (heads, dim) in [(3, 7), (24, 256)] {
        query_gate_case(&mut backend, QueryGateShape::new(heads, dim)?)?;
    }
    Ok(())
}

fn query_gate_case(backend: &mut CudaBackend, shape: QueryGateShape) -> TestResult {
    let source = values(shape.packed_elements(), 8);
    let input = upload(backend, &source)?;
    let mut query = allocate(backend, shape.elements())?;
    let mut gate = allocate(backend, shape.elements())?;
    let mut output = allocate(backend, shape.elements())?;
    backend.split_query_gate(&input, &mut query, &mut gate, shape)?;
    backend.sigmoid_gate(
        &query,
        &gate,
        &mut output,
        VectorShape::new(shape.heads(), shape.head_dim())?,
    )?;
    check_query_gate(backend, &query, &gate, &output, &source, shape)
}

fn check_query_gate(
    backend: &mut CudaBackend,
    query: &CudaBuffer,
    gate: &CudaBuffer,
    output: &CudaBuffer,
    source: &[f32],
    shape: QueryGateShape,
) -> TestResult {
    let mut expected_q = Vec::new();
    let mut expected_gate = Vec::new();
    for head in source.chunks_exact(2 * shape.head_dim()) {
        expected_q.extend_from_slice(&head[..shape.head_dim()]);
        expected_gate.extend_from_slice(&head[shape.head_dim()..]);
    }
    assert_eq!(read(backend, query, shape.elements())?, expected_q);
    assert_eq!(read(backend, gate, shape.elements())?, expected_gate);
    let expected: Vec<_> = expected_q
        .iter()
        .zip(&expected_gate)
        .map(|(q, z)| f64::from(*q) / (1.0 + (-f64::from(*z)).exp()))
        .collect();
    close(&read(backend, output, shape.elements())?, &expected, 1e-6);
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn gated_rms_norm_matches_f64_oracle() -> TestResult {
    for (heads, width) in [(3, 7), (48, 128)] {
        norm_case(VectorShape::new(heads, width)?)?;
    }
    Ok(())
}

fn norm_case(shape: VectorShape) -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let n = shape.elements()?;
    let input = values(n, 1);
    let gate = values(n, 2);
    let weights = values(shape.columns(), 3);
    let buffers = [
        upload(&mut backend, &input)?,
        upload(&mut backend, &gate)?,
        upload(&mut backend, &weights)?,
    ];
    let mut output = allocate(&mut backend, n)?;
    backend.gated_rms_norm(
        &buffers[0],
        &buffers[1],
        &buffers[2],
        &mut output,
        shape,
        1e-6,
    )?;
    let normalized = norm_oracle(&input, &weights, shape.columns());
    let expected: Vec<_> = normalized
        .iter()
        .zip(&gate)
        .map(|(x, z)| {
            let z = f64::from(*z);
            x * z / (1.0 + (-z).exp())
        })
        .collect();
    close(&read(&mut backend, &output, n)?, &expected, 2e-6);
    Ok(())
}

fn norm_oracle(input: &[f32], weights: &[f32], width: usize) -> Vec<f64> {
    let mut output = Vec::with_capacity(input.len());
    for row in input.chunks_exact(width) {
        let rms =
            (row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / width as f64 + 1e-6).sqrt();
        output.extend(
            row.iter()
                .zip(weights)
                .map(|(x, w)| f64::from(*x) * f64::from(*w) / rms),
        );
    }
    output
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn partial_mrope_matches_f64_oracle_for_host_axes_and_device_text() -> TestResult {
    for shape in [
        HeadNormRopeShape::new(3, 16, 12, 10_000.0, [2, 2, 2], 1e-6)?,
        HeadNormRopeShape::new(24, 256, 64, 10_000_000.0, [12, 10, 10], 1e-6)?,
    ] {
        rotary_case(shape, [47, 13, 7], false)?;
        rotary_case(shape, [8192; 3], true)?;
    }
    Ok(())
}

fn rotary_case(shape: HeadNormRopeShape, axes: [usize; 3], device: bool) -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let input = values(shape.vectors().elements()?, 5);
    let weights = values(shape.head_dim(), 9);
    let input_device = upload(&mut backend, &input)?;
    let weights_device = upload(&mut backend, &weights)?;
    let mut output = allocate(&mut backend, input.len())?;
    let position = upload_position(&mut backend, axes[0])?;
    let position = if device {
        MropePosition::Text(Position::Device(&position))
    } else {
        MropePosition::Axes(axes)
    };
    backend.head_norm_rope(&input_device, &weights_device, &mut output, shape, position)?;
    close(
        &read(&mut backend, &output, input.len())?,
        &rotary_oracle(&input, &weights, shape, axes),
        6e-4,
    );
    Ok(())
}

fn rotary_oracle(
    input: &[f32],
    weights: &[f32],
    shape: HeadNormRopeShape,
    axes: [usize; 3],
) -> Vec<f64> {
    let mut output = norm_oracle(input, weights, shape.head_dim());
    let half = shape.rotary_dim() / 2;
    for row in output.chunks_exact_mut(shape.head_dim()) {
        for pair in 0..half {
            let axis = pair % 3;
            let axis = if axis != 0 && pair / 3 < shape.sections()[axis] {
                axis
            } else {
                0
            };
            let phase = axes[axis] as f64
                / f64::from(shape.theta()).powf(2.0 * pair as f64 / shape.rotary_dim() as f64);
            let (sine, cosine) = phase.sin_cos();
            let (left, right) = (row[pair], row[pair + half]);
            row[pair] = left * cosine - right * sine;
            row[pair + half] = right * cosine + left * sine;
        }
    }
    output
}

fn upload_position(backend: &mut CudaBackend, position: usize) -> TestResult<CudaBuffer> {
    Ok(backend.upload(BufferLayout::u32(1)?, &(position as u32).to_le_bytes())?)
}

struct InvalidInputs {
    backend: CudaBackend,
    finite: CudaBuffer,
    invalid: CudaBuffer,
    weights: CudaBuffer,
    output: CudaBuffer,
    shape: VectorShape,
}

impl InvalidInputs {
    fn new(rows: usize, columns: usize) -> TestResult<Self> {
        let mut backend = CudaBackend::new(0)?;
        let shape = VectorShape::new(rows, columns)?;
        let n = shape.elements()?;
        let mut invalid = values(n, 2);
        invalid[n - 1] = f32::NAN;
        Ok(Self {
            finite: upload(&mut backend, &values(n, 1))?,
            invalid: upload(&mut backend, &invalid)?,
            weights: upload(&mut backend, &vec![1.0; columns])?,
            output: upload(&mut backend, &vec![42.0; n])?,
            backend,
            shape,
        })
    }

    fn unchanged_after_error(&mut self) -> TestResult {
        let error = self.backend.synchronize().unwrap_err().to_string();
        assert!(
            error.contains("arithmetic inputs must be finite"),
            "{error}"
        );
        let n = self.shape.elements()?;
        assert_eq!(read(&mut self.backend, &self.output, n)?, vec![42.0; n]);
        self.backend.synchronize()?;
        Ok(())
    }
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn arithmetic_input_errors_preserve_all_outputs_and_remain_pending() -> TestResult {
    let mut input = InvalidInputs::new(3, 256)?;
    input.backend.sigmoid_gate(
        &input.finite,
        &input.invalid,
        &mut input.output,
        input.shape,
    )?;
    input
        .backend
        .sigmoid_gate(&input.finite, &input.finite, &mut input.output, input.shape)?;
    input.unchanged_after_error()?;
    input.backend.gated_rms_norm(
        &input.finite,
        &input.invalid,
        &input.weights,
        &mut input.output,
        input.shape,
        1e-6,
    )?;
    input.unchanged_after_error()
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn rotary_input_error_preserves_all_heads() -> TestResult {
    let mut input = InvalidInputs::new(24, 256)?;
    let shape = HeadNormRopeShape::new(24, 256, 64, 10_000_000.0, [12, 10, 10], 1e-6)?;
    input.backend.head_norm_rope(
        &input.invalid,
        &input.weights,
        &mut input.output,
        shape,
        MropePosition::Axes([19, 3, 7]),
    )?;
    input.unchanged_after_error()
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn computed_activation_overflow_reports_and_clears_at_sync() -> TestResult {
    let mut backend = CudaBackend::new(0)?;
    let input = upload(&mut backend, &[1.0; 32])?;
    let weight = upload(&mut backend, &[f32::MAX; 32])?;
    let gate = upload(&mut backend, &[1000.0; 32])?;
    let mut output = allocate(&mut backend, 32)?;
    backend.gated_rms_norm(
        &input,
        &gate,
        &weight,
        &mut output,
        VectorShape::new(1, 32)?,
        1e-6,
    )?;
    assert!(backend
        .synchronize()
        .unwrap_err()
        .to_string()
        .contains("arithmetic output must be finite"));
    backend.synchronize()?;
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn activation_decode_graph_sigmoid_gate() -> TestResult {
    for (heads, width) in [(3, 7), (24, 256)] {
        let shape = VectorShape::new(heads, width)?;
        activation_graph_case(
            shape,
            |backend, inputs, _, output| {
                Ok(backend.sigmoid_gate(&inputs[0], &inputs[1], output, shape)?)
            },
            |inputs, _| {
                inputs[0]
                    .iter()
                    .zip(&inputs[1])
                    .map(|(x, z)| f64::from(*x) / (1.0 + (-f64::from(*z)).exp()))
                    .collect()
            },
            1e-6,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn activation_decode_graph_gated_rms_norm() -> TestResult {
    for (heads, width) in [(3, 7), (48, 128)] {
        let shape = VectorShape::new(heads, width)?;
        activation_graph_case(
            shape,
            |backend, inputs, _, output| {
                Ok(backend
                    .gated_rms_norm(&inputs[0], &inputs[1], &inputs[2], output, shape, 1e-6)?)
            },
            |inputs, _| {
                norm_oracle(&inputs[0], &inputs[2], width)
                    .iter()
                    .zip(&inputs[1])
                    .map(|(x, z)| {
                        let z = f64::from(*z);
                        x * z / (1.0 + (-z).exp())
                    })
                    .collect()
            },
            2e-6,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn activation_decode_graph_head_norm_rope() -> TestResult {
    for shape in [
        HeadNormRopeShape::new(3, 16, 12, 10_000.0, [2, 2, 2], 1e-6)?,
        HeadNormRopeShape::new(24, 256, 64, 10_000_000.0, [12, 10, 10], 1e-6)?,
    ] {
        for device in [false, true] {
            rotary_graph_case(shape, device)?;
        }
    }
    Ok(())
}

fn rotary_graph_case(shape: HeadNormRopeShape, device: bool) -> TestResult {
    activation_graph_case(
        shape.vectors(),
        |backend, inputs, position, output| {
            let position = if device {
                MropePosition::Text(Position::Device(position))
            } else {
                MropePosition::Axes([47, 13, 7])
            };
            Ok(backend.head_norm_rope(&inputs[0], &inputs[2], output, shape, position)?)
        },
        |inputs, position| {
            let axes = if device { [position; 3] } else { [47, 13, 7] };
            rotary_oracle(&inputs[0], &inputs[2], shape, axes)
        },
        6e-4,
    )
}

fn prepare_activation_graph(backend: &mut CudaBackend) -> TestResult {
    // The status word is created by a synchronous copy, which stream capture rejects.
    backend.prepare_row_workspace(RowWorkspacePlan {
        rows: NonZeroUsize::new(1).unwrap(),
        logits: LogitRows::Last,
        vocabulary: 1,
        hidden: 1,
        recurrent: RecurrentShape::new(GatedDeltaShape::new(1, 1, 1, 1)?, 2)?,
        attention: AttentionShape::new(1, 1, 2, 1)?,
    })?;
    Ok(())
}

fn activation_graph_case(
    shape: VectorShape,
    launch: impl Fn(&mut CudaBackend, &[CudaBuffer; 3], &CudaBuffer, &mut CudaBuffer) -> TestResult,
    oracle: impl Fn(&[Vec<f32>; 3], usize) -> Vec<f64>,
    tolerance: f64,
) -> TestResult {
    let mut graph = ActivationGraph::new(shape, launch)?;
    graph.capture()?;
    for seed in [11, 17] {
        let host = [
            values(graph.n, seed),
            values(graph.n, seed + 1),
            values(shape.columns(), seed + 2),
        ];
        let text_position = seed * 37;
        graph.update(&host, text_position)?;
        let actual = graph.check_replay()?;
        close(&actual, &oracle(&host, text_position), tolerance);
    }
    let rejected = graph.queue_invalid_replays()?;
    graph.check_pending_error(&rejected)?;
    graph.check_replay()?;
    graph.backend.drop_decode_graph()?;
    Ok(())
}

struct ActivationGraph<F> {
    backend: CudaBackend,
    inputs: [CudaBuffer; 3],
    copy_sources: Vec<CudaBuffer>,
    position: CudaBuffer,
    sentinel: CudaBuffer,
    output: CudaBuffer,
    eager: CudaBuffer,
    n: usize,
    launch: F,
}

fn upload_activation_inputs(
    backend: &mut CudaBackend,
    n: usize,
    width: usize,
) -> TestResult<[CudaBuffer; 3]> {
    Ok([
        upload(backend, &values(n, 1))?,
        upload(backend, &values(n, 2))?,
        upload(backend, &values(width, 3))?,
    ])
}

impl<F> ActivationGraph<F>
where
    F: Fn(&mut CudaBackend, &[CudaBuffer; 3], &CudaBuffer, &mut CudaBuffer) -> TestResult,
{
    fn new(shape: VectorShape, launch: F) -> TestResult<Self> {
        let mut backend = CudaBackend::new(0)?;
        prepare_activation_graph(&mut backend)?;
        let n = shape.elements()?;
        let inputs = upload_activation_inputs(&mut backend, n, shape.columns())?;
        let position = upload_position(&mut backend, 47)?;
        let sentinel = upload(&mut backend, &vec![42.0; n])?;
        Ok(Self {
            output: backend.clone_buffer(&sentinel)?,
            eager: allocate(&mut backend, n)?,
            backend,
            inputs,
            copy_sources: Vec::new(),
            position,
            sentinel,
            n,
            launch,
        })
    }

    fn capture(&mut self) -> TestResult {
        self.backend.retain_decode_graph_buffers(&[
            &self.inputs[0],
            &self.inputs[1],
            &self.inputs[2],
            &self.position,
            &self.output,
        ])?;
        self.backend.begin_decode_graph()?;
        let launched = (self.launch)(
            &mut self.backend,
            &self.inputs,
            &self.position,
            &mut self.output,
        );
        let captured = self.backend.end_decode_graph();
        launched?;
        captured?;
        bits_equal(
            &read(&mut self.backend, &self.output, self.n)?,
            &vec![42.0; self.n],
        );
        Ok(())
    }

    fn update(&mut self, host: &[Vec<f32>; 3], position: usize) -> TestResult {
        self.copy_sources.clear();
        for (input, values) in self.inputs.iter_mut().zip(host) {
            let source = upload(&mut self.backend, values)?;
            self.backend
                .write_f32_row(&source, input, 0, values.len())?;
            self.copy_sources.push(source);
        }
        self.backend
            .write_u32(&mut self.position, &[position as u32])?;
        Ok(())
    }

    fn check_replay(&mut self) -> TestResult<Vec<f32>> {
        self.backend
            .write_f32_row(&self.sentinel, &mut self.output, 0, self.n)?;
        self.backend.replay_decode_graph()?;
        (self.launch)(
            &mut self.backend,
            &self.inputs,
            &self.position,
            &mut self.eager,
        )?;
        let actual = read(&mut self.backend, &self.output, self.n)?;
        bits_equal(&actual, &read(&mut self.backend, &self.eager, self.n)?);
        Ok(actual)
    }

    fn queue_invalid_replays(&mut self) -> TestResult<CudaBuffer> {
        let valid = self.backend.clone_buffer(&self.inputs[0])?;
        let mut invalid = values(self.n, 23);
        invalid[self.n - 1] = f32::NAN;
        let invalid = upload(&mut self.backend, &invalid)?;
        let mut rejected = allocate(&mut self.backend, self.n)?;
        self.backend
            .write_f32_row(&self.sentinel, &mut self.output, 0, self.n)?;
        self.backend
            .write_f32_row(&invalid, &mut self.inputs[0], 0, self.n)?;
        self.backend.replay_decode_graph()?;
        self.backend
            .write_f32_row(&self.output, &mut rejected, 0, self.n)?;
        self.backend
            .write_f32_row(&valid, &mut self.inputs[0], 0, self.n)?;
        // No status readback occurs between the invalid and valid replays.
        self.backend.replay_decode_graph()?;
        self.copy_sources.extend([valid, invalid]);
        Ok(rejected)
    }

    fn check_pending_error(&mut self, rejected: &CudaBuffer) -> TestResult {
        let error = self.backend.synchronize().unwrap_err();
        // The public error identifies status mask 4; the status allocation is private.
        assert!(
            matches!(
                &error,
                BackendError::Operation { operation: "hybrid activation validation", message }
                    if message == "arithmetic inputs must be finite"
            ),
            "{error}"
        );
        bits_equal(
            &read(&mut self.backend, rejected, self.n)?,
            &vec![42.0; self.n],
        );
        bits_equal(
            &read(&mut self.backend, &self.output, self.n)?,
            &vec![42.0; self.n],
        );
        self.backend.synchronize()?;
        Ok(())
    }
}
