mod support;
use half::f16;
use leone::backend::{Rows, RowsMut};
use leone::{
    Backend, BackendError, BufferLayout, CpuBackend, DecodeOp, QuantFormat, QuantMatrix,
    VectorShape,
};
use leone_cuda::{CudaBackend, CudaBuffer};
use std::error::Error;
use support::{bits_equal, read_f32 as read_buffer, upload_f32 as upload};

type Result<T = ()> = std::result::Result<T, Box<dyn Error>>;

#[path = "prepared_ffn/verifier.rs"]
mod verifier;

struct Case {
    gate_shape: QuantMatrix,
    down_shape: QuantMatrix,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
    input: Vec<f32>,
}

impl Case {
    fn new(columns: usize, inner: usize, format: QuantFormat) -> Result<Self> {
        let gate_shape = QuantMatrix::new(inner, columns, QuantFormat::Q4K)?;
        let down_shape = QuantMatrix::new(37, inner, format)?;
        Ok(Self {
            gate_shape,
            down_shape,
            gate: weights(gate_shape, 17)?,
            up: weights(gate_shape, 41)?,
            down: weights(down_shape, 71)?,
            input: (0..columns)
                .map(|i| ((i * 23) % 127) as f32 / 137.0 - 0.5)
                .collect(),
        })
    }
}

fn weights(shape: QuantMatrix, seed: usize) -> Result<Vec<u8>> {
    let mut bytes: Vec<_> = (0..shape.layout()?.bytes())
        .map(|i| ((i * 13 + seed) % 251) as u8)
        .collect();
    for block in bytes.chunks_exact_mut(shape.format().block_bytes()) {
        match shape.format() {
            QuantFormat::Q4K => {
                block[..2].copy_from_slice(&f16::from_f32(0.0001).to_le_bytes());
                block[2..4].copy_from_slice(&f16::from_f32(0.0001).to_le_bytes());
            }
            QuantFormat::Q6K => {
                block[208..210].copy_from_slice(&f16::from_f32(0.0001).to_le_bytes());
            }
            QuantFormat::Q8Zero => {
                block[..2].copy_from_slice(&f16::from_f32(0.0001).to_le_bytes());
            }
        }
    }
    Ok(bytes)
}

fn matrix<B: Backend>(backend: &mut B, shape: QuantMatrix, bytes: &[u8]) -> Result<B::Buffer> {
    Ok(backend.upload(shape.layout()?, bytes)?)
}

fn allocate<B: Backend>(backend: &mut B, elements: usize) -> Result<B::Buffer> {
    Ok(backend.allocate(BufferLayout::f32(elements)?)?)
}

fn normalized_input<B: Backend>(backend: &mut B, case: &Case) -> Result<B::Buffer> {
    let input = upload(backend, &case.input)?;
    let norm_weight = upload(backend, &vec![1.0; case.input.len()])?;
    let mut normalized = allocate(backend, case.input.len())?;
    backend.rms_norm(
        &input,
        &norm_weight,
        &mut normalized,
        VectorShape::new(1, case.input.len())?,
        1e-6,
    )?;
    Ok(normalized)
}

struct Weights<T> {
    gate: T,
    up: T,
    down: T,
}

fn upload_weights<B: Backend>(backend: &mut B, case: &Case) -> Result<Weights<B::Buffer>> {
    Ok(Weights {
        gate: matrix(backend, case.gate_shape, &case.gate)?,
        up: matrix(backend, case.gate_shape, &case.up)?,
        down: matrix(backend, case.down_shape, &case.down)?,
    })
}

struct Activations<T> {
    normalized: T,
    gate: T,
    up: T,
    activation: T,
    residual: T,
    output: T,
}

fn activations<B: Backend>(backend: &mut B, case: &Case) -> Result<Activations<B::Buffer>> {
    Ok(Activations {
        normalized: normalized_input(backend, case)?,
        gate: allocate(backend, case.gate_shape.rows())?,
        up: allocate(backend, case.gate_shape.rows())?,
        activation: allocate(backend, case.gate_shape.rows())?,
        residual: upload(backend, &[0.125; 37])?,
        output: allocate(backend, 37)?,
    })
}

fn run<B: Backend>(backend: &mut B, case: &Case, reused: bool) -> Result<Vec<f32>> {
    let weights = upload_weights(backend, case)?;
    let mut work = activations(backend, case)?;
    let iterations = if reused { 3 } else { 1 };
    for _ in 0..iterations {
        run_step(backend, case, &weights, &mut work)?;
    }
    let mut values = vec![0.0; 37];
    backend.read_f32(&work.output, &mut values)?;
    Ok(values)
}

fn run_step<B: Backend>(
    backend: &mut B,
    case: &Case,
    weights: &Weights<B::Buffer>,
    work: &mut Activations<B::Buffer>,
) -> Result {
    backend.gemv_pair_swiglu(
        &weights.gate,
        case.gate_shape,
        &weights.up,
        case.gate_shape,
        &work.normalized,
        &mut work.gate,
        &mut work.up,
        &mut work.activation,
    )?;
    backend.gemv_residual(
        &weights.down,
        &work.activation,
        &work.residual,
        &mut work.output,
        case.down_shape,
    )?;
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn cold_and_reused_fused_swiglu_scratch_matches_scalar_q8_1() -> Result {
    for (columns, inner) in [(256, 512), (4096, 12288)] {
        for format in [QuantFormat::Q4K, QuantFormat::Q6K, QuantFormat::Q8Zero] {
            let case = Case::new(columns, inner, format)?;
            let mut cuda = CudaBackend::new(0)?;
            let expected = run(&mut CpuBackend::with_q8_1_activations(), &case, false)?;
            let first = run(&mut cuda, &case, false)?;
            let repeated = run(&mut cuda, &case, true)?;
            assert_eq!(first, repeated);
            close(&first, &expected);
        }
    }
    Ok(())
}

fn close(actual: &[f32], expected: &[f32]) {
    for (&actual, &expected) in actual.iter().zip(expected) {
        let bound = 2e-5 + 2e-4 * expected.abs();
        assert!(
            (actual - expected).abs() <= bound,
            "actual {actual}, scalar q8_1 {expected}, bound {bound}"
        );
    }
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn prepared_triple_checks_scratch_and_third_output_before_writing() -> Result {
    let mut backend = CudaBackend::new(0)?;
    let (first, first_shape) = test_matrix(&mut backend, 37, QuantFormat::Q4K, 17)?;
    let (second, second_shape) = test_matrix(&mut backend, 53, QuantFormat::Q6K, 41)?;
    let (third, third_shape) = test_matrix(&mut backend, 19, QuantFormat::Q8Zero, 71)?;
    let sentinels: [&[f32]; 3] = [&[-1.0; 74], &[-2.0; 106], &[-3.0; 37]];
    let mut outputs = sentinels.map(|values| upload(&mut backend, values).unwrap());
    check_triple_errors(&mut backend, |backend, input| {
        let [x, y, z] = &mut outputs;
        backend.gemm_rows_triple_prepared(
            &first,
            &second,
            &third,
            input,
            x,
            y,
            z,
            first_shape,
            second_shape,
            third_shape,
            2,
        )
    })?;
    for (output, expected) in outputs.iter().zip(sentinels) {
        bits_equal(
            &read_buffer(&mut backend, output, expected.len())?,
            expected,
        );
    }
    Ok(())
}

fn test_matrix(
    backend: &mut CudaBackend,
    rows: usize,
    format: QuantFormat,
    seed: usize,
) -> Result<(CudaBuffer, QuantMatrix)> {
    let shape = QuantMatrix::new(rows, 256, format)?;
    Ok((matrix(backend, shape, &weights(shape, seed)?)?, shape))
}

fn check_triple_errors(
    backend: &mut CudaBackend,
    mut run: impl FnMut(&mut CudaBackend, &CudaBuffer) -> std::result::Result<(), BackendError>,
) -> Result {
    let input = upload(backend, &[1.0; 512])?;
    let before = backend.memory_accounting();
    assert!(matches!(
        run(backend, &input),
        Err(BackendError::Operation {
            operation: "find prepared verifier GEMV scratch",
            message,
        }) if message == "missing entry"
    ));
    assert_eq!(backend.memory_accounting(), before);
    let norm = upload(backend, &[1.0; 256])?;
    let mut normalized = allocate(backend, 512)?;
    backend.rms_norm_rows_q8(
        Rows::new(&input, 2, 256)?,
        &norm,
        RowsMut::new(&mut normalized, 2, 256)?,
        1e-6,
    )?;
    assert!(matches!(
        run(backend, &normalized),
        Err(BackendError::Operation {
            operation: "launch verifier GEMV triple",
            message,
        }) if message == "third verifier group output has 37 elements, expected 38"
    ));
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn prepared_row_projection_groups_match_prefill_bitwise() {
    use QuantFormat::{Q8Zero, Q4K, Q6K};
    for positions in 1..=8 {
        prepared_row_projection_case([Q4K; 5], positions, 3);
        prepared_row_projection_case([Q6K; 5], positions, 3);
        prepared_row_projection_case([Q4K, Q6K, Q8Zero, Q8Zero, Q4K], positions, 6);
    }
}

fn prepared_row_projection_case(formats: [QuantFormat; 5], positions: usize, launches: usize) {
    const COLUMNS: usize = 256;
    let shapes = [
        QuantMatrix::new(37, COLUMNS, formats[0]).unwrap(),
        QuantMatrix::new(53, COLUMNS, formats[1]).unwrap(),
        QuantMatrix::new(19, COLUMNS, formats[2]).unwrap(),
        QuantMatrix::new(31, COLUMNS, formats[3]).unwrap(),
        QuantMatrix::new(43, COLUMNS, formats[4]).unwrap(),
    ];
    let bytes: Vec<_> = shapes
        .iter()
        .enumerate()
        .map(|(index, &shape)| weights(shape, 17 + index * 23))
        .collect::<Result<Vec<_>>>()
        .unwrap();
    let input_values: Vec<_> = (0..positions * COLUMNS)
        .map(|i| ((i * 23) % 127) as f32 / 137.0 - 0.5)
        .collect();
    let norm_values = vec![1.0; COLUMNS];
    let (prepared_norm, prepared_values) = run_projection_case(
        &input_values,
        &norm_values,
        &shapes,
        &bytes,
        positions,
        true,
        launches,
    );
    let (reference_norm, reference_values) = run_projection_case(
        &input_values,
        &norm_values,
        &shapes,
        &bytes,
        positions,
        false,
        launches + 3,
    );
    bits_equal(&prepared_norm, &reference_norm);
    for (actual, expected) in prepared_values.iter().zip(&reference_values) {
        bits_equal(actual, expected);
    }
}

fn run_projection_case(
    input_values: &[f32],
    norm_values: &[f32],
    shapes: &[QuantMatrix; 5],
    bytes: &[Vec<u8>],
    positions: usize,
    prepared: bool,
    expected_launches: usize,
) -> (Vec<f32>, [Vec<f32>; 7]) {
    let mut backend = CudaBackend::new(0).unwrap();
    let input = upload(&mut backend, input_values).unwrap();
    let norm_weight = upload(&mut backend, norm_values).unwrap();
    let mut normalized = allocate(&mut backend, positions * norm_values.len()).unwrap();
    if prepared {
        backend
            .rms_norm_rows_q8(
                Rows::new(&input, positions, norm_values.len()).unwrap(),
                &norm_weight,
                RowsMut::new(&mut normalized, positions, norm_values.len()).unwrap(),
                1e-6,
            )
            .unwrap();
    } else {
        backend
            .prefill_rms_norm(
                &input,
                &norm_weight,
                &mut normalized,
                VectorShape::new(positions, norm_values.len()).unwrap(),
                1e-6,
            )
            .unwrap();
    }
    let weights = upload_matrices(&mut backend, shapes, bytes).unwrap();
    let mut outputs = projection_outputs(&mut backend, shapes, positions).unwrap();
    backend.begin_decode_profile(3).unwrap();
    let pair = if prepared {
        <CudaBackend as Backend>::gemm_rows_pair_prepared
    } else {
        <CudaBackend as Backend>::gemm_rows_pair
    };
    backend.profile_decode_op(DecodeOp::FfnGemv).unwrap();
    pair(
        &mut backend,
        &weights[0],
        &weights[1],
        &normalized,
        &mut outputs.pair_first,
        &mut outputs.pair_second,
        shapes[0],
        shapes[1],
        positions,
    )
    .unwrap();
    backend.profile_decode_op(DecodeOp::FfnGemv).unwrap();
    pair(
        &mut backend,
        &weights[3],
        &weights[4],
        &normalized,
        &mut outputs.pair_again_first,
        &mut outputs.pair_again_second,
        shapes[3],
        shapes[4],
        positions,
    )
    .unwrap();
    let triple = if prepared {
        <CudaBackend as Backend>::gemm_rows_triple_prepared
    } else {
        <CudaBackend as Backend>::gemm_rows_triple
    };
    backend.profile_decode_op(DecodeOp::QkvGemv).unwrap();
    triple(
        &mut backend,
        &weights[0],
        &weights[1],
        &weights[2],
        &normalized,
        &mut outputs.triple_first,
        &mut outputs.triple_second,
        &mut outputs.triple_third,
        shapes[0],
        shapes[1],
        shapes[2],
        positions,
    )
    .unwrap();
    backend.synchronize().unwrap();
    let profile = backend
        .end_decode_profile(1, std::time::Duration::ZERO)
        .unwrap()
        .unwrap();
    assert_eq!(profile.kernel_launches, expected_launches);
    assert_eq!(profile.gemv_by_shape.len(), shapes.len());
    let normalized = read_buffer(&mut backend, &normalized, positions * norm_values.len()).unwrap();
    let outputs = read_projection_outputs(&mut backend, &outputs, shapes, positions).unwrap();
    (normalized, outputs)
}

fn upload_matrices(
    backend: &mut CudaBackend,
    shapes: &[QuantMatrix; 5],
    bytes: &[Vec<u8>],
) -> Result<Vec<leone_cuda::CudaBuffer>> {
    shapes
        .iter()
        .zip(bytes)
        .map(|(&shape, bytes)| matrix(backend, shape, bytes))
        .collect()
}

struct ProjectionOutputs {
    triple_first: leone_cuda::CudaBuffer,
    triple_second: leone_cuda::CudaBuffer,
    triple_third: leone_cuda::CudaBuffer,
    pair_first: leone_cuda::CudaBuffer,
    pair_second: leone_cuda::CudaBuffer,
    pair_again_first: leone_cuda::CudaBuffer,
    pair_again_second: leone_cuda::CudaBuffer,
}

fn projection_outputs(
    backend: &mut CudaBackend,
    shapes: &[QuantMatrix; 5],
    positions: usize,
) -> Result<ProjectionOutputs> {
    Ok(ProjectionOutputs {
        triple_first: allocate(backend, shapes[0].rows() * positions)?,
        triple_second: allocate(backend, shapes[1].rows() * positions)?,
        triple_third: allocate(backend, shapes[2].rows() * positions)?,
        pair_first: allocate(backend, shapes[0].rows() * positions)?,
        pair_second: allocate(backend, shapes[1].rows() * positions)?,
        pair_again_first: allocate(backend, shapes[3].rows() * positions)?,
        pair_again_second: allocate(backend, shapes[4].rows() * positions)?,
    })
}

fn read_projection_outputs(
    backend: &mut CudaBackend,
    outputs: &ProjectionOutputs,
    shapes: &[QuantMatrix; 5],
    positions: usize,
) -> Result<[Vec<f32>; 7]> {
    Ok([
        read_buffer(backend, &outputs.triple_first, shapes[0].rows() * positions)?,
        read_buffer(
            backend,
            &outputs.triple_second,
            shapes[1].rows() * positions,
        )?,
        read_buffer(backend, &outputs.triple_third, shapes[2].rows() * positions)?,
        read_buffer(backend, &outputs.pair_first, shapes[0].rows() * positions)?,
        read_buffer(backend, &outputs.pair_second, shapes[1].rows() * positions)?,
        read_buffer(
            backend,
            &outputs.pair_again_first,
            shapes[3].rows() * positions,
        )?,
        read_buffer(
            backend,
            &outputs.pair_again_second,
            shapes[4].rows() * positions,
        )?,
    ])
}
