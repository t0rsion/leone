use super::*;

use draft_oracle::projection as cases;
use draft_oracle::{plan, read, upload};
use leone::backend::{DenseMatrix, DenseProjection, DraftExecutionPlan};
use leone::Backend;
use leone_metal::MetalBuffer;

type Plan = DraftExecutionPlan<MetalBuffer>;

#[test]
fn bf16_projection_matches_pinned_source_traces_without_allocating() -> TestResult {
    with_backend(cases::bf16_projection_matches_pinned_source_traces_without_allocating)
}

#[test]
fn bf16_all_finite_codes_and_raw_payloads_are_preserved() -> TestResult {
    with_backend(cases::bf16_all_finite_codes_and_raw_payloads_are_preserved)
}

#[test]
fn bf16_subnormal_products_and_cancellation_match_fp64_bits() -> TestResult {
    let Some(mut backend) = oracle_support::metal_backend() else {
        return Ok(());
    };
    let plan = plan(&mut backend, 128, 1)?;
    let cases = [
        ([0, 1], [0x0001, 0x0002], [1.0, 1.0]),
        ([0, 1], [0x007f, 0x0001], [1.0, 1.0]),
        ([0, 1], [0x0080, 0x807f], [1.0, 1.0]),
        ([0, 1], [0x0081, 0x8080], [1.0, 1.0]),
        ([0, 1], [0x0080, 0x8080], [f32::from_bits(0x3f800001), 1.0]),
        ([0, 1], [0x7f00, 0], [f32::from_bits(1), 0.0]),
        ([0, 1], [0x0080, 0], [2.0_f32.powi(-24), 0.0]),
        ([0, 1], [0x0080, 0], [3.0 * 2.0_f32.powi(-24), 0.0]),
        ([0, 1], [0x0080, 0], [5.0 * 2.0_f32.powi(-24), 0.0]),
        ([0, 256], [0x0001, 0x0002], [1.0, 1.0]),
    ];
    for (positions, weights, input) in cases {
        subnormal_case(&mut backend, &plan, positions, weights, input)?;
    }
    Ok(())
}

fn subnormal_case(
    backend: &mut MetalBackend,
    plan: &Plan,
    positions: [usize; 2],
    codes: [u16; 2],
    input: [f32; 2],
) -> TestResult {
    let matrix = DenseMatrix::bf16(1, 257)?;
    let mut weights = vec![0_u16; matrix.columns()];
    let mut values = vec![0.0; matrix.columns()];
    for index in 0..2 {
        weights[positions[index]] = codes[index];
        values[positions[index]] = input[index];
    }
    let expected = cases::projection_oracle(&weights, &values, matrix.columns());
    let bytes: Vec<_> = weights.iter().flat_map(|word| word.to_le_bytes()).collect();
    let weights = backend.upload(matrix.layout(), &bytes)?;
    let input = upload(backend, &values)?;
    let shape = DenseProjection::new(matrix, 1)?;
    let mut output = backend.allocate(shape.output_layout())?;
    backend.dense_project(plan, &weights, &input, &mut output, shape)?;
    assert_eq!(read(backend, &output)?[0].to_bits(), expected[0].to_bits());
    Ok(())
}

#[test]
fn bf16_rectangular_projection_matches_fp64_and_keeps_fp32_inputs() -> TestResult {
    with_backend(cases::bf16_rectangular_projection_matches_fp64_and_keeps_fp32_inputs)
}
