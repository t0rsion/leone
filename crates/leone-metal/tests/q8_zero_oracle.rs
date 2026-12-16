mod oracle_support;

use leone::{Backend, BufferLayout, QuantFormat, QuantMatrix};
use leone_gguf::ref_dequant::q8_0;
use leone_metal::{MetalBackend, MetalBuffer};
use oracle_support::{
    assert_close, metal_backend, q8_zero_matrix, read_f32, seeded_values, upload_f32, upload_u32,
};

const FINITE_HALF_EDGES: [u16; 14] = [
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x0400, 0x8400, 0x3c00, 0xbc00, 0x3c01, 0xbc01,
    0x7bff, 0xfbff,
];

#[test]
fn q8_zero_all_signed_codes_and_half_edges_match_scalar_decoder() {
    let Some(mut metal) = metal_backend() else {
        return;
    };
    let shape = QuantMatrix::new(256 * FINITE_HALF_EDGES.len(), 32, QuantFormat::Q8Zero)
        .expect("Q8_0 code matrix");
    let bytes = edge_code_matrix();
    let decoded = q8_0::dequant_row(&bytes, shape.rows() * shape.columns()).unwrap();
    let weights = metal.upload(shape.layout().unwrap(), &bytes).unwrap();
    assert_one_hot_columns(&mut metal, &weights, shape, &decoded);
    let rows = (0..shape.rows() as u32).collect::<Vec<_>>();
    assert_embedding_rows(&mut metal, &weights, shape, &decoded, &rows);
}

fn edge_code_matrix() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(FINITE_HALF_EDGES.len() * 256 * 34);
    for scale in FINITE_HALF_EDGES {
        for code in 0_u16..256 {
            bytes.extend_from_slice(&scale.to_le_bytes());
            for column in 0..32_u8 {
                bytes.push((code as u8).wrapping_add(column.wrapping_mul(17)));
            }
        }
    }
    bytes
}

fn assert_one_hot_columns(
    metal: &mut MetalBackend,
    weights: &MetalBuffer,
    shape: QuantMatrix,
    decoded: &[f32],
) {
    let mut output = upload_f32(metal, &vec![f32::NAN; shape.rows()]);
    for column in 0..shape.columns() {
        let mut values = vec![0.0; shape.columns()];
        values[column] = 1.0;
        let input = upload_f32(metal, &values);
        metal.gemv(weights, &input, &mut output, shape).unwrap();
        let actual = read_f32(metal, &output, shape.rows());
        let expected = decoded
            .chunks_exact(shape.columns())
            .map(|row| row[column])
            .collect::<Vec<_>>();
        assert_close("Q8_0 code GEMV", &actual, &expected, 0.0, 0.0);
    }
}

#[test]
fn q8_zero_gemv_and_residual_cover_row_and_column_tails() {
    let Some(mut metal) = metal_backend() else {
        return;
    };
    for rows in [1, 7, 8, 9, 33] {
        for columns in [32, 96, 288, 544, 4_096] {
            assert_projection_case(&mut metal, rows, columns);
        }
    }
}

fn assert_projection_case(metal: &mut MetalBackend, rows: usize, columns: usize) {
    let (shape, weights, decoded) = upload_matrix(metal, rows, columns);
    let values = seeded_values(columns, 0x715f_6765);
    let input = upload_f32(metal, &values);
    let residual_values = seeded_values(rows, 0x715f_7265);
    let residual = upload_f32(metal, &residual_values);
    let mut output = upload_f32(metal, &vec![f32::NAN; rows]);
    metal.gemv(&weights, &input, &mut output, shape).unwrap();
    assert_products(
        &read_f32(metal, &output, rows),
        &decoded,
        &values,
        None,
        columns,
        false,
    );
    metal
        .gemv_residual(&weights, &input, &residual, &mut output, shape)
        .unwrap();
    assert_products(
        &read_f32(metal, &output, rows),
        &decoded,
        &values,
        Some(&residual_values),
        columns,
        false,
    );
}

#[test]
fn q8_zero_prefill_covers_short_and_full_matrix_tiles() {
    let Some(mut metal) = metal_backend() else {
        return;
    };
    for (rows, columns) in [(1, 32), (9, 96), (33, 288)] {
        for tokens in [1, 3, 9, 15, 16, 17, 33] {
            assert_prefill_case(&mut metal, rows, columns, tokens);
        }
    }
}

fn assert_prefill_case(metal: &mut MetalBackend, rows: usize, columns: usize, tokens: usize) {
    let (shape, weights, decoded) = upload_matrix(metal, rows, columns);
    let values = seeded_values(tokens * columns, 0x715f_7072);
    let input = upload_f32(metal, &values);
    let mut output = upload_f32(metal, &vec![f32::NAN; tokens * rows]);
    metal
        .prefill_gemm(&weights, &input, &mut output, shape, tokens)
        .unwrap();
    let matrix = metal.device_info().supports_simdgroup_matrix;
    assert_products(
        &read_f32(metal, &output, tokens * rows),
        &decoded,
        &values,
        None,
        columns,
        matrix,
    );
}

#[test]
fn q8_zero_verifier_matches_fp64_and_individual_decode() {
    let Some(mut metal) = metal_backend() else {
        return;
    };
    metal.set_research_batch_size();
    for (rows, columns) in [(1, 32), (7, 96), (9, 288)] {
        for positions in [1, 3, 8] {
            assert_verifier_case(&mut metal, rows, columns, positions);
        }
    }
}

fn assert_verifier_case(metal: &mut MetalBackend, rows: usize, columns: usize, positions: usize) {
    let (shape, weights, decoded) = upload_matrix(metal, rows, columns);
    let values = seeded_values(positions * columns, 0x715f_7665);
    let input = upload_f32(metal, &values);
    let residual_values = seeded_values(positions * rows, 0x715f_7276);
    let residual = upload_f32(metal, &residual_values);
    let mut output = upload_f32(metal, &vec![f32::NAN; positions * rows]);
    metal
        .gemm_rows(&weights, &input, &mut output, shape, positions)
        .unwrap();
    let actual = read_f32(metal, &output, positions * rows);
    assert_products(&actual, &decoded, &values, None, columns, false);
    metal
        .gemm_rows_residual(&weights, &input, &residual, &mut output, shape, positions)
        .unwrap();
    let actual_residual = read_f32(metal, &output, positions * rows);
    assert_products(
        &actual_residual,
        &decoded,
        &values,
        Some(&residual_values),
        columns,
        false,
    );
    for position in 0..positions {
        let start = position * rows;
        assert_decode_row(
            metal,
            &weights,
            shape,
            &values[position * columns..(position + 1) * columns],
            &residual_values[start..start + rows],
            &actual[start..start + rows],
            &actual_residual[start..start + rows],
        );
    }
}

fn assert_decode_row(
    metal: &mut MetalBackend,
    weights: &MetalBuffer,
    shape: QuantMatrix,
    values: &[f32],
    residual_values: &[f32],
    expected: &[f32],
    expected_residual: &[f32],
) {
    let input = upload_f32(metal, values);
    let residual = upload_f32(metal, residual_values);
    let mut output = upload_f32(metal, &vec![f32::NAN; shape.rows()]);
    metal.gemv(weights, &input, &mut output, shape).unwrap();
    assert_bits_equal(&read_f32(metal, &output, shape.rows()), expected);
    metal
        .gemv_residual(weights, &input, &residual, &mut output, shape)
        .unwrap();
    assert_bits_equal(&read_f32(metal, &output, shape.rows()), expected_residual);
}

fn assert_bits_equal(actual: &[f32], expected: &[f32]) {
    let actual = actual
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    let expected = expected
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

#[test]
fn q8_zero_embedding_covers_reordered_rows_and_multiple_blocks() {
    let Some(mut metal) = metal_backend() else {
        return;
    };
    for columns in [32, 96, 288, 544] {
        let (shape, weights, decoded) = upload_matrix(&mut metal, 9, columns);
        assert_embedding_rows(&mut metal, &weights, shape, &decoded, &[8, 0, 4, 8, 1]);
    }
}

fn assert_embedding_rows(
    metal: &mut MetalBackend,
    weights: &MetalBuffer,
    shape: QuantMatrix,
    decoded: &[f32],
    rows: &[u32],
) {
    let row = upload_u32(metal, &rows[..1]);
    let mut single = upload_f32(metal, &vec![f32::NAN; shape.columns()]);
    metal
        .embed_gather(weights, &row, &mut single, shape)
        .unwrap();
    let start = rows[0] as usize * shape.columns();
    assert_close(
        "Q8_0 embedding",
        &read_f32(metal, &single, shape.columns()),
        &decoded[start..start + shape.columns()],
        0.0,
        0.0,
    );
    let indices = upload_u32(metal, rows);
    let mut output = upload_f32(metal, &vec![f32::NAN; rows.len() * shape.columns()]);
    metal
        .embed_gather_batch(weights, &indices, &mut output, shape, rows.len())
        .unwrap();
    let expected = rows
        .iter()
        .flat_map(|row| {
            let start = *row as usize * shape.columns();
            decoded[start..start + shape.columns()].iter().copied()
        })
        .collect::<Vec<_>>();
    assert_close(
        "Q8_0 batch embedding",
        &read_f32(metal, &output, expected.len()),
        &expected,
        0.0,
        0.0,
    );
}

#[test]
fn q8_zero_operations_reject_q8_kv_storage() {
    let Some(mut metal) = metal_backend() else {
        return;
    };
    metal.set_research_batch_size();
    let shape = QuantMatrix::new(1, 32, QuantFormat::Q8Zero).unwrap();
    let weights = metal.allocate(BufferLayout::q8_kv(32).unwrap()).unwrap();
    let input = upload_f32(&mut metal, &[1.0; 32]);
    let residual = upload_f32(&mut metal, &[2.0]);
    let mut output = upload_f32(&mut metal, &[37.0]);
    assert!(metal.gemv(&weights, &input, &mut output, shape).is_err());
    assert!(metal
        .gemv_residual(&weights, &input, &residual, &mut output, shape)
        .is_err());
    assert!(metal
        .prefill_gemm(&weights, &input, &mut output, shape, 1)
        .is_err());
    assert!(metal
        .gemm_rows(&weights, &input, &mut output, shape, 1)
        .is_err());
    assert!(metal
        .gemm_rows_residual(&weights, &input, &residual, &mut output, shape, 1)
        .is_err());
    assert_eq!(read_f32(&mut metal, &output, 1), [37.0]);
    let row = upload_u32(&mut metal, &[0]);
    let mut embedding = upload_f32(&mut metal, &[37.0; 32]);
    assert!(metal
        .embed_gather(&weights, &row, &mut embedding, shape)
        .is_err());
    assert!(metal
        .embed_gather_batch(&weights, &row, &mut embedding, shape, 1)
        .is_err());
    assert_eq!(read_f32(&mut metal, &embedding, 32), [37.0; 32]);
}

fn upload_matrix(
    metal: &mut MetalBackend,
    rows: usize,
    columns: usize,
) -> (QuantMatrix, MetalBuffer, Vec<f32>) {
    let shape = QuantMatrix::new(rows, columns, QuantFormat::Q8Zero).unwrap();
    let bytes = q8_zero_matrix(rows, columns);
    let decoded = q8_0::dequant_row(&bytes, rows * columns).unwrap();
    let weights = metal.upload(shape.layout().unwrap(), &bytes).unwrap();
    (shape, weights, decoded)
}

fn assert_products(
    actual: &[f32],
    decoded: &[f32],
    input: &[f32],
    residual: Option<&[f32]>,
    columns: usize,
    matrix: bool,
) {
    let rows = decoded.len() / columns;
    assert_eq!(actual.len(), input.len() / columns * rows);
    for (token, values) in input.chunks_exact(columns).enumerate() {
        for (row, weights) in decoded.chunks_exact(columns).enumerate() {
            let index = token * rows + row;
            let (sum, absolute) = weights.iter().zip(values).fold(
                (0.0_f64, 0.0_f64),
                |(sum, absolute), (weight, value)| {
                    let product = f64::from(*weight) * f64::from(*value);
                    (sum + product, absolute + product.abs())
                },
            );
            let add = residual.map_or(0.0, |values| f64::from(values[index]));
            let expected = sum + add;
            let bound = product_error_bound(absolute + add.abs(), columns, matrix);
            assert!(
                actual[index].is_finite(),
                "Q8_0 output {index} is not finite"
            );
            assert!(
                (f64::from(actual[index]) - expected).abs() <= bound,
                "Q8_0 output {index}: actual={}, expected={expected:e}, bound={bound:e}",
                actual[index]
            );
        }
    }
}

fn product_error_bound(absolute: f64, columns: usize, matrix: bool) -> f64 {
    // The matrix intrinsic does not specify its FP32 reduction order.
    let depth = if matrix {
        2 * columns + columns.div_ceil(8) + 2
    } else {
        2 * columns.div_ceil(256) + 9
    };
    let order = depth as f64 * f64::from(f32::EPSILON) * 0.5;
    absolute * order / (1.0 - order) + f64::EPSILON
}
