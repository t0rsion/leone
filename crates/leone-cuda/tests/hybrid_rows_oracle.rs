#[path = "../../leone/tests/support/row_checks.rs"]
mod row_checks;
use row_checks::{random, upload};
#[path = "../../leone/tests/support/recurrent_rows.rs"]
mod recurrent_rows;
mod support;

use leone::backend::{
    Backend, BackendError, GatedDeltaShape, HeadOrder, RecurrentRows, Rows, RowsMut,
};
use leone_cuda::CudaBackend;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use recurrent_rows::{
    check_extreme_finite_gates, check_fp64_reference, check_recovery, check_row_independence,
    compare_long_chunk, compare_oracle, invalid_gates, shapes, Batch, InvalidGate, RecurrentData,
    LAYER, ORDERS,
};
use std::num::NonZeroUsize;
use support::bits_equal;

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn recurrent_rows_equal_chained_single_row_calls_short() {
    let mut backend = CudaBackend::new(0).unwrap();
    let mut rng = SmallRng::seed_from_u64(0xb1a01);
    for (_, shape) in shapes() {
        for order in ORDERS {
            for rows in [1, 7, 64] {
                let data = RecurrentData::new(&mut rng, shape, order, rows);
                let initial = data.initial_slab(&mut rng);
                compare_oracle(&mut backend, &data, initial, rows, call_chained);
            }
            compare_chained_sequences(&mut backend, &mut rng.clone(), shape, order);
        }
    }
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn recurrent_rows_equal_chained_single_row_calls_long() {
    let mut backend = CudaBackend::new(0).unwrap();
    let mut rng = SmallRng::seed_from_u64(0xb1a02);
    let (_, shape) = shapes()[0];
    for order in ORDERS {
        compare_long_chunk(&mut backend, &mut rng, shape, order, call_chained);
    }
}

fn compare_chained_sequences(
    backend: &mut CudaBackend,
    rng: &mut SmallRng,
    shape: GatedDeltaShape,
    order: HeadOrder,
) {
    let data = RecurrentData::new(rng, shape, order, 11);
    let initial: Vec<_> = (0..3).map(|_| data.initial_slab(rng)).collect();
    let ranges = vec![(0, 3, 0), (3, 1, 1), (4, 7, 2)];
    let mut actual = Batch::new(backend, &data, &initial, ranges.clone(), 0..11);
    let mut oracle = Batch::new(backend, &data, &initial, ranges, 0..11);
    actual.call(backend, &data).unwrap();
    call_chained(backend, &mut oracle, &data).unwrap();
    backend.synchronize().unwrap();
    bits_equal(
        &actual.output(backend, &data),
        &oracle.output(backend, &data),
    );
    for (actual, expected) in actual
        .slabs(backend, &data)
        .iter()
        .zip(oracle.slabs(backend, &data))
    {
        bits_equal(actual, &expected);
    }
}

fn call_chained(
    backend: &mut CudaBackend,
    batch: &mut Batch<CudaBackend>,
    data: &RecurrentData,
) -> Result<(), BackendError> {
    let mut inputs = data.buffers(backend, 0..1);
    let width = data.layout.delta().value_elements();
    let mut output = upload(backend, &vec![0.0; width]);
    for (state, &(first, rows, layer)) in batch.states.iter_mut().zip(&batch.ranges) {
        for row in first..first + rows {
            backend.copy_f32_row(
                &batch.buffers.qkv,
                row,
                batch.buffers.width,
                &mut inputs.qkv,
            )?;
            backend.copy_f32_row(
                &batch.buffers.alpha,
                row,
                batch.buffers.heads,
                &mut inputs.alpha,
            )?;
            backend.copy_f32_row(
                &batch.buffers.beta,
                row,
                batch.buffers.heads,
                &mut inputs.beta,
            )?;
            backend.recurrent_rows(
                inputs.inputs(),
                &mut [RecurrentRows {
                    state,
                    first_row: 0,
                    rows: NonZeroUsize::new(1).unwrap(),
                    layer,
                }],
                RowsMut::new(&mut output, 1, width)?,
                data.slab,
                data.layout,
            )?;
            backend.write_f32_row(&output, &mut batch.output, row, width)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn recurrent_rows_are_row_independent() {
    let mut backend = CudaBackend::new(0).unwrap();
    check_row_independence(&mut backend);
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn recurrent_rows_match_fp64_reference() {
    let mut backend = CudaBackend::new(0).unwrap();
    check_fp64_reference(&mut backend);
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn recurrent_rows_reject_invalid_inputs_without_publishing() {
    let mut backend = CudaBackend::new(0).unwrap();
    let mut rng = SmallRng::seed_from_u64(0xb1a04);
    for order in ORDERS {
        for case in invalid_gates() {
            status_case(&mut backend, &mut rng, order, case);
        }
    }
}

fn status_case(backend: &mut CudaBackend, rng: &mut SmallRng, order: HeadOrder, case: InvalidGate) {
    let valid = RecurrentData::new(rng, shapes()[0].1, order, 5);
    let mut invalid = valid.clone();
    case.apply(&mut invalid);
    let initial: Vec<_> = (0..5).map(|_| valid.initial_slab(rng)).collect();
    let ranges = (0..5).map(|row| (row, 1, LAYER)).collect();
    let mut batch = Batch::new(backend, &invalid, &initial, ranges, 0..5);
    let before = batch.slabs(backend, &invalid);
    let call_result = batch.call(backend, &invalid);
    let probe = upload_words(backend, &[0]);
    let mut probe_host = [0];
    let error = backend
        .read_u32(&probe, &mut probe_host)
        .expect_err(&format!("{case:?}: call returned {call_result:?}"));
    assert!(
        error.to_string().contains(invalid_gate_message(case)),
        "{case:?}: {error}"
    );
    check_recovery(backend, &mut batch, &invalid, &valid, &before, case);
}

fn invalid_gate_message(case: InvalidGate) -> &'static str {
    match case {
        InvalidGate::Alpha(_) => "alpha entries must be finite",
        InvalidGate::Beta(_) => "beta entries must be finite",
        InvalidGate::Bias(_) => "dt_bias entries must be finite",
        InvalidGate::NegativeExp(_) => "negative exponential entries must be finite",
        InvalidGate::PositiveExp | InvalidGate::PositiveExpZeroSoftplus => {
            "negative exponential entries must be nonpositive"
        }
        InvalidGate::NanLogDecay => "computed log decay contains NaN",
    }
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn recurrent_rows_accept_extreme_finite_gates() {
    let mut backend = CudaBackend::new(0).unwrap();
    check_extreme_finite_gates(&mut backend, call_chained);
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn recurrent_rows_reject_unsupported_shapes_for_every_row_count() {
    let mut backend = CudaBackend::new(0).unwrap();
    let mut rng = SmallRng::seed_from_u64(0xb1a06);
    for order in ORDERS {
        for rows in [9, 63, 64, 4096] {
            let data = RecurrentData::new(&mut rng, shapes()[0].1, order, rows);
            let initial: Vec<_> = (0..9).map(|_| data.initial_slab(&mut rng)).collect();
            let mut ranges: Vec<_> = (0..8).map(|row| (row, 1, LAYER)).collect();
            ranges.push((8, rows - 8, LAYER));
            let mut batch = Batch::new(&mut backend, &data, &initial, ranges, 0..rows);
            assert!(batch.call(&mut backend, &data).is_err());
            backend.synchronize().unwrap();
            for (actual, expected) in batch.slabs(&mut backend, &data).iter().zip(&initial) {
                bits_equal(actual, expected);
            }
        }
    }
}

#[path = "../../leone/tests/support/row_ops_cases.rs"]
mod row_ops_cases;

use leone::backend::RowPositions;
use row_ops_cases::{row_rope_shapes, upload_words, ArgmaxOutput, RopeCapacity, RopeRowsCase};

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn argmax_rows_equal_single_row_argmax() {
    let mut backend = CudaBackend::new(0).unwrap();
    row_ops_cases::argmax_rows_equal_single_row_argmax(
        &mut backend,
        ArgmaxOutput {
            backend_name: "CUDA",
            offsets: &[2],
            tail: 1,
            check_allocations: false,
        },
    );
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn rms_norm_rows_q8_equal_single_row_rms_norm() {
    let mut backend = CudaBackend::new(0).unwrap();
    row_ops_cases::rms_norm_rows_q8_equal_single_row_rms_norm(&mut backend);
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn head_norm_rope_rows_equal_single_row_calls() {
    let mut backend = CudaBackend::new(0).unwrap();
    row_ops_cases::head_norm_rope_rows_equal_single_row_calls(
        &mut backend,
        RopeCapacity::PaddedOutput,
    );
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn head_norm_rope_rows_report_non_finite_inputs() {
    let mut backend = CudaBackend::new(0).unwrap();
    row_ops_cases::head_norm_rope_rows_report_non_finite_inputs(&mut backend);
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn head_ops_over_rows_equal_single_row_calls() {
    let mut backend = CudaBackend::new(0).unwrap();
    row_ops_cases::head_ops_over_rows_equal_single_row_calls(&mut backend);
}

const DIGEST_PATTERNS: [u32; 10] = [
    0x7fc0_0001,
    0xffc1_2345,
    0x7f80_0001,
    0xffff_ffff,
    0x8000_0000,
    0x0000_0000,
    0x7f80_0000,
    0xff80_0000,
    0x0000_0001,
    0x807f_ffff,
];

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn logit_digest_rows_equal_host_reference() {
    let mut backend = CudaBackend::new(0).unwrap();
    let mut rng = SmallRng::seed_from_u64(0xd16e_5701);
    for width in [1, 1023, 1024, 1025, 248_320] {
        for rows in [1, 5, 64] {
            check_digest_shape(&mut backend, &mut rng, rows, width);
        }
    }
    for width in [1, 11, 12, 13, 14, 15, 16, 17, 1024, 1025] {
        let data: Vec<_> = (0..3 * width)
            .map(|index| f32::from_bits((index as u32).wrapping_mul(0x9e37_79b9)))
            .collect();
        check_digest_rows(&mut backend, &data, width);
    }
}

fn check_digest_shape(backend: &mut CudaBackend, rng: &mut SmallRng, rows: usize, width: usize) {
    let mut data = random(rng, rows * width, -100.0, 100.0);
    if rows == 64 {
        for (index, row) in data.chunks_exact_mut(width).enumerate().step_by(2) {
            digest_pattern_row(
                rng,
                row,
                DIGEST_PATTERNS[(index / 2) % DIGEST_PATTERNS.len()],
            );
        }
        check_digest_rows(backend, &data, width);
        return;
    }
    check_digest_rows(backend, &data, width);
    for pattern in DIGEST_PATTERNS {
        for row in data.chunks_exact_mut(width) {
            digest_pattern_row(rng, row, pattern);
        }
        check_digest_rows(backend, &data, width);
    }
}

fn digest_pattern_row(rng: &mut SmallRng, row: &mut [f32], pattern: u32) {
    for (index, value) in row.iter_mut().enumerate() {
        *value = f32::from_bits(DIGEST_PATTERNS[index % DIGEST_PATTERNS.len()]);
    }
    for index in [0, row.len() - 1, 1023, 1024] {
        if index < row.len() {
            row[index] = f32::from_bits(pattern);
        }
    }
    for _ in 0..8 {
        let index = rng.random_range(0..row.len());
        row[index] = f32::from_bits(pattern);
    }
}

fn check_digest_rows(backend: &mut CudaBackend, data: &[f32], width: usize) {
    for output_offset in [0, 3] {
        check_digest_rows_at(backend, data, width, output_offset);
    }
}

fn check_digest_rows_at(
    backend: &mut CudaBackend,
    data: &[f32],
    width: usize,
    output_offset: usize,
) {
    let rows = data.len() / width;
    let input = upload(backend, data);
    let initial: Vec<_> = (0..output_offset + 8 * rows + 8)
        .map(|i| 0xa5a5_0000 + i as u32)
        .collect();
    let mut output = upload_words(backend, &initial);
    backend
        .logit_digest_rows(
            Rows::new(&input, rows, width).unwrap(),
            &mut output,
            output_offset,
        )
        .unwrap();
    backend.synchronize().unwrap();
    let mut actual = vec![0; initial.len()];
    backend.read_u32(&output, &mut actual).unwrap();
    let mut expected = Vec::with_capacity(8 * rows);
    for (r, row) in data.chunks_exact(width).enumerate() {
        let digest = leone::backend::fallback::logit_digest(row);
        let words: Vec<_> = digest
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(
            actual[output_offset + 8 * r..output_offset + 8 * r + 8],
            words,
            "logit digest width={width} rows={rows} row={r} offset={output_offset}"
        );
        expected.extend(words);
    }
    assert_eq!(
        &actual[output_offset..output_offset + expected.len()],
        expected,
        "width={width}"
    );
    assert_eq!(actual[..output_offset], initial[..output_offset]);
    assert_eq!(
        actual[output_offset + 8 * rows..],
        initial[output_offset + 8 * rows..]
    );
    let mut range = vec![0; expected.len()];
    backend
        .read_u32_at(&output, output_offset, &mut range)
        .unwrap();
    assert_eq!(range, expected, "width={width}");
    let mut too_short = [0_u32; 2];
    assert!(matches!(
        backend.read_u32_at(&output, initial.len() - 1, &mut too_short),
        Err(BackendError::SizeMismatch { .. })
    ));
}

#[test]
#[ignore = "requires an SM89 CUDA GPU"]
fn fallback_validation_keeps_pending_numerical_status() {
    let mut backend = CudaBackend::new(0).unwrap();
    let mut rng = SmallRng::seed_from_u64(0xb2a06);
    let case = RopeRowsCase::new(&mut rng, row_rope_shapes()[0], 3);
    let width = case.shape.vectors().elements().unwrap();
    let mut invalid = case.data.clone();
    invalid[width + width / 2] = f32::NAN;
    let input = upload(&mut backend, &invalid);
    let weight = upload(&mut backend, &case.weights);
    let mut output = upload(&mut backend, &vec![0.0; case.data.len()]);
    let short = upload(&mut backend, &[0.0; 4]);
    let mut indices = upload_words(&mut backend, &[0; 2]);
    backend.synchronize().unwrap();
    backend
        .head_norm_rope_rows(
            Rows::new(&input, 3, width).unwrap(),
            &weight,
            RowsMut::new(&mut output, 3, width).unwrap(),
            case.shape,
            RowPositions::Host(&case.positions),
        )
        .unwrap();
    let rejected = leone::backend::fallback::argmax_rows(
        &mut backend,
        Rows::new(&short, 2, 4).unwrap(),
        &mut indices,
        0,
    );
    assert!(matches!(rejected, Err(BackendError::SizeMismatch { .. })));
    assert!(backend.synchronize().is_err());
    backend.synchronize().unwrap();
}
