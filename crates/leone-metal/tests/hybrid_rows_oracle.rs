mod oracle_support;
#[path = "../../leone/tests/support/recurrent_rows.rs"]
mod recurrent_rows;
#[path = "../../leone/tests/support/row_checks.rs"]
mod row_checks;

use leone::backend::HeadOrder;
use leone::{Backend, BackendError};
use leone_metal::MetalBackend;
use oracle_support::{bits_equal, metal_backend, read_f32 as read, upload_f32 as upload};
use rand::{rngs::SmallRng, SeedableRng};
use recurrent_rows::{
    check_extreme_finite_gates, check_fp64_reference, check_recovery, check_row_independence,
    compare_long_chunk, compare_oracle, invalid_gates, shapes, Batch, InvalidGate, RecurrentData,
    LAYER, ORDERS,
};

const CAPACITY_SENTINEL: f32 = 19.0;

fn call_fallback(
    backend: &mut MetalBackend,
    batch: &mut Batch<MetalBackend>,
    data: &RecurrentData,
) -> Result<(), BackendError> {
    batch.call_with(backend, data, leone::backend::fallback::recurrent_rows)
}

#[test]
fn recurrent_rows_equal_chained_single_token_kernels() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let mut rng = SmallRng::seed_from_u64(0xb1a01);
    for (name, shape) in shapes() {
        for order in ORDERS {
            for rows in [1, 7, 64] {
                let data = RecurrentData::new(&mut rng, shape, order, rows);
                let initial = data.initial_slab(&mut rng);
                compare_oracle(&mut backend, &data, initial.clone(), rows, call_fallback);
                if rows == 7 {
                    capacity_case(&mut backend, &data, initial, rows);
                }
            }
            if name == "qwen" {
                compare_long_chunk(&mut backend, &mut rng, shape, order, call_fallback);
            }
        }
    }
}

fn capacity_case(backend: &mut MetalBackend, data: &RecurrentData, initial: Vec<f32>, rows: usize) {
    let initial = [initial];
    let mut exact = Batch::new(backend, data, &initial, vec![(0, rows, LAYER)], 0..rows);
    exact.call(backend, data).unwrap();
    backend.synchronize().unwrap();
    let expected_output = exact.output(backend, data);
    let expected_slabs = exact.slabs(backend, data);

    let capacity = rows + 2;
    let width = data.layout.packed_qkv_elements();
    let heads = data.layout.delta().value_heads();
    let value_width = data.layout.delta().value_elements();
    let mut actual = Batch::new(backend, data, &initial, vec![(0, rows, LAYER)], 0..rows);
    actual.buffers = data.buffers_with_capacity(backend, 0..rows, capacity, CAPACITY_SENTINEL);
    actual.output = upload(backend, &vec![CAPACITY_SENTINEL; capacity * value_width]);
    actual.call(backend, data).unwrap();
    backend.synchronize().unwrap();
    let output = read(backend, &actual.output, capacity * value_width);
    bits_equal(&output[..rows * value_width], &expected_output);
    bits_equal(&actual.slabs(backend, data)[0], &expected_slabs[0]);
    bits_equal(
        &output[rows * value_width..],
        &vec![CAPACITY_SENTINEL; 2 * value_width],
    );
    let qkv = read(backend, &actual.buffers.qkv, capacity * width);
    bits_equal(&qkv[rows * width..], &vec![CAPACITY_SENTINEL; 2 * width]);
    let alpha = read(backend, &actual.buffers.alpha, capacity * heads);
    bits_equal(&alpha[rows * heads..], &vec![CAPACITY_SENTINEL; 2 * heads]);
    let beta = read(backend, &actual.buffers.beta, capacity * heads);
    bits_equal(&beta[rows * heads..], &vec![CAPACITY_SENTINEL; 2 * heads]);
}

#[test]
fn recurrent_rows_are_row_independent() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    check_row_independence(&mut backend);
}

#[test]
fn recurrent_rows_match_fp64_reference() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    check_fp64_reference(&mut backend);
}

#[test]
fn recurrent_rows_reject_invalid_inputs_without_publishing() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let mut rng = SmallRng::seed_from_u64(0xb1a04);
    for order in ORDERS {
        for case in invalid_gates() {
            status_case(&mut backend, &mut rng, order, case);
        }
    }
}

fn status_case(
    backend: &mut MetalBackend,
    rng: &mut SmallRng,
    order: HeadOrder,
    case: InvalidGate,
) {
    let valid = RecurrentData::new(rng, shapes()[0].1, order, 5);
    let mut invalid = valid.clone();
    case.apply(&mut invalid);
    let initial: Vec<_> = (0..5).map(|_| valid.initial_slab(rng)).collect();
    let ranges: Vec<_> = (0..5).map(|row| (row, 1, LAYER)).collect();
    let mut batch = Batch::new(backend, &invalid, &initial, ranges.clone(), 0..5);
    let before = batch.slabs(backend, &invalid);
    let native = batch.call(backend, &invalid);
    let error = step_error(backend, native)
        .unwrap_or_else(|| panic!("{case:?}: native rows reported no error"));
    let mut chained = Batch::new(backend, &invalid, &initial, ranges, 0..5);
    let fallback = call_fallback(backend, &mut chained, &invalid);
    let expected = step_error(backend, fallback)
        .unwrap_or_else(|| panic!("{case:?}: chained kernels reported no error"));
    assert_eq!(error.to_string(), expected.to_string(), "{case:?}");
    check_recovery(backend, &mut batch, &invalid, &valid, &before, case);
}

// The chained kernels report at their own synchronization; the native rows at the next one.
fn step_error(
    backend: &mut MetalBackend,
    result: Result<(), BackendError>,
) -> Option<BackendError> {
    result.err().or_else(|| backend.synchronize().err())
}

#[test]
fn recurrent_rows_accept_extreme_finite_gates() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    check_extreme_finite_gates(&mut backend, call_fallback);
}
