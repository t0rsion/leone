#[path = "../../leone/tests/support/row_checks.rs"]
mod row_checks;
use row_checks::upload;
mod oracle_support;

#[path = "../../leone/tests/support/row_ops_cases.rs"]
mod row_ops_cases;

use leone::backend::{Backend, BackendError, Rows};
use oracle_support::metal_backend;
use rand::{rngs::SmallRng, SeedableRng};
use row_ops_cases::{
    row_rope_shapes, upload_words, ArgmaxOutput, RopeCapacity, RopeRowsCase, ROW_COUNTS,
};

#[test]
fn argmax_rows_equal_single_row_argmax() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    row_ops_cases::argmax_rows_equal_single_row_argmax(
        &mut backend,
        ArgmaxOutput {
            backend_name: "Metal",
            offsets: &[0, 3],
            tail: 3,
            check_allocations: true,
        },
    );
}

#[test]
fn argmax_rows_rejects_invalid_output_ranges_before_writes() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let input = upload(&mut backend, &[1.0, 2.0, 3.0]);
    let initial = [0xa5a5_0000; 6];
    let mut output = upload_words(&mut backend, &initial);
    let rows = Rows::new(&input, 3, 1).unwrap();
    let error = backend.argmax_rows(rows, &mut output, 4).unwrap_err();
    assert!(matches!(error, BackendError::SizeMismatch { .. }));
    let error = backend
        .argmax_rows(rows, &mut output, usize::MAX)
        .unwrap_err();
    assert!(matches!(error, BackendError::SizeOverflow { .. }));
    let mut actual = [0; 6];
    backend.read_u32(&output, &mut actual).unwrap();
    assert_eq!(actual, initial);
}

#[test]
fn rms_norm_rows_q8_equal_single_row_rms_norm() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    row_ops_cases::rms_norm_rows_q8_equal_single_row_rms_norm(&mut backend);
}

#[test]
fn head_norm_rope_rows_equal_single_row_calls() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    row_ops_cases::head_norm_rope_rows_equal_single_row_calls(
        &mut backend,
        RopeCapacity::ExactAndPadded,
    );
}

#[test]
fn head_norm_rope_rows_report_non_finite_inputs() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    row_ops_cases::head_norm_rope_rows_report_non_finite_inputs(&mut backend);
}

#[test]
fn head_ops_over_rows_equal_single_row_calls() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    row_ops_cases::head_ops_over_rows_equal_single_row_calls(&mut backend);
}

fn run_positions(rows: usize, pattern: usize) -> Vec<usize> {
    match pattern {
        0 => (4090..4090 + rows).collect(),
        1 => (0..rows)
            .map(|r| [5, 6, 7, 100, 101, 3, 4, 131_071][r % 8] + 200 * (r / 8))
            .collect(),
        _ => (0..rows).rev().collect(),
    }
}

#[test]
fn head_norm_rope_rows_over_position_runs_equal_single_row_calls() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let mut rng = SmallRng::seed_from_u64(0xb2a06);
    for shape in row_rope_shapes() {
        for rows in ROW_COUNTS {
            for pattern in 0..3 {
                let mut case = RopeRowsCase::new(&mut rng, shape, rows);
                case.positions = run_positions(rows, pattern);
                case.check(&mut backend, RopeCapacity::ExactAndPadded);
            }
        }
    }
}
