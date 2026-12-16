use super::*;
use crate::backend::{fallback, Rows};
use crate::test_support::upload_f32;

fn read_u32_words(backend: &mut CpuBackend, buffer: &CpuBuffer) -> Vec<u32> {
    let mut values = vec![0; buffer.layout.elements()];
    backend.read_u32(buffer, &mut values).unwrap();
    values
}

fn digest_words(values: &[f32]) -> Vec<u32> {
    fallback::logit_digest(values)
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn expected_token(values: &[f32]) -> u32 {
    let maximum = values
        .iter()
        .copied()
        .map(f64::from)
        .filter(|value| value.is_finite())
        .reduce(f64::max);
    maximum
        .and_then(|maximum| values.iter().position(|value| f64::from(*value) == maximum))
        .map(|index| u32::try_from(index).unwrap())
        .unwrap_or(u32::MAX)
}

fn check_argmax(values: &[f32]) {
    let mut backend = CpuBackend::new();
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let input = backend
        .upload(BufferLayout::f32(values.len()).unwrap(), &bytes)
        .unwrap();
    let mut output = backend.allocate(BufferLayout::u32(1).unwrap()).unwrap();
    backend.argmax(&input, &mut output).unwrap();
    let mut actual = [0];
    backend.read_u32(&output, &mut actual).unwrap();
    assert_eq!(actual[0], expected_token(values));
}

#[test]
fn argmax_matches_fp64_oracle_for_non_finite_values_and_signed_zero() {
    for values in [
        vec![f32::NAN; 257],
        vec![f32::NEG_INFINITY],
        vec![f32::INFINITY; 1025],
        vec![f32::NAN, f32::NEG_INFINITY, f32::INFINITY],
        vec![f32::NAN, f32::INFINITY, -3.0, f32::NEG_INFINITY, -3.0],
        vec![-0.0, 0.0, -0.0, 0.0],
        vec![0.0, -0.0, 0.0, -0.0],
    ] {
        check_argmax(&values);
    }
}

#[test]
fn argmax_matches_fp64_oracle_at_reduction_tails() {
    for elements in [255, 256, 257, 1023, 1024, 1025, 1378] {
        let mut values = vec![f32::NAN; elements];
        values[0] = f32::INFINITY;
        values[elements - 1] = 7.0;
        check_argmax(&values);
        values[11] = 7.0;
        check_argmax(&values);
    }
}

#[test]
fn native_argmax_rows_preserves_offset_sentinels_and_uses_active_rows() {
    let values = [
        f32::NAN,
        -2.0,
        -0.0,
        0.0,
        1.0,
        5.0,
        5.0,
        f32::NAN,
        f32::NAN,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::NAN,
        99.0,
        99.0,
        99.0,
        99.0,
    ];
    let mut backend = CpuBackend::new();
    let input = upload_f32(&mut backend, &values);
    let rows = Rows::new(&input, 3, 4).unwrap();
    let mut zero_output = backend.allocate(BufferLayout::u32(3).unwrap()).unwrap();
    let mut offset_output = backend.allocate(BufferLayout::u32(8).unwrap()).unwrap();
    backend.write_u32(&mut zero_output, &[0, 0, 0]).unwrap();
    backend
        .write_u32(&mut offset_output, &[0xaaaa_aaaa; 8])
        .unwrap();

    let before = backend.device_to_host_transfers();
    backend.fail_allocations_after(0);
    backend.argmax_rows(rows, &mut zero_output, 0).unwrap();
    backend.argmax_rows(rows, &mut offset_output, 3).unwrap();
    assert_eq!(backend.device_to_host_transfers(), before);

    let expected = [2, 1, u32::MAX];
    assert_eq!(read_u32_words(&mut backend, &zero_output), expected);
    let offset_words = read_u32_words(&mut backend, &offset_output);
    assert_eq!(&offset_words[..3], &[0xaaaa_aaaa; 3]);
    assert_eq!(&offset_words[3..6], expected);
    assert_eq!(&offset_words[6..], &[0xaaaa_aaaa; 2]);
}

#[test]
fn fallback_argmax_rows_preserves_offset_sentinels() {
    let values = [3.0, 7.0, 1.0, -4.0, f32::NAN, 2.0, 2.0, 1.0];
    let mut backend = CpuBackend::new();
    let input = upload_f32(&mut backend, &values);
    let rows = Rows::new(&input, 2, 4).unwrap();
    let mut zero_output = backend.allocate(BufferLayout::u32(2).unwrap()).unwrap();
    fallback::argmax_rows(&mut backend, rows, &mut zero_output, 0).unwrap();
    let expected = read_u32_words(&mut backend, &zero_output);
    let mut output = backend.allocate(BufferLayout::u32(5).unwrap()).unwrap();
    backend.write_u32(&mut output, &[0xfeed_face; 5]).unwrap();

    fallback::argmax_rows(&mut backend, rows, &mut output, 2).unwrap();

    assert_eq!(
        read_u32_words(&mut backend, &output),
        [
            0xfeed_face,
            0xfeed_face,
            expected[0],
            expected[1],
            0xfeed_face
        ]
    );
}

#[test]
fn native_logit_digest_rows_preserves_offset_sentinels_and_bits() {
    let values = [
        1.0,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        2.5,
        f32::from_bits(0x7fc0_1234),
        -3.0,
        0.0,
        91.0,
        92.0,
        93.0,
        94.0,
    ];
    let expected = values[..8]
        .chunks_exact(4)
        .flat_map(digest_words)
        .collect::<Vec<_>>();
    let mut backend = CpuBackend::new();
    let input = upload_f32(&mut backend, &values);
    let rows = Rows::new(&input, 2, 4).unwrap();
    let mut zero_output = backend.allocate(BufferLayout::u32(16).unwrap()).unwrap();
    let mut offset_output = backend.allocate(BufferLayout::u32(23).unwrap()).unwrap();
    backend.write_u32(&mut zero_output, &[0; 16]).unwrap();
    backend
        .write_u32(&mut offset_output, &[0xcafe_babe; 23])
        .unwrap();

    let before = backend.device_to_host_transfers();
    backend.fail_allocations_after(0);
    backend
        .logit_digest_rows(rows, &mut zero_output, 0)
        .unwrap();
    backend
        .logit_digest_rows(rows, &mut offset_output, 5)
        .unwrap();
    assert_eq!(backend.device_to_host_transfers(), before);

    assert_eq!(read_u32_words(&mut backend, &zero_output), expected);
    let offset_words = read_u32_words(&mut backend, &offset_output);
    assert_eq!(&offset_words[..5], &[0xcafe_babe; 5]);
    assert_eq!(&offset_words[5..21], expected);
    assert_eq!(&offset_words[21..], &[0xcafe_babe; 2]);
}

#[test]
fn fallback_logit_digest_rows_preserves_offset_sentinels() {
    let values = [1.0, -0.0, f32::NAN, 3.5];
    let mut backend = CpuBackend::new();
    let input = upload_f32(&mut backend, &values);
    let rows = Rows::new(&input, 1, 4).unwrap();
    let mut zero_output = backend.allocate(BufferLayout::u32(8).unwrap()).unwrap();
    fallback::logit_digest_rows(&mut backend, rows, &mut zero_output, 0).unwrap();
    let zero_words = read_u32_words(&mut backend, &zero_output);
    let mut output = backend.allocate(BufferLayout::u32(12).unwrap()).unwrap();
    backend.write_u32(&mut output, &[0x1357_9bdf; 12]).unwrap();

    fallback::logit_digest_rows(&mut backend, rows, &mut output, 2).unwrap();

    let mut expected = vec![0x1357_9bdf; 12];
    expected[2..10].copy_from_slice(&zero_words);
    assert_eq!(read_u32_words(&mut backend, &output), expected);
}

#[test]
fn argmax_and_raw_digest_share_one_read() {
    let values = [1.0, 2.0, 3.0, 4.0];
    let mut backend = CpuBackend::new();
    let input = upload_f32(&mut backend, &values);
    let rows = Rows::new(&input, 1, 4).unwrap();
    let mut output = backend.allocate(BufferLayout::u32(9).unwrap()).unwrap();
    backend.write_u32(&mut output, &[0xabcd_1234; 9]).unwrap();

    let before = backend.device_to_host_transfers();
    backend.argmax_rows(rows, &mut output, 0).unwrap();
    backend.logit_digest_rows(rows, &mut output, 1).unwrap();
    let mut actual = [0; 9];
    backend.read_u32_at(&output, 0, &mut actual).unwrap();

    assert_eq!(backend.device_to_host_transfers(), before + 1);
    assert_eq!(actual[0], expected_token(&values));
    assert_eq!(&actual[1..], digest_words(&values));
}

#[test]
fn read_u32_at_counts_success_once_and_keeps_failed_hosts_untouched() {
    let mut backend = CpuBackend::new();
    let mut source = backend.allocate(BufferLayout::u32(4).unwrap()).unwrap();
    backend.write_u32(&mut source, &[11, 22, 33, 44]).unwrap();
    let before = backend.device_to_host_transfers();

    let mut values = [0; 2];
    backend.read_u32_at(&source, 1, &mut values).unwrap();
    assert_eq!(values, [22, 33]);
    assert_eq!(backend.device_to_host_transfers(), before + 1);

    let mut mismatch = [0xdead_beef; 2];
    assert!(matches!(
        backend.read_u32_at(&source, 3, &mut mismatch),
        Err(BackendError::SizeMismatch {
            name: "u32 read range",
            ..
        })
    ));
    assert_eq!(mismatch, [0xdead_beef; 2]);
    let mut overflow = [0xfeed_face; 2];
    assert!(matches!(
        backend.read_u32_at(&source, usize::MAX, &mut overflow),
        Err(BackendError::SizeOverflow {
            field: "u32 read range"
        })
    ));
    assert_eq!(overflow, [0xfeed_face; 2]);
    assert_eq!(backend.device_to_host_transfers(), before + 1);
}

#[test]
fn fallback_read_u32_at_returns_words_and_typed_bounds_errors() {
    let mut backend = CpuBackend::new();
    let mut source = backend.allocate(BufferLayout::u32(4).unwrap()).unwrap();
    backend.write_u32(&mut source, &[11, 22, 33, 44]).unwrap();

    let mut values = [0; 2];
    fallback::read_u32_at(&mut backend, &source, 1, &mut values).unwrap();
    assert_eq!(values, [22, 33]);

    let mut mismatch = [0xdead_beef; 2];
    assert!(matches!(
        fallback::read_u32_at(&mut backend, &source, 3, &mut mismatch),
        Err(BackendError::SizeMismatch {
            name: "u32 read range",
            ..
        })
    ));
    assert_eq!(mismatch, [0xdead_beef; 2]);

    let mut overflow = [0xfeed_face; 2];
    assert!(matches!(
        fallback::read_u32_at(&mut backend, &source, usize::MAX, &mut overflow),
        Err(BackendError::SizeOverflow {
            field: "u32 read range"
        })
    ));
    assert_eq!(overflow, [0xfeed_face; 2]);
}

#[test]
fn cpu_readbacks_count_each_successful_transfer_once() {
    let mut backend = CpuBackend::new();
    let mut u32_buffer = backend.allocate(BufferLayout::u32(2).unwrap()).unwrap();
    backend.write_u32(&mut u32_buffer, &[7, 8]).unwrap();
    let f32_buffer = upload_f32(&mut backend, &[1.0, 2.0]);
    let before = backend.device_to_host_transfers();

    let mut u32_values = [0; 2];
    backend.read_u32(&u32_buffer, &mut u32_values).unwrap();
    assert_eq!(backend.device_to_host_transfers(), before + 1);
    let mut f32_values = [0.0; 2];
    backend.read_f32(&f32_buffer, &mut f32_values).unwrap();
    assert_eq!(backend.device_to_host_transfers(), before + 2);
    backend.download_buffer(&f32_buffer).unwrap();
    assert_eq!(backend.device_to_host_transfers(), before + 3);

    let mut wrong = [0; 1];
    assert!(backend.read_u32(&f32_buffer, &mut wrong).is_err());
    let mut wrong_f32 = [0.0; 1];
    assert!(backend.read_f32(&u32_buffer, &mut wrong_f32).is_err());
    assert_eq!(backend.device_to_host_transfers(), before + 3);
}

#[test]
fn transfer_counter_is_visible_in_child_and_parent_trackers() {
    let root = MemoryTrackerRoot::new(MemoryBudget::limited(64).unwrap());
    let tracker = MemoryTracker::child(MemoryBudget::limited(64).unwrap(), root.clone());
    let mut backend = CpuBackend::with_memory_tracker(tracker);
    let mut source = backend.allocate(BufferLayout::u32(1).unwrap()).unwrap();
    backend.write_u32(&mut source, &[7]).unwrap();
    let mut value = [0];
    backend.read_u32(&source, &mut value).unwrap();

    assert_eq!(backend.device_to_host_transfers(), 1);
    assert_eq!(root.device_to_host_transfers(), 1);
}

#[test]
fn reductions_reject_small_and_overflowed_outputs_without_writes() {
    let values = [1.0, 2.0, 3.0, 4.0];
    let mut backend = CpuBackend::new();
    let input = upload_f32(&mut backend, &values);
    let rows = Rows::new(&input, 1, 4).unwrap();
    let mut short = backend.allocate(BufferLayout::u32(2).unwrap()).unwrap();
    backend.write_u32(&mut short, &[0xaaaa_aaaa; 2]).unwrap();
    assert!(matches!(
        backend.argmax_rows(rows, &mut short, 2),
        Err(BackendError::SizeMismatch {
            name: "row u32 output",
            ..
        })
    ));
    assert_eq!(read_u32_words(&mut backend, &short), [0xaaaa_aaaa; 2]);

    let mut overflow = backend.allocate(BufferLayout::u32(1).unwrap()).unwrap();
    backend.write_u32(&mut overflow, &[0xbbbb_bbbb]).unwrap();
    assert!(matches!(
        backend.logit_digest_rows(rows, &mut overflow, usize::MAX),
        Err(BackendError::SizeOverflow {
            field: "row u32 output"
        })
    ));
    assert_eq!(read_u32_words(&mut backend, &overflow), [0xbbbb_bbbb]);
}
