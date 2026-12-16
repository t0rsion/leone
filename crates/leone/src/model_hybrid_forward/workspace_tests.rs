use super::*;
use crate::backend::{SampleRow, SampleStatus};
use crate::digest::logit_digest_from_words;
use crate::model::hybrid_forward::tests::{fixture_model, with_fixture};
use crate::test_support::upload_f32;
use crate::{CpuBackend, HostStaging, Sampler, Truncation};

#[test]
fn sampled_digest_matches_raw_row_without_an_intervening_forward() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut work = batch_workspace(&mut backend, &weights);
        let values = [
            3.5,
            -0.0,
            0.0,
            f32::from_bits(0x7fc0_1234),
            f32::INFINITY,
            f32::NEG_INFINITY,
            -4.25,
        ];
        let raw: Vec<_> = values
            .into_iter()
            .cycle()
            .take(work.plan().vocabulary)
            .collect();
        let expected = crate::backend::fallback::logit_digest(&raw);
        let source = upload_f32(&mut backend, &raw);
        work.write_logit_row(&mut backend, Rows::new(&source, 1, raw.len()).unwrap(), 0)
            .unwrap();
        let before = backend.download_buffer(work.logit_buffer()).unwrap();
        let sampler = Sampler::temperature(0.8)
            .then(Truncation::TopK(NonZeroUsize::new(4).unwrap()))
            .then(Truncation::TopP(0.95))
            .then(Truncation::MinP(0.05));
        let rows = [SampleRow {
            sampler: &sampler,
            uniform: 0.5,
        }];
        for _ in 0..2 {
            let step = work
                .selection_step(&mut backend, 1, RowSelection::Sample(&rows), true)
                .unwrap();
            assert_eq!(digest_bytes(step.digests), [expected]);
            assert_eq!(step.words[1], SampleStatus::Sampled as u32);
        }
        let after = backend.download_buffer(work.logit_buffer()).unwrap();
        assert_eq!(after.bytes(), before.bytes());
    });
}

#[test]
fn failed_sample_read_retries_only_the_current_rows() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut work = batch_workspace(&mut backend, &weights);
        let sampler = Sampler::temperature(0.8).then(Truncation::TopP(0.95));
        let rows = [SampleRow {
            sampler: &sampler,
            uniform: 0.5,
        }; 3];
        let selection = RowSelection::Sample(&rows);
        let (first_words, first) = prepare_sample_rows(&mut backend, &mut work, &rows, 0);
        let step = work
            .selection_step(&mut backend, rows.len(), selection, true)
            .unwrap();
        assert_eq!(step.words, first_words);
        assert_eq!(digest_bytes(step.digests), first);

        let (second_words, second) = prepare_sample_rows(&mut backend, &mut work, &rows, 1);
        assert_ne!(first, second);
        let before = backend.download_buffer(work.logit_buffer()).unwrap();
        backend.fail_next_read_u32_at = true;
        let error = work
            .selection_step(&mut backend, rows.len(), selection, true)
            .err()
            .expect("injected read failure");
        assert!(error.to_string().contains("injected read failure"));
        let after = backend.download_buffer(work.logit_buffer()).unwrap();
        assert_eq!(after.bytes(), before.bytes());
        let retry = work
            .selection_step(&mut backend, rows.len(), selection, true)
            .unwrap();
        assert_eq!(retry.words, second_words);
        assert_eq!(digest_bytes(retry.digests), second);
    });
}

#[test]
fn sampled_readback_packs_only_active_rows_and_enabled_digests() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut work = batch_workspace(&mut backend, &weights);
        let n = work.capacity().get();
        assert_eq!(work.readback_host.len(), 10 * n);
        let sampler = Sampler::temperature(0.8).then(Truncation::TopP(0.95));
        let policies = std::array::from_fn::<_, 5, _>(|row| SampleRow {
            sampler: &sampler,
            uniform: row as f64 / 4.0,
        });
        let cases = [
            (3, true),
            (n, true),
            (1, false),
            (3, true),
            (n, false),
            (2, true),
        ];
        for (step, (width, enabled)) in cases.into_iter().enumerate() {
            let rows = &policies[..width];
            let (words, digest) = prepare_sample_rows(&mut backend, &mut work, rows, step);
            work.readback_host.fill(u32::MAX);
            backend
                .write_u32(&mut work.readback, &vec![0xdead_beef; 10 * n])
                .unwrap();
            let before = backend.device_to_host_transfers();
            let result = work
                .selection_step(&mut backend, width, RowSelection::Sample(rows), enabled)
                .unwrap();
            assert_eq!(result.words, words);
            let expected = if enabled { digest.as_slice() } else { &[] };
            assert_eq!(digest_bytes(result.digests), expected);
            // CPU fallback reads the destination and each logit row before selection readback.
            assert_eq!(
                backend.device_to_host_transfers() - before,
                width as u64 + 2
            );
            let end = width * if enabled { 10 } else { 2 };
            let mut device = vec![0; 10 * n];
            backend.read_u32(&work.readback, &mut device).unwrap();
            assert_eq!(work.readback_host[..end], device[..end]);
            assert!(work.readback_host[end..]
                .iter()
                .all(|&word| word == u32::MAX));
            assert!(device[end..].iter().all(|&word| word == 0xdead_beef));
        }
    });
}

#[test]
fn selection_rejects_bad_row_counts_before_readback_or_writes() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut work = batch_workspace(&mut backend, &weights);
        let sampler = Sampler::temperature(0.8);
        let policy = [SampleRow {
            sampler: &sampler,
            uniform: 0.5,
        }];
        let before = backend.download_buffer(&work.readback).unwrap();
        let transfers = backend.device_to_host_transfers();
        for (rows, selection) in [
            (0, RowSelection::Argmax),
            (6, RowSelection::Argmax),
            (2, RowSelection::Sample(&policy)),
        ] {
            assert!(work
                .selection_step(&mut backend, rows, selection, true)
                .is_err());
        }
        assert_eq!(backend.device_to_host_transfers(), transfers);
        assert_eq!(backend.download_buffer(&work.readback).unwrap(), before);
    });
}

#[test]
fn malformed_digest_rows_fail_before_commit() {
    assert!(readback_digest_rows(&[0; 8], 2).is_err());
    assert!(readback_digest_rows(&[0; 17], 2).is_err());
    assert!(readback_digest_rows(&[0; 8], 0).is_err());
    assert_eq!(readback_digest_rows(&[1; 16], 2).unwrap(), [[1; 8]; 2]);
}

#[test]
fn readback_capacity_checks_the_full_sample_and_digest_length() {
    let max = usize::MAX / 10;
    assert_eq!(hybrid_readback_words(max).unwrap(), max * 10);
    assert!(matches!(
        hybrid_readback_words(max + 1),
        Err(BackendError::SizeOverflow {
            field: "hybrid readback words"
        })
    ));
}

fn batch_workspace(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
) -> RowWorkspace<CpuBackend> {
    RowWorkspace::new(
        backend,
        weights,
        &HostStaging::unlimited(),
        NonZeroUsize::new(5).unwrap(),
        LogitRows::All,
    )
    .unwrap()
}

fn digest_bytes(digests: &[[u32; 8]]) -> Vec<[u8; 32]> {
    digests.iter().map(logit_digest_from_words).collect()
}

fn prepare_sample_rows(
    backend: &mut CpuBackend,
    work: &mut RowWorkspace<CpuBackend>,
    rows: &[SampleRow<'_>],
    step: usize,
) -> (Vec<u32>, Vec<[u8; 32]>) {
    let vocabulary = work.plan().vocabulary;
    let mut words = Vec::new();
    let mut digests = Vec::new();
    for (row, policy) in rows.iter().enumerate() {
        let logits: Vec<_> = (0..vocabulary)
            .map(|column| ((column * 7 + step * 11 + row * 3) % 23) as f32 * 0.1)
            .collect();
        let source = upload_f32(backend, &logits);
        work.write_logit_row(backend, Rows::new(&source, 1, vocabulary).unwrap(), row)
            .unwrap();
        let distribution = crate::distribution(&logits, policy.sampler).unwrap();
        words.extend([
            crate::sampler::select_with(&distribution, policy.uniform).unwrap(),
            SampleStatus::Sampled as u32,
        ]);
        digests.push(crate::backend::fallback::logit_digest(&logits));
    }
    (words, digests)
}

#[test]
fn retained_row_rejects_invalid_layouts_without_changing_logits() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut work = batch_workspace(&mut backend, &weights);
        let width = work.plan().vocabulary;
        let expected = vec![42.0; width * work.capacity().get()];
        work.logits = upload_f32(&mut backend, &expected);
        let source = backend
            .allocate(BufferLayout::f32(width * 2).unwrap())
            .unwrap();
        for (rows, columns, destination) in [(1, width - 1, 0), (1, width, 5), (2, width, 0)] {
            assert!(work
                .write_logit_row(
                    &mut backend,
                    Rows::new(&source, rows, columns).unwrap(),
                    destination
                )
                .is_err());
        }
        let mut actual = vec![0.0; expected.len()];
        backend.read_f32(&work.logits, &mut actual).unwrap();
        assert_eq!(actual, expected);
    });
}

#[test]
fn prefill_plan_uses_reserved_prompt_end_after_capacity_shrinks() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let mut work = RowWorkspace::new_prefill(
            &mut backend,
            &weights,
            &HostStaging::unlimited(),
            NonZeroUsize::new(3).unwrap(),
            7,
        )
        .unwrap();
        let plan = work.prefill.unwrap().2;
        assert_eq!(plan.context_tokens(), 7);
        assert_eq!(plan.chunk_tokens(), 3);
        assert!(plan.context_tokens() < work.shape.attention.max_context());
        work.set_prefill_chunk_rows(NonZeroUsize::MIN).unwrap();
        work.select_prefill(&mut backend).unwrap();
        assert_eq!(work.prefill.unwrap().2, plan);
    });
}

#[test]
fn prefill_context_overflow_fails_before_workspace_allocation() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let max_context = weights
            .hybrid_layers()
            .unwrap()
            .0
            .attention_shape()
            .unwrap()
            .max_context();
        let before = backend.memory_accounting();
        assert!(matches!(
            RowWorkspace::new_prefill(
                &mut backend,
                &weights,
                &HostStaging::unlimited(),
                NonZeroUsize::MIN,
                max_context + 1
            ),
            Err(HybridStateError::Backend(
                BackendError::PositionOutOfBounds { .. }
            ))
        ));
        assert_eq!(backend.memory_accounting(), before);
    });
}
