use super::*;
use crate::digest::logit_digest_from_words;
use crate::model::hybrid_forward::tests::{fixture_model, with_fixture};
use crate::test_support::upload_f32;
use crate::{CpuBackend, HostStaging};

#[test]
fn greedy_decode_reads_tokens_and_current_digests_in_one_transfer() {
    with_fixture(|gguf| {
        for rows in [1, 3, 5] {
            let mut backend = CpuBackend::new();
            let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
            check_steps(&mut backend, &weights, rows, 6);
        }
    });
}

#[test]
fn cancelling_greedy_decode_after_any_step_needs_no_final_transfer() {
    with_fixture(|gguf| {
        for steps in 1..=6 {
            let mut backend = CpuBackend::new();
            let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
            check_steps(&mut backend, &weights, 3, steps);
        }
    });
}

fn check_steps(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
    rows: usize,
    steps: usize,
) {
    let mut states: Vec<_> = (0..rows)
        .map(|_| tests::sequence(backend, weights))
        .collect();
    let mut work = workspace(backend, weights, rows);
    let mut logits = vec![0.0; work.plan().vocabulary * rows];
    let before = backend.device_to_host_transfers();
    for step in 0..steps {
        let tokens: Vec<_> = (0..rows).map(|row| ((row + step) % 9 + 1) as u32).collect();
        forward_rows(
            backend,
            weights,
            RowPlan::Decode {
                sequences: &mut states.iter_mut().collect::<Vec<_>>(),
            },
            &mut work,
            &tokens,
        )
        .unwrap();
        backend.read_f32(work.logit_buffer(), &mut logits).unwrap();
        check_selection(backend, &mut work, &logits, true);
    }
    drop(work);
    drop(states);
    // Each step includes one oracle read of the raw logits.
    assert_eq!(
        backend.device_to_host_transfers() - before,
        2 * steps as u64
    );
}

fn workspace(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
    rows: usize,
) -> RowWorkspace<CpuBackend> {
    RowWorkspace::new(
        backend,
        weights,
        &HostStaging::unlimited(),
        NonZeroUsize::new(rows).unwrap(),
        LogitRows::All,
    )
    .unwrap()
}

fn check_selection(
    backend: &mut CpuBackend,
    work: &mut RowWorkspace<CpuBackend>,
    logits: &[f32],
    enabled: bool,
) {
    let width = work.plan().vocabulary;
    let rows = logits.chunks_exact(width);
    let expected: Vec<_> = if enabled {
        rows.clone()
            .map(crate::backend::fallback::logit_digest)
            .collect()
    } else {
        Vec::new()
    };
    let before = backend.device_to_host_transfers();
    let result = work
        .selection_step(backend, rows.len(), RowSelection::Argmax, enabled)
        .unwrap();
    assert_eq!(backend.device_to_host_transfers() - before, 1);
    assert_eq!(result.words.len(), rows.len());
    let actual: Vec<_> = result.digests.iter().map(logit_digest_from_words).collect();
    assert_eq!(actual, expected);
    for (&token, row) in result.words.iter().zip(rows) {
        assert_eq!(Some(token as usize), crate::argmax(row));
    }
}

#[test]
fn failed_greedy_reads_allow_retry_and_narrower_selections() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let (mut work, logits) = failed_read(&mut backend, &weights);
        fail_selection(&mut backend, &mut work);
        check_selection(&mut backend, &mut work, &logits, true);
        fail_selection(&mut backend, &mut work);
        let width = work.plan().vocabulary;
        check_selection(&mut backend, &mut work, &logits[..width], false);
        check_selection(&mut backend, &mut work, &logits[..2 * width], true);
    });
}

#[test]
fn snapshot_after_failed_read_preserves_only_logits_for_retry() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let (work, logits) = failed_read(&mut backend, &weights);
        let bytes = work.snapshot_payload_bytes().unwrap();
        assert_eq!(bytes, std::mem::size_of_val(logits.as_slice()) as u64);
        let before = backend.device_to_host_transfers();
        let snapshot = work.snapshot(&mut backend).unwrap();
        assert_eq!(backend.device_to_host_transfers() - before, 1);
        assert_eq!(snapshot.payload_bytes().unwrap(), bytes);
        drop(work);
        let mut restored = RowWorkspace::from_snapshot(
            &mut backend,
            &weights,
            &HostStaging::unlimited(),
            &snapshot,
        )
        .unwrap();
        check_selection(&mut backend, &mut restored, &logits, true);
    });
}

#[test]
fn fork_after_failed_read_allows_independent_retries() {
    with_fixture(|gguf| {
        let mut backend = CpuBackend::new();
        let weights = fixture_model(&mut backend, gguf, &HostStaging::unlimited());
        let (mut source, logits) = failed_read(&mut backend, &weights);
        let before = backend.device_to_host_transfers();
        let mut child = source.fork(&mut backend).unwrap();
        assert_eq!(backend.device_to_host_transfers(), before);
        assert_eq!(
            child.snapshot_payload_bytes().unwrap(),
            source.snapshot_payload_bytes().unwrap()
        );
        check_selection(&mut backend, &mut child, &logits, true);
        let width = child.plan().vocabulary;
        let replacement = vec![42.0; width];
        let row = upload_f32(&mut backend, &replacement);
        child
            .write_logit_row(&mut backend, Rows::new(&row, 1, width).unwrap(), 0)
            .unwrap();
        check_selection(&mut backend, &mut child, &replacement, true);
        check_selection(&mut backend, &mut source, &logits, true);
    });
}

fn failed_read(
    backend: &mut CpuBackend,
    weights: &ModelWeights<CpuBackend>,
) -> (RowWorkspace<CpuBackend>, Vec<f32>) {
    let mut work = workspace(backend, weights, 3);
    let width = work.plan().vocabulary;
    let mut logits: Vec<_> = (0..width * 3).map(|index| index as f32).collect();
    work.logits = upload_f32(backend, &logits);
    check_selection(backend, &mut work, &logits, true);
    for (index, row) in logits.chunks_exact_mut(width).enumerate() {
        row.rotate_right(index + 2);
    }
    work.logits = upload_f32(backend, &logits);
    fail_selection(backend, &mut work);
    (work, logits)
}

fn fail_selection(backend: &mut CpuBackend, work: &mut RowWorkspace<CpuBackend>) {
    let before = backend.device_to_host_transfers();
    backend.fail_next_read_u32_at = true;
    let error = work
        .selection_step(backend, 3, RowSelection::Argmax, true)
        .err()
        .expect("injected read failure");
    assert!(error.to_string().contains("injected read failure"));
    assert_eq!(backend.device_to_host_transfers(), before);
}
