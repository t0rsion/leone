use super::*;
use crate::backend::{DraftKvRange, DraftKvSpan};
use crate::pretrained_draft::device::fixtures;
use crate::MemoryTrackerRoot;
use std::num::NonZeroUsize;

fn backend(root: &MemoryTrackerRoot) -> CpuBackend {
    let mut backend = CpuBackend::default();
    backend
        .set_memory_tracker(MemoryTracker::child(MemoryBudget::Unlimited, root.clone()))
        .unwrap();
    backend
}

fn assert_foreign(error: DeviceDraftError) {
    assert!(
        error
            .to_string()
            .contains("buffer belongs to another backend"),
        "{error}"
    );
}

#[test]
fn foreign_target_rejects_before_read_even_when_backends_share_a_root() {
    let root = MemoryTrackerRoot::default();
    let mut first = backend(&root);
    let mut second = backend(&root);
    let staging = HostStaging::from_tracker(MemoryTracker::child(MemoryBudget::Unlimited, root));
    let weight = placeholder(&mut first);
    let binding = binding(
        &weight,
        &staging,
        fixtures::config(&fixtures::fixture("full")),
        128,
    );
    let preparation = DraftPreparation {
        policy: DraftPolicy::default_for(&binding.config, NonZeroUsize::new(128).unwrap()).unwrap(),
        limits: fixtures::limits(&binding.config),
        additional_device_bytes: 0,
        additional_host_bytes: 0,
    };
    let before = second.memory_accounting().allocations;
    let mut reader = std::io::Cursor::new(Vec::<u8>::new());
    assert_foreign(
        PreparedDraft::load(&mut second, binding, &mut reader, preparation, &staging).unwrap_err(),
    );
    assert_eq!(reader.position(), 0);
    assert_eq!(second.memory_accounting().allocations, before);
    assert_eq!(staging.snapshot().live_bytes, 0);
}

#[test]
fn foreign_scratch_and_later_target_binding_reject_before_dispatch() {
    let mut first = CpuBackend::default();
    let mut second = CpuBackend::default();
    let staging = HostStaging::unlimited();
    let draft_a = PreparedDraft::fixture(&mut first, FrozenDraftFixture::Full, &staging);
    let draft_b = PreparedDraft::fixture(&mut second, FrozenDraftFixture::Full, &staging);
    let weight_a = placeholder(&mut first);
    let weight_b = placeholder(&mut second);
    let target_a = target(&weight_a, draft_a.identity);
    let target_b = target(&weight_b, draft_b.identity);
    let mut scratch_a = draft_a
        .prepare_block(&mut first, &target_a, 4, &staging)
        .unwrap();
    let mut scratch_b = draft_b
        .prepare_block(&mut second, &target_b, 4, &staging)
        .unwrap();
    let before = second.memory_accounting().allocations;
    assert_foreign(
        draft_b
            .block_logits(
                &mut second,
                &target_b,
                &mut scratch_a,
                DraftBlockInput {
                    features: &[],
                    anchor: 1,
                    start: 0,
                },
            )
            .unwrap_err(),
    );
    assert_foreign(
        draft_b
            .block_logits(
                &mut second,
                &target_a,
                &mut scratch_b,
                DraftBlockInput {
                    features: &[],
                    anchor: 1,
                    start: 0,
                },
            )
            .unwrap_err(),
    );
    assert_eq!(second.memory_accounting().allocations, before);
}

#[test]
fn foreign_feature_views_reject_before_embedding_dispatch() {
    let mut first = CpuBackend::default();
    let mut second = CpuBackend::default();
    let staging = HostStaging::unlimited();
    let draft = PreparedDraft::fixture(&mut second, FrozenDraftFixture::Full, &staging);
    let weight = placeholder(&mut second);
    let target = target(&weight, draft.identity);
    let mut scratch = draft
        .prepare_block(&mut second, &target, 4, &staging)
        .unwrap();
    let foreign = first.allocate(BufferLayout::f32(8).unwrap()).unwrap();
    let span = DraftKvSpan::new(&foreign, &foreign, DraftKvRange::new(0, 1, 0, 1).unwrap());
    let views = [FeatureKvView::Contiguous(span)];
    let before = second.memory_accounting().allocations;
    assert_foreign(
        draft
            .block_logits(
                &mut second,
                &target,
                &mut scratch,
                DraftBlockInput {
                    features: &views,
                    anchor: 1,
                    start: 1,
                },
            )
            .unwrap_err(),
    );
    assert_eq!(second.memory_accounting().allocations, before);
}

#[test]
fn same_shape_feature_batches_reject_different_draft_content() {
    let mut backend = CpuBackend::default();
    let staging = HostStaging::unlimited();
    let first = PreparedDraft::fixture(&mut backend, FrozenDraftFixture::Full, &staging);
    let second = PreparedDraft::fixture(&mut backend, FrozenDraftFixture::Mixed, &staging);
    assert_ne!(first.feature_identity(), second.feature_identity());
    let mut batch = first
        .prepare_features(&mut backend, 0, 1, &staging)
        .unwrap();
    let hidden = backend.allocate(BufferLayout::f32(8).unwrap()).unwrap();
    let before = backend.memory_accounting().allocations;
    assert!(matches!(
        second.capture(&mut batch).capture(&mut backend, 0, &hidden),
        Err(DeviceDraftError::Pairing(_))
    ));
    assert!(matches!(
        second.project_features(&mut backend, batch),
        Err(DeviceDraftError::Pairing(_))
    ));
    assert_eq!(backend.memory_accounting().allocations, before);
}

#[test]
fn synthetic_feature_payload_preserves_its_test_content_tag() {
    let mut backend = CpuBackend::default();
    let staging = HostStaging::unlimited();
    let identity = DraftFeatureIdentity::synthetic([1; 32], [2; 32]);
    let keys = backend.allocate(BufferLayout::f32(8).unwrap()).unwrap();
    let values = backend.allocate(BufferLayout::f32(8).unwrap()).unwrap();
    let features = FeatureRows::from_test_buffers(
        &mut backend,
        vec![(keys, values)],
        0,
        1,
        identity,
        &staging,
    )
    .unwrap();
    assert_eq!(features.identity(), identity);
    assert_eq!(identity.checkpoint_sha256(), [1; 32]);
    assert_eq!(identity.config_sha256(), [2; 32]);
}
