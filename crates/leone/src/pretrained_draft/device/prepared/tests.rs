use super::*;
use crate::pretrained_draft::device::diagnostics::FrozenDraftFixture;
use crate::{CpuBackend, CpuBuffer, MemoryBudget, MemoryTracker, QuantFormat, QuantMatrix};

mod ownership;

fn placeholder(backend: &mut CpuBackend) -> QuantWeight<CpuBackend> {
    QuantWeight {
        buffer: backend.allocate(BufferLayout::f32(1).unwrap()).unwrap(),
        shape: QuantMatrix::new(32, 32, QuantFormat::Q8Zero).unwrap(),
    }
}

fn target<'a>(
    weight: &'a QuantWeight<CpuBackend>,
    identity: TargetIdentity,
) -> CheckedTarget<'a, CpuBackend> {
    CheckedTarget {
        embedding: weight,
        output: weight,
        identity,
    }
}

#[test]
fn wrong_target_and_block_width_reject_before_device_allocation() {
    let mut backend = CpuBackend::default();
    let staging = HostStaging::unlimited();
    let draft = PreparedDraft::fixture(&mut backend, FrozenDraftFixture::Full, &staging);
    let weight = placeholder(&mut backend);
    let before = backend.memory_accounting().allocations;
    let wrong = target(
        &weight,
        TargetIdentity {
            artifact_sha256: [1; 32],
            tokenizer_sha256: [0; 32],
        },
    );
    assert!(draft
        .prepare_block(&mut backend, &wrong, 4, &staging)
        .is_err());
    let correct = target(&weight, draft.identity);
    for rows in [0, 5, 9] {
        assert!(draft
            .prepare_block(&mut backend, &correct, rows, &staging)
            .is_err());
    }
    assert_eq!(backend.memory_accounting().allocations, before);
}

#[test]
fn block_rejects_changed_checkpoint_anchor_and_context_before_dispatch() {
    let mut backend = CpuBackend::default();
    let staging = HostStaging::unlimited();
    let draft = PreparedDraft::fixture(&mut backend, FrozenDraftFixture::Mixed, &staging);
    let weight = placeholder(&mut backend);
    let target = target(&weight, draft.identity);
    let mut scratch = draft
        .prepare_block(&mut backend, &target, 4, &staging)
        .unwrap();
    let before = backend.memory_accounting().allocations;
    scratch.feature_identity.checkpoint_sha256 = [1; 32];
    assert_rejected(&draft, &mut backend, &target, &mut scratch, 1, 0);
    scratch.feature_identity = draft.feature_identity;
    scratch.feature_identity.config_sha256 = [1; 32];
    assert_rejected(&draft, &mut backend, &target, &mut scratch, 1, 0);
    scratch.feature_identity = draft.feature_identity;
    assert_rejected(&draft, &mut backend, &target, &mut scratch, u32::MAX, 0);
    assert_rejected(&draft, &mut backend, &target, &mut scratch, 1, 128);
    assert_eq!(backend.memory_accounting().allocations, before);
}

fn assert_rejected(
    draft: &PreparedDraft<CpuBackend>,
    backend: &mut CpuBackend,
    target: &CheckedTarget<'_, CpuBackend>,
    scratch: &mut DraftBlockScratch<CpuBuffer>,
    anchor: u32,
    start: usize,
) {
    assert!(draft
        .block_logits(
            backend,
            target,
            scratch,
            DraftBlockInput {
                features: &[],
                anchor,
                start
            }
        )
        .is_err());
}

#[test]
fn incomplete_feature_capture_is_private_and_releases_all_scratch() {
    let mut backend = CpuBackend::default();
    let staging = HostStaging::unlimited();
    let draft = PreparedDraft::fixture(&mut backend, FrozenDraftFixture::Full, &staging);
    let before = backend.memory_accounting().live_bytes;
    let host = staging.snapshot().live_bytes;
    let features = draft
        .prepare_features(&mut backend, 0, 2, &staging)
        .unwrap();
    assert!(draft.project_features(&mut backend, features).is_err());
    assert_eq!(backend.memory_accounting().live_bytes, before);
    assert_eq!(staging.snapshot().live_bytes, host);
}

#[test]
fn prepared_block_input_buffers_match_the_checked_memory_plan() {
    let mut backend = CpuBackend::default();
    let staging = HostStaging::unlimited();
    let draft = PreparedDraft::fixture(&mut backend, FrozenDraftFixture::Full, &staging);
    let weight = placeholder(&mut backend);
    let target = target(&weight, draft.identity);
    let before = backend.memory_accounting().live_bytes;
    let block = draft.allocate_block(&mut backend, 4).unwrap();
    let hidden_bytes = backend.memory_accounting().live_bytes - before;
    drop(block);
    let block = draft
        .prepare_block(&mut backend, &target, 4, &staging)
        .unwrap();
    assert_eq!(
        backend.memory_accounting().live_bytes - before,
        hidden_bytes + draft.memory_plan().unwrap().block_inputs as u64
    );
    drop(block);
    assert_eq!(backend.memory_accounting().live_bytes, before);
}

#[test]
fn load_budget_rejects_before_checkpoint_read_or_device_allocation() {
    assert!(matches!(
        load_rejection(128, MemoryBudget::limited(5).unwrap()),
        DeviceDraftError::Memory(_)
    ));
}

#[test]
fn load_context_rejects_before_checkpoint_read_or_device_allocation() {
    assert!(matches!(
        load_rejection(127, MemoryBudget::Unlimited),
        DeviceDraftError::Plan(_)
    ));
}

fn load_rejection(target_context: usize, budget: MemoryBudget) -> DeviceDraftError {
    use crate::pretrained_draft::device::fixtures;
    let mut backend = CpuBackend::default();
    let root = backend.memory_tracker_root();
    backend
        .set_memory_tracker(MemoryTracker::child(MemoryBudget::Unlimited, root.clone()))
        .unwrap();
    let staging = HostStaging::from_tracker(MemoryTracker::child(MemoryBudget::Unlimited, root));
    let value = fixtures::fixture("full");
    let config = fixtures::config(&value);
    let weight = placeholder(&mut backend);
    let binding = binding(&weight, &staging, config, target_context);
    let policy = DraftPolicy::new(
        &binding.config,
        std::num::NonZeroUsize::new(128).unwrap(),
        std::num::NonZeroUsize::new(16).unwrap(),
        std::num::NonZeroUsize::new(4).unwrap(),
    )
    .unwrap();
    let preparation = DraftPreparation {
        policy,
        limits: fixtures::limits(&binding.config),
        additional_device_bytes: 0,
        additional_host_bytes: 0,
    };
    let before = backend.memory_accounting();
    backend.set_memory_budget(budget).unwrap();
    let mut empty = std::io::Cursor::new(Vec::<u8>::new());
    let error =
        PreparedDraft::load(&mut backend, binding, &mut empty, preparation, &staging).unwrap_err();
    assert_eq!(empty.position(), 0);
    assert_eq!(backend.memory_accounting().allocations, before.allocations);
    assert_eq!(staging.snapshot().live_bytes, 0);
    error
}

fn binding<'a>(
    weight: &'a QuantWeight<CpuBackend>,
    staging: &HostStaging,
    config: DraftConfig,
    target_context: usize,
) -> TargetBinding<'a, CpuBackend> {
    TargetBinding {
        target_context,
        embedding: weight,
        output: weight,
        metadata: staging
            .allocate(super::super::config_metadata_bytes(&config).unwrap() as u64)
            .unwrap(),
        feature_identity: DraftFeatureIdentity {
            checkpoint_sha256: [0; 32],
            config_sha256: [0; 32],
        },
        identity: TargetIdentity {
            artifact_sha256: [0; 32],
            tokenizer_sha256: [0; 32],
        },
        config,
    }
}
