use super::*;
use crate::pretrained_draft::device::{diagnostics::FrozenDraftFixture, fixtures};
use std::num::NonZeroUsize;

impl<B: Backend> PreparedDraft<B> {
    pub(in crate::pretrained_draft::device) fn fixture(
        backend: &mut B,
        kind: FrozenDraftFixture,
        staging: &HostStaging,
    ) -> Self {
        let name = kind.name();
        let fixture = fixtures::fixture(name);
        let config = fixtures::config(&fixture);
        let policy = DraftPolicy::new(
            &config,
            NonZeroUsize::new(128).unwrap(),
            NonZeroUsize::new(16).unwrap(),
            NonZeroUsize::new(4).unwrap(),
        )
        .unwrap();
        let plan = prepare_execution(backend, &config, policy).unwrap();
        let config_metadata = staging
            .allocate(super::super::config_metadata_bytes(&config).unwrap() as u64)
            .unwrap();
        let weights = fixtures::load(backend, staging, &fixture);
        Self {
            config,
            weights,
            plan,
            policy,
            identity: TargetIdentity {
                artifact_sha256: [0; 32],
                tokenizer_sha256: [0; 32],
            },
            feature_identity: fixtures::identity(&fixture),
            _config_metadata: config_metadata,
            _metadata: staging
                .allocate(std::mem::size_of::<Self>() as u64)
                .unwrap(),
        }
    }

    pub(in crate::pretrained_draft::device) fn fixture_plan(
        &self,
    ) -> &DraftExecutionPlan<B::Buffer> {
        &self.plan
    }

    pub(in crate::pretrained_draft::device) fn fixture_selector(
        &self,
    ) -> Option<&super::super::weights::SelectorWeights<B::Buffer>> {
        self.weights.selector.as_ref()
    }
}
