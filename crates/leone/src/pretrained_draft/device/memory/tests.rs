use super::*;
use crate::pretrained_draft::device::fixtures;

fn make_policy(context: usize, feature: usize, block: usize) -> DraftPolicy {
    let config = fixtures::config(&fixtures::fixture("mixed"));
    DraftPolicy::new(
        &config,
        NonZeroUsize::new(context).unwrap(),
        NonZeroUsize::new(feature).unwrap(),
        NonZeroUsize::new(block).unwrap(),
    )
    .unwrap()
}

fn sliding(window: usize) -> DraftAttention {
    DraftAttention::Sliding {
        causal: false,
        window: NonZeroUsize::new(window).unwrap(),
    }
}

#[test]
fn default_policy_preserves_context_and_bounds_both_row_widths() {
    let config = fixtures::config(&fixtures::fixture("mixed"));
    for (context, rows) in [(1, 1), (3, 3), (128, 4)] {
        let context = NonZeroUsize::new(context).unwrap();
        let policy = DraftPolicy::default_for(&config, context).unwrap();
        assert_eq!(policy.context(), context);
        assert_eq!(policy.block_rows().get(), rows);
        assert_eq!(policy.feature_chunk().get(), rows);
    }
    let invalid = NonZeroUsize::new(config.maximum_context() + 1).unwrap();
    assert!(DraftPolicy::default_for(&config, invalid).is_err());
}

#[test]
fn default_policy_caps_published_checkpoint_width_at_eight() {
    let config = DraftConfig::from_json(include_bytes!(
        "../../../../../../research/model_configs/qwen3-8b-dflash-config.json"
    ))
    .unwrap();
    let policy = DraftPolicy::default_for(&config, NonZeroUsize::new(8192).unwrap()).unwrap();
    assert_eq!(policy.block_rows().get(), 8);
    assert_eq!(policy.feature_chunk().get(), 8);
    assert_eq!(policy.context().get(), 8192);
}

#[test]
fn feature_capacity_includes_a_bounded_protected_tail() {
    let policy = make_policy(32, 6, 4);
    assert_eq!(
        policy
            .feature_capacity(DraftAttention::Full { causal: false })
            .unwrap(),
        32
    );
    for (window, expected) in [(1, 6), (2, 7), (4, 9), (40, 32)] {
        assert_eq!(policy.feature_capacity(sliding(window)).unwrap(), expected);
    }
    let block_dominates = make_policy(32, 2, 4);
    assert_eq!(block_dominates.feature_capacity(sliding(4)).unwrap(), 7);
}

#[test]
fn ring_append_never_overwrites_retained_prefix() {
    let policy = make_policy(32, 6, 4);
    for window in [1, 2, 4, 40] {
        check_disjoint_prefix(policy, sliding(window));
    }
}

fn check_disjoint_prefix(policy: DraftPolicy, mode: DraftAttention) {
    let capacity = policy.feature_capacity(mode).unwrap();
    for position in 0..policy.context().get() {
        let kept = mode.retained(position);
        let retained = (position - kept..position)
            .map(|row| row % capacity)
            .collect::<std::collections::BTreeSet<_>>();
        let end = policy
            .context()
            .get()
            .min(position + policy.candidate_rows());
        for row in position..end {
            assert!(!retained.contains(&(row % capacity)));
        }
    }
}

#[test]
fn memory_plan_counts_physical_feature_capacity_separately_from_candidates() {
    let fixture = fixtures::fixture("mixed");
    let config = fixtures::config(&fixture);
    let policy = make_policy(32, 6, 4);
    let plan = DraftMemoryPlan::new(&config, policy).unwrap();
    let dims = config.dimensions();
    let row_bytes = 2 * dims.kv_heads * dims.head_dim * 4;
    let capacities = config
        .attention()
        .iter()
        .map(|mode| policy.feature_capacity(*mode).unwrap())
        .sum::<usize>();
    assert_eq!(plan.committed_features, capacities * row_bytes);
    assert_eq!(
        plan.candidate_features,
        dims.layers * policy.candidate_rows() * row_bytes
    );
}

#[test]
fn feature_capacity_rejects_overflow() {
    let policy = DraftPolicy {
        context: NonZeroUsize::new(usize::MAX).unwrap(),
        feature_chunk: NonZeroUsize::new(usize::MAX).unwrap(),
        block_rows: NonZeroUsize::new(1).unwrap(),
    };
    assert!(policy.feature_capacity(sliding(usize::MAX)).is_err());
}
