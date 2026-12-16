use super::fixture::{self, Fixture};
use leone::pretrained_draft::reference::{TargetFeatures, TargetLayerOutput};
use leone::pretrained_draft::{DraftConfig, DraftError};
use serde_json::json;

#[test]
fn stale_and_cross_sequence_rounds_preserve_the_committed_cache() {
    let fixture = Fixture::read("dflash2");
    let model = fixture.model();
    let call = &fixture.calls[0];
    let features = call.features(model.config());
    let mut cache = model.cache(fixture::nonzero(128)).unwrap();
    let first = model
        .forward(&cache, &features, fixture.input(call, model.config()))
        .unwrap();
    let stale = model
        .forward(&cache, &features, fixture.input(call, model.config()))
        .unwrap();
    cache.commit(first).unwrap();
    assert!(matches!(
        cache.commit(stale),
        Err(DraftError::CacheIdentity)
    ));
    fixture::assert_cache(&cache, &call.committed_cache);
    let mut other = model.cache(fixture::nonzero(128)).unwrap();
    let round = model
        .forward(&other, &features, fixture.input(call, model.config()))
        .unwrap();
    let mut destination = model.cache(fixture::nonzero(128)).unwrap();
    assert!(matches!(
        destination.commit(round),
        Err(DraftError::CacheIdentity)
    ));
    assert_eq!(destination.position(), 0);
    let round = model
        .forward(&other, &features, fixture.input(call, model.config()))
        .unwrap();
    other.commit(round).unwrap();
}

#[test]
fn cancellation_discards_staged_feature_kv() {
    let fixture = Fixture::read("dflash_mixed");
    let model = fixture.model();
    let call = &fixture.calls[0];
    let cache = model.cache(fixture::nonzero(128)).unwrap();
    let round = model
        .forward(
            &cache,
            &call.features(model.config()),
            fixture.input(call, model.config()),
        )
        .unwrap();
    drop(round);
    assert_eq!(cache.position(), 0);
    assert!(cache.layer(0).unwrap().1.is_empty());
}

#[test]
fn another_models_cache_is_rejected_before_execution() {
    let fixture = Fixture::read("dflash_full");
    let model = fixture.model();
    let other = fixture.model();
    let call = &fixture.calls[0];
    let cache = other.cache(fixture::nonzero(128)).unwrap();
    assert!(matches!(
        model.forward(
            &cache,
            &call.features(model.config()),
            fixture.input(call, model.config())
        ),
        Err(DraftError::CacheIdentity)
    ));
}

#[test]
fn feature_capture_rejects_wrong_layers_and_position_overflow() {
    let fixture = Fixture::read("dflash2");
    let config = fixture.config();
    let call = &fixture.calls[0];
    let captures = config
        .feature_layers()
        .iter()
        .map(|&layer| TargetLayerOutput {
            layer_id: layer + 1,
            values: &call.target_hidden_states[layer + 1].values,
        })
        .collect::<Vec<_>>();
    assert!(TargetFeatures::capture(&config, 0, fixture::nonzero(6), &captures).is_err());
    assert!(matches!(
        TargetFeatures::capture(&config, usize::MAX, fixture::nonzero(1), &captures),
        Err(DraftError::Overflow)
    ));
}

#[test]
fn position_and_block_bounds_leave_the_cache_unchanged() {
    let fixture = Fixture::read("dflash2");
    let model = fixture.model();
    let call = &fixture.calls[0];
    let cache = model.cache(fixture::nonzero(9)).unwrap();
    assert!(matches!(
        model.forward(
            &cache,
            &call.features(model.config()),
            fixture.input(call, model.config())
        ),
        Err(DraftError::ContextCapacity)
    ));
    assert_eq!(cache.position(), 0);
    let mut input = fixture.input(call, model.config());
    input.block_size = fixture::nonzero(5);
    assert!(model
        .forward(&cache, &call.features(model.config()), input)
        .is_err());
}

#[test]
fn configuration_rejects_unsupported_architectures_and_numerics() {
    let fixture = Fixture::read("dflash2");
    let changes = [
        ("architectures", json!(["Qwen3ForCausalLM"])),
        ("head_dim", json!(3)),
        ("num_key_value_heads", json!(3)),
        ("attention_bias", json!(true)),
        ("hidden_size", json!(usize::MAX)),
        ("sliding_window", json!(1)),
        ("rms_norm_eps", json!(0.0)),
        ("rope_scaling", json!({"rope_type": "yarn"})),
        (
            "rope_parameters",
            json!({"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5}),
        ),
        ("output_multiplier", json!(2.0)),
    ];
    for (field, value) in changes {
        let mut config = fixture.config.clone();
        config[field] = value;
        assert!(
            DraftConfig::from_json(&serde_json::to_vec(&config).unwrap()).is_err(),
            "field {field}"
        );
    }
}
