#[path = "pretrained_draft/fixture.rs"]
mod fixture;
#[path = "pretrained_draft/loader.rs"]
mod loader;
#[path = "pretrained_draft/state.rs"]
mod state;

use fixture::{assert_close, Fixture};
use leone::pretrained_draft::{DraftArchitecture, DraftConfig, DraftWeights};
use leone::{correction_residual, Distribution, Sampler, SamplerRng};

#[test]
fn draft_blocks_match_executed_upstream_oracles() {
    for kind in ["dflash_full", "dflash_mixed", "dflash2"] {
        let fixture = Fixture::read(kind);
        let model = fixture.model();
        let mut cache = model.cache(fixture::nonzero(128)).unwrap();
        for call in &fixture.calls {
            let features = call.features(model.config());
            assert_close(features.values(), &call.target_features.values);
            let round = model
                .forward(&cache, &features, fixture.input(call, model.config()))
                .unwrap();
            assert_eq!(cache.position(), call.start);
            assert_close(round.projected_context(), &call.projected_context.values);
            assert_close(round.hidden(), &call.hidden.values);
            assert_close(round.logits(), &call.logits.values);
            fixture::assert_cache(round.staged_cache(), &call.committed_cache);
            fixture::assert_masks(model.config(), call);
            fixture::assert_proposals(&model, &round, call);
            cache.commit(round).unwrap();
            fixture::assert_cache(&cache, &call.committed_cache);
        }
    }
}

#[test]
fn published_checkpoints_match_the_exact_tensor_contract() {
    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "../../../research/model_configs/dflash-checkpoint-headers.json"
    ))
    .unwrap();
    for (name, checkpoint) in manifest["checkpoints"].as_object().unwrap() {
        let config = DraftConfig::from_json(fixture::published_config(name)).unwrap();
        let expected = DraftWeights::expected_shapes(&config);
        let tensors = checkpoint["tensors"].as_object().unwrap();
        assert_eq!(tensors.len(), expected.len());
        for (name, shape) in expected {
            assert_eq!(
                serde_json::to_value(shape).unwrap(),
                tensors[&name]["shape"]
            );
        }
        assert!(!tensors.contains_key("embed_tokens.weight"));
        assert!(!tensors.contains_key("lm_head.weight"));
    }
}

#[test]
fn original_dflash_and_dflash2_have_distinct_mask_semantics() {
    let original = DraftConfig::from_json(fixture::published_config("qwen3.5-9b-dflash")).unwrap();
    let second = DraftConfig::from_json(fixture::published_config("qwen3.8-27b-dflash2")).unwrap();
    assert_eq!(original.architecture(), DraftArchitecture::DFlash);
    assert!(!original.attention()[0].visible(8, 9));
    assert!(original.attention()[5].visible(8, 9));
    assert!(second.attention()[0].visible(8, 9));
    assert!(!second.attention()[0].visible(2048, 0));
    assert!(second.attention()[0].visible(2048, 1));
}

#[test]
fn learned_selector_records_the_distribution_that_samples_each_token() {
    let fixture = Fixture::read("dflash2");
    let model = fixture.model();
    let cache = model.cache(fixture::nonzero(128)).unwrap();
    let call = &fixture.calls[0];
    let round = model
        .forward(
            &cache,
            &call.features(model.config()),
            fixture.input(call, model.config()),
        )
        .unwrap();
    let sampler = Sampler::temperature(0.8);
    let rng = SamplerRng::new(3508);
    let proposal = model.propose(&round, &sampler, rng).unwrap();
    let mut predecessor = call.token_ids[0];
    for (index, (&token, q)) in proposal
        .tokens
        .iter()
        .zip(&proposal.distributions)
        .enumerate()
    {
        assert_eq!(
            *q,
            model
                .proposal_distribution(&round, index, predecessor, &sampler)
                .unwrap()
        );
        assert_eq!(
            token,
            leone::select_draft(q, rng, (round.staged_cache().position() + index + 1) as u64)
                .unwrap()
        );
        assert_eq!(
            q.probabilities()
                .iter()
                .filter(|value| **value > 0.0)
                .count(),
            5
        );
        assert!((q.probabilities().iter().sum::<f64>() - 1.0).abs() < 2e-15);
        assert_distribution_preservation(q);
        predecessor = token;
    }
}

fn assert_distribution_preservation(q: &Distribution) {
    let raw = (0..q.len())
        .map(|index| ((index as f64 * 0.71).cos() / 0.9).exp())
        .collect::<Vec<_>>();
    let p = Distribution::from_probabilities(raw).unwrap();
    let residual = correction_residual(&p, q).unwrap();
    let rejected = p
        .probabilities()
        .iter()
        .zip(q.probabilities())
        .map(|(p, q)| (q - p).max(0.0))
        .sum::<f64>();
    let residual_mass = p
        .probabilities()
        .iter()
        .zip(q.probabilities())
        .map(|(p, q)| (p - q).max(0.0))
        .sum::<f64>();
    for ((&p, &q), &residual) in p
        .probabilities()
        .iter()
        .zip(q.probabilities())
        .zip(residual.probabilities())
    {
        let oracle = (p - q).max(0.0) / residual_mass;
        assert!((residual - oracle).abs() < 2e-15);
        let emitted = p.min(q) + rejected * residual;
        assert!((emitted - p).abs() < 2e-15);
    }
}

#[test]
fn oracle_artifacts_match_their_generated_manifest() {
    use sha2::{Digest, Sha256};
    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "../../../research/oracle/fixtures/dflash-manifest.json"
    ))
    .unwrap();
    assert_eq!(manifest["status"], "executed");
    assert_eq!(manifest["quality"], "unverified");
    for entry in manifest["fixtures"].as_array().unwrap() {
        let name = entry["file"].as_str().unwrap().trim_end_matches(".json");
        let bytes = fixture::fixture_bytes(name);
        assert_eq!(format!("{:x}", Sha256::digest(bytes)), entry["sha256"]);
        assert_eq!(bytes.len(), entry["bytes"].as_u64().unwrap() as usize);
    }
}

#[test]
fn feature_ingestion_evidence_matches_the_pinned_sources_and_fixtures() {
    use sha2::{Digest, Sha256};
    let evidence: serde_json::Value = serde_json::from_str(include_str!(
        "../../../research/oracle/fixtures/dflash-feature-ingest.json"
    ))
    .unwrap();
    assert_eq!(evidence["status"], "passed");
    assert_eq!(evidence["quality"], "unverified");
    let manifest = include_bytes!("../../../research/oracle/fixtures/dflash-manifest.json");
    assert_eq!(
        format!("{:x}", Sha256::digest(manifest)),
        evidence["source_manifest_sha256"]
    );
    let script = include_bytes!("../../../research/oracle/test_dflash_feature_ingest.py");
    assert_eq!(
        format!("{:x}", Sha256::digest(script)),
        evidence["scripts"]["test_dflash_feature_ingest.py"]
    );
    for case in evidence["cases"].as_array().unwrap() {
        let name = case["fixture"].as_str().unwrap().trim_end_matches(".json");
        assert_eq!(
            format!("{:x}", Sha256::digest(fixture::fixture_bytes(name))),
            case["sha256"]
        );
    }
}
