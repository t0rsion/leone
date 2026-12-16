use leone::pretrained_draft::reference::{
    CpuDraftModel, DraftCache, DraftInput, DraftRound, SharedTargetWeights, TargetFeatures,
    TargetLayerOutput,
};
use leone::pretrained_draft::{DraftConfig, DraftTensor, DraftWeights};
use leone::{Sampler, SamplerRng};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

#[derive(Deserialize, Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

#[derive(Deserialize)]
pub struct Mask {
    pub shape: Vec<usize>,
    pub values: Vec<bool>,
}

#[derive(Deserialize)]
pub struct Attention {
    pub keys: Tensor,
    pub mask: Mask,
}

#[derive(Deserialize)]
pub struct Kv {
    pub position: usize,
    pub keys: Tensor,
    pub values: Tensor,
}

#[derive(Deserialize)]
pub struct Selector {
    pub temperature: f64,
    pub tokens: Vec<u32>,
    pub probabilities: Option<Tensor>,
}

#[derive(Deserialize)]
pub struct Call {
    pub start: usize,
    pub context_count: usize,
    pub block_size: usize,
    pub target_hidden_states: Vec<Tensor>,
    pub target_features: Tensor,
    pub token_ids: Vec<u32>,
    pub projected_context: Tensor,
    pub hidden: Tensor,
    pub logits: Tensor,
    pub attention: Vec<Attention>,
    pub committed_cache: Vec<Kv>,
    #[serde(default)]
    pub selector: Vec<Selector>,
    pub proposal_tokens: Option<Vec<u32>>,
    pub proposal_probabilities: Option<Tensor>,
}

impl Call {
    pub fn features(&self, config: &DraftConfig) -> TargetFeatures {
        let layers = config
            .feature_layers()
            .iter()
            .map(|&id| TargetLayerOutput {
                layer_id: id,
                values: &self.target_hidden_states[id + 1].values,
            })
            .collect::<Vec<_>>();
        TargetFeatures::capture(config, self.start, nonzero(self.context_count), &layers).unwrap()
    }
}

#[derive(Deserialize)]
pub struct Fixture {
    pub config: serde_json::Value,
    pub weights: BTreeMap<String, Tensor>,
    pub target_embedding: Tensor,
    pub target_output_head: Tensor,
    pub calls: Vec<Call>,
}

impl Fixture {
    pub fn read(kind: &str) -> Self {
        serde_json::from_slice(fixture_bytes(kind)).unwrap()
    }

    pub fn config(&self) -> DraftConfig {
        DraftConfig::from_json(&serde_json::to_vec(&self.config).unwrap()).unwrap()
    }

    pub fn tensors(&self) -> BTreeMap<String, DraftTensor> {
        self.weights
            .iter()
            .map(|(name, tensor)| {
                (
                    name.clone(),
                    DraftTensor {
                        shape: tensor.shape.clone(),
                        values: tensor.values.clone(),
                    },
                )
            })
            .collect()
    }

    pub fn model(&self) -> CpuDraftModel {
        let config = self.config();
        let weights = DraftWeights::from_tensors(&config, self.tensors()).unwrap();
        CpuDraftModel::new(config, weights).unwrap()
    }

    pub fn input<'a>(&'a self, call: &Call, config: &DraftConfig) -> DraftInput<'a> {
        DraftInput {
            target: SharedTargetWeights::new(
                config,
                &self.target_embedding.values,
                &self.target_output_head.values,
            )
            .unwrap(),
            anchor: call.token_ids[0],
            block_size: nonzero(call.block_size),
        }
    }
}

pub fn fixture_bytes(kind: &str) -> &'static [u8] {
    match kind {
        "dflash_full" => include_bytes!("../../../../research/oracle/fixtures/dflash_full.json"),
        "dflash_mixed" => include_bytes!("../../../../research/oracle/fixtures/dflash_mixed.json"),
        "dflash2" => include_bytes!("../../../../research/oracle/fixtures/dflash2.json"),
        _ => panic!("unknown draft fixture"),
    }
}

pub fn published_config(name: &str) -> &'static [u8] {
    match name {
        "qwen3-8b-dflash" => {
            include_bytes!("../../../../research/model_configs/qwen3-8b-dflash-config.json")
        }
        "qwen3.5-9b-dflash" => {
            include_bytes!("../../../../research/model_configs/qwen3.5-9b-dflash-config.json")
        }
        "qwen3.8-27b-dflash2" => {
            include_bytes!("../../../../research/model_configs/qwen3.8-27b-dflash2-config.json")
        }
        _ => panic!("unknown draft checkpoint"),
    }
}

pub fn nonzero(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

pub fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let error = (actual - expected).abs();
        assert!(
            error <= 4e-5 + 4e-5 * expected.abs(),
            "element {index}: {actual} differs from {expected}"
        );
    }
}

pub fn assert_cache(cache: &DraftCache, expected: &[Kv]) {
    for (index, layer) in expected.iter().enumerate() {
        assert_eq!(cache.position(), layer.position);
        let (start, keys, values) = cache.layer(index).unwrap();
        assert_eq!(start, layer.position - layer.keys.shape[2]);
        assert_close(keys, &token_major(&layer.keys));
        assert_close(values, &token_major(&layer.values));
    }
}

fn token_major(tensor: &Tensor) -> Vec<f32> {
    let (heads, tokens, head_dim) = (tensor.shape[1], tensor.shape[2], tensor.shape[3]);
    let mut output = Vec::with_capacity(tensor.values.len());
    for token in 0..tokens {
        for head in 0..heads {
            let start = (head * tokens + token) * head_dim;
            output.extend_from_slice(&tensor.values[start..start + head_dim]);
        }
    }
    output
}

pub fn assert_masks(config: &DraftConfig, call: &Call) {
    let query_start = call.start + call.context_count;
    for (mode, trace) in config.attention().iter().zip(&call.attention) {
        let key_rows = trace.keys.shape[2];
        let key_start = query_start + call.block_size - key_rows;
        assert_eq!(trace.mask.shape, [1, 1, call.block_size, key_rows]);
        for query in 0..call.block_size {
            for key in 0..key_rows {
                assert_eq!(
                    mode.visible(query_start + query, key_start + key),
                    trace.mask.values[query * key_rows + key]
                );
            }
        }
    }
}

pub fn assert_proposals(model: &CpuDraftModel, round: &DraftRound, call: &Call) {
    if let Some(tokens) = &call.proposal_tokens {
        assert_eq!(
            model
                .propose(round, &Sampler::greedy(), SamplerRng::new(0))
                .unwrap()
                .tokens,
            *tokens
        );
        let expected = &call.proposal_probabilities.as_ref().unwrap().values;
        let proposal = model
            .propose(round, &Sampler::temperature(0.8), SamplerRng::new(0))
            .unwrap();
        let actual = proposal
            .distributions
            .iter()
            .flat_map(|q| q.probabilities().iter().map(|p| *p as f32))
            .collect::<Vec<_>>();
        assert_close(&actual, expected);
    }
    for selector in &call.selector {
        assert_selector(model, round, call, selector);
    }
}

fn assert_selector(model: &CpuDraftModel, round: &DraftRound, call: &Call, expected: &Selector) {
    if expected.temperature == 0.0 {
        assert_eq!(
            model
                .propose(round, &Sampler::greedy(), SamplerRng::new(0))
                .unwrap()
                .tokens,
            expected.tokens
        );
        return;
    }
    let sampler = Sampler::temperature(expected.temperature);
    let mut predecessor = call.token_ids[0];
    let mut probabilities = Vec::new();
    for (index, &token) in expected.tokens.iter().enumerate() {
        let q = model
            .proposal_distribution(round, index, predecessor, &sampler)
            .unwrap();
        probabilities.extend(q.probabilities().iter().map(|value| *value as f32));
        predecessor = token;
    }
    assert_close(
        &probabilities,
        &expected.probabilities.as_ref().unwrap().values,
    );
}
