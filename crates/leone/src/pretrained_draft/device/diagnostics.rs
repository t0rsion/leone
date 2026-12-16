use super::features::{FeatureBatch, FeatureKv, FeatureRows};
#[cfg(test)]
use super::fixtures::config;
use super::fixtures::{fixture, raw};
use super::forward::{BlockInput, BlockScratch};
#[cfg(test)]
use super::memory::DraftPolicy;
use super::prepared::PreparedDraft;
#[cfg(test)]
use crate::backend::DraftExecutionSpec;
use crate::backend::{
    DenseMatrix, DenseProjection, DraftKvRange, DraftKvSpan, F32RowCopy, FeatureKvView,
};
#[cfg(test)]
use crate::CpuBackend;
use crate::{Backend, BufferLayout, HostStaging};
use serde_json::Value;

/// Selects one frozen draft source execution.
#[derive(Debug, Clone, Copy)]
pub enum FrozenDraftFixture {
    Full,
    Mixed,
    Second,
}

impl FrozenDraftFixture {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Mixed => "mixed",
            Self::Second => "second",
        }
    }
}

/// Asserts the fixed source fixture on one backend without creating a target pairing.
///
/// This diagnostic uses synthetic BF16 tensors and makes no pretrained quality claim.
pub fn assert_frozen_dflash<B: Backend>(backend: &mut B, fixture: FrozenDraftFixture) {
    check_blocks(backend, fixture);
}

fn values(tensor: &Value) -> Vec<f32> {
    tensor["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap() as f32)
        .collect()
}

fn integer(value: &Value) -> usize {
    value.as_u64().unwrap() as usize
}

fn upload<B: Backend>(backend: &mut B, values: &[f32]) -> B::Buffer {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    backend
        .upload(BufferLayout::f32(values.len()).unwrap(), &bytes)
        .unwrap()
}

fn read<B: Backend>(backend: &mut B, buffer: &B::Buffer, elements: usize) -> Vec<f32> {
    let mut values = vec![0.0; elements];
    backend.read_f32(buffer, &mut values).unwrap();
    values
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 4e-5 + 4e-5 * expected.abs(),
            "element {index}: {actual} differs from {expected}"
        );
    }
}

struct Cache<T> {
    kv: FeatureKv<T>,
    rows: usize,
    end: usize,
}

impl<T> Cache<T> {
    fn view(&self) -> FeatureKvView<'_, T> {
        FeatureKvView::Contiguous(DraftKvSpan::new(
            &self.kv.keys,
            &self.kv.values,
            DraftKvRange::new(self.end - self.rows, self.rows, 0, self.rows).unwrap(),
        ))
    }
}

#[test]
fn dflash_device_blocks_match_frozen_bf16_source_execution() {
    for kind in [FrozenDraftFixture::Full, FrozenDraftFixture::Mixed] {
        check_blocks(&mut CpuBackend::default(), kind);
    }
}

#[test]
fn dflash2_device_blocks_and_selector_match_frozen_bf16_source_execution() {
    check_blocks(&mut CpuBackend::default(), FrozenDraftFixture::Second);
}

#[test]
fn draft_allocations_match_admitted_activations_and_candidate_features() {
    use super::memory::DraftMemoryPlan;
    use std::num::NonZeroUsize;
    for kind in ["full", "mixed", "second"] {
        let fixture = fixture(kind);
        let config = config(&fixture);
        let policy = DraftPolicy::new(
            &config,
            NonZeroUsize::new(128).unwrap(),
            NonZeroUsize::new(6).unwrap(),
            NonZeroUsize::new(4).unwrap(),
        )
        .unwrap();
        let memory = DraftMemoryPlan::new(&config, policy).unwrap();
        let mut backend = CpuBackend::default();
        let staging = HostStaging::unlimited();
        let spec =
            DraftExecutionSpec::new(config.dimensions().head_dim, config.theta, 6, 128).unwrap();
        let plan = backend.prepare_draft_execution(spec).unwrap();
        assert_eq!(backend.memory_accounting().live_bytes, memory.rotary as u64);
        let before = backend.memory_accounting().live_bytes;
        let features = FeatureBatch::new(
            &mut backend,
            &config,
            policy,
            super::features::FeatureBatchSpec {
                start: 0,
                rows: 6,
                identity: super::fixtures::identity(&fixture),
            },
            &plan,
            &staging,
        )
        .unwrap();
        let block = BlockScratch::new(&mut backend, &config, policy, 4, &plan).unwrap();
        let selector = dflash2::allocate_selector(&mut backend, &config, 4, &plan);
        assert_eq!(
            backend.memory_accounting().live_bytes - before,
            (memory.activations + memory.candidate_features) as u64
        );
        drop((features, block, selector));
        assert_eq!(backend.memory_accounting().live_bytes, before);
        assert_eq!(staging.snapshot().live_bytes, 0);
    }
}

fn check_blocks<B: Backend>(backend: &mut B, kind: FrozenDraftFixture) {
    let fixture = fixture(kind.name());
    let staging = HostStaging::unlimited();
    let draft = PreparedDraft::fixture(backend, kind, &staging);
    let config = draft.config();
    let dims = config.dimensions();
    let mut previous = Vec::<Cache<B::Buffer>>::new();
    for (call_index, call) in fixture["calls"].as_array().unwrap().iter().enumerate() {
        let rows = integer(&call["context_count"]);
        let start = integer(&call["start"]);
        let mut features = draft
            .prepare_features(backend, start, rows, &staging)
            .unwrap();
        capture(backend, &draft, &mut features, call);
        let feature_allocations = backend.memory_accounting().allocations;
        let features = draft.project_features(backend, features).unwrap();
        assert_eq!(features.identity(), draft.feature_identity());
        assert_eq!(backend.memory_accounting().allocations, feature_allocations);
        assert_close(
            &read(
                backend,
                features.diagnostic_projected_context(),
                rows * dims.hidden,
            ),
            &values(&call["projected_context"]),
        );
        assert_eq!(backend.memory_accounting().allocations, feature_allocations);
        assert!(features.layer_prefix(0, rows + 1).is_err());
        assert!(features.layer_prefix(features.layer_count(), 1).is_err());
        previous = publish_features(backend, config, &previous, &features);
        check_cache(backend, &previous, call);
        let embeddings = embeddings(backend, &fixture, call, dims.hidden);
        let views = previous.iter().map(Cache::view).collect::<Vec<_>>();
        let mut block = draft
            .allocate_block(backend, integer(&call["block_size"]))
            .unwrap();
        let block_allocations = backend.memory_accounting().allocations;
        draft
            .forward_hidden(
                backend,
                &mut block,
                BlockInput {
                    embeddings: &embeddings,
                    features: &views,
                    start: start + rows,
                },
            )
            .unwrap();
        assert_eq!(backend.memory_accounting().allocations, block_allocations);
        check_output(backend, &fixture, call, draft.fixture_plan(), &mut block);
        dflash2::check_selector(backend, &draft, &block, call_index);
        check_cache(backend, &previous, call);
    }
}

fn capture<B: Backend>(
    backend: &mut B,
    draft: &PreparedDraft<B>,
    features: &mut FeatureBatch<B::Buffer>,
    call: &Value,
) {
    for &layer in draft.config().feature_layers() {
        let output = upload(backend, &values(&call["target_hidden_states"][layer + 1]));
        draft
            .capture(features)
            .capture(backend, layer, &output)
            .unwrap();
    }
    assert_close(
        &read(
            backend,
            &features.raw,
            values(&call["target_features"]).len(),
        ),
        &values(&call["target_features"]),
    );
}

fn publish_features<B: Backend>(
    backend: &mut B,
    config: &crate::pretrained_draft::DraftConfig,
    previous: &[Cache<B::Buffer>],
    features: &FeatureRows<B::Buffer>,
) -> Vec<Cache<B::Buffer>> {
    let width = config.dimensions().kv_heads * config.dimensions().head_dim;
    (0..features.layer_count())
        .map(|index| {
            let layer = features.layer_prefix(index, features.rows()).unwrap();
            let end = features.start() + features.rows();
            let rows = config.attention()[index].retained(end);
            let old = previous.get(index);
            let keys = append(
                backend,
                old.map(|cache| &cache.kv.keys),
                old.map_or(0, |cache| cache.rows),
                layer.keys(),
                features.rows(),
                rows,
                width,
            );
            let values = append(
                backend,
                old.map(|cache| &cache.kv.values),
                old.map_or(0, |cache| cache.rows),
                layer.values(),
                features.rows(),
                rows,
                width,
            );
            Cache {
                kv: FeatureKv { keys, values },
                rows,
                end,
            }
        })
        .collect()
}

fn append<B: Backend>(
    backend: &mut B,
    old: Option<&B::Buffer>,
    old_rows: usize,
    fresh: &B::Buffer,
    fresh_rows: usize,
    rows: usize,
    width: usize,
) -> B::Buffer {
    let mut output = backend
        .allocate(BufferLayout::f32(rows * width).unwrap())
        .unwrap();
    let skip = old_rows + fresh_rows - rows;
    let kept_old = old_rows.saturating_sub(skip);
    if kept_old > 0 {
        backend
            .copy_f32_rows(
                old.unwrap(),
                &mut output,
                F32RowCopy::new(kept_old, width, skip * width, width, 0, width).unwrap(),
            )
            .unwrap();
    }
    let fresh_skip = skip.saturating_sub(old_rows);
    backend
        .copy_f32_rows(
            fresh,
            &mut output,
            F32RowCopy::new(
                fresh_rows - fresh_skip,
                width,
                fresh_skip * width,
                width,
                kept_old * width,
                width,
            )
            .unwrap(),
        )
        .unwrap();
    output
}

fn check_cache<B: Backend>(backend: &mut B, cache: &[Cache<B::Buffer>], call: &Value) {
    for (index, layer) in cache.iter().enumerate() {
        for (name, buffer) in [("keys", &layer.kv.keys), ("values", &layer.kv.values)] {
            let expected = token_major(&call["committed_cache"][index][name]);
            assert_close(&read(backend, buffer, expected.len()), &expected);
        }
    }
}

fn token_major(tensor: &Value) -> Vec<f32> {
    let source = values(tensor);
    let heads = integer(&tensor["shape"][1]);
    let rows = integer(&tensor["shape"][2]);
    let width = integer(&tensor["shape"][3]);
    let mut output = Vec::new();
    for row in 0..rows {
        for head in 0..heads {
            let start = (head * rows + row) * width;
            output.extend_from_slice(&source[start..start + width]);
        }
    }
    output
}

fn embeddings<B: Backend>(
    backend: &mut B,
    fixture: &Value,
    call: &Value,
    hidden: usize,
) -> B::Buffer {
    let table = values(&fixture["target_embedding"]);
    let mut output = Vec::new();
    for token in call["token_ids"].as_array().unwrap() {
        let start = integer(token) * hidden;
        output.extend_from_slice(&table[start..start + hidden]);
    }
    upload(backend, &output)
}

fn check_output<B: Backend>(
    backend: &mut B,
    fixture: &Value,
    call: &Value,
    plan: &crate::backend::DraftExecutionPlan<B::Buffer>,
    block: &mut BlockScratch<B::Buffer>,
) {
    let hidden = values(&call["hidden"]);
    assert_close(&read(backend, &block.normalized, hidden.len()), &hidden);
    let shape = &fixture["target_output_head"]["shape"];
    let matrix = DenseMatrix::bf16(integer(&shape[0]), integer(&shape[1])).unwrap();
    let head = backend
        .upload(matrix.layout(), &raw(&fixture["target_output_head"]))
        .unwrap();
    backend
        .dense_project(
            plan,
            &head,
            &block.normalized,
            &mut block.logits,
            DenseProjection::new(matrix, integer(&call["block_size"])).unwrap(),
        )
        .unwrap();
    let logits = values(&call["logits"]);
    assert_close(&read(backend, &block.logits, logits.len()), &logits);
}
mod dflash2;
