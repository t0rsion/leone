use super::*;
use crate::backend::{
    BlockAttentionInputs, BlockAttentionMask, BlockAttentionShape, DenseMatrix, DraftKvRange,
    DraftKvSpan, FeatureKvView,
};
use crate::{MemoryBudget, RopePairing, RopeShape};
use serde_json::Value;
use std::num::{NonZeroU64, NonZeroUsize};

#[path = "draft_ops/dflash2_tests.rs"]
mod dflash2;

const FULL: &str = include_str!("../../../../research/oracle/fixtures/dflash_full_bf16.json");
const MIXED: &str = include_str!("../../../../research/oracle/fixtures/dflash_mixed_bf16.json");
const SECOND: &str = include_str!("../../../../research/oracle/fixtures/dflash2_bf16.json");
const COMPONENTS: &str =
    include_str!("../../../../research/oracle/fixtures/dflash_bf16_components.json");
const ABSOLUTE: f32 = 4e-5;
const RELATIVE: f32 = 4e-5;

pub(in crate::cpu) fn buffer(backend: &mut CpuBackend, values: &[f32]) -> CpuBuffer {
    let mut result = backend
        .allocate(BufferLayout::f32(values.len()).unwrap())
        .unwrap();
    result.f32_mut().unwrap().copy_from_slice(values);
    result
}

pub(in crate::cpu) fn floats(tensor: &Value) -> Vec<f32> {
    tensor["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap() as f32)
        .collect()
}

pub(in crate::cpu) fn count(value: &Value) -> usize {
    value.as_u64().unwrap() as usize
}

fn hex(value: &Value) -> Vec<u8> {
    value
        .as_str()
        .unwrap()
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let bound = ABSOLUTE + RELATIVE * expected.abs();
        assert!(
            (actual - expected).abs() <= bound,
            "index={index} actual={actual} expected={expected} bound={bound}"
        );
    }
}

#[test]
fn bf16_projection_matches_pinned_source_traces() {
    for source in [FULL, MIXED, SECOND] {
        let fixture: Value = serde_json::from_str(source).unwrap();
        assert_eq!(
            fixture["tolerance"]["absolute"].as_f64().unwrap() as f32,
            ABSOLUTE
        );
        assert_eq!(
            fixture["tolerance"]["relative"].as_f64().unwrap() as f32,
            RELATIVE
        );
        for call in fixture["calls"].as_array().unwrap() {
            for trace in call["projections"].as_array().unwrap() {
                project_trace(&fixture, trace);
            }
        }
    }
}

fn project_trace(fixture: &Value, trace: &Value) {
    let mut backend = CpuBackend::new();
    let name = trace["weight"].as_str().unwrap();
    let weight = fixture["weights"].get(name).unwrap_or(&fixture[name]);
    let matrix = DenseMatrix::bf16(count(&weight["shape"][0]), count(&weight["shape"][1])).unwrap();
    let bytes = hex(&weight["bf16_le_hex"]);
    let weights = backend.upload(matrix.layout(), &bytes).unwrap();
    let values = floats(&trace["input"]);
    let shape = DenseProjection::new(matrix, values.len() / matrix.columns()).unwrap();
    let spec = DraftExecutionSpec::new(4, 10000.0, shape.batch_rows(), 128).unwrap();
    let plan = backend.prepare_draft_execution(spec).unwrap();
    let input = buffer(&mut backend, &values);
    let mut output = buffer(&mut backend, &vec![0.0; shape.output_layout().elements()]);
    let before = backend.memory_accounting();
    backend.fail_allocations_after(0);
    backend
        .dense_project(&plan, &weights, &input, &mut output, shape)
        .unwrap();
    close(output.f32().unwrap(), &floats(&trace["output"]));
    assert_eq!(backend.memory_accounting(), before);
    assert_eq!(backend.download_buffer(&weights).unwrap().bytes(), bytes);
}

#[test]
fn dense_projection_keeps_fp32_inputs_and_matches_fp64() {
    let mut backend = CpuBackend::new();
    let plan = backend
        .prepare_draft_execution(DraftExecutionSpec::new(4, 10000.0, 4, 128).unwrap())
        .unwrap();
    let matrix = DenseMatrix::bf16(3, 5).unwrap();
    let words: Vec<_> = (0..15)
        .map(|i| half::bf16::from_f32((i as f32 - 6.0) / 7.0).to_bits())
        .collect();
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    let weights = backend.upload(matrix.layout(), &bytes).unwrap();
    let values: Vec<_> = (0..20).map(|i| (i as f32 - 9.0) / 13.001).collect();
    let input = buffer(&mut backend, &values);
    let mut output = buffer(&mut backend, &[0.0; 12]);
    backend
        .dense_project(
            &plan,
            &weights,
            &input,
            &mut output,
            DenseProjection::new(matrix, 4).unwrap(),
        )
        .unwrap();
    let expected: Vec<_> = values
        .chunks_exact(5)
        .flat_map(|input| {
            words.chunks_exact(5).map(move |row| {
                row.iter()
                    .zip(input)
                    .map(|(weight, value)| {
                        f64::from(half::bf16::from_bits(*weight).to_f32()) * f64::from(*value)
                    })
                    .sum::<f64>() as f32
            })
        })
        .collect();
    close(output.f32().unwrap(), &expected);
    exact_input_precision(&mut backend);
}

fn exact_input_precision(backend: &mut CpuBackend) {
    let plan = backend
        .prepare_draft_execution(DraftExecutionSpec::new(4, 10000.0, 1, 128).unwrap())
        .unwrap();
    let matrix = DenseMatrix::bf16(1, 1).unwrap();
    let weights = backend
        .upload(matrix.layout(), &1.0_f32.to_bits().to_le_bytes()[2..])
        .unwrap();
    let input = buffer(backend, &[1.00375]);
    let mut output = buffer(backend, &[0.0]);
    backend
        .dense_project(
            &plan,
            &weights,
            &input,
            &mut output,
            DenseProjection::new(matrix, 1).unwrap(),
        )
        .unwrap();
    assert_eq!(output.f32().unwrap(), input.f32().unwrap());
}

fn token_major(tensor: &Value) -> Vec<f32> {
    let values = floats(tensor);
    let heads = count(&tensor["shape"][1]);
    let rows = count(&tensor["shape"][2]);
    let width = count(&tensor["shape"][3]);
    let mut output = vec![0.0; values.len()];
    for row in 0..rows {
        for head in 0..heads {
            let source = (head * rows + row) * width;
            let destination = (row * heads + head) * width;
            output[destination..destination + width]
                .copy_from_slice(&values[source..source + width]);
        }
    }
    output
}

fn component_mask(component: &Value) -> BlockAttentionMask {
    let causal = component["causal"].as_bool().unwrap();
    match component["window"].as_u64() {
        Some(window) => BlockAttentionMask::Sliding {
            causal,
            window: NonZeroUsize::new(window as usize).unwrap(),
        },
        None => BlockAttentionMask::Full { causal },
    }
}

#[test]
fn block_attention_matches_source_masks_and_fp64_in_both_physical_layouts() {
    let fixture: Value = serde_json::from_str(COMPONENTS).unwrap();
    for component in fixture["attention"].as_array().unwrap() {
        for wrapped in [false, true] {
            attention_component(component, wrapped);
        }
    }
}

fn attention_component(component: &Value, wrapped: bool) {
    let query_values = token_major(&component["query"]);
    let keys = token_major(&component["keys"]);
    let values = token_major(&component["values"]);
    let shape = BlockAttentionShape::new(
        count(&component["query"]["shape"][1]),
        count(&component["keys"]["shape"][1]),
        count(&component["query"]["shape"][3]),
        count(&component["query_start"]),
        count(&component["query"]["shape"][2]),
        component_mask(component),
    )
    .unwrap();
    let mut backend = CpuBackend::new();
    let plan = backend
        .prepare_draft_execution(
            DraftExecutionSpec::new(shape.head_dim(), 10000.0, shape.rows(), 128).unwrap(),
        )
        .unwrap();
    let query = buffer(&mut backend, &query_values);
    let feature_elements = shape.query_start() * shape.kv_width();
    let noise_keys = buffer(&mut backend, &keys[feature_elements..]);
    let noise_values = buffer(&mut backend, &values[feature_elements..]);
    let feature_keys = feature_buffer(&mut backend, &keys[..feature_elements], shape, wrapped);
    let feature_values = feature_buffer(&mut backend, &values[..feature_elements], shape, wrapped);
    let features = feature_view(&feature_keys, &feature_values, shape, wrapped);
    let mut output = buffer(&mut backend, &vec![0.0; query_values.len()]);
    let before = backend.memory_accounting();
    backend.fail_allocations_after(0);
    backend
        .block_attention(
            &plan,
            BlockAttentionInputs {
                query: &query,
                features,
                noise_keys: &noise_keys,
                noise_values: &noise_values,
            },
            &mut output,
            shape,
        )
        .unwrap();
    close(output.f32().unwrap(), &floats(&component["output"]));
    close(
        output.f32().unwrap(),
        &attention_oracle(&query_values, &keys, &values, shape),
    );
    assert_eq!(backend.memory_accounting(), before);
}

fn feature_buffer(
    backend: &mut CpuBackend,
    values: &[f32],
    shape: BlockAttentionShape,
    wrapped: bool,
) -> CpuBuffer {
    let mut values = values.to_vec();
    if wrapped {
        values.rotate_left(3 * shape.kv_width());
    }
    buffer(backend, &values)
}

fn feature_view<'a>(
    keys: &'a CpuBuffer,
    values: &'a CpuBuffer,
    shape: BlockAttentionShape,
    wrapped: bool,
) -> FeatureKvView<'a, CpuBuffer> {
    let count = shape.query_start();
    if wrapped {
        let first = DraftKvSpan::new(
            keys,
            values,
            DraftKvRange::new(0, 3, count - 3, count).unwrap(),
        );
        let second = DraftKvSpan::new(
            keys,
            values,
            DraftKvRange::new(3, count - 3, 0, count).unwrap(),
        );
        FeatureKvView::Wrapped { first, second }
    } else {
        FeatureKvView::Contiguous(DraftKvSpan::new(
            keys,
            values,
            DraftKvRange::new(0, count, 0, count).unwrap(),
        ))
    }
}

fn attention_oracle(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    shape: BlockAttentionShape,
) -> Vec<f32> {
    query
        .chunks_exact(shape.head_dim())
        .enumerate()
        .flat_map(|(index, query)| {
            let position = shape.query_start() + index / shape.query_heads();
            let offset = (index % shape.query_heads()) / (shape.query_heads() / shape.kv_heads())
                * shape.head_dim();
            oracle_head(query, keys, values, position, offset, shape)
        })
        .collect()
}

fn oracle_visible(mask: BlockAttentionMask, query: usize, key: usize) -> bool {
    let (causal, radius) = match mask {
        BlockAttentionMask::Full { causal } => (causal, usize::MAX),
        BlockAttentionMask::Sliding { causal, window } => (causal, window.get()),
    };
    if causal && key > query {
        return false;
    }
    (query as i128 - key as i128).unsigned_abs() < radius as u128
}

fn oracle_head(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    position: usize,
    offset: usize,
    shape: BlockAttentionShape,
) -> Vec<f32> {
    let scores: Vec<_> = keys
        .chunks_exact(shape.kv_width())
        .enumerate()
        .map(|(key_position, key)| {
            if !oracle_visible(shape.mask(), position, key_position) {
                return f64::NEG_INFINITY;
            }
            query
                .iter()
                .zip(&key[offset..offset + query.len()])
                .map(|(q, k)| f64::from(*q) * f64::from(*k))
                .sum::<f64>()
                / (query.len() as f64).sqrt()
        })
        .collect();
    let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<_> = scores.iter().map(|score| (score - maximum).exp()).collect();
    let mass: f64 = weights.iter().sum();
    (0..query.len())
        .map(|column| {
            values
                .chunks_exact(shape.kv_width())
                .zip(&weights)
                .map(|(value, weight)| f64::from(value[offset + column]) * weight / mass)
                .sum::<f64>() as f32
        })
        .collect()
}

#[test]
fn draft_rotary_matches_pinned_head128_components() {
    let fixture: Value = serde_json::from_str(COMPONENTS).unwrap();
    for component in fixture["rotary"].as_array().unwrap() {
        for (input, expected) in [("query", "rotated_query"), ("key", "rotated_key")] {
            rotary_component(component, input, expected);
        }
    }
}

fn rotary_component(component: &Value, input: &str, expected: &str) {
    let mut backend = CpuBackend::new();
    let spec = DraftExecutionSpec::new(
        count(&component["head_dim"]),
        component["theta"].as_f64().unwrap() as f32,
        11,
        262144,
    )
    .unwrap();
    let plan = backend.prepare_draft_execution(spec).unwrap();
    let mut values = buffer(&mut backend, &token_major(&component[input]));
    let batch = DraftRotaryBatch::new(
        spec,
        count(&component["rows"]),
        count(&component[input]["shape"][1]),
        count(&component["start"]),
    )
    .unwrap();
    let before = backend.memory_accounting();
    backend.fail_allocations_after(0);
    backend.draft_rope(&mut values, &plan, batch).unwrap();
    close(values.f32().unwrap(), &token_major(&component[expected]));
    assert_eq!(backend.memory_accounting(), before);
}

fn small_spec() -> DraftExecutionSpec {
    DraftExecutionSpec::new(4, 10000.0, 4, 32).unwrap()
}

#[test]
fn execution_preparation_charges_and_releases_both_buffers() {
    let mut backend = CpuBackend::new();
    let spec = small_spec();
    let plan = backend.prepare_draft_execution(spec).unwrap();
    let accounting = backend.memory_accounting();
    assert_eq!(accounting.class(MemoryClass::ModelWeight).live_bytes, 8);
    assert_eq!(accounting.class(MemoryClass::BackendScratch).live_bytes, 4);
    assert_eq!(accounting.live_allocations, 2);
    drop(plan);
    let accounting = backend.memory_accounting();
    assert_eq!(accounting.live_bytes, 0);
    assert_eq!(accounting.reserved_bytes, 0);
}

#[test]
fn failed_second_preparation_allocation_releases_frequencies() {
    for fail_after in [0, 1] {
        let mut backend = CpuBackend::new();
        backend.fail_allocations_after(fail_after);
        assert!(backend.prepare_draft_execution(small_spec()).is_err());
        let accounting = backend.memory_accounting();
        assert_eq!(accounting.live_bytes, 0);
        assert_eq!(accounting.reserved_bytes, 0);
    }
    let mut backend = CpuBackend::new();
    backend
        .set_memory_budget(MemoryBudget::Bytes(NonZeroU64::new(8).unwrap()))
        .unwrap();
    assert!(backend.prepare_draft_execution(small_spec()).is_err());
    assert_eq!(backend.memory_accounting().live_bytes, 0);
}

#[test]
fn foreign_execution_plan_rejects_all_arithmetic_before_writes() {
    let mut owner = CpuBackend::new();
    let plan = owner.prepare_draft_execution(small_spec()).unwrap();
    let mut backend = CpuBackend::new();
    let matrix = DenseMatrix::bf16(1, 4).unwrap();
    let weights = backend.upload(matrix.layout(), &[0; 8]).unwrap();
    let mut query = buffer(&mut backend, &[1.0; 4]);
    let mut projected = buffer(&mut backend, &[17.0]);
    assert!(backend
        .dense_project(
            &plan,
            &weights,
            &query,
            &mut projected,
            DenseProjection::new(matrix, 1).unwrap()
        )
        .is_err());
    assert_eq!(projected.f32().unwrap(), [17.0]);
    assert!(backend
        .draft_rope(
            &mut query,
            &plan,
            DraftRotaryBatch::new(small_spec(), 1, 1, 1).unwrap()
        )
        .is_err());
    assert_eq!(query.f32().unwrap(), [1.0; 4]);
    let mut output = buffer(&mut backend, &[19.0; 4]);
    let shape =
        BlockAttentionShape::new(1, 1, 4, 0, 1, BlockAttentionMask::Full { causal: true }).unwrap();
    assert!(backend
        .block_attention(
            &plan,
            BlockAttentionInputs {
                query: &query,
                features: FeatureKvView::Empty,
                noise_keys: &query,
                noise_values: &query
            },
            &mut output,
            shape
        )
        .is_err());
    assert_eq!(output.f32().unwrap(), [19.0; 4]);
}

#[test]
fn rotary_rejects_wrong_specification_and_storage_before_writes() {
    let mut backend = CpuBackend::new();
    let spec = small_spec();
    let plan = backend.prepare_draft_execution(spec).unwrap();
    let mut values = buffer(&mut backend, &[1.0; 4]);
    let wrong = DraftExecutionSpec::new(4, 1000000.0, 4, 32).unwrap();
    assert!(backend
        .draft_rope(
            &mut values,
            &plan,
            DraftRotaryBatch::new(wrong, 1, 1, 1).unwrap()
        )
        .is_err());
    assert_eq!(values.f32().unwrap(), [1.0; 4]);
    let frequencies = buffer(&mut backend, &[1.0, 0.01]);
    let wrong_storage = buffer(&mut backend, &[0.0]);
    let malformed = DraftExecutionPlan::from_buffers(spec, frequencies, wrong_storage);
    assert!(backend
        .draft_rope(
            &mut values,
            &malformed,
            DraftRotaryBatch::new(spec, 1, 1, 1).unwrap()
        )
        .is_err());
    assert_eq!(values.f32().unwrap(), [1.0; 4]);
}

#[test]
fn draft_preparation_does_not_change_target_rotary_state() {
    let mut backend = CpuBackend::new();
    backend
        .configure_rope(4, 10000.0, None, RopePairing::HalfSplit)
        .unwrap();
    let mut before = buffer(&mut backend, &[0.2, 0.5, 0.7, -0.3]);
    let mut after = buffer(&mut backend, &[0.2, 0.5, 0.7, -0.3]);
    let shape = RopeShape::new(1, 1, 4).unwrap();
    backend.rope(&mut before, 17, shape, 10000.0).unwrap();
    let _plan = backend
        .prepare_draft_execution(DraftExecutionSpec::new(128, 1e7, 11, 262144).unwrap())
        .unwrap();
    backend.rope(&mut after, 17, shape, 10000.0).unwrap();
    assert_eq!(before.f32().unwrap(), after.f32().unwrap());
}

#[test]
fn bitwise_row_copy_checks_extents_and_preserves_padding() {
    let mut backend = CpuBackend::new();
    let values: Vec<_> = (0..14).map(|i| f32::from_bits(0x7f800001 + i)).collect();
    let source = buffer(&mut backend, &values);
    let mut output = buffer(&mut backend, &[17.0; 16]);
    let copy = F32RowCopy::new(3, 2, 1, 4, 2, 5).unwrap();
    let before = backend.memory_accounting();
    backend.fail_allocations_after(0);
    backend.copy_f32_rows(&source, &mut output, copy).unwrap();
    assert_eq!(backend.memory_accounting(), before);
    let mut expected = [17.0_f32.to_bits(); 16];
    for row in 0..3 {
        expected[2 + 5 * row] = values[1 + 4 * row].to_bits();
        expected[3 + 5 * row] = values[2 + 4 * row].to_bits();
    }
    assert_eq!(
        output
            .f32()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected
    );
    let invalid = F32RowCopy::new(4, 2, 1, 4, 2, 5).unwrap();
    assert!(backend
        .copy_f32_rows(&source, &mut output, invalid)
        .is_err());
    assert_eq!(
        output
            .f32()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected
    );
}

#[test]
fn draft_shapes_reject_overflow_and_missing_bounds() {
    assert!(DenseMatrix::bf16(usize::MAX, 2).is_err());
    assert!(DenseProjection::new(DenseMatrix::bf16(1, 1).unwrap(), usize::MAX).is_err());
    assert!(F32RowCopy::new(2, 2, usize::MAX, 2, 0, 2).is_err());
    assert!(F32RowCopy::new(2, 2, 0, 1, 0, 2).is_err());
    assert!(DraftExecutionSpec::new(3, 10000.0, 4, 32).is_err());
    assert!(DraftExecutionSpec::new(4, f32::NAN, 4, 32).is_err());
    assert!(DraftRotaryBatch::new(small_spec(), 4, 1, 30).is_err());
    assert!(DraftKvRange::new(0, 2, 2, 3).is_err());
    assert!(DraftKvRange::new(usize::MAX, 1, 0, 1).is_err());
}

#[test]
fn projection_rejects_invalid_operands_before_writes_then_recovers() {
    let mut backend = CpuBackend::new();
    let plan = backend.prepare_draft_execution(small_spec()).unwrap();
    let matrix = DenseMatrix::bf16(2, 2).unwrap();
    let weights = backend
        .upload(matrix.layout(), &[0x80, 0x3f, 0, 0, 0, 0, 0x80, 0x3f])
        .unwrap();
    let invalid_weights = backend
        .upload(matrix.layout(), &[0x80, 0x3f, 0, 0, 0, 0, 0x80, 0x7f])
        .unwrap();
    let values = buffer(&mut backend, &[1.00375, -0.61375]);
    let invalid_values = buffer(&mut backend, &[1.0, f32::NAN]);
    let mut output = buffer(&mut backend, &[17.0, 19.0]);
    let shape = DenseProjection::new(matrix, 1).unwrap();
    assert!(backend
        .dense_project(&plan, &invalid_weights, &values, &mut output, shape)
        .is_err());
    assert_eq!(output.f32().unwrap(), [17.0, 19.0]);
    assert!(backend
        .dense_project(&plan, &weights, &invalid_values, &mut output, shape)
        .is_err());
    assert_eq!(output.f32().unwrap(), [17.0, 19.0]);
    backend
        .dense_project(&plan, &weights, &values, &mut output, shape)
        .unwrap();
    assert_eq!(output.f32().unwrap(), values.f32().unwrap());
}

#[test]
fn attention_rejects_nonfinite_noise_and_missing_history_before_writes() {
    let mut backend = CpuBackend::new();
    let plan = backend.prepare_draft_execution(small_spec()).unwrap();
    let query = buffer(&mut backend, &[1.0; 4]);
    let invalid = buffer(&mut backend, &[1.0, 1.0, 1.0, f32::NAN]);
    let mut output = buffer(&mut backend, &[17.0; 4]);
    let shape =
        BlockAttentionShape::new(1, 1, 4, 0, 1, BlockAttentionMask::Full { causal: true }).unwrap();
    assert!(backend
        .block_attention(
            &plan,
            BlockAttentionInputs {
                query: &query,
                features: FeatureKvView::Empty,
                noise_keys: &invalid,
                noise_values: &query
            },
            &mut output,
            shape
        )
        .is_err());
    assert_eq!(output.f32().unwrap(), [17.0; 4]);
    let shape =
        BlockAttentionShape::new(1, 1, 4, 1, 1, BlockAttentionMask::Full { causal: true }).unwrap();
    assert!(backend
        .block_attention(
            &plan,
            BlockAttentionInputs {
                query: &query,
                features: FeatureKvView::Empty,
                noise_keys: &query,
                noise_values: &query
            },
            &mut output,
            shape
        )
        .is_err());
    assert_eq!(output.f32().unwrap(), [17.0; 4]);
}

#[test]
fn feature_view_rejects_a_gap_and_accepts_trimmed_sliding_history() {
    let mut backend = CpuBackend::new();
    let values = buffer(&mut backend, &[0.0; 16]);
    let first = DraftKvSpan::new(&values, &values, DraftKvRange::new(1, 1, 0, 4).unwrap());
    let second = DraftKvSpan::new(&values, &values, DraftKvRange::new(3, 1, 1, 4).unwrap());
    let shape = BlockAttentionShape::new(
        1,
        1,
        4,
        4,
        1,
        BlockAttentionMask::Sliding {
            causal: false,
            window: NonZeroUsize::new(4).unwrap(),
        },
    )
    .unwrap();
    assert!(FeatureKvView::Wrapped { first, second }
        .validate(shape)
        .is_err());
    let span = DraftKvSpan::new(&values, &values, DraftKvRange::new(1, 3, 0, 4).unwrap());
    assert!(FeatureKvView::Contiguous(span).validate(shape).is_ok());
}

#[test]
fn attention_normalizes_probabilities_before_multiplying_large_values() {
    let mut backend = CpuBackend::new();
    let plan = backend.prepare_draft_execution(small_spec()).unwrap();
    let query = buffer(&mut backend, &[0.0; 8]);
    let values = buffer(&mut backend, &[f32::MAX; 8]);
    let mut output = buffer(&mut backend, &[0.0; 8]);
    let shape = BlockAttentionShape::new(1, 1, 4, 0, 2, BlockAttentionMask::Full { causal: false })
        .unwrap();
    backend
        .block_attention(
            &plan,
            BlockAttentionInputs {
                query: &query,
                features: FeatureKvView::Empty,
                noise_keys: &query,
                noise_values: &values,
            },
            &mut output,
            shape,
        )
        .unwrap();
    assert_eq!(output.f32().unwrap(), [f32::MAX; 8]);
}

#[test]
fn execution_plan_bounds_precede_projection_and_attention_writes() {
    let mut backend = CpuBackend::new();
    let spec = DraftExecutionSpec::new(4, 10000.0, 1, 2).unwrap();
    let plan = backend.prepare_draft_execution(spec).unwrap();
    let matrix = DenseMatrix::bf16(1, 4).unwrap();
    let weights = backend.upload(matrix.layout(), &[0; 8]).unwrap();
    let query = buffer(&mut backend, &[1.0; 8]);
    let mut output = buffer(&mut backend, &[17.0; 2]);
    assert!(backend
        .dense_project(
            &plan,
            &weights,
            &query,
            &mut output,
            DenseProjection::new(matrix, 2).unwrap()
        )
        .is_err());
    assert_eq!(output.f32().unwrap(), [17.0; 2]);
    for shape in [
        BlockAttentionShape::new(1, 1, 4, 0, 2, BlockAttentionMask::Full { causal: true }).unwrap(),
        BlockAttentionShape::new(1, 1, 4, 2, 1, BlockAttentionMask::Full { causal: true }).unwrap(),
        BlockAttentionShape::new(1, 1, 8, 0, 1, BlockAttentionMask::Full { causal: true }).unwrap(),
    ] {
        assert!(plan.validate_attention(shape).is_err());
    }
}

#[test]
fn rotary_matches_fp64_at_bounded_positions() {
    let mut backend = CpuBackend::new();
    let spec = DraftExecutionSpec::new(6, 10000.0, 3, 32).unwrap();
    let plan = backend.prepare_draft_execution(spec).unwrap();
    let values: Vec<_> = (0..36).map(|i| (i as f32 - 14.0) / 21.0).collect();
    let mut actual = buffer(&mut backend, &values);
    let batch = DraftRotaryBatch::new(spec, 3, 2, 5).unwrap();
    backend.draft_rope(&mut actual, &plan, batch).unwrap();
    let expected: Vec<_> = values
        .chunks_exact(6)
        .enumerate()
        .flat_map(|(head, values)| rotary_oracle_head(values, 5 + head / 2, 10000.0))
        .collect();
    close(actual.f32().unwrap(), &expected);
}

fn rotary_oracle_head(values: &[f32], position: usize, theta: f64) -> Vec<f32> {
    let half = values.len() / 2;
    (0..values.len())
        .map(|index| {
            let pair = index % half;
            let angle = position as f64 / theta.powf(pair as f64 / half as f64);
            let left = f64::from(values[pair]);
            let right = f64::from(values[pair + half]);
            if index < half {
                (left * angle.cos() - right * angle.sin()) as f32
            } else {
                (right * angle.cos() + left * angle.sin()) as f32
            }
        })
        .collect()
}
