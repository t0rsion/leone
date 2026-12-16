use leone::backend::{
    BlockAttentionInputs, BlockAttentionMask, BlockAttentionShape, DenseMatrix, DenseProjection,
    DraftExecutionPlan, DraftExecutionSpec, DraftKvRange, DraftKvSpan, DraftRotaryBatch,
    F32RowCopy, FeatureKvView,
};
use leone::{
    Backend, BufferLayout, BufferStorage, MemoryBudget, MemoryClass, RopePairing, RopeShape,
};
use serde_json::Value;
use std::error::Error;
use std::num::NonZeroUsize;

pub(crate) mod attention;
pub(crate) mod projection;
pub(crate) mod rotary;
pub(crate) mod validation;

pub(crate) type TestResult<T = ()> = Result<T, Box<dyn Error>>;
type Plan<B> = DraftExecutionPlan<<B as Backend>::Buffer>;

const COMPONENTS: &str =
    include_str!("../../../../../research/oracle/fixtures/dflash_bf16_components.json");
// The upstream BF16 fixtures pin both tolerances.
const ABSOLUTE: f32 = 4e-5;
const RELATIVE: f32 = 4e-5;

pub(crate) fn upload<B: Backend>(backend: &mut B, values: &[f32]) -> TestResult<B::Buffer> {
    let bytes = leone::test_support::f32_bytes(values);
    Ok(backend.upload(BufferLayout::f32(values.len())?, &bytes)?)
}

pub(crate) fn read<B: Backend>(backend: &mut B, buffer: &B::Buffer) -> TestResult<Vec<f32>> {
    let snapshot = backend.download_buffer(buffer)?;
    assert_eq!(snapshot.layout().storage(), BufferStorage::F32);
    Ok(snapshot
        .bytes()
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect())
}

pub(crate) fn plan<B: Backend>(backend: &mut B, width: usize, rows: usize) -> TestResult<Plan<B>> {
    Ok(backend.prepare_draft_execution(DraftExecutionSpec::new(width, 1e6, rows, 262144)?)?)
}

pub(crate) fn samples(elements: usize, seed: usize) -> Vec<f32> {
    (0..elements)
        .map(|i| ((i * 37 + seed * 11) % 257) as f32 / 311.03 - 0.4)
        .collect()
}

pub(crate) fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let limit = ABSOLUTE + RELATIVE * expected.abs();
        assert!(
            (actual - expected).abs() <= limit,
            "index {index}: actual {actual}, expected {expected}, limit {limit}"
        );
    }
}

fn floats(tensor: &Value) -> Vec<f32> {
    tensor["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap() as f32)
        .collect()
}

fn count(value: &Value) -> usize {
    value.as_u64().unwrap() as usize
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

pub(crate) fn allocation_limit<B: Backend>(backend: &mut B) -> TestResult<leone::MemoryAccounting> {
    let before = backend.memory_accounting();
    backend.set_memory_budget(MemoryBudget::limited(before.live_bytes)?)?;
    Ok(backend.memory_accounting())
}
