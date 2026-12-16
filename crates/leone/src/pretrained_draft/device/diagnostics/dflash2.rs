use super::*;
#[cfg(test)]
use crate::backend::DraftExecutionPlan;
use crate::pretrained_draft::device::selector::{DraftSelectorRow, SelectorScratch};
#[cfg(test)]
use crate::pretrained_draft::{DraftArchitecture, DraftConfig};

#[cfg(test)]
mod tests;

const SELECTOR: &str =
    include_str!("../../../../../../research/oracle/fixtures/dflash2_bf16_selector.json");

#[cfg(test)]
pub(super) fn allocate_selector<B: Backend>(
    backend: &mut B,
    config: &DraftConfig,
    rows: usize,
    plan: &DraftExecutionPlan<B::Buffer>,
) -> Option<SelectorScratch<B::Buffer>> {
    match config.architecture() {
        DraftArchitecture::DFlash => None,
        DraftArchitecture::DFlash2(_) => {
            Some(SelectorScratch::new(backend, config, rows, plan).unwrap())
        }
    }
}

pub(super) fn check_selector<B: Backend>(
    backend: &mut B,
    draft: &PreparedDraft<B>,
    block: &BlockScratch<B::Buffer>,
    call_index: usize,
) {
    let Some(weights) = draft.fixture_selector() else {
        return;
    };
    let source: Value = serde_json::from_str(SELECTOR).unwrap();
    let fixture = fixture("second");
    let rows = integer(&fixture["calls"][call_index]["block_size"]);
    let plan = draft.fixture_plan();
    let mut scratch = SelectorScratch::new(backend, draft.config(), rows, plan).unwrap();
    let allocations = backend.memory_accounting().allocations;
    scratch
        .prepare(backend, weights, plan, &block.normalized, &block.logits)
        .unwrap();
    for case in source["selector_traces"].as_array().unwrap() {
        if integer(&case["call"]) == call_index {
            check_case(backend, &mut scratch, draft, case);
        }
    }
    assert_eq!(backend.memory_accounting().allocations, allocations);
}

fn check_case<B: Backend>(
    backend: &mut B,
    scratch: &mut SelectorScratch<B::Buffer>,
    draft: &PreparedDraft<B>,
    case: &Value,
) {
    let weights = draft.fixture_selector().unwrap();
    let temperature = case["temperature"].as_f64().unwrap() as f32;
    for (index, source) in case["positions"].as_array().unwrap().iter().enumerate() {
        let row = scratch
            .step(
                backend,
                weights,
                draft.fixture_plan(),
                index + 1,
                integer(&source["predecessor"]) as u32,
                temperature,
            )
            .unwrap();
        check_row(backend, &row, case, index);
    }
}

fn check_row<B: Backend>(
    backend: &mut B,
    row: &DraftSelectorRow<'_, B::Buffer>,
    case: &Value,
    index: usize,
) {
    let top_k = row.shape().top_k();
    let ids = row_ids(backend, row);
    let order = source_slots(case, index, &ids);
    let start = row.element_offset();
    let extent = row.shape().sparse_layout().elements();
    let scores = read(backend, row.scores(), extent);
    let source = &case["positions"][index];
    assert_close(
        &scores[start..start + top_k],
        &reorder(&values(&source["scores"]), &order),
    );
    let probabilities = read(backend, row.probabilities(), extent);
    let probabilities = &probabilities[start..start + top_k];
    if case["temperature"].as_f64().unwrap() == 0.0 {
        check_greedy(
            &ids,
            probabilities,
            integer(&case["path"]["values"][index]) as u32,
        );
    } else {
        assert_close(
            probabilities,
            &reorder(&values(&source["probabilities"]), &order),
        );
    }
}

fn row_ids<B: Backend>(backend: &mut B, row: &DraftSelectorRow<'_, B::Buffer>) -> Vec<u32> {
    let mut ids = vec![0; row.shape().ids_layout().elements()];
    backend.read_u32(row.support_ids(), &mut ids).unwrap();
    let start = row.element_offset();
    ids[start..start + row.shape().top_k()].to_vec()
}

fn source_slots(case: &Value, index: usize, actual: &[u32]) -> Vec<usize> {
    let source = case["candidates"]["values"].as_array().unwrap();
    let start = index * actual.len();
    let source = source[start..start + actual.len()]
        .iter()
        .map(|value| integer(value) as u32)
        .collect::<Vec<_>>();
    let mut actual_set = actual.to_vec();
    let mut source_set = source.clone();
    actual_set.sort_unstable();
    source_set.sort_unstable();
    assert_eq!(actual_set, source_set);
    actual
        .iter()
        .map(|id| source.iter().position(|candidate| candidate == id).unwrap())
        .collect()
}

fn reorder(values: &[f32], order: &[usize]) -> Vec<f32> {
    order.iter().map(|index| values[*index]).collect()
}

fn check_greedy(ids: &[u32], probabilities: &[f32], expected: u32) {
    let selected = probabilities
        .iter()
        .position(|value| *value == 1.0)
        .unwrap();
    assert_eq!(ids[selected], expected);
    assert!(probabilities
        .iter()
        .all(|value| *value == 0.0 || *value == 1.0));
}
