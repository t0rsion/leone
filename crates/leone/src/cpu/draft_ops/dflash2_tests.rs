use super::*;
use crate::backend::{
    ConditionalSelectorInputs, ConditionalSelectorOutputs, DraftConvPhase, GroupedConvInputs,
    GroupedConvShape, SelectorShape, SelectorStep,
};

#[path = "dflash2_tests/selector.rs"]
mod selector;
#[path = "dflash2_tests/validation.rs"]
mod validation;

const CONVOLUTION: &str =
    include_str!("../../../../../research/oracle/fixtures/dflash2_bf16_convolution.json");
const SELECTOR: &str =
    include_str!("../../../../../research/oracle/fixtures/dflash2_bf16_selector.json");

fn source(text: &str) -> Value {
    let value: Value = serde_json::from_str(text).unwrap();
    assert_eq!(
        value["tolerance"]["absolute"].as_f64().unwrap() as f32,
        ABSOLUTE
    );
    assert_eq!(
        value["tolerance"]["relative"].as_f64().unwrap() as f32,
        RELATIVE
    );
    value
}

fn plan(backend: &mut CpuBackend, rows: usize) -> DraftExecutionPlan<CpuBuffer> {
    backend
        .prepare_draft_execution(DraftExecutionSpec::new(4, 10000.0, rows, rows + 8).unwrap())
        .unwrap()
}

fn bf16_buffer(backend: &mut CpuBackend, value: &Value) -> CpuBuffer {
    let bytes = hex(&value["bf16_le_hex"]);
    backend
        .upload(BufferLayout::bf16(bytes.len() / 2).unwrap(), &bytes)
        .unwrap()
}

fn bf16_values(value: &Value) -> Vec<f64> {
    hex(&value["bf16_le_hex"])
        .chunks_exact(2)
        .map(|bytes| {
            f64::from(half::bf16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32())
        })
        .collect()
}

fn near_f64(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let bound = f64::from(ABSOLUTE) + f64::from(RELATIVE) * expected.abs();
        assert!(
            (f64::from(*actual) - expected).abs() <= bound,
            "index={index} actual={actual} expected={expected}"
        );
    }
}

fn phase(value: &Value) -> DraftConvPhase {
    match count(value) {
        0 => DraftConvPhase::Prepare,
        1 => DraftConvPhase::Finish,
        _ => panic!("invalid source convolution phase"),
    }
}

#[test]
fn grouped_convolution_matches_all_frozen_block_traces() {
    let fixture = source(CONVOLUTION);
    let model = source(SECOND);
    for trace in fixture["convolution_traces"].as_array().unwrap() {
        let name = format!("{}.base_kernel", trace["weight"].as_str().unwrap());
        check_convolution(trace, &model["weights"][name]);
    }
}

#[test]
fn grouped_convolution_matches_frozen_shapes_and_independent_fp64() {
    let fixture = source(CONVOLUTION);
    for case in fixture["convolution_components"].as_array().unwrap() {
        check_convolution(case, &case["base"]);
    }
}

fn convolution_shape(case: &Value) -> GroupedConvShape {
    GroupedConvShape::new(
        count(&case["input"]["shape"][1]),
        count(&case["input"]["shape"][2]),
        count(&case["dynamic"]["shape"][3]),
        count(&case["group_size"]),
    )
    .unwrap()
}

fn check_convolution(case: &Value, weights: &Value) {
    let mut backend = CpuBackend::new();
    let shape = convolution_shape(case);
    let plan = plan(&mut backend, shape.rows());
    let values = floats(&case["input"]);
    let dynamic_values = floats(&case["dynamic"]);
    let input = buffer(&mut backend, &values);
    let dynamic = buffer(&mut backend, &dynamic_values);
    let base = bf16_buffer(&mut backend, weights);
    let mut output = buffer(&mut backend, &vec![f32::NAN; values.len()]);
    let memory = backend.memory_accounting();
    backend.fail_allocations_after(0);
    backend
        .grouped_dynamic_convolution(
            &plan,
            GroupedConvInputs {
                input: &input,
                dynamic: &dynamic,
                base: &base,
            },
            &mut output,
            shape,
            phase(&case["phase"]),
        )
        .unwrap();
    close(output.f32().unwrap(), &floats(&case["output"]));
    let oracle = convolution_oracle(
        &values,
        &dynamic_values,
        &bf16_values(weights),
        shape,
        phase(&case["phase"]),
    );
    near_f64(output.f32().unwrap(), &oracle);
    assert_eq!(backend.memory_accounting(), memory);
    assert_eq!(input.f32().unwrap(), values);
    assert_eq!(dynamic.f32().unwrap(), dynamic_values);
    assert_eq!(
        backend.download_buffer(&base).unwrap().bytes(),
        hex(&weights["bf16_le_hex"])
    );
}

fn convolution_oracle(
    input: &[f32],
    dynamic: &[f32],
    base: &[f64],
    shape: GroupedConvShape,
    phase: DraftConvPhase,
) -> Vec<f64> {
    (0..input.len())
        .map(|index| {
            let row = index / shape.hidden();
            let channel = index % shape.hidden();
            let weights = (0..shape.kernel()).map(|lag| {
                let fixed = base[(phase.index() * shape.kernel() + lag) * shape.hidden() + channel];
                let changed = dynamic[((row * 2 + phase.index()) * shape.kernel() + lag)
                    * shape.groups()
                    + channel / shape.group_size()];
                fixed + f64::from(changed)
            });
            weights
                .enumerate()
                .map(|(lag, weight)| {
                    row.checked_sub(lag).map_or(0.0, |source| {
                        f64::from(input[source * shape.hidden() + channel]) * weight
                    })
                })
                .sum()
        })
        .collect()
}
