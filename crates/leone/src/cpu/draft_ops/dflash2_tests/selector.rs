use super::*;

struct Weights<'a> {
    projection: &'a Value,
    predecessor: &'a Value,
    successor: &'a Value,
}

struct Buffers {
    projected: CpuBuffer,
    logits: CpuBuffer,
    predecessor: CpuBuffer,
    successor: CpuBuffer,
    token: CpuBuffer,
    ids: CpuBuffer,
    unary: CpuBuffer,
    scores: CpuBuffer,
    probabilities: CpuBuffer,
}

impl Buffers {
    fn new(
        backend: &mut CpuBackend,
        case: &Value,
        weights: &Weights<'_>,
        shape: SelectorShape,
        plan: &DraftExecutionPlan<CpuBuffer>,
    ) -> Self {
        let projected = project(backend, case, weights.projection, plan);
        let sparse = shape.sparse_layout().elements();
        Self {
            projected,
            logits: buffer(backend, &floats(&case["logits"])),
            predecessor: bf16_buffer(backend, weights.predecessor),
            successor: bf16_buffer(backend, weights.successor),
            token: backend.allocate(BufferLayout::u32(1).unwrap()).unwrap(),
            ids: backend.allocate(shape.ids_layout()).unwrap(),
            unary: buffer(backend, &vec![f32::NAN; sparse]),
            scores: buffer(backend, &vec![-99.0; sparse]),
            probabilities: buffer(backend, &vec![-99.0; sparse]),
        }
    }

    fn run(
        &mut self,
        backend: &mut CpuBackend,
        plan: &DraftExecutionPlan<CpuBuffer>,
        step: SelectorStep,
    ) -> Result<(), BackendError> {
        backend.conditional_selector(
            plan,
            ConditionalSelectorInputs {
                projected_hidden: &self.projected,
                support_ids: &self.ids,
                unary_scores: &self.unary,
                predecessor: &self.token,
                predecessor_codebook: &self.predecessor,
                successor_codebook: &self.successor,
            },
            ConditionalSelectorOutputs {
                scores: &mut self.scores,
                probabilities: &mut self.probabilities,
            },
            step,
        )
    }
}

fn project(
    backend: &mut CpuBackend,
    case: &Value,
    weights: &Value,
    plan: &DraftExecutionPlan<CpuBuffer>,
) -> CpuBuffer {
    let matrix =
        DenseMatrix::bf16(count(&weights["shape"][0]), count(&weights["shape"][1])).unwrap();
    let rows = count(&case["input_hidden"]["shape"][1]);
    let input = buffer(backend, &floats(&case["input_hidden"]));
    let weights = bf16_buffer(backend, weights);
    let mut output = buffer(backend, &vec![0.0; rows * matrix.rows()]);
    backend
        .dense_project(
            plan,
            &weights,
            &input,
            &mut output,
            DenseProjection::new(matrix, rows).unwrap(),
        )
        .unwrap();
    close(output.f32().unwrap(), &floats(&case["projected_hidden"]));
    output
}

fn shape(case: &Value, weights: &Weights<'_>) -> SelectorShape {
    SelectorShape::new(
        count(&case["logits"]["shape"][1]),
        count(&case["logits"]["shape"][2]),
        count(&weights.projection["shape"][0]),
        count(&case["top_k"]),
    )
    .unwrap()
}

#[test]
fn conditional_selector_matches_every_frozen_block_trace() {
    let fixture = source(SELECTOR);
    let model = source(SECOND);
    let weights = &model["weights"];
    let weights = Weights {
        projection: &weights["candidate_selector.hidden_projection.weight"],
        predecessor: &weights["candidate_selector.predecessor_codebook"],
        successor: &weights["candidate_selector.successor_codebook"],
    };
    for case in fixture["selector_traces"].as_array().unwrap() {
        check_case(case, &weights);
    }
}

#[test]
fn rank256_selector_matches_source_and_independent_fp64() {
    let fixture = source(SELECTOR);
    let component = &fixture["selector_component"];
    let weights = &component["weights"];
    let weights = Weights {
        projection: &weights["hidden_projection.weight"],
        predecessor: &weights["predecessor_codebook.weight"],
        successor: &weights["successor_codebook.weight"],
    };
    for case in component["cases"].as_array().unwrap() {
        check_case(case, &weights);
    }
}

fn check_case(case: &Value, weights: &Weights<'_>) {
    let mut backend = CpuBackend::new();
    let shape = shape(case, weights);
    let plan = plan(&mut backend, shape.rows());
    let mut buffers = Buffers::new(&mut backend, case, weights, shape, &plan);
    let memory = backend.memory_accounting();
    backend.fail_allocations_after(0);
    backend
        .selector_top_k(
            &plan,
            &buffers.logits,
            &mut buffers.ids,
            &mut buffers.unary,
            shape,
        )
        .unwrap();
    check_unary(case, &buffers, shape);
    for (row, position) in case["positions"].as_array().unwrap().iter().enumerate() {
        check_position(
            &mut backend,
            &plan,
            &mut buffers,
            case,
            weights,
            position,
            row,
        );
    }
    assert_eq!(backend.memory_accounting(), memory);
    assert_eq!(
        backend
            .download_buffer(&buffers.predecessor)
            .unwrap()
            .bytes(),
        hex(&weights.predecessor["bf16_le_hex"])
    );
    assert_eq!(
        backend.download_buffer(&buffers.successor).unwrap().bytes(),
        hex(&weights.successor["bf16_le_hex"])
    );
}

fn check_position(
    backend: &mut CpuBackend,
    plan: &DraftExecutionPlan<CpuBuffer>,
    buffers: &mut Buffers,
    case: &Value,
    weights: &Weights<'_>,
    position: &Value,
    row: usize,
) {
    let shape = shape(case, weights);
    let temperature = case["temperature"].as_f64().unwrap() as f32;
    let token = count(&position["predecessor"]) as u32;
    backend.write_u32(&mut buffers.token, &[token]).unwrap();
    let before_scores = buffers.scores.f32().unwrap().to_vec();
    let before_q = buffers.probabilities.f32().unwrap().to_vec();
    buffers
        .run(
            backend,
            plan,
            SelectorStep::new(shape, row, temperature).unwrap(),
        )
        .unwrap();
    let range = row * shape.top_k()..(row + 1) * shape.top_k();
    let ids = &buffers.ids.u32().unwrap()[range.clone()];
    let slots = source_slots(case, ids, row);
    close(
        &buffers.scores.f32().unwrap()[range.clone()],
        &reorder(&floats(&position["scores"]), &slots),
    );
    let oracle = reorder(&score_oracle(case, weights, row, token), &slots);
    near_f64(&buffers.scores.f32().unwrap()[range.clone()], &oracle);
    near_f64(
        &buffers.probabilities.f32().unwrap()[range.clone()],
        &normalize_oracle(&oracle, temperature),
    );
    if !position["probabilities"].is_null() {
        close(
            &buffers.probabilities.f32().unwrap()[range.clone()],
            &reorder(&floats(&position["probabilities"]), &slots),
        );
    }
    check_greedy(
        case,
        row,
        ids,
        &buffers.probabilities.f32().unwrap()[range.clone()],
    );
    unchanged_other_rows(buffers.scores.f32().unwrap(), &before_scores, range.clone());
    unchanged_other_rows(buffers.probabilities.f32().unwrap(), &before_q, range);
}

fn check_unary(case: &Value, buffers: &Buffers, shape: SelectorShape) {
    let expected = floats(&case["unary"]);
    for (row, ids) in buffers
        .ids
        .u32()
        .unwrap()
        .chunks_exact(shape.top_k())
        .enumerate()
    {
        let range = row * shape.top_k()..(row + 1) * shape.top_k();
        let slots = source_slots(case, ids, row);
        close(
            &buffers.unary.f32().unwrap()[range.clone()],
            &reorder(&expected[range], &slots),
        );
    }
}

fn source_slots(case: &Value, actual: &[u32], row: usize) -> Vec<usize> {
    let source = case["candidates"]["values"].as_array().unwrap();
    let start = row * actual.len();
    let source: Vec<_> = source[start..start + actual.len()]
        .iter()
        .map(|id| count(id) as u32)
        .collect();
    let mut expected_set = source.clone();
    let mut actual_set = actual.to_vec();
    expected_set.sort_unstable();
    actual_set.sort_unstable();
    assert_eq!(actual_set, expected_set);
    actual
        .iter()
        .map(|token| {
            source
                .iter()
                .position(|candidate| candidate == token)
                .unwrap()
        })
        .collect()
}

fn reorder<T: Copy>(values: &[T], slots: &[usize]) -> Vec<T> {
    slots.iter().map(|slot| values[*slot]).collect()
}

fn check_greedy(case: &Value, row: usize, ids: &[u32], probabilities: &[f32]) {
    if case["temperature"].as_f64().unwrap() != 0.0 {
        return;
    }
    let selected = probabilities
        .iter()
        .position(|probability| *probability == 1.0)
        .unwrap();
    assert_eq!(ids[selected], count(&case["path"]["values"][row]) as u32);
}

fn unchanged_other_rows(actual: &[f32], before: &[f32], changed: std::ops::Range<usize>) {
    assert_eq!(&actual[..changed.start], &before[..changed.start]);
    assert_eq!(&actual[changed.end..], &before[changed.end..]);
}

fn score_oracle(case: &Value, weights: &Weights<'_>, row: usize, predecessor: u32) -> Vec<f64> {
    let rank = count(&weights.projection["shape"][0]);
    let projected = projection_oracle(case, weights.projection, row);
    let predecessor_codes = bf16_values(weights.predecessor);
    let predecessor_start = predecessor as usize * rank;
    let previous = &predecessor_codes[predecessor_start..predecessor_start + rank];
    let next = bf16_values(weights.successor);
    let top_k = count(&case["top_k"]);
    let unary = floats(&case["unary"]);
    let ids = case["candidates"]["values"].as_array().unwrap();
    (row * top_k..(row + 1) * top_k)
        .map(|slot| {
            let start = count(&ids[slot]) * rank;
            let adjustment = (0..rank)
                .map(|index| projected[index] * previous[index] * next[start + index])
                .sum::<f64>();
            f64::from(unary[slot]) + adjustment
        })
        .collect()
}

fn projection_oracle(case: &Value, weights: &Value, row: usize) -> Vec<f64> {
    let hidden = count(&weights["shape"][1]);
    let values = floats(&case["input_hidden"]);
    let input = &values[row * hidden..(row + 1) * hidden];
    bf16_values(weights)
        .chunks_exact(hidden)
        .map(|weights| {
            weights
                .iter()
                .zip(input)
                .map(|(weight, value)| weight * f64::from(*value))
                .sum()
        })
        .collect()
}

fn normalize_oracle(scores: &[f64], temperature: f32) -> Vec<f64> {
    let mut order: Vec<_> = (0..scores.len()).collect();
    order.sort_by(|left, right| {
        scores[*right]
            .total_cmp(&scores[*left])
            .then(left.cmp(right))
    });
    if temperature == 0.0 {
        return (0..scores.len())
            .map(|index| f64::from(index == order[0]))
            .collect();
    }
    let weights: Vec<_> = scores
        .iter()
        .map(|score| ((score - scores[order[0]]) / f64::from(temperature)).exp())
        .collect();
    let total = weights.iter().sum::<f64>();
    weights.iter().map(|weight| weight / total).collect()
}

#[test]
fn selector_rejects_invalid_active_operands_before_writes() {
    for fault in 0..7 {
        reject_operand(fault);
    }
}

fn fixture_buffers() -> (
    CpuBackend,
    DraftExecutionPlan<CpuBuffer>,
    Buffers,
    SelectorShape,
) {
    let fixture = source(SELECTOR);
    let model = source(SECOND);
    let case = &fixture["selector_traces"][0];
    let weights = &model["weights"];
    let weights = Weights {
        projection: &weights["candidate_selector.hidden_projection.weight"],
        predecessor: &weights["candidate_selector.predecessor_codebook"],
        successor: &weights["candidate_selector.successor_codebook"],
    };
    let shape = shape(case, &weights);
    let mut backend = CpuBackend::new();
    let plan = plan(&mut backend, shape.rows());
    let mut buffers = Buffers::new(&mut backend, case, &weights, shape, &plan);
    backend
        .selector_top_k(
            &plan,
            &buffers.logits,
            &mut buffers.ids,
            &mut buffers.unary,
            shape,
        )
        .unwrap();
    (backend, plan, buffers, shape)
}

fn corrupt_active_operand(buffers: &mut Buffers, shape: SelectorShape, fault: usize) {
    match fault {
        0 => buffers.token.u32_mut().unwrap()[0] = shape.vocabulary() as u32,
        1 => buffers.ids.u32_mut().unwrap()[0] = shape.vocabulary() as u32,
        2 => buffers.ids.u32_mut().unwrap()[1] = buffers.ids.u32().unwrap()[0],
        3 => buffers.unary.f32_mut().unwrap()[0] = f32::NAN,
        4 => buffers.projected.f32_mut().unwrap()[0] = f32::INFINITY,
        5 => buffers.predecessor.bytes_mut().unwrap()[0..2]
            .copy_from_slice(&0x7f80_u16.to_le_bytes()),
        6 => {
            let offset = buffers.ids.u32().unwrap()[0] as usize * shape.rank() * 2;
            buffers.successor.bytes_mut().unwrap()[offset..offset + 2]
                .copy_from_slice(&0xff80_u16.to_le_bytes());
        }
        _ => unreachable!(),
    }
}

fn reject_operand(fault: usize) {
    let (mut backend, plan, mut buffers, shape) = fixture_buffers();
    corrupt_active_operand(&mut buffers, shape, fault);
    let step = SelectorStep::new(shape, 0, 0.8).unwrap();
    assert!(buffers.run(&mut backend, &plan, step).is_err());
    assert!(buffers
        .scores
        .f32()
        .unwrap()
        .iter()
        .all(|value| *value == -99.0));
    assert!(buffers
        .probabilities
        .f32()
        .unwrap()
        .iter()
        .all(|value| *value == -99.0));
}

#[test]
fn selector_rejects_foreign_plan_and_wrong_output_before_writes() {
    let (mut backend, prepared, mut buffers, shape) = fixture_buffers();
    let mut foreign = CpuBackend::new();
    let foreign_plan = plan(&mut foreign, shape.rows());
    let step = SelectorStep::new(shape, 0, 0.8).unwrap();
    assert!(buffers.run(&mut backend, &foreign_plan, step).is_err());
    buffers.probabilities = buffer(&mut backend, &[-99.0]);
    assert!(buffers.run(&mut backend, &prepared, step).is_err());
    assert!(buffers
        .scores
        .f32()
        .unwrap()
        .iter()
        .all(|value| *value == -99.0));
    assert_eq!(buffers.probabilities.f32().unwrap(), &[-99.0]);
}

#[test]
fn top_k_uses_only_largest_logits_and_breaks_ties_by_token_id() {
    let mut backend = CpuBackend::new();
    let plan = plan(&mut backend, 2);
    let logits = [1.0, 3.0, 3.0, -2.0, 0.0, 0.0, -0.0, 0.0];
    let input = buffer(&mut backend, &logits);
    for top_k in [1, 2, 4] {
        let shape = SelectorShape::new(2, 4, 1, top_k).unwrap();
        let mut ids = backend.allocate(shape.ids_layout()).unwrap();
        let mut unary = backend.allocate(shape.sparse_layout()).unwrap();
        backend
            .selector_top_k(&plan, &input, &mut ids, &mut unary, shape)
            .unwrap();
        check_support(ids.u32().unwrap(), unary.f32().unwrap(), &logits, top_k);
    }
}

fn check_support(ids: &[u32], unary: &[f32], logits: &[f32], top_k: usize) {
    for (row, logits) in logits.chunks_exact(4).enumerate() {
        let mut order: Vec<_> = (0..logits.len()).collect();
        order.sort_by(|left, right| {
            logits[*right]
                .partial_cmp(&logits[*left])
                .unwrap()
                .then(left.cmp(right))
        });
        let actual = &ids[row * top_k..(row + 1) * top_k];
        assert_eq!(
            actual,
            order[..top_k]
                .iter()
                .map(|id| *id as u32)
                .collect::<Vec<_>>()
        );
        for (slot, token) in actual.iter().enumerate() {
            assert_eq!(unary[row * top_k + slot], logits[*token as usize]);
        }
    }
}

#[test]
fn top_k_rejects_nonfinite_logits_and_plan_bound_before_writes() {
    let mut backend = CpuBackend::new();
    let plan = plan(&mut backend, 1);
    let shape = SelectorShape::new(1, 3, 1, 2).unwrap();
    let logits = buffer(&mut backend, &[1.0, f32::NAN, 2.0]);
    let mut ids = backend.allocate(shape.ids_layout()).unwrap();
    backend.write_u32(&mut ids, &[91, 92]).unwrap();
    let mut scores = buffer(&mut backend, &[11.0, 13.0]);
    assert!(backend
        .selector_top_k(&plan, &logits, &mut ids, &mut scores, shape)
        .is_err());
    let larger = SelectorShape::new(2, 3, 1, 2).unwrap();
    assert!(backend
        .selector_top_k(&plan, &logits, &mut ids, &mut scores, larger)
        .is_err());
    assert_eq!(ids.u32().unwrap(), &[91, 92]);
    assert_eq!(scores.f32().unwrap(), &[11.0, 13.0]);
}
