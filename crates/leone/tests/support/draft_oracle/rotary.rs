use super::*;

pub(crate) fn draft_rotary_matches_pinned_head128_long_positions<B: Backend>(
    backend: &mut B,
) -> TestResult {
    let fixture: Value = serde_json::from_str(COMPONENTS)?;
    for component in fixture["rotary"].as_array().unwrap() {
        for (input, expected) in [("query", "rotated_query"), ("key", "rotated_key")] {
            component_case(backend, component, input, expected)?;
        }
    }
    Ok(())
}

fn component_case<B: Backend>(
    backend: &mut B,
    component: &Value,
    input: &str,
    expected: &str,
) -> TestResult {
    let spec = DraftExecutionSpec::new(
        count(&component["head_dim"]),
        component["theta"].as_f64().unwrap() as f32,
        11,
        262144,
    )?;
    let plan = backend.prepare_draft_execution(spec)?;
    let mut values = upload(backend, &token_major(&component[input]))?;
    let batch = DraftRotaryBatch::new(
        spec,
        count(&component["rows"]),
        count(&component[input]["shape"][1]),
        count(&component["start"]),
    )?;
    let before = allocation_limit(backend)?;
    backend.draft_rope(&mut values, &plan, batch)?;
    close(&read(backend, &values)?, &token_major(&component[expected]));
    assert_eq!(backend.memory_accounting(), before);
    backend.set_memory_budget(MemoryBudget::Unlimited)?;
    Ok(())
}

fn target_rotation<B: Backend>(backend: &mut B) -> TestResult<Vec<f32>> {
    let mut values = upload(backend, &samples(256, 1))?;
    backend.rope(&mut values, 1337, RopeShape::new(1, 1, 256)?, 10000.0)?;
    read(backend, &values)
}

pub(crate) fn draft_rotary_plans_preserve_target_configuration_and_share_charged_status<
    B: Backend,
>(
    backend: &mut B,
) -> TestResult {
    backend.configure_rope(256, 10000.0, None, RopePairing::HalfSplit)?;
    let target = target_rotation(backend)?;
    let before = backend.memory_accounting();
    let first = backend.prepare_draft_execution(DraftExecutionSpec::new(128, 1e6, 11, 262144)?)?;
    let second = backend.prepare_draft_execution(DraftExecutionSpec::new(128, 1e7, 11, 262144)?)?;
    assert_plan_charges(backend, &before, &first, &second);
    run_two_plans(backend, &first, &second)?;
    assert_eq!(target_rotation(backend)?, target);
    drop(first);
    drop(second);
    assert_eq!(
        backend
            .memory_accounting()
            .class(MemoryClass::ModelWeight)
            .live_bytes,
        before.class(MemoryClass::ModelWeight).live_bytes
    );
    Ok(())
}

fn assert_plan_charges<B: Backend>(
    backend: &B,
    before: &leone::MemoryAccounting,
    first: &Plan<B>,
    second: &Plan<B>,
) {
    let after = backend.memory_accounting();
    let frequencies =
        first.spec().frequency_layout().bytes() + second.spec().frequency_layout().bytes();
    assert_eq!(
        after.class(MemoryClass::ModelWeight).live_bytes
            - before.class(MemoryClass::ModelWeight).live_bytes,
        frequencies as u64
    );
    assert_eq!(
        after.class(MemoryClass::BackendScratch).live_bytes
            - before.class(MemoryClass::BackendScratch).live_bytes,
        4
    );
    assert_eq!(after.live_allocations - before.live_allocations, 3);
}

fn run_two_plans<B: Backend>(backend: &mut B, first: &Plan<B>, second: &Plan<B>) -> TestResult {
    let values = samples(128, 3);
    let mut left = upload(backend, &values)?;
    let mut right = upload(backend, &values)?;
    backend.draft_rope(
        &mut left,
        first,
        DraftRotaryBatch::new(first.spec(), 1, 1, 4097)?,
    )?;
    backend.draft_rope(
        &mut right,
        second,
        DraftRotaryBatch::new(second.spec(), 1, 1, 4097)?,
    )?;
    assert_ne!(read(backend, &left)?, read(backend, &right)?);
    Ok(())
}
