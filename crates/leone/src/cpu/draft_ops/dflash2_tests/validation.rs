use super::*;

#[test]
fn dflash2_shapes_reject_missing_bounds_and_overflow() {
    for dimensions in [
        (0, 8, 2, 2),
        (1, 0, 2, 2),
        (1, 8, 0, 2),
        (1, 8, 2, 0),
        (1, 8, 2, 3),
        (usize::MAX, 8, 2, 2),
    ] {
        assert!(
            GroupedConvShape::new(dimensions.0, dimensions.1, dimensions.2, dimensions.3).is_err()
        );
    }
    for dimensions in [
        (0, 19, 3, 5),
        (1, 0, 3, 5),
        (1, 19, 0, 5),
        (1, 19, 3, 0),
        (1, 19, 3, 20),
        (usize::MAX, 19, 3, 5),
    ] {
        assert!(
            SelectorShape::new(dimensions.0, dimensions.1, dimensions.2, dimensions.3).is_err()
        );
    }
    let shape = SelectorShape::new(2, 19, 3, 5).unwrap();
    assert!(SelectorStep::new(shape, 2, 0.8).is_err());
    for temperature in [f32::NAN, f32::INFINITY, -0.1] {
        assert!(SelectorStep::new(shape, 0, temperature).is_err());
    }
}

#[test]
fn convolution_rejects_invalid_operands_and_layouts_before_writes() {
    let fixture = source(CONVOLUTION);
    for fault in 0..6 {
        reject_convolution(&fixture["convolution_components"][0], fault);
    }
}

fn reject_convolution(case: &Value, fault: usize) {
    let shape = convolution_shape(case);
    let mut backend = CpuBackend::new();
    let plan = plan(&mut backend, shape.rows());
    let mut input = buffer(&mut backend, &floats(&case["input"]));
    let mut dynamic = buffer(&mut backend, &floats(&case["dynamic"]));
    let mut base = bf16_buffer(&mut backend, &case["base"]);
    let mut destination = buffer(
        &mut backend,
        &vec![11.0; shape.activation_layout().elements()],
    );
    match fault {
        0 => input.f32_mut().unwrap()[0] = f32::NAN,
        1 => dynamic.f32_mut().unwrap()[0] = f32::INFINITY,
        2 => base.bytes_mut().unwrap()[0..2].copy_from_slice(&0x7f80_u16.to_le_bytes()),
        3 => input = buffer(&mut backend, &[0.0]),
        4 => base = buffer(&mut backend, &[0.0]),
        5 => destination = buffer(&mut backend, &[11.0]),
        _ => unreachable!(),
    }
    assert!(backend
        .grouped_dynamic_convolution(
            &plan,
            GroupedConvInputs {
                input: &input,
                dynamic: &dynamic,
                base: &base
            },
            &mut destination,
            shape,
            DraftConvPhase::Prepare
        )
        .is_err());
    assert!(destination
        .f32()
        .unwrap()
        .iter()
        .all(|value| *value == 11.0));
}

#[test]
fn convolution_rejects_foreign_plan_and_row_bound_before_writes() {
    let fixture = source(CONVOLUTION);
    let case = &fixture["convolution_components"][1];
    let shape = convolution_shape(case);
    let mut backend = CpuBackend::new();
    let mut foreign = CpuBackend::new();
    let foreign_plan = plan(&mut foreign, shape.rows());
    let limited = plan(&mut backend, 1);
    let input = buffer(&mut backend, &floats(&case["input"]));
    let dynamic = buffer(&mut backend, &floats(&case["dynamic"]));
    let base = bf16_buffer(&mut backend, &case["base"]);
    let mut output = buffer(
        &mut backend,
        &vec![11.0; shape.activation_layout().elements()],
    );
    for plan in [&foreign_plan, &limited] {
        assert!(backend
            .grouped_dynamic_convolution(
                plan,
                GroupedConvInputs {
                    input: &input,
                    dynamic: &dynamic,
                    base: &base
                },
                &mut output,
                shape,
                DraftConvPhase::Finish
            )
            .is_err());
        assert!(output.f32().unwrap().iter().all(|value| *value == 11.0));
    }
}
