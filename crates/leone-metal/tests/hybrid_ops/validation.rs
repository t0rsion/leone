use super::*;

#[test]
fn capabilities_bound_quantized_formats_attention_width_and_cache_dtype() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    for format in [
        leone::QuantFormat::Q4K,
        leone::QuantFormat::Q6K,
        leone::QuantFormat::Q8Zero,
    ] {
        assert!(backend.quantized_gemv_supported(format));
        assert!(backend.quantized_embedding_supported(format));
    }
    let shape = leone::AttentionShape::new(4, 2, 256, 9).unwrap();
    assert!(backend.hybrid_attention_supported(shape, leone::KvCacheDtype::F16));
    assert!(!backend.hybrid_attention_supported(shape, leone::KvCacheDtype::F32));
    assert!(!backend.hybrid_attention_supported(shape, leone::KvCacheDtype::Q8));
    let wide = leone::AttentionShape::new(4, 2, 257, 9).unwrap();
    assert!(!backend.hybrid_attention_supported(wide, leone::KvCacheDtype::F16));
    let large = leone::AttentionShape::new(4, 2, 256, u32::MAX as usize).unwrap();
    assert!(!backend.hybrid_attention_supported(large, leone::KvCacheDtype::F16));
    backend.set_attention_path(leone_metal::MetalAttentionPath::FixedTilePerRow);
    assert!(!backend.hybrid_attention_supported(shape, leone::KvCacheDtype::F16));
    let bounded = leone::AttentionShape::new(4, 2, 128, 9).unwrap();
    assert!(backend.hybrid_attention_supported(bounded, leone::KvCacheDtype::F16));
}

#[test]
fn numerical_status_obeys_memory_budget_and_is_reused_between_launches() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let input = upload_f32(&mut backend, &[2.0; 4]);
    let gate = upload_f32(&mut backend, &[0.0; 4]);
    let mut output = upload_f32(&mut backend, &[42.0; 4]);
    let shape = VectorShape::new(1, 4).unwrap();
    let initial = backend.memory_accounting();
    backend
        .set_memory_budget(leone::MemoryBudget::limited(initial.live_bytes).unwrap())
        .unwrap();
    assert!(matches!(
        backend.sigmoid_gate(&input, &gate, &mut output, shape),
        Err(leone::BackendError::Memory(
            leone::MemoryError::BudgetExceeded { .. }
        ))
    ));
    assert_eq!(read_f32(&mut backend, &output, 4), [42.0; 4]);
    backend
        .set_memory_budget(leone::MemoryBudget::limited(initial.live_bytes + 4).unwrap())
        .unwrap();
    for _ in 0..8 {
        backend
            .sigmoid_gate(&input, &gate, &mut output, shape)
            .unwrap();
    }
    assert_eq!(read_f32(&mut backend, &output, 4), [1.0; 4]);
    let accounting = backend.memory_accounting();
    assert_eq!(accounting.live_bytes, initial.live_bytes + 4);
    assert_eq!(accounting.allocations, initial.allocations + 1);
    let scratch = accounting.classes[&leone::MemoryClass::BackendScratch];
    assert_eq!(scratch.live_bytes, 4);
    assert_eq!(scratch.live_allocations, 1);
}

#[test]
fn invalid_sigmoid_input_preserves_all_outputs_until_error_is_reported() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let shape = VectorShape::new(3, 257).unwrap();
    let count = shape.elements().unwrap();
    let valid = upload_f32(&mut backend, &vec![1.0; count]);
    let gate = upload_f32(&mut backend, &vec![0.0; count]);
    let mut values = vec![1.0; count];
    values[count - 1] = f32::NAN;
    let invalid = upload_f32(&mut backend, &values);
    let mut output = upload_f32(&mut backend, &vec![42.0; count]);
    backend
        .sigmoid_gate(&invalid, &gate, &mut output, shape)
        .unwrap();
    backend
        .sigmoid_gate(&valid, &gate, &mut output, shape)
        .unwrap();
    assert!(backend
        .synchronize()
        .unwrap_err()
        .to_string()
        .contains("arithmetic inputs must be finite"));
    assert_eq!(read_f32(&mut backend, &output, count), vec![42.0; count]);
    backend
        .sigmoid_gate(&valid, &gate, &mut output, shape)
        .unwrap();
    assert_eq!(read_f32(&mut backend, &output, count), vec![0.5; count]);
}

#[test]
fn rejected_norm_operands_preserve_every_row() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    for operand in 0..3 {
        invalid_norm_case(&mut backend, operand);
    }
}

fn invalid_norm_case(backend: &mut MetalBackend, operand: usize) {
    let shape = VectorShape::new(3, 257).unwrap();
    let count = shape.elements().unwrap();
    let mut values = [
        vec![1.0; count],
        vec![1.0; count],
        vec![1.0; shape.columns()],
    ];
    *values[operand].last_mut().unwrap() = f32::INFINITY;
    let input = upload_f32(backend, &values[0]);
    let gate = upload_f32(backend, &values[1]);
    let weights = upload_f32(backend, &values[2]);
    let mut output = upload_f32(backend, &vec![42.0; count]);
    backend
        .gated_rms_norm(&input, &gate, &weights, &mut output, shape, 1e-6)
        .unwrap();
    assert!(backend
        .synchronize()
        .unwrap_err()
        .to_string()
        .contains("arithmetic inputs must be finite"));
    assert_eq!(read_f32(backend, &output, count), vec![42.0; count]);
    if operand != 1 {
        let rope = HeadNormRopeShape::new(3, 257, 64, 1e7, [11, 11, 10], 1e-6).unwrap();
        backend
            .head_norm_rope(
                &input,
                &weights,
                &mut output,
                rope,
                MropePosition::Axes([0; 3]),
            )
            .unwrap();
        assert!(backend.synchronize().is_err());
        assert_eq!(read_f32(backend, &output, count), vec![42.0; count]);
    }
}

#[test]
fn invalid_recurrent_gate_inputs_preserve_both_outputs() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    for operand in 0..4 {
        invalid_gate_case(
            &mut backend,
            operand,
            f32::NAN,
            "arithmetic inputs must be finite",
        );
    }
    invalid_gate_case(
        &mut backend,
        2,
        0.1,
        "negative exponential entries must be nonpositive",
    );
}

fn invalid_gate_case(backend: &mut MetalBackend, operand: usize, value: f32, message: &str) {
    let layout = layout(HeadOrder::GgufTiled, 5);
    let mut values = [vec![1.0; 6], vec![1.0; 6], vec![-1.0; 6], vec![0.0; 6]];
    values[operand][5] = value;
    let inputs = GateBuffers::new(backend, values.each_ref().map(Vec::as_slice), layout);
    let mut decay = upload_f32(backend, &[42.0; 6]);
    let mut beta = upload_f32(backend, &[42.0; 6]);
    backend
        .recurrent_gates(inputs.borrow(), &mut decay, &mut beta, layout)
        .unwrap();
    assert!(backend
        .synchronize()
        .unwrap_err()
        .to_string()
        .contains(message));
    assert_eq!(read_f32(backend, &decay, 6), [42.0; 6]);
    assert_eq!(read_f32(backend, &beta, 6), [42.0; 6]);
}

#[test]
fn recurrent_decay_accepts_negative_infinity_and_rejects_zero_times_infinity() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let layout = layout(HeadOrder::Grouped, 5);
    let alpha = [f32::MAX; 6];
    let projection = [0.0; 6];
    let negative = [-1.0; 6];
    let zero = [0.0; 6];
    let valid = GateBuffers::new(
        &mut backend,
        [&alpha, &projection, &negative, &alpha],
        layout,
    );
    let invalid = GateBuffers::new(&mut backend, [&alpha, &projection, &zero, &alpha], layout);
    let mut decay = upload_f32(&mut backend, &[42.0; 6]);
    let mut beta = upload_f32(&mut backend, &[42.0; 6]);
    backend
        .recurrent_gates(valid.borrow(), &mut decay, &mut beta, layout)
        .unwrap();
    assert_eq!(read_f32(&mut backend, &decay, 6), [f32::NEG_INFINITY; 6]);
    assert_eq!(read_f32(&mut backend, &beta, 6), [0.5; 6]);
    backend
        .recurrent_gates(invalid.borrow(), &mut decay, &mut beta, layout)
        .unwrap();
    assert!(backend
        .synchronize()
        .unwrap_err()
        .to_string()
        .contains("computed log decay contains NaN"));
    assert_eq!(read_f32(&mut backend, &decay, 6), [f32::NEG_INFINITY; 6]);
}

#[test]
fn finite_square_sum_overflow_preserves_normalization_order() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let input = upload_f32(&mut backend, &[f32::MAX; 4]);
    let weights = upload_f32(&mut backend, &[2.0; 4]);
    let gate = upload_f32(&mut backend, &[1.0; 4]);
    let mut output = upload_f32(&mut backend, &[42.0; 4]);
    backend
        .gated_rms_norm(
            &input,
            &gate,
            &weights,
            &mut output,
            VectorShape::new(1, 4).unwrap(),
            1e-6,
        )
        .unwrap();
    assert_eq!(read_f32(&mut backend, &output, 4), [0.0; 4]);
    let shape = HeadNormRopeShape::new(1, 4, 2, 1e7, [1, 0, 0], 1e-6).unwrap();
    backend
        .head_norm_rope(
            &input,
            &weights,
            &mut output,
            shape,
            MropePosition::Axes([0; 3]),
        )
        .unwrap();
    assert_eq!(read_f32(&mut backend, &output, 4), [0.0; 4]);
}

#[test]
fn arithmetic_output_failure_surfaces_before_host_read_and_then_clears() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let input = upload_f32(&mut backend, &[1.0; 4]);
    let large = upload_f32(&mut backend, &[f32::MAX; 4]);
    let valid_gate = upload_f32(&mut backend, &[1.0; 4]);
    let mut output = upload_f32(&mut backend, &[42.0; 4]);
    let shape = VectorShape::new(1, 4).unwrap();
    backend
        .gated_rms_norm(&input, &large, &large, &mut output, shape, 1e-6)
        .unwrap();
    let mut host = [99.0; 4];
    assert!(backend
        .read_f32(&output, &mut host)
        .unwrap_err()
        .to_string()
        .contains("arithmetic output must be finite"));
    assert_eq!(host, [99.0; 4]);
    backend
        .gated_rms_norm(&input, &valid_gate, &input, &mut output, shape, 1e-6)
        .unwrap();
    assert!(read_f32(&mut backend, &output, 4)
        .iter()
        .all(|value| value.is_finite()));
}

#[test]
fn invalid_phase_storage_shape_and_owner_fail_before_writes() {
    let Some(mut backend) = metal_backend() else {
        return;
    };
    let input = upload_f32(&mut backend, &[1.0; 24]);
    let weights = upload_f32(&mut backend, &[1.0; 24]);
    let mut output = upload_f32(&mut backend, &[42.0; 24]);
    let shape = HeadNormRopeShape::new(1, 24, 24, f32::from_bits(1), [4, 4, 4], 1e-6).unwrap();
    backend
        .head_norm_rope(
            &input,
            &weights,
            &mut output,
            shape,
            MropePosition::Axes([1; 3]),
        )
        .unwrap();
    assert!(backend
        .synchronize()
        .unwrap_err()
        .to_string()
        .contains("rotary phase must be finite"));
    assert_eq!(read_f32(&mut backend, &output, 24), [42.0; 24]);
    let wrong = upload_u32(&mut backend, &[1; 24]);
    let shape = VectorShape::new(1, 24).unwrap();
    assert!(backend
        .sigmoid_gate(&wrong, &input, &mut output, shape)
        .is_err());
    assert!(backend
        .sigmoid_gate(
            &input,
            &weights,
            &mut output,
            VectorShape::new(2, 24).unwrap()
        )
        .is_err());
    let mut other = MetalBackend::new().unwrap();
    let foreign = upload_f32(&mut other, &[1.0; 24]);
    assert!(backend
        .sigmoid_gate(&foreign, &input, &mut output, shape)
        .is_err());
    assert_eq!(read_f32(&mut backend, &output, 24), [42.0; 24]);
}
