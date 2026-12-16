use super::*;

struct UploadedInputs {
    query: CpuBuffer,
    key: CpuBuffer,
    value: CpuBuffer,
    decay: CpuBuffer,
    beta: CpuBuffer,
}

impl UploadedInputs {
    fn new(backend: &mut CpuBackend, inputs: &Inputs) -> Self {
        Self {
            query: upload(backend, &inputs.query),
            key: upload(backend, &inputs.key),
            value: upload(backend, &inputs.value),
            decay: upload(backend, &inputs.decay),
            beta: upload(backend, &inputs.beta),
        }
    }

    fn step(&self) -> GatedDeltaStep<'_, CpuBuffer> {
        GatedDeltaStep {
            query: &self.query,
            key: &self.key,
            value: &self.value,
            log_decay: &self.decay,
            beta: &self.beta,
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn separate_delta_matches_independent_affine_oracle(
        key_heads in 1_usize..4,
        group in 1_usize..4,
        key_dim in 1_usize..5,
        value_dim in 1_usize..5,
        tokens in 1_usize..9,
        seed in 0_usize..100,
    ) {
        let shape = GatedDeltaShape::new(key_heads, key_heads * group, key_dim, value_dim).unwrap();
        check_delta_transitions(shape, tokens, seed);
    }
}

fn check_delta_transitions(shape: GatedDeltaShape, tokens: usize, seed: usize) {
    let mut backend = CpuBackend::new();
    let initial = values(shape.state_elements(), seed);
    let mut previous = upload(&mut backend, &initial);
    let mut next = upload(&mut backend, &vec![f32::NAN; shape.state_elements()]);
    let mut output = upload(&mut backend, &vec![f32::NAN; shape.value_elements()]);
    let mut reference: Vec<_> = initial.iter().copied().map(f64::from).collect();
    for token in 0..tokens {
        let inputs = Inputs::new(shape, seed + token);
        let buffers = UploadedInputs::new(&mut backend, &inputs);
        let before = previous.f32().unwrap().to_vec();
        let memory = backend.memory_accounting();
        backend.fail_allocations_after(0);
        backend
            .recurrent_gated_delta_into(buffers.step(), &previous, &mut next, &mut output, shape)
            .unwrap();
        backend.clear_allocation_failure();
        assert_eq!(backend.memory_accounting(), memory);
        assert_eq!(previous.f32().unwrap(), before);
        let (expected_state, expected_output) = affine_oracle(&inputs, &reference, shape);
        assert_near(next.f32().unwrap(), &expected_state);
        assert_near(output.f32().unwrap(), &expected_output);
        reference = expected_state;
        std::mem::swap(&mut previous, &mut next);
    }
}

#[test]
fn separate_delta_preserves_destinations_for_invalid_late_gate() {
    let mut backend = CpuBackend::new();
    let shape = GatedDeltaShape::new(1, 3, 2, 2).unwrap();
    let mut inputs = Inputs::new(shape, 9);
    inputs.beta[2] = f32::NAN;
    let buffers = UploadedInputs::new(&mut backend, &inputs);
    let previous = upload(&mut backend, &[7.0; 12]);
    let mut next = upload(&mut backend, &[11.0; 12]);
    let mut output = upload(&mut backend, &[13.0; 6]);
    assert!(backend
        .recurrent_gated_delta_into(buffers.step(), &previous, &mut next, &mut output, shape)
        .is_err());
    assert_eq!(previous.f32().unwrap(), &[7.0; 12]);
    assert_eq!(next.f32().unwrap(), &[11.0; 12]);
    assert_eq!(output.f32().unwrap(), &[13.0; 6]);
}

#[test]
fn separate_delta_checks_all_state_and_output_layouts_before_writes() {
    for lengths in [(3, 4, 2), (4, 3, 2), (4, 4, 1)] {
        invalid_delta_extents(lengths);
    }
}

fn invalid_delta_extents((before, after, count): (usize, usize, usize)) {
    let mut backend = CpuBackend::new();
    let shape = GatedDeltaShape::new(1, 1, 2, 2).unwrap();
    let inputs = UploadedInputs::new(&mut backend, &Inputs::new(shape, 2));
    let previous = upload(&mut backend, &vec![7.0; before]);
    let mut next = upload(&mut backend, &vec![11.0; after]);
    let mut output = upload(&mut backend, &vec![13.0; count]);
    assert!(backend
        .recurrent_gated_delta_into(inputs.step(), &previous, &mut next, &mut output, shape)
        .is_err());
    assert_eq!(previous.f32().unwrap(), vec![7.0; before]);
    assert_eq!(next.f32().unwrap(), vec![11.0; after]);
    assert_eq!(output.f32().unwrap(), vec![13.0; count]);
}

#[test]
fn separate_delta_matches_in_place_bits_for_gate_extremes() {
    let mut backend = CpuBackend::new();
    let shape = GatedDeltaShape::new(2, 6, 3, 4).unwrap();
    let mut inputs = Inputs::new(shape, 5);
    inputs.beta = vec![0.0, 0.5, 1.0, 0.0, 0.5, 1.0];
    inputs.decay = vec![0.0, -1.0, f32::NEG_INFINITY, 0.0, -1.0, f32::NEG_INFINITY];
    let buffers = UploadedInputs::new(&mut backend, &inputs);
    let initial = values(shape.state_elements(), 17);
    let previous = upload(&mut backend, &initial);
    let mut in_place = upload(&mut backend, &initial);
    let mut next = upload(&mut backend, &vec![f32::NAN; shape.state_elements()]);
    let mut output = upload(&mut backend, &vec![f32::NAN; shape.value_elements()]);
    let mut expected = upload(&mut backend, &vec![f32::NAN; shape.value_elements()]);
    backend
        .recurrent_gated_delta(buffers.step(), &mut in_place, &mut expected, shape)
        .unwrap();
    backend
        .recurrent_gated_delta_into(buffers.step(), &previous, &mut next, &mut output, shape)
        .unwrap();
    assert_eq!(next.f32().unwrap(), in_place.f32().unwrap());
    assert_eq!(output.f32().unwrap(), expected.f32().unwrap());
}

#[test]
fn separate_convolution_matches_direct_finite_sum_without_allocations() {
    for width in [1, 2, 4] {
        check_convolution_transitions(width);
    }
}

fn check_convolution_transitions(width: usize) {
    let shape = CausalConvShape::new(3, width).unwrap();
    let mut backend = CpuBackend::new();
    let weights = values(shape.state_elements(), 3);
    let kernel = upload(&mut backend, &weights);
    let rows: Vec<_> = (0..9).map(|seed| values(shape.channels(), seed)).collect();
    let mut previous = upload(&mut backend, &vec![0.0; shape.state_elements()]);
    let mut next = upload(&mut backend, &vec![f32::NAN; shape.state_elements()]);
    let mut output = upload(&mut backend, &[f32::NAN; 3]);
    for time in 0..rows.len() {
        let input = upload(&mut backend, &rows[time]);
        let before = previous.f32().unwrap().to_vec();
        let memory = backend.memory_accounting();
        backend.fail_allocations_after(0);
        backend
            .causal_conv_silu_into(&input, &kernel, &previous, &mut next, &mut output, shape)
            .unwrap();
        backend.clear_allocation_failure();
        assert_eq!(backend.memory_accounting(), memory);
        assert_eq!(previous.f32().unwrap(), before);
        assert_near(
            output.f32().unwrap(),
            &convolution_oracle(&rows, &weights, time, shape),
        );
        check_history(next.f32().unwrap(), &rows, time, shape);
        std::mem::swap(&mut previous, &mut next);
    }
}

fn check_history(history: &[f32], rows: &[Vec<f32>], time: usize, shape: CausalConvShape) {
    for (index, value) in history.iter().enumerate() {
        let channel = index / shape.kernel_width();
        let lag = shape.kernel_width() - 1 - index % shape.kernel_width();
        let expected = time
            .checked_sub(lag)
            .map_or(0.0, |position| rows[position][channel]);
        assert_eq!(*value, expected);
    }
}

#[test]
fn separate_convolution_checks_all_buffers_before_writes() {
    for lengths in [
        (1, 4, 4, 4, 2),
        (2, 3, 4, 4, 2),
        (2, 4, 3, 4, 2),
        (2, 4, 4, 3, 2),
        (2, 4, 4, 4, 1),
    ] {
        invalid_convolution_extents(lengths);
    }
}

fn invalid_convolution_extents(
    (values, weights, before, after, count): (usize, usize, usize, usize, usize),
) {
    let mut backend = CpuBackend::new();
    let shape = CausalConvShape::new(2, 2).unwrap();
    let input = upload(&mut backend, &vec![1.0; values]);
    let kernel = upload(&mut backend, &vec![2.0; weights]);
    let previous = upload(&mut backend, &vec![7.0; before]);
    let mut next = upload(&mut backend, &vec![11.0; after]);
    let mut output = upload(&mut backend, &vec![13.0; count]);
    assert!(backend
        .causal_conv_silu_into(&input, &kernel, &previous, &mut next, &mut output, shape)
        .is_err());
    assert_eq!(previous.f32().unwrap(), vec![7.0; before]);
    assert_eq!(next.f32().unwrap(), vec![11.0; after]);
    assert_eq!(output.f32().unwrap(), vec![13.0; count]);
}

#[test]
fn separate_transitions_reject_non_fp32_state_before_writes() {
    let mut backend = CpuBackend::new();
    let source = backend.allocate(BufferLayout::u32(1).unwrap()).unwrap();
    let one = upload(&mut backend, &[1.0]);
    let zero = upload(&mut backend, &[0.0]);
    let mut next = upload(&mut backend, &[11.0]);
    let mut output = upload(&mut backend, &[13.0]);
    assert!(backend
        .causal_conv_silu_into(
            &one,
            &one,
            &source,
            &mut next,
            &mut output,
            CausalConvShape::new(1, 1).unwrap()
        )
        .is_err());
    let step = GatedDeltaStep {
        query: &one,
        key: &one,
        value: &one,
        log_decay: &zero,
        beta: &one,
    };
    assert!(backend
        .recurrent_gated_delta_into(
            step,
            &source,
            &mut next,
            &mut output,
            GatedDeltaShape::new(1, 1, 1, 1).unwrap()
        )
        .is_err());
    assert_eq!(next.f32().unwrap(), &[11.0]);
    assert_eq!(output.f32().unwrap(), &[13.0]);
}
