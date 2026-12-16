use super::*;

struct TransitionBuffers {
    previous: MetalBuffer,
    next: MetalBuffer,
    output: MetalBuffer,
}

impl TransitionBuffers {
    fn new(backend: &mut MetalBackend, previous: &[f32], outputs: usize) -> TestResult<Self> {
        Ok(Self {
            previous: upload(backend, previous)?,
            next: upload(backend, &vec![11.0; previous.len()])?,
            output: upload(backend, &vec![13.0; outputs])?,
        })
    }

    fn check_result(
        &self,
        backend: &mut MetalBackend,
        before: &[f32],
        next: &[f64],
        output: &[f64],
    ) -> TestResult {
        assert_eq!(read(backend, &self.previous, before.len())?, before);
        assert_close(&read(backend, &self.next, next.len())?, next);
        assert_close(&read(backend, &self.output, output.len())?, output);
        Ok(())
    }

    fn check_preserved(&self, backend: &mut MetalBackend, shape: GatedDeltaShape) -> TestResult {
        assert_eq!(
            read(backend, &self.previous, shape.state_elements())?,
            vec![7.0; shape.state_elements()]
        );
        assert_eq!(
            read(backend, &self.next, shape.state_elements())?,
            vec![11.0; shape.state_elements()]
        );
        assert_eq!(
            read(backend, &self.output, shape.value_elements())?,
            vec![13.0; shape.value_elements()]
        );
        Ok(())
    }

    fn replace_invalid(
        &mut self,
        backend: &mut MetalBackend,
        index: usize,
        wrong_storage: bool,
    ) -> TestResult {
        let layout = if wrong_storage {
            BufferLayout::u32(1)?
        } else {
            BufferLayout::f32(1)?
        };
        let buffers = [&mut self.previous, &mut self.next, &mut self.output];
        *buffers.into_iter().nth(index).unwrap() = backend.upload(layout, &42_u32.to_le_bytes())?;
        Ok(())
    }

    fn check_valid_destinations(&self, backend: &mut MetalBackend, invalid: usize) -> TestResult {
        if invalid != 1 {
            assert_eq!(read(backend, &self.next, 4)?, [11.0; 4]);
        }
        if invalid != 2 {
            assert_eq!(read(backend, &self.output, 2)?, [13.0; 2]);
        }
        Ok(())
    }
}

#[test]
fn separate_delta_matches_f64_without_changing_previous_or_allocating() -> TestResult {
    if metal_backend().is_none() {
        return Ok(());
    }
    for dimensions in [(2, 6, 3, 5), (2, 4, 7, 257), (1, 1, 257, 2)] {
        let (keys, heads, key_dim, value_dim) = dimensions;
        separate_delta_case(GatedDeltaShape::new(keys, heads, key_dim, value_dim)?)?;
    }
    Ok(())
}

fn separate_delta_case(shape: GatedDeltaShape) -> TestResult {
    let mut backend = MetalBackend::new()?;
    backend.prepare_recurrent_transitions()?;
    let initial = values(shape.state_elements(), 17);
    let mut buffers = TransitionBuffers::new(&mut backend, &initial, shape.value_elements())?;
    let mut expected: Vec<_> = initial.iter().copied().map(f64::from).collect();
    for seed in 0..5 {
        let input = Inputs::new(shape, seed);
        let device = input.device(&mut backend)?;
        let before = read(&mut backend, &buffers.previous, initial.len())?;
        let memory = backend.memory_accounting();
        backend.recurrent_gated_delta_into(
            device.step(),
            &buffers.previous,
            &mut buffers.next,
            &mut buffers.output,
            shape,
        )?;
        backend.synchronize()?;
        assert_eq!(backend.memory_accounting(), memory);
        let (state, result) = oracle(&input, &expected, shape);
        buffers.check_result(&mut backend, &before, &state, &result)?;
        expected = state;
        std::mem::swap(&mut buffers.previous, &mut buffers.next);
    }
    Ok(())
}

#[test]
fn separate_convolution_matches_f64_and_exact_history_without_allocating() -> TestResult {
    if metal_backend().is_none() {
        return Ok(());
    }
    for (channels, width) in [(37, 1), (37, 4), (10_240, 4)] {
        separate_convolution_case(CausalConvShape::new(channels, width)?)?;
    }
    Ok(())
}

fn separate_convolution_case(shape: CausalConvShape) -> TestResult {
    let mut backend = MetalBackend::new()?;
    backend.prepare_recurrent_transitions()?;
    let weights = values(shape.state_elements(), 11);
    let mut expected = values(shape.state_elements(), 29);
    let device_weights = upload(&mut backend, &weights)?;
    let mut buffers = TransitionBuffers::new(&mut backend, &expected, shape.channels())?;
    for seed in 0..3 {
        let input = values(shape.channels(), seed);
        let device_input = upload(&mut backend, &input)?;
        let before = expected.clone();
        let memory = backend.memory_accounting();
        backend.causal_conv_silu_into(
            &device_input,
            &device_weights,
            &buffers.previous,
            &mut buffers.next,
            &mut buffers.output,
            shape,
        )?;
        backend.synchronize()?;
        assert_eq!(backend.memory_accounting(), memory);
        let result = convolution_oracle(&input, &weights, &mut expected, shape);
        check_convolution(&mut backend, &buffers, &before, &expected, &result)?;
        std::mem::swap(&mut buffers.previous, &mut buffers.next);
    }
    Ok(())
}

fn check_convolution(
    backend: &mut MetalBackend,
    buffers: &TransitionBuffers,
    before: &[f32],
    expected: &[f32],
    result: &[f64],
) -> TestResult {
    assert_eq!(read(backend, &buffers.previous, before.len())?, before);
    assert_eq!(read(backend, &buffers.next, expected.len())?, expected);
    assert_close(&read(backend, &buffers.output, result.len())?, result);
    Ok(())
}

#[test]
fn recurrent_preparation_admits_status_once_before_destination_writes() -> TestResult {
    let Some(mut backend) = metal_backend() else {
        return Ok(());
    };
    let shape = GatedDeltaShape::new(1, 1, 2, 2)?;
    let input = Inputs::new(shape, 3).device(&mut backend)?;
    let mut buffers = TransitionBuffers::new(&mut backend, &[7.0; 4], 2)?;
    assert!(backend
        .recurrent_gated_delta_into(
            input.step(),
            &buffers.previous,
            &mut buffers.next,
            &mut buffers.output,
            shape
        )
        .unwrap_err()
        .to_string()
        .contains("numerical status is not prepared"));
    buffers.check_preserved(&mut backend, shape)?;
    check_status_admission(&mut backend)?;
    let prepared = backend.memory_accounting();
    backend.recurrent_gated_delta_into(
        input.step(),
        &buffers.previous,
        &mut buffers.next,
        &mut buffers.output,
        shape,
    )?;
    backend.synchronize()?;
    assert_eq!(backend.memory_accounting(), prepared);
    Ok(())
}

fn check_status_admission(backend: &mut MetalBackend) -> TestResult {
    let memory = backend.memory_accounting();
    backend.set_memory_budget(leone::MemoryBudget::limited(memory.live_bytes)?)?;
    assert!(backend.prepare_recurrent_transitions().is_err());
    let scratch = backend.recurrent_transition_scratch_bytes()?;
    assert_eq!(scratch, 4);
    backend.set_memory_budget(leone::MemoryBudget::limited(
        memory.live_bytes + scratch as u64,
    )?)?;
    backend.prepare_recurrent_transitions()?;
    let prepared = backend.memory_accounting();
    backend.prepare_recurrent_transitions()?;
    assert_eq!(backend.memory_accounting(), prepared);
    assert_eq!(prepared.live_bytes, memory.live_bytes + scratch as u64);
    assert_eq!(prepared.allocations, memory.allocations + 1);
    assert_eq!(backend.recurrent_transition_scratch_bytes()?, scratch);
    Ok(())
}

#[test]
fn repeated_preparation_preserves_pending_gate_errors_and_destinations() -> TestResult {
    let Some(mut backend) = metal_backend() else {
        return Ok(());
    };
    let shape = GatedDeltaShape::new(2, 6, 3, 5)?;
    backend.prepare_recurrent_transitions()?;
    let mut input = Inputs::new(shape, 2);
    let valid = input.device(&mut backend)?;
    input.beta[5] = f32::NAN;
    let invalid = input.device(&mut backend)?;
    let mut buffers = TransitionBuffers::new(
        &mut backend,
        &vec![7.0; shape.state_elements()],
        shape.value_elements(),
    )?;
    backend.recurrent_gated_delta_into(
        invalid.step(),
        &buffers.previous,
        &mut buffers.next,
        &mut buffers.output,
        shape,
    )?;
    backend.prepare_recurrent_transitions()?;
    backend.recurrent_gated_delta_into(
        valid.step(),
        &buffers.previous,
        &mut buffers.next,
        &mut buffers.output,
        shape,
    )?;
    assert!(backend
        .synchronize()
        .unwrap_err()
        .to_string()
        .contains("beta entries"));
    buffers.check_preserved(&mut backend, shape)?;
    Ok(())
}

#[test]
fn separate_state_layout_errors_preserve_all_destinations() -> TestResult {
    if metal_backend().is_none() {
        return Ok(());
    }
    for invalid in 0..3 {
        rejected_transition_case(invalid, false)?;
        rejected_transition_case(invalid, true)?;
    }
    Ok(())
}

fn rejected_transition_case(invalid: usize, wrong_storage: bool) -> TestResult {
    let mut backend = MetalBackend::new()?;
    backend.prepare_recurrent_transitions()?;
    let shape = GatedDeltaShape::new(1, 1, 2, 2)?;
    let input = Inputs::new(shape, 1).device(&mut backend)?;
    let mut buffers = TransitionBuffers::new(&mut backend, &[7.0; 4], 2)?;
    buffers.replace_invalid(&mut backend, invalid, wrong_storage)?;
    assert!(backend
        .recurrent_gated_delta_into(
            input.step(),
            &buffers.previous,
            &mut buffers.next,
            &mut buffers.output,
            shape
        )
        .is_err());
    reject_convolution(&mut backend, &mut buffers)?;
    backend.synchronize()?;
    buffers.check_valid_destinations(&mut backend, invalid)
}

fn reject_convolution(backend: &mut MetalBackend, buffers: &mut TransitionBuffers) -> TestResult {
    let conv = CausalConvShape::new(2, 2)?;
    let values = upload(backend, &[1.0; 2])?;
    let weights = upload(backend, &[1.0; 4])?;
    assert!(backend
        .causal_conv_silu_into(
            &values,
            &weights,
            &buffers.previous,
            &mut buffers.next,
            &mut buffers.output,
            conv
        )
        .is_err());
    Ok(())
}
