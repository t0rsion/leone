use leone::{Backend, BufferLayout, CausalConvShape, GatedDeltaShape, GatedDeltaStep};
mod oracle_support;
#[path = "recurrent/transitions.rs"]
mod transitions;
use leone_metal::{MetalBackend, MetalBuffer};
use oracle_support::metal_backend;
use std::error::Error;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn upload(backend: &mut MetalBackend, values: &[f32]) -> TestResult<MetalBuffer> {
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    Ok(backend.upload(BufferLayout::f32(values.len())?, &bytes)?)
}

fn read(backend: &mut MetalBackend, buffer: &MetalBuffer, count: usize) -> TestResult<Vec<f32>> {
    let mut values = vec![0.0; count];
    backend.read_f32(buffer, &mut values)?;
    Ok(values)
}

fn values(count: usize, seed: usize) -> Vec<f32> {
    (0..count)
        .map(|i| ((i * 37 + seed * 19) % 127) as f32 / 100.0 - 0.63)
        .collect()
}

fn assert_close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(actual) - expected).abs() <= 2e-5 * expected.abs().max(1.0),
            "element {index}: {actual} vs {expected}"
        );
    }
}

struct Inputs {
    query: Vec<f32>,
    key: Vec<f32>,
    value: Vec<f32>,
    decay: Vec<f32>,
    beta: Vec<f32>,
}

impl Inputs {
    fn new(shape: GatedDeltaShape, seed: usize) -> Self {
        Self {
            query: values(shape.query_elements(), seed),
            key: values(shape.query_elements(), seed + 1),
            value: values(shape.value_elements(), seed + 2),
            decay: (0..shape.value_heads())
                .map(|i| -(((i + seed) % 9) as f32) / 4.0)
                .collect(),
            beta: (0..shape.value_heads())
                .map(|i| ((i + seed) % 7) as f32 / 6.0)
                .collect(),
        }
    }

    fn device(&self, backend: &mut MetalBackend) -> TestResult<DeviceInputs> {
        Ok(DeviceInputs {
            query: upload(backend, &self.query)?,
            key: upload(backend, &self.key)?,
            value: upload(backend, &self.value)?,
            decay: upload(backend, &self.decay)?,
            beta: upload(backend, &self.beta)?,
        })
    }
}

struct DeviceInputs {
    query: MetalBuffer,
    key: MetalBuffer,
    value: MetalBuffer,
    decay: MetalBuffer,
    beta: MetalBuffer,
}

impl DeviceInputs {
    fn step(&self) -> GatedDeltaStep<'_, MetalBuffer> {
        GatedDeltaStep {
            query: &self.query,
            key: &self.key,
            value: &self.value,
            log_decay: &self.decay,
            beta: &self.beta,
        }
    }
}

fn normalized(input: &[f32]) -> Vec<f64> {
    let norm = (input.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() + 1e-6).sqrt();
    input.iter().map(|x| f64::from(*x) / norm).collect()
}

// The oracle applies the dense affine state transition in FP64.
// It does not compute the kernel's decayed-state prediction or correction.
fn oracle(inputs: &Inputs, previous: &[f64], shape: GatedDeltaShape) -> (Vec<f64>, Vec<f64>) {
    let mut state = vec![0.0; previous.len()];
    let mut output = vec![0.0; shape.value_elements()];
    for head in 0..shape.value_heads() {
        let key_head = head / (shape.value_heads() / shape.key_heads());
        let key_range = key_head * shape.key_dim()..(key_head + 1) * shape.key_dim();
        let key = normalized(&inputs.key[key_range.clone()]);
        let query = normalized(&inputs.query[key_range]);
        let width = shape.key_dim() * shape.value_dim();
        let before = &previous[head * width..(head + 1) * width];
        let after = &mut state[head * width..(head + 1) * width];
        affine_head(
            &key,
            &inputs.value[head * shape.value_dim()..(head + 1) * shape.value_dim()],
            before,
            after,
            f64::from(inputs.decay[head]).exp(),
            f64::from(inputs.beta[head]),
        );
        for column in 0..shape.value_dim() {
            output[head * shape.value_dim() + column] = query
                .iter()
                .enumerate()
                .map(|(row, q)| q * after[row * shape.value_dim() + column])
                .sum::<f64>()
                / (shape.key_dim() as f64).sqrt();
        }
    }
    (state, output)
}

fn affine_head(
    key: &[f64],
    value: &[f32],
    before: &[f64],
    after: &mut [f64],
    decay: f64,
    beta: f64,
) {
    for row in 0..key.len() {
        for column in 0..value.len() {
            let transformed = key
                .iter()
                .enumerate()
                .map(|(inner, k)| {
                    let coefficient = decay * (f64::from(row == inner) - beta * key[row] * k);
                    coefficient * before[inner * value.len() + column]
                })
                .sum::<f64>();
            after[row * value.len() + column] =
                transformed + beta * key[row] * f64::from(value[column]);
        }
    }
}

#[test]
fn gated_delta_matches_dense_f64_oracle() -> TestResult {
    if metal_backend().is_none() {
        return Ok(());
    }
    for (heads, values, key_dim, value_dim, steps) in
        [(2, 6, 3, 5, 7), (1, 2, 9, 2, 7), (16, 48, 128, 128, 2)]
    {
        delta_case(
            GatedDeltaShape::new(heads, values, key_dim, value_dim)?,
            steps,
        )?;
    }
    Ok(())
}

fn delta_case(shape: GatedDeltaShape, steps: usize) -> TestResult {
    let mut backend = MetalBackend::new()?;
    assert!(backend.recurrent_supported());
    let initial = values(shape.state_elements(), 17);
    let mut state = upload(&mut backend, &initial)?;
    let mut output = upload(&mut backend, &vec![42.0; shape.value_elements()])?;
    let mut expected: Vec<_> = initial.iter().map(|x| f64::from(*x)).collect();
    for seed in 0..steps {
        let inputs = Inputs::new(shape, seed);
        let device = inputs.device(&mut backend)?;
        backend.recurrent_gated_delta(device.step(), &mut state, &mut output, shape)?;
        let (next, result) = oracle(&inputs, &expected, shape);
        assert_close(&read(&mut backend, &state, shape.state_elements())?, &next);
        assert_close(
            &read(&mut backend, &output, shape.value_elements())?,
            &result,
        );
        expected = next;
    }
    Ok(())
}

#[test]
fn gated_delta_zero_norm_and_gate_edges_match_oracle() -> TestResult {
    if metal_backend().is_none() {
        return Ok(());
    }
    let shape = GatedDeltaShape::new(2, 6, 7, 5)?;
    let mut inputs = Inputs::new(shape, 3);
    inputs.query[..7].fill(0.0);
    inputs.key[7..].fill(0.0);
    inputs.decay = vec![0.0, -0.0, f32::NEG_INFINITY, -1000.0, -1e-30, -1.0];
    inputs.beta = vec![0.0, 1.0, 0.0, 1.0, 0.5, 0.75];
    single_delta_case(&inputs, shape)
}

fn single_delta_case(inputs: &Inputs, shape: GatedDeltaShape) -> TestResult {
    let mut backend = MetalBackend::new()?;
    let initial = values(shape.state_elements(), 5);
    let mut first = upload(&mut backend, &initial)?;
    let mut repeated = upload(&mut backend, &initial)?;
    let mut output = backend.allocate(BufferLayout::f32(shape.value_elements())?)?;
    let device = inputs.device(&mut backend)?;
    backend.recurrent_gated_delta(device.step(), &mut first, &mut output, shape)?;
    backend.recurrent_gated_delta(device.step(), &mut repeated, &mut output, shape)?;
    check_delta_result(
        &mut backend,
        &first,
        &repeated,
        &output,
        inputs,
        &initial,
        shape,
    )
}

fn check_delta_result(
    backend: &mut MetalBackend,
    state: &MetalBuffer,
    repeated: &MetalBuffer,
    output: &MetalBuffer,
    inputs: &Inputs,
    initial: &[f32],
    shape: GatedDeltaShape,
) -> TestResult {
    let expected = oracle(
        inputs,
        &initial.iter().map(|x| f64::from(*x)).collect::<Vec<_>>(),
        shape,
    );
    let first = read(backend, state, shape.state_elements())?;
    assert_eq!(first, read(backend, repeated, shape.state_elements())?);
    assert_close(&first, &expected.0);
    assert_close(&read(backend, output, shape.value_elements())?, &expected.1);
    Ok(())
}

#[test]
fn invalid_gates_report_at_sync_without_state_writes() -> TestResult {
    if metal_backend().is_none() {
        return Ok(());
    }
    for (decay, beta, message) in [
        (0.1, 0.5, "log decay"),
        (f32::NAN, 0.5, "log decay"),
        (f32::INFINITY, 0.5, "log decay"),
        (-1.0, -0.1, "beta entries"),
        (-1.0, 1.1, "beta entries"),
        (-1.0, f32::NAN, "beta entries"),
        (-1.0, f32::INFINITY, "beta entries"),
    ] {
        invalid_gate_case(decay, beta, message)?;
    }
    Ok(())
}

fn invalid_gate_case(decay: f32, beta: f32, message: &str) -> TestResult {
    let shape = GatedDeltaShape::new(2, 6, 3, 5)?;
    let mut backend = MetalBackend::new()?;
    let initial = values(shape.state_elements(), 4);
    let mut state = upload(&mut backend, &initial)?;
    let mut output = upload(&mut backend, &vec![42.0; shape.value_elements()])?;
    let valid = Inputs::new(shape, 1).device(&mut backend)?;
    let mut inputs = Inputs::new(shape, 1);
    inputs.decay[5] = decay;
    inputs.beta[5] = beta;
    invalid_gate_dispatch(
        &mut backend,
        &inputs,
        &valid,
        &mut state,
        &mut output,
        shape,
        message,
    )?;
    assert_eq!(initial, read(&mut backend, &state, shape.state_elements())?);
    assert_eq!(
        vec![42.0; shape.value_elements()],
        read(&mut backend, &output, shape.value_elements())?
    );
    backend.recurrent_gated_delta(valid.step(), &mut state, &mut output, shape)?;
    backend.synchronize()?;
    assert_ne!(initial, read(&mut backend, &state, shape.state_elements())?);
    Ok(())
}

fn invalid_gate_dispatch(
    backend: &mut MetalBackend,
    inputs: &Inputs,
    valid: &DeviceInputs,
    state: &mut MetalBuffer,
    output: &mut MetalBuffer,
    shape: GatedDeltaShape,
    message: &str,
) -> TestResult {
    let invalid = inputs.device(backend)?;
    backend.recurrent_gated_delta(invalid.step(), state, output, shape)?;
    backend.recurrent_gated_delta(valid.step(), state, output, shape)?;
    assert!(backend
        .synchronize()
        .unwrap_err()
        .to_string()
        .contains(message));
    Ok(())
}

#[test]
fn causal_convolution_matches_f64_oracle_and_exact_history() -> TestResult {
    if metal_backend().is_none() {
        return Ok(());
    }
    for (channels, width) in [(37, 1), (37, 4), (37, 9), (10_240, 4)] {
        convolution_case(CausalConvShape::new(channels, width)?)?;
    }
    Ok(())
}

fn convolution_case(shape: CausalConvShape) -> TestResult {
    let mut backend = MetalBackend::new()?;
    let weights = values(shape.state_elements(), 11);
    let mut expected = values(shape.state_elements(), 29);
    let weights_device = upload(&mut backend, &weights)?;
    let mut history = upload(&mut backend, &expected)?;
    let mut output = backend.allocate(BufferLayout::f32(shape.channels())?)?;
    for seed in 0..7 {
        let input = values(shape.channels(), seed);
        let input_device = upload(&mut backend, &input)?;
        backend.causal_conv_silu(
            &input_device,
            &weights_device,
            &mut history,
            &mut output,
            shape,
        )?;
        let result = convolution_oracle(&input, &weights, &mut expected, shape);
        assert_close(&read(&mut backend, &output, shape.channels())?, &result);
        assert_eq!(
            read(&mut backend, &history, shape.state_elements())?,
            expected
        );
    }
    Ok(())
}

fn convolution_oracle(
    input: &[f32],
    weights: &[f32],
    history: &mut [f32],
    shape: CausalConvShape,
) -> Vec<f64> {
    let width = shape.kernel_width();
    let mut output = vec![0.0; shape.channels()];
    for channel in 0..shape.channels() {
        let before = history[channel * width..(channel + 1) * width].to_vec();
        let row = &mut history[channel * width..(channel + 1) * width];
        row[..width - 1].copy_from_slice(&before[1..]);
        row[width - 1] = input[channel];
        let sum = row
            .iter()
            .zip(&weights[channel * width..(channel + 1) * width])
            .map(|(x, w)| f64::from(*x) * f64::from(*w))
            .sum::<f64>();
        output[channel] = sum / (1.0 + (-sum).exp());
    }
    output
}

#[test]
fn recurrent_shape_errors_precede_device_writes() -> TestResult {
    if metal_backend().is_none() {
        return Ok(());
    }
    let shape = GatedDeltaShape::new(2, 6, 3, 5)?;
    for invalid in 0..7 {
        short_delta_case(shape, invalid)?;
    }
    Ok(())
}

fn short_delta_case(shape: GatedDeltaShape, invalid: usize) -> TestResult {
    let mut backend = MetalBackend::new()?;
    let mut inputs = Inputs::new(shape, 2).device(&mut backend)?;
    let initial = vec![17.0; shape.state_elements()];
    let mut state = upload(&mut backend, &initial)?;
    let mut output = upload(&mut backend, &vec![42.0; shape.value_elements()])?;
    replace_short_buffer(&mut backend, &mut inputs, &mut state, &mut output, invalid)?;
    let error = backend
        .recurrent_gated_delta(inputs.step(), &mut state, &mut output, shape)
        .unwrap_err();
    assert!(error.to_string().contains("expected"), "{error}");
    check_rejected_state(&mut backend, &state, &output, &initial, shape, invalid)
}

fn replace_short_buffer(
    backend: &mut MetalBackend,
    inputs: &mut DeviceInputs,
    state: &mut MetalBuffer,
    output: &mut MetalBuffer,
    invalid: usize,
) -> TestResult {
    let buffers = [
        &mut inputs.query,
        &mut inputs.key,
        &mut inputs.value,
        &mut inputs.decay,
        &mut inputs.beta,
        state,
        output,
    ];
    *buffers.into_iter().nth(invalid).unwrap() = upload(backend, &[42.0])?;
    Ok(())
}

fn check_rejected_state(
    backend: &mut MetalBackend,
    state: &MetalBuffer,
    output: &MetalBuffer,
    initial: &[f32],
    shape: GatedDeltaShape,
    invalid: usize,
) -> TestResult {
    backend.synchronize()?;
    if invalid != 5 {
        assert_eq!(read(backend, state, shape.state_elements())?, initial);
    }
    if invalid != 6 {
        assert_eq!(
            read(backend, output, shape.value_elements())?,
            vec![42.0; shape.value_elements()]
        );
    }
    Ok(())
}
