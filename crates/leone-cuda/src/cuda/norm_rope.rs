use super::*;

/// Device storage for one model's RoPE frequencies and current FP32 table.
#[derive(Debug)]
pub struct RopeScratch {
    pub(super) inverse_frequencies: DeviceBuffer<f64>,
    pub(super) table: DeviceBuffer<f32>,
    head_dim: usize,
    adjacent_pairs: bool,
}

impl RopeScratch {
    pub(crate) fn graph_owners(&self) -> [DeviceAllocationKeepalive; 2] {
        [self.inverse_frequencies.keepalive(), self.table.keepalive()]
    }

    /// Precomputes one inverse frequency per GPT-NeoX half pair.
    pub fn new(
        context: &Context,
        head_dim: usize,
        theta: f32,
        frequency_factors: Option<&[f32]>,
        adjacent_pairs: bool,
    ) -> Result<Self> {
        let pairs = validate_rope_parameters(head_dim, theta, frequency_factors)?;
        let inverse_frequencies =
            rope_inverse_frequencies(pairs, head_dim, theta, frequency_factors);
        let table_elements = checked_product(head_dim, 8, "verifier RoPE table elements")?;
        Ok(Self {
            inverse_frequencies: context
                .copy_to_device_class(&inverse_frequencies, MemoryClass::BackendScratch)?,
            table: context.alloc_class(table_elements, MemoryClass::BackendScratch)?,
            head_dim,
            adjacent_pairs,
        })
    }

    /// Fills the FP32 sine and cosine table for one host position.
    pub fn prepare(&mut self, stream: &Stream, position: usize) -> Result<()> {
        same_devices(
            stream.device,
            &[self.inverse_frequencies.device, self.table.device],
        )?;
        activate_device(stream.device)?;
        let pairs = self.head_dim / 2;
        // SAFETY: The input and output buffers each cover `pairs` frequency
        // entries. The table stores one adjacent cosine and sine pair.
        check(
            unsafe {
                ffi::ie_launch_prepare_rope_table(
                    self.inverse_frequencies.const_ptr(),
                    self.table.mut_ptr(),
                    pairs,
                    position,
                    stream.raw(),
                )
            },
            "prepare RoPE table",
        )
    }

    /// Fills the FP32 sine and cosine table from one device position.
    pub fn prepare_device_position(
        &mut self,
        stream: &Stream,
        position: &DeviceBuffer<u32>,
    ) -> Result<()> {
        exact_len("RoPE position", 1, position.len())?;
        same_devices(
            stream.device,
            &[
                self.inverse_frequencies.device,
                self.table.device,
                position.device,
            ],
        )?;
        activate_device(stream.device)?;
        let pairs = self.head_dim / 2;
        // SAFETY: The position contains one live scalar. Both table buffers
        // remain live through stream execution.
        check(
            unsafe {
                ffi::ie_launch_prepare_rope_table_device_position(
                    self.inverse_frequencies.const_ptr(),
                    self.table.mut_ptr(),
                    pairs,
                    position.const_ptr(),
                    stream.raw(),
                )
            },
            "prepare device-position RoPE table",
        )
    }

    pub(super) fn check(&self, stream: &Stream, head_dim: usize) -> Result<()> {
        if self.head_dim != head_dim {
            return Err(Error::SizeMismatch {
                name: "RoPE scratch head dimension",
                expected: head_dim,
                actual: self.head_dim,
            });
        }
        same_device(stream.device, self.table.device)
    }
}

fn validate_rope_parameters(
    head_dim: usize,
    theta: f32,
    frequency_factors: Option<&[f32]>,
) -> Result<usize> {
    validate_positive("RoPE theta", theta)?;
    if head_dim == 0 {
        return Err(Error::Zero {
            field: "RoPE head dimension",
        });
    }
    if !head_dim.is_multiple_of(2) {
        return Err(Error::NotDivisible {
            field: "RoPE head dimension",
            value: head_dim,
            divisor: 2,
        });
    }
    if head_dim > 512 {
        return Err(Error::TooLarge {
            field: "RoPE head dimension",
            value: head_dim,
            maximum: 512,
        });
    }
    let pairs = head_dim / 2;
    if let Some(factors) = frequency_factors {
        exact_len("RoPE frequency factors", pairs, factors.len())?;
        for &factor in factors {
            validate_positive("RoPE frequency factor", factor)?;
        }
    }
    Ok(pairs)
}

fn rope_inverse_frequencies(
    pairs: usize,
    head_dim: usize,
    theta: f32,
    frequency_factors: Option<&[f32]>,
) -> Vec<f64> {
    (0..pairs)
        .map(|pair| {
            let factor = frequency_factors
                .map(|factors| f64::from(factors[pair]))
                .unwrap_or(1.0);
            f64::from(theta).powf(-2.0 * pair as f64 / head_dim as f64) / factor
        })
        .collect()
}

/// Launches RMSNorm over dense rows.
pub fn rms_norm(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    weight: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: VectorShape,
    epsilon: f32,
) -> Result<()> {
    validate_positive("epsilon", epsilon)?;
    capacity("RMSNorm input", shape.elements(), input.len())?;
    exact_len("RMSNorm weight", shape.columns(), weight.len())?;
    capacity("RMSNorm output", shape.elements(), output.len())?;
    same_devices(stream.device, &[input.device, weight.device, output.device])?;
    activate_device(stream.device)?;
    // SAFETY: The checked row shape covers each input and output range.
    check(
        unsafe {
            ffi::ie_launch_rms_norm(
                input.const_ptr(),
                weight.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                epsilon,
                stream.raw(),
            )
        },
        "launch RMSNorm",
    )
}

/// Applies RMSNorm and emits the same rows as q8_1 GEMV input.
pub fn rms_norm_q8_parallel(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    weight: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    scratch: &mut GemvScratch,
    shape: VectorShape,
    epsilon: f32,
) -> Result<()> {
    validate_rms_norm_q8_parallel(stream, input, weight, output, scratch, shape, epsilon)?;
    activate_device(stream.device)?;
    // SAFETY: The checked row covers the dense output and complete q8_1 blocks.
    // A partial CTA writes only its active warps.
    check(
        unsafe {
            ffi::ie_launch_rms_norm_q8_parallel(
                input.const_ptr(),
                weight.const_ptr(),
                output.mut_ptr(),
                scratch.quantized_input.mut_ptr(),
                scratch.quantized_sums.mut_ptr(),
                shape.rows(),
                shape.columns(),
                epsilon,
                stream.raw(),
            )
        },
        "launch parallel RMSNorm with q8_1 output",
    )
}

fn validate_rms_norm_q8_parallel(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    weight: &DeviceBuffer<f32>,
    output: &DeviceBuffer<f32>,
    scratch: &GemvScratch,
    shape: VectorShape,
    epsilon: f32,
) -> Result<()> {
    validate_positive("epsilon", epsilon)?;
    if !shape.columns().is_multiple_of(Q8_1_BLOCK_ELEMENTS) {
        return Err(Error::NotDivisible {
            field: "parallel RMSNorm q8_1 columns",
            value: shape.columns(),
            divisor: Q8_1_BLOCK_ELEMENTS,
        });
    }
    capacity("parallel RMSNorm q8_1 input", shape.elements(), input.len())?;
    exact_len(
        "parallel RMSNorm q8_1 weight",
        shape.columns(),
        weight.len(),
    )?;
    capacity(
        "parallel RMSNorm q8_1 output",
        shape.elements(),
        output.len(),
    )?;
    validate_rms_norm_q8_scratch(scratch, shape)?;
    same_devices(
        stream.device,
        &[
            input.device,
            weight.device,
            output.device,
            scratch.quantized_input.device,
            scratch.quantized_sums.device,
        ],
    )
}

fn validate_rms_norm_q8_scratch(scratch: &GemvScratch, shape: VectorShape) -> Result<()> {
    if scratch.columns != shape.columns() {
        return Err(Error::SizeMismatch {
            name: "parallel RMSNorm q8_1 scratch columns",
            expected: shape.columns(),
            actual: scratch.columns,
        });
    }
    let blocks = gemv_scratch_blocks(shape.columns(), shape.rows())?;
    capacity(
        "parallel RMSNorm q8_1 blocks",
        blocks,
        scratch.quantized_sums.len(),
    )?;
    capacity(
        "parallel RMSNorm q8_1 bytes",
        checked_product(blocks, Q8_1_BLOCK_BYTES, "parallel RMSNorm q8_1 bytes")?,
        scratch.quantized_input.len(),
    )?;
    VectorShape::new(
        checked_product(
            shape.rows(),
            shape.columns().div_ceil(256),
            "parallel RMSNorm q8_1 grid",
        )?,
        1,
    )?;
    Ok(())
}

/// Applies RMSNorm and GPT-NeoX RoPE to one token of head rows.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_rope(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    weight: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: VectorShape,
    position: usize,
    epsilon: f32,
    theta: f32,
) -> Result<()> {
    validate_positive("epsilon", epsilon)?;
    validate_positive("theta", theta)?;
    if !shape.columns().is_multiple_of(2) {
        return Err(Error::NotDivisible {
            field: "RMSNorm RoPE columns",
            value: shape.columns(),
            divisor: 2,
        });
    }
    if shape.columns() > 512 {
        return Err(Error::TooLarge {
            field: "RMSNorm RoPE columns",
            value: shape.columns(),
            maximum: 512,
        });
    }
    exact_len("RMSNorm RoPE input", shape.elements(), input.len())?;
    exact_len("RMSNorm RoPE weight", shape.columns(), weight.len())?;
    exact_len("RMSNorm RoPE output", shape.elements(), output.len())?;
    same_devices(stream.device, &[input.device, weight.device, output.device])?;
    activate_device(stream.device)?;
    // SAFETY: Each row is one head. The checked even column count covers all
    // normalized half-pairs.
    check(
        unsafe {
            ffi::ie_launch_rms_norm_rope(
                input.const_ptr(),
                weight.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                position,
                epsilon,
                theta,
                stream.raw(),
            )
        },
        "launch RMSNorm RoPE",
    )
}

/// Applies RMSNorm and GPT-NeoX RoPE at one device-held position.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_rope_device_position(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    weight: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: VectorShape,
    position: &DeviceBuffer<u32>,
    epsilon: f32,
    theta: f32,
) -> Result<()> {
    validate_rms_norm_rope_device_position(
        stream, input, weight, output, shape, position, epsilon, theta,
    )?;
    activate_device(stream.device)?;
    // SAFETY: The checked even row shape covers each pair. Position contains
    // one device scalar that remains live through stream execution.
    check(
        unsafe {
            ffi::ie_launch_rms_norm_rope_device_position(
                input.const_ptr(),
                weight.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                position.const_ptr(),
                epsilon,
                theta,
                stream.raw(),
            )
        },
        "launch device-position RMSNorm RoPE",
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_rms_norm_rope_device_position(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    weight: &DeviceBuffer<f32>,
    output: &DeviceBuffer<f32>,
    shape: VectorShape,
    position: &DeviceBuffer<u32>,
    epsilon: f32,
    theta: f32,
) -> Result<()> {
    validate_positive("epsilon", epsilon)?;
    validate_positive("theta", theta)?;
    if !shape.columns().is_multiple_of(2) {
        return Err(Error::NotDivisible {
            field: "RMSNorm RoPE columns",
            value: shape.columns(),
            divisor: 2,
        });
    }
    if shape.columns() > 512 {
        return Err(Error::TooLarge {
            field: "RMSNorm RoPE columns",
            value: shape.columns(),
            maximum: 512,
        });
    }
    exact_len("RMSNorm RoPE input", shape.elements(), input.len())?;
    exact_len("RMSNorm RoPE weight", shape.columns(), weight.len())?;
    exact_len("RMSNorm RoPE output", shape.elements(), output.len())?;
    exact_len("RMSNorm RoPE position", 1, position.len())?;
    same_devices(
        stream.device,
        &[input.device, weight.device, output.device, position.device],
    )
}

/// Launches fused residual addition and RMSNorm over dense rows.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_residual(
    stream: &Stream,
    left: &DeviceBuffer<f32>,
    right: &DeviceBuffer<f32>,
    weight: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: VectorShape,
    epsilon: f32,
) -> Result<()> {
    validate_positive("epsilon", epsilon)?;
    exact_len("residual left", shape.elements(), left.len())?;
    exact_len("residual right", shape.elements(), right.len())?;
    exact_len("RMSNorm weight", shape.columns(), weight.len())?;
    exact_len("RMSNorm output", shape.elements(), output.len())?;
    same_devices(
        stream.device,
        &[left.device, right.device, weight.device, output.device],
    )?;
    activate_device(stream.device)?;
    // SAFETY: The checked row shape covers all four device ranges.
    check(
        unsafe {
            ffi::ie_launch_rms_norm_residual(
                left.const_ptr(),
                right.const_ptr(),
                weight.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                epsilon,
                stream.raw(),
            )
        },
        "launch residual RMSNorm",
    )
}

/// Adds and stores a residual while normalizing it.
#[allow(clippy::too_many_arguments)]
pub fn rms_norm_residual_store(
    stream: &Stream,
    left: &DeviceBuffer<f32>,
    right: &DeviceBuffer<f32>,
    weight: &DeviceBuffer<f32>,
    residual: &mut DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: VectorShape,
    epsilon: f32,
) -> Result<()> {
    validate_positive("epsilon", epsilon)?;
    exact_len("residual left", shape.elements(), left.len())?;
    exact_len("residual right", shape.elements(), right.len())?;
    exact_len("RMSNorm weight", shape.columns(), weight.len())?;
    exact_len("stored residual", shape.elements(), residual.len())?;
    exact_len("RMSNorm output", shape.elements(), output.len())?;
    same_devices(
        stream.device,
        &[
            left.device,
            right.device,
            weight.device,
            residual.device,
            output.device,
        ],
    )?;
    activate_device(stream.device)?;
    // SAFETY: The checked row shape covers all five device ranges.
    check(
        unsafe {
            ffi::ie_launch_rms_norm_residual_store(
                left.const_ptr(),
                right.const_ptr(),
                weight.const_ptr(),
                residual.mut_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                epsilon,
                stream.raw(),
            )
        },
        "launch stored residual RMSNorm",
    )
}

/// Applies GPT-NeoX half-pair RoPE in place.
pub fn rope_neox(
    stream: &Stream,
    values: &mut DeviceBuffer<f32>,
    positions: &DeviceBuffer<u32>,
    shape: RopeShape,
    theta: f32,
) -> Result<()> {
    validate_positive("theta", theta)?;
    exact_len("RoPE values", shape.elements(), values.len())?;
    exact_len("RoPE positions", shape.tokens(), positions.len())?;
    same_devices(stream.device, &[values.device, positions.device])?;
    activate_device(stream.device)?;
    // SAFETY: Every half-pair lies inside the checked value shape. Positions
    // contains one entry for every token.
    check(
        unsafe {
            ffi::ie_launch_rope_neox(
                values.mut_ptr(),
                positions.const_ptr(),
                shape.tokens(),
                shape.heads(),
                shape.head_dim(),
                theta,
                stream.raw(),
            )
        },
        "launch RoPE",
    )
}

/// Applies GPT-NeoX half-pair RoPE with configured inverse frequencies.
pub fn rope_at_frequencies(
    stream: &Stream,
    values: &mut DeviceBuffer<f32>,
    position: usize,
    shape: RopeShape,
    scratch: &RopeScratch,
) -> Result<()> {
    exact_len("RoPE values", shape.elements(), values.len())?;
    exact_len(
        "RoPE inverse frequencies",
        shape.head_dim() / 2,
        scratch.inverse_frequencies.len(),
    )?;
    same_devices(
        stream.device,
        &[values.device, scratch.inverse_frequencies.device],
    )?;
    position
        .checked_add(shape.tokens() - 1)
        .ok_or(Error::SizeOverflow {
            field: "RoPE position",
        })?;
    activate_device(stream.device)?;
    // SAFETY: The checked values cover every half-pair. The frequency buffer
    // contains one entry for each pair in a head.
    check(
        unsafe {
            ffi::ie_launch_rope_at_frequencies(
                values.mut_ptr(),
                position,
                shape.tokens(),
                shape.heads(),
                shape.head_dim(),
                scratch.inverse_frequencies.const_ptr(),
                scratch.adjacent_pairs,
                stream.raw(),
            )
        },
        "launch configured RoPE",
    )
}

/// Applies configured RoPE at one device-resident starting position.
pub fn rope_at_frequencies_device_position(
    stream: &Stream,
    values: &mut DeviceBuffer<f32>,
    position: &DeviceBuffer<u32>,
    shape: RopeShape,
    scratch: &RopeScratch,
) -> Result<()> {
    exact_len("RoPE values", shape.elements(), values.len())?;
    exact_len("RoPE device position", 1, position.len())?;
    exact_len(
        "RoPE inverse frequencies",
        shape.head_dim() / 2,
        scratch.inverse_frequencies.len(),
    )?;
    same_devices(
        stream.device,
        &[
            values.device,
            position.device,
            scratch.inverse_frequencies.device,
        ],
    )?;
    activate_device(stream.device)?;
    // SAFETY: The checked values cover every pair. The scalar position and
    // inverse-frequency buffers remain live through the stream launch.
    check(
        unsafe {
            ffi::ie_launch_rope_at_frequencies_device_position(
                values.mut_ptr(),
                position.const_ptr(),
                shape.tokens(),
                shape.heads(),
                shape.head_dim(),
                scratch.inverse_frequencies.const_ptr(),
                scratch.adjacent_pairs,
                stream.raw(),
            )
        },
        "launch device-position configured RoPE",
    )
}
