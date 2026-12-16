use super::*;

pub(super) fn check_rope_position(position: usize, tokens: usize) -> Result<(), BackendError> {
    check_nonzero_tokens(tokens, "RoPE tokens")?;
    let last_position = position
        .checked_add(tokens - 1)
        .ok_or(BackendError::SizeOverflow {
            field: "RoPE final position",
        })?;
    as_u32("RoPE final position", last_position).map(|_| ())
}

pub(super) fn build_rope_frequencies(
    head_dim: usize,
    theta: f32,
    frequency_factors: Option<&[f32]>,
) -> Result<Vec<f32>, BackendError> {
    validate_rope_head_dim(head_dim)?;
    validate_positive("RoPE theta", theta)?;
    let half = head_dim / 2;
    validate_rope_factors(frequency_factors, half)?;
    (0..half)
        .map(|pair| {
            let factor = frequency_factors.map_or(1.0, |factors| factors[pair]);
            validate_positive("RoPE frequency factor", factor)?;
            Ok(theta.powf(-2.0 * pair as f32 / head_dim as f32) / factor)
        })
        .collect()
}

fn validate_rope_head_dim(head_dim: usize) -> Result<(), BackendError> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(BackendError::NotDivisible {
            field: "RoPE head_dim",
            value: head_dim,
            divisor: 2,
        });
    }
    Ok(())
}

fn validate_rope_factors(factors: Option<&[f32]>, expected: usize) -> Result<(), BackendError> {
    if let Some(factors) = factors {
        if factors.len() != expected {
            return Err(BackendError::SizeMismatch {
                name: "RoPE frequency factors",
                expected,
                actual: factors.len(),
            });
        }
    }
    Ok(())
}

impl MetalBackend {
    fn rope_args(&self, mut args: DispatchArgs) -> Result<DispatchArgs, BackendError> {
        args.pairing = match self.rope_pairing {
            RopePairing::HalfSplit => 0,
            RopePairing::Adjacent => 1,
        };
        args.table_rows = as_u32(
            "RoPE frequency table rows",
            self.rope_frequencies
                .as_ref()
                .map_or(0, |buffer| buffer.layout.elements()),
        )?;
        Ok(args)
    }

    pub(super) fn rope_binding(&self) -> Option<&MetalBuffer> {
        self.rope_frequencies.as_ref()
    }

    pub(super) fn check_rope_shape(&self, shape: RopeShape) -> Result<(), BackendError> {
        let expected = shape.head_dim() / 2;
        let actual = self
            .rope_frequencies
            .as_ref()
            .map_or(0, |frequencies| frequencies.layout.elements());
        if expected == actual {
            Ok(())
        } else {
            Err(BackendError::SizeMismatch {
                name: "RoPE inverse frequencies",
                expected,
                actual,
            })
        }
    }

    pub(super) fn check_rms_buffers(
        &self,
        input: &MetalBuffer,
        weight: &MetalBuffer,
        output: &MetalBuffer,
        shape: VectorShape,
    ) -> Result<usize, BackendError> {
        let elements = shape.elements()?;
        Self::check_rms_storage(input, weight, output)?;
        Self::check_rms_lengths(input, weight, output, elements, shape.columns())?;
        Ok(elements)
    }

    fn check_rms_storage(
        input: &MetalBuffer,
        weight: &MetalBuffer,
        output: &MetalBuffer,
    ) -> Result<(), BackendError> {
        Self::check_storage_pair(
            input,
            BufferStorage::F32,
            "RMSNorm input",
            weight,
            BufferStorage::F32,
            "RMSNorm weight",
        )?;
        Self::check_storage(output, BufferStorage::F32, "RMSNorm output")
    }

    fn check_rms_lengths(
        input: &MetalBuffer,
        weight: &MetalBuffer,
        output: &MetalBuffer,
        elements: usize,
        columns: usize,
    ) -> Result<(), BackendError> {
        Self::check_elements(input, elements, "RMSNorm input")?;
        Self::check_elements(output, elements, "RMSNorm output")?;
        Self::check_elements(weight, columns, "RMSNorm weight")
    }

    pub(super) fn check_prefill_rms_rope_shape(
        shape: VectorShape,
        rope_shape: RopeShape,
    ) -> Result<(), BackendError> {
        let expected_rows =
            batch_elements(rope_shape.tokens(), rope_shape.heads(), "prefill RoPE rows")?;
        if shape.rows() != expected_rows {
            return Err(BackendError::SizeMismatch {
                name: "prefill RMSNorm RoPE rows",
                expected: expected_rows,
                actual: shape.rows(),
            });
        }
        if shape.columns() != rope_shape.head_dim() {
            return Err(BackendError::SizeMismatch {
                name: "prefill RMSNorm RoPE head_dim",
                expected: rope_shape.head_dim(),
                actual: shape.columns(),
            });
        }
        Ok(())
    }

    pub(super) fn check_rms_residual_buffers(
        &self,
        left: &MetalBuffer,
        right: &MetalBuffer,
        weight: &MetalBuffer,
        output: &MetalBuffer,
        shape: VectorShape,
    ) -> Result<usize, BackendError> {
        let elements = Self::check_rms_residual_inputs(left, right, weight, shape)?;
        Self::check_storage(output, BufferStorage::F32, "RMSNorm residual output")?;
        Self::check_elements(output, elements, "RMSNorm residual output")?;
        Ok(elements)
    }

    pub(super) fn check_rms_residual_store_buffers(
        &self,
        left: &MetalBuffer,
        right: &MetalBuffer,
        weight: &MetalBuffer,
        residual: &MetalBuffer,
        output: &MetalBuffer,
        shape: VectorShape,
    ) -> Result<usize, BackendError> {
        let elements = Self::check_rms_residual_inputs(left, right, weight, shape)?;
        Self::check_storage_pair(
            residual,
            BufferStorage::F32,
            "RMSNorm residual store",
            output,
            BufferStorage::F32,
            "RMSNorm residual output",
        )?;
        Self::check_elements(residual, elements, "RMSNorm residual store")?;
        Self::check_elements(output, elements, "RMSNorm residual output")?;
        Ok(elements)
    }

    fn check_rms_residual_inputs(
        left: &MetalBuffer,
        right: &MetalBuffer,
        weight: &MetalBuffer,
        shape: VectorShape,
    ) -> Result<usize, BackendError> {
        let elements = shape.elements()?;
        Self::check_storage_pair(
            left,
            BufferStorage::F32,
            "RMSNorm residual left",
            right,
            BufferStorage::F32,
            "RMSNorm residual right",
        )?;
        Self::check_storage(weight, BufferStorage::F32, "RMSNorm residual weight")?;
        Self::check_elements(left, elements, "RMSNorm residual left")?;
        Self::check_elements(right, elements, "RMSNorm residual right")?;
        Self::check_elements(weight, shape.columns(), "RMSNorm residual weight")?;
        Ok(elements)
    }

    pub(super) fn rms_args(
        op: u32,
        shape: VectorShape,
        elements: usize,
        epsilon: f32,
    ) -> Result<DispatchArgs, BackendError> {
        as_u32("RMSNorm elements", elements)?;
        let mut args = Self::args(op, elements)?;
        args.rows = as_u32("RMSNorm rows", shape.rows())?;
        args.columns = as_u32("RMSNorm columns", shape.columns())?;
        args.epsilon = epsilon;
        Ok(args)
    }

    pub(super) fn rms_norm_args(
        shape: VectorShape,
        elements: usize,
        epsilon: f32,
    ) -> Result<DispatchArgs, BackendError> {
        as_u32("RMSNorm elements", elements)?;
        let mut args = Self::args(
            OP_RMS_NORM,
            reduction_dispatch_threads(shape.rows(), "RMSNorm dispatch threads")?,
        )?;
        args.rows = as_u32("RMSNorm rows", shape.rows())?;
        args.columns = as_u32("RMSNorm columns", shape.columns())?;
        args.epsilon = epsilon;
        Ok(args)
    }

    pub(super) fn rope_dispatch_args(
        &self,
        shape: RopeShape,
        elements: usize,
        position: usize,
        theta: f32,
    ) -> Result<DispatchArgs, BackendError> {
        let rows = shape
            .tokens()
            .checked_mul(shape.heads())
            .ok_or(BackendError::SizeOverflow { field: "RoPE rows" })?;
        as_u32("RoPE elements", elements)?;
        let mut args = Self::args(OP_ROPE, elements / 2)?;
        args.rows = as_u32("RoPE rows", rows)?;
        args.n_head = as_u32("RoPE heads", shape.heads())?;
        args.head_dim = as_u32("RoPE head_dim", shape.head_dim())?;
        args.position = as_u32("RoPE position", position)?;
        args.theta = theta;
        self.rope_args(args)
    }

    pub(super) fn rms_rope_args(
        &self,
        shape: VectorShape,
        elements: usize,
        position: usize,
        epsilon: f32,
        theta: f32,
    ) -> Result<DispatchArgs, BackendError> {
        let mut args = Self::rms_args(OP_RMS_NORM_ROPE, shape, elements, epsilon)?;
        args.head_dim = as_u32("RMSNorm RoPE head_dim", shape.columns())?;
        args.position = as_u32("RoPE position", position)?;
        args.theta = theta;
        self.rope_args(args)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefill_rms_rope_args(
        &self,
        shape: VectorShape,
        rope_shape: RopeShape,
        elements: usize,
        start_position: usize,
        epsilon: f32,
        theta: f32,
    ) -> Result<DispatchArgs, BackendError> {
        let mut args = Self::rms_args(OP_PREFILL_RMS_NORM_ROPE, shape, elements, epsilon)?;
        args.tokens = as_u32("prefill RoPE tokens", rope_shape.tokens())?;
        args.n_head = as_u32("prefill RoPE heads", rope_shape.heads())?;
        args.head_dim = as_u32("prefill RoPE head_dim", rope_shape.head_dim())?;
        args.start_position = as_u32("prefill RoPE start position", start_position)?;
        args.theta = theta;
        self.rope_args(args)
    }

    pub(super) fn upload_rope_frequencies(
        &mut self,
        inverse: &[f32],
    ) -> Result<MetalBuffer, BackendError> {
        let layout = BufferLayout::f32(inverse.len())?;
        let buffer = self.allocate_classified(layout, MemoryClass::BackendScratch)?;
        buffer
            .handle
            .write(&Self::as_f32_bytes(inverse))
            .map_err(|error| BackendError::operation("upload RoPE frequencies", error))?;
        Ok(buffer)
    }
}
