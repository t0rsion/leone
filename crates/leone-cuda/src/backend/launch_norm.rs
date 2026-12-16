use super::*;

pub(super) struct RmsNormRopeLaunch<'a> {
    pub(super) stream: &'a Stream,
    pub(super) input: &'a CudaBuffer,
    pub(super) weight: &'a CudaBuffer,
    pub(super) output: &'a mut CudaBuffer,
    pub(super) shape: VectorShape,
    pub(super) epsilon: f32,
    pub(super) theta: f32,
}

pub(super) fn ensure_rms_norm_scratch(
    context: &Context,
    scratches: &mut BTreeMap<usize, GemvScratch>,
    output_key: usize,
) -> Result<(), BackendError> {
    if let Entry::Vacant(entry) = scratches.entry(output_key) {
        let scratch = map_cuda_result(
            GemvScratch::new_multi(context, output_key, 1),
            "allocate RMSNorm q8_1 scratch",
        )?;
        entry.insert(scratch);
    }
    Ok(())
}

pub(super) fn rms_norm_scratch(
    scratches: &mut BTreeMap<usize, GemvScratch>,
    output_key: usize,
) -> Result<&mut GemvScratch, BackendError> {
    scratches
        .get_mut(&output_key)
        .ok_or_else(|| BackendError::operation("find RMSNorm q8_1 scratch", "missing entry"))
}

pub(super) fn launch_rms_norm_rope_host(
    operation: RmsNormRopeLaunch<'_>,
    position: usize,
) -> Result<(), BackendError> {
    let RmsNormRopeLaunch {
        stream,
        input,
        weight,
        output,
        shape,
        epsilon,
        theta,
    } = operation;
    map_cuda_result(
        rms_norm_rope(
            stream,
            input.f32()?,
            weight.f32()?,
            output.f32_mut()?,
            vector_shape(shape)?,
            position,
            epsilon,
            theta,
        ),
        "launch RMSNorm RoPE",
    )
}

pub(super) fn launch_rms_norm_rope_device(
    operation: RmsNormRopeLaunch<'_>,
    position: &CudaBuffer,
) -> Result<(), BackendError> {
    let RmsNormRopeLaunch {
        stream,
        input,
        weight,
        output,
        shape,
        epsilon,
        theta,
    } = operation;
    map_cuda_result(
        rms_norm_rope_device_position(
            stream,
            input.f32()?,
            weight.f32()?,
            output.f32_mut()?,
            vector_shape(shape)?,
            position.u32()?,
            epsilon,
            theta,
        ),
        "launch device-position RMSNorm RoPE",
    )
}

pub(super) fn configured_rope_scratch(backend: &CudaBackend) -> Result<&RopeScratch, BackendError> {
    backend
        .rope_scratch
        .as_ref()
        .ok_or_else(|| BackendError::operation("launch QK RMSNorm RoPE", "RoPE is not configured"))
}
