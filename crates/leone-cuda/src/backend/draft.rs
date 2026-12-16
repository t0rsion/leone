use super::*;
use leone::backend::{
    BlockAttentionInputs, BlockAttentionShape, DenseProjection, DraftExecutionPlan,
    DraftExecutionSpec, DraftKvSpan, DraftRotaryBatch, FeatureKvView,
};

type Plan = DraftExecutionPlan<CudaBuffer>;

pub(super) fn prepare(
    backend: &mut CudaBackend,
    spec: DraftExecutionSpec,
) -> Result<Plan, BackendError> {
    let frequencies = spec.inverse_frequencies()?;
    let frequencies = backend
        .context
        .copy_to_device_class(&frequencies, MemoryClass::ModelWeight)
        .map_err(|error| cuda_error("prepare draft rotary", error))?;
    backend.prepare_hybrid_error()?;
    let validation = backend
        .hybrid_error
        .as_ref()
        .expect("prepared numerical status")
        .shared_handle();
    Ok(DraftExecutionPlan::from_buffers(
        spec,
        CudaBuffer {
            layout: spec.frequency_layout(),
            storage: CudaStorage::F32(frequencies),
        },
        CudaBuffer {
            layout: BufferLayout::u32(1)?,
            storage: CudaStorage::U32(validation),
        },
    ))
}

fn validate_plan(backend: &CudaBackend, plan: &Plan) -> Result<(), BackendError> {
    check_layout(
        "draft validation binding",
        BufferLayout::u32(1)?,
        plan.validation().layout,
    )?;
    check_layout(
        "draft FP32 input",
        plan.spec().frequency_layout(),
        plan.frequencies().layout,
    )?;
    let validation = plan.validation().u32()?;
    let status = backend.hybrid_error.as_ref().ok_or_else(foreign_plan)?;
    if !status.same_allocation(validation)
        || !plan.frequencies().f32()?.belongs_to(&backend.context)
    {
        return Err(foreign_plan());
    }
    Ok(())
}

fn foreign_plan() -> BackendError {
    BackendError::operation(
        "draft execution",
        "execution plan belongs to a different backend",
    )
}

pub(super) fn dense_project(
    backend: &mut CudaBackend,
    plan: &Plan,
    weights: &CudaBuffer,
    input: &CudaBuffer,
    output: &mut CudaBuffer,
    shape: DenseProjection,
) -> Result<(), BackendError> {
    validate_plan(backend, plan)?;
    plan.validate_rows(shape.batch_rows())?;
    check_layout("draft BF16 matrix", shape.matrix().layout(), weights.layout)?;
    backend.profile_launches(2);
    crate::cuda::draft::dense_project(
        &backend.stream,
        weights.bytes()?,
        input.f32()?,
        output.f32_mut()?,
        shape,
        backend
            .hybrid_error
            .as_mut()
            .expect("validated draft binding"),
    )
    .map_err(|error| cuda_error("dense draft projection", error))
}

pub(super) fn rotary(
    backend: &mut CudaBackend,
    values: &mut CudaBuffer,
    plan: &Plan,
    batch: DraftRotaryBatch,
) -> Result<(), BackendError> {
    validate_plan(backend, plan)?;
    batch.validate_plan(plan)?;
    backend.profile_launches(2);
    crate::cuda::draft::rotary(
        &backend.stream,
        values.f32_mut()?,
        plan.frequencies().f32()?,
        batch,
        backend
            .hybrid_error
            .as_mut()
            .expect("validated draft binding"),
    )
    .map_err(|error| cuda_error("apply draft rotary", error))
}

pub(super) fn block_attention(
    backend: &mut CudaBackend,
    plan: &Plan,
    input: BlockAttentionInputs<'_, CudaBuffer>,
    output: &mut CudaBuffer,
    shape: BlockAttentionShape,
) -> Result<(), BackendError> {
    validate_plan(backend, plan)?;
    plan.validate_attention(shape)?;
    input.features.validate(shape)?;
    backend.profile_launches(2);
    crate::cuda::draft::block_attention(
        &backend.stream,
        attention_inputs(input)?,
        output.f32_mut()?,
        shape,
        backend
            .hybrid_error
            .as_mut()
            .expect("validated draft binding"),
    )
    .map_err(|error| cuda_error("draft block attention", error))
}

fn attention_inputs(
    input: BlockAttentionInputs<'_, CudaBuffer>,
) -> Result<BlockAttentionInputs<'_, DeviceBuffer<f32>>, BackendError> {
    Ok(BlockAttentionInputs {
        query: input.query.f32()?,
        features: feature_view(input.features)?,
        noise_keys: input.noise_keys.f32()?,
        noise_values: input.noise_values.f32()?,
    })
}

fn feature_view(
    view: FeatureKvView<'_, CudaBuffer>,
) -> Result<FeatureKvView<'_, DeviceBuffer<f32>>, BackendError> {
    match view {
        FeatureKvView::Empty => Ok(FeatureKvView::Empty),
        FeatureKvView::Contiguous(span) => Ok(FeatureKvView::Contiguous(feature_span(span)?)),
        FeatureKvView::Wrapped { first, second } => Ok(FeatureKvView::Wrapped {
            first: feature_span(first)?,
            second: feature_span(second)?,
        }),
    }
}

fn feature_span(
    span: DraftKvSpan<'_, CudaBuffer>,
) -> Result<DraftKvSpan<'_, DeviceBuffer<f32>>, BackendError> {
    Ok(DraftKvSpan::new(
        span.keys().f32()?,
        span.values().f32()?,
        span.range(),
    ))
}
