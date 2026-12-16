use super::*;
use crate::cuda::hybrid::{
    RecurrentRowArgs, RecurrentRowCall, RecurrentSequence, RecurrentWorkspaceLayout,
};
use crate::cuda::upload_ring::RingUpload;
use leone::backend::RecurrentShape;

/// Holds row workspace for recurrent and elementwise row kernels.
#[derive(Debug, Default)]
pub(super) struct HybridRowWorkspace {
    buffer: Option<DeviceBuffer<f32>>,
    regions: Option<RecurrentWorkspaceLayout>,
    positions: Option<DeviceBuffer<u32>>,
    host_positions: Vec<u32>,
    /// Last bytes copied into `positions`.
    ///
    /// Every other write or replacement of that buffer clears the cache.
    /// A stale cache would skip a copy and leave the kernel on the wrong positions.
    position_upload: Option<PositionUpload>,
    q8_scratch: Option<Q8RowScratch>,
}

#[derive(Debug)]
struct PositionUpload {
    allocation: u64,
    values: Vec<u32>,
}

impl PositionUpload {
    fn matches(&self, allocation: u64, values: &[u32]) -> bool {
        self.allocation == allocation && self.values == values
    }
}

#[derive(Debug)]
struct Q8RowScratch {
    columns: usize,
    rows: usize,
    scratch: GemvScratch,
}

impl HybridRowWorkspace {
    fn rms_norm_q8_scratch<'a>(
        &'a mut self,
        context: &Context,
        scratches: &'a mut BTreeMap<(usize, usize), GemvScratch>,
        columns: usize,
        rows: usize,
    ) -> Result<&'a mut GemvScratch, BackendError> {
        if rows <= 8 {
            return ensure_gemm_rows_scratch(context, scratches, columns, rows);
        }
        if self
            .q8_scratch
            .as_ref()
            .is_none_or(|scratch| scratch.columns != columns || scratch.rows < rows)
        {
            let scratch = GemvScratch::new_multi(context, columns, rows)
                .map_err(|error| cuda_error("allocate row RMSNorm q8_1 scratch", error))?;
            self.q8_scratch = Some(Q8RowScratch {
                columns,
                rows,
                scratch,
            });
        }
        self.q8_scratch
            .as_mut()
            .map(|scratch| &mut scratch.scratch)
            .ok_or_else(|| BackendError::operation("row RMSNorm q8_1", "scratch is not prepared"))
    }

    fn ensure_positions(&mut self, context: &Context, rows: usize) -> Result<(), BackendError> {
        if self
            .positions
            .as_ref()
            .is_none_or(|buffer| buffer.len() < rows)
        {
            self.positions = Some(
                context
                    .alloc_class(rows, MemoryClass::BackendScratch)
                    .map_err(|error| cuda_error("allocate row positions", error))?,
            );
            self.host_positions.resize(rows, 0);
            self.position_upload = None;
        }
        Ok(())
    }

    fn upload_positions(
        &mut self,
        context: &Context,
        stream: &Stream,
        ring: &mut UploadRing,
        positions: &[usize],
    ) -> Result<&DeviceBuffer<u32>, BackendError> {
        self.ensure_positions(context, positions.len())?;
        let values = host_position_values(positions)?;
        self.store_host_positions(&values)?;
        let identity = self.position_identity()?;
        let cached = self.positions_are_cached(identity, &values);
        self.transmit_positions(stream, ring, values.len(), cached)?;
        if !cached {
            self.position_upload = Some(PositionUpload {
                allocation: identity,
                values,
            });
        }
        self.positions
            .as_ref()
            .ok_or_else(|| BackendError::operation("row positions", "workspace is not prepared"))
    }

    fn store_host_positions(&mut self, values: &[u32]) -> Result<(), BackendError> {
        let Some(host) = self.host_positions.get_mut(..values.len()) else {
            return Err(BackendError::operation(
                "row positions",
                "workspace is not prepared",
            ));
        };
        host.copy_from_slice(values);
        Ok(())
    }

    fn position_identity(&self) -> Result<u64, BackendError> {
        self.positions
            .as_ref()
            .map(DeviceBuffer::identity)
            .ok_or_else(|| BackendError::operation("row positions", "workspace is not prepared"))
    }

    fn positions_are_cached(&self, identity: u64, values: &[u32]) -> bool {
        self.position_upload
            .as_ref()
            .is_some_and(|cached| cached.matches(identity, values))
    }

    fn transmit_positions(
        &mut self,
        stream: &Stream,
        ring: &mut UploadRing,
        len: usize,
        cached: bool,
    ) -> Result<(), BackendError> {
        let result = if cached {
            ring.upload(stream, &[])
                .map_err(|error| cuda_error("upload row positions", error))
        } else {
            self.enqueue_position_upload(stream, ring, len)
        };
        if result.is_err() {
            self.position_upload = None;
        }
        result
    }

    fn enqueue_position_upload(
        &mut self,
        stream: &Stream,
        ring: &mut UploadRing,
        len: usize,
    ) -> Result<(), BackendError> {
        let host = &self.host_positions[..len];
        let buffer = self
            .positions
            .as_mut()
            .ok_or_else(|| BackendError::operation("row positions", "workspace is not prepared"))?;
        RingUpload::new(buffer, host)
            .and_then(|upload| ring.upload(stream, &[upload]))
            .map_err(|error| cuda_error("upload row positions", error))
    }

    pub(super) fn invalidate_position_upload(&mut self) {
        self.position_upload = None;
    }

    /// Writes every element of the positions buffer.
    ///
    /// Production code writes that buffer only through `upload_positions`.
    /// Tests use this hook for the invalidation every other writer must perform.
    #[cfg(test)]
    fn overwrite_positions_for_test(&mut self, value: u32) -> Result<(), BackendError> {
        self.invalidate_position_upload();
        let buffer = self
            .positions
            .as_mut()
            .ok_or_else(|| BackendError::operation("row positions", "workspace is not prepared"))?;
        let values = vec![value; buffer.len()];
        buffer
            .copy_from(&values)
            .map_err(|error| cuda_error("overwrite row positions", error))
    }

    fn ensure(
        &mut self,
        context: &Context,
        rows: usize,
        shape: RecurrentShape,
    ) -> Result<(&mut DeviceBuffer<f32>, RecurrentWorkspaceLayout), BackendError> {
        let rows = self
            .regions
            .filter(|regions| regions.shape == shape)
            .map_or(rows, |regions| regions.rows.max(rows));
        let regions = recurrent_workspace_layout(rows, shape)?;
        if self
            .buffer
            .as_ref()
            .is_none_or(|buffer| buffer.len() < regions.elements)
        {
            self.buffer = Some(
                context
                    .alloc_class(regions.elements, MemoryClass::BackendScratch)
                    .map_err(|error| cuda_error("allocate recurrent row workspace", error))?,
            );
        }
        self.regions = Some(regions);
        let buffer = self.buffer.as_mut().ok_or_else(|| {
            BackendError::operation("recurrent rows", "workspace is not prepared")
        })?;
        Ok((buffer, regions))
    }
}

fn ensure_argmax_rows_scratch<'a>(
    context: &Context,
    scratches: &'a mut BTreeMap<usize, ArgmaxScratch>,
    width: usize,
    rows: usize,
) -> Result<&'a mut ArgmaxScratch, BackendError> {
    if scratches
        .get(&width)
        .is_none_or(|scratch| scratch.rows < rows)
    {
        let scratch = ArgmaxScratch::new_rows(context, width, rows)
            .map_err(|error| cuda_error("allocate row argmax scratch", error))?;
        scratches.insert(width, scratch);
    }
    scratches
        .get_mut(&width)
        .ok_or_else(|| BackendError::operation("row argmax", "scratch is not prepared"))
}

fn validate_argmax_output(
    output: &DeviceBuffer<u32>,
    rows: usize,
    output_offset: usize,
) -> Result<(), BackendError> {
    let output_end = output_offset
        .checked_add(rows)
        .ok_or(BackendError::SizeOverflow {
            field: "row argmax output range",
        })?;
    if output.len() < output_end {
        exact_size("row argmax output", output_end, output.len())?;
    }
    Ok(())
}

fn launch_head_norm_rope_rows(
    stream: &Stream,
    input: Rows<'_, CudaBuffer>,
    weights: &CudaBuffer,
    output: RowsMut<'_, CudaBuffer>,
    shape: HeadNormRopeShape,
    positions: &DeviceBuffer<u32>,
    status: &mut Option<DeviceBuffer<u32>>,
) -> Result<(), BackendError> {
    let status = status.as_mut().ok_or_else(|| {
        BackendError::operation("head norm rotary rows", "numerical status is not prepared")
    })?;
    crate::cuda::hybrid::head_norm_rope_rows(
        stream,
        input.buffer().f32()?,
        weights.f32()?,
        output.into_buffer().f32_mut()?,
        shape,
        positions,
        input.rows(),
        status,
    )
    .map_err(|error| cuda_error("head norm rotary rows", error))
}

fn host_position_values(positions: &[usize]) -> Result<Vec<u32>, BackendError> {
    positions
        .iter()
        .copied()
        .map(checked_u32_position)
        .collect()
}

fn checked_u32_position(position: usize) -> Result<u32, BackendError> {
    u32::try_from(position).map_err(|_| BackendError::SizeOverflow {
        field: "row position",
    })
}

fn validate_row_pair(
    input: Rows<'_, CudaBuffer>,
    output: &mut RowsMut<'_, CudaBuffer>,
    width: usize,
) -> Result<(), BackendError> {
    validate_input_rows(input, output.rows(), width)?;
    exact_size("output row width", width, output.width())?;
    let elements = output.elements();
    validate_f32_capacity(output.buffer(), elements)
}

fn recurrent_workspace_layout(
    rows: usize,
    shape: RecurrentShape,
) -> Result<RecurrentWorkspaceLayout, BackendError> {
    RecurrentWorkspaceLayout::new(rows, shape).map_err(|_| BackendError::SizeOverflow {
        field: "recurrent row workspace",
    })
}

impl CudaBackend {
    pub(super) fn hybrid_row_workspace_bytes(
        &self,
        plan: RowWorkspacePlan,
    ) -> Result<usize, BackendError> {
        let regions = recurrent_workspace_layout(plan.rows.get(), plan.recurrent)?;
        regions
            .elements
            .checked_mul(size_of::<f32>())
            .and_then(|bytes| {
                plan.rows
                    .get()
                    .checked_mul(size_of::<u32>())
                    .and_then(|positions| bytes.checked_add(positions))
            })
            .and_then(|bytes| {
                bytes.checked_add(usize::from(self.hybrid_error.is_none()) * size_of::<u32>())
            })
            .ok_or(BackendError::SizeOverflow {
                field: "hybrid row workspace bytes",
            })
    }

    pub(super) fn prepare_hybrid_row_workspace(
        &mut self,
        plan: RowWorkspacePlan,
    ) -> Result<(), BackendError> {
        self.hybrid_rows
            .ensure(&self.context, plan.rows.get(), plan.recurrent)?;
        self.hybrid_rows
            .ensure_positions(&self.context, plan.rows.get())?;
        self.hybrid_rows.invalidate_position_upload();
        self.prepare_hybrid_error()
    }

    /// Grows the positions buffer through the reallocation path.
    ///
    /// Production growth goes through `ensure_positions`. This reaches that
    /// path when no upload asks for the larger row count.
    #[cfg(test)]
    fn grow_positions_for_test(&mut self, rows: usize) -> Result<(), BackendError> {
        self.hybrid_rows.ensure_positions(&self.context, rows)
    }

    pub(super) fn recurrent_rows(
        &mut self,
        inputs: RecurrentRowInputs<'_, CudaBuffer>,
        sequences: &mut [RecurrentRows<'_, CudaBuffer>],
        mut output: RowsMut<'_, CudaBuffer>,
        slab: RecurrentSlabLayout,
        layout: HeadLayout,
    ) -> Result<(), BackendError> {
        validate_recurrent_rows(&inputs, sequences, &mut output, slab, layout)?;
        let mut sequences = recurrent_sequences(sequences, slab)?;
        let call = recurrent_call(inputs, &mut sequences, output, slab.shape(), layout)?;
        crate::cuda::hybrid::validate_recurrent_call(&self.stream, &call)
            .map_err(|error| cuda_error("validate recurrent rows", error))?;
        self.launch_recurrent_rows(call)
    }

    fn launch_recurrent_rows(
        &mut self,
        call: RecurrentRowCall<'_, '_>,
    ) -> Result<(), BackendError> {
        self.prepare_hybrid_error()?;
        self.profile_launches(3);
        let (workspace, regions) = self
            .hybrid_rows
            .ensure(&self.context, call.rows, call.shape)?;
        let status = self.hybrid_error.as_mut().ok_or_else(|| {
            BackendError::operation("recurrent rows", "numerical status is not prepared")
        })?;
        crate::cuda::hybrid::recurrent_rows(
            &self.stream,
            RecurrentRowArgs {
                call,
                workspace,
                regions,
                status,
            },
        )
        .map_err(|error| cuda_error("recurrent rows", error))
    }

    pub(super) fn head_norm_rope_rows(
        &mut self,
        input: Rows<'_, CudaBuffer>,
        weights: &CudaBuffer,
        mut output: RowsMut<'_, CudaBuffer>,
        shape: HeadNormRopeShape,
        positions: RowPositions<'_, CudaBuffer>,
    ) -> Result<(), BackendError> {
        self.prepare_hybrid_error()?;
        validate_row_pair(input, &mut output, shape.vectors().elements()?)?;
        exact_size("row positions", input.rows(), positions.rows())?;
        self.profile_launches(2);
        let positions = match positions {
            RowPositions::Device { positions, .. } => positions.u32()?,
            RowPositions::Host(positions) => self.hybrid_rows.upload_positions(
                &self.context,
                &self.stream,
                &mut self.upload_ring,
                positions,
            )?,
        };
        launch_head_norm_rope_rows(
            &self.stream,
            input,
            weights,
            output,
            shape,
            positions,
            &mut self.hybrid_error,
        )
    }

    pub(super) fn rms_norm_rows_q8(
        &mut self,
        input: Rows<'_, CudaBuffer>,
        weight: &CudaBuffer,
        mut output: RowsMut<'_, CudaBuffer>,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        validate_row_pair(input, &mut output, input.width())?;
        let shape = VectorShape::new(input.rows(), input.width())?;
        self.profile_launches(1);
        if !input.width().is_multiple_of(32) {
            return self.prefill_rms_norm(
                input.buffer(),
                weight,
                output.into_buffer(),
                shape,
                epsilon,
            );
        }
        let scratch = self.hybrid_rows.rms_norm_q8_scratch(
            &self.context,
            &mut self.gemm_rows_scratch,
            input.width(),
            input.rows(),
        )?;
        rms_norm_q8_parallel(
            &self.stream,
            input.buffer().f32()?,
            weight.f32()?,
            output.into_buffer().f32_mut()?,
            scratch,
            vector_shape(shape)?,
            epsilon,
        )
        .map_err(|error| cuda_error("launch row RMSNorm q8_1", error))
    }

    pub(super) fn argmax_rows(
        &mut self,
        input: Rows<'_, CudaBuffer>,
        output: &mut CudaBuffer,
        output_offset: usize,
    ) -> Result<(), BackendError> {
        validate_f32_capacity(input.buffer(), input.elements())?;
        let output = output.u32_mut()?;
        validate_argmax_output(output, input.rows(), output_offset)?;
        let width = input.width();
        self.profile_launches(2);
        let scratch = ensure_argmax_rows_scratch(
            &self.context,
            &mut self.argmax_scratch,
            width,
            input.rows(),
        )?;
        crate::cuda::argmax_rows(
            &self.stream,
            input.buffer().f32()?,
            output,
            output_offset,
            scratch,
            crate::VectorShape::new(input.rows(), width)
                .map_err(|error| cuda_error("row argmax shape", error))?,
        )
        .map_err(|error| cuda_error("launch row argmax", error))
    }

    pub(super) fn logit_digest_rows(
        &mut self,
        logits: Rows<'_, CudaBuffer>,
        output: &mut CudaBuffer,
        output_offset: usize,
    ) -> Result<(), BackendError> {
        let shape = validate_logit_digest(logits, output, output_offset)?;
        let output = output.u32_mut()?;
        self.profile_launches(1);
        crate::cuda::hybrid::logit_digest_rows(
            &self.stream,
            logits.buffer().f32()?,
            output,
            output_offset,
            shape,
        )
        .map_err(|error| cuda_error("launch row logit digest", error))
    }

    pub(super) fn prepare_hybrid_error(&mut self) -> Result<(), BackendError> {
        if self.hybrid_error.is_none() {
            let mut error = self
                .context
                .alloc_mapped_class::<u32>(1, MemoryClass::BackendScratch)
                .map_err(|error| cuda_error("allocate CUDA hybrid error state", error))?;
            error
                .write_host(&[0_u32])
                .map_err(|error| cuda_error("initialize CUDA hybrid error state", error))?;
            self.hybrid_error = Some(error);
        }
        Ok(())
    }

    fn finish_hybrid_error(&mut self) -> Result<(), BackendError> {
        let mut status = [0_u32];
        if let Some(error) = &self.hybrid_error {
            error
                .read_host(&mut status)
                .map_err(|error| cuda_error("read CUDA hybrid error state", error))?;
        }
        if status[0] == 0 {
            return Ok(());
        }
        if let Some(error) = &mut self.hybrid_error {
            error
                .write_host(&[0_u32])
                .map_err(|error| cuda_error("clear CUDA hybrid error state", error))?;
        }
        Err(numerical_error(status[0]))
    }

    pub(super) fn finish_device_work(
        &mut self,
        operation: &'static str,
    ) -> Result<(), BackendError> {
        if let Some(profiler) = &mut self.decode_profiler {
            profiler.stream_synchronizations += 1;
        }
        self.stream
            .synchronize()
            .map_err(|error| cuda_error(operation, error))?;
        self.retire_eager_decode_workspaces();
        let span_result = self.finish_span_error();
        let hybrid_result = self.finish_hybrid_error();
        span_result.and(hybrid_result)
    }
}

fn exact_size(name: &'static str, expected: usize, actual: usize) -> Result<(), BackendError> {
    if actual != expected {
        return Err(BackendError::SizeMismatch {
            name,
            expected,
            actual,
        });
    }
    Ok(())
}

fn validate_f32_capacity(buffer: &CudaBuffer, elements: usize) -> Result<(), BackendError> {
    if buffer.layout.storage() != BufferStorage::F32 {
        return Err(BackendError::operation(
            "validate row buffer",
            "storage must be FP32",
        ));
    }
    if buffer.layout.elements() < elements {
        exact_size("row buffer", elements, buffer.layout.elements())?;
    }
    Ok(())
}

fn validate_logit_digest(
    logits: Rows<'_, CudaBuffer>,
    output: &CudaBuffer,
    output_offset: usize,
) -> Result<VectorShape, BackendError> {
    validate_f32_capacity(logits.buffer(), logits.elements())?;
    let entries = logits
        .rows()
        .checked_mul(8)
        .ok_or(BackendError::SizeOverflow {
            field: "row logit digest output",
        })?;
    let output_end = output_offset
        .checked_add(entries)
        .ok_or(BackendError::SizeOverflow {
            field: "row logit digest output range",
        })?;
    let output = output.u32()?;
    if output.len() < output_end {
        exact_size("row logit digest output", output_end, output.len())?;
    }
    VectorShape::new(logits.rows(), logits.width())
}

fn validate_input_rows(
    input: Rows<'_, CudaBuffer>,
    rows: usize,
    width: usize,
) -> Result<(), BackendError> {
    exact_size("row count", rows, input.rows())?;
    exact_size("row width", width, input.width())?;
    validate_f32_capacity(input.buffer(), input.elements())
}

fn validate_recurrent_rows(
    inputs: &RecurrentRowInputs<'_, CudaBuffer>,
    sequences: &[RecurrentRows<'_, CudaBuffer>],
    output: &mut RowsMut<'_, CudaBuffer>,
    slab: RecurrentSlabLayout,
    layout: HeadLayout,
) -> Result<(), BackendError> {
    if slab.shape().delta() != layout.delta() {
        return Err(BackendError::operation(
            "recurrent rows",
            "slab and head dimensions differ",
        ));
    }
    let total = inputs.qkv.rows();
    validate_input_rows(inputs.qkv, total, layout.packed_qkv_elements())?;
    validate_input_rows(inputs.alpha, total, layout.delta().value_heads())?;
    validate_input_rows(inputs.beta, total, layout.delta().value_heads())?;
    exact_size("recurrent output rows", total, output.rows())?;
    exact_size(
        "recurrent output width",
        layout.delta().value_elements(),
        output.width(),
    )?;
    let elements = output.elements();
    validate_f32_capacity(output.buffer(), elements)?;
    validate_recurrent_sequences(sequences, total, slab)?;
    validate_recurrent_limits(sequences.len(), slab.shape())
}

fn validate_recurrent_sequences<T>(
    sequences: &[RecurrentRows<'_, T>],
    total: usize,
    slab: RecurrentSlabLayout,
) -> Result<(), BackendError> {
    if sequences.is_empty() {
        return Err(BackendError::Zero {
            field: "recurrent sequences",
        });
    }
    let mut next = 0;
    for sequence in sequences {
        exact_size("recurrent first row", next, sequence.first_row)?;
        next = next
            .checked_add(sequence.rows.get())
            .filter(|&end| end <= total)
            .ok_or_else(|| {
                BackendError::operation("recurrent rows", "sequence range exceeds active rows")
            })?;
        slab.matrix_offset(sequence.layer)?;
        slab.window_offset(sequence.layer)?;
    }
    exact_size("recurrent covered rows", total, next)
}

fn validate_recurrent_limits(sequences: usize, shape: RecurrentShape) -> Result<(), BackendError> {
    for (value, maximum, message) in [
        (sequences, 8, "at most 8 sequences per call"),
        (
            shape.convolution().kernel_width(),
            4,
            "kernel_width must be at most 4",
        ),
        (shape.delta().key_dim(), 128, "key_dim must be at most 128"),
    ] {
        if value > maximum {
            return Err(BackendError::operation("recurrent rows", message));
        }
    }
    Ok(())
}

fn recurrent_call<'a, 's>(
    inputs: RecurrentRowInputs<'a, CudaBuffer>,
    sequences: &'a mut [RecurrentSequence<'s>],
    output: RowsMut<'a, CudaBuffer>,
    shape: RecurrentShape,
    layout: HeadLayout,
) -> Result<RecurrentRowCall<'a, 's>, BackendError> {
    Ok(RecurrentRowCall {
        qkv: inputs.qkv.buffer().f32()?,
        alpha: inputs.alpha.buffer().f32()?,
        beta: inputs.beta.buffer().f32()?,
        convolution: inputs.convolution.f32()?,
        negative_exp_a: inputs.negative_exp_a.f32()?,
        dt_bias: inputs.dt_bias.f32()?,
        output: output.into_buffer().f32_mut()?,
        sequences,
        rows: inputs.qkv.rows(),
        shape,
        layout,
    })
}

fn recurrent_sequences<'a>(
    sequences: &'a mut [RecurrentRows<'_, CudaBuffer>],
    slab: RecurrentSlabLayout,
) -> Result<Vec<RecurrentSequence<'a>>, BackendError> {
    sequences
        .iter_mut()
        .map(|sequence| {
            Ok(RecurrentSequence {
                slab: sequence.state.f32_mut()?,
                matrix_offset: slab.matrix_offset(sequence.layer)?,
                window_offset: slab.window_offset(sequence.layer)?,
                first_row: sequence.first_row,
                rows: sequence.rows.get(),
            })
        })
        .collect()
}

use leone::backend::{HeadLayout, HeadNormRopeShape, MropePosition, QueryGateShape};

impl CudaBackend {
    pub(super) fn split_query_gate(
        &mut self,
        input: &CudaBuffer,
        query: &mut CudaBuffer,
        gate: &mut CudaBuffer,
        shape: QueryGateShape,
    ) -> Result<(), BackendError> {
        self.profile_launches(1);
        crate::cuda::hybrid::split_query_gate(
            &self.stream,
            input.f32()?,
            query.f32_mut()?,
            gate.f32_mut()?,
            shape,
        )
        .map_err(|error| cuda_error("split query gate", error))
    }

    pub(super) fn sigmoid_gate(
        &mut self,
        input: &CudaBuffer,
        gate: &CudaBuffer,
        output: &mut CudaBuffer,
        shape: VectorShape,
    ) -> Result<(), BackendError> {
        self.prepare_hybrid_error()?;
        self.profile_launches(2);
        crate::cuda::hybrid::sigmoid_gate(
            &self.stream,
            input.f32()?,
            gate.f32()?,
            output.f32_mut()?,
            shape.elements()?,
            self.hybrid_error
                .as_mut()
                .expect("prepared hybrid error state"),
        )
        .map_err(|error| cuda_error("sigmoid attention gate", error))
    }

    pub(super) fn gated_rms_norm(
        &mut self,
        input: &CudaBuffer,
        gate: &CudaBuffer,
        weights: &CudaBuffer,
        output: &mut CudaBuffer,
        shape: VectorShape,
        epsilon: f32,
    ) -> Result<(), BackendError> {
        self.prepare_hybrid_error()?;
        self.profile_launches(2);
        crate::cuda::hybrid::gated_rms_norm(
            &self.stream,
            input.f32()?,
            gate.f32()?,
            weights.f32()?,
            output.f32_mut()?,
            shape,
            epsilon,
            self.hybrid_error
                .as_mut()
                .expect("prepared hybrid error state"),
        )
        .map_err(|error| cuda_error("gated head RMSNorm", error))
    }

    pub(super) fn head_norm_rope(
        &mut self,
        input: &CudaBuffer,
        weights: &CudaBuffer,
        output: &mut CudaBuffer,
        shape: HeadNormRopeShape,
        position: MropePosition<'_, CudaBuffer>,
    ) -> Result<(), BackendError> {
        self.prepare_hybrid_error()?;
        let position = hybrid_position(position)?;
        self.profile_launches(2);
        crate::cuda::hybrid::head_norm_rope(
            &self.stream,
            input.f32()?,
            weights.f32()?,
            output.f32_mut()?,
            shape,
            position,
            self.hybrid_error
                .as_mut()
                .expect("prepared hybrid error state"),
        )
        .map_err(|error| cuda_error("hybrid head norm rotary", error))
    }
}

fn hybrid_position(
    position: MropePosition<'_, CudaBuffer>,
) -> Result<MropePosition<'_, DeviceBuffer<u32>>, BackendError> {
    match position {
        MropePosition::Axes(axes) => Ok(MropePosition::Axes(axes)),
        MropePosition::Text(Position::Host(position)) => {
            Ok(MropePosition::Text(Position::Host(position)))
        }
        MropePosition::Text(Position::Device(position)) => {
            Ok(MropePosition::Text(Position::Device(position.u32()?)))
        }
    }
}

fn numerical_error(status: u32) -> BackendError {
    let cases = [
        (4096, "recurrent rows", "alpha entries must be finite"),
        (8192, "recurrent rows", "beta entries must be finite"),
        (16384, "recurrent rows", "dt_bias entries must be finite"),
        (
            32768,
            "recurrent rows",
            "negative exponential entries must be finite",
        ),
        (
            8,
            "form recurrent gates",
            "negative exponential entries must be nonpositive",
        ),
        (
            1,
            "gated delta update",
            "log decay entries must be nonpositive",
        ),
        (2, "gated delta update", "beta entries must lie in [0, 1]"),
        (
            4,
            "hybrid activation validation",
            "arithmetic inputs must be finite",
        ),
        (
            16,
            "form recurrent gates",
            "computed log decay contains NaN",
        ),
        (32, "hybrid head norm rotary", "rotary phase must be finite"),
        (
            64,
            "hybrid activation validation",
            "arithmetic output must be finite",
        ),
        (
            128,
            "draft activation validation",
            "arithmetic inputs must be finite",
        ),
        (
            256,
            "draft activation validation",
            "arithmetic output must be finite",
        ),
        (512, "apply draft rotary", "rotary phase must be finite"),
        (
            1024,
            "prepare draft rotary",
            "frequencies must be finite and positive",
        ),
        (
            2048,
            "draft block attention",
            "attention scores must be finite",
        ),
    ];
    let (_, operation, message) = cases
        .into_iter()
        .find(|(mask, _, _)| status & mask != 0)
        .unwrap_or((
            0,
            "hybrid activation validation",
            "unknown device error status",
        ));
    BackendError::operation(operation, message)
}

#[cfg(test)]
mod row_tests {
    use super::*;
    use leone::GatedDeltaShape;

    fn slab() -> RecurrentSlabLayout {
        let delta = GatedDeltaShape::new(2, 6, 3, 5).unwrap();
        RecurrentSlabLayout::new(RecurrentShape::new(delta, 3).unwrap(), 2).unwrap()
    }

    #[test]
    fn raw_gate_errors_precede_derived_errors() {
        for (bit, message) in [
            (4096, "alpha entries must be finite"),
            (8192, "beta entries must be finite"),
            (16384, "dt_bias entries must be finite"),
            (32768, "negative exponential entries must be finite"),
            (8, "negative exponential entries must be nonpositive"),
        ] {
            let error = numerical_error(bit | 1 | 2 | 8 | 16);
            assert!(error.to_string().contains(message));
        }
    }

    #[test]
    fn workspace_rejects_element_and_byte_overflow() {
        for rows in [usize::MAX, usize::MAX / 64] {
            assert!(matches!(
                recurrent_workspace_layout(rows, slab().shape()),
                Err(BackendError::SizeOverflow { .. })
            ));
        }
    }

    #[test]
    fn sequence_validation_rejects_gaps_and_invalid_layers() {
        let mut state = ();
        let mut sequence = RecurrentRows {
            state: &mut state,
            layer: 0,
            first_row: 1,
            rows: NonZeroUsize::new(1).unwrap(),
        };
        assert!(matches!(
            validate_recurrent_sequences(std::slice::from_ref(&sequence), 1, slab()),
            Err(BackendError::SizeMismatch {
                name: "recurrent first row",
                ..
            })
        ));
        sequence.first_row = 0;
        sequence.layer = slab().layers();
        assert!(matches!(
            validate_recurrent_sequences(std::slice::from_ref(&sequence), 1, slab()),
            Err(BackendError::RowOutOfBounds { .. })
        ));
        sequence.layer = 0;
        sequence.rows = NonZeroUsize::new(usize::MAX).unwrap();
        assert!(validate_recurrent_sequences(std::slice::from_ref(&sequence), 1, slab()).is_err());
    }
}

#[cfg(test)]
mod position_upload_tests {
    use super::*;
    use leone::backend::{Backend, BufferLayout, RowPositions, Rows, RowsMut};

    const WIDTH: usize = 16;

    fn rope_shape() -> HeadNormRopeShape {
        HeadNormRopeShape::new(2, 8, 4, 10_000.0, [2, 0, 0], 1.0e-6).expect("rope shape")
    }

    fn upload_f32(backend: &mut CudaBackend, values: &[f32]) -> CudaBuffer {
        let bytes: Vec<u8> = values.iter().copied().flat_map(f32::to_le_bytes).collect();
        backend
            .upload(BufferLayout::f32(values.len()).expect("f32 layout"), &bytes)
            .expect("upload f32")
    }

    fn read_output(backend: &mut CudaBackend, buffer: &CudaBuffer, count: usize) -> Vec<f32> {
        let mut values = vec![0.0; count];
        backend.read_f32(buffer, &mut values).expect("read f32");
        values
    }

    fn launch(
        backend: &mut CudaBackend,
        input: &CudaBuffer,
        weights: &CudaBuffer,
        output: &mut CudaBuffer,
        rows: usize,
        positions: &[usize],
    ) {
        backend
            .head_norm_rope_rows(
                Rows::new(input, rows, WIDTH).expect("input rows"),
                weights,
                RowsMut::new(output, rows, WIDTH).expect("output rows"),
                rope_shape(),
                RowPositions::Host(positions),
            )
            .expect("head norm rope rows");
    }

    struct RopeInputs {
        input: CudaBuffer,
        weights: CudaBuffer,
        output: CudaBuffer,
    }

    fn rope_inputs(backend: &mut CudaBackend, rows: usize) -> RopeInputs {
        RopeInputs {
            input: upload_f32(backend, &vec![1.0; rows * WIDTH]),
            weights: upload_f32(backend, &[1.0; 8]),
            output: upload_f32(backend, &vec![0.0; rows * WIDTH]),
        }
    }

    fn reference(rows: usize, positions: &[usize]) -> Vec<f32> {
        let mut backend = CudaBackend::new(0).expect("reference backend");
        let mut inputs = rope_inputs(&mut backend, rows);
        launch(
            &mut backend,
            &inputs.input,
            &inputs.weights,
            &mut inputs.output,
            rows,
            positions,
        );
        read_output(&mut backend, &inputs.output, rows * WIDTH)
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn identical_position_upload_is_skipped() {
        let mut backend = CudaBackend::new(0).expect("backend");
        let mut inputs = rope_inputs(&mut backend, 2);
        let positions = [4_usize, 7];
        let before = backend.upload_ring.copy_count();
        launch(
            &mut backend,
            &inputs.input,
            &inputs.weights,
            &mut inputs.output,
            2,
            &positions,
        );
        let copied = backend.upload_ring.copy_count();
        assert_eq!(copied, before + 1);
        launch(
            &mut backend,
            &inputs.input,
            &inputs.weights,
            &mut inputs.output,
            2,
            &positions,
        );
        assert_eq!(backend.upload_ring.copy_count(), copied);
        let actual = read_output(&mut backend, &inputs.output, 2 * WIDTH);
        assert_eq!(actual, reference(2, &positions));
        assert_ne!(actual, reference(2, &[0, 0]));
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn overwritten_positions_upload_again() {
        let mut backend = CudaBackend::new(0).expect("backend");
        let mut inputs = rope_inputs(&mut backend, 2);
        let positions = [4_usize, 7];
        launch(
            &mut backend,
            &inputs.input,
            &inputs.weights,
            &mut inputs.output,
            2,
            &positions,
        );
        backend.stream.synchronize().expect("fence position upload");
        let copied = backend.upload_ring.copy_count();
        backend
            .hybrid_rows
            .overwrite_positions_for_test(0)
            .expect("overwrite positions");
        launch(
            &mut backend,
            &inputs.input,
            &inputs.weights,
            &mut inputs.output,
            2,
            &positions,
        );
        assert_eq!(backend.upload_ring.copy_count(), copied + 1);
        let actual = read_output(&mut backend, &inputs.output, 2 * WIDTH);
        assert_eq!(actual, reference(2, &positions));
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn grown_position_buffer_uploads_again() {
        let mut backend = CudaBackend::new(0).expect("backend");
        let mut inputs = rope_inputs(&mut backend, 1);
        let positions = [3_usize];
        launch(
            &mut backend,
            &inputs.input,
            &inputs.weights,
            &mut inputs.output,
            1,
            &positions,
        );
        backend.stream.synchronize().expect("fence position upload");
        let copied = backend.upload_ring.copy_count();
        backend.grow_positions_for_test(2).expect("grow positions");
        launch(
            &mut backend,
            &inputs.input,
            &inputs.weights,
            &mut inputs.output,
            1,
            &positions,
        );
        assert_eq!(backend.upload_ring.copy_count(), copied + 1);
        let actual = read_output(&mut backend, &inputs.output, WIDTH);
        assert_eq!(actual, reference(1, &positions));
    }
}
