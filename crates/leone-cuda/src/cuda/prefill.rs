use super::*;

const CUBLASLT_WORKSPACE_BYTES: usize = 32 * 1024 * 1024;
const PREFILL_ATTENTION_TILE_TOKENS: usize = 1024;
pub(super) const PREFILL_ATTENTION_SCORE_BUDGET: usize = 1_610_612_736;

pub(super) fn prefill_attention_query_tile(plan: &leone::PrefillPlan) -> usize {
    query_tile(plan, PrefillExtent::of(plan))
}

fn query_tile(plan: &leone::PrefillPlan, extent: PrefillExtent) -> usize {
    (PREFILL_ATTENTION_SCORE_BUDGET / 6 / plan.n_head() / extent.context_tokens)
        .clamp(1, PREFILL_ATTENTION_TILE_TOKENS)
        .min(extent.chunk_tokens)
}

/// Rows and positions of one prefill plan in the family of a bounding plan.
#[derive(Debug, Clone, Copy)]
struct PrefillExtent {
    chunk_tokens: usize,
    context_tokens: usize,
}

impl PrefillExtent {
    const fn of(plan: &leone::PrefillPlan) -> Self {
        Self {
            chunk_tokens: plan.chunk_tokens(),
            context_tokens: plan.context_tokens(),
        }
    }
}

/// Reusable device storage for one bounded chunked prefill plan.
#[derive(Debug)]
pub struct PrefillScratch {
    dequantized_weights: DeviceBuffer<u16>,
    converted_input: DeviceBuffer<u16>,
    pub(super) converted_query: DeviceBuffer<u16>,
    pub(super) scores: DeviceBuffer<f32>,
    pub(super) probabilities: DeviceBuffer<u16>,
    pub(super) head_output: DeviceBuffer<f32>,
    pub(super) converted_kv: DeviceBuffer<u16>,
    pub(super) cublaslt_workspace: DeviceBuffer<u8>,
    plan: leone::PrefillPlan,
    capacity: PrefillCapacity,
    retained_usage: leone::PrefillWorkspace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefillLayout {
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_embd: usize,
    n_ff: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PrefillDimensions {
    weight_elements: usize,
    input_elements: usize,
    pub(super) query_elements: usize,
    pub(super) attention_elements: usize,
    compact_kv_elements: usize,
}

impl PrefillDimensions {
    pub(super) fn high_water(self, requested: Self) -> Self {
        Self {
            weight_elements: self.weight_elements.max(requested.weight_elements),
            input_elements: self.input_elements.max(requested.input_elements),
            query_elements: self.query_elements.max(requested.query_elements),
            attention_elements: self.attention_elements.max(requested.attention_elements),
            compact_kv_elements: self.compact_kv_elements.max(requested.compact_kv_elements),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PrefillCapacity {
    layout: PrefillLayout,
    pub(super) dimensions: PrefillDimensions,
}

impl PrefillCapacity {
    pub(super) fn from_plan(plan: &leone::PrefillPlan) -> Result<Self> {
        Ok(Self {
            layout: PrefillLayout {
                n_head: plan.n_head(),
                n_head_kv: plan.n_head_kv(),
                head_dim: plan.head_dim(),
                n_embd: plan.n_embd(),
                n_ff: plan.n_ff(),
            },
            dimensions: prefill_dimensions(plan)?,
        })
    }

    fn layout_matches(&self, plan: &leone::PrefillPlan) -> bool {
        // These fields define the cuBLASLt matrix and attention layouts.
        self.layout.n_head == plan.n_head()
            && self.layout.n_head_kv == plan.n_head_kv()
            && self.layout.head_dim == plan.head_dim()
            && self.layout.n_embd == plan.n_embd()
            && self.layout.n_ff == plan.n_ff()
    }

    fn family_bound(plan: &leone::PrefillPlan) -> Result<Self> {
        Ok(Self {
            dimensions: prefill_family_dimensions(plan)?,
            ..Self::from_plan(plan)?
        })
    }

    pub(super) fn grow_for(&self, plan: &leone::PrefillPlan) -> Result<Self> {
        self.grow_to(plan, prefill_dimensions(plan)?)
    }

    fn grow_to(&self, plan: &leone::PrefillPlan, dimensions: PrefillDimensions) -> Result<Self> {
        if !self.layout_matches(plan) {
            return Err(Error::SizeMismatch {
                name: "prefill scratch layout",
                expected: self.max_input_columns(),
                actual: plan.n_embd().max(plan.n_ff()),
            });
        }
        Ok(Self {
            layout: self.layout,
            dimensions: self.dimensions.high_water(dimensions),
        })
    }

    const fn max_input_columns(self) -> usize {
        if self.layout.n_embd > self.layout.n_ff {
            self.layout.n_embd
        } else {
            self.layout.n_ff
        }
    }
}

pub(super) struct PrefillAllocation {
    weight_elements: usize,
    input_elements: usize,
    query_elements: usize,
    attention_elements: usize,
    compact_kv_elements: usize,
    pub(super) usage: leone::PrefillWorkspace,
}

struct PrefillBuffers {
    dequantized_weights: DeviceBuffer<u16>,
    converted_input: DeviceBuffer<u16>,
    converted_query: DeviceBuffer<u16>,
    scores: DeviceBuffer<f32>,
    probabilities: DeviceBuffer<u16>,
    head_output: DeviceBuffer<f32>,
    converted_kv: DeviceBuffer<u16>,
    cublaslt_workspace: DeviceBuffer<u8>,
}

impl PrefillBuffers {
    fn new(context: &Context, allocation: &PrefillAllocation) -> Result<Self> {
        Ok(Self {
            dequantized_weights: context
                .alloc_class(allocation.weight_elements, MemoryClass::PrefillScratch)?,
            converted_input: context
                .alloc_class(allocation.input_elements, MemoryClass::PrefillScratch)?,
            converted_query: context
                .alloc_class(allocation.query_elements, MemoryClass::PrefillScratch)?,
            scores: context
                .alloc_class(allocation.attention_elements, MemoryClass::PrefillScratch)?,
            probabilities: context
                .alloc_class(allocation.attention_elements, MemoryClass::PrefillScratch)?,
            head_output: context
                .alloc_class(allocation.query_elements, MemoryClass::PrefillScratch)?,
            converted_kv: context
                .alloc_class(allocation.compact_kv_elements, MemoryClass::PrefillScratch)?,
            cublaslt_workspace: context
                .alloc_class(CUBLASLT_WORKSPACE_BYTES, MemoryClass::PrefillScratch)?,
        })
    }
}

impl PrefillScratch {
    /// Allocates the largest layer, activation, and attention buffers in `plan`.
    pub fn new(context: &Context, plan: leone::PrefillPlan) -> Result<Self> {
        Self::with_capacity(context, plan, PrefillCapacity::from_plan(&plan)?)
    }

    /// Allocates buffers that cover every plan in the family of `plan`.
    ///
    /// The family is defined by [`leone::Backend::prefill_workspace_bound`].
    pub fn for_family(context: &Context, plan: leone::PrefillPlan) -> Result<Self> {
        Self::with_capacity(context, plan, PrefillCapacity::family_bound(&plan)?)
    }

    /// Returns the bytes that [`Self::for_family`] retains for `plan`.
    pub fn family_usage(plan: &leone::PrefillPlan) -> Result<leone::PrefillWorkspace> {
        prefill_usage(&prefill_family_dimensions(plan)?)
    }

    fn with_capacity(
        context: &Context,
        plan: leone::PrefillPlan,
        capacity: PrefillCapacity,
    ) -> Result<Self> {
        let allocation = prefill_allocation(&capacity)?;
        let buffers = PrefillBuffers::new(context, &allocation)?;
        Ok(Self {
            dequantized_weights: buffers.dequantized_weights,
            converted_input: buffers.converted_input,
            converted_query: buffers.converted_query,
            scores: buffers.scores,
            probabilities: buffers.probabilities,
            head_output: buffers.head_output,
            converted_kv: buffers.converted_kv,
            cublaslt_workspace: buffers.cublaslt_workspace,
            plan,
            capacity,
            retained_usage: allocation.usage,
        })
    }

    /// Returns the query tile bounded by the score and probability byte budget.
    pub fn attention_query_tile(&self) -> usize {
        prefill_attention_query_tile(&self.plan)
    }

    /// Returns bytes retained by the physical scratch buffers.
    pub const fn usage(&self) -> leone::PrefillWorkspace {
        self.retained_usage
    }

    pub(crate) fn can_reuse(&self, plan: &leone::PrefillPlan) -> bool {
        self.capacity.layout_matches(plan)
    }

    /// Returns whether `plan` runs in the current buffers without growth or replacement.
    pub(crate) fn covers(&self, plan: &leone::PrefillPlan) -> Result<bool> {
        Ok(self.can_reuse(plan) && self.capacity.grow_for(plan)? == self.capacity)
    }

    pub(crate) fn ensure_capacity(
        &mut self,
        context: &Context,
        plan: leone::PrefillPlan,
    ) -> Result<()> {
        let capacity = self.capacity.grow_for(&plan)?;
        self.grow_buffers(context, plan, capacity)
    }

    /// Grows the buffers to cover every plan in the family of `plan`.
    pub(crate) fn ensure_family(
        &mut self,
        context: &Context,
        plan: leone::PrefillPlan,
    ) -> Result<()> {
        let capacity = self
            .capacity
            .grow_to(&plan, prefill_family_dimensions(&plan)?)?;
        self.grow_buffers(context, plan, capacity)
    }

    fn grow_buffers(
        &mut self,
        context: &Context,
        plan: leone::PrefillPlan,
        capacity: PrefillCapacity,
    ) -> Result<()> {
        let allocation = prefill_allocation(&capacity)?;
        let dequantized_weights = maybe_grow_buffer(
            context,
            &self.dequantized_weights,
            allocation.weight_elements,
        )?;
        let converted_input =
            maybe_grow_buffer(context, &self.converted_input, allocation.input_elements)?;
        let converted_query =
            maybe_grow_buffer(context, &self.converted_query, allocation.query_elements)?;
        let scores = maybe_grow_buffer(context, &self.scores, allocation.attention_elements)?;
        let probabilities =
            maybe_grow_buffer(context, &self.probabilities, allocation.attention_elements)?;
        let head_output = maybe_grow_buffer(context, &self.head_output, allocation.query_elements)?;
        let converted_kv =
            maybe_grow_buffer(context, &self.converted_kv, allocation.compact_kv_elements)?;
        replace_buffer(&mut self.dequantized_weights, dequantized_weights);
        replace_buffer(&mut self.converted_input, converted_input);
        replace_buffer(&mut self.converted_query, converted_query);
        replace_buffer(&mut self.scores, scores);
        replace_buffer(&mut self.probabilities, probabilities);
        replace_buffer(&mut self.head_output, head_output);
        replace_buffer(&mut self.converted_kv, converted_kv);
        self.plan = plan;
        self.capacity = capacity;
        self.retained_usage = allocation.usage;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillGrowthRecovery {
    RuntimeAllocation,
    Budget,
}

pub(crate) fn prefill_growth_recovery(error: &Error) -> Option<PrefillGrowthRecovery> {
    match error {
        Error::Runtime {
            operation: "allocate device memory",
            code: 2,
            ..
        } => Some(PrefillGrowthRecovery::RuntimeAllocation),
        Error::Memory(MemoryError::BudgetExceeded { .. }) => Some(PrefillGrowthRecovery::Budget),
        _ => None,
    }
}

pub(crate) fn clear_cuda_last_error() {
    // SAFETY: The wrapper reads and clears the current thread's CUDA error.
    let _ = unsafe { ffi::ie_cuda_get_last_error() };
}

fn maybe_grow_buffer<T: DeviceCopy>(
    context: &Context,
    current: &DeviceBuffer<T>,
    elements: usize,
) -> Result<Option<DeviceBuffer<T>>> {
    if elements > current.len() {
        Ok(Some(
            context.alloc_class(elements, MemoryClass::PrefillScratch)?,
        ))
    } else {
        Ok(None)
    }
}

fn replace_buffer<T: DeviceCopy>(
    current: &mut DeviceBuffer<T>,
    replacement: Option<DeviceBuffer<T>>,
) {
    if let Some(buffer) = replacement {
        *current = buffer;
    }
}

pub(super) fn prefill_allocation(capacity: &PrefillCapacity) -> Result<PrefillAllocation> {
    let dimensions = capacity.dimensions;
    let usage = prefill_usage(&dimensions)?;
    Ok(PrefillAllocation {
        weight_elements: dimensions.weight_elements,
        input_elements: dimensions.input_elements,
        query_elements: dimensions.query_elements,
        attention_elements: dimensions.attention_elements,
        compact_kv_elements: dimensions.compact_kv_elements,
        usage,
    })
}

pub(super) fn prefill_dimensions(plan: &leone::PrefillPlan) -> Result<PrefillDimensions> {
    extent_dimensions(plan, PrefillExtent::of(plan))
}

/// Returns the componentwise high-water over the family of `plan`.
///
/// Each member has `plan`'s layer dimensions, `min(plan.chunk_tokens(), c)` rows,
/// and `c` positions for every `c` in `1..=plan.context_tokens()`. Every buffer
/// size is nondecreasing in the row count, so these members cover every plan with
/// fewer rows at the same positions.
pub(super) fn prefill_family_dimensions(plan: &leone::PrefillPlan) -> Result<PrefillDimensions> {
    (1..plan.context_tokens()).try_fold(prefill_dimensions(plan)?, |bound, context_tokens| {
        let extent = PrefillExtent {
            chunk_tokens: plan.chunk_tokens().min(context_tokens),
            context_tokens,
        };
        Ok(bound.high_water(extent_dimensions(plan, extent)?))
    })
}

fn extent_dimensions(
    plan: &leone::PrefillPlan,
    extent: PrefillExtent,
) -> Result<PrefillDimensions> {
    let weight_elements = checked_product(
        plan.n_embd(),
        plan.max_matrix_rows(),
        "prefill dequantized weight elements",
    )?;
    let input_elements = checked_product(
        extent.chunk_tokens,
        plan.n_embd().max(plan.n_ff()),
        "prefill converted activation elements",
    )?;
    let attention_tokens = query_tile(plan, extent);
    let query_elements = checked_product3(
        plan.n_head(),
        attention_tokens,
        plan.head_dim(),
        "prefill converted query elements",
    )?;
    let attention_elements = checked_product3(
        plan.n_head(),
        attention_tokens,
        extent.context_tokens,
        "prefill attention score elements",
    )?;
    if attention_elements > PREFILL_ATTENTION_SCORE_BUDGET / 6 {
        return Err(Error::SizeMismatch {
            name: "prefill attention score budget elements",
            expected: PREFILL_ATTENTION_SCORE_BUDGET / 6,
            actual: attention_elements,
        });
    }
    let compact_kv_elements = checked_product3(
        plan.n_head_kv(),
        extent.context_tokens,
        plan.head_dim(),
        "prefill compact KV elements",
    )?
    .checked_mul(2)
    .ok_or(Error::SizeOverflow {
        field: "prefill compact KV elements",
    })?;
    Ok(PrefillDimensions {
        weight_elements,
        input_elements,
        query_elements,
        attention_elements,
        compact_kv_elements,
    })
}

pub(super) fn prefill_usage(dimensions: &PrefillDimensions) -> Result<leone::PrefillWorkspace> {
    let dequantized_weight_bytes = bytes_u64(dimensions.weight_elements, 2)?;
    let converted_activation_bytes = bytes_u64(dimensions.input_elements, 2)?;
    let attention_bytes = prefill_attention_bytes(
        dimensions.query_elements,
        dimensions.attention_elements,
        dimensions.compact_kv_elements,
    )?;
    let cublaslt_bytes =
        u64::try_from(CUBLASLT_WORKSPACE_BYTES).map_err(|_| Error::SizeOverflow {
            field: "cuBLASLt workspace bytes",
        })?;
    let total_bytes = dequantized_weight_bytes
        .checked_add(converted_activation_bytes)
        .and_then(|value| value.checked_add(attention_bytes))
        .and_then(|value| value.checked_add(cublaslt_bytes))
        .ok_or(Error::SizeOverflow {
            field: "prefill workspace bytes",
        })?;
    Ok(leone::PrefillWorkspace {
        dequantized_weight_bytes,
        converted_activation_bytes,
        attention_bytes,
        cublaslt_bytes,
        batch_activation_bytes: 0,
        total_bytes,
    })
}

fn prefill_attention_bytes(
    query_elements: usize,
    attention_elements: usize,
    compact_kv_elements: usize,
) -> Result<u64> {
    bytes_u64(query_elements, 2)?
        .checked_add(bytes_u64(attention_elements, 4)?)
        .and_then(|value| value.checked_add(bytes_u64(attention_elements, 2).ok()?))
        .and_then(|value| value.checked_add(bytes_u64(query_elements, 4).ok()?))
        .and_then(|value| value.checked_add(bytes_u64(compact_kv_elements, 2).ok()?))
        .ok_or(Error::SizeOverflow {
            field: "prefill attention bytes",
        })
}

/// Dequantizes one complete quantized matrix into row-major FP16 storage.
pub fn dequantize_k_f16(
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    output: &mut DeviceBuffer<u16>,
    shape: QuantizedMatrixShape,
) -> Result<()> {
    exact_len("prefill dequant weights", shape.bytes(), weights.len())?;
    let elements = prefill_dequant_elements(shape)?;
    exact_len("prefill dequant output", elements, output.len())?;
    same_devices(stream.device, &[weights.device, output.device])?;
    activate_device(stream.device)?;
    // SAFETY: The checked quantized buffer covers every complete format block.
    // The FP16 output covers one value per logical matrix element.
    check(
        unsafe {
            ffi::ie_launch_dequant_k_f16(
                weights.const_ptr(),
                output.mut_ptr(),
                shape.rows(),
                shape.columns(),
                shape.format().prefill_marker(),
                stream.raw(),
            )
        },
        "launch prefill weight dequantization",
    )
}

pub(super) fn prefill_dequant_elements(shape: QuantizedMatrixShape) -> Result<usize> {
    let elements = checked_product(shape.rows(), shape.columns(), "prefill dequant elements")?;
    validate_element_grid(elements, "prefill dequant grid blocks")?;
    Ok(elements)
}

/// Runs one quantized-weight prefill GEMM through cuBLASLt.
#[allow(clippy::too_many_arguments)]
pub fn prefill_gemm(
    handle: &CublasLt,
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
    tokens: usize,
    scratch: &mut PrefillScratch,
) -> Result<()> {
    validate_prefill_gemm(
        handle, stream, weights, input, output, shape, tokens, scratch,
    )?;
    activate_device(stream.device)?;
    // SAFETY: All matrix ranges and reusable scratch capacities were checked.
    // cuBLASLt consumes them in stream order and does not retain host pointers.
    check_cublas(
        unsafe {
            ffi::ie_cublaslt_prefill_gemm(
                handle.raw(),
                weights.const_ptr(),
                input.const_ptr(),
                output.mut_ptr(),
                scratch.dequantized_weights.mut_ptr(),
                scratch.converted_input.mut_ptr(),
                shape.rows(),
                shape.columns(),
                tokens,
                shape.format().prefill_marker(),
                scratch.cublaslt_workspace.mut_ptr(),
                scratch.cublaslt_workspace.len(),
                stream.raw(),
            )
        },
        "run prefill GEMM",
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_prefill_gemm(
    handle: &CublasLt,
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
    tokens: usize,
    scratch: &PrefillScratch,
) -> Result<()> {
    validate_prefill_gemm_lengths(weights, input, output, shape, tokens)?;
    validate_prefill_gemm_scratch(shape, tokens, scratch)?;
    validate_prefill_gemm_devices(handle, stream, weights, input, output, scratch)
}

fn validate_prefill_gemm_lengths(
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &DeviceBuffer<f32>,
    shape: QuantizedMatrixShape,
    tokens: usize,
) -> Result<()> {
    exact_len("prefill GEMM weights", shape.bytes(), weights.len())?;
    capacity(
        "prefill GEMM input",
        checked_product(tokens, shape.columns(), "prefill GEMM input")?,
        input.len(),
    )?;
    capacity(
        "prefill GEMM output",
        checked_product(tokens, shape.rows(), "prefill GEMM output")?,
        output.len(),
    )
}

fn validate_prefill_gemm_scratch(
    shape: QuantizedMatrixShape,
    tokens: usize,
    scratch: &PrefillScratch,
) -> Result<()> {
    if tokens > scratch.plan.chunk_tokens() {
        return Err(Error::SizeMismatch {
            name: "prefill GEMM scratch plan",
            expected: scratch.plan.chunk_tokens(),
            actual: tokens,
        });
    }
    if shape.rows() > scratch.plan.max_matrix_rows() {
        return Err(Error::SizeMismatch {
            name: "prefill GEMM scratch rows",
            expected: scratch.plan.max_matrix_rows(),
            actual: shape.rows(),
        });
    }
    let max_input_columns = scratch.plan.n_embd().max(scratch.plan.n_ff());
    if shape.columns() > max_input_columns {
        return Err(Error::SizeMismatch {
            name: "prefill GEMM scratch columns",
            expected: max_input_columns,
            actual: shape.columns(),
        });
    }
    let weight_elements = prefill_dequant_elements(shape)?;
    if weight_elements > scratch.dequantized_weights.len() {
        return Err(Error::SizeMismatch {
            name: "prefill GEMM weight scratch",
            expected: scratch.dequantized_weights.len(),
            actual: weight_elements,
        });
    }
    let input_elements = tokens
        .checked_mul(shape.columns())
        .ok_or(Error::SizeOverflow {
            field: "prefill GEMM converted input elements",
        })?;
    if input_elements > scratch.converted_input.len() {
        return Err(Error::SizeMismatch {
            name: "prefill GEMM input scratch",
            expected: scratch.converted_input.len(),
            actual: input_elements,
        });
    }
    Ok(())
}

fn validate_prefill_gemm_devices(
    handle: &CublasLt,
    stream: &Stream,
    weights: &DeviceBuffer<u8>,
    input: &DeviceBuffer<f32>,
    output: &DeviceBuffer<f32>,
    scratch: &PrefillScratch,
) -> Result<()> {
    same_devices(
        stream.device,
        &[
            handle.device,
            weights.device,
            input.device,
            output.device,
            scratch.dequantized_weights.device,
            scratch.converted_input.device,
            scratch.cublaslt_workspace.device,
        ],
    )
}

/// Runs causal position-block attention with an FP16 KV cache.
#[allow(clippy::too_many_arguments)]
pub fn attention_prefill_f16(
    handle: &CublasLt,
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    key_cache: &DeviceBuffer<u16>,
    value_cache: &DeviceBuffer<u16>,
    output: &mut DeviceBuffer<f32>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
    scratch: &mut PrefillScratch,
) -> Result<()> {
    check_prefill_attention(
        handle,
        stream,
        query,
        key_cache,
        value_cache,
        output,
        shape,
        start_position,
        tokens,
        scratch,
        shape.cache_elements(),
    )?;
    activate_device(stream.device)?;
    let tile = scratch.attention_query_tile();
    let launch_chunk = |first, count, offset| {
        // SAFETY: Full buffer ranges and devices were checked above. Each subrange
        // fits those buffers, and each launch uses at most the allocated query tile.
        check_cublas(
            unsafe {
                ffi::ie_cublaslt_attention_prefill_f16(
                    handle.raw(),
                    query.const_ptr().add(offset),
                    key_cache.const_ptr(),
                    value_cache.const_ptr(),
                    output.mut_ptr().add(offset),
                    scratch.converted_query.mut_ptr(),
                    scratch.scores.mut_ptr(),
                    scratch.probabilities.mut_ptr(),
                    scratch.head_output.mut_ptr(),
                    shape.n_head(),
                    shape.n_head_kv(),
                    shape.head_dim(),
                    shape.max_context(),
                    start_position + first,
                    count,
                    scratch.cublaslt_workspace.mut_ptr(),
                    scratch.cublaslt_workspace.len(),
                    stream.raw(),
                )
            },
            "run tiled FP16 prefill attention",
        )
    };
    attention_rows::for_prefill_subchunks(tile, tokens, shape.query_elements(), launch_chunk)
}

/// Runs causal position-block attention with an FP32 KV cache.
#[allow(clippy::too_many_arguments)]
pub fn attention_prefill_f32(
    handle: &CublasLt,
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    key_cache: &DeviceBuffer<f32>,
    value_cache: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<f32>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
    scratch: &mut PrefillScratch,
) -> Result<()> {
    check_prefill_attention(
        handle,
        stream,
        query,
        key_cache,
        value_cache,
        output,
        shape,
        start_position,
        tokens,
        scratch,
        shape.cache_elements(),
    )?;
    activate_device(stream.device)?;
    let tile = scratch.attention_query_tile();
    let launch_chunk = |first, count, offset| {
        // SAFETY: Full buffer ranges and devices were checked above. Each subrange
        // fits those buffers, and each launch uses at most the allocated query tile.
        check_cublas(
            unsafe {
                ffi::ie_cublaslt_attention_prefill_f32(
                    handle.raw(),
                    query.const_ptr().add(offset),
                    key_cache.const_ptr(),
                    value_cache.const_ptr(),
                    output.mut_ptr().add(offset),
                    scratch.converted_query.mut_ptr(),
                    scratch.scores.mut_ptr(),
                    scratch.probabilities.mut_ptr(),
                    scratch.head_output.mut_ptr(),
                    scratch.converted_kv.mut_ptr(),
                    shape.n_head(),
                    shape.n_head_kv(),
                    shape.head_dim(),
                    shape.max_context(),
                    start_position + first,
                    count,
                    scratch.cublaslt_workspace.mut_ptr(),
                    scratch.cublaslt_workspace.len(),
                    stream.raw(),
                )
            },
            "run tiled FP32-cache prefill attention",
        )
    };
    attention_rows::for_prefill_subchunks(tile, tokens, shape.query_elements(), launch_chunk)
}

/// Runs causal position-block attention with a `q8` KV cache.
#[allow(clippy::too_many_arguments)]
pub fn attention_prefill_q8(
    handle: &CublasLt,
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    key_cache: &DeviceBuffer<u8>,
    value_cache: &DeviceBuffer<u8>,
    output: &mut DeviceBuffer<f32>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
    scratch: &mut PrefillScratch,
) -> Result<()> {
    let cache_bytes = checked_product(
        shape.cache_elements() / 32,
        34,
        "q8 prefill attention cache bytes",
    )?;
    check_prefill_attention(
        handle,
        stream,
        query,
        key_cache,
        value_cache,
        output,
        shape,
        start_position,
        tokens,
        scratch,
        cache_bytes,
    )?;
    activate_device(stream.device)?;
    let tile = scratch.attention_query_tile();
    let launch_chunk = |first, count, offset| {
        // SAFETY: Full buffer ranges and devices were checked above. Each subrange
        // fits those buffers, and each launch uses at most the allocated query tile.
        check_cublas(
            unsafe {
                ffi::ie_cublaslt_attention_prefill_q8(
                    handle.raw(),
                    key_cache.const_ptr(),
                    value_cache.const_ptr(),
                    query.const_ptr().add(offset),
                    output.mut_ptr().add(offset),
                    scratch.converted_query.mut_ptr(),
                    scratch.scores.mut_ptr(),
                    scratch.probabilities.mut_ptr(),
                    scratch.head_output.mut_ptr(),
                    scratch.converted_kv.mut_ptr(),
                    shape.n_head(),
                    shape.n_head_kv(),
                    shape.head_dim(),
                    shape.max_context(),
                    start_position + first,
                    count,
                    scratch.cublaslt_workspace.mut_ptr(),
                    scratch.cublaslt_workspace.len(),
                    stream.raw(),
                )
            },
            "run tiled q8-cache prefill attention",
        )
    };
    attention_rows::for_prefill_subchunks(tile, tokens, shape.query_elements(), launch_chunk)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check_prefill_span_attention(
    handle: &CublasLt,
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    spans: &DeviceBuffer<KvSpanDescriptor>,
    output: &DeviceBuffer<f32>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
    scratch: &PrefillScratch,
) -> Result<usize> {
    let query_elements = validate_prefill_attention_shape(scratch, shape, start_position, tokens)?;
    if spans.is_empty() {
        return Err(Error::Zero {
            field: "prefill KV span descriptors",
        });
    }
    capacity("span prefill attention query", query_elements, query.len())?;
    capacity(
        "span prefill attention output",
        query_elements,
        output.len(),
    )?;
    same_devices(
        stream.device,
        &[
            handle.device,
            query.device,
            spans.device,
            output.device,
            scratch.converted_query.device,
            scratch.scores.device,
            scratch.probabilities.device,
            scratch.head_output.device,
            scratch.converted_kv.device,
            scratch.cublaslt_workspace.device,
        ],
    )?;
    Ok(query_elements)
}

#[allow(clippy::too_many_arguments)]
fn check_prefill_attention<T: DeviceCopy>(
    handle: &CublasLt,
    stream: &Stream,
    query: &DeviceBuffer<f32>,
    key_cache: &DeviceBuffer<T>,
    value_cache: &DeviceBuffer<T>,
    output: &DeviceBuffer<f32>,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
    scratch: &PrefillScratch,
    cache_elements: usize,
) -> Result<()> {
    let query_elements = validate_prefill_attention_shape(scratch, shape, start_position, tokens)?;
    validate_prefill_attention_lengths(
        query,
        key_cache,
        value_cache,
        output,
        query_elements,
        cache_elements,
    )?;
    same_devices(
        stream.device,
        &[
            handle.device,
            query.device,
            key_cache.device,
            value_cache.device,
            output.device,
            scratch.converted_query.device,
            scratch.scores.device,
            scratch.probabilities.device,
            scratch.head_output.device,
            scratch.converted_kv.device,
            scratch.cublaslt_workspace.device,
        ],
    )
}

fn validate_prefill_attention_shape(
    scratch: &PrefillScratch,
    shape: AttentionShape,
    start_position: usize,
    tokens: usize,
) -> Result<usize> {
    let plan = scratch.plan;
    let context_length = start_position
        .checked_add(tokens)
        .ok_or(Error::SizeOverflow {
            field: "prefill attention context length",
        })?;
    if context_length > shape.max_context()
        || context_length > plan.context_tokens()
        || tokens > plan.chunk_tokens()
    {
        return Err(Error::ContextLength {
            context_length,
            max_context: shape.max_context().min(plan.context_tokens()),
        });
    }
    if shape.n_head() != plan.n_head()
        || shape.n_head_kv() != plan.n_head_kv()
        || shape.head_dim() != plan.head_dim()
    {
        let expected_query = checked_product(
            plan.n_head(),
            plan.head_dim(),
            "prefill attention plan query elements",
        )?;
        let actual_query = checked_product(
            shape.n_head(),
            shape.head_dim(),
            "prefill attention query elements",
        )?;
        return Err(Error::SizeMismatch {
            name: "prefill attention plan",
            expected: expected_query,
            actual: actual_query,
        });
    }
    checked_product(
        tokens,
        shape.query_elements(),
        "prefill attention query elements",
    )
}

fn validate_prefill_attention_lengths<T: DeviceCopy>(
    query: &DeviceBuffer<f32>,
    key_cache: &DeviceBuffer<T>,
    value_cache: &DeviceBuffer<T>,
    output: &DeviceBuffer<f32>,
    query_elements: usize,
    cache_elements: usize,
) -> Result<()> {
    exact_len("prefill attention query", query_elements, query.len())?;
    exact_len("prefill attention output", query_elements, output.len())?;
    exact_len(
        "prefill attention key cache",
        cache_elements,
        key_cache.len(),
    )?;
    exact_len(
        "prefill attention value cache",
        cache_elements,
        value_cache.len(),
    )
}
