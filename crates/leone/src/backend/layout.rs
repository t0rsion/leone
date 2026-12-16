use super::*;

const K_BLOCK_ELEMENTS: usize = 256;
const Q4_K_BLOCK_BYTES: usize = 144;
const Q6_K_BLOCK_BYTES: usize = 210;
const Q8_0_BLOCK_ELEMENTS: usize = 32;
const Q8_0_BLOCK_BYTES: usize = 34;

/// Checks that a buffer layout equals the expected layout.
pub fn check_layout(
    name: &'static str,
    expected: BufferLayout,
    actual: BufferLayout,
) -> Result<(), BackendError> {
    if expected == actual {
        Ok(())
    } else {
        Err(BackendError::Operation {
            operation: "check buffer layout",
            message: format!("{name} has {actual:?}, expected {expected:?}"),
        })
    }
}

/// Reports an operation attempted on unsupported buffer storage.
pub fn storage_error(operation: &'static str, storage: BufferStorage) -> BackendError {
    BackendError::Operation {
        operation,
        message: format!("buffer storage is {storage:?}"),
    }
}

/// The scalar or quantized storage held by an opaque backend buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BufferStorage {
    BF16,
    F16,
    F32,
    U32,
    Q8Kv,
    Q8Zero,
    Q4K,
    Q6K,
}

/// A checked buffer layout with logical element and physical byte counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BufferLayout {
    storage: BufferStorage,
    elements: usize,
    bytes: usize,
}

/// Exact physical bytes and layout for one portable backend buffer snapshot.
///
/// The host-owned bytes are outside `MemoryAccounting` and `MemoryBudget` until restored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferSnapshot {
    layout: BufferLayout,
    bytes: Vec<u8>,
}

impl BufferSnapshot {
    /// Creates a snapshot only when its physical byte count matches the layout.
    pub fn new(layout: BufferLayout, bytes: Vec<u8>) -> Result<Self, BackendError> {
        if bytes.len() != layout.bytes() {
            return Err(BackendError::SizeMismatch {
                name: "snapshot bytes",
                expected: layout.bytes(),
                actual: bytes.len(),
            });
        }
        Ok(Self { layout, bytes })
    }

    pub const fn layout(&self) -> BufferLayout {
        self.layout
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl BufferLayout {
    /// Checks a dense BF16 buffer with little-endian source bytes.
    pub fn bf16(elements: usize) -> Result<Self, BackendError> {
        Self::dense(BufferStorage::BF16, elements, 2)
    }

    /// Checks a dense f16 buffer.
    pub fn f16(elements: usize) -> Result<Self, BackendError> {
        Self::dense(BufferStorage::F16, elements, 2)
    }

    /// Checks a dense f32 buffer.
    pub fn f32(elements: usize) -> Result<Self, BackendError> {
        Self::dense(BufferStorage::F32, elements, 4)
    }

    /// Checks a dense u32 buffer.
    pub fn u32(elements: usize) -> Result<Self, BackendError> {
        Self::dense(BufferStorage::U32, elements, 4)
    }

    /// Checks q8_0 KV storage with one FP16 scale per 32 values.
    pub fn q8_kv(elements: usize) -> Result<Self, BackendError> {
        nonzero("Q8 KV elements", elements)?;
        divisible("Q8 KV elements", elements, Q8_0_BLOCK_ELEMENTS)?;
        let bytes = (elements / Q8_0_BLOCK_ELEMENTS)
            .checked_mul(Q8_0_BLOCK_BYTES)
            .ok_or(BackendError::SizeOverflow {
                field: "Q8 KV buffer bytes",
            })?;
        Ok(Self {
            storage: BufferStorage::Q8Kv,
            elements,
            bytes,
        })
    }

    /// Checks a quantized buffer with complete blocks for its format.
    pub fn quantized(elements: usize, format: QuantFormat) -> Result<Self, BackendError> {
        nonzero("quantized elements", elements)?;
        divisible("quantized elements", elements, format.block_elements())?;
        let blocks = elements / format.block_elements();
        let bytes = blocks
            .checked_mul(format.block_bytes())
            .ok_or(BackendError::SizeOverflow {
                field: "quantized buffer bytes",
            })?;
        Ok(Self {
            storage: format.storage(),
            elements,
            bytes,
        })
    }

    fn dense(
        storage: BufferStorage,
        elements: usize,
        element_bytes: usize,
    ) -> Result<Self, BackendError> {
        nonzero("buffer elements", elements)?;
        let bytes = elements
            .checked_mul(element_bytes)
            .ok_or(BackendError::SizeOverflow {
                field: "dense buffer bytes",
            })?;
        Ok(Self {
            storage,
            elements,
            bytes,
        })
    }

    pub const fn storage(self) -> BufferStorage {
        self.storage
    }

    pub const fn elements(self) -> usize {
        self.elements
    }

    pub const fn bytes(self) -> usize {
        self.bytes
    }
}

/// A quantized model-weight format supported by the runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantFormat {
    Q4K,
    Q6K,
    Q8Zero,
}

impl QuantFormat {
    /// Returns the logical values stored by one weight block.
    pub const fn block_elements(self) -> usize {
        match self {
            Self::Q4K | Self::Q6K => K_BLOCK_ELEMENTS,
            Self::Q8Zero => Q8_0_BLOCK_ELEMENTS,
        }
    }

    /// Returns the physical bytes stored by one weight block.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4K => Q4_K_BLOCK_BYTES,
            Self::Q6K => Q6_K_BLOCK_BYTES,
            Self::Q8Zero => Q8_0_BLOCK_BYTES,
        }
    }

    pub const fn storage(self) -> BufferStorage {
        match self {
            Self::Q4K => BufferStorage::Q4K,
            Self::Q6K => BufferStorage::Q6K,
            Self::Q8Zero => BufferStorage::Q8Zero,
        }
    }
}

/// A checked row-major quantized matrix shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QuantMatrix {
    rows: usize,
    columns: usize,
    format: QuantFormat,
}

impl QuantMatrix {
    /// Checks `[rows][columns]` storage with complete row blocks.
    pub fn new(rows: usize, columns: usize, format: QuantFormat) -> Result<Self, BackendError> {
        nonzero("matrix rows", rows)?;
        nonzero("matrix columns", columns)?;
        divisible("matrix columns", columns, format.block_elements())?;
        rows.checked_mul(columns)
            .ok_or(BackendError::SizeOverflow {
                field: "matrix elements",
            })?;
        Ok(Self {
            rows,
            columns,
            format,
        })
    }

    pub const fn rows(self) -> usize {
        self.rows
    }

    pub const fn columns(self) -> usize {
        self.columns
    }

    pub const fn format(self) -> QuantFormat {
        self.format
    }

    pub fn layout(self) -> Result<BufferLayout, BackendError> {
        BufferLayout::quantized(
            self.rows
                .checked_mul(self.columns)
                .ok_or(BackendError::SizeOverflow {
                    field: "matrix elements",
                })?,
            self.format,
        )
    }

    pub fn row_bytes(self) -> Result<usize, BackendError> {
        (self.columns / self.format.block_elements())
            .checked_mul(self.format.block_bytes())
            .ok_or(BackendError::SizeOverflow {
                field: "matrix row bytes",
            })
    }
}

pub(crate) fn validate_gemm_rows_admission(
    shape: QuantMatrix,
    positions: usize,
) -> Result<(), BackendError> {
    nonzero("verifier positions", positions)?;
    if positions > 8 {
        return Err(BackendError::operation(
            "prepare verifier GEMV",
            "position count exceeds eight",
        ));
    }
    shape.layout()?;
    let input = positions
        .checked_mul(shape.columns())
        .ok_or(BackendError::SizeOverflow {
            field: "verifier GEMV input elements",
        })?;
    let output = positions
        .checked_mul(shape.rows())
        .ok_or(BackendError::SizeOverflow {
            field: "verifier GEMV output elements",
        })?;
    BufferLayout::f32(input)?;
    BufferLayout::f32(output)?;
    Ok(())
}

/// A checked dense row shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VectorShape {
    rows: usize,
    columns: usize,
}

impl VectorShape {
    /// Checks `[rows][columns]` dense storage.
    pub fn new(rows: usize, columns: usize) -> Result<Self, BackendError> {
        nonzero("vector rows", rows)?;
        nonzero("vector columns", columns)?;
        rows.checked_mul(columns)
            .ok_or(BackendError::SizeOverflow {
                field: "vector elements",
            })?;
        Ok(Self { rows, columns })
    }

    pub const fn rows(self) -> usize {
        self.rows
    }

    pub const fn columns(self) -> usize {
        self.columns
    }

    pub fn elements(self) -> Result<usize, BackendError> {
        self.rows
            .checked_mul(self.columns)
            .ok_or(BackendError::SizeOverflow {
                field: "vector elements",
            })
    }
}

/// A checked GPT-NeoX RoPE shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RopeShape {
    tokens: usize,
    heads: usize,
    head_dim: usize,
}

/// Selects how RoPE coordinates form complex pairs within one head.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RopePairing {
    /// Pairs coordinate `i` with `i + head_dim / 2`.
    #[default]
    HalfSplit,
    /// Pairs coordinates `2i` and `2i + 1`.
    Adjacent,
}

impl RopeShape {
    /// Checks `[tokens][heads][head_dim]` half-pair storage.
    pub fn new(tokens: usize, heads: usize, head_dim: usize) -> Result<Self, BackendError> {
        nonzero("RoPE tokens", tokens)?;
        nonzero("RoPE heads", heads)?;
        nonzero("RoPE head_dim", head_dim)?;
        divisible("RoPE head_dim", head_dim, 2)?;
        tokens
            .checked_mul(heads)
            .and_then(|value| value.checked_mul(head_dim))
            .ok_or(BackendError::SizeOverflow {
                field: "RoPE elements",
            })?;
        Ok(Self {
            tokens,
            heads,
            head_dim,
        })
    }

    pub const fn tokens(self) -> usize {
        self.tokens
    }

    pub const fn heads(self) -> usize {
        self.heads
    }

    pub const fn head_dim(self) -> usize {
        self.head_dim
    }

    pub fn elements(self) -> Result<usize, BackendError> {
        self.tokens
            .checked_mul(self.heads)
            .and_then(|value| value.checked_mul(self.head_dim))
            .ok_or(BackendError::SizeOverflow {
                field: "RoPE elements",
            })
    }
}

/// A checked batch-1 GQA attention and KV layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AttentionShape {
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    max_context: usize,
}

/// The implementation selected for prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillMethod {
    /// Evaluates one prompt token through the decode path at a time.
    SequentialDecode,
    /// Evaluates position blocks through native GPU kernels.
    ChunkedGpu,
    /// Evaluates position blocks through FP16 cuBLASLt matrix products.
    ChunkedCublasLtFp16,
    /// Evaluates large position blocks through bounded cuBLASLt attention tiles.
    TiledCublasLtFp16,
    /// Reuses retained prompt state without evaluating a prefill segment.
    Reused,
}

impl PrefillMethod {
    /// Returns the stable receipt value for this method.
    pub const fn name(self) -> &'static str {
        match self {
            Self::SequentialDecode => "sequential-decode",
            Self::ChunkedGpu => "chunked-gpu",
            Self::ChunkedCublasLtFp16 => "chunked-cublaslt-fp16",
            Self::TiledCublasLtFp16 => "tiled-cublaslt-fp16",
            Self::Reused => "reused",
        }
    }
}

/// Selects the numerical contract for chunked prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillNumerics {
    /// Uses the backend's default prefill arithmetic.
    BackendPreferred,
    /// Requires bitwise equivalence with repeated decode on supported device,
    /// build, model, KV, and operator shapes.
    DecodeEquivalent,
}

/// A checked workspace plan for one chunked prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillPlan {
    chunk_tokens: usize,
    context_tokens: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_embd: usize,
    n_ff: usize,
    max_matrix_rows: usize,
    numerics: PrefillNumerics,
}

impl PrefillPlan {
    /// Checks the largest position block and layer dimensions used by prefill.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        chunk_tokens: usize,
        context_tokens: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        n_embd: usize,
        n_ff: usize,
        max_matrix_rows: usize,
    ) -> Result<Self, BackendError> {
        validate_prefill_nonzero(
            chunk_tokens,
            context_tokens,
            n_head,
            n_head_kv,
            head_dim,
            n_embd,
            n_ff,
            max_matrix_rows,
        )?;
        validate_prefill_shapes(
            chunk_tokens,
            context_tokens,
            n_head,
            n_head_kv,
            n_embd,
            n_ff,
            max_matrix_rows,
        )?;
        Ok(Self {
            chunk_tokens,
            context_tokens,
            n_head,
            n_head_kv,
            head_dim,
            n_embd,
            n_ff,
            max_matrix_rows,
            numerics: PrefillNumerics::BackendPreferred,
        })
    }

    /// Sets the numerical contract for this prefill plan.
    ///
    /// The caller must match this contract to the KV cache dtype because the
    /// plan does not store that dtype.
    pub const fn with_numerics(mut self, numerics: PrefillNumerics) -> Self {
        self.numerics = numerics;
        self
    }

    pub const fn chunk_tokens(self) -> usize {
        self.chunk_tokens
    }

    pub const fn context_tokens(self) -> usize {
        self.context_tokens
    }

    pub const fn n_head(self) -> usize {
        self.n_head
    }

    pub const fn n_head_kv(self) -> usize {
        self.n_head_kv
    }

    pub const fn head_dim(self) -> usize {
        self.head_dim
    }

    pub const fn n_embd(self) -> usize {
        self.n_embd
    }

    pub const fn n_ff(self) -> usize {
        self.n_ff
    }

    pub const fn max_matrix_rows(self) -> usize {
        self.max_matrix_rows
    }

    /// Returns the numerical contract for this prefill plan.
    pub const fn numerics(self) -> PrefillNumerics {
        self.numerics
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_prefill_nonzero(
    chunk_tokens: usize,
    context_tokens: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    n_embd: usize,
    n_ff: usize,
    max_matrix_rows: usize,
) -> Result<(), BackendError> {
    nonzero("prefill chunk tokens", chunk_tokens)?;
    nonzero("prefill context tokens", context_tokens)?;
    nonzero("prefill n_head", n_head)?;
    nonzero("prefill n_head_kv", n_head_kv)?;
    nonzero("prefill head_dim", head_dim)?;
    nonzero("prefill n_embd", n_embd)?;
    nonzero("prefill n_ff", n_ff)?;
    nonzero("prefill max matrix rows", max_matrix_rows)
}

#[allow(clippy::too_many_arguments)]
fn validate_prefill_shapes(
    chunk_tokens: usize,
    context_tokens: usize,
    n_head: usize,
    n_head_kv: usize,
    n_embd: usize,
    n_ff: usize,
    max_matrix_rows: usize,
) -> Result<(), BackendError> {
    if chunk_tokens > context_tokens {
        return Err(BackendError::SizeMismatch {
            name: "prefill chunk context",
            expected: context_tokens,
            actual: chunk_tokens,
        });
    }
    if !n_head.is_multiple_of(n_head_kv) {
        return Err(BackendError::InvalidGqa { n_head, n_head_kv });
    }
    n_embd
        .checked_mul(max_matrix_rows)
        .ok_or(BackendError::SizeOverflow {
            field: "prefill weight elements",
        })?;
    chunk_tokens
        .checked_mul(n_ff.max(n_embd))
        .ok_or(BackendError::SizeOverflow {
            field: "prefill activation elements",
        })?;
    n_head
        .checked_mul(chunk_tokens)
        .and_then(|value| value.checked_mul(context_tokens))
        .ok_or(BackendError::SizeOverflow {
            field: "prefill attention elements",
        })?;
    Ok(())
}

/// Device scratch reserved for one chunked prefill plan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefillWorkspace {
    pub dequantized_weight_bytes: u64,
    pub converted_activation_bytes: u64,
    pub attention_bytes: u64,
    pub cublaslt_bytes: u64,
    pub batch_activation_bytes: u64,
    pub total_bytes: u64,
}

impl AttentionShape {
    /// Checks Q `[n_head][head_dim]` and KV `[n_head_kv][max_context][head_dim]`.
    pub fn new(
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        max_context: usize,
    ) -> Result<Self, BackendError> {
        nonzero("n_head", n_head)?;
        nonzero("n_head_kv", n_head_kv)?;
        nonzero("head_dim", head_dim)?;
        nonzero("max_context", max_context)?;
        if !n_head.is_multiple_of(n_head_kv) {
            return Err(BackendError::InvalidGqa { n_head, n_head_kv });
        }
        n_head
            .checked_mul(head_dim)
            .ok_or(BackendError::SizeOverflow {
                field: "query elements",
            })?;
        n_head_kv
            .checked_mul(max_context)
            .and_then(|value| value.checked_mul(head_dim))
            .ok_or(BackendError::SizeOverflow {
                field: "KV elements",
            })?;
        Ok(Self {
            n_head,
            n_head_kv,
            head_dim,
            max_context,
        })
    }

    /// Checks a new context capacity with the same head counts and dimension.
    pub fn with_max_context(self, max_context: usize) -> Result<Self, BackendError> {
        Self::new(self.n_head, self.n_head_kv, self.head_dim, max_context)
    }

    pub const fn n_head(self) -> usize {
        self.n_head
    }

    pub const fn n_head_kv(self) -> usize {
        self.n_head_kv
    }

    pub const fn head_dim(self) -> usize {
        self.head_dim
    }

    pub const fn max_context(self) -> usize {
        self.max_context
    }

    pub fn query_elements(self) -> Result<usize, BackendError> {
        self.n_head
            .checked_mul(self.head_dim)
            .ok_or(BackendError::SizeOverflow {
                field: "query elements",
            })
    }

    pub fn projected_kv_elements(self) -> Result<usize, BackendError> {
        self.n_head_kv
            .checked_mul(self.head_dim)
            .ok_or(BackendError::SizeOverflow {
                field: "projected KV elements",
            })
    }

    pub fn cache_elements(self) -> Result<usize, BackendError> {
        self.n_head_kv
            .checked_mul(self.max_context)
            .and_then(|value| value.checked_mul(self.head_dim))
            .ok_or(BackendError::SizeOverflow {
                field: "KV elements",
            })
    }
}

pub(crate) fn validate_verify_attention_admission(
    shape: AttentionShape,
    positions: usize,
) -> Result<(), BackendError> {
    nonzero("verifier attention positions", positions)?;
    if positions > 8 {
        return Err(BackendError::operation(
            "prepare verifier attention",
            "position count exceeds eight",
        ));
    }
    let query_elements = shape.query_elements()?;
    let batch_elements =
        positions
            .checked_mul(query_elements)
            .ok_or(BackendError::SizeOverflow {
                field: "verifier attention elements",
            })?;
    BufferLayout::f32(batch_elements)?;
    Ok(())
}
