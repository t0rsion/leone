use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrefillGemmMode {
    Rows,
    SimdgroupMatrix,
}

/// Token extent of one simdgroup-matrix prefill threadgroup.
///
/// Each SIMD group owns eight rows across all tokens. Both tiles accumulate
/// 8-column K steps in ascending order to preserve rounding across chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrefillMatrixTile {
    Tokens8,
    Tokens32,
}

impl PrefillMatrixTile {
    pub(super) const fn for_tokens(tokens: usize) -> Self {
        if tokens <= PREFILL_MATRIX_SHORT_CHUNK {
            Self::Tokens8
        } else {
            Self::Tokens32
        }
    }

    pub(super) const fn op(self) -> u32 {
        match self {
            Self::Tokens8 => OP_PREFILL_GEMM_T8,
            Self::Tokens32 => OP_PREFILL_GEMM_T32,
        }
    }

    const fn tokens(self) -> usize {
        match self {
            Self::Tokens8 => 8,
            Self::Tokens32 => 32,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct PrefillGemmDispatch {
    pub(super) shape: QuantMatrix,
    pub(super) tokens: usize,
    pub(super) mode: PrefillGemmMode,
}

pub(super) fn prefill_dispatch_groups(
    shape: QuantMatrix,
    tokens: usize,
) -> Result<usize, BackendError> {
    let tile = PrefillMatrixTile::for_tokens(tokens);
    let row_tiles = shape.rows().div_ceil(PREFILL_MATRIX_ROW_TILE);
    let token_tiles = tokens.div_ceil(tile.tokens());
    batch_elements(token_tiles, row_tiles, "prefill dispatch groups")
}

pub(super) fn prefill_dispatch_threads(
    shape: QuantMatrix,
    tokens: usize,
) -> Result<usize, BackendError> {
    let groups = prefill_dispatch_groups(shape, tokens)?;
    let threads = batch_elements(groups, PREFILL_MATRIX_THREADS, "prefill dispatch threads")?;
    as_u32("prefill dispatch threads", threads)?;
    Ok(threads)
}

/// Selects the prefill product order from the device alone.
///
/// The chunk length never selects the order, so chunked and one-chunk prefill
/// round each output identically. The chunk length selects only the
/// `PrefillMatrixTile`, and the matrix kernel masks short token tiles.
pub(super) fn select_prefill_gemm_mode(supports_simdgroup_matrix: bool) -> PrefillGemmMode {
    if supports_simdgroup_matrix {
        PrefillGemmMode::SimdgroupMatrix
    } else {
        PrefillGemmMode::Rows
    }
}

pub(super) fn select_prefill_gemm_mode_with_numerics(
    supports_simdgroup_matrix: bool,
    numerics: PrefillNumerics,
) -> PrefillGemmMode {
    if numerics == PrefillNumerics::DecodeEquivalent {
        return PrefillGemmMode::Rows;
    }
    select_prefill_gemm_mode(supports_simdgroup_matrix)
}

impl MetalBackend {
    pub(super) fn prefill_gemm_args(
        &self,
        weights: &MetalBuffer,
        input: &MetalBuffer,
        output: &MetalBuffer,
        dispatch: PrefillGemmDispatch,
    ) -> Result<DispatchArgs, BackendError> {
        check_nonzero_tokens(dispatch.tokens, "prefill tokens")?;
        self.check_prefill_gemm_buffers(weights, input, output, dispatch.shape, dispatch.tokens)?;
        if dispatch.mode == PrefillGemmMode::Rows {
            return Self::gemv_args(dispatch.shape, dispatch.tokens, false);
        }
        let threads = prefill_dispatch_threads(dispatch.shape, dispatch.tokens)?;
        Self::configured_prefill_args(dispatch, threads)
    }

    fn configured_prefill_args(
        dispatch: PrefillGemmDispatch,
        dispatch_threads: usize,
    ) -> Result<DispatchArgs, BackendError> {
        let PrefillGemmDispatch { shape, tokens, .. } = dispatch;
        let tile = PrefillMatrixTile::for_tokens(tokens);
        let mut args = Self::args(tile.op(), dispatch_threads)?;
        Self::configure_quant_args(&mut args, shape)?;
        args.tokens = as_u32("prefill tokens", tokens)?;
        args.tile_tokens = as_u32("prefill token tile", tile.tokens())?;
        args.prefill_tile_rows = as_u32("prefill row tile", PREFILL_MATRIX_ROW_TILE)?;
        args.prefill_k_tile = as_u32("prefill K tile", PREFILL_MATRIX_K_TILE)?;
        Ok(args)
    }

    pub(super) fn dispatch_prefill_gemm(
        &mut self,
        weights: &MetalBuffer,
        input: &MetalBuffer,
        output: &mut MetalBuffer,
        dispatch: PrefillGemmDispatch,
    ) -> Result<(), BackendError> {
        let args = self.prefill_gemm_args(weights, input, output, dispatch)?;
        self.dispatch(
            args,
            [
                Some(weights),
                Some(input),
                Some(output),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
        )
    }

    pub(super) fn prefill_gemm_mode(&self) -> PrefillGemmMode {
        select_prefill_gemm_mode_with_numerics(
            self.device.supports_simdgroup_matrix,
            self.prefill_numerics,
        )
    }

    pub(super) fn check_decode_equivalent_prefill_plan(
        plan: PrefillPlan,
    ) -> Result<(), BackendError> {
        if plan.head_dim() > DECODE_EQUIVALENT_MAX_HEAD_DIM || !plan.head_dim().is_multiple_of(2) {
            return Err(BackendError::operation(
                "prepare Metal prefill",
                format!(
                    "decode-equivalent mode requires an even head_dim at most {DECODE_EQUIVALENT_MAX_HEAD_DIM}"
                ),
            ));
        }
        let expected_n_embd =
            plan.n_head()
                .checked_mul(plan.head_dim())
                .ok_or(BackendError::SizeOverflow {
                    field: "decode-equivalent embedding width",
                })?;
        if plan.n_embd() != expected_n_embd {
            return Err(BackendError::SizeMismatch {
                name: "decode-equivalent embedding width",
                expected: expected_n_embd,
                actual: plan.n_embd(),
            });
        }
        Ok(())
    }

    pub(super) fn check_prefill_gemm_buffers(
        &self,
        weights: &MetalBuffer,
        input: &MetalBuffer,
        output: &MetalBuffer,
        shape: QuantMatrix,
        tokens: usize,
    ) -> Result<(), BackendError> {
        Self::check_quant(weights, shape, "prefill weights")?;
        Self::check_storage_pair(
            input,
            BufferStorage::F32,
            "prefill input",
            output,
            BufferStorage::F32,
            "prefill output",
        )?;
        let input_elements = batch_elements(tokens, shape.columns(), "prefill input elements")?;
        check_u32_index_range(input_elements, "prefill input scalar index")?;
        Self::check_elements(input, input_elements, "prefill input")?;
        let output_elements = batch_elements(tokens, shape.rows(), "prefill output elements")?;
        check_u32_index_range(output_elements, "prefill output scalar index")?;
        Self::check_elements(output, output_elements, "prefill output")
    }
}
