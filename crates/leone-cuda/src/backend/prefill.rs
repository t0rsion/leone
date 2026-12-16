use super::*;

struct PrefillGrowthFailure {
    error: BackendError,
    recovery: Option<PrefillGrowthRecovery>,
}

pub(super) fn launch_prefill_gemm(
    backend: &mut CudaBackend,
    weights: &CudaBuffer,
    input: &CudaBuffer,
    output: &mut CudaBuffer,
    shape: crate::QuantizedMatrixShape,
    tokens: usize,
) -> Result<(), BackendError> {
    let handle = backend
        .cublaslt
        .as_ref()
        .ok_or_else(|| BackendError::operation("run prefill GEMM", "cuBLASLt is not prepared"))?;
    let scratch = backend.prefill_scratch.as_mut().ok_or_else(|| {
        BackendError::operation("run prefill GEMM", "prefill workspace is not prepared")
    })?;
    map_cuda_result(
        prefill_gemm(
            handle,
            &backend.stream,
            weights.bytes()?,
            input.f32()?,
            output.f32_mut()?,
            shape,
            tokens,
            scratch,
        ),
        "run prefill GEMM",
    )
}

pub(super) fn ensure_prefill_gemm_scratch(
    backend: &mut CudaBackend,
    columns: usize,
    shape: crate::QuantizedMatrixShape,
) -> Result<(), BackendError> {
    if !backend.gemv_scratch.contains_key(&columns) {
        let scratch = GemvScratch::new(&backend.context, shape)
            .map_err(|error| cuda_error("allocate future decode GEMV scratch", error))?;
        backend.gemv_scratch.insert(columns, scratch);
    }
    Ok(())
}

impl CudaBackend {
    pub(super) fn prepare_prefill_scratch(
        &mut self,
        plan: PrefillPlan,
    ) -> Result<PrefillWorkspace, BackendError> {
        let can_reuse = self
            .prefill_scratch
            .as_ref()
            .is_some_and(|scratch| scratch.can_reuse(&plan));
        if can_reuse {
            match self.grow_prefill_scratch(plan) {
                Ok(usage) => Ok(usage),
                Err(failure) if failure.recovery.is_some() => {
                    self.retry_prefill_scratch(plan, failure)
                }
                Err(failure) => Err(failure.error),
            }
        } else {
            self.allocate_prefill_scratch(plan)
        }
    }

    pub(super) fn validate_prefill_numerics(&self, plan: PrefillPlan) -> Result<(), BackendError> {
        if plan.numerics() == PrefillNumerics::DecodeEquivalent
            && !self.decode_equivalent_prefill_supported()
        {
            return Err(BackendError::operation(
                "prepare decode-equivalent prefill",
                "the CUDA backend does not support decode-equivalent prefill",
            ));
        }
        Ok(())
    }

    fn grow_prefill_scratch(
        &mut self,
        plan: PrefillPlan,
    ) -> std::result::Result<PrefillWorkspace, PrefillGrowthFailure> {
        let scratch = self
            .prefill_scratch
            .as_mut()
            .ok_or_else(|| PrefillGrowthFailure {
                error: BackendError::operation("reuse prefill workspace", "scratch is missing"),
                recovery: None,
            })?;
        if let Err(error) = scratch.ensure_capacity(&self.context, plan) {
            return Err(PrefillGrowthFailure {
                recovery: prefill_growth_recovery(&error),
                error: cuda_error("grow prefill workspace", error),
            });
        }
        Ok(scratch.usage())
    }

    fn retry_prefill_scratch(
        &mut self,
        plan: PrefillPlan,
        failure: PrefillGrowthFailure,
    ) -> Result<PrefillWorkspace, BackendError> {
        let growth_error = failure.error.to_string();
        // Only prefill scratch is cleared. Session buffers stay live for the retry.
        self.stream.synchronize().map_err(|error| {
            BackendError::operation(
                "retry prefill workspace",
                format!("{growth_error}; fence failed: {error}"),
            )
        })?;
        if failure.recovery == Some(PrefillGrowthRecovery::RuntimeAllocation) {
            clear_cuda_last_error();
        }
        self.allocate_prefill_scratch(plan)
            .map_err(|error| match error {
                BackendError::Memory(_) => error,
                error => BackendError::operation(
                    "retry prefill workspace",
                    format!("{growth_error}; allocation failed: {error}"),
                ),
            })
    }

    /// Fences pending prefill work and creates the cuBLASLt handle once.
    pub(super) fn begin_prefill_replacement(&mut self) -> Result<(), BackendError> {
        self.stream
            .synchronize()
            .map_err(|error| cuda_error("fence prefill workspace replacement", error))?;
        self.prefill_plan = None;
        if self.cublaslt.is_none() {
            self.cublaslt = Some(
                CublasLt::new(&self.context)
                    .map_err(|error| cuda_error("create cuBLASLt handle", error))?,
            );
            self.untracked.library_handles = self
                .untracked
                .library_handles
                .checked_add(1)
                .expect("library handle count overflow");
        }
        Ok(())
    }

    /// Rejects a plan that a reserved prefill scratch does not cover.
    ///
    /// Without this check the plan would grow or replace the scratch outside its reservation.
    pub(super) fn check_reserved_prefill(&self, plan: PrefillPlan) -> Result<(), BackendError> {
        if !self.prefill_reserved {
            return Ok(());
        }
        let covered = match &self.prefill_scratch {
            Some(scratch) => scratch
                .covers(&plan)
                .map_err(|error| cuda_error("check reserved prefill workspace", error))?,
            None => false,
        };
        if covered {
            return Ok(());
        }
        Err(BackendError::operation(
            "prepare prefill",
            "the plan exceeds the reserved prefill workspace",
        ))
    }

    /// Grows the reusable prefill scratch, or replaces it, to cover every plan in `plan`'s family.
    pub(super) fn reserve_prefill_family(
        &mut self,
        plan: PrefillPlan,
    ) -> std::result::Result<PrefillWorkspace, crate::Error> {
        if let Some(scratch) = self
            .prefill_scratch
            .as_mut()
            .filter(|scratch| scratch.can_reuse(&plan))
        {
            scratch.ensure_family(&self.context, plan)?;
            return Ok(scratch.usage());
        }
        self.prefill_scratch = None;
        let scratch = PrefillScratch::for_family(&self.context, plan)?;
        let usage = scratch.usage();
        self.prefill_scratch = Some(scratch);
        Ok(usage)
    }

    fn allocate_prefill_scratch(
        &mut self,
        plan: PrefillPlan,
    ) -> Result<PrefillWorkspace, BackendError> {
        self.prefill_scratch = None;
        let scratch = PrefillScratch::new(&self.context, plan)
            .map_err(|error| cuda_error("allocate prefill workspace", error))?;
        let usage = scratch.usage();
        self.prefill_scratch = Some(scratch);
        Ok(usage)
    }
}
