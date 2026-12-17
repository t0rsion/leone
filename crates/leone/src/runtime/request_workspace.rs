use super::*;
use crate::backend::{AllocationCharge, LogitRows};
use crate::model::hybrid_forward::rows::RowWorkspace;
use crate::scheduler::RequestWorkspace;
use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, PoisonError};

/// Bytes that bound the row workspaces of one request up to the sequence context limit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestWorkspaceBound {
    /// Cached backend workspace bytes that stay charged to the reserving context.
    pub cached_bytes: u64,
    /// Bytes that one request's prefill, decode, and batch row workspaces own at once.
    pub request: RequestWorkspace,
}

/// Verifier positions of the widest speculative verify that `configure_verify_activations` sizes.
const MAX_VERIFIER_POSITIONS: usize = 8;

/// One dense request's chunked prefill, decode, batch, and speculative verify activations.
type DenseRequestWorkspaces<B> = (
    Option<AllocatedPromptPrefill<B>>,
    Activations<B>,
    VerifyActivations<B>,
    Option<VerifyActivations<B>>,
);

/// Counts live and peak bytes charged through metered allocation contexts.
#[derive(Debug, Default)]
struct AllocationMeter {
    bytes: Mutex<MeterBytes>,
}

#[derive(Debug, Default, Clone, Copy)]
struct MeterBytes {
    live: u64,
    peak: u64,
}

/// Releases one metered charge and the charge it wraps.
struct MeteredCharge {
    meter: Arc<AllocationMeter>,
    bytes: u64,
    _inner: Option<AllocationCharge>,
}

impl Drop for MeteredCharge {
    fn drop(&mut self) {
        let mut bytes = self.meter.lock();
        bytes.live = bytes.live.saturating_sub(self.bytes);
    }
}

impl AllocationMeter {
    fn lock(&self) -> std::sync::MutexGuard<'_, MeterBytes> {
        self.bytes.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn snapshot(&self) -> MeterBytes {
        *self.lock()
    }

    fn reset_peak(&self) {
        let mut bytes = self.lock();
        bytes.peak = bytes.live;
    }

    /// Wraps `inner` so each charge it accepts is also counted here.
    fn context(self: &Arc<Self>, inner: crate::AllocationContext) -> crate::AllocationContext {
        let meter = Arc::clone(self);
        crate::AllocationContext::new(move |class, bytes| {
            let charge = inner.charge(class, bytes)?;
            let mut counted = meter.lock();
            counted.live = counted
                .live
                .checked_add(bytes)
                .ok_or(crate::MemoryError::ByteOverflow)?;
            counted.peak = counted.peak.max(counted.live);
            drop(counted);
            Ok(Some(Box::new(MeteredCharge {
                meter: Arc::clone(&meter),
                bytes,
                _inner: charge,
            }) as AllocationCharge))
        })
    }
}

impl<B: Backend> Runtime<B> {
    /// Allocates cached backend workspaces for the largest request and measures its row workspaces.
    ///
    /// The largest request prefills `min(4096, prefill_chunk_tokens, limit)` rows at the
    /// sequence context limit and decodes `decode_rows` rows in one batch. The cached prefill workspace
    /// covers every plan with at most those rows and positions, so later requests do not
    /// grow it. Cached workspaces stay charged to the active allocation contexts.
    ///
    /// Row workspaces are allocated twice. The first pass grows cached workspaces. The
    /// second pass measures the peak bytes the row workspaces own with every cache at
    /// its final size. A request owns at most one prefill workspace, one width-1 decode
    /// workspace, and a share of one batch workspace, so the measured sum bounds it.
    /// A dense request owns one chunked prefill workspace with its largest tail, one decode
    /// activation set, a share of one batch activation set, and, when the backend verifies
    /// drafts, one verify activation set of `MAX_VERIFIER_POSITIONS` positions. Its prefill activations
    /// grow by a fixed byte count per row, so the bound splits them out per row and a
    /// shorter prompt promises fewer bytes.
    pub fn reserve_request_workspaces(
        &mut self,
        decode_rows: NonZeroUsize,
        prefill_chunk_tokens: NonZeroUsize,
    ) -> Result<RequestWorkspaceBound, RuntimeError> {
        let meter = Arc::new(AllocationMeter::default());
        let metered = RuntimeAllocationContexts {
            backend: meter.context(self.backend.allocation_context()?.clone()),
            staging: meter.context(self.staging.allocation_context().clone()),
        };
        let previous = self.replace_allocation_contexts(metered)?;
        let result = self.measure_request_workspaces(&meter, decode_rows, prefill_chunk_tokens);
        self.replace_allocation_contexts(previous)?;
        result
    }

    fn measure_request_workspaces(
        &mut self,
        meter: &AllocationMeter,
        decode_rows: NonZeroUsize,
        prefill_chunk_tokens: NonZeroUsize,
    ) -> Result<RequestWorkspaceBound, RuntimeError> {
        if self.model.weights.hybrid_layers().is_none() {
            return self.measure_dense_request_workspaces(meter, decode_rows, prefill_chunk_tokens);
        }
        let prefill = self.reserved_prefill_extent(prefill_chunk_tokens)?;
        if let Some((rows, context)) = prefill {
            let plan = RowWorkspace::prefill_plan(&self.model.weights, rows, context)?;
            self.backend.reserve_prefill_workspace(plan)?;
        }
        self.measure_two_passes(meter, |runtime| {
            runtime.allocate_request_workspaces(prefill, decode_rows)
        })
    }

    fn measure_dense_request_workspaces(
        &mut self,
        meter: &AllocationMeter,
        decode_rows: NonZeroUsize,
        prefill_chunk_tokens: NonZeroUsize,
    ) -> Result<RequestWorkspaceBound, RuntimeError> {
        let prefill = self.dense_prefill_extent(prefill_chunk_tokens)?;
        if let Some((plan, _, _)) = prefill {
            self.backend.reserve_prefill_workspace(plan)?;
        }
        self.reserve_speculative_logits()?;
        let bound = self.measure_two_passes(meter, |runtime| {
            runtime.allocate_dense_request_workspaces(prefill, decode_rows)
        })?;
        let Some((_, chunk_rows, prompt)) = prefill else {
            return Ok(bound);
        };
        Ok(RequestWorkspaceBound {
            cached_bytes: bound.cached_bytes,
            request: self.split_prefill_rows(bound.request.fixed_bytes, chunk_rows, prompt)?,
        })
    }

    /// Splits a measured peak at a `prompt`-token prefill into fixed and per-row terms.
    fn split_prefill_rows(
        &self,
        peak_bytes: u64,
        chunk_rows: usize,
        prompt: usize,
    ) -> Result<RequestWorkspace, RuntimeError> {
        let size = |value: usize| u64::try_from(value).map_err(|_| RuntimeError::SizeOverflow);
        let prefill_row_bytes = PrefillActivations::<B>::bytes(&self.model.config, 1)?;
        let prefill_bytes = prefill_row_bytes
            .checked_mul(size(prompt)?)
            .ok_or(RuntimeError::SizeOverflow)?;
        let fixed_bytes = peak_bytes.checked_sub(prefill_bytes).ok_or_else(|| {
            RuntimeError::Backend(BackendError::operation(
                "measure request workspaces",
                "the measured peak is below the prefill activation bytes",
            ))
        })?;
        Ok(RequestWorkspace {
            fixed_bytes,
            prefill_row_bytes,
            prefill_chunk_rows: NonZeroU64::new(size(chunk_rows)?)
                .ok_or(RuntimeError::SizeOverflow)?,
        })
    }

    /// Allocates and drops request workspaces twice and returns the cached and per-request bytes.
    fn measure_two_passes<T>(
        &mut self,
        meter: &AllocationMeter,
        mut allocate: impl FnMut(&mut Self) -> Result<T, RuntimeError>,
    ) -> Result<RequestWorkspaceBound, RuntimeError> {
        drop(allocate(self)?);
        // KV reads can reuse attention scratch from the first row workspace.
        let capacity = if self.model.weights.hybrid_layers().is_some() {
            self.sequence_context_limit
        } else {
            decode_graph_bucket(self.sequence_context_limit)?
        };
        self.backend
            .reserve_kv_read_workspace(self.attention_shape(capacity)?)?;
        let cached = meter.snapshot().live;
        meter.reset_peak();
        drop(allocate(self)?);
        let after = meter.snapshot();
        if after.live != cached {
            return Err(RuntimeError::Backend(BackendError::operation(
                "measure request workspaces",
                "a cached workspace grew during the measured pass",
            )));
        }
        Ok(RequestWorkspaceBound {
            cached_bytes: cached,
            request: RequestWorkspace {
                fixed_bytes: after.peak - cached,
                ..RequestWorkspace::default()
            },
        })
    }

    /// Grows the cached speculative logit scratch to `MAX_VERIFIER_POSITIONS` rows.
    ///
    /// A speculative request grows this scratch to its verifier positions and leaves it
    /// cached, so the scratch belongs to the cached bytes and not to one request.
    fn reserve_speculative_logits(&mut self) -> Result<(), RuntimeError> {
        let rows = MAX_VERIFIER_POSITIONS;
        if self
            .speculative_logits
            .as_ref()
            .is_some_and(|scratch| scratch.rows >= rows)
        {
            return Ok(());
        }
        let elements = rows
            .checked_mul(self.model.config.vocab_size)
            .ok_or(RuntimeError::SizeOverflow)?;
        let buffer = self
            .backend
            .allocate_classified(BufferLayout::f32(elements)?, MemoryClass::BackendScratch)?;
        self.speculative_logits = Some(SpeculativeLogitScratch { buffer, rows });
        Ok(())
    }

    /// Returns the prefill rows and positions of the largest request, if prefill uses rows.
    fn reserved_prefill_extent(
        &self,
        chunk_tokens: NonZeroUsize,
    ) -> Result<Option<(NonZeroUsize, usize)>, RuntimeError> {
        if !self.backend.hybrid_prefill_supported()
            || self.backend.prefill_method() == PrefillMethod::SequentialDecode
        {
            return Ok(None);
        }
        let context = self.sequence_context_limit;
        let rows = NonZeroUsize::new(hybrid::hybrid_prefill_rows(context, chunk_tokens.get()))
            .ok_or(RuntimeError::SizeOverflow)?;
        Ok(Some((rows, context)))
    }

    /// Returns the plan, chunk rows, and prompt tokens of the largest dense chunked prefill.
    ///
    /// A prompt of `p` tokens allocates one chunk of `min(rows, p)` rows and a tail of
    /// `p % rows` rows, so a prompt of `rows + min(rows - 1, limit - rows)` tokens allocates
    /// the most. The plan's family covers every dense prefill plan up to the sequence context
    /// limit.
    fn dense_prefill_extent(
        &self,
        chunk_tokens: NonZeroUsize,
    ) -> Result<Option<(PrefillPlan, usize, usize)>, RuntimeError> {
        if self.backend.prefill_method() == PrefillMethod::SequentialDecode {
            return Ok(None);
        }
        let context = self.sequence_context_limit;
        let (rows, plan) = self.prompt_prefill_plan(context, context, chunk_tokens.get())?;
        let tail = (rows - 1).min(context - rows);
        Ok(Some((plan, rows, rows + tail)))
    }

    fn allocate_dense_request_workspaces(
        &mut self,
        prefill: Option<(PrefillPlan, usize, usize)>,
        decode_rows: NonZeroUsize,
    ) -> Result<DenseRequestWorkspaces<B>, RuntimeError> {
        let prefill = prefill
            .map(|(plan, rows, prompt)| self.allocate_prompt_prefill(plan, rows, prompt))
            .transpose()?;
        let decode = Activations::new(&mut self.backend, &self.model.config)?;
        let batch =
            VerifyActivations::new(&mut self.backend, &self.model.config, decode_rows.get())?;
        let verify = self
            .backend
            .verify_supported()
            .then(|| {
                VerifyActivations::new(
                    &mut self.backend,
                    &self.model.config,
                    MAX_VERIFIER_POSITIONS,
                )
            })
            .transpose()?;
        Ok((prefill, decode, batch, verify))
    }

    fn allocate_request_workspaces(
        &mut self,
        prefill: Option<(NonZeroUsize, usize)>,
        decode_rows: NonZeroUsize,
    ) -> Result<Vec<RowWorkspace<B>>, RuntimeError> {
        let mut workspaces = Vec::with_capacity(3);
        if let Some((rows, context)) = prefill {
            workspaces.push(RowWorkspace::new_prefill(
                &mut self.backend,
                &self.model.weights,
                &self.staging,
                rows,
                context,
            )?);
        }
        for rows in [NonZeroUsize::MIN, decode_rows] {
            workspaces.push(RowWorkspace::new(
                &mut self.backend,
                &self.model.weights,
                &self.staging,
                rows,
                LogitRows::All,
            )?);
        }
        Ok(workspaces)
    }
}
