use super::*;

impl CudaBackend {
    pub(super) fn retain_graph_buffer_owners(
        &mut self,
        buffers: &[&CudaBuffer],
    ) -> Result<(), BackendError> {
        self.validate_graph_buffer_devices(buffers)?;
        let owners = buffers.iter().map(|buffer| buffer.graph_keepalive());
        Self::retain_graph_owners(&mut self.pending_graph_buffer_owners, owners)
    }

    fn validate_graph_buffer_devices(&self, buffers: &[&CudaBuffer]) -> Result<(), BackendError> {
        for buffer in buffers {
            if cuda_storage_device(&buffer.storage) != self.context.device() {
                return Err(BackendError::operation(
                    "retain decode graph buffers",
                    "buffer uses a different CUDA device",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn graph_owner_reservation(
        current_len: usize,
        new_count: usize,
    ) -> Result<usize, BackendError> {
        let total = current_len
            .checked_add(new_count)
            .ok_or(BackendError::SizeOverflow {
                field: "decode graph buffer owners",
            })?;
        if total > MAX_DECODE_GRAPH_BUFFERS {
            return Err(Self::graph_owner_limit_error());
        }
        Ok(total.saturating_sub(current_len))
    }

    pub(super) fn stage_graph_owner<T, F>(
        pending: &[T],
        candidates: &mut [Option<T>; MAX_DECODE_GRAPH_BUFFERS],
        count: &mut usize,
        candidate: T,
        same: F,
    ) -> bool
    where
        F: Fn(&T, &T) -> bool + Copy,
    {
        if pending.iter().any(|owner| same(owner, &candidate))
            || candidates[..*count]
                .iter()
                .flatten()
                .any(|owner| same(owner, &candidate))
        {
            return false;
        }
        if pending.len() >= MAX_DECODE_GRAPH_BUFFERS
            || *count >= MAX_DECODE_GRAPH_BUFFERS - pending.len()
        {
            return true;
        }
        candidates[*count] = Some(candidate);
        *count += 1;
        false
    }

    fn retain_graph_owners(
        pending: &mut Vec<DeviceAllocationKeepalive>,
        owners: impl IntoIterator<Item = DeviceAllocationKeepalive>,
    ) -> Result<(), BackendError> {
        let mut candidates = std::array::from_fn(|_| None);
        let mut count = 0;
        for owner in owners {
            if Self::stage_graph_owner(
                pending,
                &mut candidates,
                &mut count,
                owner,
                DeviceAllocationKeepalive::same_allocation,
            ) {
                return Err(Self::graph_owner_limit_error());
            }
        }
        let additional = Self::graph_owner_reservation(pending.len(), count)?;
        pending
            .try_reserve_exact(additional)
            .map_err(|error| BackendError::operation("retain decode graph buffers", error))?;
        pending.extend(candidates.into_iter().take(count).flatten());
        Ok(())
    }

    pub(super) fn retain_backend_graph_dependencies(&mut self) -> Result<(), BackendError> {
        let owners = self
            .gemv_scratch
            .values()
            .flat_map(GemvScratch::graph_owners)
            .chain(
                self.attention_scratch
                    .values()
                    .flat_map(AttentionScratch::graph_owners),
            )
            .chain(self.rope_scratch.iter().flat_map(RopeScratch::graph_owners))
            .chain(
                self.argmax_scratch
                    .values()
                    .flat_map(ArgmaxScratch::graph_owners),
            )
            .chain(self.hybrid_error.iter().map(DeviceBuffer::keepalive))
            .chain(std::iter::once(self.span_error.keepalive()));
        Self::retain_graph_owners(&mut self.pending_graph_buffer_owners, owners)
    }

    fn graph_owner_limit_error() -> BackendError {
        BackendError::operation(
            "retain decode graph buffers",
            "captured buffer retention limit reached",
        )
    }

    pub(super) fn retire_decode_graph(&mut self) -> Result<(), BackendError> {
        if self.decode_graph.is_some() || !self.graph_span_tables.is_empty() {
            self.stream
                .synchronize()
                .map_err(|error| cuda_error("prepare decode graph replacement", error))?;
        }
        if self.decode_graph.take().is_some() {
            self.untracked.graph_objects = self
                .untracked
                .graph_objects
                .checked_sub(1)
                .expect("graph object count underflow");
        }
        self.graph_span_tables.clear();
        self.graph_has_f32_spans = false;
        self.decode_graph_span_max_context = None;
        Ok(())
    }

    pub(super) fn stage_decode_graph_tables(&mut self, staged_tables: bool) {
        if staged_tables {
            self.eager_span_tables.clear();
            self.graph_span_tables = std::mem::take(&mut self.pending_graph_span_tables);
        } else {
            self.graph_span_tables = std::mem::take(&mut self.eager_span_tables);
        }
        self.graph_has_f32_spans = self
            .graph_span_tables
            .iter()
            .any(KvSpanTable::has_f32_owners);
    }

    pub(super) fn start_graph_capture(&mut self) -> Result<(), BackendError> {
        // A replay can reuse q8 prepared by an earlier kernel in the same capture.
        self.prepared_gemv_inputs.clear();
        self.graph_capture_active = true;
        match self.stream.begin_graph_capture() {
            Ok(()) => Ok(()),
            Err(error) => {
                self.graph_capture_active = false;
                self.capture_graph_buffer_owners.clear();
                self.eager_span_tables = std::mem::take(&mut self.graph_span_tables);
                self.graph_has_f32_spans = false;
                Err(cuda_error("begin decode graph", error))
            }
        }
    }
}
