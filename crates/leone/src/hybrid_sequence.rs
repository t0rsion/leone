//! Owns a hybrid sequence's recurrent slab and committed attention KV.
use crate::backend::RecurrentSlabLayout;
use crate::kv::{KvAppendRange, KvAppendRollback, KvLoan, KvSnapshot, KvState};
use crate::model::HybridLayerSlot;
use crate::{
    AttentionShape, Backend, BackendError, BufferSnapshot, HostStaging, KvCacheDtype,
    MemoryAllocation, MemoryReservation, RecurrentShape, RecurrentSlab,
};
use std::alloc::Layout;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

static NEXT_SEQUENCE_ID: AtomicU64 = AtomicU64::new(0);
pub(crate) const HYBRID_KV_GROWTH_TOKENS: usize = 256;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SequenceId(u64);

/// A model's complete resident sequence state.
#[derive(Debug)]
pub(crate) enum SequenceState<B: Backend> {
    Dense(KvState<B>),
    Hybrid(HybridSequence<B>),
}

impl<B: Backend> SequenceState<B> {
    pub(crate) fn attention(&self) -> &KvState<B> {
        match self {
            Self::Dense(state) => state,
            Self::Hybrid(state) => state.attention(),
        }
    }

    pub(crate) fn bind_allocation_context(&mut self, context: crate::AllocationContext) {
        match self {
            Self::Dense(state) => state.bind_allocation_context(context),
            Self::Hybrid(state) => {
                state.kv.bind_allocation_context(context.clone());
                *state.staging.allocation_context() = context;
            }
        }
    }

    pub(crate) fn position(&self) -> usize {
        self.attention().position
    }

    pub(crate) fn dense(&self) -> Option<&KvState<B>> {
        match self {
            Self::Dense(state) => Some(state),
            Self::Hybrid(_) => None,
        }
    }

    pub(crate) fn dense_mut(&mut self) -> Option<&mut KvState<B>> {
        match self {
            Self::Dense(state) => Some(state),
            Self::Hybrid(_) => None,
        }
    }
}

/// A rejected whole-model state transition.
#[derive(Debug, Error)]
pub enum HybridStateError {
    #[error(transparent)]
    Backend(#[from] BackendError),
    #[error("hybrid sequence requires compact attention and recurrent layer indices")]
    LayerMap,
    #[error("hybrid state layout does not match the sequence layout")]
    StateLayout,
    #[error("hybrid sequence is poisoned by a failed step")]
    Poisoned,
    #[error("hybrid checkpoint belongs to a different sequence")]
    CheckpointOwner,
    #[error("hybrid sequence identifier space is exhausted")]
    IdentifierExhausted,
    #[error("cannot accept {accepted} tokens from {evaluated} hybrid updates")]
    AcceptedPrefix { accepted: usize, evaluated: usize },
}

/// Rejects KV preparation for one batch row without changing any session.
#[derive(Debug, Error)]
#[error("hybrid KV admission failed for batch row {row}: {source}")]
pub struct RowKvAdmissionError {
    /// Zero-based index in the slice passed to `Runtime::prepare_hybrid_batch_kv`.
    pub row: usize,
    /// Original error wrapped with `SessionFailureEffect::Unchanged` for every row.
    #[source]
    pub source: crate::RuntimeError,
}

#[derive(Debug)]
struct HybridLayout {
    slots: Vec<HybridLayerSlot>,
    attention_layers: usize,
    recurrent_layers: usize,
    attention: AttentionShape,
    /// Largest position count a sequence reaches. Host KV metadata is sized from it.
    context_limit: usize,
    recurrent: RecurrentShape,
    dtype: KvCacheDtype,
    _metadata: MemoryReservation,
}

/// Owns one recurrent slab and a private append tail behind shared KV spans.
#[derive(Debug)]
pub(crate) struct HybridSequence<B: Backend> {
    owner: SequenceId,
    layout: Rc<HybridLayout>,
    kv: KvState<B>,
    slab: RecurrentSlab<B>,
    poisoned: bool,
    staging: HostStaging,
    _metadata: Box<MemoryReservation>,
}

/// Owns an explicit slab copy and the committed KV prefix of one sequence.
#[derive(Debug)]
pub(crate) struct HybridCheckpoint<B: Backend> {
    owner: SequenceId,
    slab: RecurrentSlab<B>,
    kv: KvState<B>,
    position: usize,
    _metadata: Box<MemoryReservation>,
}

/// Owns portable slab and KV bytes at one committed position.
#[derive(Debug)]
pub(crate) struct HybridSnapshot {
    layout: Rc<HybridLayout>,
    kv: KvSnapshot,
    slab: BufferSnapshot,
    _metadata: MemoryReservation,
    _payload: MemoryAllocation,
}

impl<B: Backend> HybridSequence<B> {
    /// Creates a zeroed slab and an empty KV prefix.
    ///
    /// The sequence and its forks reject positions past `context_limit`, which
    /// must not exceed `attention.max_context()`.
    pub(crate) fn new(
        backend: &mut B,
        slots: &[HybridLayerSlot],
        attention: AttentionShape,
        context_limit: usize,
        recurrent: RecurrentShape,
        dtype: KvCacheDtype,
        staging: HostStaging,
    ) -> Result<Self, HybridStateError> {
        let owner = next_sequence_id()?;
        let layout = make_layout(
            slots,
            (attention, context_limit),
            recurrent,
            dtype,
            &staging,
        )?;
        let metadata = reserve_metadata::<B>(&layout, &staging)?;
        let slab = RecurrentSlab::new(backend, slab_layout(&layout)?, &staging)?;
        let kv = empty_kv(backend, &layout)?;
        Ok(Self {
            owner,
            layout,
            kv,
            slab,
            poisoned: false,
            staging,
            _metadata: metadata,
        })
    }

    pub(crate) fn position(&self) -> usize {
        self.kv.position
    }
    pub(crate) fn attention(&self) -> &KvState<B> {
        &self.kv
    }
    pub(crate) fn slab(&self) -> &RecurrentSlab<B> {
        &self.slab
    }
    pub(crate) fn slab_mut(&mut self) -> &mut RecurrentSlab<B> {
        &mut self.slab
    }
    pub(crate) fn kv_mut(&mut self) -> &mut KvState<B> {
        &mut self.kv
    }

    pub(crate) fn matches_layout(
        &self,
        slots: &[HybridLayerSlot],
        attention: AttentionShape,
        recurrent: RecurrentShape,
        dtype: KvCacheDtype,
    ) -> bool {
        self.layout.slots == slots
            && self.layout.attention == attention
            && self.layout.recurrent == recurrent
            && self.layout.dtype == dtype
    }

    pub(crate) fn staging(&self) -> &HostStaging {
        &self.staging
    }

    pub(crate) fn require_healthy(&self) -> Result<(), HybridStateError> {
        if self.poisoned {
            Err(HybridStateError::Poisoned)
        } else {
            Ok(())
        }
    }

    pub(crate) fn check_append(&self, rows: usize) -> Result<(), HybridStateError> {
        self.require_healthy()?;
        check_context(
            checked_end(self.position(), rows)?,
            self.layout.context_limit,
        )
    }

    /// Reserves a private KV tail through `end_position`.
    pub(crate) fn reserve_kv(
        &mut self,
        backend: &mut B,
        end_position: usize,
    ) -> Result<(), HybridStateError> {
        self.require_healthy()?;
        check_context(end_position, self.layout.context_limit)?;
        self.kv.reserve_tail(
            backend,
            self.layout.attention_layers,
            end_position,
            HYBRID_KV_GROWTH_TOKENS,
        )?;
        Ok(())
    }

    /// Moves the KV segments to `borrower`, an idle fork of this sequence.
    pub(crate) fn lend_kv(&mut self, borrower: &mut Self) -> Option<KvLoan> {
        self.kv.lend_segments(&mut borrower.kv)
    }

    /// Takes back KV segments lent to `borrower` and hides the rows it appended.
    pub(crate) fn reclaim_kv(&mut self, borrower: &mut Self, loan: KvLoan) {
        self.kv.reclaim_segments(&mut borrower.kv, loan);
    }

    pub(crate) fn prepare_append(
        &mut self,
        backend: &mut B,
        rows: usize,
    ) -> Result<KvAppendRange, HybridStateError> {
        self.check_append(rows)?;
        Ok(self.kv.prepare_append(
            backend,
            self.layout.attention_layers,
            rows,
            rows.max(HYBRID_KV_GROWTH_TOKENS),
        )?)
    }

    pub(crate) fn prepare_append_transactional(
        &mut self,
        backend: &mut B,
        rows: usize,
    ) -> Result<(KvAppendRange, KvAppendRollback<B>), HybridStateError> {
        self.check_append(rows)?;
        Ok(self.kv.prepare_append_transactional(
            backend,
            self.layout.attention_layers,
            rows,
            rows.max(HYBRID_KV_GROWTH_TOKENS),
        )?)
    }

    pub(crate) fn commit_append(
        &mut self,
        backend: &mut B,
        range: KvAppendRange,
    ) -> Result<(), HybridStateError> {
        if self.kv.pending_range() != Some(range) {
            return Err(
                BackendError::operation("commit hybrid append", "pending range differs").into(),
            );
        }
        let position = u32::try_from(range.start + range.tokens.get()).map_err(|_| {
            BackendError::SizeOverflow {
                field: "hybrid device position",
            }
        })?;
        backend.write_u32(&mut self.kv.device_position, &[position])?;
        self.kv.commit_append(range)?;
        Ok(())
    }

    pub(crate) fn poison(&mut self) {
        self.poisoned = true;
        // Poisoning remains sticky even if the KV revision counter is exhausted.
        let _ = self.kv.discard_pending();
    }

    fn allocation_context(
        &self,
        backend: &mut B,
    ) -> Result<crate::AllocationContext, BackendError> {
        let active = backend.allocation_context()?.clone();
        Ok(if active.is_empty() {
            self.kv.allocation_context()
        } else {
            active
        })
    }

    /// Copies the slab and shares committed KV segments with a new owner.
    pub(crate) fn fork(&self, backend: &mut B) -> Result<Self, HybridStateError> {
        self.require_healthy()?;
        let context = self.allocation_context(backend)?;
        let mut scope = context.enter_backend(backend)?;
        let backend = &mut *scope;
        let mut staging = self.staging.clone();
        *staging.allocation_context() = context.clone();
        let metadata = reserve_metadata::<B>(&self.layout, &staging)?;
        let slab = self.slab.copy(backend)?;
        let kv = KvState::fork(backend, &self.kv)?;
        Ok(Self {
            owner: next_sequence_id()?,
            layout: Rc::clone(&self.layout),
            slab,
            kv,
            poisoned: false,
            staging,
            _metadata: metadata,
        })
    }

    /// Copies the slab and retains the committed KV span list.
    pub(crate) fn checkpoint(
        &self,
        backend: &mut B,
    ) -> Result<HybridCheckpoint<B>, HybridStateError> {
        self.require_healthy()?;
        let context = self.allocation_context(backend)?;
        let mut scope = context.enter_backend(backend)?;
        let backend = &mut *scope;
        let mut staging = self.staging.clone();
        *staging.allocation_context() = context.clone();
        let metadata = reserve_metadata::<B>(&self.layout, &staging)?;
        let slab = self.slab.copy(backend)?;
        let kv = KvState::fork(backend, &self.kv)?;
        Ok(HybridCheckpoint {
            owner: self.owner,
            slab,
            kv,
            position: self.position(),
            _metadata: metadata,
        })
    }

    /// Copies an owned checkpoint into the live slab and clears poisoning.
    pub(crate) fn restore(
        &mut self,
        backend: &mut B,
        checkpoint: &HybridCheckpoint<B>,
    ) -> Result<(), HybridStateError> {
        if checkpoint.owner != self.owner {
            return Err(HybridStateError::CheckpointOwner);
        }
        let kv = KvState::fork(backend, &checkpoint.kv)?;
        self.poisoned = true;
        backend.write_f32_row(
            checkpoint.slab.buffer(),
            self.slab.buffer_mut(),
            0,
            checkpoint.slab.layout().elements(),
        )?;
        self.kv = kv;
        self.kv.position = checkpoint.position;
        self.poisoned = false;
        Ok(())
    }

    pub(crate) fn snapshot_payload_bytes(&self) -> Result<u64, BackendError> {
        sum_bytes([
            self.kv.snapshot_payload_bytes()?,
            checked_bytes(self.slab.layout().buffer_layout()?.bytes())?,
        ])
    }

    pub(crate) fn snapshot_staging_bytes(&self) -> Result<u64, BackendError> {
        sum_bytes([
            self.snapshot_payload_bytes()?,
            self.kv.snapshot_container_bytes()?.max(1),
            self.layout._metadata.bytes(),
        ])
    }

    fn reserve_snapshot(
        &self,
        staging: &HostStaging,
    ) -> Result<(MemoryReservation, MemoryReservation), BackendError> {
        let metadata = staging.reserve(self.kv.snapshot_container_bytes()?.max(1))?;
        let payload = staging.reserve(self.snapshot_payload_bytes()?)?;
        Ok((metadata, payload))
    }

    /// Downloads the committed state into charged host storage.
    pub(crate) fn snapshot(&self, backend: &mut B) -> Result<HybridSnapshot, HybridStateError> {
        self.require_healthy()?;
        let context = self.allocation_context(backend)?;
        let mut scope = context.enter_backend(backend)?;
        let backend = &mut *scope;
        let mut staging = self.staging.clone();
        *staging.allocation_context() = context.clone();
        let (metadata, payload) = self.reserve_snapshot(&staging)?;
        // The snapshot outlives this sequence's owner, so it charges its own layout copy.
        let layout = &self.layout;
        let layout = make_layout(
            &layout.slots,
            (layout.attention, layout.context_limit),
            layout.recurrent,
            layout.dtype,
            &staging,
        )?;
        backend.synchronize()?;
        Ok(HybridSnapshot {
            layout,
            kv: self.kv.snapshot(backend)?,
            slab: backend.download_buffer(self.slab.buffer())?,
            _metadata: metadata,
            _payload: payload.commit().map_err(BackendError::from)?,
        })
    }

    /// Restores a snapshot after checking its model layout and `context_limit`.
    ///
    /// The restored sequence keeps the snapshot's limit and KV capacity. `context_limit`
    /// bounds only the snapshot position.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_snapshot(
        backend: &mut B,
        snapshot: &HybridSnapshot,
        slots: &[HybridLayerSlot],
        attention: AttentionShape,
        context_limit: usize,
        recurrent: RecurrentShape,
        dtype: KvCacheDtype,
        staging: HostStaging,
    ) -> Result<Self, HybridStateError> {
        snapshot.validate(slots, attention, recurrent, dtype)?;
        check_context(snapshot.position(), context_limit)?;
        let context_limit = snapshot.layout.context_limit;
        let layout = make_layout(
            slots,
            (attention, context_limit),
            recurrent,
            dtype,
            &staging,
        )?;
        let metadata = reserve_metadata::<B>(&layout, &staging)?;
        let slab_layout = slab_layout(&layout)?;
        let slab = RecurrentSlab::from_snapshot(backend, slab_layout, &snapshot.slab)?;
        let kv = KvState::restore(backend, &snapshot.kv)?;
        Ok(Self {
            owner: next_sequence_id()?,
            layout,
            kv,
            slab,
            poisoned: false,
            staging,
            _metadata: metadata,
        })
    }
}

impl HybridSnapshot {
    pub(crate) fn attention_shape(&self) -> AttentionShape {
        self.layout.attention
    }
    pub(crate) fn dtype(&self) -> KvCacheDtype {
        self.layout.dtype
    }
    pub(crate) fn position(&self) -> usize {
        self.kv.position
    }
    pub(crate) fn payload_bytes(&self) -> u64 {
        self._payload.bytes()
    }

    fn validate(
        &self,
        slots: &[HybridLayerSlot],
        attention: AttentionShape,
        recurrent: RecurrentShape,
        dtype: KvCacheDtype,
    ) -> Result<(), HybridStateError> {
        if self.layout.slots != slots
            || self.layout.attention != attention
            || self.layout.recurrent != recurrent
            || self.layout.dtype != dtype
        {
            return Err(HybridStateError::StateLayout);
        }
        if !self.storage_matches_layout()? {
            return Err(HybridStateError::StateLayout);
        }
        check_context(self.position(), self.layout.context_limit)
    }

    /// Returns true when the KV and recurrent storage have the shapes `self.layout` implies.
    fn storage_matches_layout(&self) -> Result<bool, HybridStateError> {
        Ok(self.kv.shape == kv_shape(&self.layout)?
            && self.kv.dtype == self.layout.dtype
            && self.slab.layout() == slab_layout(&self.layout)?.buffer_layout()?)
    }
}

fn slab_layout(layout: &HybridLayout) -> Result<RecurrentSlabLayout, BackendError> {
    RecurrentSlabLayout::new(layout.recurrent, layout.recurrent_layers)
}

fn reserve_metadata<B: Backend>(
    layout: &HybridLayout,
    staging: &HostStaging,
) -> Result<Box<MemoryReservation>, BackendError> {
    let bytes = sequence_metadata_bytes::<B>(layout.context_limit, layout.attention_layers)?;
    staging.reserve(bytes).map(Box::new).map_err(Into::into)
}

/// Returns the host metadata bytes that one sequence, fork, or checkpoint reserves.
///
/// The bound covers `context_limit` positions across `attention_layers` layers.
pub(crate) fn sequence_metadata_bytes<B: Backend>(
    context_limit: usize,
    attention_layers: usize,
) -> Result<u64, BackendError> {
    sum_bytes([
        KvState::<B>::metadata_bound_bytes(context_limit, attention_layers)?,
        checked_bytes(Layout::new::<MemoryReservation>().size())?,
    ])
}

fn make_layout(
    slots: &[HybridLayerSlot],
    (attention, context_limit): (AttentionShape, usize),
    recurrent: RecurrentShape,
    dtype: KvCacheDtype,
    staging: &HostStaging,
) -> Result<Rc<HybridLayout>, HybridStateError> {
    if context_limit == 0 || context_limit > attention.max_context() {
        return Err(BackendError::operation(
            "create hybrid sequence layout",
            format!(
                "context limit {context_limit} is outside 1..={}",
                attention.max_context()
            ),
        )
        .into());
    }
    let (attention_layers, recurrent_layers) = validate_slots(slots)?;
    let bytes = sum_bytes([
        array_bytes::<HybridLayerSlot>(slots.len())?,
        rc_bytes::<HybridLayout>()?,
    ])?;
    let metadata = staging.reserve(bytes).map_err(BackendError::from)?;
    let mut owned_slots = reserved_vec(slots.len())?;
    owned_slots.extend_from_slice(slots);
    Ok(Rc::new(HybridLayout {
        slots: owned_slots,
        attention_layers,
        recurrent_layers,
        attention,
        context_limit,
        recurrent,
        dtype,
        _metadata: metadata,
    }))
}

fn validate_slots(slots: &[HybridLayerSlot]) -> Result<(usize, usize), HybridStateError> {
    let mut attention = 0;
    let mut recurrent = 0;
    for slot in slots {
        let (index, next) = match *slot {
            HybridLayerSlot::FullAttention { kv_index } => (kv_index, &mut attention),
            HybridLayerSlot::Recurrent { state_index } => (state_index, &mut recurrent),
        };
        if index != *next {
            return Err(HybridStateError::LayerMap);
        }
        *next += 1;
    }
    if attention == 0 || recurrent == 0 {
        return Err(HybridStateError::LayerMap);
    }
    Ok((attention, recurrent))
}

fn empty_kv<B: Backend>(
    backend: &mut B,
    layout: &HybridLayout,
) -> Result<KvState<B>, BackendError> {
    let mut kv = KvState::new(
        backend,
        layout.attention_layers,
        kv_shape(layout)?,
        layout.dtype,
    )?;
    backend.write_u32(&mut kv.device_position, &[0])?;
    backend.synchronize()?;
    Ok(kv)
}

/// Returns the model attention shape with `context_limit` positions of KV capacity.
///
/// Backends size per-sequence KV storage and gather scratch from this shape.
fn kv_shape(layout: &HybridLayout) -> Result<AttentionShape, BackendError> {
    let attention = layout.attention;
    AttentionShape::new(
        attention.n_head(),
        attention.n_head_kv(),
        attention.head_dim(),
        layout.context_limit,
    )
}

fn next_sequence_id() -> Result<SequenceId, HybridStateError> {
    NEXT_SEQUENCE_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            value.checked_add(1)
        })
        .map(SequenceId)
        .map_err(|_| HybridStateError::IdentifierExhausted)
}

fn check_context(position: usize, context_limit: usize) -> Result<(), HybridStateError> {
    if position > context_limit {
        return Err(BackendError::PositionOutOfBounds {
            position: position - 1,
            max_context: context_limit,
        }
        .into());
    }
    Ok(())
}

fn checked_end(position: usize, tokens: usize) -> Result<usize, BackendError> {
    position
        .checked_add(tokens)
        .ok_or(BackendError::SizeOverflow {
            field: "hybrid token position",
        })
}

fn reserved_vec<T>(capacity: usize) -> Result<Vec<T>, BackendError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|error| BackendError::operation("allocate hybrid state index", error))?;
    Ok(values)
}

fn array_bytes<T>(count: usize) -> Result<u64, BackendError> {
    checked_bytes(count.checked_mul(std::mem::size_of::<T>()).ok_or(
        BackendError::SizeOverflow {
            field: "hybrid state index bytes",
        },
    )?)
}

fn rc_bytes<T>() -> Result<u64, BackendError> {
    let overflow = |_| BackendError::SizeOverflow {
        field: "hybrid shared metadata bytes",
    };
    let counters = Layout::new::<[usize; 2]>().align_to(2).map_err(overflow)?;
    let (layout, _) = counters.extend(Layout::new::<T>()).map_err(overflow)?;
    checked_bytes(layout.pad_to_align().size())
}

fn checked_bytes(bytes: usize) -> Result<u64, BackendError> {
    u64::try_from(bytes).map_err(|_| BackendError::SizeOverflow {
        field: "hybrid state bytes",
    })
}

fn sum_bytes<const N: usize>(bytes: [u64; N]) -> Result<u64, BackendError> {
    bytes.into_iter().try_fold(0_u64, |total, value| {
        total.checked_add(value).ok_or(BackendError::SizeOverflow {
            field: "hybrid state bytes",
        })
    })
}

#[cfg(test)]
#[path = "hybrid_sequence_tests.rs"]
mod tests;
