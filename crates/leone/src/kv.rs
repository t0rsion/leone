use crate::AllocationContext;
use crate::{AttentionShape, Backend, BackendError, BufferLayout, BufferSnapshot, MemoryClass};
use crate::{KvReadSpan, KvWriteSpan};
use std::num::NonZeroUsize;
use std::rc::Rc;

pub(crate) fn position_layout() -> Result<BufferLayout, BackendError> {
    BufferLayout::u32(1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvGraphRevision {
    pub(crate) layout: u64,
    pub(crate) generation: u64,
}

#[derive(Debug)]
pub(crate) struct KvLayer<B: Backend> {
    pub(crate) key: B::Buffer,
    pub(crate) value: B::Buffer,
}

#[derive(Debug)]
struct KvStorage<B: Backend> {
    capacity_tokens: NonZeroUsize,
    bytes: u64,
    layers: Box<[KvLayer<B>]>,
}

#[derive(Debug)]
struct KvSegment<B: Backend> {
    logical_start: usize,
    committed_tokens: usize,
    storage: Rc<KvStorage<B>>,
}

pub(crate) struct KvAppendRollback<B: Backend> {
    original_position: usize,
    original_shape: AttentionShape,
    original_revision: u64,
    original_graph_revision: Option<KvGraphRevision>,
    original_pending: Option<KvAppendRange>,
    original_len: usize,
    original_committed: Vec<usize>,
    removed: Vec<KvSegment<B>>,
    original_segments_allocation: Option<Vec<KvSegment<B>>>,
}

impl<B: Backend> Clone for KvSegment<B> {
    fn clone(&self) -> Self {
        Self {
            logical_start: self.logical_start,
            committed_tokens: self.committed_tokens,
            storage: Rc::clone(&self.storage),
        }
    }
}

/// Records how many segments a `KvState` lent to its fork.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvLoan {
    segments: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct KvAppendRange {
    pub(crate) start: usize,
    pub(crate) tokens: NonZeroUsize,
    pub(crate) segment_index: usize,
}

#[derive(Debug)]
pub(crate) struct KvState<B: Backend> {
    segments: Vec<KvSegment<B>>,
    pub(crate) position: usize,
    pub(crate) device_position: B::Buffer,
    pub(crate) shape: AttentionShape,
    pub(crate) dtype: KvCacheDtype,
    owner: AllocationContext,
    revision: u64,
    pub(crate) graph_revision: Option<KvGraphRevision>,
    pending: Option<KvAppendRange>,
}

#[derive(Debug)]
pub(crate) struct KvSnapshot {
    pub(crate) segments: Vec<KvSnapshotSegment>,
    pub(crate) position: usize,
    pub(crate) device_position: BufferSnapshot,
    pub(crate) shape: AttentionShape,
    pub(crate) dtype: KvCacheDtype,
}

#[derive(Debug)]
pub(crate) struct KvSnapshotSegment {
    pub(crate) logical_start: usize,
    pub(crate) committed_tokens: usize,
    pub(crate) capacity_tokens: NonZeroUsize,
    pub(crate) layers: Vec<(BufferSnapshot, BufferSnapshot)>,
}

impl<B: Backend> KvStorage<B> {
    fn physical_bytes(&self) -> u64 {
        self.bytes
    }
}

fn reserve_vec<T>(
    values: &mut Vec<T>,
    additional: usize,
    operation: &'static str,
) -> Result<(), BackendError> {
    values
        .try_reserve_exact(additional)
        .map_err(|error| BackendError::operation(operation, error))
}

impl<B: Backend> KvState<B> {
    pub(crate) fn metadata_bound_bytes(
        context_tokens: usize,
        layers: usize,
    ) -> Result<u64, BackendError> {
        let segments = context_tokens
            .checked_add(1)
            .ok_or(BackendError::SizeOverflow {
                field: "KV metadata segment count",
            })?;
        let state_segment_capacity = metadata_vec_capacity(segments)?;
        let layer_count = segments
            .checked_mul(layers)
            .ok_or(BackendError::SizeOverflow {
                field: "KV metadata layer count",
            })?;
        kv_metadata_bound_bytes::<B>(state_segment_capacity, segments, layer_count)
    }

    pub(crate) fn new(
        backend: &mut B,
        _layers: usize,
        shape: AttentionShape,
        dtype: KvCacheDtype,
    ) -> Result<Self, BackendError> {
        let owner = backend.allocation_context()?.clone();
        let device_position =
            backend.allocate_classified(position_layout()?, MemoryClass::KvCache)?;
        Ok(Self {
            segments: Vec::new(),
            position: 0,
            device_position,
            shape,
            dtype,
            owner,
            revision: 0,
            graph_revision: None,
            pending: None,
        })
    }

    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn bind_allocation_context(&mut self, owner: AllocationContext) {
        self.owner = owner;
    }

    pub(crate) fn allocation_context(&self) -> AllocationContext {
        self.owner.clone()
    }

    /// Returns whether the segmented cache can keep its prefix at `shape`.
    pub(crate) fn can_grow_to(&self, shape: AttentionShape) -> bool {
        self.has_compatible_layout(shape) && shape.max_context() >= self.shape.max_context()
    }

    /// Returns whether the segmented cache can retain its prefix at `shape`.
    pub(crate) fn can_retain_at(&self, shape: AttentionShape) -> bool {
        self.has_compatible_layout(shape) && shape.max_context() >= self.position
    }

    fn has_compatible_layout(&self, shape: AttentionShape) -> bool {
        self.shape.n_head() == shape.n_head()
            && self.shape.n_head_kv() == shape.n_head_kv()
            && self.shape.head_dim() == shape.head_dim()
    }

    /// Grows the logical context and stages its first append as one transaction.
    pub(crate) fn prepare_shape_transition(
        &mut self,
        backend: &mut B,
        layers: usize,
        shape: AttentionShape,
        position: usize,
        first_append: Option<(usize, usize)>,
    ) -> Result<(), BackendError> {
        let rollback = self.capture_append_rollback()?;
        if let Err(error) = self.stage_shape_growth(shape) {
            self.restore_append_position(rollback);
            return Err(error);
        }
        let result = match first_append {
            Some((tokens, growth_tokens)) => self
                .prepare_append_at(backend, layers, position, tokens, growth_tokens)
                .map(|_| ()),
            None => self.truncate(position),
        };
        if let Err(error) = result {
            self.restore_append_position(rollback);
            return Err(error);
        }
        Ok(())
    }

    fn stage_shape_growth(&mut self, shape: AttentionShape) -> Result<(), BackendError> {
        if shape == self.shape {
            return Ok(());
        }
        if !self.can_grow_to(shape) {
            return Err(BackendError::operation(
                "grow KV state",
                "the requested shape changes the KV layout or shrinks its context",
            ));
        }
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(BackendError::SizeOverflow {
                field: "KV layout revision",
            })?;
        self.revision = revision;
        self.shape = shape;
        self.graph_revision = None;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn physical_bytes(&self) -> u64 {
        self.segments
            .iter()
            .map(|segment| segment.storage.physical_bytes())
            .sum::<u64>()
            .saturating_add(4)
    }

    #[cfg(test)]
    pub(crate) fn has_pending_append(&self) -> bool {
        self.pending.is_some()
    }

    pub(crate) fn pending_range(&self) -> Option<KvAppendRange> {
        self.pending
    }

    pub(crate) fn snapshot_payload_bytes(&self) -> Result<u64, BackendError> {
        let position_bytes = crate::session_position_bytes()?;
        self.segments
            .iter()
            .filter(|segment| segment.committed_tokens != 0)
            .try_fold(position_bytes, |bytes: u64, segment| {
                bytes.checked_add(segment.storage.physical_bytes()).ok_or(
                    BackendError::SizeOverflow {
                        field: "KV snapshot bytes",
                    },
                )
            })
    }

    pub(crate) fn snapshot_container_bytes(&self) -> Result<u64, BackendError> {
        let (segments, layers) = self
            .segments
            .iter()
            .filter(|segment| segment.committed_tokens != 0)
            .try_fold((0_usize, 0_usize), |(segments, layers), segment| {
                let segments = segments.checked_add(1).ok_or(BackendError::SizeOverflow {
                    field: "KV snapshot segment count",
                })?;
                let layers = layers.checked_add(segment.storage.layers.len()).ok_or(
                    BackendError::SizeOverflow {
                        field: "KV snapshot layer count",
                    },
                )?;
                Ok::<_, BackendError>((segments, layers))
            })?;
        let segment_bytes =
            checked_container_bytes::<KvSnapshotSegment>(segments, "KV snapshot segment metadata")?;
        let layer_bytes = checked_container_bytes::<(BufferSnapshot, BufferSnapshot)>(
            layers,
            "KV snapshot layer metadata",
        )?;
        segment_bytes
            .checked_add(layer_bytes)
            .ok_or(BackendError::SizeOverflow {
                field: "KV snapshot container metadata",
            })
    }

    pub(crate) fn container_bytes(&self) -> Result<u64, BackendError> {
        let segment_bytes = checked_container_bytes::<KvSegment<B>>(
            self.segments.capacity(),
            "KV state segment metadata",
        )?;
        let storage_bytes = checked_container_bytes::<KvStorage<B>>(
            self.segments.len(),
            "KV state storage metadata",
        )?;
        let layers = self.segments.iter().try_fold(0_usize, |layers, segment| {
            layers
                .checked_add(segment.storage.layers.len())
                .ok_or(BackendError::SizeOverflow {
                    field: "KV state layer metadata",
                })
        })?;
        let layer_bytes = checked_container_bytes::<KvLayer<B>>(layers, "KV state layer metadata")?;
        segment_bytes
            .checked_add(storage_bytes)
            .ok_or(BackendError::SizeOverflow {
                field: "KV state container metadata",
            })?
            .checked_add(layer_bytes)
            .ok_or(BackendError::SizeOverflow {
                field: "KV state container metadata",
            })
    }

    /// Returns each committed segment as its logical start, token count, and sharing.
    ///
    /// A segment is shared while another `KvState` holds the same storage.
    pub(crate) fn committed_spans(&self) -> impl Iterator<Item = (usize, usize, bool)> + '_ {
        self.segments
            .iter()
            .filter(|segment| segment.committed_tokens != 0)
            .map(|segment| {
                (
                    segment.logical_start,
                    segment.committed_tokens,
                    Rc::strong_count(&segment.storage) > 1,
                )
            })
    }

    pub(crate) fn fork(backend: &mut B, source: &Self) -> Result<Self, BackendError> {
        let active = backend.allocation_context()?.clone();
        let owner = if active.is_empty() {
            source.owner.clone()
        } else {
            active
        };
        let mut scope = owner.enter_backend(backend)?;
        let backend = &mut *scope;
        let device_position = backend.clone_buffer(&source.device_position)?;
        let segments = source
            .segments
            .iter()
            .filter(|segment| segment.committed_tokens != 0)
            .cloned()
            .collect();
        Ok(Self {
            segments,
            position: source.position,
            device_position,
            shape: source.shape,
            dtype: source.dtype,
            owner: owner.clone(),
            revision: source.revision,
            graph_revision: None,
            pending: None,
        })
    }

    /// Moves every segment to `borrower`, an idle fork of this state at the same position.
    ///
    /// The borrower then owns this state's private tail, so its appends fill that tail
    /// instead of adding a segment. This state holds no segments until
    /// [`Self::reclaim_segments`] returns them. Returns `None` and moves nothing when either
    /// state has a pending append or the positions differ.
    pub(crate) fn lend_segments(&mut self, borrower: &mut Self) -> Option<KvLoan> {
        if self.pending.is_some()
            || borrower.pending.is_some()
            || borrower.position != self.position
        {
            return None;
        }
        let loan = KvLoan {
            segments: self.segments.len(),
        };
        borrower.segments = std::mem::take(&mut self.segments);
        Some(loan)
    }

    /// Takes back lent segments and hides every row the borrower appended.
    ///
    /// The borrower must not truncate below this state's position. Its appends then leave
    /// every row below that position unchanged, so the restored prefix equals the lent one.
    pub(crate) fn reclaim_segments(&mut self, borrower: &mut Self, loan: KvLoan) {
        self.segments = std::mem::take(&mut borrower.segments);
        self.segments.truncate(loan.segments);
        self.shorten_tail(self.position);
        self.pending = None;
        self.graph_revision = None;
    }

    /// Reserves a uniquely owned tail through `end_position` without publishing rows.
    ///
    /// An empty state reserves exactly the missing rows. A state that holds rows reserves at
    /// least `continuation_tokens` rows, capped at the context, so later short continuations
    /// fill that segment before adding another.
    pub(crate) fn reserve_tail(
        &mut self,
        backend: &mut B,
        layers: usize,
        end_position: usize,
        continuation_tokens: usize,
    ) -> Result<(), BackendError> {
        let tokens = end_position.saturating_sub(self.position);
        if tokens == 0 {
            return Ok(());
        }
        self.check_append_end(tokens)?;
        if self.reusable_tail(tokens).is_some() {
            return Ok(());
        }
        let growth = if self.position == 0 {
            tokens
        } else {
            tokens.max(continuation_tokens)
        };
        self.prepare_append_at(backend, layers, self.position, tokens, growth)?;
        self.discard_pending_range();
        Ok(())
    }

    /// Discards tentative rows while retaining the private tail allocation.
    pub(crate) fn discard_pending_range(&mut self) {
        self.pending = None;
        self.graph_revision = None;
    }

    pub(crate) fn prepare_append(
        &mut self,
        backend: &mut B,
        layers: usize,
        tokens: usize,
        growth_tokens: usize,
    ) -> Result<KvAppendRange, BackendError> {
        if let Some(range) = self.pending {
            if range.start == self.position
                && range.tokens.get() == tokens
                && self.pending_target_writable(range)
            {
                self.check_append_end(tokens)?;
                return Ok(range);
            }
        }
        self.prepare_append_transactional(backend, layers, tokens, growth_tokens)
            .map(|(range, _rollback)| range)
    }

    /// Keeps replaced segments alive until the caller accepts or rolls back the append.
    pub(crate) fn prepare_append_transactional(
        &mut self,
        backend: &mut B,
        layers: usize,
        tokens: usize,
        growth_tokens: usize,
    ) -> Result<(KvAppendRange, KvAppendRollback<B>), BackendError> {
        let tokens = NonZeroUsize::new(tokens).ok_or(BackendError::Zero {
            field: "KV append tokens",
        })?;
        self.check_append_end(tokens.get())?;
        let mut rollback = self.capture_append_rollback()?;
        let result =
            self.prepare_append_staged(backend, layers, tokens, growth_tokens, &mut rollback);
        match result {
            Ok(range) => Ok((range, rollback)),
            Err(error) => {
                self.restore_append_position(rollback);
                Err(error)
            }
        }
    }

    fn prepare_append_staged(
        &mut self,
        backend: &mut B,
        layers: usize,
        tokens: NonZeroUsize,
        growth_tokens: usize,
        rollback: &mut KvAppendRollback<B>,
    ) -> Result<KvAppendRange, BackendError> {
        if let Some(range) = self.pending_append(tokens, rollback)? {
            return Ok(range);
        }
        if let Some((segment_index, _capacity)) = self.reusable_tail(tokens.get()) {
            let range = KvAppendRange {
                start: self.position,
                tokens,
                segment_index,
            };
            self.pending = Some(range);
            return Ok(range);
        }
        self.allocate_append(backend, layers, tokens, growth_tokens, rollback)
    }

    pub(crate) fn prepare_append_at(
        &mut self,
        backend: &mut B,
        layers: usize,
        position: usize,
        tokens: usize,
        growth_tokens: usize,
    ) -> Result<KvAppendRange, BackendError> {
        let rollback = self.stage_append_position(position, tokens)?;
        match self.prepare_append(backend, layers, tokens, growth_tokens) {
            Ok(range) => Ok(range),
            Err(error) => {
                self.restore_append_position(rollback);
                Err(error)
            }
        }
    }

    fn stage_append_position(
        &mut self,
        position: usize,
        tokens: usize,
    ) -> Result<KvAppendRollback<B>, BackendError> {
        if position > self.position {
            return Err(BackendError::PositionOutOfBounds {
                position,
                max_context: self.position,
            });
        }
        let mut rollback = self.capture_append_rollback()?;
        let keep_pending = self.pending_reusable_at(position, tokens);
        let pending_removed = if keep_pending {
            false
        } else {
            self.detach_pending(&mut rollback)
        };
        let removed_segments = if keep_pending {
            false
        } else {
            self.remove_segments_at_or_after(position, &mut rollback)
        };
        let shortened_tail = if keep_pending {
            false
        } else {
            self.shorten_tail(position)
        };
        let changed = pending_removed || removed_segments || shortened_tail;
        self.position = position;
        let increments = u64::from(pending_removed)
            .checked_add(u64::from(changed || rollback.original_position == position))
            .ok_or(BackendError::SizeOverflow {
                field: "KV layout revision",
            })?;
        self.finish_staged_revision(rollback, increments)
    }

    fn capture_append_rollback(&self) -> Result<KvAppendRollback<B>, BackendError> {
        let mut original_committed = Vec::new();
        reserve_vec(
            &mut original_committed,
            self.segments.len(),
            "allocate KV rollback tokens",
        )?;
        original_committed.extend(self.segments.iter().map(|segment| segment.committed_tokens));
        let mut removed = Vec::new();
        reserve_vec(
            &mut removed,
            self.segments.len(),
            "allocate KV rollback segments",
        )?;
        Ok(KvAppendRollback {
            original_position: self.position,
            original_shape: self.shape,
            original_revision: self.revision,
            original_graph_revision: self.graph_revision,
            original_pending: self.pending,
            original_len: self.segments.len(),
            original_committed,
            removed,
            original_segments_allocation: None,
        })
    }

    fn pending_reusable_at(&mut self, position: usize, tokens: usize) -> bool {
        let Some(range) = self.pending else {
            return false;
        };
        position == self.position
            && range.start == position
            && range.tokens.get() == tokens
            && self.pending_target_writable(range)
    }

    fn detach_pending(&mut self, rollback: &mut KvAppendRollback<B>) -> bool {
        let Some(range) = self.pending.take() else {
            return false;
        };
        let is_empty_tail = range.segment_index == self.segments.len().saturating_sub(1)
            && self
                .segments
                .last()
                .is_some_and(|segment| segment.committed_tokens == 0);
        if is_empty_tail {
            if let Some(segment) = self.segments.pop() {
                rollback.removed.push(segment);
            }
        }
        true
    }

    fn remove_segments_at_or_after(
        &mut self,
        position: usize,
        rollback: &mut KvAppendRollback<B>,
    ) -> bool {
        let mut removed = false;
        while self
            .segments
            .last()
            .is_some_and(|segment| segment.logical_start >= position)
        {
            let Some(segment) = self.segments.pop() else {
                break;
            };
            rollback.removed.push(segment);
            removed = true;
        }
        removed
    }

    fn finish_staged_revision(
        &mut self,
        rollback: KvAppendRollback<B>,
        increments: u64,
    ) -> Result<KvAppendRollback<B>, BackendError> {
        if increments == 0 {
            return Ok(rollback);
        }
        let Some(revision) = self.revision.checked_add(increments) else {
            self.restore_append_position(rollback);
            return Err(BackendError::SizeOverflow {
                field: "KV layout revision",
            });
        };
        self.revision = revision;
        Ok(rollback)
    }

    fn shorten_tail(&mut self, position: usize) -> bool {
        let Some(segment) = self.segments.last_mut() else {
            return false;
        };
        let visible = position.saturating_sub(segment.logical_start);
        if visible < segment.committed_tokens {
            segment.committed_tokens = visible;
            true
        } else {
            false
        }
    }

    pub(crate) fn restore_append_position(&mut self, rollback: KvAppendRollback<B>) {
        let survivor_len = rollback.original_len.saturating_sub(rollback.removed.len());
        self.segments.truncate(survivor_len);
        for (segment, committed) in self
            .segments
            .iter_mut()
            .zip(rollback.original_committed.iter().copied())
        {
            segment.committed_tokens = committed;
        }
        self.segments.extend(rollback.removed.into_iter().rev());
        if let Some(mut original) = rollback.original_segments_allocation {
            original.append(&mut self.segments);
            self.segments = original;
        }
        self.position = rollback.original_position;
        self.shape = rollback.original_shape;
        self.revision = rollback.original_revision;
        self.graph_revision = rollback.original_graph_revision;
        self.pending = rollback.original_pending;
    }

    fn check_append_end(&self, tokens: usize) -> Result<(), BackendError> {
        let end = self
            .position
            .checked_add(tokens)
            .ok_or(BackendError::SizeOverflow {
                field: "KV append end",
            })?;
        if end > self.shape.max_context() {
            return Err(BackendError::PositionOutOfBounds {
                position: end - 1,
                max_context: self.shape.max_context(),
            });
        }
        Ok(())
    }

    fn pending_append(
        &mut self,
        tokens: NonZeroUsize,
        rollback: &mut KvAppendRollback<B>,
    ) -> Result<Option<KvAppendRange>, BackendError> {
        let Some(pending) = self.pending else {
            return Ok(None);
        };
        if pending.start == self.position {
            if pending.tokens == tokens && self.pending_target_writable(pending) {
                return Ok(Some(pending));
            }
            if pending.tokens != tokens {
                if let Some(range) = self.retarget_pending(pending, tokens)? {
                    return Ok(Some(range));
                }
            }
            self.discard_pending_with_rollback(rollback)?;
        }
        if self.pending.is_some() {
            return Err(BackendError::operation(
                "prepare KV append",
                "another append target is pending",
            ));
        }
        Ok(None)
    }

    fn discard_pending_with_rollback(
        &mut self,
        rollback: &mut KvAppendRollback<B>,
    ) -> Result<(), BackendError> {
        if self.pending.is_none() {
            return Ok(());
        }
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(BackendError::SizeOverflow {
                field: "KV layout revision",
            })?;
        self.detach_pending(rollback);
        self.pending = None;
        self.revision = revision;
        Ok(())
    }

    fn retarget_pending(
        &mut self,
        pending: KvAppendRange,
        tokens: NonZeroUsize,
    ) -> Result<Option<KvAppendRange>, BackendError> {
        let range = KvAppendRange {
            start: pending.start,
            tokens,
            segment_index: pending.segment_index,
        };
        if !self.pending_target_writable(range) {
            return Ok(None);
        }
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(BackendError::SizeOverflow {
                field: "KV layout revision",
            })?;
        self.pending = Some(range);
        self.revision = revision;
        Ok(Some(range))
    }

    fn allocate_append(
        &mut self,
        backend: &mut B,
        layers: usize,
        tokens: NonZeroUsize,
        growth_tokens: usize,
        rollback: &mut KvAppendRollback<B>,
    ) -> Result<KvAppendRange, BackendError> {
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(BackendError::SizeOverflow {
                field: "KV layout revision",
            })?;
        let remaining = self.shape.max_context().checked_sub(self.position).ok_or(
            BackendError::SizeOverflow {
                field: "KV remaining context",
            },
        )?;
        let requested_capacity = growth_tokens.max(tokens.get()).max(1);
        let capacity = requested_capacity.min(remaining);
        let capacity = self.dtype_capacity(capacity, remaining)?;
        self.reserve_append_segment(rollback)?;
        let storage = self.allocate_storage(backend, layers, capacity)?;
        let segment_index = self.segments.len();
        self.segments.push(KvSegment {
            logical_start: self.position,
            committed_tokens: 0,
            storage: Rc::new(storage),
        });
        let range = KvAppendRange {
            start: self.position,
            tokens,
            segment_index,
        };
        self.pending = Some(range);
        self.revision = revision;
        Ok(range)
    }

    fn reserve_append_segment(
        &mut self,
        rollback: &mut KvAppendRollback<B>,
    ) -> Result<(), BackendError> {
        if self.segments.len() < self.segments.capacity() {
            return Ok(());
        }
        let mut segments = Vec::new();
        let capacity = self
            .segments
            .len()
            .checked_add(1)
            .ok_or(BackendError::SizeOverflow {
                field: "KV segment count",
            })?;
        reserve_vec(&mut segments, capacity, "allocate KV segments")?;
        // Moving segments preserves unique tails; retaining the empty vector makes
        // rollback restore metadata capacity without allocating.
        segments.append(&mut self.segments);
        rollback.original_segments_allocation =
            Some(std::mem::replace(&mut self.segments, segments));
        Ok(())
    }

    fn reusable_tail(&mut self, tokens: usize) -> Option<(usize, usize)> {
        let index = self.segments.len().checked_sub(1)?;
        let (logical_start, committed_tokens) = {
            let segment = self.segments.get(index)?;
            (segment.logical_start, segment.committed_tokens)
        };
        if logical_start + committed_tokens != self.position {
            return None;
        }
        let storage = Rc::get_mut(&mut self.segments[index].storage)?;
        let remaining = storage
            .capacity_tokens
            .get()
            .checked_sub(committed_tokens)?;
        (remaining >= tokens).then_some((index, remaining))
    }

    fn pending_target_writable(&mut self, range: KvAppendRange) -> bool {
        self.segments
            .get_mut(range.segment_index)
            .and_then(|segment| {
                let local_start = range.start.checked_sub(segment.logical_start)?;
                let storage = Rc::get_mut(&mut segment.storage)?;
                local_start
                    .checked_add(range.tokens.get())
                    .filter(|end| *end <= storage.capacity_tokens.get())
                    .map(|_| storage)
            })
            .is_some()
    }

    fn dtype_capacity(&self, requested: usize, remaining: usize) -> Result<usize, BackendError> {
        let capacity = requested;
        if self.dtype == KvCacheDtype::Q8 && !self.shape.head_dim().is_multiple_of(32) {
            return Err(BackendError::NotDivisible {
                field: "Q8 KV head dimension",
                value: self.shape.head_dim(),
                divisor: 32,
            });
        }
        if capacity > remaining {
            return Err(BackendError::operation(
                "allocate KV segment",
                "the physical capacity cannot hold complete KV blocks within context",
            ));
        }
        NonZeroUsize::new(capacity)
            .ok_or(BackendError::Zero {
                field: "KV segment capacity",
            })
            .map(NonZeroUsize::get)
    }

    fn allocate_storage(
        &self,
        backend: &mut B,
        layers: usize,
        capacity: usize,
    ) -> Result<KvStorage<B>, BackendError> {
        let (layout, bytes) = self.storage_layout(layers, capacity)?;
        let active = backend.allocation_context()?.clone();
        let owner = if self.owner.is_empty() {
            active
        } else {
            self.owner.clone()
        };
        let mut scope = owner.enter_backend(backend)?;
        let backend = &mut *scope;
        let layers = Self::allocate_layers(backend, layout, layers)?;
        Ok(KvStorage {
            capacity_tokens: NonZeroUsize::new(capacity).ok_or(BackendError::Zero {
                field: "KV segment capacity",
            })?,
            bytes,
            layers,
        })
    }

    fn storage_layout(
        &self,
        layers: usize,
        capacity: usize,
    ) -> Result<(BufferLayout, u64), BackendError> {
        let elements = self
            .shape
            .n_head_kv()
            .checked_mul(capacity)
            .and_then(|value| value.checked_mul(self.shape.head_dim()))
            .ok_or(BackendError::SizeOverflow {
                field: "KV segment elements",
            })?;
        let layout = self.dtype.layout(elements)?;
        let bytes_per_layer =
            u64::try_from(layout.bytes()).map_err(|_| BackendError::SizeOverflow {
                field: "KV segment bytes",
            })?;
        let layer_count = u64::try_from(layers).map_err(|_| BackendError::SizeOverflow {
            field: "KV layer count",
        })?;
        let bytes = bytes_per_layer
            .checked_mul(layer_count)
            .and_then(|value| value.checked_mul(2))
            .ok_or(BackendError::SizeOverflow {
                field: "KV segment bytes",
            })?;
        Ok((layout, bytes))
    }

    fn allocate_layers(
        backend: &mut B,
        layout: BufferLayout,
        layers: usize,
    ) -> Result<Box<[KvLayer<B>]>, BackendError> {
        let mut storage = Vec::new();
        reserve_vec(&mut storage, layers, "allocate KV layers")?;
        for _ in 0..layers {
            let key = backend.allocate_classified(layout, MemoryClass::KvCache)?;
            let value = backend.allocate_classified(layout, MemoryClass::KvCache)?;
            storage.push(KvLayer { key, value });
        }
        Ok(storage.into_boxed_slice())
    }

    fn contains_pending_range(&self, range: KvAppendRange) -> bool {
        let Some(pending) = self.pending else {
            return false;
        };
        let Some(offset) = range.start.checked_sub(pending.start) else {
            return false;
        };
        range.segment_index == pending.segment_index
            && offset
                .checked_add(range.tokens.get())
                .is_some_and(|end| end <= pending.tokens.get())
    }

    pub(crate) fn write_span(
        &mut self,
        layer: usize,
        range: KvAppendRange,
    ) -> Result<KvWriteSpan<'_, B::Buffer>, BackendError> {
        if !self.contains_pending_range(range) {
            return Err(BackendError::operation(
                "write KV span",
                "the append target is not pending",
            ));
        }
        let segment = self
            .segments
            .get_mut(range.segment_index)
            .ok_or(BackendError::operation(
                "write KV span",
                "segment is missing",
            ))?;
        let storage = Rc::get_mut(&mut segment.storage).ok_or(BackendError::operation(
            "write KV span",
            "the append segment is shared",
        ))?;
        let layer = storage
            .layers
            .get_mut(layer)
            .ok_or(BackendError::operation("write KV span", "layer is missing"))?;
        KvWriteSpan::new(
            &mut layer.key,
            &mut layer.value,
            segment.logical_start,
            storage.capacity_tokens.get(),
        )
    }

    pub(crate) fn read_spans(
        &self,
        layer: usize,
    ) -> Result<Vec<KvReadSpan<'_, B::Buffer>>, BackendError> {
        let mut spans = Vec::new();
        reserve_vec(&mut spans, self.segments.len(), "allocate KV read spans")?;
        for (index, segment) in self.segments.iter().enumerate() {
            let layer = segment
                .storage
                .layers
                .get(layer)
                .ok_or(BackendError::operation("read KV spans", "layer is missing"))?;
            let tokens = if self.pending.map(|range| range.segment_index) == Some(index) {
                segment.storage.capacity_tokens.get()
            } else {
                segment.committed_tokens
            };
            if tokens == 0 {
                continue;
            }
            spans.push(KvReadSpan::new(
                &layer.key,
                &layer.value,
                segment.logical_start,
                tokens,
                segment.storage.capacity_tokens.get(),
            )?);
        }
        Ok(spans)
    }

    pub(crate) fn commit_append(&mut self, range: KvAppendRange) -> Result<(), BackendError> {
        self.commit_append_prefix(range, range.tokens)
    }

    pub(crate) fn commit_append_prefix(
        &mut self,
        range: KvAppendRange,
        accepted: NonZeroUsize,
    ) -> Result<(), BackendError> {
        if accepted > range.tokens {
            return Err(BackendError::PositionOutOfBounds {
                position: accepted.get() - 1,
                max_context: range.tokens.get(),
            });
        }
        if self.pending != Some(range) {
            return Err(BackendError::operation(
                "commit KV append",
                "the append target is not pending",
            ));
        }
        let segment = self
            .segments
            .get_mut(range.segment_index)
            .ok_or(BackendError::operation(
                "commit KV append",
                "segment is missing",
            ))?;
        let local_start =
            range
                .start
                .checked_sub(segment.logical_start)
                .ok_or(BackendError::SizeOverflow {
                    field: "KV local append start",
                })?;
        if segment.committed_tokens != local_start {
            return Err(BackendError::operation(
                "commit KV append",
                "the append range does not follow the committed prefix",
            ));
        }
        let committed =
            local_start
                .checked_add(accepted.get())
                .ok_or(BackendError::SizeOverflow {
                    field: "KV committed tokens",
                })?;
        if committed > segment.storage.capacity_tokens.get() {
            return Err(BackendError::PositionOutOfBounds {
                position: committed - 1,
                max_context: segment.storage.capacity_tokens.get(),
            });
        }
        segment.committed_tokens = committed;
        self.position =
            range
                .start
                .checked_add(accepted.get())
                .ok_or(BackendError::SizeOverflow {
                    field: "KV position",
                })?;
        self.pending = None;
        Ok(())
    }

    pub(crate) fn discard_pending(&mut self) -> Result<(), BackendError> {
        if self.pending.is_none() {
            return Ok(());
        }
        let revision = self
            .revision
            .checked_add(1)
            .ok_or(BackendError::SizeOverflow {
                field: "KV layout revision",
            })?;
        self.pending = None;
        self.segments
            .retain(|segment| segment.committed_tokens != 0);
        if let Some(last) = self.segments.last() {
            self.position = last.logical_start + last.committed_tokens;
        } else {
            self.position = 0;
        }
        self.revision = revision;
        Ok(())
    }

    pub(crate) fn truncate(&mut self, position: usize) -> Result<(), BackendError> {
        if position > self.position {
            return Err(BackendError::PositionOutOfBounds {
                position,
                max_context: self.position,
            });
        }
        let old_position = self.position;
        let mut rollback = self.capture_append_rollback()?;
        let pending_removed = self.detach_pending(&mut rollback);
        let removed_segments = self.remove_segments_at_or_after(position, &mut rollback);
        let shortened_tail = self.shorten_tail(position);
        let changed = pending_removed || removed_segments || shortened_tail;
        self.position = position;
        let increments = u64::from(pending_removed)
            .checked_add(u64::from(changed || old_position == position))
            .ok_or(BackendError::SizeOverflow {
                field: "KV layout revision",
            })?;
        self.finish_staged_revision(rollback, increments)
            .map(|_| ())
    }

    pub(crate) fn snapshot(&self, backend: &mut B) -> Result<KvSnapshot, BackendError> {
        let committed_segments = self
            .segments
            .iter()
            .filter(|segment| segment.committed_tokens != 0)
            .count();
        let mut segments = Vec::new();
        segments
            .try_reserve_exact(committed_segments)
            .map_err(|error| BackendError::operation("allocate KV snapshot segments", error))?;
        for segment in self
            .segments
            .iter()
            .filter(|segment| segment.committed_tokens != 0)
        {
            segments.push(Self::snapshot_segment(backend, segment)?);
        }
        Ok(KvSnapshot {
            segments,
            position: self.position,
            device_position: backend.download_buffer(&self.device_position)?,
            shape: self.shape,
            dtype: self.dtype,
        })
    }

    fn snapshot_segment(
        backend: &mut B,
        segment: &KvSegment<B>,
    ) -> Result<KvSnapshotSegment, BackendError> {
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(segment.storage.layers.len())
            .map_err(|error| BackendError::operation("allocate KV snapshot layers", error))?;
        for layer in &segment.storage.layers {
            layers.push((
                backend.download_buffer(&layer.key)?,
                backend.download_buffer(&layer.value)?,
            ));
        }
        Ok(KvSnapshotSegment {
            logical_start: segment.logical_start,
            committed_tokens: segment.committed_tokens,
            capacity_tokens: segment.storage.capacity_tokens,
            layers,
        })
    }

    pub(crate) fn snapshot_bytes(snapshot: &KvSnapshot) -> Result<u64, BackendError> {
        let position_bytes =
            u64::try_from(snapshot.device_position.layout().bytes()).map_err(|_| {
                BackendError::SizeOverflow {
                    field: "KV device position bytes",
                }
            })?;
        snapshot
            .segments
            .iter()
            .try_fold(position_bytes, |bytes, segment| {
                bytes
                    .checked_add(Self::snapshot_segment_bytes(segment)?)
                    .ok_or(BackendError::SizeOverflow {
                        field: "KV snapshot bytes",
                    })
            })
    }

    pub(crate) fn restore(backend: &mut B, snapshot: &KvSnapshot) -> Result<Self, BackendError> {
        let owner = backend.allocation_context()?.clone();
        let mut segments = Vec::new();
        segments
            .try_reserve_exact(snapshot.segments.len())
            .map_err(|error| BackendError::operation("allocate restored KV segments", error))?;
        for source in snapshot
            .segments
            .iter()
            .filter(|source| source.committed_tokens != 0)
        {
            segments.push(Self::restore_segment(backend, source)?);
        }
        let device_position =
            backend.restore_buffer_classified(&snapshot.device_position, MemoryClass::KvCache)?;
        Ok(Self {
            segments,
            position: snapshot.position,
            device_position,
            shape: snapshot.shape,
            dtype: snapshot.dtype,
            owner,
            revision: 0,
            graph_revision: None,
            pending: None,
        })
    }

    fn restore_segment(
        backend: &mut B,
        source: &KvSnapshotSegment,
    ) -> Result<KvSegment<B>, BackendError> {
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(source.layers.len())
            .map_err(|error| BackendError::operation("allocate restored KV layers", error))?;
        for (key, value) in &source.layers {
            layers.push(KvLayer {
                key: backend.restore_buffer_classified(key, MemoryClass::KvCache)?,
                value: backend.restore_buffer_classified(value, MemoryClass::KvCache)?,
            });
        }
        Ok(KvSegment {
            logical_start: source.logical_start,
            committed_tokens: source.committed_tokens,
            storage: Rc::new(KvStorage {
                capacity_tokens: source.capacity_tokens,
                bytes: Self::snapshot_segment_bytes(source)?,
                layers: layers.into_boxed_slice(),
            }),
        })
    }

    fn snapshot_segment_bytes(source: &KvSnapshotSegment) -> Result<u64, BackendError> {
        source
            .layers
            .first()
            .map_or(0, |(key, _)| key.layout().bytes() as u64)
            .checked_mul(u64::try_from(source.layers.len()).map_err(|_| {
                BackendError::SizeOverflow {
                    field: "KV layer count",
                }
            })?)
            .and_then(|value| value.checked_mul(2))
            .ok_or(BackendError::SizeOverflow {
                field: "KV segment bytes",
            })
    }
}

fn kv_metadata_bound_bytes<B: Backend>(
    state_segments: usize,
    snapshot_segments: usize,
    layer_count: usize,
) -> Result<u64, BackendError> {
    let state_segments =
        checked_container_bytes::<KvSegment<B>>(state_segments, "KV state segment metadata")?;
    let state_storage =
        checked_container_bytes::<KvStorage<B>>(snapshot_segments, "KV state storage metadata")?;
    let state_layers =
        checked_container_bytes::<KvLayer<B>>(layer_count, "KV state layer metadata")?;
    let snapshot_segments = checked_container_bytes::<KvSnapshotSegment>(
        snapshot_segments,
        "KV snapshot segment metadata",
    )?;
    let snapshot_layers = checked_container_bytes::<(BufferSnapshot, BufferSnapshot)>(
        layer_count,
        "KV snapshot layer metadata",
    )?;
    state_segments
        .checked_add(state_storage)
        .and_then(|bytes| bytes.checked_add(state_layers))
        .and_then(|bytes| bytes.checked_add(snapshot_segments))
        .and_then(|bytes| bytes.checked_add(snapshot_layers))
        .ok_or(BackendError::SizeOverflow {
            field: "KV metadata bound",
        })
}

fn metadata_vec_capacity(len: usize) -> Result<usize, BackendError> {
    len.checked_mul(2)
        .and_then(|capacity| capacity.checked_add(4))
        .ok_or(BackendError::SizeOverflow {
            field: "KV metadata vector capacity",
        })
}

impl KvSnapshot {
    pub(crate) fn restore_container_bytes<B: Backend>(&self) -> Result<u64, BackendError> {
        let segment_bytes = checked_container_bytes::<KvSegment<B>>(
            self.segments.len(),
            "restored KV segment metadata",
        )?;
        let storage_bytes = checked_container_bytes::<KvStorage<B>>(
            self.segments.len(),
            "restored KV storage metadata",
        )?;
        let layers = self.segments.iter().try_fold(0_usize, |layers, segment| {
            layers
                .checked_add(segment.layers.len())
                .ok_or(BackendError::SizeOverflow {
                    field: "restored KV layer metadata",
                })
        })?;
        let layer_bytes =
            checked_container_bytes::<KvLayer<B>>(layers, "restored KV layer metadata")?;
        segment_bytes
            .checked_add(storage_bytes)
            .ok_or(BackendError::SizeOverflow {
                field: "restored KV container metadata",
            })?
            .checked_add(layer_bytes)
            .ok_or(BackendError::SizeOverflow {
                field: "restored KV container metadata",
            })
    }
}

fn checked_container_bytes<T>(count: usize, field: &'static str) -> Result<u64, BackendError> {
    let count = u64::try_from(count).map_err(|_| BackendError::SizeOverflow { field })?;
    let element_bytes = u64::try_from(std::mem::size_of::<T>())
        .map_err(|_| BackendError::SizeOverflow { field })?;
    count
        .checked_mul(element_bytes)
        .ok_or(BackendError::SizeOverflow { field })
}

/// Selects the scalar type stored in the KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvCacheDtype {
    Q8,
    F16,
    F32,
}

impl KvCacheDtype {
    pub(crate) fn layout(self, elements: usize) -> Result<BufferLayout, BackendError> {
        match self {
            Self::Q8 => BufferLayout::q8_kv(elements),
            Self::F16 => BufferLayout::f16(elements),
            Self::F32 => BufferLayout::f32(elements),
        }
    }
}

#[cfg(test)]
mod tests;
