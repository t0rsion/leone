//! Owns FP32 recurrent layer state and isolated speculative token updates.
//!
//! These types manage one layer. Model execution must coordinate every layer
//! and KV state before publishing a token. They do not load hybrid models.

use crate::backend::RecurrentSlabLayout;
use crate::{
    Backend, BackendError, BufferLayout, BufferSnapshot, HostStaging, MemoryAllocation,
    MemoryClass, MemoryReservation, RecurrentShape,
};
use std::alloc::Layout;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use thiserror::Error;

static NEXT_SEQUENCE_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SequenceId(u64);

/// A rejected recurrent state transition or allocation.
#[derive(Debug, Error)]
pub enum RecurrentStateError {
    #[error(transparent)]
    Backend(#[from] BackendError),
    #[error("recurrent checkpoint belongs to a different sequence")]
    CheckpointOwner,
    #[error("recurrent sequence identifier space is exhausted")]
    IdentifierExhausted,
    #[error("recurrent snapshot shape does not match the sequence shape")]
    SnapshotShape,
    #[error("recurrent position {position} exceeds context capacity {capacity}")]
    ContextCapacity { position: usize, capacity: usize },
    #[error("recurrent round is closed")]
    ClosedRound,
    #[error("recurrent round capacity is {capacity} tokens")]
    RoundCapacity { capacity: usize },
    #[error("cannot accept {accepted} tokens from {evaluated} recurrent updates")]
    AcceptedPrefix { accepted: usize, evaluated: usize },
}

#[derive(Debug)]
struct RecurrentFrame<B: Backend> {
    matrix: B::Buffer,
    history: B::Buffer,
    position: usize,
    _metadata: MemoryReservation,
}

/// Borrows the immutable matrix and convolution history at one token position.
pub struct RecurrentRead<'a, T> {
    pub matrix: &'a T,
    pub history: &'a T,
}

/// Borrows private buffers for one tentative token update.
///
/// An update preserves both FP32 layouts supplied by `RecurrentShape`.
pub struct RecurrentWrite<'a, T> {
    pub matrix: &'a mut T,
    pub history: &'a mut T,
}

/// Retains a sequence-owned device checkpoint without copying buffer payloads.
///
/// A checkpoint stays valid across later updates and restores of its owner.
/// It cannot restore a fork or a different sequence.
#[derive(Debug)]
pub struct RecurrentCheckpoint<B: Backend> {
    owner: SequenceId,
    frame: Rc<RecurrentFrame<B>>,
}

impl<B: Backend> RecurrentCheckpoint<B> {
    pub fn position(&self) -> usize {
        self.frame.position
    }
}

/// Owns portable FP32 bytes for one recurrent layer at one token position.
///
/// Host payload bytes remain charged to the source sequence's staging ledger.
/// A model archive must bind these bytes to the model's content identity.
#[derive(Debug)]
pub struct RecurrentSnapshot {
    shape: RecurrentShape,
    position: usize,
    matrix: BufferSnapshot,
    history: BufferSnapshot,
    _allocation: MemoryAllocation,
}

impl RecurrentSnapshot {
    pub const fn position(&self) -> usize {
        self.position
    }

    pub const fn shape(&self) -> RecurrentShape {
        self.shape
    }
}

/// Owns one layer's recurrent matrix, convolution history, and context bound.
///
/// Forks and checkpoints share immutable buffers. Tentative updates copy both
/// buffers before writing. Backend budgets charge every retained payload.
/// The caller supplies the host staging budget for snapshots and round indices.
/// Shared frame metadata retains a host reservation until its last owner drops.
#[derive(Debug)]
pub struct RecurrentSequence<B: Backend> {
    shape: RecurrentShape,
    max_context: NonZeroUsize,
    owner: SequenceId,
    frame: Rc<RecurrentFrame<B>>,
    staging: HostStaging,
}

impl<B: Backend> RecurrentSequence<B> {
    /// Creates zeroed state at position zero within an explicit context bound.
    pub fn new(
        backend: &mut B,
        shape: RecurrentShape,
        max_context: NonZeroUsize,
        staging: HostStaging,
    ) -> Result<Self, RecurrentStateError> {
        let owner = next_sequence_id(&NEXT_SEQUENCE_ID)?;
        let metadata = reserve_frame_metadata::<B>(&staging)?;
        let matrix = zeroed_buffer(backend, shape.delta().state_elements(), &staging)?;
        let history = zeroed_buffer(backend, shape.convolution().state_elements(), &staging)?;
        Ok(Self {
            shape,
            max_context,
            owner,
            frame: Rc::new(RecurrentFrame {
                matrix,
                history,
                position: 0,
                _metadata: metadata,
            }),
            staging,
        })
    }

    pub const fn shape(&self) -> RecurrentShape {
        self.shape
    }

    pub fn position(&self) -> usize {
        self.frame.position
    }

    pub const fn max_context(&self) -> NonZeroUsize {
        self.max_context
    }

    pub fn buffers(&self) -> RecurrentRead<'_, B::Buffer> {
        frame_buffers(&self.frame)
    }

    /// Retains the committed position for a later restore by this sequence.
    pub fn checkpoint(&self) -> RecurrentCheckpoint<B> {
        RecurrentCheckpoint {
            owner: self.owner,
            frame: Rc::clone(&self.frame),
        }
    }

    /// Restores an owned checkpoint without a device allocation or state write.
    pub fn restore_checkpoint(
        &mut self,
        checkpoint: &RecurrentCheckpoint<B>,
    ) -> Result<(), RecurrentStateError> {
        if self.owner != checkpoint.owner {
            return Err(RecurrentStateError::CheckpointOwner);
        }
        self.frame = Rc::clone(&checkpoint.frame);
        Ok(())
    }

    /// Creates an independent sequence that shares the current immutable state.
    ///
    /// Fails when the sequence identifier space is exhausted.
    pub fn fork(&self) -> Result<Self, RecurrentStateError> {
        Ok(Self {
            shape: self.shape,
            max_context: self.max_context,
            owner: next_sequence_id(&NEXT_SEQUENCE_ID)?,
            frame: Rc::clone(&self.frame),
            staging: self.staging.clone(),
        })
    }

    /// Copies both buffers into checked host staging for hibernation.
    pub fn snapshot(&self, backend: &mut B) -> Result<RecurrentSnapshot, RecurrentStateError> {
        let reservation = self
            .staging
            .reserve(checked_bytes(self.shape.payload_bytes())?)
            .map_err(BackendError::from)?;
        let matrix = backend.download_buffer(&self.frame.matrix)?;
        let history = backend.download_buffer(&self.frame.history)?;
        Ok(RecurrentSnapshot {
            shape: self.shape,
            position: self.position(),
            matrix,
            history,
            _allocation: reservation.commit().map_err(BackendError::from)?,
        })
    }

    /// Restores portable state after checking the expected shape and context.
    pub fn from_snapshot(
        backend: &mut B,
        snapshot: &RecurrentSnapshot,
        shape: RecurrentShape,
        max_context: NonZeroUsize,
        staging: HostStaging,
    ) -> Result<Self, RecurrentStateError> {
        if snapshot.shape != shape {
            return Err(RecurrentStateError::SnapshotShape);
        }
        check_context(snapshot.position, max_context)?;
        let owner = next_sequence_id(&NEXT_SEQUENCE_ID)?;
        let metadata = reserve_frame_metadata::<B>(&staging)?;
        let matrix =
            backend.restore_buffer_classified(&snapshot.matrix, MemoryClass::RecurrentState)?;
        let history =
            backend.restore_buffer_classified(&snapshot.history, MemoryClass::RecurrentState)?;
        Ok(Self {
            shape,
            max_context,
            owner,
            frame: Rc::new(RecurrentFrame {
                matrix,
                history,
                position: snapshot.position,
                _metadata: metadata,
            }),
            staging,
        })
    }

    /// Starts a bounded round that retains each tentative token's complete state.
    ///
    /// The committed state stays unchanged until `commit` succeeds. Dropping a
    /// round releases its candidates. The borrow excludes concurrent restores.
    pub fn begin_round(
        &mut self,
        capacity: NonZeroUsize,
    ) -> Result<RecurrentRound<'_, B>, RecurrentStateError> {
        let end =
            self.position()
                .checked_add(capacity.get())
                .ok_or(BackendError::SizeOverflow {
                    field: "recurrent round end",
                })?;
        check_context(end, self.max_context)?;
        let index_bytes = capacity
            .get()
            .checked_mul(std::mem::size_of::<Rc<RecurrentFrame<B>>>())
            .ok_or(BackendError::SizeOverflow {
                field: "recurrent round index bytes",
            })?;
        let reservation = self
            .staging
            .reserve(checked_bytes(index_bytes)?)
            .map_err(BackendError::from)?;
        let mut frames = Vec::new();
        frames
            .try_reserve_exact(capacity.get())
            .map_err(|error| BackendError::operation("allocate recurrent round index", error))?;
        Ok(RecurrentRound {
            sequence: self,
            capacity,
            frames,
            active: true,
            _allocation: reservation.commit().map_err(BackendError::from)?,
        })
    }
}

/// Owns isolated candidate states while borrowing their committed sequence.
///
/// `commit(n)` keeps exactly the first `n` updates. It requires a completed
/// backend execution boundary before the accepted state is used elsewhere.
pub struct RecurrentRound<'a, B: Backend> {
    sequence: &'a mut RecurrentSequence<B>,
    capacity: NonZeroUsize,
    frames: Vec<Rc<RecurrentFrame<B>>>,
    active: bool,
    _allocation: MemoryAllocation,
}

impl<B: Backend> RecurrentRound<'_, B> {
    pub fn evaluated_tokens(&self) -> usize {
        self.frames.len()
    }

    pub fn position(&self) -> usize {
        self.current().position
    }

    pub fn buffers(&self) -> RecurrentRead<'_, B::Buffer> {
        frame_buffers(self.current())
    }

    /// Copies the latest state and publishes one candidate after a successful update.
    ///
    /// The callback advances the matrix and history by one token. On failure,
    /// candidate buffers are released and all earlier states remain unchanged.
    /// External output buffers modified by the callback are outside this rollback.
    pub fn append<T>(
        &mut self,
        backend: &mut B,
        update: impl FnOnce(&mut B, RecurrentWrite<'_, B::Buffer>) -> Result<T, BackendError>,
    ) -> Result<T, RecurrentStateError> {
        self.require_active()?;
        if self.frames.len() == self.capacity.get() {
            return Err(RecurrentStateError::RoundCapacity {
                capacity: self.capacity.get(),
            });
        }
        let metadata = reserve_frame_metadata::<B>(&self.sequence.staging)?;
        let source = self.current();
        let mut matrix = backend.clone_buffer(&source.matrix)?;
        let mut history = backend.clone_buffer(&source.history)?;
        let result = update(
            backend,
            RecurrentWrite {
                matrix: &mut matrix,
                history: &mut history,
            },
        )?;
        let frame = RecurrentFrame {
            matrix,
            history,
            position: source.position + 1,
            _metadata: metadata,
        };
        self.frames.push(Rc::new(frame));
        Ok(result)
    }

    /// Commits an evaluated prefix and releases every other candidate.
    ///
    /// Invalid prefix lengths leave the round open and preserve its candidates.
    /// A successful call closes the round, including a zero-token commit.
    pub fn commit(&mut self, accepted: usize) -> Result<(), RecurrentStateError> {
        self.require_active()?;
        if accepted > self.frames.len() {
            return Err(RecurrentStateError::AcceptedPrefix {
                accepted,
                evaluated: self.frames.len(),
            });
        }
        if accepted != 0 {
            self.sequence.frame = Rc::clone(&self.frames[accepted - 1]);
        }
        self.frames.clear();
        self.active = false;
        Ok(())
    }

    /// Releases every candidate and closes the round.
    pub fn rollback(&mut self) -> Result<(), RecurrentStateError> {
        self.commit(0)
    }

    fn current(&self) -> &RecurrentFrame<B> {
        self.frames.last().unwrap_or(&self.sequence.frame)
    }

    fn require_active(&self) -> Result<(), RecurrentStateError> {
        if self.active {
            Ok(())
        } else {
            Err(RecurrentStateError::ClosedRound)
        }
    }
}

/// Owns one sequence's recurrent state for every GDN layer in one allocation.
///
/// Offsets follow [`RecurrentSlabLayout`]. Row-batched execution updates the
/// slab in place. A copy is an explicit device copy, charged while it lives.
#[derive(Debug)]
pub struct RecurrentSlab<B: Backend> {
    layout: RecurrentSlabLayout,
    buffer: B::Buffer,
}

impl<B: Backend> RecurrentSlab<B> {
    /// Allocates a zeroed slab through host staging.
    pub fn new(
        backend: &mut B,
        layout: RecurrentSlabLayout,
        staging: &HostStaging,
    ) -> Result<Self, BackendError> {
        let buffer = zeroed_buffer(backend, layout.elements(), staging)?;
        Ok(Self { layout, buffer })
    }

    pub const fn layout(&self) -> RecurrentSlabLayout {
        self.layout
    }

    pub fn buffer(&self) -> &B::Buffer {
        &self.buffer
    }

    pub fn buffer_mut(&mut self) -> &mut B::Buffer {
        &mut self.buffer
    }

    /// Restores a checked slab snapshot without zeroing a temporary allocation.
    pub(crate) fn from_snapshot(
        backend: &mut B,
        layout: RecurrentSlabLayout,
        snapshot: &BufferSnapshot,
    ) -> Result<Self, BackendError> {
        if snapshot.layout() != layout.buffer_layout()? {
            return Err(BackendError::operation(
                "restore recurrent slab",
                "snapshot layout differs",
            ));
        }
        Ok(Self {
            layout,
            buffer: backend.restore_buffer_classified(snapshot, MemoryClass::RecurrentState)?,
        })
    }

    /// Copies the whole slab into a new allocation.
    pub fn copy(&self, backend: &mut B) -> Result<Self, BackendError> {
        Ok(Self {
            layout: self.layout,
            buffer: backend.clone_buffer(&self.buffer)?,
        })
    }
}

fn next_sequence_id(counter: &AtomicU64) -> Result<SequenceId, RecurrentStateError> {
    counter
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            value.checked_add(1)
        })
        .map(SequenceId)
        .map_err(|_| RecurrentStateError::IdentifierExhausted)
}

fn reserve_frame_metadata<B: Backend>(
    staging: &HostStaging,
) -> Result<MemoryReservation, BackendError> {
    staging
        .reserve(frame_metadata_bound::<B>()?)
        .map_err(Into::into)
}

/// Bounds the allocation request of the pinned Rust 1.92 `RcInner` layout.
///
/// The layout is `repr(C, align(2))` with two `usize` counters and the value.
/// The reservation covers the frame and its guard. It does not measure RSS.
/// Source: <https://github.com/rust-lang/rust/blob/1.92.0/library/alloc/src/rc.rs>.
fn frame_metadata_bound<B: Backend>() -> Result<u64, BackendError> {
    let overflow = |_| BackendError::SizeOverflow {
        field: "recurrent frame metadata bound",
    };
    let counters = Layout::new::<[usize; 2]>().align_to(2).map_err(overflow)?;
    let (layout, _) = counters
        .extend(Layout::new::<RecurrentFrame<B>>())
        .map_err(overflow)?;
    checked_bytes(layout.pad_to_align().size())
}

fn zeroed_buffer<B: Backend>(
    backend: &mut B,
    elements: usize,
    staging: &HostStaging,
) -> Result<B::Buffer, BackendError> {
    let layout = BufferLayout::f32(elements)?;
    let reservation = staging.reserve(checked_bytes(layout.bytes())?)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(layout.bytes())
        .map_err(|error| BackendError::operation("allocate zero recurrent state", error))?;
    bytes.resize(layout.bytes(), 0);
    let _allocation = reservation.commit()?;
    let snapshot = BufferSnapshot::new(layout, bytes)?;
    backend.restore_buffer_classified(&snapshot, MemoryClass::RecurrentState)
}

fn frame_buffers<B: Backend>(frame: &RecurrentFrame<B>) -> RecurrentRead<'_, B::Buffer> {
    RecurrentRead {
        matrix: &frame.matrix,
        history: &frame.history,
    }
}

fn checked_bytes(bytes: usize) -> Result<u64, BackendError> {
    u64::try_from(bytes).map_err(|_| BackendError::SizeOverflow {
        field: "recurrent payload bytes",
    })
}

fn check_context(position: usize, capacity: NonZeroUsize) -> Result<(), RecurrentStateError> {
    if position > capacity.get() {
        return Err(RecurrentStateError::ContextCapacity {
            position,
            capacity: capacity.get(),
        });
    }
    Ok(())
}

#[cfg(test)]
#[path = "recurrent_state_tests.rs"]
mod tests;
