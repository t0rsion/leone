use super::{checked_capacity_bytes, Activations, HibernatedActivations, RuntimeError};
use crate::hybrid_sequence::{HybridSequence, HybridSnapshot, SequenceState};
use crate::kv::{KvSnapshot, KvState};
use crate::model::hybrid_forward::rows::{RowWorkspace, RowWorkspaceSnapshot};
use crate::model::{LayerSet, ModelWeights};
use crate::MemoryAllocation;
use crate::{AttentionShape, Backend, BackendError, BufferSnapshot, HostStaging, ModelConfig};
use std::alloc::Layout;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub(super) struct ModelIdentity(Arc<MemoryAllocation>);

impl ModelIdentity {
    // The reservation includes Arc's two counters and its allocation guard.
    pub(super) fn new(staging: &HostStaging) -> Result<Self, BackendError> {
        let (layout, _) = Layout::new::<[usize; 2]>()
            .extend(Layout::new::<MemoryAllocation>())
            .map_err(|_| BackendError::SizeOverflow {
                field: "model identity metadata",
            })?;
        let bytes = u64::try_from(layout.pad_to_align().size()).map_err(|_| {
            BackendError::SizeOverflow {
                field: "model identity metadata",
            }
        })?;
        Ok(Self(Arc::new(staging.allocate(bytes)?)))
    }

    pub(super) fn check(&self, expected: &Self) -> Result<(), RuntimeError> {
        if Arc::ptr_eq(&self.0, &expected.0) {
            Ok(())
        } else {
            Err(RuntimeError::SessionModelIdentityMismatch)
        }
    }
}

#[derive(Debug)]
pub(super) enum SessionBuffers<B: Backend> {
    Dense(Activations<B>),
    Hybrid(Box<RowWorkspace<B>>),
}

impl<B: Backend> SessionBuffers<B> {
    pub(super) fn dense(&self) -> Option<&Activations<B>> {
        match self {
            Self::Dense(buffers) => Some(buffers),
            Self::Hybrid(_) => None,
        }
    }

    pub(super) fn dense_mut(&mut self) -> Option<&mut Activations<B>> {
        match self {
            Self::Dense(buffers) => Some(buffers),
            Self::Hybrid(_) => None,
        }
    }

    pub(super) fn logits(&self) -> &B::Buffer {
        match self {
            Self::Dense(buffers) => &buffers.logits,
            Self::Hybrid(buffers) => buffers.logit_buffer(),
        }
    }

    pub(super) fn fork(&self, backend: &mut B) -> Result<Self, BackendError> {
        match self {
            Self::Dense(buffers) => Activations::fork(backend, buffers).map(Self::Dense),
            Self::Hybrid(buffers) => buffers.fork(backend).map(Box::new).map(Self::Hybrid),
        }
    }

    pub(super) fn payload_bytes(&self, config: &ModelConfig) -> Result<u64, RuntimeError> {
        match self {
            Self::Dense(_) => Activations::<B>::bytes(config),
            Self::Hybrid(buffers) => buffers.snapshot_payload_bytes().map_err(Into::into),
        }
    }

    pub(super) fn snapshot_metadata_bytes(&self) -> Result<u64, RuntimeError> {
        match self {
            Self::Dense(_) => {
                checked_capacity_bytes::<BufferSnapshot>(HibernatedActivations::BUFFER_COUNT)
            }
            Self::Hybrid(_) => checked_capacity_bytes::<RowWorkspaceSnapshot>(1),
        }
    }

    pub(super) fn snapshot(&self, backend: &mut B) -> Result<HibernatedBuffers, BackendError> {
        match self {
            Self::Dense(buffers) => {
                HibernatedActivations::capture(backend, buffers).map(HibernatedBuffers::Dense)
            }
            Self::Hybrid(buffers) => buffers.snapshot(backend).map(HibernatedBuffers::Hybrid),
        }
    }
}

#[derive(Debug)]
pub(super) enum HibernatedBuffers {
    Dense(HibernatedActivations),
    Hybrid(RowWorkspaceSnapshot),
}

impl HibernatedBuffers {
    pub(super) fn restore<B: Backend>(
        &self,
        backend: &mut B,
        weights: &ModelWeights<B>,
        staging: &HostStaging,
    ) -> Result<SessionBuffers<B>, RuntimeError> {
        match (self, &weights.layers) {
            (Self::Dense(snapshot), LayerSet::Dense(_)) => snapshot
                .restore(backend)
                .map(SessionBuffers::Dense)
                .map_err(Into::into),
            (Self::Hybrid(snapshot), LayerSet::Hybrid { .. }) => {
                RowWorkspace::from_snapshot(backend, weights, staging, snapshot)
                    .map(Box::new)
                    .map(SessionBuffers::Hybrid)
                    .map_err(Into::into)
            }
            _ => Err(RuntimeError::SessionModelMismatch),
        }
    }

    pub(super) fn restore_metadata_bytes<B: Backend>(&self) -> Result<u64, RuntimeError> {
        match self {
            Self::Dense(_) => {
                checked_capacity_bytes::<B::Buffer>(HibernatedActivations::BUFFER_COUNT)
            }
            Self::Hybrid(snapshot) => snapshot.restore_metadata_bytes::<B>().map_err(Into::into),
        }
    }

    pub(super) fn payload_bytes<B: Backend>(
        &self,
        config: &ModelConfig,
    ) -> Result<u64, RuntimeError> {
        match self {
            Self::Dense(_) => Activations::<B>::bytes(config),
            Self::Hybrid(snapshot) => snapshot.payload_bytes().map_err(Into::into),
        }
    }
}

#[derive(Debug)]
pub(super) enum HibernatedSequenceState {
    Dense(KvSnapshot),
    Hybrid(HybridSnapshot),
}

impl HibernatedSequenceState {
    pub(super) fn capture<B: Backend>(
        backend: &mut B,
        source: &SequenceState<B>,
    ) -> Result<Self, RuntimeError> {
        match source {
            SequenceState::Dense(state) => {
                state.snapshot(backend).map(Self::Dense).map_err(Into::into)
            }
            SequenceState::Hybrid(state) => state
                .snapshot(backend)
                .map(Self::Hybrid)
                .map_err(Into::into),
        }
    }

    pub(super) fn restore<B: Backend>(
        &self,
        backend: &mut B,
        weights: &ModelWeights<B>,
        staging: &HostStaging,
        context_limit: usize,
    ) -> Result<SequenceState<B>, RuntimeError> {
        match (self, &weights.layers) {
            (Self::Dense(snapshot), LayerSet::Dense(_)) => KvState::restore(backend, snapshot)
                .map(SequenceState::Dense)
                .map_err(Into::into),
            (Self::Hybrid(snapshot), LayerSet::Hybrid { config, .. }) => {
                let shape = snapshot_shape(config.attention_shape()?, snapshot.attention_shape())?;
                HybridSequence::from_snapshot(
                    backend,
                    snapshot,
                    config.slots(),
                    shape,
                    context_limit.min(shape.max_context()),
                    config.recurrent_shape()?,
                    snapshot.dtype(),
                    staging.clone(),
                )
                .map(SequenceState::Hybrid)
                .map_err(Into::into)
            }
            _ => Err(RuntimeError::SessionModelMismatch),
        }
    }

    pub(super) fn payload_bytes<B: Backend>(&self) -> Result<u64, BackendError> {
        match self {
            Self::Dense(snapshot) => KvState::<B>::snapshot_bytes(snapshot),
            Self::Hybrid(snapshot) => Ok(snapshot.payload_bytes()),
        }
    }

    pub(super) fn external_restore_metadata_bytes<B: Backend>(&self) -> Result<u64, BackendError> {
        match self {
            Self::Dense(snapshot) => snapshot.restore_container_bytes::<B>(),
            Self::Hybrid(_) => Ok(0),
        }
    }
}

fn snapshot_shape(
    model: AttentionShape,
    snapshot: AttentionShape,
) -> Result<AttentionShape, RuntimeError> {
    if snapshot.max_context() > model.max_context() {
        return Err(RuntimeError::ContextCapacity {
            requested: snapshot.max_context(),
            capacity: model.max_context(),
        });
    }
    AttentionShape::new(
        model.n_head(),
        model.n_head_kv(),
        model.head_dim(),
        snapshot.max_context(),
    )
    .map_err(Into::into)
}
