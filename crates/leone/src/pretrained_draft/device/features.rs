use super::memory::DraftPolicy;
use super::weights::{AttentionWeights, DeviceWeights};
use super::{allocate_f32, elements, sum, DeviceDraftError, DraftFeatureIdentity};
use crate::backend::{DraftExecutionPlan, DraftKvRange, DraftKvSpan, DraftRotaryBatch, F32RowCopy};
use crate::pretrained_draft::{DraftConfig, DraftError};
use crate::{Backend, HostStaging, MemoryAllocation, MemoryClass, VectorShape};

#[cfg(test)]
mod test_support;

#[derive(Debug)]
pub(crate) struct FeatureKv<T> {
    pub keys: T,
    pub values: T,
}

/// Owns projected feature KV before the sequence owner selects a visible prefix.
///
/// Physical storage retains every candidate row. Completion belongs to the target block.
#[derive(Debug)]
pub struct FeatureRows<T> {
    layers: Vec<FeatureKv<T>>,
    start: usize,
    rows: usize,
    identity: DraftFeatureIdentity,
    _scratch: [T; 4],
    _metadata: MemoryAllocation,
}

impl<T> FeatureRows<T> {
    #[cfg(any(test, feature = "draft-fixtures"))]
    /// Borrows queued normalized projected features without synchronizing or copying.
    pub fn diagnostic_projected_context(&self) -> &T {
        &self._scratch[2]
    }
    pub const fn start(&self) -> usize {
        self.start
    }

    pub const fn rows(&self) -> usize {
        self.rows
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub const fn identity(&self) -> DraftFeatureIdentity {
        self.identity
    }

    /// Borrows one nonempty prefix without exposing the rejected suffix.
    pub fn layer_prefix(
        &self,
        layer: usize,
        rows: usize,
    ) -> Result<DraftKvSpan<'_, T>, DeviceDraftError> {
        let values = self.layers.get(layer).ok_or(DeviceDraftError::Plan(
            "feature prefix layer is outside the draft",
        ))?;
        let range = DraftKvRange::new(self.start, rows, 0, self.rows)?;
        Ok(DraftKvSpan::new(&values.keys, &values.values, range))
    }
}

/// Holds candidate target-feature rows without a sequence identity or commit method.
#[derive(Debug)]
pub struct FeatureBatch<T> {
    pub(crate) raw: T,
    projected: T,
    pub(crate) normalized: T,
    key_scratch: T,
    pub(crate) layers: Vec<FeatureKv<T>>,
    captured: Vec<bool>,
    start: usize,
    rows: usize,
    identity: DraftFeatureIdentity,
    projection_queued: bool,
    _metadata: MemoryAllocation,
}

pub(super) struct FeatureBatchSpec {
    pub start: usize,
    pub rows: usize,
    pub identity: DraftFeatureIdentity,
}

impl<T> FeatureBatch<T> {
    pub(super) fn new<B: Backend<Buffer = T>>(
        backend: &mut B,
        config: &DraftConfig,
        policy: DraftPolicy,
        spec: FeatureBatchSpec,
        plan: &DraftExecutionPlan<T>,
        staging: &HostStaging,
    ) -> Result<Self, DeviceDraftError> {
        plan.validate_rows(spec.rows)?;
        let end = sum(&[spec.start, spec.rows])?;
        if spec.rows == 0
            || spec.rows > policy.candidate_rows()
            || end > policy.context().get().min(plan.spec().max_position())
        {
            return Err(DeviceDraftError::Plan(
                "feature batch exceeds the prepared context",
            ));
        }
        Self::allocate(backend, config, spec, staging)
    }

    fn allocate<B: Backend<Buffer = T>>(
        backend: &mut B,
        config: &DraftConfig,
        spec: FeatureBatchSpec,
        staging: &HostStaging,
    ) -> Result<Self, DeviceDraftError> {
        let dims = config.dimensions();
        let rows = spec.rows;
        let allocated = allocate_layers(backend, config, rows, staging)?;
        let raw = allocate_f32(
            backend,
            &[rows, dims.hidden, config.feature_layers().len()],
            MemoryClass::Activation,
        )?;
        let projected = allocate_f32(backend, &[rows, dims.hidden], MemoryClass::Activation)?;
        let normalized = allocate_f32(backend, &[rows, dims.hidden], MemoryClass::Activation)?;
        let key_scratch = allocate_f32(
            backend,
            &[rows, dims.kv_heads, dims.head_dim],
            MemoryClass::Activation,
        )?;
        Ok(Self {
            raw,
            projected,
            normalized,
            key_scratch,
            layers: allocated.layers,
            captured: allocated.captured,
            start: spec.start,
            rows,
            identity: spec.identity,
            projection_queued: false,
            _metadata: allocated.metadata,
        })
    }

    /// Copies one selected post-residual target layer into the row's feature slots.
    pub(super) fn capture<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        config: &DraftConfig,
        layer: usize,
        output: &T,
    ) -> Result<(), DeviceDraftError> {
        backend.validate_buffer_owner(&self.raw)?;
        backend.validate_buffer_owner(output)?;
        let slot = config
            .feature_layers()
            .iter()
            .position(|&id| id == layer)
            .ok_or(DeviceDraftError::Plan(
                "target layer is not selected by the draft",
            ))?;
        if self.captured.len() != config.feature_layers().len() {
            return Err(DeviceDraftError::Plan(
                "target feature capture has the wrong layer count",
            ));
        }
        if self.captured[slot] {
            return Err(DeviceDraftError::Plan(
                "target layer features were already captured",
            ));
        }
        let hidden = config.dimensions().hidden;
        let copy = F32RowCopy::new(
            self.rows,
            hidden,
            0,
            hidden,
            slot * hidden,
            config.feature_layers().len() * hidden,
        )?;
        backend.copy_f32_rows(output, &mut self.raw, copy)?;
        self.captured[slot] = true;
        Ok(())
    }

    /// Projects complete target features into per-layer candidate KV on the backend.
    pub(super) fn project<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        config: &DraftConfig,
        weights: &DeviceWeights<T>,
        plan: &DraftExecutionPlan<T>,
    ) -> Result<(), DeviceDraftError> {
        self.projection_queued = false;
        if self.captured.iter().any(|captured| !captured) {
            return Err(DeviceDraftError::Plan(
                "target feature capture is incomplete",
            ));
        }
        if self.layers.len() != weights.layers.len()
            || self.layers.len() != config.dimensions().layers
        {
            return Err(DeviceDraftError::Plan(
                "feature KV does not cover every draft layer",
            ));
        }
        self.project_context(backend, config, weights, plan)?;
        for (layer, destination) in weights.layers.iter().zip(&mut self.layers) {
            project_kv(
                backend,
                config,
                plan,
                &layer.attention,
                FeatureProjection {
                    input: &self.normalized,
                    key_scratch: &mut self.key_scratch,
                    destination,
                    start: self.start,
                    rows: self.rows,
                },
            )?;
        }
        self.projection_queued = true;
        Ok(())
    }

    /// Moves queued projected KV into an immutable payload without copying buffers.
    pub(super) fn into_rows(self) -> Result<FeatureRows<T>, DeviceDraftError> {
        if !self.projection_queued {
            return Err(DeviceDraftError::Plan("feature projection was not queued"));
        }
        Ok(FeatureRows {
            layers: self.layers,
            start: self.start,
            rows: self.rows,
            identity: self.identity,
            // Queued projection may still read these buffers before the target block seals.
            _scratch: [self.raw, self.projected, self.normalized, self.key_scratch],
            _metadata: self._metadata,
        })
    }

    fn project_context<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        config: &DraftConfig,
        weights: &DeviceWeights<T>,
        plan: &DraftExecutionPlan<T>,
    ) -> Result<(), DeviceDraftError> {
        backend.dense_project(
            plan,
            &weights.feature_projection.buffer,
            &self.raw,
            &mut self.projected,
            weights.feature_projection.projection(self.rows)?,
        )?;
        backend.prefill_rms_norm(
            &self.projected,
            &weights.feature_norm,
            &mut self.normalized,
            VectorShape::new(self.rows, config.dimensions().hidden)?,
            config.epsilon,
        )?;
        Ok(())
    }

    pub fn start(&self) -> usize {
        self.start
    }
    pub fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn check_identity(
        &self,
        identity: DraftFeatureIdentity,
    ) -> Result<(), DeviceDraftError> {
        if self.identity != identity {
            return Err(DeviceDraftError::Pairing(
                "feature batch belongs to a different draft",
            ));
        }
        Ok(())
    }
}

struct AllocatedLayers<T> {
    layers: Vec<FeatureKv<T>>,
    captured: Vec<bool>,
    metadata: MemoryAllocation,
}

fn allocate_layers<B: Backend>(
    backend: &mut B,
    config: &DraftConfig,
    rows: usize,
    staging: &HostStaging,
) -> Result<AllocatedLayers<B::Buffer>, DeviceDraftError> {
    let dims = config.dimensions();
    let bytes = sum(&[
        elements(&[dims.layers, std::mem::size_of::<FeatureKv<B::Buffer>>()])?,
        config.feature_layers().len(),
    ])?;
    let reservation = staging.reserve(bytes as u64)?;
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(dims.layers)
        .map_err(|_| DraftError::Allocation)?;
    for _ in 0..dims.layers {
        layers.push(FeatureKv {
            keys: allocate_f32(
                backend,
                &[rows, dims.kv_heads, dims.head_dim],
                MemoryClass::KvCache,
            )?,
            values: allocate_f32(
                backend,
                &[rows, dims.kv_heads, dims.head_dim],
                MemoryClass::KvCache,
            )?,
        });
    }
    Ok(AllocatedLayers {
        layers,
        captured: vec![false; config.feature_layers().len()],
        metadata: reservation.commit()?,
    })
}

pub(super) struct FeatureProjection<'a, T> {
    pub input: &'a T,
    pub key_scratch: &'a mut T,
    pub destination: &'a mut FeatureKv<T>,
    pub start: usize,
    pub rows: usize,
}

pub(super) fn project_kv<B: Backend>(
    backend: &mut B,
    config: &DraftConfig,
    plan: &DraftExecutionPlan<B::Buffer>,
    weights: &AttentionWeights<B::Buffer>,
    output: FeatureProjection<'_, B::Buffer>,
) -> Result<(), DeviceDraftError> {
    let dims = config.dimensions();
    backend.dense_project(
        plan,
        &weights.key.buffer,
        output.input,
        output.key_scratch,
        weights.key.projection(output.rows)?,
    )?;
    backend.prefill_rms_norm(
        output.key_scratch,
        &weights.key_norm,
        &mut output.destination.keys,
        VectorShape::new(output.rows * dims.kv_heads, dims.head_dim)?,
        config.epsilon,
    )?;
    backend.draft_rope(
        &mut output.destination.keys,
        plan,
        DraftRotaryBatch::new(plan.spec(), output.rows, dims.kv_heads, output.start)?,
    )?;
    backend.dense_project(
        plan,
        &weights.value.buffer,
        output.input,
        &mut output.destination.values,
        weights.value.projection(output.rows)?,
    )?;
    Ok(())
}
