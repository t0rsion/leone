use super::weights::SelectorWeights;
use super::{elements, sum, DeviceDraftError};
use crate::backend::{
    ConditionalSelectorInputs, ConditionalSelectorOutputs, DenseMatrix, DenseProjection,
    DraftExecutionPlan, SelectorShape, SelectorStep,
};
use crate::pretrained_draft::{DraftArchitecture, DraftConfig};
use crate::{Backend, BufferLayout, MemoryClass};

/// Borrows one conditional proposal row from admitted block buffers.
///
/// Buffers contain every block row, including unused anchor row zero.
/// The selected support starts at `element_offset()` and has `shape().top_k()` entries.
/// The caller retains the probability law its sampler actually uses.
#[derive(Debug)]
pub struct DraftSelectorRow<'a, T> {
    ids: &'a T,
    scores: &'a T,
    probabilities: &'a T,
    shape: SelectorShape,
    row: usize,
}

impl<T> DraftSelectorRow<'_, T> {
    pub fn support_ids(&self) -> &T {
        self.ids
    }

    pub fn scores(&self) -> &T {
        self.scores
    }

    pub fn probabilities(&self) -> &T {
        self.probabilities
    }

    pub const fn shape(&self) -> SelectorShape {
        self.shape
    }

    pub const fn row(&self) -> usize {
        self.row
    }

    pub const fn element_offset(&self) -> usize {
        self.row * self.shape.top_k()
    }
}

#[derive(Debug)]
pub(super) struct SelectorScratch<T> {
    projected: T,
    ids: T,
    unary: T,
    scores: T,
    probabilities: T,
    predecessor: T,
    shape: SelectorShape,
    projection: DenseProjection,
    prepared: bool,
}

impl<T> SelectorScratch<T> {
    pub(super) fn new<B: Backend<Buffer = T>>(
        backend: &mut B,
        config: &DraftConfig,
        rows: usize,
        plan: &DraftExecutionPlan<T>,
    ) -> Result<Self, DeviceDraftError> {
        if !backend.dflash2_primitives_supported() {
            return Err(DeviceDraftError::Plan(
                "backend lacks DFlash2 convolution and selector operations",
            ));
        }
        let shape = shape(config, rows)?;
        plan.validate_rows(rows)?;
        let projection = DenseProjection::new(
            DenseMatrix::bf16(shape.rank(), config.dimensions().hidden)?,
            rows,
        )?;
        Self::allocate(backend, shape, projection)
    }

    fn allocate<B: Backend<Buffer = T>>(
        backend: &mut B,
        shape: SelectorShape,
        projection: DenseProjection,
    ) -> Result<Self, DeviceDraftError> {
        let mut allocate = |layout| backend.allocate_classified(layout, MemoryClass::Activation);
        Ok(Self {
            projected: allocate(shape.projected_layout())?,
            ids: allocate(shape.ids_layout())?,
            unary: allocate(shape.sparse_layout())?,
            scores: allocate(shape.sparse_layout())?,
            probabilities: allocate(shape.sparse_layout())?,
            predecessor: allocate(BufferLayout::u32(1)?)?,
            shape,
            projection,
            prepared: false,
        })
    }

    pub(super) fn invalidate(&mut self) {
        self.prepared = false;
    }

    pub(super) fn prepare<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        weights: &SelectorWeights<T>,
        plan: &DraftExecutionPlan<T>,
        hidden: &T,
        logits: &T,
    ) -> Result<(), DeviceDraftError> {
        self.invalidate();
        self.validate_weights(weights)?;
        backend.dense_project(
            plan,
            &weights.projection.buffer,
            hidden,
            &mut self.projected,
            self.projection,
        )?;
        backend.selector_top_k(plan, logits, &mut self.ids, &mut self.unary, self.shape)?;
        self.prepared = true;
        Ok(())
    }

    pub(super) fn step<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        weights: &SelectorWeights<T>,
        plan: &DraftExecutionPlan<T>,
        row: usize,
        predecessor: u32,
        temperature: f32,
    ) -> Result<DraftSelectorRow<'_, T>, DeviceDraftError> {
        self.validate_weights(weights)?;
        let step = self.checked_step(row, predecessor, temperature)?;
        backend.write_u32(&mut self.predecessor, &[predecessor])?;
        backend.conditional_selector(
            plan,
            ConditionalSelectorInputs {
                projected_hidden: &self.projected,
                support_ids: &self.ids,
                unary_scores: &self.unary,
                predecessor: &self.predecessor,
                predecessor_codebook: &weights.predecessor.buffer,
                successor_codebook: &weights.successor.buffer,
            },
            ConditionalSelectorOutputs {
                scores: &mut self.scores,
                probabilities: &mut self.probabilities,
            },
            step,
        )?;
        Ok(DraftSelectorRow {
            ids: &self.ids,
            scores: &self.scores,
            probabilities: &self.probabilities,
            shape: self.shape,
            row,
        })
    }

    fn checked_step(
        &self,
        row: usize,
        predecessor: u32,
        temperature: f32,
    ) -> Result<SelectorStep, DeviceDraftError> {
        if !self.prepared {
            return Err(DeviceDraftError::Plan("selector support is not prepared"));
        }
        if row == 0 || predecessor as usize >= self.shape.vocabulary() {
            return Err(DeviceDraftError::Plan(
                "selector requires a mask row and an in-vocabulary predecessor",
            ));
        }
        Ok(SelectorStep::new(self.shape, row, temperature)?)
    }

    fn validate_weights(&self, weights: &SelectorWeights<T>) -> Result<(), DeviceDraftError> {
        if weights.projection.shape != self.projection.matrix() {
            return Err(DeviceDraftError::Plan(
                "selector projection differs from the admitted shape",
            ));
        }
        for matrix in [&weights.predecessor, &weights.successor] {
            if matrix.shape.rows() != self.shape.vocabulary()
                || matrix.shape.columns() != self.shape.rank()
            {
                return Err(DeviceDraftError::Plan(
                    "selector codebook differs from the admitted shape",
                ));
            }
        }
        Ok(())
    }
}

pub(super) fn scratch_bytes(config: &DraftConfig, rows: usize) -> Result<usize, DeviceDraftError> {
    if config.architecture() == DraftArchitecture::DFlash {
        return Ok(0);
    }
    let shape = shape(config, rows)?;
    sum(&[
        shape.projected_layout().bytes(),
        shape.ids_layout().bytes(),
        elements(&[3, shape.sparse_layout().bytes()])?,
        BufferLayout::u32(1)?.bytes(),
    ])
}

fn shape(config: &DraftConfig, rows: usize) -> Result<SelectorShape, DeviceDraftError> {
    let DraftArchitecture::DFlash2(second) = config.architecture() else {
        return Err(DeviceDraftError::Plan("selector requires DFlash2 weights"));
    };
    if rows > config.block_size().get() {
        return Err(DeviceDraftError::Plan(
            "selector exceeds the checkpoint block",
        ));
    }
    Ok(SelectorShape::new(
        rows,
        config.dimensions().vocabulary,
        second.selector_rank,
        second.selector_top_k,
    )?)
}
