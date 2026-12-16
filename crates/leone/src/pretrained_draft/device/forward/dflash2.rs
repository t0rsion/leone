use super::super::weights::ConvolutionWeights;
use super::super::{sum, DeviceDraftError};
use crate::backend::{DraftConvPhase, DraftExecutionPlan, GroupedConvInputs, GroupedConvShape};
use crate::pretrained_draft::{DraftArchitecture, DraftConfig};
use crate::{Backend, MemoryClass};

#[derive(Debug)]
pub(super) struct ConvolutionScratch<T> {
    dynamic: T,
    output: T,
    shape: GroupedConvShape,
}

impl<T> ConvolutionScratch<T> {
    pub(super) fn new<B: Backend<Buffer = T>>(
        backend: &mut B,
        config: &DraftConfig,
        rows: usize,
    ) -> Result<Option<Self>, DeviceDraftError> {
        let Some(shape) = shape(config, rows)? else {
            return Ok(None);
        };
        if !backend.dflash2_primitives_supported() {
            return Err(DeviceDraftError::Plan(
                "backend lacks DFlash2 convolution and selector operations",
            ));
        }
        Ok(Some(Self {
            dynamic: backend
                .allocate_classified(shape.dynamic_layout(), MemoryClass::Activation)?,
            output: backend
                .allocate_classified(shape.activation_layout(), MemoryClass::Activation)?,
            shape,
        }))
    }

    fn apply<B: Backend<Buffer = T>>(
        &mut self,
        backend: &mut B,
        plan: &DraftExecutionPlan<T>,
        weights: &ConvolutionWeights<T>,
        values: &mut T,
        phase: DraftConvPhase,
    ) -> Result<(), DeviceDraftError> {
        if phase == DraftConvPhase::Prepare {
            backend.dense_project(
                plan,
                &weights.projection.buffer,
                values,
                &mut self.dynamic,
                weights.projection.projection(self.shape.rows())?,
            )?;
        }
        backend.grouped_dynamic_convolution(
            plan,
            GroupedConvInputs {
                input: values,
                dynamic: &self.dynamic,
                base: &weights.base,
            },
            &mut self.output,
            self.shape,
            phase,
        )?;
        std::mem::swap(values, &mut self.output);
        Ok(())
    }
}

pub(super) fn convolve<B: Backend>(
    backend: &mut B,
    plan: &DraftExecutionPlan<B::Buffer>,
    scratch: &mut Option<ConvolutionScratch<B::Buffer>>,
    weights: Option<&ConvolutionWeights<B::Buffer>>,
    values: &mut B::Buffer,
    phase: DraftConvPhase,
) -> Result<(), DeviceDraftError> {
    match (scratch, weights) {
        (Some(scratch), Some(weights)) => scratch.apply(backend, plan, weights, values, phase),
        (None, None) => Ok(()),
        _ => Err(DeviceDraftError::Plan(
            "convolution weights differ from the admitted block architecture",
        )),
    }
}

pub(in crate::pretrained_draft::device) fn scratch_bytes(
    config: &DraftConfig,
    rows: usize,
) -> Result<usize, DeviceDraftError> {
    let Some(shape) = shape(config, rows)? else {
        return Ok(0);
    };
    sum(&[
        shape.dynamic_layout().bytes(),
        shape.activation_layout().bytes(),
    ])
}

fn shape(config: &DraftConfig, rows: usize) -> Result<Option<GroupedConvShape>, DeviceDraftError> {
    let DraftArchitecture::DFlash2(second) = config.architecture() else {
        return Ok(None);
    };
    Ok(Some(GroupedConvShape::new(
        rows,
        config.dimensions().hidden,
        second.kernel,
        second.group,
    )?))
}
