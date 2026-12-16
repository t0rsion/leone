use super::{DraftPreparation, PreparedDraft};
use crate::pretrained_draft::device::{sum, DeviceDraftError, DraftMemoryPlan, TargetBinding};
use crate::{Backend, HostStaging, MemoryCapacity, MemoryTopology, MemoryTrackerRoot};

#[cfg(test)]
mod tests;

pub(super) fn check<B: Backend>(
    backend: &mut B,
    binding: &TargetBinding<'_, B>,
    preparation: DraftPreparation,
    staging: &HostStaging,
) -> Result<(), DeviceDraftError> {
    let memory = DraftMemoryPlan::new(&binding.config, preparation.policy)?;
    let device = device_bytes(backend, binding, preparation, memory)?;
    let host = host_bytes::<B>(binding, preparation, memory)?;
    backend
        .memory_accounting()
        .check_additional(device as u64)?;
    staging.snapshot().check_additional(host as u64)?;
    roots(
        backend.memory_topology(),
        &backend.memory_tracker_root(),
        &staging.root(),
        device,
        host,
    )?;
    capacity(backend.memory_capacity()?, device as u64)
}

fn roots(
    topology: MemoryTopology,
    device_root: &MemoryTrackerRoot,
    host_root: &MemoryTrackerRoot,
    device: usize,
    host: usize,
) -> Result<(), DeviceDraftError> {
    let shared = device_root.same_root(host_root);
    match (topology, shared) {
        (MemoryTopology::Unified, true) => {
            device_root
                .snapshot()
                .check_additional(sum(&[device, host])? as u64)?;
        }
        (MemoryTopology::Discrete, false) => {
            device_root.snapshot().check_additional(device as u64)?;
            host_root.snapshot().check_additional(host as u64)?;
        }
        _ => {
            return Err(DeviceDraftError::Plan(
                "host and backend roots do not match memory topology",
            ))
        }
    }
    Ok(())
}

fn device_bytes<B: Backend>(
    backend: &B,
    binding: &TargetBinding<'_, B>,
    preparation: DraftPreparation,
    memory: DraftMemoryPlan,
) -> Result<usize, DeviceDraftError> {
    let workspace = (1..=preparation.policy.block_rows().get()).try_fold(0, |total, rows| {
        sum(&[
            total,
            backend.gemm_rows_scratch_bytes(binding.output.shape, rows)?,
        ])
    })?;
    sum(&[
        memory.resident_bytes()?,
        workspace,
        preparation.additional_device_bytes,
    ])
}

fn host_bytes<B: Backend>(
    binding: &TargetBinding<'_, B>,
    preparation: DraftPreparation,
    memory: DraftMemoryPlan,
) -> Result<usize, DeviceDraftError> {
    sum(&[
        memory
            .host_load_peak::<B::Buffer>(&binding.config, preparation.limits.header_bytes.get())?,
        preparation.additional_host_bytes,
        std::mem::size_of::<PreparedDraft<B>>(),
    ])
}

fn capacity(capacity: MemoryCapacity, required: u64) -> Result<(), DeviceDraftError> {
    if let MemoryCapacity::Limited {
        available_bytes, ..
    } = capacity
    {
        if required > available_bytes {
            return Err(DeviceDraftError::Capacity {
                required,
                available: available_bytes,
            });
        }
    }
    Ok(())
}
