use super::*;

impl<T> FeatureRows<T> {
    pub(crate) fn from_test_buffers<B: Backend<Buffer = T>>(
        backend: &mut B,
        layers: Vec<(T, T)>,
        start: usize,
        rows: usize,
        identity: DraftFeatureIdentity,
        staging: &HostStaging,
    ) -> Result<Self, DeviceDraftError> {
        DraftKvRange::new(start, rows, 0, rows)?;
        for (keys, values) in &layers {
            backend.validate_buffer_owner(keys)?;
            backend.validate_buffer_owner(values)?;
        }
        let metadata = staging
            .allocate(elements(&[layers.len(), std::mem::size_of::<FeatureKv<T>>()])? as u64)?;
        let scratch = scratch(backend)?;
        Ok(Self {
            layers: layers
                .into_iter()
                .map(|(keys, values)| FeatureKv { keys, values })
                .collect(),
            start,
            rows,
            identity,
            _scratch: scratch,
            _metadata: metadata,
        })
    }
}

fn scratch<B: Backend>(backend: &mut B) -> Result<[B::Buffer; 4], DeviceDraftError> {
    Ok([
        allocate_f32(backend, &[1], MemoryClass::Activation)?,
        allocate_f32(backend, &[1], MemoryClass::Activation)?,
        allocate_f32(backend, &[1], MemoryClass::Activation)?,
        allocate_f32(backend, &[1], MemoryClass::Activation)?,
    ])
}
