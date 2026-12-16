use super::*;

#[derive(Debug)]
pub(super) struct ProfileOperation {
    pub(super) class: DecodeOp,
    pub(super) gemvs: [Option<QuantMatrix>; 3],
}

#[derive(Debug)]
pub(super) struct CudaDecodeProfiler {
    pub(super) events: Vec<Event>,
    pub(super) operations: Vec<ProfileOperation>,
    pub(super) kernel_launches: usize,
    pub(super) h2d_copies: usize,
    pub(super) ring_copies_at_start: usize,
    pub(super) d2h_copies: usize,
    pub(super) stream_synchronizations: usize,
}

pub(super) struct DecodeProfileCollections {
    pub(super) gpu_duration_by_op: BTreeMap<DecodeOp, Duration>,
    pub(super) gemv_by_shape: BTreeMap<QuantMatrix, GemvProfile>,
}

pub(super) fn finish_decode_profile(
    stream: &Stream,
    profiler: &mut CudaDecodeProfiler,
    operation_count: usize,
) -> Result<(), BackendError> {
    if operation_count == 0 {
        return Ok(());
    }
    let end = profiler.events.get_mut(operation_count).ok_or_else(|| {
        BackendError::operation("finish decode profile", "final event is missing")
    })?;
    end.record(stream)
        .map_err(|error| cuda_error("record final decode profile event", error))?;
    end.synchronize()
        .map_err(|error| cuda_error("wait for decode profile", error))
}

pub(super) fn collect_decode_profile(
    profiler: &CudaDecodeProfiler,
) -> Result<DecodeProfileCollections, BackendError> {
    let mut gpu_duration_by_op = BTreeMap::new();
    let mut gemv_by_shape = BTreeMap::new();
    for (index, operation) in profiler.operations.iter().enumerate() {
        let duration = decode_operation_duration(profiler, index)?;
        *gpu_duration_by_op.entry(operation.class).or_default() += duration;
        collect_operation_gemvs(operation, duration, &mut gemv_by_shape)?;
    }
    Ok(DecodeProfileCollections {
        gpu_duration_by_op,
        gemv_by_shape,
    })
}

fn decode_operation_duration(
    profiler: &CudaDecodeProfiler,
    index: usize,
) -> Result<Duration, BackendError> {
    let milliseconds = Event::elapsed_ms(&profiler.events[index], &profiler.events[index + 1])
        .map_err(|error| cuda_error("measure decode profile event", error))?;
    Ok(Duration::from_secs_f64(f64::from(milliseconds) / 1_000.0))
}

fn collect_operation_gemvs(
    operation: &ProfileOperation,
    duration: Duration,
    gemv_by_shape: &mut BTreeMap<QuantMatrix, GemvProfile>,
) -> Result<(), BackendError> {
    let total_bytes = operation
        .gemvs
        .iter()
        .flatten()
        .try_fold(0_u64, |total, shape| {
            u64::try_from(shape.layout()?.bytes())
                .ok()
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or(BackendError::SizeOverflow {
                    field: "profiled GEMV bytes",
                })
        })?;
    for shape in operation.gemvs.iter().flatten() {
        let shape_bytes =
            u64::try_from(shape.layout()?.bytes()).map_err(|_| BackendError::SizeOverflow {
                field: "profiled GEMV bytes",
            })?;
        let share = if total_bytes == 0 {
            Duration::ZERO
        } else {
            duration.mul_f64(shape_bytes as f64 / total_bytes as f64)
        };
        let entry = gemv_by_shape.entry(*shape).or_insert(GemvProfile {
            calls: 0,
            gpu_duration: Duration::ZERO,
        });
        entry.calls += 1;
        entry.gpu_duration += share;
    }
    Ok(())
}

impl CudaBackend {
    pub(super) fn profile_launches(&mut self, launches: usize) {
        if let Some(profiler) = &mut self.decode_profiler {
            profiler.kernel_launches += launches;
        }
    }

    pub(super) fn profile_gemv(&mut self, shape: QuantMatrix) -> Result<(), BackendError> {
        if let Some(profiler) = &mut self.decode_profiler {
            let operation = profiler.operations.last_mut().ok_or_else(|| {
                BackendError::operation("profile GEMV", "missing operation boundary")
            })?;
            let slot = operation
                .gemvs
                .iter_mut()
                .find(|slot| slot.is_none())
                .ok_or_else(|| BackendError::operation("profile GEMV", "too many matrices"))?;
            *slot = Some(shape);
        }
        Ok(())
    }
}
