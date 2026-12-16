use super::*;
use leone::SampleRow;

/// Samples rows on CUDA with exact binary64 weights and sums.
///
/// Widths above 262144 return `Host` with token zero. No other condition returns `Host`.
/// Scratch grows on demand and remains owned by the backend. Graph capture is unsupported.
pub(super) fn sample_rows(
    backend: &mut CudaBackend,
    logits: Rows<'_, CudaBuffer>,
    rows: &[SampleRow<'_>],
    output: &mut CudaBuffer,
    output_offset: usize,
) -> Result<(), BackendError> {
    validate(logits, rows, output, output_offset)?;
    let input = logits.buffer().f32()?;
    let output = output.u32_mut()?;
    if backend.graph_capture_active {
        return Err(BackendError::operation(
            "sample rows",
            "sampler graph capture is unsupported",
        ));
    }
    backend.profile_launches(if logits.width() > 262144 { 1 } else { 5 });
    let scratch = prepare(
        &backend.context,
        &backend.stream,
        &mut backend.sampler_scratch,
        logits.width(),
        rows,
    )?;
    crate::cuda::sampler::sample_rows(&backend.stream, input, output, output_offset, scratch, None)
        .map_err(|error| cuda_error("sample rows", error))
}

fn prepare<'a>(
    context: &Context,
    stream: &Stream,
    slot: &'a mut Option<crate::cuda::sampler::Scratch>,
    width: usize,
    rows: &[SampleRow<'_>],
) -> Result<&'a mut crate::cuda::sampler::Scratch, BackendError> {
    if slot.is_none() {
        *slot = Some(
            crate::cuda::sampler::Scratch::new(context, width, rows.len())
                .map_err(|error| cuda_error("allocate sample scratch", error))?,
        );
    }
    let scratch = slot.as_mut().expect("allocated sample scratch");
    scratch
        .prepare(context, stream, width, rows)
        .map_err(|error| cuda_error("prepare sample scratch", error))?;
    Ok(scratch)
}

fn validate(
    logits: Rows<'_, CudaBuffer>,
    rows: &[SampleRow<'_>],
    output: &CudaBuffer,
    output_offset: usize,
) -> Result<(), BackendError> {
    leone::backend::fallback::validate_sample_rows(logits, rows, output_offset)?;
    let input = logits.buffer().f32()?;
    let output = output.u32()?;
    capacity("sample logits", logits.elements(), input.len())?;
    let words = rows
        .len()
        .checked_mul(2)
        .ok_or(BackendError::SizeOverflow {
            field: "sample output words",
        })?;
    let end = output_offset
        .checked_add(words)
        .ok_or(BackendError::SizeOverflow {
            field: "sample output words",
        })?;
    capacity("sample output", end, output.len())?;
    Ok(())
}

fn capacity(name: &'static str, expected: usize, actual: usize) -> Result<(), BackendError> {
    if actual < expected {
        return Err(BackendError::SizeMismatch {
            name,
            expected,
            actual,
        });
    }
    Ok(())
}
