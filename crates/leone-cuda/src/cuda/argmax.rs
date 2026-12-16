use super::*;

/// Device scratch for a two-stage deterministic argmax.
#[derive(Debug)]
pub struct ArgmaxScratch {
    partial_values: DeviceBuffer<f32>,
    partial_indices: DeviceBuffer<u32>,
    elements: usize,
    pub(crate) rows: usize,
}

impl ArgmaxScratch {
    pub(crate) fn graph_owners(&self) -> [DeviceAllocationKeepalive; 2] {
        [
            self.partial_values.keepalive(),
            self.partial_indices.keepalive(),
        ]
    }

    /// Allocates one partial pair per 1,024 input values.
    pub fn new(context: &Context, elements: usize) -> Result<Self> {
        Self::new_rows(context, elements, 1)
    }

    pub(crate) fn new_rows(context: &Context, elements: usize, rows: usize) -> Result<Self> {
        validate_argmax_rows(rows)?;
        let blocks = checked_product(argmax_blocks(elements)?, rows, "argmax row partials")?;
        Ok(Self {
            partial_values: context.alloc_class(blocks, MemoryClass::BackendScratch)?,
            partial_indices: context.alloc_class(blocks, MemoryClass::BackendScratch)?,
            elements,
            rows,
        })
    }
}

/// Writes the lowest index with the largest finite value.
///
/// A row without finite values writes `u32::MAX`.
pub fn argmax(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<u32>,
    scratch: &mut ArgmaxScratch,
) -> Result<()> {
    exact_len("argmax scratch elements", input.len(), scratch.elements)?;
    exact_len("argmax output", 1, output.len())?;
    argmax_rows(
        stream,
        input,
        output,
        0,
        scratch,
        VectorShape::new(1, input.len())?,
    )
}

pub(crate) fn argmax_rows(
    stream: &Stream,
    input: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<u32>,
    output_offset: usize,
    scratch: &mut ArgmaxScratch,
    shape: VectorShape,
) -> Result<()> {
    validate_argmax_rows(shape.rows())?;
    exact_len("argmax scratch elements", shape.columns(), scratch.elements)?;
    capacity("argmax scratch rows", shape.rows(), scratch.rows)?;
    capacity("argmax input", shape.elements(), input.len())?;
    let output_end = output_offset
        .checked_add(shape.rows())
        .ok_or(Error::SizeOverflow {
            field: "argmax output range",
        })?;
    capacity("argmax output", output_end, output.len())?;
    same_devices(
        stream.device,
        &[
            input.device,
            output.device,
            scratch.partial_values.device,
            scratch.partial_indices.device,
        ],
    )?;
    activate_device(stream.device)?;
    // SAFETY: Input, output, and partials cover every checked row on the stream device.
    check(
        unsafe {
            ffi::ie_launch_argmax(
                input.const_ptr(),
                shape.columns(),
                shape.rows(),
                output.mut_ptr(),
                output_offset,
                scratch.partial_values.mut_ptr(),
                scratch.partial_indices.mut_ptr(),
                stream.raw(),
            )
        },
        "launch argmax",
    )
}

fn validate_argmax_rows(rows: usize) -> Result<()> {
    if rows == 0 || rows > 65535 {
        return Err(Error::TooLarge {
            field: "argmax rows",
            value: rows,
            maximum: 65535,
        });
    }
    Ok(())
}
