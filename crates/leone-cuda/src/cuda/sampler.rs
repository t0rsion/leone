//! Launches exact sampling with persistent scratch and inline policies.
//!
//! Widths above 262144 return `Host`. At most eight rows and 32 stages travel in
//! kernel parameters. Larger configurations use one reusable device upload.
//! Scratch grows on demand. Graph capture is unsupported.

use super::{activate_device, check, checked_product, same_devices, Context, DeviceBuffer, Stream};
use crate::{ffi, Error, Result};
use leone::backend::MemoryClass;
use leone::{SampleRow, Temperature, Truncation};

const INLINE_ROWS: usize = 8;
const INLINE_STAGES: usize = 32;
const ROW_WORDS: usize = 2085;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Policy {
    temperature: f64,
    uniform: f64,
    offset: usize,
    stages: usize,
}
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stage {
    kind: f64,
    value: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Configuration {
    rows: [Policy; INLINE_ROWS],
    stages: [Stage; INLINE_STAGES],
    external_rows: *const Policy,
    external_stages: *const Stage,
}

impl Default for Configuration {
    fn default() -> Self {
        Self {
            rows: [Policy::default(); INLINE_ROWS],
            stages: [Stage::default(); INLINE_STAGES],
            external_rows: std::ptr::null(),
            external_stages: std::ptr::null(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct Scratch {
    configuration: Configuration,
    external: Option<DeviceBuffer<f64>>,
    host: Vec<f64>,
    weights: DeviceBuffer<f64>,
    keys: DeviceBuffer<f64>,
    statistics: DeviceBuffer<f64>,
    width: usize,
    rows: usize,
    stride: usize,
}

impl Scratch {
    pub(crate) fn new(context: &Context, width: usize, rows: usize) -> Result<Self> {
        let active = width.min(262144);
        let stride = active.next_power_of_two();
        Ok(Self {
            configuration: Configuration::default(),
            external: None,
            host: Vec::new(),
            weights: allocate(context, active * 2, rows)?,
            keys: allocate(context, stride * 2, rows)?,
            statistics: allocate(context, ROW_WORDS, rows)?,
            width,
            rows,
            stride,
        })
    }

    pub(crate) fn prepare(
        &mut self,
        context: &Context,
        stream: &Stream,
        width: usize,
        rows: &[SampleRow<'_>],
    ) -> Result<()> {
        let active = width.min(262144);
        let stride = active.next_power_of_two();
        grow(context, &mut self.weights, active * 2, rows.len())?;
        grow(context, &mut self.keys, stride * 2, rows.len())?;
        grow(context, &mut self.statistics, ROW_WORDS, rows.len())?;
        self.width = width;
        self.rows = rows.len();
        self.stride = stride;
        match inline_configuration(rows) {
            Some(config) => self.configuration = config,
            None => self.upload(context, stream, rows)?,
        }
        Ok(())
    }

    fn upload(&mut self, context: &Context, stream: &Stream, rows: &[SampleRow<'_>]) -> Result<()> {
        encode(rows, &mut self.host);
        let words = self.host.len();
        if self
            .external
            .as_ref()
            .is_none_or(|buffer| buffer.len() < words)
        {
            self.external = Some(allocate(context, words, 1)?);
        }
        let buffer = self
            .external
            .as_mut()
            .expect("allocated sampler configuration");
        self.host.resize(buffer.len(), 0.0);
        // The previous call may still read the reusable external configuration.
        stream.synchronize()?;
        buffer.copy_from(&self.host)?;
        self.configuration.external_rows = buffer.const_ptr().cast();
        self.configuration.external_stages = buffer.const_ptr().wrapping_add(rows.len() * 4).cast();
        Ok(())
    }
}

fn allocate(context: &Context, width: usize, rows: usize) -> Result<DeviceBuffer<f64>> {
    context.alloc_class(
        checked_product(width, rows, "sampler scratch")?,
        MemoryClass::BackendScratch,
    )
}

fn grow(
    context: &Context,
    buffer: &mut DeviceBuffer<f64>,
    width: usize,
    rows: usize,
) -> Result<()> {
    if buffer.len() < checked_product(width, rows, "sampler scratch")? {
        *buffer = allocate(context, width, rows)?;
    }
    Ok(())
}

fn inline_configuration(rows: &[SampleRow<'_>]) -> Option<Configuration> {
    if rows.len() > INLINE_ROWS {
        return None;
    }
    let mut config = Configuration::default();
    let mut offset = 0;
    for (index, row) in rows.iter().enumerate() {
        config.rows[index] = policy(row, offset);
        for truncation in &row.sampler.truncations {
            *config.stages.get_mut(offset)? = stage(truncation);
            offset += 1;
        }
    }
    Some(config)
}

fn encode(rows: &[SampleRow<'_>], words: &mut Vec<f64>) {
    words.clear();
    let mut offset = 0;
    for row in rows {
        let policy = policy(row, offset);
        words.extend([
            policy.temperature,
            policy.uniform,
            f64::from_bits(offset as u64),
            f64::from_bits(policy.stages as u64),
        ]);
        offset += policy.stages;
    }
    for row in rows {
        for truncation in &row.sampler.truncations {
            let stage = stage(truncation);
            words.extend([stage.kind, stage.value]);
        }
    }
}

fn policy(row: &SampleRow<'_>, offset: usize) -> Policy {
    let Temperature::Scaled(temperature) = row.sampler.temperature else {
        unreachable!("backend validates every sampler before allocation")
    };
    Policy {
        temperature,
        uniform: row.uniform,
        offset,
        stages: row.sampler.truncations.len(),
    }
}

fn stage(stage: &Truncation) -> Stage {
    let (kind, value) = match stage {
        Truncation::TopK(k) => (0.0, k.get().min(u32::MAX as usize) as f64),
        Truncation::TopP(p) => (1.0, *p),
        Truncation::MinP(p) => (2.0, *p),
        _ => unreachable!("backend validates every stage before allocation"),
    };
    Stage { kind, value }
}

pub(crate) fn sample_rows(
    stream: &Stream,
    logits: &DeviceBuffer<f32>,
    output: &mut DeviceBuffer<u32>,
    output_offset: usize,
    scratch: &mut Scratch,
    debug: Option<&mut DeviceBuffer<f64>>,
) -> Result<()> {
    validate(stream, logits, output, output_offset, scratch)?;
    let debug = debug_pointer(stream, debug, scratch)?;
    let output = output.mut_ptr().wrapping_add(output_offset);
    activate_device(stream.device)?;
    // SAFETY: Checked allocations share the stream device and cover all active rows.
    // Inline parameters copy at launch. Persistent scratch outlives stream use.
    check(
        unsafe {
            ffi::sampler::ie_launch_sample_rows(
                logits.const_ptr(),
                scratch.width,
                scratch.rows,
                scratch.stride,
                scratch.configuration,
                output,
                scratch.weights.mut_ptr(),
                scratch.keys.mut_ptr(),
                scratch.statistics.mut_ptr(),
                debug,
                stream.raw(),
            )
        },
        "sample rows",
    )
}

fn validate(
    stream: &Stream,
    logits: &DeviceBuffer<f32>,
    output: &DeviceBuffer<u32>,
    output_offset: usize,
    scratch: &Scratch,
) -> Result<()> {
    same_devices(
        stream.device,
        &[
            logits.device,
            output.device,
            scratch.weights.device,
            scratch.keys.device,
            scratch.statistics.device,
        ],
    )?;
    minimum("sample logits", scratch.width * scratch.rows, logits.len())?;
    let words = scratch.rows.checked_mul(2).ok_or(Error::SizeOverflow {
        field: "sample output words",
    })?;
    let end = output_offset
        .checked_add(words)
        .ok_or(Error::SizeOverflow {
            field: "sample output words",
        })?;
    minimum("sample output", end, output.len())?;
    let blocks = checked_product(
        scratch.width.min(262144).div_ceil(4096),
        scratch.rows,
        "sample blocks",
    )?;
    if blocks > i32::MAX as usize {
        return Err(Error::TooLarge {
            field: "sample rows",
            value: blocks,
            maximum: i32::MAX as usize,
        });
    }
    Ok(())
}

fn debug_pointer(
    stream: &Stream,
    debug: Option<&mut DeviceBuffer<f64>>,
    scratch: &Scratch,
) -> Result<*mut f64> {
    match debug {
        Some(buffer) => {
            same_devices(stream.device, &[buffer.device])?;
            minimum(
                "sample debug probabilities",
                scratch.width * scratch.rows,
                buffer.len(),
            )?;
            Ok(buffer.mut_ptr())
        }
        None => Ok(std::ptr::null_mut()),
    }
}

fn minimum(name: &'static str, expected: usize, actual: usize) -> Result<()> {
    if actual < expected {
        return Err(Error::SizeMismatch {
            name,
            expected,
            actual,
        });
    }
    Ok(())
}

#[cfg(test)]
#[path = "sampler_tests.rs"]
mod tests;
