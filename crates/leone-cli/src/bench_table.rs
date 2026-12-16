//! Header lines and percentile summaries for benchmark tables.

use crate::cli_args::invalid_data_error as invalid_data;
use std::io;

/// Identity printed above a benchmark table: source commit, model SHA-256, and hardware.
pub(crate) struct BenchHeader {
    pub(crate) model_sha256: String,
    pub(crate) hardware: String,
}

impl BenchHeader {
    pub(crate) fn print(&self) {
        println!("commit: {}", source_commit());
        println!("model sha256: {}", self.model_sha256);
        println!("hardware: {}", self.hardware);
    }
}

/// Returns the commit embedded at build time, suffixed `-dirty` when the source tree had
/// uncommitted changes.
fn source_commit() -> String {
    let commit = env!("LEONE_SOURCE_COMMIT");
    if env!("LEONE_SOURCE_DIRTY") == "true" {
        format!("{commit}-dirty")
    } else {
        commit.to_owned()
    }
}

/// Describes CUDA device 0 by name and compute capability.
#[cfg(feature = "cuda")]
pub(crate) fn cuda_hardware(
    backend: &leone_cuda::CudaBackend,
) -> Result<String, Box<dyn std::error::Error>> {
    let info = backend.device_info()?;
    Ok(format!(
        "{}, compute capability {}.{}",
        info.name, info.compute_major, info.compute_minor
    ))
}

/// Describes the Metal device by name and GPU family.
#[cfg(feature = "metal")]
pub(crate) fn metal_hardware(
    backend: &leone_metal::MetalBackend,
) -> Result<String, Box<dyn std::error::Error>> {
    let metadata = backend.device_metadata()?;
    Ok(format!(
        "{}, {}",
        metadata.device_name, metadata.architecture_name
    ))
}

/// Reads the host CPU model name from `/proc/cpuinfo`.
#[cfg(not(target_os = "macos"))]
pub(crate) fn cpu_hardware() -> Result<String, io::Error> {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo")?;
    cpuinfo
        .lines()
        .find_map(|line| line.strip_prefix("model name\t: "))
        .map(str::to_owned)
        .ok_or_else(|| invalid_data("/proc/cpuinfo did not report a CPU model"))
}

/// Reads the host CPU model name from `sysctl machdep.cpu.brand_string`.
#[cfg(target_os = "macos")]
pub(crate) fn cpu_hardware() -> Result<String, io::Error> {
    let output = std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()?;
    if !output.status.success() {
        return Err(invalid_data("sysctl did not report the CPU model"));
    }
    let value = String::from_utf8(output.stdout)
        .map_err(|_| invalid_data("sysctl reported the CPU model as non-UTF-8"))?;
    match value.trim() {
        "" => Err(invalid_data("sysctl reported an empty CPU model")),
        value => Ok(value.to_owned()),
    }
}

/// Median, p10, and p90 of a sample set, by linear interpolation between sorted ranks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Percentiles {
    pub(crate) median: f64,
    pub(crate) p10: f64,
    pub(crate) p90: f64,
}

/// Summarizes finite, positive samples. Rejects an empty set.
pub(crate) fn percentiles(samples: &[f64]) -> Result<Percentiles, io::Error> {
    if samples.is_empty()
        || samples
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "benchmark samples must be nonempty, finite, and greater than zero",
        ));
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    Ok(Percentiles {
        median: rank(&sorted, 0.5),
        p10: rank(&sorted, 0.1),
        p90: rank(&sorted, 0.9),
    })
}

fn rank(sorted: &[f64], fraction: f64) -> f64 {
    let position = fraction * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_interpolate_between_sorted_ranks() {
        let summary = percentiles(&[5.0, 1.0, 3.0, 2.0, 4.0]).unwrap();
        assert_eq!(summary.median, 3.0);
        assert!((summary.p10 - 1.4).abs() < 1e-12);
        assert!((summary.p90 - 4.6).abs() < 1e-12);
        assert_eq!(percentiles(&[7.0]).unwrap().p90, 7.0);
    }

    #[test]
    fn percentiles_reject_empty_and_nonpositive_samples() {
        assert!(percentiles(&[]).is_err());
        assert!(percentiles(&[1.0, 0.0]).is_err());
        assert!(percentiles(&[f64::NAN]).is_err());
    }
}
