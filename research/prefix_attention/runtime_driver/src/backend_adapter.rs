use leone::{backend::AttentionBatchPath, BackendError};

#[cfg(all(feature = "cuda", feature = "metal"))]
compile_error!("select exactly one Runtime driver backend");

#[cfg(not(any(feature = "cuda", feature = "metal")))]
compile_error!("select the Runtime driver cuda or metal feature");

#[cfg(feature = "cuda")]
use leone_cuda::CudaBackend;
#[cfg(feature = "metal")]
use leone_metal::MetalBackend;

#[cfg(feature = "cuda")]
pub type DriverBackend = CudaBackend;

#[cfg(feature = "metal")]
pub type DriverBackend = MetalBackend;

pub type DriverRuntime = leone::Runtime<DriverBackend>;

pub fn device_metadata(backend: &DriverBackend) -> Result<serde_json::Value, BackendError> {
    #[cfg(feature = "cuda")]
    {
        let metadata = backend.device_info()?;
        Ok(serde_json::json!({
            "name": metadata.name,
            "compute_major": metadata.compute_major,
            "compute_minor": metadata.compute_minor,
            "driver_version": metadata.driver_version,
            "runtime_version": metadata.runtime_version,
            "total_global_mem": metadata.total_global_mem,
        }))
    }
    #[cfg(feature = "metal")]
    {
        let metadata = backend.device_metadata()?;
        Ok(serde_json::json!({
            "name": metadata.device_name,
            "architecture": metadata.architecture_name,
            "os_version": metadata.os_version,
            "compiler_version": metadata.compiler_version,
            "shader_source_hash": metadata.shader_source_hash,
            "fast_math_enabled": metadata.fast_math_enabled,
        }))
    }
}

/// Parses one manifest path name.
pub fn parse_path(value: &str) -> Result<AttentionBatchPath, String> {
    match value {
        "per_row" => Ok(AttentionBatchPath::PerRow),
        "fixed_tile_per_row" => Ok(AttentionBatchPath::FixedTilePerRow),
        "shared_read_unconstrained" => Ok(AttentionBatchPath::SharedReadUnconstrained),
        "shared_read_fixed_reduction" => Ok(AttentionBatchPath::SharedReadFixedReduction),
        _ => Err(format!("unknown batch path {value}")),
    }
}

/// Constructs the selected backend with its explicit attention path.
pub fn load_backend(path: AttentionBatchPath) -> Result<DriverBackend, BackendError> {
    #[cfg(feature = "cuda")]
    {
        CudaBackend::with_attention_batch_path(0, path)
    }
    #[cfg(feature = "metal")]
    {
        let mut backend = MetalBackend::new()?;
        backend.set_attention_path(path);
        backend.set_research_batch_size();
        Ok(backend)
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_path, AttentionBatchPath};

    #[test]
    fn path_names_round_trip() {
        for path in [
            AttentionBatchPath::PerRow,
            AttentionBatchPath::FixedTilePerRow,
            AttentionBatchPath::SharedReadUnconstrained,
            AttentionBatchPath::SharedReadFixedReduction,
        ] {
            assert_eq!(parse_path(path.name()), Ok(path));
        }
    }

    #[test]
    fn unknown_path_is_typed_as_a_parse_error() {
        assert_eq!(
            parse_path("unknown"),
            Err("unknown batch path unknown".to_owned())
        );
    }
}
