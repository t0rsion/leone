use leone::{Backend, CpuBackend, KvCacheDtype};
#[cfg(feature = "cuda")]
use leone_cuda::CudaBackend;
#[cfg(feature = "metal")]
use leone_metal::MetalBackend;
use std::error::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackendChoice {
    Cuda,
    Cpu,
    Metal,
}

pub(crate) trait BackendCommand {
    fn execute<B: Backend>(self, backend: B) -> Result<(), Box<dyn Error>>;
}

impl BackendChoice {
    pub(crate) fn run<C: BackendCommand>(self, command: C) -> Result<(), Box<dyn Error>> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda => command.execute(CudaBackend::new(0)?),
            #[cfg(not(feature = "cuda"))]
            Self::Cuda => validate_compiled(Self::Cuda).map_err(Into::into),
            #[cfg(feature = "metal")]
            Self::Metal => command.execute(MetalBackend::new()?),
            #[cfg(not(feature = "metal"))]
            Self::Metal => validate_compiled(Self::Metal).map_err(Into::into),
            Self::Cpu => command.execute(CpuBackend::new()),
        }
    }
}

pub(crate) fn validate_compiled(backend: BackendChoice) -> Result<(), std::io::Error> {
    match backend {
        BackendChoice::Cpu => Ok(()),
        BackendChoice::Cuda => {
            #[cfg(feature = "cuda")]
            return Ok(());
            #[cfg(not(feature = "cuda"))]
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "the cuda backend is unavailable in this build; use --backend cpu",
            ));
        }
        BackendChoice::Metal => {
            #[cfg(feature = "metal")]
            return Ok(());
            #[cfg(not(feature = "metal"))]
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "the metal backend is unavailable in this build; use --backend cpu or install the native Metal package",
            ));
        }
    }
}

pub(crate) fn validate_kv_dtype(
    backend: BackendChoice,
    dtype: KvCacheDtype,
) -> Result<(), std::io::Error> {
    if backend == BackendChoice::Metal && dtype != KvCacheDtype::F16 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "the metal backend supports only --kv f16",
        ));
    }
    Ok(())
}

pub(crate) fn default_backend() -> BackendChoice {
    #[cfg(feature = "metal")]
    {
        BackendChoice::Metal
    }
    #[cfg(all(not(feature = "metal"), feature = "cuda"))]
    {
        BackendChoice::Cuda
    }
    #[cfg(all(not(feature = "metal"), not(feature = "cuda")))]
    {
        BackendChoice::Cpu
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_accepts_only_f16_kv_storage() {
        assert!(validate_kv_dtype(BackendChoice::Metal, KvCacheDtype::F16).is_ok());
        for dtype in [KvCacheDtype::Q8, KvCacheDtype::F32] {
            let error = validate_kv_dtype(BackendChoice::Metal, dtype)
                .expect_err("Metal must reject unsupported KV storage");
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
            assert_eq!(
                error.to_string(),
                "the metal backend supports only --kv f16"
            );
        }
    }

    #[test]
    fn non_metal_backends_keep_all_kv_storage_choices() {
        for backend in [BackendChoice::Cpu, BackendChoice::Cuda] {
            for dtype in [KvCacheDtype::Q8, KvCacheDtype::F16, KvCacheDtype::F32] {
                assert!(validate_kv_dtype(backend, dtype).is_ok());
            }
        }
    }
}
