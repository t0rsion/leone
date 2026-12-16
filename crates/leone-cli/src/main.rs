mod audit;
mod backend_choice;
#[cfg(feature = "cuda")]
mod bench;
mod bench_branches;
mod bench_table;
mod build_info;
mod chat;
mod cli_args;
mod clock;
mod dispatch;
mod doctor;
mod eval;
#[cfg(feature = "cuda")]
mod execution_plan;
mod generate;
mod help;
mod inspect;
mod logit_digest;
mod model_capability;
mod quality;
mod qwen35_template;
mod registry;
mod sampling_args;
mod server;
mod server_metrics;
pub mod service_memory;
mod sessions;
mod token_io;
mod transport;
mod utf8_stream;

use backend_choice::{default_backend, BackendChoice};
#[cfg(feature = "cuda")]
use bench::*;
use cli_args::{invalid_data_error as invalid_data, parse_flags, DecodeFlags, FlagCursor};
use dispatch::*;
use generate::*;
use help::*;
use inspect::*;
#[cfg(feature = "cuda")]
use leone::PrefillWorkspace;
use leone::TensorClass;
use leone::{
    Backend, CorrectableDrafter, DecodeExecution, DecodeOp, DecodeProfileMode, GenerateOptions,
    GenerationResult, KvCacheDtype, LogitCapture, MeasuredRate, Penalties, Runtime, RuntimeError,
    Sampler, Speculation, DEFAULT_PREFILL_CHUNK_TOKENS,
};
#[cfg(feature = "cuda")]
use leone_cuda::CudaBackend;
use leone_gguf::model::ModelConfig;
use leone_gguf::{ArchitectureSupport, GgmlType, Gguf};
#[cfg(feature = "cuda")]
use leone_receipt::sha256_file;
use model_capability::{inspect_gguf_model, CheckedTextConfig, GgufInspection};
use sampling_args::{build_speculation, SamplingCommand};
#[cfg(feature = "cuda")]
use serde::Deserialize;
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::io::{self, Write};
use std::num::NonZeroUsize;
#[cfg(feature = "cuda")]
use std::path::Component;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const VERSION: &str = env!("CARGO_PKG_VERSION");

pub(crate) fn decode_execution_for_runtime<B: Backend>(
    runtime: &Runtime<B>,
    eager_decode: bool,
) -> DecodeExecution {
    select_decode_execution(
        eager_decode,
        runtime
            .model()
            .config()
            .architecture
            .decode_graph_supported(),
        runtime.backend().decode_graph_supported(),
    )
}

fn select_decode_execution(
    eager_decode: bool,
    architecture_supports_graph: bool,
    backend_supports_graph: bool,
) -> DecodeExecution {
    if eager_decode || !architecture_supports_graph || !backend_supports_graph {
        DecodeExecution::Eager
    } else {
        DecodeExecution::Graph
    }
}

fn install_interrupt_handler() -> Result<Arc<AtomicBool>, Box<dyn Error>> {
    let interrupted = Arc::new(AtomicBool::new(false));
    let handler = Arc::clone(&interrupted);
    ctrlc::set_handler(move || handler.store(true, Ordering::Relaxed))?;
    Ok(interrupted)
}

fn main() -> ExitCode {
    server::mark_process_start();
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if dispatch(&arguments)? {
        return Ok(());
    }
    print_help();
    Err(invalid_data("invalid arguments").into())
}

const fn kv_dtype_name(dtype: KvCacheDtype) -> &'static str {
    match dtype {
        KvCacheDtype::Q8 => "q8_0",
        KvCacheDtype::F16 => "f16",
        KvCacheDtype::F32 => "f32",
    }
}

fn public_artifact_path(path: &Path) -> Result<String, io::Error> {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty() && *name != "." && *name != "..")
        .ok_or_else(|| invalid_data("model path has no public filename"))?;
    let mut public = PathBuf::from("models");
    public.push(name);
    Ok(public.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_execution_requires_backend_support() {
        assert_eq!(
            select_decode_execution(false, true, false),
            DecodeExecution::Eager
        );
        assert_eq!(
            select_decode_execution(false, true, true),
            DecodeExecution::Graph
        );
    }

    #[test]
    fn decode_execution_respects_architecture_and_eager_override() {
        use leone::ModelArchitecture;

        for eager_decode in [false, true] {
            assert_eq!(
                select_decode_execution(
                    eager_decode,
                    ModelArchitecture::Qwen35.decode_graph_supported(),
                    true,
                ),
                DecodeExecution::Eager
            );
        }
        assert_eq!(
            select_decode_execution(
                false,
                ModelArchitecture::Qwen3.decode_graph_supported(),
                true
            ),
            DecodeExecution::Graph
        );
        assert_eq!(
            select_decode_execution(
                true,
                ModelArchitecture::Qwen3.decode_graph_supported(),
                true
            ),
            DecodeExecution::Eager
        );
    }

    #[test]
    fn public_artifact_path_keeps_only_a_logical_model_name() {
        assert_eq!(
            public_artifact_path(Path::new("/private/models/model.gguf")).unwrap(),
            "models/model.gguf"
        );
        assert!(public_artifact_path(Path::new("models/..")).is_err());
    }
}
