use crate::backend_choice::{default_backend, BackendChoice};
use crate::cli_args::{invalid_data_error as invalid, parse_flags_with_error, FlagCursor};
use crate::model_capability::{inspect_gguf_model, GgufInspection};
use leone::{Backend, CpuBackend, MemoryAccounting, MemoryClass, Runtime};
#[cfg(feature = "cuda")]
use leone_cuda::CudaBackend;
use leone_gguf::Gguf;
#[cfg(feature = "metal")]
use leone_metal::MetalBackend;
use std::error::Error;
use std::io;
use std::path::{Path, PathBuf};
#[cfg(feature = "cuda")]
use std::process::Command;

#[derive(Debug, PartialEq, Eq)]
struct DoctorArgs {
    model: Option<PathBuf>,
    probe: bool,
    backend: BackendChoice,
}

impl BackendChoice {
    const fn name(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Metal => "metal",
        }
    }
}

pub fn run(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    run_with_backend_validator(arguments, validate_probe_backend)
}

fn run_with_backend_validator<F>(
    arguments: &[String],
    validate_backend: F,
) -> Result<(), Box<dyn Error>>
where
    F: FnOnce(BackendChoice) -> Result<(), Box<dyn Error>>,
{
    let arguments = parse(arguments)?;
    print_platform();
    print_backends();
    println!("selected backend: {}", arguments.backend.name());
    validate_backend(arguments.backend)?;
    if let Some(model) = arguments.model.as_deref() {
        if arguments.probe {
            probe_model(model, arguments.backend)?;
        } else {
            check_model_metadata(model).map_err(|error| {
                invalid(format!(
                    "model metadata check failed for {}: {error}",
                    model.display()
                ))
            })?;
        }
    } else if arguments.probe {
        return Err(invalid("doctor --probe requires -m <gguf>").into());
    }
    Ok(())
}

fn print_platform() {
    println!(
        "platform: {} {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    );
}

fn print_backends() {
    println!("cpu backend: available");
    #[cfg(feature = "cuda")]
    match gpu_record() {
        Ok(fields) => {
            println!("cuda device: detected");
            println!("gpu: {}", fields.name);
            println!("compute capability: {}", fields.compute_capability);
            println!("memory MiB: {}", fields.memory_mib);
            println!("driver: {}", fields.driver);
        }
        Err(error) => println!("cuda device metadata: unavailable ({error})"),
    }
    #[cfg(not(feature = "cuda"))]
    println!("cuda backend: unavailable (not compiled)");
    #[cfg(feature = "metal")]
    match MetalBackend::new() {
        Ok(_) => println!("metal device: detected"),
        Err(error) => println!("metal backend: unavailable ({error})"),
    }
    #[cfg(not(feature = "metal"))]
    println!("metal backend: unavailable (not compiled)");
}

fn check_model_metadata(path: &Path) -> Result<(), Box<dyn Error>> {
    let gguf = Gguf::open(path)?;
    let inspection = inspect_gguf_model(&gguf)?;
    let config = match inspection {
        GgufInspection::Text(config) => config,
        GgufInspection::MetadataOnly(support) => {
            return Err(invalid(format!(
                "{} uses architecture {:?}. Only metadata inspection is available. Run `leone gguf inspect {}`.",
                path.display(),
                support.architecture,
                path.display()
            ))
            .into());
        }
    };
    let layout = config.tensor_layout_status(gguf.tensors())?;
    println!("model: {}", path.display());
    println!("architecture: {}", config.architecture());
    println!("context limit: {}", config.context_length());
    println!("model metadata: ready");
    println!("model tensor layout: {layout}");
    println!("model load: skipped (use --probe to load weights)");
    Ok(())
}

fn probe_model(path: &Path, backend: BackendChoice) -> Result<(), Box<dyn Error>> {
    match backend {
        BackendChoice::Cpu => probe_cpu_model(path),
        BackendChoice::Cuda => probe_cuda_model(path),
        BackendChoice::Metal => probe_metal_model(path),
    }
}

fn validate_probe_backend(backend: BackendChoice) -> Result<(), Box<dyn Error>> {
    match backend {
        BackendChoice::Cpu => Ok(()),
        BackendChoice::Cuda => {
            #[cfg(feature = "cuda")]
            return probe_cuda_device();
            #[cfg(not(feature = "cuda"))]
            return Err(invalid("the cuda backend is unavailable in this build").into());
        }
        BackendChoice::Metal => {
            #[cfg(feature = "metal")]
            return MetalBackend::new()
                .map(|_| ())
                .map_err(|error| invalid(format!("Metal probe failed: {error}")).into());
            #[cfg(not(feature = "metal"))]
            return Err(invalid("the metal backend is unavailable in this build").into());
        }
    }
}

#[cfg(feature = "cuda")]
fn probe_cuda_device() -> Result<(), Box<dyn Error>> {
    let backend =
        CudaBackend::new(0).map_err(|error| invalid(format!("CUDA probe failed: {error}")))?;
    let info = backend
        .device_info()
        .map_err(|error| invalid(format!("CUDA probe failed: {error}")))?;
    validate_cuda_compute_capability(info.compute_major, info.compute_minor)
        .map_err(|error| invalid(format!("CUDA probe failed: {error}")).into())
}

fn probe_cpu_model(path: &Path) -> Result<(), Box<dyn Error>> {
    load_probe_model(CpuBackend::new(), path, "CPU", "cpu")
}

#[cfg(feature = "cuda")]
fn probe_cuda_model(path: &Path) -> Result<(), Box<dyn Error>> {
    let backend = CudaBackend::new(0).map_err(|error| {
        invalid(format!(
            "CUDA probe failed: {error}. Check the NVIDIA driver and CUDA 13 runtime libraries"
        ))
    })?;
    load_probe_model(backend, path, "CUDA", "cuda")
}

#[cfg(not(feature = "cuda"))]
fn probe_cuda_model(_path: &Path) -> Result<(), Box<dyn Error>> {
    Err(invalid("the cuda backend is unavailable in this build").into())
}

#[cfg(feature = "metal")]
fn probe_metal_model(path: &Path) -> Result<(), Box<dyn Error>> {
    let backend =
        MetalBackend::new().map_err(|error| invalid(format!("Metal probe failed: {error}")))?;
    load_probe_model(backend, path, "Metal", "metal")
}

fn load_probe_model<B: Backend>(
    backend: B,
    path: &Path,
    label: &str,
    name: &str,
) -> Result<(), Box<dyn Error>> {
    let runtime = Runtime::load(backend, path).map_err(|error| {
        invalid(format!(
            "{label} model probe failed for {}: {error}",
            path.display()
        ))
    })?;
    let config = runtime.model().config();
    println!("model: {}", path.display());
    println!("architecture: {}", config.architecture.name());
    println!("context limit: {}", config.context_length);
    println!("model metadata: ready");
    println!("model tensor layout: loaded");
    println!("{name} model probe: ready");
    print_probe_memory(&runtime);
    Ok(())
}

fn print_probe_memory<B: Backend>(runtime: &Runtime<B>) {
    println!(
        "{}",
        format_probe_memory(&runtime.backend().memory_accounting())
    );
}

fn format_probe_memory(accounting: &MemoryAccounting) -> String {
    let model_weight_bytes = u128::from(accounting.class(MemoryClass::ModelWeight).live_bytes)
        + u128::from(accounting.class(MemoryClass::RepackedWeight).live_bytes);
    let untracked = accounting.untracked;
    format!(
        "probe tracked model weight bytes: {model_weight_bytes}\n\
         probe tracked live backend bytes: {}\n\
         probe tracked peak backend bytes: {}\n\
         probe untracked backend objects: {} (graphs {}, library handles {}, streams {}, events {}; byte sizes unknown)\n\
         probe memory scope: model load only; session, drafter, host staging, and external object bytes excluded",
        accounting.live_bytes,
        accounting.peak_live_bytes,
        untracked.object_count(),
        untracked.graph_objects,
        untracked.library_handles,
        untracked.execution_streams,
        untracked.execution_events,
    )
}

#[cfg(not(feature = "metal"))]
fn probe_metal_model(_path: &Path) -> Result<(), Box<dyn Error>> {
    Err(invalid("the metal backend is unavailable in this build").into())
}

#[cfg(any(feature = "cuda", test))]
fn validate_cuda_compute_capability(major: i32, minor: i32) -> Result<(), io::Error> {
    if matches!((major, minor), (8, 9) | (12, 0)) {
        return Ok(());
    }
    Err(invalid(format!(
        "GPU compute capability {major}.{minor} is unsupported. Leone supports SM89 and checks SM120 for correctness"
    )))
}

#[cfg(feature = "cuda")]
#[derive(Debug, PartialEq, Eq)]
struct GpuRecord {
    name: String,
    compute_capability: String,
    memory_mib: String,
    driver: String,
}

#[cfg(feature = "cuda")]
fn gpu_record() -> Result<GpuRecord, io::Error> {
    let identity = nvidia_smi(&[
        "--query-gpu=name,compute_cap,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ])?;
    let line = identity
        .lines()
        .next()
        .ok_or_else(|| invalid("nvidia-smi did not report a GPU"))?;
    let fields = line.split(',').map(str::trim).collect::<Vec<_>>();
    if fields.len() != 4 {
        return Err(invalid("nvidia-smi returned an unexpected GPU record"));
    }
    let (compute_major, compute_minor) = parse_compute_capability(fields[1])?;
    validate_cuda_compute_capability(compute_major, compute_minor)?;
    Ok(GpuRecord {
        name: fields[0].to_owned(),
        compute_capability: format!("{compute_major}.{compute_minor}"),
        memory_mib: fields[2].to_owned(),
        driver: fields[3].to_owned(),
    })
}

#[cfg(feature = "cuda")]
fn parse_compute_capability(value: &str) -> Result<(i32, i32), io::Error> {
    let (major, minor) = value.split_once('.').ok_or_else(|| {
        invalid(format!(
            "nvidia-smi returned invalid compute capability {value}"
        ))
    })?;
    let major = major.parse().map_err(|_| {
        invalid(format!(
            "nvidia-smi returned invalid compute capability {value}"
        ))
    })?;
    let minor = minor.parse().map_err(|_| {
        invalid(format!(
            "nvidia-smi returned invalid compute capability {value}"
        ))
    })?;
    Ok((major, minor))
}

#[cfg(feature = "cuda")]
fn nvidia_smi(arguments: &[&str]) -> Result<String, io::Error> {
    let output = Command::new("nvidia-smi")
        .args(arguments)
        .output()
        .map_err(|error| invalid(format!("nvidia-smi is unavailable: {error}")))?;
    if !output.status.success() {
        return Err(invalid(format!(
            "nvidia-smi failed with status {}",
            output.status
        )));
    }
    String::from_utf8(output.stdout).map_err(|_| invalid("nvidia-smi output is not UTF-8"))
}

fn parse(arguments: &[String]) -> Result<DoctorArgs, io::Error> {
    const USAGE: &str = "usage: leone doctor [-m <gguf>] [--backend cpu|cuda|metal] [--probe]";
    let mut parsed = DoctorArgs {
        model: None,
        probe: false,
        backend: default_backend(),
    };
    parse_flags_with_error(
        arguments,
        |name| invalid(format!("{USAGE}, found {name}")),
        |flags| parsed.parse_flag(flags),
    )?;
    Ok(parsed)
}

impl DoctorArgs {
    fn parse_flag(&mut self, flags: &mut FlagCursor<'_>) -> io::Result<bool> {
        match flags.name() {
            "-m" | "--model" => {
                let value = flags
                    .value()
                    .map_err(|_| invalid("doctor model flag is missing its value"))?;
                self.model = Some(value.into());
            }
            "--probe" => self.probe = true,
            "--backend" => {
                let value = flags
                    .value()
                    .map_err(|_| invalid("doctor backend flag is missing its value"))?;
                self.backend = parse_backend(value)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

fn parse_backend(value: &str) -> Result<BackendChoice, io::Error> {
    crate::cli_args::parse_backend(value)
        .map_err(|_| invalid(format!("doctor backend is invalid: {value}")))
}

#[cfg(test)]
mod tests {
    use super::{
        check_model_metadata, default_backend, format_probe_memory, parse, parse_backend,
        run_with_backend_validator, BackendChoice, DoctorArgs,
    };
    use crate::cli_args::test_flags;
    use leone::{MemoryClass, MemoryTracker, UntrackedMemory};
    use leone_gguf::ValueType;
    use std::io::{self, Write};
    use std::path::PathBuf;
    use tempfile::NamedTempFile;

    #[test]
    fn doctor_defaults_to_metadata_only() {
        assert_eq!(
            parse(&[]).expect("default doctor arguments"),
            DoctorArgs {
                model: None,
                probe: false,
                backend: default_backend(),
            }
        );
    }

    #[test]
    fn doctor_accepts_explicit_probe() {
        assert_eq!(
            parse(&[
                "-m".to_owned(),
                "model.gguf".to_owned(),
                "--probe".to_owned()
            ])
            .expect("probe arguments"),
            DoctorArgs {
                model: Some(PathBuf::from("model.gguf")),
                probe: true,
                backend: default_backend(),
            }
        );
    }

    #[test]
    fn doctor_accepts_backend_selector() {
        assert_eq!(
            parse(&["--backend".to_owned(), "cpu".to_owned()]).expect("backend arguments"),
            DoctorArgs {
                model: None,
                probe: false,
                backend: BackendChoice::Cpu,
            }
        );
        assert_eq!(
            parse_backend("metal").expect("metal backend"),
            BackendChoice::Metal
        );
    }

    #[test]
    fn doctor_flag_order_and_diagnostics() {
        let parsed = parse(&test_flags("-m first.gguf --model --probe --backend cpu")).unwrap();
        assert_eq!(
            parsed.model.as_deref(),
            Some(std::path::Path::new("--probe"))
        );
        assert!(!parsed.probe);
        assert_eq!(parsed.backend, BackendChoice::Cpu);

        for (args, message) in [
            ("--model", "doctor model flag is missing its value"),
            ("--backend", "doctor backend flag is missing its value"),
            ("--backend other", "doctor backend is invalid: other"),
            (
                "--other",
                "usage: leone doctor [-m <gguf>] [--backend cpu|cuda|metal] [--probe], found --other",
            ),
        ] {
            let error = parse(&test_flags(args)).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{args}");
            assert_eq!(error.to_string(), message, "{args}");
        }
    }

    #[test]
    fn default_doctor_rejects_an_injected_unavailable_selected_backend() {
        let result = run_with_backend_validator(&[], |backend| {
            assert_eq!(backend, default_backend());
            Err(super::invalid("injected backend unavailable").into())
        });
        assert!(result.is_err());
    }

    #[test]
    fn cpu_metadata_check_runs_through_the_doctor_entrypoint() {
        let fixture = minimal_qwen3_gguf();
        let arguments = vec![
            "--backend".to_owned(),
            "cpu".to_owned(),
            "-m".to_owned(),
            fixture.path().display().to_string(),
        ];
        run_with_backend_validator(&arguments, |backend| {
            assert_eq!(backend, BackendChoice::Cpu);
            Ok(())
        })
        .expect("CPU metadata check");
    }

    #[test]
    fn qwen35_metadata_check_uses_the_hybrid_config() {
        let file = crate::model_capability::qwen35_fixture();
        check_model_metadata(file.path()).expect("Qwen3.5 metadata check");
    }

    #[test]
    fn accelerator_availability_is_injectable_without_gpu_hardware() {
        for (name, expected) in [
            ("cuda", BackendChoice::Cuda),
            ("metal", BackendChoice::Metal),
        ] {
            let arguments = vec!["--backend".to_owned(), name.to_owned()];
            let result = run_with_backend_validator(&arguments, |backend| {
                assert_eq!(backend, expected);
                Err(super::invalid("injected accelerator unavailable").into())
            });
            assert!(result.is_err());
        }
    }

    #[test]
    fn cuda_capability_policy_accepts_sm89_and_sm120_only() {
        assert!(super::validate_cuda_compute_capability(8, 9).is_ok());
        assert!(super::validate_cuda_compute_capability(12, 0).is_ok());
        for (major, minor) in [(8, 6), (9, 0)] {
            let error = super::validate_cuda_compute_capability(major, minor)
                .expect_err("unsupported CUDA capability");
            assert_eq!(
                error.to_string(),
                format!(
                    "GPU compute capability {major}.{minor} is unsupported. Leone supports SM89 and checks SM120 for correctness"
                )
            );
        }
    }

    #[test]
    fn probe_memory_reports_tracked_classes_and_scope() {
        let tracker = MemoryTracker::default();
        let _model = tracker.allocate(MemoryClass::ModelWeight, 100).unwrap();
        let _repacked = tracker.allocate(MemoryClass::RepackedWeight, 50).unwrap();
        let _scratch = tracker.allocate(MemoryClass::BackendScratch, 25).unwrap();
        let temporary = tracker.allocate(MemoryClass::BackendScratch, 50).unwrap();
        drop(temporary);
        let accounting = tracker.snapshot().with_untracked(UntrackedMemory {
            library_handles: 2,
            execution_streams: 1,
            ..UntrackedMemory::default()
        });

        assert_eq!(
            format_probe_memory(&accounting),
            "probe tracked model weight bytes: 150\n\
             probe tracked live backend bytes: 175\n\
             probe tracked peak backend bytes: 225\n\
             probe untracked backend objects: 3 (graphs 0, library handles 2, streams 1, events 0; byte sizes unknown)\n\
             probe memory scope: model load only; session, drafter, host staging, and external object bytes excluded"
        );
    }

    fn minimal_qwen3_gguf() -> NamedTempFile {
        let mut file = NamedTempFile::new().expect("temporary GGUF");
        let metadata = [
            ("general.architecture", MetadataFixture::String("qwen3")),
            ("qwen3.block_count", MetadataFixture::Uint64(1)),
            ("qwen3.attention.head_count", MetadataFixture::Uint64(1)),
            ("qwen3.attention.head_count_kv", MetadataFixture::Uint64(1)),
            ("qwen3.embedding_length", MetadataFixture::Uint64(4)),
            ("qwen3.feed_forward_length", MetadataFixture::Uint64(8)),
            (
                "qwen3.rope.freq_base",
                MetadataFixture::Float64(1_000_000.0),
            ),
            (
                "qwen3.attention.layer_norm_rms_epsilon",
                MetadataFixture::Float64(0.000001),
            ),
            ("qwen3.context_length", MetadataFixture::Uint64(128)),
            ("tokenizer.ggml.model", MetadataFixture::String("gpt2")),
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.extend_from_slice(&11_u64.to_le_bytes());
        for (key, value) in metadata {
            append_string(&mut bytes, key);
            match value {
                MetadataFixture::String(value) => {
                    bytes.extend_from_slice(&(ValueType::String as u32).to_le_bytes());
                    append_string(&mut bytes, value);
                }
                MetadataFixture::Uint64(value) => {
                    bytes.extend_from_slice(&(ValueType::Uint64 as u32).to_le_bytes());
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                MetadataFixture::Float64(value) => {
                    bytes.extend_from_slice(&(ValueType::Float64 as u32).to_le_bytes());
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        append_metadata_string_array(&mut bytes, "tokenizer.ggml.tokens", &["a"]);
        file.write_all(&bytes).expect("write GGUF");
        file.flush().expect("flush GGUF");
        file
    }

    enum MetadataFixture {
        String(&'static str),
        Uint64(u64),
        Float64(f64),
    }

    fn append_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    fn append_metadata_string_array(bytes: &mut Vec<u8>, key: &str, values: &[&str]) {
        append_string(bytes, key);
        bytes.extend_from_slice(&(ValueType::Array as u32).to_le_bytes());
        bytes.extend_from_slice(&(ValueType::String as u32).to_le_bytes());
        bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            append_string(bytes, value);
        }
    }
}
