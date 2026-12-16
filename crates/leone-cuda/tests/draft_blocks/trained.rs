#[path = "../support/mod.rs"]
mod support;
use leone::backend::FeatureKvView;
use leone::pretrained_draft::device::{
    DeviceLoadLimits, DraftBlockInput, DraftBlockScratch, DraftMemoryPlan, DraftPolicy,
    DraftPreparation, FeatureRows, PairingManifest, PreparedDraft,
};
use leone::{
    Backend, BufferLayout, CpuBackend, HostStaging, LoadedModel, MemoryBudget, QuantFormat,
    QuantMatrix,
};
use leone_cuda::{CudaBackend, CudaBuffer};
use leone_gguf::{GgmlType, Gguf};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::fs::File;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use support::upload_f32 as upload;

#[path = "trained_cases.rs"]
mod cases;
#[path = "trained_evidence.rs"]
mod evidence;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

// These gates precede trained CUDA execution. The hidden gate is the frozen BF16
// source gate. The Q6_K head uses the existing real-vocabulary GEMV gate.
const HIDDEN_TOLERANCE: (f64, f64) = (4e-5, 4e-5);
const HEAD_TOLERANCE: (f64, f64) = (2e-3, 1e-3);

struct Case {
    root: PathBuf,
    source: Value,
    manifest: Value,
    specification: cases::ModelCase,
}

impl Case {
    fn load(specification: cases::ModelCase) -> TestResult<Self> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let fixtures = root.join("research/oracle/fixtures");
        let manifest: Value = serde_json::from_reader(File::open(
            fixtures.join(format!("{}-bf16-block-manifest.json", specification.name)),
        )?)?;
        let bytes =
            std::fs::read(fixtures.join(format!("{}-bf16-block.json", specification.name)))?;
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            manifest["fixtures"][0]["sha256"]
        );
        let source: Value = serde_json::from_slice(&bytes)?;
        assert_eq!(
            source["tolerance"],
            json!({"absolute": HIDDEN_TOLERANCE.0, "relative": HIDDEN_TOLERANCE.1})
        );
        Ok(Self {
            root,
            source,
            manifest,
            specification,
        })
    }

    fn target(&self) -> PathBuf {
        self.root.join(self.specification.target)
    }

    fn checkpoint(&self) -> PathBuf {
        self.root.join(self.specification.checkpoint)
    }

    fn rows(&self, name: &str) -> usize {
        self.source[name].as_u64().unwrap() as usize
    }
}

struct Native {
    backend: CudaBackend,
    target: LoadedModel<CudaBackend>,
    draft: PreparedDraft<CudaBackend>,
    staging: HostStaging,
}

impl Native {
    fn load(case: &Case) -> TestResult<Self> {
        let mut backend = CudaBackend::new(0)?;
        backend.set_memory_budget(MemoryBudget::limited(20 << 30)?)?;
        let staging = HostStaging::new(MemoryBudget::limited(8 << 30)?);
        let target =
            LoadedModel::load_verified_with_host_staging(&mut backend, case.target(), &staging)?;
        let draft = load_draft(&mut backend, &target, case, &staging)?;
        Ok(Self {
            backend,
            target,
            draft,
            staging,
        })
    }

    fn project_features(&mut self, case: &Case) -> TestResult<FeatureRows<CudaBuffer>> {
        let mut batch = self.draft.prepare_features(
            &mut self.backend,
            case.rows("start"),
            case.rows("context_rows"),
            &self.staging,
        )?;
        for source in case.source["feature_inputs"].as_array().unwrap() {
            let input = upload(&mut self.backend, &values(&source["tensor"]))?;
            self.draft.capture(&mut batch).capture(
                &mut self.backend,
                source["layer"].as_u64().unwrap() as usize,
                &input,
            )?;
        }
        let allocations = self.backend.memory_accounting().allocations;
        let features = self.draft.project_features(&mut self.backend, batch)?;
        self.backend.synchronize()?;
        assert_eq!(self.backend.memory_accounting().allocations, allocations);
        Ok(features)
    }

    fn block(&mut self, case: &Case, features: &FeatureRows<CudaBuffer>) -> TestResult<Observed> {
        let target = self.draft.bind_target(&self.target)?;
        let rows = case.rows("block_rows");
        let mut scratch =
            self.draft
                .prepare_block(&mut self.backend, &target, rows, &self.staging)?;
        let views = feature_views(features)?;
        let before = fix_device_budget(&mut self.backend)?;
        let logits = self.draft.block_logits(
            &mut self.backend,
            &target,
            &mut scratch,
            DraftBlockInput {
                features: &views,
                anchor: case.source["token_ids"][0].as_u64().unwrap() as u32,
                start: features.start() + features.rows(),
            },
        )?;
        let logits = read(&mut self.backend, logits)?;
        assert_eq!(self.backend.memory_accounting(), before);
        Observed::read(&mut self.backend, &scratch, logits)
    }
}

fn load_draft(
    backend: &mut CudaBackend,
    target: &LoadedModel<CudaBackend>,
    case: &Case,
    staging: &HostStaging,
) -> TestResult<PreparedDraft<CudaBackend>> {
    let config = std::fs::read(case.root.join(case.specification.config))?;
    let manifest = PairingManifest::for_verified_target(target)?;
    let binding = manifest.bind(target, &config, staging)?;
    let policy = DraftPolicy::new(
        binding.config(),
        nz(16),
        nz(case.rows("context_rows")),
        nz(case.rows("block_rows")),
    )?;
    let memory = DraftMemoryPlan::new(binding.config(), policy)?;
    let preparation = DraftPreparation {
        policy,
        limits: DeviceLoadLimits {
            header_bytes: nz(1 << 20),
            resident_weight_bytes: nz(memory.resident_weights),
        },
        additional_device_bytes: 0,
        additional_host_bytes: 0,
    };
    Ok(PreparedDraft::load(
        backend,
        binding,
        &mut File::open(case.checkpoint())?,
        preparation,
        staging,
    )?)
}

fn nz(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

fn feature_views(
    features: &FeatureRows<CudaBuffer>,
) -> TestResult<Vec<FeatureKvView<'_, CudaBuffer>>> {
    (0..features.layer_count())
        .map(|layer| {
            Ok(FeatureKvView::Contiguous(
                features.layer_prefix(layer, features.rows())?,
            ))
        })
        .collect()
}

struct Observed {
    hidden: Vec<f32>,
    embeddings: Vec<f32>,
    logits: Vec<f32>,
    memory: Value,
}

impl Observed {
    fn read(
        backend: &mut CudaBackend,
        scratch: &DraftBlockScratch<CudaBuffer>,
        logits: Vec<f32>,
    ) -> TestResult<Self> {
        let memory = backend.memory_accounting();
        Ok(Self {
            hidden: read(backend, scratch.diagnostic_hidden()?)?,
            embeddings: read(backend, scratch.diagnostic_embeddings()?)?,
            logits,
            memory: json!({"device_live_bytes": memory.live_bytes, "device_peak_live_bytes": memory.peak_live_bytes, "device_allocations": memory.allocations}),
        })
    }
}

fn fix_device_budget(backend: &mut CudaBackend) -> TestResult<leone::MemoryAccounting> {
    let live = backend.memory_accounting().live_bytes;
    backend.set_memory_budget(MemoryBudget::limited(live)?)?;
    Ok(backend.memory_accounting())
}

#[test]
#[ignore = "requires pinned Qwen3.5-9B target, drafter, source oracle, and an idle CUDA device"]
fn trained_nine_billion_dflash_matches_source_and_scalar_q8_1_head() -> TestResult {
    run(cases::NINE_BILLION)
}

#[test]
#[ignore = "requires pinned Qwen3-8B target, drafter, source oracle, and an idle CUDA device"]
fn trained_eight_billion_dflash_matches_source_and_scalar_q8_1_head() -> TestResult {
    run(cases::EIGHT_BILLION)
}

fn run(specification: cases::ModelCase) -> TestResult {
    let case = Case::load(specification)?;
    let mut native = Native::load(&case)?;
    let hardware = native.backend.device_info()?;
    let features = native.project_features(&case)?;
    let mut checks = check_features(&mut native.backend, &features, &case.source)?;
    let observed = native.block(&case, &features)?;
    drop((features, native));
    let expected_logits = head_reference(&case.target(), &observed.hidden)?;
    checks.extend(evidence::block_checks(
        &observed,
        &case.source,
        &expected_logits,
    ));
    evidence::record(&case, &hardware, &checks, &observed)?;
    assert!(
        checks.iter().all(|check| check["failures"] == 0),
        "trained draft checks failed: {checks:?}"
    );
    Ok(())
}

fn check_features(
    backend: &mut CudaBackend,
    features: &FeatureRows<CudaBuffer>,
    source: &Value,
) -> TestResult<Vec<Value>> {
    let projected = read(backend, features.diagnostic_projected_context())?;
    let mut checks = vec![evidence::compare(
        "projected_context",
        &projected,
        &values(&source["projected_context"]),
        HIDDEN_TOLERANCE,
    )];
    for layer in 0..features.layer_count() {
        let span = features.layer_prefix(layer, features.rows())?;
        for (name, buffer) in [("keys", span.keys()), ("values", span.values())] {
            let expected = token_major(&source["feature_kv"][layer][name]);
            checks.push(evidence::compare(
                &format!("feature_{layer}_{name}"),
                &read(backend, buffer)?,
                &expected,
                HIDDEN_TOLERANCE,
            ));
        }
    }
    Ok(checks)
}

fn token_major(tensor: &Value) -> Vec<f32> {
    let source = values(tensor);
    let heads = tensor["shape"][1].as_u64().unwrap() as usize;
    let rows = tensor["shape"][2].as_u64().unwrap() as usize;
    let width = tensor["shape"][3].as_u64().unwrap() as usize;
    let mut output = Vec::with_capacity(source.len());
    for row in 0..rows {
        for head in 0..heads {
            let start = (head * rows + row) * width;
            output.extend_from_slice(&source[start..start + width]);
        }
    }
    output
}

fn values(tensor: &Value) -> Vec<f32> {
    tensor["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap() as f32)
        .collect()
}

fn read(backend: &mut CudaBackend, buffer: &CudaBuffer) -> TestResult<Vec<f32>> {
    let snapshot = backend.download_buffer(buffer)?;
    Ok(snapshot
        .bytes()
        .chunks_exact(4)
        .map(|value| f32::from_le_bytes(value.try_into().unwrap()))
        .collect())
}

fn head_reference(target: &Path, hidden: &[f32]) -> TestResult<Vec<f32>> {
    let gguf = Gguf::open(target)?;
    let tensor = gguf.tensor("output.weight").ok_or("missing target head")?;
    assert_eq!(tensor.dtype, GgmlType::Q6_K);
    let shape = QuantMatrix::new(
        tensor.shape[1] as usize,
        tensor.shape[0] as usize,
        QuantFormat::Q6K,
    )?;
    let mut backend = CpuBackend::with_q8_1_activations();
    let weights = backend.upload(shape.layout()?, &gguf.tensor_data("output.weight")?)?;
    let mut output = backend.allocate(BufferLayout::f32(shape.rows())?)?;
    head_rows(&mut backend, &weights, &mut output, shape, hidden)
}

fn head_rows(
    backend: &mut CpuBackend,
    weights: &leone::CpuBuffer,
    output: &mut leone::CpuBuffer,
    shape: QuantMatrix,
    hidden: &[f32],
) -> TestResult<Vec<f32>> {
    let mut expected = Vec::new();
    for row in hidden.chunks_exact(shape.columns()) {
        let input = upload(backend, row)?;
        backend.gemv(weights, &input, output, shape)?;
        let start = expected.len();
        expected.resize(start + shape.rows(), 0.0);
        backend.read_f32(output, &mut expected[start..])?;
    }
    Ok(expected)
}
