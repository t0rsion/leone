use leone::scheduler::{
    AdmissionOutcome, ContinuousScheduler, RequestId, RequestSpec, SchedulerPolicy,
    SessionMemoryLedger,
};
use leone::{
    Backend, DecodeExecution, GenerateOptions, GenerationCheckpoint, GenerationSession,
    HostStaging, KvCacheDtype, MemoryAccounting, MemoryClass, PrefillProgress, Runtime,
};
use leone_cuda::CudaBackend;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::error::Error;
use std::num::{NonZeroU32, NonZeroU64};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const HEX: &str =
    include_str!("../../../research/oracle/fixtures/qwen35-head256-four-layer-gguf.hex");
const MANIFEST: &str =
    include_str!("../../../research/oracle/fixtures/qwen35-head256-four-layer-manifest.json");
const PROMPT: [u32; 4] = [1, 7, 3, 9];
const REQUEST: RequestId = RequestId(1);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> TestResult<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let bytes: Vec<u8> = HEX
            .trim()
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| Ok(u8::from_str_radix(std::str::from_utf8(pair)?, 16)?))
            .collect::<TestResult<_>>()?;
        let manifest: Value = serde_json::from_str(MANIFEST)?;
        assert_eq!(bytes.len() as u64, manifest["fixtures"][0]["bytes"]);
        assert_eq!(
            format!("{:x}", Sha256::digest(&bytes)),
            manifest["fixtures"][0]["sha256"].as_str().unwrap()
        );
        let path = std::env::temp_dir().join(format!(
            "leone-kv-admission-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::write(&path, bytes)?;
        Ok(Self(path))
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn admission(
    runtime: &Runtime<CudaBackend>,
) -> TestResult<(ContinuousScheduler, SessionMemoryLedger)> {
    let model = runtime.model();
    let mut scheduler = ContinuousScheduler::new(SchedulerPolicy {
        max_active_requests: 1,
        max_queued_requests: 1,
        max_batch_requests: 1,
        max_reserved_kv_bytes: u64::MAX,
        kv_bytes_per_token: model.kv_bytes_per_token(KvCacheDtype::F16)?,
        session_state_bytes: model.session_state_bytes()?,
        request_memory: Default::default(),
        kv_page_tokens: u64::try_from(model.kv_growth_tokens())?,
        max_prompt_tokens: 64,
        max_output_tokens: 16,
        service_quantum_tokens: 1,
        prefill_chunk_tokens: 4,
        urgent_window_ns: 1,
        max_prefix_credit_tokens: 64,
    })?;
    let ledger = SessionMemoryLedger::new();
    scheduler.bind_memory_ledger(ledger.clone())?;
    assert!(matches!(
        scheduler.admit(
            RequestSpec {
                memory_plan: Some(leone::scheduler::SessionMemoryPlan::children(
                    NonZeroU64::MIN
                )),
                id: REQUEST,
                arrival_ns: 0,
                prompt_tokens: u64::try_from(PROMPT.len())?,
                prefix_reused_tokens: 0,
                decode_width: NonZeroU32::MIN,
                session_state_copies: NonZeroU64::new(3).unwrap(),
                max_output_tokens: 16,
                priority: 1,
                deadline_ns: None,
            },
            0,
        )?,
        AdmissionOutcome::Admitted { .. }
    ));
    Ok((scheduler, ledger))
}

fn prefill(runtime: &mut Runtime<CudaBackend>) -> TestResult<GenerationSession<CudaBackend>> {
    let mut session = GenerationSession::new();
    let mut options = GenerateOptions::greedy(1);
    options.decode_execution = DecodeExecution::Eager;
    options.kv_cache_dtype = KvCacheDtype::F16;
    let mut pending = runtime.begin_prefill(&mut session, &PROMPT, options)?;
    loop {
        let budget = pending.minimum_budget();
        match runtime.advance_prefill(pending, budget, || false)? {
            PrefillProgress::Pending(next) => pending = next,
            PrefillProgress::Ready(ready) => {
                runtime.finish_prefill(ready, &mut session)?;
                return Ok(session);
            }
            PrefillProgress::Cancelled(_) => panic!("prefill was cancelled"),
        }
    }
}

fn charged_prefill(
    runtime: &mut Runtime<CudaBackend>,
    context: &leone::AllocationContext,
) -> TestResult<GenerationSession<CudaBackend>> {
    let mut scope = runtime.allocation_scope(context)?;
    prefill(&mut scope)
}

fn tracked_bytes(accounting: &MemoryAccounting, staging: &HostStaging) -> u64 {
    let host = staging.snapshot();
    accounting.live_bytes + accounting.reserved_bytes + host.live_bytes + host.reserved_bytes
}

fn prefix_checkpoint(
    runtime: &mut Runtime<CudaBackend>,
    source: &GenerationSession<CudaBackend>,
) -> TestResult<GenerationCheckpoint> {
    let session = runtime.fork_session_prefix(source, 1)?;
    let checkpoint = session.checkpoint();
    drop(session);
    runtime.synchronize()?;
    Ok(checkpoint)
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn session_drop_keeps_admission_charge_until_cuda_releases_span_owners() -> TestResult {
    let fixture = Fixture::new()?;
    let staging = HostStaging::unlimited();
    let mut runtime = Runtime::load_with_host_staging(CudaBackend::new(0)?, &fixture.0, &staging)?;
    let baseline = runtime.backend().memory_accounting();
    let baseline_bytes = tracked_bytes(&baseline, &staging);
    let (mut scheduler, ledger) = admission(&runtime)?;
    let reservation = ledger.reservation(REQUEST).unwrap();
    let context = reservation.allocation_context();
    let source = charged_prefill(&mut runtime, &context)?;
    let session = runtime.fork_session_prefix(&source, PROMPT.len() - 1)?;
    drop(source);
    assert!(
        ledger.peak_bytes()
            >= runtime.backend().memory_accounting().peak_live_bytes - baseline.live_bytes
    );
    scheduler.cancel(REQUEST)?;
    assert_eq!(
        scheduler.reserved_kv_bytes(),
        tracked_bytes(&runtime.backend().memory_accounting(), &staging) - baseline_bytes
    );
    drop(session);
    let retained = runtime.backend().memory_accounting();
    assert!(retained.class(MemoryClass::KvCache).live_bytes > 0);
    assert_eq!(
        scheduler.reserved_kv_bytes(),
        tracked_bytes(&retained, &staging) - baseline_bytes
    );
    runtime.synchronize()?;
    let synchronized = runtime.backend().memory_accounting();
    assert_eq!(synchronized.class(MemoryClass::KvCache).live_bytes, 0);
    assert_eq!(
        ledger.total_bytes(),
        tracked_bytes(&synchronized, &staging) - baseline_bytes
    );
    drop(runtime);
    assert_eq!(ledger.total_bytes(), 0);
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn checkpoint_restore_keeps_speculative_kv_charged_until_cuda_releases_it() -> TestResult {
    let fixture = Fixture::new()?;
    let staging = HostStaging::unlimited();
    let mut runtime = Runtime::load_with_host_staging(CudaBackend::new(0)?, &fixture.0, &staging)?;
    let baseline = runtime.backend().memory_accounting();
    let baseline_bytes = tracked_bytes(&baseline, &staging);
    let (mut scheduler, ledger) = admission(&runtime)?;
    let reservation = ledger.reservation(REQUEST).unwrap();
    let context = reservation.allocation_context();
    let source = charged_prefill(&mut runtime, &context)?;
    let checkpoint = prefix_checkpoint(&mut runtime, &source)?;
    let before = runtime.backend().memory_accounting();
    let mut session = runtime.fork_session_prefix(&source, PROMPT.len() - 1)?;
    scheduler.cancel(REQUEST)?;
    session.restore(checkpoint);
    assert!(session.evaluated_tokens().is_empty());
    let restored = runtime.backend().memory_accounting();
    assert!(
        restored.class(MemoryClass::KvCache).live_bytes
            > before.class(MemoryClass::KvCache).live_bytes
    );
    assert!(ledger.peak_bytes() >= restored.peak_live_bytes - baseline.live_bytes);
    assert_eq!(
        scheduler.reserved_kv_bytes(),
        tracked_bytes(&restored, &staging) - baseline_bytes
    );
    drop(session);
    drop(source);
    assert_eq!(
        scheduler.reserved_kv_bytes(),
        tracked_bytes(&runtime.backend().memory_accounting(), &staging) - baseline_bytes
    );
    runtime.synchronize()?;
    let synchronized = runtime.backend().memory_accounting();
    assert_eq!(synchronized.class(MemoryClass::KvCache).live_bytes, 0);
    assert_eq!(
        ledger.total_bytes(),
        tracked_bytes(&synchronized, &staging) - baseline_bytes
    );
    drop(runtime);
    assert_eq!(ledger.total_bytes(), 0);
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn row_workspace_readback_stays_charged_until_backend_drop() -> TestResult {
    let (ledger, context) = readback_reservation()?;
    let tracker = leone::MemoryTracker::default();
    let mut backend = CudaBackend::with_memory_tracker(0, tracker.clone())?;
    let before = backend.memory_accounting();
    exercise_readback(&mut backend, &context, &ledger, before.live_bytes)?;
    assert_eq!(
        ledger.total_bytes(),
        backend.memory_accounting().live_bytes - before.live_bytes
    );
    drop(backend);
    assert_eq!(ledger.total_bytes(), tracker.snapshot().live_bytes);
    assert_eq!(ledger.total_bytes(), 0);
    Ok(())
}

fn readback_reservation() -> TestResult<(SessionMemoryLedger, leone::AllocationContext)> {
    let fixture = Fixture::new()?;
    let runtime = Runtime::load(CudaBackend::new(0)?, &fixture.0)?;
    let (mut scheduler, ledger) = admission(&runtime)?;
    let context = ledger.reservation(REQUEST).unwrap().allocation_context();
    scheduler.cancel(REQUEST)?;
    Ok((ledger, context))
}

fn exercise_readback(
    backend: &mut CudaBackend,
    context: &leone::AllocationContext,
    ledger: &SessionMemoryLedger,
    baseline: u64,
) -> TestResult {
    let mut backend = context.enter_backend(backend)?;
    let mut source = backend.allocate(leone::BufferLayout::u32(2)?)?;
    backend.write_u32(&mut source, &[1, 7])?;
    for rows in [1, 2] {
        backend.prepare_row_workspace(readback_plan(rows)?)?;
        let actual = backend.memory_accounting();
        assert!(actual.class(MemoryClass::BackendScratch).live_bytes > 0);
        assert_eq!(ledger.total_bytes(), actual.live_bytes - baseline);
        assert!(ledger.peak_bytes() >= actual.peak_live_bytes - baseline);
        let mut values = [0; 2];
        backend.read_u32(&source, &mut values)?;
        assert_eq!(values, [1, 7]);
        assert_eq!(backend.memory_accounting(), actual);
    }
    Ok(())
}

fn readback_plan(rows: usize) -> TestResult<leone::backend::RowWorkspacePlan> {
    Ok(leone::backend::RowWorkspacePlan {
        rows: std::num::NonZeroUsize::new(rows).unwrap(),
        logits: leone::backend::LogitRows::All,
        vocabulary: 32,
        hidden: 8,
        recurrent: leone::RecurrentShape::new(leone::GatedDeltaShape::new(2, 4, 8, 8)?, 4)?,
        attention: leone::AttentionShape::new(2, 1, 8, 16)?,
    })
}
