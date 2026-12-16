use super::*;
use crate::model::hybrid_forward::tests::with_fixture;
use crate::scheduler::{RequestId, SessionMemoryLedger};
use crate::CpuBackend;

#[test]
fn session_position_bytes_match_backend_allocation() {
    let mut backend = CpuBackend::new();
    let before = backend.memory_accounting();
    let shape = AttentionShape::new(1, 1, 4, 8).unwrap();
    let position = KvState::new(&mut backend, 1, shape, KvCacheDtype::F32).unwrap();
    let after = backend.memory_accounting();
    assert_eq!(
        session_position_bytes().unwrap(),
        after.live_bytes - before.live_bytes
    );
    drop(position);
    assert_eq!(backend.memory_accounting().live_bytes, before.live_bytes);
}

pub(super) fn tracked_bytes(runtime: &Runtime<CpuBackend>) -> u64 {
    let device = runtime.backend.memory_accounting();
    let host = runtime.staging.snapshot();
    device.live_bytes + device.reserved_bytes + host.live_bytes + host.reserved_bytes
}

#[track_caller]
fn assert_live_charge(runtime: &Runtime<CpuBackend>, ledger: &SessionMemoryLedger, baseline: u64) {
    assert_eq!(ledger.total_bytes(), tracked_bytes(runtime) - baseline);
}

fn prefill(
    runtime: &mut Runtime<CpuBackend>,
    session: &mut GenerationSession<CpuBackend>,
    prompt: &[u32],
    ledger: &SessionMemoryLedger,
    baseline: u64,
) {
    let options = GenerateOptions {
        kv_cache_dtype: KvCacheDtype::F16,
        decode_execution: DecodeExecution::Eager,
        ..GenerateOptions::greedy(1)
    };
    let mut pending = runtime.begin_prefill(session, prompt, options).unwrap();
    assert_live_charge(runtime, ledger, baseline);
    loop {
        let budget = pending.minimum_budget();
        let progress = runtime.advance_prefill(pending, budget, || false).unwrap();
        assert_live_charge(runtime, ledger, baseline);
        match progress {
            PrefillProgress::Pending(next) => pending = next,
            PrefillProgress::Ready(ready) => {
                runtime.finish_prefill(ready, session).unwrap();
                assert_live_charge(runtime, ledger, baseline);
                return;
            }
            PrefillProgress::Cancelled(_) => panic!("prefill was cancelled"),
        }
    }
}

fn scalar_session_lifetimes(mut runtime: Runtime<CpuBackend>, prompt: &[u32]) {
    let baseline = tracked_bytes(&runtime);
    let device_baseline = runtime.backend.memory_accounting().live_bytes;
    let ledger = SessionMemoryLedger::new();
    let reservation = ledger.test_reservation(RequestId(1));
    let mut session = GenerationSession::new();
    session.bind_memory_reservation(reservation.clone());
    prefill(&mut runtime, &mut session, prompt, &ledger, baseline);
    let mut child = runtime.fork_session(&session).unwrap();
    assert_live_charge(&runtime, &ledger, baseline);
    drop(session);
    assert_live_charge(&runtime, &ledger, baseline);
    let sleeping = runtime.hibernate_session(&mut child).unwrap();
    assert_live_charge(&runtime, &ledger, baseline);
    let awake = runtime.wake_session(&sleeping).unwrap();
    assert_live_charge(&runtime, &ledger, baseline);
    assert!(
        ledger.peak_bytes()
            >= runtime.backend.memory_accounting().peak_live_bytes - device_baseline
    );
    drop(awake);
    drop(sleeping);
    assert_live_charge(&runtime, &ledger, baseline);
    assert_eq!(ledger.total_bytes(), 0);
}

#[test]
fn dense_prefill_fork_and_wake_charge_all_tracked_allocations() {
    scalar_session_lifetimes(
        super::batch_attention_tests::attention_runtime(1, false),
        &[0, 1, 2, 3],
    );
}

#[test]
fn hybrid_prefill_fork_and_wake_charge_all_tracked_allocations() {
    with_fixture(|gguf| {
        scalar_session_lifetimes(
            super::hybrid_session_tests::fixture_runtime(gguf),
            &[1, 7, 3, 9],
        );
    });
}

fn runtime_with_staging_context(backend: CpuBackend, staging: &HostStaging) -> Runtime<CpuBackend> {
    let bytes =
        include_str!("../../../../research/oracle/fixtures/qwen35-head256-four-layer-gguf.hex")
            .trim()
            .as_bytes()
            .chunks_exact(2)
            .map(|digits| u8::from_str_radix(std::str::from_utf8(digits).unwrap(), 16).unwrap())
            .collect::<Vec<_>>();
    let path = std::env::temp_dir().join(format!(
        "leone-runtime-staging-context-{}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    let runtime = Runtime::load_with_host_staging(backend, &path, staging).unwrap();
    std::fs::remove_file(path).unwrap();
    runtime
}

fn assert_scoped_allocation(runtime: &mut Runtime<CpuBackend>, ledger: &SessionMemoryLedger) {
    let before = tracked_bytes(runtime);
    let charge = ledger.total_bytes();
    let buffer = runtime
        .backend
        .allocate(BufferLayout::u32(3).unwrap())
        .unwrap();
    let host = runtime.staging.allocate(23).unwrap();
    assert_eq!(
        ledger.total_bytes() - charge,
        tracked_bytes(runtime) - before
    );
    drop((buffer, host));
    assert_eq!(ledger.total_bytes(), charge);
}

#[test]
fn runtime_scope_restores_distinct_backend_and_preconfigured_staging_contexts() {
    let device_ledger = SessionMemoryLedger::new();
    let host_ledger = SessionMemoryLedger::new();
    let outer_ledger = SessionMemoryLedger::new();
    let inner_ledger = SessionMemoryLedger::new();
    let mut backend = CpuBackend::new();
    *backend.allocation_context().unwrap() = device_ledger
        .test_reservation(RequestId(1))
        .allocation_context();
    let mut staging = HostStaging::unlimited();
    *staging.allocation_context() = host_ledger
        .test_reservation(RequestId(2))
        .allocation_context();
    let mut runtime = runtime_with_staging_context(backend, &staging);
    let outer_context = outer_ledger
        .test_reservation(RequestId(3))
        .allocation_context();
    let inner_context = inner_ledger
        .test_reservation(RequestId(4))
        .allocation_context();
    {
        let mut outer = runtime.allocation_scope(&outer_context).unwrap();
        assert_scoped_allocation(&mut outer, &outer_ledger);
        {
            let mut inner = outer.allocation_scope(&inner_context).unwrap();
            assert_scoped_allocation(&mut inner, &inner_ledger);
        }
        assert_scoped_allocation(&mut outer, &outer_ledger);
    }
    let device_before = runtime.backend.memory_accounting();
    let host_before = staging.snapshot();
    let device_charge = device_ledger.total_bytes();
    let host_charge = host_ledger.total_bytes();
    let buffer = runtime
        .backend
        .allocate(BufferLayout::u32(3).unwrap())
        .unwrap();
    let host = runtime.staging.allocate(23).unwrap();
    assert_eq!(
        host_ledger.total_bytes() - host_charge,
        staging.snapshot().live_bytes - host_before.live_bytes
    );
    assert_eq!(
        device_ledger.total_bytes() - device_charge,
        runtime.backend.memory_accounting().live_bytes - device_before.live_bytes
    );
    drop((buffer, host, runtime, staging));
    assert_eq!(device_ledger.total_bytes(), 0);
    assert_eq!(host_ledger.total_bytes(), 0);
    assert_eq!(outer_ledger.total_bytes(), 0);
    assert_eq!(inner_ledger.total_bytes(), 0);
}

#[test]
fn moved_runtime_binds_pending_prefill_and_isolates_tracker() {
    let ledger = SessionMemoryLedger::new();
    let request_id = RequestId(5);
    let reservation = ledger.test_reservation(request_id);
    let mut runtime = super::batch_attention_tests::attention_runtime(1, false);
    let context = reservation.allocation_context();
    drop(runtime.replace_allocation_contexts(context.into()).unwrap());
    let handle = std::thread::spawn(move || {
        let mut runtime = runtime;
        let baseline = tracked_bytes(&runtime);
        let mut session = GenerationSession::new();
        let options = GenerateOptions {
            kv_cache_dtype: KvCacheDtype::F16,
            decode_execution: DecodeExecution::Eager,
            ..GenerateOptions::greedy(1)
        };
        let pending = runtime
            .begin_prefill(&mut session, &[0, 1, 2, 3], options)
            .unwrap();
        assert_live_charge(&runtime, &ledger, baseline);
        drop(
            runtime
                .replace_allocation_contexts(crate::AllocationContext::default().into())
                .unwrap(),
        );
        drop(session);
        let PrefillProgress::Pending(pending) = runtime
            .advance_prefill(pending, std::num::NonZeroUsize::MIN, || false)
            .unwrap()
        else {
            panic!("prefill completed before cancellation");
        };
        assert_live_charge(&runtime, &ledger, baseline);
        assert!(tracked_bytes(&runtime) > baseline);
        let PrefillProgress::Cancelled(_) = runtime
            .advance_prefill(pending, std::num::NonZeroUsize::MIN, || true)
            .unwrap()
        else {
            panic!("prefill was not cancelled");
        };
        assert_live_charge(&runtime, &ledger, baseline);
        assert_eq!(tracked_bytes(&runtime), baseline);
        assert_live_charge(&runtime, &ledger, baseline);
        assert_eq!(ledger.total_bytes(), 0);

        {
            let context = reservation.allocation_context();
            let mut scope = runtime.allocation_scope(&context).unwrap();
            let mut charged_session = GenerationSession::new();
            charged_session.bind_memory_reservation(reservation.clone());
            prefill(
                &mut scope,
                &mut charged_session,
                &[0, 1, 2, 3],
                &ledger,
                baseline,
            );

            let mut unrelated = CpuBackend::new();
            let before_ledger = ledger.total_bytes();
            let before_unrelated = unrelated.memory_accounting();
            let allocation = unrelated
                .allocate_classified(BufferLayout::u32(1).unwrap(), MemoryClass::Activation)
                .unwrap();
            let after_unrelated = unrelated.memory_accounting();
            assert!(after_unrelated.live_bytes > before_unrelated.live_bytes);
            assert_eq!(ledger.total_bytes(), before_ledger);
            drop(allocation);
            assert_eq!(
                unrelated.memory_accounting().live_bytes,
                before_unrelated.live_bytes
            );

            drop(charged_session);
            assert_live_charge(&scope, &ledger, baseline);
            assert_eq!(tracked_bytes(&scope), baseline);
        }

        drop(runtime);
        drop(reservation);
        ledger
    });
    let ledger = handle.join().unwrap();
    assert_eq!(ledger.total_bytes(), 0);
    assert!(ledger.reservation(request_id).is_none());
}

/// Counts live and peak bytes of every charge except KV cache storage.
#[derive(Default)]
struct NonKvMeter {
    live: std::sync::atomic::AtomicU64,
    peak: std::sync::atomic::AtomicU64,
}

struct NonKvCharge(std::sync::Arc<NonKvMeter>, u64);

impl Drop for NonKvCharge {
    fn drop(&mut self) {
        self.0
            .live
            .fetch_sub(self.1, std::sync::atomic::Ordering::SeqCst);
    }
}

fn non_kv_context(meter: &std::sync::Arc<NonKvMeter>) -> crate::AllocationContext {
    let meter = std::sync::Arc::clone(meter);
    crate::AllocationContext::new(move |class, bytes| {
        if class == MemoryClass::KvCache {
            return Ok(None);
        }
        let ordering = std::sync::atomic::Ordering::SeqCst;
        let live = meter.live.fetch_add(bytes, ordering) + bytes;
        meter.peak.fetch_max(live, ordering);
        Ok(Some(
            Box::new(NonKvCharge(std::sync::Arc::clone(&meter), bytes))
                as crate::backend::AllocationCharge,
        ))
    })
}

#[test]
fn dense_chunked_request_stays_within_its_reserved_request_workspace() {
    const CHUNK: usize = 8;
    const LIMIT: usize = 24;
    let prompts = [
        1,
        4,
        CHUNK - 1,
        CHUNK,
        CHUNK + 1,
        2 * CHUNK - 1,
        LIMIT - 1,
        LIMIT,
    ];
    for prompt_tokens in prompts {
        let mut runtime = super::batch_attention_tests::attention_runtime(1, false);
        runtime.backend.enable_prefill_routing_stub();
        runtime
            .set_sequence_context_limit(NonZeroUsize::new(LIMIT).unwrap())
            .unwrap();
        let bound = runtime
            .reserve_request_workspaces(NonZeroUsize::MIN, NonZeroUsize::new(CHUNK).unwrap())
            .unwrap();
        let promise = |tokens: usize| bound.request.bytes(tokens as u64).unwrap();
        assert!(promise(4) < promise(CHUNK));
        assert_eq!(
            promise(LIMIT),
            bound.request.fixed_bytes + (2 * CHUNK as u64 - 1) * bound.request.prefill_row_bytes
        );
        let meter = std::sync::Arc::new(NonKvMeter::default());
        let context = non_kv_context(&meter);
        let mut scope = runtime.allocation_scope(&context).unwrap();
        let prompt: Vec<u32> = (0..prompt_tokens).map(|index| index as u32 % 7).collect();
        let options = GenerateOptions {
            kv_cache_dtype: KvCacheDtype::F16,
            decode_execution: DecodeExecution::Eager,
            prefill_chunk_tokens: CHUNK,
            ..GenerateOptions::greedy(1)
        };
        let mut session = GenerationSession::new();
        scope
            .generate_session_tokens(&mut session, &prompt, options, |_| Ok(()), || false)
            .unwrap();
        assert_eq!(scope.prefill_method(), PrefillMethod::ChunkedGpu);
        let peak = meter.peak.load(std::sync::atomic::Ordering::SeqCst);
        assert!(
            peak > 0,
            "prompt {prompt_tokens}: the request charged nothing"
        );
        assert!(
            peak <= promise(prompt_tokens),
            "prompt {prompt_tokens}: non-KV peak {peak} exceeds request promise {}",
            promise(prompt_tokens)
        );
    }
}
