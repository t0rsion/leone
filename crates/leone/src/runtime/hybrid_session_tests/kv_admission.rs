use super::*;
use crate::kv::{KvAppendRange, KvGraphRevision};
use crate::scheduler::{ContinuousScheduler, SessionMemoryLedger, SessionMemoryReservation};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[derive(Debug, PartialEq, Eq)]
struct KvMetadata {
    position: usize,
    shape: AttentionShape,
    revision: u64,
    graph_revision: Option<KvGraphRevision>,
    pending: Option<KvAppendRange>,
    committed_spans: Vec<(usize, usize, bool)>,
    container_bytes: u64,
}

#[derive(Debug, PartialEq, Eq)]
struct LiveAccounting {
    live_bytes: u64,
    live_allocations: u64,
    reserved_bytes: u64,
    kv_live_bytes: u64,
    kv_live_allocations: u64,
}

struct TrackedSessionAllocation {
    _allocation: crate::scheduler::SessionAllocation,
    live: Arc<AtomicU64>,
    bytes: u64,
}

impl Drop for TrackedSessionAllocation {
    fn drop(&mut self) {
        self.live.fetch_sub(self.bytes, Ordering::SeqCst);
    }
}

fn tracked_context(
    reservation: &SessionMemoryReservation,
) -> (crate::AllocationContext, Arc<AtomicU64>) {
    let live = Arc::new(AtomicU64::new(0));
    let owner = reservation.clone();
    let counter = Arc::clone(&live);
    let context = crate::AllocationContext::new(move |_class, bytes| {
        let allocation = owner.allocate(bytes)?;
        counter.fetch_add(bytes, Ordering::SeqCst);
        Ok(Some(Box::new(TrackedSessionAllocation {
            _allocation: allocation,
            live: Arc::clone(&counter),
            bytes,
        }) as crate::backend::AllocationCharge))
    });
    (context, live)
}

fn kv_metadata(session: &GenerationSession<CpuBackend>) -> KvMetadata {
    let Some(SequenceState::Hybrid(state)) = session.state.as_ref() else {
        panic!("hybrid session state");
    };
    let attention = state.attention();
    KvMetadata {
        position: attention.position,
        shape: attention.shape,
        revision: attention.revision(),
        graph_revision: attention.graph_revision,
        pending: attention.pending_range(),
        committed_spans: attention.committed_spans().collect(),
        container_bytes: attention.container_bytes().unwrap(),
    }
}

fn live_accounting(runtime: &Runtime<CpuBackend>) -> LiveAccounting {
    let accounting = runtime.backend.memory_accounting();
    let kv = accounting.class(MemoryClass::KvCache);
    LiveAccounting {
        live_bytes: accounting.live_bytes,
        live_allocations: accounting.live_allocations,
        reserved_bytes: accounting.reserved_bytes,
        kv_live_bytes: kv.live_bytes,
        kv_live_allocations: kv.live_allocations,
    }
}

fn ready_owned_session(
    runtime: &mut Runtime<CpuBackend>,
    reservation: &SessionMemoryReservation,
    prompt: &[u32],
) -> (GenerationSession<CpuBackend>, Arc<AtomicU64>) {
    let (context, live) = tracked_context(reservation);
    let mut scope = runtime.allocation_scope(&context).unwrap();
    let mut session = GenerationSession::new();
    let ready = ready_prefill(&mut scope, &mut session, prompt);
    scope.finish_prefill(ready, &mut session).unwrap();
    drop(scope);
    (session, live)
}

fn batch_workspace(runtime: &mut Runtime<CpuBackend>) -> RowWorkspace<CpuBackend> {
    RowWorkspace::new(
        &mut runtime.backend,
        &runtime.model.weights,
        &runtime.staging,
        NonZeroUsize::new(2).unwrap(),
        crate::backend::LogitRows::All,
    )
    .unwrap()
}

fn probe_bytes(runtime: &Runtime<CpuBackend>) -> u64 {
    tracked_bytes(runtime).saturating_mul(2).saturating_add(4)
}

fn kv_growth_tokens_for(
    runtime: &Runtime<CpuBackend>,
    session: &GenerationSession<CpuBackend>,
) -> usize {
    let Some(SequenceState::Hybrid(state)) = session.state.as_ref() else {
        panic!("hybrid session state");
    };
    let remaining = state
        .attention()
        .shape
        .max_context()
        .saturating_sub(state.position());
    runtime.model.kv_growth_tokens().min(remaining)
}

fn u32_layout(bytes: u64) -> BufferLayout {
    let elements = usize::try_from(bytes.saturating_add(3) / 4).unwrap();
    BufferLayout::u32(elements).unwrap()
}

fn pressure_buffer(
    runtime: &mut Runtime<CpuBackend>,
    reservation: &SessionMemoryReservation,
    bytes: u64,
) -> crate::CpuBuffer {
    let layout = u32_layout(bytes);
    let context = reservation.allocation_context();
    let mut backend = context.enter_backend(&mut runtime.backend).unwrap();
    backend
        .allocate_classified(layout, MemoryClass::ContractBuffer)
        .unwrap()
}

fn admit_cpu_scratch(
    runtime: &Runtime<CpuBackend>,
    ledger: &SessionMemoryLedger,
) -> (ContinuousScheduler, SessionMemoryReservation, u64, u64) {
    // CPU row fallbacks allocate temporary scratch on every call. Promise
    // that scratch before filling the budget; KV growth still charges its
    // own owner, which has no unused promise.
    let mut policy = hybrid_service_policy();
    policy.session_state_bytes = probe_bytes(runtime);
    let limit = policy.session_state_bytes * 8;
    policy.max_reserved_kv_bytes = limit;
    let mut scheduler = ContinuousScheduler::new(policy).unwrap();
    scheduler.bind_memory_ledger(ledger.clone()).unwrap();
    let id = crate::scheduler::RequestId(101);
    let outcome = scheduler
        .admit(
            crate::scheduler::RequestSpec {
                memory_plan: None,
                id,
                arrival_ns: 0,
                prompt_tokens: 1,
                prefix_reused_tokens: 0,
                decode_width: std::num::NonZeroU32::MIN,
                session_state_copies: std::num::NonZeroU64::MIN,
                max_output_tokens: 1,
                priority: 1,
                deadline_ns: None,
            },
            0,
        )
        .unwrap();
    let crate::scheduler::AdmissionOutcome::Admitted { reserved_kv_bytes } = outcome else {
        panic!("CPU scratch admission rejected");
    };
    (
        scheduler,
        ledger.reservation(id).unwrap(),
        limit,
        reserved_kv_bytes,
    )
}

fn admission_backend_error(error: &crate::RowKvAdmissionError) -> &BackendError {
    let source = match &error.source {
        RuntimeError::SessionFailure { source, .. } => source.as_ref(),
        source => source,
    };
    match source {
        RuntimeError::Backend(source) => source,
        RuntimeError::HybridState(crate::HybridStateError::Backend(source)) => source,
        source => panic!("unexpected admission error: {source:?}"),
    }
}

fn isolated_decode(gguf: &leone_gguf::Gguf) -> (u32, Vec<BufferSnapshot>) {
    let mut runtime = fixture_runtime(gguf);
    let mut session = fixture_session(&mut runtime, &[1]);
    let token = runtime
        .advance_hybrid_greedy_session(&mut session, 3, LogitDigests::Disabled)
        .unwrap()
        .0;
    (token, fingerprint(&mut runtime, &session))
}

fn assert_unchanged(
    runtime: &Runtime<CpuBackend>,
    session: &GenerationSession<CpuBackend>,
    metadata: &KvMetadata,
    live: &LiveAccounting,
) {
    assert_eq!(&kv_metadata(session), metadata);
    assert_eq!(&live_accounting(runtime), live);
    let Some(SequenceState::Hybrid(state)) = session.state.as_ref() else {
        panic!("hybrid session state");
    };
    assert!(state.require_healthy().is_ok());
}

fn run_budget_failure_case(gguf: &leone_gguf::Gguf, healthy_first: bool) {
    let mut runtime = fixture_runtime(gguf);
    let ledger = SessionMemoryLedger::new();
    let (_scheduler, healthy_reservation, budget, healthy_promise) =
        admit_cpu_scratch(&runtime, &ledger);
    let failing_reservation = ledger.test_reservation(crate::scheduler::RequestId(102));
    let pressure_reservation = ledger.test_reservation(crate::scheduler::RequestId(103));
    let (mut healthy, healthy_live) = ready_owned_session(&mut runtime, &healthy_reservation, &[1]);
    let (mut failing, failing_live) = ready_owned_session(&mut runtime, &failing_reservation, &[1]);
    runtime
        .reserve_hybrid_decode(&mut healthy, NonZeroUsize::MIN)
        .unwrap();
    let _workspace = batch_workspace(&mut runtime);
    let healthy_metadata = kv_metadata(&healthy);
    let failing_metadata = kv_metadata(&failing);
    let healthy_charge = healthy_live.load(Ordering::SeqCst);
    assert!(healthy_charge < healthy_promise);
    let failing_charge = failing_live.load(Ordering::SeqCst);
    let live_before_pressure = live_accounting(&runtime);
    let growth_bytes = kv_token_bytes(&runtime) * kv_growth_tokens_for(&runtime, &failing) as u64;
    let pressure_bytes = budget - ledger.total_bytes();
    assert!(pressure_bytes.is_multiple_of(4));
    let pressure = pressure_buffer(&mut runtime, &pressure_reservation, pressure_bytes);
    assert_eq!(ledger.total_bytes(), budget);
    let live_before = live_accounting(&runtime);
    let error = if healthy_first {
        let mut rows = [
            (&mut healthy, NonZeroUsize::MIN),
            (&mut failing, NonZeroUsize::MIN),
        ];
        runtime.prepare_hybrid_batch_kv(&mut rows).unwrap_err()
    } else {
        let mut rows = [
            (&mut failing, NonZeroUsize::MIN),
            (&mut healthy, NonZeroUsize::MIN),
        ];
        runtime.prepare_hybrid_batch_kv(&mut rows).unwrap_err()
    };
    assert_eq!(error.row, if healthy_first { 1 } else { 0 });
    assert!(matches!(
        admission_backend_error(&error),
        BackendError::Memory(crate::MemoryError::BudgetExceeded { .. })
    ));
    assert_eq!(
        error.session_failure_effect(),
        SessionFailureEffect::Unchanged
    );
    assert_eq!(
        error.source.session_failure_effect(),
        Some(SessionFailureEffect::Unchanged)
    );
    assert_unchanged(&runtime, &healthy, &healthy_metadata, &live_before);
    assert_unchanged(&runtime, &failing, &failing_metadata, &live_before);
    assert_eq!(ledger.total_bytes(), budget);
    assert_eq!(healthy_live.load(Ordering::SeqCst), healthy_charge);
    assert_eq!(failing_live.load(Ordering::SeqCst), failing_charge);
    let expected = isolated_decode(gguf);
    let live_before_healthy = live_accounting(&runtime);
    let healthy_token = runtime
        .advance_hybrid_greedy_session(&mut healthy, 3, LogitDigests::Disabled)
        .unwrap()
        .0;
    assert_eq!(ledger.total_bytes(), budget);
    assert_eq!(healthy_live.load(Ordering::SeqCst), healthy_charge);
    assert_eq!(live_accounting(&runtime), live_before_healthy);
    assert_eq!(healthy.evaluated_tokens(), &[1, 3]);
    assert_eq!(healthy_token, expected.0);
    assert_eq!(fingerprint(&mut runtime, &healthy), expected.1);
    drop(pressure);
    assert_eq!(live_accounting(&runtime), live_before_pressure);
    assert_eq!(healthy_live.load(Ordering::SeqCst), healthy_charge);
    assert_eq!(failing_live.load(Ordering::SeqCst), failing_charge);
    let live_before_failing = live_accounting(&runtime);
    let live_after_prepare = {
        let mut rows = [(&mut failing, NonZeroUsize::MIN)];
        runtime.prepare_hybrid_batch_kv(&mut rows).unwrap();
        live_accounting(&runtime)
    };
    assert_eq!(
        live_after_prepare.live_bytes - live_before_failing.live_bytes,
        growth_bytes
    );
    assert_eq!(
        failing_live.load(Ordering::SeqCst),
        failing_charge + growth_bytes
    );
    let failing_token = runtime
        .advance_hybrid_greedy_session(&mut failing, 3, LogitDigests::Disabled)
        .unwrap()
        .0;
    assert_eq!(failing.evaluated_tokens(), &[1, 3]);
    assert_eq!(failing_token, expected.0);
    assert_eq!(fingerprint(&mut runtime, &failing), expected.1);
}

#[test]
fn hybrid_batch_kv_budget_failure_reports_row_and_restores_both_orders() {
    with_fixture(|gguf| {
        run_budget_failure_case(gguf, true);
        run_budget_failure_case(gguf, false);
    });
}

#[test]
fn hybrid_batch_kv_allocator_failure_rolls_back_partial_later_row() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let ledger = SessionMemoryLedger::new();
        let first_reservation = ledger.test_reservation(crate::scheduler::RequestId(111));
        let second_reservation = ledger.test_reservation(crate::scheduler::RequestId(112));
        let (mut first, first_live) = ready_owned_session(&mut runtime, &first_reservation, &[1]);
        let (mut second, second_live) =
            ready_owned_session(&mut runtime, &second_reservation, &[1]);
        let _workspace = batch_workspace(&mut runtime);
        let first_metadata = kv_metadata(&first);
        let second_metadata = kv_metadata(&second);
        let live_before = live_accounting(&runtime);
        let ledger_before = ledger.total_bytes();
        let first_charge = first_live.load(Ordering::SeqCst);
        let second_charge = second_live.load(Ordering::SeqCst);
        let attention_layers = runtime
            .model
            .weights
            .hybrid_layers()
            .unwrap()
            .0
            .slots()
            .iter()
            .filter(|slot| matches!(slot, crate::model::HybridLayerSlot::FullAttention { .. }))
            .count();
        let buffers_per_row = 2 * attention_layers;
        runtime.backend.fail_allocations_after(buffers_per_row + 1);
        let error = {
            let mut rows = [
                (&mut first, NonZeroUsize::MIN),
                (&mut second, NonZeroUsize::MIN),
            ];
            runtime.prepare_hybrid_batch_kv(&mut rows).unwrap_err()
        };
        runtime.backend.clear_allocation_failure();
        assert_eq!(error.row, 1);
        assert!(matches!(
            admission_backend_error(&error),
            BackendError::Operation {
                operation: "allocate CPU buffer",
                message,
            } if message == "injected allocation failure"
        ));
        assert_eq!(
            error.session_failure_effect(),
            SessionFailureEffect::Unchanged
        );
        assert_unchanged(&runtime, &first, &first_metadata, &live_before);
        assert_unchanged(&runtime, &second, &second_metadata, &live_before);
        assert_eq!(ledger.total_bytes(), ledger_before);
        assert_eq!(first_live.load(Ordering::SeqCst), first_charge);
        assert_eq!(second_live.load(Ordering::SeqCst), second_charge);
    });
}

#[test]
fn hybrid_batch_kv_success_prepares_each_row_once() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let ledger = SessionMemoryLedger::new();
        let first_reservation = ledger.test_reservation(crate::scheduler::RequestId(121));
        let second_reservation = ledger.test_reservation(crate::scheduler::RequestId(122));
        let (mut first, first_live) = ready_owned_session(&mut runtime, &first_reservation, &[1]);
        let (mut second, second_live) =
            ready_owned_session(&mut runtime, &second_reservation, &[1]);
        let mut workspace = batch_workspace(&mut runtime);
        let before = runtime.backend.memory_accounting();
        let growth_bytes = kv_token_bytes(&runtime) * kv_growth_tokens_for(&runtime, &first) as u64;
        let first_charge = first_live.load(Ordering::SeqCst);
        let second_charge = second_live.load(Ordering::SeqCst);
        let attention_layers = runtime
            .model
            .weights
            .hybrid_layers()
            .unwrap()
            .0
            .slots()
            .iter()
            .filter(|slot| matches!(slot, crate::model::HybridLayerSlot::FullAttention { .. }))
            .count();
        let after_prepare = {
            let mut rows = [
                (&mut first, NonZeroUsize::MIN),
                (&mut second, NonZeroUsize::MIN),
            ];
            runtime.prepare_hybrid_batch_kv(&mut rows).unwrap();
            runtime.backend.memory_accounting()
        };
        assert_eq!(
            after_prepare.live_bytes - before.live_bytes,
            growth_bytes * 2
        );
        assert_eq!(
            after_prepare.allocations - before.allocations,
            u64::try_from(4 * attention_layers).unwrap()
        );
        assert_eq!(
            first_live.load(Ordering::SeqCst),
            first_charge + growth_bytes
        );
        assert_eq!(
            second_live.load(Ordering::SeqCst),
            second_charge + growth_bytes
        );
        assert!(kv_metadata(&first).pending.is_some());
        assert!(kv_metadata(&second).pending.is_some());
        let allocations_after_prepare = runtime.backend.memory_accounting();
        {
            let mut rows = [
                (&mut first, NonZeroUsize::MIN),
                (&mut second, NonZeroUsize::MIN),
            ];
            runtime.prepare_hybrid_batch_kv(&mut rows).unwrap();
        }
        assert_eq!(
            runtime.backend.memory_accounting(),
            allocations_after_prepare
        );
        let live_after_prepare = live_accounting(&runtime);
        let ledger_after_prepare = ledger.total_bytes();
        let forward = {
            let first_state = match first.state.as_mut().unwrap() {
                SequenceState::Hybrid(state) => state,
                _ => panic!("hybrid session state"),
            };
            let second_state = match second.state.as_mut().unwrap() {
                SequenceState::Hybrid(state) => state,
                _ => panic!("hybrid session state"),
            };
            let mut sequences = [first_state, second_state];
            forward_rows(
                &mut runtime.backend,
                &runtime.model.weights,
                RowPlan::Decode {
                    sequences: &mut sequences,
                },
                &mut workspace,
                &[3, 3],
            )
        };
        forward.unwrap();
        let after_forward = runtime.backend.memory_accounting();
        // Reference CPU row kernels allocate temporary ContractBuffer
        // scratch even after workspace admission. None may grow KV.
        assert_eq!(
            after_forward.class(MemoryClass::KvCache),
            allocations_after_prepare.class(MemoryClass::KvCache)
        );
        assert_eq!(live_accounting(&runtime), live_after_prepare);
        assert_eq!(ledger.total_bytes(), ledger_after_prepare);
        assert_eq!(kv_metadata(&first).position, 2);
        assert_eq!(kv_metadata(&second).position, 2);
    });
}
