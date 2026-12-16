use super::*;

#[test]
fn hybrid_continuation_prefill_tracks_source_and_candidate_recurrent_peak() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut source = fixture_session(&mut runtime, &[1, 7]);
        let before = runtime
            .backend
            .memory_accounting()
            .class(MemoryClass::RecurrentState);
        assert!(before.live_bytes > 0);
        assert!(before.live_allocations > 0);
        assert_eq!(before.peak_live_bytes, before.live_bytes);

        let pending = runtime
            .begin_prefill(&mut source, &[1, 7, 3], options(1))
            .unwrap();
        let during = runtime
            .backend
            .memory_accounting()
            .class(MemoryClass::RecurrentState);
        assert!(source.is_empty());
        assert_eq!(during.live_bytes, before.live_bytes);
        assert_eq!(during.live_allocations, before.live_allocations);
        assert_eq!(
            during.peak_live_bytes,
            before
                .peak_live_bytes
                .checked_add(before.live_bytes)
                .unwrap()
        );

        drop(pending);
        assert_eq!(
            runtime
                .backend
                .memory_accounting()
                .class(MemoryClass::RecurrentState)
                .live_bytes,
            0
        );
    });
}

#[test]
fn hybrid_capture_rebinds_snapshot_staging_to_runtime_owner() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let source = fixture_session(&mut runtime, &[1, 7]);
        let baseline = tracked_bytes(&runtime);
        let before_backend = runtime.backend.memory_accounting();
        let before_staging = runtime.staging.snapshot();
        let request_id = crate::scheduler::RequestId(30);
        let ledger = crate::scheduler::SessionMemoryLedger::new();
        let reservation = ledger.test_reservation(request_id);
        assert_eq!(ledger.total_bytes(), 0);

        let snapshot = {
            let context = reservation.allocation_context();
            let mut scope = runtime.allocation_scope(&context).unwrap();
            scope.capture_session(&source).unwrap()
        };
        let after_backend = runtime.backend.memory_accounting();
        let after_staging = runtime.staging.snapshot();
        let actual_live = tracked_bytes(&runtime) - baseline;
        let backend_peak = after_backend.peak_owned_and_reserved_bytes.saturating_sub(
            before_backend
                .live_bytes
                .saturating_add(before_backend.reserved_bytes),
        );
        let staging_peak = after_staging.peak_owned_and_reserved_bytes.saturating_sub(
            before_staging
                .live_bytes
                .saturating_add(before_staging.reserved_bytes),
        );
        assert_eq!(ledger.total_bytes(), actual_live);
        assert!(ledger.peak_bytes() >= backend_peak);
        assert!(ledger.peak_bytes() >= staging_peak);

        drop(snapshot);
        assert_eq!(tracked_bytes(&runtime), baseline);
        assert_eq!(ledger.total_bytes(), 0);
        drop(reservation);
        assert!(ledger.reservation(request_id).is_none());
    });
}

#[test]
fn hybrid_fresh_continuation_prefill_peak_fits_scheduler_charge() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let tracked_baseline = tracked_bytes(&runtime);
        let device_baseline = runtime.backend.memory_accounting().live_bytes;
        let request_id = crate::scheduler::RequestId(1);
        let ledger = crate::scheduler::SessionMemoryLedger::new();
        let session_state_bytes = runtime.model.session_state_bytes().unwrap();
        let kv_bytes_per_token = runtime.model.kv_bytes_per_token(KvCacheDtype::F32).unwrap();
        let page_tokens = u64::try_from(runtime.model.kv_growth_tokens()).unwrap();
        let mut scheduler =
            crate::scheduler::ContinuousScheduler::new(crate::scheduler::SchedulerPolicy {
                max_active_requests: 2,
                max_queued_requests: 2,
                max_batch_requests: 1,
                max_reserved_kv_bytes: u64::MAX,
                kv_bytes_per_token,
                session_state_bytes,
                request_memory: Default::default(),
                kv_page_tokens: page_tokens,
                max_prompt_tokens: 64,
                max_output_tokens: 1,
                service_quantum_tokens: 1,
                prefill_chunk_tokens: 4,
                urgent_window_ns: 1,
                max_prefix_credit_tokens: 64,
            })
            .unwrap();
        scheduler.bind_memory_ledger(ledger.clone()).unwrap();
        let request = crate::scheduler::RequestSpec {
            memory_plan: Some(crate::scheduler::SessionMemoryPlan::children(
                std::num::NonZeroU64::MIN,
            )),
            id: request_id,
            arrival_ns: 0,
            prompt_tokens: 3,
            prefix_reused_tokens: 0,
            decode_width: std::num::NonZeroU32::MIN,
            session_state_copies: std::num::NonZeroU64::new(2).unwrap(),
            max_output_tokens: 1,
            priority: 1,
            deadline_ns: None,
        };
        let crate::scheduler::AdmissionOutcome::Admitted { reserved_kv_bytes } =
            scheduler.admit(request, 0).unwrap()
        else {
            panic!("hybrid continuation request was rejected");
        };
        let reservation = ledger.reservation(request_id).unwrap();
        let (source, pending, before, during) = {
            let context = reservation.allocation_context();
            let mut scope = runtime.allocation_scope(&context).unwrap();
            let mut source = fixture_session(&mut scope, &[1, 7]);
            source.bind_memory_reservation(reservation.clone());
            let before = scope.backend.memory_accounting();
            let pending = scope
                .begin_prefill(&mut source, &[1, 3, 9], options(1))
                .unwrap();
            let during = scope.backend.memory_accounting();
            assert!(source.is_empty());
            (source, pending, before, during)
        };
        let before_recurrent = before.class(MemoryClass::RecurrentState);
        let during_recurrent = during.class(MemoryClass::RecurrentState);
        assert_eq!(during_recurrent.live_bytes, before_recurrent.live_bytes);
        assert_eq!(
            during_recurrent.peak_live_bytes,
            before_recurrent
                .peak_live_bytes
                .checked_add(before_recurrent.live_bytes)
                .unwrap()
        );
        let actual_peak = during.peak_live_bytes - device_baseline;
        assert!(ledger.peak_bytes() >= actual_peak);
        assert_eq!(
            ledger.total_bytes(),
            reserved_kv_bytes.max(tracked_bytes(&runtime) - tracked_baseline)
        );

        scheduler.cancel(request_id).unwrap();
        let actual_live = tracked_bytes(&runtime) - tracked_baseline;
        assert_eq!(ledger.total_bytes(), actual_live);
        drop(pending);
        drop(source);
        assert_eq!(ledger.total_bytes(), 0);
        assert_eq!(
            runtime
                .backend
                .memory_accounting()
                .class(MemoryClass::RecurrentState)
                .live_bytes,
            0
        );
        drop(reservation);
        scheduler.prune_terminal();
        assert!(ledger.reservation(request_id).is_none());
    });
}

#[test]
fn hybrid_runtime_fork_decode_charge_matches_backend_growth() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let tracked_baseline = tracked_bytes(&runtime);
        let device_baseline = runtime.backend.memory_accounting().live_bytes;
        let request_id = crate::scheduler::RequestId(2);
        let ledger = crate::scheduler::SessionMemoryLedger::new();
        let mut scheduler =
            crate::scheduler::ContinuousScheduler::new(crate::scheduler::SchedulerPolicy {
                max_active_requests: 2,
                max_queued_requests: 2,
                max_batch_requests: 1,
                max_reserved_kv_bytes: u64::MAX,
                kv_bytes_per_token: runtime.model.kv_bytes_per_token(KvCacheDtype::F32).unwrap(),
                session_state_bytes: runtime.model.session_state_bytes().unwrap(),
                request_memory: Default::default(),
                kv_page_tokens: u64::try_from(runtime.model.kv_growth_tokens()).unwrap(),
                max_prompt_tokens: 64,
                max_output_tokens: 1,
                service_quantum_tokens: 1,
                prefill_chunk_tokens: 2,
                urgent_window_ns: 1,
                max_prefix_credit_tokens: 64,
            })
            .unwrap();
        scheduler.bind_memory_ledger(ledger.clone()).unwrap();
        let request = crate::scheduler::RequestSpec {
            memory_plan: Some(crate::scheduler::SessionMemoryPlan::children(
                std::num::NonZeroU64::MIN,
            )),
            id: request_id,
            arrival_ns: 0,
            prompt_tokens: 2,
            prefix_reused_tokens: 0,
            decode_width: std::num::NonZeroU32::MIN,
            session_state_copies: std::num::NonZeroU64::new(3).unwrap(),
            max_output_tokens: 1,
            priority: 1,
            deadline_ns: None,
        };
        let crate::scheduler::AdmissionOutcome::Admitted { .. } =
            scheduler.admit(request, 0).unwrap()
        else {
            panic!("hybrid fork request was rejected");
        };
        let reservation = ledger.reservation(request_id).unwrap();
        let source = {
            let context = reservation.allocation_context();
            let mut scope = runtime.allocation_scope(&context).unwrap();
            let mut source = fixture_session(&mut scope, &[1, 7]);
            source.bind_memory_reservation(reservation.clone());
            source
        };
        let after_source = runtime.backend.memory_accounting();
        let mut child = runtime.fork_session(&source).unwrap();
        let after_fork = runtime.backend.memory_accounting();
        advance(&mut runtime, &mut child, &[3]);
        let before_scalar = runtime.backend.memory_accounting();
        generate(&mut runtime, &mut child, &[1, 7, 3], 1);
        let after_decode = runtime.backend.memory_accounting();
        assert_eq!(
            after_decode
                .class(MemoryClass::RecurrentState)
                .peak_live_bytes,
            before_scalar.class(MemoryClass::RecurrentState).live_bytes
                + after_source.class(MemoryClass::RecurrentState).live_bytes
        );
        let actual_peak = after_decode.peak_live_bytes - device_baseline;
        assert!(actual_peak > 0);
        assert!(ledger.peak_bytes() >= actual_peak);
        assert!(
            after_fork.class(MemoryClass::RecurrentState).live_bytes
                > after_source.class(MemoryClass::RecurrentState).live_bytes
        );
        assert!(
            after_decode.class(MemoryClass::KvCache).live_bytes
                > after_fork.class(MemoryClass::KvCache).live_bytes
        );
        let live_bytes = tracked_bytes(&runtime) - tracked_baseline;
        scheduler.cancel(request_id).unwrap();
        assert_eq!(scheduler.reserved_kv_bytes(), live_bytes);
        assert_eq!(ledger.total_bytes(), live_bytes);
        drop(child);
        drop(source);
        assert_eq!(ledger.total_bytes(), 0);
        assert_eq!(
            runtime
                .backend
                .memory_accounting()
                .class(MemoryClass::RecurrentState)
                .live_bytes,
            0
        );
        assert_eq!(
            runtime
                .backend
                .memory_accounting()
                .class(MemoryClass::KvCache)
                .live_bytes,
            0
        );
        drop(reservation);
        scheduler.prune_terminal();
        assert!(ledger.reservation(request_id).is_none());
    });
}

#[test]
fn hybrid_retained_parent_stays_charged_after_scheduler_completion() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let tracked_baseline = tracked_bytes(&runtime);
        let device_baseline = runtime.backend.memory_accounting().live_bytes;
        let request_id = crate::scheduler::RequestId(3);
        let ledger = crate::scheduler::SessionMemoryLedger::new();
        let mut scheduler =
            crate::scheduler::ContinuousScheduler::new(crate::scheduler::SchedulerPolicy {
                max_active_requests: 2,
                max_queued_requests: 2,
                max_batch_requests: 1,
                max_reserved_kv_bytes: u64::MAX,
                kv_bytes_per_token: runtime.model.kv_bytes_per_token(KvCacheDtype::F32).unwrap(),
                session_state_bytes: runtime.model.session_state_bytes().unwrap(),
                request_memory: Default::default(),
                kv_page_tokens: u64::try_from(runtime.model.kv_growth_tokens()).unwrap(),
                max_prompt_tokens: 64,
                max_output_tokens: 1,
                service_quantum_tokens: 1,
                prefill_chunk_tokens: 2,
                urgent_window_ns: 1,
                max_prefix_credit_tokens: 64,
            })
            .unwrap();
        scheduler.bind_memory_ledger(ledger.clone()).unwrap();
        let request = crate::scheduler::RequestSpec {
            memory_plan: Some(crate::scheduler::SessionMemoryPlan::children(
                std::num::NonZeroU64::MIN,
            )),
            id: request_id,
            arrival_ns: 0,
            prompt_tokens: 2,
            prefix_reused_tokens: 0,
            decode_width: std::num::NonZeroU32::MIN,
            session_state_copies: std::num::NonZeroU64::MIN,
            max_output_tokens: 1,
            priority: 1,
            deadline_ns: None,
        };
        let crate::scheduler::AdmissionOutcome::Admitted { .. } =
            scheduler.admit(request, 0).unwrap()
        else {
            panic!("hybrid retained request was rejected");
        };
        let reservation = ledger.reservation(request_id).unwrap();
        let source = {
            let context = reservation.allocation_context();
            let mut scope = runtime.allocation_scope(&context).unwrap();
            let mut source = fixture_session(&mut scope, &[1, 7]);
            source.bind_memory_reservation(reservation.clone());
            source
        };
        let current = runtime.backend.memory_accounting();
        let live_bytes = tracked_bytes(&runtime) - tracked_baseline;
        assert!(ledger.peak_bytes() >= current.peak_live_bytes - device_baseline);
        let prefill = scheduler.dispatch(0).unwrap().unwrap();
        assert_eq!(prefill.kind, crate::scheduler::DispatchKind::Prefill);
        scheduler
            .complete_quantum_with_progress(prefill.request_id, 0, 2, true, false)
            .unwrap();
        let decode = scheduler.dispatch(1).unwrap().unwrap();
        assert_eq!(decode.kind, crate::scheduler::DispatchKind::Decode);
        assert_eq!(
            scheduler
                .complete_quantum(decode.request_id, 1, false)
                .unwrap()
                .status,
            crate::scheduler::RequestStatus::Finished
        );
        assert_eq!(scheduler.reserved_kv_bytes(), live_bytes);
        assert_eq!(ledger.total_bytes(), live_bytes);
        drop(source);
        assert_eq!(ledger.total_bytes(), 0);
        assert_eq!(scheduler.reserved_kv_bytes(), 0);
        drop(reservation);
        scheduler.prune_terminal();
        assert!(ledger.reservation(request_id).is_none());
    });
}

#[test]
fn hybrid_prefix_fork_uses_source_reservation_after_completion() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let tracked_baseline = tracked_bytes(&runtime);
        let device_baseline = runtime.backend.memory_accounting().live_bytes;
        let request_id = crate::scheduler::RequestId(4);
        let ledger = crate::scheduler::SessionMemoryLedger::new();
        let mut scheduler =
            crate::scheduler::ContinuousScheduler::new(crate::scheduler::SchedulerPolicy {
                max_active_requests: 2,
                max_queued_requests: 2,
                max_batch_requests: 1,
                max_reserved_kv_bytes: u64::MAX,
                kv_bytes_per_token: runtime.model.kv_bytes_per_token(KvCacheDtype::F32).unwrap(),
                session_state_bytes: runtime.model.session_state_bytes().unwrap(),
                request_memory: Default::default(),
                kv_page_tokens: u64::try_from(runtime.model.kv_growth_tokens()).unwrap(),
                max_prompt_tokens: 64,
                max_output_tokens: 1,
                service_quantum_tokens: 1,
                prefill_chunk_tokens: 2,
                urgent_window_ns: 1,
                max_prefix_credit_tokens: 64,
            })
            .unwrap();
        scheduler.bind_memory_ledger(ledger.clone()).unwrap();
        let request = crate::scheduler::RequestSpec {
            memory_plan: Some(crate::scheduler::SessionMemoryPlan::children(
                std::num::NonZeroU64::MIN,
            )),
            id: request_id,
            arrival_ns: 0,
            prompt_tokens: 2,
            prefix_reused_tokens: 0,
            decode_width: std::num::NonZeroU32::MIN,
            session_state_copies: std::num::NonZeroU64::MIN,
            max_output_tokens: 1,
            priority: 1,
            deadline_ns: None,
        };
        let crate::scheduler::AdmissionOutcome::Admitted { .. } =
            scheduler.admit(request, 0).unwrap()
        else {
            panic!("hybrid prefix request was rejected");
        };
        let reservation = ledger.reservation(request_id).unwrap();
        let (source, source_live) = {
            let context = reservation.allocation_context();
            let mut scope = runtime.allocation_scope(&context).unwrap();
            let mut source = fixture_session(&mut scope, &[1, 7]);
            source.bind_memory_reservation(reservation.clone());
            let after = scope.backend.memory_accounting();
            let source_live = tracked_bytes(&scope) - tracked_baseline;
            assert!(ledger.peak_bytes() >= after.peak_live_bytes - device_baseline);
            (source, source_live)
        };
        let prefill = scheduler.dispatch(0).unwrap().unwrap();
        scheduler
            .complete_quantum_with_progress(prefill.request_id, 0, 2, true, false)
            .unwrap();
        let decode = scheduler.dispatch(1).unwrap().unwrap();
        assert_eq!(
            scheduler
                .complete_quantum(decode.request_id, 1, false)
                .unwrap()
                .status,
            crate::scheduler::RequestStatus::Finished
        );
        assert_eq!(ledger.total_bytes(), source_live);

        let before_prefix = tracked_bytes(&runtime);
        let child = runtime.fork_session_prefix(&source, 1).unwrap();
        let prefix_live = tracked_bytes(&runtime) - before_prefix;
        assert!(prefix_live > 0);
        assert_eq!(ledger.total_bytes(), source_live + prefix_live);

        drop(child);
        drop(source);
        assert_eq!(ledger.total_bytes(), 0);
        drop(reservation);
        scheduler.prune_terminal();
        assert!(ledger.reservation(request_id).is_none());
    });
}

#[test]
fn hybrid_workspace_accounts_every_activation_buffer() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let mut session = GenerationSession::new();
        let before = runtime
            .backend
            .memory_accounting()
            .class(MemoryClass::Activation)
            .live_bytes;
        let result = generate(&mut runtime, &mut session, &[1, 7], 2);
        let live = runtime
            .backend
            .memory_accounting()
            .class(MemoryClass::Activation)
            .live_bytes;
        assert_eq!(
            result.stats.prefill_workspace.batch_activation_bytes,
            live - before
        );
        assert_eq!(result.stats.prefill_workspace.total_bytes, live - before);
        check_readback_host_accounting(&mut runtime);
    });
}

fn check_readback_host_accounting(runtime: &mut Runtime<CpuBackend>) {
    let before = runtime.staging.snapshot();
    let rows = NonZeroUsize::new(3).unwrap();
    let bytes = (10 * rows.get() * size_of::<u32>()) as u64;
    let work = RowWorkspace::new(
        &mut runtime.backend,
        &runtime.model.weights,
        &runtime.staging,
        rows,
        crate::backend::LogitRows::All,
    )
    .unwrap();
    assert_eq!(
        runtime.staging.snapshot().live_bytes,
        before.live_bytes + bytes
    );
    assert_eq!(
        RowWorkspace::<CpuBackend>::metadata_bytes(rows).unwrap(),
        size_of::<RowWorkspace<CpuBackend>>() as u64 + bytes
    );
    let child = work.fork(&mut runtime.backend).unwrap();
    assert_eq!(
        runtime.staging.snapshot().live_bytes,
        before.live_bytes + 2 * bytes
    );
    drop(child);
    assert_eq!(
        runtime.staging.snapshot().live_bytes,
        before.live_bytes + bytes
    );
    let snapshot = HibernatedBuffers::Hybrid(work.snapshot(&mut runtime.backend).unwrap());
    assert_eq!(
        snapshot.restore_metadata_bytes::<CpuBackend>().unwrap(),
        size_of::<RowWorkspace<CpuBackend>>() as u64 + bytes
    );
    drop(work);
    assert_eq!(runtime.staging.snapshot().live_bytes, before.live_bytes);
    let restored = snapshot
        .restore(
            &mut runtime.backend,
            &runtime.model.weights,
            &runtime.staging,
        )
        .unwrap();
    assert_eq!(
        runtime.staging.snapshot().live_bytes,
        before.live_bytes + bytes
    );
    drop(restored);
    assert_eq!(runtime.staging.snapshot().live_bytes, before.live_bytes);
    assert_eq!(
        runtime.staging.snapshot().reserved_bytes,
        before.reserved_bytes
    );
    let expected = resident_token_metadata_bound(7).unwrap()
        + resident_controller_metadata_bound().unwrap()
        + size_of::<RowWorkspace<CpuBackend>>() as u64
        + (10 * size_of::<u32>()) as u64;
    assert_eq!(runtime.resident_metadata_bound(7).unwrap(), expected);
}

#[test]
fn hybrid_workspace_fork_rebinds_host_allocations_to_active_owner() {
    with_fixture(|gguf| {
        let mut runtime = fixture_runtime(gguf);
        let baseline = tracked_bytes(&runtime);
        let source_ledger = crate::scheduler::SessionMemoryLedger::new();
        let child_ledger = crate::scheduler::SessionMemoryLedger::new();
        let source = source_ledger.test_reservation(crate::scheduler::RequestId(20));
        let child = child_ledger.test_reservation(crate::scheduler::RequestId(21));
        let rows = NonZeroUsize::new(3).unwrap();
        let work = {
            let context = source.allocation_context();
            let mut scope = runtime.allocation_scope(&context).unwrap();
            let runtime = &mut *scope;
            RowWorkspace::new(
                &mut runtime.backend,
                &runtime.model.weights,
                &runtime.staging,
                rows,
                crate::backend::LogitRows::All,
            )
            .unwrap()
        };
        let source_before = source_ledger.total_bytes();
        let child_before = child_ledger.total_bytes();
        let device_before = runtime.backend.memory_accounting().live_bytes;
        let host_before = runtime.staging.snapshot().live_bytes;
        let child_work = {
            let context = child.allocation_context();
            let mut backend = context.enter_backend(&mut runtime.backend).unwrap();
            work.fork(&mut backend).unwrap()
        };
        let device_after = runtime.backend.memory_accounting().live_bytes;
        let host_after = runtime.staging.snapshot().live_bytes;
        assert_eq!(source_ledger.total_bytes(), source_before);
        assert_eq!(
            child_ledger.total_bytes() - child_before,
            (device_after - device_before) + (host_after - host_before)
        );
        assert_eq!(
            source_ledger.total_bytes() + child_ledger.total_bytes(),
            tracked_bytes(&runtime) - baseline
        );
        drop(child_work);
        drop(work);
        assert_eq!(source_ledger.total_bytes(), 0);
        assert_eq!(child_ledger.total_bytes(), 0);
        assert_eq!(tracked_bytes(&runtime), baseline);
    });
}
