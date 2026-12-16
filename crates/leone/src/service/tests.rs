use super::*;
use crate::{Backend, BufferLayout, CpuBackend, CpuBuffer, MemoryClass};
use std::fmt;

fn group() -> crate::scheduler::RequestGroup {
    crate::scheduler::RequestGroup {
        id: crate::scheduler::GroupId(1),
        members: vec![spec(3), spec(1), spec(2)],
        terms: crate::scheduler::ReservationTerms {
            slab_bytes: 5,
            checkpoint_bytes: 7,
            workspace_bytes: 11,
        },
    }
}

fn group_executor() -> IsolatedExecutor {
    IsolatedExecutor::new(BTreeMap::from([
        (RequestId(1), vec![1]),
        (RequestId(2), vec![2]),
        (RequestId(3), vec![3]),
    ]))
}

#[test]
fn group_admission_begins_every_member_in_order() {
    let mut service = ScheduledService::new(policy(), group_executor()).unwrap();
    let group = group();
    let requests = [RequestId(3), RequestId(1), RequestId(2)];
    let expected = group
        .members
        .iter()
        .map(|member| {
            service
                .scheduler()
                .group_member_reservation(member, group.terms)
                .unwrap()
        })
        .sum();
    assert_eq!(
        service.admit_group(&group, &requests, 0).unwrap(),
        AdmissionOutcome::Admitted {
            reserved_kv_bytes: expected
        }
    );
    assert_eq!(service.executor().begin_calls, requests);
    assert_eq!(service.scheduler().reserved_kv_bytes(), expected);
    for id in requests {
        assert_eq!(service.status(id), Some(RequestStatus::Queued));
        assert_eq!(service.output(id), Some([].as_slice()));
    }
    while service.has_runnable_requests() {
        service.tick_batch(0).unwrap();
    }
    assert_eq!(service.scheduler().reserved_kv_bytes(), 0);
    assert_eq!(service.executor().finish_calls.len(), 3);
}

#[test]
fn rejected_group_never_begins_executor_state() {
    let mut selected = policy();
    selected.max_active_requests = 2;
    let mut service = ScheduledService::new(selected, group_executor()).unwrap();
    assert!(matches!(
        service
            .admit_group(&group(), &[RequestId(3), RequestId(1), RequestId(2)], 0)
            .unwrap(),
        AdmissionOutcome::Rejected {
            reason: crate::scheduler::AdmissionReject::ActiveLimit
        }
    ));
    assert!(service.executor().begin_calls.is_empty());
    assert!(service.executor().positions.is_empty());
    assert!(service.outputs.is_empty());
    assert_eq!(service.scheduler().reserved_kv_bytes(), 0);
}

#[test]
fn group_request_count_mismatch_precedes_admission() {
    for requests in [
        vec![],
        vec![RequestId(3), RequestId(1)],
        vec![RequestId(3); 4],
    ] {
        let mut service = ScheduledService::new(policy(), group_executor()).unwrap();
        let before = format!("{:?}", service.scheduler());
        assert!(matches!(service.admit_group(&group(), &requests, 0),
            Err(ServiceError::GroupRequestCount { expected: 3, actual }) if actual == requests.len()));
        assert_eq!(format!("{:?}", service.scheduler()), before);
        assert!(service.executor().begin_calls.is_empty());
    }
}

#[test]
fn group_begin_failure_cancels_all_and_finishes_successful_begins() {
    let requests = [RequestId(3), RequestId(1), RequestId(2)];
    for failed in 0..requests.len() {
        let mut executor = group_executor();
        executor.begin_error = Some(requests[failed]);
        executor.finish_error = Some(requests[0]);
        let mut service = ScheduledService::new(policy(), executor).unwrap();
        assert!(matches!(
            service.admit_group(&group(), &requests, 0),
            Err(ServiceError::Executor(_))
        ));
        assert_eq!(service.executor().begin_calls, requests[..=failed]);
        assert_eq!(service.executor().finish_calls, requests[..failed]);
        for id in requests {
            assert_eq!(service.status(id), Some(RequestStatus::Cancelled));
            assert_eq!(service.output(id), None);
        }
        assert!(service
            .executor()
            .finished
            .values()
            .all(|status| *status == RequestStatus::Cancelled));
        assert_eq!(service.scheduler().reserved_kv_bytes(), 0);
        assert_eq!(service.scheduler().stats().cancelled_requests, 3);
        assert!(service.tick_batch(0).unwrap().is_empty());
    }
}

#[test]
fn reported_prefill_time_shrinks_next_service_dispatch_only() {
    let mut executor = PrefillExecutor::new();
    executor.elapsed_ns = 40_000_000;
    let mut service = ScheduledService::new(policy(), executor)
        .unwrap()
        .with_prefill_chunking(crate::scheduler::PrefillChunking::Adaptive(
            crate::scheduler::PrefillQuantum {
                quantum_ns: std::num::NonZeroU64::new(10_000_000).unwrap(),
                min_chunk_tokens: std::num::NonZeroU32::new(1).unwrap(),
            },
        ))
        .unwrap();
    service
        .admit(spec(1), &PrefillRequest::new(8, vec![9]), 0)
        .unwrap();
    let mut decode = spec(2);
    decode.prompt_tokens = 0;
    service
        .admit(decode, &PrefillRequest::new(0, vec![1, 2, 3, 4, 5, 6]), 0)
        .unwrap();
    for (now, expected_prefill) in [(0, 4), (1, 1)] {
        let outputs = service.tick_batch(now).unwrap();
        let prefill = outputs
            .iter()
            .find(|q| q.kind == DispatchKind::Prefill)
            .unwrap();
        let decode = outputs
            .iter()
            .find(|q| q.kind == DispatchKind::Decode)
            .unwrap();
        assert_eq!(prefill.progress_tokens, expected_prefill);
        assert_eq!(decode.tokens.len(), 2);
    }
    assert_eq!(service.executor().dispatch_budgets, vec![4, 2, 2, 1]);
}

#[test]
fn service_without_output_history_preserves_decode_progress_and_cleanup() {
    let id = RequestId(1);
    let tokens = vec![1, 2, 3, 4, 5];
    let executor = || IsolatedExecutor::new(BTreeMap::from([(id, tokens.clone())]));
    let mut collecting = ScheduledService::new(policy(), executor()).unwrap();
    let mut serving = ScheduledService::new_without_output_history(policy(), executor()).unwrap();
    let mut request = spec(1);
    request.prompt_tokens = 0;
    assert_eq!(
        collecting.admit(request.clone(), &id, 0).unwrap(),
        serving.admit(request, &id, 0).unwrap()
    );
    assert_eq!(serving.output(id), None);

    for now in [0, 5, 8] {
        assert_eq!(
            collecting.tick_batch(now).unwrap(),
            serving.tick_batch(now).unwrap()
        );
        assert_eq!(serving.output(id), None);
        if now == 5 {
            serving.prune_terminal();
            assert_eq!(serving.max_decode_gap_ns(id), DecodeGap::Observed(5));
        }
    }

    assert_eq!(collecting.output(id), Some(tokens.as_slice()));
    assert_eq!(serving.status(id), Some(RequestStatus::Finished));
    assert_eq!(serving.scheduler().stats(), collecting.scheduler().stats());
    assert_eq!(serving.scheduler().emitted_tokens(id), Some(5));
    assert_eq!(serving.scheduler().reserved_kv_bytes(), 0);
    assert_eq!(
        serving.executor().finished.get(&id),
        Some(&RequestStatus::Finished)
    );
    assert!(serving.outputs.is_empty());
    serving.prune_terminal();
    assert_eq!(serving.status(id), None);
    assert_eq!(serving.max_decode_gap_ns(id), DecodeGap::NotObserved);
}

#[test]
fn decode_gap_uses_consecutive_dispatch_times() {
    let mut service = ScheduledService::new(policy(), PrefillExecutor::new()).unwrap();
    let mut request = spec(1);
    request.prompt_tokens = 0;
    service
        .admit(request, &PrefillRequest::new(0, vec![1; 8]), 0)
        .unwrap();
    assert_eq!(
        service.max_decode_gap_ns(RequestId(1)),
        DecodeGap::NotObserved
    );
    for (now, expected) in [
        (0, DecodeGap::NotObserved),
        (5, DecodeGap::Observed(5)),
        (30, DecodeGap::Observed(25)),
        (35, DecodeGap::Observed(25)),
    ] {
        service.tick_batch(now).unwrap();
        assert_eq!(service.max_decode_gap_ns(RequestId(1)), expected);
    }
    assert_eq!(service.status(RequestId(1)), Some(RequestStatus::Finished));
    service.prune_terminal();
    assert_eq!(
        service.max_decode_gap_ns(RequestId(1)),
        DecodeGap::NotObserved
    );
}

#[test]
fn prefill_does_not_count_as_a_decode_gap() {
    let mut service = ScheduledService::new(policy(), PrefillExecutor::new()).unwrap();
    service
        .admit(spec(1), &PrefillRequest::new(8, vec![1, 2]), 0)
        .unwrap();
    for now in [0, 5, 30] {
        service.tick_batch(now).unwrap();
        assert_eq!(
            service.max_decode_gap_ns(RequestId(1)),
            DecodeGap::NotObserved
        );
    }
}

#[test]
fn decode_gap_is_per_request_and_zero_is_observed() {
    let mut service = ScheduledService::new(policy(), PrefillExecutor::new()).unwrap();
    for id in [1, 2] {
        let mut request = spec(id);
        request.prompt_tokens = 0;
        service
            .admit(request, &PrefillRequest::new(0, vec![1; 6]), 0)
            .unwrap();
    }
    service.tick_batch(0).unwrap();
    service.tick_batch(0).unwrap();
    assert_eq!(
        service.max_decode_gap_ns(RequestId(1)),
        DecodeGap::Observed(0)
    );
    service.cancel(RequestId(1)).unwrap();
    service.tick_batch(25).unwrap();
    assert_eq!(
        service.max_decode_gap_ns(RequestId(1)),
        DecodeGap::Observed(0)
    );
    assert_eq!(
        service.max_decode_gap_ns(RequestId(2)),
        DecodeGap::Observed(25)
    );
    assert_eq!(
        service.max_decode_gap_ns(RequestId(3)),
        DecodeGap::NotObserved
    );
}

#[test]
fn terminal_pruning_preserves_live_requests_and_statistics() {
    let executor = IsolatedExecutor::new(BTreeMap::from([(RequestId(1), vec![1])]));
    let mut service = ScheduledService::new(policy(), executor).unwrap();
    service.admit(spec(1), &RequestId(1), 0).unwrap();
    service.prune_terminal();
    assert!(service.status(RequestId(1)).is_some());
    while service.has_runnable_requests() {
        service.tick(0).unwrap();
    }
    let stats = service.scheduler().stats();
    service.prune_terminal();
    assert!(service.status(RequestId(1)).is_none());
    assert!(service.output(RequestId(1)).is_none());
    assert_eq!(service.scheduler().stats(), stats);
}

#[test]
fn scheduled_executor_matches_every_isolated_stream() {
    let streams = BTreeMap::from([
        (RequestId(1), vec![1, 2, 3, 4, 5, 6, 7]),
        (RequestId(2), vec![10, 11, 12, 13, 14]),
        (RequestId(3), vec![20, 21, 22, 23, 24, 25]),
    ]);
    let executor = IsolatedExecutor::new(streams.clone());
    let mut service = ScheduledService::new(policy(), executor).unwrap();
    for id in 1..=3 {
        service.admit(spec(id), &RequestId(id), 0).unwrap();
    }
    let mut now = 0;
    while service.has_runnable_requests() {
        service.tick(now).unwrap().unwrap();
        now += 1;
    }
    for (id, expected) in streams {
        assert_eq!(service.status(id), Some(RequestStatus::Finished));
        assert_eq!(service.output(id), Some(expected.as_slice()));
    }
    assert_eq!(service.executor().finished.len(), 3);
}

#[test]
fn one_tick_commits_a_selected_request_batch() {
    let streams = BTreeMap::from([
        (RequestId(1), vec![1, 2]),
        (RequestId(2), vec![3, 4]),
        (RequestId(3), vec![5, 6]),
    ]);
    let executor = IsolatedExecutor::new(streams);
    let mut service = ScheduledService::new(policy(), executor).unwrap();
    for id in 1..=3 {
        service.admit(spec(id), &RequestId(id), 0).unwrap();
    }
    let completed = service.tick_batch(0).unwrap();
    assert_eq!(completed.len(), 3);
    assert_eq!(service.scheduler().stats().dispatched_batches, 1);
    assert_eq!(service.scheduler().stats().max_batch_width, 3);
}

#[test]
fn one_finish_error_does_not_abort_other_terminal_batch_peers() {
    let streams = BTreeMap::from([(RequestId(1), vec![1]), (RequestId(2), vec![2])]);
    let mut executor = IsolatedExecutor::new(streams);
    executor.finish_error = Some(RequestId(1));
    let mut service = ScheduledService::new(policy(), executor).unwrap();
    let mut first = spec(1);
    first.prefix_reused_tokens = first.prompt_tokens;
    let mut second = spec(2);
    second.prefix_reused_tokens = second.prompt_tokens;
    service.admit(first, &RequestId(1), 0).unwrap();
    service.admit(second, &RequestId(2), 0).unwrap();

    assert!(service.tick_batch(0).is_err());
    assert_eq!(service.status(RequestId(1)), Some(RequestStatus::Finished));
    assert_eq!(service.status(RequestId(2)), Some(RequestStatus::Finished));
    assert_eq!(service.executor().finished.len(), 2);
    assert_eq!(service.executor().finish_calls.len(), 2);
    assert_eq!(service.output(RequestId(1)), Some([1].as_slice()));
    assert_eq!(service.output(RequestId(2)), Some([2].as_slice()));
}

#[test]
fn dispatch_expiration_finishes_executor_before_pruning() {
    let executor = IsolatedExecutor::new(BTreeMap::from([(RequestId(1), vec![1, 2])]));
    let mut service = ScheduledService::new(policy(), executor).unwrap();
    let mut request = spec(1);
    request.deadline_ns = Some(1);
    service.admit(request, &RequestId(1), 0).unwrap();

    assert!(service.tick(1).unwrap().is_none());
    assert_eq!(
        service.status(RequestId(1)),
        Some(RequestStatus::DeadlineExpired)
    );
    assert_eq!(
        service.executor().finished.get(&RequestId(1)),
        Some(&RequestStatus::DeadlineExpired)
    );
    assert_eq!(service.executor().finish_calls, vec![RequestId(1)]);
    assert_eq!(service.executor().finish_at_calls, vec![(RequestId(1), 1)]);
    service.prune_terminal();
    assert!(service.status(RequestId(1)).is_none());
}

#[test]
fn executor_state_is_not_created_for_overload() {
    let mut selected = policy();
    selected.max_active_requests = 1;
    let executor = IsolatedExecutor::new(BTreeMap::from([
        (RequestId(1), vec![1]),
        (RequestId(2), vec![2]),
    ]));
    let mut service = ScheduledService::new(selected, executor).unwrap();
    assert!(matches!(
        service.admit(spec(1), &RequestId(1), 0).unwrap(),
        AdmissionOutcome::Admitted { .. }
    ));
    assert!(matches!(
        service.admit(spec(2), &RequestId(2), 0).unwrap(),
        AdmissionOutcome::Rejected { .. }
    ));
    assert_eq!(service.executor().positions.len(), 1);
}

#[test]
fn explicit_begin_reservation_charges_backend_allocation() {
    let mut selected = policy();
    selected.kv_bytes_per_token = 1;
    selected.kv_page_tokens = 1;
    selected.max_prompt_tokens = 1;
    selected.max_output_tokens = 1;
    let mut service = ScheduledService::new(selected, BeginAllocationExecutor::new()).unwrap();
    let ledger = crate::scheduler::SessionMemoryLedger::new();
    service
        .scheduler()
        .bind_memory_ledger(ledger.clone())
        .unwrap();
    let request = RequestId(1);
    let mut admission = spec(1);
    admission.prompt_tokens = 1;
    admission.max_output_tokens = 1;
    service.admit(admission, &request, 0).unwrap();

    let accounting = service.executor().backend.memory_accounting();
    assert_eq!(
        ledger.total_bytes(),
        accounting.live_bytes,
        "explicit begin hook must charge its backend allocation"
    );

    service.cancel(request).unwrap();
    assert_eq!(ledger.total_bytes(), 0);
    assert_eq!(service.executor().backend.memory_accounting().live_bytes, 0);
}

#[test]
fn executor_cancellation_stops_at_the_quantum_boundary() {
    let executor = IsolatedExecutor::new(BTreeMap::from([(RequestId(1), vec![1, 2, 3, 4, 5, 6])]));
    let mut service = ScheduledService::new(policy(), executor).unwrap();
    let mut request = spec(1);
    request.prefix_reused_tokens = request.prompt_tokens;
    service.admit(request, &RequestId(1), 0).unwrap();
    service.executor.cancel_next = Some(RequestId(1));
    let quantum = service.tick(0).unwrap().unwrap();
    assert_eq!(quantum.completion.status, RequestStatus::Cancelled);
    assert_eq!(quantum.tokens.len(), 2);
    assert_eq!(service.scheduler().reserved_kv_bytes(), 0);
}

#[test]
fn malformed_batch_aborts_every_selected_request() {
    for fault in [BatchFault::MissingOutput, BatchFault::OverBudget] {
        let streams =
            BTreeMap::from([(RequestId(1), vec![1, 2, 3]), (RequestId(2), vec![4, 5, 6])]);
        let mut executor = IsolatedExecutor::new(streams);
        executor.batch_fault = Some(fault);
        let mut service = ScheduledService::new(policy(), executor).unwrap();
        for id in 1..=2 {
            service.admit(spec(id), &RequestId(id), 0).unwrap();
        }

        assert!(service.tick_batch(0).is_err());
        assert_eq!(service.status(RequestId(1)), Some(RequestStatus::Cancelled));
        assert_eq!(service.status(RequestId(2)), Some(RequestStatus::Cancelled));
        assert_eq!(service.scheduler().reserved_kv_bytes(), 0);
    }
}

#[test]
fn abort_batch_cleans_owned_requests_after_an_unknown_dispatch() {
    let executor = IsolatedExecutor::new(BTreeMap::from([(RequestId(2), vec![2])]));
    let mut service = ScheduledService::new(policy(), executor).unwrap();
    service.admit(spec(2), &RequestId(2), 0).unwrap();
    let owned = service.scheduler.dispatch_batch(0, 1).unwrap()[0];
    let unknown = crate::scheduler::Dispatch {
        request_id: RequestId(99),
        ..owned
    };

    assert!(service.abort_batch(&[unknown, owned]).is_err());
    assert_eq!(service.status(RequestId(2)), Some(RequestStatus::Cancelled));
    assert_eq!(service.executor().finish_calls, vec![RequestId(2)]);
    assert_eq!(service.scheduler().reserved_kv_bytes(), 0);
}

#[test]
fn prefill_progress_interleaves_with_decode_and_stays_nonterminal() {
    let executor = PrefillExecutor::new();
    let mut service = ScheduledService::new(policy(), executor).unwrap();
    service
        .admit(
            RequestSpec {
                memory_plan: None,
                session_state_copies: std::num::NonZeroU64::MIN,
                id: RequestId(1),
                arrival_ns: 0,
                prompt_tokens: 0,
                prefix_reused_tokens: 0,
                decode_width: std::num::NonZeroU32::MIN,
                max_output_tokens: 4,
                priority: 1,
                deadline_ns: None,
            },
            &PrefillRequest::new(0, vec![1, 2, 3, 4]),
            0,
        )
        .unwrap();
    service
        .admit(
            RequestSpec {
                memory_plan: None,
                session_state_copies: std::num::NonZeroU64::MIN,
                id: RequestId(2),
                arrival_ns: 0,
                prompt_tokens: 6,
                prefix_reused_tokens: 0,
                decode_width: std::num::NonZeroU32::MIN,
                max_output_tokens: 2,
                priority: 1,
                deadline_ns: None,
            },
            &PrefillRequest::new(6, vec![9, 10]),
            0,
        )
        .unwrap();

    let first = service.tick_batch(0).unwrap();
    assert_eq!(first.len(), 2);
    assert!(first.iter().any(|quantum| {
        quantum.completion.request_id == RequestId(2)
            && quantum.kind == DispatchKind::Prefill
            && quantum.tokens.is_empty()
            && quantum.progress_tokens == 4
            && quantum.completion.status == RequestStatus::Queued
    }));
    assert!(first.iter().any(|quantum| {
        quantum.completion.request_id == RequestId(1) && quantum.kind == DispatchKind::Decode
    }));

    let second = service.tick_batch(1).unwrap();
    assert!(second.iter().any(|quantum| {
        quantum.completion.request_id == RequestId(2)
            && quantum.kind == DispatchKind::Prefill
            && quantum.progress_tokens == 2
    }));
    assert_eq!(service.scheduler().stats().prefill_chunks, 2);
    assert_eq!(service.scheduler().stats().prefill_tokens, 6);
}

#[test]
fn malformed_prefill_transition_cancels_the_selected_request() {
    let mut executor = PrefillExecutor::new();
    executor.malformed = true;
    let mut service = ScheduledService::new(policy(), executor).unwrap();
    service
        .admit(
            RequestSpec {
                memory_plan: None,
                session_state_copies: std::num::NonZeroU64::MIN,
                id: RequestId(1),
                arrival_ns: 0,
                prompt_tokens: 2,
                prefix_reused_tokens: 0,
                decode_width: std::num::NonZeroU32::MIN,
                max_output_tokens: 2,
                priority: 1,
                deadline_ns: None,
            },
            &PrefillRequest::new(2, vec![1, 2]),
            0,
        )
        .unwrap();
    assert!(matches!(
        service.tick(0),
        Err(ServiceError::PrefillOutput {
            request_id: RequestId(1),
            ..
        })
    ));
    assert_eq!(service.status(RequestId(1)), Some(RequestStatus::Cancelled));
    assert_eq!(service.scheduler().reserved_kv_bytes(), 0);
}

#[test]
fn prefill_cancellation_releases_reservation_without_output() {
    let mut executor = PrefillExecutor::new();
    executor.cancel_next = Some(RequestId(1));
    let mut service = ScheduledService::new(policy(), executor).unwrap();
    service
        .admit(
            RequestSpec {
                memory_plan: None,
                session_state_copies: std::num::NonZeroU64::MIN,
                id: RequestId(1),
                arrival_ns: 0,
                prompt_tokens: 4,
                prefix_reused_tokens: 0,
                decode_width: std::num::NonZeroU32::MIN,
                max_output_tokens: 2,
                priority: 1,
                deadline_ns: None,
            },
            &PrefillRequest::new(4, vec![1, 2]),
            0,
        )
        .unwrap();
    let quantum = service.tick(0).unwrap().unwrap();
    assert_eq!(quantum.completion.status, RequestStatus::Cancelled);
    assert!(quantum.tokens.is_empty());
    assert_eq!(service.scheduler().reserved_kv_bytes(), 0);
}

#[test]
fn cancelled_batch_row_preserves_peer_progress() {
    let streams = BTreeMap::from([(RequestId(1), vec![1, 2, 3]), (RequestId(2), vec![4, 5, 6])]);
    let mut executor = IsolatedExecutor::new(streams);
    executor.cancel_next = Some(RequestId(1));
    let mut service = ScheduledService::new(policy(), executor).unwrap();
    for id in 1..=2 {
        let mut request = spec(id);
        request.prefix_reused_tokens = request.prompt_tokens;
        service.admit(request, &RequestId(id), 0).unwrap();
    }

    let first = service.tick_batch(0).unwrap();
    assert_eq!(first.len(), 2);
    assert_eq!(service.status(RequestId(1)), Some(RequestStatus::Cancelled));
    assert_eq!(service.status(RequestId(2)), Some(RequestStatus::Queued));
    assert_eq!(service.output(RequestId(1)), Some([1, 2].as_slice()));
    assert_eq!(service.output(RequestId(2)), Some([4, 5].as_slice()));

    service.tick(1).unwrap();
    assert_eq!(service.status(RequestId(2)), Some(RequestStatus::Finished));
    assert_eq!(service.output(RequestId(2)), Some([4, 5, 6].as_slice()));
}

#[derive(Debug)]
struct IsolatedError;

impl fmt::Display for IsolatedError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("isolated executor failed")
    }
}

impl Error for IsolatedError {}

#[derive(Debug, Clone, Copy)]
enum BatchFault {
    MissingOutput,
    OverBudget,
}

#[derive(Debug)]
struct IsolatedExecutor {
    streams: BTreeMap<RequestId, Vec<u32>>,
    positions: BTreeMap<RequestId, usize>,
    finished: BTreeMap<RequestId, RequestStatus>,
    finish_calls: Vec<RequestId>,
    finish_at_calls: Vec<(RequestId, u64)>,
    cancel_next: Option<RequestId>,
    batch_fault: Option<BatchFault>,
    finish_error: Option<RequestId>,
    begin_calls: Vec<RequestId>,
    begin_error: Option<RequestId>,
}

#[derive(Debug)]
struct BeginAllocationExecutor {
    backend: CpuBackend,
    buffer: Option<CpuBuffer>,
}

impl BeginAllocationExecutor {
    fn new() -> Self {
        Self {
            backend: CpuBackend::new(),
            buffer: None,
        }
    }
}

impl QuantumExecutor for BeginAllocationExecutor {
    type Request = RequestId;
    type Error = IsolatedError;

    fn begin(&mut self, request_id: RequestId, request: &Self::Request) -> Result<(), Self::Error> {
        self.begin_with_reservation(request_id, request, None)
    }

    fn begin_with_reservation(
        &mut self,
        _request_id: RequestId,
        _request: &Self::Request,
        reservation: Option<SessionMemoryReservation>,
    ) -> Result<(), Self::Error> {
        let layout = BufferLayout::u32(4).map_err(|_| IsolatedError)?;
        let allocation = if let Some(reservation) = reservation {
            let context = reservation.allocation_context();
            let mut backend = context
                .enter_backend(&mut self.backend)
                .map_err(|_| IsolatedError)?;
            backend
                .allocate_classified(layout, MemoryClass::Activation)
                .map_err(|_| IsolatedError)?
        } else {
            self.backend
                .allocate_classified(layout, MemoryClass::Activation)
                .map_err(|_| IsolatedError)?
        };
        self.buffer = Some(allocation);
        Ok(())
    }

    fn execute(
        &mut self,
        _request_id: RequestId,
        _token_budget: u32,
    ) -> Result<QuantumOutput, Self::Error> {
        Ok(QuantumOutput::decode(vec![1], true, false))
    }

    fn finish(
        &mut self,
        _request_id: RequestId,
        _status: RequestStatus,
    ) -> Result<(), Self::Error> {
        self.buffer.take();
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct PrefillRequest {
    prompt_tokens: u32,
    output: Vec<u32>,
}

impl PrefillRequest {
    fn new(prompt_tokens: u32, output: Vec<u32>) -> Self {
        Self {
            prompt_tokens,
            output,
        }
    }
}

#[derive(Debug)]
struct PrefillExecutor {
    output: BTreeMap<RequestId, Vec<u32>>,
    positions: BTreeMap<RequestId, usize>,
    pending: BTreeMap<RequestId, u32>,
    cancel_next: Option<RequestId>,
    malformed: bool,
    elapsed_ns: u64,
    dispatch_budgets: Vec<u32>,
    prefill_timings: BTreeMap<RequestId, u64>,
}

impl PrefillExecutor {
    fn new() -> Self {
        Self {
            output: BTreeMap::new(),
            positions: BTreeMap::new(),
            pending: BTreeMap::new(),
            cancel_next: None,
            malformed: false,
            elapsed_ns: 1,
            dispatch_budgets: Vec::new(),
            prefill_timings: BTreeMap::new(),
        }
    }
}

impl QuantumExecutor for PrefillExecutor {
    type Request = PrefillRequest;
    type Error = IsolatedError;

    fn begin(&mut self, request_id: RequestId, request: &Self::Request) -> Result<(), Self::Error> {
        self.output.insert(request_id, request.output.clone());
        self.positions.insert(request_id, 0);
        self.pending.insert(request_id, request.prompt_tokens);
        Ok(())
    }

    fn begin_with_reservation(
        &mut self,
        request_id: RequestId,
        request: &Self::Request,
        _reservation: Option<SessionMemoryReservation>,
    ) -> Result<(), Self::Error> {
        self.begin(request_id, request)
    }

    fn execute(
        &mut self,
        request_id: RequestId,
        token_budget: u32,
    ) -> Result<QuantumOutput, Self::Error> {
        let output = self.output.get(&request_id).ok_or(IsolatedError)?;
        let position = self.positions.get_mut(&request_id).ok_or(IsolatedError)?;
        let budget = usize::try_from(token_budget).unwrap_or(usize::MAX);
        let count = budget.min(output.len().saturating_sub(*position));
        let tokens = output[*position..*position + count].to_vec();
        *position += count;
        Ok(QuantumOutput::decode(
            tokens,
            *position == output.len(),
            false,
        ))
    }

    fn execute_dispatch(
        &mut self,
        dispatch: &crate::scheduler::Dispatch,
    ) -> Result<QuantumOutput, Self::Error> {
        self.dispatch_budgets.push(dispatch.token_budget);
        if dispatch.kind == DispatchKind::Prefill {
            let pending = self
                .pending
                .get_mut(&dispatch.request_id)
                .ok_or(IsolatedError)?;
            let processed = (*pending).min(dispatch.token_budget);
            *pending -= processed;
            self.prefill_timings
                .insert(dispatch.request_id, self.elapsed_ns);
            let cancelled = self.cancel_next == Some(dispatch.request_id);
            self.cancel_next = None;
            if self.malformed {
                return Ok(QuantumOutput {
                    tokens: vec![u32::MAX],
                    eos: false,
                    cancelled: false,
                    prefill: Some(PrefillProgress {
                        processed_tokens: dispatch.token_budget,
                        ready: false,
                    }),
                });
            }
            return Ok(QuantumOutput::prefill(processed, *pending == 0, cancelled));
        }
        self.execute(dispatch.request_id, dispatch.token_budget)
    }

    fn prefill_elapsed_ns(&self, request_id: RequestId) -> PrefillTiming {
        self.prefill_timings
            .get(&request_id)
            .copied()
            .map_or(PrefillTiming::NotMeasured, PrefillTiming::Measured)
    }

    fn finish(&mut self, request_id: RequestId, _status: RequestStatus) -> Result<(), Self::Error> {
        self.pending.remove(&request_id);
        self.prefill_timings.remove(&request_id);
        Ok(())
    }
}

impl IsolatedExecutor {
    fn new(streams: BTreeMap<RequestId, Vec<u32>>) -> Self {
        Self {
            streams,
            positions: BTreeMap::new(),
            finished: BTreeMap::new(),
            finish_calls: Vec::new(),
            finish_at_calls: Vec::new(),
            cancel_next: None,
            batch_fault: None,
            finish_error: None,
            begin_calls: Vec::new(),
            begin_error: None,
        }
    }
}

impl QuantumExecutor for IsolatedExecutor {
    type Request = RequestId;
    type Error = IsolatedError;

    fn begin(&mut self, request_id: RequestId, request: &Self::Request) -> Result<(), Self::Error> {
        self.begin_calls.push(request_id);
        if self.begin_error == Some(request_id) {
            return Err(IsolatedError);
        }
        if request_id != *request || !self.streams.contains_key(&request_id) {
            return Err(IsolatedError);
        }
        self.positions.insert(request_id, 0);
        Ok(())
    }

    fn begin_with_reservation(
        &mut self,
        request_id: RequestId,
        request: &Self::Request,
        _reservation: Option<SessionMemoryReservation>,
    ) -> Result<(), Self::Error> {
        self.begin(request_id, request)
    }

    fn execute(
        &mut self,
        request_id: RequestId,
        token_budget: u32,
    ) -> Result<QuantumOutput, Self::Error> {
        let stream = self.streams.get(&request_id).ok_or(IsolatedError)?;
        let position = self.positions.get_mut(&request_id).ok_or(IsolatedError)?;
        let count = usize::try_from(token_budget)
            .unwrap_or(usize::MAX)
            .min(stream.len() - *position);
        let tokens = stream[*position..*position + count].to_vec();
        *position += count;
        let cancelled = self.cancel_next == Some(request_id);
        self.cancel_next = None;
        Ok(QuantumOutput {
            tokens,
            eos: *position == stream.len(),
            cancelled,
            prefill: None,
        })
    }

    fn execute_dispatch(
        &mut self,
        dispatch: &crate::scheduler::Dispatch,
    ) -> Result<QuantumOutput, Self::Error> {
        if dispatch.kind == DispatchKind::Prefill {
            let cancelled = self.cancel_next == Some(dispatch.request_id);
            self.cancel_next = None;
            return Ok(QuantumOutput::prefill(
                dispatch.token_budget,
                true,
                cancelled,
            ));
        }
        self.execute(dispatch.request_id, dispatch.token_budget)
    }

    fn execute_batch(
        &mut self,
        dispatches: &[crate::scheduler::Dispatch],
    ) -> Result<Vec<QuantumOutput>, Self::Error> {
        let mut outputs = Vec::with_capacity(dispatches.len());
        for dispatch in dispatches {
            outputs.push(self.execute_dispatch(dispatch)?);
        }
        match self.batch_fault {
            Some(BatchFault::MissingOutput) => {
                outputs.pop();
            }
            Some(BatchFault::OverBudget) => {
                if let Some(output) = outputs.first_mut() {
                    output.tokens.push(u32::MAX);
                }
            }
            None => {}
        }
        Ok(outputs)
    }

    fn finish(&mut self, request_id: RequestId, status: RequestStatus) -> Result<(), Self::Error> {
        self.finish_calls.push(request_id);
        self.finished.insert(request_id, status);
        if self.finish_error == Some(request_id) {
            return Err(IsolatedError);
        }
        Ok(())
    }

    fn finish_at(
        &mut self,
        request_id: RequestId,
        status: RequestStatus,
        at_ns: u64,
    ) -> Result<(), Self::Error> {
        self.finish_at_calls.push((request_id, at_ns));
        self.finish(request_id, status)
    }
}

fn policy() -> SchedulerPolicy {
    SchedulerPolicy {
        max_active_requests: 4,
        max_queued_requests: 4,
        max_batch_requests: 4,
        max_reserved_kv_bytes: 1 << 20,
        kv_bytes_per_token: 64,
        session_state_bytes: 0,
        request_memory: Default::default(),
        kv_page_tokens: 16,
        max_prompt_tokens: 1_024,
        max_output_tokens: 64,
        service_quantum_tokens: 2,
        prefill_chunk_tokens: 4,
        urgent_window_ns: 0,
        max_prefix_credit_tokens: 64,
    }
}

fn spec(id: u64) -> RequestSpec {
    RequestSpec {
        memory_plan: None,
        session_state_copies: std::num::NonZeroU64::MIN,
        id: RequestId(id),
        arrival_ns: 0,
        prompt_tokens: 8,
        prefix_reused_tokens: 0,
        decode_width: std::num::NonZeroU32::MIN,
        max_output_tokens: 16,
        priority: 1,
        deadline_ns: None,
    }
}
