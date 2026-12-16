use super::*;
use crate::{Backend, BufferLayout, CpuBackend, MemoryClass};

fn adaptive() -> PrefillChunking {
    PrefillChunking::Adaptive(PrefillQuantum {
        quantum_ns: std::num::NonZeroU64::new(10_000_000).unwrap(),
        min_chunk_tokens: std::num::NonZeroU32::new(64).unwrap(),
    })
}

fn long_prompt_scheduler() -> ContinuousScheduler {
    let mut selected = policy();
    selected.prefill_chunk_tokens = 4096;
    selected.max_prompt_tokens = 20_000;
    selected.max_reserved_kv_bytes = 4 << 20;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    let mut request = spec(1);
    request.prompt_tokens = 20_000;
    scheduler.admit(request, 0).unwrap();
    scheduler
}

#[test]
fn adaptive_prefill_uses_reported_time_and_bounds() {
    let mut scheduler = long_prompt_scheduler()
        .with_prefill_chunking(adaptive())
        .unwrap();
    let samples = [
        (4096, 40_000_000),
        (1024, 1_000_000),
        (2048, 5_000_000),
        (4096, 1_000_000_000),
        (64, 1_000_000_000),
    ];
    for (now, (budget, elapsed_ns)) in samples.into_iter().enumerate() {
        let dispatch = scheduler.dispatch(now as u64).unwrap().unwrap();
        assert_eq!(dispatch.kind, DispatchKind::Prefill);
        assert_eq!(dispatch.token_budget, budget);
        scheduler
            .complete_prefill(dispatch.request_id, budget, false, elapsed_ns)
            .unwrap();
    }
    assert_eq!(scheduler.dispatch(5).unwrap().unwrap().token_budget, 64);
}

#[test]
fn adaptive_prefill_growth_is_capped_and_middle_times_hold() {
    let mut scheduler = long_prompt_scheduler()
        .with_prefill_chunking(adaptive())
        .unwrap();
    for (now, elapsed_ns) in [0, 5_000_001, 10_000_000].into_iter().enumerate() {
        let dispatch = scheduler.dispatch(now as u64).unwrap().unwrap();
        assert_eq!(dispatch.token_budget, 4096);
        scheduler
            .complete_prefill(dispatch.request_id, 4096, false, elapsed_ns)
            .unwrap();
    }
    assert_eq!(scheduler.dispatch(3).unwrap().unwrap().token_budget, 4096);
}

#[test]
fn fixed_prefill_ignores_reported_time() {
    let mut scheduler = long_prompt_scheduler();
    for (now, elapsed_ns) in [40_000_000, 1_000_000, u64::MAX].into_iter().enumerate() {
        let dispatch = scheduler.dispatch(now as u64).unwrap().unwrap();
        assert_eq!(dispatch.token_budget, 4096);
        scheduler
            .complete_prefill(dispatch.request_id, 4096, false, elapsed_ns)
            .unwrap();
    }
    assert_eq!(scheduler.dispatch(3).unwrap().unwrap().token_budget, 4096);
}

#[test]
fn adaptive_minimum_cannot_exceed_policy_chunk() {
    assert!(ContinuousScheduler::new(policy())
        .unwrap()
        .with_prefill_chunking(adaptive())
        .is_err());
}

#[test]
fn adaptive_scaling_uses_actual_progress_and_wide_arithmetic() {
    let mut scheduler = long_prompt_scheduler()
        .with_prefill_chunking(adaptive())
        .unwrap();
    let dispatch = scheduler.dispatch(0).unwrap().unwrap();
    assert_eq!(dispatch.token_budget, 4096);
    scheduler
        .complete_prefill(dispatch.request_id, 1024, false, 40_000_000)
        .unwrap();
    assert_eq!(scheduler.dispatch(1).unwrap().unwrap().token_budget, 256);
    let quantum = PrefillQuantum {
        quantum_ns: NonZeroU64::new(u64::MAX / 2).unwrap(),
        min_chunk_tokens: NonZeroU32::new(1).unwrap(),
    };
    assert_eq!(
        quantum.next_limit(u32::MAX, u32::MAX, u64::MAX, u32::MAX),
        2_147_483_647
    );
    assert_eq!(
        quantum.next_limit(u32::MAX - 1, u32::MAX - 1, 0, u32::MAX),
        u32::MAX
    );
}

#[test]
fn rejected_prefill_completion_preserves_the_next_limit() {
    let mut scheduler = long_prompt_scheduler()
        .with_prefill_chunking(adaptive())
        .unwrap();
    let dispatch = scheduler.dispatch(0).unwrap().unwrap();
    assert!(scheduler
        .complete_prefill(dispatch.request_id, 4097, false, u64::MAX)
        .is_err());
    scheduler
        .complete_prefill(dispatch.request_id, 4096, false, 10_000_000)
        .unwrap();
    assert_eq!(scheduler.dispatch(1).unwrap().unwrap().token_budget, 4096);
}

#[test]
fn concurrent_trace_matches_isolated_transcripts() {
    let report =
        run_service_trace_json(include_bytes!("../../../../fixtures/service-trace.json")).unwrap();
    assert!(report.oracle_verified);
    assert!(report.stats.admitted_requests >= 3);
    assert!(report.stats.rejected_requests >= 1);
    assert!(report.stats.cancelled_requests >= 1);
}

#[test]
fn prefix_reuse_reduces_the_page_rounded_kv_charge() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    let outcome = scheduler
        .admit(
            RequestSpec {
                memory_plan: None,
                session_state_copies: std::num::NonZeroU64::MIN,
                id: RequestId(1),
                arrival_ns: 0,
                prompt_tokens: 100,
                prefix_reused_tokens: 80,
                decode_width: NonZeroU32::MIN,
                max_output_tokens: 10,
                priority: 1,
                deadline_ns: None,
            },
            0,
        )
        .unwrap();
    assert_eq!(
        outcome,
        AdmissionOutcome::Admitted {
            reserved_kv_bytes: 32 * 64
        }
    );
}

#[test]
fn group_member_reservation_adds_slab_checkpoint_and_workspace_terms() {
    let scheduler = ContinuousScheduler::new(policy()).unwrap();
    let mut member = spec(1);
    member.prompt_tokens = 100;
    member.prefix_reused_tokens = 80;
    member.max_output_tokens = 10;
    let terms = ReservationTerms {
        slab_bytes: 5,
        checkpoint_bytes: 7,
        workspace_bytes: 11,
    };
    assert_eq!(
        scheduler.group_member_reservation(&member, terms).unwrap(),
        32 * 64 + 5 + 7 + 11
    );
    let overflow = ReservationTerms {
        slab_bytes: u64::MAX,
        ..terms
    };
    assert_eq!(
        scheduler.group_member_reservation(&member, overflow),
        Err(SchedulerError::AccountingOverflow)
    );
}

fn group() -> RequestGroup {
    RequestGroup {
        id: GroupId(7),
        members: vec![spec(3), spec(1), spec(2)],
        terms: ReservationTerms {
            slab_bytes: 5,
            checkpoint_bytes: 7,
            workspace_bytes: 11,
        },
    }
}

#[test]
fn group_admission_reserves_every_member_and_counts_attempts() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    scheduler.admit(spec(9), 0).unwrap();
    let before = scheduler.reserved_kv_bytes();
    let mut group = group();
    group.members[0].prefix_reused_tokens = 32;
    group.members[2].max_output_tokens = 1;
    let expected: u64 = group
        .members
        .iter()
        .map(|member| {
            scheduler
                .group_member_reservation(member, group.terms)
                .unwrap()
        })
        .sum();
    assert_eq!(
        scheduler.admit_group(&group, 0).unwrap(),
        AdmissionOutcome::Admitted {
            reserved_kv_bytes: expected
        }
    );
    assert_eq!(scheduler.reserved_kv_bytes(), before + expected);
    for member in &group.members {
        assert_eq!(scheduler.status(member.id), Some(RequestStatus::Queued));
        assert_eq!(
            scheduler.requests[&member.id].reserved_kv_bytes,
            scheduler
                .group_member_reservation(member, group.terms)
                .unwrap()
        );
    }
    assert_eq!(scheduler.stats().admission_attempts, 4);
    assert_eq!(scheduler.stats().admitted_requests, 4);
    assert_eq!(scheduler.stats().rejected_requests, 0);
    assert_eq!(scheduler.stats().max_queue_depth, 4);
    assert_eq!(scheduler.stats().max_reserved_kv_bytes, before + expected);
}

#[test]
fn equal_prefix_credits_keep_group_dispatch_in_arrival_order() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    scheduler.admit(spec(9), 0).unwrap();
    let first = scheduler.dispatch(0).unwrap().unwrap();
    scheduler
        .complete_prefill(first.request_id, first.token_budget, false, 1)
        .unwrap();

    let mut group = group();
    for member in &mut group.members {
        member.prefix_reused_tokens = 2;
    }
    scheduler.admit_group(&group, 1).unwrap();
    let next = scheduler.dispatch(1).unwrap().unwrap();
    assert_eq!(next.request_id, group.members[0].id);
}

#[test]
fn group_commit_is_atomic_when_a_service_allocation_takes_capacity() {
    let selected = policy();
    let ledger = SessionMemoryLedger::new();
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    scheduler.bind_memory_ledger(ledger.clone()).unwrap();
    let group = group();
    let (outcome, promises) = scheduler.plan_group_admission(&group, 0).unwrap();
    let occupied = selected.max_reserved_kv_bytes - promises[0];
    let competing = ledger.service_reservation().allocate(occupied).unwrap();
    let before = scheduler.stats();

    assert!(matches!(
        scheduler.commit_group_admission(&group, outcome, promises, 3),
        Err(SchedulerError::Memory(MemoryError::BudgetExceeded { .. }))
    ));
    assert_eq!(ledger.total_bytes(), occupied);
    assert_eq!(ledger.peak_bytes(), occupied);
    assert_eq!(scheduler.stats(), before);
    assert_eq!(scheduler.next_sequence, 0);
    assert!(scheduler.requests.is_empty());
    assert!(scheduler.groups.is_empty());

    drop(competing);
    assert_eq!(scheduler.admit_group(&group, 0).unwrap(), outcome);
}

#[test]
fn a_concurrent_owner_keeps_its_promise_when_an_id_is_reused() {
    let ledger = SessionMemoryLedger::new();
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    scheduler.bind_memory_ledger(ledger.clone()).unwrap();
    let request = spec(7);
    let outcome = scheduler.check_admission(&request, 0).unwrap();
    let mut other = ContinuousScheduler::new(policy()).unwrap();
    other.bind_memory_ledger(ledger.clone()).unwrap();
    let mut competing = request.clone();
    competing.max_output_tokens = 64;
    other.admit(competing, 0).unwrap();
    let occupied = ledger.total_bytes();
    assert_ne!(occupied, 0);

    assert!(matches!(
        scheduler.insert_request(request, outcome),
        Err(SchedulerError::DuplicateRequest(RequestId(7)))
    ));
    assert_eq!(ledger.total_bytes(), occupied);
    assert!(scheduler.requests.is_empty());
    drop(other);
    assert_eq!(ledger.total_bytes(), 0);
}

#[test]
fn group_admission_charges_configured_members_at_the_exact_budget() {
    let mut selected = policy();
    selected.session_state_bytes = 100;
    selected.kv_page_tokens = 16;
    selected.kv_bytes_per_token = 3;
    let mut group = group();
    group.members.truncate(2);
    let member = &mut group.members[0];
    member.prompt_tokens = 10;
    member.prefix_reused_tokens = 4;
    member.max_output_tokens = 9;
    member.session_state_copies = NonZeroU64::new(4).unwrap();
    member.memory_plan = Some(SessionMemoryPlan {
        children: NonZeroU64::new(3).unwrap(),
        restored_kv_bytes: 13,
        source_metadata_bytes: 17,
    });
    let configured =
        4 * (100 + crate::session_position_bytes().unwrap()) + 4 * 16 * 3 + 13 + 17 + 23;
    let ordinary = 64 * 3 + 100 + 23;
    let required = configured + ordinary;
    let encoded = serde_json::to_value(&group).unwrap();
    assert!(encoded["members"][1].get("memory_plan").is_none());
    let decoded: RequestGroup = serde_json::from_value(encoded).unwrap();
    assert_eq!(group, decoded);

    selected.max_reserved_kv_bytes = required - 1;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    assert_eq!(
        scheduler.admit_group(&decoded, 0).unwrap(),
        AdmissionOutcome::Rejected {
            reason: AdmissionReject::KvCapacity,
        }
    );
    assert_eq!(scheduler.reserved_kv_bytes(), 0);

    selected.max_reserved_kv_bytes = required;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    assert_eq!(
        scheduler.admit_group(&decoded, 0).unwrap(),
        AdmissionOutcome::Admitted {
            reserved_kv_bytes: required,
        }
    );
    assert_eq!(scheduler.reserved_kv_bytes(), required);
}

fn assert_group_rejected(selected: SchedulerPolicy, group: RequestGroup, reason: AdmissionReject) {
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    scheduler.admit(spec(9), 0).unwrap();
    let before = scheduler.reserved_kv_bytes();
    assert_eq!(
        scheduler.admit_group(&group, 0).unwrap(),
        AdmissionOutcome::Rejected { reason }
    );
    assert_eq!(scheduler.reserved_kv_bytes(), before);
    for member in &group.members {
        assert_eq!(scheduler.status(member.id), Some(RequestStatus::Rejected));
    }
    assert_eq!(scheduler.stats().admission_attempts, 4);
    assert_eq!(scheduler.stats().admitted_requests, 1);
    assert_eq!(scheduler.stats().rejected_requests, 3);
    assert_eq!(scheduler.stats().max_queue_depth, 1);
    assert_eq!(
        scheduler.cancel_group(group.id),
        Err(SchedulerError::UnknownGroup(group.id))
    );
    scheduler.cancel(RequestId(9)).unwrap();
    assert!(scheduler.dispatch_batch(0, 4).unwrap().is_empty());
}

#[test]
fn group_capacity_checks_count_earlier_members() {
    let mut selected = policy();
    selected.max_reserved_kv_bytes = 4 * 4096 + 3 * 23 - 1;
    assert_group_rejected(selected, group(), AdmissionReject::KvCapacity);
    selected = policy();
    selected.max_active_requests = 3;
    assert_group_rejected(selected, group(), AdmissionReject::ActiveLimit);
    selected = policy();
    selected.max_queued_requests = 3;
    assert_group_rejected(selected, group(), AdmissionReject::QueueLimit);
}

#[test]
fn group_per_request_checks_reject_every_member() {
    type RejectionCase = (AdmissionReject, fn(&mut RequestSpec));
    let cases: [RejectionCase; 7] = [
        (AdmissionReject::PromptLimit, |spec| {
            spec.prompt_tokens = 1025
        }),
        (AdmissionReject::OutputLimit, |spec| {
            spec.max_output_tokens = 129
        }),
        (AdmissionReject::OutputLimit, |spec| {
            spec.max_output_tokens = 0
        }),
        (AdmissionReject::InvalidPrefix, |spec| {
            spec.prefix_reused_tokens = 33
        }),
        (AdmissionReject::ExpiredDeadline, |spec| {
            spec.deadline_ns = Some(0)
        }),
        (AdmissionReject::InvalidPriority, |spec| spec.priority = 0),
        (AdmissionReject::InvalidPriority, |spec| spec.priority = 101),
    ];
    for (reason, change) in cases {
        let mut group = group();
        change(&mut group.members[1]);
        assert_group_rejected(policy(), group, reason);
    }
}

#[test]
fn group_rejection_uses_member_order() {
    let mut group = group();
    group.members[0].max_output_tokens = 0;
    group.members[1].prefix_reused_tokens = 33;
    assert_group_rejected(policy(), group, AdmissionReject::OutputLimit);
    let mut selected = policy();
    selected.max_active_requests = 1;
    let mut group = self::group();
    group.members[1].max_output_tokens = 0;
    assert_group_rejected(selected, group, AdmissionReject::ActiveLimit);
}

fn assert_group_error(
    scheduler: &mut ContinuousScheduler,
    group: &RequestGroup,
    error: SchedulerError,
) {
    let before = format!("{scheduler:?}");
    assert_eq!(scheduler.admit_group(group, 0), Err(error));
    assert_eq!(format!("{scheduler:?}"), before);
}

#[test]
fn group_structure_errors_leave_scheduler_unchanged() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    let mut empty = group();
    empty.members.clear();
    assert_group_error(&mut scheduler, &empty, SchedulerError::EmptyGroup(empty.id));
    let mut duplicate = group();
    duplicate.members[2].id = duplicate.members[0].id;
    assert_group_error(
        &mut scheduler,
        &duplicate,
        SchedulerError::DuplicateRequest(RequestId(3)),
    );
    let mut future = group();
    future.members[2].arrival_ns = 1;
    assert_group_error(
        &mut scheduler,
        &future,
        SchedulerError::FutureArrival(RequestId(2)),
    );
    scheduler.admit(spec(2), 0).unwrap();
    assert_group_error(
        &mut scheduler,
        &group(),
        SchedulerError::DuplicateRequest(RequestId(2)),
    );
}

#[test]
fn group_structural_error_precedes_member_rejection() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    let mut group = group();
    group.members[0].priority = 0;
    group.members[2].arrival_ns = 1;
    assert_group_error(
        &mut scheduler,
        &group,
        SchedulerError::FutureArrival(RequestId(2)),
    );
}

#[test]
fn group_accounting_errors_leave_scheduler_unchanged() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    let mut group = group();
    group.terms.slab_bytes = u64::MAX;
    assert_group_error(&mut scheduler, &group, SchedulerError::AccountingOverflow);
    scheduler.next_sequence = u64::MAX - 1;
    assert_group_error(
        &mut scheduler,
        &self::group(),
        SchedulerError::AccountingOverflow,
    );
}

#[test]
fn rejected_group_id_can_be_admitted_without_pruning() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    let mut group = group();
    group.members[0].priority = 0;
    assert!(matches!(
        scheduler.admit_group(&group, 0).unwrap(),
        AdmissionOutcome::Rejected { .. }
    ));
    group.members = vec![spec(8)];
    assert!(matches!(
        scheduler.admit_group(&group, 0).unwrap(),
        AdmissionOutcome::Admitted { .. }
    ));
}

#[test]
fn group_queue_limit_excludes_running_requests() {
    let mut selected = policy();
    selected.max_queued_requests = 3;
    selected.max_active_requests = 4;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    scheduler.admit(spec(9), 0).unwrap();
    scheduler.dispatch(0).unwrap();
    assert!(matches!(
        scheduler.admit_group(&group(), 0).unwrap(),
        AdmissionOutcome::Admitted { .. }
    ));
    assert_eq!(scheduler.status(RequestId(9)), Some(RequestStatus::Running));
}

#[test]
fn group_active_limit_includes_running_requests() {
    let mut selected = policy();
    selected.max_active_requests = 3;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    scheduler.admit(spec(9), 0).unwrap();
    scheduler.dispatch(0).unwrap();
    let reserved = scheduler.reserved_kv_bytes();
    assert_eq!(
        scheduler.admit_group(&group(), 0).unwrap(),
        AdmissionOutcome::Rejected {
            reason: AdmissionReject::ActiveLimit
        }
    );
    assert_eq!(scheduler.reserved_kv_bytes(), reserved);
    assert_eq!(scheduler.status(RequestId(9)), Some(RequestStatus::Running));
}

#[test]
fn group_cancellation_preserves_finished_and_defers_running_release() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    let mut group = group();
    for member in &mut group.members {
        member.prefix_reused_tokens = member.prompt_tokens;
    }
    let reservation = scheduler
        .group_member_reservation(&group.members[0], group.terms)
        .unwrap();
    scheduler.admit_group(&group, 0).unwrap();
    let first = scheduler.dispatch(0).unwrap().unwrap();
    assert_eq!(first.request_id, group.members[0].id);
    scheduler
        .complete_quantum(first.request_id, 1, true)
        .unwrap();
    assert_eq!(scheduler.reserved_kv_bytes(), 2 * reservation);
    scheduler.prune_terminal();
    assert_eq!(
        scheduler.status(first.request_id),
        Some(RequestStatus::Finished)
    );
    let second = scheduler.dispatch(0).unwrap().unwrap();
    assert_eq!(second.request_id, group.members[1].id);
    assert_eq!(
        scheduler.cancel_group(group.id).unwrap(),
        vec![
            RequestStatus::Finished,
            RequestStatus::Running,
            RequestStatus::Cancelled
        ]
    );
    assert_eq!(scheduler.reserved_kv_bytes(), reservation);
    assert_eq!(
        scheduler
            .complete_quantum(second.request_id, 1, false)
            .unwrap()
            .status,
        RequestStatus::Cancelled
    );
    assert_eq!(scheduler.reserved_kv_bytes(), 0);
    assert!(scheduler.dispatch(0).unwrap().is_none());
    assert_eq!(scheduler.stats().cancelled_requests, 2);
}

#[test]
fn group_identity_lives_until_terminal_pruning() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    let group = group();
    assert_eq!(
        scheduler.cancel_group(group.id),
        Err(SchedulerError::UnknownGroup(group.id))
    );
    scheduler.admit_group(&group, 0).unwrap();
    let mut reused = group.clone();
    reused.members = vec![spec(8)];
    assert_group_error(
        &mut scheduler,
        &reused,
        SchedulerError::DuplicateGroup(group.id),
    );
    scheduler.cancel_group(group.id).unwrap();
    assert_group_error(
        &mut scheduler,
        &reused,
        SchedulerError::DuplicateGroup(group.id),
    );
    scheduler.prune_terminal();
    assert_eq!(
        scheduler.cancel_group(group.id),
        Err(SchedulerError::UnknownGroup(group.id))
    );
    for member in &group.members {
        assert_eq!(scheduler.status(member.id), None);
    }
    assert!(matches!(
        scheduler.admit_group(&reused, 0).unwrap(),
        AdmissionOutcome::Admitted { .. }
    ));
}

#[test]
fn cancelling_one_group_member_shrinks_width() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    let mut group = group();
    group.members[1].prompt_tokens = 1;
    group.members[1].max_output_tokens = 1;
    scheduler.admit_group(&group, 0).unwrap();
    let before = scheduler.reserved_kv_bytes();
    let released = scheduler
        .group_member_reservation(&group.members[1], group.terms)
        .unwrap();
    scheduler.cancel(group.members[1].id).unwrap();
    assert_eq!(scheduler.reserved_kv_bytes(), before - released);
    let selected: Vec<_> = scheduler
        .dispatch_batch(0, 4)
        .unwrap()
        .into_iter()
        .map(|d| d.request_id)
        .collect();
    assert_eq!(selected, vec![group.members[0].id, group.members[2].id]);
}

#[test]
fn group_deadline_and_abort_release_full_member_reservations() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    let mut group = group();
    group.members[0].deadline_ns = Some(1);
    scheduler.admit_group(&group, 0).unwrap();
    let reservation = scheduler
        .group_member_reservation(&group.members[1], group.terms)
        .unwrap();
    let dispatches = scheduler.dispatch_batch(1, 4).unwrap();
    assert_eq!(
        scheduler.status(group.members[0].id),
        Some(RequestStatus::DeadlineExpired)
    );
    assert_eq!(scheduler.reserved_kv_bytes(), 2 * reservation);
    for dispatch in dispatches {
        scheduler.abort_quantum(dispatch.request_id).unwrap();
    }
    assert_eq!(scheduler.reserved_kv_bytes(), 0);
}

#[test]
fn running_cancellation_is_bounded_by_one_quantum() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    let mut request = spec(1);
    request.prefix_reused_tokens = request.prompt_tokens;
    scheduler.admit(request, 0).unwrap();
    let dispatch = scheduler.dispatch(0).unwrap().unwrap();
    scheduler.cancel(RequestId(1)).unwrap();
    let completion = scheduler
        .complete_quantum(RequestId(1), dispatch.token_budget, false)
        .unwrap();
    assert_eq!(completion.status, RequestStatus::Cancelled);
    assert_eq!(
        scheduler.stats().max_cancellation_overshoot_tokens,
        policy().service_quantum_tokens
    );
    assert_eq!(scheduler.reserved_kv_bytes(), 0);
}

#[test]
fn repeated_cancellation_counts_one_transition() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    scheduler.admit(spec(1), 0).unwrap();

    assert_eq!(
        scheduler.cancel(RequestId(1)).unwrap(),
        RequestStatus::Cancelled
    );
    assert_eq!(
        scheduler.cancel(RequestId(1)).unwrap(),
        RequestStatus::Cancelled
    );
    assert_eq!(scheduler.stats().cancelled_requests, 1);
}

#[test]
fn prefill_completion_commits_actual_progress_before_decode() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    let mut request = spec(1);
    request.prompt_tokens = 13;
    request.max_output_tokens = 1;
    scheduler.admit(request, 0).unwrap();

    let first = scheduler.dispatch(0).unwrap().unwrap();
    assert_eq!(first.kind, DispatchKind::Prefill);
    assert_eq!(first.token_budget, 8);
    let completion = scheduler
        .complete_quantum_with_progress(first.request_id, 0, 3, false, false)
        .unwrap();
    assert_eq!(completion.status, RequestStatus::Queued);
    assert_eq!(scheduler.stats().prefill_chunks, 1);
    assert_eq!(scheduler.stats().prefill_tokens, 3);

    let second = scheduler.dispatch(1).unwrap().unwrap();
    assert_eq!(second.kind, DispatchKind::Prefill);
    assert_eq!(second.token_budget, 8);
    scheduler
        .complete_quantum_with_progress(second.request_id, 0, 8, false, false)
        .unwrap();
    let third = scheduler.dispatch(2).unwrap().unwrap();
    assert_eq!(third.kind, DispatchKind::Prefill);
    assert_eq!(third.token_budget, 2);
    scheduler
        .complete_quantum_with_progress(third.request_id, 0, 2, true, false)
        .unwrap();
    assert_eq!(scheduler.stats().prefill_chunks, 3);
    assert_eq!(scheduler.stats().prefill_tokens, 13);
    let decode = scheduler.dispatch(3).unwrap().unwrap();
    assert_eq!(decode.kind, DispatchKind::Decode);
    assert_eq!(decode.token_budget, 1);
    assert_eq!(
        scheduler
            .complete_quantum(decode.request_id, 1, false)
            .unwrap()
            .status,
        RequestStatus::Finished
    );
}

#[test]
fn dispatch_batch_tracks_each_in_flight_request() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    for id in 1..=3 {
        let mut request = spec(id);
        request.prefix_reused_tokens = request.prompt_tokens;
        scheduler.admit(request, 0).unwrap();
    }
    let dispatches = scheduler.dispatch_batch(0, 3).unwrap();
    assert_eq!(dispatches.len(), 3);
    assert!(dispatches
        .iter()
        .all(|dispatch| scheduler.status(dispatch.request_id) == Some(RequestStatus::Running)));
    for dispatch in dispatches {
        scheduler
            .complete_quantum(dispatch.request_id, 1, false)
            .unwrap();
    }
    assert_eq!(scheduler.stats().dispatched_batches, 1);
    assert_eq!(scheduler.stats().max_batch_width, 3);
}

#[test]
fn aborted_quantum_releases_the_scheduler_transaction() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    scheduler.admit(spec(1), 0).unwrap();
    scheduler.dispatch(0).unwrap().unwrap();
    assert_eq!(
        scheduler.abort_quantum(RequestId(1)).unwrap(),
        RequestStatus::Cancelled
    );
    assert_eq!(scheduler.reserved_kv_bytes(), 0);
    assert!(!scheduler.has_runnable_requests());
    assert_eq!(scheduler.dispatch(1).unwrap(), None);
}

#[test]
fn overload_is_typed_and_does_not_reserve_bytes() {
    let mut selected = policy();
    selected.max_active_requests = 1;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    assert!(matches!(
        scheduler.admit(spec(1), 0).unwrap(),
        AdmissionOutcome::Admitted { .. }
    ));
    let reserved = scheduler.reserved_kv_bytes();
    assert_eq!(
        scheduler.admit(spec(2), 0).unwrap(),
        AdmissionOutcome::Rejected {
            reason: AdmissionReject::ActiveLimit
        }
    );
    assert_eq!(scheduler.reserved_kv_bytes(), reserved);
}

#[test]
fn page_capacity_rejects_then_recovers_after_cancellation() {
    let mut selected = policy();
    selected.max_reserved_kv_bytes = 16 * 64;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    let mut first = spec(1);
    first.prompt_tokens = 1;
    first.max_output_tokens = 1;
    let mut second = first.clone();
    second.id = RequestId(2);

    assert_eq!(
        scheduler.admit(first, 0).unwrap(),
        AdmissionOutcome::Admitted {
            reserved_kv_bytes: 16 * 64
        }
    );
    assert_eq!(
        scheduler.admit(second.clone(), 0).unwrap(),
        AdmissionOutcome::Rejected {
            reason: AdmissionReject::KvCapacity
        }
    );
    scheduler.cancel(RequestId(1)).unwrap();
    second.id = RequestId(3);
    assert!(matches!(
        scheduler.admit(second, 0).unwrap(),
        AdmissionOutcome::Admitted { .. }
    ));
}

#[test]
fn configured_batch_width_caps_dispatch() {
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    for id in 1..=6 {
        scheduler.admit(spec(id), 0).unwrap();
    }
    assert_eq!(scheduler.dispatch_batch(0, u32::MAX).unwrap().len(), 4);
}

#[test]
fn decode_width_admission_rejects_rows_above_batch_limit() {
    let mut selected = policy();
    selected.max_batch_requests = 4;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    let mut request = spec(1);
    request.decode_width = NonZeroU32::new(5).unwrap();
    assert_eq!(
        scheduler.admit(request, 0).unwrap(),
        AdmissionOutcome::Rejected {
            reason: AdmissionReject::DecodeWidthLimit,
        }
    );
}

#[test]
fn dispatch_batch_caps_total_decode_rows() {
    let mut selected = policy();
    selected.max_batch_requests = 5;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    let mut group = spec(1);
    group.prefix_reused_tokens = group.prompt_tokens;
    group.decode_width = NonZeroU32::new(5).unwrap();
    group.max_output_tokens = 20;
    let mut single = spec(2);
    single.prefix_reused_tokens = single.prompt_tokens;
    scheduler.admit(group, 0).unwrap();
    scheduler.admit(single, 0).unwrap();

    let dispatches = scheduler.dispatch_batch(0, 2).unwrap();
    assert_eq!(dispatches.len(), 1);
    assert_eq!(dispatches[0].request_id, RequestId(1));
    assert_eq!(dispatches[0].token_budget, 20);
    scheduler.complete_quantum(RequestId(1), 20, false).unwrap();
    let next = scheduler.dispatch(1).unwrap().unwrap();
    assert_eq!(next.request_id, RequestId(2));
    assert_eq!(next.token_budget, selected.service_quantum_tokens);
}

#[test]
fn decode_width_preserves_prefill_and_caps_decode_charges() {
    let mut selected = policy();
    selected.max_batch_requests = 5;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    let mut request = spec(1);
    request.prompt_tokens = 2 * u64::from(selected.prefill_chunk_tokens);
    request.decode_width = NonZeroU32::new(5).unwrap();
    scheduler.admit(request, 0).unwrap();

    let before = scheduler.requests[&RequestId(1)].virtual_runtime;
    for index in 0..2 {
        let dispatch = scheduler.dispatch(index).unwrap().unwrap();
        assert_eq!(dispatch.kind, DispatchKind::Prefill);
        assert_eq!(dispatch.token_budget, selected.prefill_chunk_tokens);
        scheduler
            .complete_prefill(dispatch.request_id, dispatch.token_budget, index == 1, 0)
            .unwrap();
    }
    let after_prefill = scheduler.requests[&RequestId(1)].virtual_runtime;
    assert_eq!(
        after_prefill - before,
        2 * u128::from(selected.prefill_chunk_tokens) * 1_024
    );
    for (emitted, steps) in [(6, 4), (3, 3)] {
        let dispatch = scheduler.dispatch(2).unwrap().unwrap();
        assert_eq!(dispatch.kind, DispatchKind::Decode);
        let before = scheduler.requests[&RequestId(1)].virtual_runtime;
        scheduler
            .complete_quantum(dispatch.request_id, emitted, false)
            .unwrap();
        let after = scheduler.requests[&RequestId(1)].virtual_runtime;
        assert_eq!(after - before, steps * 1_024);
    }
}

#[test]
fn decode_budget_policy_rejects_overflowing_product() {
    let mut selected = policy();
    selected.max_batch_requests = u32::MAX / selected.service_quantum_tokens;
    assert!(selected.validate().is_ok());
    selected.max_batch_requests += 1;
    assert_eq!(
        selected.validate(),
        Err(SchedulerError::InvalidPolicy(
            "decode quantum token budget must fit u32"
        ))
    );
}

#[test]
fn decode_width_charges_surviving_choice_in_full_steps() {
    let mut selected = policy();
    selected.max_batch_requests = 5;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    let mut group = spec(1);
    group.prefix_reused_tokens = group.prompt_tokens;
    group.decode_width = NonZeroU32::new(5).unwrap();
    group.max_output_tokens = 80;
    let mut single = spec(2);
    single.prefix_reused_tokens = single.prompt_tokens;
    single.max_output_tokens = 16;
    scheduler.admit(group, 0).unwrap();
    scheduler.admit(single, 0).unwrap();

    for round in 0..4 {
        for request_id in [RequestId(1), RequestId(2)] {
            let dispatch = scheduler.dispatch(round).unwrap().unwrap();
            assert_eq!(dispatch.request_id, request_id);
            assert_eq!(dispatch.kind, DispatchKind::Decode);
            let before = scheduler.requests[&request_id].virtual_runtime;
            scheduler
                .complete_quantum(request_id, 4, round == 3)
                .unwrap();
            let after = scheduler.requests[&request_id].virtual_runtime;
            assert_eq!(after - before, 4 * 1_024);
        }
        assert_eq!(
            scheduler.requests[&RequestId(1)].virtual_runtime,
            scheduler.requests[&RequestId(2)].virtual_runtime
        );
    }
    assert!(!scheduler.has_runnable_requests());
}

#[test]
fn decode_width_charges_virtual_runtime_in_steps() {
    let mut selected = policy();
    selected.max_batch_requests = 5;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    let mut group = spec(1);
    group.prefix_reused_tokens = group.prompt_tokens;
    group.decode_width = NonZeroU32::new(5).unwrap();
    group.max_output_tokens = 80;
    let mut single = spec(2);
    single.prefix_reused_tokens = single.prompt_tokens;
    single.max_output_tokens = 16;
    scheduler.admit(group, 0).unwrap();
    scheduler.admit(single, 0).unwrap();

    let mut ids = Vec::new();
    let initial_group_runtime = scheduler.requests[&RequestId(1)].virtual_runtime;
    let initial_single_runtime = scheduler.requests[&RequestId(2)].virtual_runtime;
    assert_eq!(initial_group_runtime, initial_single_runtime);
    for dispatch_index in 0..8 {
        let dispatch = scheduler.dispatch(dispatch_index).unwrap().unwrap();
        ids.push(dispatch.request_id);
        match dispatch.request_id {
            RequestId(1) => {
                assert_eq!(dispatch.token_budget, 20);
            }
            RequestId(2) => {
                assert_eq!(dispatch.token_budget, 4);
            }
            _ => unreachable!("fairness fixture selected another request"),
        }
        scheduler
            .complete_quantum(dispatch.request_id, dispatch.token_budget, false)
            .unwrap();
        if dispatch_index % 2 == 1 {
            let group_runtime = scheduler.requests[&RequestId(1)].virtual_runtime;
            let single_runtime = scheduler.requests[&RequestId(2)].virtual_runtime;
            assert_eq!(
                group_runtime - initial_group_runtime,
                single_runtime - initial_single_runtime
            );
        }
    }
    assert_eq!(
        ids,
        vec![
            RequestId(1),
            RequestId(2),
            RequestId(1),
            RequestId(2),
            RequestId(1),
            RequestId(2),
            RequestId(1),
            RequestId(2),
        ]
    );
    assert_eq!(
        scheduler.requests[&RequestId(1)].virtual_runtime - initial_group_runtime,
        scheduler.requests[&RequestId(2)].virtual_runtime - initial_single_runtime
    );
    assert!(!scheduler.has_runnable_requests());
}

#[test]
fn old_trace_without_decode_width_defaults_and_verifies() {
    let mut value: serde_json::Value =
        serde_json::from_slice(include_bytes!("../../../../fixtures/service-trace.json")).unwrap();
    for request in value["requests"].as_array_mut().unwrap() {
        request["spec"]
            .as_object_mut()
            .unwrap()
            .remove("decode_width");
    }
    let bytes = serde_json::to_vec(&value).unwrap();
    let trace: ServiceTrace = serde_json::from_slice(&bytes).unwrap();
    assert!(trace
        .requests
        .iter()
        .all(|request| request.spec.decode_width == NonZeroU32::MIN));
    assert!(run_service_trace_json(&bytes).unwrap().oracle_verified);
}

#[test]
fn cancellation_bound_uses_each_request_decode_width() {
    let (trace, report) = cancellation_trace(5);
    assert_eq!(
        report.stats.max_cancellation_overshoot_tokens,
        trace.policy.service_quantum_tokens * 5
    );
    verify_service_trace(&trace, &report).unwrap();

    let (mut single_trace, mut single_report) = cancellation_trace(1);
    let overshoot = single_trace.policy.service_quantum_tokens + 1;
    single_trace.requests[0].spec.max_output_tokens = u64::from(overshoot);
    single_trace.requests[0].isolated_tokens.push(overshoot);
    for event in &mut single_report.events {
        match event {
            ServiceEvent::Dispatch { token_budget, .. } => *token_budget = overshoot,
            ServiceEvent::Complete {
                at_ns,
                emitted_tokens,
                ..
            } => {
                *at_ns = u64::from(overshoot);
                *emitted_tokens = overshoot;
            }
            _ => {}
        }
    }
    single_report.results[0].output_tokens.push(overshoot);
    single_report.stats.emitted_tokens += 1;
    single_report.stats.max_cancellation_overshoot_tokens = overshoot;
    assert_eq!(
        verify_service_trace(&single_trace, &single_report),
        Err(SchedulerError::InvalidTrace(
            "cancellation bound exceeded".into()
        ))
    );
}

#[test]
fn event_oracle_rejects_a_mutated_transcript() {
    let bytes = include_bytes!("../../../../fixtures/service-trace.json");
    let trace: ServiceTrace = serde_json::from_slice(bytes).unwrap();
    let mut report = run_service_trace_json(bytes).unwrap();
    let result = report
        .results
        .iter_mut()
        .find(|result| result.status == RequestStatus::Finished)
        .unwrap();
    result.output_tokens[0] ^= 1;
    assert!(verify_service_trace(&trace, &report).is_err());
}

#[test]
fn session_state_admission_rejects_the_next_session() {
    let mut selected = policy();
    selected.session_state_bytes = 128;
    let one = 64 * 64 + selected.session_state_bytes;
    selected.max_reserved_kv_bytes = 2 * one;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    for id in 0..2 {
        assert_eq!(
            scheduler.admit(spec(id), 0).unwrap(),
            AdmissionOutcome::Admitted {
                reserved_kv_bytes: one,
            }
        );
    }
    assert_eq!(
        scheduler.admit(spec(2), 0).unwrap(),
        AdmissionOutcome::Rejected {
            reason: AdmissionReject::KvCapacity,
        }
    );
    scheduler.cancel(RequestId(0)).unwrap();
    assert_eq!(scheduler.reserved_kv_bytes(), one);
}

#[test]
fn session_state_policy_defaults_to_zero() {
    let expected = policy();
    let mut value = serde_json::to_value(expected).unwrap();
    value.as_object_mut().unwrap().remove("session_state_bytes");
    let restored: SchedulerPolicy = serde_json::from_value(value).unwrap();
    assert_eq!(restored, expected);
}

#[test]
fn service_trace_with_a_retired_memory_field_is_rejected() {
    let fixture = include_bytes!("../../../../fixtures/service-trace.json");
    for field in ["sequence_metadata_bytes", "request_workspace_bytes"] {
        let mut trace: serde_json::Value = serde_json::from_slice(fixture).unwrap();
        trace["policy"][field] = serde_json::json!(4096);
        let bytes = serde_json::to_vec(&trace).unwrap();
        let error = run_service_trace_json(&bytes).unwrap_err();
        assert!(
            matches!(&error, SchedulerError::Json(message) if message.contains(field)),
            "{field}: {error:?}"
        );
    }
}

#[test]
fn forked_requests_charge_each_state_and_shared_prefix_once() {
    let mut selected = policy();
    selected.session_state_bytes = 128;
    let children = 3;
    let shared_prefix = 32;
    let private_tokens = 16;
    let retained_snapshots = 1;
    let state_bytes = (children + retained_snapshots) * selected.session_state_bytes;
    let kv_bytes = (shared_prefix + children * private_tokens) * selected.kv_bytes_per_token;
    selected.max_reserved_kv_bytes = state_bytes + kv_bytes;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    let mut parent = spec(0);
    parent.prompt_tokens = shared_prefix - 1;
    parent.max_output_tokens = 1;
    assert!(matches!(
        scheduler.admit(parent, 0).unwrap(),
        AdmissionOutcome::Admitted { .. }
    ));
    for id in 1..=children {
        let mut child = spec(id);
        child.prompt_tokens = shared_prefix;
        child.prefix_reused_tokens = shared_prefix;
        child.max_output_tokens = private_tokens;
        assert_eq!(
            scheduler.admit(child, 0).unwrap(),
            AdmissionOutcome::Admitted {
                reserved_kv_bytes: selected.session_state_bytes
                    + private_tokens * selected.kv_bytes_per_token,
            }
        );
    }
    assert_eq!(scheduler.reserved_kv_bytes(), state_bytes + kv_bytes);
    assert_eq!(
        scheduler.admit(spec(children + 1), 0).unwrap(),
        AdmissionOutcome::Rejected {
            reason: AdmissionReject::KvCapacity,
        }
    );
}

#[test]
fn choice_group_charges_state_copies_and_one_shared_prefix() {
    for retained in 0..=2 {
        let mut selected = policy();
        selected.session_state_bytes = 128;
        let choices = 3;
        let shared_prefix = 32;
        let private_tokens = 16;
        let state_bytes = (choices + retained) * selected.session_state_bytes;
        let kv_bytes = (shared_prefix + choices * private_tokens) * selected.kv_bytes_per_token;
        selected.max_reserved_kv_bytes = state_bytes + kv_bytes;
        let mut scheduler = ContinuousScheduler::new(selected).unwrap();
        let mut group = spec(0);
        group.session_state_copies = std::num::NonZeroU64::new(choices + retained).unwrap();
        group.prompt_tokens = shared_prefix;
        group.max_output_tokens = choices * private_tokens;
        assert_eq!(
            scheduler.admit(group, 0).unwrap(),
            AdmissionOutcome::Admitted {
                reserved_kv_bytes: state_bytes + kv_bytes,
            }
        );
        assert_eq!(scheduler.reserved_kv_bytes(), state_bytes + kv_bytes);
        assert_eq!(
            scheduler.admit(spec(1), 0).unwrap(),
            AdmissionOutcome::Rejected {
                reason: AdmissionReject::KvCapacity,
            }
        );
        scheduler.cancel(RequestId(0)).unwrap();
        assert_eq!(scheduler.reserved_kv_bytes(), 0);
    }
}

#[test]
fn state_copy_count_defaults_to_one_and_rejects_zero() {
    let expected = spec(0);
    let mut value = serde_json::to_value(&expected).unwrap();
    value
        .as_object_mut()
        .unwrap()
        .remove("session_state_copies");
    assert_eq!(
        serde_json::from_value::<RequestSpec>(value.clone()).unwrap(),
        expected
    );
    value["session_state_copies"] = serde_json::json!(0);
    assert!(serde_json::from_value::<RequestSpec>(value).is_err());
}

#[test]
fn state_copy_multiplication_overflow_is_typed() {
    let mut selected = policy();
    selected.session_state_bytes = u64::MAX / 2 + 1;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    let mut group = spec(0);
    group.session_state_copies = std::num::NonZeroU64::new(2).unwrap();
    assert_eq!(
        scheduler.admit(group, 0),
        Err(SchedulerError::AccountingOverflow)
    );
    assert_eq!(scheduler.reserved_kv_bytes(), 0);
}

#[test]
fn session_state_reservation_overflow_is_typed() {
    let mut selected = policy();
    selected.session_state_bytes = u64::MAX;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    assert_eq!(
        scheduler.admit(spec(0), 0),
        Err(SchedulerError::AccountingOverflow)
    );
    assert_eq!(scheduler.reserved_kv_bytes(), 0);
}

#[test]
fn host_credit_covers_only_the_requests_own_tracker() {
    use crate::{MemoryBudget, MemoryTracker, MemoryTrackerRoot};
    let ledger = SessionMemoryLedger::new();
    let owner = ledger.test_reservation(RequestId(1));
    owner.set_promised(64).unwrap();
    let limit = MemoryBudget::limited(32).unwrap();
    let root = MemoryTrackerRoot::new(limit);
    let host = MemoryTracker::child(limit, root.clone());
    let mut sibling = MemoryTracker::child(limit, root.clone());
    owner.reserve_host(host.clone(), 32).unwrap();
    let mut request = host.clone();
    *request.allocation_context() = owner.allocation_context();
    *sibling.allocation_context() = owner.allocation_context();
    let class = MemoryClass::ContractBuffer;
    for tracker in [&host, &sibling] {
        assert!(matches!(
            tracker.reserve(class, 1),
            Err(MemoryError::BudgetExceeded { .. })
        ));
    }
    let first = request.allocate(class, 20).unwrap();
    assert!(matches!(
        request.reserve(class, 13),
        Err(MemoryError::BudgetExceeded { .. })
    ));
    let tail = request.reserve(class, 12).unwrap();
    drop(tail);
    assert_eq!(host.reserved_bytes(), 12);
    assert_eq!(root.reserved_bytes(), 12);
    assert_eq!(root.owned_bytes(), 20);
    owner.set_promised(0).unwrap();
    assert_eq!(root.reserved_bytes(), 0);
    assert_eq!(ledger.total_bytes(), 20);
    drop(first);
    assert_eq!(ledger.total_bytes(), 0);
    assert_eq!(root.owned_bytes(), 0);
    drop(request.allocate(class, 32).unwrap());
    assert_eq!(root.reserved_bytes(), 0);
}

#[test]
fn host_credit_is_private_to_batches_of_one_owner() {
    let ledger = SessionMemoryLedger::new();
    let parent = ledger.test_reservation(RequestId(1));
    let other = ledger.test_reservation(RequestId(2));
    parent.set_promised(32).unwrap();
    let mut host = crate::MemoryTracker::new(crate::MemoryBudget::limited(32).unwrap());
    parent.reserve_host(host.clone(), 32).unwrap();
    let class = MemoryClass::ContractBuffer;
    *host.allocation_context() = AllocationContext::shared(vec![
        parent.allocation_context(),
        other.allocation_context(),
    ]);
    assert!(matches!(
        host.reserve(class, 1),
        Err(MemoryError::BudgetExceeded { .. })
    ));
    *host.allocation_context() = AllocationContext::shared(vec![
        parent.allocation_context(),
        parent.allocation_context(),
    ]);
    let scratch = host.allocate(class, 32).unwrap();
    assert_eq!(host.reserved_bytes(), 0);
    drop(scratch);
    assert_eq!(host.reserved_bytes(), 32);
    parent.set_promised(0).unwrap();
    assert!(host.is_empty());
}

#[test]
fn host_credit_tracks_overlapping_reservations_in_either_release_order() {
    use crate::{MemoryBudget, MemoryTracker};
    for (first, second) in [(15, 3), (3, 15), (10, 10), (4, 4)] {
        let owner = SessionMemoryLedger::new().test_reservation(RequestId(1));
        owner.set_promised(32).unwrap();
        let mut host = MemoryTracker::new(MemoryBudget::limited(20).unwrap());
        owner.reserve_host(host.clone(), 10).unwrap();
        *host.allocation_context() = owner.allocation_context();
        let a = host.reserve(MemoryClass::ContractBuffer, first).unwrap();
        let b = host.reserve(MemoryClass::ContractBuffer, second).unwrap();
        assert_eq!(host.reserved_bytes(), 10.max(first + second));
        drop(a);
        assert_eq!(host.reserved_bytes(), 10.max(second));
        let active = b.commit().unwrap();
        assert_eq!(host.owned_bytes(), second);
        assert_eq!(host.reserved_bytes(), 10_u64.saturating_sub(second));
        drop(active);
        assert_eq!(host.reserved_bytes(), 10);
        owner.set_promised(0).unwrap();
        assert!(host.is_empty());
    }
}

#[test]
fn host_credit_releases_excess_capacity_first() {
    use crate::{MemoryBudget, MemoryTracker};
    let owner = SessionMemoryLedger::new().test_reservation(RequestId(1));
    owner.set_promised(64).unwrap();
    let host = MemoryTracker::new(MemoryBudget::limited(24).unwrap());
    owner.reserve_host(host.clone(), 16).unwrap();
    let mut request = host.clone();
    *request.allocation_context() = owner.allocation_context();
    let class = MemoryClass::ContractBuffer;
    let first = request.allocate(class, 8).unwrap();
    let second = request.reserve(class, 16).unwrap();
    drop(first);
    assert_eq!(host.reserved_bytes(), 16);
    let third = host.allocate(class, 8).unwrap();
    drop(second);
    assert_eq!(host.reserved_bytes(), 16);
    let last = request.allocate(class, 16).unwrap();
    assert_eq!(host.owned_bytes(), 24);
    owner.set_promised(0).unwrap();
    drop((last, third));
    assert!(host.is_empty());
}

#[test]
fn session_memory_ledger_keeps_live_owner_after_request_release() {
    let ledger = SessionMemoryLedger::new();
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    scheduler.bind_memory_ledger(ledger.clone()).unwrap();
    let request = spec(1);
    let outcome = scheduler.admit(request, 0).unwrap();
    let AdmissionOutcome::Admitted { reserved_kv_bytes } = outcome else {
        panic!("request was rejected");
    };
    let reservation = ledger.reservation(RequestId(1)).unwrap();

    let guard = reservation.allocate(reserved_kv_bytes + 1).unwrap();
    assert_eq!(ledger.total_bytes(), reserved_kv_bytes + 1);

    scheduler.cancel(RequestId(1)).unwrap();
    assert_eq!(scheduler.reserved_kv_bytes(), reserved_kv_bytes + 1);
    scheduler.prune_terminal();
    assert_eq!(
        scheduler.bind_memory_ledger(SessionMemoryLedger::new()),
        Err(SchedulerError::MemoryLedgerBound)
    );
    drop(guard);
    assert_eq!(ledger.total_bytes(), 0);
    assert_eq!(scheduler.reserved_kv_bytes(), 0);
    scheduler.prune_terminal();
    drop(reservation);
    assert!(ledger.reservation(RequestId(1)).is_none());
}

#[test]
fn group_admission_rejects_retained_owner_without_changing_accounting() {
    let ledger = SessionMemoryLedger::new();
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    scheduler.bind_memory_ledger(ledger.clone()).unwrap();
    let retained = ledger.test_reservation(RequestId(3));
    let guard = retained.allocate(1).unwrap();
    let before_bytes = ledger.total_bytes();
    let before_stats = scheduler.stats();

    assert_eq!(
        scheduler.admit_group(&group(), 0),
        Err(SchedulerError::DuplicateRequest(RequestId(3)))
    );
    assert_eq!(ledger.total_bytes(), before_bytes);
    assert_eq!(scheduler.reserved_kv_bytes(), before_bytes);
    assert_eq!(scheduler.stats(), before_stats);

    drop(guard);
    drop(retained);
    assert_eq!(ledger.total_bytes(), 0);
}

#[test]
fn dropping_scheduler_releases_promise_but_keeps_live_guard() {
    let ledger = SessionMemoryLedger::new();
    let reservation;
    let guard;
    let promised = {
        let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
        scheduler.bind_memory_ledger(ledger.clone()).unwrap();
        let outcome = scheduler.admit(spec(1), 0).unwrap();
        let AdmissionOutcome::Admitted { reserved_kv_bytes } = outcome else {
            panic!("request was rejected");
        };
        reservation = ledger.reservation(RequestId(1)).unwrap();
        guard = reservation.allocate(reserved_kv_bytes / 2).unwrap();
        reserved_kv_bytes
    };
    assert_eq!(ledger.total_bytes(), promised / 2);
    drop(guard);
    assert_eq!(ledger.total_bytes(), 0);
    drop(reservation);
}

#[test]
fn scalar_allocation_charge_covers_every_backend_class() {
    let ledger = SessionMemoryLedger::new();
    let reservation = ledger.test_reservation(RequestId(1));
    let mut backend = CpuBackend::new();
    let buffers = {
        let context = reservation.allocation_context();
        let mut backend = context.enter_backend(&mut backend).unwrap();
        MemoryClass::ALL
            .into_iter()
            .map(|class| {
                let buffer = backend
                    .allocate_classified(BufferLayout::u32(1).unwrap(), class)
                    .unwrap();
                assert_eq!(ledger.total_bytes(), backend.memory_accounting().live_bytes);
                buffer
            })
            .collect::<Vec<_>>()
    };
    drop(buffers);
    assert_eq!(ledger.total_bytes(), backend.memory_accounting().live_bytes);
    assert_eq!(ledger.total_bytes(), 0);
}

#[test]
fn tracker_clones_keep_independent_allocation_contexts() {
    let ledger = SessionMemoryLedger::new();
    let reservation = ledger.test_reservation(RequestId(1));
    let context = reservation.allocation_context();
    let mut tracker = crate::MemoryTracker::default();
    let mut unrelated = CpuBackend::with_memory_tracker(tracker.clone());
    let tracker_scope = context.enter_tracker(&mut tracker);
    let mut charged = CpuBackend::with_memory_tracker(tracker_scope.clone());
    let layout = BufferLayout::u32(1).unwrap();
    let owned = charged
        .allocate_classified(layout, MemoryClass::Activation)
        .unwrap();
    let before = charged.memory_accounting();
    assert_eq!(ledger.total_bytes(), before.live_bytes);
    let other = unrelated
        .allocate_classified(layout, MemoryClass::Activation)
        .unwrap();
    assert!(unrelated.memory_accounting().live_bytes > before.live_bytes);
    assert_eq!(ledger.total_bytes(), before.live_bytes);
    drop(owned);
    assert_eq!(ledger.total_bytes(), 0);
    assert!(unrelated.memory_accounting().live_bytes > 0);
    drop(other);
    assert_eq!(unrelated.memory_accounting().live_bytes, 0);
}

#[test]
fn backend_allocation_charge_survives_request_completion_and_cross_thread_drop() {
    let ledger = SessionMemoryLedger::new();
    let mut scheduler = ContinuousScheduler::new(policy()).unwrap();
    scheduler.bind_memory_ledger(ledger.clone()).unwrap();
    let mut request = spec(1);
    request.prefix_reused_tokens = request.prompt_tokens;
    request.max_output_tokens = 1;
    scheduler.admit(request, 0).unwrap();
    let reservation = ledger.reservation(RequestId(1)).unwrap();
    let mut backend = CpuBackend::new();
    let (kv, recurrent) = {
        let context = reservation.allocation_context();
        let mut backend = context.enter_backend(&mut backend).unwrap();
        let kv = backend
            .allocate_classified(BufferLayout::u32(4).unwrap(), MemoryClass::KvCache)
            .unwrap();
        let recurrent = backend
            .allocate_classified(BufferLayout::f32(4).unwrap(), MemoryClass::RecurrentState)
            .unwrap();
        let dispatch = scheduler.dispatch(0).unwrap().unwrap();
        assert_eq!(dispatch.kind, DispatchKind::Decode);
        assert_eq!(
            scheduler
                .complete_quantum(RequestId(1), 1, false)
                .unwrap()
                .status,
            RequestStatus::Finished
        );
        (kv, recurrent)
    };
    let accounting = backend.memory_accounting();
    assert_eq!(ledger.total_bytes(), accounting.live_bytes);
    assert_eq!(
        accounting.class(MemoryClass::KvCache).live_bytes,
        accounting.class(MemoryClass::RecurrentState).live_bytes
    );
    let worker = std::thread::spawn(move || drop((kv, recurrent)));
    worker.join().unwrap();
    assert_eq!(ledger.total_bytes(), 0);
    assert_eq!(backend.memory_accounting().live_bytes, 0);
}

#[test]
fn batch_allocation_charge_matches_backend_and_nested_private_owner() {
    let first_ledger = SessionMemoryLedger::new();
    let second_ledger = SessionMemoryLedger::new();
    let ambient_ledger = SessionMemoryLedger::new();
    let first = first_ledger.test_reservation(RequestId(1));
    let second = second_ledger.test_reservation(RequestId(2));
    let ambient = ambient_ledger.test_reservation(RequestId(3));
    let shared_layout = BufferLayout::u32(4).unwrap();
    let private_layout = BufferLayout::u32(1).unwrap();
    let shared_bytes = u64::try_from(shared_layout.bytes()).unwrap();
    let private_bytes = u64::try_from(private_layout.bytes()).unwrap();
    let mut backend = CpuBackend::new();

    let (shared, private) = {
        let ambient_context = ambient.allocation_context();
        let mut ambient_scope = ambient_context.enter_backend(&mut backend).unwrap();
        let context = AllocationContext::shared(vec![
            first.allocation_context(),
            second.allocation_context(),
        ]);
        let mut backend = context.enter_backend(&mut *ambient_scope).unwrap();
        let shared = backend
            .allocate_classified(shared_layout, MemoryClass::ContractBuffer)
            .unwrap();
        let private = {
            let private_context = first.allocation_context();
            let mut backend = private_context.enter_backend(&mut *backend).unwrap();
            backend
                .allocate_classified(private_layout, MemoryClass::KvCache)
                .unwrap()
        };
        let accounting = backend.memory_accounting();
        assert_eq!(accounting.live_bytes, shared_bytes + private_bytes);
        assert_eq!(
            first_ledger.total_bytes() + second_ledger.total_bytes(),
            accounting.live_bytes
        );
        assert_eq!(first_ledger.total_bytes(), shared_bytes / 2 + private_bytes);
        assert_eq!(second_ledger.total_bytes(), shared_bytes - shared_bytes / 2);
        assert_eq!(ambient_ledger.total_bytes(), 0);
        (shared, private)
    };

    drop(private);
    drop(shared);
    assert_eq!(first_ledger.total_bytes(), 0);
    assert_eq!(second_ledger.total_bytes(), 0);
    assert_eq!(ambient_ledger.total_bytes(), 0);
    assert_eq!(backend.memory_accounting().live_bytes, 0);
}

#[test]
fn batch_allocation_charge_rolls_back_before_backend_reservation() {
    let first_ledger = SessionMemoryLedger::new();
    let second_ledger = SessionMemoryLedger::new();
    let first = first_ledger.test_reservation(RequestId(1));
    let second = second_ledger.test_reservation(RequestId(2));
    let layout = BufferLayout::u32(4).unwrap();
    let bytes = u64::try_from(layout.bytes()).unwrap();
    second_ledger.set_limit(bytes / 2 - 1).unwrap();
    let mut backend = CpuBackend::new();
    let before = backend.memory_accounting();

    let result = {
        let context = AllocationContext::shared(vec![
            first.allocation_context(),
            second.allocation_context(),
        ]);
        let mut backend = context.enter_backend(&mut backend).unwrap();
        backend.allocate_classified(layout, MemoryClass::ContractBuffer)
    };

    assert!(matches!(
        result,
        Err(crate::BackendError::Memory(
            MemoryError::BudgetExceeded { .. }
        ))
    ));
    assert_eq!(first_ledger.total_bytes(), 0);
    assert_eq!(second_ledger.total_bytes(), 0);
    assert_eq!(backend.memory_accounting(), before);
}

#[test]
fn admission_charge_rejects_before_backend_allocation() {
    let ledger = SessionMemoryLedger::new();
    ledger.set_limit(0).unwrap();
    let reservation = ledger.test_reservation(RequestId(1));
    let mut backend = CpuBackend::new();
    let context = reservation.allocation_context();
    let mut backend = context.enter_backend(&mut backend).unwrap();
    assert!(matches!(
        backend.allocate_classified(BufferLayout::u32(4).unwrap(), MemoryClass::KvCache),
        Err(crate::BackendError::Memory(
            MemoryError::BudgetExceeded { .. }
        ))
    ));
    assert_eq!(ledger.total_bytes(), 0);
    assert_eq!(backend.memory_accounting().live_bytes, 0);
}

#[test]
fn backend_budget_failure_releases_admission_charge() {
    let ledger = SessionMemoryLedger::new();
    let reservation = ledger.test_reservation(RequestId(1));
    let mut backend = CpuBackend::new();
    backend
        .set_memory_budget(crate::MemoryBudget::Bytes(NonZeroU64::MIN))
        .unwrap();
    let context = reservation.allocation_context();
    let mut backend = context.enter_backend(&mut backend).unwrap();
    assert!(matches!(
        backend.allocate_classified(BufferLayout::u32(4).unwrap(), MemoryClass::KvCache),
        Err(crate::BackendError::Memory(
            MemoryError::BudgetExceeded { .. }
        ))
    ));
    assert_eq!(ledger.total_bytes(), 0);
    let accounting = backend.memory_accounting();
    assert_eq!(accounting.live_bytes, 0);
    assert_eq!(accounting.reserved_bytes, 0);
}

#[test]
fn configured_memory_admission_rounds_parent_and_each_child() {
    let ledger = SessionMemoryLedger::new();
    let mut selected = policy();
    selected.session_state_bytes = 100;
    selected.kv_page_tokens = 16;
    selected.kv_bytes_per_token = 3;
    let mut scheduler = ContinuousScheduler::new(selected).unwrap();
    scheduler.bind_memory_ledger(ledger).unwrap();
    let mut request = spec(1);
    request.prompt_tokens = 10;
    request.prefix_reused_tokens = 4;
    request.max_output_tokens = 9;
    request.session_state_copies = NonZeroU64::new(4).unwrap();
    request.memory_plan = Some(SessionMemoryPlan::children(NonZeroU64::new(3).unwrap()));
    let expected_state = (100 + crate::session_position_bytes().unwrap()) * 4;
    let expected_parent = 16 * 3;
    let expected_child = 16 * 3;
    assert_eq!(
        scheduler.admit(request, 0).unwrap(),
        AdmissionOutcome::Admitted {
            reserved_kv_bytes: expected_state + expected_parent + 3 * expected_child,
        }
    );
}

#[test]
fn request_memory_promise_follows_the_prompt_and_context() {
    let mut sized = policy();
    sized.request_memory = RequestMemoryPromise {
        workspace: RequestWorkspace {
            fixed_bytes: 1_000,
            prefill_row_bytes: 10,
            prefill_chunk_rows: NonZeroU64::new(8).unwrap(),
        },
        fixed_metadata_bytes: 100,
        metadata_token_bytes: 3,
    };
    let reserved = |selected: SchedulerPolicy, prompt_tokens: u64| {
        let mut scheduler = ContinuousScheduler::new(selected).unwrap();
        let request = RequestSpec {
            prompt_tokens,
            ..spec(1)
        };
        match scheduler.admit(request, 0).unwrap() {
            AdmissionOutcome::Admitted { reserved_kv_bytes } => reserved_kv_bytes,
            other => panic!("prompt {prompt_tokens}: {other:?}"),
        }
    };
    // Rows are min(p, 8) + min(p - min(p, 8), 7); the context adds 20 output tokens.
    for (prompt_tokens, rows) in [(1, 1), (4, 4), (8, 8), (9, 9), (15, 15), (100, 15)] {
        let promise = reserved(sized, prompt_tokens) - reserved(policy(), prompt_tokens);
        assert_eq!(
            promise,
            1_000 + 10 * rows + 100 + 3 * (prompt_tokens + 20),
            "prompt {prompt_tokens}"
        );
    }
}

fn policy() -> SchedulerPolicy {
    SchedulerPolicy {
        max_active_requests: 8,
        max_queued_requests: 8,
        max_batch_requests: 4,
        max_reserved_kv_bytes: 1 << 20,
        kv_bytes_per_token: 64,
        session_state_bytes: 0,
        request_memory: Default::default(),
        kv_page_tokens: 16,
        max_prompt_tokens: 1_024,
        max_output_tokens: 128,
        service_quantum_tokens: 4,
        prefill_chunk_tokens: 8,
        urgent_window_ns: 10_000,
        max_prefix_credit_tokens: 256,
    }
}

fn cancellation_trace(width: u32) -> (ServiceTrace, ServiceTraceReport) {
    let mut selected = policy();
    selected.max_batch_requests = selected.max_batch_requests.max(width);
    let decode_width = NonZeroU32::new(width).unwrap();
    let token_count = selected.service_quantum_tokens * width;
    let trace = ServiceTrace {
        schema_version: 1,
        policy: selected,
        token_duration_ns: 1,
        requests: vec![ServiceTraceRequest {
            spec: RequestSpec {
                memory_plan: None,
                session_state_copies: std::num::NonZeroU64::MIN,
                id: RequestId(1),
                arrival_ns: 0,
                prompt_tokens: 32,
                prefix_reused_tokens: 32,
                decode_width,
                max_output_tokens: u64::from(token_count),
                priority: 1,
                deadline_ns: None,
            },
            isolated_tokens: (0..token_count).collect(),
            cancel_at_ns: Some(1),
        }],
    };
    let bytes = serde_json::to_vec(&trace).unwrap();
    let report = run_service_trace_json(&bytes).unwrap();
    (trace, report)
}

fn spec(id: u64) -> RequestSpec {
    RequestSpec {
        memory_plan: None,
        session_state_copies: std::num::NonZeroU64::MIN,
        id: RequestId(id),
        arrival_ns: 0,
        prompt_tokens: 32,
        prefix_reused_tokens: 0,
        decode_width: NonZeroU32::MIN,
        max_output_tokens: 20,
        priority: 1,
        deadline_ns: None,
    }
}
