use super::*;

#[test]
fn bounded_buffer_rejects_without_partial_append() {
    let mut buffer = BoundedBuffer::new(3);
    buffer.write_all(b"abc").unwrap();
    assert!(buffer.write_all(b"d").is_err());
    assert_eq!(buffer.into_inner(), b"abc");
}

#[test]
fn collector_budget_covers_latency_histories_and_quantile_scratch() {
    let request = checked_product(
        METRICS_REQUEST_HISTORY,
        bounded_slot_bytes::<leone::RequestMetric>(4),
    )
    .unwrap();
    let controls = doubled(
        checked_product(
            METRICS_OBSERVATION_HISTORY,
            bounded_slot_bytes::<leone::RequestControlSample>(3),
        )
        .unwrap(),
    )
    .unwrap();
    let observations = collector_observation_bytes().unwrap();
    let expected_retained = checked_sum([
        request,
        latency_history_bytes(std::mem::size_of::<u64>()).unwrap(),
        controls,
        observations,
    ])
    .unwrap();
    assert_eq!(collector_retained_bytes().unwrap(), expected_retained);
    assert_eq!(
        latency_history_bytes(std::mem::size_of::<u64>()).unwrap(),
        METRICS_LATENCY_SAMPLES * LATENCY_HISTORY_COUNT * std::mem::size_of::<u64>()
    );
    assert_eq!(
        latency_summary_scratch_bytes().unwrap(),
        METRICS_LATENCY_SAMPLES * LATENCY_SUMMARY_SCRATCH_COUNT * std::mem::size_of::<f64>()
    );

    let active = checked_product(
        1,
        std::mem::size_of::<u64>() * 4 + bounded_string_bytes() + MAP_ENTRY_HEADROOM,
    )
    .unwrap();
    let maps = checked_sum([
        checked_product(
            METRICS_OUTCOME_KINDS,
            bounded_string_bytes() + std::mem::size_of::<u64>() + MAP_ENTRY_HEADROOM,
        )
        .unwrap(),
        checked_product(
            MemoryClass::ALL.len(),
            bounded_string_bytes() + std::mem::size_of::<u64>() + MAP_ENTRY_HEADROOM,
        )
        .unwrap(),
    ])
    .unwrap();
    let expected_budget = checked_sum([
        doubled(expected_retained).unwrap(),
        active,
        doubled(maps).unwrap(),
        latency_summary_scratch_bytes().unwrap(),
        checked_product(8, METRICS_TEXT_BYTES).unwrap(),
    ])
    .unwrap();
    assert_eq!(collector_metadata_bytes(1).unwrap(), expected_budget);
}

#[test]
fn process_fields_parse_kib() {
    let contents = "VmRSS:       12 kB\nVmSize: 34 kB\n";
    assert_eq!(proc_kib_field(contents, "VmRSS:"), Some(12 * 1024));
    assert_eq!(proc_kib_field(contents, "VmSize:"), Some(34 * 1024));
    assert_eq!(proc_kib_field(contents, "VmPeak:"), None);
    assert_eq!(proc_kib_field("VmRSS: 12 MB\n", "VmRSS:"), None);
}

#[test]
fn os_memory_sources_share_checked_total_available_contract() {
    assert_eq!(
        system_memory_fields(Some(100), Some(40)),
        (Some(60), Some(40))
    );
    assert_eq!(
        system_memory_fields(Some(100), Some(120)),
        (None, Some(120))
    );
    assert_eq!(system_memory_fields(None, Some(40)), (None, Some(40)));
}

#[test]
fn metrics_body_declares_memory_observation_definition() {
    let metrics = ServerMetrics::new().unwrap();
    let body: serde_json::Value = serde_json::from_slice(&metrics.body().1).unwrap();
    assert_eq!(
        body["memory_observation_definition"],
        MEMORY_OBSERVATION_DEFINITION
    );
}

#[test]
fn request_outcomes_preserve_disconnect_and_failure() {
    assert_eq!(
        request_outcome(RequestStatus::Finished, true, false),
        "client_disconnected"
    );
    assert_eq!(
        request_outcome(RequestStatus::Finished, true, true),
        "execution_error"
    );
    assert_eq!(
        request_outcome(RequestStatus::DeadlineExpired, false, false),
        "deadline_expired"
    );
}

#[test]
fn realized_prompt_counts_stay_separate_from_planned_credit() {
    let mut metrics = ServerMetrics::new().unwrap();
    metrics.prefix_reuse_observed(PrefixSource::LiveSession, 6);
    let replay = |reused_tokens, computed_tokens| SessionReplay {
        reused_tokens,
        computed_tokens,
        ..SessionReplay::default()
    };
    metrics.prefill_realized(8, 6, replay(4, 4));
    metrics.prefill_realized(5, 0, replay(5, 0));
    metrics.prefill_realized(3, 2, replay(2, 1));

    let (status, body) = metrics.body();
    assert_eq!(status, 200);
    assert!(body.len() < MAX_METRICS_WIRE_BYTES);
    let wire: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(wire["prefix_reuse_sources"]["reused_tokens"], 6);
    let realized = &wire["realized_prompt_tokens"];
    assert_eq!(realized["requests"], 3);
    assert_eq!(realized["prompt_tokens"], 16);
    assert_eq!(realized["reused_tokens"], 11);
    assert_eq!(realized["replayed_tokens"], 0);
    assert_eq!(realized["computed_tokens"], 5);
    assert_eq!(realized["planned_credit_tokens"], 8);
    assert_eq!(realized["credit_shortfall_tokens"], 2);
    assert!(wire["realized_prompt_definition"].is_string());
    assert!(!metrics.counter_overflowed);
}

#[test]
fn realized_prompt_counters_saturate_and_flag_overflow() {
    let mut metrics = ServerMetrics::new().unwrap();
    metrics.realized_prompts.reused_tokens = u64::MAX - 1;
    let replay = SessionReplay {
        reused_tokens: 2,
        ..SessionReplay::default()
    };
    metrics.prefill_realized(2, 2, replay);
    assert_eq!(metrics.realized_prompts.reused_tokens, u64::MAX);
    assert_eq!(metrics.realized_prompts.requests, 1);
    assert!(metrics.counter_overflowed);
}

#[test]
fn response_buffer_contains_one_complete_json_body() {
    let mut metrics = ServerMetrics::new().unwrap();
    let request_id = RequestId(7);
    metrics.request_started(request_id, 10);
    metrics.token_boundaries_partial(request_id, &[20, 30], 2, 30);
    metrics.request_finished_with_wire_id(
        request_id,
        "7",
        TerminalObservation {
            completed_at_ns: 40,
            status: RequestStatus::Finished,
            cause: TerminalCause::Completed,
            disconnected: false,
            failed: false,
            reclaimed: true,
            delivery_status: DeliveryStatus::Queued,
        },
    );
    let mut response = Vec::new();
    metrics.write_response(&mut response).unwrap();
    let body_start = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("HTTP response has header terminator")
        + 4;
    let headers = &response[..body_start];
    assert!(std::str::from_utf8(headers)
        .expect("headers are UTF-8")
        .contains("HTTP/1.1 200 OK"));
    let body = &response[body_start..];
    serde_json::from_slice::<serde_json::Value>(body).expect("body is one JSON value");
    assert!(!body.is_empty());
}

#[test]
fn partial_token_callbacks_keep_boundaries_before_task_failure() {
    let mut metrics = ServerMetrics::new().unwrap();
    let request_id = RequestId(11);
    metrics.request_started(request_id, 10);
    metrics.token_boundaries_partial(request_id, &[20, 30], 1, 30);
    let snapshot = metrics.collector.snapshot();
    assert_eq!(snapshot.ttft.sample_count, 1);
    assert_eq!(snapshot.inter_token_latency.sample_count, 1);
    assert_eq!(
        snapshot
            .inter_token_latency
            .samples
            .values()
            .copied()
            .collect::<Vec<_>>(),
        [10]
    );
}

#[test]
fn terminal_cause_controls_cancellation_and_reclaim() {
    let mut metrics = ServerMetrics::with_capacity(4, "epoch-1").unwrap();
    let request_id = RequestId(8);
    metrics.request_started(request_id, 10);
    metrics.request_finished_with_wire_id(
        request_id,
        "session-wire-id",
        TerminalObservation {
            completed_at_ns: 30,
            status: RequestStatus::Cancelled,
            cause: TerminalCause::ClientCancellation {
                requested_at_ns: Some(20),
            },
            disconnected: false,
            failed: false,
            reclaimed: true,
            delivery_status: DeliveryStatus::Queued,
        },
    );
    let terminal = metrics
        .terminal_status_by_id("session-wire-id")
        .expect("terminal state");
    assert_eq!(terminal.request_id, "session-wire-id");
    assert_eq!(terminal.numeric_request_id, 8);
    assert_eq!(terminal.wire_request_id.as_deref(), Some("session-wire-id"));
    assert_eq!(
        metrics
            .terminal_status_by_id("8")
            .expect("numeric terminal state")
            .wire_request_id
            .as_deref(),
        Some("session-wire-id")
    );
    assert_eq!(terminal.outcome, "cancelled");
    assert!(terminal.reclaimed);
    assert_eq!(terminal.delivery_status, DeliveryStatus::Queued);
    assert!(metrics.mark_delivery_failed("session-wire-id", DeliveryStatus::SocketWriteFailed));
    assert_eq!(
        metrics
            .terminal_status_by_id("session-wire-id")
            .expect("updated terminal state")
            .delivery_status,
        DeliveryStatus::SocketWriteFailed
    );
    let terminal_response = metrics.terminal_response_bytes("session-wire-id").unwrap();
    assert!(String::from_utf8(terminal_response)
        .unwrap()
        .contains("\"reclaimed\":true"));
    let body = metrics.body().1;
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["workload_epoch"], "epoch-1");
    assert_eq!(value["requests"]["values"][0]["reclaimed"], true);
    assert_eq!(
        value["requests"]["values"][0]["request_id"],
        "session-wire-id"
    );
    assert_eq!(value["requests"]["values"][0]["numeric_request_id"], 8);
    assert!(value["requests"]["values"][0]["wire_request_id"].is_null());
    assert!(value["terminal_requests"].is_null());
    assert_eq!(value["slow_client"]["values"].as_array().unwrap().len(), 0);
}

#[test]
fn terminal_output_eviction_has_its_own_collection_loss() {
    let mut metrics = ServerMetrics::new().unwrap();
    metrics.terminal_output_dropped();
    let value: serde_json::Value = serde_json::from_slice(&metrics.body().1).unwrap();
    assert_eq!(value["collection_losses"]["terminal_outputs"], 1);
    assert_eq!(value["collection_losses"]["slow_client"], 0);
}

#[test]
fn scheduler_capacity_includes_active_queue_and_admission_slot() {
    let metrics = ServerMetrics::with_scheduler_capacity(4, 2, "epoch-2").unwrap();
    assert_eq!(metrics.collector.snapshot().active_request_capacity, 7);
}

#[test]
fn internal_cancel_does_not_create_cancellation_or_slow_client_samples() {
    let mut metrics = ServerMetrics::new().unwrap();
    let request_id = RequestId(9);
    metrics.request_started(request_id, 10);
    metrics.request_finished_with_wire_id(
        request_id,
        "9",
        TerminalObservation {
            completed_at_ns: 30,
            status: RequestStatus::Cancelled,
            cause: TerminalCause::ExecutionFailure,
            disconnected: true,
            failed: true,
            reclaimed: false,
            delivery_status: DeliveryStatus::NotAttempted,
        },
    );
    let snapshot = metrics.collector.snapshot();
    assert!(snapshot.cancellation.values().next().is_none());
    assert!(snapshot.slow_client.values().next().is_none());
    assert_eq!(
        snapshot.requests.values().next().unwrap().outcome,
        "execution_error"
    );
}

#[test]
fn measured_slow_client_event_keeps_typed_reason() {
    let mut metrics = ServerMetrics::new().unwrap();
    metrics.slow_client_observed(RequestId(10), 25, SlowClientCause::WriteBlocked);
    metrics.slow_client_observed(RequestId(11), 40, SlowClientCause::OutputQueueHighWater);
    let snapshot = metrics.collector.snapshot();
    let values = snapshot.slow_client.values().collect::<Vec<_>>();
    assert_eq!(values[0].reason, "write_blocked");
    assert_eq!(values[1].reason, "output_queue_high_water");
    assert_eq!(values[0].latency_ns.value(), Some(&25));
    metrics.slow_client_observed(RequestId(12), 0, SlowClientCause::WriteBlocked);
    let zero_status = metrics
        .collector
        .snapshot()
        .slow_client
        .values()
        .last()
        .unwrap()
        .latency_ns
        .status();
    assert_eq!(zero_status, leone::MeasurementStatus::Unavailable);
}

#[test]
fn slow_client_intervals_keep_shared_clock_boundaries_and_join_ids() {
    let mut metrics = ServerMetrics::new().unwrap();
    metrics.slow_client_interval_observed(
        RequestId(12),
        "chatcmpl-12",
        100,
        140,
        SlowClientCause::WriteBlocked,
    );
    let body = metrics.body().1;
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let interval = &value["slow_client_intervals"]["values"][0];
    assert_eq!(interval["numeric_request_id"], 12);
    assert_eq!(interval["request_id"], "chatcmpl-12");
    assert!(interval["wire_request_id"].is_null());
    assert_eq!(interval["start_ns"], 100);
    assert_eq!(interval["end_ns"], 140);
}

#[test]
fn parent_peak_is_separate_from_backend_classes() {
    let mut metrics = ServerMetrics::new().unwrap();
    metrics.observe_parent_peak(ParentMemoryObservation::new(
        MemoryTopology::CpuParent,
        Some(100),
        Some(140),
    ));
    metrics.observe_parent_peak(ParentMemoryObservation::new(
        MemoryTopology::CpuParent,
        Some(80),
        Some(120),
    ));
    assert_eq!(metrics.physical_tracker_peak_bytes.value(), Some(&100));
    assert_eq!(metrics.peak_live_and_reserved_bytes.value(), Some(&140));
    assert_eq!(metrics.memory_topology, MemoryTopology::CpuParent);
}

#[test]
fn identity_requires_real_lowercase_digests_and_disables_cache() {
    let digest = "a".repeat(64);
    let identity = ServiceIdentity::new("source/build", &digest, Some(digest.clone()), 17)
        .expect("valid identity");
    let second_identity = ServiceIdentity::new("source/build", &digest, Some(digest.clone()), 17)
        .expect("valid identity");
    assert_ne!(
        identity.process_instance_id,
        second_identity.process_instance_id
    );
    assert!(ServiceIdentity::new("source/build", "A", Some(digest.clone()), 17).is_none());
    assert!(ServiceIdentity::new("source/build", &digest, Some("A".into()), 17).is_none());
    let response = identity_response(&identity).unwrap();
    let text = String::from_utf8(response).unwrap();
    assert!(text.contains("\"process_start_ns\":17"));
    assert!(text.contains("\"process_start_clock\":\"unix_epoch_ns\""));
    assert!(text.contains("\"process_instance_id\":"));
    assert!(text.contains("Cache-Control: no-store"));
}

#[test]
fn all_structured_cause_and_topology_variants_are_constructible() {
    let topologies = [
        MemoryTopology::Discrete,
        MemoryTopology::UnifiedParent,
        MemoryTopology::CpuParent,
        MemoryTopology::BackendChildFallback,
    ];
    assert_eq!(topologies.len(), 4);
    let causes = [
        TerminalCause::Completed,
        TerminalCause::ClientCancellation {
            requested_at_ns: None,
        },
        TerminalCause::DeadlineExpired {
            requested_at_ns: None,
        },
        TerminalCause::Disconnected {
            requested_at_ns: None,
        },
        TerminalCause::Rejected,
        TerminalCause::ExecutionFailure,
        TerminalCause::AdmissionFailure,
        TerminalCause::TransportFailure,
        TerminalCause::Unclassified,
    ];
    assert_eq!(causes.len(), 9);
}
