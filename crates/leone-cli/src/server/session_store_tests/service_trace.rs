use super::*;

#[test]
fn trace_memory_keeps_child_parent_and_host_ledgers_separate() {
    let root = leone::MemoryTrackerRoot::new(MemoryBudget::limited(1_024).unwrap());
    let child = MemoryTracker::child(MemoryBudget::limited(512).unwrap(), root.clone());
    let host = MemoryTracker::child(MemoryBudget::limited(512).unwrap(), root.clone());
    let _child_allocation = child
        .allocate(MemoryClass::ModelWeight, 32)
        .expect("child allocation");
    let _host_allocation = host
        .allocate(MemoryClass::ContractBuffer, 16)
        .expect("host allocation");
    let trace = trace_memory_snapshot(
        child.snapshot(),
        root.snapshot(),
        Some(host.snapshot()),
        MetricsMemoryTopology::CpuParent,
    );
    assert_eq!(trace.live_bytes, 32);
    assert_eq!(trace.parent.live_bytes, 48);
    assert_eq!(trace.host.expect("host ledger").live_bytes, 16);
    assert_eq!(trace.parent.topology, MetricsMemoryTopology::CpuParent);
}

#[test]
fn service_trace_orders_prefill_and_resident_decode_events() {
    let mut trace = ServiceTraceRecorder {
        source_id: "source".to_owned(),
        process_instance_id: "process".to_owned(),
        workload_epoch: "epoch".to_owned(),
        events: Vec::new(),
        memory_samples: Vec::new(),
        active_prefill: BTreeMap::new(),
        logical_reserved_kv_bytes: 0,
        dropped_events: 0,
        dropped_memory_samples: 0,
        memory_topology: MetricsMemoryTopology::BackendChildFallback,
        host_tracker: None,
    };
    let prefill = Dispatch {
        request_id: RequestId(1),
        token_budget: 4,
        dispatch_ns: 0,
        kind: DispatchKind::Prefill,
    };
    let decode = Dispatch {
        request_id: RequestId(2),
        token_budget: 2,
        dispatch_ns: 0,
        kind: DispatchKind::Decode,
    };
    trace.begin_prefill(prefill.request_id);
    trace.prefill_event(
        prefill,
        leone::service::PrefillProgress {
            processed_tokens: 4,
            ready: false,
        },
        &[],
    );
    trace.decode_event_with_residents(decode, 2, &[RequestId(2), RequestId(3)]);
    trace.prefill_event(
        prefill,
        leone::service::PrefillProgress {
            processed_tokens: 4,
            ready: true,
        },
        &[],
    );
    trace.end_prefill(prefill.request_id);
    let count = trace.events.len();
    trace.decode_event(decode, 2);
    assert_eq!(trace.events.len(), count);
    let body = serde_json::to_value(ServiceTraceResponse {
        schema_version: SERVICE_TRACE_SCHEMA,
        clock_domain: PRESSURE_CLOCK_DOMAIN,
        source_id: trace.source_id.clone(),
        process_instance_id: trace.process_instance_id.clone(),
        workload_epoch: trace.workload_epoch.clone(),
        events: trace.events,
        memory_samples: Vec::new(),
        logical_reserved_kv_bytes: 0,
        dropped_events: trace.dropped_events,
        dropped_memory_samples: trace.dropped_memory_samples,
    })
    .expect("trace JSON");
    let events = body["events"].as_array().expect("events");
    assert_eq!(events[0]["kind"], "prefill_chunk");
    assert_eq!(events[1]["kind"], "resident_decode_progress");
    assert_eq!(events[2]["kind"], "prefill_chunk");
    assert_eq!(events[1]["during_prefill_request_id"], 1);
    assert_eq!(events[1]["emitted_tokens"], 2);
    assert_eq!(events[1]["resident_request_ids"], json!([2, 3]));
    assert_eq!(body["workload_epoch"], "epoch");
    assert_eq!(body["process_instance_id"], "process");
}

#[test]
fn service_trace_keeps_multiple_prefill_ids_after_cancel() {
    let mut trace = ServiceTraceRecorder {
        source_id: "source".to_owned(),
        process_instance_id: "process".to_owned(),
        workload_epoch: "epoch".to_owned(),
        events: Vec::new(),
        memory_samples: Vec::new(),
        active_prefill: BTreeMap::new(),
        logical_reserved_kv_bytes: 0,
        dropped_events: 0,
        dropped_memory_samples: 0,
        memory_topology: MetricsMemoryTopology::BackendChildFallback,
        host_tracker: None,
    };
    let first_prefill = RequestId(7);
    let cancelled_prefill = RequestId(8);
    let decode = Dispatch {
        request_id: RequestId(9),
        token_budget: 1,
        dispatch_ns: 0,
        kind: DispatchKind::Decode,
    };
    trace.begin_prefill(first_prefill);
    trace.begin_prefill(cancelled_prefill);
    trace.decode_event(decode, 1);
    trace.end_prefill(cancelled_prefill);
    trace.decode_event(decode, 1);

    let body = serde_json::to_value(ServiceTraceResponse {
        schema_version: SERVICE_TRACE_SCHEMA,
        clock_domain: PRESSURE_CLOCK_DOMAIN,
        source_id: trace.source_id.clone(),
        process_instance_id: trace.process_instance_id.clone(),
        workload_epoch: trace.workload_epoch.clone(),
        events: trace.events,
        memory_samples: Vec::new(),
        logical_reserved_kv_bytes: 0,
        dropped_events: trace.dropped_events,
        dropped_memory_samples: trace.dropped_memory_samples,
    })
    .expect("trace JSON");
    let events = body["events"].as_array().expect("events");
    assert_eq!(events.len(), 2);
    assert!(events[0]["during_prefill_request_id"].is_null());
    assert_eq!(events[0]["during_prefill_request_ids"], json!([7, 8]));
    assert_eq!(events[1]["during_prefill_request_id"], 7);
    assert_eq!(events[1]["during_prefill_request_ids"], json!([7]));
}
