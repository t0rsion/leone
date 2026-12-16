use super::*;

pub(super) const SERVICE_TRACE_SCHEMA: &str = "leone.service-trace.v1";
const MAX_SERVICE_TRACE_EVENTS: usize = 512;
const MAX_MEMORY_SAMPLES: usize = 128;
const TRACE_TEXT_BYTES: usize = 256;
const TRACE_MAP_ENTRY_HEADROOM: usize = std::mem::size_of::<usize>() * 8;

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum ServiceTraceEvent {
    PrefillChunk {
        request_id: u64,
        at_ns: u64,
        token_budget: u32,
        processed_tokens: u32,
        ready: bool,
        resident_request_ids: Vec<u64>,
    },
    ResidentDecodeProgress {
        request_id: u64,
        at_ns: u64,
        token_budget: u32,
        emitted_tokens: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        during_prefill_request_id: Option<u64>,
        during_prefill_request_ids: Vec<u64>,
        resident_request_ids: Vec<u64>,
    },
}

#[derive(Debug, Clone, Serialize)]
struct TraceMemoryClass {
    live_bytes: u64,
    peak_live_bytes: u64,
    live_allocations: u64,
    peak_live_allocations: u64,
    allocations: u64,
    frees: u64,
}

#[derive(Debug, Clone, Serialize)]
struct TraceUntrackedMemory {
    graph_objects: u64,
    library_handles: u64,
    execution_streams: u64,
    execution_events: u64,
    object_count: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct TraceParentMemory {
    pub(super) topology: MetricsMemoryTopology,
    pub(super) live_bytes: u64,
    reserved_bytes: u64,
    peak_live_bytes: u64,
    peak_live_and_reserved_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct TraceHostMemory {
    pub(super) live_bytes: u64,
    reserved_bytes: u64,
    peak_live_bytes: u64,
    peak_live_and_reserved_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct TraceMemorySnapshot {
    pub(super) live_bytes: u64,
    reserved_bytes: u64,
    peak_live_bytes: u64,
    peak_live_and_reserved_bytes: u64,
    live_allocations: u64,
    peak_live_allocations: u64,
    allocations: u64,
    frees: u64,
    classes: BTreeMap<String, TraceMemoryClass>,
    untracked: TraceUntrackedMemory,
    pub(super) parent: TraceParentMemory,
    pub(super) host: Option<TraceHostMemory>,
}

#[derive(Debug, Clone, Serialize)]
pub(super) struct TraceMemorySample {
    phase: String,
    request_id: Option<u64>,
    logical_reserved_kv_bytes: u64,
    memory: TraceMemorySnapshot,
}

#[derive(Debug, Serialize)]
pub(super) struct ServiceTraceResponse {
    pub(super) schema_version: &'static str,
    pub(super) clock_domain: &'static str,
    pub(super) source_id: String,
    pub(super) process_instance_id: String,
    pub(super) workload_epoch: String,
    pub(super) events: Vec<ServiceTraceEvent>,
    pub(super) memory_samples: Vec<TraceMemorySample>,
    pub(super) logical_reserved_kv_bytes: u64,
    pub(super) dropped_events: u64,
    pub(super) dropped_memory_samples: u64,
}

#[derive(Debug)]
pub(super) struct ServiceTraceRecorder {
    pub(super) source_id: String,
    pub(super) process_instance_id: String,
    pub(super) workload_epoch: String,
    pub(super) events: Vec<ServiceTraceEvent>,
    pub(super) memory_samples: Vec<TraceMemorySample>,
    pub(super) active_prefill: BTreeMap<RequestId, ()>,
    pub(super) logical_reserved_kv_bytes: u64,
    pub(super) dropped_events: u64,
    pub(super) dropped_memory_samples: u64,
    pub(super) memory_topology: MetricsMemoryTopology,
    pub(super) host_tracker: Option<MemoryTracker>,
}

impl ServiceTraceRecorder {
    #[cfg(test)]
    pub(super) fn new<B: Backend>(
        runtime: &Runtime<B>,
        memory_topology: MetricsMemoryTopology,
        host_tracker: Option<MemoryTracker>,
    ) -> Self {
        Self::with_identity(runtime, memory_topology, host_tracker, "", "", "")
    }

    pub(super) fn with_identity<B: Backend>(
        runtime: &Runtime<B>,
        memory_topology: MetricsMemoryTopology,
        host_tracker: Option<MemoryTracker>,
        source_id: &str,
        process_instance_id: &str,
        workload_epoch: &str,
    ) -> Self {
        let mut recorder = Self {
            source_id: source_id.to_owned(),
            process_instance_id: process_instance_id.to_owned(),
            workload_epoch: workload_epoch.to_owned(),
            events: Vec::new(),
            memory_samples: Vec::new(),
            active_prefill: BTreeMap::new(),
            logical_reserved_kv_bytes: 0,
            dropped_events: 0,
            dropped_memory_samples: 0,
            memory_topology,
            host_tracker,
        };
        recorder.sample(runtime, "start", None, 0);
        recorder
    }

    pub(super) fn begin_prefill(&mut self, request_id: RequestId) {
        self.active_prefill.insert(request_id, ());
    }

    pub(super) fn end_prefill(&mut self, request_id: RequestId) {
        self.active_prefill.remove(&request_id);
    }

    pub(super) fn prefill_event(
        &mut self,
        dispatch: Dispatch,
        progress: leone::service::PrefillProgress,
        resident_request_ids: &[RequestId],
    ) {
        self.push_event(ServiceTraceEvent::PrefillChunk {
            request_id: dispatch.request_id.0,
            at_ns: scheduler_now_ns(),
            token_budget: dispatch.token_budget,
            processed_tokens: progress.processed_tokens,
            ready: progress.ready,
            resident_request_ids: resident_request_ids
                .iter()
                .map(|request_id| request_id.0)
                .collect(),
        });
    }

    #[cfg(test)]
    pub(super) fn decode_event(&mut self, dispatch: Dispatch, emitted_tokens: usize) {
        self.decode_event_with_residents(dispatch, emitted_tokens, &[]);
    }

    pub(super) fn decode_event_with_residents(
        &mut self,
        dispatch: Dispatch,
        emitted_tokens: usize,
        resident_request_ids: &[RequestId],
    ) {
        if emitted_tokens == 0 {
            return;
        }
        let during_prefill_request_ids: Vec<u64> = self
            .active_prefill
            .keys()
            .map(|request_id| request_id.0)
            .collect();
        if during_prefill_request_ids.is_empty() && resident_request_ids.is_empty() {
            return;
        }
        let during_prefill_request_id =
            (during_prefill_request_ids.len() == 1).then(|| during_prefill_request_ids[0]);
        self.push_event(ServiceTraceEvent::ResidentDecodeProgress {
            request_id: dispatch.request_id.0,
            at_ns: scheduler_now_ns(),
            token_budget: dispatch.token_budget,
            emitted_tokens: u32::try_from(emitted_tokens).unwrap_or(u32::MAX),
            during_prefill_request_id,
            during_prefill_request_ids,
            resident_request_ids: resident_request_ids
                .iter()
                .map(|request_id| request_id.0)
                .collect(),
        });
    }

    fn push_event(&mut self, event: ServiceTraceEvent) {
        if self.events.len() < MAX_SERVICE_TRACE_EVENTS {
            self.events.push(event);
        } else {
            self.dropped_events = self.dropped_events.saturating_add(1);
        }
    }

    pub(super) fn sample<B: Backend>(
        &mut self,
        runtime: &Runtime<B>,
        phase: &str,
        request_id: Option<RequestId>,
        logical_reserved_kv_bytes: u64,
    ) {
        self.logical_reserved_kv_bytes = logical_reserved_kv_bytes;
        if self.memory_samples.len() >= MAX_MEMORY_SAMPLES {
            self.dropped_memory_samples = self.dropped_memory_samples.saturating_add(1);
            return;
        }
        self.memory_samples.push(TraceMemorySample {
            phase: phase.to_owned(),
            request_id: request_id.map(|id| id.0),
            logical_reserved_kv_bytes,
            memory: trace_memory_snapshot(
                runtime.backend().memory_accounting(),
                runtime.backend().memory_tracker_root().snapshot(),
                self.host_tracker.as_ref().map(MemoryTracker::snapshot),
                self.memory_topology,
            ),
        });
    }

    pub(super) fn response<B: Backend>(
        &mut self,
        runtime: &Runtime<B>,
        logical_reserved_kv_bytes: u64,
    ) -> ServiceTraceResponse {
        self.sample(runtime, "read", None, logical_reserved_kv_bytes);
        ServiceTraceResponse {
            schema_version: SERVICE_TRACE_SCHEMA,
            clock_domain: PRESSURE_CLOCK_DOMAIN,
            source_id: self.source_id.clone(),
            process_instance_id: self.process_instance_id.clone(),
            workload_epoch: self.workload_epoch.clone(),
            events: self.events.clone(),
            memory_samples: self.memory_samples.clone(),
            logical_reserved_kv_bytes: self.logical_reserved_kv_bytes,
            dropped_events: self.dropped_events,
            dropped_memory_samples: self.dropped_memory_samples,
        }
    }
}

pub(super) fn trace_memory_snapshot(
    accounting: MemoryAccounting,
    parent: MemoryAccounting,
    host: Option<MemoryAccounting>,
    topology: MetricsMemoryTopology,
) -> TraceMemorySnapshot {
    let classes = MemoryClass::ALL
        .into_iter()
        .map(|class| {
            let stats = accounting.class(class);
            (
                class.name().to_owned(),
                TraceMemoryClass {
                    live_bytes: stats.live_bytes,
                    peak_live_bytes: stats.peak_live_bytes,
                    live_allocations: stats.live_allocations,
                    peak_live_allocations: stats.peak_live_allocations,
                    allocations: stats.allocations,
                    frees: stats.frees,
                },
            )
        })
        .collect();
    let untracked = accounting.untracked;
    TraceMemorySnapshot {
        live_bytes: accounting.live_bytes,
        reserved_bytes: accounting.reserved_bytes,
        peak_live_bytes: accounting.peak_live_bytes,
        peak_live_and_reserved_bytes: accounting.peak_owned_and_reserved_bytes,
        live_allocations: accounting.live_allocations,
        peak_live_allocations: accounting.peak_live_allocations,
        allocations: accounting.allocations,
        frees: accounting.frees,
        classes,
        untracked: TraceUntrackedMemory {
            graph_objects: untracked.graph_objects,
            library_handles: untracked.library_handles,
            execution_streams: untracked.execution_streams,
            execution_events: untracked.execution_events,
            object_count: untracked.object_count(),
        },
        parent: TraceParentMemory {
            topology,
            live_bytes: parent.live_bytes,
            reserved_bytes: parent.reserved_bytes,
            peak_live_bytes: parent.peak_live_bytes,
            peak_live_and_reserved_bytes: parent.peak_owned_and_reserved_bytes,
        },
        host: host.map(|snapshot| TraceHostMemory {
            live_bytes: snapshot.live_bytes,
            reserved_bytes: snapshot.reserved_bytes,
            peak_live_bytes: snapshot.peak_live_bytes,
            peak_live_and_reserved_bytes: snapshot.peak_owned_and_reserved_bytes,
        }),
    }
}

pub(super) fn trace_metadata_bytes(max_active_requests: usize) -> Result<usize, Box<dyn Error>> {
    let request_ids = metadata_product(
        MAX_SERVICE_TRACE_EVENTS,
        max_active_requests,
        std::mem::size_of::<u64>() * 3,
        "trace request identity",
    )?;
    let event_storage = metadata_product(
        MAX_SERVICE_TRACE_EVENTS,
        std::mem::size_of::<ServiceTraceEvent>(),
        1,
        "trace event",
    )?;
    let memory_storage = metadata_product(
        MAX_MEMORY_SAMPLES,
        std::mem::size_of::<TraceMemorySample>() + TRACE_TEXT_BYTES,
        1,
        "trace memory sample",
    )?;
    let class_storage = trace_class_metadata_bytes()?;
    let active_prefill = metadata_product(
        max_active_requests,
        std::mem::size_of::<RequestId>() + TRACE_MAP_ENTRY_HEADROOM,
        1,
        "trace active prefill",
    )?;
    let identities = TRACE_TEXT_BYTES
        .checked_mul(3)
        .ok_or_else(|| invalid_data("trace identity metadata bound overflowed"))?;
    let total = metadata_sum([
        request_ids,
        event_storage,
        memory_storage,
        class_storage,
        active_prefill,
        identities,
    ])?;
    total
        .checked_mul(2)
        .ok_or_else(|| invalid_data("trace metadata bound overflowed").into())
}

fn trace_class_metadata_bytes() -> Result<usize, Box<dyn Error>> {
    let class_entry = std::mem::size_of::<(String, TraceMemoryClass)>()
        .checked_add(TRACE_TEXT_BYTES)
        .and_then(|bytes| bytes.checked_add(TRACE_MAP_ENTRY_HEADROOM))
        .ok_or_else(|| invalid_data("trace memory class metadata bound overflowed"))?;
    metadata_product(
        MAX_MEMORY_SAMPLES,
        MemoryClass::ALL.len(),
        class_entry,
        "trace memory class",
    )
}
