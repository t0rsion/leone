use super::*;

/// One request and its isolated token oracle in a service trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceTraceRequest {
    pub spec: RequestSpec,
    pub isolated_tokens: Vec<u32>,
    pub cancel_at_ns: Option<u64>,
}

/// A frozen concurrent service trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceTrace {
    pub schema_version: u32,
    pub policy: SchedulerPolicy,
    pub token_duration_ns: u64,
    pub requests: Vec<ServiceTraceRequest>,
}

/// One event emitted by a service trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "kebab-case")]
pub enum ServiceEvent {
    Admission {
        at_ns: u64,
        request_id: RequestId,
        outcome: AdmissionOutcome,
    },
    Dispatch {
        at_ns: u64,
        request_id: RequestId,
        token_budget: u32,
        #[serde(default)]
        kind: DispatchKind,
    },
    Cancel {
        at_ns: u64,
        request_id: RequestId,
        running: bool,
    },
    Expire {
        at_ns: u64,
        request_id: RequestId,
        reserved_kv_bytes: u64,
    },
    Complete {
        at_ns: u64,
        request_id: RequestId,
        emitted_tokens: u32,
        status: RequestStatus,
        reserved_kv_bytes: u64,
        #[serde(default)]
        kind: DispatchKind,
    },
}

/// One request result from a service trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceTraceResult {
    pub request_id: RequestId,
    pub status: RequestStatus,
    pub output_tokens: Vec<u32>,
}

/// The deterministic report from a concurrent service trace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceTraceReport {
    pub schema_version: u32,
    pub fixture_sha256: String,
    pub events: Vec<ServiceEvent>,
    pub results: Vec<ServiceTraceResult>,
    pub stats: SchedulerStats,
    pub oracle_verified: bool,
}

struct ServiceTraceExecution {
    events: Vec<ServiceEvent>,
    outputs: BTreeMap<RequestId, Vec<u32>>,
}

/// Runs a frozen concurrent trace against isolated token streams.
pub fn run_service_trace_json(bytes: &[u8]) -> Result<ServiceTraceReport, SchedulerError> {
    let trace = decode_service_trace(bytes)?;
    let (ordered, sources) = order_service_trace(&trace)?;
    let mut scheduler = ContinuousScheduler::new(trace.policy)?;
    let ServiceTraceExecution {
        events,
        mut outputs,
    } = execute_service_trace(&trace, &mut scheduler, &ordered, &sources)?;
    let results = service_trace_results(&sources, &mut outputs, &scheduler);
    let mut report = ServiceTraceReport {
        schema_version: 1,
        fixture_sha256: digest_hex(bytes),
        events,
        results,
        stats: scheduler.stats(),
        oracle_verified: false,
    };
    verify_service_trace(&trace, &report)?;
    report.oracle_verified = true;
    Ok(report)
}

fn decode_service_trace(bytes: &[u8]) -> Result<ServiceTrace, SchedulerError> {
    let trace: ServiceTrace =
        serde_json::from_slice(bytes).map_err(|error| SchedulerError::Json(error.to_string()))?;
    if trace.schema_version != 1 {
        return Err(SchedulerError::TraceSchema(trace.schema_version));
    }
    if trace.token_duration_ns == 0 {
        return Err(SchedulerError::InvalidTrace(
            "token duration must be nonzero".into(),
        ));
    }
    Ok(trace)
}

fn order_service_trace(
    trace: &ServiceTrace,
) -> Result<
    (
        Vec<ServiceTraceRequest>,
        BTreeMap<RequestId, ServiceTraceRequest>,
    ),
    SchedulerError,
> {
    let mut ordered = trace.requests.clone();
    ordered.sort_by_key(|request| (request.spec.arrival_ns, request.spec.id));
    let sources: BTreeMap<_, _> = ordered
        .iter()
        .map(|request| (request.spec.id, request.clone()))
        .collect();
    if sources.len() != ordered.len() {
        return Err(SchedulerError::InvalidTrace(
            "request IDs must be unique".into(),
        ));
    }
    Ok((ordered, sources))
}

fn execute_service_trace(
    trace: &ServiceTrace,
    scheduler: &mut ContinuousScheduler,
    ordered: &[ServiceTraceRequest],
    sources: &BTreeMap<RequestId, ServiceTraceRequest>,
) -> Result<ServiceTraceExecution, SchedulerError> {
    let mut next = 0_usize;
    let mut now = ordered.first().map_or(0, |request| request.spec.arrival_ns);
    let mut cancellations = BTreeSet::new();
    let mut outputs: BTreeMap<RequestId, Vec<u32>> = BTreeMap::new();
    let mut events = Vec::new();
    while next < ordered.len() || scheduler.has_runnable_requests() {
        admit_trace_arrivals(
            ordered,
            &mut next,
            now,
            scheduler,
            &mut outputs,
            &mut events,
        )?;
        apply_cancellations(sources, scheduler, &mut cancellations, &mut events, now)?;
        let expired = trace_expired_requests(sources, scheduler, now);
        let dispatch = scheduler.dispatch(now)?;
        record_trace_expirations(&expired, scheduler, now, &mut events);
        if let Some(dispatch) = dispatch {
            now = complete_trace_quantum(
                trace,
                scheduler,
                sources,
                &mut cancellations,
                &mut outputs,
                &mut events,
                dispatch,
                now,
            )?;
        } else if next < ordered.len() {
            now = now.max(ordered[next].spec.arrival_ns);
        } else {
            break;
        }
    }
    Ok(ServiceTraceExecution { events, outputs })
}

fn admit_trace_arrivals(
    ordered: &[ServiceTraceRequest],
    next: &mut usize,
    now: u64,
    scheduler: &mut ContinuousScheduler,
    outputs: &mut BTreeMap<RequestId, Vec<u32>>,
    events: &mut Vec<ServiceEvent>,
) -> Result<(), SchedulerError> {
    while *next < ordered.len() && ordered[*next].spec.arrival_ns <= now {
        let spec = ordered[*next].spec.clone();
        let outcome = scheduler.admit(spec.clone(), now)?;
        events.push(ServiceEvent::Admission {
            at_ns: now,
            request_id: spec.id,
            outcome,
        });
        outputs.entry(spec.id).or_default();
        *next += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn complete_trace_quantum(
    trace: &ServiceTrace,
    scheduler: &mut ContinuousScheduler,
    sources: &BTreeMap<RequestId, ServiceTraceRequest>,
    cancellations: &mut BTreeSet<RequestId>,
    outputs: &mut BTreeMap<RequestId, Vec<u32>>,
    events: &mut Vec<ServiceEvent>,
    dispatch: Dispatch,
    now: u64,
) -> Result<u64, SchedulerError> {
    events.push(ServiceEvent::Dispatch {
        at_ns: now,
        request_id: dispatch.request_id,
        token_budget: dispatch.token_budget,
        kind: dispatch.kind,
    });
    let (source, start, count, end_ns) = trace_quantum_bounds(
        trace,
        scheduler,
        sources,
        dispatch.request_id,
        dispatch.token_budget,
        now,
    )?;
    apply_cancellations(sources, scheduler, cancellations, events, end_ns)?;
    append_trace_output(outputs, dispatch, source, start, count);
    let emitted_tokens = trace_emitted_tokens(dispatch, count)?;
    let prefill_ready = trace_prefill_ready(scheduler, dispatch);
    let completion = scheduler.complete_quantum_with_progress(
        dispatch.request_id,
        emitted_tokens,
        trace_progress_tokens(dispatch, emitted_tokens),
        prefill_ready,
        trace_eos(dispatch, start, count, source.isolated_tokens.len()),
    )?;
    events.push(ServiceEvent::Complete {
        at_ns: end_ns,
        request_id: completion.request_id,
        emitted_tokens: completion.emitted_tokens,
        status: completion.status,
        reserved_kv_bytes: scheduler.reserved_kv_bytes(),
        kind: dispatch.kind,
    });
    Ok(end_ns)
}

fn append_trace_output(
    outputs: &mut BTreeMap<RequestId, Vec<u32>>,
    dispatch: Dispatch,
    source: &ServiceTraceRequest,
    start: usize,
    count: usize,
) {
    if dispatch.kind == DispatchKind::Decode {
        outputs
            .get_mut(&dispatch.request_id)
            .expect("output exists")
            .extend_from_slice(&source.isolated_tokens[start..start + count]);
    }
}

fn trace_emitted_tokens(dispatch: Dispatch, count: usize) -> Result<u32, SchedulerError> {
    if dispatch.kind == DispatchKind::Prefill {
        Ok(0)
    } else {
        u32::try_from(count).map_err(|_| SchedulerError::AccountingOverflow)
    }
}

fn trace_progress_tokens(dispatch: Dispatch, emitted_tokens: u32) -> u32 {
    if dispatch.kind == DispatchKind::Prefill {
        dispatch.token_budget
    } else {
        emitted_tokens
    }
}

fn trace_prefill_ready(scheduler: &ContinuousScheduler, dispatch: Dispatch) -> bool {
    dispatch.kind == DispatchKind::Prefill
        && scheduler
            .requests
            .get(&dispatch.request_id)
            .is_some_and(|state| state.remaining_prefill_tokens <= u64::from(dispatch.token_budget))
}

fn trace_eos(dispatch: Dispatch, start: usize, count: usize, source_len: usize) -> bool {
    dispatch.kind == DispatchKind::Decode && start + count == source_len
}

fn trace_expired_requests(
    sources: &BTreeMap<RequestId, ServiceTraceRequest>,
    scheduler: &ContinuousScheduler,
    now: u64,
) -> Vec<(RequestId, u64)> {
    sources
        .values()
        .filter_map(|source| {
            let state = scheduler.requests.get(&source.spec.id)?;
            (state.status == RequestStatus::Queued
                && state
                    .spec
                    .deadline_ns
                    .is_some_and(|deadline| deadline <= now))
            .then_some((source.spec.id, state.reserved_kv_bytes))
        })
        .collect()
}

fn record_trace_expirations(
    expired: &[(RequestId, u64)],
    scheduler: &ContinuousScheduler,
    now: u64,
    events: &mut Vec<ServiceEvent>,
) {
    let mut reserved = scheduler
        .reserved_kv_bytes()
        .saturating_add(expired.iter().map(|(_, bytes)| *bytes).sum::<u64>());
    for &(request_id, bytes) in expired {
        reserved = reserved.saturating_sub(bytes);
        events.push(ServiceEvent::Expire {
            at_ns: now,
            request_id,
            reserved_kv_bytes: reserved,
        });
    }
}

fn trace_quantum_bounds<'a>(
    trace: &ServiceTrace,
    scheduler: &ContinuousScheduler,
    sources: &'a BTreeMap<RequestId, ServiceTraceRequest>,
    request_id: RequestId,
    token_budget: u32,
    now: u64,
) -> Result<(&'a ServiceTraceRequest, usize, usize, u64), SchedulerError> {
    let source = sources
        .get(&request_id)
        .ok_or(SchedulerError::UnknownRequest(request_id))?;
    let prefill = trace_is_prefill(scheduler, request_id);
    let start = trace_start(scheduler, request_id, prefill)?;
    let count = trace_count(token_budget, source.isolated_tokens.len(), start, prefill)?;
    let end_ns = trace_end(trace.token_duration_ns, count, now)?;
    Ok((source, start, count, end_ns))
}

fn trace_is_prefill(scheduler: &ContinuousScheduler, request_id: RequestId) -> bool {
    scheduler
        .running
        .get(&request_id)
        .is_some_and(|dispatch| dispatch.kind == DispatchKind::Prefill)
}

fn trace_start(
    scheduler: &ContinuousScheduler,
    request_id: RequestId,
    prefill: bool,
) -> Result<usize, SchedulerError> {
    if prefill {
        Ok(0)
    } else {
        trace_emitted_start(scheduler, request_id)
    }
}

fn trace_count(
    token_budget: u32,
    isolated_tokens: usize,
    start: usize,
    prefill: bool,
) -> Result<usize, SchedulerError> {
    if prefill {
        usize::try_from(token_budget).map_err(|_| SchedulerError::AccountingOverflow)
    } else {
        trace_quantum_count(token_budget, isolated_tokens, start)
    }
}

fn trace_end(token_duration_ns: u64, count: usize, now: u64) -> Result<u64, SchedulerError> {
    let duration = u64::try_from(count)
        .map_err(|_| SchedulerError::AccountingOverflow)?
        .checked_mul(token_duration_ns)
        .ok_or(SchedulerError::AccountingOverflow)?;
    now.checked_add(duration)
        .ok_or(SchedulerError::AccountingOverflow)
}

fn trace_emitted_start(
    scheduler: &ContinuousScheduler,
    request_id: RequestId,
) -> Result<usize, SchedulerError> {
    usize::try_from(
        scheduler
            .emitted_tokens(request_id)
            .ok_or(SchedulerError::UnknownRequest(request_id))?,
    )
    .map_err(|_| SchedulerError::AccountingOverflow)
}

fn trace_quantum_count(
    token_budget: u32,
    isolated_tokens: usize,
    start: usize,
) -> Result<usize, SchedulerError> {
    Ok(usize::try_from(token_budget)
        .map_err(|_| SchedulerError::AccountingOverflow)?
        .min(isolated_tokens.saturating_sub(start)))
}

fn service_trace_results(
    sources: &BTreeMap<RequestId, ServiceTraceRequest>,
    outputs: &mut BTreeMap<RequestId, Vec<u32>>,
    scheduler: &ContinuousScheduler,
) -> Vec<ServiceTraceResult> {
    sources
        .keys()
        .map(|id| ServiceTraceResult {
            request_id: *id,
            status: scheduler.status(*id).unwrap_or(RequestStatus::Rejected),
            output_tokens: outputs.remove(id).unwrap_or_default(),
        })
        .collect()
}

fn apply_cancellations(
    sources: &BTreeMap<RequestId, ServiceTraceRequest>,
    scheduler: &mut ContinuousScheduler,
    done: &mut BTreeSet<RequestId>,
    events: &mut Vec<ServiceEvent>,
    through_ns: u64,
) -> Result<(), SchedulerError> {
    for source in sources.values() {
        let Some(at_ns) = source.cancel_at_ns else {
            continue;
        };
        if at_ns > through_ns || done.contains(&source.spec.id) {
            continue;
        }
        let Some(status) = scheduler.status(source.spec.id) else {
            continue;
        };
        if status.is_terminal() {
            done.insert(source.spec.id);
            continue;
        }
        let running = status == RequestStatus::Running;
        scheduler.cancel(source.spec.id)?;
        done.insert(source.spec.id);
        events.push(ServiceEvent::Cancel {
            at_ns,
            request_id: source.spec.id,
            running,
        });
    }
    Ok(())
}

/// Independently checks capacity, quantum, cancellation, and transcript events.
pub fn verify_service_trace(
    trace: &ServiceTrace,
    report: &ServiceTraceReport,
) -> Result<(), SchedulerError> {
    let sources: BTreeMap<_, _> = trace
        .requests
        .iter()
        .map(|request| (request.spec.id, request))
        .collect();
    let mut replay = TraceReplay::default();
    for event in &report.events {
        replay.apply_event(event, trace.policy.max_reserved_kv_bytes)?;
    }
    if replay.running.is_some() || replay.reserved != 0 {
        return Err(SchedulerError::InvalidTrace(
            "trace ends with live state".into(),
        ));
    }
    verify_trace_results(trace, report, &sources, &replay.emitted)?;
    verify_trace_cancellation_bounds(trace, report, &sources)?;
    Ok(())
}

fn verify_trace_cancellation_bounds(
    trace: &ServiceTrace,
    report: &ServiceTraceReport,
    sources: &BTreeMap<RequestId, &ServiceTraceRequest>,
) -> Result<(), SchedulerError> {
    let mut observed = 0;
    for event in &report.events {
        let ServiceEvent::Complete {
            request_id,
            emitted_tokens,
            status: RequestStatus::Cancelled,
            kind: DispatchKind::Decode,
            ..
        } = event
        else {
            continue;
        };
        let source = sources
            .get(request_id)
            .ok_or_else(|| SchedulerError::InvalidTrace("unknown cancellation request".into()))?;
        let bound = u64::from(trace.policy.service_quantum_tokens)
            .checked_mul(u64::from(source.spec.decode_width.get()))
            .ok_or(SchedulerError::AccountingOverflow)?;
        if u64::from(*emitted_tokens) > bound {
            return Err(SchedulerError::InvalidTrace(
                "cancellation bound exceeded".into(),
            ));
        }
        observed = observed.max(*emitted_tokens);
    }
    if report.stats.max_cancellation_overshoot_tokens != observed {
        return Err(SchedulerError::InvalidTrace(
            "cancellation statistics differ from events".into(),
        ));
    }
    Ok(())
}

#[derive(Default)]
struct TraceReplay {
    reservations: BTreeMap<RequestId, u64>,
    reserved: u64,
    running: Option<(RequestId, u32, DispatchKind, bool)>,
    emitted: BTreeMap<RequestId, u64>,
}

#[derive(Clone, Copy)]
enum ServiceEventKind {
    Admission,
    Dispatch,
    Cancel,
    Expire,
    Complete,
}

impl ServiceEvent {
    fn kind(&self) -> ServiceEventKind {
        match self {
            Self::Admission { .. } => ServiceEventKind::Admission,
            Self::Dispatch { .. } => ServiceEventKind::Dispatch,
            Self::Cancel { .. } => ServiceEventKind::Cancel,
            Self::Expire { .. } => ServiceEventKind::Expire,
            Self::Complete { .. } => ServiceEventKind::Complete,
        }
    }
}

impl TraceReplay {
    fn apply_event(&mut self, event: &ServiceEvent, capacity: u64) -> Result<(), SchedulerError> {
        self.apply_trace_event(event, capacity)?;
        if self.reserved > capacity {
            return Err(SchedulerError::InvalidTrace("KV capacity exceeded".into()));
        }
        Ok(())
    }

    fn apply_trace_event(
        &mut self,
        event: &ServiceEvent,
        capacity: u64,
    ) -> Result<(), SchedulerError> {
        if let ServiceEventKind::Admission = event.kind() {
            return self.apply_admission_trace(event);
        }
        if let ServiceEventKind::Dispatch = event.kind() {
            return self.apply_dispatch_trace(event, capacity);
        }
        if let ServiceEventKind::Cancel = event.kind() {
            return self.apply_cancel_trace(event);
        }
        if let ServiceEventKind::Expire = event.kind() {
            return self.apply_expire_trace(event);
        }
        self.apply_complete_trace(event)
    }

    fn apply_admission_trace(&mut self, event: &ServiceEvent) -> Result<(), SchedulerError> {
        let ServiceEvent::Admission {
            request_id,
            outcome,
            ..
        } = *event
        else {
            unreachable!("trace event kind was checked before extraction")
        };
        self.apply_admission_event(request_id, outcome)
    }

    fn apply_dispatch_trace(
        &mut self,
        event: &ServiceEvent,
        capacity: u64,
    ) -> Result<(), SchedulerError> {
        let ServiceEvent::Dispatch {
            request_id,
            token_budget,
            kind,
            ..
        } = *event
        else {
            unreachable!("trace event kind was checked before extraction")
        };
        self.dispatch(request_id, token_budget, kind, capacity)
    }

    fn apply_cancel_trace(&mut self, event: &ServiceEvent) -> Result<(), SchedulerError> {
        let ServiceEvent::Cancel {
            request_id,
            running,
            ..
        } = *event
        else {
            unreachable!("trace event kind was checked before extraction")
        };
        self.cancel(request_id, running)
    }

    fn apply_expire_trace(&mut self, event: &ServiceEvent) -> Result<(), SchedulerError> {
        let ServiceEvent::Expire {
            request_id,
            reserved_kv_bytes,
            ..
        } = *event
        else {
            unreachable!("trace event kind was checked before extraction")
        };
        self.expire(request_id, reserved_kv_bytes)
    }

    fn apply_complete_trace(&mut self, event: &ServiceEvent) -> Result<(), SchedulerError> {
        let ServiceEvent::Complete {
            request_id,
            emitted_tokens,
            status,
            reserved_kv_bytes,
            kind,
            ..
        } = *event
        else {
            unreachable!("trace event kind was checked before extraction")
        };
        self.complete(request_id, emitted_tokens, status, kind, reserved_kv_bytes)
    }

    fn apply_admission_event(
        &mut self,
        request_id: RequestId,
        outcome: AdmissionOutcome,
    ) -> Result<(), SchedulerError> {
        if let AdmissionOutcome::Admitted { reserved_kv_bytes } = outcome {
            self.admit(request_id, reserved_kv_bytes)?;
        }
        Ok(())
    }

    fn admit(&mut self, request_id: RequestId, bytes: u64) -> Result<(), SchedulerError> {
        if self.reservations.insert(request_id, bytes).is_some() {
            return Err(SchedulerError::InvalidTrace("duplicate admission".into()));
        }
        self.reserved = self
            .reserved
            .checked_add(bytes)
            .ok_or(SchedulerError::AccountingOverflow)?;
        Ok(())
    }

    fn dispatch(
        &mut self,
        request_id: RequestId,
        token_budget: u32,
        kind: DispatchKind,
        quantum: u64,
    ) -> Result<(), SchedulerError> {
        if self.running.is_some()
            || !self.reservations.contains_key(&request_id)
            || token_budget == 0
            || u64::from(token_budget) > quantum
        {
            return Err(SchedulerError::InvalidTrace("invalid dispatch".into()));
        }
        self.running = Some((request_id, token_budget, kind, false));
        Ok(())
    }

    fn cancel(&mut self, request_id: RequestId, running: bool) -> Result<(), SchedulerError> {
        if running {
            let (active, budget, kind, _) = self.running.ok_or_else(|| {
                SchedulerError::InvalidTrace("running cancellation without dispatch".into())
            })?;
            if active != request_id {
                return Err(SchedulerError::InvalidTrace(
                    "cancellation names another request".into(),
                ));
            }
            self.running = Some((active, budget, kind, true));
        } else if let Some(bytes) = self.reservations.remove(&request_id) {
            self.reserved -= bytes;
        }
        Ok(())
    }

    fn expire(
        &mut self,
        request_id: RequestId,
        reserved_kv_bytes: u64,
    ) -> Result<(), SchedulerError> {
        let bytes = self
            .reservations
            .remove(&request_id)
            .ok_or_else(|| SchedulerError::InvalidTrace("unknown expired request".into()))?;
        self.reserved = self
            .reserved
            .checked_sub(bytes)
            .ok_or_else(|| SchedulerError::InvalidTrace("expired KV underflow".into()))?;
        if self.reserved != reserved_kv_bytes {
            return Err(SchedulerError::InvalidTrace(
                "expired KV accounting differs".into(),
            ));
        }
        Ok(())
    }

    fn complete(
        &mut self,
        request_id: RequestId,
        emitted_tokens: u32,
        status: RequestStatus,
        kind: DispatchKind,
        reserved_kv_bytes: u64,
    ) -> Result<(), SchedulerError> {
        let (active, budget, active_kind, cancelled) = self
            .running
            .take()
            .ok_or_else(|| SchedulerError::InvalidTrace("completion without dispatch".into()))?;
        validate_trace_completion(
            (active, budget, active_kind, cancelled),
            (request_id, emitted_tokens, kind, status),
        )?;
        *self.emitted.entry(request_id).or_default() += u64::from(emitted_tokens);
        self.release_trace_reservation(request_id, status);
        if self.reserved != reserved_kv_bytes {
            return Err(SchedulerError::InvalidTrace(
                "KV event accounting differs".into(),
            ));
        }
        Ok(())
    }

    fn release_trace_reservation(&mut self, request_id: RequestId, status: RequestStatus) {
        if let Some(bytes) = status
            .is_terminal()
            .then(|| self.reservations.remove(&request_id))
            .flatten()
        {
            self.reserved -= bytes;
        }
    }
}

fn validate_trace_completion(
    active: (RequestId, u32, DispatchKind, bool),
    completion: (RequestId, u32, DispatchKind, RequestStatus),
) -> Result<(), SchedulerError> {
    let (active, budget, active_kind, cancelled) = active;
    let (request_id, emitted_tokens, kind, status) = completion;
    if active != request_id || active_kind != kind || emitted_tokens > budget {
        return Err(SchedulerError::InvalidTrace(
            "completion violates dispatch".into(),
        ));
    }
    if kind == DispatchKind::Prefill && emitted_tokens != 0 {
        return Err(SchedulerError::InvalidTrace(
            "completion violates prefill output".into(),
        ));
    }
    if cancelled && status != RequestStatus::Cancelled {
        return Err(SchedulerError::InvalidTrace(
            "cancelled completion has another status".into(),
        ));
    }
    Ok(())
}

fn verify_trace_results(
    _trace: &ServiceTrace,
    report: &ServiceTraceReport,
    sources: &BTreeMap<RequestId, &ServiceTraceRequest>,
    emitted: &BTreeMap<RequestId, u64>,
) -> Result<(), SchedulerError> {
    for result in &report.results {
        verify_trace_result(result, sources, emitted)?;
    }
    Ok(())
}

fn verify_trace_result(
    result: &ServiceTraceResult,
    sources: &BTreeMap<RequestId, &ServiceTraceRequest>,
    emitted: &BTreeMap<RequestId, u64>,
) -> Result<(), SchedulerError> {
    let source = sources
        .get(&result.request_id)
        .ok_or_else(|| SchedulerError::InvalidTrace("unknown result".into()))?;
    if !source.isolated_tokens.starts_with(&result.output_tokens) {
        return Err(SchedulerError::InvalidTrace(
            "transcript differs from isolated oracle".into(),
        ));
    }
    if result.status == RequestStatus::Finished && result.output_tokens != source.isolated_tokens {
        return Err(SchedulerError::InvalidTrace(
            "finished transcript is partial".into(),
        ));
    }
    if result.status != RequestStatus::Rejected
        && Some(
            u64::try_from(result.output_tokens.len())
                .map_err(|_| SchedulerError::AccountingOverflow)?,
        ) != emitted.get(&result.request_id).copied()
    {
        return Err(SchedulerError::InvalidTrace(
            "token count differs from event replay".into(),
        ));
    }
    Ok(())
}

fn digest_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}
