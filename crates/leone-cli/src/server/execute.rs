use super::*;
use crate::logit_digest::AuditError;

pub(super) fn choice_reached_eos(
    stop_hit: bool,
    tokens: &[u32],
    budget: usize,
    eos: leone::StopTokenSet,
    cancelled: bool,
    ignore_eos: bool,
) -> bool {
    let emitted_eos = tokens.last().is_some_and(|token| eos.contains(*token));
    // The runtime returns early at EOS even when the choice must continue.
    if ignore_eos && emitted_eos {
        return stop_hit;
    }
    stop_hit || emitted_eos || (!cancelled && tokens.len() < budget)
}

pub(super) struct ServerBatchState<B: Backend> {
    pub(super) dispatch: leone::scheduler::Dispatch,
    pub(super) task: Option<ChatTask<B>>,
    tokens: Vec<u32>,
    budget: usize,
    cancelled: bool,
    eos: bool,
    prefill: Option<leone::service::PrefillProgress>,
}

impl<B: Backend> ServerBatchState<B> {
    pub(super) fn new(dispatch: leone::scheduler::Dispatch, task: ChatTask<B>) -> Self {
        Self {
            dispatch,
            task: Some(task),
            tokens: Vec::with_capacity(dispatch.token_budget as usize),
            budget: dispatch.token_budget as usize,
            cancelled: false,
            eos: false,
            prefill: None,
        }
    }

    fn task_mut(&mut self) -> Result<&mut ChatTask<B>, io::Error> {
        self.task
            .as_mut()
            .ok_or_else(|| invalid_data("batch task was already consumed"))
    }

    fn runnable(&self) -> bool {
        !self.cancelled && !self.eos && self.tokens.len() < self.budget
    }

    fn decode_runnable(&self) -> bool {
        self.dispatch.kind == DispatchKind::Decode && self.runnable()
    }
}

pub(super) fn execute_server_batch<B: Backend>(
    server: &mut Server<B>,
    trace: &mut ServiceTraceRecorder,
    states: &mut [ServerBatchState<B>],
) -> Result<Vec<QuantumOutput>, io::Error> {
    prepare_server_batch_headers(server, states)?;
    if states
        .iter()
        .any(|state| state.dispatch.kind == DispatchKind::Prefill)
    {
        return execute_mixed_server_batch(server, trace, states);
    }
    execute_decode_states(server, trace, states)?;
    states
        .iter_mut()
        .map(server_batch_output)
        .collect::<Result<Vec<_>, _>>()
}

fn execute_mixed_server_batch<B: Backend>(
    server: &mut Server<B>,
    trace: &mut ServiceTraceRecorder,
    states: &mut [ServerBatchState<B>],
) -> Result<Vec<QuantumOutput>, io::Error> {
    mark_closed_batch_peers(states)?;
    let prefill_ids = mixed_prefill_ids(states);
    let resident_decode_ids = mixed_decode_ids(states);
    begin_mixed_prefill_trace(trace, &prefill_ids);
    execute_mixed_prefill_states(server, trace, states, &resident_decode_ids)?;
    execute_decode_states(server, trace, states)?;
    end_mixed_prefill_trace(trace, states);
    mixed_batch_outputs(states)
}

fn begin_mixed_prefill_trace(trace: &mut ServiceTraceRecorder, request_ids: &[RequestId]) {
    for request_id in request_ids.iter().copied() {
        trace.begin_prefill(request_id);
    }
}

fn execute_mixed_prefill_states<B: Backend>(
    server: &mut Server<B>,
    trace: &mut ServiceTraceRecorder,
    states: &mut [ServerBatchState<B>],
    resident_decode_ids: &[RequestId],
) -> Result<(), io::Error> {
    for state in states
        .iter_mut()
        .filter(|state| state.runnable() && state.dispatch.kind == DispatchKind::Prefill)
    {
        execute_mixed_prefill(server, state)?;
        if let Some(progress) = state.prefill {
            trace.prefill_event(state.dispatch, progress, resident_decode_ids);
            if progress.ready || state.cancelled {
                trace.end_prefill(state.dispatch.request_id);
            }
        }
    }
    Ok(())
}

fn execute_decode_states<B: Backend>(
    server: &mut Server<B>,
    trace: &mut ServiceTraceRecorder,
    states: &mut [ServerBatchState<B>],
) -> Result<(), io::Error> {
    while states.iter().any(ServerBatchState::decode_runnable) {
        mark_closed_decode_peers(states)?;
        run_unready_batch_tasks(server, states)?;
        run_ready_batch_tasks(server, states)?;
    }
    let resident_request_ids = states
        .iter()
        .map(|state| state.dispatch.request_id)
        .collect::<Vec<_>>();
    record_decode_progress(trace, states, &resident_request_ids)?;
    Ok(())
}

fn end_mixed_prefill_trace<B: Backend>(
    trace: &mut ServiceTraceRecorder,
    states: &[ServerBatchState<B>],
) {
    for state in states.iter().filter(|state| {
        state.dispatch.kind == DispatchKind::Prefill
            && (state.cancelled || state.prefill.is_some_and(|progress| progress.ready))
    }) {
        trace.end_prefill(state.dispatch.request_id);
    }
}

fn mixed_batch_outputs<B: Backend>(
    states: &mut [ServerBatchState<B>],
) -> Result<Vec<QuantumOutput>, io::Error> {
    states
        .iter_mut()
        .map(server_batch_output)
        .collect::<Result<Vec<_>, _>>()
}

fn mixed_prefill_ids<B: Backend>(states: &[ServerBatchState<B>]) -> Vec<RequestId> {
    states
        .iter()
        .filter(|state| state.runnable() && state.dispatch.kind == DispatchKind::Prefill)
        .map(|state| state.dispatch.request_id)
        .collect()
}

fn mixed_decode_ids<B: Backend>(states: &[ServerBatchState<B>]) -> Vec<RequestId> {
    states
        .iter()
        .filter(|state| state.runnable() && state.dispatch.kind == DispatchKind::Decode)
        .map(|state| state.dispatch.request_id)
        .collect()
}

fn execute_mixed_prefill<B: Backend>(
    server: &mut Server<B>,
    state: &mut ServerBatchState<B>,
) -> Result<(), io::Error> {
    let budget = state.budget;
    let output = execute_task_prefill(server, state.task_mut()?, budget)?;
    state.prefill = output.prefill;
    state.cancelled = output.cancelled;
    Ok(())
}

fn record_decode_progress<B: Backend>(
    trace: &mut ServiceTraceRecorder,
    states: &mut [ServerBatchState<B>],
    resident_request_ids: &[RequestId],
) -> Result<(), io::Error> {
    for state in states
        .iter_mut()
        .filter(|state| state.dispatch.kind == DispatchKind::Decode)
    {
        let emitted = state.tokens.len();
        record_decode_telemetry(state.task_mut()?);
        trace.decode_event_with_residents(state.dispatch, emitted, resident_request_ids);
    }
    Ok(())
}

fn prepare_server_batch_headers<B: Backend>(
    server: &Server<B>,
    states: &mut [ServerBatchState<B>],
) -> Result<(), io::Error> {
    for state in states {
        if write_executor_headers(state.task_mut()?, &server.model_id).is_err() {
            state.cancelled = true;
        }
    }
    Ok(())
}

fn mark_closed_batch_peers<B: Backend>(
    states: &mut [ServerBatchState<B>],
) -> Result<(), io::Error> {
    for state in states.iter_mut().filter(|state| state.runnable()) {
        mark_closed_batch_peer(state)?;
    }
    Ok(())
}

pub(super) fn mark_closed_decode_peers<B: Backend>(
    states: &mut [ServerBatchState<B>],
) -> Result<(), io::Error> {
    for state in states.iter_mut().filter(|state| state.decode_runnable()) {
        mark_closed_batch_peer(state)?;
    }
    Ok(())
}

fn mark_closed_batch_peer<B: Backend>(state: &mut ServerBatchState<B>) -> Result<(), io::Error> {
    let task = state.task_mut()?;
    if task.cancellation.is_cancelled() || task.stream.is_cancelled() {
        mark_transport_disconnect(task);
        state.cancelled = true;
    }
    Ok(())
}

pub(super) fn run_unready_batch_tasks<B: Backend>(
    server: &mut Server<B>,
    states: &mut [ServerBatchState<B>],
) -> Result<(), io::Error> {
    for state in states.iter_mut().filter(|state| state.decode_runnable()) {
        let remaining = state.budget - state.tokens.len();
        let task = state
            .task
            .as_mut()
            .ok_or_else(|| invalid_data("batch task was already consumed"))?;
        if server.runtime.batch_session_ready(
            &task.stored.generation,
            &task.transcript,
            &task.options,
        ) {
            continue;
        }
        let budget = if task.stored.generation.is_empty() {
            1
        } else {
            remaining
        };
        let model_id = server.model_id.clone();
        let eos = server.runtime.model().stop_tokens();
        match execute_task_quantum(&mut server.runtime, task, budget, &model_id) {
            Ok((tokens, cancelled)) => {
                record_serial_batch_tokens(state, tokens, cancelled, budget, eos)?
            }
            Err(error) => {
                let _ = quantum_error(task, error);
                state.cancelled = true;
            }
        }
    }
    Ok(())
}

fn record_serial_batch_tokens<B: Backend>(
    state: &mut ServerBatchState<B>,
    tokens: Vec<u32>,
    cancelled: bool,
    requested: usize,
    eos: leone::StopTokenSet,
) -> Result<(), io::Error> {
    let count = tokens.len();
    let task = state
        .task
        .as_mut()
        .ok_or_else(|| invalid_data("batch task was already consumed"))?;
    task.remaining_tokens = task.remaining_tokens.saturating_sub(count);
    task.transcript.extend_from_slice(&tokens);
    task.tokens.extend_from_slice(&tokens);
    state.tokens.extend_from_slice(&tokens);
    state.cancelled = cancelled && !task.stop.hit();
    state.eos = task.stop.hit()
        || (!cancelled
            && choice_reached_eos(
                task.stop.hit(),
                &tokens,
                requested,
                eos,
                cancelled,
                task.request.ignore_eos,
            ));
    task.eos = state.eos;
    Ok(())
}

/// Runs one batched decode step for every ready task.
///
/// A KV admission rejection fails only the indexed task. Its sessions stay
/// unchanged, so the remaining tasks retry the step without it.
pub(super) fn run_ready_batch_tasks<B: Backend>(
    server: &mut Server<B>,
    states: &mut [ServerBatchState<B>],
) -> Result<(), io::Error> {
    let mut ready = ready_batch_indices(server, states)?;
    while run_ready_batch_attempt(server, states, &mut ready)? {}
    Ok(())
}

/// Runs one attempt and returns true when a rejected row left peers to retry.
fn run_ready_batch_attempt<B: Backend>(
    server: &mut Server<B>,
    states: &mut [ServerBatchState<B>],
    ready: &mut Vec<usize>,
) -> Result<bool, io::Error> {
    match ready.len() {
        0 => Ok(false),
        1 => run_one_ready_task(server, &mut states[ready[0]]).map(|()| false),
        _ if server.audit_digests && audit_requires_serial_batch(states, ready) => {
            run_serial_ready_tasks(server, states, ready).map(|()| false)
        }
        _ => run_ready_batch_step(server, states, ready),
    }
}

fn run_ready_batch_step<B: Backend>(
    server: &mut Server<B>,
    states: &mut [ServerBatchState<B>],
    ready: &mut Vec<usize>,
) -> Result<bool, io::Error> {
    let error = match generate_ready_batch(server, states, ready)? {
        Ok(tokens) => {
            record_ready_batch_tokens(server, states, ready, tokens)?;
            return Ok(false);
        }
        Err(error) => error,
    };
    let row = error.batch_kv_admission_row();
    let Some(row) = row.filter(|&row| row < ready.len()) else {
        fail_ready_batch(states, ready, &error)?;
        return Ok(false);
    };
    fail_ready_batch(states, &[ready.remove(row)], &error)?;
    Ok(true)
}

fn generate_ready_batch<B: Backend>(
    server: &mut Server<B>,
    states: &mut [ServerBatchState<B>],
    ready: &[usize],
) -> Result<Result<Vec<GeneratedToken>, RuntimeError>, io::Error> {
    let mut inputs = Vec::with_capacity(ready.len());
    for (index, state) in states.iter_mut().enumerate() {
        if ready.binary_search(&index).is_err() {
            continue;
        }
        let task = state.task_mut()?;
        if let Err(error) = capture_reused_request_replay(&server.runtime, task) {
            return Ok(Err(error));
        }
        prepare_audit_controller(task);
        let ChatTask {
            stored,
            transcript,
            options,
            ..
        } = task;
        inputs.push(BatchSession {
            session: &mut stored.generation,
            transcript,
            options,
        });
    }
    Ok(server.runtime.generate_session_batch_token(&mut inputs))
}

fn ready_batch_indices<B: Backend>(
    server: &Server<B>,
    states: &mut [ServerBatchState<B>],
) -> Result<Vec<usize>, io::Error> {
    let mut ready = Vec::new();
    for (index, state) in states.iter_mut().enumerate() {
        if !state.decode_runnable() {
            continue;
        }
        let task = state.task_mut()?;
        if server.runtime.batch_session_ready(
            &task.stored.generation,
            &task.transcript,
            &task.options,
        ) {
            ready.push(index);
        }
    }
    Ok(ready)
}

fn run_one_ready_task<B: Backend>(
    server: &mut Server<B>,
    state: &mut ServerBatchState<B>,
) -> Result<(), io::Error> {
    let model_id = server.model_id.clone();
    let eos = server.runtime.model().stop_tokens();
    let task = state
        .task
        .as_mut()
        .ok_or_else(|| invalid_data("batch task was already consumed"))?;
    match execute_task_quantum(&mut server.runtime, task, 1, &model_id) {
        Ok((tokens, cancelled)) => record_serial_batch_tokens(state, tokens, cancelled, 1, eos),
        Err(error) => {
            let _ = quantum_error(task, error);
            state.cancelled = true;
            Ok(())
        }
    }
}

fn record_ready_batch_tokens<B: Backend>(
    server: &mut Server<B>,
    states: &mut [ServerBatchState<B>],
    ready: &[usize],
    tokens: Vec<leone::GeneratedToken>,
) -> Result<(), io::Error> {
    if tokens.len() != ready.len() {
        return Err(invalid_data("runtime batch output count differs"));
    }
    let eos = server.runtime.model().stop_tokens();
    let architecture = server.runtime.model().config().architecture;
    let header_token = server
        .runtime
        .model()
        .tokenizer()
        .token_id(LLAMA_HEADER_START)
        .ok();
    let engine_completion_ns = scheduler_now_ns();
    let members = batch_audit_members(server.audit_digests, states, ready);
    for (&index, token) in ready.iter().zip(tokens) {
        let task = states[index].task_mut()?;
        if let Err(error) = capture_audit_token(&mut server.runtime, task, &members, true) {
            let _ = quantum_error(task, error);
            states[index].cancelled = true;
            continue;
        }
        let tool_header_token = states[index].task.as_ref().and_then(|task| {
            official_llama_tool_header_token(&task.request, architecture, header_token)
        });
        record_ready_batch_token(
            &server.model_id,
            &mut states[index],
            token,
            eos,
            tool_header_token,
            engine_completion_ns,
        )?;
    }
    Ok(())
}

fn record_ready_batch_token<B: Backend>(
    model_id: &str,
    state: &mut ServerBatchState<B>,
    token: leone::GeneratedToken,
    eos: leone::StopTokenSet,
    tool_header_token: Option<u32>,
    engine_completion_ns: u64,
) -> Result<(), io::Error> {
    let task = state
        .task
        .as_mut()
        .ok_or_else(|| invalid_data("batch task was already consumed"))?;
    let mut context = ChatStreamContext {
        choice_index: task.choice_index,
        stream_mode: task.request.stream,
        tool_mode: effective_tool_mode(&task.request),
        tool_header_token,
        streamed: &mut task.streamed,
        stop: &mut task.stop,
        stream: &mut task.stream,
        token_boundaries_ns: &mut task.token_boundaries_ns,
        token_boundary_ns: Some(engine_completion_ns),
        model_id,
        completion_id: &task.completion_id,
        created: task.created,
        disconnected: &mut task.disconnected,
        disconnected_at_ns: &mut task.disconnected_at_ns,
    };
    if stream_quantum_token(&mut context, token.id, &token.bytes).is_err() {
        state.cancelled = true;
    }
    task.remaining_tokens = task.remaining_tokens.saturating_sub(1);
    task.transcript.push(token.id);
    task.tokens.push(token.id);
    state.tokens.push(token.id);
    state.eos = choice_reached_eos(
        task.stop.hit(),
        &[token.id],
        1,
        eos,
        false,
        task.request.ignore_eos,
    );
    task.eos = state.eos;
    Ok(())
}

fn fail_ready_batch<B: Backend>(
    states: &mut [ServerBatchState<B>],
    ready: &[usize],
    error: &RuntimeError,
) -> Result<(), io::Error> {
    for &index in ready {
        let state = &mut states[index];
        let task = state.task_mut()?;
        record_task_failure(task, error);
        state.cancelled = true;
    }
    Ok(())
}

pub(super) fn server_batch_output<B: Backend>(
    state: &mut ServerBatchState<B>,
) -> Result<QuantumOutput, io::Error> {
    let task = state
        .task
        .as_ref()
        .ok_or_else(|| invalid_data("batch task was already consumed"))?;
    Ok(QuantumOutput {
        tokens: std::mem::take(&mut state.tokens),
        eos: state.eos || task.remaining_tokens == 0,
        cancelled: state.cancelled,
        prefill: batch_prefill_progress(state.dispatch.kind, state.prefill.take(), state.cancelled),
    })
}

pub(super) fn batch_prefill_progress(
    kind: DispatchKind,
    progress: Option<leone::service::PrefillProgress>,
    cancelled: bool,
) -> Option<leone::service::PrefillProgress> {
    if kind == DispatchKind::Prefill && cancelled && progress.is_none() {
        return QuantumOutput::prefill(0, false, true).prefill;
    }
    progress
}

pub(super) fn write_executor_headers<B: Backend>(
    task: &mut ChatTask<B>,
    model_id: &str,
) -> Result<(), io::Error> {
    if !task.request.stream || task.headers_written {
        return Ok(());
    }
    if task.branches.is_some() {
        return write_group_headers(task, model_id)
            .inspect_err(|_| mark_transport_disconnect(task));
    }
    task.stream.mark_streaming();
    if let Err(error) = write_chat_headers_io(
        &mut task.stream,
        &task.session_id,
        &task.completion_id,
        task.created,
        model_id,
        task.cors_origin.as_deref(),
    ) {
        mark_transport_disconnect(task);
        return Err(error);
    }
    task.headers_written = true;
    Ok(())
}

pub(super) fn execute_single_decode<B: Backend>(
    server: &mut Server<B>,
    task: &mut ChatTask<B>,
    token_budget: u32,
) -> io::Result<QuantumOutput> {
    let model_id = server.model_id.clone();
    if write_executor_headers(task, &model_id).is_err() {
        record_decode_telemetry(task);
        return Ok(QuantumOutput::decode(Vec::new(), false, true));
    }
    let budget = usize::try_from(token_budget)
        .expect("u32 fits usize")
        .min(task.remaining_tokens);
    let (tokens, cancelled) =
        match execute_task_quantum(&mut server.runtime, task, budget, &model_id) {
            Ok(result) => result,
            Err(error) => {
                record_decode_telemetry(task);
                return Ok(quantum_error(task, error));
            }
        };
    if tokens.len() > budget {
        return Err(invalid_data(format!(
            "runtime emitted {} tokens for a {budget}-token quantum",
            tokens.len()
        )));
    }
    task.remaining_tokens -= tokens.len();
    task.transcript.extend_from_slice(&tokens);
    task.tokens.extend_from_slice(&tokens);
    task.eos = choice_reached_eos(
        task.stop.hit(),
        &tokens,
        budget,
        server.runtime.model().stop_tokens(),
        cancelled,
        task.request.ignore_eos,
    );
    record_decode_telemetry(task);
    Ok(QuantumOutput {
        tokens,
        eos: task.eos || task.remaining_tokens == 0,
        cancelled,
        prefill: None,
    })
}

pub(super) fn execute_task_quantum<B: Backend>(
    runtime: &mut Runtime<B>,
    task: &mut ChatTask<B>,
    budget: usize,
    model_id: &str,
) -> Result<(Vec<u32>, bool), AuditError> {
    if task.audit.is_some() {
        return execute_audit_quantum(runtime, task, budget, model_id);
    }
    execute_task_call(runtime, task, budget, model_id)
        .map(|(tokens, cancelled, _)| (tokens, cancelled))
}

pub(super) fn execute_task_call<B: Backend>(
    runtime: &mut Runtime<B>,
    task: &mut ChatTask<B>,
    budget: usize,
    model_id: &str,
) -> Result<(Vec<u32>, bool, bool), AuditError> {
    capture_reused_request_replay(runtime, task)?;
    let mut options = task.options.clone();
    options.max_tokens = budget;
    let architecture = runtime.model().config().architecture;
    let header_token = runtime
        .model()
        .tokenizer()
        .token_id(LLAMA_HEADER_START)
        .ok();
    let tool_header_token =
        official_llama_tool_header_token(&task.request, architecture, header_token);
    let auditing = task.audit.is_some();
    let sampled = Cell::new(false);
    let generation = &mut task.stored.generation;
    let transcript = &task.transcript;
    let recorded = auditing && audit_batch_ready(runtime, generation, transcript, &options);
    let cancellation = task.cancellation.clone();
    let stream_cancelled = task.stream.clone();
    let stop_hit = Cell::new(task.stop.hit());
    let mut stream_context = ChatStreamContext {
        choice_index: task.choice_index,
        stream_mode: task.request.stream,
        tool_mode: effective_tool_mode(&task.request),
        tool_header_token,
        streamed: &mut task.streamed,
        stop: &mut task.stop,
        stream: &mut task.stream,
        token_boundaries_ns: &mut task.token_boundaries_ns,
        token_boundary_ns: None,
        model_id,
        completion_id: &task.completion_id,
        created: task.created,
        disconnected: &mut task.disconnected,
        disconnected_at_ns: &mut task.disconnected_at_ns,
    };
    let mut on_token = |token: &GeneratedToken| {
        sampled.set(true);
        let result = stream_quantum_token(&mut stream_context, token.id, &token.bytes);
        stop_hit.set(stream_context.stop.hit());
        result
    };
    // An emitted audited row must survive cancellation until its digest is captured.
    let mut cancelled =
        || audit_cancellation(auditing, sampled.get(), &cancellation, &stream_cancelled);
    let mut stopped = || stop_hit.get();
    let (tokens, termination) = if recorded {
        execute_audit_batch(
            runtime,
            generation,
            transcript,
            &options,
            &mut on_token,
            &mut cancelled,
            &mut stopped,
        )?
    } else {
        let result = runtime.generate_session_tokens_with_output_context(
            generation,
            transcript,
            options,
            &task.output_context,
            on_token,
            cancelled,
            stopped,
        )?;
        (result.tokens, result.termination)
    };
    task.request_replay.get_or_insert(generation.last_replay());
    Ok((
        tokens,
        generation_cancelled(termination, auditing, &cancellation, &stream_cancelled),
        recorded,
    ))
}

fn capture_reused_request_replay<B: Backend>(
    runtime: &Runtime<B>,
    task: &mut ChatTask<B>,
) -> Result<(), RuntimeError> {
    if task.pending_prefill.is_some() {
        return Err(RuntimeError::PrefillPending);
    }
    if task.request_replay.is_none() {
        let replay = runtime.plan_session_replay(
            &task.stored.generation,
            &task.prompt_tokens,
            &task.options,
        )?;
        if replay.reused_tokens == task.prompt_tokens.len() {
            task.request_replay = Some(replay);
        }
    }
    Ok(())
}

pub(super) fn execute_task_prefill<B: Backend>(
    server: &mut Server<B>,
    task: &mut ChatTask<B>,
    budget: usize,
) -> Result<QuantumOutput, io::Error> {
    if let Err(error) = checkpoint_branch_parent(server, task) {
        return Ok(prefill_error(task, error));
    }
    let model_id = server.model_id.clone();
    if write_executor_headers(task, &model_id).is_err() {
        return Ok(quantum_cancelled(task));
    }
    let Some(budget) = NonZeroUsize::new(budget) else {
        return Err(invalid_data("prefill budget must be nonzero"));
    };
    if task.cancellation.is_cancelled() || task.stream.is_cancelled() {
        mark_transport_disconnect(task);
        return Ok(quantum_cancelled(task));
    }
    let pending = match take_or_begin_prefill(server, task) {
        Ok(pending) => pending,
        Err(error) => return Ok(prefill_error(task, error)),
    };
    let before = task.prefill_processed;
    let progress = match advance_task_prefill(server, task, pending, budget) {
        Ok(progress) => progress,
        Err(error) => return Ok(prefill_error(task, error)),
    };
    finish_task_prefill(server, task, progress, before)
}

fn take_or_begin_prefill<B: Backend>(
    server: &mut Server<B>,
    task: &mut ChatTask<B>,
) -> Result<leone::PendingPrefill<B>, RuntimeError> {
    task.pending_prefill.take().map_or_else(
        || {
            server.runtime.begin_prefill(
                &mut task.stored.generation,
                &task.transcript,
                task.options.clone(),
            )
        },
        Ok,
    )
}

fn advance_task_prefill<B: Backend>(
    server: &mut Server<B>,
    task: &mut ChatTask<B>,
    pending: leone::PendingPrefill<B>,
    budget: NonZeroUsize,
) -> Result<leone::PrefillProgress<B>, RuntimeError> {
    let started = std::time::Instant::now();
    let progress = server.runtime.advance_prefill(pending, budget, || {
        task.cancellation.is_cancelled() || task.stream.is_cancelled()
    })?;
    let elapsed = started.elapsed();
    record_prefill_telemetry(task, &progress, elapsed);
    Ok(progress)
}

fn finish_task_prefill<B: Backend>(
    server: &mut Server<B>,
    task: &mut ChatTask<B>,
    progress: leone::PrefillProgress<B>,
    before: usize,
) -> Result<QuantumOutput, io::Error> {
    match progress {
        leone::PrefillProgress::Pending(pending) => {
            let processed = pending.processed_tokens().saturating_sub(before);
            task.pending_prefill = Some(pending);
            Ok(QuantumOutput::prefill(
                u32::try_from(processed).unwrap_or(u32::MAX),
                false,
                false,
            ))
        }
        leone::PrefillProgress::Ready(ready) => {
            let processed = ready.processed_tokens().saturating_sub(before);
            if let Err(error) = server
                .runtime
                .finish_prefill(ready, &mut task.stored.generation)
            {
                return Ok(prefill_error(task, error));
            }
            task.request_replay = Some(task.stored.generation.last_replay());
            if let Err(error) = fork_branch_children(server, task) {
                return Ok(prefill_error(task, error));
            }
            Ok(QuantumOutput::prefill(
                u32::try_from(processed).unwrap_or(u32::MAX),
                true,
                false,
            ))
        }
        leone::PrefillProgress::Cancelled(cancelled) => Ok(QuantumOutput::prefill(
            u32::try_from(cancelled.processed_tokens().saturating_sub(before)).unwrap_or(u32::MAX),
            false,
            true,
        )),
    }
}

fn stream_quantum_token(
    context: &mut ChatStreamContext<'_>,
    token_id: u32,
    bytes: &[u8],
) -> Result<(), RuntimeError> {
    let token_index = context.token_boundaries_ns.len();
    let engine_boundary_ns = context.token_boundary_ns.unwrap_or_else(scheduler_now_ns);
    context.token_boundaries_ns.push(engine_boundary_ns);
    if context.stream_mode {
        emit_token_boundary(context, token_index, engine_boundary_ns)?;
    }
    if context.tool_header_token == Some(token_id) {
        context.stop.stop_at_header();
        return Ok(());
    }
    if !context.stream_mode && !context.stop.has_sequences() {
        return Ok(());
    }
    let safe = context.stop.push(bytes);
    if !context.stream_mode || context.tool_mode {
        return Ok(());
    }
    emit_stream_bytes(context, &safe)?;
    Ok(())
}

fn emit_token_boundary(
    context: &mut ChatStreamContext<'_>,
    token_index: usize,
    engine_boundary_ns: u64,
) -> Result<(), RuntimeError> {
    let token_index = u64::try_from(token_index)
        .map_err(|_| RuntimeError::token_callback("token index does not fit u64"))?;
    let mut telemetry_chunk = empty_chunk(
        ChunkHeader {
            id: context.completion_id,
            created: context.created,
            model: context.model_id,
        },
        Value::Null,
    );
    telemetry_chunk["leone_telemetry"] = json!({
        "token_index": token_index,
        "engine_token_boundary_ns": engine_boundary_ns,
    });
    write_sse(context.stream, &telemetry_chunk)
        .map_err(|error| RuntimeError::token_callback(error.to_string()))
}

fn flush_stream_pending(context: &mut ChatStreamContext<'_>) -> Result<(), RuntimeError> {
    let pending = context.stop.finish();
    if !context.stream_mode || context.tool_mode {
        return Ok(());
    }
    emit_stream_bytes(context, &pending)
}

pub(super) fn flush_task_pending<B: Backend>(
    task: &mut ChatTask<B>,
    model_id: &str,
) -> Result<(), Box<dyn Error>> {
    let mut context = ChatStreamContext {
        choice_index: task.choice_index,
        stream_mode: task.request.stream,
        tool_mode: effective_tool_mode(&task.request),
        tool_header_token: None,
        streamed: &mut task.streamed,
        stop: &mut task.stop,
        stream: &mut task.stream,
        token_boundaries_ns: &mut task.token_boundaries_ns,
        token_boundary_ns: None,
        model_id,
        completion_id: &task.completion_id,
        created: task.created,
        disconnected: &mut task.disconnected,
        disconnected_at_ns: &mut task.disconnected_at_ns,
    };
    flush_stream_pending(&mut context).map_err(Into::into)
}

fn emit_stream_bytes(
    context: &mut ChatStreamContext<'_>,
    bytes: &[u8],
) -> Result<(), RuntimeError> {
    for content in context.streamed.push(bytes) {
        if write_sse(
            context.stream,
            &chunk(
                ChunkHeader {
                    id: context.completion_id,
                    created: context.created,
                    model: context.model_id,
                },
                context.choice_index,
                json!({"content": content}),
                Value::Null,
            ),
        )
        .is_err()
        {
            let telemetry = context.stream.transport_telemetry();
            if telemetry.delivery_failure_phase == DeliveryFailurePhase::None {
                if let Some(at_ns) = telemetry.client_disconnected_at_ns {
                    *context.disconnected = true;
                    *context.disconnected_at_ns = Some(at_ns);
                }
            }
            return Err(RuntimeError::token_callback("client disconnected"));
        }
    }
    Ok(())
}

pub(super) fn mark_transport_disconnect<B: Backend>(task: &mut ChatTask<B>) {
    if task.client_cancelled || task.deadline_expired {
        return;
    }
    let telemetry = task.stream.transport_telemetry();
    if telemetry.delivery_failure_phase != DeliveryFailurePhase::None {
        return;
    }
    if let Some(at_ns) = telemetry.client_disconnected_at_ns {
        task.disconnected = true;
        task.disconnected_at_ns = Some(at_ns);
    }
}

pub(super) fn quantum_error<B: Backend>(
    task: &mut ChatTask<B>,
    error: impl Into<AuditError>,
) -> QuantumOutput {
    let error = error.into();
    match &error {
        AuditError::Runtime(error) => record_task_failure(task, error),
        AuditError::Invariant(_) if !task.disconnected => task.failure = Some(error.to_string()),
        AuditError::Invariant(_) => {}
    }
    QuantumOutput::decode(Vec::new(), false, true)
}

fn quantum_cancelled<B: Backend>(_task: &mut ChatTask<B>) -> QuantumOutput {
    QuantumOutput::prefill(0, false, true)
}

fn record_task_failure<B: Backend>(task: &mut ChatTask<B>, error: &RuntimeError) {
    task.failure_effect = error.session_failure_effect();
    if !task.disconnected {
        task.failure = Some(error.to_string());
    }
}

fn prefill_error<B: Backend>(task: &mut ChatTask<B>, error: RuntimeError) -> QuantumOutput {
    record_task_failure(task, &error);
    QuantumOutput::prefill(0, false, true)
}

fn record_phase<B: Backend>(task: &mut ChatTask<B>, kind: DispatchKind) {
    const MAX_PHASE_TRACE: usize = 64;
    if task.telemetry.phase_trace.len() < MAX_PHASE_TRACE {
        task.telemetry.phase_trace.push(kind);
    }
}

pub(super) fn record_decode_telemetry<B: Backend>(task: &mut ChatTask<B>) {
    record_phase(task, DispatchKind::Decode);
    task.telemetry.decode_quanta = task.telemetry.decode_quanta.saturating_add(1);
}

fn record_prefill_telemetry<B: Backend>(
    task: &mut ChatTask<B>,
    progress: &leone::PrefillProgress<B>,
    elapsed: Duration,
) {
    record_phase(task, DispatchKind::Prefill);
    task.telemetry.prefill_chunks = task.telemetry.prefill_chunks.saturating_add(1);
    let processed = match progress {
        leone::PrefillProgress::Pending(pending) => pending.processed_tokens(),
        leone::PrefillProgress::Ready(ready) => ready.processed_tokens(),
        leone::PrefillProgress::Cancelled(cancelled) => cancelled.processed_tokens(),
    };
    let delta = processed.saturating_sub(task.prefill_processed);
    record_prefill_measurement(&mut task.prefill, delta, elapsed);
    if let Some(audit) = task.audit.as_mut() {
        audit.prefill(delta);
    }
    task.prefill_processed = processed;
    task.telemetry.prefill_tokens = task
        .telemetry
        .prefill_tokens
        .saturating_add(u64::try_from(delta).unwrap_or(u64::MAX));
}

fn record_prefill_measurement(
    prefill: &mut ResponsePrefillRecord,
    tokens: usize,
    elapsed: Duration,
) {
    if tokens == 0 {
        return;
    }
    prefill.wall_ns = prefill
        .wall_ns
        .saturating_add(u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX));
    prefill.quanta = prefill.quanta.saturating_add(1);
    prefill.computed_tokens = prefill
        .computed_tokens
        .saturating_add(u64::try_from(tokens).unwrap_or(u64::MAX));
}

fn audit_requires_serial_batch<B: Backend>(
    states: &[ServerBatchState<B>],
    ready: &[usize],
) -> bool {
    let tasks: Vec<_> = ready
        .iter()
        .filter_map(|&index| states[index].task.as_ref())
        .collect();
    if !tasks.iter().any(|task| task.audit.is_some()) {
        return false;
    }
    // Choice indexes identify rows only within a completion group.
    tasks
        .windows(2)
        .any(|pair| pair[0].completion_id != pair[1].completion_id)
}

fn run_serial_ready_tasks<B: Backend>(
    server: &mut Server<B>,
    states: &mut [ServerBatchState<B>],
    ready: &[usize],
) -> io::Result<()> {
    for &index in ready {
        run_one_ready_task(server, &mut states[index])?;
    }
    Ok(())
}

fn audit_cancellation(
    auditing: bool,
    sampled: bool,
    cancellation: &Cancellation,
    stream: &OutputSink,
) -> bool {
    !(auditing && sampled) && (cancellation.is_cancelled() || stream.is_cancelled())
}

fn generation_cancelled(
    termination: GenerationTermination,
    auditing: bool,
    cancellation: &Cancellation,
    stream: &OutputSink,
) -> bool {
    termination == GenerationTermination::Cancelled
        || (auditing && (cancellation.is_cancelled() || stream.is_cancelled()))
}

fn batch_audit_members<B: Backend>(
    enabled: bool,
    states: &[ServerBatchState<B>],
    ready: &[usize],
) -> Vec<u32> {
    if !enabled {
        return Vec::new();
    }
    ready
        .iter()
        .map(|&index| {
            states[index]
                .task
                .as_ref()
                .expect("ready task")
                .choice_index as u32
        })
        .collect::<Vec<_>>()
}
