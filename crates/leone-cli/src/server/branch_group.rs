use super::*;

pub(super) struct BranchGroup<B: Backend> {
    choices: NonZeroUsize,
    checkpoint: Option<GenerationSession<B>>,
    children: Vec<ChoiceSlot<B>>,
    cancellations: Vec<Cancellation>,
    checkpoint_parent: bool,
    #[cfg(test)]
    pub(super) fail_prefill: bool,
}

// Running rows move into ServerBatchState without a second allocation.
#[allow(clippy::large_enum_variant)]
enum ChoiceSlot<B: Backend> {
    Running(ChatTask<B>),
    InFlight,
    Finished(ChoiceResult),
}

impl<B: Backend> ChoiceSlot<B> {
    fn take_task(&mut self) -> ChatTask<B> {
        let Self::Running(task) = std::mem::replace(self, Self::InFlight) else {
            unreachable!("selected live choice");
        };
        task
    }
}

struct ChoiceResult {
    value: Value,
    tokens: usize,
    session_id: String,
}

impl<B: Backend> BranchGroup<B> {
    pub(super) fn new(choices: NonZeroUsize) -> Self {
        Self {
            choices,
            checkpoint: None,
            children: Vec::new(),
            cancellations: (0..choices.get()).map(|_| Cancellation::new()).collect(),
            checkpoint_parent: false,
            #[cfg(test)]
            fail_prefill: false,
        }
    }

    fn binding(&self, parent: &ChatTask<B>, index: usize) -> leone_receipt::BranchGroupBinding {
        leone_receipt::BranchGroupBinding {
            group_id: parent.completion_id.clone(),
            parent_session: parent.session_id.clone(),
            choice: u32::try_from(index).expect("choice limit fits u32"),
            choices: u32::try_from(self.choices.get()).expect("choice limit fits u32"),
        }
    }

    fn cancel_choice(&mut self, index: usize) -> bool {
        let Some(cancellation) = self.cancellations.get(index) else {
            return false;
        };
        if matches!(self.children.get(index), Some(ChoiceSlot::Finished(_))) {
            return false;
        }
        cancellation.cancel();
        true
    }

    fn cancel_all(&self) {
        for cancellation in &self.cancellations {
            cancellation.cancel();
        }
    }

    fn discard_running_children(self, server: &mut Server<B>) {
        for child in self.children {
            if let ChoiceSlot::Running(mut task) = child {
                if let Err(error) =
                    server.discard_stored_session(&task.session_id, &mut task.stored)
                {
                    eprintln!(
                        "deadline choice session cleanup failed for {}: {error}",
                        task.session_id
                    );
                }
            }
        }
    }

    fn take_states(&mut self, budget: usize, mut dispatch: Dispatch) -> Vec<ServerBatchState<B>> {
        let mut live: Vec<_> = self
            .children
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| match slot {
                ChoiceSlot::Running(task) => Some((task.tokens.len(), i)),
                _ => None,
            })
            .collect();
        live.sort_unstable();
        dispatch.token_budget = 1;
        live.into_iter()
            .take(budget)
            .map(|(_, i)| ServerBatchState::new(dispatch, self.children[i].take_task()))
            .collect()
    }

    /// Advances the group's choices within one scheduler decode dispatch.
    ///
    /// Each dispatch runs at most `ceil(token_budget / decode_width)` steps.
    /// Each step runs `min(live choices, max_batch_size, token_budget - emitted)` rows.
    /// Choices with the fewest emitted tokens run first, with ties ordered by index.
    /// A step that neither emits a token nor finishes a choice ends the dispatch.
    fn step(
        &mut self,
        server: &mut Server<B>,
        parent: &ChatTask<B>,
        dispatch: Dispatch,
    ) -> Result<QuantumOutput, io::Error> {
        let mut emitted = Vec::new();
        let decode_width = group_decode_width(
            self.choices.get(),
            server.runtime.backend().max_batch_size(),
        )?;
        let steps = dispatch.token_budget.div_ceil(decode_width.get());
        for _ in 0..steps {
            if parent.stream.is_cancelled() {
                self.cancel_all();
            }
            self.finish_matching(server, parent, choice_ended);
            let available = (dispatch.token_budget as usize - emitted.len())
                .min(server.runtime.backend().max_batch_size().get());
            let mut states = self.take_states(available, dispatch);
            if states.is_empty() {
                break;
            }
            let before = emitted.len();
            let result = run_group_step(server, &mut states);
            self.restore_states(states, &mut emitted)?;
            result?;
            let finished = self.finish_matching(server, parent, choice_ended);
            if group_step_stalled(emitted.len() - before, finished) {
                break;
            }
        }
        self.finish_matching(server, parent, choice_ended);
        Ok(QuantumOutput::decode(
            emitted,
            self.children
                .iter()
                .all(|slot| matches!(slot, ChoiceSlot::Finished(_))),
            parent.stream.is_cancelled(),
        ))
    }

    fn restore_states(
        &mut self,
        states: Vec<ServerBatchState<B>>,
        emitted: &mut Vec<u32>,
    ) -> io::Result<()> {
        let mut result = Ok(());
        for mut state in states {
            let output = server_batch_output(&mut state);
            if let Some(mut child) = state.task {
                if output.as_ref().is_ok_and(|output| output.cancelled)
                    && !child.cancellation.is_cancelled()
                    && !child.stream.is_cancelled()
                {
                    child
                        .failure
                        .get_or_insert_with(|| "choice output delivery failed".into());
                }
                let index = child.choice_index;
                self.children[index] = ChoiceSlot::Running(child);
            }
            match output {
                Ok(output) => emitted.extend(output.tokens),
                Err(error) => result = Err(error),
            }
        }
        result
    }

    fn finish_matching(
        &mut self,
        server: &mut Server<B>,
        parent: &ChatTask<B>,
        should_finish: impl Fn(&ChatTask<B>) -> bool,
    ) -> usize {
        let mut finished = 0;
        for index in 0..self.children.len() {
            if matches!(&self.children[index], ChoiceSlot::Running(task) if should_finish(task)) {
                let task = self.children[index].take_task();
                let result = finish_group_choice(server, task, self.binding(parent, index));
                self.children[index] = ChoiceSlot::Finished(result);
                finished += 1;
            }
        }
        finished
    }
}

pub(super) fn group_output_budget(tokens: usize, choices: usize) -> Result<usize, io::Error> {
    tokens
        .checked_mul(choices)
        .ok_or_else(|| invalid_data("group output token limit overflowed"))
}

pub(super) fn validate_choices(
    request: &ChatRequest,
    limit: NonZeroUsize,
) -> Result<(), io::Error> {
    let n = request.n.unwrap_or(1);
    if n == 0 || n > limit.get() {
        return Err(invalid_data(format!(
            "n must be between 1 and {}",
            limit.get()
        )));
    }
    if n > 1 && request.leone_fork_session.is_some() {
        return Err(invalid_data("leone_fork_session requires n=1"));
    }
    Ok(())
}

pub(super) fn checkpoint_branch_parent<B: Backend>(
    server: &mut Server<B>,
    task: &mut ChatTask<B>,
) -> Result<(), RuntimeError> {
    let Some(group) = task.branches.as_mut() else {
        return Ok(());
    };
    if group.checkpoint_parent && group.checkpoint.is_none() && group.children.is_empty() {
        group.checkpoint = Some(
            server
                .runtime
                .fork_session(&task.stored.generation)
                .map_err(unchanged_runtime_error)?,
        );
    }
    #[cfg(test)]
    if group.fail_prefill {
        return Err(RuntimeError::token_callback(
            "injected group prefill failure",
        ));
    }
    Ok(())
}

pub(super) fn fork_branch_children<B: Backend>(
    server: &mut Server<B>,
    parent: &mut ChatTask<B>,
) -> Result<(), RuntimeError> {
    let Some(mut group) = parent.branches.take() else {
        return Ok(());
    };
    let result = group.fork_children(server, parent);
    parent.branches = Some(group);
    result
}

impl<B: Backend> BranchGroup<B> {
    fn fork_children(
        &mut self,
        server: &mut Server<B>,
        parent: &mut ChatTask<B>,
    ) -> Result<(), RuntimeError> {
        if !self.children.is_empty() {
            return Ok(());
        }
        parent.deadline_expired |= std::time::Instant::now() >= parent.deadline;
        if parent.cancellation.is_cancelled()
            || parent.stream.is_cancelled()
            || parent.deadline_expired
        {
            return Err(RuntimeError::token_callback("group cancelled before fork"));
        }
        let capacity =
            NonZeroUsize::new(parent.options.max_tokens).ok_or(RuntimeError::SizeOverflow)?;
        let children =
            server
                .runtime
                .fork_branches(&parent.stored.generation, self.choices, capacity)?;
        self.checkpoint = None;
        parent.remaining_tokens =
            group_output_budget(parent.options.max_tokens, self.choices.get())
                .map_err(|_| RuntimeError::SizeOverflow)?;
        self.children = children
            .into_iter()
            .enumerate()
            .map(|(index, generation)| {
                ChoiceSlot::Running(self.child_task(parent, index, generation))
            })
            .collect();
        Ok(())
    }

    fn child_task(
        &self,
        parent: &ChatTask<B>,
        index: usize,
        generation: GenerationSession<B>,
    ) -> ChatTask<B> {
        let mut request = parent.request.clone();
        request.n = Some(1);
        let mut options = parent.options.clone();
        options.seed = options.seed.wrapping_add(index as u64);
        let replay = generation.last_replay();
        let pending = PendingChat {
            plan: ChatPlan {
                request,
                stop_sequences: request_stop_sequences(&parent.request)
                    .expect("validated stop sequences"),
                prompt_tokens: parent.prompt_tokens.clone(),
                options,
                session_id: format!("{}-{index}", parent.completion_id),
                source: ChatPlanSource::Continue,
                prefix_reused_tokens: parent.prompt_tokens.len(),
                request_sha256: parent.request_sha256.clone(),
                created: parent.created,
                completion_id: parent.completion_id.clone(),
                cors_origin: parent.cors_origin.clone(),
            },
            stream: parent.stream.clone(),
            cancellation: self.cancellations[index].clone(),
            deadline: parent.deadline,
        };
        let mut child = chat_task(
            pending,
            StoredSession {
                generation,
                metadata_allocation: None,
                reference_lease: None,
                last_used: 0,
            },
        );
        child.audit = parent.audit.as_ref().map(|audit| audit.child(&child));
        child.choice_index = index;
        child.headers_written = true;
        child.request_replay = Some(replay);
        child.prefill = parent.prefill.clone();
        child
    }
}

pub(super) fn write_group_headers<B: Backend>(
    task: &mut ChatTask<B>,
    model_id: &str,
) -> io::Result<()> {
    task.stream.mark_streaming();
    write_stream_headers_origin(&mut task.stream, "", task.cors_origin.as_deref())?;
    task.headers_written = true;
    for index in 0..task.request.n.unwrap_or(1) {
        write_sse(
            &mut task.stream,
            &chunk(
                ChunkHeader {
                    id: &task.completion_id,
                    created: task.created,
                    model: model_id,
                },
                index,
                json!({"role":"assistant"}),
                Value::Null,
            ),
        )?;
    }
    Ok(())
}

fn choice_ended<B: Backend>(task: &ChatTask<B>) -> bool {
    task.remaining_tokens == 0
        || task.eos
        || task.stop.hit()
        || task.failure.is_some()
        || task.cancellation.is_cancelled()
        || task.stream.is_cancelled()
}

fn run_group_step<B: Backend>(
    server: &mut Server<B>,
    states: &mut [ServerBatchState<B>],
) -> io::Result<()> {
    mark_closed_decode_peers(states)?;
    run_unready_batch_tasks(server, states)?;
    run_ready_batch_tasks(server, states)
}

pub(super) fn step_branch_group<B: Backend>(
    server: &mut Server<B>,
    parent: &mut ChatTask<B>,
    budget: u32,
    request_id: RequestId,
) -> io::Result<QuantumOutput> {
    if let Err(error) =
        checkpoint_branch_parent(server, parent).and_then(|()| fork_branch_children(server, parent))
    {
        return Ok(quantum_error(parent, error));
    }
    if write_executor_headers(parent, &server.model_id).is_err() {
        return Ok(QuantumOutput::decode(Vec::new(), false, true));
    }
    let mut group = parent.branches.take().expect("group request");
    if parent.cancellation.is_cancelled() {
        group.cancel_all();
    }
    let result = group.step(
        server,
        parent,
        Dispatch {
            request_id,
            token_budget: budget,
            dispatch_ns: scheduler_now_ns(),
            kind: DispatchKind::Decode,
        },
    );
    parent.branches = Some(group);
    record_decode_telemetry(parent);
    if let Ok(output) = &result {
        parent.remaining_tokens = parent.remaining_tokens.saturating_sub(output.tokens.len());
    }
    result
}

pub(super) fn execute_group_batch<B: Backend>(
    executor: &mut ServerExecutor<B>,
    dispatches: &[Dispatch],
) -> io::Result<Vec<QuantumOutput>> {
    let mut ordinary = Vec::new();
    let mut outputs: Vec<Option<QuantumOutput>> = (0..dispatches.len()).map(|_| None).collect();
    let mut positions = Vec::new();
    for (index, dispatch) in dispatches.iter().enumerate() {
        if executor
            .tasks
            .get(&dispatch.request_id)
            .is_some_and(|task| task.branches.is_some())
        {
            outputs[index] = Some(executor.execute_dispatch(dispatch)?);
        } else {
            ordinary.push(*dispatch);
            positions.push(index);
        }
    }
    if !ordinary.is_empty() {
        for (index, output) in positions
            .into_iter()
            .zip(executor.execute_batch(&ordinary)?)
        {
            outputs[index] = Some(output);
        }
    }
    Ok(outputs
        .into_iter()
        .map(|output| output.expect("dispatch output"))
        .collect())
}

fn finish_group_choice<B: Backend>(
    server: &mut Server<B>,
    mut task: ChatTask<B>,
    binding: leone_receipt::BranchGroupBinding,
) -> ChoiceResult {
    if !task.stream.is_cancelled() {
        if let Err(error) = flush_task_pending(&mut task, &server.model_id) {
            task.failure = Some(error.to_string());
        }
    }
    let cancelled = task.cancellation.is_cancelled() || task.stream.is_cancelled();
    let generated = ChatGeneration::take_from(&mut task, cancelled);
    let mut context = ChatResponseContext {
        output: ChoiceOutput {
            index: task.choice_index,
            binding: Some(binding),
            error: task.failure,
        },
        request: &task.request,
        session_id: task.session_id,
        completion_id: task.completion_id,
        created: task.created,
        request_sha256: task.request_sha256,
        seed: task.options.seed,
        model_id: server.model_id.clone(),
        cors_origin: task.cors_origin,
    };
    let mut stored = Some(task.stored);
    let value = finish_choice_response(
        server,
        &mut task.stream,
        &context,
        &mut task.streamed,
        &mut stored,
        &generated,
    );
    let value = match value {
        Ok(value) => value,
        Err(error) => {
            eprintln!(
                "choice response finalization failed for {}: {error}",
                context.session_id
            );
            context.output.error = Some(error.to_string());
            if stored.is_none() {
                stored = server.sessions.remove(&context.session_id);
            }
            finish_failed_choice(
                server,
                &mut task.stream,
                &context,
                &mut task.streamed,
                &mut stored,
                &generated,
            )
        }
    };
    ChoiceResult {
        value,
        tokens: generated.tokens.len(),
        session_id: context.session_id,
    }
}

/// Finishes a branch group and writes its response before trimming resident sessions.
///
/// Retaining the children and the parent can push the resident count past `max_sessions`.
/// The response does not depend on the hibernation that follows, so it runs after the trailer.
pub(super) fn finish_branch_group<B: Backend>(
    server: &mut Server<B>,
    parent: ChatTask<B>,
    status: RequestStatus,
) -> Result<(), Box<dyn Error>> {
    let result = finish_branch_group_response(server, parent, status);
    #[cfg(test)]
    {
        server.test_group_trim_start = Some((server.sessions.len(), server.hibernated.len()));
    }
    let trimmed = server.trim_sessions_to_capacity();
    result?;
    trimmed.map_err(Into::into)
}

fn finish_branch_group_response<B: Backend>(
    server: &mut Server<B>,
    mut parent: ChatTask<B>,
    status: RequestStatus,
) -> Result<(), Box<dyn Error>> {
    let mut group = parent.branches.take().expect("group request");
    if group.children.is_empty() {
        return finish_unforked_group(server, parent, *group, status);
    }
    if status == RequestStatus::DeadlineExpired || parent.deadline_expired {
        group.cancel_all();
        group.discard_running_children(server);
        persist_group_parent(server, &mut parent)?;
        return write_group_error(parent, status);
    }
    if status != RequestStatus::Finished
        || parent.cancellation.is_cancelled()
        || parent.stream.is_cancelled()
    {
        group.cancel_all();
    }
    let writable = parent.stream.begin_terminal_response();
    group.finish_matching(server, &parent, |_| true);
    persist_group_parent(server, &mut parent)?;
    if !writable || parent.disconnected {
        return Ok(());
    }
    write_group_trailer(server, &mut parent, &group)
}

fn persist_group_parent<B: Backend>(
    server: &mut Server<B>,
    parent: &mut ChatTask<B>,
) -> Result<(), Box<dyn Error>> {
    let mut stored = Some(std::mem::replace(
        &mut parent.stored,
        empty_stored_session(),
    ));
    if let Err(error) = persist_session(
        server,
        &parent.session_id,
        &mut stored,
        false,
        SessionTrim::Deferred,
    ) {
        server.resolve_response_session_error(&parent.session_id, &mut stored, error.as_ref());
        return Err(error);
    }
    Ok(())
}

fn empty_stored_session<B: Backend>() -> StoredSession<B> {
    StoredSession {
        generation: GenerationSession::new(),
        metadata_allocation: None,
        reference_lease: None,
        last_used: 0,
    }
}

fn finish_unforked_group<B: Backend>(
    server: &mut Server<B>,
    mut parent: ChatTask<B>,
    mut group: BranchGroup<B>,
    status: RequestStatus,
) -> Result<(), Box<dyn Error>> {
    if let Some(checkpoint) = group.checkpoint.take() {
        parent.pending_prefill = None;
        parent.stored.generation = checkpoint;
    }
    if group.checkpoint_parent {
        if parent.failure.is_some() && !parent.deadline_expired {
            parent.failure_effect = Some(SessionFailureEffect::Unchanged);
            return server.finish_failed_task(parent);
        }
        let stored = std::mem::replace(&mut parent.stored, empty_stored_session());
        server.retain_failed_session(parent.session_id.clone(), stored)?;
        return write_group_error(parent, status);
    }
    server.finish_scheduled_chat(parent, status)
}

fn write_group_trailer<B: Backend>(
    server: &Server<B>,
    parent: &mut ChatTask<B>,
    group: &BranchGroup<B>,
) -> Result<(), Box<dyn Error>> {
    let results: Vec<_> = group
        .children
        .iter()
        .map(|slot| match slot {
            ChoiceSlot::Finished(result) => Ok(result),
            _ => Err(invalid_data("missing branch choice result")),
        })
        .collect::<io::Result<_>>()?;
    let completion_tokens: usize = results.iter().map(|result| result.tokens).sum();
    let binding = json!({
        "id": parent.completion_id,
        "parent": parent.session_id,
        "choices": results.iter().map(|result| &result.session_id).collect::<Vec<_>>()
    });
    let usage = usage_value(parent.prompt_tokens.len(), completion_tokens);
    let header = ChunkHeader {
        id: &parent.completion_id,
        created: parent.created,
        model: &server.model_id,
    };
    if parent.request.stream {
        return Ok(write_group_stream_trailer(
            &mut parent.stream,
            header,
            stream_usage_requested(&parent.request).then_some(usage),
            binding,
            &parent.telemetry,
        )?);
    }
    let choices: Vec<_> = results.iter().map(|result| &result.value).collect();
    let mut response = completion_value(header, &choices, usage, &parent.telemetry);
    response["leone_branch_group"] = binding;
    write_json_with_session_origin(
        &mut parent.stream,
        200,
        "",
        &response,
        parent.cors_origin.as_deref(),
    )?;
    Ok(())
}

fn write_group_stream_trailer(
    stream: &mut OutputSink,
    header: ChunkHeader<'_>,
    usage: Option<Value>,
    binding: Value,
    telemetry: &ChatTelemetry,
) -> io::Result<()> {
    if let Some(usage) = usage {
        write_sse(stream, &empty_chunk(header, usage))?;
    }
    let mut trailer = empty_chunk(header, Value::Null);
    trailer["leone_branch_group"] = binding;
    trailer["leone_telemetry"] = json!(telemetry);
    write_sse(stream, &trailer)?;
    finish_sse(stream)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CancelBody {
    choice: Option<usize>,
}

pub(super) fn handle_group_cancel<B: Backend>(
    service: &mut ChatService<B>,
    request: &HttpRequest,
    mut output: OutputSink,
    wire: &str,
    origin: Option<String>,
) -> Result<(), Box<dyn Error>> {
    let choice = match parse_cancel_choice(&request.body) {
        Ok(choice) => choice,
        Err(error) => {
            write_error_with_origin(&mut output, 400, &error.to_string(), origin)?;
            return Ok(());
        }
    };
    let Some(index) = choice else {
        return cancel_scheduled_request(service, output, wire, origin);
    };
    let active = service
        .executor()
        .request_id_by_wire(wire)
        .and_then(|id| service.executor_mut().tasks.get_mut(&id))
        .and_then(|task| task.branches.as_mut())
        .is_some_and(|group| group.cancel_choice(index));
    if !active {
        write_error_with_origin(&mut output, 404, "choice is not active", origin)?;
        return Ok(());
    }
    write_json_with_origin(
        &mut output,
        202,
        &json!({
            "request_id": wire,
            "choice": index,
            "status": "cancelled"
        }),
        origin.as_deref(),
    )?;
    Ok(())
}

pub(super) fn parse_cancel_choice(body: &[u8]) -> Result<Option<usize>, Box<dyn Error>> {
    if body.is_empty() {
        return Ok(None);
    }
    reject_duplicate_json_keys(body)?;
    Ok(serde_json::from_slice::<CancelBody>(body)?.choice)
}
pub(super) fn chat_task<B: Backend>(pending: PendingChat, stored: StoredSession<B>) -> ChatTask<B> {
    let checkpoint_parent =
        matches!(pending.plan.source, ChatPlanSource::Continue) && !stored.generation.is_empty();
    let mut branches = NonZeroUsize::new(pending.plan.request.n.unwrap_or(1))
        .filter(|n| n.get() > 1)
        .map(|n| Box::new(BranchGroup::new(n)));
    if let Some(group) = branches.as_mut() {
        group.checkpoint_parent = checkpoint_parent;
    }
    let ChatPlan {
        request,
        stop_sequences,
        prompt_tokens,
        options,
        session_id,
        source: _,
        prefix_reused_tokens,
        request_sha256,
        created,
        completion_id,
        cors_origin,
    } = pending.plan;
    let remaining_tokens = options.max_tokens;
    let output_context =
        leone::GenerationOutputContext::new(prompt_tokens.len(), options.output_constraint);
    ChatTask {
        audit: None,
        choice_index: 0,
        branches,
        request,
        transcript: prompt_tokens.clone(),
        prompt_tokens,
        options,
        output_context,
        pending_prefill: None,
        request_replay: None,
        planned_prefix_tokens: prefix_reused_tokens,
        remaining_tokens,
        session_id,
        stored,
        stream: pending.stream,
        cancellation: pending.cancellation,
        deadline: pending.deadline,
        deadline_expired: false,
        deadline_expired_at_ns: None,
        request_sha256,
        created,
        completion_id,
        cors_origin,
        streamed: Utf8Stream::default(),
        stop: StopMatcher::new(stop_sequences),
        tokens: Vec::with_capacity(remaining_tokens),
        token_boundaries_ns: Vec::with_capacity(remaining_tokens),
        eos: false,
        disconnected: false,
        disconnected_at_ns: None,
        failure: None,
        failure_effect: None,
        client_cancelled: false,
        client_cancelled_at_ns: None,
        headers_written: false,
        prefill: ResponsePrefillRecord::default(),
        prefill_processed: 0,
        telemetry: ChatTelemetry::default(),
    }
}

fn write_group_error<B: Backend>(
    mut parent: ChatTask<B>,
    status: RequestStatus,
) -> Result<(), Box<dyn Error>> {
    if parent.disconnected {
        return Ok(());
    }
    if parent.cancelled_before_prefill_commit(status) {
        return parent.write_prefill_cancellation().map_err(Into::into);
    }
    if !parent.stream.begin_terminal_response() {
        return Ok(());
    }
    let (code, message) = if status == RequestStatus::DeadlineExpired || parent.deadline_expired {
        (408, "the request deadline expired")
    } else {
        (500, "the request has no committed prefill record")
    };
    write_stream_error(
        &mut parent.stream,
        parent.headers_written,
        code,
        message,
        parent.cors_origin,
    )?;
    Ok(())
}

pub(super) fn scheduler_token_limits<B: Backend>(
    server: &Server<B>,
) -> Result<(u64, u64), io::Error> {
    Ok((
        host_u64(server.context_limit)?,
        host_u64(group_output_budget(
            server.context_limit,
            server.max_choices.get(),
        )?)?,
    ))
}

#[cfg(test)]
impl<B: Backend> BranchGroup<B> {
    pub(super) fn restore_with_missing_row(&mut self, request_id: RequestId) -> io::Result<()> {
        let dispatch = Dispatch {
            request_id,
            token_budget: 1,
            dispatch_ns: scheduler_now_ns(),
            kind: DispatchKind::Decode,
        };
        let mut states = self.take_states(self.choices.get(), dispatch);
        states.reverse();
        let missing = states[1].task.take().unwrap();
        let result = self.restore_states(states, &mut Vec::new());
        let index = missing.choice_index;
        self.children[index] = ChoiceSlot::Running(missing);
        result
    }

    pub(super) fn fail_choice(&mut self, index: usize) {
        let ChoiceSlot::Running(task) = &mut self.children[index] else {
            panic!("choice is finished");
        };
        task.failure = Some("injected choice failure".into());
    }
}

impl<B: Backend> ChatTask<B> {
    pub(super) fn active_session(&self, session_id: &str) -> Option<&Self> {
        if self.session_id == session_id {
            return Some(self);
        }
        self.branches
            .as_ref()?
            .children
            .iter()
            .find_map(|slot| match slot {
                ChoiceSlot::Running(child) if child.session_id == session_id => Some(child),
                _ => None,
            })
    }
}

pub(super) fn group_step_stalled(emitted: usize, finished: usize) -> bool {
    emitted == 0 && finished == 0
}
