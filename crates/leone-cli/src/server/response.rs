use super::*;
use crate::sessions::reuse_class_name;

/// Signs response receipts with one Ed25519 key and writes them under one directory.
pub(super) struct ReceiptSigner {
    directory: PathBuf,
    key: SigningKey,
}

impl ReceiptSigner {
    pub(super) fn new(directory: PathBuf, key: SigningKey) -> Self {
        Self { directory, key }
    }

    /// Loads the key named by `config`, creating it when the file is absent.
    pub(super) fn load(config: &ReceiptConfig) -> io::Result<Self> {
        Ok(Self::new(
            config.directory.clone(),
            load_or_create_key(&config.signing_key)?,
        ))
    }

    pub(super) fn directory(&self) -> &Path {
        &self.directory
    }

    pub(super) fn sign(&self, claim: ResponseClaim) -> leone_receipt::Result<ResponseReceipt> {
        ResponseReceipt::sign(claim, &self.key)
    }

    /// Checks that this signer's key produced `receipt`.
    pub(super) fn verify(&self, receipt: &ResponseReceipt) -> leone_receipt::Result<()> {
        receipt.verify_with_public_key(self.key.verifying_key().as_bytes())
    }
}

pub(super) struct ChatGeneration {
    pub(super) audit: Option<ChoiceAudit>,
    pub(super) prompt_tokens: Vec<u32>,
    pub(super) tokens: Vec<u32>,
    pub(super) request_replay: Option<leone::SessionReplay>,
    pub(super) cancelled: bool,
    pub(super) stop: Option<ChatStop>,
    pub(super) eos: bool,
    pub(super) prefill: ResponsePrefillRecord,
    pub(super) telemetry: ChatTelemetry,
}

#[derive(Debug, Default, Serialize)]
pub(super) struct ChatTelemetry {
    pub(super) prefill_chunks: u64,
    pub(super) prefill_tokens: u64,
    pub(super) decode_quanta: u64,
    pub(super) phase_trace: Vec<DispatchKind>,
}

impl ChatGeneration {
    pub(super) fn take_from<B: Backend>(task: &mut ChatTask<B>, cancelled: bool) -> Self {
        Self {
            audit: task.audit.take(),
            prompt_tokens: std::mem::take(&mut task.prompt_tokens),
            tokens: std::mem::take(&mut task.tokens),
            request_replay: task.request_replay.take(),
            cancelled,
            stop: task.stop.reason(),
            eos: task.eos,
            prefill: std::mem::take(&mut task.prefill),
            telemetry: std::mem::take(&mut task.telemetry),
        }
    }
}

pub(super) struct ChatResponseDetails {
    pub(super) decoded_content: Option<String>,
    pub(super) generated_tool_calls: Option<Vec<GeneratedToolCall>>,
    pub(super) finish_reason: String,
    pub(super) speculation_disabled_reason: Option<SpeculationDisabledReason>,
}

#[derive(Debug)]
pub(super) struct InvalidGeneratedResponse(String);

impl std::fmt::Display for InvalidGeneratedResponse {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl Error for InvalidGeneratedResponse {}

pub(super) struct ChatStreamContext<'a> {
    pub(super) choice_index: usize,
    pub(super) stream_mode: bool,
    pub(super) tool_mode: bool,
    pub(super) tool_header_token: Option<u32>,
    pub(super) streamed: &'a mut Utf8Stream,
    pub(super) stop: &'a mut StopMatcher,
    pub(super) stream: &'a mut OutputSink,
    pub(super) token_boundaries_ns: &'a mut Vec<u64>,
    pub(super) token_boundary_ns: Option<u64>,
    pub(super) model_id: &'a str,
    pub(super) completion_id: &'a str,
    pub(super) created: u64,
    pub(super) disconnected: &'a mut bool,
    pub(super) disconnected_at_ns: &'a mut Option<u64>,
}

pub(super) struct ResponseWriter<'a, W: ?Sized> {
    stream: &'a mut W,
    started: &'a mut bool,
}

impl<'a, W: Write + ?Sized> ResponseWriter<'a, W> {
    pub(super) fn new(stream: &'a mut W, started: &'a mut bool) -> Self {
        Self { stream, started }
    }
}

impl<W: Write + ?Sized> Write for ResponseWriter<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let result = self.stream.write(bytes);
        if result.as_ref().is_ok_and(|written| *written > 0) {
            *self.started = true;
        }
        result
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

pub(super) struct ChatResponseContext<'a> {
    pub(super) output: ChoiceOutput,
    pub(super) request: &'a ChatRequest,
    pub(super) session_id: String,
    pub(super) completion_id: String,
    pub(super) created: u64,
    pub(super) request_sha256: String,
    pub(super) seed: u64,
    pub(super) model_id: String,
    pub(super) cors_origin: Option<String>,
}

impl ChatResponseContext<'_> {
    fn header(&self) -> ChunkHeader<'_> {
        ChunkHeader {
            id: &self.completion_id,
            created: self.created,
            model: &self.model_id,
        }
    }

    fn chunk(&self, delta: Value, finish_reason: Value) -> Value {
        chunk(self.header(), self.output.index, delta, finish_reason)
    }
}

pub(super) fn write_chat_headers_io<W: Write + ?Sized>(
    stream: &mut W,
    session_id: &str,
    completion_id: &str,
    created: u64,
    model_id: &str,
    origin: Option<&str>,
) -> io::Result<()> {
    write_stream_headers_origin(stream, session_id, origin)?;
    write_sse(
        stream,
        &chunk(
            ChunkHeader {
                id: completion_id,
                created,
                model: model_id,
            },
            0,
            json!({"role": "assistant"}),
            Value::Null,
        ),
    )?;
    Ok(())
}

pub(super) fn finish_choice_response<B: Backend, W: Write + ?Sized>(
    server: &mut Server<B>,
    stream: &mut W,
    context: &ChatResponseContext<'_>,
    streamed: &mut Utf8Stream,
    stored: &mut Option<StoredSession<B>>,
    generated: &ChatGeneration,
) -> Result<Value, Box<dyn Error>> {
    let (details, receipt) = prepare_choice_receipt(server, context, generated)?;
    #[cfg(test)]
    if let Some(delay) = server.test_finalize_delay {
        thread::sleep(delay);
    }
    persist_session(
        server,
        &context.session_id,
        stored,
        generated.cancelled || context.output.error.is_some(),
        if context.output.is_group() {
            SessionTrim::Deferred
        } else {
            SessionTrim::Now
        },
    )?;
    deliver_choice_response(
        server,
        stream,
        context,
        streamed,
        generated,
        &details,
        receipt.as_ref(),
    )
}

/// Validates the choice and signs its receipt when receipts are enabled.
fn prepare_choice_receipt<B: Backend>(
    server: &Server<B>,
    context: &ChatResponseContext<'_>,
    generated: &ChatGeneration,
) -> Result<(ChatResponseDetails, Option<ResponseReceipt>), Box<dyn Error>> {
    let details = choice_response_details(server, context, generated)?;
    let replay = generated
        .request_replay
        .ok_or_else(|| invalid_data("the request has no committed prefill record"))?;
    let Some(signer) = server.receipt_signer.as_ref() else {
        return Ok((details, None));
    };
    let session = response_session_record(
        &context.session_id,
        reuse_class_name(replay.reuse_class),
        replay.cached_tokens,
        replay.reused_tokens,
        replay.replayed_tokens,
        replay.computed_tokens,
    )?;
    let receipt = sign_chat_receipt(server, signer, context, generated, &details, session)?;
    Ok((details, Some(receipt)))
}

pub(super) fn write_choice_response<W: Write + ?Sized>(
    stream: &mut W,
    context: &ChatResponseContext<'_>,
    streamed: &mut Utf8Stream,
    generated: &ChatGeneration,
    details: &ChatResponseDetails,
    receipt: Option<&ResponseReceipt>,
) -> Result<Value, Box<dyn Error>> {
    if context.request.stream {
        write_stream_choice_response(stream, context, streamed, generated, details, receipt)?;
        if !context.output.is_group() {
            finish_sse(stream)?;
        }
    } else if context.output.is_group() {
        return Ok(response_choice(context, details, receipt));
    } else {
        write_nonstream_chat_response(stream, context, generated, details, receipt)?;
    }
    Ok(Value::Null)
}

fn deliver_choice_response<B: Backend, W: Write + ?Sized>(
    server: &mut Server<B>,
    stream: &mut W,
    context: &ChatResponseContext<'_>,
    streamed: &mut Utf8Stream,
    generated: &ChatGeneration,
    details: &ChatResponseDetails,
    receipt: Option<&ResponseReceipt>,
) -> Result<Value, Box<dyn Error>> {
    store_choice_receipt(server, context, receipt, generated)?;
    write_choice_response(stream, context, streamed, generated, details, receipt)
}

fn chat_response_details<B: Backend>(
    server: &Server<B>,
    request: &ChatRequest,
    generated: &ChatGeneration,
) -> Result<ChatResponseDetails, Box<dyn Error>> {
    let decoded_content = decoded_chat_content(server, request, generated)?;
    let generated_tool_calls = decoded_content
        .as_deref()
        .map(|content| {
            parse_model_tool_calls(
                server.runtime.model().config().architecture,
                content,
                request,
            )
        })
        .transpose()
        .map_err(|error| Box::new(InvalidGeneratedResponse(error.to_string())) as Box<dyn Error>)?
        .flatten();
    validate_generated_tool_choice(request.tool_choice.as_ref(), generated_tool_calls.is_some())
        .map_err(|error| Box::new(InvalidGeneratedResponse(error.to_string())) as Box<dyn Error>)?;
    let finish_reason = chat_finish_reason(generated, generated_tool_calls.is_some());
    Ok(ChatResponseDetails {
        decoded_content,
        generated_tool_calls,
        finish_reason: finish_reason.to_owned(),
        speculation_disabled_reason: chat_speculation_notice(server, request)?,
    })
}

pub(super) fn parse_model_tool_calls(
    architecture: leone::ModelArchitecture,
    content: &str,
    request: &ChatRequest,
) -> Result<Option<Vec<GeneratedToolCall>>, io::Error> {
    if architecture == leone::ModelArchitecture::Qwen35 {
        qwen35_chat::parse_generated_tool_calls(
            content,
            request.tools.as_deref(),
            request.tool_choice.as_ref(),
        )
    } else {
        parse_generated_tool_calls(
            content,
            request.tools.as_deref(),
            request.tool_choice.as_ref(),
        )
    }
}

fn decoded_chat_content<B: Backend>(
    server: &Server<B>,
    request: &ChatRequest,
    generated: &ChatGeneration,
) -> Result<Option<String>, Box<dyn Error>> {
    if request.stream && request.tools.is_none() {
        return Ok(None);
    }
    let mut bytes = server
        .runtime
        .model()
        .tokenizer()
        .decode_bytes(generated_content_tokens(generated))?;
    if let Some(ChatStop::Sequence { hidden_bytes }) = generated.stop {
        let end = bytes
            .len()
            .checked_sub(hidden_bytes)
            .ok_or_else(|| invalid_data("stop sequence exceeds generated content"))?;
        bytes.truncate(end);
    }
    Ok(Some(decode_utf8_lossy(bytes)))
}

pub(super) fn decode_utf8_lossy(bytes: Vec<u8>) -> String {
    String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

pub(super) fn generated_content_tokens(generated: &ChatGeneration) -> &[u32] {
    if generated.stop == Some(ChatStop::ToolHeader) {
        generated
            .tokens
            .get(..generated.tokens.len().saturating_sub(1))
            .unwrap_or(&[])
    } else {
        &generated.tokens
    }
}

pub(super) fn chat_finish_reason(generated: &ChatGeneration, has_tool_calls: bool) -> &'static str {
    if generated.stop.is_some() || generated.eos {
        return if has_tool_calls { "tool_calls" } else { "stop" };
    }
    if generated.cancelled {
        return "cancelled";
    }
    if has_tool_calls {
        "tool_calls"
    } else {
        "length"
    }
}

fn response_session_record(
    session_id: &str,
    reuse_class: &str,
    cached_tokens: usize,
    reused_tokens: usize,
    replayed_tokens: usize,
    computed_tokens: usize,
) -> Result<SessionReplayRecord, Box<dyn Error>> {
    Ok(SessionReplayRecord {
        session_id: session_id.to_owned(),
        reuse_class: reuse_class.to_owned(),
        cached_tokens: host_u64(cached_tokens)?,
        reused_tokens: host_u64(reused_tokens)?,
        replayed_tokens: host_u64(replayed_tokens)?,
        computed_tokens: host_u64(computed_tokens)?,
    })
}

fn sign_chat_receipt<B: Backend>(
    server: &Server<B>,
    signer: &ReceiptSigner,
    context: &ChatResponseContext<'_>,
    generated: &ChatGeneration,
    details: &ChatResponseDetails,
    session: SessionReplayRecord,
) -> Result<ResponseReceipt, Box<dyn Error>> {
    let response_tokens_sha256 = token_stream_sha256(&generated.tokens);
    let mut transcript = generated.prompt_tokens.clone();
    transcript.extend_from_slice(&generated.tokens);
    let schema_version = leone_receipt::response_schema_version(
        std::num::NonZeroU32::new(
            context
                .output
                .binding
                .as_ref()
                .map_or(1, |binding| binding.choices),
        )
        .expect("nonzero choices"),
        generated.audit.is_some(),
    );
    Ok(signer.sign(ResponseClaim {
        schema_version,
        sampler_definition: (schema_version == leone_receipt::RESPONSE_SCHEMA_V2)
            .then(|| leone_receipt::SAMPLER_DEFINITION.to_owned()),
        prefill: (schema_version == leone_receipt::RESPONSE_SCHEMA_V2)
            .then(|| generated.prefill.clone()),
        receipt_id: Uuid::new_v4(),
        created_utc: Timestamp::now(),
        engine_version: env!("CARGO_PKG_VERSION").to_owned(),
        model_sha256: server.bound_model_sha256()?.to_owned(),
        request_sha256: context.request_sha256.clone(),
        prompt_tokens_sha256: token_stream_sha256(&generated.prompt_tokens),
        response_tokens_sha256,
        transcript_sha256: token_stream_sha256(&transcript),
        seed: context.seed,
        prompt_tokens: host_u64(generated.prompt_tokens.len())?,
        generated_tokens: host_u64(generated.tokens.len())?,
        finish_reason: details.finish_reason.clone(),
        cancelled: generated.cancelled,
        session,
        branch_group: context.output.binding.clone(),
        audit: generated
            .audit
            .as_ref()
            .map(|audit| audit.binding(transcript.len()))
            .transpose()?,
    })?)
}

/// Whether retaining a session hibernates surplus sessions in the same call.
#[derive(Clone, Copy)]
pub(super) enum SessionTrim {
    Now,
    /// The caller trims after it writes its response.
    Deferred,
}

pub(super) fn persist_chat_session<B: Backend>(
    server: &mut Server<B>,
    session_id: &str,
    stored: &mut Option<StoredSession<B>>,
    cancelled: bool,
) -> Result<(), Box<dyn Error>> {
    persist_session(server, session_id, stored, cancelled, SessionTrim::Now)
}

pub(super) fn persist_session<B: Backend>(
    server: &mut Server<B>,
    session_id: &str,
    stored: &mut Option<StoredSession<B>>,
    cancelled: bool,
    trim: SessionTrim,
) -> Result<(), Box<dyn Error>> {
    if cancelled {
        return server.discard_stored_session(
            session_id,
            stored.as_mut().expect("response session is present"),
        );
    }
    server.clock = server.clock.saturating_add(1);
    let stored_session = stored.as_mut().expect("response session is present");
    stored_session.last_used = server.clock;
    if let Err(error) = persist_session_archive(server, session_id, stored_session) {
        return Err(
            unchanged_runtime_error(RuntimeError::Backend(BackendError::operation(
                "persist session archive",
                error,
            )))
            .into(),
        );
    }
    if server.session_store.is_some() {
        if let Some(mut lease) = stored_session.reference_lease.take() {
            if let Err(error) = lease.retire() {
                let mut reference_lease = Some(lease);
                if let Err(retain_error) =
                    server.retain_reference_recovery(session_id, &mut reference_lease)
                {
                    stored_session.reference_lease = reference_lease;
                    server.sessions.insert(
                        session_id.to_owned(),
                        stored.take().expect("response session is present"),
                    );
                    return Err(retain_error);
                }
                server.sessions.insert(
                    session_id.to_owned(),
                    stored.take().expect("response session is present"),
                );
                return Err(session_persistence_error(
                    SessionFailureEffect::Unchanged,
                    "retire superseded persisted session reference",
                    error,
                )
                .into());
            }
        }
    }
    let session = stored.take().expect("response session is present");
    match trim {
        SessionTrim::Now => server.insert_session(session_id.to_owned(), session),
        SessionTrim::Deferred => server.insert_session_untrimmed(session_id.to_owned(), session),
    }
    .map_err(|error| -> Box<dyn Error> { invalid_data(error.to_string()).into() })
}

fn persist_session_archive<B: Backend>(
    server: &mut Server<B>,
    session_id: &str,
    stored: &StoredSession<B>,
) -> Result<(), Box<dyn Error>> {
    let Some(store) = server.session_store.as_ref() else {
        return Ok(());
    };
    let metadata_allocation = reserve_session_archive_metadata(server, session_id)?;
    let persist_allocation = reserve_session_archive_storage(server, stored)?;
    let archive = store.persist(
        session_id,
        server.bound_model_sha256()?,
        stored.generation.checkpoint(),
        stored.last_used,
    )?;
    drop(persist_allocation);
    server.cache_persisted_archive_with_allocation(
        session_id.to_owned(),
        archive,
        metadata_allocation,
    )?;
    Ok(())
}

fn reserve_session_archive_metadata<B: Backend>(
    server: &Server<B>,
    session_id: &str,
) -> Result<MemoryAllocation, Box<dyn Error>> {
    server
        .memory
        .reserve_host(stored_archive_metadata_bound_for_id(session_id)?)?
        .commit()
        .map_err(|error| {
            unchanged_runtime_error(RuntimeError::Backend(BackendError::Memory(error))).into()
        })
}

fn reserve_session_archive_storage<B: Backend>(
    server: &Server<B>,
    stored: &StoredSession<B>,
) -> Result<MemoryAllocation, Box<dyn Error>> {
    server
        .memory
        .reserve_host(session_archive_persist_bound(
            stored.generation.evaluated_tokens().len(),
        )?)?
        .commit()
        .map_err(|error| {
            unchanged_runtime_error(RuntimeError::Backend(BackendError::Memory(error))).into()
        })
}

pub(super) fn write_stream_pending<W: Write + ?Sized>(
    stream: &mut W,
    context: &ChatResponseContext<'_>,
    streamed: &mut Utf8Stream,
) -> Result<(), Box<dyn Error>> {
    for content in streamed.finish() {
        write_sse(
            stream,
            &context.chunk(json!({"content": content}), Value::Null),
        )?;
    }
    Ok(())
}

fn write_stream_tool_payload<W: Write + ?Sized>(
    stream: &mut W,
    context: &ChatResponseContext<'_>,
    details: &ChatResponseDetails,
) -> Result<(), Box<dyn Error>> {
    if let Some(tool_calls) = details.generated_tool_calls.as_ref() {
        for (index, tool_call) in tool_calls.iter().enumerate() {
            write_sse(stream, &tool_call_chunk(context, index, tool_call))?;
        }
        return Ok(());
    }
    write_stream_tool_fallback(stream, context, details)
}

fn write_stream_terminal<W: Write + ?Sized>(
    stream: &mut W,
    context: &ChatResponseContext<'_>,
    generated: &ChatGeneration,
    details: &ChatResponseDetails,
    receipt: Option<&ResponseReceipt>,
) -> Result<(), Box<dyn Error>> {
    let mut response = context.chunk(json!({}), json!(details.finish_reason));
    response["leone_telemetry"] = json!(generated.telemetry);
    append_receipt(&mut response, receipt);
    if context.output.is_group() {
        response["leone_session"] = json!(context.session_id);
        append_choice_error(&mut response, &context.output);
    }
    append_speculation_notice(&mut response, details.speculation_disabled_reason);
    write_sse(stream, &response)?;
    if !context.output.is_group() && stream_usage_requested(context.request) {
        write_sse(
            stream,
            &empty_chunk(
                context.header(),
                usage_value(generated.prompt_tokens.len(), generated.tokens.len()),
            ),
        )?;
    }
    Ok(())
}

pub(super) fn stream_usage_requested(request: &ChatRequest) -> bool {
    request
        .stream_options
        .as_ref()
        .and_then(|options| options.include_usage)
        .unwrap_or(false)
}

pub(super) fn usage_value(prompt_tokens: usize, completion_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens
    })
}

pub(super) fn completion_value(
    header: ChunkHeader<'_>,
    choices: &[impl Serialize],
    usage: Value,
    telemetry: &ChatTelemetry,
) -> Value {
    json!({
        "id": header.id,
        "object": "chat.completion",
        "created": header.created,
        "model": header.model,
        "choices": choices,
        "usage": usage,
        "leone_telemetry": telemetry,
    })
}

fn write_stream_tool_fallback<W: Write + ?Sized>(
    stream: &mut W,
    context: &ChatResponseContext<'_>,
    details: &ChatResponseDetails,
) -> Result<(), Box<dyn Error>> {
    if !effective_tool_mode(context.request) {
        return Ok(());
    }
    let Some(content) = details.decoded_content.as_deref() else {
        return Ok(());
    };
    if content.is_empty() {
        return Ok(());
    }
    write_sse(
        stream,
        &context.chunk(json!({"content": content}), Value::Null),
    )?;
    Ok(())
}

fn write_nonstream_chat_response<W: Write + ?Sized>(
    stream: &mut W,
    context: &ChatResponseContext<'_>,
    generated: &ChatGeneration,
    details: &ChatResponseDetails,
    receipt: Option<&ResponseReceipt>,
) -> Result<(), Box<dyn Error>> {
    let mut response = completion_value(
        context.header(),
        &[response_choice(context, details, receipt)],
        usage_value(generated.prompt_tokens.len(), generated.tokens.len()),
        &generated.telemetry,
    );
    append_receipt(&mut response, receipt);
    append_speculation_notice(&mut response, details.speculation_disabled_reason);
    Ok(write_json_with_session_origin(
        stream,
        200,
        &context.session_id,
        &response,
        context.cors_origin.as_deref(),
    )?)
}

/// Adds `leone_receipt` when receipts are enabled; otherwise the field is absent.
fn append_receipt(response: &mut Value, receipt: Option<&ResponseReceipt>) {
    if let Some(receipt) = receipt {
        response["leone_receipt"] = json!(receipt);
    }
}

pub(super) fn append_speculation_notice(
    response: &mut Value,
    reason: Option<SpeculationDisabledReason>,
) {
    if let Some(reason) = reason {
        response["leone_speculation"] = json!({"disabled_reason": reason});
    }
}

pub(super) fn tool_call_chunk(
    context: &ChatResponseContext<'_>,
    index: usize,
    tool_call: &GeneratedToolCall,
) -> Value {
    context.chunk(
        json!({"tool_calls": [{
            "index": index,
            "id": tool_call.id,
            "type": tool_call.kind,
            "function": tool_call.function
        }]}),
        Value::Null,
    )
}

#[derive(Default)]
pub(super) struct ChoiceOutput {
    pub(super) index: usize,
    pub(super) binding: Option<leone_receipt::BranchGroupBinding>,
    pub(super) error: Option<String>,
}

impl ChoiceOutput {
    pub(super) fn is_group(&self) -> bool {
        self.binding.is_some()
    }
}

fn choice_response_details<B: Backend>(
    server: &Server<B>,
    context: &ChatResponseContext<'_>,
    generated: &ChatGeneration,
) -> Result<ChatResponseDetails, Box<dyn Error>> {
    if context.output.error.is_some() {
        return Ok(ChatResponseDetails {
            decoded_content: None,
            generated_tool_calls: None,
            finish_reason: "error".into(),
            speculation_disabled_reason: None,
        });
    }
    if context.output.is_group() && generated.cancelled {
        return Ok(ChatResponseDetails {
            decoded_content: decoded_chat_content(server, context.request, generated)?,
            generated_tool_calls: None,
            finish_reason: "cancelled".into(),
            speculation_disabled_reason: chat_speculation_notice(server, context.request)?,
        });
    }
    chat_response_details(server, context.request, generated)
}

fn append_choice_error(value: &mut Value, output: &ChoiceOutput) {
    if let Some(message) = &output.error {
        value["error"] = json!({"message": message, "type": "server_error"});
    }
}

fn response_choice(
    context: &ChatResponseContext<'_>,
    details: &ChatResponseDetails,
    receipt: Option<&ResponseReceipt>,
) -> Value {
    let message = match details.generated_tool_calls.as_ref() {
        Some(tool_calls) => json!({
            "role": "assistant",
            "content": null,
            "tool_calls": tool_calls
        }),
        None if context.output.error.is_some() => json!({
            "role": "assistant",
            "content": null
        }),
        None => json!({
            "role": "assistant",
            "content": details
                .decoded_content
                .as_ref()
                .expect("non-streaming content is decoded")
        }),
    };

    let mut choice = json!({
        "index": context.output.index,
        "message": message,
        "finish_reason": details.finish_reason
    });
    if context.output.is_group() {
        choice["leone_session"] = json!(context.session_id);
        append_receipt(&mut choice, receipt);
        append_choice_error(&mut choice, &context.output);
    }
    choice
}

fn write_stream_choice_response<W: Write + ?Sized>(
    stream: &mut W,
    context: &ChatResponseContext<'_>,
    streamed: &mut Utf8Stream,
    generated: &ChatGeneration,
    details: &ChatResponseDetails,
    receipt: Option<&ResponseReceipt>,
) -> Result<(), Box<dyn Error>> {
    write_stream_pending(stream, context, streamed)?;
    write_stream_tool_payload(stream, context, details)?;
    write_stream_terminal(stream, context, generated, details, receipt)
}

pub(super) fn finish_failed_choice<B: Backend, W: Write + ?Sized>(
    server: &mut Server<B>,
    stream: &mut W,
    context: &ChatResponseContext<'_>,
    streamed: &mut Utf8Stream,
    stored: &mut Option<StoredSession<B>>,
    generated: &ChatGeneration,
) -> Value {
    if let Some(stored) = stored.as_mut() {
        if let Err(error) = server.discard_stored_session(&context.session_id, stored) {
            eprintln!(
                "failed choice session cleanup for {}: {error}",
                context.session_id
            );
        }
    } else {
        discard_response_session(server, &context.session_id);
    }
    match finish_choice_without_session(server, stream, context, streamed, generated) {
        Ok(value) => value,
        Err(error) => {
            eprintln!(
                "failed choice response finalization for {}: {error}",
                context.session_id
            );
            failed_choice_value(context)
        }
    }
}

fn finish_choice_without_session<B: Backend, W: Write + ?Sized>(
    server: &mut Server<B>,
    stream: &mut W,
    context: &ChatResponseContext<'_>,
    streamed: &mut Utf8Stream,
    generated: &ChatGeneration,
) -> Result<Value, Box<dyn Error>> {
    let (details, receipt) = prepare_choice_receipt(server, context, generated)?;
    deliver_choice_response(
        server,
        stream,
        context,
        streamed,
        generated,
        &details,
        receipt.as_ref(),
    )
}

fn failed_choice_value(context: &ChatResponseContext<'_>) -> Value {
    if context.request.stream {
        return Value::Null;
    }
    json!({
        "index": context.output.index,
        "message": {"role": "assistant", "content": null},
        "finish_reason": "error",
        "leone_session": context.session_id,
        "error": {
            "message": context.output.error,
            "type": "server_error"
        }
    })
}

fn store_choice_receipt<B: Backend>(
    server: &mut Server<B>,
    context: &ChatResponseContext<'_>,
    receipt: Option<&ResponseReceipt>,
    generated: &ChatGeneration,
) -> Result<(), Box<dyn Error>> {
    let (Some(signer), Some(receipt)) = (server.receipt_signer.as_ref(), receipt) else {
        return Ok(());
    };
    let directory = signer.directory();
    let result = write_response_receipt(directory, receipt).and_then(|_| {
        generated
            .audit
            .as_ref()
            .map_or(Ok(()), |audit| audit.write(directory, receipt, generated))
    });
    if let Err(error) = result {
        discard_response_session(server, &context.session_id);
        if !context.output.is_group() || context.output.error.is_none() {
            return Err(error.into());
        }
        eprintln!("failed choice receipt persistence: {error}");
    }
    Ok(())
}

#[cfg(test)]
mod receipt_field_tests {
    use super::*;

    fn request(stream: bool) -> ChatRequest {
        serde_json::from_value(json!({
            "model": "leone",
            "messages": [{"role": "user", "content": "Call weather"}],
            "stream": stream,
            "tools": [{"type": "function", "function": {"name": "weather"}}]
        }))
        .expect("tool request")
    }

    fn output(group: bool, error: bool) -> ChoiceOutput {
        ChoiceOutput {
            index: usize::from(group),
            binding: group.then(|| leone_receipt::BranchGroupBinding {
                group_id: "chatcmpl-receipt".into(),
                parent_session: "parent".into(),
                choice: 1,
                choices: 2,
            }),
            error: error.then(|| "choice failed".to_owned()),
        }
    }

    fn generation() -> ChatGeneration {
        ChatGeneration {
            audit: None,
            prompt_tokens: vec![1],
            tokens: vec![2],
            request_replay: None,
            cancelled: false,
            stop: None,
            eos: true,
            prefill: Default::default(),
            telemetry: ChatTelemetry {
                prefill_chunks: 0,
                prefill_tokens: 0,
                decode_quanta: 1,
                phase_trace: vec![DispatchKind::Decode],
            },
        }
    }

    fn details(tool_call: bool) -> ChatResponseDetails {
        ChatResponseDetails {
            decoded_content: Some("answer".to_owned()),
            generated_tool_calls: tool_call.then(|| {
                vec![GeneratedToolCall {
                    id: "call_test".to_owned(),
                    kind: "function",
                    function: GeneratedToolCallFunction {
                        name: "weather".to_owned(),
                        arguments: "{}".to_owned(),
                    },
                }]
            }),
            finish_reason: if tool_call { "tool_calls" } else { "stop" }.to_owned(),
            speculation_disabled_reason: None,
        }
    }

    fn receipt() -> ResponseReceipt {
        let signer = ReceiptSigner::new(PathBuf::new(), SigningKey::from_bytes(&[7; 32]));
        signer
            .sign(ResponseClaim {
                schema_version: RESPONSE_SCHEMA_V1,
                receipt_id: Uuid::new_v4(),
                created_utc: Timestamp::now(),
                engine_version: "test".to_owned(),
                model_sha256: "1".repeat(64),
                request_sha256: "2".repeat(64),
                prompt_tokens_sha256: "3".repeat(64),
                response_tokens_sha256: "4".repeat(64),
                transcript_sha256: "5".repeat(64),
                seed: 0,
                prompt_tokens: 1,
                generated_tokens: 1,
                finish_reason: "stop".to_owned(),
                cancelled: false,
                prefill: None,
                session: SessionReplayRecord {
                    session_id: "session".to_owned(),
                    reuse_class: "new".to_owned(),
                    cached_tokens: 0,
                    reused_tokens: 0,
                    replayed_tokens: 0,
                    computed_tokens: 1,
                },
                sampler_definition: None,
                branch_group: None,
                audit: None,
            })
            .expect("sign test receipt")
    }

    /// Returns the bytes a client receives for one choice: the wire or the group choice.
    fn choice_bytes(
        stream: bool,
        output: ChoiceOutput,
        tool_call: bool,
        receipt: Option<&ResponseReceipt>,
    ) -> String {
        let request = request(stream);
        let context = ChatResponseContext {
            output,
            request: &request,
            session_id: "session".to_owned(),
            completion_id: "chatcmpl-receipt".to_owned(),
            created: 1,
            request_sha256: "0".repeat(64),
            seed: 0,
            model_id: "leone".to_owned(),
            cors_origin: None,
        };
        let mut wire = Vec::new();
        let value = write_choice_response(
            &mut wire,
            &context,
            &mut Utf8Stream::default(),
            &generation(),
            &details(tool_call),
            receipt,
        )
        .expect("write choice");
        format!("{}{value}", String::from_utf8(wire).expect("UTF-8 wire"))
    }

    #[test]
    fn leone_receipt_is_present_exactly_when_a_receipt_is_signed() {
        let receipt = receipt();
        for stream in [false, true] {
            for (group, error) in [(false, false), (true, false), (true, true)] {
                for tool_call in [false, true] {
                    let case =
                        format!("stream {stream}, group {group}, error {error}, tool {tool_call}");
                    let off = choice_bytes(stream, output(group, error), tool_call, None);
                    assert!(off.contains("\"finish_reason\""), "{case}: {off}");
                    assert!(!off.contains("leone_receipt"), "{case}: {off}");
                    let on = choice_bytes(stream, output(group, error), tool_call, Some(&receipt));
                    assert!(on.contains("\"leone_receipt\":{"), "{case}: {on}");
                }
            }
        }
    }
}
