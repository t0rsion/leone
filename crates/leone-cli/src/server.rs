mod audit;
mod audits;
use audit::*;

mod branch_group;
use branch_group::*;

mod session_store;
use session_store::*;

mod trace;
use trace::*;

mod execute;
use execute::*;

mod response;
use response::*;

mod lifecycle;
use lifecycle::*;

mod validate;
use validate::*;

mod template;
use template::*;

mod tools;
use tools::*;

mod args;
use args::*;

mod text_stream;
use text_stream::*;

#[cfg(test)]
mod session_store_tests;

mod chat_stream;
mod http;
mod qwen35_chat;
mod session_api;

use self::chat_stream::{chunk, empty_chunk, ChunkHeader};
use self::http::{
    finish_sse, read_request, write_empty_with_origin, write_error_with_origin,
    write_json_with_origin, write_json_with_session_origin, write_sse, write_stream_error,
    write_stream_headers_origin, HttpRequest, MAX_BODY_BYTES,
};
use crate::backend_choice::{default_backend, validate_compiled, validate_kv_dtype, BackendChoice};
use crate::cli_args::{invalid_data_error as invalid_data, parse_flags, FlagCursor};
use crate::server_metrics::{
    collector_metadata_bytes, identity_response, metrics_response_bytes, retained_metadata_bytes,
    DeliveryStatus, ForkSource, MemoryTopology as MetricsMemoryTopology, ParentMemoryObservation,
    PrefixSource, ServerMetrics, ServiceIdentity, SlowClientCause, TerminalCause,
    TerminalObservation, PRESSURE_CLOCK_DOMAIN,
};
use crate::service_memory::{
    observe_host_memory, resolve_kv_reservation, resolve_policy, BackendCapacityObservation,
    BudgetRequest, HostMemoryLedger, MemoryTopology as PolicyMemoryTopology,
    ObservationUnavailable, ServiceBudgetArgs, ServiceMemoryInputs, ServiceMemoryPolicy,
    ServiceMemoryPools, SessionPayload, WorkspaceBudgetError,
};
use crate::sessions::validate_session_identifier;
#[cfg(test)]
use crate::sessions::MAX_SESSION_ID_BYTES;
use crate::transport::{
    canonical_ip, Cancellation, DeliveryFailurePhase, Incoming, OutputSink, Transport,
    TransportTelemetryHandle,
};
use crate::utf8_stream::Utf8Stream;
use ed25519_dalek::SigningKey;
use jiff::Timestamp;
use leone::scheduler::{
    AdmissionOutcome, AdmissionReject, Dispatch, DispatchKind, RequestId, RequestMemoryPromise,
    RequestSpec, RequestStatus, RequestWorkspace, SchedulerPolicy, SessionMemoryLedger,
    SessionMemoryPlan, SessionMemoryReservation,
};
use leone::service::{QuantumExecutor, QuantumOutput, ScheduledService};
#[cfg(test)]
use leone::CpuBackend;
use leone::{
    AdaptiveDrafter, AdaptiveDrafterConfig, AllocationContext, Backend, BackendError, BatchSession,
    DecodeExecution, GenerateOptions, GeneratedToken, GenerationSession, GenerationTermination,
    HibernatedSession, KvCacheDtype, MemoryAccounting, MemoryAllocation, MemoryBudget,
    MemoryCapacity, MemoryClass, MemoryError, MemoryReservation, MemoryTracker, MemoryTrackerRoot,
    MirostatConfig, OutputConstraint, Penalties, PenaltyWindow, RequestWorkspaceBound, Runtime,
    RuntimeError, Sampler, SessionFailureEffect, Speculation, SuffixDrafter, Temperature,
    Truncation, DEFAULT_PREFILL_CHUNK_TOKENS,
};
#[cfg(all(feature = "cuda", test))]
use leone_cuda::CudaBackend;
#[cfg(test)]
use leone_receipt::RESPONSE_SCHEMA_V1;
use leone_receipt::{
    sha256_bytes, sha256_file, token_stream_sha256, write_response_receipt, ResponseClaim,
    ResponsePrefillRecord, ResponseReceipt, SessionReplayRecord,
};
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::borrow::Borrow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::error::Error;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::mem::size_of;
#[cfg(test)]
use std::net::TcpStream;
use std::net::{IpAddr, SocketAddr};
#[cfg(test)]
use std::num::NonZeroU64;
use std::num::NonZeroUsize;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use uuid::Uuid;

const DEFAULT_BIND: &str = "127.0.0.1:8080";
const DEFAULT_MAX_TOKENS: usize = 512;
const QWEN35_MODEL_TEMPLATE_REQUIRED: &str = "Qwen3.5 requires the model-aware chat renderer";
const DEFAULT_SERVE_BATCH_SIZE: usize = 8;
const MAX_QUEUED_REQUESTS: usize = 64;
const MAX_QUEUED_REQUESTS_U32: u32 = MAX_QUEUED_REQUESTS as u32;
const _: () = assert!(MAX_QUEUED_REQUESTS <= u32::MAX as usize);
static PROCESS_START_NS: OnceLock<u64> = OnceLock::new();
const RESPONSE_FINALIZATION_ERROR: &str = "the server could not finalize the response";
const SESSION_PREPARATION_ERROR: &str = "the server could not prepare the session";
const LLAMA_HEADER_START: &str = "<|start_header_id|>";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    #[serde(default)]
    leone_template: ChatTemplateMode,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    ignore_eos: bool,
    #[serde(default)]
    add_generation_prompt: Option<bool>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    top_a: Option<f64>,
    #[serde(default)]
    tfs_z: Option<f64>,
    #[serde(default)]
    typical_p: Option<f64>,
    #[serde(default)]
    repetition_penalty: Option<f64>,
    #[serde(default)]
    repetition_window: Option<usize>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    min_p: Option<f64>,
    #[serde(default)]
    presence_penalty: Option<f64>,
    #[serde(default)]
    frequency_penalty: Option<f64>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    n: Option<usize>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<ToolDefinition>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    logprobs: Option<bool>,
    #[serde(default)]
    top_logprobs: Option<usize>,
    #[serde(default, rename = "user")]
    _user: Option<String>,
    #[serde(default)]
    leone_session: Option<String>,
    #[serde(default)]
    leone_fork_session: Option<String>,
    #[serde(default)]
    mirostat_tau: Option<f64>,
    #[serde(default)]
    mirostat_eta: Option<f64>,
    #[serde(default)]
    draft_tokens: Option<usize>,
    #[serde(default)]
    adaptive_speculation: Option<bool>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    preserve_thinking: Option<bool>,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum ChatTemplateMode {
    #[default]
    #[serde(skip)]
    ModelDefault,
    Legacy,
    Official,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    #[serde(default)]
    include_usage: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<RequestToolCall>>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    refusal: Option<Value>,
    #[serde(default)]
    annotations: Option<Value>,
    #[serde(default)]
    audio: Option<Value>,
    #[serde(default)]
    function_call: Option<Value>,
    #[serde(default)]
    reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ToolDefinition {
    #[serde(rename = "type")]
    kind: String,
    function: ToolFunction,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ToolFunction {
    name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    parameters: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    strict: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    function: RequestToolCallFunction,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestToolCallFunction {
    name: String,
    arguments: String,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", deny_unknown_fields)]
enum ContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ImageUrlPart },
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageUrlPart {
    url: String,
    #[serde(default)]
    detail: Option<String>,
}

#[derive(Debug, Serialize)]
struct GeneratedToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: GeneratedToolCallFunction,
}

#[derive(Debug, Serialize)]
struct GeneratedToolCallFunction {
    name: String,
    arguments: String,
}

#[cfg(feature = "cuda")]
type ExecutionPlanSelection = crate::execution_plan::PlanSelection;

#[cfg(not(feature = "cuda"))]
type ExecutionPlanSelection = ();

struct Server<B: Backend> {
    runtime: Runtime<B>,
    model_id: String,
    registry_model_id: Option<String>,
    /// Present whenever response receipts or a session store are enabled.
    model_sha256: Option<String>,
    sessions: HashMap<String, StoredSession<B>>,
    hibernated: HashMap<String, StoredHibernation>,
    persisted: BoundedTable<String, PersistedArchiveEntry>,
    _persisted_table_allocation: Option<MemoryAllocation>,
    persisted_cache_limit: usize,
    session_store: Option<SessionStore>,
    max_sessions: usize,
    max_choices: NonZeroUsize,
    max_hibernated_sessions: usize,
    clock: u64,
    kv_cache_dtype: KvCacheDtype,
    #[cfg(feature = "cuda")]
    execution_plan: Option<ExecutionPlanSelection>,
    prefill_chunk_tokens: usize,
    context_limit: usize,
    audit_digests: bool,
    receipt_signer: Option<ReceiptSigner>,
    memory: ServerMemory,
    cors_origins: Vec<String>,
    proxy_origin: Option<String>,
    metrics: ServerMetrics,
    identity: ServiceIdentity,
    #[cfg(test)]
    test_finalize_delay: Option<Duration>,
    /// Resident and hibernated session counts when a branch group starts its trim.
    #[cfg(test)]
    test_group_trim_start: Option<(usize, usize)>,
}

#[derive(Debug)]
struct ServerMemory {
    policy: ServiceMemoryPolicy,
    topology: PolicyMemoryTopology,
    host: HostMemoryLedger,
    /// Session ledger limit: admissible promises plus the service workspace charge.
    logical_kv_reservation: u64,
    session_memory: SessionMemoryLedger,
    /// Owns the cached backend workspaces that `reserve_service_workspaces` allocates.
    service_workspace: Option<SessionMemoryReservation>,
    request_workspace: RequestWorkspaceBound,
    /// Bytes one persisted restore charges besides its lease. Zero without a session store.
    restore_bytes: u64,
    metrics_metadata: Option<MemoryAllocation>,
}

impl ServerMemory {
    fn with_topology(
        policy: ServiceMemoryPolicy,
        topology: PolicyMemoryTopology,
        host: HostMemoryLedger,
    ) -> Self {
        Self {
            policy,
            topology,
            host,
            logical_kv_reservation: 0,
            session_memory: SessionMemoryLedger::new(),
            service_workspace: None,
            request_workspace: RequestWorkspaceBound::default(),
            restore_bytes: 0,
            metrics_metadata: None,
        }
    }

    fn reserve_metrics_metadata(
        &mut self,
        max_active_requests: usize,
        max_queued_requests: usize,
        max_output_tokens: usize,
        max_output_bytes: usize,
    ) -> Result<(), Box<dyn Error>> {
        let bytes = metrics_metadata_bytes(
            max_active_requests,
            max_queued_requests,
            max_output_tokens,
            max_output_bytes,
        )?;
        self.metrics_metadata = Some(self.host.allocate(bytes).map_err(memory_runtime_error)?);
        Ok(())
    }

    fn reserve_host(&self, bytes: u64) -> Result<MemoryReservation, RuntimeError> {
        self.host
            .reserve(bytes)
            .map_err(|error| RuntimeError::Backend(BackendError::Memory(error)))
    }

    fn resolve_logical_kv<B: Backend>(
        &self,
        runtime: &Runtime<B>,
        dtype: KvCacheDtype,
        context_limit: usize,
        max_active_requests: usize,
    ) -> Result<u64, Box<dyn Error>> {
        let payload = self.session_payload(runtime, dtype, context_limit)?;
        let active = host_u64(max_active_requests)?;
        let context = host_u64(context_limit)?;
        let (owned_non_kv, transient) = self.owned_non_kv_bytes(runtime);
        let limit = self.policy.pools().combined_bytes().get();
        let promises = resolve_kv_reservation(
            self.policy.kv_reservation(),
            payload,
            context,
            active,
            limit,
            owned_non_kv,
            transient,
        )?;
        promises
            .get()
            .checked_add(self.request_workspace.cached_bytes)
            .ok_or_else(|| invalid_data("session ledger limit overflows").into())
    }

    fn session_payload<B: Backend>(
        &self,
        runtime: &Runtime<B>,
        dtype: KvCacheDtype,
        context_limit: usize,
    ) -> Result<SessionPayload, Box<dyn Error>> {
        let promise =
            request_memory_promise(runtime, self.request_workspace.request, context_limit)?;
        let context = host_u64(context_limit)?;
        Ok(SessionPayload {
            kv_bytes_per_token: runtime.model().kv_bytes_per_token(dtype)?,
            kv_page_tokens: host_u64(runtime.model().kv_growth_tokens())?,
            state_bytes: runtime.model().session_state_bytes()?,
            copies: session_state_copies(runtime, std::num::NonZeroU64::MIN, false, false, false)?
                .get(),
            metadata_bytes: promise
                .metadata_bytes(context)
                .ok_or(RuntimeError::SizeOverflow)?,
            // A session sized for a persisted restore near the context limit admits one.
            request_workspace_bytes: promise
                .workspace
                .bytes(context)
                .and_then(|bytes| bytes.checked_add(self.restore_bytes))
                .ok_or(RuntimeError::SizeOverflow)?,
        })
    }

    /// Returns the live and transient bytes outside KV in the pool that holds KV.
    fn owned_non_kv_bytes<B: Backend>(&self, runtime: &Runtime<B>) -> (u64, u64) {
        match self.policy.pools() {
            ServiceMemoryPools::Discrete { .. } => {
                let backend = runtime.backend().memory_accounting();
                (backend.live_bytes, backend.reserved_bytes)
            }
            ServiceMemoryPools::Shared { .. } => {
                let shared = self.host.root().snapshot();
                (shared.live_bytes, shared.reserved_bytes)
            }
        }
    }

    /// Allocates cached backend workspaces for the largest request under a service owner.
    ///
    /// Later requests reuse these workspaces without growing them. The owner keeps
    /// the charge in the session ledger, outside every admission promise. A budget
    /// refusal returns [`WorkspaceBudgetError`], which names `--prefill-chunk` and
    /// `--context-limit`.
    fn reserve_service_workspaces<B: Backend>(
        &mut self,
        runtime: &mut Runtime<B>,
        decode_rows: NonZeroUsize,
        prefill_chunk_tokens: NonZeroUsize,
        context_limit: usize,
    ) -> Result<(), Box<dyn Error>> {
        let owner = self.session_memory.service_reservation();
        let context = owner.allocation_context();
        let mut scope = runtime.allocation_scope(&context)?;
        self.request_workspace = scope
            .reserve_request_workspaces(decode_rows, prefill_chunk_tokens)
            .map_err(|error| {
                workspace_reservation_error(error, context_limit, prefill_chunk_tokens)
            })?;
        drop(scope);
        self.service_workspace = Some(owner);
        Ok(())
    }

    fn parent_observation<B: Backend>(&self, runtime: &Runtime<B>) -> ParentMemoryObservation {
        let accounting = runtime.backend().memory_tracker_root().snapshot();
        ParentMemoryObservation::new(
            metrics_memory_topology(self.topology),
            Some(accounting.peak_live_bytes),
            Some(accounting.peak_owned_and_reserved_bytes),
        )
    }
}

/// Returns [`WorkspaceBudgetError`] when `error` has a budget refusal in its source chain.
///
/// Any other error returns unchanged.
fn workspace_reservation_error(
    error: RuntimeError,
    context_limit: usize,
    prefill_chunk_tokens: NonZeroUsize,
) -> Box<dyn Error> {
    let mut source: Option<&(dyn Error + 'static)> = Some(&error);
    while let Some(current) = source {
        if let Some(refusal) = current.downcast_ref::<MemoryError>().and_then(|memory| {
            WorkspaceBudgetError::from_refusal(memory, context_limit, prefill_chunk_tokens.get())
        }) {
            return refusal.into();
        }
        source = current.source();
    }
    error.into()
}

struct ChatPlan {
    request: ChatRequest,
    stop_sequences: Vec<Vec<u8>>,
    prompt_tokens: Vec<u32>,
    options: GenerateOptions,
    session_id: String,
    source: ChatPlanSource,
    prefix_reused_tokens: usize,
    request_sha256: String,
    created: u64,
    completion_id: String,
    cors_origin: Option<String>,
}

fn request_metadata_context(plan: &ChatPlan) -> Result<usize, RuntimeError> {
    plan.prompt_tokens
        .len()
        .checked_add(plan.options.max_tokens)
        .ok_or(RuntimeError::SizeOverflow)
}

enum ChatPlanSource {
    Continue,
    ExplicitFork { parent_id: String },
    PrefixReuse { source_id: String },
}

type ChatPlanInput = (ChatRequest, Vec<Vec<u8>>, Vec<u32>);

struct PendingChat {
    plan: ChatPlan,
    stream: OutputSink,
    cancellation: Cancellation,
    deadline: std::time::Instant,
}

struct ChatTask<B: Backend> {
    audit: Option<ChoiceAudit>,
    choice_index: usize,
    branches: Option<Box<BranchGroup<B>>>,
    request: ChatRequest,
    prompt_tokens: Vec<u32>,
    transcript: Vec<u32>,
    options: GenerateOptions,
    output_context: leone::GenerationOutputContext,
    pending_prefill: Option<leone::PendingPrefill<B>>,
    request_replay: Option<leone::SessionReplay>,
    planned_prefix_tokens: usize,
    remaining_tokens: usize,
    session_id: String,
    stored: StoredSession<B>,
    stream: OutputSink,
    cancellation: Cancellation,
    deadline: std::time::Instant,
    deadline_expired: bool,
    deadline_expired_at_ns: Option<u64>,
    request_sha256: String,
    created: u64,
    completion_id: String,
    cors_origin: Option<String>,
    streamed: Utf8Stream,
    stop: StopMatcher,
    tokens: Vec<u32>,
    token_boundaries_ns: Vec<u64>,
    eos: bool,
    disconnected: bool,
    disconnected_at_ns: Option<u64>,
    failure: Option<String>,
    failure_effect: Option<SessionFailureEffect>,
    client_cancelled: bool,
    client_cancelled_at_ns: Option<u64>,
    headers_written: bool,
    prefill: ResponsePrefillRecord,
    prefill_processed: usize,
    telemetry: ChatTelemetry,
}

struct ChatAdmission {
    pending: RefCell<Option<PendingChat>>,
    host_bytes: u64,
}

struct ServerExecutor<B: Backend> {
    audits: audits::AuditQueue<B>,
    server: Server<B>,
    tasks: BTreeMap<RequestId, ChatTask<B>>,
    terminal_outputs: VecDeque<TerminalOutput>,
    trace: ServiceTraceRecorder,
}

struct TerminalOutput {
    request_id: RequestId,
    wire_request_id: String,
    telemetry: TransportTelemetryHandle,
    observed_queue_high_water_bytes: u64,
    observed_socket_blocked_ns: u64,
    observed_socket_blocked_events: u64,
    observed_interval_count: usize,
    observed_intervals_dropped: u64,
    observed_delivery_failed: bool,
}

const MAX_TERMINAL_OUTPUTS: usize = 256;

type ChatService<B> = ScheduledService<ServerExecutor<B>>;

#[derive(Default)]
struct ServerAllocationContexts {
    runtime: leone::RuntimeAllocationContexts,
    host: AllocationContext,
    store: AllocationContext,
}

impl From<AllocationContext> for ServerAllocationContexts {
    fn from(context: AllocationContext) -> Self {
        Self {
            runtime: context.clone().into(),
            host: context.clone(),
            store: context,
        }
    }
}

impl<B: Backend> ServerExecutor<B> {
    fn replace_allocation_contexts(
        server: &mut Server<B>,
        contexts: ServerAllocationContexts,
    ) -> Result<ServerAllocationContexts, BackendError> {
        let runtime = server
            .runtime
            .replace_allocation_contexts(contexts.runtime)?;
        let host = server.memory.host.replace_allocation_context(contexts.host);
        let store = server
            .session_store
            .as_mut()
            .map(|store| store.replace_allocation_context(contexts.store))
            .unwrap_or_default();
        Ok(ServerAllocationContexts {
            runtime,
            host,
            store,
        })
    }

    fn request_id_by_wire(&self, wire_request_id: &str) -> Option<RequestId> {
        self.tasks
            .iter()
            .find_map(|(&id, task)| (task.completion_id == wire_request_id).then_some(id))
    }

    fn cancel_requested(&mut self, request_id: RequestId) -> bool {
        if let Some(task) = self.tasks.get_mut(&request_id) {
            task.client_cancelled = true;
            task.client_cancelled_at_ns = Some(scheduler_now_ns());
            return true;
        }
        false
    }

    fn cancel(&mut self, request_id: RequestId) {
        if let Some(task) = self.tasks.get_mut(&request_id) {
            task.cancellation.cancel();
            task.stream.cancel();
            mark_transport_disconnect(task);
        }
    }

    fn expire(&mut self, request_id: RequestId) {
        if let Some(task) = self.tasks.get_mut(&request_id) {
            task.cancellation.cancel();
            task.deadline_expired = true;
            task.deadline_expired_at_ns = Some(scheduler_now_ns());
        }
    }

    fn sample_trace(&mut self, phase: &str, reserved_kv_bytes: u64) {
        self.trace
            .sample(&self.server.runtime, phase, None, reserved_kv_bytes);
    }

    fn drain_transport_observations(&mut self) {
        for terminal in &mut self.terminal_outputs {
            let observation = terminal.telemetry.snapshot();
            let blocked_events = observation
                .socket_blocked_events
                .saturating_sub(terminal.observed_socket_blocked_events);
            if blocked_events != 0 {
                let blocked_ns = observation
                    .socket_blocked_ns
                    .saturating_sub(terminal.observed_socket_blocked_ns);
                self.server.metrics.slow_client_observed(
                    terminal.request_id,
                    blocked_ns,
                    SlowClientCause::WriteBlocked,
                );
                terminal.observed_socket_blocked_events = observation.socket_blocked_events;
                terminal.observed_socket_blocked_ns = observation.socket_blocked_ns;
            }
            if observation.queue_high_water_bytes > terminal.observed_queue_high_water_bytes
                && observation.delivery_failure_phase == DeliveryFailurePhase::EnqueueRejected
            {
                self.server.metrics.slow_client_observed(
                    terminal.request_id,
                    0,
                    SlowClientCause::OutputQueueHighWater,
                );
                terminal.observed_queue_high_water_bytes = observation.queue_high_water_bytes;
            }
            let interval_count = observation
                .socket_blocked_interval_count
                .min(observation.socket_blocked_intervals.len());
            for interval in &observation.socket_blocked_intervals
                [terminal.observed_interval_count..interval_count]
            {
                self.server.metrics.slow_client_interval_observed(
                    terminal.request_id,
                    &terminal.wire_request_id,
                    interval.start_ns,
                    interval.end_ns,
                    SlowClientCause::WriteBlocked,
                );
            }
            terminal.observed_interval_count = interval_count;
            let dropped_intervals = observation
                .socket_blocked_intervals_dropped
                .saturating_sub(terminal.observed_intervals_dropped);
            if dropped_intervals != 0 {
                self.server
                    .metrics
                    .transport_observation_dropped_count(dropped_intervals);
                terminal.observed_intervals_dropped = observation.socket_blocked_intervals_dropped;
            }
            if observation.delivery_failed && !terminal.observed_delivery_failed {
                let _ = self.server.metrics.mark_delivery_failed(
                    &terminal.wire_request_id,
                    delivery_status(observation.delivery_failure_phase),
                );
                terminal.observed_delivery_failed = true;
            }
        }
    }

    fn retain_terminal_output(
        &mut self,
        request_id: RequestId,
        wire_request_id: String,
        stream: OutputSink,
    ) {
        if self.terminal_outputs.len() == MAX_TERMINAL_OUTPUTS {
            self.terminal_outputs.pop_front();
            self.server.metrics.terminal_output_dropped();
        }
        let telemetry = stream.telemetry_handle();
        drop(stream);
        self.terminal_outputs.push_back(TerminalOutput {
            request_id,
            wire_request_id,
            telemetry,
            observed_queue_high_water_bytes: 0,
            observed_socket_blocked_ns: 0,
            observed_socket_blocked_events: 0,
            observed_interval_count: 0,
            observed_intervals_dropped: 0,
            observed_delivery_failed: false,
        });
    }

    fn lease_admitted_chat(
        &mut self,
        pending: &mut PendingChat,
        reservation: Option<SessionMemoryReservation>,
        host_bytes: u64,
    ) -> io::Result<StoredSession<B>> {
        if let Some(reservation) = reservation {
            self.server
                .reserve_admitted_metadata(&pending.plan, &reservation, host_bytes)?;
            let context = reservation.allocation_context();
            let mut server = context
                .enter(&mut self.server, |server, context| {
                    ServerExecutor::<B>::replace_allocation_contexts(server, context)
                })
                .map_err(|error| invalid_data(error.to_string()))?;
            let mut stored = lease_pending_chat(&mut server, pending)?;
            stored.generation.bind_memory_reservation(reservation);
            Ok(stored)
        } else {
            lease_pending_chat(&mut self.server, pending)
        }
    }

    fn execute_prefill(&mut self, dispatch: &Dispatch) -> Result<QuantumOutput, io::Error> {
        let budget = usize::try_from(dispatch.token_budget)
            .map_err(|_| invalid_data("prefill budget does not fit usize"))?;
        let output = {
            let task = self.tasks.get_mut(&dispatch.request_id).ok_or_else(|| {
                invalid_data(format!("unknown request {}", dispatch.request_id.0))
            })?;
            execute_task_prefill(&mut self.server, task, budget)?
        };
        if let Some(progress) = output.prefill {
            self.trace.begin_prefill(dispatch.request_id);
            self.trace.prefill_event(*dispatch, progress, &[]);
            if progress.ready || output.cancelled {
                self.trace.end_prefill(dispatch.request_id);
            }
        }
        Ok(output)
    }

    fn finish_request(&mut self, request_id: RequestId, status: RequestStatus) -> io::Result<()> {
        self.trace.end_prefill(request_id);
        let task = self
            .tasks
            .remove(&request_id)
            .ok_or_else(|| invalid_data(format!("unknown request {}", request_id.0)))?;
        finish_active(self, request_id, status, task)
    }
}

impl<B: Backend> QuantumExecutor for ServerExecutor<B> {
    type Request = ChatAdmission;
    type Error = io::Error;

    fn begin(&mut self, request_id: RequestId, request: &Self::Request) -> Result<(), Self::Error> {
        self.begin_with_reservation(request_id, request, None)
    }

    fn begin_with_reservation(
        &mut self,
        request_id: RequestId,
        request: &Self::Request,
        reservation: Option<SessionMemoryReservation>,
    ) -> Result<(), Self::Error> {
        if self.tasks.contains_key(&request_id) {
            return Err(invalid_data(format!(
                "executor state already exists for request {}",
                request_id.0
            )));
        }
        let mut slot = request.pending.borrow_mut();
        let pending = slot
            .as_mut()
            .ok_or_else(|| invalid_data("chat admission was already consumed"))?;
        let fork_source = match &pending.plan.source {
            ChatPlanSource::ExplicitFork { parent_id } => {
                Some(fork_source_for_session(&self.server, parent_id))
            }
            ChatPlanSource::Continue | ChatPlanSource::PrefixReuse { .. } => None,
        };
        let prefix_source = prefix_source_for_plan(&self.server, &pending.plan);
        let fork_started_at_ns = fork_source.map(|_| scheduler_now_ns());
        let stored = self.lease_admitted_chat(pending, reservation, request.host_bytes)?;
        record_chat_plan_metrics(&mut self.server, &pending.plan, prefix_source, fork_source);
        if let (Some(source), Some(started_at_ns)) = (fork_source, fork_started_at_ns) {
            self.server
                .metrics
                .fork_observed(source, scheduler_now_ns().saturating_sub(started_at_ns));
        }
        let mut task = chat_task(slot.take().expect("leased admission is present"), stored);
        if self.server.audit_digests {
            task.audit = Some(ChoiceAudit::new(&self.server.runtime, &task));
        }
        self.tasks.insert(request_id, task);
        Ok(())
    }

    fn execute(
        &mut self,
        request_id: RequestId,
        token_budget: u32,
    ) -> Result<QuantumOutput, Self::Error> {
        let task = self
            .tasks
            .get_mut(&request_id)
            .ok_or_else(|| invalid_data(format!("unknown request {}", request_id.0)))?;
        if task.branches.is_some() {
            // A choice may finish and retain its session before the group finishes.
            let context = self.server.request_context(request_id);
            let mut server = context
                .enter(&mut self.server, Self::replace_allocation_contexts)
                .map_err(|error| invalid_data(error.to_string()))?;
            return step_branch_group(&mut server, task, token_budget, request_id);
        }
        execute_single_decode(&mut self.server, task, token_budget)
    }

    fn execute_dispatch(&mut self, dispatch: &Dispatch) -> Result<QuantumOutput, Self::Error> {
        match dispatch.kind {
            DispatchKind::Prefill => self.execute_prefill(dispatch),
            DispatchKind::Decode => {
                let output = self.execute(dispatch.request_id, dispatch.token_budget)?;
                let resident_request_ids = self.tasks.keys().copied().collect::<Vec<_>>();
                self.trace.decode_event_with_residents(
                    *dispatch,
                    output.tokens.len(),
                    &resident_request_ids,
                );
                Ok(output)
            }
        }
    }

    fn execute_batch(
        &mut self,
        dispatches: &[leone::scheduler::Dispatch],
    ) -> Result<Vec<QuantumOutput>, Self::Error> {
        if dispatches.iter().any(|d| {
            self.tasks
                .get(&d.request_id)
                .is_some_and(|task| task.branches.is_some())
        }) {
            return execute_group_batch(self, dispatches);
        }
        let mut states = Vec::with_capacity(dispatches.len());
        for dispatch in dispatches {
            let Some(task) = self.tasks.remove(&dispatch.request_id) else {
                restore_batch_tasks(&mut self.tasks, &mut states)?;
                return Err(invalid_data(format!(
                    "unknown request {}",
                    dispatch.request_id.0
                )));
            };
            states.push(ServerBatchState::new(*dispatch, task));
        }
        let result = execute_server_batch(&mut self.server, &mut self.trace, &mut states);
        restore_batch_tasks(&mut self.tasks, &mut states)?;
        result
    }

    fn finish(&mut self, request_id: RequestId, status: RequestStatus) -> Result<(), Self::Error> {
        let context = self.server.request_context(request_id);
        let mut scope = context
            .enter(self, |executor, context| {
                Self::replace_allocation_contexts(&mut executor.server, context)
            })
            .map_err(|error| invalid_data(error.to_string()))?;
        scope.finish_request(request_id, status)
    }

    fn finish_at(
        &mut self,
        request_id: RequestId,
        status: RequestStatus,
        at_ns: u64,
    ) -> Result<(), Self::Error> {
        if status == RequestStatus::DeadlineExpired {
            if let Some(task) = self.tasks.get_mut(&request_id) {
                task.deadline_expired = true;
                task.deadline_expired_at_ns = Some(at_ns);
            }
        }
        self.finish(request_id, status)
    }
}

fn finish_active<B: Backend>(
    executor: &mut ServerExecutor<B>,
    request_id: RequestId,
    status: RequestStatus,
    task: ChatTask<B>,
) -> Result<(), io::Error> {
    let wire_request_id = task.completion_id.clone();
    let output = task.stream.clone();
    executor.server.metrics.token_boundaries_partial(
        request_id,
        &task.token_boundaries_ns,
        task.tokens.len(),
        scheduler_now_ns(),
    );
    let terminal_context = FinishContext {
        client_cancelled: task.client_cancelled,
        client_cancelled_at_ns: task.client_cancelled_at_ns,
        deadline_expired: task.deadline_expired,
        deadline_expired_at_ns: task.deadline_expired_at_ns,
        disconnected: task.disconnected,
        disconnected_at_ns: task.disconnected_at_ns,
        failed: task.failure.is_some(),
    };
    if let Some(replay) = task.request_replay {
        executor.server.metrics.prefill_realized(
            task.prompt_tokens.len(),
            task.planned_prefix_tokens,
            replay,
        );
    }
    let result = executor.server.finish_scheduled_chat(task, status);
    let transport = output.transport_telemetry();
    let delivery_failure_phase = transport.delivery_failure_phase;
    let terminal = finish_observation(
        status,
        &terminal_context,
        &result,
        output.terminal_claimed(),
        delivery_failure_phase,
        transport.client_disconnected_at_ns,
    );
    executor
        .server
        .metrics
        .request_finished_with_wire_id(request_id, &wire_request_id, terminal);
    if result.is_err() {
        let _ = executor
            .server
            .metrics
            .mark_delivery_failed(&wire_request_id, delivery_status(delivery_failure_phase));
    }
    executor.retain_terminal_output(request_id, wire_request_id, output);
    if let Err(error) = result {
        if !is_disconnected(error.as_ref()) {
            return Err(invalid_data(error.to_string()));
        }
    }
    Ok(())
}

#[derive(Default)]
struct FinishContext {
    client_cancelled: bool,
    client_cancelled_at_ns: Option<u64>,
    deadline_expired: bool,
    deadline_expired_at_ns: Option<u64>,
    disconnected: bool,
    disconnected_at_ns: Option<u64>,
    failed: bool,
}

fn finish_observation(
    status: RequestStatus,
    context: &FinishContext,
    result: &Result<(), Box<dyn Error>>,
    terminal_claimed: bool,
    failure_phase: DeliveryFailurePhase,
    client_disconnected_at_ns: Option<u64>,
) -> TerminalObservation {
    let transport_failed = failure_phase != DeliveryFailurePhase::None
        || (result_is_transport_failure(result) && !context.disconnected);
    let disconnected = failure_phase == DeliveryFailurePhase::None
        && (context.disconnected
            || (result_is_disconnected(result) && client_disconnected_at_ns.is_some()));
    let cause = if disconnected && !context.disconnected {
        TerminalCause::Disconnected {
            requested_at_ns: client_disconnected_at_ns,
        }
    } else {
        active_terminal_cause(status, context, transport_failed)
    };
    TerminalObservation {
        completed_at_ns: scheduler_now_ns(),
        status,
        cause,
        disconnected,
        failed: context.failed || result_is_execution_failure(result),
        reclaimed: true,
        delivery_status: terminal_delivery_status(result, terminal_claimed, failure_phase),
    }
}

fn result_is_transport_failure(result: &Result<(), Box<dyn Error>>) -> bool {
    result
        .as_ref()
        .is_err_and(|error| is_transport_failure(error.as_ref()))
}

fn result_is_execution_failure(result: &Result<(), Box<dyn Error>>) -> bool {
    result
        .as_ref()
        .is_err_and(|error| !is_transport_failure(error.as_ref()))
}

fn result_is_disconnected(result: &Result<(), Box<dyn Error>>) -> bool {
    result
        .as_ref()
        .is_err_and(|error| is_disconnected(error.as_ref()))
}

fn active_terminal_cause(
    status: RequestStatus,
    context: &FinishContext,
    transport_failed: bool,
) -> TerminalCause {
    if transport_failed {
        return TerminalCause::TransportFailure;
    }
    if context.failed {
        return TerminalCause::ExecutionFailure;
    }
    if context.deadline_expired {
        return TerminalCause::DeadlineExpired {
            requested_at_ns: context.deadline_expired_at_ns,
        };
    }
    if context.client_cancelled {
        return TerminalCause::ClientCancellation {
            requested_at_ns: context.client_cancelled_at_ns,
        };
    }
    if context.disconnected {
        return TerminalCause::Disconnected {
            requested_at_ns: context.disconnected_at_ns,
        };
    }
    scheduler_terminal_cause(status)
}

fn scheduler_terminal_cause(status: RequestStatus) -> TerminalCause {
    match status {
        RequestStatus::DeadlineExpired => TerminalCause::DeadlineExpired {
            requested_at_ns: None,
        },
        RequestStatus::Cancelled => TerminalCause::ClientCancellation {
            requested_at_ns: None,
        },
        RequestStatus::Rejected => TerminalCause::Rejected,
        RequestStatus::Finished => TerminalCause::Completed,
        RequestStatus::Queued | RequestStatus::Running => TerminalCause::Unclassified,
    }
}

fn terminal_delivery_status(
    result: &Result<(), Box<dyn Error>>,
    terminal_claimed: bool,
    failure_phase: DeliveryFailurePhase,
) -> DeliveryStatus {
    if failure_phase != DeliveryFailurePhase::None {
        delivery_status(failure_phase)
    } else if result.is_err() {
        DeliveryStatus::Failed
    } else if terminal_claimed {
        DeliveryStatus::Queued
    } else {
        DeliveryStatus::NotAttempted
    }
}

fn delivery_status(phase: DeliveryFailurePhase) -> DeliveryStatus {
    match phase {
        DeliveryFailurePhase::None => DeliveryStatus::Failed,
        DeliveryFailurePhase::EnqueueRejected => DeliveryStatus::EnqueueRejected,
        DeliveryFailurePhase::SocketWrite => DeliveryStatus::SocketWriteFailed,
    }
}

fn response_delivery_status(result: &io::Result<()>, stream: &OutputSink) -> DeliveryStatus {
    match stream.transport_telemetry().delivery_failure_phase {
        DeliveryFailurePhase::None if result.is_ok() => DeliveryStatus::Queued,
        DeliveryFailurePhase::None => DeliveryStatus::Failed,
        phase => delivery_status(phase),
    }
}

fn pending_delivery_status(stream: &OutputSink) -> DeliveryStatus {
    let telemetry = stream.transport_telemetry();
    match telemetry.delivery_failure_phase {
        DeliveryFailurePhase::None if telemetry.queue_high_water_bytes > 0 => {
            DeliveryStatus::Queued
        }
        DeliveryFailurePhase::None => DeliveryStatus::NotAttempted,
        phase => delivery_status(phase),
    }
}

fn lease_pending_chat<B: Backend>(
    server: &mut Server<B>,
    pending: &mut PendingChat,
) -> Result<StoredSession<B>, io::Error> {
    match server.lease_session(&pending.plan) {
        Ok(stored) => Ok(stored),
        Err(error) => {
            let capacity = session_lease_capacity_error(error.as_ref());
            eprintln!("session preparation failed: {error}");
            write_session_lease_error_with_origin(
                &mut pending.stream,
                capacity,
                pending.plan.cors_origin.clone(),
            )?;
            Err(io::Error::other(SESSION_PREPARATION_ERROR))
        }
    }
}

fn restore_batch_tasks<B: Backend>(
    tasks: &mut BTreeMap<RequestId, ChatTask<B>>,
    states: &mut [ServerBatchState<B>],
) -> Result<(), io::Error> {
    let mut missing = None;
    for state in states {
        let Some(task) = state.task.take() else {
            missing.get_or_insert(state.dispatch.request_id);
            continue;
        };
        tasks.insert(state.dispatch.request_id, task);
    }
    missing.map_or(Ok(()), |request_id| {
        Err(invalid_data(format!(
            "batch task {} was already consumed",
            request_id.0
        )))
    })
}

fn session_lease_capacity_error(error: &(dyn Error + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(source) = current {
        if direct_session_capacity_error(source) {
            return true;
        }
        current = source.source();
    }
    false
}

fn direct_session_capacity_error(error: &(dyn Error + 'static)) -> bool {
    error.is::<SessionRecoveryCapacity>()
        || error.is::<SessionMemoryCapacity>()
        || matches!(
            error.downcast_ref::<MemoryError>(),
            Some(MemoryError::BudgetExceeded { .. })
        )
        || error
            .downcast_ref::<io::Error>()
            .is_some_and(io_session_capacity_error)
}

fn io_session_capacity_error(error: &io::Error) -> bool {
    error.get_ref().is_some_and(|source| {
        source.is::<SessionRecoveryCapacity>()
            || source.is::<SessionMemoryCapacity>()
            || matches!(
                source.downcast_ref::<MemoryError>(),
                Some(MemoryError::BudgetExceeded { .. })
            )
    })
}

pub fn run(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    mark_process_start();
    run_inner(arguments, None)
}

pub(crate) fn preflight(arguments: &[String]) -> Result<(), Box<dyn Error>> {
    let arguments = parse(arguments)?;
    validate_remote_access(&arguments)?;
    Ok(())
}

pub(crate) fn mark_process_start() {
    let _ = PROCESS_START_NS.set(process_start_unix_ns());
}

fn process_start_unix_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|duration| u64::try_from(duration.as_nanos()).ok())
        .unwrap_or(0)
}

pub(crate) fn run_verified(
    arguments: &[String],
    artifact: &crate::registry::VerifiedArtifact,
) -> Result<(), Box<dyn Error>> {
    mark_process_start();
    run_inner(arguments, Some(artifact))
}

fn run_inner(
    arguments: &[String],
    trusted_artifact: Option<&crate::registry::VerifiedArtifact>,
) -> Result<(), Box<dyn Error>> {
    let arguments = parse(arguments)?;
    if let Some(artifact) = trusted_artifact {
        if arguments.model != artifact.path() {
            return Err(invalid_data("verified model path does not match server model").into());
        }
    }
    validate_remote_access(&arguments)?;
    let interrupted = crate::install_interrupt_handler()?;
    let binding = load_serve_binding(&arguments, trusted_artifact)?;
    arguments.backend.run(ServeCommand {
        arguments,
        binding,
        interrupted,
    })
}

fn validate_remote_access(arguments: &ServeArgs) -> Result<(), Box<dyn Error>> {
    if !arguments.allow_remote && !arguments.bind.ip().is_loopback() {
        return Err(
            invalid_data("serve refuses a non-loopback address without --allow-remote").into(),
        );
    }
    Ok(())
}

/// Startup values that bind responses and durable sessions to the served model.
struct ServeBinding {
    receipt_signer: Option<ReceiptSigner>,
    model_sha256: Option<String>,
    registry_model_id: Option<String>,
}

fn load_serve_binding(
    arguments: &ServeArgs,
    artifact: Option<&crate::registry::VerifiedArtifact>,
) -> Result<ServeBinding, Box<dyn Error>> {
    let receipt_signer = arguments
        .receipts
        .as_ref()
        .map(ReceiptSigner::load)
        .transpose()?;
    let needs_model_sha256 = receipt_signer.is_some() || arguments.session_store.is_some();
    let model_sha256 = match artifact {
        Some(model) => Some(model.sha256().to_owned()),
        None if needs_model_sha256 => Some(sha256_file(&arguments.model)?),
        None => None,
    };
    Ok(ServeBinding {
        receipt_signer,
        model_sha256,
        registry_model_id: artifact.map(|model| model.registry_id().to_owned()),
    })
}

struct ServeCommand {
    arguments: ServeArgs,
    binding: ServeBinding,
    interrupted: Arc<AtomicBool>,
}

fn running_service_identity(model_sha256: Option<&str>) -> Result<ServiceIdentity, Box<dyn Error>> {
    let executable_sha256 = sha256_file(std::env::current_exe()?)?;
    let source_id = format!(
        "leone-cli:{}:{}",
        env!("LEONE_SOURCE_COMMIT"),
        env!("LEONE_SOURCE_DIRTY")
    );
    ServiceIdentity::new(
        source_id,
        executable_sha256,
        model_sha256.map(str::to_owned),
        *PROCESS_START_NS.get_or_init(process_start_unix_ns),
    )
    .ok_or_else(|| invalid_data("running service identity is invalid").into())
}

fn observe_backend_capacity<B: Backend>(
    backend: &mut B,
    choice: BackendChoice,
) -> Result<BackendCapacityObservation, Box<dyn Error>> {
    match choice {
        BackendChoice::Cpu => Ok(BackendCapacityObservation::Cpu),
        BackendChoice::Cuda => match backend.memory_capacity()? {
            MemoryCapacity::Limited {
                available_bytes,
                total_bytes,
            } => Ok(BackendCapacityObservation::Discrete {
                total_bytes,
                available_bytes,
            }),
            MemoryCapacity::Unbounded => Ok(BackendCapacityObservation::Unavailable {
                reason: ObservationUnavailable::SourceUnavailable,
            }),
        },
        BackendChoice::Metal => match backend.memory_capacity()? {
            MemoryCapacity::Limited {
                available_bytes,
                total_bytes,
            } => Ok(BackendCapacityObservation::Recommended {
                working_set_bytes: total_bytes,
                current_allocated_bytes: total_bytes.saturating_sub(available_bytes),
                unified_memory: true,
            }),
            MemoryCapacity::Unbounded => Ok(BackendCapacityObservation::Unavailable {
                reason: ObservationUnavailable::SourceUnavailable,
            }),
        },
    }
}

fn policy_memory_topology(choice: BackendChoice) -> PolicyMemoryTopology {
    match choice {
        BackendChoice::Cuda => PolicyMemoryTopology::Discrete,
        BackendChoice::Cpu => PolicyMemoryTopology::Cpu,
        BackendChoice::Metal => PolicyMemoryTopology::Unified,
    }
}

fn prepare_service_memory<B: Backend>(
    backend: &mut B,
    choice: BackendChoice,
    arguments: ServiceBudgetArgs,
) -> Result<ServerMemory, Box<dyn Error>> {
    let topology = policy_memory_topology(choice);
    let inputs = ServiceMemoryInputs {
        topology,
        backend: observe_backend_capacity(backend, choice)?,
        host: observe_host_memory(),
        backend_owned_bytes: backend.memory_accounting().live_bytes,
        host_owned_bytes: 0,
    };
    let policy = resolve_policy(arguments, inputs)
        .map_err(|error| invalid_data(format!("service memory policy is invalid: {error}")))?;
    let host = install_service_memory_trackers(backend, policy)?;
    Ok(ServerMemory::with_topology(policy, topology, host))
}

fn install_service_memory_trackers<B: Backend>(
    backend: &mut B,
    policy: ServiceMemoryPolicy,
) -> Result<HostMemoryLedger, BackendError> {
    let backend_budget = MemoryBudget::Bytes(policy.pools().combined_bytes());
    let host = match policy.shared_budget() {
        Some(shared_budget) => {
            let root = MemoryTrackerRoot::new(shared_budget);
            backend.set_memory_tracker(MemoryTracker::child(backend_budget, root.clone()))?;
            HostMemoryLedger::child(policy.host_budget(), root)
        }
        None => {
            backend.set_memory_budget(backend_budget)?;
            HostMemoryLedger::new(policy.host_budget())
        }
    };
    Ok(host)
}

pub fn verify_response_receipt(path: &Path) -> Result<(), Box<dyn Error>> {
    let bytes = fs::read(path)?;
    let receipt = ResponseReceipt::from_json(&bytes)?;
    println!(
        "response receipt {} claim and signature agree",
        receipt.claim.receipt_id
    );
    println!("embedded signer: {}", receipt.public_key_ed25519);
    println!("model: {}", receipt.claim.model_sha256);
    println!("transcript: {}", receipt.claim.transcript_sha256);
    Ok(())
}

impl crate::backend_choice::BackendCommand for ServeCommand {
    fn execute<B: Backend>(self, mut backend: B) -> Result<(), Box<dyn Error>> {
        let ServeCommand {
            arguments,
            binding,
            interrupted,
        } = self;
        let memory = prepare_service_memory(
            &mut backend,
            arguments.backend,
            ServiceBudgetArgs {
                memory: arguments.memory_budget,
                host: arguments.host_memory_budget,
                kv_reservation: arguments.kv_reservation_budget,
            },
        )?;
        let setup = build_serve_setup(backend, arguments, binding, memory)?;
        let policy = server_scheduler_policy(&setup.server, setup.max_sessions, setup.batch_size)?;
        let transport_settings = transport_config(&setup);
        let server = initialize_server_metrics(setup.server, &policy)?;
        let trace = service_trace(&server);
        let bind = setup.bind;
        let mut service = ScheduledService::new_without_output_history(
            policy,
            ServerExecutor {
                audits: audits::AuditQueue::default(),
                server,
                tasks: BTreeMap::new(),
                terminal_outputs: VecDeque::new(),
                trace,
            },
        )?;
        let transport = Transport::bind(
            bind,
            transport_settings,
            Arc::clone(&interrupted),
            read_request,
            request_client_identity,
        )?;
        run_serve_loop(&mut service, transport, interrupted)
    }
}

fn initialize_server_metrics<B: Backend>(
    mut server: Server<B>,
    policy: &SchedulerPolicy,
) -> Result<Server<B>, Box<dyn Error>> {
    let workload_epoch = format!(
        "{}:{}",
        server.identity.source_id, server.identity.process_instance_id
    );
    server.metrics = ServerMetrics::with_scheduler_capacity(
        usize::try_from(policy.max_active_requests)
            .map_err(|_| invalid_data("active request limit does not fit usize"))?,
        usize::try_from(policy.max_queued_requests)
            .map_err(|_| invalid_data("queued request limit does not fit usize"))?,
        workload_epoch,
    )?;
    server.metrics.bind_identity(&server.identity);
    sample_server_metrics(&mut server, 0);
    Ok(server)
}

fn service_trace<B: Backend>(server: &Server<B>) -> ServiceTraceRecorder {
    let trace_topology = metrics_memory_topology(server.memory.topology);
    let trace_host_tracker = Some(server.memory.host.tracker());
    let workload_epoch = format!(
        "{}:{}",
        server.identity.source_id, server.identity.process_instance_id
    );
    ServiceTraceRecorder::with_identity(
        &server.runtime,
        trace_topology,
        trace_host_tracker,
        &server.identity.source_id,
        &server.identity.process_instance_id,
        &workload_epoch,
    )
}

struct ServeSetup<B: Backend> {
    server: Server<B>,
    bind: SocketAddr,
    max_sessions: usize,
    batch_size: usize,
    max_connections: usize,
    max_connections_per_client: usize,
    max_pending_requests: usize,
    max_output_bytes: usize,
    request_timeout: Duration,
    trusted_proxy_ips: Vec<IpAddr>,
}

struct SessionPersistence {
    store: Option<SessionStore>,
    archives: Vec<LoadedSessionArchive>,
}

struct PersistedCacheTables {
    entries: BoundedTable<String, PersistedArchiveEntry>,
    allocation: Option<MemoryAllocation>,
}

struct ServeBuildInputs<B: Backend> {
    runtime: Runtime<B>,
    arguments: ServeArgs,
    binding: ServeBinding,
    memory: ServerMemory,
    #[cfg(feature = "cuda")]
    execution_plan: Option<ExecutionPlanSelection>,
    prefill_chunk_tokens: usize,
    context_limit: usize,
    persistence: SessionPersistence,
    batch_size: usize,
    kv_cache_dtype: KvCacheDtype,
}

fn build_serve_setup<B: Backend>(
    backend: B,
    arguments: ServeArgs,
    binding: ServeBinding,
    mut memory: ServerMemory,
) -> Result<ServeSetup<B>, Box<dyn Error>> {
    let execution_plan =
        load_serve_plan(&arguments, backend.name(), binding.model_sha256.as_deref())?;
    let kv_cache_dtype = arguments.kv_cache_dtype.unwrap_or(KvCacheDtype::F16);
    #[cfg(feature = "cuda")]
    let kv_cache_dtype = execution_plan.map_or(kv_cache_dtype, |plan| plan.kv_dtype());
    let prefill_chunk_tokens =
        configured_prefill_chunk(arguments.prefill_chunk_tokens, execution_plan);
    let staging = leone::HostStaging::from_tracker(memory.host.tracker());
    let mut runtime = Runtime::load_with_host_staging(backend, &arguments.model, &staging)?;
    let batch_size =
        resolve_backend_batch_size(arguments.batch_size, runtime.backend().max_batch_size())?;
    let context_limit = apply_serve_context_limit(&mut runtime, arguments.context_limit)?;
    memory.reserve_metrics_metadata(
        arguments.sessions,
        MAX_QUEUED_REQUESTS,
        context_limit,
        arguments.max_output_bytes,
    )?;
    let persistence = load_session_persistence(&arguments, context_limit, memory.host.clone())?;
    finish_serve_setup(ServeBuildInputs {
        runtime,
        arguments,
        binding,
        memory,
        #[cfg(feature = "cuda")]
        execution_plan,
        prefill_chunk_tokens,
        context_limit,
        persistence,
        batch_size,
        kv_cache_dtype,
    })
}

fn finish_serve_setup<B: Backend>(
    inputs: ServeBuildInputs<B>,
) -> Result<ServeSetup<B>, Box<dyn Error>> {
    let ServeBuildInputs {
        runtime,
        arguments,
        binding,
        memory,
        #[cfg(feature = "cuda")]
        execution_plan,
        prefill_chunk_tokens,
        context_limit,
        persistence,
        batch_size,
        kv_cache_dtype,
    } = inputs;
    let SessionPersistence {
        store: session_store,
        archives,
    } = persistence;
    let ServeBinding {
        receipt_signer,
        model_sha256,
        registry_model_id,
    } = binding;
    let model_id = arguments
        .model
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("leone")
        .to_owned();
    let clock = archives
        .iter()
        .map(|archive| archive.archive.last_used)
        .max()
        .unwrap_or(0);
    let max_sessions = arguments.sessions;
    let bind = arguments.bind;
    let persisted_cache_limit = arguments
        .sessions
        .checked_add(arguments.hibernated_sessions)
        .ok_or_else(|| invalid_data("session cache limit overflowed"))?;
    let persisted_tables = allocate_persisted_cache_tables(&memory, persisted_cache_limit)?;
    let server = complete_server_setup(
        Server {
            runtime,
            model_id,
            registry_model_id,
            identity: running_service_identity(model_sha256.as_deref())?,
            model_sha256,
            sessions: HashMap::new(),
            hibernated: HashMap::new(),
            persisted: persisted_tables.entries,
            _persisted_table_allocation: persisted_tables.allocation,
            persisted_cache_limit,
            session_store,
            max_sessions,
            max_choices: NonZeroUsize::new(batch_size).expect("batch size is nonzero"),
            max_hibernated_sessions: arguments.hibernated_sessions,
            clock,
            kv_cache_dtype,
            #[cfg(feature = "cuda")]
            execution_plan,
            prefill_chunk_tokens,
            context_limit,
            audit_digests: arguments.audit_digests,
            receipt_signer,
            memory,
            cors_origins: arguments.cors_origins,
            proxy_origin: arguments.proxy_origin,
            metrics: ServerMetrics::new()?,
            #[cfg(test)]
            test_finalize_delay: None,
            #[cfg(test)]
            test_group_trim_start: None,
        },
        archives,
    )?;
    Ok(ServeSetup {
        server,
        bind,
        max_sessions,
        batch_size,
        max_connections: arguments.max_connections,
        max_connections_per_client: arguments.max_connections_per_client,
        max_pending_requests: arguments.max_pending_requests,
        max_output_bytes: arguments.max_output_bytes,
        request_timeout: Duration::from_millis(arguments.request_timeout_ms),
        trusted_proxy_ips: arguments.trusted_proxy_ips,
    })
}

fn complete_server_setup<B: Backend>(
    mut server: Server<B>,
    archives: Vec<LoadedSessionArchive>,
) -> Result<Server<B>, Box<dyn Error>> {
    install_persisted_archives(&mut server, archives)?;
    if let Some(store) = server.session_store.as_mut() {
        store.startup_archive_transition.take();
    }
    server.memory.reserve_service_workspaces(
        &mut server.runtime,
        server.max_choices,
        NonZeroUsize::new(server.prefill_chunk_tokens)
            .ok_or_else(|| invalid_data("prefill chunk is zero"))?,
        server.context_limit,
    )?;
    if server.session_store.is_some() {
        server.memory.restore_bytes = persisted_restore_bytes(&server)?;
    }
    server.memory.logical_kv_reservation = server.memory.resolve_logical_kv(
        &server.runtime,
        server.kv_cache_dtype,
        server.context_limit,
        server.max_sessions,
    )?;
    Ok(server)
}

fn resolve_backend_batch_size(
    requested: Option<usize>,
    supported: NonZeroUsize,
) -> Result<usize, io::Error> {
    match requested {
        Some(requested) => {
            validate_backend_batch_size(requested, supported)?;
            Ok(requested)
        }
        None => Ok(DEFAULT_SERVE_BATCH_SIZE.min(supported.get())),
    }
}

fn validate_backend_batch_size(requested: usize, supported: NonZeroUsize) -> Result<(), io::Error> {
    if requested > supported.get() {
        return Err(invalid_data(format!(
            "batch size {requested} exceeds backend maximum {}",
            supported.get()
        )));
    }
    Ok(())
}

fn install_persisted_archives<B: Backend>(
    server: &mut Server<B>,
    archives: Vec<LoadedSessionArchive>,
) -> Result<(), Box<dyn Error>> {
    if archives.len() > server.persisted_cache_limit {
        return Err(invalid_data("persisted archive count exceeds its cache limit").into());
    }
    for loaded in archives {
        server.cache_persisted_archive_with_allocation(
            loaded.session_id,
            loaded.archive,
            loaded.allocation,
        )?;
    }
    Ok(())
}

fn allocate_persisted_cache_tables(
    memory: &ServerMemory,
    limit: usize,
) -> Result<PersistedCacheTables, Box<dyn Error>> {
    let allocation = if limit == 0 {
        None
    } else {
        Some(memory.host.allocate(persisted_cache_table_bound(limit)?)?)
    };
    let entries = BoundedTable::with_capacity(limit).map_err(|error| {
        invalid_data(format!(
            "persisted archive table allocation failed: {error}"
        ))
    })?;
    Ok(PersistedCacheTables {
        entries,
        allocation,
    })
}

#[cfg(feature = "cuda")]
fn configured_prefill_chunk(
    explicit: Option<usize>,
    plan: Option<ExecutionPlanSelection>,
) -> usize {
    explicit
        .or_else(|| plan.map(|selection| selection.prefill_chunk_tokens))
        .unwrap_or(DEFAULT_PREFILL_CHUNK_TOKENS)
}

#[cfg(not(feature = "cuda"))]
fn configured_prefill_chunk(
    explicit: Option<usize>,
    _plan: Option<ExecutionPlanSelection>,
) -> usize {
    explicit.unwrap_or(DEFAULT_PREFILL_CHUNK_TOKENS)
}

#[cfg(feature = "cuda")]
fn load_serve_plan(
    arguments: &ServeArgs,
    backend_name: &str,
    model_sha256: Option<&str>,
) -> Result<Option<ExecutionPlanSelection>, Box<dyn Error>> {
    crate::execution_plan::load_optional(
        arguments.plan.as_deref(),
        &arguments.model,
        backend_name,
        model_sha256,
        arguments.kv_cache_dtype,
        false,
    )
}

#[cfg(not(feature = "cuda"))]
fn load_serve_plan(
    arguments: &ServeArgs,
    _backend_name: &str,
    _model_sha256: Option<&str>,
) -> Result<Option<ExecutionPlanSelection>, Box<dyn Error>> {
    if arguments.plan.is_some() {
        return Err(invalid_data("--plan requires a CUDA-enabled build").into());
    }
    Ok(None)
}

fn load_session_persistence(
    arguments: &ServeArgs,
    context_limit: usize,
    host: HostMemoryLedger,
) -> Result<SessionPersistence, Box<dyn Error>> {
    match arguments.session_store.clone() {
        Some(path) => {
            let cache_limit = arguments
                .sessions
                .checked_add(arguments.hibernated_sessions)
                .ok_or_else(|| invalid_data("session cache limit overflowed"))?;
            let archive_limit = session_archive_json_bound(context_limit)?;
            let (store, archives, _) = SessionStore::open_with_archive_limit_and_host(
                path,
                cache_limit,
                archive_limit,
                host,
            )?;
            Ok(SessionPersistence {
                store: Some(store),
                archives,
            })
        }
        None => Ok(SessionPersistence {
            store: None,
            archives: Vec::new(),
        }),
    }
}

fn transport_config<B: Backend>(setup: &ServeSetup<B>) -> crate::transport::Config {
    crate::transport::Config {
        max_connections: setup.max_connections,
        max_connections_per_client: setup.max_connections_per_client,
        max_pending_requests: setup.max_pending_requests,
        max_output_bytes: setup.max_output_bytes,
        read_timeout: setup.request_timeout,
        write_timeout: setup.request_timeout,
        trusted_proxy_ips: setup.trusted_proxy_ips.clone(),
    }
}

fn run_serve_loop<B: Backend>(
    service: &mut ChatService<B>,
    transport: Transport<HttpRequest>,
    interrupted: Arc<AtomicBool>,
) -> Result<(), Box<dyn Error>> {
    let local_addr = transport.local_addr();
    println!("Leone serves http://{local_addr}");
    println!("OpenAI base URL: http://{local_addr}/v1");
    println!("execution: scheduled");
    while !interrupted.load(Ordering::Relaxed) {
        let accepted = accept_serve_connection(&transport, service)?;
        let ticked = tick_serve_requests(service)?;
        service.executor_mut().drain_transport_observations();
        service.prune_terminal();
        let progressed = accepted || ticked;
        if !progressed {
            thread::sleep(Duration::from_millis(2));
        }
    }
    Ok(())
}

fn accept_serve_connection<B: Backend>(
    transport: &Transport<HttpRequest>,
    service: &mut ChatService<B>,
) -> Result<bool, Box<dyn Error>> {
    let Some(incoming) = transport
        .try_recv()
        .map_err(|_| invalid_data("transport stopped"))?
    else {
        return Ok(false);
    };
    if let Err(error) = admit_incoming_request(service, incoming) {
        eprintln!("request admission failed: {error}");
    }
    Ok(true)
}

fn admit_incoming_request<B: Backend>(
    service: &mut ChatService<B>,
    incoming: Incoming<HttpRequest>,
) -> Result<(), Box<dyn Error>> {
    let Incoming {
        client_id,
        peer_addr,
        request_id,
        received_at_ns,
        request,
        output,
        cancellation,
        deadline,
        ..
    } = incoming;
    if request.method == "OPTIONS" {
        return write_options_response(service, output, &request);
    }
    if request.method == "GET" {
        return write_get_response(service, output, &request);
    }
    if request.method == "POST" && handle_scheduled_post_control(service, &request, &output)? {
        return Ok(());
    }
    if request.method != "POST" || request.path != "/v1/chat/completions" {
        let mut output = output;
        write_error_with_origin(
            &mut output,
            404,
            "route not found",
            response_origin(&service.executor().server, &request),
        )?;
        return Ok(());
    }
    admit_scheduled_chat(
        service,
        output,
        RequestId(request_id),
        received_at_ns,
        deadline,
        cancellation,
        &request,
    )
    .map_err(|error| {
        eprintln!("client {client_id} at {peer_addr} request {request_id} failed: {error}");
        error
    })
}

fn handle_scheduled_post_control<B: Backend>(
    service: &mut ChatService<B>,
    request: &HttpRequest,
    output: &OutputSink,
) -> Result<bool, Box<dyn Error>> {
    if let Some(wire_request_id) = cancel_request_id(&request.path) {
        let origin = response_origin(&service.executor().server, request);
        handle_group_cancel(service, request, output.clone(), wire_request_id, origin)?;
        return Ok(true);
    }
    if audits::handle(service, request, output)? {
        return Ok(true);
    }
    session_api::handle(service, request, output)
}

fn write_options_response<B: Backend>(
    service: &ChatService<B>,
    mut output: OutputSink,
    request: &HttpRequest,
) -> Result<(), Box<dyn Error>> {
    write_empty_with_origin(
        &mut output,
        204,
        "No Content",
        response_origin(&service.executor().server, request),
    )?;
    Ok(())
}

fn write_get_response<B: Backend>(
    service: &mut ChatService<B>,
    mut output: OutputSink,
    request: &HttpRequest,
) -> Result<(), Box<dyn Error>> {
    let origin = response_origin(&service.executor().server, request);
    handle_scheduled_get(service, &mut output, &request.path, origin)
}

fn cancel_request_id(path: &str) -> Option<&str> {
    path.strip_prefix("/debug/service-requests/")
        .or_else(|| path.strip_prefix("/v1/leone/requests/"))
        .and_then(|path| path.strip_suffix("/cancel"))
        .filter(|value| !value.is_empty() && !value.contains('/'))
}

fn tick_serve_requests<B: Backend>(service: &mut ChatService<B>) -> Result<bool, Box<dyn Error>> {
    cancel_unresponsive_requests(service)?;
    if service.has_runnable_requests() {
        if let Err(error) = service.tick_batch(scheduler_now_ns()) {
            eprintln!("scheduled request failed: {error}");
        }
        let reserved = service.scheduler().reserved_kv_bytes();
        service.executor_mut().sample_trace("tick", reserved);
        sample_server_metrics(&mut service.executor_mut().server, reserved);
        return Ok(true);
    }
    Ok(audits::idle(service.executor_mut()))
}

fn cancel_unresponsive_requests<B: Backend>(
    service: &mut ChatService<B>,
) -> Result<(), Box<dyn Error>> {
    let now = std::time::Instant::now();
    let expired = expired_request_ids(service, now);
    for request_id in expired {
        service.executor_mut().expire(request_id);
        if let Err(error) = service.cancel(request_id) {
            eprintln!(
                "request deadline cleanup failed for {}: {error}",
                request_id.0
            );
        }
    }
    for request_id in cancelled_request_ids(service) {
        cancel_unresponsive_request(service, request_id);
    }
    Ok(())
}

fn expired_request_ids<B: Backend>(
    service: &ChatService<B>,
    now: std::time::Instant,
) -> Vec<RequestId> {
    service
        .executor()
        .tasks
        .iter()
        .filter_map(|(id, task)| (now >= task.deadline && !task.deadline_expired).then_some(*id))
        .collect()
}

fn cancelled_request_ids<B: Backend>(service: &ChatService<B>) -> Vec<RequestId> {
    service
        .executor()
        .tasks
        .iter()
        .filter_map(|(id, task)| {
            (task.cancellation.is_cancelled() && !task.deadline_expired).then_some(*id)
        })
        .collect()
}

fn cancel_unresponsive_request<B: Backend>(service: &mut ChatService<B>, request_id: RequestId) {
    let client_cancelled = service
        .executor()
        .tasks
        .get(&request_id)
        .is_some_and(|task| task.client_cancelled);
    if !client_cancelled {
        service.executor_mut().cancel(request_id);
    }
    if let Err(error) = service.cancel(request_id) {
        eprintln!("request cancellation failed for {}: {error}", request_id.0);
    }
}

fn cancel_scheduled_request<B: Backend>(
    service: &mut ChatService<B>,
    mut stream: OutputSink,
    wire_request_id: &str,
    origin: Option<String>,
) -> Result<(), Box<dyn Error>> {
    let Some(request_id) = service.executor().request_id_by_wire(wire_request_id) else {
        write_error_with_origin(&mut stream, 404, "request ID is not active", origin)?;
        return Ok(());
    };
    if !service.executor_mut().cancel_requested(request_id) {
        write_error_with_origin(&mut stream, 404, "request ID is not active", origin)?;
        return Ok(());
    }
    match service.cancel(request_id) {
        Ok(status) => {
            write_json_with_origin(
                &mut stream,
                202,
                &json!({
                    "request_id": wire_request_id,
                    "status": status,
                    "reclaimed": status.is_terminal()
                }),
                origin.as_deref(),
            )?;
        }
        Err(error) => {
            write_error_with_origin(&mut stream, 409, &error.to_string(), origin)?;
        }
    }
    Ok(())
}

fn server_scheduler_policy<B: Backend>(
    server: &Server<B>,
    sessions: usize,
    batch_size: usize,
) -> Result<SchedulerPolicy, Box<dyn Error>> {
    resolved_scheduler_policy(
        &server.runtime,
        server.kv_cache_dtype,
        (
            server.memory.logical_kv_reservation,
            server.memory.request_workspace.request,
        ),
        (sessions, batch_size),
        scheduler_token_limits(server)?,
        server_prefill_chunk(server)?,
    )
}

fn resolved_scheduler_policy<B: Backend>(
    runtime: &Runtime<B>,
    kv_cache_dtype: KvCacheDtype,
    (max_reserved_kv_bytes, workspace): (u64, RequestWorkspace),
    (sessions, batch_size): (usize, usize),
    (context_tokens, max_output_tokens): (u64, u64),
    prefill_chunk_tokens: u32,
) -> Result<SchedulerPolicy, Box<dyn Error>> {
    let model = runtime.model();
    let kv_bytes_per_token = model.kv_bytes_per_token(kv_cache_dtype)?;
    let session_state_bytes = model.session_state_bytes()?;
    let (max_active_requests, max_batch_requests) = scheduler_request_limits(sessions, batch_size)?;
    if max_reserved_kv_bytes == 0 {
        return Err(invalid_data("logical KV reservation is not configured").into());
    }
    Ok(SchedulerPolicy {
        max_active_requests,
        max_queued_requests: MAX_QUEUED_REQUESTS_U32,
        max_batch_requests,
        max_reserved_kv_bytes,
        kv_bytes_per_token,
        session_state_bytes,
        request_memory: request_memory_promise(
            runtime,
            workspace,
            usize::try_from(context_tokens)
                .map_err(|_| invalid_data("context limit does not fit usize"))?,
        )?,
        kv_page_tokens: host_u64(model.kv_growth_tokens())?,
        max_prompt_tokens: context_tokens,
        max_output_tokens,
        service_quantum_tokens: 4,
        prefill_chunk_tokens,
        urgent_window_ns: 5_000_000,
        max_prefix_credit_tokens: context_tokens,
    }
    .validate()?)
}

/// Returns the memory outside KV that each request promises, for contexts up to `context_limit`.
///
/// The metadata terms cover the sequence's KV metadata and the resident metadata lease that
/// the server takes for each resident session at `prompt_tokens + max_tokens`. The lease bound
/// is affine in its context, so its slope over `0..=context_limit`, rounded up, bounds it at
/// every context up to the limit.
fn request_memory_promise<B: Backend>(
    runtime: &Runtime<B>,
    workspace: RequestWorkspace,
    context_limit: usize,
) -> Result<RequestMemoryPromise, RuntimeError> {
    let empty = runtime.resident_metadata_bound(0)?;
    let full = runtime.resident_metadata_bound(context_limit)?;
    let limit = u64::try_from(context_limit.max(1)).map_err(|_| RuntimeError::SizeOverflow)?;
    Ok(RequestMemoryPromise {
        workspace,
        fixed_metadata_bytes: runtime
            .sequence_metadata_bytes()?
            .checked_add(empty)
            .ok_or(RuntimeError::SizeOverflow)?,
        metadata_token_bytes: full
            .checked_sub(empty)
            .ok_or(RuntimeError::SizeOverflow)?
            .div_ceil(limit),
    })
}

fn scheduler_request_limits(sessions: usize, batch_size: usize) -> io::Result<(u32, u32)> {
    let active = u32::try_from(sessions)
        .map_err(|_| invalid_data("session limit does not fit the scheduler"))?;
    let batch = u32::try_from(batch_size)
        .map_err(|_| invalid_data("batch size does not fit the scheduler"))?;
    Ok((active, batch.min(active)))
}

fn server_prefill_chunk<B: Backend>(server: &Server<B>) -> Result<u32, Box<dyn Error>> {
    u32::try_from(server.prefill_chunk_tokens)
        .map_err(|_| invalid_data("prefill chunk does not fit the scheduler").into())
}

fn scheduler_now_ns() -> u64 {
    crate::clock::now_ns()
}

fn metrics_memory_topology(topology: PolicyMemoryTopology) -> MetricsMemoryTopology {
    match topology {
        PolicyMemoryTopology::Discrete => MetricsMemoryTopology::Discrete,
        PolicyMemoryTopology::Unified => MetricsMemoryTopology::UnifiedParent,
        PolicyMemoryTopology::Cpu => MetricsMemoryTopology::CpuParent,
    }
}

fn metrics_metadata_bytes(
    max_active_requests: usize,
    max_queued_requests: usize,
    max_output_tokens: usize,
    max_output_bytes: usize,
) -> Result<u64, Box<dyn Error>> {
    let max_in_flight = metrics_in_flight_bound(max_active_requests, max_queued_requests)?;
    let buffers = metrics_buffer_bytes(max_in_flight, max_output_tokens, max_output_bytes)?;
    let histories = metrics_history_bytes(max_in_flight)?;
    let trace = trace_metadata_bytes(max_active_requests)?;
    let total = metadata_sum([
        buffers.0,
        buffers.1,
        buffers.2,
        histories.0,
        histories.1,
        trace,
    ])?;
    host_u64(total)
        .map_err(|error| invalid_data(format!("metrics metadata bound is invalid: {error}")))
        .map_err(Into::into)
}

fn metrics_in_flight_bound(
    max_active_requests: usize,
    max_queued_requests: usize,
) -> Result<usize, Box<dyn Error>> {
    max_active_requests
        .checked_add(max_queued_requests)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| invalid_data("metrics request metadata bound overflowed").into())
}

fn metrics_buffer_bytes(
    max_in_flight: usize,
    max_output_tokens: usize,
    max_output_bytes: usize,
) -> Result<(usize, usize, usize), Box<dyn Error>> {
    let output_slots = max_in_flight
        .checked_add(MAX_TERMINAL_OUTPUTS)
        .ok_or_else(|| invalid_data("metrics output slot bound overflowed"))?;
    Ok((
        metadata_product(max_in_flight, max_output_tokens, size_of::<u64>(), "token")?,
        metadata_product(
            output_slots,
            crate::transport::output_metadata_bytes(),
            1,
            "pressure",
        )?,
        metadata_product(output_slots, max_output_bytes, 1, "output")?,
    ))
}

fn metrics_history_bytes(max_in_flight: usize) -> Result<(usize, usize), Box<dyn Error>> {
    let terminal = metadata_product(
        MAX_TERMINAL_OUTPUTS,
        size_of::<TerminalOutput>(),
        1,
        "terminal",
    )?;
    let collector = collector_metadata_bytes(max_in_flight)
        .map_err(|error| invalid_data(format!("collector metadata bound is invalid: {error}")))?;
    let wire = metrics_response_bytes()
        .checked_mul(2)
        .ok_or_else(|| invalid_data("metrics response bound overflowed"))?;
    let retained = retained_metadata_bytes();
    Ok((terminal, metadata_sum([retained, collector, wire])?))
}

fn metadata_product(
    left: usize,
    right: usize,
    scale: usize,
    label: &str,
) -> Result<usize, Box<dyn Error>> {
    left.checked_mul(right)
        .and_then(|value| value.checked_mul(scale))
        .ok_or_else(|| invalid_data(format!("metrics {label} metadata bound overflowed")).into())
}

fn metadata_sum(values: impl IntoIterator<Item = usize>) -> Result<usize, Box<dyn Error>> {
    values.into_iter().try_fold(0_usize, |total, value| {
        total
            .checked_add(value)
            .ok_or_else(|| invalid_data("metrics metadata bound overflowed").into())
    })
}

fn memory_runtime_error(error: leone::MemoryError) -> RuntimeError {
    RuntimeError::Backend(BackendError::Memory(error))
}

fn sample_server_metrics<B: Backend>(server: &mut Server<B>, reserved_bytes: u64) {
    let parent = server.memory.parent_observation(&server.runtime);
    server.metrics.sample_runtime_with_parent(
        &server.runtime,
        scheduler_now_ns(),
        reserved_bytes,
        parent,
    );
}

fn deadline_ns(deadline: std::time::Instant) -> u64 {
    let remaining = deadline.saturating_duration_since(std::time::Instant::now());
    scheduler_now_ns().saturating_add(u64::try_from(remaining.as_nanos()).unwrap_or(u64::MAX))
}

fn handle_scheduled_get<B: Backend>(
    service: &mut ChatService<B>,
    stream: &mut dyn Write,
    path: &str,
    origin: Option<String>,
) -> Result<(), Box<dyn Error>> {
    if audits::get(service, stream, path, origin.as_deref())? {
        return Ok(());
    }
    if handle_scheduled_debug_get(service, stream, path)? {
        return Ok(());
    }
    handle_scheduled_basic_get(service, stream, path, origin)
}

fn handle_scheduled_basic_get<B: Backend>(
    service: &mut ChatService<B>,
    stream: &mut dyn Write,
    path: &str,
    origin: Option<String>,
) -> Result<(), Box<dyn Error>> {
    match path {
        "/health" => {
            write_json_with_origin(stream, 200, &json!({"status": "ok"}), origin.as_deref())?
        }
        "/v1/models" => write_scheduled_models(service, stream, origin.as_deref())?,
        "/debug/service-trace" => write_scheduled_trace(service, stream, origin.as_deref())?,
        _ => write_error_with_origin(stream, 404, "route not found", origin)?,
    }
    Ok(())
}

fn handle_scheduled_debug_get<B: Backend>(
    service: &mut ChatService<B>,
    stream: &mut dyn Write,
    path: &str,
) -> Result<bool, Box<dyn Error>> {
    if path.starts_with("/debug/service-requests/") {
        write_scheduled_terminal(service, stream, path)?;
        return Ok(true);
    }
    match path {
        "/debug/service-metrics" => write_scheduled_metrics(service, stream)?,
        "/debug/service-identity" => write_scheduled_identity(service, stream)?,
        "/debug/service-capabilities" => write_scheduled_capabilities(stream)?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn write_scheduled_metrics<B: Backend>(
    service: &mut ChatService<B>,
    stream: &mut dyn Write,
) -> Result<(), io::Error> {
    service.executor_mut().drain_transport_observations();
    service.executor().server.metrics.write_response(stream)
}

fn write_scheduled_identity<B: Backend>(
    service: &ChatService<B>,
    stream: &mut dyn Write,
) -> Result<(), io::Error> {
    stream.write_all(&identity_response(&service.executor().server.identity)?)
}

fn write_scheduled_capabilities(stream: &mut dyn Write) -> Result<(), io::Error> {
    write_json_with_origin(
        stream,
        200,
        &json!({
            "schema_version": 1,
            "branch_methods": ["leone_fork_session"]
        }),
        None,
    )
}

fn write_scheduled_terminal<B: Backend>(
    service: &mut ChatService<B>,
    stream: &mut dyn Write,
    path: &str,
) -> Result<(), io::Error> {
    service.executor_mut().drain_transport_observations();
    let request_id = path
        .strip_prefix("/debug/service-requests/")
        .unwrap_or_default();
    stream.write_all(
        &service
            .executor()
            .server
            .metrics
            .terminal_response_bytes(request_id)?,
    )
}

fn write_scheduled_models<B: Backend>(
    service: &ChatService<B>,
    stream: &mut dyn Write,
    origin: Option<&str>,
) -> Result<(), io::Error> {
    write_json_with_origin(
        stream,
        200,
        &json!({
            "object": "list",
            "data": [{
                "id": service.executor().server.model_id,
                "object": "model",
                "owned_by": "local"
            }]
        }),
        origin,
    )
}

fn write_scheduled_trace<B: Backend>(
    service: &mut ChatService<B>,
    stream: &mut dyn Write,
    origin: Option<&str>,
) -> Result<(), io::Error> {
    let reserved = service.scheduler().reserved_kv_bytes();
    let executor = service.executor_mut();
    let response = executor.trace.response(&executor.server.runtime, reserved);
    write_json_with_origin(stream, 200, &response, origin)
}

fn admit_scheduled_chat<B: Backend>(
    service: &mut ChatService<B>,
    stream: OutputSink,
    request_id: RequestId,
    received_at_ns: u64,
    deadline: std::time::Instant,
    cancellation: Cancellation,
    http: &HttpRequest,
) -> Result<(), Box<dyn Error>> {
    service
        .executor_mut()
        .server
        .metrics
        .request_started(request_id, received_at_ns);
    let wire_request_id = new_completion_id();
    let server = &service.executor().server;
    let plan = prepare_chat_plan(server, http, wire_request_id.clone(), |id| {
        active_session_exists(service, id)
    });
    let plan = match plan {
        Ok(plan) => plan,
        Err(error) => {
            let origin = response_origin(server, http);
            let status = if error.is::<SessionBusy>() { 409 } else { 400 };
            return reject_chat(
                service.executor_mut(),
                request_id,
                wire_request_id,
                stream,
                |stream| write_error_with_origin(stream, status, &error.to_string(), origin),
            );
        }
    };
    let spec = scheduled_chat_spec(&service.executor().server, request_id, &plan, deadline);
    let pending = PendingChat {
        plan,
        stream,
        cancellation,
        deadline,
    };
    match spec {
        Ok(spec) => admit_pending_chat(service, spec, pending),
        Err(error) => finish_admission_error(service.executor_mut(), request_id, pending, error),
    }
}

#[cfg(test)]
fn scheduled_request_or_error<T>(
    stream: &mut dyn Write,
    result: Result<T, Box<dyn Error>>,
    origin: Option<String>,
) -> Result<Option<T>, Box<dyn Error>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) => {
            write_error_with_origin(stream, 400, &error.to_string(), origin)?;
            Ok(None)
        }
    }
}

fn prefix_source_for_plan<B: Backend>(server: &Server<B>, plan: &ChatPlan) -> PrefixSource {
    match &plan.source {
        ChatPlanSource::Continue => prefix_source_for_session(server, &plan.session_id),
        ChatPlanSource::PrefixReuse { source_id } => prefix_source_for_session(server, source_id),
        ChatPlanSource::ExplicitFork { .. } => PrefixSource::ForkParent,
    }
}

fn record_chat_plan_metrics<B: Backend>(
    server: &mut Server<B>,
    plan: &ChatPlan,
    prefix_source: PrefixSource,
    fork_source: Option<ForkSource>,
) {
    match &plan.source {
        ChatPlanSource::Continue | ChatPlanSource::PrefixReuse { .. } => server
            .metrics
            .prefix_reuse_observed(prefix_source, plan.prefix_reused_tokens),
        ChatPlanSource::ExplicitFork { .. } => {
            let source = fork_source.unwrap_or(ForkSource::Unavailable);
            let fork_prefix_source = if source == ForkSource::Unavailable {
                PrefixSource::Unavailable
            } else {
                PrefixSource::ForkParent
            };
            server
                .metrics
                .prefix_reuse_observed(fork_prefix_source, plan.prefix_reused_tokens);
        }
    }
}

fn prefix_source_for_session<B: Backend>(server: &Server<B>, session_id: &str) -> PrefixSource {
    if server.sessions.contains_key(session_id) {
        PrefixSource::LiveSession
    } else if server.hibernated.contains_key(session_id) {
        PrefixSource::HibernatedSession
    } else if server.persisted.contains_key(session_id) {
        PrefixSource::PersistedSession
    } else {
        PrefixSource::NewSession
    }
}

fn fork_source_for_session<B: Backend>(server: &Server<B>, session_id: &str) -> ForkSource {
    match prefix_source_for_session(server, session_id) {
        PrefixSource::LiveSession => ForkSource::LiveSession,
        PrefixSource::HibernatedSession => ForkSource::HibernatedSession,
        PrefixSource::PersistedSession => ForkSource::PersistedSession,
        PrefixSource::NewSession | PrefixSource::ForkParent | PrefixSource::Unavailable => {
            ForkSource::Unavailable
        }
    }
}

fn active_session_exists<B: Backend>(service: &ChatService<B>, session_id: &str) -> bool {
    service
        .executor()
        .tasks
        .values()
        .any(|active| active.active_session(session_id).is_some())
}

fn scheduled_chat_spec<B: Backend>(
    server: &Server<B>,
    request_id: RequestId,
    plan: &ChatPlan,
    deadline: std::time::Instant,
) -> Result<RequestSpec, Box<dyn Error>> {
    Ok(RequestSpec {
        memory_plan: None,
        session_state_copies: scheduled_state_copies(server, plan)?,
        decode_width: group_decode_width(
            plan.request.n.unwrap_or(1),
            server.runtime.backend().max_batch_size(),
        )?,
        id: request_id,
        arrival_ns: scheduler_now_ns(),
        prompt_tokens: host_u64(plan.prompt_tokens.len())?,
        prefix_reused_tokens: host_u64(plan.prefix_reused_tokens)?,
        max_output_tokens: host_u64(group_output_budget(
            plan.options.max_tokens,
            plan.request.n.unwrap_or(1),
        )?)?,
        priority: 1,
        deadline_ns: Some(deadline_ns(deadline)),
    })
}

fn group_decode_width(
    choices: usize,
    max_batch_size: NonZeroUsize,
) -> io::Result<std::num::NonZeroU32> {
    let width = u32::try_from(choices.min(max_batch_size.get()))
        .map_err(|_| invalid_data("decode width does not fit the scheduler"))?;
    std::num::NonZeroU32::new(width).ok_or_else(|| invalid_data("decode width must be nonzero"))
}

fn scheduled_state_copies<B: Backend>(
    server: &Server<B>,
    plan: &ChatPlan,
) -> Result<std::num::NonZeroU64, Box<dyn Error>> {
    let choices = std::num::NonZeroU64::new(host_u64(plan.request.n.unwrap_or(1))?)
        .ok_or_else(|| invalid_data("choice count must be nonzero"))?;
    session_state_copies(
        &server.runtime,
        choices,
        prefill_has_source(server, plan),
        wakes_fork_parent(server, plan),
        retains_branch_checkpoint(server, plan),
    )
}

fn session_state_copies<B: Backend>(
    runtime: &Runtime<B>,
    choices: std::num::NonZeroU64,
    prefill_has_source: bool,
    wakes_fork_parent: bool,
    retains_branch_checkpoint: bool,
) -> Result<std::num::NonZeroU64, Box<dyn Error>> {
    let decode_candidate = runtime.model().session_state_bytes()? != 0;
    let extra = if choices.get() == 1 {
        u64::from(decode_candidate || prefill_has_source) + u64::from(wakes_fork_parent)
    } else {
        1 + u64::from(decode_candidate || retains_branch_checkpoint)
    };
    choices
        .checked_add(extra)
        .ok_or_else(|| RuntimeError::SizeOverflow.into())
}

fn wakes_fork_parent<B: Backend>(server: &Server<B>, plan: &ChatPlan) -> bool {
    match &plan.source {
        ChatPlanSource::ExplicitFork { parent_id } => server.hibernated.contains_key(parent_id),
        _ => false,
    }
}

fn restored_kv_bytes<B: Backend>(server: &Server<B>, plan: &ChatPlan) -> Result<u64, RuntimeError> {
    let source_id = match &plan.source {
        ChatPlanSource::Continue => &plan.session_id,
        ChatPlanSource::ExplicitFork { parent_id } => parent_id,
        ChatPlanSource::PrefixReuse { .. } => return Ok(0),
    };
    server
        .hibernated
        .get(source_id)
        .map(|stored| server.runtime.wake_kv_bytes(&stored.generation))
        .transpose()
        .map(|bytes| bytes.unwrap_or(0))
}

fn prefill_has_source<B: Backend>(server: &Server<B>, plan: &ChatPlan) -> bool {
    match plan.source {
        ChatPlanSource::Continue => retains_branch_checkpoint(server, plan),
        ChatPlanSource::ExplicitFork { .. } | ChatPlanSource::PrefixReuse { .. } => true,
    }
}

fn retains_branch_checkpoint<B: Backend>(server: &Server<B>, plan: &ChatPlan) -> bool {
    if !matches!(plan.source, ChatPlanSource::Continue)
        || server.session_discard_pending(&plan.session_id)
    {
        return false;
    }
    server
        .sessions
        .get(&plan.session_id)
        .is_some_and(|stored| !stored.generation.is_empty())
        || server.hibernated.contains_key(&plan.session_id)
}

fn admit_pending_chat<B: Backend>(
    service: &mut ChatService<B>,
    spec: RequestSpec,
    pending: PendingChat,
) -> Result<(), Box<dyn Error>> {
    let request_id = spec.id;
    let mut admission = ChatAdmission {
        pending: RefCell::new(Some(pending)),
        host_bytes: 0,
    };
    let outcome = try_admit_pending_chat(service, spec, &mut admission);
    let take_pending = || {
        admission
            .pending
            .borrow_mut()
            .take()
            .expect("failed admission retains its response")
    };
    match outcome {
        Ok(AdmissionOutcome::Admitted { .. }) => Ok(()),
        Ok(AdmissionOutcome::Rejected { reason }) => {
            let pending = take_pending();
            reject_chat(
                service.executor_mut(),
                request_id,
                pending.plan.completion_id,
                pending.stream,
                |stream| {
                    write_admission_rejection_with_origin(
                        stream,
                        reason,
                        pending.plan.cors_origin.as_deref(),
                    )
                },
            )
        }
        Err(error) => {
            finish_admission_error(service.executor_mut(), request_id, take_pending(), error)
        }
    }
}

fn try_admit_pending_chat<B: Backend>(
    service: &mut ChatService<B>,
    mut spec: RequestSpec,
    admission: &mut ChatAdmission,
) -> Result<AdmissionOutcome, Box<dyn Error>> {
    let protected = {
        let pending = admission.pending.borrow();
        let pending = pending
            .as_ref()
            .ok_or_else(|| invalid_data("chat admission was already consumed"))?;
        let scheduler = service.scheduler();
        let server = &service.executor().server;
        scheduler.bind_memory_ledger(server.memory.session_memory.clone())?;
        let metadata = scheduler.policy().request_memory;
        let plan = session_admission_plan(server, &pending.plan, metadata)?;
        admission.host_bytes = hybrid_host_bytes(
            server,
            &pending.plan,
            metadata,
            spec.session_state_copies,
            plan.source_metadata_bytes,
        )?;
        spec.memory_plan = Some(plan);
        plan_source_ids(&pending.plan)
    };
    reclaim_kv_for_admission(service, &spec, &protected)?;
    Ok(service.admit(spec, admission, scheduler_now_ns())?)
}

/// Hibernates idle residents, least recently used first, while `spec` would fail on KV capacity.
///
/// Each victim earns one admission retry. Requests lease their sessions out of the
/// resident table, so an in-flight session is never a victim. The sources of the
/// admitted plan stay resident, and so does every session that shares KV storage while
/// any request is in flight.
fn reclaim_kv_for_admission<B: Backend>(
    service: &mut ChatService<B>,
    spec: &RequestSpec,
    protected: &[String; 2],
) -> Result<(), Box<dyn Error>> {
    while matches!(
        service
            .scheduler()
            .check_admission(spec, scheduler_now_ns())?,
        AdmissionOutcome::Rejected {
            reason: AdmissionReject::KvCapacity
        }
    ) {
        let Some(victim) = admission_victim(service.executor(), protected) else {
            break;
        };
        service
            .executor_mut()
            .server
            .hibernate_for_admission(&victim, protected)?;
    }
    Ok(())
}

/// Returns the session ids that `plan` reads: its own session and its fork or prefix source.
fn plan_source_ids(plan: &ChatPlan) -> [String; 2] {
    let source = match &plan.source {
        ChatPlanSource::ExplicitFork { parent_id } => parent_id.as_str(),
        ChatPlanSource::PrefixReuse { source_id } => source_id.as_str(),
        ChatPlanSource::Continue => plan.session_id.as_str(),
    };
    [plan.session_id.clone(), source.to_owned()]
}

/// Returns the least recently used resident that admission may hibernate.
///
/// A resident without live device state, such as a restored checkpoint, holds no KV and
/// cannot hibernate, so selection passes over it.
fn admission_victim<B: Backend>(
    executor: &ServerExecutor<B>,
    protected: &[String; 2],
) -> Option<String> {
    let in_flight = !executor.tasks.is_empty();
    executor
        .server
        .sessions
        .iter()
        .filter(|(id, _)| !protected.contains(id))
        .filter(|(id, _)| !executor.server.session_discard_pending(id))
        .filter(|(_, stored)| stored.generation.has_live_state())
        .filter(|(_, stored)| {
            !in_flight || !stored.generation.kv_spans().iter().any(|span| span.shared)
        })
        .min_by(|(left_id, left), (right_id, right)| {
            (left.last_used, left_id.as_str()).cmp(&(right.last_used, right_id.as_str()))
        })
        .map(|(id, _)| id.clone())
}

/// The scheduler counts output tokens across the group. Each child stores one transcript.
fn hybrid_host_bytes<B: Backend>(
    server: &Server<B>,
    plan: &ChatPlan,
    metadata: RequestMemoryPromise,
    copies: std::num::NonZeroU64,
    source_bytes: u64,
) -> Result<u64, Box<dyn Error>> {
    if server.runtime.sequence_metadata_bytes()? == 0 {
        return Ok(0);
    }
    metadata
        .metadata_bytes(host_u64(request_metadata_context(plan)?)?)
        .and_then(|bytes| bytes.checked_mul(copies.get()))
        .and_then(|bytes| bytes.checked_add(source_bytes))
        .ok_or_else(|| RuntimeError::SizeOverflow.into())
}

fn session_admission_plan<B: Backend>(
    server: &Server<B>,
    plan: &ChatPlan,
    metadata: RequestMemoryPromise,
) -> Result<SessionMemoryPlan, Box<dyn Error>> {
    let children = std::num::NonZeroU64::new(host_u64(plan.request.n.unwrap_or(1))?)
        .ok_or_else(|| invalid_data("choice count must be nonzero"))?;
    Ok(SessionMemoryPlan {
        children,
        restored_kv_bytes: restored_kv_bytes(server, plan)?,
        source_metadata_bytes: source_metadata_bytes(server, plan, metadata)?,
    })
}

/// Returns the host metadata bytes that the request's source leases need beyond the promise.
///
/// Each state copy promises `metadata` at the request context. A fork or prefix reuse leases
/// at the source history when it exceeds the request context. A woken fork parent grows its
/// own lease to its history, and a woken Continue reserves the larger of its wake metadata and
/// the request context. A persisted archive reports no history before its blob loads, so a
/// restore leases at the context limit and also charges its restore buffers (see
/// `persisted_restore_bytes`). Zero for a resident Continue or a new session.
fn source_metadata_bytes<B: Backend>(
    server: &Server<B>,
    plan: &ChatPlan,
    metadata: RequestMemoryPromise,
) -> Result<u64, Box<dyn Error>> {
    let context = request_metadata_context(plan)?;
    let promised = metadata
        .metadata_bytes(host_u64(context)?)
        .ok_or(RuntimeError::SizeOverflow)?;
    let restore = if restores_persisted_source(server, plan)? {
        persisted_restore_bytes(server)?
    } else {
        0
    };
    let sequence = server.runtime.sequence_metadata_bytes()?;
    source_leases(server, plan, context)?
        .into_iter()
        .filter(|lease| *lease != 0)
        .try_fold(restore, |total, lease| {
            let gap = lease.checked_add(sequence)?.saturating_sub(promised);
            total.checked_add(gap)
        })
        .ok_or_else(|| RuntimeError::SizeOverflow.into())
}

/// Returns the metadata leases that the request takes for its source session.
fn source_leases<B: Backend>(
    server: &Server<B>,
    plan: &ChatPlan,
    context: usize,
) -> Result<[u64; 2], Box<dyn Error>> {
    Ok(match &plan.source {
        ChatPlanSource::Continue => [continue_lease(server, &plan.session_id, context)?, 0],
        ChatPlanSource::PrefixReuse { source_id } => [source_lease(server, source_id, context)?, 0],
        ChatPlanSource::ExplicitFork { parent_id } => [
            source_lease(server, parent_id, context)?,
            woken_parent_lease(server, parent_id, context)?,
        ],
    })
}

/// Returns the bytes a restore charges to the request besides its metadata lease.
///
/// The session reference read and parse buffers, the archive blob read, and the archive restore
/// reservation all overlap. The blob size is bounded by the store's archive limit.
fn persisted_restore_bytes<B: Backend>(server: &Server<B>) -> Result<u64, Box<dyn Error>> {
    let archive_limit = server
        .session_store
        .as_ref()
        .map_or(0, SessionStore::archive_limit);
    let archive = session_archive_restore_bound(archive_limit)?;
    (MAX_SESSION_REFERENCE_BYTES + SESSION_REFERENCE_PARSE_BYTES)
        .checked_add(archive_limit)
        .and_then(|bytes| bytes.checked_add(archive))
        .ok_or_else(|| RuntimeError::SizeOverflow.into())
}

/// Returns whether the request restores its session or fork parent from the session store.
fn restores_persisted_source<B: Backend>(
    server: &Server<B>,
    plan: &ChatPlan,
) -> Result<bool, Box<dyn Error>> {
    let source_id = match &plan.source {
        ChatPlanSource::Continue => &plan.session_id,
        ChatPlanSource::ExplicitFork { parent_id } => parent_id,
        ChatPlanSource::PrefixReuse { .. } => return Ok(false),
    };
    Ok(!server.sessions.contains_key(source_id)
        && !server.hibernated.contains_key(source_id)
        && server.has_persisted_session(source_id)?)
}

/// Returns the metadata lease bytes of a request that forks or reuses `source_id`.
fn source_lease<B: Backend>(
    server: &Server<B>,
    source_id: &str,
    context: usize,
) -> Result<u64, Box<dyn Error>> {
    let history = if let Some(stored) = server.sessions.get(source_id) {
        stored.generation.evaluated_tokens().len()
    } else if let Some(stored) = server.hibernated.get(source_id) {
        stored.generation.evaluated_tokens().len()
    } else if server.has_persisted_session(source_id)? {
        // Sound because `load_persisted_archive` rejects a history above the context limit.
        server.context_limit
    } else {
        return Ok(0);
    };
    Ok(server
        .runtime
        .resident_metadata_bound(context.max(history))?)
}

/// Returns the metadata lease bytes of a Continue that wakes or restores `session_id`.
fn continue_lease<B: Backend>(
    server: &Server<B>,
    session_id: &str,
    context: usize,
) -> Result<u64, Box<dyn Error>> {
    if server.sessions.contains_key(session_id) {
        return Ok(0);
    }
    let runtime = &server.runtime;
    if let Some(stored) = server.hibernated.get(session_id) {
        let wake = runtime.wake_metadata_bytes(&stored.generation)?;
        return Ok(wake.max(runtime.resident_metadata_bound(context)?));
    }
    if server.has_persisted_session(session_id)? {
        // Sound because `load_persisted_archive` rejects a history above the context limit.
        return Ok(runtime.resident_metadata_bound(server.context_limit.max(context))?);
    }
    Ok(0)
}

/// Returns the lease bytes that a hibernated fork parent holds once it wakes and turns resident.
fn woken_parent_lease<B: Backend>(
    server: &Server<B>,
    parent_id: &str,
    context: usize,
) -> Result<u64, RuntimeError> {
    let Some(stored) = server.hibernated.get(parent_id) else {
        return Ok(0);
    };
    let runtime = &server.runtime;
    let history = stored.generation.evaluated_tokens().len();
    Ok(runtime
        .wake_metadata_bytes(&stored.generation)?
        .max(runtime.resident_metadata_bound(context)?)
        .max(runtime.resident_metadata_bound(history)?))
}

fn record_rejected_chat<B: Backend>(
    executor: &mut ServerExecutor<B>,
    request_id: RequestId,
    wire_request_id: &str,
    failed: bool,
    delivery_status: DeliveryStatus,
) {
    executor.server.metrics.request_finished_with_wire_id(
        request_id,
        wire_request_id,
        TerminalObservation {
            completed_at_ns: scheduler_now_ns(),
            status: RequestStatus::Rejected,
            cause: if failed {
                TerminalCause::AdmissionFailure
            } else {
                TerminalCause::Rejected
            },
            disconnected: false,
            failed,
            reclaimed: true,
            delivery_status,
        },
    );
}

fn reject_chat<B: Backend>(
    executor: &mut ServerExecutor<B>,
    request_id: RequestId,
    wire_request_id: String,
    mut stream: OutputSink,
    write: impl FnOnce(&mut OutputSink) -> io::Result<()>,
) -> Result<(), Box<dyn Error>> {
    record_rejected_chat(
        executor,
        request_id,
        &wire_request_id,
        false,
        DeliveryStatus::NotAttempted,
    );
    let result = write(&mut stream);
    executor
        .server
        .metrics
        .update_delivery_status(&wire_request_id, response_delivery_status(&result, &stream));
    executor.retain_terminal_output(request_id, wire_request_id, stream);
    Ok(result?)
}

fn finish_admission_error<B: Backend>(
    executor: &mut ServerExecutor<B>,
    request_id: RequestId,
    pending: PendingChat,
    error: Box<dyn Error>,
) -> Result<(), Box<dyn Error>> {
    let mut stream = pending.stream;
    let wire_request_id = pending.plan.completion_id;
    let previous = pending_delivery_status(&stream);
    let delivery_status = if previous == DeliveryStatus::NotAttempted && !stream.is_cancelled() {
        let capacity = session_lease_capacity_error(error.as_ref());
        let result =
            write_session_lease_error_with_origin(&mut stream, capacity, pending.plan.cors_origin);
        response_delivery_status(&result, &stream)
    } else {
        previous
    };
    record_rejected_chat(
        executor,
        request_id,
        &wire_request_id,
        true,
        delivery_status,
    );
    executor.retain_terminal_output(request_id, wire_request_id, stream);
    Err(error)
}

#[derive(Debug, thiserror::Error)]
#[error("the requested Leone session is already running")]
struct SessionBusy;

fn prepare_chat_plan<B: Backend>(
    server: &Server<B>,
    http: &HttpRequest,
    completion_id: String,
    active: impl Fn(&str) -> bool,
) -> Result<ChatPlan, Box<dyn Error>> {
    let (request, stop_sequences, prompt_tokens) = parse_chat_plan_input(server, http)?;
    let options = chat_plan_options(server, &request, &prompt_tokens)?;
    let requested_session = requested_chat_session(&request, http);
    let parent = request.leone_fork_session.as_deref();
    if parent.is_some() && parent == requested_session {
        return Err(invalid_data("a fork must use a new session identifier").into());
    }
    // A running request leases its store reference. Cached metadata can still name it.
    if requested_session.is_some_and(&active) || parent.is_some_and(active) {
        return Err(SessionBusy.into());
    }
    let (session_id, source) =
        chat_plan_session(server, requested_session, parent, &prompt_tokens, &options)?;
    let prefix_reused_tokens =
        scheduler_prefix_reused_tokens(server, &session_id, &source, &prompt_tokens, &options)?;
    let request_sha256 = sha256_bytes(&http.body);
    let created = unix_seconds()?;
    Ok(ChatPlan {
        request,
        stop_sequences,
        prompt_tokens,
        options,
        session_id,
        source,
        prefix_reused_tokens,
        request_sha256,
        created,
        completion_id,
        cors_origin: response_origin(server, http),
    })
}

fn new_completion_id() -> String {
    format!("chatcmpl-{}", Uuid::new_v4().simple())
}

fn scheduler_prefix_reused_tokens<B: Backend>(
    server: &Server<B>,
    session_id: &str,
    source: &ChatPlanSource,
    prompt_tokens: &[u32],
    options: &GenerateOptions,
) -> Result<usize, RuntimeError> {
    let id = match source {
        ChatPlanSource::Continue => session_id,
        ChatPlanSource::ExplicitFork { parent_id } => parent_id,
        ChatPlanSource::PrefixReuse { source_id } => source_id,
    };
    if server.session_discard_pending(id) {
        return Ok(0);
    }
    let Some(stored) = server.sessions.get(id) else {
        // Host wake and archive replay receive no physical credit before leasing.
        return Ok(0);
    };
    server
        .runtime
        .reusable_prefill_tokens(&stored.generation, prompt_tokens, options)
}

fn parse_chat_plan_input<B: Backend>(
    server: &Server<B>,
    http: &HttpRequest,
) -> Result<ChatPlanInput, Box<dyn Error>> {
    reject_duplicate_json_keys(&http.body)?;
    let request: ChatRequest = serde_json::from_slice(&http.body)?;
    validate_session_identifiers(&request, http)?;
    validate_choices(&request, server.max_choices)?;
    validate_chat_request_with_registry_id(
        &request,
        &server.model_id,
        server.registry_model_id.as_deref(),
    )?;
    let stop_sequences = request_stop_sequences(&request)?;
    let model = server.runtime.model();
    let prompt_tokens = request_prompt_tokens(model.tokenizer(), model.config(), &request)?;
    Ok((request, stop_sequences, prompt_tokens))
}

fn request_prompt_tokens(
    tokenizer: &leone::Tokenizer,
    config: &leone::ModelConfig,
    request: &ChatRequest,
) -> Result<Vec<u32>, RuntimeError> {
    if config.architecture == leone::ModelArchitecture::Qwen35 {
        if request.leone_template == ChatTemplateMode::Legacy {
            return Err(RuntimeError::token_callback(
                "Qwen3.5 requires the official chat template",
            ));
        }
        return qwen35_chat::prompt_tokens(tokenizer, config, request);
    }
    validate_dense_reasoning(request)?;
    chat_tokens(
        tokenizer,
        config.architecture,
        &request.messages,
        request.tools.as_deref(),
        request.tool_choice.as_ref(),
        ChatTemplateOptions {
            mode: request.leone_template,
            add_generation_prompt: request.add_generation_prompt.unwrap_or(true),
        },
    )
}

fn validate_dense_reasoning(request: &ChatRequest) -> Result<(), RuntimeError> {
    if request.enable_thinking.is_some()
        || request.reasoning_effort.is_some()
        || request.preserve_thinking.is_some()
    {
        return Err(RuntimeError::token_callback(
            "reasoning controls require Qwen3.5",
        ));
    }
    if request
        .messages
        .iter()
        .any(|message| message.reasoning_content.is_some())
    {
        return Err(RuntimeError::token_callback(
            "message reasoning_content requires Qwen3.5",
        ));
    }
    Ok(())
}

fn official_llama_tool_header_token(
    request: &ChatRequest,
    architecture: leone::ModelArchitecture,
    header_token: Option<u32>,
) -> Option<u32> {
    if request.leone_template == ChatTemplateMode::Official
        && architecture == leone::ModelArchitecture::Llama
        && effective_tool_mode(request)
    {
        header_token
    } else {
        None
    }
}

fn chat_plan_options<B: Backend>(
    server: &Server<B>,
    request: &ChatRequest,
    prompt_tokens: &[u32],
) -> Result<GenerateOptions, Box<dyn Error>> {
    let mut options = chat_plan_base_options(server, request, prompt_tokens)?;
    configure_chat_plan_options(server, request, &mut options)?;
    Ok(options)
}

fn chat_plan_base_options<B: Backend>(
    server: &Server<B>,
    request: &ChatRequest,
    prompt_tokens: &[u32],
) -> Result<GenerateOptions, Box<dyn Error>> {
    let max_tokens = chat_output_budget(request, prompt_tokens.len(), server.context_limit)?;
    let mut options = GenerateOptions::greedy(max_tokens);
    options.decode_execution = crate::decode_execution_for_runtime(&server.runtime, false);
    Ok(options)
}

/// Resolves the serve context limit and sizes every runtime sequence to it.
fn apply_serve_context_limit<B: Backend>(
    runtime: &mut Runtime<B>,
    requested: Option<usize>,
) -> Result<usize, Box<dyn Error>> {
    let limit = serve_context_limit(requested, runtime.model().config().context_length)?;
    runtime.set_sequence_context_limit(
        NonZeroUsize::new(limit).ok_or_else(|| invalid_data("context limit is zero"))?,
    )?;
    Ok(limit)
}

fn serve_context_limit(requested: Option<usize>, model_limit: usize) -> Result<usize, io::Error> {
    let limit = requested.unwrap_or(model_limit);
    if limit == 0 || limit > model_limit {
        return Err(invalid_data(
            "context limit must be nonzero and at most the model context",
        ));
    }
    Ok(limit)
}

fn chat_output_budget(
    request: &ChatRequest,
    prompt_tokens: usize,
    capacity: usize,
) -> Result<usize, io::Error> {
    let max_tokens = request
        .max_completion_tokens
        .or(request.max_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS);
    if max_tokens == 0 {
        return Err(invalid_data("max_tokens must be nonzero"));
    }
    let remaining = capacity
        .checked_sub(prompt_tokens)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| invalid_data("the chat prompt exceeds the configured context limit"))?;
    if max_tokens > remaining {
        return Err(invalid_data(
            "requested output exceeds the configured context limit",
        ));
    }
    Ok(max_tokens)
}

fn configure_chat_plan_options<B: Backend>(
    server: &Server<B>,
    request: &ChatRequest,
    options: &mut GenerateOptions,
) -> Result<(), Box<dyn Error>> {
    options.kv_cache_dtype = server.kv_cache_dtype;
    options.seed = request.seed.unwrap_or(0);
    options.sampler = sampler(request)?;
    options.penalties = penalties(request)?;
    options.mirostat = mirostat(request)?;
    options.output_constraint = response_constraint(request.response_format.as_ref())?;
    options.speculation = if options.output_constraint.is_some() {
        Speculation::Disabled
    } else {
        speculation(request)?
    };
    if chat_speculation_notice(server, request)?.is_some() {
        options.speculation = Speculation::Disabled;
    }
    apply_chat_execution_plan(server, options);
    validate_chat_decode_execution(
        server.runtime.model().config().architecture,
        options.decode_execution,
    )?;
    options.prefill_chunk_tokens = server.prefill_chunk_tokens;
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum SpeculationDisabledReason {
    OutputConstraint,
    StopSequences,
    ToolTermination,
    ModelArchitecture,
}

fn chat_speculation_blocker(
    request: &ChatRequest,
    architecture: leone::ModelArchitecture,
    header_token: Option<u32>,
) -> Result<Option<SpeculationDisabledReason>, io::Error> {
    if response_constraint(request.response_format.as_ref())?.is_some() {
        return Ok(Some(SpeculationDisabledReason::OutputConstraint));
    }
    if !request_stop_sequences(request)?.is_empty() {
        return Ok(Some(SpeculationDisabledReason::StopSequences));
    }
    if official_llama_tool_header_token(request, architecture, header_token).is_some() {
        return Ok(Some(SpeculationDisabledReason::ToolTermination));
    }
    Ok((architecture == leone::ModelArchitecture::Qwen35)
        .then_some(SpeculationDisabledReason::ModelArchitecture))
}

fn chat_speculation_notice<B: Backend>(
    server: &Server<B>,
    request: &ChatRequest,
) -> Result<Option<SpeculationDisabledReason>, io::Error> {
    if request.draft_tokens.is_none() && request.adaptive_speculation != Some(true) {
        return Ok(None);
    }
    let model = server.runtime.model();
    let header_token = model.tokenizer().token_id(LLAMA_HEADER_START).ok();
    chat_speculation_blocker(request, model.config().architecture, header_token)
}

#[cfg(feature = "cuda")]
fn apply_chat_execution_plan<B: Backend>(server: &Server<B>, options: &mut GenerateOptions) {
    if let Some(plan) = server.execution_plan {
        plan.apply(options);
    }
}

#[cfg(not(feature = "cuda"))]
fn apply_chat_execution_plan<B: Backend>(_server: &Server<B>, _options: &mut GenerateOptions) {}

fn validate_chat_decode_execution(
    architecture: leone::ModelArchitecture,
    execution: DecodeExecution,
) -> Result<(), io::Error> {
    if execution == DecodeExecution::Graph && !architecture.decode_graph_supported() {
        return Err(invalid_data(
            "the selected model architecture does not support graph decode",
        ));
    }
    Ok(())
}

fn requested_chat_session<'a>(request: &'a ChatRequest, http: &'a HttpRequest) -> Option<&'a str> {
    request
        .leone_session
        .as_deref()
        .or_else(|| http.headers.get("x-leone-session").map(String::as_str))
}

fn validate_session_identifiers(
    request: &ChatRequest,
    http: &HttpRequest,
) -> Result<(), io::Error> {
    let header_session = http.headers.get("x-leone-session").map(String::as_str);
    for (name, value) in [
        ("leone_session", request.leone_session.as_deref()),
        ("leone_fork_session", request.leone_fork_session.as_deref()),
        ("x-leone-session", header_session),
    ] {
        if let Some(value) = value {
            validate_session_identifier(name, value)?;
        }
    }
    if let (Some(body), Some(header)) = (request.leone_session.as_deref(), header_session) {
        if body != header {
            return Err(invalid_data(
                "leone_session and x-leone-session must match when both are set",
            ));
        }
    }
    Ok(())
}

fn chat_plan_session<B: Backend>(
    server: &Server<B>,
    requested_session: Option<&str>,
    fork_parent: Option<&str>,
    prompt_tokens: &[u32],
    options: &GenerateOptions,
) -> Result<(String, ChatPlanSource), Box<dyn Error>> {
    if let Some(parent_id) = fork_parent {
        return fork_chat_session(server, requested_session, parent_id);
    }
    if let Some(session_id) = requested_session {
        return Ok((session_id.to_owned(), ChatPlanSource::Continue));
    }
    let session_id = Uuid::new_v4().to_string();
    let source = server
        .select_session(prompt_tokens, options)?
        .map(|source_id| ChatPlanSource::PrefixReuse { source_id })
        .unwrap_or(ChatPlanSource::Continue);
    Ok((session_id, source))
}

fn fork_chat_session<B: Backend>(
    server: &Server<B>,
    requested_session: Option<&str>,
    parent_id: &str,
) -> Result<(String, ChatPlanSource), Box<dyn Error>> {
    if parent_id.is_empty() {
        return Err(invalid_data("leone_fork_session must not be empty").into());
    }
    let session_id = requested_session
        .map(str::to_owned)
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    if server.session_discard_pending(parent_id) {
        return Err(invalid_data("the fork parent session cleanup is pending").into());
    }
    if server_has_session_identity(server, &session_id)? {
        return Err(invalid_data("a fork must not replace an existing session").into());
    }
    if !server_has_session_identity(server, parent_id)? {
        return Err(invalid_data("the fork parent session does not exist").into());
    }
    Ok((
        session_id,
        ChatPlanSource::ExplicitFork {
            parent_id: parent_id.to_owned(),
        },
    ))
}

fn server_has_session_identity<B: Backend>(
    server: &Server<B>,
    session_id: &str,
) -> Result<bool, Box<dyn Error>> {
    Ok(server.sessions.contains_key(session_id)
        || server.hibernated.contains_key(session_id)
        || server.has_persisted_session(session_id)?)
}

fn parse_request_tool_arguments(arguments: &str) -> Result<Value, RuntimeError> {
    reject_duplicate_json_keys(arguments.as_bytes())
        .map_err(|error| RuntimeError::token_callback(error.to_string()))?;
    let value: Value = serde_json::from_str(arguments)
        .map_err(|_| RuntimeError::token_callback("tool call arguments must be JSON"))?;
    if !value.is_object() {
        return Err(RuntimeError::token_callback(
            "tool call arguments must be a JSON object",
        ));
    }
    Ok(value)
}

fn write_session_lease_error_with_origin<W: Write + ?Sized>(
    stream: &mut W,
    capacity: bool,
    origin: Option<String>,
) -> io::Result<()> {
    let (status, error) = if capacity {
        (
            429,
            json!({
                "message": "the server cannot admit this request",
                "type": "server_overloaded",
                "code": "session-capacity"
            }),
        )
    } else {
        (
            500,
            json!({
                "message": SESSION_PREPARATION_ERROR,
                "type": "server_error"
            }),
        )
    };
    write_json_with_origin(stream, status, &json!({"error": error}), origin.as_deref())
}

#[cfg(test)]
fn write_admission_rejection<W: Write + ?Sized>(
    stream: &mut W,
    reason: AdmissionReject,
) -> io::Result<()> {
    write_admission_rejection_with_origin(stream, reason, None)
}

fn write_admission_rejection_with_origin<W: Write + ?Sized>(
    stream: &mut W,
    reason: AdmissionReject,
    origin: Option<&str>,
) -> io::Result<()> {
    write_json_with_origin(
        stream,
        429,
        &json!({
            "error": {
                "message": "the server cannot admit this request",
                "type": "server_overloaded",
                "code": admission_rejection_code(reason)
            }
        }),
        origin,
    )
}

fn admission_rejection_code(reason: AdmissionReject) -> &'static str {
    match reason {
        AdmissionReject::ActiveLimit => "active-limit",
        AdmissionReject::QueueLimit => "queue-limit",
        AdmissionReject::KvCapacity => "kv-capacity",
        AdmissionReject::PromptLimit => "prompt-limit",
        AdmissionReject::OutputLimit => "output-limit",
        AdmissionReject::DecodeWidthLimit => "decode-width-limit",
        AdmissionReject::InvalidPrefix => "invalid-prefix",
        AdmissionReject::InvalidPriority => "invalid-priority",
        AdmissionReject::ExpiredDeadline => "expired-deadline",
    }
}

fn response_origin<B: Backend>(server: &Server<B>, request: &HttpRequest) -> Option<String> {
    let origin = request.headers.get("origin")?;
    if server.cors_origins.iter().any(|allowed| allowed == origin)
        || server.proxy_origin.as_deref() == Some(origin)
    {
        Some(origin.clone())
    } else {
        None
    }
}

fn request_client_identity(
    request: &HttpRequest,
    peer_addr: SocketAddr,
    trusted_proxy_ips: &[IpAddr],
) -> IpAddr {
    let peer = canonical_ip(peer_addr.ip());
    let trusted = trusted_proxy_ips
        .iter()
        .copied()
        .map(canonical_ip)
        .collect::<Vec<_>>();
    if !trusted.contains(&peer) {
        return peer;
    }
    let Some(forwarded) = request.headers.get("x-forwarded-for") else {
        return peer;
    };
    for value in forwarded.split(',').rev() {
        let Ok(identity) = value.trim().parse::<IpAddr>() else {
            return peer;
        };
        let identity = canonical_ip(identity);
        if !trusted.contains(&identity) {
            return identity;
        }
    }
    peer
}

fn prefix_candidate_is_better(
    candidate: (usize, u64, &str),
    incumbent: (usize, u64, &str),
) -> bool {
    candidate.0 > incumbent.0
        || (candidate.0 == incumbent.0
            && (candidate.1 > incumbent.1
                || (candidate.1 == incumbent.1 && candidate.2 < incumbent.2)))
}

fn host_u64(value: usize) -> Result<u64, io::Error> {
    u64::try_from(value).map_err(|_| invalid_data("token count exceeds u64"))
}

fn unix_seconds() -> Result<u64, io::Error> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .map_err(|_| invalid_data("system clock is before 1970"))
}

fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn invalid_json(error: serde_json::Error) -> io::Error {
    invalid_data(error.to_string())
}

#[cfg(test)]
pub(crate) use leone::test_support::cpu_fixture as cpu_fixture_support;

fn is_disconnected(error: &(dyn Error + 'static)) -> bool {
    error
        .downcast_ref::<io::Error>()
        .map(|error| {
            matches!(
                error.kind(),
                io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionReset
                    | io::ErrorKind::ConnectionAborted
            )
        })
        .unwrap_or(false)
}

fn is_transport_failure(error: &(dyn Error + 'static)) -> bool {
    error.downcast_ref::<io::Error>().is_some_and(|error| {
        matches!(
            error.kind(),
            io::ErrorKind::BrokenPipe
                | io::ErrorKind::ConnectionReset
                | io::ErrorKind::ConnectionAborted
                | io::ErrorKind::TimedOut
                | io::ErrorKind::WouldBlock
                | io::ErrorKind::WriteZero
        )
    })
}
