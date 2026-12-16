use super::{
    active_session_exists, discard_response_session, invalid_data, invalid_json,
    persist_chat_session, reject_duplicate_json_keys, response_origin, server_has_session_identity,
    session_lease_capacity_error, write_error_with_origin, write_json_with_origin, ChatService,
    HttpRequest, OutputSink, Server, SessionReferenceLease, StoredSession,
    SESSION_PREPARATION_ERROR,
};
use crate::sessions::{
    validate_session_identifier, Action, ForkRequest, PersistenceState, SessionInfo,
    SessionRequest, SessionState, MAX_SESSION_ID_BYTES,
};
use leone::Backend;
use leone_receipt::sha256_bytes;
use serde::Serialize;
use serde_json::json;
use std::collections::HashSet;
use std::error::Error;
use std::io::{self, Write};

const MAX_CONTROL_BODY_BYTES: usize = 1024;

pub(super) fn handle<B: Backend>(
    service: &mut ChatService<B>,
    http: &HttpRequest,
    output: &OutputSink,
) -> Result<bool, Box<dyn Error>> {
    if http.path == "/v1/leone/sessions/fork" {
        let origin = response_origin(&service.executor().server, http);
        handle_fork(service, &http.body, &mut output.clone(), origin)?;
        return Ok(true);
    }
    let Some(action) = Action::from_path(&http.path) else {
        return Ok(false);
    };
    let mut output = output.clone();
    let origin = response_origin(&service.executor().server, http);
    let request = match parse_request(&http.body) {
        Ok(request) => request,
        Err(error) => {
            write_error_with_origin(&mut output, 400, &error.to_string(), origin)?;
            return Ok(true);
        }
    };
    match execute(service, action, &request.session_id) {
        Ok(info) => write_json_with_origin(&mut output, 200, &info, origin.as_deref())?,
        Err(error) => error.write(&mut output, origin.as_deref())?,
    }
    Ok(true)
}

#[derive(Serialize)]
struct ForkResponse {
    schema_version: u32,
    parent: String,
    position: usize,
    children: Vec<SessionInfo>,
}

enum ForkError {
    Control(ControlError),
    Preparation(Box<dyn Error>),
}

impl From<Box<dyn Error>> for ForkError {
    fn from(error: Box<dyn Error>) -> Self {
        Self::Preparation(error)
    }
}

impl From<leone::RuntimeError> for ForkError {
    fn from(error: leone::RuntimeError) -> Self {
        Self::Preparation(Box::new(error))
    }
}

impl ForkError {
    fn write(self, output: &mut dyn Write, origin: Option<String>) -> io::Result<()> {
        match self {
            Self::Control(error) => error.write(output, origin.as_deref()),
            Self::Preparation(error) => {
                let status = if session_lease_capacity_error(error.as_ref()) {
                    507
                } else {
                    500
                };
                eprintln!("session fork failed: {error}");
                write_error_with_origin(output, status, SESSION_PREPARATION_ERROR, origin)
            }
        }
    }
}

pub(super) fn handle_fork<B: Backend>(
    service: &mut ChatService<B>,
    body: &[u8],
    output: &mut dyn Write,
    origin: Option<String>,
) -> io::Result<()> {
    let request = match parse_fork_request(body, service.executor().server.max_sessions) {
        Ok(request) => request,
        Err(error) => return write_error_with_origin(output, 400, &error.to_string(), origin),
    };
    match fork_sessions(service, request) {
        Ok(response) => write_json_with_origin(output, 200, &response, origin.as_deref()),
        Err(error) => error.write(output, origin),
    }
}

fn fork_body_limit(max_sessions: usize) -> usize {
    let children = max_sessions.saturating_sub(1);
    // Quotes and backslashes require two JSON bytes per identifier byte.
    let bound = children
        .saturating_mul(2 * MAX_SESSION_ID_BYTES + 3)
        .saturating_add(2 * MAX_SESSION_ID_BYTES)
        .saturating_add(br#"{"parent":"","children":[]}"#.len())
        .saturating_sub(usize::from(children > 0));
    MAX_CONTROL_BODY_BYTES.max(bound)
}

fn parse_fork_request(body: &[u8], max_sessions: usize) -> io::Result<ForkRequest> {
    let limit = fork_body_limit(max_sessions);
    if body.len() > limit {
        return Err(invalid_data(format!(
            "session fork request exceeds the {limit}-byte limit"
        )));
    }
    reject_duplicate_json_keys(body)?;
    let request: ForkRequest = serde_json::from_slice(body).map_err(invalid_json)?;
    validate_session_identifier("parent", &request.parent)?;
    if request.children.is_empty() {
        return Err(invalid_data("children must not be empty"));
    }
    if request.children.len() >= max_sessions {
        return Err(invalid_data(format!(
            "parent and children exceed the resident session limit of {max_sessions}"
        )));
    }
    validate_fork_children(&request)?;
    Ok(request)
}

fn validate_fork_children(request: &ForkRequest) -> io::Result<()> {
    let mut seen = HashSet::new();
    for child in &request.children {
        validate_session_identifier("child", child)?;
        if child == &request.parent {
            return Err(invalid_data("children must not contain the parent"));
        }
        if !seen.insert(child) {
            return Err(invalid_data(
                "children must not contain duplicate identifiers",
            ));
        }
    }
    Ok(())
}

fn cleanup_pending<B: Backend>(server: &Server<B>, id: &str) -> bool {
    server.session_discard_pending(id)
        || recovery_persistence(server, id) == Some(PersistenceState::CleanupPending)
}

fn check_fork_identities<B: Backend>(
    service: &ChatService<B>,
    request: &ForkRequest,
) -> Result<(), ForkError> {
    let server = &service.executor().server;
    if active_session_exists(service, &request.parent) {
        return Err(ForkError::Control(ControlError {
            status: 409,
            code: "session-busy",
            message: "the session has an admitted request",
        }));
    }
    if cleanup_pending(server, &request.parent) {
        return Err(ForkError::Control(cleanup_error(server, &request.parent)));
    }
    if !server_has_session_identity(server, &request.parent)? {
        return Err(ForkError::Control(ControlError {
            status: 404,
            code: "session-absent",
            message: "the fork parent session does not exist",
        }));
    }
    for child in &request.children {
        check_fork_child(service, child)?;
    }
    Ok(())
}

fn check_fork_child<B: Backend>(service: &ChatService<B>, id: &str) -> Result<(), ForkError> {
    let server = &service.executor().server;
    if active_session_exists(service, id)
        || server.sessions.contains_key(id)
        || server.hibernated.contains_key(id)
        || server.persisted.contains_key(id)
        || child_reference_exists(server, id)?
    {
        return Err(ForkError::Control(ControlError {
            status: 409,
            code: "session-exists",
            message: "a child session already exists",
        }));
    }
    Ok(())
}

fn child_reference_exists<B: Backend>(
    server: &Server<B>,
    id: &str,
) -> Result<bool, Box<dyn Error>> {
    if recovery_persistence(server, id).is_some() {
        return Ok(true);
    }
    let Some(store) = &server.session_store else {
        return Ok(false);
    };
    match std::fs::symlink_metadata(store.reference_path(id)) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn fork_sessions<B: Backend>(
    service: &mut ChatService<B>,
    request: ForkRequest,
) -> Result<ForkResponse, ForkError> {
    check_fork_identities(service, &request)?;
    let server = &mut service.executor_mut().server;
    let children = prepare_fork_children(server, &request)?;
    let position = children[0].generation.evaluated_tokens().len();
    make_fork_room(server, &request)?;
    let result = publish_fork_children(service, &request, children);
    if result.is_err() {
        for id in &request.children {
            discard_response_session(&mut service.executor_mut().server, id);
        }
    }
    Ok(ForkResponse {
        schema_version: 1,
        parent: request.parent,
        position,
        children: result?,
    })
}

fn prepare_fork_children<B: Backend>(
    server: &mut Server<B>,
    request: &ForkRequest,
) -> Result<Vec<StoredSession<B>>, ForkError> {
    let mut first = prepare_first_fork(server, &request.parent)?;
    let position = first.generation.evaluated_tokens().len();
    server.ensure_resident_metadata(&mut first, position)?;
    let mut children = Vec::with_capacity(request.children.len());
    children.push(first);
    for _ in 1..request.children.len() {
        let mut child = fork_prepared_child(server, &children[0])?;
        server.ensure_resident_metadata(&mut child, position)?;
        children.push(child);
    }
    Ok(children)
}

fn prepare_first_fork<B: Backend>(
    server: &mut Server<B>,
    parent: &str,
) -> Result<StoredSession<B>, ForkError> {
    if server.sessions.contains_key(parent) || server.hibernated.contains_key(parent) {
        return server
            .lease_available_fork_session(parent, 0)
            .map_err(Into::into);
    }
    let archive = server
        .persisted_metadata(parent)?
        .expect("fork parent exists");
    let (checkpoint, metadata, _reservation) =
        server.prepare_persisted_fork(parent, &archive, 0)?;
    let mut child = StoredSession {
        generation: leone::GenerationSession::new(),
        metadata_allocation: Some(metadata),
        reference_lease: None,
        last_used: 0,
    };
    child.generation.restore(checkpoint.clone());
    replay_fork_child(server, &mut child, checkpoint.evaluated_tokens())?;
    Ok(child)
}

fn fork_prepared_child<B: Backend>(
    server: &mut Server<B>,
    first: &StoredSession<B>,
) -> Result<StoredSession<B>, ForkError> {
    let metadata = server.allocate_resident_metadata(first.generation.evaluated_tokens().len())?;
    // Empty persisted checkpoints have no backend buffers to fork.
    let generation = if first.generation.is_empty() {
        leone::GenerationSession::new()
    } else {
        server.runtime.fork_session(&first.generation)?
    };
    Ok(StoredSession {
        generation,
        metadata_allocation: Some(metadata),
        reference_lease: None,
        last_used: 0,
    })
}

fn replay_fork_child<B: Backend>(
    server: &mut Server<B>,
    child: &mut StoredSession<B>,
    tokens: &[u32],
) -> Result<(), ForkError> {
    if tokens.is_empty() {
        return Ok(());
    }
    let mut options = leone::GenerateOptions::greedy(1);
    options.kv_cache_dtype = server.kv_cache_dtype;
    options.decode_execution = leone::DecodeExecution::Eager;
    options.prefill_chunk_tokens = server.prefill_chunk_tokens;
    let mut pending = server
        .runtime
        .begin_prefill(&mut child.generation, tokens, options)?;
    let budget =
        std::num::NonZeroUsize::new(server.prefill_chunk_tokens).expect("positive prefill chunk");
    loop {
        match server.runtime.advance_prefill(pending, budget, || false)? {
            leone::PrefillProgress::Pending(next) => pending = next,
            leone::PrefillProgress::Ready(ready) => {
                server
                    .runtime
                    .finish_prefill(ready, &mut child.generation)?;
                return Ok(());
            }
            leone::PrefillProgress::Cancelled(_) => unreachable!("fork replay cannot be cancelled"),
        }
    }
}

fn make_fork_room<B: Backend>(
    server: &mut Server<B>,
    request: &ForkRequest,
) -> Result<(), ForkError> {
    // The parent must not be selected as an LRU victim while reserving child slots.
    let parent = server.sessions.remove(&request.parent);
    let target = server.max_sessions - request.children.len() - usize::from(parent.is_some());
    let result = (|| {
        while server.sessions.len() > target {
            server.hibernate_oldest()?;
        }
        server.evict_hibernated_until_limit()
    })();
    if let Some(parent) = parent {
        server.sessions.insert(request.parent.clone(), parent);
    }
    result.map_err(ForkError::from)
}

fn publish_fork_children<B: Backend>(
    service: &mut ChatService<B>,
    request: &ForkRequest,
    children: Vec<StoredSession<B>>,
) -> Result<Vec<SessionInfo>, ForkError> {
    let server = &mut service.executor_mut().server;
    for (id, mut child) in request.children.iter().zip(children) {
        server.clock = server.clock.saturating_add(1);
        child.last_used = server.clock;
        server.insert_session(id.clone(), child)?;
    }
    for id in &request.children {
        let mut child = server.sessions.remove(id);
        persist_chat_session(server, id, &mut child, false)?;
    }
    request
        .children
        .iter()
        .map(|id| inspect(service, id).map_err(ForkError::from))
        .collect()
}

fn parse_request(body: &[u8]) -> io::Result<SessionRequest> {
    if body.len() > MAX_CONTROL_BODY_BYTES {
        return Err(invalid_data("session request exceeds 1 KiB"));
    }
    let request: SessionRequest = serde_json::from_slice(body).map_err(invalid_json)?;
    validate_session_identifier("session_id", &request.session_id)?;
    Ok(request)
}

struct ControlError {
    status: u16,
    code: &'static str,
    message: &'static str,
}

impl ControlError {
    fn write(&self, output: &mut dyn Write, origin: Option<&str>) -> io::Result<()> {
        write_json_with_origin(
            output,
            self.status,
            &json!({"error": {
                "type": match self.status {
                    409 => "session_conflict",
                    404 => "invalid_request_error",
                    _ => "server_error",
                },
                "code": self.code,
                "message": self.message,
            }}),
            origin,
        )
    }
}

fn execute<B: Backend>(
    service: &mut ChatService<B>,
    action: Action,
    session_id: &str,
) -> Result<SessionInfo, ControlError> {
    if action == Action::Forget {
        if active_session_exists(service, session_id) {
            return Err(ControlError {
                status: 409,
                code: "session-busy",
                message: "the session has an admitted request",
            });
        }
        if let Err(error) = service.executor_mut().server.discard_session(session_id) {
            eprintln!("session forget failed: {error}");
            return Err(cleanup_error(&service.executor().server, session_id));
        }
    }
    inspect(service, session_id).map_err(|error| {
        eprintln!("session inspection failed: {error}");
        ControlError {
            status: 500,
            code: "session-inspection-failed",
            message: "the server could not inspect the session",
        }
    })
}

fn cleanup_error<B: Backend>(server: &Server<B>, session_id: &str) -> ControlError {
    if cleanup_pending(server, session_id) {
        ControlError {
            status: 500,
            code: "session-cleanup-pending",
            message: "session cleanup is pending; retry forgetting the session",
        }
    } else {
        ControlError {
            status: 500,
            code: "session-cleanup-failed",
            message: "the server could not forget the session",
        }
    }
}

fn inspect<B: Backend>(
    service: &ChatService<B>,
    session_id: &str,
) -> Result<SessionInfo, Box<dyn Error>> {
    let executor = service.executor();
    let active = executor
        .tasks
        .values()
        .find_map(|task| task.active_session(session_id));
    let held = active
        .and_then(|task| task.stored.reference_lease.as_ref())
        .or_else(|| idle_reference(&executor.server, session_id));
    let persistence = inspect_persistence(&executor.server, session_id, held)?;
    let state = match active {
        Some(_) => SessionState::InUse,
        None => idle_state(&executor.server, session_id, persistence),
    };
    Ok(SessionInfo {
        schema_version: 1,
        session_id: session_id.to_owned(),
        state,
        persistence,
    })
}

fn idle_reference<'a, B: Backend>(
    server: &'a Server<B>,
    session_id: &str,
) -> Option<&'a SessionReferenceLease> {
    server
        .sessions
        .get(session_id)
        .and_then(|stored| stored.reference_lease.as_ref())
        .or_else(|| {
            server
                .hibernated
                .get(session_id)
                .and_then(|stored| stored.reference_lease.as_ref())
        })
}

fn lease_persistence(lease: &SessionReferenceLease) -> PersistenceState {
    if lease.discard_pending() {
        PersistenceState::CleanupPending
    } else {
        PersistenceState::Leased
    }
}

fn recovery_persistence<B: Backend>(
    server: &Server<B>,
    session_id: &str,
) -> Option<PersistenceState> {
    let store = server.session_store.as_ref()?;
    let recovery = store
        .recovery
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    recovery
        .get(&sha256_bytes(session_id.as_bytes()))
        .map(lease_persistence)
}

fn inspect_persistence<B: Backend>(
    server: &Server<B>,
    session_id: &str,
    held: Option<&SessionReferenceLease>,
) -> Result<PersistenceState, Box<dyn Error>> {
    let Some(store) = server.session_store.as_ref() else {
        return Ok(PersistenceState::Disabled);
    };
    if let Some(state) = held
        .map(lease_persistence)
        .or_else(|| recovery_persistence(server, session_id))
    {
        return Ok(state);
    }
    let reference = store.load_metadata_at_path(session_id, &store.reference_path(session_id))?;
    Ok(if reference.is_some() {
        PersistenceState::Referenced
    } else {
        PersistenceState::Absent
    })
}

fn idle_state<B: Backend>(
    server: &Server<B>,
    session_id: &str,
    persistence: PersistenceState,
) -> SessionState {
    if persistence == PersistenceState::CleanupPending {
        SessionState::CleanupPending
    } else if server.sessions.contains_key(session_id) {
        SessionState::Resident
    } else if server.hibernated.contains_key(session_id) {
        SessionState::Hibernated
    } else if matches!(
        persistence,
        PersistenceState::Referenced | PersistenceState::Leased
    ) {
        SessionState::Persisted
    } else {
        SessionState::Absent
    }
}
