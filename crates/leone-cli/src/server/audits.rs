use super::*;
use crate::audit::{AuditConfig, AuditInputs, AuditJob, AuditPositions, ReferenceSource};
use leone_receipt::{AuditKind, AuditReference, AuditThreshold, QualityReceipt};

// One generated position or prefill chunk bounds interference with newly runnable chat work.
const AUDIT_POSITIONS_PER_IDLE_TURN: usize = 1;
// Queued transcripts retain host memory. Admission remains bounded independently of chat traffic.
const MAX_QUEUED_AUDITS: usize = 4;
const MAX_FINISHED_AUDITS: usize = 32;
const RECEIPTS_DISABLED: &str =
    "audits require response receipts; start leone serve with --receipt-dir";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AuditRequest {
    receipt: ResponseReceipt,
    kind: AuditKind,
    reference: AuditReference,
    kld_threshold: Option<f64>,
    positions: Option<usize>,
}

pub(super) struct AuditQueue<B: Backend> {
    pending: VecDeque<(String, Entry<B>)>,
    finished: VecDeque<(String, Entry<B>)>,
}

impl<B: Backend> Default for AuditQueue<B> {
    fn default() -> Self {
        Self {
            pending: VecDeque::new(),
            finished: VecDeque::new(),
        }
    }
}

struct Entry<B: Backend> {
    state: State<B>,
    positions_done: usize,
    positions_total: usize,
    allocation: Option<MemoryAllocation>,
    working_allocation: Option<MemoryAllocation>,
}

enum State<B: Backend> {
    Queued(Box<AuditInputs>),
    Running(Box<AuditJob<B>>),
    Done(Box<[u8]>),
    Failed(AuditFailure),
}

#[derive(Serialize)]
struct AuditFailure {
    r#type: &'static str,
    message: String,
}

impl AuditFailure {
    fn from_error(error: Box<dyn Error>) -> Self {
        let r#type = if session_lease_capacity_error(error.as_ref()) {
            "memory_capacity"
        } else {
            "audit_error"
        };
        Self {
            r#type,
            message: error.to_string(),
        }
    }
}

pub(super) fn handle<B: Backend>(
    service: &mut ChatService<B>,
    request: &HttpRequest,
    output: &OutputSink,
) -> Result<bool, Box<dyn Error>> {
    if request.path != "/v1/leone/audits" {
        return Ok(false);
    }
    let origin = response_origin(&service.executor().server, request);
    post(
        service.executor_mut(),
        &request.body,
        &mut output.clone(),
        origin,
    )?;
    Ok(true)
}

fn post<B: Backend>(
    executor: &mut ServerExecutor<B>,
    body: &[u8],
    output: &mut dyn Write,
    origin: Option<String>,
) -> io::Result<()> {
    if executor.server.receipt_signer.is_none() {
        return write_receipts_disabled(output, origin.as_deref());
    }
    if executor.audits.pending.len() >= MAX_QUEUED_AUDITS {
        return write_error_with_origin(output, 429, "audit queue is full", origin);
    }
    let inputs = match bind(&executor.server, body) {
        Ok(inputs) => inputs,
        Err(error) => return write_error_with_origin(output, 400, &error.to_string(), origin),
    };
    let allocation = match reserve_inputs(&executor.server, &inputs) {
        Ok(allocation) => allocation,
        Err(error) => {
            let error = AuditFailure::from_error(error);
            return write_json_with_origin(
                output,
                503,
                &json!({"error": error}),
                origin.as_deref(),
            );
        }
    };
    let id = format!("audit-{}", Uuid::new_v4());
    let positions_total = inputs.positions;
    executor.audits.pending.push_back((
        id.clone(),
        Entry {
            state: State::Queued(Box::new(inputs)),
            positions_done: 0,
            positions_total,
            allocation: Some(allocation),
            working_allocation: None,
        },
    ));
    write_json_with_origin(
        output,
        202,
        &json!({"audit_id": id, "status": "queued"}),
        origin.as_deref(),
    )
}

/// Writes the HTTP 400 error that audit endpoints return when receipts are disabled.
fn write_receipts_disabled(output: &mut dyn Write, origin: Option<&str>) -> io::Result<()> {
    write_json_with_origin(
        output,
        400,
        &json!({"error": {
            "message": RECEIPTS_DISABLED,
            "type": "invalid_request_error",
            "code": "receipts-disabled",
        }}),
        origin,
    )
}

fn receipt_signer<B: Backend>(server: &Server<B>) -> io::Result<&ReceiptSigner> {
    server
        .receipt_signer
        .as_ref()
        .ok_or_else(|| invalid_data(RECEIPTS_DISABLED))
}

fn reserve_inputs<B: Backend>(
    server: &Server<B>,
    inputs: &AuditInputs,
) -> Result<MemoryAllocation, Box<dyn Error>> {
    Ok(server.memory.host.allocate(inputs.queued_host_bytes()?)?)
}

fn bind<B: Backend>(server: &Server<B>, body: &[u8]) -> Result<AuditInputs, Box<dyn Error>> {
    reject_duplicate_json_keys(body)?;
    let request: AuditRequest = serde_json::from_slice(body)?;
    let signer = receipt_signer(server)?;
    signer.verify(&request.receipt)?;
    let config = request_config(server, &request)?;
    let (tokens, transcript) = audit_subject(server, signer, &request)?;
    let model = leone_receipt::ArtifactRef {
        sha256: server.bound_model_sha256()?.to_owned(),
        path: crate::public_artifact_path(server.runtime.model().path())?,
    };
    AuditInputs::bind(request.receipt, tokens, transcript, model, config)
}

/// Replay tokens or a served transcript, whichever the audit kind reads.
type AuditSubject = (Option<Vec<u32>>, Option<leone_receipt::AuditTranscript>);

/// Returns the served transcript for `served-output` or the resident session tokens for `replay`.
fn audit_subject<B: Backend>(
    server: &Server<B>,
    signer: &ReceiptSigner,
    request: &AuditRequest,
) -> Result<AuditSubject, Box<dyn Error>> {
    Ok(match request.kind {
        AuditKind::ServedOutput => (
            None,
            Some(leone_receipt::read_audit_transcript(
                signer.directory(),
                request.receipt.claim.receipt_id,
            )?),
        ),
        AuditKind::Replay => (Some(session_tokens(server, &request.receipt)?), None),
    })
}

fn request_config<B: Backend>(
    server: &Server<B>,
    request: &AuditRequest,
) -> Result<AuditConfig, Box<dyn Error>> {
    let config = AuditConfig {
        kind: request.kind,
        reference: reference_source(server, request.reference)?,
        threshold: request
            .kld_threshold
            .map_or(AuditThreshold::FirstTop1Disagreement, |value| {
                AuditThreshold::KldNats { value }
            }),
        positions: request
            .positions
            .map_or(AuditPositions::All, AuditPositions::AtMost),
        kv: server.kv_cache_dtype,
    };
    Ok(config)
}

fn reference_source<B: Backend>(
    server: &Server<B>,
    reference: AuditReference,
) -> Result<ReferenceSource, Box<dyn Error>> {
    match reference {
        AuditReference::Sequential => Ok(ReferenceSource::Sequential),
        AuditReference::Oracle => {
            let stem = receipt_signer(server)?
                .directory()
                .join("oracle")
                .join(server.bound_model_sha256()?);
            Ok(ReferenceSource::Oracle {
                logits: stem.with_extension("f32"),
                tokens: stem.with_extension("tokens"),
                metadata: stem.with_extension("json"),
            })
        }
        AuditReference::ServedDigests => {
            Err(invalid_data("audit reference must be sequential or oracle").into())
        }
    }
}

fn session_tokens<B: Backend>(
    server: &Server<B>,
    receipt: &ResponseReceipt,
) -> Result<Vec<u32>, Box<dyn Error>> {
    let session = server
        .sessions
        .get(&receipt.claim.session.session_id)
        .ok_or_else(|| invalid_data("receipt session is not resident"))?;
    let count = receipt
        .claim
        .prompt_tokens
        .checked_add(receipt.claim.generated_tokens)
        .ok_or_else(|| invalid_data("transcript token count overflowed"))?;
    let tokens = session
        .generation
        .evaluated_tokens()
        .get(..usize::try_from(count)?)
        .ok_or_else(|| invalid_data("receipt session does not contain the evaluated transcript"))?;
    Ok(tokens.to_vec())
}

pub(super) fn get<B: Backend>(
    service: &ChatService<B>,
    output: &mut dyn Write,
    path: &str,
    origin: Option<&str>,
) -> io::Result<bool> {
    let Some(id) = path.strip_prefix("/v1/leone/audits/") else {
        return Ok(false);
    };
    if service.executor().server.receipt_signer.is_none() {
        write_receipts_disabled(output, origin)?;
        return Ok(true);
    }
    let queue = &service.executor().audits;
    match queue
        .pending
        .iter()
        .chain(&queue.finished)
        .find(|(key, _)| key == id)
    {
        Some((_, entry)) => write_json_with_origin(output, 200, &entry.value(id), origin)?,
        None => write_error_with_origin(output, 404, "audit not found", origin.map(str::to_owned))?,
    }
    Ok(true)
}

pub(super) fn idle<B: Backend>(executor: &mut ServerExecutor<B>) -> bool {
    let Some((id, mut entry)) = executor.audits.pending.pop_front() else {
        return false;
    };
    entry.tick(&mut executor.server);
    if matches!(entry.state, State::Queued(_) | State::Running(_)) {
        executor.audits.pending.push_front((id, entry));
    } else {
        if executor.audits.finished.len() == MAX_FINISHED_AUDITS {
            executor.audits.finished.pop_front();
        }
        executor.audits.finished.push_back((id, entry));
    }
    true
}

impl<B: Backend> Entry<B> {
    fn value(&self, id: &str) -> Value {
        let mut value = json!({"audit_id": id, "positions_done": self.positions_done, "positions_total": self.positions_total});
        value["status"] = match &self.state {
            State::Queued(_) => json!("queued"),
            State::Running(_) => json!("running"),
            State::Done(receipt) => {
                value["quality_receipt"] =
                    serde_json::from_slice(receipt).expect("retained receipt JSON");
                json!("done")
            }
            State::Failed(error) => {
                value["error"] = json!(error);
                json!("failed")
            }
        };
        value
    }

    fn tick(&mut self, server: &mut Server<B>) {
        let placeholder = State::Failed(AuditFailure {
            r#type: "audit_error",
            message: "audit step did not finish".into(),
        });
        let state = std::mem::replace(&mut self.state, placeholder);
        self.state = match self.advance(server, state) {
            Ok(state) => state,
            Err(error) => State::Failed(AuditFailure::from_error(error)),
        };
        if matches!(self.state, State::Failed(_)) {
            self.allocation = None;
            self.working_allocation = None;
        }
    }

    fn advance(
        &mut self,
        server: &mut Server<B>,
        state: State<B>,
    ) -> Result<State<B>, Box<dyn Error>> {
        match state {
            State::Queued(inputs) => self.start(server, *inputs),
            State::Running(mut job) => {
                let progress = job.step(&mut server.runtime, AUDIT_POSITIONS_PER_IDLE_TURN)?;
                self.positions_done = progress.positions_done;
                self.positions_total = progress.positions_total;
                if !progress.done {
                    return Ok(State::Running(job));
                }
                let receipt = job.finish()?;
                leone_receipt::write_quality_receipt(
                    receipt_signer(server)?.directory(),
                    &receipt,
                )?;
                self.retain_result(server, receipt)
            }
            terminal => Ok(terminal),
        }
    }

    fn retain_result(
        &mut self,
        server: &Server<B>,
        receipt: QualityReceipt,
    ) -> Result<State<B>, Box<dyn Error>> {
        let encoded = serde_json::to_vec(&receipt)?.into_boxed_slice();
        drop(receipt);
        self.working_allocation = None;
        self.allocation = None;
        self.allocation = Some(server.memory.host.allocate(u64::try_from(encoded.len())?)?);
        Ok(State::Done(encoded))
    }

    fn start(
        &mut self,
        server: &mut Server<B>,
        inputs: AuditInputs,
    ) -> Result<State<B>, Box<dyn Error>> {
        let bytes = inputs.host_bytes(server.runtime.vocab_size())?;
        let queued = self.allocation.as_ref().expect("admitted inputs").bytes();
        self.working_allocation = Some(server.memory.host.allocate(bytes - queued)?);
        let parent = inputs.parent_id().map(str::to_owned);
        let mut job = AuditJob::new(inputs);
        job.step(&mut server.runtime, 0)?;
        if let Some(parent) = parent.and_then(|id| server.sessions.get(&id)) {
            job.retain_parent(&mut server.runtime, &parent.generation)?;
        }
        Ok(State::Running(Box::new(job)))
    }
}

#[cfg(test)]
mod oracle_tests;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(super) fn fixture_provenance<B: Backend>(executor: &mut ServerExecutor<B>) {
    for (_, entry) in &mut executor.audits.pending {
        if let State::Running(job) = &mut entry.state {
            job.fixture_provenance();
        }
    }
}
