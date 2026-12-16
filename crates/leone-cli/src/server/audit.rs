use super::*;
use crate::logit_digest::AuditError;
use leone_receipt::{
    AuditBinding, AuditTranscript, ControllerState, DecodeRun, DrySettings, ExecutionRecord,
    MirostatSettings, PenaltySettings, PenaltyWindowSettings, PrefillRecord, SamplerSettings,
    SpanRecord, TruncationStage, EXECUTION_RECORD_VERSION,
};

#[derive(Clone)]
pub(super) struct ChoiceAudit {
    digests: Vec<[u8; 32]>,
    record: ExecutionRecord,
}

impl ChoiceAudit {
    pub(super) fn new<B: Backend>(runtime: &Runtime<B>, task: &ChatTask<B>) -> Self {
        Self {
            digests: Vec::with_capacity(task.remaining_tokens),
            record: ExecutionRecord {
                schema_version: EXECUTION_RECORD_VERSION,
                backend: runtime.backend().name().into(),
                kv_dtype: crate::kv_dtype_name(task.options.kv_cache_dtype).into(),
                prefill: PrefillRecord {
                    method: "chunked".into(),
                    chunks: Vec::new(),
                },
                decode: Vec::new(),
                spans: Vec::new(),
                sampler: sampler_settings(&task.options),
                seed: task.options.seed,
                controller: controller(task),
            },
        }
    }

    pub(super) fn child<B: Backend>(&self, task: &ChatTask<B>) -> Self {
        let mut child = self.clone();
        child.digests = Vec::with_capacity(task.remaining_tokens);
        child.record.seed = task.options.seed;
        child.record.controller = controller(task);
        child
    }

    pub(super) fn prefill(&mut self, tokens: usize) {
        self.record.prefill.chunks.push(tokens as u64);
    }

    fn capture<B: Backend>(
        &mut self,
        runtime: &mut Runtime<B>,
        session: &GenerationSession<B>,
        members: &[u32],
        recorded: bool,
    ) -> Result<(), AuditError> {
        self.digests.push(crate::logit_digest::session_logit_digest(
            runtime, session, recorded, None,
        )?);
        if let Some(run) = self
            .record
            .decode
            .last_mut()
            .filter(|run| run.members == members)
        {
            run.steps += 1;
        } else {
            self.record.decode.push(DecodeRun {
                steps: 1,
                members: members.to_vec(),
                shared_tokens: 0,
            });
        }
        Ok(())
    }

    fn execution_record(&self, tokens: usize) -> ExecutionRecord {
        let mut record = self.record.clone();
        if tokens > 0 {
            // The runtime exposes no public KV span plan or shared-token count.
            record.spans = vec![SpanRecord {
                logical_start: 0,
                tokens: tokens as u64,
                shared: false,
            }];
        }
        record
    }

    pub(super) fn binding(&self, tokens: usize) -> leone_receipt::Result<AuditBinding> {
        AuditBinding::from_digests(&self.digests, &self.execution_record(tokens))
    }

    pub(super) fn write(
        &self,
        directory: &Path,
        response: &ResponseReceipt,
        generated: &ChatGeneration,
    ) -> leone_receipt::Result<()> {
        let record = AuditTranscript {
            schema_version: 1,
            response: response.clone(),
            prompt_tokens: generated.prompt_tokens.clone(),
            generated_tokens: generated.tokens.clone(),
            logit_digests: self
                .digests
                .iter()
                .map(|digest| digest.iter().map(|byte| format!("{byte:02x}")).collect())
                .collect(),
            execution_record: self
                .execution_record(generated.prompt_tokens.len() + generated.tokens.len()),
        };
        leone_receipt::write_audit_transcript(directory, &record)?;
        Ok(())
    }
}

pub(super) fn prepare_audit_controller<B: Backend>(task: &mut ChatTask<B>) {
    if task.audit.is_some() {
        task.stored
            .generation
            .set_logit_digests(leone::LogitDigests::Enabled);
    }
    if task
        .audit
        .as_ref()
        .is_some_and(|audit| audit.digests.is_empty())
    {
        let state = controller(task);
        task.audit
            .as_mut()
            .expect("audit is present")
            .record
            .controller = state;
    }
}

pub(super) fn capture_audit_token<B: Backend>(
    runtime: &mut Runtime<B>,
    task: &mut ChatTask<B>,
    members: &[u32],
    recorded: bool,
) -> Result<(), AuditError> {
    if let Some(audit) = task.audit.as_mut() {
        audit.capture(runtime, &task.stored.generation, members, recorded)?;
    }
    Ok(())
}

fn controller<B: Backend>(task: &ChatTask<B>) -> ControllerState {
    let tokens = &task.prompt_tokens;
    let start = match task.options.penalties.window {
        PenaltyWindow::Disabled => tokens.len(),
        PenaltyWindow::Finite(limit) => tokens.len().saturating_sub(limit.get()),
        PenaltyWindow::FullHistory => 0,
    };
    let mirostat_mu = task.options.mirostat.map(|config| {
        task.stored
            .generation
            .checkpoint()
            .mirostat()
            .filter(|state| state.config() == config)
            .unwrap_or_else(|| leone::MirostatState::new(config))
            .maximum_surprise()
    });
    ControllerState {
        penalty_tokens: tokens[start..].to_vec(),
        mirostat_mu,
    }
}

fn sampler_settings(options: &GenerateOptions) -> SamplerSettings {
    let temperature = match options.sampler.temperature {
        Temperature::Greedy => None,
        Temperature::Scaled(value) => Some(value),
    };
    // Greedy selection ignores truncation stages.
    let stages = if temperature.is_some() {
        options.sampler.truncations.as_slice()
    } else {
        &[]
    };
    let (raw, probability): (Vec<_>, Vec<_>) = stages
        .iter()
        .copied()
        .partition(|stage| matches!(stage, Truncation::MinK(_) | Truncation::TopNSigma(_)));
    SamplerSettings {
        definition: leone_receipt::SAMPLER_DEFINITION.to_owned(),
        temperature,
        truncations: raw
            .into_iter()
            .chain(probability)
            .map(truncation_stage)
            .collect(),
        penalties: penalty_settings(&options.penalties),
        mirostat: options.mirostat.map(|config| MirostatSettings {
            target_surprise: config.target_surprise(),
            learning_rate: config.learning_rate(),
        }),
        output_constraint: options
            .output_constraint
            .map(|constraint| match constraint {
                OutputConstraint::JsonObject => "json-object".to_owned(),
            }),
    }
}

fn penalty_settings(penalties: &Penalties) -> PenaltySettings {
    PenaltySettings {
        repetition: penalties.repetition,
        presence: penalties.presence,
        frequency: penalties.frequency,
        window: match penalties.window {
            PenaltyWindow::Disabled => PenaltyWindowSettings::Disabled,
            PenaltyWindow::Finite(limit) => PenaltyWindowSettings::Finite {
                tokens: limit.get() as u64,
            },
            PenaltyWindow::FullHistory => PenaltyWindowSettings::FullHistory,
        },
        dry: DrySettings {
            multiplier: penalties.dry.multiplier,
            base: penalties.dry.base,
            allowed_length: penalties.dry.allowed_length as u64,
            window: penalties.dry.window as u64,
            breakers: penalties.dry.breakers.clone(),
        },
    }
}

fn truncation_stage(stage: Truncation) -> TruncationStage {
    let value = match stage {
        Truncation::TopK(value) => value.get() as f64,
        Truncation::TopP(value)
        | Truncation::MinP(value)
        | Truncation::TopA(value)
        | Truncation::TailFree(value)
        | Truncation::Typical(value)
        | Truncation::Epsilon(value)
        | Truncation::Eta(value)
        | Truncation::MinK(value)
        | Truncation::TopNSigma(value) => value,
    };
    TruncationStage {
        kind: stage.name().into(),
        value,
    }
}

pub(super) fn execute_audit_quantum<B: Backend>(
    runtime: &mut Runtime<B>,
    task: &mut ChatTask<B>,
    budget: usize,
    model_id: &str,
) -> Result<(Vec<u32>, bool), AuditError> {
    let prompt_len = task.transcript.len();
    let result = run_audit_steps(runtime, task, budget, model_id);
    task.transcript.truncate(prompt_len);
    result
}

pub(super) fn audit_batch_ready<B: Backend>(
    runtime: &Runtime<B>,
    session: &GenerationSession<B>,
    transcript: &[u32],
    options: &GenerateOptions,
) -> bool {
    runtime.retained_session_ready(session, transcript, options)
        || runtime.batch_session_ready(session, transcript, options)
}

pub(super) fn execute_audit_batch<B, F, C, S>(
    runtime: &mut Runtime<B>,
    session: &mut GenerationSession<B>,
    transcript: &[u32],
    options: &GenerateOptions,
    on_token: &mut F,
    cancelled: &mut C,
    stopped: &mut S,
) -> Result<(Vec<u32>, GenerationTermination), AuditError>
where
    B: Backend,
    F: FnMut(&GeneratedToken) -> Result<(), RuntimeError>,
    C: FnMut() -> bool,
    S: FnMut() -> bool,
{
    if cancelled() {
        return Ok((Vec::new(), GenerationTermination::Cancelled));
    }
    let retained = runtime.retained_session_ready(session, transcript, options);
    let mut inputs = [BatchSession {
        session,
        transcript,
        options,
    }];
    let tokens = if retained {
        runtime.sample_session_batch_retained(&mut inputs)?
    } else {
        runtime.generate_session_batch_token(&mut inputs)?
    };
    let [token] = tokens.as_slice() else {
        return Err(AuditError::Invariant("audit batch did not emit one token"));
    };
    on_token(token)?;
    let termination = if stopped() {
        GenerationTermination::Stopped
    } else {
        GenerationTermination::Completed
    };
    Ok((vec![token.id], termination))
}

fn run_audit_steps<B: Backend>(
    runtime: &mut Runtime<B>,
    task: &mut ChatTask<B>,
    budget: usize,
    model_id: &str,
) -> Result<(Vec<u32>, bool), AuditError> {
    let mut tokens = Vec::with_capacity(budget);
    let mut cancelled = false;
    for _ in 0..budget {
        prepare_audit_controller(task);
        let (step, interrupted, recorded) = execute_task_call(runtime, task, 1, model_id)?;
        cancelled = interrupted;
        if !step.is_empty() {
            capture_audit_token(runtime, task, &[task.choice_index as u32], recorded)?;
        }
        let ended = choice_reached_eos(
            task.stop.hit(),
            &step,
            1,
            runtime.model().stop_tokens(),
            cancelled,
            task.request.ignore_eos,
        );
        task.transcript.extend_from_slice(&step);
        tokens.extend(step);
        if ended || cancelled {
            break;
        }
    }
    Ok((tokens, cancelled))
}
