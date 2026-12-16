use super::replay::ReplayState;
use super::sampling::SamplingReplay;
use super::*;
use std::time::Instant;

pub(crate) struct AuditJob<B: Backend> {
    inputs: AuditInputs,
    subject: ReplayState<B>,
    reference: ReplayState<B>,
    positions_done: usize,
    initialized: bool,
    rows: Rows,
    sampling: Option<SamplingReplay>,
    record: AuditRecord,
    execution: Option<QualityExecution>,
    started: Instant,
}

#[derive(Default)]
struct Rows {
    subject: Vec<f32>,
    reference: Vec<f32>,
}

pub(crate) struct AuditProgress {
    pub done: bool,
    pub positions_done: usize,
    pub positions_total: usize,
}

impl<B: Backend> AuditJob<B> {
    /// Creates a replay job without allocating runtime sessions or evaluating tokens.
    pub(crate) fn new(inputs: AuditInputs) -> Self {
        let record = super::record::audit_record(&inputs);
        Self {
            inputs,
            subject: ReplayState::new(),
            reference: ReplayState::new(),
            positions_done: 0,
            initialized: false,
            rows: Rows::default(),
            sampling: None,
            record,
            execution: None,
            started: Instant::now(),
        }
    }

    /// Forks a retained parent only when its evaluated tokens equal the bound prompt.
    pub(crate) fn retain_parent(
        &mut self,
        runtime: &mut Runtime<B>,
        parent: &GenerationSession<B>,
    ) -> Result<()> {
        if self.inputs.config.kind == AuditKind::ServedOutput
            && parent.evaluated_tokens() == self.inputs.prompt_tokens()
        {
            self.subject.session = runtime.fork_session(parent)?;
        }
        Ok(())
    }

    /// Advances at most the requested generated positions or prefill quanta.
    pub(crate) fn step(
        &mut self,
        runtime: &mut Runtime<B>,
        max_positions: usize,
    ) -> Result<AuditProgress> {
        if !self.initialized {
            self.initialize(runtime)?;
        }
        for _ in 0..max_positions {
            if self.positions_done == self.inputs.positions {
                break;
            }
            if self.advance_prompt(runtime)? {
                continue;
            }
            self.score_position(runtime)?;
        }
        Ok(self.progress())
    }

    pub(crate) fn progress(&self) -> AuditProgress {
        AuditProgress {
            done: self.positions_done == self.inputs.positions,
            positions_done: self.positions_done,
            positions_total: self.inputs.positions,
        }
    }

    fn initialize(&mut self, runtime: &Runtime<B>) -> Result<()> {
        self.sampling = self.inputs.sampling(runtime)?;
        if let Some(oracle) = self.inputs.oracle.as_mut() {
            oracle.validate_dimensions(runtime.vocab_size())?;
        }
        self.rows.subject.resize(runtime.vocab_size(), 0.0);
        self.rows.reference.resize(runtime.vocab_size(), 0.0);
        self.execution = Some(crate::quality::quality_execution_for_backend(
            runtime.backend().name(),
        ));
        self.initialized = true;
        Ok(())
    }

    fn advance_prompt(&mut self, runtime: &mut Runtime<B>) -> Result<bool> {
        if self.subject.advance_prompt(runtime, &self.inputs)? {
            return Ok(true);
        }
        let evaluated = self.reference.position();
        if self.inputs.oracle.is_none() && evaluated < self.inputs.prompt {
            self.reference.advance(
                runtime,
                &self.inputs.tokens[..self.inputs.prompt],
                self.inputs.config.kv,
                1,
                1,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    fn score_position(&mut self, runtime: &mut Runtime<B>) -> Result<()> {
        let position = self.inputs.prompt + self.positions_done;
        runtime.read_session_logits(&self.subject.session, &mut self.rows.subject)?;
        let matched = self.compare_digest(runtime, position)?;
        self.check_sample(runtime, position, matched)?;
        if self.read_reference_row(runtime, position)? {
            self.score_rows(position)?;
        }
        self.append_token(runtime, position)?;
        self.positions_done += 1;
        Ok(())
    }

    fn read_reference_row(&mut self, runtime: &mut Runtime<B>, position: usize) -> Result<bool> {
        match self.inputs.oracle.as_mut() {
            Some(oracle) => oracle.read(position - 1, &mut self.rows.reference),
            None => {
                runtime.read_session_logits(&self.reference.session, &mut self.rows.reference)?;
                Ok(true)
            }
        }
    }

    fn compare_digest(&mut self, runtime: &mut Runtime<B>, position: usize) -> Result<bool> {
        if self.inputs.config.kind != AuditKind::ServedOutput {
            return Ok(false);
        }
        let transcript = self.inputs.transcript.as_ref().expect("bound transcript");
        let digests = &mut self.record.digests;
        digests.compared += 1;
        let matched = hex_digest(
            runtime,
            &mut self.subject.session,
            &self.inputs.tokens[..position],
            &self.rows.subject,
            self.inputs.config.kv,
            transcript
                .execution_record
                .sampler
                .output_constraint
                .is_some(),
        )? == transcript.logit_digests[self.positions_done];
        if matched {
            digests.matched += 1;
        } else {
            digests.mismatched += 1;
            digests
                .first_mismatch_position
                .get_or_insert(position as u64);
        }
        Ok(matched)
    }

    /// Checks the served token against the recorded sampler on a matched row.
    ///
    /// A stateful sampler stops at the first unmatched row or token, because
    /// its later state depends on a selection the replay cannot reproduce.
    fn check_sample(&mut self, runtime: &Runtime<B>, position: usize, matched: bool) -> Result<()> {
        let Some(sampling) = self.sampling.as_mut() else {
            return Ok(());
        };
        let mut agrees = matched;
        if matched {
            let token =
                sampling.select(runtime, &self.rows.subject, &self.inputs.tokens[..position])?;
            agrees = token == self.inputs.tokens[position];
            let check = &mut self.record.sampling_check;
            check.checked += 1;
            check.mismatched += u64::from(!agrees);
        }
        if !agrees && sampling.is_stateful() {
            self.sampling = None;
        }
        Ok(())
    }

    fn score_rows(&mut self, position: usize) -> Result<()> {
        let kld = crate::quality::position_kld(&self.rows.reference, &self.rows.subject)?;
        let disagreement = crate::quality::argmax(&self.rows.reference)?
            != crate::quality::argmax(&self.rows.subject)?;
        self.record.per_position_kld_nats.push(kld);
        self.record.scored_positions += 1;
        if disagreement {
            self.record
                .top1_disagreement_positions
                .push(position as u64);
        }
        #[cfg(test)]
        super::record::observe_metric_storage(&self.record, 0);
        let crossed = match self.record.threshold {
            AuditThreshold::FirstTop1Disagreement => disagreement,
            AuditThreshold::KldNats { value } => kld > value,
        };
        if crossed {
            self.record
                .first_crossing_position
                .get_or_insert(position as u64);
        }
        Ok(())
    }

    fn append_token(&mut self, runtime: &mut Runtime<B>, position: usize) -> Result<()> {
        // The final prediction can be at context capacity. It needs no later row.
        if self.positions_done + 1 == self.inputs.positions {
            return Ok(());
        }
        let tokens = &self.inputs.tokens[..position + 1];
        self.subject
            .advance(runtime, tokens, self.inputs.config.kv, 1, 1)?;
        if self.inputs.oracle.is_none() {
            self.reference
                .advance(runtime, tokens, self.inputs.config.kv, 1, 1)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn fixture_provenance(&mut self) {
        self.execution
            .as_mut()
            .expect("initialized fixture")
            .source_tree_dirty = false;
    }

    /// Returns the completed quality record and releases the replay sessions.
    pub(crate) fn finish(mut self) -> Result<QualityReceipt> {
        if !self.progress().done {
            return Err(invalid("audit is not complete").into());
        }
        self.record.wall_time_ms = self.started.elapsed().as_secs_f64() * 1000.0;
        self.record.unscored_positions = self.record.scope.positions - self.record.scored_positions;
        self.record.outcome = outcome(&self.record);
        super::record::quality_receipt(
            self.inputs,
            self.record,
            self.execution
                .ok_or_else(|| invalid("audit was not initialized"))?,
        )
    }
}

fn outcome(record: &AuditRecord) -> AuditOutcome {
    if record.scored_positions == 0 && record.digests.mismatched > 0 {
        AuditOutcome::DigestMismatchBeforeScoring
    } else if record.first_crossing_position.is_some() {
        AuditOutcome::ThresholdCrossed
    } else {
        AuditOutcome::NoCrossing
    }
}

#[cfg(test)]
mod tests;
