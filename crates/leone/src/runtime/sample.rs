use super::*;

type SpeculativeRound = (SpeculationOutcome, bool);

impl<B: Backend> Runtime<B> {
    pub(super) fn enqueue_sample(
        &mut self,
        activations: &mut Activations<B>,
    ) -> Result<(), RuntimeError> {
        self.backend.profile_decode_op(DecodeOp::Argmax)?;
        self.backend
            .argmax(&activations.logits, &mut activations.sampled)?;
        Ok(())
    }

    pub(super) fn read_sample_token(
        &mut self,
        activations: &Activations<B>,
    ) -> Result<u32, RuntimeError> {
        let mut sampled = [u32::MAX];
        self.backend.read_u32(&activations.sampled, &mut sampled)?;
        checked_sample_token(sampled[0])
    }

    pub(super) fn read_sample(
        &mut self,
        activations: &mut Activations<B>,
        capture: LogitCapture,
        snapshots: &mut Vec<LogitSnapshot>,
        input_position: usize,
    ) -> Result<u32, RuntimeError> {
        let token = self.read_sample_token(activations)?;
        if let LogitCapture::Top(count) = capture {
            let mut values = vec![0.0_f32; self.model.config.vocab_size];
            self.backend.read_f32(&activations.logits, &mut values)?;
            snapshots.push(LogitSnapshot {
                input_position,
                sampled_token: token,
                top: top_logits(&values, count.get())?,
            });
        }
        Ok(token)
    }

    pub(super) fn read_raw_logit_row(
        &mut self,
        activations: &Activations<B>,
        row: &mut Vec<f32>,
    ) -> Result<(), RuntimeError> {
        row.resize(self.model.config.vocab_size, 0.0);
        self.backend.read_f32(&activations.logits, row)?;
        Ok(())
    }

    fn capture_speculative_logit(
        &mut self,
        activations: &Activations<B>,
        row: usize,
    ) -> Result<(), RuntimeError> {
        let scratch = self
            .speculative_logits
            .as_mut()
            .ok_or(RuntimeError::SizeOverflow)?;
        if row >= scratch.rows {
            return Err(RuntimeError::SizeOverflow);
        }
        self.backend.write_f32_row(
            &activations.logits,
            &mut scratch.buffer,
            row,
            self.model.config.vocab_size,
        )?;
        Ok(())
    }

    /// Samples one token on the host from the current logit row.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sample_on_host(
        &self,
        options: &GenerateOptions,
        rng: SamplerRng,
        input_position: usize,
        row: &mut [f32],
        snapshots: &mut Vec<LogitSnapshot>,
        context: &[u32],
        mirostat: Option<&mut MirostatState>,
        constraint: Option<&mut crate::constraint::JsonObjectConstraint>,
    ) -> Result<u32, RuntimeError> {
        // Penalties and the output mask overwrite the raw row in place.
        let top = match options.logit_capture {
            LogitCapture::Disabled => None,
            LogitCapture::Top(count) => Some(top_logits(row, count.get())?),
        };
        options.penalties.apply(row, context)?;
        let token = self.sample_host_token(
            row,
            &options.sampler,
            rng,
            input_position as u64,
            mirostat,
            constraint,
        )?;
        if let Some(top) = top {
            snapshots.push(LogitSnapshot {
                input_position,
                sampled_token: token,
                top,
            });
        }
        Ok(token)
    }

    /// Selects a token from one vocabulary row after penalties.
    ///
    /// Replay starts the output constraint at the recorded prompt boundary.
    /// The mask overwrites the row. The draw uses the last transcript position.
    /// Pass the same Mirostat controller for consecutive draws.
    pub fn select_from_logits(
        &self,
        row: &mut [f32],
        transcript: &[u32],
        output: GenerationOutputContext,
        sampler: &Sampler,
        rng: SamplerRng,
        mirostat: Option<&mut MirostatState>,
    ) -> Result<u32, RuntimeError> {
        crate::backend::exact_len("logit row", self.vocab_size(), row.len())?;
        let position = transcript
            .len()
            .checked_sub(1)
            .ok_or(RuntimeError::EmptyPrompt)?;
        self.validate_generation_tokens(transcript)?;
        let mut prepared = output.prepare_constraint(
            &self.model,
            &self.staging,
            transcript,
            1,
            Speculation::Disabled,
        )?;
        self.sample_host_token(
            row,
            sampler,
            rng,
            position as u64,
            mirostat,
            prepared.constraint.as_mut(),
        )
    }

    pub(super) fn sample_host_token(
        &self,
        row: &mut [f32],
        sampler: &Sampler,
        rng: SamplerRng,
        position: u64,
        mirostat: Option<&mut MirostatState>,
        constraint: Option<&mut crate::constraint::JsonObjectConstraint>,
    ) -> Result<u32, RuntimeError> {
        let draw =
            |logits: &[f32]| select_token(mirostat, &distribution(logits, sampler)?, rng, position);
        let Some(constraint) = constraint else {
            return Ok(draw(row)?);
        };
        let tokenizer = &self.model.tokenizer;
        let stops = self.model.stop_tokens();
        constraint.mask(row, tokenizer, stops, sampler.temperature)?;
        let token = crate::sampler::select_masked(row, draw)?;
        constraint.accept(token, tokenizer, stops)?;
        Ok(token)
    }

    /// Runs one drafted round and returns the tokens the model committed to.
    ///
    /// Every proposal is checked against the model's own distribution by the
    /// exact rule in [`crate::sampler::verify`]. The emitted distribution
    /// equals the unspeculated one. A rejection ends the round: later
    /// proposals were conditioned on a token that is not there.
    ///
    /// This evaluates one position per proposal. Exactness is not a speedup.
    /// A faster path needs one forward pass over the whole round.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn speculative_round(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        verify_activations: Option<&mut VerifyActivations<B>>,
        attention_shape: AttentionShape,
        drafted: &[u32],
        draft_distributions: Option<&[Distribution]>,
        options: &GenerateOptions,
        rng: SamplerRng,
        row: &mut Vec<f32>,
        context: &mut Vec<u32>,
        committed: &mut Vec<u32>,
    ) -> Result<SpeculativeRound, RuntimeError> {
        Self::validate_draft_distributions(draft_distributions, drafted.len())?;
        if let Some(verify_activations) = verify_activations {
            if verify_activations.positions == drafted.len() + 1 {
                return self
                    .speculative_verify_round(
                        state,
                        activations,
                        verify_activations,
                        attention_shape,
                        drafted,
                        draft_distributions,
                        options,
                        rng,
                        row,
                        context,
                        committed,
                    )
                    .map(|outcome| (outcome, false));
            }
        }
        self.speculative_decode_round(
            state,
            activations,
            attention_shape,
            drafted,
            draft_distributions,
            options,
            rng,
            row,
            context,
            committed,
        )
        .map(|outcome| (outcome, true))
    }

    #[allow(clippy::too_many_arguments)]
    fn speculative_decode_round(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        drafted: &[u32],
        draft_distributions: Option<&[Distribution]>,
        options: &GenerateOptions,
        rng: SamplerRng,
        row: &mut Vec<f32>,
        context: &mut Vec<u32>,
        committed: &mut Vec<u32>,
    ) -> Result<SpeculationOutcome, RuntimeError> {
        let vocab = self.model.config.vocab_size;
        let mut accepted = 0;
        let mut overlap_sum = 0.0;
        let mut overlap_proposals = 0;
        for (index, proposal) in drafted.iter().copied().enumerate() {
            if let Some(outcome) = self.speculative_proposal_step(
                state,
                activations,
                attention_shape,
                drafted,
                draft_distributions,
                options,
                rng,
                row,
                context,
                committed,
                index,
                proposal,
                vocab,
                &mut accepted,
                &mut overlap_sum,
                &mut overlap_proposals,
            )? {
                return Ok(outcome);
            }
        }
        self.speculative_bonus_token(
            state,
            activations,
            attention_shape,
            options,
            rng,
            row,
            context,
            committed,
            drafted.len(),
            accepted,
            overlap_sum,
            overlap_proposals,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn speculative_proposal_step(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        drafted: &[u32],
        draft_distributions: Option<&[Distribution]>,
        options: &GenerateOptions,
        rng: SamplerRng,
        row: &mut Vec<f32>,
        context: &mut Vec<u32>,
        committed: &mut Vec<u32>,
        index: usize,
        proposal: u32,
        vocab: usize,
        accepted: &mut usize,
        overlap_sum: &mut f64,
        overlap_proposals: &mut usize,
    ) -> Result<Option<SpeculationOutcome>, RuntimeError> {
        self.forward(state, activations, attention_shape)?;
        let position = (state.position - 1) as u64;
        self.capture_speculative_logit(activations, index)?;
        self.read_raw_logit_row(activations, row)?;
        options.penalties.apply(row, context)?;
        let (target, draft) = Self::speculative_proposal_distributions(
            row,
            options,
            draft_distributions,
            index,
            proposal,
            vocab,
            overlap_sum,
            overlap_proposals,
        )?;
        let verdict = verify(&target, &draft, proposal, rng, position)?;
        self.finish_speculative_proposal(
            verdict,
            drafted,
            activations,
            proposal,
            context,
            committed,
            accepted,
            index,
            *overlap_sum,
            *overlap_proposals,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn speculative_proposal_distributions(
        row: &[f32],
        options: &GenerateOptions,
        draft_distributions: Option<&[Distribution]>,
        index: usize,
        proposal: u32,
        vocab: usize,
        overlap_sum: &mut f64,
        overlap_proposals: &mut usize,
    ) -> Result<(Distribution, Distribution), RuntimeError> {
        // Every committed token joins the history before the next position is scored.
        let target = distribution(row, &options.sampler)?;
        let draft = match draft_distributions {
            Some(distributions) => distributions[index].clone(),
            None => point_mass(vocab, proposal)?,
        };
        if draft_distributions.is_some() {
            *overlap_sum += 1.0 - crate::total_variation(&target, &draft)?;
            *overlap_proposals += 1;
        }
        Ok((target, draft))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_speculative_proposal(
        &mut self,
        verdict: Verdict,
        drafted: &[u32],
        activations: &mut Activations<B>,
        proposal: u32,
        context: &mut Vec<u32>,
        committed: &mut Vec<u32>,
        accepted: &mut usize,
        index: usize,
        overlap_sum: f64,
        overlap_proposals: usize,
    ) -> Result<Option<SpeculationOutcome>, RuntimeError> {
        match verdict {
            Verdict::Accept => {
                *accepted += 1;
                committed.push(proposal);
                context.push(proposal);
                self.backend
                    .write_u32(&mut activations.sampled, &[proposal])?;
                Ok(None)
            }
            Verdict::Reject { token } => {
                committed.push(token);
                context.push(token);
                self.backend.write_u32(&mut activations.sampled, &[token])?;
                Ok(Some(SpeculationOutcome {
                    proposed: drafted.len(),
                    accepted: *accepted,
                    evaluations: index + 1,
                    verified_positions: 0,
                    verify_duration: Duration::ZERO,
                    overlap_sum,
                    overlap_proposals,
                }))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn speculative_bonus_token(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        options: &GenerateOptions,
        rng: SamplerRng,
        row: &mut Vec<f32>,
        context: &mut Vec<u32>,
        committed: &mut Vec<u32>,
        proposed: usize,
        accepted: usize,
        overlap_sum: f64,
        overlap_proposals: usize,
    ) -> Result<SpeculationOutcome, RuntimeError> {
        // Every proposal held, so one more evaluation yields a bonus token.
        self.forward(state, activations, attention_shape)?;
        let position = (state.position - 1) as u64;
        self.capture_speculative_logit(activations, proposed)?;
        self.read_raw_logit_row(activations, row)?;
        options.penalties.apply(row, context)?;
        let token = self.sample_host_token(row, &options.sampler, rng, position, None, None)?;
        committed.push(token);
        context.push(token);
        self.backend.write_u32(&mut activations.sampled, &[token])?;
        Ok(SpeculationOutcome {
            proposed,
            accepted,
            evaluations: proposed + 1,
            verified_positions: 0,
            verify_duration: Duration::ZERO,
            overlap_sum,
            overlap_proposals,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn speculative_verify_round(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        verify_activations: &mut VerifyActivations<B>,
        attention_shape: AttentionShape,
        drafted: &[u32],
        draft_distributions: Option<&[Distribution]>,
        options: &GenerateOptions,
        rng: SamplerRng,
        row: &mut Vec<f32>,
        context: &mut Vec<u32>,
        committed: &mut Vec<u32>,
    ) -> Result<SpeculationOutcome, RuntimeError> {
        let (base_position, verify_duration) = self.prepare_verify_round(
            state,
            verify_activations,
            attention_shape,
            drafted,
            context,
        )?;
        let vocab = self.model.config.vocab_size;
        let mut accepted = 0;
        let mut overlap_sum = 0.0;
        let mut overlap_proposals = 0;
        if let Some(outcome) = self.verify_speculative_proposals(
            state,
            activations,
            verify_activations,
            drafted,
            draft_distributions,
            options,
            rng,
            row,
            context,
            committed,
            base_position,
            vocab,
            &mut accepted,
            &mut overlap_sum,
            &mut overlap_proposals,
            verify_duration,
        )? {
            return Ok(outcome);
        }
        self.verify_bonus_token(
            activations,
            verify_activations,
            drafted.len(),
            vocab,
            options,
            rng,
            row,
            context,
            committed,
            base_position,
        )?;
        Ok(SpeculationOutcome {
            proposed: drafted.len(),
            accepted,
            evaluations: 1,
            verified_positions: verify_activations.positions,
            verify_duration,
            overlap_sum,
            overlap_proposals,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_verify_round(
        &mut self,
        state: &mut KvState<B>,
        verify_activations: &mut VerifyActivations<B>,
        attention_shape: AttentionShape,
        drafted: &[u32],
        context: &[u32],
    ) -> Result<(usize, Duration), RuntimeError> {
        let base_position = state.position;
        let current = context.last().copied().ok_or(RuntimeError::EmptyPrompt)?;
        verify_activations.input_tokens.clear();
        verify_activations.input_tokens.push(current);
        verify_activations.input_tokens.extend_from_slice(drafted);
        let input_tokens = verify_activations.input_tokens.clone();
        let started = Instant::now();
        self.forward_verify(state, verify_activations, attention_shape, &input_tokens)?;
        self.backend.read_f32(
            &verify_activations.logits,
            &mut verify_activations.host_logits,
        )?;
        Ok((base_position, started.elapsed()))
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_speculative_proposals(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        verify_activations: &VerifyActivations<B>,
        drafted: &[u32],
        draft_distributions: Option<&[Distribution]>,
        options: &GenerateOptions,
        rng: SamplerRng,
        row: &mut Vec<f32>,
        context: &mut Vec<u32>,
        committed: &mut Vec<u32>,
        base_position: usize,
        vocab: usize,
        accepted: &mut usize,
        overlap_sum: &mut f64,
        overlap_proposals: &mut usize,
        verify_duration: Duration,
    ) -> Result<Option<SpeculationOutcome>, RuntimeError> {
        for (index, proposal) in drafted.iter().copied().enumerate() {
            let (verdict, overlap) = Self::verify_one_proposal(
                verify_activations,
                index,
                vocab,
                proposal,
                draft_distributions,
                options,
                row,
                context,
                rng,
                base_position,
            )?;
            if let Some(overlap) = overlap {
                *overlap_sum += overlap;
                *overlap_proposals += 1;
            }
            match verdict {
                Verdict::Accept => {
                    *accepted += 1;
                    committed.push(proposal);
                    context.push(proposal);
                }
                Verdict::Reject { token } => {
                    committed.push(token);
                    context.push(token);
                    state.truncate(
                        base_position
                            .checked_add(index + 1)
                            .ok_or(RuntimeError::SizeOverflow)?,
                    )?;
                    self.backend.write_u32(&mut activations.sampled, &[token])?;
                    return Ok(Some(SpeculationOutcome {
                        proposed: drafted.len(),
                        accepted: *accepted,
                        evaluations: 1,
                        verified_positions: verify_activations.positions,
                        verify_duration,
                        overlap_sum: *overlap_sum,
                        overlap_proposals: *overlap_proposals,
                    }));
                }
            }
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_one_proposal(
        verify_activations: &VerifyActivations<B>,
        index: usize,
        vocab: usize,
        proposal: u32,
        draft_distributions: Option<&[Distribution]>,
        options: &GenerateOptions,
        row: &mut Vec<f32>,
        context: &[u32],
        rng: SamplerRng,
        base_position: usize,
    ) -> Result<(Verdict, Option<f64>), RuntimeError> {
        let (target, draft) = Self::verify_proposal_distribution(
            verify_activations,
            index,
            vocab,
            proposal,
            draft_distributions,
            options,
            row,
            context,
        )?;
        let overlap = draft_distributions
            .map(|_| crate::total_variation(&target, &draft).map(|value| 1.0 - value))
            .transpose()?;
        let verdict = verify(
            &target,
            &draft,
            proposal,
            rng,
            (base_position + index) as u64,
        )?;
        Ok((verdict, overlap))
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_proposal_distribution(
        verify_activations: &VerifyActivations<B>,
        index: usize,
        vocab: usize,
        proposal: u32,
        draft_distributions: Option<&[Distribution]>,
        options: &GenerateOptions,
        row: &mut Vec<f32>,
        context: &[u32],
    ) -> Result<(Distribution, Distribution), RuntimeError> {
        let start = index.checked_mul(vocab).ok_or(RuntimeError::SizeOverflow)?;
        let end = start.checked_add(vocab).ok_or(RuntimeError::SizeOverflow)?;
        row.clear();
        row.extend_from_slice(
            verify_activations
                .host_logits
                .get(start..end)
                .ok_or(RuntimeError::SizeOverflow)?,
        );
        options.penalties.apply(row, context)?;
        let target = distribution(row, &options.sampler)?;
        let draft = match draft_distributions {
            Some(distributions) => distributions[index].clone(),
            None => point_mass(vocab, proposal)?,
        };
        Ok((target, draft))
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_bonus_token(
        &mut self,
        activations: &mut Activations<B>,
        verify_activations: &VerifyActivations<B>,
        drafted: usize,
        vocab: usize,
        options: &GenerateOptions,
        rng: SamplerRng,
        row: &mut Vec<f32>,
        context: &mut Vec<u32>,
        committed: &mut Vec<u32>,
        base_position: usize,
    ) -> Result<u32, RuntimeError> {
        let start = drafted
            .checked_mul(vocab)
            .ok_or(RuntimeError::SizeOverflow)?;
        let end = start.checked_add(vocab).ok_or(RuntimeError::SizeOverflow)?;
        row.clear();
        row.extend_from_slice(
            verify_activations
                .host_logits
                .get(start..end)
                .ok_or(RuntimeError::SizeOverflow)?,
        );
        options.penalties.apply(row, context)?;
        let target = distribution(row, &options.sampler)?;
        let token = select(&target, rng, (base_position + drafted) as u64)?;
        committed.push(token);
        context.push(token);
        self.backend.write_u32(&mut activations.sampled, &[token])?;
        Ok(token)
    }

    fn validate_draft_distributions(
        draft_distributions: Option<&[Distribution]>,
        proposed: usize,
    ) -> Result<(), RuntimeError> {
        if let Some(distributions) = draft_distributions {
            if distributions.len() != proposed {
                return Err(RuntimeError::CorrectableDistributionCount {
                    proposed,
                    distributions: distributions.len(),
                });
            }
        }
        Ok(())
    }

    pub(super) fn sample(
        &mut self,
        activations: &mut Activations<B>,
        capture: LogitCapture,
        snapshots: &mut Vec<LogitSnapshot>,
        input_position: usize,
    ) -> Result<u32, RuntimeError> {
        self.enqueue_sample(activations)?;
        self.read_sample(activations, capture, snapshots, input_position)
    }

    pub(super) fn greedy_continuation(
        &mut self,
        state: &mut KvState<B>,
        activations: &mut Activations<B>,
        attention_shape: AttentionShape,
        tokens: usize,
    ) -> Result<Vec<u32>, RuntimeError> {
        let mut output = Vec::with_capacity(tokens);
        let mut snapshots = Vec::new();
        output.push(self.sample(
            activations,
            LogitCapture::Disabled,
            &mut snapshots,
            state.position - 1,
        )?);
        while output.len() < tokens {
            self.forward(state, activations, attention_shape)?;
            output.push(self.sample(
                activations,
                LogitCapture::Disabled,
                &mut snapshots,
                state.position - 1,
            )?);
        }
        self.backend.synchronize()?;
        Ok(output)
    }
}

/// Draws one token, through the Mirostat controller when the session has one.
pub(super) fn select_token(
    mirostat: Option<&mut MirostatState>,
    distribution: &Distribution,
    rng: SamplerRng,
    position: u64,
) -> Result<u32, crate::SamplerError> {
    match mirostat {
        Some(controller) => controller.select(distribution, rng, position),
        None => select(distribution, rng, position),
    }
}

pub(super) fn checked_sample_token(token: u32) -> Result<u32, RuntimeError> {
    if token == u32::MAX {
        return Err(crate::SamplerError::AllNaN.into());
    }
    Ok(token)
}

pub(super) fn top_logit_limit(count: usize) -> usize {
    count.saturating_mul(2)
}

pub(super) fn top_logits(values: &[f32], count: usize) -> Result<Vec<Logit>, RuntimeError> {
    let rank = |left: &Logit, right: &Logit| {
        right
            .value
            .total_cmp(&left.value)
            .then(left.token.cmp(&right.token))
    };
    let limit = top_logit_limit(count);
    let mut logits = Vec::with_capacity(limit.min(values.len()));
    let mut cutoff = None;
    for (token, value) in values.iter().copied().enumerate() {
        if value.is_nan() {
            continue;
        }
        let token = u32::try_from(token).map_err(|_| RuntimeError::SizeOverflow)?;
        // Later IDs lose ties at the last retained rank.
        if count == 0 || cutoff.is_some_and(|last| value.total_cmp(&last).is_le()) {
            continue;
        }
        logits.push(Logit { token, value });
        if logits.len() == limit {
            let (_, last, _) = logits.select_nth_unstable_by(count - 1, rank);
            cutoff = Some(last.value);
            logits.truncate(count);
        }
    }
    logits.sort_unstable_by(rank);
    logits.truncate(count);
    // A retained snapshot only needs space for the requested ranks.
    logits.shrink_to_fit();
    Ok(logits)
}

/// Returns the distribution of a drafter that proposes one token outright.
fn point_mass(vocab: usize, token: u32) -> Result<Distribution, RuntimeError> {
    let mut row = vec![f32::NEG_INFINITY; vocab];
    *row.get_mut(token as usize)
        .ok_or(RuntimeError::SizeOverflow)? = 0.0;
    Ok(distribution(&row, &Sampler::greedy())?)
}
