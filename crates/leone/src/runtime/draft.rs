use super::*;

pub(super) struct GenerationDraft {
    pub(super) drafted: Draft,
    pub(super) adaptive_round: Option<(std::num::NonZeroUsize, Duration)>,
    pub(super) correctable_round: Option<(
        Option<crate::CorrectablePlan>,
        std::num::NonZeroUsize,
        Duration,
    )>,
    pub(super) correctable_distributions: Option<Vec<Distribution>>,
}

struct CorrectableDraftContext<'a> {
    prompt_tokens: &'a [u32],
    tokens: &'a [u32],
    context: &'a mut Vec<u32>,
    state_position: usize,
    rng: SamplerRng,
    correctable_controller: &'a mut Option<CorrectableController>,
}

impl<B: Backend> Runtime<B> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn choose_generation_draft(
        options: &GenerateOptions,
        prompt_tokens: &[u32],
        tokens: &[u32],
        context: &mut Vec<u32>,
        state_position: usize,
        rng: SamplerRng,
        adaptive_controller: &mut Option<crate::adaptive_draft::AdaptiveController>,
        correctable_controller: &mut Option<CorrectableController>,
    ) -> Result<GenerationDraft, RuntimeError> {
        match &options.speculation {
            Speculation::Disabled => Ok(Self::plain_generation_draft()),
            Speculation::Suffix(drafter) => {
                context.truncate(prompt_tokens.len());
                context.extend_from_slice(tokens);
                let available_proposals = options
                    .max_tokens
                    .saturating_sub(tokens.len())
                    .saturating_sub(1);
                let mut drafted = drafter.draft(context);
                if let Draft::Tokens(proposals) = &mut drafted {
                    proposals.truncate(available_proposals);
                    if proposals.is_empty() {
                        drafted = Draft::Nothing;
                    }
                }
                Ok(GenerationDraft {
                    drafted,
                    adaptive_round: None,
                    correctable_round: None,
                    correctable_distributions: None,
                })
            }
            Speculation::Adaptive(drafter) => Self::adaptive_generation_draft(
                options,
                drafter,
                prompt_tokens,
                tokens,
                context,
                adaptive_controller,
            ),
            Speculation::Correctable(drafter) => Self::correctable_generation_draft(
                options,
                drafter,
                CorrectableDraftContext {
                    prompt_tokens,
                    tokens,
                    context,
                    state_position,
                    rng,
                    correctable_controller,
                },
            ),
        }
    }

    fn plain_generation_draft() -> GenerationDraft {
        GenerationDraft {
            drafted: Draft::Nothing,
            adaptive_round: None,
            correctable_round: None,
            correctable_distributions: None,
        }
    }

    fn adaptive_generation_draft(
        options: &GenerateOptions,
        drafter: &crate::adaptive_draft::AdaptiveDrafter,
        prompt_tokens: &[u32],
        tokens: &[u32],
        context: &mut Vec<u32>,
        adaptive_controller: &mut Option<crate::adaptive_draft::AdaptiveController>,
    ) -> Result<GenerationDraft, RuntimeError> {
        let controller_start = Instant::now();
        context.truncate(prompt_tokens.len());
        context.extend_from_slice(tokens);
        let mut proposal = drafter.propose(context);
        let available_proposals = options
            .max_tokens
            .saturating_sub(tokens.len())
            .saturating_sub(1);
        if let Some(candidate) = proposal.as_mut() {
            candidate.tokens.truncate(available_proposals);
            if candidate.tokens.is_empty() {
                proposal = None;
            }
        }
        let proposal_tokens = proposal
            .as_ref()
            .map_or(0, |proposal| proposal.tokens.len());
        let controller = adaptive_controller
            .as_mut()
            .expect("adaptive speculation creates a controller");
        if let Some(proposal) = proposal.as_ref() {
            controller
                .record_source(proposal.source)
                .expect("one generation cannot overflow adaptive counters");
        }
        let decision = controller.decide(proposal_tokens);
        let controller_duration = controller_start.elapsed();
        let (drafted, verifier_positions) = match decision {
            crate::adaptive_draft::AdaptiveDecision::Plain { .. } => (
                Draft::Nothing,
                std::num::NonZeroUsize::new(1).expect("one is nonzero"),
            ),
            crate::adaptive_draft::AdaptiveDecision::Speculate {
                verifier_positions, ..
            } => {
                let mut drafted = proposal
                    .take()
                    .expect("speculation requires a proposal")
                    .tokens;
                drafted.truncate(verifier_positions.get() - 1);
                (Draft::Tokens(drafted), verifier_positions)
            }
        };
        Ok(GenerationDraft {
            drafted,
            adaptive_round: Some((verifier_positions, controller_duration)),
            correctable_round: None,
            correctable_distributions: None,
        })
    }

    fn correctable_generation_draft(
        options: &GenerateOptions,
        drafter: &crate::correctable::CorrectableDrafter,
        draft_context: CorrectableDraftContext<'_>,
    ) -> Result<GenerationDraft, RuntimeError> {
        let CorrectableDraftContext {
            prompt_tokens,
            tokens,
            context,
            state_position,
            rng,
            correctable_controller,
        } = draft_context;
        let controller_start = Instant::now();
        context.truncate(prompt_tokens.len());
        context.extend_from_slice(tokens);
        let remaining = options.max_tokens.saturating_sub(tokens.len());
        let maximum_positions = remaining.min(drafter.maximum_verifier_positions());
        let available = if maximum_positions >= 2 {
            drafter.available_plans(context)
        } else {
            [false; 4]
        };
        let controller = correctable_controller
            .as_mut()
            .expect("correctable speculation creates a controller");
        let decision = controller.decide(available, maximum_positions.max(1))?;
        let controller_duration = controller_start.elapsed();
        match decision {
            crate::CorrectableDecision::Plain { .. } => Ok(GenerationDraft {
                drafted: Draft::Nothing,
                adaptive_round: None,
                correctable_round: Some((
                    None,
                    std::num::NonZeroUsize::new(1).expect("one is nonzero"),
                    controller_duration,
                )),
                correctable_distributions: None,
            }),
            crate::CorrectableDecision::Speculate {
                plan,
                verifier_positions,
                ..
            } => {
                let proposal = drafter.propose(
                    plan,
                    context,
                    verifier_positions.get() - 1,
                    rng,
                    state_position as u64,
                )?;
                Ok(match proposal {
                    Some(proposal) => {
                        let drafted = proposal.tokens();
                        let distributions = Some(proposal.distributions());
                        let correctable_round = Some((
                            Some(proposal.plan),
                            std::num::NonZeroUsize::new(drafted.len() + 1)
                                .expect("a proposal has one or more tokens"),
                            controller_duration,
                        ));
                        GenerationDraft {
                            drafted: Draft::Tokens(drafted),
                            adaptive_round: None,
                            correctable_round,
                            correctable_distributions: distributions,
                        }
                    }
                    None => GenerationDraft {
                        drafted: Draft::Nothing,
                        adaptive_round: None,
                        correctable_round: Some((
                            None,
                            std::num::NonZeroUsize::new(1).expect("one is nonzero"),
                            controller_duration,
                        )),
                        correctable_distributions: None,
                    },
                })
            }
        }
    }
}
