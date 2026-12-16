use super::*;
use leone::{
    Dry, GenerationOutputContext, MirostatConfig, MirostatState, OutputConstraint, Penalties,
    PenaltyWindow, Sampler, SamplerRng, Temperature, Truncation,
};
use std::num::NonZeroUsize;

/// The recorded sampler, rebuilt to select tokens from replayed logit rows.
pub(super) struct SamplingReplay {
    sampler: Sampler,
    penalties: Penalties,
    rng: SamplerRng,
    mirostat: Option<MirostatState>,
    output: GenerationOutputContext,
    row: Vec<f32>,
}

impl SamplingReplay {
    /// Returns `None` for an unknown output constraint.
    pub(super) fn from_record(record: &ExecutionRecord, prompt: usize) -> Result<Option<Self>> {
        let settings = &record.sampler;
        let constraint = match settings.output_constraint.as_deref() {
            None => None,
            Some("json-object") => Some(OutputConstraint::JsonObject),
            Some(_) => return Ok(None),
        };
        let temperature = settings
            .temperature
            .map_or(Temperature::Greedy, Temperature::Scaled);
        let truncations = settings
            .truncations
            .iter()
            .map(truncation)
            .collect::<Result<_>>()?;
        Ok(Some(Self {
            sampler: Sampler {
                temperature,
                truncations,
            },
            penalties: penalties(&settings.penalties)?,
            rng: SamplerRng::new(record.seed),
            mirostat: controller(record)?,
            output: GenerationOutputContext::new(prompt, constraint),
            row: Vec::new(),
        }))
    }

    /// Returns true when later selections depend on every earlier selection.
    pub(super) fn is_stateful(&self) -> bool {
        self.mirostat.is_some() || self.output.is_constrained()
    }

    /// Selects the token that follows `context` from its raw logit row.
    ///
    /// The draw position is the index of the last context token, as in decode.
    pub(super) fn select<B: Backend>(
        &mut self,
        runtime: &Runtime<B>,
        logits: &[f32],
        context: &[u32],
    ) -> Result<u32> {
        self.row.clear();
        self.row.extend_from_slice(logits);
        self.penalties.apply(&mut self.row, context)?;
        Ok(runtime.select_from_logits(
            &mut self.row,
            context,
            self.output,
            &self.sampler,
            self.rng,
            self.mirostat.as_mut(),
        )?)
    }
}

fn controller(record: &ExecutionRecord) -> Result<Option<MirostatState>> {
    match (record.sampler.mirostat, record.controller.mirostat_mu) {
        (None, None) => Ok(None),
        (Some(config), Some(mu)) => Ok(Some(MirostatState::from_parts(
            MirostatConfig::new(config.target_surprise, config.learning_rate)?,
            mu,
        )?)),
        _ => Err(invalid("Mirostat settings and controller state disagree").into()),
    }
}

/// Rebuilds a stage by matching its recorded kind against `Truncation::name`.
fn truncation(stage: &TruncationStage) -> Result<Truncation> {
    if stage.kind == Truncation::TopK(NonZeroUsize::MIN).name() {
        return Ok(Truncation::TopK(top_k(stage.value)?));
    }
    let scalar: [fn(f64) -> Truncation; 9] = [
        Truncation::TopP,
        Truncation::MinP,
        Truncation::TopA,
        Truncation::TailFree,
        Truncation::Typical,
        Truncation::Epsilon,
        Truncation::Eta,
        Truncation::MinK,
        Truncation::TopNSigma,
    ];
    scalar
        .into_iter()
        .map(|make| make(stage.value))
        .find(|truncation| truncation.name() == stage.kind)
        .ok_or_else(|| invalid(format!("unknown truncation stage {}", stage.kind)).into())
}

fn top_k(value: f64) -> Result<NonZeroUsize> {
    let count = value as usize;
    if count as f64 != value {
        return Err(invalid("top-k value is not a token count").into());
    }
    NonZeroUsize::new(count).ok_or_else(|| invalid("top-k value is zero").into())
}

fn penalties(settings: &PenaltySettings) -> Result<Penalties> {
    let window = match settings.window {
        PenaltyWindowSettings::Disabled => PenaltyWindow::Disabled,
        PenaltyWindowSettings::Finite { tokens } => {
            PenaltyWindow::from_size(usize::try_from(tokens)?)
        }
        PenaltyWindowSettings::FullHistory => PenaltyWindow::FullHistory,
    };
    Ok(Penalties {
        repetition: settings.repetition,
        presence: settings.presence,
        frequency: settings.frequency,
        window,
        dry: Dry {
            multiplier: settings.dry.multiplier,
            base: settings.dry.base,
            allowed_length: usize::try_from(settings.dry.allowed_length)?,
            window: usize::try_from(settings.dry.window)?,
            breakers: settings.dry.breakers.clone(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_truncation_kind_rebuilds_from_its_record() {
        for (expected, value) in [
            (Truncation::TopK(NonZeroUsize::new(7).unwrap()), 7.0),
            (Truncation::TopP(0.9), 0.9),
            (Truncation::MinP(0.05), 0.05),
            (Truncation::TopA(0.2), 0.2),
            (Truncation::TailFree(0.95), 0.95),
            (Truncation::Typical(0.8), 0.8),
            (Truncation::Epsilon(0.001), 0.001),
            (Truncation::Eta(0.002), 0.002),
            (Truncation::MinK(3.0), 3.0),
            (Truncation::TopNSigma(1.5), 1.5),
        ] {
            let stage = TruncationStage {
                kind: expected.name().into(),
                value,
            };
            assert_eq!(truncation(&stage).unwrap(), expected);
        }
    }

    #[test]
    fn unknown_kinds_and_fractional_top_k_are_rejected() {
        for (kind, value) in [("top-q", 0.5), ("top-k", 2.5), ("top-k", 0.0)] {
            let stage = TruncationStage {
                kind: kind.into(),
                value,
            };
            assert!(truncation(&stage).is_err(), "{kind} {value}");
        }
    }
}
