use super::*;
use crate::cpu::SamplingEvent;
use crate::CpuBackend;

struct Fixture {
    runtime: Runtime<CpuBackend>,
    sessions: [GenerationSession<CpuBackend>; 2],
    transcripts: [Vec<u32>; 2],
}

impl Fixture {
    fn new(options: &[GenerateOptions; 2]) -> Self {
        let mut fixture = Self {
            runtime: super::tests::cycle_runtime(),
            sessions: std::array::from_fn(|_| GenerationSession::new()),
            transcripts: [vec![0, 1, 2, 3], vec![0, 1, 3, 2]],
        };
        for (index, option) in options.iter().enumerate() {
            let result = fixture
                .runtime
                .generate_session_tokens(
                    &mut fixture.sessions[index],
                    &fixture.transcripts[index],
                    option.clone(),
                    |_| Ok(()),
                    || false,
                )
                .unwrap();
            fixture.transcripts[index].extend(result.tokens);
        }
        fixture.runtime.backend.sampling_events = Some(Vec::new());
        fixture
    }

    fn run(&mut self, options: &[GenerateOptions; 2]) -> Result<Vec<GeneratedToken>, RuntimeError> {
        let mut inputs = self
            .sessions
            .iter_mut()
            .zip(&self.transcripts)
            .zip(options)
            .map(|((session, transcript), options)| BatchSession {
                session,
                transcript,
                options,
            })
            .collect::<Vec<_>>();
        self.runtime.generate_session_batch_token(&mut inputs)
    }

    fn assert_scalar_reads(&self) {
        assert_eq!(
            self.runtime.backend.sampling_events.as_deref().unwrap(),
            [
                SamplingEvent::Argmax,
                SamplingEvent::Argmax,
                SamplingEvent::ReadU32(1),
                SamplingEvent::ReadU32(1),
            ]
        );
    }

    fn assert_full_logit_read(&self) {
        assert_eq!(
            self.runtime.backend.sampling_events.as_deref().unwrap(),
            [SamplingEvent::ReadF32(2 * self.runtime.vocab_size())]
        );
    }
}

fn eager_greedy() -> GenerateOptions {
    GenerateOptions {
        decode_execution: DecodeExecution::Eager,
        ..GenerateOptions::greedy(1)
    }
}

#[test]
fn greedy_batch_queues_argmax_before_scalar_reads_and_preserves_resume() {
    let options = [eager_greedy(), eager_greedy()];
    let mut fixture = Fixture::new(&options);
    let tokens = fixture.run(&options).unwrap();
    assert_eq!(
        tokens.iter().map(|token| token.id).collect::<Vec<_>>(),
        [1, 0]
    );
    fixture.assert_scalar_reads();
    for (index, token) in tokens.into_iter().enumerate() {
        assert_eq!(
            fixture.sessions[index].evaluated_tokens,
            fixture.transcripts[index]
        );
        let result = fixture
            .runtime
            .generate_session_tokens(
                &mut fixture.sessions[index],
                &fixture.transcripts[index],
                options[index].clone(),
                |_| Ok(()),
                || false,
            )
            .unwrap();
        assert_eq!(result.tokens, [token.id]);
        assert_eq!(
            fixture.sessions[index].last_replay().reuse_class,
            SessionReuseClass::ExactRepeat
        );
        fixture.transcripts[index].push(token.id);
        let result = fixture
            .runtime
            .generate_session_tokens(
                &mut fixture.sessions[index],
                &fixture.transcripts[index],
                options[index].clone(),
                |_| Ok(()),
                || false,
            )
            .unwrap();
        assert_eq!(result.tokens, [(token.id + 1) % 4]);
    }
}

#[test]
fn mixed_batch_preserves_host_sampling_for_stochastic_rows_and_penalties() {
    let mut stochastic = eager_greedy();
    stochastic.sampler = Sampler::temperature(1.1);
    stochastic.seed = 97;
    let mut penalized = eager_greedy();
    penalized.penalties.presence = 10.0;
    for fallback in [stochastic, penalized] {
        let options = [eager_greedy(), fallback];
        let mut fixture = Fixture::new(&options);
        let tokens = fixture.run(&options).unwrap();
        fixture.assert_full_logit_read();
        for (index, token) in tokens.into_iter().enumerate() {
            let mut reference = super::tests::cycle_runtime();
            let expected = reference
                .generate_session_tokens(
                    &mut GenerationSession::new(),
                    &fixture.transcripts[index],
                    options[index].clone(),
                    |_| Ok(()),
                    || false,
                )
                .unwrap();
            assert_eq!(expected.tokens, [token.id]);
        }
    }
}

#[test]
fn retained_mirostat_controller_keeps_the_host_path() {
    let mut controlled = eager_greedy();
    controlled.mirostat = Some(MirostatConfig::new(3.0, 0.1).unwrap());
    let mut fixture = Fixture::new(&[eager_greedy(), controlled]);
    let before = fixture.sessions[1].mirostat.unwrap();
    fixture.run(&[eager_greedy(), eager_greedy()]).unwrap();
    fixture.assert_full_logit_read();
    assert_ne!(fixture.sessions[1].mirostat.unwrap(), before);
}

#[test]
fn invalid_inactive_penalties_keep_the_host_paths_typed_errors() {
    let disabled = Penalties {
        window: crate::PenaltyWindow::Disabled,
        ..Penalties::none()
    };
    let cases = [
        (
            Penalties {
                repetition: 0.0,
                ..disabled.clone()
            },
            crate::PenaltyError::Repetition,
        ),
        (
            Penalties {
                repetition: f64::NAN,
                ..disabled.clone()
            },
            crate::PenaltyError::Repetition,
        ),
        (
            Penalties {
                presence: f64::NAN,
                ..disabled.clone()
            },
            crate::PenaltyError::Presence,
        ),
        (
            Penalties {
                frequency: f64::INFINITY,
                ..disabled
            },
            crate::PenaltyError::Frequency,
        ),
        (
            Penalties {
                dry: crate::Dry {
                    base: 0.0,
                    ..crate::Dry::disabled()
                },
                ..Penalties::none()
            },
            crate::PenaltyError::Dry { field: "base" },
        ),
        (
            Penalties {
                dry: crate::Dry {
                    allowed_length: 0,
                    ..crate::Dry::disabled()
                },
                ..Penalties::none()
            },
            crate::PenaltyError::Dry {
                field: "allowed length",
            },
        ),
    ];
    for (penalties, expected) in cases {
        assert!(!penalties.is_active());
        let mut options = [eager_greedy(), eager_greedy()];
        let mut fixture = Fixture::new(&options);
        options[0].penalties = penalties;
        let error = fixture.run(&options).unwrap_err();
        assert!(matches!(
            error,
            RuntimeError::SessionFailure {
                effect: SessionFailureEffect::Quarantine,
                source,
            } if matches!(source.as_ref(), RuntimeError::Penalty(actual) if actual == &expected)
        ));
        fixture.assert_scalar_reads();
    }
}

#[test]
fn invalid_greedy_batch_quarantines_after_the_append_commit() {
    let options = [eager_greedy(), eager_greedy()];
    let mut fixture = Fixture::new(&options);
    let bytes: Vec<_> = vec![f32::NAN; fixture.runtime.model.config.n_embd]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    fixture.runtime.model.weights.output_norm = fixture
        .runtime
        .backend
        .upload(
            BufferLayout::f32(fixture.runtime.model.config.n_embd).unwrap(),
            &bytes,
        )
        .unwrap();
    let error = fixture.run(&options).unwrap_err();
    assert!(matches!(
        error,
        RuntimeError::SessionFailure {
            effect: SessionFailureEffect::Quarantine,
            source,
        } if matches!(*source, RuntimeError::Sampler(crate::SamplerError::AllNaN))
    ));
    fixture.assert_scalar_reads();
    for (session, transcript) in fixture.sessions.iter().zip(&fixture.transcripts) {
        assert_eq!(session.dense_state().unwrap().position, transcript.len());
        assert_eq!(session.evaluated_tokens.len() + 1, transcript.len());
        assert!(session.retained_logits_position.is_none());
        assert!(!session.dense_state().unwrap().has_pending_append());
    }
}
