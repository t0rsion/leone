use super::{GenerateOptions, RuntimeError, Speculation};
use crate::constraint::JsonObjectConstraint;
use crate::MemoryReservation;
use crate::{Backend, BackendError, HostStaging, LoadedModel};

/// Binds output constraints to one request's output-start token index.
///
/// Each quantum uses the complete transcript and this same context. A new
/// completion starts a new context, including when it reuses a model session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationOutputContext {
    output_start: usize,
    constraint: Option<crate::OutputConstraint>,
}

impl GenerationOutputContext {
    pub const fn new(output_start: usize, constraint: Option<crate::OutputConstraint>) -> Self {
        Self {
            output_start,
            constraint,
        }
    }

    /// Returns whether the request applies an output constraint.
    pub const fn is_constrained(self) -> bool {
        self.constraint.is_some()
    }

    pub(super) fn prepare<B: Backend>(
        self,
        model: &LoadedModel<B>,
        staging: &HostStaging,
        transcript: &[u32],
        options: &GenerateOptions,
    ) -> Result<PreparedOutputConstraint, RuntimeError> {
        if self.constraint != options.output_constraint {
            return Err(RuntimeError::OutputContextMismatch);
        }
        self.prepare_constraint(
            model,
            staging,
            transcript,
            options.max_tokens,
            options.speculation,
        )
    }

    pub(super) fn prepare_constraint<B: Backend>(
        self,
        model: &LoadedModel<B>,
        staging: &HostStaging,
        transcript: &[u32],
        max_tokens: usize,
        speculation: Speculation,
    ) -> Result<PreparedOutputConstraint, RuntimeError> {
        if self.output_start > transcript.len() {
            return Err(RuntimeError::OutputContextMismatch);
        }
        if self.constraint.is_none() {
            return Ok(PreparedOutputConstraint {
                constraint: None,
                _metadata: None,
            });
        }
        if speculation != Speculation::Disabled {
            return Err(RuntimeError::ConstraintSpeculation);
        }
        let capacity =
            self.byte_capacity(transcript, max_tokens, model.tokenizer.max_token_bytes())?;
        let metadata = staging
            .reserve(grammar_buffer_bound(capacity)?)
            .map_err(BackendError::from)?;
        let mut constraint = JsonObjectConstraint::with_capacity(capacity)?;
        constraint.replay(
            &transcript[self.output_start..],
            &model.tokenizer,
            model.stop_tokens(),
        )?;
        Ok(PreparedOutputConstraint {
            constraint: Some(constraint),
            _metadata: Some(metadata),
        })
    }

    fn byte_capacity(
        self,
        transcript: &[u32],
        max_tokens: usize,
        token_bytes: usize,
    ) -> Result<usize, RuntimeError> {
        let output_tokens = transcript.len() - self.output_start;
        output_tokens
            .checked_add(max_tokens)
            .and_then(|tokens| tokens.checked_mul(token_bytes))
            .ok_or(RuntimeError::SizeOverflow)
    }
}

pub(super) struct PreparedOutputConstraint {
    pub constraint: Option<JsonObjectConstraint>,
    _metadata: Option<MemoryReservation>,
}

fn grammar_buffer_bound(capacity: usize) -> Result<u64, RuntimeError> {
    // The bound covers byte buffers, Vec growth, and the parser error allocation.
    let bytes = capacity
        .checked_mul(8)
        .and_then(|bytes| bytes.checked_add(256))
        .ok_or(RuntimeError::SizeOverflow)?;
    u64::try_from(bytes).map_err(|_| RuntimeError::SizeOverflow)
}

#[cfg(test)]
mod tests;
