use leone::{Backend, GenerationSession, Runtime, RuntimeError};

/// An audit capture failure from the CLI or runtime.
#[derive(Debug, thiserror::Error)]
pub(crate) enum AuditError {
    #[error(transparent)]
    Runtime(#[from] RuntimeError),
    #[error("{0}")]
    Invariant(&'static str),
}

/// Returns the current row's recorded digest or its host reference digest.
///
/// Single-stream generation and teacher-forced prefill record no digests. This
/// includes the dense first token after prefill, replay at context capacity,
/// and constrained (`output_constraint`) requests. The host fallback implements
/// the same `sha256-tree-4k-1` definition as the backend digest.
/// `recorded` identifies a successful batched emission with digests enabled.
/// The host fallback uses the supplied raw row or reads retained logits.
pub(crate) fn session_logit_digest<B: Backend>(
    runtime: &mut Runtime<B>,
    session: &GenerationSession<B>,
    recorded: bool,
    row: Option<&[f32]>,
) -> Result<[u8; 32], AuditError> {
    if recorded {
        return session
            .logit_digests()
            .last()
            .copied()
            .ok_or(AuditError::Invariant(
                "batched token has no recorded logit digest",
            ));
    }
    let mut downloaded = Vec::new();
    let row = match row {
        Some(row) => row,
        None => {
            downloaded.resize(runtime.vocab_size(), 0.0);
            runtime.read_session_logits(session, &mut downloaded)?;
            &downloaded
        }
    };
    Ok(leone::backend::fallback::logit_digest(row))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) mod fixture;
