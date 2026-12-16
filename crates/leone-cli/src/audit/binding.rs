use super::*;
use leone::KvCacheDtype;
use std::{mem::size_of, path::PathBuf};

#[derive(Clone)]
pub(crate) enum ReferenceSource {
    Sequential,
    Oracle {
        logits: PathBuf,
        tokens: PathBuf,
        metadata: PathBuf,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AuditPositions {
    All,
    AtMost(usize),
}

impl AuditPositions {
    fn resolve(self, generated: usize) -> Result<usize> {
        match self {
            Self::All => Ok(generated),
            Self::AtMost(limit) if limit <= generated => Ok(limit),
            Self::AtMost(_) => Err(invalid("audit positions exceed generated token count").into()),
        }
    }
}

#[derive(Clone)]
pub(crate) struct AuditConfig {
    pub kind: AuditKind,
    pub reference: ReferenceSource,
    pub threshold: AuditThreshold,
    pub positions: AuditPositions,
    pub kv: KvCacheDtype,
}

impl AuditConfig {
    pub(crate) fn served() -> Self {
        Self {
            kind: AuditKind::ServedOutput,
            reference: ReferenceSource::Sequential,
            threshold: AuditThreshold::FirstTop1Disagreement,
            positions: AuditPositions::All,
            kv: KvCacheDtype::F16,
        }
    }

    fn validate(&self) -> Result<()> {
        if let AuditThreshold::KldNats { value } = self.threshold {
            if !value.is_finite() || value < 0.0 {
                return Err(invalid("KLD threshold must be finite and nonnegative").into());
            }
        }
        Ok(())
    }
}

pub(crate) struct AuditInputs {
    pub(super) response: ResponseReceipt,
    pub(super) tokens: Vec<u32>,
    pub(super) transcript: Option<AuditTranscript>,
    pub(super) model: ArtifactRef,
    pub(super) config: AuditConfig,
    pub(super) oracle: Option<super::oracle::OracleRows>,
    pub(crate) positions: usize,
    pub(super) prompt: usize,
}

impl AuditInputs {
    /// Binds signed claims, tokens, model identity, and artifacts before replay starts.
    pub(crate) fn bind(
        response: ResponseReceipt,
        tokens: Option<Vec<u32>>,
        transcript: Option<AuditTranscript>,
        model: ArtifactRef,
        config: AuditConfig,
    ) -> Result<Self> {
        response.verify()?;
        config.validate()?;
        if response.claim.model_sha256 != model.sha256 {
            return Err(invalid("model_sha256 binding differs").into());
        }
        let tokens = resolve_tokens(tokens, transcript.as_ref())?;
        let prompt = validate_tokens(&response, &tokens)?;
        validate_transcript(&response, transcript.as_ref(), config.kind)?;
        validate_schedule(&response, transcript.as_ref(), &config)?;
        let generated = tokens.len() - prompt;
        let positions = config.positions.resolve(generated)?;
        let oracle = super::oracle::OracleRows::open(&config.reference, &tokens)?;
        Ok(Self {
            response,
            tokens,
            transcript,
            model,
            config,
            oracle,
            positions,
            prompt,
        })
    }

    pub(crate) fn host_bytes(&self, vocab: usize) -> Result<u64> {
        let tokens = self.tokens.len().checked_mul(32);
        let rows = row_storage_bytes(vocab);
        let running = tokens
            .and_then(|tokens| rows.and_then(|rows| tokens.checked_add(rows)))
            .and_then(|bytes| bytes.checked_add(metric_storage_bytes(self.positions)?))
            .ok_or_else(|| invalid("audit host memory size overflowed"))?;
        let queued = self.queued_host_bytes()?;
        queued
            .checked_add(u64::try_from(running)?)
            .ok_or_else(|| invalid("audit host memory size overflowed").into())
    }

    pub(super) fn served_record(&self) -> Option<&ExecutionRecord> {
        self.transcript
            .as_ref()
            .filter(|_| self.config.kind == AuditKind::ServedOutput)
            .map(|t| &t.execution_record)
    }

    pub(super) fn sampling<B: Backend>(
        &self,
        runtime: &Runtime<B>,
    ) -> Result<Option<super::sampling::SamplingReplay>> {
        if self
            .tokens
            .iter()
            .any(|&token| token as usize >= runtime.vocab_size())
        {
            return Err(invalid("transcript token exceeds model vocabulary").into());
        }
        let Some(record) = self.served_record() else {
            return Ok(None);
        };
        if record.backend != runtime.backend().name() {
            return Err(invalid("execution_record backend binding differs").into());
        }
        super::sampling::SamplingReplay::from_record(record, self.prompt)
    }

    pub(crate) fn prompt_tokens(&self) -> &[u32] {
        &self.tokens[..self.prompt]
    }

    pub(super) fn reused_prompt_tokens(&self) -> usize {
        reused_prefill_tokens(&self.response).expect("validated prefill schedule") as usize
    }

    pub(crate) fn parent_id(&self) -> Option<&str> {
        self.response
            .claim
            .branch_group
            .as_ref()
            .map(|group| group.parent_session.as_str())
    }
}

fn metric_storage_bytes(positions: usize) -> Option<usize> {
    if positions == 0 {
        return Some(0);
    }
    // Both metric vectors grow from four slots by doubling; finalization clones only the scored KLDs.
    let capacity = positions.checked_next_power_of_two()?.max(4);
    let retained = capacity.checked_mul(size_of::<f64>() + size_of::<u64>())?;
    retained.checked_add(positions.checked_mul(size_of::<f64>())?)
}

fn row_storage_bytes(vocab: usize) -> Option<usize> {
    // Subject/reference/sampling rows are FP32; distribution/probabilities are FP64; ordering is usize.
    let rows = 3 * size_of::<f32>() + 2 * size_of::<f64>() + size_of::<usize>();
    // Typical sampling retains scored/sort buffers, selected slots, and replacement order/probabilities.
    let typical = 2 * size_of::<(usize, f64)>() + 2 * size_of::<usize>() + size_of::<f64>();
    // Ordering and selected-slot vectors grow geometrically; row vectors have a four-element minimum.
    let spare = 2 * size_of::<usize>();
    let minimum = 4 * (3 * size_of::<f32>() + spare);
    vocab
        .checked_mul(rows + typical + spare)?
        .checked_add(minimum)
}

fn validate_transcript(
    response: &ResponseReceipt,
    transcript: Option<&AuditTranscript>,
    kind: AuditKind,
) -> Result<()> {
    if let Some(transcript) = transcript {
        if &transcript.response != response {
            return Err(invalid("audit transcript response binding differs").into());
        }
        let binding = response
            .claim
            .audit
            .as_ref()
            .ok_or_else(|| invalid("response audit binding is missing"))?;
        if transcript.execution_record.sha256()? != binding.execution_record_sha256 {
            return Err(invalid("execution_record_sha256 binding differs").into());
        }
        transcript
            .validate()
            .map_err(|error| invalid(format!("audit transcript digest binding: {error}")))?;
    } else if kind == AuditKind::ServedOutput {
        return Err(invalid("served-output requires an audit transcript binding").into());
    }
    Ok(())
}

fn resolve_tokens(
    tokens: Option<Vec<u32>>,
    transcript: Option<&AuditTranscript>,
) -> Result<Vec<u32>> {
    let bound = transcript.map(|record| {
        record
            .prompt_tokens
            .iter()
            .chain(&record.generated_tokens)
            .copied()
            .collect::<Vec<_>>()
    });
    match (tokens, bound) {
        (Some(tokens), Some(bound)) if tokens != bound => {
            Err(invalid("transcript token binding differs").into())
        }
        (Some(tokens), _) | (None, Some(tokens)) => Ok(tokens),
        _ => Err(invalid("audit requires transcript tokens").into()),
    }
}

fn validate_tokens(response: &ResponseReceipt, tokens: &[u32]) -> Result<usize> {
    let claim = &response.claim;
    let prompt = usize::try_from(claim.prompt_tokens)?;
    let count = claim
        .prompt_tokens
        .checked_add(claim.generated_tokens)
        .ok_or_else(|| invalid("transcript token count overflowed"))?;
    if count != tokens.len() as u64 || prompt == 0 {
        return Err(invalid("transcript token count binding differs or prompt is empty").into());
    }
    for (name, stream, expected) in [
        (
            "prompt_tokens_sha256",
            &tokens[..prompt],
            &claim.prompt_tokens_sha256,
        ),
        (
            "response_tokens_sha256",
            &tokens[prompt..],
            &claim.response_tokens_sha256,
        ),
        ("transcript_sha256", tokens, &claim.transcript_sha256),
    ] {
        if token_stream_sha256(stream) != *expected {
            return Err(invalid(format!("{name} binding differs")).into());
        }
    }
    Ok(prompt)
}

fn validate_schedule(
    response: &ResponseReceipt,
    transcript: Option<&AuditTranscript>,
    config: &AuditConfig,
) -> Result<()> {
    let Some(record) = transcript.filter(|_| config.kind == AuditKind::ServedOutput) else {
        return Ok(());
    };
    let execution = &record.execution_record;
    if execution.kv_dtype != crate::kv_dtype_name(config.kv) {
        return Err(invalid("execution_record KV dtype binding differs").into());
    }
    let reused = reused_prefill_tokens(response)?;
    let sum = execution
        .prefill
        .chunks
        .iter()
        .try_fold(reused, |sum, chunk| sum.checked_add(*chunk));
    if execution.prefill.chunks.contains(&0) || sum != Some(response.claim.prompt_tokens) {
        return Err(invalid(
            "execution_record prefill chunks binding differs from prompt and reused_tokens",
        )
        .into());
    }
    Ok(())
}

fn reused_prefill_tokens(response: &ResponseReceipt) -> Result<u64> {
    if response.claim.branch_group.is_none() {
        return Ok(response.claim.session.reused_tokens);
    }
    // Children reuse the whole prompt but inherit the parent's prefill schedule.
    let prefill = response
        .claim
        .prefill
        .as_ref()
        .ok_or_else(|| invalid("branch receipt lacks its prefill record"))?;
    response
        .claim
        .prompt_tokens
        .checked_sub(prefill.computed_tokens)
        .ok_or_else(|| invalid("branch prefill exceeds prompt tokens").into())
}
