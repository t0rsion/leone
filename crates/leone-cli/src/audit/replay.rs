use super::*;
use leone::{GenerateOptions, KvCacheDtype, PendingPrefill, PrefillProgress};
use std::num::NonZeroUsize;

pub(super) struct ReplayState<B: Backend> {
    pub session: GenerationSession<B>,
    pending: Option<PendingPrefill<B>>,
    chunk_index: usize,
}

impl<B: Backend> ReplayState<B> {
    pub fn new() -> Self {
        Self {
            session: GenerationSession::new(),
            pending: None,
            chunk_index: 0,
        }
    }

    pub fn position(&self) -> usize {
        match &self.pending {
            Some(pending) => pending.prompt_tokens().len() - pending.remaining_tokens(),
            None => self.session.evaluated_tokens().len(),
        }
    }

    /// Rebuilds a reused prefix first, then follows the recorded chunk boundaries.
    pub fn advance_prompt(
        &mut self,
        runtime: &mut Runtime<B>,
        inputs: &AuditInputs,
    ) -> Result<bool> {
        let evaluated = self.position();
        if evaluated >= inputs.prompt {
            return Ok(false);
        }
        let mut end = inputs.prompt;
        if let Some(record) = inputs.served_record() {
            end = inputs.reused_prompt_tokens();
            if evaluated >= end {
                self.advance_recorded(runtime, inputs, &record.prefill.chunks)?;
                return Ok(true);
            }
        }
        let chunk = leone::DEFAULT_PREFILL_CHUNK_TOKENS;
        self.advance(
            runtime,
            &inputs.tokens[..end],
            inputs.config.kv,
            chunk,
            (end - evaluated).min(chunk),
        )?;
        Ok(true)
    }

    fn advance_recorded(
        &mut self,
        runtime: &mut Runtime<B>,
        inputs: &AuditInputs,
        chunks: &[u64],
    ) -> Result<()> {
        let budget = *chunks
            .get(self.chunk_index)
            .ok_or_else(|| invalid("audit prefill schedule ended early"))?;
        // Only the first advance configures the pending prefill.
        let chunk = if self.pending.is_none() {
            chunks.iter().copied().max().unwrap_or(budget)
        } else {
            budget
        };
        self.advance(
            runtime,
            inputs.prompt_tokens(),
            inputs.config.kv,
            usize::try_from(chunk)?,
            usize::try_from(budget)?,
        )?;
        self.chunk_index += 1;
        Ok(())
    }

    pub fn advance(
        &mut self,
        runtime: &mut Runtime<B>,
        tokens: &[u32],
        kv: KvCacheDtype,
        chunk: usize,
        budget: usize,
    ) -> Result<()> {
        let before = self.position();
        let pending = self.begin(runtime, tokens, kv, chunk)?;
        let budget =
            NonZeroUsize::new(budget).ok_or_else(|| invalid("audit prefill chunk is empty"))?;
        let progress = runtime.advance_prefill(pending, budget, || false)?;
        self.finish_advance(runtime, progress)?;
        if self.position() - before != budget.get() {
            return Err(invalid("audit prefill advance differs from its recorded chunk").into());
        }
        Ok(())
    }

    fn finish_advance(
        &mut self,
        runtime: &mut Runtime<B>,
        progress: PrefillProgress<B>,
    ) -> Result<()> {
        match progress {
            PrefillProgress::Pending(pending) => self.pending = Some(pending),
            PrefillProgress::Ready(ready) => runtime.finish_prefill(ready, &mut self.session)?,
            PrefillProgress::Cancelled(_) => {
                return Err(invalid("audit prefill was cancelled").into())
            }
        }
        Ok(())
    }

    fn begin(
        &mut self,
        runtime: &mut Runtime<B>,
        tokens: &[u32],
        kv: KvCacheDtype,
        chunk: usize,
    ) -> Result<PendingPrefill<B>> {
        let pending = match self.pending.take() {
            Some(pending) => pending,
            None => {
                let mut options = GenerateOptions::greedy(1);
                options.decode_execution = crate::decode_execution_for_runtime(runtime, false);
                options.kv_cache_dtype = kv;
                options.prefill_chunk_tokens = chunk;
                runtime.begin_prefill(&mut self.session, tokens, options)?
            }
        };
        Ok(pending)
    }
}
