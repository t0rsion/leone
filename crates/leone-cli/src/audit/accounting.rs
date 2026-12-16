use super::*;
use std::mem::size_of;

impl AuditInputs {
    pub(crate) fn queued_host_bytes(&self) -> Result<u64> {
        // JSON bounds string payloads; vector capacities bound retained transcript storage.
        let metadata = serde_json::to_vec(&(&self.response, &self.transcript, &self.model))?;
        let bytes = sum([
            size_of::<Self>(),
            metadata.len(),
            vector_bytes(&self.tokens)?,
            self.transcript.as_ref().map_or(Ok(0), transcript_vectors)?,
            reference_paths(&self.config.reference)?,
            self.oracle
                .as_ref()
                .map_or(Ok(0), |oracle| oracle.host_bytes())?,
        ])?;
        Ok(u64::try_from(bytes)?)
    }
}

fn transcript_vectors(record: &AuditTranscript) -> Result<usize> {
    sum([
        vector_bytes(&record.prompt_tokens)?,
        vector_bytes(&record.generated_tokens)?,
        vector_bytes(&record.logit_digests)?,
        execution_vectors(&record.execution_record)?,
    ])
}

fn execution_vectors(record: &ExecutionRecord) -> Result<usize> {
    sum([
        vector_bytes(&record.prefill.chunks)?,
        decode_vectors(&record.decode)?,
        vector_bytes(&record.spans)?,
        vector_bytes(&record.sampler.truncations)?,
        vector_bytes(&record.sampler.penalties.dry.breakers)?,
        vector_bytes(&record.controller.penalty_tokens)?,
    ])
}

fn decode_vectors(runs: &Vec<DecodeRun>) -> Result<usize> {
    let mut bytes = vector_bytes(runs)?;
    for run in runs {
        bytes = sum([bytes, vector_bytes(&run.members)?])?;
    }
    Ok(bytes)
}

fn reference_paths(reference: &ReferenceSource) -> Result<usize> {
    match reference {
        ReferenceSource::Sequential => Ok(0),
        ReferenceSource::Oracle {
            logits,
            tokens,
            metadata,
        } => sum([logits.capacity(), tokens.capacity(), metadata.capacity()]),
    }
}

fn vector_bytes<T>(values: &Vec<T>) -> Result<usize> {
    values
        .capacity()
        .checked_mul(size_of::<T>())
        .ok_or_else(|| invalid("audit host memory size overflowed").into())
}

fn sum(bytes: impl IntoIterator<Item = usize>) -> Result<usize> {
    bytes
        .into_iter()
        .try_fold(0usize, |total, bytes| total.checked_add(bytes))
        .ok_or_else(|| invalid("audit host memory size overflowed").into())
}
