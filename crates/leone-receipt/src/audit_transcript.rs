use crate::{AuditBinding, Error, ExecutionRecord, ResponseReceipt, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// A signed response with its token streams, logit digests, and execution record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuditTranscript {
    pub schema_version: u32,
    pub response: ResponseReceipt,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    pub logit_digests: Vec<String>,
    pub execution_record: ExecutionRecord,
}

/// Hashes token IDs as consecutive little-endian u32 values.
pub fn token_stream_sha256(tokens: &[u32]) -> String {
    let mut hash = Sha256::new();
    for token in tokens {
        hash.update(token.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

impl AuditTranscript {
    /// Verifies the response and every transcript binding.
    pub fn validate(&self) -> Result<()> {
        if self.schema_version != 1 {
            return Err(Error::validation(
                "unsupported audit transcript schema version",
            ));
        }
        self.response.verify()?;
        let binding = self
            .response
            .claim
            .audit
            .as_ref()
            .ok_or_else(|| Error::validation("audit transcript requires an audit binding"))?;
        self.validate_tokens()?;
        self.validate_digest_count(binding)?;
        self.validate_digest_binding(binding)
    }

    fn validate_digest_binding(&self, binding: &AuditBinding) -> Result<()> {
        let digests = self
            .logit_digests
            .iter()
            .map(|digest| decode_digest(digest))
            .collect::<Result<Vec<_>>>()?;
        if AuditBinding::from_digests(&digests, &self.execution_record)? != *binding {
            return Err(Error::validation("audit transcript binding differs"));
        }
        Ok(())
    }

    fn validate_digest_count(&self, binding: &AuditBinding) -> Result<()> {
        if self.logit_digests.len() != self.generated_tokens.len()
            || self.logit_digests.len() as u64 != binding.digest_count
        {
            return Err(Error::validation("audit transcript digest counts differ"));
        }
        Ok(())
    }

    fn validate_tokens(&self) -> Result<()> {
        let claim = &self.response.claim;
        let mut transcript = self.prompt_tokens.clone();
        transcript.extend_from_slice(&self.generated_tokens);
        for (tokens, expected) in [
            (&self.prompt_tokens, &claim.prompt_tokens_sha256),
            (&self.generated_tokens, &claim.response_tokens_sha256),
            (&transcript, &claim.transcript_sha256),
        ] {
            if token_stream_sha256(tokens) != *expected {
                return Err(Error::validation("audit transcript token hash differs"));
            }
        }
        if self.prompt_tokens.len() as u64 != claim.prompt_tokens
            || self.generated_tokens.len() as u64 != claim.generated_tokens
        {
            return Err(Error::validation("audit transcript token counts differ"));
        }
        Ok(())
    }

    /// Parses and validates an audit transcript.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let record: Self = serde_json::from_slice(bytes)?;
        record.validate()?;
        Ok(record)
    }

    /// Serializes a validated audit transcript as JSON with a trailing newline.
    pub fn to_json(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let mut bytes = serde_json::to_vec_pretty(self)?;
        bytes.push(b'\n');
        Ok(bytes)
    }
}

fn decode_digest(value: &str) -> Result<[u8; 32]> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(Error::validation(
            "logit digest must contain 64 lowercase hex digits",
        ));
    }
    let mut bytes = [0; 32];
    for (output, pair) in bytes.iter_mut().zip(value.as_bytes().chunks_exact(2)) {
        *output = (hex_digit(pair[0]) << 4) | hex_digit(pair[1]);
    }
    Ok(bytes)
}

fn hex_digit(byte: u8) -> u8 {
    if byte.is_ascii_digit() {
        byte - b'0'
    } else {
        byte - b'a' + 10
    }
}
