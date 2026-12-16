use crate::validate::validate_sha256;
use crate::{sha256_bytes, Error, ExecutionRecord, Result};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// The response schema version whose claims carry no branch group and no audit binding.
pub const RESPONSE_SCHEMA_V1: u32 = 1;
/// The response schema version that adds branch groups and audit bindings.
pub const RESPONSE_SCHEMA_V2: u32 = 2;

/// Selects the response schema version for a request's choice count and audit setting.
pub const fn response_schema_version(choices: std::num::NonZeroU32, audit_digests: bool) -> u32 {
    if choices.get() == 1 && !audit_digests {
        RESPONSE_SCHEMA_V1
    } else {
        RESPONSE_SCHEMA_V2
    }
}

/// Reuse and replay counts bound into one served response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionReplayRecord {
    pub session_id: String,
    pub reuse_class: String,
    pub cached_tokens: u64,
    pub reused_tokens: u64,
    pub replayed_tokens: u64,
    pub computed_tokens: u64,
}

/// The server-side prefill timing bound into a schema version 2 response.
///
/// `wall_ns` sums monotonic wall time for this request's prefill quanta. A
/// fully reused prompt records zero for `wall_ns`, `quanta`, and
/// `computed_tokens`. Computed tokens include replayed tokens and exclude reused tokens.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponsePrefillRecord {
    pub wall_ns: u64,
    pub quanta: u64,
    pub computed_tokens: u64,
    pub clock: String,
}

impl Default for ResponsePrefillRecord {
    fn default() -> Self {
        Self {
            wall_ns: 0,
            quanta: 0,
            computed_tokens: 0,
            clock: "monotonic".to_owned(),
        }
    }
}

/// The canonical fields signed for one served response.
///
/// Version 1 omits branch, prefill, audit, and sampler bindings.
/// Version 2 requires prefill, the sampler definition, and at least one branch or audit binding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponseClaim {
    pub schema_version: u32,
    pub receipt_id: Uuid,
    #[serde(with = "crate::timestamp")]
    pub created_utc: Timestamp,
    pub engine_version: String,
    pub model_sha256: String,
    pub request_sha256: String,
    pub prompt_tokens_sha256: String,
    pub response_tokens_sha256: String,
    pub transcript_sha256: String,
    pub seed: u64,
    pub prompt_tokens: u64,
    pub generated_tokens: u64,
    pub finish_reason: String,
    pub cancelled: bool,
    pub session: SessionReplayRecord,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill: Option<ResponsePrefillRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler_definition: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch_group: Option<BranchGroupBinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<AuditBinding>,
}

/// The completion and parent session shared by multiple response choices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BranchGroupBinding {
    pub group_id: String,
    pub parent_session: String,
    pub choice: u32,
    pub choices: u32,
}

/// The digest sequence and execution record bound to one response.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuditBinding {
    pub digest_definition: String,
    pub digest_count: u64,
    pub logit_digests_sha256: String,
    pub execution_record_sha256: String,
}

/// The identifier for the per-token logit digest definition.
///
/// Leaves hash `0x00 || chunk` for consecutive 4 KiB chunks of little-endian FP32 bytes.
/// The row hashes `0x01 || ordered leaf digests`, without a vocabulary-size prefix.
pub const LOGIT_DIGEST_DEFINITION: &str = "sha256-tree-4k-1";

impl AuditBinding {
    /// Binds the ordered token digests and validated canonical execution record.
    pub fn from_digests(digests: &[[u8; 32]], execution_record: &ExecutionRecord) -> Result<Self> {
        Ok(Self {
            digest_definition: LOGIT_DIGEST_DEFINITION.to_owned(),
            digest_count: digests.len() as u64,
            logit_digests_sha256: sha256_bytes(&digests.concat()),
            execution_record_sha256: execution_record.sha256()?,
        })
    }
}

/// An Ed25519 signature and its canonical response claim.
///
/// Versions 1 and 2 validate their binding rules before signature verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponseReceipt {
    pub claim: ResponseClaim,
    pub public_key_ed25519: String,
    pub signature_ed25519: String,
}

impl ResponseReceipt {
    /// Signs one checked claim with a local Ed25519 key.
    pub fn sign(claim: ResponseClaim, key: &SigningKey) -> Result<Self> {
        validate_claim(&claim)?;
        let payload = serde_json::to_vec(&claim)?;
        let signature = key.sign(&payload);
        Ok(Self {
            claim,
            public_key_ed25519: encode_hex(key.verifying_key().as_bytes()),
            signature_ed25519: encode_hex(&signature.to_bytes()),
        })
    }

    /// Verifies the schema and signature against the embedded public key.
    ///
    /// This proves internal consistency, not signer identity.
    /// [`Self::verify_with_public_key`] checks a signer trusted out of band.
    pub fn verify(&self) -> Result<()> {
        validate_claim(&self.claim)?;
        let public_key = decode_array::<32>(&self.public_key_ed25519, "public key")?;
        let signature = decode_array::<64>(&self.signature_ed25519, "signature")?;
        let key = VerifyingKey::from_bytes(&public_key)
            .map_err(|_| Error::validation("response public key is invalid"))?;
        let signature = Signature::from_bytes(&signature);
        let payload = serde_json::to_vec(&self.claim)?;
        key.verify(&payload, &signature)
            .map_err(|_| Error::validation("response signature does not verify"))
    }

    /// Verifies the receipt against one trusted Ed25519 public key.
    pub fn verify_with_public_key(&self, expected: &[u8; 32]) -> Result<()> {
        self.verify()?;
        let embedded = decode_array::<32>(&self.public_key_ed25519, "public key")?;
        if embedded != *expected {
            return Err(Error::validation(
                "response signer does not match the trusted public key",
            ));
        }
        Ok(())
    }

    /// Parses a receipt and verifies it against its embedded public key.
    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let receipt: Self = serde_json::from_slice(bytes)?;
        receipt.verify()?;
        Ok(receipt)
    }

    pub fn to_json(&self) -> Result<Vec<u8>> {
        self.verify()?;
        let mut bytes = serde_json::to_vec_pretty(self)?;
        bytes.push(b'\n');
        Ok(bytes)
    }
}

fn validate_claim(claim: &ResponseClaim) -> Result<()> {
    match claim.schema_version {
        RESPONSE_SCHEMA_V1 => validate_claim_v1(claim)?,
        RESPONSE_SCHEMA_V2 => validate_claim_v2(claim)?,
        version => {
            return Err(Error::validation(format!(
                "unsupported response schema version {version}"
            )))
        }
    }
    validate_claim_fields(claim)
}

fn validate_claim_v1(claim: &ResponseClaim) -> Result<()> {
    if claim.branch_group.is_some()
        || claim.audit.is_some()
        || claim.prefill.is_some()
        || claim.sampler_definition.is_some()
    {
        return Err(Error::validation(
            "response schema v1 forbids branch_group, audit, prefill, and sampler_definition",
        ));
    }
    Ok(())
}

fn validate_claim_v2(claim: &ResponseClaim) -> Result<()> {
    crate::validate_sampler_definition(claim.sampler_definition.as_deref().unwrap_or(""))?;
    validate_prefill(claim.prefill.as_ref(), claim.prompt_tokens)?;
    if claim.branch_group.is_none() && claim.audit.is_none() {
        return Err(Error::validation(
            "response schema v2 requires branch_group or audit",
        ));
    }
    if let Some(group) = &claim.branch_group {
        validate_branch_group(group, &claim.session.session_id)?;
    }
    if let Some(audit) = &claim.audit {
        validate_audit_binding(audit, claim.generated_tokens)?;
    }
    Ok(())
}

fn validate_prefill(prefill: Option<&ResponsePrefillRecord>, prompt_tokens: u64) -> Result<()> {
    let Some(prefill) = prefill else {
        return Err(Error::validation("response schema v2 requires prefill"));
    };
    if prefill.clock != "monotonic" {
        return Err(Error::validation(
            "response prefill clock must be monotonic",
        ));
    }
    let has_wall_time = prefill.wall_ns != 0;
    let has_quanta = prefill.quanta != 0;
    let has_tokens = prefill.computed_tokens != 0;
    if has_wall_time != has_quanta || has_wall_time != has_tokens {
        return Err(Error::validation(
            "response prefill wall_ns, quanta, and computed_tokens must be all zero or all nonzero",
        ));
    }
    if prefill.quanta > prefill.computed_tokens || prefill.computed_tokens > prompt_tokens {
        return Err(Error::validation(
            "response prefill requires quanta <= computed_tokens <= prompt_tokens",
        ));
    }
    Ok(())
}

fn validate_branch_group(group: &BranchGroupBinding, session_id: &str) -> Result<()> {
    if group.group_id.is_empty() || group.parent_session.is_empty() {
        return Err(Error::validation("response branch_group identity is empty"));
    }
    if group.choices < 2 || group.choice >= group.choices {
        return Err(Error::validation(
            "response branch_group choice is out of range",
        ));
    }
    if group.parent_session == session_id {
        return Err(Error::validation(
            "response branch session equals its parent",
        ));
    }
    Ok(())
}

fn validate_audit_binding(audit: &AuditBinding, generated_tokens: u64) -> Result<()> {
    if audit.digest_definition != LOGIT_DIGEST_DEFINITION {
        return Err(Error::validation(
            "response audit digest_definition differs",
        ));
    }
    validate_sha256(&audit.logit_digests_sha256, "audit.logit_digests_sha256")?;
    validate_sha256(
        &audit.execution_record_sha256,
        "audit.execution_record_sha256",
    )?;
    if audit.digest_count != generated_tokens {
        return Err(Error::validation(
            "response audit digest_count differs from generated_tokens",
        ));
    }
    Ok(())
}

fn validate_claim_fields(claim: &ResponseClaim) -> Result<()> {
    for (name, digest) in [
        ("model", &claim.model_sha256),
        ("request", &claim.request_sha256),
        ("prompt tokens", &claim.prompt_tokens_sha256),
        ("response tokens", &claim.response_tokens_sha256),
        ("transcript", &claim.transcript_sha256),
    ] {
        if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return Err(Error::validation(format!("{name} SHA-256 is invalid")));
        }
    }
    if claim.finish_reason.is_empty() {
        return Err(Error::validation("response finish reason is empty"));
    }
    if claim.session.session_id.is_empty() || claim.session.reuse_class.is_empty() {
        return Err(Error::validation("response session record is incomplete"));
    }
    Ok(())
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        output.push(char::from(HEX[usize::from(byte >> 4)]));
        output.push(char::from(HEX[usize::from(byte & 15)]));
    }
    output
}

fn decode_array<const N: usize>(value: &str, field: &str) -> Result<[u8; N]> {
    if value.len() != N * 2 {
        return Err(Error::validation(format!(
            "response {field} length is invalid"
        )));
    }
    if !value.is_ascii() {
        return Err(Error::validation(format!(
            "response {field} is not hexadecimal"
        )));
    }
    let mut output = [0_u8; N];
    for (index, destination) in output.iter_mut().enumerate() {
        let start = index * 2;
        *destination = u8::from_str_radix(&value[start..start + 2], 16)
            .map_err(|_| Error::validation(format!("response {field} is not hexadecimal")))?;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signed_response() -> ResponseReceipt {
        let claim = ResponseClaim {
            schema_version: RESPONSE_SCHEMA_V1,
            receipt_id: Uuid::nil(),
            created_utc: "2026-09-01T00:00:00Z".parse().unwrap(),
            engine_version: "fixture".to_owned(),
            model_sha256: "a".repeat(64),
            request_sha256: "b".repeat(64),
            prompt_tokens_sha256: "c".repeat(64),
            response_tokens_sha256: "d".repeat(64),
            transcript_sha256: "e".repeat(64),
            seed: 0,
            prompt_tokens: 1,
            generated_tokens: 1,
            finish_reason: "length".to_owned(),
            cancelled: false,
            prefill: None,
            sampler_definition: None,
            branch_group: None,
            audit: None,
            session: SessionReplayRecord {
                session_id: "fixture".to_owned(),
                reuse_class: "cold".to_owned(),
                cached_tokens: 0,
                reused_tokens: 0,
                replayed_tokens: 0,
                computed_tokens: 1,
            },
        };
        ResponseReceipt::sign(claim, &SigningKey::from_bytes(&[7; 32])).unwrap()
    }

    #[test]
    fn response_json_rejects_non_ascii_hex_at_each_byte_offset() {
        let receipt = signed_response();
        let bytes = receipt.to_json().unwrap();
        assert_eq!(ResponseReceipt::from_json(&bytes).unwrap(), receipt);
        let original = serde_json::to_value(receipt).unwrap();
        for (field, length) in [("public_key_ed25519", 64), ("signature_ed25519", 128)] {
            for offset in 0..=length - 3 {
                let mut malformed = original.clone();
                malformed[field] = format!(
                    "{}\u{20ac}{}",
                    "a".repeat(offset),
                    "a".repeat(length - offset - 3)
                )
                .into();
                let bytes = serde_json::to_vec(&malformed).unwrap();
                let error = ResponseReceipt::from_json(&bytes).unwrap_err();
                assert!(error.to_string().contains("is not hexadecimal"));
            }
        }
    }
}
