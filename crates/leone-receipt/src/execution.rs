use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// The current execution record version.
pub const EXECUTION_RECORD_VERSION: u32 = 1;

/// The configuration that produced one served branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionRecord {
    pub schema_version: u32,
    /// Backend name, for example `cuda` or `cpu`.
    pub backend: String,
    /// KV cache dtype as the runtime names it, for example `f16`.
    pub kv_dtype: String,
    pub prefill: PrefillRecord,
    /// Decode steps grouped into runs with one batch membership.
    pub decode: Vec<DecodeRun>,
    /// The branch's KV span plan in logical order.
    pub spans: Vec<SpanRecord>,
    pub sampler: SamplerSettings,
    pub seed: u64,
    pub controller: ControllerState,
}

/// How the shared prefix was prefilled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrefillRecord {
    /// `chunked` or `sequential-decode`.
    pub method: String,
    /// Token count of each chunk in order.
    pub chunks: Vec<u64>,
}

/// Consecutive decode steps that ran with one batch membership.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecodeRun {
    pub steps: u64,
    /// Choice index of each batch row, in row order.
    pub members: Vec<u32>,
    /// Leading tokens read through shared spans.
    pub shared_tokens: u64,
}

/// One KV span of the branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpanRecord {
    pub logical_start: u64,
    pub tokens: u64,
    /// True when other branches read the same storage.
    pub shared: bool,
}

/// The sampler chain applied to each decode row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplerSettings {
    pub definition: String,
    /// `None` selects greedy decoding.
    pub temperature: Option<f64>,
    /// Truncation stages in application order.
    pub truncations: Vec<TruncationStage>,
    /// Penalties applied to each raw logit row before the sampler.
    pub penalties: PenaltySettings,
    /// Mirostat v2 parameters, when Mirostat selects the token.
    pub mirostat: Option<MirostatSettings>,
    /// The output constraint that masks each row, for example `json-object`.
    pub output_constraint: Option<String>,
}

/// Repetition, presence, frequency, and DRY penalty parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PenaltySettings {
    pub repetition: f64,
    pub presence: f64,
    pub frequency: f64,
    /// The history range that the counting penalties read.
    pub window: PenaltyWindowSettings,
    pub dry: DrySettings,
}

/// The history range that the counting penalties read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "kebab-case")]
pub enum PenaltyWindowSettings {
    Disabled,
    /// The most recent `tokens` tokens. `tokens` is at least one.
    Finite {
        tokens: u64,
    },
    FullHistory,
}

/// DRY penalty parameters. A zero multiplier or window disables DRY.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DrySettings {
    pub multiplier: f64,
    pub base: f64,
    pub allowed_length: u64,
    /// Most recent tokens that DRY reads, independent of the counting window.
    pub window: u64,
    pub breakers: Vec<u32>,
}

/// Mirostat v2 target surprise in nats and learning rate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MirostatSettings {
    pub target_surprise: f64,
    pub learning_rate: f64,
}

/// One truncation stage and its parameter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TruncationStage {
    /// Stage name, for example `top-p` or `top-k`.
    pub kind: String,
    pub value: f64,
}

/// Host sampling controller state at the branch start.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControllerState {
    /// Tokens the penalty window holds, oldest first.
    pub penalty_tokens: Vec<u32>,
    /// Mirostat `mu`, when Mirostat is active.
    pub mirostat_mu: Option<f64>,
}

impl ExecutionRecord {
    /// Checks the version, names, decode runs, spans, and sampling values.
    pub fn validate(&self) -> Result<()> {
        self.validate_configuration()?;
        for run in &self.decode {
            run.validate()?;
        }
        validate_spans(&self.spans)?;
        self.sampler.validate()?;
        if let Some(mu) = self.controller.mirostat_mu {
            validate_finite(mu, "Mirostat mu")?;
        }
        Ok(())
    }

    fn validate_configuration(&self) -> Result<()> {
        if self.schema_version != EXECUTION_RECORD_VERSION {
            return Err(Error::validation(format!(
                "execution record version is {}, expected {EXECUTION_RECORD_VERSION}",
                self.schema_version
            )));
        }
        if self.backend.is_empty() || self.kv_dtype.is_empty() {
            return Err(Error::validation(
                "execution backend and KV dtype must be nonempty",
            ));
        }
        if !matches!(
            self.prefill.method.as_str(),
            "chunked" | "sequential-decode"
        ) {
            return Err(Error::validation(
                "prefill method must be chunked or sequential-decode",
            ));
        }
        Ok(())
    }

    /// Returns validated compact JSON with fields in declaration order.
    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        Ok(serde_json::to_vec(self)?)
    }

    /// Returns the lowercase SHA-256 digest of the canonical bytes.
    pub fn sha256(&self) -> Result<String> {
        Ok(crate::sha256_bytes(&self.canonical_bytes()?))
    }

    /// Parses a valid record whose bytes match its canonical serialization.
    pub fn from_canonical_bytes(bytes: &[u8]) -> Result<Self> {
        let record: Self = serde_json::from_slice(bytes)?;
        if record.canonical_bytes()? != bytes {
            return Err(Error::validation(
                "execution record bytes are not canonical",
            ));
        }
        Ok(record)
    }
}

impl DecodeRun {
    fn validate(&self) -> Result<()> {
        if self.steps == 0 || self.members.is_empty() {
            return Err(Error::validation("decode run must have steps and members"));
        }
        let mut members = HashSet::new();
        for member in &self.members {
            if !members.insert(member) {
                return Err(Error::validation("decode run has a duplicate member"));
            }
        }
        Ok(())
    }
}

fn validate_spans(spans: &[SpanRecord]) -> Result<()> {
    let mut end = 0;
    for span in spans {
        if span.logical_start != end || span.tokens == 0 {
            return Err(Error::validation(
                "KV spans must be nonempty and gap-free from zero",
            ));
        }
        end = end
            .checked_add(span.tokens)
            .ok_or_else(|| Error::validation("KV span end exceeds u64"))?;
    }
    Ok(())
}

impl SamplerSettings {
    fn validate(&self) -> Result<()> {
        crate::validate_sampler_definition(&self.definition)?;
        if let Some(temperature) = self.temperature {
            validate_finite(temperature, "temperature")?;
            require(temperature > 0.0, "temperature must be greater than zero")?;
        }
        for stage in &self.truncations {
            validate_finite(stage.value, "truncation value")?;
        }
        self.penalties.validate()?;
        self.mirostat.map_or(Ok(()), MirostatSettings::validate)?;
        require(
            self.output_constraint.as_deref() != Some(""),
            "output constraint name must be nonempty",
        )
    }
}

impl PenaltySettings {
    fn validate(&self) -> Result<()> {
        for (value, field) in [
            (self.repetition, "repetition penalty"),
            (self.presence, "presence penalty"),
            (self.frequency, "frequency penalty"),
            (self.dry.multiplier, "DRY multiplier"),
            (self.dry.base, "DRY base"),
        ] {
            validate_finite(value, field)?;
        }
        let in_range = [
            self.repetition > 0.0,
            self.window != PenaltyWindowSettings::Finite { tokens: 0 },
            self.dry.multiplier >= 0.0,
            self.dry.base > 0.0,
            self.dry.allowed_length > 0,
        ];
        require(
            !in_range.contains(&false),
            "penalty settings are out of range",
        )
    }
}

impl MirostatSettings {
    fn validate(self) -> Result<()> {
        validate_finite(self.target_surprise, "Mirostat target surprise")?;
        validate_finite(self.learning_rate, "Mirostat learning rate")?;
        require(
            self.target_surprise > 0.0 && self.learning_rate > 0.0 && self.learning_rate <= 1.0,
            "Mirostat settings are out of range",
        )
    }
}

fn require(condition: bool, message: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::validation(message))
    }
}

fn validate_finite(value: f64, field: &str) -> Result<()> {
    if !value.is_finite() {
        return Err(Error::validation(format!("{field} must be finite")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixed_record() -> ExecutionRecord {
        ExecutionRecord {
            schema_version: EXECUTION_RECORD_VERSION,
            backend: "cuda".into(),
            kv_dtype: "f16".into(),
            prefill: PrefillRecord {
                method: "chunked".into(),
                chunks: vec![4096, 1024],
            },
            decode: vec![
                DecodeRun {
                    steps: 10,
                    members: vec![0, 1, 2, 3, 4],
                    shared_tokens: 5120,
                },
                DecodeRun {
                    steps: 3,
                    members: vec![0, 2, 4],
                    shared_tokens: 5120,
                },
            ],
            spans: vec![
                SpanRecord {
                    logical_start: 0,
                    tokens: 5120,
                    shared: true,
                },
                SpanRecord {
                    logical_start: 5120,
                    tokens: 13,
                    shared: false,
                },
            ],
            sampler: SamplerSettings {
                definition: crate::SAMPLER_DEFINITION.to_owned(),
                temperature: Some(0.8),
                truncations: vec![TruncationStage {
                    kind: "top-p".into(),
                    value: 0.95,
                }],
                penalties: PenaltySettings {
                    repetition: 1.0,
                    presence: 0.0,
                    frequency: 0.0,
                    window: PenaltyWindowSettings::Finite { tokens: 64 },
                    dry: DrySettings {
                        multiplier: 0.0,
                        base: 1.75,
                        allowed_length: 2,
                        window: 64,
                        breakers: Vec::new(),
                    },
                },
                mirostat: None,
                output_constraint: None,
            },
            seed: 2,
            controller: ControllerState {
                penalty_tokens: vec![1, 2, 3],
                mirostat_mu: None,
            },
        }
    }

    #[test]
    fn canonical_bytes_and_digest_are_pinned() {
        let record = fixed_record();
        let expected = r#"{"schema_version":1,"backend":"cuda","kv_dtype":"f16","prefill":{"method":"chunked","chunks":[4096,1024]},"decode":[{"steps":10,"members":[0,1,2,3,4],"shared_tokens":5120},{"steps":3,"members":[0,2,4],"shared_tokens":5120}],"spans":[{"logical_start":0,"tokens":5120,"shared":true},{"logical_start":5120,"tokens":13,"shared":false}],"sampler":{"definition":"leone-sampler-2","temperature":0.8,"truncations":[{"kind":"top-p","value":0.95}],"penalties":{"repetition":1.0,"presence":0.0,"frequency":0.0,"window":{"kind":"finite","tokens":64},"dry":{"multiplier":0.0,"base":1.75,"allowed_length":2,"window":64,"breakers":[]}},"mirostat":null,"output_constraint":null},"seed":2,"controller":{"penalty_tokens":[1,2,3],"mirostat_mu":null}}"#;
        assert_eq!(record.canonical_bytes().unwrap(), expected.as_bytes());
        assert_eq!(
            record.sha256().unwrap(),
            "3876b18dd384108e0c74814d468012670427a17c6e67b22ee07802ee6aac22dd"
        );
    }

    #[test]
    fn canonical_bytes_round_trip() {
        let record = fixed_record();
        assert_eq!(
            ExecutionRecord::from_canonical_bytes(&record.canonical_bytes().unwrap()).unwrap(),
            record
        );
    }

    #[test]
    fn rejects_pretty_json() {
        let bytes = serde_json::to_vec_pretty(&fixed_record()).unwrap();
        assert!(matches!(
            ExecutionRecord::from_canonical_bytes(&bytes),
            Err(Error::Validation(_))
        ));
    }

    #[test]
    fn rejects_reordered_fields() {
        let bytes = fixed_record().canonical_bytes().unwrap();
        let reordered = String::from_utf8(bytes).unwrap().replacen(
            r#""schema_version":1,"backend":"cuda""#,
            r#""backend":"cuda","schema_version":1"#,
            1,
        );
        assert!(matches!(
            ExecutionRecord::from_canonical_bytes(reordered.as_bytes()),
            Err(Error::Validation(_))
        ));
    }

    #[test]
    fn rejects_empty_names_and_invalid_prefill_methods() {
        let mut record = fixed_record();
        record.backend.clear();
        assert!(record.validate().is_err());
        let mut record = fixed_record();
        record.kv_dtype.clear();
        assert!(record.validate().is_err());
        for method in ["", "unknown"] {
            let mut record = fixed_record();
            record.prefill.method = method.into();
            assert!(record.validate().is_err());
        }
    }

    #[test]
    fn accepts_sequential_decode_and_greedy_sampling() {
        let mut record = fixed_record();
        record.prefill.method = "sequential-decode".into();
        record.sampler.temperature = None;
        record.controller.mirostat_mu = Some(0.0);
        assert!(record.validate().is_ok());
    }

    #[test]
    fn rejects_nonpositive_temperature() {
        for temperature in [0.0, -0.0, -1.0] {
            let mut record = fixed_record();
            record.sampler.temperature = Some(temperature);
            assert!(record.validate().is_err());
        }
    }

    #[test]
    fn rejects_empty_decode_runs() {
        let mut record = fixed_record();
        record.decode[0].steps = 0;
        assert!(record.validate().is_err());
        let mut record = fixed_record();
        record.decode[0].members.clear();
        assert!(record.validate().is_err());
    }

    #[test]
    fn rejects_invalid_span_bounds() {
        let mut record = fixed_record();
        record.spans[0].logical_start = 1;
        assert!(record.validate().is_err());
        let mut record = fixed_record();
        record.spans[1].tokens = 0;
        assert!(record.validate().is_err());
        let mut record = fixed_record();
        record.spans[1].logical_start -= 1;
        assert!(record.validate().is_err());
        let mut record = fixed_record();
        record.spans[1].tokens = u64::MAX;
        assert!(record.validate().is_err());
    }

    #[test]
    fn rejects_tampered_sampler_definition() {
        let mut record = fixed_record();
        record.sampler.definition = "leone-sampler-1".to_owned();
        assert!(record.validate().is_err());
        let bytes = serde_json::to_vec(&record).unwrap();
        assert!(ExecutionRecord::from_canonical_bytes(&bytes).is_err());
    }

    #[test]
    fn rejects_out_of_range_penalty_and_mirostat_settings() {
        let original = serde_json::to_value(fixed_record()).unwrap();
        for (pointer, replacement) in [
            ("/sampler/penalties/repetition", serde_json::json!(0.0)),
            ("/sampler/penalties/window/tokens", serde_json::json!(0)),
            ("/sampler/penalties/dry/multiplier", serde_json::json!(-1.0)),
            ("/sampler/penalties/dry/base", serde_json::json!(0.0)),
            (
                "/sampler/penalties/dry/allowed_length",
                serde_json::json!(0),
            ),
            (
                "/sampler/mirostat",
                serde_json::json!({"target_surprise": 0.0, "learning_rate": 0.1}),
            ),
            (
                "/sampler/mirostat",
                serde_json::json!({"target_surprise": 5.0, "learning_rate": 1.5}),
            ),
            ("/sampler/output_constraint", serde_json::json!("")),
        ] {
            let mut value = original.clone();
            *value.pointer_mut(pointer).unwrap() = replacement;
            let record: ExecutionRecord = serde_json::from_value(value).unwrap();
            assert!(record.validate().is_err(), "{pointer}");
        }
        let mut record = fixed_record();
        record.sampler.penalties.presence = f64::NAN;
        assert!(record.validate().is_err());
        record.sampler.penalties.presence = 0.0;
        record.sampler.penalties.window = PenaltyWindowSettings::FullHistory;
        record.sampler.mirostat = Some(MirostatSettings {
            target_surprise: 5.0,
            learning_rate: 1.0,
        });
        record.sampler.output_constraint = Some("json-object".into());
        assert!(record.validate().is_ok());
    }

    #[test]
    fn rejects_wrong_version() {
        let mut record = fixed_record();
        record.schema_version += 1;
        assert!(matches!(record.validate(), Err(Error::Validation(_))));
    }

    #[test]
    fn rejects_duplicate_member() {
        let mut record = fixed_record();
        record.decode[1].members.push(0);
        assert!(record.validate().is_err());
    }

    #[test]
    fn rejects_non_finite_values() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut record = fixed_record();
            record.sampler.temperature = Some(value);
            assert!(record.canonical_bytes().is_err());
            let mut record = fixed_record();
            record.sampler.truncations[0].value = value;
            assert!(record.canonical_bytes().is_err());
            let mut record = fixed_record();
            record.controller.mirostat_mu = Some(value);
            assert!(record.canonical_bytes().is_err());
        }
    }

    #[test]
    fn rejects_unknown_fields_at_every_level() {
        for pointer in [
            "",
            "/prefill",
            "/decode/0",
            "/spans/0",
            "/sampler",
            "/sampler/truncations/0",
            "/sampler/penalties",
            "/sampler/penalties/window",
            "/sampler/penalties/dry",
            "/controller",
        ] {
            let mut value = serde_json::to_value(fixed_record()).unwrap();
            value
                .pointer_mut(pointer)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert("unknown".into(), true.into());
            let bytes = serde_json::to_vec(&value).unwrap();
            assert!(matches!(
                ExecutionRecord::from_canonical_bytes(&bytes),
                Err(Error::Json(_))
            ));
        }
    }
}
