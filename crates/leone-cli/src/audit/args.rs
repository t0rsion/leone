use super::*;
use crate::backend_choice::{default_backend, BackendChoice};
use std::collections::BTreeMap;
use std::path::PathBuf;

pub(super) struct Arguments {
    pub model: PathBuf,
    pub backend: BackendChoice,
    pub receipt_dir: PathBuf,
    receipt: PathBuf,
    transcript: Option<PathBuf>,
    tokens: Option<PathBuf>,
    config: AuditConfig,
}

impl Arguments {
    pub fn bind(&self) -> Result<AuditInputs> {
        let response = ResponseReceipt::from_json(&std::fs::read(&self.receipt)?)?;
        let transcript = read_transcript(self.transcript.as_deref())?;
        let tokens = read_tokens(self.tokens.as_deref())?;
        AuditInputs::bind(
            response,
            tokens,
            transcript,
            crate::quality::public_model_artifact(&self.model)?,
            self.config.clone(),
        )
    }
}

pub(super) fn parse(arguments: &[String]) -> Result<Arguments> {
    let mut values = parse_pairs(arguments)?;
    let model = required(&mut values, "--model")?.into();
    let receipt = required(&mut values, "--receipt")?.into();
    let config = parse_config(&mut values)?;
    let args = Arguments {
        model,
        receipt,
        config,
        transcript: values.remove("--transcript").map(Into::into),
        tokens: values.remove("--tokens").map(Into::into),
        backend: backend(values.remove("--backend"))?,
        receipt_dir: values
            .remove("--receipt-dir")
            .unwrap_or_else(|| "receipts".into())
            .into(),
    };
    if let Some(flag) = values.keys().next() {
        return Err(invalid(format!("audit argument is invalid: {flag}")).into());
    }
    Ok(args)
}

fn parse_pairs(arguments: &[String]) -> Result<BTreeMap<String, String>> {
    let mut values = BTreeMap::new();
    for pair in arguments.chunks(2) {
        let flag = if pair[0] == "-m" { "--model" } else { &pair[0] };
        let value = pair
            .get(1)
            .ok_or_else(|| invalid(format!("{flag} requires a value")))?;
        if values.insert(flag.into(), value.clone()).is_some() {
            return Err(invalid(format!("duplicate audit argument: {flag}")).into());
        }
    }
    Ok(values)
}

fn required(values: &mut BTreeMap<String, String>, flag: &str) -> Result<String> {
    values
        .remove(flag)
        .ok_or_else(|| invalid(format!("audit requires {flag}")).into())
}

fn parse_kind(raw: &str) -> Result<AuditKind> {
    match raw {
        "served-output" => Ok(AuditKind::ServedOutput),
        "replay" => Ok(AuditKind::Replay),
        _ => Err(invalid("audit kind must be served-output or replay").into()),
    }
}

fn parse_reference(values: &mut BTreeMap<String, String>) -> Result<ReferenceSource> {
    match values
        .remove("--reference")
        .as_deref()
        .unwrap_or("sequential")
    {
        "sequential" => Ok(ReferenceSource::Sequential),
        "oracle" => Ok(ReferenceSource::Oracle {
            logits: required(values, "--oracle-logits")?.into(),
            tokens: required(values, "--oracle-tokens")?.into(),
            metadata: required(values, "--oracle-metadata")?.into(),
        }),
        _ => Err(invalid("audit reference must be sequential or oracle").into()),
    }
}

fn threshold(raw: Option<String>) -> Result<AuditThreshold> {
    Ok(match raw {
        Some(raw) => AuditThreshold::KldNats {
            value: raw.parse()?,
        },
        None => AuditThreshold::FirstTop1Disagreement,
    })
}

fn backend(raw: Option<String>) -> Result<BackendChoice> {
    match raw.as_deref() {
        None => Ok(default_backend()),
        Some("cpu") => Ok(BackendChoice::Cpu),
        Some("cuda") => Ok(BackendChoice::Cuda),
        Some("metal") => Ok(BackendChoice::Metal),
        _ => Err(invalid("audit backend must be cpu, cuda, or metal").into()),
    }
}

fn read_transcript(path: Option<&std::path::Path>) -> Result<Option<AuditTranscript>> {
    path.map(|path| -> Result<_> { Ok(AuditTranscript::from_json(&std::fs::read(path)?)?) })
        .transpose()
}

fn read_tokens(path: Option<&std::path::Path>) -> Result<Option<Vec<u32>>> {
    path.map(|path| -> Result<_> { Ok(serde_json::from_slice(&std::fs::read(path)?)?) })
        .transpose()
}

fn parse_config(values: &mut BTreeMap<String, String>) -> Result<AuditConfig> {
    let mut config = AuditConfig::served();
    config.kind = parse_kind(&required(values, "--kind")?)?;
    config.reference = parse_reference(values)?;
    config.threshold = threshold(values.remove("--kld-threshold"))?;
    config.positions = match values.remove("--positions") {
        Some(raw) => AuditPositions::AtMost(raw.parse()?),
        None => AuditPositions::All,
    };
    config.kv =
        crate::cli_args::parse_kv_dtype(&values.remove("--kv").unwrap_or_else(|| "f16".into()))?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn oracle_arguments(include_metadata: bool) -> Vec<String> {
        let mut arguments = vec![
            "--model".into(),
            "model.gguf".into(),
            "--receipt".into(),
            "response.json".into(),
            "--kind".into(),
            "replay".into(),
            "--reference".into(),
            "oracle".into(),
            "--oracle-logits".into(),
            "oracle.f32".into(),
            "--oracle-tokens".into(),
            "oracle.tokens".into(),
        ];
        if include_metadata {
            arguments.extend(["--oracle-metadata".into(), "oracle.json".into()]);
        }
        arguments
    }

    #[test]
    fn oracle_metadata_path_is_parsed() {
        let parsed = parse(&oracle_arguments(true)).unwrap();
        match parsed.config.reference {
            ReferenceSource::Oracle { metadata, .. } => {
                assert_eq!(metadata, PathBuf::from("oracle.json"));
            }
            ReferenceSource::Sequential => panic!("oracle reference was not parsed"),
        }
    }

    #[test]
    fn oracle_metadata_path_is_required() {
        let error = match parse(&oracle_arguments(false)) {
            Ok(_) => panic!("oracle metadata was not required"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("--oracle-metadata"));
    }

    #[test]
    fn positions_default_to_all_and_parse_as_a_bound() {
        let parsed = parse(&oracle_arguments(true)).unwrap();
        assert_eq!(parsed.config.positions, AuditPositions::All);

        let mut arguments = oracle_arguments(true);
        arguments.extend(["--positions".into(), "2".into()]);
        let parsed = parse(&arguments).unwrap();
        assert_eq!(parsed.config.positions, AuditPositions::AtMost(2));
    }
}
