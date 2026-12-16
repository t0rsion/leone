use leone::model::ModelArchitecture;
use leone_gguf::model::ModelConfig;
use leone_gguf::qwen35::{Qwen35Config, Qwen35Error};
#[cfg(test)]
use leone_gguf::GgmlType;
use leone_gguf::{ArchitectureSupport, Gguf, MetadataValue, TensorInfo};
use std::collections::BTreeMap;
use std::error::Error;
use std::io;

pub(crate) enum GgufInspection {
    Text(CheckedTextConfig),
    MetadataOnly(ArchitectureSupport),
}

pub(crate) enum CheckedTextConfig {
    Dense(Box<ModelConfig>),
    Hybrid(Box<Qwen35Config>),
}

impl CheckedTextConfig {
    pub(crate) fn architecture(&self) -> &str {
        match self {
            Self::Dense(config) => &config.architecture,
            Self::Hybrid(_) => "qwen35",
        }
    }

    pub(crate) fn context_length(&self) -> u128 {
        match self {
            Self::Dense(config) => u128::from(config.context_length),
            Self::Hybrid(config) => config.dimensions().context_length as u128,
        }
    }

    pub(crate) fn tensor_layout_status(
        &self,
        tensors: &[TensorInfo],
    ) -> Result<&'static str, Box<dyn Error>> {
        let Self::Hybrid(config) = self else {
            return Ok("not checked (use doctor --probe)");
        };
        match config.validate_tensors(tensors) {
            Ok(()) => Ok("checked"),
            Err(error @ Qwen35Error::TensorType { .. }) => Err(format!(
                "{error}. Required matrix tensors use Q4_K, Q6_K, or Q8_0. Scalar tensors use F32."
            )
            .into()),
            Err(error) => Err(error.into()),
        }
    }
}

pub(crate) fn inspect_gguf_model(gguf: &Gguf) -> Result<GgufInspection, Box<dyn Error>> {
    let metadata = gguf.metadata();
    let architecture = metadata
        .get("general.architecture")
        .and_then(MetadataValue::as_str)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "GGUF metadata key \"general.architecture\" is missing or not a string",
            )
        })?;
    let support = leone_gguf::architecture_support(architecture);
    match ModelArchitecture::from_gguf(architecture) {
        Ok(runtime_architecture) => Ok(GgufInspection::Text(checked_text_config(
            metadata,
            runtime_architecture,
        )?)),
        Err(_) if support.metadata_probe => Ok(GgufInspection::MetadataOnly(support)),
        Err(error) => Err(error.into()),
    }
}

fn checked_text_config(
    metadata: &BTreeMap<String, MetadataValue>,
    architecture: ModelArchitecture,
) -> Result<CheckedTextConfig, Box<dyn Error>> {
    match architecture {
        ModelArchitecture::Qwen35 => Ok(CheckedTextConfig::Hybrid(Box::new(
            Qwen35Config::from_metadata(metadata)?,
        ))),
        ModelArchitecture::Qwen3 | ModelArchitecture::Llama => Ok(CheckedTextConfig::Dense(
            Box::new(ModelConfig::from_metadata(metadata)?),
        )),
    }
}

#[cfg(test)]
pub(crate) fn qwen35_fixture() -> tempfile::NamedTempFile {
    let bytes: Vec<u8> =
        include_str!("../../../research/oracle/fixtures/qwen35-four-layer-gguf.hex")
            .trim()
            .as_bytes()
            .chunks_exact(2)
            .map(|digits| u8::from_str_radix(std::str::from_utf8(digits).unwrap(), 16).unwrap())
            .collect();
    let file = tempfile::NamedTempFile::new().expect("Qwen3.5 fixture file");
    std::fs::write(file.path(), bytes).expect("write Qwen3.5 fixture");
    file
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_runtime_dispatch_uses_the_hybrid_parser() {
        let metadata = BTreeMap::from([(
            "general.architecture".to_owned(),
            MetadataValue::String("qwen35".to_owned()),
        )]);
        let error = checked_text_config(&metadata, ModelArchitecture::Qwen35)
            .err()
            .expect("incomplete hybrid metadata must fail");
        assert!(error.to_string().contains("qwen35.block_count"));
    }

    #[test]
    fn qwen35_layout_check_rejects_required_unsupported_types_with_a_hint() {
        let file = qwen35_fixture();
        let gguf = Gguf::open(file.path()).expect("Qwen3.5 fixture");
        let mut tensors = gguf.tensors().to_vec();
        let tensor = tensors
            .iter_mut()
            .find(|tensor| tensor.name.ends_with("attn_qkv.weight"))
            .expect("recurrent projection");
        tensor.dtype = GgmlType::Q5_K;

        let config = checked_text_config(gguf.metadata(), ModelArchitecture::Qwen35).unwrap();
        let error = config
            .tensor_layout_status(&tensors)
            .expect_err("unsupported required type must fail");
        let text = error.to_string();
        assert!(text.contains("attn_qkv.weight"));
        assert!(text.contains("unsupported type Q5_K"));
        assert!(text.contains("Required matrix tensors use Q4_K, Q6_K, or Q8_0"));
    }
}
