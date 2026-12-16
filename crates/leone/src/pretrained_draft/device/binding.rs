use super::{config_metadata_bytes, elements, DeviceDraftError, DeviceLoadLimits};
use crate::model::{ModelWeights, OutputWeight, QuantWeight};
use crate::pretrained_draft::DraftConfig;
use crate::{Backend, HostStaging, LoadedModel, MemoryAllocation, ModelArchitecture, ModelConfig};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::num::NonZeroUsize;
#[cfg(test)]
mod tests;
mod trusted;

/// Identifies the independent evidence used to admit a target artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetProvenance {
    /// The artifact has a checked conversion record from a pinned official source.
    VerifiedConversion,
    /// The artifact matches the official publisher's pinned object and token contract.
    /// Its exact conversion source revision and command remain unverified.
    OfficialPublishedArtifact,
}

/// Identifies the checkpoint and configuration that define projected feature KV.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DraftFeatureIdentity {
    pub(super) checkpoint_sha256: [u8; 32],
    pub(super) config_sha256: [u8; 32],
}

impl DraftFeatureIdentity {
    #[cfg(test)]
    pub(crate) const fn synthetic(checkpoint_sha256: [u8; 32], config_sha256: [u8; 32]) -> Self {
        Self {
            checkpoint_sha256,
            config_sha256,
        }
    }

    pub const fn checkpoint_sha256(self) -> [u8; 32] {
        self.checkpoint_sha256
    }

    pub const fn config_sha256(self) -> [u8; 32] {
        self.config_sha256
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub(crate) enum TargetFamily {
    #[serde(rename = "Qwen/Qwen3-8B")]
    Qwen3Eight,
    #[serde(rename = "Qwen/Qwen3.5-9B")]
    Qwen35Nine,
    #[serde(rename = "Qwen/Qwen3.8-27B")]
    Qwen38TwentySeven,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SourcePin {
    pub repository: String,
    pub revision: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TargetPin {
    pub family: TargetFamily,
    pub provenance: TargetProvenance,
    pub source: SourcePin,
    pub artifact_sha256: String,
    pub tokenizer_sha256: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DraftPin {
    pub source: SourcePin,
    pub checkpoint_sha256: String,
    pub config_sha256: String,
}

/// Declares one registered target artifact and its published trained draft.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairingManifest {
    pub(crate) target: TargetPin,
    pub(crate) draft: DraftPin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct TargetIdentity {
    pub artifact_sha256: [u8; 32],
    pub tokenizer_sha256: [u8; 32],
}

/// Borrows the target's embedding and resolved output head after an explicit pairing check.
#[derive(Debug)]
pub struct TargetBinding<'a, B: Backend> {
    pub(crate) embedding: &'a QuantWeight<B>,
    pub(crate) output: &'a QuantWeight<B>,
    pub(crate) config: DraftConfig,
    pub(super) feature_identity: DraftFeatureIdentity,
    pub(super) identity: TargetIdentity,
    pub(super) metadata: MemoryAllocation,
    pub(super) target_context: usize,
}

impl<B: Backend> TargetBinding<'_, B> {
    pub const fn config(&self) -> &DraftConfig {
        &self.config
    }
}

impl TargetIdentity {
    pub(super) fn from_model<B: Backend>(
        target: &LoadedModel<B>,
    ) -> Result<Self, DeviceDraftError> {
        let identity = target
            .verified_artifact_identity()
            .ok_or(DeviceDraftError::Pairing(
                "target was not loaded with verified artifact identity",
            ))?;
        Ok(Self {
            artifact_sha256: identity.artifact_sha256(),
            tokenizer_sha256: identity.tokenizer_sha256(),
        })
    }
}

struct CheckedConfig {
    config: DraftConfig,
    metadata: MemoryAllocation,
}

impl PairingManifest {
    /// Selects a trained draft only for a registered target with sealed byte identity.
    pub fn for_verified_target<B: Backend>(
        target: &LoadedModel<B>,
    ) -> Result<Self, DeviceDraftError> {
        let identity = TargetIdentity::from_model(target)?;
        for family in [TargetFamily::Qwen35Nine, TargetFamily::Qwen3Eight] {
            let registered = family.registered()?;
            if registered.matches(identity)? {
                return Ok(Self::registered(family, registered));
            }
        }
        Err(DeviceDraftError::Pairing(
            "target artifact is not registered",
        ))
    }

    fn registered(family: TargetFamily, registered: RegisteredTarget) -> Self {
        let pin = family.published();
        Self {
            target: TargetPin {
                family,
                provenance: registered.provenance,
                source: SourcePin {
                    repository: registered.repository.into(),
                    revision: registered.revision.into(),
                },
                artifact_sha256: registered.artifact.into(),
                tokenizer_sha256: registered.tokenizer.into(),
            },
            draft: DraftPin {
                source: SourcePin {
                    repository: pin.repository.into(),
                    revision: pin.revision.into(),
                },
                checkpoint_sha256: pin.checkpoint.into(),
                config_sha256: pin.config.into(),
            },
        }
    }

    /// Checks trusted lineage, loaded byte identity, draft configuration, and target shapes.
    pub fn bind<'a, B: Backend>(
        &self,
        target: &'a LoadedModel<B>,
        config_json: &[u8],
        staging: &HostStaging,
    ) -> Result<TargetBinding<'a, B>, DeviceDraftError> {
        let identity = TargetIdentity::from_model(target)?;
        let checked = self.check(identity, config_json, staging)?;
        validate_target(target.config(), &checked.config, self.target.family)?;
        let (embedding, output) = bind_weights(&target.weights, &checked.config)?;
        self.target
            .family
            .published()
            .load_limits(&checked.config)?;
        Ok(TargetBinding {
            embedding,
            output,
            config: checked.config,
            feature_identity: DraftFeatureIdentity {
                checkpoint_sha256: decode_sha256(&self.draft.checkpoint_sha256)?,
                config_sha256: decode_sha256(&self.draft.config_sha256)?,
            },
            identity,
            metadata: checked.metadata,
            target_context: target.config().context_length,
        })
    }

    fn check(
        &self,
        observed: TargetIdentity,
        config_json: &[u8],
        staging: &HostStaging,
    ) -> Result<CheckedConfig, DeviceDraftError> {
        self.check_sources()?;
        self.check_digests(observed, config_json)?;
        let _parsing = staging.allocate(elements(&[config_json.len(), 32])? as u64)?;
        let config = DraftConfig::from_json(config_json)?;
        let metadata = staging.allocate(config_metadata_bytes(&config)? as u64)?;
        Ok(CheckedConfig { config, metadata })
    }

    fn check_digests(
        &self,
        observed: TargetIdentity,
        config_json: &[u8],
    ) -> Result<(), DeviceDraftError> {
        if decode_sha256(&self.target.artifact_sha256)? != observed.artifact_sha256
            || decode_sha256(&self.target.tokenizer_sha256)? != observed.tokenizer_sha256
        {
            return Err(DeviceDraftError::Pairing(
                "target artifact or tokenizer differs",
            ));
        }
        if <[u8; 32]>::from(Sha256::digest(config_json))
            != decode_sha256(&self.draft.config_sha256)?
        {
            return Err(DeviceDraftError::Digest);
        }
        Ok(())
    }

    fn check_sources(&self) -> Result<(), DeviceDraftError> {
        self.target.check_trusted()?;
        let pin = self.target.family.published();
        if self.draft.source.repository != pin.repository
            || self.draft.source.revision != pin.revision
        {
            return Err(DeviceDraftError::Pairing(
                "draft source differs from the published checkpoint",
            ));
        }
        if self.draft.checkpoint_sha256 != pin.checkpoint || self.draft.config_sha256 != pin.config
        {
            return Err(DeviceDraftError::Pairing(
                "draft content digests differ from the published checkpoint",
            ));
        }
        Ok(())
    }
}

impl TargetPin {
    fn check_trusted(&self) -> Result<(), DeviceDraftError> {
        let registered = self.family.registered()?;
        if self.provenance != registered.provenance
            || self.source.repository != registered.repository
            || self.source.revision != registered.revision
            || self.artifact_sha256 != registered.artifact
            || self.tokenizer_sha256 != registered.tokenizer
        {
            return Err(DeviceDraftError::Pairing(
                "target source, conversion artifact, or tokenizer is not registered",
            ));
        }
        Ok(())
    }
}

struct RegisteredTarget {
    provenance: TargetProvenance,
    repository: &'static str,
    revision: &'static str,
    artifact: &'static str,
    tokenizer: &'static str,
}

impl RegisteredTarget {
    fn matches(&self, identity: TargetIdentity) -> Result<bool, DeviceDraftError> {
        Ok(identity.artifact_sha256 == decode_sha256(self.artifact)?
            && identity.tokenizer_sha256 == decode_sha256(self.tokenizer)?)
    }
}

impl TargetFamily {
    fn registered(self) -> Result<RegisteredTarget, DeviceDraftError> {
        match self {
            Self::Qwen3Eight => Ok(RegisteredTarget {
                provenance: TargetProvenance::OfficialPublishedArtifact,
                repository: trusted::EIGHT_REPOSITORY,
                revision: trusted::EIGHT_REVISION,
                artifact: trusted::EIGHT_ARTIFACT_SHA256,
                tokenizer: trusted::EIGHT_TOKENIZER_SHA256,
            }),
            Self::Qwen35Nine => Ok(RegisteredTarget {
                provenance: TargetProvenance::VerifiedConversion,
                repository: trusted::TARGET_REPOSITORY,
                revision: trusted::TARGET_REVISION,
                artifact: trusted::ARTIFACT_SHA256,
                tokenizer: trusted::TOKENIZER_SHA256,
            }),
            Self::Qwen38TwentySeven => Err(DeviceDraftError::Pairing(
                "target provenance is not registered",
            )),
        }
    }
}

fn validate_target(
    target: &ModelConfig,
    draft: &DraftConfig,
    family: TargetFamily,
) -> Result<(), DeviceDraftError> {
    let dims = draft.dimensions();
    if target.n_embd != dims.hidden
        || target.vocab_size != dims.vocabulary
        || target.n_layer != dims.target_layers
    {
        return Err(DeviceDraftError::Pairing(
            "target hidden, vocabulary, or layer count differs",
        ));
    }
    let architecture = match family {
        TargetFamily::Qwen3Eight => ModelArchitecture::Qwen3,
        TargetFamily::Qwen35Nine | TargetFamily::Qwen38TwentySeven => ModelArchitecture::Qwen35,
    };
    if target.architecture != architecture {
        return Err(DeviceDraftError::Pairing("target architecture differs"));
    }
    Ok(())
}

pub(super) fn bind_weights<'a, B: Backend>(
    weights: &'a ModelWeights<B>,
    config: &DraftConfig,
) -> Result<(&'a QuantWeight<B>, &'a QuantWeight<B>), DeviceDraftError> {
    let output = match &weights.output {
        OutputWeight::Separate(output) => output,
        OutputWeight::Tied => &weights.token_embedding,
    };
    let dims = config.dimensions();
    for weight in [&weights.token_embedding, output] {
        if weight.shape.rows() != dims.vocabulary || weight.shape.columns() != dims.hidden {
            return Err(DeviceDraftError::Pairing(
                "shared target matrix has the wrong shape",
            ));
        }
    }
    Ok((&weights.token_embedding, output))
}

fn decode_sha256(value: &str) -> Result<[u8; 32], DeviceDraftError> {
    if value.len() != 64 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(DeviceDraftError::Pairing(
            "SHA-256 must contain 64 hexadecimal digits",
        ));
    }
    let mut bytes = [0; 32];
    for (index, output) in bytes.iter_mut().enumerate() {
        *output = u8::from_str_radix(&value[index * 2..index * 2 + 2], 16)
            .map_err(|_| DeviceDraftError::Pairing("SHA-256 digit is invalid"))?;
    }
    Ok(bytes)
}

struct PublishedCheckpoint {
    #[cfg(test)]
    target: &'static str,
    repository: &'static str,
    revision: &'static str,
    checkpoint: &'static str,
    config: &'static str,
    header_bytes: usize,
}

impl PublishedCheckpoint {
    fn load_limits(&self, config: &DraftConfig) -> Result<DeviceLoadLimits, DeviceDraftError> {
        let resident = super::memory::weight_bytes(config)?.1;
        Ok(DeviceLoadLimits {
            header_bytes: NonZeroUsize::new(self.header_bytes).expect("published header bytes"),
            resident_weight_bytes: NonZeroUsize::new(resident).ok_or(DeviceDraftError::Plan(
                "draft resident weights must be nonempty",
            ))?,
        })
    }
}

impl TargetFamily {
    fn published(self) -> PublishedCheckpoint {
        match self {
            Self::Qwen3Eight => PublishedCheckpoint {
                #[cfg(test)]
                target: "Qwen/Qwen3-8B",
                repository: "z-lab/Qwen3-8B-DFlash-b16",
                revision: "9b41424b7109f9c5413454f481b09a82b85333f4",
                checkpoint: "c702878094f38ad5843e6ac40b327720b3147ffbf669a5d9ca1974865ca6c080",
                config: "9834d608c9ca53d5548b415471ae9e8ebc9aab6cedfc2a7af95b6bd097373102",
                header_bytes: 6232,
            },
            Self::Qwen35Nine => PublishedCheckpoint {
                #[cfg(test)]
                target: "Qwen/Qwen3.5-9B",
                repository: "z-lab/Qwen3.5-9B-DFlash",
                revision: "5fc3b3d474760f18c516db87d84c37edbfd3ede6",
                checkpoint: "0a42274b32554f48de1faa0d42824e9c2ceda649c30ae0a731cddf410dd698c7",
                config: "e68516cac920c0482d26858f21021a1ddd111069a685aa5aaa60ca2c41101bce",
                header_bytes: 7433,
            },
            Self::Qwen38TwentySeven => PublishedCheckpoint {
                #[cfg(test)]
                target: "Qwen/Qwen3.8-27B",
                repository: "incoai/Qwen3.8-27B-DFlash2",
                revision: "015e795645c74b1a0eeef3b570031fb62e769bc5",
                checkpoint: "67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c",
                config: "873e3556509b0da06e29654ba00d4944888d4b5e8a33afde25f7eb27d321e980",
                header_bytes: 8928,
            },
        }
    }
}
