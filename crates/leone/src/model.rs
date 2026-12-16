use crate::{
    Backend, BackendError, BufferLayout, HostStaging, MemoryAllocation, MemoryCapacity,
    QuantFormat, QuantMatrix, TokenType, Tokenizer, TokenizerError,
};
use leone_gguf::model::{ModelConfig as GgufModelConfig, ModelError};
use leone_gguf::{GgmlType, Gguf, TensorInfo, VerifiedGgufIdentity};
use std::collections::BTreeMap;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use thiserror::Error;

pub use crate::backend::architecture::ModelArchitecture;

#[path = "model_hybrid.rs"]
mod hybrid;
#[path = "model_hybrid_forward.rs"]
pub(crate) mod hybrid_forward;
mod load;
use load::*;
pub(crate) use load::{
    inspected_dense_source, inspected_hybrid_source, DenseMemorySource, HybridMemorySource,
};

impl ModelArchitecture {
    /// Returns a text runtime architecture for an exact GGUF architecture name.
    pub fn from_gguf(value: &str) -> Result<Self, ModelLoadError> {
        match value {
            "qwen3" => Ok(Self::Qwen3),
            "qwen35" => Ok(Self::Qwen35),
            "llama" | "llama2" | "llama3" => Ok(Self::Llama),
            _ => Err(ModelLoadError::UnsupportedArchitecture(value.to_owned())),
        }
    }
}

/// Common model dimensions used by the runtime.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub architecture: ModelArchitecture,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub rope_theta: f32,
    pub rope_frequency_factors: Option<Vec<f32>>,
    pub rms_epsilon: f32,
}

/// An error returned while checking or uploading one model.
#[derive(Debug, Error)]
pub enum ModelLoadError {
    #[error(transparent)]
    Gguf(#[from] leone_gguf::Error),
    #[error(transparent)]
    Metadata(#[from] ModelError),
    #[error(transparent)]
    HybridMetadata(#[from] leone_gguf::qwen35::Qwen35Error),
    #[error(transparent)]
    Tokenizer(#[from] TokenizerError),
    #[error(transparent)]
    Backend(#[from] BackendError),
    #[error("GGUF text runtime architecture {0:?} is unsupported")]
    UnsupportedArchitecture(String),
    #[error("model dimension {field} does not fit the host size")]
    Dimension { field: &'static str },
    #[error("model dimensions do not satisfy {constraint}")]
    DimensionRelation { constraint: &'static str },
    #[error("model field {field} is not supported")]
    UnsupportedField { field: &'static str },
    #[error("model float {field} is outside the positive f32 range")]
    FloatRange { field: &'static str },
    #[error("RoPE frequency factor {index} must be finite and positive, got {value}")]
    InvalidRopeFrequencyFactor { index: usize, value: f32 },
    #[error("tensor {0:?} is missing")]
    MissingTensor(String),
    #[error("tensor {name:?} has shape {actual:?}, expected {expected:?}")]
    TensorShape {
        name: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    #[error("tensor {name:?} has type {actual}, expected {expected}")]
    TensorType {
        name: String,
        expected: &'static str,
        actual: GgmlType,
    },
    #[error("tensor {name:?} uses unsupported type {dtype}")]
    UnsupportedTensorType { name: String, dtype: GgmlType },
    #[error("model contains unexpected tensor {0:?}")]
    UnexpectedTensor(String),
    #[error("model tensors need {required_bytes} bytes but the backend has {available_bytes} bytes free")]
    WeightBudget {
        required_bytes: u64,
        available_bytes: u64,
    },
    #[error("tensor byte accounting overflowed")]
    ByteAccounting,
    #[error("Qwen3.5 stop tokens share ID {id}")]
    StopTokenCollision { id: u32 },
    #[error("Qwen3.5 stop token {token:?} has ID {id} outside vocabulary of {vocabulary} tokens")]
    StopTokenOutOfRange {
        token: &'static str,
        id: u32,
        vocabulary: usize,
    },
    #[error("Qwen3.5 stop token {token:?} has GGUF type {actual:?}, expected Control")]
    StopTokenType {
        token: &'static str,
        actual: TokenType,
    },
    #[error("Qwen3.5 GGUF EOS is {actual:?}, expected {expected}")]
    StopTokenEos { actual: Option<u32>, expected: u32 },
    #[error("backend does not support Qwen3.5 {operation}")]
    UnsupportedHybridBackend { operation: &'static str },
    #[error("backend does not support Qwen3.5 tensor {name:?} with format {format:?}")]
    UnsupportedHybridFormat { name: String, format: QuantFormat },
}

/// The complete set of token IDs that ends model output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopTokenSet {
    /// The model declares no EOS token.
    Disabled,
    /// A dense model declares one GGUF EOS token.
    Single(u32),
    /// A Qwen3.5 model ends on either checked Control token.
    Pair([u32; 2]),
}

impl StopTokenSet {
    fn from_dense_tokenizer(tokenizer: &Tokenizer) -> Self {
        match tokenizer.eos_token() {
            Some(id) => Self::Single(id),
            None => Self::Disabled,
        }
    }

    fn from_qwen35_tokenizer(
        tokenizer: &Tokenizer,
        vocab_size: usize,
    ) -> Result<Self, ModelLoadError> {
        if tokenizer.len() != vocab_size {
            return Err(ModelLoadError::DimensionRelation {
                constraint: "hybrid tokenizer vocabulary matches the token embedding",
            });
        }
        let message_end = tokenizer.token_id("<|im_end|>")?;
        let text_end = tokenizer.token_id("<|endoftext|>")?;
        if message_end == text_end {
            return Err(ModelLoadError::StopTokenCollision { id: message_end });
        }
        check_stop_token(tokenizer, "<|im_end|>", message_end, vocab_size)?;
        check_stop_token(tokenizer, "<|endoftext|>", text_end, vocab_size)?;
        if tokenizer.eos_token() != Some(message_end) {
            return Err(ModelLoadError::StopTokenEos {
                actual: tokenizer.eos_token(),
                expected: message_end,
            });
        }
        Ok(Self::Pair([message_end, text_end]))
    }

    /// Returns every EOS token ID in model policy order.
    pub fn as_slice(&self) -> &[u32] {
        match self {
            Self::Disabled => &[],
            Self::Single(id) => std::slice::from_ref(id),
            Self::Pair(ids) => ids,
        }
    }

    /// Returns true when `id` ends output before another decode step.
    pub fn contains(self, id: u32) -> bool {
        self.as_slice().contains(&id)
    }
}

fn check_stop_token(
    tokenizer: &Tokenizer,
    token: &'static str,
    id: u32,
    vocabulary: usize,
) -> Result<(), ModelLoadError> {
    if usize::try_from(id)
        .ok()
        .filter(|index| *index < vocabulary)
        .is_none()
    {
        return Err(ModelLoadError::StopTokenOutOfRange {
            token,
            id,
            vocabulary,
        });
    }
    let actual = tokenizer.token_type(id)?;
    if actual != TokenType::Control {
        return Err(ModelLoadError::StopTokenType { token, actual });
    }
    Ok(())
}

/// A loaded decoder model whose weights use one backend's opaque buffers.
#[derive(Debug)]
pub struct LoadedModel<B: Backend> {
    pub(crate) config: ModelConfig,
    pub(crate) tokenizer: Tokenizer,
    stop_tokens: StopTokenSet,
    pub(crate) weights: ModelWeights<B>,
    path: PathBuf,
    verified_identity: Option<VerifiedGgufIdentity>,
    file_bytes: u64,
    tensor_bytes: u64,
    weights_resident_bytes_by_class: BTreeMap<TensorClass, u64>,
    decode_weight_bytes_by_class: BTreeMap<TensorClass, u64>,
    _host_allocations: Vec<MemoryAllocation>,
}

impl<B: Backend> LoadedModel<B> {
    #[cfg(test)]
    pub(crate) fn from_test_parts(
        config: ModelConfig,
        tokenizer: Tokenizer,
        weights: ModelWeights<B>,
    ) -> Self {
        let stop_tokens = StopTokenSet::from_dense_tokenizer(&tokenizer);
        Self {
            config,
            tokenizer,
            stop_tokens,
            weights,
            path: PathBuf::new(),
            verified_identity: None,
            file_bytes: 0,
            tensor_bytes: 0,
            weights_resident_bytes_by_class: BTreeMap::new(),
            decode_weight_bytes_by_class: BTreeMap::new(),
            _host_allocations: Vec::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn set_test_stop_tokens(&mut self, stop_tokens: StopTokenSet) {
        self.stop_tokens = stop_tokens;
    }

    /// Opens, validates, accounts, and uploads one supported GGUF file.
    pub fn load(backend: &mut B, path: impl AsRef<Path>) -> Result<Self, ModelLoadError> {
        Self::load_with_host_staging(backend, path, &HostStaging::unlimited())
    }

    /// Opens, validates, and uploads a model with a checked host staging ledger.
    pub fn load_with_host_staging(
        backend: &mut B,
        path: impl AsRef<Path>,
        staging: &HostStaging,
    ) -> Result<Self, ModelLoadError> {
        Self::load_with_identity_policy(backend, path, staging, false)
    }

    /// Opens and uploads one GGUF with a checked host staging ledger and sealed identity.
    pub fn load_verified_with_host_staging(
        backend: &mut B,
        path: impl AsRef<Path>,
        staging: &HostStaging,
    ) -> Result<Self, ModelLoadError> {
        Self::load_with_identity_policy(backend, path, staging, true)
    }

    fn load_with_identity_policy(
        backend: &mut B,
        path: impl AsRef<Path>,
        staging: &HostStaging,
        verified: bool,
    ) -> Result<Self, ModelLoadError> {
        let path = path.as_ref();
        let gguf = if verified {
            Gguf::open_verified_with_budget(path, staging)?
        } else {
            Gguf::open_with_budget(path, staging)?
        };
        let mut loaded = if gguf
            .metadata()
            .get("general.architecture")
            .and_then(leone_gguf::MetadataValue::as_str)
            == Some("qwen35")
        {
            load_hybrid_model(backend, path, &gguf, staging)?
        } else {
            load_dense_model(backend, path, &gguf, staging)?
        };
        if verified {
            loaded.verified_identity = Some(gguf.verified_identity(staging)?);
        }
        Ok(loaded)
    }

    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub const fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Returns every checked EOS token ID for the loaded model.
    pub const fn stop_tokens(&self) -> StopTokenSet {
        self.stop_tokens
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns a digest only after the parser and every loaded tensor match one file scan.
    pub fn verified_artifact_identity(&self) -> Option<&VerifiedGgufIdentity> {
        self.verified_identity.as_ref()
    }

    /// Returns source file size for artifact accounting, not host residency.
    pub const fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    pub const fn tensor_bytes(&self) -> u64 {
        self.tensor_bytes
    }

    pub const fn weights_resident_bytes_by_class(&self) -> &BTreeMap<TensorClass, u64> {
        &self.weights_resident_bytes_by_class
    }

    /// Returns weight bytes read by one decode evaluation, before KV traffic.
    pub const fn decode_weight_bytes_by_class(&self) -> &BTreeMap<TensorClass, u64> {
        &self.decode_weight_bytes_by_class
    }
}

struct AttentionWeights<B: Backend> {
    query: QuantWeight<B>,
    key: QuantWeight<B>,
    value: QuantWeight<B>,
}

struct FfnWeights<B: Backend> {
    norm: B::Buffer,
    gate: QuantWeight<B>,
    up: QuantWeight<B>,
    down: QuantWeight<B>,
}

/// A tensor class used for byte accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorClass {
    Attn,
    Ffn,
    Embed,
    Head,
    Kv,
    Other,
}

impl TensorClass {
    /// Returns all tensor classes in display order.
    pub const fn all() -> [Self; 6] {
        [
            Self::Attn,
            Self::Ffn,
            Self::Embed,
            Self::Head,
            Self::Kv,
            Self::Other,
        ]
    }

    /// Returns a map containing every tensor class with a zero byte count.
    pub fn zero_map() -> BTreeMap<Self, u64> {
        Self::all().into_iter().map(|class| (class, 0)).collect()
    }

    /// Classifies one canonical GGUF tensor name for byte accounting.
    ///
    /// `token_embd.*` and `position_embd.*` are `Embed`. `output.weight` is
    /// `Head`. Cache tensors are `Kv`. Block names containing `.attn_` or
    /// `.attn.` are `Attn`. Names containing `.ffn_` or `.ffn.` are `Ffn`.
    /// All other names are `Other`. The cache rule does not match attention
    /// weights that contain `kv` in a projection name.
    pub fn from_gguf_name(name: &str) -> Self {
        if name.starts_with("token_embd.") || name.starts_with("position_embd.") {
            Self::Embed
        } else {
            Self::from_non_embedding_gguf_name(name)
        }
    }

    fn from_non_embedding_gguf_name(name: &str) -> Self {
        if name == "output.weight" {
            Self::Head
        } else if is_kv_name(name) {
            Self::Kv
        } else if name.contains(".attn_") || name.contains(".attn.") {
            Self::Attn
        } else if name.contains(".ffn_") || name.contains(".ffn.") {
            Self::Ffn
        } else {
            Self::Other
        }
    }

    /// Returns the lowercase name printed for this class.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Attn => "attn",
            Self::Ffn => "ffn",
            Self::Embed => "embed",
            Self::Head => "head",
            Self::Kv => "kv",
            Self::Other => "other",
        }
    }
}

fn is_kv_name(name: &str) -> bool {
    name.starts_with("kv.")
        || name.starts_with("cache_k.")
        || name.starts_with("cache_v.")
        || name.contains(".kv_cache.")
}

impl ModelConfig {
    fn from_gguf(
        config: &GgufModelConfig,
        architecture: ModelArchitecture,
    ) -> Result<Self, ModelLoadError> {
        let dimensions = ModelDimensions::from_gguf(config)?;
        let head_dim = dimensions.head_dim(config.head_dim)?;
        dimensions.validate_head_dim(head_dim)?;
        let rope_theta = checked_f32(config.rope_theta, "rope_theta")?;
        let rms_epsilon = checked_f32(config.rms_eps, "rms_epsilon")?;
        Ok(Self {
            architecture,
            n_layer: dimensions.n_layer,
            n_head: dimensions.n_head,
            n_head_kv: dimensions.n_head_kv,
            n_embd: dimensions.n_embd,
            n_ff: dimensions.n_ff,
            head_dim,
            vocab_size: dimensions.vocab_size,
            context_length: dimensions.context_length,
            rope_theta,
            rope_frequency_factors: None,
            rms_epsilon,
        })
    }

    pub(crate) fn from_qwen35(
        source: &leone_gguf::qwen35::Qwen35Config,
        vocab_size: usize,
    ) -> Result<Self, ModelLoadError> {
        let dimensions = source.dimensions();
        if vocab_size == 0 {
            return Err(ModelLoadError::DimensionRelation {
                constraint: "hybrid vocabulary is nonempty",
            });
        }
        Ok(Self {
            architecture: ModelArchitecture::Qwen35,
            n_layer: source.slots().len(),
            n_head: dimensions.attention_heads,
            n_head_kv: dimensions.attention_kv_heads,
            n_embd: dimensions.hidden,
            n_ff: dimensions.feed_forward,
            head_dim: dimensions.attention_head_dim,
            vocab_size,
            context_length: dimensions.context_length,
            rope_theta: checked_f32(dimensions.rope_theta, "hybrid rope_theta")?,
            rope_frequency_factors: None,
            rms_epsilon: checked_f32(dimensions.rms_epsilon, "hybrid rms_epsilon")?,
        })
    }
}

struct ModelDimensions {
    n_layer: usize,
    n_head: usize,
    n_head_kv: usize,
    n_embd: usize,
    n_ff: usize,
    vocab_size: usize,
    context_length: usize,
}

impl ModelDimensions {
    fn from_gguf(config: &GgufModelConfig) -> Result<Self, ModelLoadError> {
        Ok(Self {
            n_layer: dimension(config.n_layer, "n_layer")?,
            n_head: dimension(config.n_head, "n_head")?,
            n_head_kv: dimension(config.n_head_kv, "n_head_kv")?,
            n_embd: dimension(config.n_embd, "n_embd")?,
            n_ff: dimension(config.n_ff, "n_ff")?,
            vocab_size: dimension(config.vocab_size, "vocab_size")?,
            context_length: dimension(config.context_length, "context_length")?,
        })
    }

    fn head_dim(&self, configured: Option<u64>) -> Result<usize, ModelLoadError> {
        match configured {
            Some(value) => dimension(value, "head_dim"),
            None => Ok(self.n_embd / self.n_head),
        }
    }

    fn validate_head_dim(&self, head_dim: usize) -> Result<(), ModelLoadError> {
        if head_dim != self.n_embd / self.n_head {
            return Err(ModelLoadError::DimensionRelation {
                constraint: "head_dim = n_embd / n_head",
            });
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) struct ModelWeights<B: Backend> {
    pub(crate) token_embedding: QuantWeight<B>,
    pub(crate) output_norm: B::Buffer,
    pub(crate) output: OutputWeight<B>,
    pub(crate) layers: LayerSet<B>,
}

#[derive(Debug)]
pub(crate) enum LayerSet<B: Backend> {
    Dense(StagedVec<DenseLayer<B>>),
    Hybrid {
        config: Box<HybridModelConfig>,
        layers: StagedVec<hybrid::HybridLayer<B>>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HybridLayerSlot {
    FullAttention { kv_index: usize },
    Recurrent { state_index: usize },
}

impl From<leone_gguf::qwen35::LayerSlot> for HybridLayerSlot {
    fn from(value: leone_gguf::qwen35::LayerSlot) -> Self {
        match value {
            leone_gguf::qwen35::LayerSlot::FullAttention { kv_index } => {
                Self::FullAttention { kv_index }
            }
            leone_gguf::qwen35::LayerSlot::Recurrent { state_index } => {
                Self::Recurrent { state_index }
            }
        }
    }
}

/// Owns checked hybrid dimensions and backend-neutral layer slots.
#[derive(Debug)]
pub(crate) struct HybridModelConfig {
    source: leone_gguf::qwen35::Qwen35Config,
    slots: StagedVec<HybridLayerSlot>,
    _source_metadata: MemoryAllocation,
    _container: MemoryAllocation,
}

impl HybridModelConfig {
    pub(crate) fn new(
        source: leone_gguf::qwen35::Qwen35Config,
        staging: &HostStaging,
    ) -> Result<Box<Self>, ModelLoadError> {
        let slots = staged_hybrid_slots(&source, staging)?;
        let source_allocation = reserve_hybrid_source(&source, staging)?;
        let container_allocation = reserve_hybrid_container(staging)?;
        Ok(Box::new(Self {
            source,
            slots,
            _source_metadata: source_allocation,
            _container: container_allocation,
        }))
    }

    pub(crate) fn slots(&self) -> &[HybridLayerSlot] {
        &self.slots
    }

    pub(crate) fn descriptor(&self) -> &leone_gguf::qwen35::Qwen35Config {
        &self.source
    }

    pub(crate) fn attention_shape(&self) -> Result<crate::AttentionShape, BackendError> {
        let dimensions = self.source.dimensions();
        crate::AttentionShape::new(
            dimensions.attention_heads,
            dimensions.attention_kv_heads,
            dimensions.attention_head_dim,
            dimensions.context_length,
        )
    }

    pub(crate) fn recurrent_shape(&self) -> Result<crate::RecurrentShape, BackendError> {
        let dimensions = self.source.dimensions();
        let delta = crate::GatedDeltaShape::new(
            dimensions.recurrent_key_heads,
            dimensions.recurrent_value_heads,
            dimensions.recurrent_state_dim,
            dimensions.recurrent_state_dim,
        )?;
        crate::RecurrentShape::new(delta, dimensions.convolution_kernel)
    }
}

fn staged_hybrid_slots(
    source: &leone_gguf::qwen35::Qwen35Config,
    staging: &HostStaging,
) -> Result<StagedVec<HybridLayerSlot>, ModelLoadError> {
    let slot_bytes = staged_vector_bytes::<HybridLayerSlot>(source.slots().len())?;
    let slot_reservation = staging.reserve(slot_bytes).map_err(BackendError::from)?;
    let mut slots = Vec::new();
    slots
        .try_reserve_exact(source.slots().len())
        .map_err(|error| BackendError::operation("allocate hybrid layer slots", error))?;
    slots.extend(source.slots().iter().copied().map(HybridLayerSlot::from));
    Ok(StagedVec {
        values: slots,
        _allocation: Some(slot_reservation.commit().map_err(BackendError::from)?),
    })
}

fn reserve_hybrid_source(
    source: &leone_gguf::qwen35::Qwen35Config,
    staging: &HostStaging,
) -> Result<MemoryAllocation, ModelLoadError> {
    let bytes = hybrid_source_metadata_bytes(source)?;
    let reservation = staging.reserve(bytes).map_err(BackendError::from)?;
    Ok(reservation.commit().map_err(BackendError::from)?)
}

fn reserve_hybrid_container(staging: &HostStaging) -> Result<MemoryAllocation, ModelLoadError> {
    let bytes = u64::try_from(std::mem::size_of::<HybridModelConfig>())
        .map_err(|_| ModelLoadError::ByteAccounting)?;
    let reservation = staging.reserve(bytes).map_err(BackendError::from)?;
    Ok(reservation.commit().map_err(BackendError::from)?)
}

fn hybrid_source_metadata_bytes(
    source: &leone_gguf::qwen35::Qwen35Config,
) -> Result<u64, ModelLoadError> {
    let slots = staged_vector_bytes::<leone_gguf::qwen35::LayerSlot>(source.slots().len())?;
    let sections = staged_vector_bytes::<usize>(source.rotary_sections().len())?;
    slots
        .checked_add(sections)
        .ok_or(ModelLoadError::ByteAccounting)
}

impl<B: Backend> ModelWeights<B> {
    pub(crate) fn dense_layers(&self) -> Option<&[DenseLayer<B>]> {
        match &self.layers {
            LayerSet::Dense(layers) => Some(layers),
            LayerSet::Hybrid { .. } => None,
        }
    }

    pub(crate) fn hybrid_layers(&self) -> Option<(&HybridModelConfig, &[hybrid::HybridLayer<B>])> {
        match &self.layers {
            LayerSet::Dense(_) => None,
            LayerSet::Hybrid { config, layers } => Some((config.as_ref(), layers)),
        }
    }
}

#[derive(Debug)]
pub(crate) struct StagedVec<T> {
    values: Vec<T>,
    _allocation: Option<MemoryAllocation>,
}

#[cfg(test)]
impl<T> StagedVec<T> {
    pub(crate) fn empty() -> Self {
        Self::from_test_values(Vec::new())
    }

    pub(crate) fn from_test_values(values: Vec<T>) -> Self {
        Self {
            values,
            _allocation: None,
        }
    }
}

impl<T> Deref for StagedVec<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

#[derive(Debug)]
pub(crate) struct DenseLayer<B: Backend> {
    pub(crate) attention_norm: B::Buffer,
    pub(crate) query: QuantWeight<B>,
    pub(crate) key: QuantWeight<B>,
    pub(crate) value: QuantWeight<B>,
    pub(crate) qk_norm: QkNorm<B>,
    pub(crate) attention_output: QuantWeight<B>,
    pub(crate) ffn_norm: B::Buffer,
    pub(crate) ffn_gate: QuantWeight<B>,
    pub(crate) ffn_up: QuantWeight<B>,
    pub(crate) ffn_down: QuantWeight<B>,
}

#[derive(Debug)]
pub(crate) enum QkNorm<B: Backend> {
    Rms { query: B::Buffer, key: B::Buffer },
    Identity,
}

#[derive(Debug)]
pub(crate) struct QuantWeight<B: Backend> {
    pub(crate) buffer: B::Buffer,
    pub(crate) shape: QuantMatrix,
}

#[derive(Debug)]
pub(crate) enum OutputWeight<B: Backend> {
    Separate(QuantWeight<B>),
    Tied,
}

#[cfg(test)]
mod tests;
