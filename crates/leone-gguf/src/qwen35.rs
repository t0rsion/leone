//! Checks the text trunk layout of a Qwen3.5 GGUF model.
//!
//! Runtime admission checks backend operations and the requested KV dtype.

use crate::{GgmlType, MetadataArray, MetadataValue, TensorInfo};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

/// The state index used by one decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerSlot {
    FullAttention { kv_index: usize },
    Recurrent { state_index: usize },
}

/// Checked dimensions and layer slots for a Qwen3.5 text trunk.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Config {
    hidden: usize,
    feed_forward: usize,
    context_length: usize,
    attention_heads: usize,
    attention_kv_heads: usize,
    attention_head_dim: usize,
    attention_value_dim: usize,
    recurrent_key_heads: usize,
    recurrent_value_heads: usize,
    recurrent_state_dim: usize,
    recurrent_inner: usize,
    convolution_kernel: usize,
    rotary_dim: usize,
    rotary_sections: Vec<usize>,
    rope_theta: f64,
    rms_epsilon: f64,
    slots: Vec<LayerSlot>,
}

/// A read-only copy of checked Qwen3.5 text dimensions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen35Dimensions {
    pub hidden: usize,
    pub feed_forward: usize,
    pub context_length: usize,
    pub attention_heads: usize,
    pub attention_kv_heads: usize,
    pub attention_head_dim: usize,
    pub attention_value_dim: usize,
    pub recurrent_key_heads: usize,
    pub recurrent_value_heads: usize,
    pub recurrent_state_dim: usize,
    pub recurrent_inner: usize,
    pub convolution_kernel: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub rms_epsilon: f64,
}

/// A metadata, layer-map, or tensor-layout error.
#[derive(Debug, Error, PartialEq)]
pub enum Qwen35Error {
    #[error("GGUF architecture {0:?} is not qwen35")]
    Architecture(String),
    #[error("GGUF metadata key {0:?} is missing")]
    MissingMetadata(String),
    #[error("GGUF metadata key {key:?} has the wrong type, expected {expected}")]
    MetadataType { key: String, expected: &'static str },
    #[error("GGUF field {0:?} is zero or exceeds the host size")]
    Dimension(String),
    #[error("GGUF field {0:?} must be finite and positive")]
    Float(String),
    #[error("Qwen3.5 dimension relation {0} does not hold")]
    DimensionRelation(&'static str),
    #[error("Qwen3.5 grouped head {index} exceeds {heads} value heads")]
    HeadIndex { index: usize, heads: usize },
    #[error("Qwen3.5 recurrent layer mask has {actual} entries, expected {expected}")]
    LayerCount { actual: usize, expected: usize },
    #[error("Qwen3.5 layer {index} conflicts with full-attention interval {interval}")]
    LayerInterval { index: usize, interval: usize },
    #[error("Qwen3.5 model needs both recurrent and full-attention layers")]
    MissingLayerKind,
    #[error("Qwen3.5 tensor {0:?} is missing")]
    MissingTensor(String),
    #[error("Qwen3.5 tensor {0:?} occurs more than once")]
    DuplicateTensor(String),
    #[error("Qwen3.5 tensor {name:?} has shape {actual:?}, expected {expected:?}")]
    TensorShape {
        name: String,
        actual: Vec<u64>,
        expected: Vec<u64>,
    },
    #[error(
        "Qwen3.5 token embedding shape {actual:?} needs hidden width {hidden} and a positive vocabulary"
    )]
    EmbeddingShape { actual: Vec<u64>, hidden: usize },
    #[error("Qwen3.5 tensor {name:?} has unsupported type {dtype}")]
    TensorType { name: String, dtype: GgmlType },
    #[error("Qwen3.5 tensor {0:?} is unexpected")]
    UnexpectedTensor(String),
    #[error("Qwen3.5 descriptor allocation failed")]
    Allocation,
}

struct CoreFields {
    layers: usize,
    hidden: usize,
    feed_forward: usize,
    context_length: usize,
    epsilon: f64,
}

impl CoreFields {
    fn read(metadata: &BTreeMap<String, MetadataValue>) -> Result<Self, Qwen35Error> {
        let architecture = required_string(metadata, "general.architecture")?;
        if architecture != "qwen35" {
            return Err(Qwen35Error::Architecture(architecture.to_owned()));
        }
        Ok(Self {
            layers: positive_usize(metadata, "qwen35.block_count")?,
            hidden: positive_usize(metadata, "qwen35.embedding_length")?,
            feed_forward: positive_usize(metadata, "qwen35.feed_forward_length")?,
            context_length: positive_usize(metadata, "qwen35.context_length")?,
            epsilon: positive_float(metadata, "qwen35.attention.layer_norm_rms_epsilon")?,
        })
    }
}

struct AttentionFields {
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    value_dim: usize,
}

impl AttentionFields {
    fn read(metadata: &BTreeMap<String, MetadataValue>) -> Result<Self, Qwen35Error> {
        Ok(Self {
            heads: positive_usize(metadata, "qwen35.attention.head_count")?,
            kv_heads: positive_usize(metadata, "qwen35.attention.head_count_kv")?,
            head_dim: positive_usize(metadata, "qwen35.attention.key_length")?,
            value_dim: positive_usize(metadata, "qwen35.attention.value_length")?,
        })
    }
}

struct RecurrentFields {
    key_heads: usize,
    value_heads: usize,
    state_dim: usize,
    inner: usize,
    convolution_kernel: usize,
}

impl RecurrentFields {
    fn read(metadata: &BTreeMap<String, MetadataValue>) -> Result<Self, Qwen35Error> {
        Ok(Self {
            key_heads: positive_usize(metadata, "qwen35.ssm.group_count")?,
            value_heads: positive_usize(metadata, "qwen35.ssm.time_step_rank")?,
            state_dim: positive_usize(metadata, "qwen35.ssm.state_size")?,
            inner: positive_usize(metadata, "qwen35.ssm.inner_size")?,
            convolution_kernel: positive_usize(metadata, "qwen35.ssm.conv_kernel")?,
        })
    }
}

struct RopeFields {
    dim: usize,
    sections: Vec<usize>,
    theta: f64,
}

impl RopeFields {
    fn read(metadata: &BTreeMap<String, MetadataValue>) -> Result<Self, Qwen35Error> {
        let dim = positive_usize(metadata, "qwen35.rope.dimension_count")?;
        Ok(Self {
            dim,
            sections: rotary_sections(metadata, dim)?,
            theta: positive_float(metadata, "qwen35.rope.freq_base")?,
        })
    }
}

impl Qwen35Config {
    /// Parses the text dimensions and exact layer mask from GGUF metadata.
    pub fn from_metadata(metadata: &BTreeMap<String, MetadataValue>) -> Result<Self, Qwen35Error> {
        let core = CoreFields::read(metadata)?;
        let attention = AttentionFields::read(metadata)?;
        let recurrent = RecurrentFields::read(metadata)?;
        let rope = RopeFields::read(metadata)?;
        let slots = layer_slots(metadata, core.layers)?;
        let config = Self {
            hidden: core.hidden,
            feed_forward: core.feed_forward,
            context_length: core.context_length,
            attention_heads: attention.heads,
            attention_kv_heads: attention.kv_heads,
            attention_head_dim: attention.head_dim,
            attention_value_dim: attention.value_dim,
            recurrent_key_heads: recurrent.key_heads,
            recurrent_value_heads: recurrent.value_heads,
            recurrent_state_dim: recurrent.state_dim,
            recurrent_inner: recurrent.inner,
            convolution_kernel: recurrent.convolution_kernel,
            rotary_dim: rope.dim,
            rotary_sections: rope.sections,
            rope_theta: rope.theta,
            rms_epsilon: core.epsilon,
            slots,
        };
        config.validate_dimensions()?;
        Ok(config)
    }

    pub fn slots(&self) -> &[LayerSlot] {
        &self.slots
    }

    pub const fn dimensions(&self) -> Qwen35Dimensions {
        Qwen35Dimensions {
            hidden: self.hidden,
            feed_forward: self.feed_forward,
            context_length: self.context_length,
            attention_heads: self.attention_heads,
            attention_kv_heads: self.attention_kv_heads,
            attention_head_dim: self.attention_head_dim,
            attention_value_dim: self.attention_value_dim,
            recurrent_key_heads: self.recurrent_key_heads,
            recurrent_value_heads: self.recurrent_value_heads,
            recurrent_state_dim: self.recurrent_state_dim,
            recurrent_inner: self.recurrent_inner,
            convolution_kernel: self.convolution_kernel,
            rotary_dim: self.rotary_dim,
            rope_theta: self.rope_theta,
            rms_epsilon: self.rms_epsilon,
        }
    }

    pub fn rotary_sections(&self) -> &[usize] {
        &self.rotary_sections
    }

    pub fn attention_layers(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| matches!(slot, LayerSlot::FullAttention { .. }))
            .count()
    }

    pub fn recurrent_layers(&self) -> usize {
        self.slots.len() - self.attention_layers()
    }

    /// Maps one grouped value head to the GGUF tiled head index.
    ///
    /// This mapping does not reorder packed tensor bytes.
    pub fn recurrent_stored_head(&self, grouped_head: usize) -> Result<usize, Qwen35Error> {
        if grouped_head >= self.recurrent_value_heads {
            return Err(Qwen35Error::HeadIndex {
                index: grouped_head,
                heads: self.recurrent_value_heads,
            });
        }
        let group = self.recurrent_value_heads / self.recurrent_key_heads;
        Ok((grouped_head % group) * self.recurrent_key_heads + grouped_head / group)
    }

    /// Checks every text tensor name, shape, and supported storage type.
    pub fn validate_tensors(&self, tensors: &[TensorInfo]) -> Result<(), Qwen35Error> {
        let mut table = TensorTable::new(tensors)?;
        self.check_global_tensors(&mut table)?;
        for (layer, slot) in self.slots.iter().copied().enumerate() {
            self.check_common_layer(&mut table, layer)?;
            match slot {
                LayerSlot::FullAttention { .. } => self.check_attention_layer(&mut table, layer)?,
                LayerSlot::Recurrent { .. } => self.check_recurrent_layer(&mut table, layer)?,
            }
        }
        table.finish()
    }

    fn validate_dimensions(&self) -> Result<(), Qwen35Error> {
        self.validate_attention_dimensions()?;
        self.validate_recurrent_dimensions()?;
        self.validate_rotary_dimensions()
    }

    fn validate_attention_dimensions(&self) -> Result<(), Qwen35Error> {
        if self.attention_value_dim != self.attention_head_dim {
            return Err(Qwen35Error::DimensionRelation(
                "attention key and value head dimensions match",
            ));
        }
        check_divisible(
            self.attention_heads,
            self.attention_kv_heads,
            "attention GQA heads",
        )?;
        self.query_width()?;
        self.kv_key_width()?;
        self.kv_value_width()?;
        Ok(())
    }

    fn validate_recurrent_dimensions(&self) -> Result<(), Qwen35Error> {
        check_divisible(
            self.recurrent_inner,
            self.recurrent_state_dim,
            "recurrent value heads",
        )?;
        if self.recurrent_inner / self.recurrent_state_dim != self.recurrent_value_heads {
            return Err(Qwen35Error::DimensionRelation(
                "recurrent rank = value heads",
            ));
        }
        check_divisible(
            self.recurrent_value_heads,
            self.recurrent_key_heads,
            "recurrent grouped heads",
        )?;
        self.recurrent_qkv_width()?;
        Ok(())
    }

    fn validate_rotary_dimensions(&self) -> Result<(), Qwen35Error> {
        if self.rotary_dim > self.attention_head_dim || !self.rotary_dim.is_multiple_of(2) {
            return Err(Qwen35Error::DimensionRelation("rotary dimension fits head"));
        }
        Ok(())
    }

    pub fn query_width(&self) -> Result<usize, Qwen35Error> {
        checked_mul(self.attention_heads, self.attention_head_dim)
    }

    pub fn kv_key_width(&self) -> Result<usize, Qwen35Error> {
        checked_mul(self.attention_kv_heads, self.attention_head_dim)
    }

    pub fn kv_value_width(&self) -> Result<usize, Qwen35Error> {
        checked_mul(self.attention_kv_heads, self.attention_value_dim)
    }

    pub fn recurrent_qkv_width(&self) -> Result<usize, Qwen35Error> {
        let keys = checked_mul(self.recurrent_key_heads, self.recurrent_state_dim)?;
        keys.checked_mul(2)
            .and_then(|keys| keys.checked_add(self.recurrent_inner))
            .ok_or_else(|| Qwen35Error::Dimension("recurrent qkv width".to_owned()))
    }

    fn check_global_tensors(&self, table: &mut TensorTable<'_>) -> Result<(), Qwen35Error> {
        let embedding = table.get("token_embd.weight")?;
        if embedding.shape.len() != 2
            || embedding.shape[0] != self.hidden as u64
            || embedding.shape[1] == 0
        {
            return Err(Qwen35Error::EmbeddingShape {
                actual: embedding.shape.clone(),
                hidden: self.hidden,
            });
        }
        let vocabulary = embedding.shape[1];
        table.check(
            "token_embd.weight",
            &[self.hidden as u64, vocabulary],
            TensorRole::Matrix,
        )?;
        table.check(
            "output_norm.weight",
            &[self.hidden as u64],
            TensorRole::Scalar,
        )?;
        if table.has("output.weight") {
            table.check(
                "output.weight",
                &[self.hidden as u64, vocabulary],
                TensorRole::Matrix,
            )?;
        }
        Ok(())
    }

    fn check_common_layer(
        &self,
        table: &mut TensorTable<'_>,
        layer: usize,
    ) -> Result<(), Qwen35Error> {
        let h = self.hidden as u64;
        let f = self.feed_forward as u64;
        for suffix in ["attn_norm.weight", "post_attention_norm.weight"] {
            table.check(&layer_name(layer, suffix), &[h], TensorRole::Scalar)?;
        }
        for suffix in ["ffn_gate.weight", "ffn_up.weight"] {
            table.check(&layer_name(layer, suffix), &[h, f], TensorRole::Matrix)?;
        }
        table.check(
            &layer_name(layer, "ffn_down.weight"),
            &[f, h],
            TensorRole::Matrix,
        )
    }

    fn check_attention_layer(
        &self,
        table: &mut TensorTable<'_>,
        layer: usize,
    ) -> Result<(), Qwen35Error> {
        let h = self.hidden as u64;
        let q = self.query_width()? as u64;
        let k = self.kv_key_width()? as u64;
        let v = self.kv_value_width()? as u64;
        table.check(
            &layer_name(layer, "attn_q.weight"),
            &[h, checked_mul(2, q as usize)? as u64],
            TensorRole::Matrix,
        )?;
        table.check(
            &layer_name(layer, "attn_k.weight"),
            &[h, k],
            TensorRole::Matrix,
        )?;
        table.check(
            &layer_name(layer, "attn_v.weight"),
            &[h, v],
            TensorRole::Matrix,
        )?;
        for suffix in ["attn_q_norm.weight", "attn_k_norm.weight"] {
            table.check(
                &layer_name(layer, suffix),
                &[self.attention_head_dim as u64],
                TensorRole::Scalar,
            )?;
        }
        table.check(
            &layer_name(layer, "attn_output.weight"),
            &[q, h],
            TensorRole::Matrix,
        )
    }

    fn check_recurrent_layer(
        &self,
        table: &mut TensorTable<'_>,
        layer: usize,
    ) -> Result<(), Qwen35Error> {
        let h = self.hidden as u64;
        let inner = self.recurrent_inner as u64;
        let qkv = self.recurrent_qkv_width()? as u64;
        let rank = self.recurrent_value_heads as u64;
        table.check(
            &layer_name(layer, "attn_qkv.weight"),
            &[h, qkv],
            TensorRole::Matrix,
        )?;
        table.check(
            &layer_name(layer, "attn_gate.weight"),
            &[h, inner],
            TensorRole::Matrix,
        )?;
        table.check(
            &layer_name(layer, "ssm_conv1d.weight"),
            &[self.convolution_kernel as u64, qkv],
            TensorRole::Scalar,
        )?;
        for suffix in ["ssm_alpha.weight", "ssm_beta.weight"] {
            table.check(&layer_name(layer, suffix), &[h, rank], TensorRole::Matrix)?;
        }
        for suffix in ["ssm_a", "ssm_dt.bias"] {
            table.check(&layer_name(layer, suffix), &[rank], TensorRole::Scalar)?;
        }
        table.check(
            &layer_name(layer, "ssm_norm.weight"),
            &[self.recurrent_state_dim as u64],
            TensorRole::Scalar,
        )?;
        table.check(
            &layer_name(layer, "ssm_out.weight"),
            &[inner, h],
            TensorRole::Matrix,
        )
    }
}

fn layer_slots(
    metadata: &BTreeMap<String, MetadataValue>,
    layers: usize,
) -> Result<Vec<LayerSlot>, Qwen35Error> {
    let interval = optional_usize(metadata, "qwen35.full_attention_interval")?;
    let mask = recurrent_mask(metadata, layers, interval)?;
    let mut slots = Vec::new();
    slots
        .try_reserve_exact(layers)
        .map_err(|_| Qwen35Error::Allocation)?;
    let (mut kv_index, mut state_index) = (0, 0);
    for index in 0..layers {
        let recurrent = mask.is_recurrent(index);
        check_layer_interval(index, recurrent, interval)?;
        if recurrent {
            slots.push(LayerSlot::Recurrent { state_index });
            state_index += 1;
        } else {
            slots.push(LayerSlot::FullAttention { kv_index });
            kv_index += 1;
        }
    }
    if kv_index == 0 || state_index == 0 {
        return Err(Qwen35Error::MissingLayerKind);
    }
    Ok(slots)
}

enum RecurrentMask<'a> {
    Declared(&'a [bool]),
    Interval(usize),
}

impl RecurrentMask<'_> {
    fn is_recurrent(&self, index: usize) -> bool {
        match self {
            Self::Declared(mask) => mask[index],
            Self::Interval(interval) => !(index + 1).is_multiple_of(*interval),
        }
    }
}

fn recurrent_mask(
    metadata: &BTreeMap<String, MetadataValue>,
    layers: usize,
    interval: Option<usize>,
) -> Result<RecurrentMask<'_>, Qwen35Error> {
    let key = "qwen35.attention.recurrent_layers";
    let mask = match metadata.get(key) {
        Some(MetadataValue::Array(MetadataArray::Bool(values))) => values,
        Some(_) => {
            return Err(Qwen35Error::MetadataType {
                key: key.to_owned(),
                expected: "boolean array",
            });
        }
        None => {
            return interval.map(RecurrentMask::Interval).ok_or_else(|| {
                Qwen35Error::MissingMetadata(
                    "qwen35.attention.recurrent_layers or qwen35.full_attention_interval"
                        .to_owned(),
                )
            });
        }
    };
    if mask.len() != layers {
        return Err(Qwen35Error::LayerCount {
            actual: mask.len(),
            expected: layers,
        });
    }
    Ok(RecurrentMask::Declared(mask))
}

fn check_layer_interval(
    index: usize,
    recurrent: bool,
    interval: Option<usize>,
) -> Result<(), Qwen35Error> {
    if let Some(interval) = interval {
        if recurrent == (index + 1).is_multiple_of(interval) {
            return Err(Qwen35Error::LayerInterval { index, interval });
        }
    }
    Ok(())
}

fn rotary_sections(
    metadata: &BTreeMap<String, MetadataValue>,
    rotary_dim: usize,
) -> Result<Vec<usize>, Qwen35Error> {
    let values = rotary_section_values(metadata)?;
    let sections = convert_rotary_sections(values)?;
    check_rotary_coverage(&sections, rotary_dim)?;
    Ok(sections)
}

fn rotary_section_values(
    metadata: &BTreeMap<String, MetadataValue>,
) -> Result<&[i32], Qwen35Error> {
    let key = "qwen35.rope.dimension_sections";
    match metadata.get(key) {
        Some(MetadataValue::Array(MetadataArray::Int32(values))) => Ok(values),
        Some(_) => Err(Qwen35Error::MetadataType {
            key: key.to_owned(),
            expected: "signed 32-bit array",
        }),
        None => Err(Qwen35Error::MissingMetadata(key.to_owned())),
    }
}

fn convert_rotary_sections(values: &[i32]) -> Result<Vec<usize>, Qwen35Error> {
    if !(3..=4).contains(&values.len()) {
        return Err(Qwen35Error::DimensionRelation("rotary section count"));
    }
    let mut sections = Vec::new();
    sections
        .try_reserve_exact(values.len())
        .map_err(|_| Qwen35Error::Allocation)?;
    for value in values {
        sections
            .push(usize::try_from(*value).map_err(|_| {
                Qwen35Error::Dimension("qwen35.rope.dimension_sections".to_owned())
            })?);
    }
    Ok(sections)
}

fn check_rotary_coverage(sections: &[usize], rotary_dim: usize) -> Result<(), Qwen35Error> {
    let pairs = sections
        .iter()
        .try_fold(0_usize, |sum, value| sum.checked_add(*value))
        .ok_or_else(|| Qwen35Error::Dimension("qwen35.rope.dimension_sections".to_owned()))?;
    if pairs.checked_mul(2) != Some(rotary_dim) {
        return Err(Qwen35Error::DimensionRelation(
            "rotary sections cover rotary dimension",
        ));
    }
    Ok(())
}

fn required_string<'a>(
    metadata: &'a BTreeMap<String, MetadataValue>,
    key: &str,
) -> Result<&'a str, Qwen35Error> {
    match metadata.get(key) {
        Some(MetadataValue::String(value)) => Ok(value),
        Some(_) => Err(Qwen35Error::MetadataType {
            key: key.to_owned(),
            expected: "string",
        }),
        None => Err(Qwen35Error::MissingMetadata(key.to_owned())),
    }
}

fn positive_usize(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &str,
) -> Result<usize, Qwen35Error> {
    let value = match metadata.get(key) {
        Some(value) => value.as_u64().ok_or_else(|| Qwen35Error::MetadataType {
            key: key.to_owned(),
            expected: "unsigned integer",
        })?,
        None => return Err(Qwen35Error::MissingMetadata(key.to_owned())),
    };
    let value = usize::try_from(value).map_err(|_| Qwen35Error::Dimension(key.to_owned()))?;
    if value == 0 {
        Err(Qwen35Error::Dimension(key.to_owned()))
    } else {
        Ok(value)
    }
}

fn optional_usize(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &str,
) -> Result<Option<usize>, Qwen35Error> {
    match metadata.get(key) {
        Some(_) => positive_usize(metadata, key).map(Some),
        None => Ok(None),
    }
}

fn positive_float(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &str,
) -> Result<f64, Qwen35Error> {
    let value = match metadata.get(key) {
        Some(value) => value.as_f64().ok_or_else(|| Qwen35Error::MetadataType {
            key: key.to_owned(),
            expected: "float",
        })?,
        None => return Err(Qwen35Error::MissingMetadata(key.to_owned())),
    };
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(Qwen35Error::Float(key.to_owned()))
    }
}

fn check_divisible(left: usize, right: usize, relation: &'static str) -> Result<(), Qwen35Error> {
    if left.is_multiple_of(right) {
        Ok(())
    } else {
        Err(Qwen35Error::DimensionRelation(relation))
    }
}

fn checked_mul(left: usize, right: usize) -> Result<usize, Qwen35Error> {
    left.checked_mul(right)
        .ok_or_else(|| Qwen35Error::Dimension("tensor width".to_owned()))
}

fn layer_name(index: usize, suffix: &str) -> String {
    format!("blk.{index}.{suffix}")
}

#[derive(Clone, Copy)]
enum TensorRole {
    Matrix,
    Scalar,
}

struct TensorTable<'a> {
    tensors: BTreeMap<&'a str, &'a TensorInfo>,
    checked: BTreeSet<&'a str>,
}

impl<'a> TensorTable<'a> {
    fn new(tensors: &'a [TensorInfo]) -> Result<Self, Qwen35Error> {
        let mut by_name = BTreeMap::new();
        for tensor in tensors {
            if by_name.insert(tensor.name.as_str(), tensor).is_some() {
                return Err(Qwen35Error::DuplicateTensor(tensor.name.clone()));
            }
        }
        Ok(Self {
            tensors: by_name,
            checked: BTreeSet::new(),
        })
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn get(&self, name: &str) -> Result<&'a TensorInfo, Qwen35Error> {
        self.tensors
            .get(name)
            .copied()
            .ok_or_else(|| Qwen35Error::MissingTensor(name.to_owned()))
    }

    fn check(&mut self, name: &str, expected: &[u64], role: TensorRole) -> Result<(), Qwen35Error> {
        let tensor = self.get(name)?;
        if tensor.shape != expected {
            return Err(Qwen35Error::TensorShape {
                name: name.to_owned(),
                actual: tensor.shape.clone(),
                expected: expected.to_vec(),
            });
        }
        if !role.accepts(tensor.dtype) {
            return Err(Qwen35Error::TensorType {
                name: name.to_owned(),
                dtype: tensor.dtype,
            });
        }
        if matches!(role, TensorRole::Matrix) {
            let (block, _) =
                tensor
                    .dtype
                    .block_layout()
                    .ok_or_else(|| Qwen35Error::TensorType {
                        name: name.to_owned(),
                        dtype: tensor.dtype,
                    })?;
            if !expected[0].is_multiple_of(block) {
                return Err(Qwen35Error::DimensionRelation(
                    "quantized row width fits whole blocks",
                ));
            }
        }
        self.checked.insert(tensor.name.as_str());
        Ok(())
    }

    fn finish(self) -> Result<(), Qwen35Error> {
        if let Some(name) = self
            .tensors
            .keys()
            .find(|name| !self.checked.contains(**name))
        {
            return Err(Qwen35Error::UnexpectedTensor((*name).to_owned()));
        }
        Ok(())
    }
}

impl TensorRole {
    fn accepts(self, dtype: GgmlType) -> bool {
        match self {
            Self::Matrix => matches!(dtype, GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::Q8_0),
            Self::Scalar => dtype == GgmlType::F32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn tiny_gguf_bytes() -> Vec<u8> {
        include_str!("../../../research/oracle/fixtures/qwen35-four-layer-gguf.hex")
            .trim()
            .as_bytes()
            .chunks_exact(2)
            .map(|digits| u8::from_str_radix(std::str::from_utf8(digits).unwrap(), 16).unwrap())
            .collect()
    }

    fn with_tiny_gguf(action: impl FnOnce(&crate::Gguf)) {
        let path = std::env::temp_dir().join(format!(
            "leone-qwen35-four-layer-{}-{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, tiny_gguf_bytes()).unwrap();
        let gguf = crate::Gguf::open(&path).unwrap();
        action(&gguf);
        drop(gguf);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn generated_four_layer_gguf_parses_with_checked_slots_and_tensors() {
        with_tiny_gguf(|gguf| {
            let config = Qwen35Config::from_metadata(gguf.metadata()).unwrap();
            config.validate_tensors(gguf.tensors()).unwrap();
            assert_eq!(config.slots().len(), 4);
            assert_eq!(config.attention_layers(), 1);
            assert_eq!(config.recurrent_layers(), 3);
            assert_eq!(config.slots()[3], LayerSlot::FullAttention { kv_index: 0 });
            assert_eq!(config.recurrent_stored_head(1).unwrap(), 2);
            assert_eq!(config.recurrent_stored_head(2).unwrap(), 1);
            assert_eq!(config.dimensions().hidden, 32);
            assert_eq!(config.query_width().unwrap(), 64);
            assert_eq!(config.recurrent_qkv_width().unwrap(), 64);
        });
    }

    fn oracle_values(record: &Value) -> Vec<f32> {
        record["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap() as f32)
            .collect()
    }

    fn oracle_layer(oracle: &Value, layer: usize, name: &str) -> Vec<f32> {
        oracle_values(&oracle["layer_weights"][layer][name])
    }

    fn stored_values(gguf: &crate::Gguf, name: &str) -> Vec<f32> {
        let tensor = gguf.tensor(name).unwrap();
        let elements = usize::try_from(tensor.shape.iter().product::<u64>()).unwrap();
        let bytes = gguf.tensor_data(name).unwrap();
        match tensor.dtype {
            GgmlType::F32 => crate::ref_dequant::f32::dequant_row(&bytes, elements).unwrap(),
            GgmlType::Q8_0 => crate::ref_dequant::q8_0::dequant_row(&bytes, elements).unwrap(),
            dtype => panic!("unexpected tiny tensor type {dtype}"),
        }
    }

    fn assert_stored(gguf: &crate::Gguf, name: &str, expected: &[f32], tolerance: f32) {
        let actual = stored_values(gguf, name);
        assert_eq!(actual.len(), expected.len(), "{name} length");
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "{name}[{index}] actual={actual} expected={expected}"
            );
        }
    }

    fn offset(values: &[f32], amount: f32) -> Vec<f32> {
        values.iter().map(|value| value + amount).collect()
    }

    fn tiled_rows(values: &[f32], prefix: usize, head_span: usize) -> Vec<f32> {
        let mut stored = values.to_vec();
        for (source, destination) in [0, 2, 1, 3].into_iter().enumerate() {
            let from = prefix + source * head_span;
            let to = prefix + destination * head_span;
            stored[to..to + head_span].copy_from_slice(&values[from..from + head_span]);
        }
        stored
    }

    fn tiled_columns(values: &[f32], columns: usize, head_span: usize) -> Vec<f32> {
        let mut stored = values.to_vec();
        for (source, destination) in [0, 2, 1, 3].into_iter().enumerate() {
            for row in 0..values.len() / columns {
                let from = row * columns + source * head_span;
                let to = row * columns + destination * head_span;
                stored[to..to + head_span].copy_from_slice(&values[from..from + head_span]);
            }
        }
        stored
    }

    fn check_tiny_global(gguf: &crate::Gguf, oracle: &Value) {
        let weights = &oracle["global_weights"];
        assert_stored(
            gguf,
            "token_embd.weight",
            &oracle_values(&weights["embedding"]),
            0.0,
        );
        assert_stored(
            gguf,
            "output_norm.weight",
            &offset(&oracle_values(&weights["output_norm"]), 1.0),
            0.0,
        );
        assert_stored(
            gguf,
            "output.weight",
            &oracle_values(&weights["output"]),
            0.0,
        );
    }

    fn check_tiny_common(gguf: &crate::Gguf, oracle: &Value, layer: usize) {
        let prefix = format!("blk.{layer}.");
        for (source, target) in [
            ("input_layernorm.weight", "attn_norm.weight"),
            (
                "post_attention_layernorm.weight",
                "post_attention_norm.weight",
            ),
        ] {
            let expected = offset(&oracle_layer(oracle, layer, source), 1.0);
            assert_stored(gguf, &(prefix.clone() + target), &expected, 0.0);
        }
        for (source, target) in [
            ("mlp.gate_proj.weight", "ffn_gate.weight"),
            ("mlp.up_proj.weight", "ffn_up.weight"),
            ("mlp.down_proj.weight", "ffn_down.weight"),
        ] {
            assert_stored(
                gguf,
                &(prefix.clone() + target),
                &oracle_layer(oracle, layer, source),
                0.0,
            );
        }
    }

    fn check_tiny_recurrent(gguf: &crate::Gguf, oracle: &Value, layer: usize) {
        let prefix = format!("blk.{layer}.");
        let qkv = tiled_rows(
            &oracle_layer(oracle, layer, "linear_attn.in_proj_qkv.weight"),
            32 * 32,
            8 * 32,
        );
        assert_stored(gguf, &(prefix.clone() + "attn_qkv.weight"), &qkv, 0.0);
        for (source, target, span) in [
            ("linear_attn.in_proj_z.weight", "attn_gate.weight", 8 * 32),
            ("linear_attn.in_proj_a.weight", "ssm_alpha.weight", 32),
            ("linear_attn.in_proj_b.weight", "ssm_beta.weight", 32),
        ] {
            let expected = tiled_rows(&oracle_layer(oracle, layer, source), 0, span);
            assert_stored(gguf, &(prefix.clone() + target), &expected, 0.0);
        }
        let conv = oracle_layer(oracle, layer, "linear_attn.conv1d.weight");
        assert_stored(
            gguf,
            &(prefix.clone() + "ssm_conv1d.weight"),
            &tiled_rows(&conv, 32 * 4, 8 * 4),
            0.0,
        );
        let a_log = oracle_layer(oracle, layer, "linear_attn.A_log");
        let negative_exp = a_log.iter().map(|value| -value.exp()).collect::<Vec<_>>();
        assert_stored(
            gguf,
            &(prefix.clone() + "ssm_a"),
            &tiled_rows(&negative_exp, 0, 1),
            1e-7,
        );
        let dt = oracle_layer(oracle, layer, "linear_attn.dt_bias");
        assert_stored(
            gguf,
            &(prefix.clone() + "ssm_dt.bias"),
            &tiled_rows(&dt, 0, 1),
            0.0,
        );
        assert_stored(
            gguf,
            &(prefix.clone() + "ssm_norm.weight"),
            &oracle_layer(oracle, layer, "linear_attn.norm.weight"),
            0.0,
        );
        let output = oracle_layer(oracle, layer, "linear_attn.out_proj.weight");
        assert_stored(
            gguf,
            &(prefix + "ssm_out.weight"),
            &tiled_columns(&output, 32, 8),
            0.0,
        );
    }

    fn check_tiny_attention(gguf: &crate::Gguf, oracle: &Value, layer: usize) {
        let prefix = format!("blk.{layer}.");
        for (source, target) in [
            ("self_attn.q_proj.weight", "attn_q.weight"),
            ("self_attn.k_proj.weight", "attn_k.weight"),
            ("self_attn.v_proj.weight", "attn_v.weight"),
            ("self_attn.o_proj.weight", "attn_output.weight"),
        ] {
            assert_stored(
                gguf,
                &(prefix.clone() + target),
                &oracle_layer(oracle, layer, source),
                0.0,
            );
        }
        for (source, target) in [
            ("self_attn.q_norm.weight", "attn_q_norm.weight"),
            ("self_attn.k_norm.weight", "attn_k_norm.weight"),
        ] {
            let expected = offset(&oracle_layer(oracle, layer, source), 1.0);
            assert_stored(gguf, &(prefix.clone() + target), &expected, 0.0);
        }
    }

    #[test]
    fn generated_gguf_tensors_match_executed_upstream_weights() {
        let oracle: Value = serde_json::from_str(include_str!(
            "../../../research/oracle/fixtures/qwen35-four-layer-oracle.json"
        ))
        .unwrap();
        with_tiny_gguf(|gguf| {
            check_tiny_global(gguf, &oracle);
            for layer in 0..3 {
                check_tiny_common(gguf, &oracle, layer);
                check_tiny_recurrent(gguf, &oracle, layer);
            }
            check_tiny_common(gguf, &oracle, 3);
            check_tiny_attention(gguf, &oracle, 3);
        });
    }

    fn pinned_header() -> (BTreeMap<String, MetadataValue>, Vec<TensorInfo>) {
        header_from_json(include_str!(
            "../../../research/model_configs/qwen3.8-27b-q4_k_m-gguf-header.json"
        ))
    }

    fn pinned_9b_header() -> (BTreeMap<String, MetadataValue>, Vec<TensorInfo>) {
        header_from_json(include_str!(
            "../../../research/model_configs/qwen35-9b-q4-header.json"
        ))
    }

    fn header_from_json(text: &str) -> (BTreeMap<String, MetadataValue>, Vec<TensorInfo>) {
        let header: Value = serde_json::from_str(text).unwrap();
        let metadata = header["metadata"]
            .as_object()
            .unwrap()
            .iter()
            .filter(|(key, _)| key.as_str() == "general.architecture" || key.starts_with("qwen35."))
            .map(|(key, record)| (key.clone(), header_value(key, &record["value"])))
            .collect();
        let tensors = header["tensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(header_tensor)
            .collect();
        (metadata, tensors)
    }

    fn header_value(key: &str, value: &Value) -> MetadataValue {
        if key == "general.architecture" {
            return MetadataValue::String(value.as_str().unwrap().to_owned());
        }
        if key == "qwen35.attention.recurrent_layers" {
            return MetadataValue::Array(MetadataArray::Bool(
                value
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|item| item.as_bool().unwrap())
                    .collect(),
            ));
        }
        if key == "qwen35.rope.dimension_sections" {
            return MetadataValue::Array(MetadataArray::Int32(
                value
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|item| item.as_i64().unwrap() as i32)
                    .collect(),
            ));
        }
        if let Some(value) = value.as_u64() {
            MetadataValue::Uint64(value)
        } else {
            MetadataValue::Float64(value.as_f64().unwrap())
        }
    }

    fn header_tensor(value: &Value) -> TensorInfo {
        let dtype = match value["dtype"].as_str().unwrap() {
            "F32" => GgmlType::F32,
            "Q4_K" => GgmlType::Q4_K,
            "Q6_K" => GgmlType::Q6_K,
            "Q8_0" => GgmlType::Q8_0,
            other => panic!("unexpected pinned tensor type {other}"),
        };
        TensorInfo {
            name: value["name"].as_str().unwrap().to_owned(),
            shape: value["dimensions"]
                .as_array()
                .unwrap()
                .iter()
                .map(|item| item.as_u64().unwrap())
                .collect(),
            dtype,
            offset: value["file_offset"].as_u64().unwrap(),
            n_bytes: value["bytes"].as_u64().unwrap(),
        }
    }

    #[test]
    fn pinned_27b_header_has_checked_mixed_layer_slots_and_tensors() {
        let (metadata, tensors) = pinned_header();
        let config = Qwen35Config::from_metadata(&metadata).unwrap();
        assert_eq!(config.slots().len(), 64);
        assert_eq!(config.attention_layers(), 16);
        assert_eq!(config.recurrent_layers(), 48);
        assert_eq!(config.slots()[3], LayerSlot::FullAttention { kv_index: 0 });
        assert_eq!(config.slots()[4], LayerSlot::Recurrent { state_index: 3 });
        assert_eq!(
            config.slots()[63],
            LayerSlot::FullAttention { kv_index: 15 }
        );
        assert_eq!(config.dimensions().hidden, 5120);
        assert_eq!(config.query_width().unwrap(), 6144);
        assert_eq!(config.recurrent_qkv_width().unwrap(), 10240);
        assert_eq!(config.dimensions().rotary_dim, 64);
        assert_eq!(config.rotary_sections(), &[11, 11, 10, 0]);
        assert_eq!(config.recurrent_stored_head(0).unwrap(), 0);
        assert_eq!(config.recurrent_stored_head(1).unwrap(), 16);
        assert_eq!(config.recurrent_stored_head(2).unwrap(), 32);
        assert_eq!(config.recurrent_stored_head(3).unwrap(), 1);
        assert!(matches!(
            config.recurrent_stored_head(48),
            Err(Qwen35Error::HeadIndex { .. })
        ));
        assert_eq!(tensors.len(), 851);
        config.validate_tensors(&tensors).unwrap();
    }

    #[test]
    fn pinned_9b_header_uses_checked_interval_when_mask_is_absent() {
        let (metadata, tensors) = pinned_9b_header();
        assert!(!metadata.contains_key("qwen35.attention.recurrent_layers"));
        let config = Qwen35Config::from_metadata(&metadata).unwrap();
        assert_eq!(config.slots().len(), 32);
        assert_eq!(config.attention_layers(), 8);
        assert_eq!(config.recurrent_layers(), 24);
        assert_eq!(config.slots()[3], LayerSlot::FullAttention { kv_index: 0 });
        assert_eq!(config.slots()[4], LayerSlot::Recurrent { state_index: 3 });
        assert_eq!(config.dimensions().hidden, 4096);
        assert_eq!(config.dimensions().attention_head_dim, 256);
        assert_eq!(tensors.len(), 427);
        config.validate_tensors(&tensors).unwrap();

        let mut missing = metadata.clone();
        missing.remove("qwen35.full_attention_interval");
        assert!(matches!(
            Qwen35Config::from_metadata(&missing),
            Err(Qwen35Error::MissingMetadata(_))
        ));

        let mut conflict = metadata;
        conflict.insert(
            "qwen35.attention.recurrent_layers".to_owned(),
            MetadataValue::Array(MetadataArray::Bool(vec![true; 32])),
        );
        assert!(matches!(
            Qwen35Config::from_metadata(&conflict),
            Err(Qwen35Error::LayerInterval {
                index: 3,
                interval: 4
            })
        ));
    }

    #[test]
    fn shorter_model_uses_its_explicit_mask_and_layer_count() {
        let (mut metadata, tensors) = pinned_header();
        metadata.insert("qwen35.block_count".to_owned(), MetadataValue::Uint32(32));
        let MetadataValue::Array(MetadataArray::Bool(mask)) = metadata
            .get_mut("qwen35.attention.recurrent_layers")
            .unwrap()
        else {
            panic!("pinned recurrent mask type")
        };
        mask.truncate(32);
        let config = Qwen35Config::from_metadata(&metadata).unwrap();
        assert_eq!(config.slots().len(), 32);
        assert_eq!(config.attention_layers(), 8);
        assert_eq!(config.recurrent_layers(), 24);
        let truncated = tensors
            .into_iter()
            .filter(|tensor| {
                tensor
                    .name
                    .strip_prefix("blk.")
                    .and_then(|tail| tail.split_once('.'))
                    .is_none_or(|(layer, _)| layer.parse::<usize>().unwrap() < 32)
            })
            .collect::<Vec<_>>();
        config.validate_tensors(&truncated).unwrap();
    }

    #[test]
    fn nine_b_dimensions_keep_attention_and_hidden_widths_independent() {
        let (mut metadata, _) = pinned_header();
        for (key, value) in [
            ("qwen35.block_count", 32),
            ("qwen35.embedding_length", 4096),
            ("qwen35.feed_forward_length", 12288),
            ("qwen35.attention.head_count", 16),
            ("qwen35.ssm.time_step_rank", 32),
            ("qwen35.ssm.inner_size", 4096),
        ] {
            metadata.insert(key.to_owned(), MetadataValue::Uint32(value));
        }
        let MetadataValue::Array(MetadataArray::Bool(mask)) = metadata
            .get_mut("qwen35.attention.recurrent_layers")
            .unwrap()
        else {
            panic!("pinned recurrent mask type")
        };
        mask.truncate(32);
        let config = Qwen35Config::from_metadata(&metadata).unwrap();
        assert_eq!(config.dimensions().hidden, 4096);
        assert_eq!(config.query_width().unwrap(), 4096);
        assert_eq!(config.dimensions().recurrent_value_heads, 32);
        assert_eq!(config.recurrent_qkv_width().unwrap(), 8192);
        assert_eq!(config.recurrent_stored_head(1).unwrap(), 16);
        assert_eq!(config.recurrent_stored_head(2).unwrap(), 1);
        assert_eq!(config.slots().len(), 32);
    }

    #[test]
    fn mask_and_dimensions_reject_inconsistent_metadata() {
        let (mut metadata, _) = pinned_header();
        metadata.insert("qwen35.block_count".to_owned(), MetadataValue::Uint32(32));
        assert!(matches!(
            Qwen35Config::from_metadata(&metadata),
            Err(Qwen35Error::LayerCount { .. })
        ));
        let (mut metadata, _) = pinned_header();
        metadata.insert(
            "qwen35.ssm.time_step_rank".to_owned(),
            MetadataValue::Uint32(47),
        );
        assert!(matches!(
            Qwen35Config::from_metadata(&metadata),
            Err(Qwen35Error::DimensionRelation(
                "recurrent rank = value heads"
            ))
        ));
        let (mut metadata, _) = pinned_header();
        metadata.insert(
            "qwen35.attention.value_length".to_owned(),
            MetadataValue::Uint32(128),
        );
        assert!(matches!(
            Qwen35Config::from_metadata(&metadata),
            Err(Qwen35Error::DimensionRelation(
                "attention key and value head dimensions match"
            ))
        ));
        let (mut metadata, _) = pinned_header();
        metadata.insert(
            "qwen35.rope.dimension_sections".to_owned(),
            MetadataValue::Array(MetadataArray::Int32(vec![11, 11, -1, 0])),
        );
        assert!(Qwen35Config::from_metadata(&metadata).is_err());
        let (mut metadata, _) = pinned_header();
        let MetadataValue::Array(MetadataArray::Bool(mask)) = metadata
            .get_mut("qwen35.attention.recurrent_layers")
            .unwrap()
        else {
            panic!("pinned mask type")
        };
        mask[3] = true;
        assert!(matches!(
            Qwen35Config::from_metadata(&metadata),
            Err(Qwen35Error::LayerInterval { index: 3, .. })
        ));
    }

    #[test]
    fn tensor_table_rejects_missing_wrong_and_unknown_tensors() {
        let (metadata, mut tensors) = pinned_header();
        let config = Qwen35Config::from_metadata(&metadata).unwrap();
        let required = tensors
            .iter()
            .position(|tensor| tensor.name == "blk.0.attn_norm.weight")
            .unwrap();
        let missing = tensors.remove(required);
        assert!(matches!(
            config.validate_tensors(&tensors),
            Err(Qwen35Error::MissingTensor(_))
        ));
        tensors.push(missing);
        tensors[0].shape[0] += 1;
        assert!(matches!(
            config.validate_tensors(&tensors),
            Err(Qwen35Error::TensorShape { .. })
        ));
        tensors[0].shape[0] -= 1;
        tensors[0].dtype = GgmlType::F32;
        assert!(matches!(
            config.validate_tensors(&tensors),
            Err(Qwen35Error::TensorType { .. })
        ));
        tensors[0].dtype = GgmlType::Q6_K;
        tensors.push(tensors[0].clone());
        assert!(matches!(
            config.validate_tensors(&tensors),
            Err(Qwen35Error::DuplicateTensor(_))
        ));
        tensors.pop();
        tensors.push(TensorInfo {
            name: "vision.weight".to_owned(),
            ..tensors[0].clone()
        });
        assert!(matches!(
            config.validate_tensors(&tensors),
            Err(Qwen35Error::UnexpectedTensor(_))
        ));
    }

    #[test]
    fn dense_parser_rejects_hybrid_metadata() {
        let (metadata, _) = pinned_header();
        assert!(matches!(
            crate::model::ModelConfig::from_metadata(&metadata),
            Err(crate::model::ModelError::UnsupportedArchitecture(_))
        ));
        assert_eq!(
            crate::architecture_support("qwen35").class,
            crate::ArchitectureClass::HybridState
        );
    }
}
