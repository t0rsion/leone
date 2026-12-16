use super::{finite, product, DraftArchitecture, DraftConfig, DraftError};
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::collections::BTreeMap;
use std::fmt;
use std::io::{Read, Seek, SeekFrom};

/// Explicit byte bounds for header parsing and decoded FP32 weights.
#[derive(Debug, Clone, Copy)]
pub struct DraftLoadLimits {
    pub max_header_bytes: usize,
    pub max_decoded_bytes: usize,
}

/// A row-major checkpoint tensor supplied to the scalar reference.
#[derive(Debug)]
pub struct DraftTensor {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}

/// Validated draft weights without target embeddings or an output head.
#[derive(Debug)]
pub struct DraftWeights {
    pub(super) tensors: BTreeMap<String, DraftTensor>,
}

impl DraftWeights {
    /// Checks every tensor name, shape, length, and value.
    pub fn from_tensors(
        config: &DraftConfig,
        tensors: BTreeMap<String, DraftTensor>,
    ) -> Result<Self, DraftError> {
        if tensors.len() != tensor_count(config)? {
            return Err(tensor_error(
                "checkpoint",
                "tensor count differs from the architecture",
            ));
        }
        for (name, shape) in tensor_shapes(config) {
            let tensor = tensors
                .get(&name)
                .ok_or_else(|| tensor_error(&name, "tensor is missing"))?;
            validate_tensor(&name, tensor, &shape)?;
        }
        Ok(Self { tensors })
    }

    /// Reads a complete F32 or BF16 Safetensors checkpoint within explicit bounds.
    ///
    /// Header and payload spans must cover the file exactly. Payload decoding
    /// uses a fixed byte buffer in addition to the decoded weight allocation.
    /// The weight bound is checked before reading or expanding layout metadata.
    pub fn load<R: Read + Seek>(
        config: &DraftConfig,
        reader: &mut R,
        limits: DraftLoadLimits,
    ) -> Result<Self, DraftError> {
        if required_decoded_bytes(config)? > limits.max_decoded_bytes {
            return Err(DraftError::WeightBudget);
        }
        let (header, data_start, file_end) = read_header(reader, limits.max_header_bytes)?;
        validate_header(config, &header, data_start, file_end)?;
        let mut tensors = BTreeMap::new();
        for (name, spec) in header {
            reader.seek(SeekFrom::Start(data_start + spec.data_offsets[0]))?;
            let values = read_values(reader, &spec)?;
            tensors.insert(
                name,
                DraftTensor {
                    shape: spec.shape,
                    values,
                },
            );
        }
        Self::from_tensors(config, tensors)
    }

    /// Returns the complete published tensor layout for a checked configuration.
    pub fn expected_shapes(config: &DraftConfig) -> BTreeMap<String, Vec<usize>> {
        tensor_shapes(config).collect()
    }

    pub(super) fn get(&self, name: &str) -> &DraftTensor {
        &self.tensors[name]
    }
}

pub(super) fn tensor_count(config: &DraftConfig) -> Result<usize, DraftError> {
    let (per_layer, shared) = match config.architecture {
        DraftArchitecture::DFlash => (11, 3),
        DraftArchitecture::DFlash2(_) => (15, 6),
    };
    config
        .dimensions
        .layers
        .checked_mul(per_layer)
        .and_then(|layers| layers.checked_add(shared))
        .ok_or(DraftError::Overflow)
}

fn validate_tensor(name: &str, tensor: &DraftTensor, shape: &[usize]) -> Result<(), DraftError> {
    if tensor.shape != shape || tensor.values.len() != product(shape)? {
        return Err(tensor_error(
            name,
            "shape or value count differs from the architecture",
        ));
    }
    finite(&tensor.values).map_err(|_| tensor_error(name, "values must be finite"))
}

pub(super) fn tensor_shapes(
    config: &DraftConfig,
) -> impl Iterator<Item = (String, Vec<usize>)> + '_ {
    common_shapes(config)
        .chain((0..config.dimensions.layers).flat_map(|layer| layer_shapes(config, layer)))
        .chain(selector_shapes(config))
}

fn common_shapes(config: &DraftConfig) -> impl Iterator<Item = (String, Vec<usize>)> {
    let hidden = config.dimensions.hidden;
    [
        (
            "fc.weight".into(),
            vec![hidden, hidden * config.feature_layers.len()],
        ),
        ("hidden_norm.weight".into(), vec![hidden]),
        ("norm.weight".into(), vec![hidden]),
    ]
    .into_iter()
}

pub(super) fn required_decoded_bytes(config: &DraftConfig) -> Result<usize, DraftError> {
    let shared = descriptor_bytes(common_shapes(config).chain(selector_shapes(config)))?;
    let layer = descriptor_bytes(layer_shapes(config, 0))?;
    layer
        .checked_mul(config.dimensions.layers)
        .and_then(|layers| layers.checked_add(shared))
        .ok_or(DraftError::Overflow)
}

fn descriptor_bytes(
    mut shapes: impl Iterator<Item = (String, Vec<usize>)>,
) -> Result<usize, DraftError> {
    shapes.try_fold(0_usize, |bytes, (_, shape)| {
        let count = product(&shape)?;
        bytes
            .checked_add(product(&[count, 4])?)
            .ok_or(DraftError::Overflow)
    })
}

fn layer_shapes(
    config: &DraftConfig,
    layer: usize,
) -> impl Iterator<Item = (String, Vec<usize>)> + '_ {
    let dims = config.dimensions;
    let matrices = [
        ("self_attn.q_proj", dims.heads * dims.head_dim, dims.hidden),
        (
            "self_attn.k_proj",
            dims.kv_heads * dims.head_dim,
            dims.hidden,
        ),
        (
            "self_attn.v_proj",
            dims.kv_heads * dims.head_dim,
            dims.hidden,
        ),
        ("self_attn.o_proj", dims.hidden, dims.heads * dims.head_dim),
        ("mlp.gate_proj", dims.feed_forward, dims.hidden),
        ("mlp.up_proj", dims.feed_forward, dims.hidden),
        ("mlp.down_proj", dims.hidden, dims.feed_forward),
    ];
    let norms = [
        ("self_attn.q_norm", dims.head_dim),
        ("self_attn.k_norm", dims.head_dim),
        ("input_layernorm", dims.hidden),
        ("post_attention_layernorm", dims.hidden),
    ];
    matrices
        .into_iter()
        .map(move |(name, rows, columns)| {
            (format!("layers.{layer}.{name}.weight"), vec![rows, columns])
        })
        .chain(
            norms
                .into_iter()
                .map(move |(name, length)| (format!("layers.{layer}.{name}.weight"), vec![length])),
        )
        .chain(convolution_shapes(config, layer))
}

fn convolution_shapes(config: &DraftConfig, layer: usize) -> Vec<(String, Vec<usize>)> {
    let DraftArchitecture::DFlash2(second) = config.architecture else {
        return Vec::new();
    };
    let dims = config.dimensions;
    ["attention_conv", "mlp_conv"]
        .into_iter()
        .flat_map(|name| {
            [
                (
                    format!("layers.{layer}.{name}.base_kernel"),
                    vec![2, second.kernel, dims.hidden],
                ),
                (
                    format!("layers.{layer}.{name}.kernel_projection.weight"),
                    vec![
                        2 * second.kernel * (dims.hidden / second.group),
                        dims.hidden,
                    ],
                ),
            ]
        })
        .collect()
}

fn selector_shapes(config: &DraftConfig) -> Vec<(String, Vec<usize>)> {
    let DraftArchitecture::DFlash2(second) = config.architecture else {
        return Vec::new();
    };
    let dims = config.dimensions;
    vec![
        (
            "candidate_selector.hidden_projection.weight".into(),
            vec![second.selector_rank, dims.hidden],
        ),
        (
            "candidate_selector.predecessor_codebook".into(),
            vec![dims.vocabulary, second.selector_rank],
        ),
        (
            "candidate_selector.successor_codebook".into(),
            vec![dims.vocabulary, second.selector_rank],
        ),
    ]
}

fn tensor_error(name: &str, reason: &'static str) -> DraftError {
    DraftError::Tensor {
        name: name.to_owned(),
        reason,
    }
}

#[derive(Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Dtype {
    F32,
    BF16,
}

impl Dtype {
    pub(super) const fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::BF16 => 2,
        }
    }

    pub(super) fn decode(self, bytes: &[u8]) -> f32 {
        match self {
            Self::F32 => f32::from_le_bytes(bytes.try_into().expect("one F32 element")),
            Self::BF16 => f32::from_bits(
                u32::from(u16::from_le_bytes(
                    bytes.try_into().expect("one BF16 element"),
                )) << 16,
            ),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct HeaderTensor {
    pub(super) dtype: Dtype,
    pub(super) shape: Vec<usize>,
    pub(super) data_offsets: [u64; 2],
}

#[derive(Deserialize)]
#[serde(untagged)]
enum HeaderEntry {
    Tensor(HeaderTensor),
    Metadata(BTreeMap<String, String>),
}

struct Header(BTreeMap<String, HeaderTensor>);

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_map(HeaderVisitor)
    }
}

struct HeaderVisitor;

impl<'de> Visitor<'de> for HeaderVisitor {
    type Value = Header;
    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a Safetensors header with distinct tensor names")
    }
    fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Header, M::Error> {
        let mut names = std::collections::BTreeSet::new();
        let mut tensors = BTreeMap::new();
        while let Some((name, entry)) = map.next_entry::<String, HeaderEntry>()? {
            if !names.insert(name.clone()) {
                return Err(serde::de::Error::custom("duplicate Safetensors name"));
            }
            match (name.as_str(), entry) {
                ("__metadata__", HeaderEntry::Metadata(fields)) => drop(fields),
                ("__metadata__", _) => {
                    return Err(serde::de::Error::custom("invalid Safetensors metadata"))
                }
                (_, HeaderEntry::Tensor(tensor)) => {
                    tensors.insert(name, tensor);
                }
                _ => return Err(serde::de::Error::custom("invalid Safetensors tensor")),
            }
        }
        Ok(Header(tensors))
    }
}

pub(super) fn read_header<R: Read + Seek>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<(BTreeMap<String, HeaderTensor>, u64, u64), DraftError> {
    let (length, data_start, file_end) = header_span(reader, max_bytes)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| DraftError::Allocation)?;
    bytes.resize(length, 0);
    reader.read_exact(&mut bytes)?;
    let Header(header) = serde_json::from_slice(&bytes)?;
    Ok((header, data_start, file_end))
}

pub(super) fn header_span<R: Read + Seek>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<(usize, u64, u64), DraftError> {
    let file_end = reader.seek(SeekFrom::End(0))?;
    reader.seek(SeekFrom::Start(0))?;
    let mut prefix = [0; 8];
    reader.read_exact(&mut prefix)?;
    let length = usize::try_from(u64::from_le_bytes(prefix)).map_err(|_| DraftError::Overflow)?;
    let data_start = (length as u64).checked_add(8).ok_or(DraftError::Overflow)?;
    if length > max_bytes || data_start > file_end {
        return Err(tensor_error(
            "header",
            "header exceeds its byte bound or file length",
        ));
    }
    Ok((length, data_start, file_end))
}

pub(super) fn validate_header(
    config: &DraftConfig,
    header: &BTreeMap<String, HeaderTensor>,
    start: u64,
    end: u64,
) -> Result<(), DraftError> {
    if header.len() != tensor_count(config)? {
        return Err(tensor_error(
            "header",
            "tensor count differs from the architecture",
        ));
    }
    for (name, shape) in tensor_shapes(config) {
        let spec = header
            .get(&name)
            .ok_or_else(|| tensor_error(&name, "tensor is missing"))?;
        validate_tensor_header(&name, spec, &shape)?;
    }
    validate_coverage(header, end - start)
}

fn validate_tensor_header(
    name: &str,
    spec: &HeaderTensor,
    shape: &[usize],
) -> Result<(), DraftError> {
    if spec.shape != shape {
        return Err(tensor_error(name, "shape differs from the architecture"));
    }
    let count = product(shape)?;
    validate_span(name, spec, count)
}

fn validate_span(name: &str, spec: &HeaderTensor, count: usize) -> Result<(), DraftError> {
    let length = spec.data_offsets[1].checked_sub(spec.data_offsets[0]);
    if length != Some(product(&[count, spec.dtype.bytes()])? as u64) {
        return Err(tensor_error(
            name,
            "payload length differs from its dtype and shape",
        ));
    }
    Ok(())
}

fn validate_coverage(
    header: &BTreeMap<String, HeaderTensor>,
    bytes: u64,
) -> Result<(), DraftError> {
    let mut spans = header
        .values()
        .map(|spec| spec.data_offsets)
        .collect::<Vec<_>>();
    spans.sort_unstable();
    let mut position = 0;
    for [start, end] in spans {
        if start != position || end > bytes {
            return Err(tensor_error(
                "header",
                "payload spans overlap, contain gaps, or exceed the file",
            ));
        }
        position = end;
    }
    if position != bytes {
        return Err(tensor_error(
            "header",
            "tensor spans do not cover the complete payload",
        ));
    }
    Ok(())
}

fn read_values<R: Read>(reader: &mut R, spec: &HeaderTensor) -> Result<Vec<f32>, DraftError> {
    let count = product(&spec.shape)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| DraftError::Allocation)?;
    let mut remaining = product(&[count, spec.dtype.bytes()])?;
    let mut buffer = [0_u8; 8192];
    while remaining > 0 {
        let length = remaining.min(buffer.len());
        reader.read_exact(&mut buffer[..length])?;
        values.extend(
            buffer[..length]
                .chunks_exact(spec.dtype.bytes())
                .map(|bytes| spec.dtype.decode(bytes)),
        );
        remaining -= length;
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::{read_values, Dtype, HeaderTensor};
    use std::io::Cursor;

    #[test]
    fn every_bf16_code_matches_the_scalar_bit_expansion() {
        let bytes = (0..=u16::MAX)
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        let tensor = HeaderTensor {
            dtype: Dtype::BF16,
            shape: vec![usize::from(u16::MAX) + 1],
            data_offsets: [0, bytes.len() as u64],
        };
        let values = read_values(&mut Cursor::new(bytes), &tensor).unwrap();
        for (bits, actual) in (0..=u16::MAX).zip(values) {
            assert_eq!(actual.to_bits(), u32::from(bits) << 16);
        }
    }
}
