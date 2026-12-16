use super::memory::weight_bytes;
use super::{elements, sum, DeviceDraftError};
use crate::backend::{DenseMatrix, DenseProjection};
use crate::pretrained_draft::weights::{self, Dtype, HeaderTensor};
use crate::pretrained_draft::{DraftArchitecture, DraftConfig, DraftError};
use crate::{Backend, BufferLayout, HostStaging, MemoryAllocation, MemoryClass};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::num::NonZeroUsize;

#[derive(Debug, Clone, Copy)]
pub struct DeviceLoadLimits {
    pub header_bytes: NonZeroUsize,
    pub resident_weight_bytes: NonZeroUsize,
}

#[derive(Debug)]
pub(crate) struct Matrix<T> {
    pub buffer: T,
    pub shape: DenseMatrix,
}

impl<T> Matrix<T> {
    pub fn projection(&self, rows: usize) -> Result<DenseProjection, DeviceDraftError> {
        Ok(DenseProjection::new(self.shape, rows)?)
    }
}

#[derive(Debug)]
pub(crate) struct AttentionWeights<T> {
    pub query: Matrix<T>,
    pub key: Matrix<T>,
    pub value: Matrix<T>,
    pub output: Matrix<T>,
    pub query_norm: T,
    pub key_norm: T,
}

#[derive(Debug)]
pub(crate) struct FeedForwardWeights<T> {
    pub gate: Matrix<T>,
    pub up: Matrix<T>,
    pub down: Matrix<T>,
}

#[derive(Debug)]
pub(crate) struct ConvolutionWeights<T> {
    pub base: T,
    pub projection: Matrix<T>,
}

#[derive(Debug)]
pub(crate) struct LayerWeights<T> {
    pub attention: AttentionWeights<T>,
    pub feed_forward: FeedForwardWeights<T>,
    pub input_norm: T,
    pub post_attention_norm: T,
    pub convolution: Option<[ConvolutionWeights<T>; 2]>,
}

#[derive(Debug)]
pub(crate) struct SelectorWeights<T> {
    pub projection: Matrix<T>,
    pub predecessor: Matrix<T>,
    pub successor: Matrix<T>,
}

/// Owns BF16 matrices and expanded FP32 norm vectors without target weight copies.
#[derive(Debug)]
pub(crate) struct DeviceWeights<T> {
    pub feature_projection: Matrix<T>,
    pub feature_norm: T,
    pub output_norm: T,
    pub layers: Vec<LayerWeights<T>>,
    pub selector: Option<SelectorWeights<T>>,
    _metadata: MemoryAllocation,
}

impl<T> DeviceWeights<T> {
    pub fn metadata_bytes(layers: usize) -> Result<usize, DeviceDraftError> {
        sum(&[
            std::mem::size_of::<Self>(),
            elements(&[layers, std::mem::size_of::<LayerWeights<T>>()])?,
        ])
    }
}

pub(crate) fn load<B: Backend, R: Read + Seek>(
    backend: &mut B,
    config: &DraftConfig,
    reader: &mut R,
    limits: DeviceLoadLimits,
    expected_sha256: [u8; 32],
    staging: &HostStaging,
) -> Result<DeviceWeights<B::Buffer>, DeviceDraftError> {
    check_weight_bound(config, limits)?;
    let mut reader = HashedReader {
        inner: reader,
        digest: Sha256::new(),
    };
    let header = CheckedHeader::read::<B::Buffer, _>(config, &mut reader, limits, staging)?;
    let allocation = header.allocation;
    let tensors = upload_all(backend, &mut reader, header.tensors, staging)?;
    if <[u8; 32]>::from(reader.digest.finalize()) != expected_sha256 {
        return Err(DeviceDraftError::Digest);
    }
    let result = Loader { tensors, staging }.load(config)?;
    drop(allocation);
    Ok(result)
}

fn check_weight_bound(
    config: &DraftConfig,
    limits: DeviceLoadLimits,
) -> Result<(), DeviceDraftError> {
    if weight_bytes(config)?.1 > limits.resident_weight_bytes.get() {
        return Err(DraftError::WeightBudget.into());
    }
    Ok(())
}

struct CheckedHeader {
    tensors: BTreeMap<String, HeaderTensor>,
    allocation: MemoryAllocation,
}

impl CheckedHeader {
    fn read<T, R: Read + Seek>(
        config: &DraftConfig,
        reader: &mut R,
        limits: DeviceLoadLimits,
        staging: &HostStaging,
    ) -> Result<Self, DeviceDraftError> {
        let (length, _, _) = weights::header_span(reader, limits.header_bytes.get())?;
        // The bound covers JSON bytes, duplicate-name tracking, tensor spans, and map nodes.
        let reservation = staging.reserve(header_host_bound::<T>(config, length)? as u64)?;
        let (tensors, data_start, end) = weights::read_header(reader, limits.header_bytes.get())?;
        weights::validate_header(config, &tensors, data_start, end)?;
        if tensors.values().any(|tensor| tensor.dtype != Dtype::BF16) {
            return Err(DeviceDraftError::Storage);
        }
        Ok(Self {
            tensors,
            allocation: reservation.commit()?,
        })
    }
}

pub(super) fn header_host_bound<T>(
    config: &DraftConfig,
    bytes: usize,
) -> Result<usize, DeviceDraftError> {
    sum(&[
        elements(&[bytes, 32])?,
        elements(&[weights::tensor_count(config)?, 3, std::mem::size_of::<T>()])?,
    ])
}

struct HashedReader<'a, R> {
    inner: &'a mut R,
    digest: Sha256,
}

impl<R: Read> Read for HashedReader<'_, R> {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let count = self.inner.read(bytes)?;
        self.digest.update(&bytes[..count]);
        Ok(count)
    }
}

impl<R: Seek> Seek for HashedReader<'_, R> {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        let offset = self.inner.seek(position)?;
        if offset == 0 {
            self.digest = Sha256::new();
        }
        Ok(offset)
    }
}

type UploadedTensors<T> = BTreeMap<String, (HeaderTensor, T)>;

fn upload_all<B: Backend, R: Read>(
    backend: &mut B,
    reader: &mut R,
    header: BTreeMap<String, HeaderTensor>,
    staging: &HostStaging,
) -> Result<UploadedTensors<B::Buffer>, DeviceDraftError> {
    let mut ordered = header.into_iter().collect::<Vec<_>>();
    ordered.sort_unstable_by_key(|(_, tensor)| tensor.data_offsets[0]);
    let mut uploaded = BTreeMap::new();
    for (name, tensor) in ordered {
        let buffer = upload_tensor(backend, reader, &tensor, staging)?;
        uploaded.insert(name, (tensor, buffer));
    }
    Ok(uploaded)
}

fn upload_tensor<B: Backend, R: Read>(
    backend: &mut B,
    reader: &mut R,
    tensor: &HeaderTensor,
    staging: &HostStaging,
) -> Result<B::Buffer, DeviceDraftError> {
    let source = StagedBytes::read(reader, tensor, staging)?;
    let (layout, expanded) = if tensor.shape.len() == 1 {
        let expanded = source.expand_norm(staging)?;
        (BufferLayout::f32(source.values.len() / 2)?, Some(expanded))
    } else {
        (BufferLayout::bf16(source.values.len() / 2)?, None)
    };
    let bytes = expanded.as_ref().unwrap_or(&source);
    let buffer = backend.upload_with_host_staging(layout, &bytes.values, staging)?;
    backend.classify_buffer(&buffer, MemoryClass::ModelWeight)?;
    Ok(buffer)
}

struct Loader<'a, T> {
    tensors: UploadedTensors<T>,
    staging: &'a HostStaging,
}

impl<T> Loader<'_, T> {
    fn load(&mut self, config: &DraftConfig) -> Result<DeviceWeights<T>, DeviceDraftError> {
        let count = config.dimensions().layers;
        let bytes = DeviceWeights::<T>::metadata_bytes(count)?;
        let reservation = self.staging.reserve(bytes as u64)?;
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(count)
            .map_err(|_| DraftError::Allocation)?;
        for index in 0..count {
            layers.push(self.layer(index, config.architecture())?);
        }
        let (feature_projection, feature_norm, output_norm) = self.shared()?;
        let selector = self.selector(config.architecture())?;
        Ok(DeviceWeights {
            feature_projection,
            feature_norm,
            output_norm,
            layers,
            selector,
            _metadata: reservation.commit()?,
        })
    }

    fn shared(&mut self) -> Result<(Matrix<T>, T, T), DeviceDraftError> {
        Ok((
            self.matrix("fc.weight")?,
            self.norm("hidden_norm.weight")?,
            self.norm("norm.weight")?,
        ))
    }

    fn layer(
        &mut self,
        index: usize,
        architecture: DraftArchitecture,
    ) -> Result<LayerWeights<T>, DeviceDraftError> {
        let prefix = format!("layers.{index}");
        Ok(LayerWeights {
            attention: self.attention(&prefix)?,
            feed_forward: self.feed_forward(&prefix)?,
            input_norm: self.norm(&format!("{prefix}.input_layernorm.weight"))?,
            post_attention_norm: self.norm(&format!("{prefix}.post_attention_layernorm.weight"))?,
            convolution: self.convolution(&prefix, architecture)?,
        })
    }

    fn attention(&mut self, prefix: &str) -> Result<AttentionWeights<T>, DeviceDraftError> {
        let prefix = format!("{prefix}.self_attn");
        Ok(AttentionWeights {
            query: self.matrix(&format!("{prefix}.q_proj.weight"))?,
            key: self.matrix(&format!("{prefix}.k_proj.weight"))?,
            value: self.matrix(&format!("{prefix}.v_proj.weight"))?,
            output: self.matrix(&format!("{prefix}.o_proj.weight"))?,
            query_norm: self.norm(&format!("{prefix}.q_norm.weight"))?,
            key_norm: self.norm(&format!("{prefix}.k_norm.weight"))?,
        })
    }

    fn feed_forward(&mut self, prefix: &str) -> Result<FeedForwardWeights<T>, DeviceDraftError> {
        let prefix = format!("{prefix}.mlp");
        Ok(FeedForwardWeights {
            gate: self.matrix(&format!("{prefix}.gate_proj.weight"))?,
            up: self.matrix(&format!("{prefix}.up_proj.weight"))?,
            down: self.matrix(&format!("{prefix}.down_proj.weight"))?,
        })
    }

    fn convolution(
        &mut self,
        prefix: &str,
        architecture: DraftArchitecture,
    ) -> Result<Option<[ConvolutionWeights<T>; 2]>, DeviceDraftError> {
        if architecture == DraftArchitecture::DFlash {
            return Ok(None);
        }
        let load = |loader: &mut Self, name| {
            let base = loader.raw(&format!("{prefix}.{name}.base_kernel"))?;
            let projection = loader.matrix(&format!("{prefix}.{name}.kernel_projection.weight"))?;
            Ok::<_, DeviceDraftError>(ConvolutionWeights { base, projection })
        };
        Ok(Some([
            load(self, "attention_conv")?,
            load(self, "mlp_conv")?,
        ]))
    }

    fn selector(
        &mut self,
        architecture: DraftArchitecture,
    ) -> Result<Option<SelectorWeights<T>>, DeviceDraftError> {
        if architecture == DraftArchitecture::DFlash {
            return Ok(None);
        }
        Ok(Some(SelectorWeights {
            projection: self.matrix("candidate_selector.hidden_projection.weight")?,
            predecessor: self.matrix("candidate_selector.predecessor_codebook")?,
            successor: self.matrix("candidate_selector.successor_codebook")?,
        }))
    }

    fn matrix(&mut self, name: &str) -> Result<Matrix<T>, DeviceDraftError> {
        let (tensor, buffer) = self.take(name)?;
        let shape = DenseMatrix::bf16(tensor.shape[0], tensor.shape[1])?;
        Ok(Matrix { buffer, shape })
    }

    fn raw(&mut self, name: &str) -> Result<T, DeviceDraftError> {
        self.take(name).map(|(_, buffer)| buffer)
    }

    fn norm(&mut self, name: &str) -> Result<T, DeviceDraftError> {
        self.raw(name)
    }

    fn take(&mut self, name: &str) -> Result<(HeaderTensor, T), DeviceDraftError> {
        self.tensors.remove(name).ok_or_else(|| {
            DraftError::Tensor {
                name: name.to_owned(),
                reason: "tensor is missing",
            }
            .into()
        })
    }
}

struct StagedBytes {
    values: Vec<u8>,
    _allocation: MemoryAllocation,
}

impl StagedBytes {
    fn zeros(count: usize, staging: &HostStaging) -> Result<Self, DeviceDraftError> {
        let reservation = staging.reserve(count as u64)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| DraftError::Allocation)?;
        values.resize(count, 0);
        Ok(Self {
            values,
            _allocation: reservation.commit()?,
        })
    }

    fn expand_norm(&self, staging: &HostStaging) -> Result<Self, DeviceDraftError> {
        let mut expanded = Self::zeros(elements(&[self.values.len(), 2])?, staging)?;
        for (source, destination) in self
            .values
            .chunks_exact(2)
            .zip(expanded.values.chunks_exact_mut(4))
        {
            destination.copy_from_slice(&Dtype::BF16.decode(source).to_le_bytes());
        }
        Ok(expanded)
    }

    fn read<R: Read>(
        reader: &mut R,
        tensor: &HeaderTensor,
        staging: &HostStaging,
    ) -> Result<Self, DeviceDraftError> {
        let count = usize::try_from(tensor.data_offsets[1] - tensor.data_offsets[0])
            .map_err(|_| DraftError::Overflow)?;
        let mut bytes = Self::zeros(count, staging)?;
        reader
            .read_exact(&mut bytes.values)
            .map_err(DraftError::from)?;
        if bytes
            .values
            .chunks_exact(2)
            .any(|value| !Dtype::BF16.decode(value).is_finite())
        {
            return Err(DraftError::Input("checkpoint values must be finite").into());
        }
        Ok(bytes)
    }
}
