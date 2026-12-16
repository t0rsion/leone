use super::*;

struct TensorAccounting {
    tensor_bytes: u64,
    resident: BTreeMap<TensorClass, u64>,
    decode: BTreeMap<TensorClass, u64>,
}

pub(super) fn load_dense_model<B: Backend>(
    backend: &mut B,
    path: &Path,
    gguf: &Gguf,
    staging: &HostStaging,
) -> Result<LoadedModel<B>, ModelLoadError> {
    let (architecture, staged_config) = dense_model_source(gguf, staging)?;
    configure_model_backend(backend, &staged_config.config, architecture, staging)?;
    let tokenizer = Tokenizer::from_metadata_with_host_staging(gguf.metadata(), staging)?;
    let accounting = account_model_tensors(gguf, &staged_config.config)?;
    check_weight_budget(backend, accounting.tensor_bytes)?;
    let (weights, loaded) =
        load_weights(backend, gguf, &staged_config.config, architecture, staging)?;
    validate_loaded_tensors(gguf, architecture, &staged_config.config, &loaded)?;
    let file_bytes = gguf.file_bytes();
    let StagedModelConfig {
        config,
        host_allocations: _host_allocations,
    } = staged_config;
    Ok(LoadedModel {
        config,
        stop_tokens: StopTokenSet::from_dense_tokenizer(&tokenizer),
        tokenizer,
        weights,
        path: path.to_owned(),
        verified_identity: None,
        file_bytes,
        tensor_bytes: accounting.tensor_bytes,
        weights_resident_bytes_by_class: accounting.resident,
        decode_weight_bytes_by_class: accounting.decode,
        _host_allocations,
    })
}

pub(super) fn load_hybrid_model<B: Backend>(
    backend: &mut B,
    path: &Path,
    gguf: &Gguf,
    staging: &HostStaging,
) -> Result<LoadedModel<B>, ModelLoadError> {
    let HybridSource {
        source,
        config,
        tokenizer,
        stop_tokens,
    } = checked_hybrid_source(gguf, staging)?;
    preflight_hybrid_backend(backend, gguf, &source)?;
    let accounting = account_model_tensors(gguf, &config)?;
    check_weight_budget(backend, accounting.tensor_bytes)?;
    let weights = load_hybrid_weights(backend, gguf, source, &config, staging)?;
    let file_bytes = gguf.file_bytes();
    Ok(LoadedModel {
        config,
        tokenizer,
        stop_tokens,
        weights,
        path: path.to_owned(),
        verified_identity: None,
        file_bytes,
        tensor_bytes: accounting.tensor_bytes,
        weights_resident_bytes_by_class: accounting.resident,
        decode_weight_bytes_by_class: accounting.decode,
        _host_allocations: Vec::new(),
    })
}

struct HybridSource {
    source: leone_gguf::qwen35::Qwen35Config,
    config: ModelConfig,
    tokenizer: Tokenizer,
    stop_tokens: StopTokenSet,
}

fn checked_hybrid_source(
    gguf: &Gguf,
    staging: &HostStaging,
) -> Result<HybridSource, ModelLoadError> {
    let (source, config) = checked_hybrid_dimensions(gguf)?;
    let tokenizer = Tokenizer::from_metadata_with_host_staging(gguf.metadata(), staging)?;
    let stop_tokens = StopTokenSet::from_qwen35_tokenizer(&tokenizer, config.vocab_size)?;
    Ok(HybridSource {
        source,
        config,
        tokenizer,
        stop_tokens,
    })
}

fn checked_hybrid_dimensions(
    gguf: &Gguf,
) -> Result<(leone_gguf::qwen35::Qwen35Config, ModelConfig), ModelLoadError> {
    let source = leone_gguf::qwen35::Qwen35Config::from_metadata(gguf.metadata())?;
    source.validate_tensors(gguf.tensors())?;
    let embedding = require_tensor(gguf, "token_embd.weight")?;
    let vocab_size =
        usize::try_from(embedding.shape[1]).map_err(|_| ModelLoadError::Dimension {
            field: "hybrid vocabulary",
        })?;
    let config = ModelConfig::from_qwen35(&source, vocab_size)?;
    Ok((source, config))
}

pub(crate) struct HybridMemorySource {
    pub(crate) config: ModelConfig,
    pub(crate) hybrid: Box<HybridModelConfig>,
    pub(crate) tensor_bytes: u64,
    pub(crate) max_tensor_bytes: u64,
}

pub(crate) struct DenseMemorySource {
    pub(crate) config: ModelConfig,
    pub(crate) tensor_bytes: u64,
    pub(crate) max_tensor_bytes: u64,
}

pub(crate) fn inspected_dense_source(
    gguf: &Gguf,
    staging: &HostStaging,
) -> Result<DenseMemorySource, ModelLoadError> {
    if gguf
        .metadata()
        .get("general.architecture")
        .and_then(leone_gguf::MetadataValue::as_str)
        != Some("qwen3")
    {
        return Err(ModelLoadError::UnsupportedField {
            field: "dense memory inspection architecture",
        });
    }
    let (_, staged) = dense_model_source(gguf, staging)?;
    let tensor_bytes = account_model_tensors(gguf, &staged.config)?.tensor_bytes;
    Ok(DenseMemorySource {
        config: staged.config,
        tensor_bytes,
        max_tensor_bytes: max_tensor_bytes(gguf),
    })
}

fn max_tensor_bytes(gguf: &Gguf) -> u64 {
    gguf.tensors()
        .iter()
        .map(|tensor| tensor.n_bytes)
        .max()
        .unwrap_or(0)
}

pub(crate) fn inspected_hybrid_source(
    gguf: &Gguf,
    staging: &HostStaging,
) -> Result<HybridMemorySource, ModelLoadError> {
    let (source, config) = checked_hybrid_dimensions(gguf)?;
    let tensor_bytes = account_model_tensors(gguf, &config)?.tensor_bytes;
    let max_tensor_bytes = max_tensor_bytes(gguf);
    Ok(HybridMemorySource {
        config,
        hybrid: HybridModelConfig::new(source, staging)?,
        tensor_bytes,
        max_tensor_bytes,
    })
}

fn preflight_hybrid_backend<B: Backend>(
    backend: &B,
    gguf: &Gguf,
    source: &leone_gguf::qwen35::Qwen35Config,
) -> Result<(), ModelLoadError> {
    if !backend.recurrent_supported() {
        return Err(ModelLoadError::UnsupportedHybridBackend {
            operation: "recurrent state",
        });
    }
    if !backend.hybrid_activation_supported() {
        return Err(ModelLoadError::UnsupportedHybridBackend {
            operation: "FP32 activations",
        });
    }
    let dimensions = source.dimensions();
    let attention = crate::AttentionShape::new(
        dimensions.attention_heads,
        dimensions.attention_kv_heads,
        dimensions.attention_head_dim,
        dimensions.context_length,
    )?;
    if !hybrid_attention_available(backend, attention) {
        return Err(ModelLoadError::UnsupportedHybridBackend {
            operation: "full attention shape and KV dtype",
        });
    }
    preflight_hybrid_formats(backend, gguf)
}

fn hybrid_attention_available<B: Backend>(backend: &B, shape: crate::AttentionShape) -> bool {
    // Runtime admission checks the requested dtype. Loading needs one valid KV path.
    [
        crate::KvCacheDtype::F32,
        crate::KvCacheDtype::F16,
        crate::KvCacheDtype::Q8,
    ]
    .into_iter()
    .any(|dtype| backend.hybrid_attention_supported(shape, dtype))
}

fn preflight_hybrid_formats<B: Backend>(backend: &B, gguf: &Gguf) -> Result<(), ModelLoadError> {
    for tensor in gguf.tensors() {
        if tensor.dtype == GgmlType::F32 {
            if tensor.name == "token_embd.weight" {
                return Err(ModelLoadError::UnsupportedTensorType {
                    name: tensor.name.clone(),
                    dtype: tensor.dtype,
                });
            }
            continue;
        }
        preflight_quantized_tensor(backend, tensor)?;
    }
    Ok(())
}

fn preflight_quantized_tensor<B: Backend>(
    backend: &B,
    tensor: &TensorInfo,
) -> Result<(), ModelLoadError> {
    let format = quant_format(tensor.dtype, &tensor.name)?;
    let embedding = tensor.name == "token_embd.weight";
    if !backend.quantized_gemv_supported(format)
        || (embedding && !backend.quantized_embedding_supported(format))
    {
        return Err(ModelLoadError::UnsupportedHybridFormat {
            name: tensor.name.clone(),
            format,
        });
    }
    Ok(())
}

fn load_hybrid_weights<B: Backend>(
    backend: &mut B,
    gguf: &Gguf,
    source: leone_gguf::qwen35::Qwen35Config,
    config: &ModelConfig,
    staging: &HostStaging,
) -> Result<ModelWeights<B>, ModelLoadError> {
    let mut loaded = LoadedTensorSet::new(gguf.tensors().len(), staging)?;
    let token_embedding = load_quant(
        backend,
        gguf,
        "token_embd.weight",
        config.vocab_size,
        config.n_embd,
        &mut loaded,
        staging,
    )?;
    let output_norm = load_f32(
        backend,
        gguf,
        "output_norm.weight",
        config.n_embd,
        &mut loaded,
        staging,
    )?;
    let output = load_output_weight(backend, gguf, config, &mut loaded, staging)?;
    let layers = hybrid::load_layers(backend, gguf, &source, &mut loaded, staging)?;
    validate_unexpected_tensors(gguf, &loaded, None)?;
    Ok(ModelWeights {
        token_embedding,
        output_norm,
        output,
        layers: LayerSet::Hybrid {
            config: HybridModelConfig::new(source, staging)?,
            layers,
        },
    })
}

fn dense_model_source(
    gguf: &Gguf,
    staging: &HostStaging,
) -> Result<(ModelArchitecture, StagedModelConfig), ModelLoadError> {
    let source_config = GgufModelConfig::from_metadata(gguf.metadata())?;
    let architecture = ModelArchitecture::from_gguf(&source_config.architecture)?;
    if source_config.rope_scaling.is_some() {
        return Err(ModelLoadError::UnsupportedField {
            field: "RoPE scaling",
        });
    }
    let mut config = ModelConfig::from_gguf(&source_config, architecture)?;
    validate_layer_tensor_count(gguf, &config, architecture)?;
    let mut host_allocations = Vec::new();
    if architecture == ModelArchitecture::Llama {
        if let Some((factors, allocation)) =
            read_llama_rope_frequency_factors(gguf, &config, staging)?
        {
            config.rope_frequency_factors = Some(factors);
            host_allocations.push(allocation);
        }
    }
    Ok((
        architecture,
        StagedModelConfig {
            config,
            host_allocations,
        },
    ))
}

struct StagedModelConfig {
    config: ModelConfig,
    host_allocations: Vec<MemoryAllocation>,
}

fn configure_model_backend<B: Backend>(
    backend: &mut B,
    config: &ModelConfig,
    architecture: ModelArchitecture,
    staging: &HostStaging,
) -> Result<(), ModelLoadError> {
    backend.configure_rope_with_host_staging(
        config.head_dim,
        config.rope_theta,
        config.rope_frequency_factors.as_deref(),
        rope_pairing(architecture),
        staging,
    )?;
    Ok(())
}

const fn rope_pairing(architecture: ModelArchitecture) -> crate::RopePairing {
    match architecture {
        ModelArchitecture::Qwen3 | ModelArchitecture::Qwen35 => crate::RopePairing::HalfSplit,
        ModelArchitecture::Llama => crate::RopePairing::Adjacent,
    }
}

fn account_model_tensors(
    gguf: &Gguf,
    config: &ModelConfig,
) -> Result<TensorAccounting, ModelLoadError> {
    let (tensor_bytes, resident) = account_tensor_bytes(gguf)?;
    let token_embedding = require_tensor(gguf, "token_embd.weight")?;
    let embedding_row_bytes = embedding_row_bytes(token_embedding, config.vocab_size)?;
    let mut decode = resident.clone();
    decode.insert(TensorClass::Embed, embedding_row_bytes);
    if gguf.tensor("output.weight").is_none() {
        decode.insert(TensorClass::Head, token_embedding.n_bytes);
    }
    Ok(TensorAccounting {
        tensor_bytes,
        resident,
        decode,
    })
}

fn account_tensor_bytes(gguf: &Gguf) -> Result<(u64, BTreeMap<TensorClass, u64>), ModelLoadError> {
    let mut resident = TensorClass::zero_map();
    let mut tensor_bytes = 0_u64;
    for tensor in gguf.tensors() {
        tensor_bytes = tensor_bytes
            .checked_add(tensor.n_bytes)
            .ok_or(ModelLoadError::ByteAccounting)?;
        let class = TensorClass::from_gguf_name(&tensor.name);
        let class_bytes = resident[&class]
            .checked_add(tensor.n_bytes)
            .ok_or(ModelLoadError::ByteAccounting)?;
        resident.insert(class, class_bytes);
    }
    Ok((tensor_bytes, resident))
}

fn embedding_row_bytes(tensor: &TensorInfo, vocab_size: usize) -> Result<u64, ModelLoadError> {
    let vocab_size = u64::try_from(vocab_size).map_err(|_| ModelLoadError::ByteAccounting)?;
    tensor
        .n_bytes
        .checked_div(vocab_size)
        .filter(|_| tensor.n_bytes.is_multiple_of(vocab_size))
        .ok_or(ModelLoadError::ByteAccounting)
}

fn check_weight_budget<B: Backend>(
    backend: &mut B,
    tensor_bytes: u64,
) -> Result<(), ModelLoadError> {
    if let MemoryCapacity::Limited {
        available_bytes, ..
    } = backend.memory_capacity()?
    {
        if tensor_bytes > available_bytes {
            return Err(ModelLoadError::WeightBudget {
                required_bytes: tensor_bytes,
                available_bytes,
            });
        }
    }
    Ok(())
}

fn validate_layer_tensor_count(
    gguf: &Gguf,
    config: &ModelConfig,
    architecture: ModelArchitecture,
) -> Result<(), ModelLoadError> {
    let per_layer = match architecture {
        ModelArchitecture::Qwen3 => 11,
        ModelArchitecture::Qwen35 => {
            return Err(ModelLoadError::UnsupportedField {
                field: "dense layer count for qwen35",
            })
        }
        ModelArchitecture::Llama => 9,
    };
    let required = config
        .n_layer
        .checked_mul(per_layer)
        .and_then(|count| count.checked_add(2))
        .ok_or(ModelLoadError::ByteAccounting)?;
    if required > gguf.tensors().len() {
        return Err(ModelLoadError::DimensionRelation {
            constraint: "model layer tensor count fits GGUF",
        });
    }
    Ok(())
}

pub(super) fn mark_loaded(
    gguf: &Gguf,
    tensor: &TensorInfo,
    loaded: &mut LoadedTensorSet,
) -> Result<(), ModelLoadError> {
    let index = gguf
        .tensors()
        .iter()
        .position(|candidate| candidate.name == tensor.name)
        .ok_or_else(|| ModelLoadError::MissingTensor(tensor.name.clone()))?;
    loaded.insert(index);
    Ok(())
}

pub(super) fn staged_vector_bytes<T>(count: usize) -> Result<u64, ModelLoadError> {
    let count = u64::try_from(count).map_err(|_| ModelLoadError::ByteAccounting)?;
    let element_bytes =
        u64::try_from(std::mem::size_of::<T>()).map_err(|_| ModelLoadError::ByteAccounting)?;
    let payload = count
        .checked_mul(element_bytes)
        .ok_or(ModelLoadError::ByteAccounting)?;
    Ok(payload)
}

fn load_weights<B: Backend>(
    backend: &mut B,
    gguf: &Gguf,
    config: &ModelConfig,
    architecture: ModelArchitecture,
    staging: &HostStaging,
) -> Result<(ModelWeights<B>, LoadedTensorSet), ModelLoadError> {
    let mut loaded = LoadedTensorSet::new(gguf.tensors().len(), staging)?;
    let token_embedding = load_quant(
        backend,
        gguf,
        "token_embd.weight",
        config.vocab_size,
        config.n_embd,
        &mut loaded,
        staging,
    )?;
    let output_norm = load_f32(
        backend,
        gguf,
        "output_norm.weight",
        config.n_embd,
        &mut loaded,
        staging,
    )?;
    let output = load_output_weight(backend, gguf, config, &mut loaded, staging)?;
    let layers = load_layers(backend, gguf, config, architecture, &mut loaded, staging)?;
    Ok((
        ModelWeights {
            token_embedding,
            output_norm,
            output,
            layers: LayerSet::Dense(layers),
        },
        loaded,
    ))
}

fn load_output_weight<B: Backend>(
    backend: &mut B,
    gguf: &Gguf,
    config: &ModelConfig,
    loaded: &mut LoadedTensorSet,
    staging: &HostStaging,
) -> Result<OutputWeight<B>, ModelLoadError> {
    match gguf.tensor("output.weight") {
        Some(_) => Ok(OutputWeight::Separate(load_quant(
            backend,
            gguf,
            "output.weight",
            config.vocab_size,
            config.n_embd,
            loaded,
            staging,
        )?)),
        None => Ok(OutputWeight::Tied),
    }
}

fn load_layers<B: Backend>(
    backend: &mut B,
    gguf: &Gguf,
    config: &ModelConfig,
    architecture: ModelArchitecture,
    loaded: &mut LoadedTensorSet,
    staging: &HostStaging,
) -> Result<StagedVec<DenseLayer<B>>, ModelLoadError> {
    let bytes = staged_vector_bytes::<DenseLayer<B>>(config.n_layer)?;
    let reservation = if bytes == 0 {
        None
    } else {
        Some(staging.reserve(bytes).map_err(BackendError::from)?)
    };
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(config.n_layer)
        .map_err(|error| BackendError::operation("allocate model layers", error))?;
    let mut layers = StagedVec {
        values: layers,
        _allocation: reservation
            .map(|reservation| reservation.commit())
            .transpose()
            .map_err(BackendError::from)?,
    };
    for layer in 0..config.n_layer {
        layers.values.push(load_layer(
            backend,
            gguf,
            config,
            architecture,
            layer,
            loaded,
            staging,
        )?);
    }
    Ok(layers)
}

#[allow(clippy::too_many_arguments)]
fn load_layer<B: Backend>(
    backend: &mut B,
    gguf: &Gguf,
    config: &ModelConfig,
    architecture: ModelArchitecture,
    layer: usize,
    loaded: &mut LoadedTensorSet,
    staging: &HostStaging,
) -> Result<DenseLayer<B>, ModelLoadError> {
    let attention_norm = load_f32(
        backend,
        gguf,
        &name(layer, "attn_norm"),
        config.n_embd,
        loaded,
        staging,
    )?;
    let AttentionWeights { query, key, value } =
        load_attention_weights(backend, gguf, config, layer, loaded, staging)?;
    let qk_norm = load_qk_norm(backend, gguf, config, architecture, layer, loaded, staging)?;
    let attention_output = load_quant(
        backend,
        gguf,
        &name(layer, "attn_output"),
        config.n_embd,
        config.n_embd,
        loaded,
        staging,
    )?;
    let FfnWeights {
        norm: ffn_norm,
        gate: ffn_gate,
        up: ffn_up,
        down: ffn_down,
    } = load_ffn_weights(backend, gguf, config, layer, loaded, staging)?;
    Ok(DenseLayer {
        attention_norm,
        query,
        key,
        value,
        qk_norm,
        attention_output,
        ffn_norm,
        ffn_gate,
        ffn_up,
        ffn_down,
    })
}

fn load_attention_weights<B: Backend>(
    backend: &mut B,
    gguf: &Gguf,
    config: &ModelConfig,
    layer: usize,
    loaded: &mut LoadedTensorSet,
    staging: &HostStaging,
) -> Result<AttentionWeights<B>, ModelLoadError> {
    let query = load_quant(
        backend,
        gguf,
        &name(layer, "attn_q"),
        config.n_embd,
        config.n_embd,
        loaded,
        staging,
    )?;
    let key = load_quant(
        backend,
        gguf,
        &name(layer, "attn_k"),
        config.n_head_kv * config.head_dim,
        config.n_embd,
        loaded,
        staging,
    )?;
    let value = load_quant(
        backend,
        gguf,
        &name(layer, "attn_v"),
        config.n_head_kv * config.head_dim,
        config.n_embd,
        loaded,
        staging,
    )?;
    Ok(AttentionWeights { query, key, value })
}

#[allow(clippy::too_many_arguments)]
fn load_qk_norm<B: Backend>(
    backend: &mut B,
    gguf: &Gguf,
    config: &ModelConfig,
    architecture: ModelArchitecture,
    layer: usize,
    loaded: &mut LoadedTensorSet,
    staging: &HostStaging,
) -> Result<QkNorm<B>, ModelLoadError> {
    match architecture {
        ModelArchitecture::Qwen3 => Ok(QkNorm::Rms {
            query: load_f32(
                backend,
                gguf,
                &name(layer, "attn_q_norm"),
                config.head_dim,
                loaded,
                staging,
            )?,
            key: load_f32(
                backend,
                gguf,
                &name(layer, "attn_k_norm"),
                config.head_dim,
                loaded,
                staging,
            )?,
        }),
        ModelArchitecture::Qwen35 => Err(ModelLoadError::UnsupportedField {
            field: "dense QK normalization for qwen35",
        }),
        ModelArchitecture::Llama => Ok(QkNorm::Identity),
    }
}

fn load_ffn_weights<B: Backend>(
    backend: &mut B,
    gguf: &Gguf,
    config: &ModelConfig,
    layer: usize,
    loaded: &mut LoadedTensorSet,
    staging: &HostStaging,
) -> Result<FfnWeights<B>, ModelLoadError> {
    let ffn_norm = load_f32(
        backend,
        gguf,
        &name(layer, "ffn_norm"),
        config.n_embd,
        loaded,
        staging,
    )?;
    let ffn_gate = load_quant(
        backend,
        gguf,
        &name(layer, "ffn_gate"),
        config.n_ff,
        config.n_embd,
        loaded,
        staging,
    )?;
    let ffn_up = load_quant(
        backend,
        gguf,
        &name(layer, "ffn_up"),
        config.n_ff,
        config.n_embd,
        loaded,
        staging,
    )?;
    let ffn_down = load_quant(
        backend,
        gguf,
        &name(layer, "ffn_down"),
        config.n_embd,
        config.n_ff,
        loaded,
        staging,
    )?;
    Ok(FfnWeights {
        norm: ffn_norm,
        gate: ffn_gate,
        up: ffn_up,
        down: ffn_down,
    })
}

fn validate_loaded_tensors(
    gguf: &Gguf,
    architecture: ModelArchitecture,
    config: &ModelConfig,
    loaded: &LoadedTensorSet,
) -> Result<(), ModelLoadError> {
    if architecture == ModelArchitecture::Llama && config.rope_frequency_factors.is_some() {
        // The frequency tensor is represented by metadata and is not uploaded.
        return validate_unexpected_tensors(gguf, loaded, Some("rope_freqs.weight"));
    }
    validate_unexpected_tensors(gguf, loaded, None)
}

pub(super) fn validate_unexpected_tensors(
    gguf: &Gguf,
    loaded: &LoadedTensorSet,
    metadata_tensor: Option<&str>,
) -> Result<(), ModelLoadError> {
    let unexpected = gguf
        .tensors()
        .iter()
        .enumerate()
        .find_map(|(index, tensor)| {
            (Some(tensor.name.as_str()) != metadata_tensor && !loaded.contains(index))
                .then_some(tensor)
        });
    if let Some(tensor) = unexpected {
        return Err(ModelLoadError::UnexpectedTensor(tensor.name.clone()));
    }
    Ok(())
}

#[derive(Debug)]
pub(super) struct LoadedTensorSet {
    values: Vec<u8>,
    _allocation: Option<MemoryAllocation>,
}

impl LoadedTensorSet {
    pub(super) fn new(count: usize, staging: &HostStaging) -> Result<Self, ModelLoadError> {
        let bytes = u64::try_from(count).map_err(|_| ModelLoadError::ByteAccounting)?;
        let reservation = if bytes == 0 {
            None
        } else {
            Some(staging.reserve(bytes).map_err(BackendError::from)?)
        };
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|error| BackendError::operation("allocate loaded tensor set", error))?;
        let allocation = reservation
            .map(|reservation| reservation.commit())
            .transpose()
            .map_err(BackendError::from)?;
        values.resize(count, 0);
        Ok(Self {
            values,
            _allocation: allocation,
        })
    }

    fn insert(&mut self, index: usize) {
        self.values[index] = 1;
    }

    fn contains(&self, index: usize) -> bool {
        self.values[index] != 0
    }
}

pub(super) fn load_quant<B: Backend>(
    backend: &mut B,
    gguf: &Gguf,
    name: &str,
    rows: usize,
    columns: usize,
    loaded: &mut LoadedTensorSet,
    staging: &HostStaging,
) -> Result<QuantWeight<B>, ModelLoadError> {
    let tensor = require_tensor(gguf, name)?;
    let format = quant_format(tensor.dtype, name)?;
    let (shape, layout) = validate_quant_tensor(tensor, name, rows, columns, format)?;
    let staged = staged_tensor_data(gguf, tensor, staging)?;
    let buffer = backend.upload_with_host_staging(layout, staged.as_slice(), staging)?;
    mark_loaded(gguf, tensor, loaded)?;
    Ok(QuantWeight { buffer, shape })
}

pub(super) fn quant_format(dtype: GgmlType, name: &str) -> Result<QuantFormat, ModelLoadError> {
    match dtype {
        GgmlType::Q4_K => Ok(QuantFormat::Q4K),
        GgmlType::Q6_K => Ok(QuantFormat::Q6K),
        GgmlType::Q8_0 => Ok(QuantFormat::Q8Zero),
        dtype => Err(ModelLoadError::UnsupportedTensorType {
            name: name.to_owned(),
            dtype,
        }),
    }
}

fn validate_quant_tensor(
    tensor: &TensorInfo,
    name: &str,
    rows: usize,
    columns: usize,
    format: QuantFormat,
) -> Result<(QuantMatrix, BufferLayout), ModelLoadError> {
    let expected_columns = host_u64(columns, "tensor columns")?;
    let expected_rows = host_u64(rows, "tensor rows")?;
    check_shape(tensor, &[expected_columns, expected_rows])?;
    let shape = QuantMatrix::new(rows, columns, format)?;
    let layout = shape.layout()?;
    let expected_bytes = host_u64(layout.bytes(), "tensor bytes")?;
    if tensor.n_bytes != expected_bytes {
        return Err(ModelLoadError::TensorShape {
            name: name.to_owned(),
            expected: vec![expected_bytes],
            actual: vec![tensor.n_bytes],
        });
    }
    Ok((shape, layout))
}

pub(super) fn load_f32<B: Backend>(
    backend: &mut B,
    gguf: &Gguf,
    name: &str,
    elements: usize,
    loaded: &mut LoadedTensorSet,
    staging: &HostStaging,
) -> Result<B::Buffer, ModelLoadError> {
    let tensor = require_tensor(gguf, name)?;
    check_shape(tensor, &[host_u64(elements, "tensor elements")?])?;
    if tensor.dtype != GgmlType::F32 {
        return Err(ModelLoadError::TensorType {
            name: name.to_owned(),
            expected: "F32",
            actual: tensor.dtype,
        });
    }
    let layout = BufferLayout::f32(elements)?;
    let staged = staged_tensor_data(gguf, tensor, staging)?;
    let buffer = backend.upload_with_host_staging(layout, staged.as_slice(), staging)?;
    mark_loaded(gguf, tensor, loaded)?;
    Ok(buffer)
}

fn read_llama_rope_frequency_factors(
    gguf: &Gguf,
    config: &ModelConfig,
    staging: &HostStaging,
) -> Result<Option<(Vec<f32>, MemoryAllocation)>, ModelLoadError> {
    const NAME: &str = "rope_freqs.weight";
    let Some(tensor) = gguf.tensor(NAME) else {
        return Ok(None);
    };
    let frequencies = config.head_dim / 2;
    validate_rope_tensor(tensor, frequencies, NAME)?;
    let factor_bytes = frequencies
        .checked_mul(std::mem::size_of::<f32>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(ModelLoadError::ByteAccounting)?;
    let reservation = staging.reserve(factor_bytes).map_err(BackendError::from)?;
    let staged = staged_tensor_data(gguf, tensor, staging)?;
    let factors = parse_rope_factors(staged.as_slice(), frequencies)?;
    let allocation = reservation.commit().map_err(BackendError::from)?;
    Ok(Some((factors, allocation)))
}

fn validate_rope_tensor(
    tensor: &TensorInfo,
    frequencies: usize,
    name: &str,
) -> Result<(), ModelLoadError> {
    check_shape(tensor, &[host_u64(frequencies, "RoPE frequencies")?])?;
    if tensor.dtype != GgmlType::F32 {
        return Err(ModelLoadError::TensorType {
            name: name.to_owned(),
            expected: "F32",
            actual: tensor.dtype,
        });
    }
    Ok(())
}

fn parse_rope_factors(bytes: &[u8], frequencies: usize) -> Result<Vec<f32>, ModelLoadError> {
    let mut factors = Vec::new();
    factors
        .try_reserve_exact(frequencies)
        .map_err(|error| BackendError::operation("allocate RoPE frequencies", error))?;
    for (index, chunk) in bytes.chunks_exact(4).enumerate() {
        let value = f32::from_le_bytes(
            chunk
                .try_into()
                .expect("chunks_exact returns four-byte frequency values"),
        );
        validate_rope_factor(index, value)?;
        factors.push(value);
    }
    Ok(factors)
}

fn validate_rope_factor(index: usize, value: f32) -> Result<(), ModelLoadError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(ModelLoadError::InvalidRopeFrequencyFactor { index, value });
    }
    Ok(())
}

pub(super) fn staged_tensor_data(
    gguf: &Gguf,
    tensor: &TensorInfo,
    staging: &HostStaging,
) -> Result<StagedBytes, ModelLoadError> {
    let reservation = staging
        .reserve(tensor.n_bytes)
        .map_err(BackendError::from)?;
    let data = gguf.tensor_data(&tensor.name)?;
    let allocation = match reservation.commit() {
        Ok(allocation) => allocation,
        Err(error) => {
            drop(data);
            return Err(BackendError::from(error).into());
        }
    };
    Ok(StagedBytes {
        data,
        _allocation: allocation,
    })
}

pub(super) struct StagedBytes {
    data: Vec<u8>,
    _allocation: MemoryAllocation,
}

impl StagedBytes {
    pub(super) fn as_slice(&self) -> &[u8] {
        &self.data
    }
}

pub(super) fn require_tensor<'a>(
    gguf: &'a Gguf,
    name: &str,
) -> Result<&'a TensorInfo, ModelLoadError> {
    gguf.tensor(name)
        .ok_or_else(|| ModelLoadError::MissingTensor(name.to_owned()))
}

pub(super) fn check_shape(tensor: &TensorInfo, expected: &[u64]) -> Result<(), ModelLoadError> {
    if tensor.shape == expected {
        Ok(())
    } else {
        Err(ModelLoadError::TensorShape {
            name: tensor.name.clone(),
            expected: expected.to_vec(),
            actual: tensor.shape.clone(),
        })
    }
}

pub(super) fn name(layer: usize, suffix: &str) -> String {
    format!("blk.{layer}.{suffix}.weight")
}

pub(super) fn dimension(value: u64, field: &'static str) -> Result<usize, ModelLoadError> {
    usize::try_from(value).map_err(|_| ModelLoadError::Dimension { field })
}

pub(super) fn host_u64(value: usize, field: &'static str) -> Result<u64, ModelLoadError> {
    u64::try_from(value).map_err(|_| ModelLoadError::Dimension { field })
}

pub(super) fn checked_f32(value: f64, field: &'static str) -> Result<f32, ModelLoadError> {
    let narrowed = value as f32;
    if narrowed.is_finite() && narrowed > 0.0 {
        Ok(narrowed)
    } else {
        Err(ModelLoadError::FloatRange { field })
    }
}
