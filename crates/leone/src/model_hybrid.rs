//! Uploads checked Qwen3.5 text layer weights.
//!
//! GGUF recurrent heads remain in tiled order. `negative_exp_a` stores the
//! converter's `-exp(A_log)` values. The forward path maps both layouts without
//! repacking model matrices.

use super::{
    check_shape, host_u64, load_f32, load_quant, mark_loaded, name, require_tensor,
    staged_tensor_data, staged_vector_bytes, LoadedTensorSet, ModelLoadError, QuantWeight,
    StagedVec,
};
use crate::{Backend, BackendError, BufferLayout, HostStaging};
use leone_gguf::qwen35::{LayerSlot, Qwen35Config, Qwen35Dimensions};
use leone_gguf::{GgmlType, Gguf, TensorInfo};

/// One layer's common norms, FFN, and typed mixer.
#[derive(Debug)]
pub(crate) struct HybridLayer<B: Backend> {
    pub(crate) input_norm: B::Buffer,
    pub(crate) post_norm: B::Buffer,
    pub(crate) ffn_gate: QuantWeight<B>,
    pub(crate) ffn_up: QuantWeight<B>,
    pub(crate) ffn_down: QuantWeight<B>,
    pub(crate) mixer: HybridMixer<B>,
}

/// The layer-specific weights and compact sequence-state index.
#[derive(Debug)]
pub(crate) enum HybridMixer<B: Backend> {
    FullAttention {
        kv_index: usize,
        query_gate: QuantWeight<B>,
        key: QuantWeight<B>,
        value: QuantWeight<B>,
        query_norm: B::Buffer,
        key_norm: B::Buffer,
        output: QuantWeight<B>,
    },
    Recurrent {
        state_index: usize,
        qkv: QuantWeight<B>,
        gate: QuantWeight<B>,
        convolution: B::Buffer,
        alpha: QuantWeight<B>,
        beta: QuantWeight<B>,
        negative_exp_a: B::Buffer,
        dt_bias: B::Buffer,
        norm: B::Buffer,
        output: QuantWeight<B>,
    },
}

struct FfnProjectionWeights<B: Backend> {
    gate: QuantWeight<B>,
    up: QuantWeight<B>,
    down: QuantWeight<B>,
}

struct RecurrentInputWeights<B: Backend> {
    qkv: QuantWeight<B>,
    gate: QuantWeight<B>,
    convolution: B::Buffer,
}

struct RecurrentOutputWeights<B: Backend> {
    alpha: QuantWeight<B>,
    beta: QuantWeight<B>,
    negative_exp_a: B::Buffer,
    dt_bias: B::Buffer,
    norm: B::Buffer,
    output: QuantWeight<B>,
}

struct LayerLoader<'a, B: Backend> {
    backend: &'a mut B,
    gguf: &'a Gguf,
    dimensions: Qwen35Dimensions,
    loaded: &'a mut LoadedTensorSet,
    staging: &'a HostStaging,
}

/// Uploads one checked layer vector in descriptor order.
pub(super) fn load_layers<B: Backend>(
    backend: &mut B,
    gguf: &Gguf,
    config: &Qwen35Config,
    loaded: &mut LoadedTensorSet,
    staging: &HostStaging,
) -> Result<StagedVec<HybridLayer<B>>, ModelLoadError> {
    let bytes = staged_vector_bytes::<HybridLayer<B>>(config.slots().len())?;
    let reservation = staging.reserve(bytes).map_err(BackendError::from)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(config.slots().len())
        .map_err(|error| BackendError::operation("allocate hybrid layers", error))?;
    let mut layers = StagedVec {
        values,
        _allocation: Some(reservation.commit().map_err(BackendError::from)?),
    };
    let mut loader = LayerLoader {
        backend,
        gguf,
        dimensions: config.dimensions(),
        loaded,
        staging,
    };
    for (index, slot) in config.slots().iter().copied().enumerate() {
        layers.values.push(loader.load_layer(index, slot)?);
    }
    Ok(layers)
}

impl<B: Backend> LayerLoader<'_, B> {
    fn quant(
        &mut self,
        tensor_name: &str,
        rows: usize,
        columns: usize,
    ) -> Result<QuantWeight<B>, ModelLoadError> {
        load_quant(
            self.backend,
            self.gguf,
            tensor_name,
            rows,
            columns,
            self.loaded,
            self.staging,
        )
    }

    fn f32(&mut self, tensor_name: &str, elements: usize) -> Result<B::Buffer, ModelLoadError> {
        load_f32(
            self.backend,
            self.gguf,
            tensor_name,
            elements,
            self.loaded,
            self.staging,
        )
    }

    fn load_layer(
        &mut self,
        index: usize,
        slot: LayerSlot,
    ) -> Result<HybridLayer<B>, ModelLoadError> {
        let dimensions = self.dimensions;
        let input_norm = self.f32(&name(index, "attn_norm"), dimensions.hidden)?;
        let post_norm = self.f32(&name(index, "post_attention_norm"), dimensions.hidden)?;
        let FfnProjectionWeights {
            gate: ffn_gate,
            up: ffn_up,
            down: ffn_down,
        } = self.load_ffn(index)?;
        let mixer = match slot {
            LayerSlot::FullAttention { kv_index } => self.load_attention(index, kv_index)?,
            LayerSlot::Recurrent { state_index } => self.load_recurrent(index, state_index)?,
        };
        Ok(HybridLayer {
            input_norm,
            post_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            mixer,
        })
    }

    fn load_ffn(&mut self, index: usize) -> Result<FfnProjectionWeights<B>, ModelLoadError> {
        let dimensions = self.dimensions;
        let gate = self.quant(
            &name(index, "ffn_gate"),
            dimensions.feed_forward,
            dimensions.hidden,
        )?;
        let up = self.quant(
            &name(index, "ffn_up"),
            dimensions.feed_forward,
            dimensions.hidden,
        )?;
        let down = self.quant(
            &name(index, "ffn_down"),
            dimensions.hidden,
            dimensions.feed_forward,
        )?;
        Ok(FfnProjectionWeights { gate, up, down })
    }

    fn load_attention(
        &mut self,
        index: usize,
        kv_index: usize,
    ) -> Result<HybridMixer<B>, ModelLoadError> {
        let dimensions = self.dimensions;
        let query_width =
            checked_product(dimensions.attention_heads, dimensions.attention_head_dim)?;
        let kv_width =
            checked_product(dimensions.attention_kv_heads, dimensions.attention_head_dim)?;
        let query_gate = self.quant(
            &name(index, "attn_q"),
            checked_product(2, query_width)?,
            dimensions.hidden,
        )?;
        let key = self.quant(&name(index, "attn_k"), kv_width, dimensions.hidden)?;
        let value = self.quant(&name(index, "attn_v"), kv_width, dimensions.hidden)?;
        let query_norm = self.f32(&name(index, "attn_q_norm"), dimensions.attention_head_dim)?;
        let key_norm = self.f32(&name(index, "attn_k_norm"), dimensions.attention_head_dim)?;
        let output = self.quant(&name(index, "attn_output"), dimensions.hidden, query_width)?;
        Ok(HybridMixer::FullAttention {
            kv_index,
            query_gate,
            key,
            value,
            query_norm,
            key_norm,
            output,
        })
    }

    fn load_recurrent(
        &mut self,
        index: usize,
        state_index: usize,
    ) -> Result<HybridMixer<B>, ModelLoadError> {
        let dimensions = self.dimensions;
        let key_width = checked_product(
            dimensions.recurrent_key_heads,
            dimensions.recurrent_state_dim,
        )?;
        let qkv_width = checked_product(2, key_width)?
            .checked_add(dimensions.recurrent_inner)
            .ok_or(ModelLoadError::ByteAccounting)?;
        let RecurrentInputWeights {
            qkv,
            gate,
            convolution,
        } = self.load_recurrent_inputs(index, qkv_width)?;
        let RecurrentOutputWeights {
            alpha,
            beta,
            negative_exp_a,
            dt_bias,
            norm,
            output,
        } = self.load_recurrent_output(index)?;
        Ok(HybridMixer::Recurrent {
            state_index,
            qkv,
            gate,
            convolution,
            alpha,
            beta,
            negative_exp_a,
            dt_bias,
            norm,
            output,
        })
    }

    fn load_recurrent_inputs(
        &mut self,
        index: usize,
        qkv_width: usize,
    ) -> Result<RecurrentInputWeights<B>, ModelLoadError> {
        let dimensions = self.dimensions;
        let qkv = self.quant(&name(index, "attn_qkv"), qkv_width, dimensions.hidden)?;
        let gate = self.quant(
            &name(index, "attn_gate"),
            dimensions.recurrent_inner,
            dimensions.hidden,
        )?;
        let convolution = self.load_f32_matrix(
            &name(index, "ssm_conv1d"),
            dimensions.convolution_kernel,
            qkv_width,
        )?;
        Ok(RecurrentInputWeights {
            qkv,
            gate,
            convolution,
        })
    }

    fn load_recurrent_output(
        &mut self,
        index: usize,
    ) -> Result<RecurrentOutputWeights<B>, ModelLoadError> {
        let dimensions = self.dimensions;
        let heads = dimensions.recurrent_value_heads;
        let alpha = self.quant(&name(index, "ssm_alpha"), heads, dimensions.hidden)?;
        let beta = self.quant(&name(index, "ssm_beta"), heads, dimensions.hidden)?;
        let negative_exp_a = self.f32(&format!("blk.{index}.ssm_a"), heads)?;
        let dt_bias = self.f32(&format!("blk.{index}.ssm_dt.bias"), heads)?;
        let norm = self.f32(&name(index, "ssm_norm"), dimensions.recurrent_state_dim)?;
        let output = self.quant(
            &name(index, "ssm_out"),
            dimensions.hidden,
            dimensions.recurrent_inner,
        )?;
        Ok(RecurrentOutputWeights {
            alpha,
            beta,
            negative_exp_a,
            dt_bias,
            norm,
            output,
        })
    }

    fn load_f32_matrix(
        &mut self,
        tensor_name: &str,
        columns: usize,
        rows: usize,
    ) -> Result<B::Buffer, ModelLoadError> {
        let tensor = require_tensor(self.gguf, tensor_name)?;
        let layout = f32_matrix_layout(tensor, tensor_name, columns, rows)?;
        let staged = staged_tensor_data(self.gguf, tensor, self.staging)?;
        let buffer =
            self.backend
                .upload_with_host_staging(layout, staged.as_slice(), self.staging)?;
        mark_loaded(self.gguf, tensor, self.loaded)?;
        Ok(buffer)
    }
}

fn f32_matrix_layout(
    tensor: &TensorInfo,
    tensor_name: &str,
    columns: usize,
    rows: usize,
) -> Result<BufferLayout, ModelLoadError> {
    check_shape(
        tensor,
        &[
            host_u64(columns, "tensor columns")?,
            host_u64(rows, "tensor rows")?,
        ],
    )?;
    if tensor.dtype != GgmlType::F32 {
        return Err(ModelLoadError::TensorType {
            name: tensor_name.to_owned(),
            expected: "F32",
            actual: tensor.dtype,
        });
    }
    BufferLayout::f32(checked_product(columns, rows)?).map_err(Into::into)
}

fn checked_product(left: usize, right: usize) -> Result<usize, ModelLoadError> {
    left.checked_mul(right)
        .ok_or(ModelLoadError::ByteAccounting)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuBackend, CpuBuffer};

    fn tiny_gguf_bytes() -> Vec<u8> {
        include_str!("../../../research/oracle/fixtures/qwen35-four-layer-gguf.hex")
            .trim()
            .as_bytes()
            .chunks_exact(2)
            .map(|digits| u8::from_str_radix(std::str::from_utf8(digits).unwrap(), 16).unwrap())
            .collect()
    }

    fn with_tiny_gguf(action: impl FnOnce(&Gguf)) {
        let path = std::env::temp_dir().join(format!(
            "leone-hybrid-upload-{}-{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, tiny_gguf_bytes()).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        action(&gguf);
        drop(gguf);
        std::fs::remove_file(path).unwrap();
    }

    fn check_buffer(backend: &mut CpuBackend, gguf: &Gguf, name: &str, buffer: &CpuBuffer) {
        let snapshot = backend.download_buffer(buffer).unwrap();
        let tensor = gguf.tensor(name).unwrap();
        assert_eq!(snapshot.bytes(), gguf.tensor_data(name).unwrap());
        assert_eq!(
            u64::try_from(snapshot.bytes().len()).unwrap(),
            tensor.n_bytes
        );
    }

    fn check_weight(
        backend: &mut CpuBackend,
        gguf: &Gguf,
        name: &str,
        weight: &QuantWeight<CpuBackend>,
    ) {
        let tensor = gguf.tensor(name).unwrap();
        assert_eq!(u64::try_from(weight.shape.rows()).unwrap(), tensor.shape[1]);
        assert_eq!(
            u64::try_from(weight.shape.columns()).unwrap(),
            tensor.shape[0]
        );
        check_buffer(backend, gguf, name, &weight.buffer);
    }

    fn check_common(
        backend: &mut CpuBackend,
        gguf: &Gguf,
        index: usize,
        layer: &HybridLayer<CpuBackend>,
    ) {
        check_buffer(backend, gguf, &name(index, "attn_norm"), &layer.input_norm);
        check_buffer(
            backend,
            gguf,
            &name(index, "post_attention_norm"),
            &layer.post_norm,
        );
        check_weight(backend, gguf, &name(index, "ffn_gate"), &layer.ffn_gate);
        check_weight(backend, gguf, &name(index, "ffn_up"), &layer.ffn_up);
        check_weight(backend, gguf, &name(index, "ffn_down"), &layer.ffn_down);
    }

    fn check_mixer(
        backend: &mut CpuBackend,
        gguf: &Gguf,
        index: usize,
        mixer: &HybridMixer<CpuBackend>,
    ) {
        match mixer {
            HybridMixer::FullAttention {
                kv_index,
                query_gate,
                key,
                value,
                query_norm,
                key_norm,
                output,
            } => {
                assert_eq!(*kv_index, 0);
                check_weight(backend, gguf, &name(index, "attn_q"), query_gate);
                check_weight(backend, gguf, &name(index, "attn_k"), key);
                check_weight(backend, gguf, &name(index, "attn_v"), value);
                check_buffer(backend, gguf, &name(index, "attn_q_norm"), query_norm);
                check_buffer(backend, gguf, &name(index, "attn_k_norm"), key_norm);
                check_weight(backend, gguf, &name(index, "attn_output"), output);
            }
            HybridMixer::Recurrent {
                state_index,
                qkv,
                gate,
                convolution,
                alpha,
                beta,
                negative_exp_a,
                dt_bias,
                norm,
                output,
            } => {
                assert_eq!(*state_index, index);
                check_weight(backend, gguf, &name(index, "attn_qkv"), qkv);
                check_weight(backend, gguf, &name(index, "attn_gate"), gate);
                check_buffer(backend, gguf, &name(index, "ssm_conv1d"), convolution);
                check_weight(backend, gguf, &name(index, "ssm_alpha"), alpha);
                check_weight(backend, gguf, &name(index, "ssm_beta"), beta);
                check_buffer(backend, gguf, &format!("blk.{index}.ssm_a"), negative_exp_a);
                check_buffer(backend, gguf, &format!("blk.{index}.ssm_dt.bias"), dt_bias);
                check_buffer(backend, gguf, &name(index, "ssm_norm"), norm);
                check_weight(backend, gguf, &name(index, "ssm_out"), output);
            }
        }
    }

    #[test]
    fn all_checked_hybrid_layer_weights_upload_to_cpu_without_transforming_bytes() {
        with_tiny_gguf(|gguf| {
            let config = Qwen35Config::from_metadata(gguf.metadata()).unwrap();
            config.validate_tensors(gguf.tensors()).unwrap();
            let mut backend = CpuBackend::new();
            let staging = HostStaging::unlimited();
            let mut loaded = LoadedTensorSet::new(gguf.tensors().len(), &staging).unwrap();
            let layers = load_layers(&mut backend, gguf, &config, &mut loaded, &staging).unwrap();
            let embedding = load_quant(
                &mut backend,
                gguf,
                "token_embd.weight",
                32,
                32,
                &mut loaded,
                &staging,
            )
            .unwrap();
            let norm = load_f32(
                &mut backend,
                gguf,
                "output_norm.weight",
                32,
                &mut loaded,
                &staging,
            )
            .unwrap();
            let output = load_quant(
                &mut backend,
                gguf,
                "output.weight",
                32,
                32,
                &mut loaded,
                &staging,
            )
            .unwrap();
            super::super::validate_unexpected_tensors(gguf, &loaded, None).unwrap();
            assert_eq!(layers.len(), config.slots().len());
            check_weight(&mut backend, gguf, "token_embd.weight", &embedding);
            check_buffer(&mut backend, gguf, "output_norm.weight", &norm);
            check_weight(&mut backend, gguf, "output.weight", &output);
            for (index, layer) in layers.iter().enumerate() {
                check_common(&mut backend, gguf, index, layer);
                check_mixer(&mut backend, gguf, index, &layer.mixer);
            }
        });
    }
}
