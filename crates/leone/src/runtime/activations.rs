use super::*;

#[derive(Debug)]
pub(super) struct DenseLayerBuffers<T> {
    pub(super) hidden: T,
    pub(super) norm: T,
    pub(super) query: T,
    pub(super) key: T,
    pub(super) value: T,
    pub(super) query_norm: T,
    pub(super) key_norm: T,
    pub(super) attention: T,
    pub(super) residual: T,
    pub(super) gate: T,
    pub(super) up: T,
    pub(super) ffn: T,
}

impl<T> DenseLayerBuffers<T> {
    fn buffers(&self) -> [&T; 12] {
        [
            &self.hidden,
            &self.norm,
            &self.query,
            &self.key,
            &self.value,
            &self.query_norm,
            &self.key_norm,
            &self.attention,
            &self.residual,
            &self.gate,
            &self.up,
            &self.ffn,
        ]
    }
}

#[derive(Debug)]
pub(super) struct Activations<B: Backend> {
    pub(super) layer: DenseLayerBuffers<B::Buffer>,
    pub(super) logits: B::Buffer,
    pub(super) sampled: B::Buffer,
}

#[derive(Debug)]
pub(super) struct HibernatedActivations {
    pub(super) buffers: Vec<BufferSnapshot>,
}

impl HibernatedActivations {
    pub(super) const BUFFER_COUNT: usize = 14;

    pub(super) fn capture<B: Backend>(
        backend: &mut B,
        source: &Activations<B>,
    ) -> Result<Self, BackendError> {
        let sources = source.buffers();
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(sources.len())
            .map_err(|error| BackendError::operation("allocate activation snapshot", error))?;
        for buffer in sources {
            buffers.push(backend.download_buffer(buffer)?);
        }
        Ok(Self { buffers })
    }

    pub(super) fn restore<B: Backend>(
        &self,
        backend: &mut B,
    ) -> Result<Activations<B>, BackendError> {
        let mut buffers = self.buffers.iter();
        let restored = restore_activation_buffers(backend, &mut buffers)?;
        let activations = Activations::from_buffers(
            restored,
            "restore activations",
            "snapshot buffer is missing",
        )?;
        if buffers.next().is_some() {
            return Err(BackendError::operation(
                "restore activations",
                "snapshot has extra buffers",
            ));
        }
        Ok(activations)
    }
}

fn restore_activation_buffers<'a, B: Backend, I>(
    backend: &mut B,
    buffers: &mut I,
) -> Result<Vec<B::Buffer>, BackendError>
where
    I: Iterator<Item = &'a BufferSnapshot>,
{
    let mut restored = Vec::new();
    restored
        .try_reserve_exact(14)
        .map_err(|error| BackendError::operation("allocate restored activations", error))?;
    for _ in 0..14 {
        let source = buffers.next().ok_or_else(|| {
            BackendError::operation("restore activations", "snapshot buffer is missing")
        })?;
        restored.push(backend.restore_buffer_classified(source, MemoryClass::Activation)?);
    }
    Ok(restored)
}

struct ActivationAllocator<'a, B: Backend> {
    backend: &'a mut B,
    rows: usize,
    class: MemoryClass,
}

impl<'a, B: Backend> ActivationAllocator<'a, B> {
    fn new(backend: &'a mut B, rows: usize, class: MemoryClass) -> Self {
        Self {
            backend,
            rows,
            class,
        }
    }

    fn u32(&mut self) -> Result<B::Buffer, BackendError> {
        self.backend
            .allocate_classified(BufferLayout::u32(self.rows)?, self.class)
    }

    fn f32_rows(&mut self, columns: usize, field: &'static str) -> Result<B::Buffer, BackendError> {
        let elements = self
            .rows
            .checked_mul(columns)
            .ok_or(BackendError::SizeOverflow { field })?;
        self.f32_elements(elements)
    }

    fn f32_elements(&mut self, elements: usize) -> Result<B::Buffer, BackendError> {
        self.backend
            .allocate_classified(BufferLayout::f32(elements)?, self.class)
    }

    fn allocate_layer<T>(
        &mut self,
        config: &crate::ModelConfig,
        kv_columns: impl FnOnce() -> usize,
        field: impl Fn(&'static str) -> &'static str,
        finish: impl FnOnce(&mut Self) -> Result<T, BackendError>,
    ) -> Result<(DenseLayerBuffers<B::Buffer>, T), BackendError> {
        let hidden = self.f32_rows(config.n_embd, field("verifier hidden elements"))?;
        let norm = self.f32_rows(config.n_embd, field("verifier norm elements"))?;
        let [query, key, value, query_norm, key_norm] =
            self.allocate_attention_projections(config.n_embd, kv_columns, &field)?;
        let attention = self.f32_rows(config.n_embd, field("verifier attention elements"))?;
        let residual = self.f32_rows(config.n_embd, field("verifier residual elements"))?;
        let gate = self.f32_rows(config.n_ff, field("verifier gate elements"))?;
        let up = self.f32_rows(config.n_ff, field("verifier up elements"))?;
        let ffn = self.f32_rows(config.n_ff, field("verifier FFN elements"))?;
        // Keep allocation failure cleanup in reverse order, including the output buffers.
        let output = finish(self)?;
        Ok((
            DenseLayerBuffers {
                hidden,
                norm,
                query,
                key,
                value,
                query_norm,
                key_norm,
                attention,
                residual,
                gate,
                up,
                ffn,
            },
            output,
        ))
    }

    fn allocate_attention_projections(
        &mut self,
        query_columns: usize,
        kv_columns: impl FnOnce() -> usize,
        field: impl Fn(&'static str) -> &'static str,
    ) -> Result<[B::Buffer; 5], BackendError> {
        let query = self.f32_rows(query_columns, field("verifier query elements"))?;
        // Decode computes the KV width after allocating the query buffer.
        let kv_columns = kv_columns();
        Ok([
            query,
            self.f32_rows(kv_columns, field("verifier key elements"))?,
            self.f32_rows(kv_columns, field("verifier value elements"))?,
            self.f32_rows(query_columns, field("verifier query norm elements"))?,
            self.f32_rows(kv_columns, field("verifier key norm elements"))?,
        ])
    }
}

#[derive(Debug)]
pub(super) struct VerifyActivations<B: Backend> {
    pub(super) positions: usize,
    pub(super) tokens: B::Buffer,
    pub(super) layer: DenseLayerBuffers<B::Buffer>,
    pub(super) logits: B::Buffer,
    pub(super) input_tokens: Vec<u32>,
    pub(super) host_logits: Vec<f32>,
}

impl<B: Backend> VerifyActivations<B> {
    pub(super) fn new(
        backend: &mut B,
        config: &crate::ModelConfig,
        positions: usize,
    ) -> Result<Self, BackendError> {
        let kv_columns =
            config
                .n_head_kv
                .checked_mul(config.head_dim)
                .ok_or(BackendError::SizeOverflow {
                    field: "verifier projected KV elements",
                })?;
        let logit_elements =
            positions
                .checked_mul(config.vocab_size)
                .ok_or(BackendError::SizeOverflow {
                    field: "verifier logit elements",
                })?;
        let mut allocator =
            ActivationAllocator::new(backend, positions, MemoryClass::BackendScratch);
        let tokens = allocator.u32()?;
        let (layer, logits) = allocator.allocate_layer(
            config,
            || kv_columns,
            |field| field,
            |allocator| allocator.f32_elements(logit_elements),
        )?;
        Ok(Self {
            positions,
            tokens,
            layer,
            logits,
            input_tokens: Vec::with_capacity(positions),
            host_logits: vec![0.0; logit_elements],
        })
    }

    pub(super) fn retain_decode_graph_buffers(&self, backend: &mut B) -> Result<(), BackendError> {
        let mut buffers = [&self.logits; 14];
        buffers[0] = &self.tokens;
        buffers[1..13].copy_from_slice(&self.layer.buffers());
        backend.retain_decode_graph_buffers(&buffers)
    }
}

impl<B: Backend> Activations<B> {
    pub(super) fn new(backend: &mut B, config: &crate::ModelConfig) -> Result<Self, BackendError> {
        let mut allocator = ActivationAllocator::new(backend, 1, MemoryClass::Activation);
        let (layer, (logits, sampled)) = allocator.allocate_layer(
            config,
            || config.n_head_kv * config.head_dim,
            |field| field,
            |allocator| Ok((allocator.f32_elements(config.vocab_size)?, allocator.u32()?)),
        )?;
        Ok(Self {
            layer,
            logits,
            sampled,
        })
    }

    fn buffers(&self) -> [&B::Buffer; HibernatedActivations::BUFFER_COUNT] {
        let mut buffers = [&self.sampled; HibernatedActivations::BUFFER_COUNT];
        buffers[..12].copy_from_slice(&self.layer.buffers());
        buffers[12] = &self.logits;
        buffers
    }

    pub(super) fn retain_decode_graph_buffers(&self, backend: &mut B) -> Result<(), BackendError> {
        backend.retain_decode_graph_buffers(&self.buffers())
    }

    pub(super) fn fork(backend: &mut B, source: &Self) -> Result<Self, BackendError> {
        let cloned = source
            .buffers()
            .into_iter()
            .map(|buffer| backend.clone_buffer(buffer))
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_buffers(
            cloned,
            "fork activations",
            "activation buffer count differs",
        )
    }

    fn from_buffers(
        buffers: Vec<B::Buffer>,
        operation: &'static str,
        count_error: &'static str,
    ) -> Result<Self, BackendError> {
        let [hidden, norm, query, key, value, query_norm, key_norm, attention, residual, gate, up, ffn, logits, sampled] =
            buffers
                .try_into()
                .map_err(|_| BackendError::operation(operation, count_error))?;
        Ok(Self {
            layer: DenseLayerBuffers {
                hidden,
                norm,
                query,
                key,
                value,
                query_norm,
                key_norm,
                attention,
                residual,
                gate,
                up,
                ffn,
            },
            logits,
            sampled,
        })
    }

    pub(super) fn bytes(config: &crate::ModelConfig) -> Result<u64, RuntimeError> {
        planned_dense_activation_bytes(config).map_err(Into::into)
    }
}

pub(crate) fn planned_dense_activation_bytes(
    config: &crate::ModelConfig,
) -> Result<u64, BackendError> {
    let bytes = dense_activation_elements(config)?
        .checked_mul(4)
        .and_then(|value| value.checked_add(4))
        .ok_or(BackendError::SizeOverflow {
            field: "dense activation bytes",
        })?;
    u64::try_from(bytes).map_err(|_| BackendError::SizeOverflow {
        field: "dense activation bytes",
    })
}

fn dense_activation_elements(config: &crate::ModelConfig) -> Result<usize, BackendError> {
    let kv_columns =
        config
            .n_head_kv
            .checked_mul(config.head_dim)
            .ok_or(BackendError::SizeOverflow {
                field: "dense KV activation columns",
            })?;
    config
        .n_embd
        .checked_mul(6)
        .and_then(|value| value.checked_add(kv_columns.checked_mul(3)?))
        .and_then(|value| value.checked_add(config.n_ff.checked_mul(3)?))
        .and_then(|value| value.checked_add(config.vocab_size))
        .ok_or(BackendError::SizeOverflow {
            field: "dense activation elements",
        })
}

#[derive(Debug)]
pub(super) struct PrefillActivations<B: Backend> {
    pub(super) tokens: B::Buffer,
    pub(super) layer: DenseLayerBuffers<B::Buffer>,
}

#[derive(Debug)]
pub(super) struct PrefillEvalActivations<B: Backend> {
    pub(super) forward: PrefillActivations<B>,
    pub(super) logits: B::Buffer,
    pub(super) host_logits: Vec<f32>,
}

impl<B: Backend> PrefillEvalActivations<B> {
    pub(super) fn new(
        backend: &mut B,
        config: &crate::ModelConfig,
        tokens: usize,
    ) -> Result<Self, BackendError> {
        let elements = tokens
            .checked_mul(config.vocab_size)
            .ok_or(BackendError::SizeOverflow {
                field: "prefill evaluation logits",
            })?;
        Ok(Self {
            forward: PrefillActivations::new(backend, config, tokens)?,
            logits: backend
                .allocate_classified(BufferLayout::f32(elements)?, MemoryClass::PrefillScratch)?,
            host_logits: vec![0.0; elements],
        })
    }
}

impl<B: Backend> PrefillActivations<B> {
    pub(super) fn new(
        backend: &mut B,
        config: &crate::ModelConfig,
        tokens: usize,
    ) -> Result<Self, BackendError> {
        let kv_columns =
            config
                .n_head_kv
                .checked_mul(config.head_dim)
                .ok_or(BackendError::SizeOverflow {
                    field: "prefill projected KV elements",
                })?;
        let mut allocator = ActivationAllocator::new(backend, tokens, MemoryClass::PrefillScratch);
        let tokens = allocator.u32()?;
        let (layer, ()) = allocator.allocate_layer(
            config,
            || kv_columns,
            |_| "prefill activation elements",
            |_| Ok(()),
        )?;
        Ok(Self { tokens, layer })
    }

    pub(super) fn bytes(config: &crate::ModelConfig, tokens: usize) -> Result<u64, RuntimeError> {
        let row_elements = Self::row_elements(config)?;
        let dense_bytes = tokens
            .checked_mul(row_elements)
            .and_then(|value| value.checked_mul(4))
            .ok_or(RuntimeError::SizeOverflow)?;
        let token_bytes = tokens.checked_mul(4).ok_or(RuntimeError::SizeOverflow)?;
        u64::try_from(
            dense_bytes
                .checked_add(token_bytes)
                .ok_or(RuntimeError::SizeOverflow)?,
        )
        .map_err(|_| RuntimeError::SizeOverflow)
    }

    fn row_elements(config: &crate::ModelConfig) -> Result<usize, RuntimeError> {
        let kv_columns = config
            .n_head_kv
            .checked_mul(config.head_dim)
            .ok_or(RuntimeError::SizeOverflow)?;
        config
            .n_embd
            .checked_mul(6)
            .and_then(|value| value.checked_add(kv_columns.checked_mul(3)?))
            .and_then(|value| value.checked_add(config.n_ff.checked_mul(3)?))
            .ok_or(RuntimeError::SizeOverflow)
    }
}
