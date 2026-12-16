//! Admits all engine activation buffers before row execution.
use super::projections::Projections;
use super::*;
use crate::backend::{exact_len, hybrid_readback_words, SampleRow};
use crate::{BufferSnapshot, HostStaging, MemoryAllocation, PrefillPlan, PrefillWorkspace};

/// Activation storage for a row capacity and logit mode.
///
/// A single readback holds the active selection words followed by optional
/// digests. Argmax writes one word per row. Sampling writes a token and status.
/// Each digest occupies eight words. Backend fallbacks may need additional reads.
#[derive(Debug)]
pub(crate) struct RowWorkspace<B: Backend> {
    pub(super) plan: RowWorkspacePlan,
    prefill: Option<(PrefillWorkspace, NonZeroUsize, PrefillPlan)>,
    pub(super) shape: HybridPlan,
    pub(super) projections: Projections<B>,
    pub(super) token: B::Buffer,
    pub(super) token_host: Vec<u32>,
    pub(super) logits: B::Buffer,
    readback: B::Buffer,
    readback_host: Vec<u32>,
    _readback_host_allocation: MemoryAllocation,
    staging: HostStaging,
    zero: B::Buffer,
    pub(super) kv_groups: KvGroups<B>,
    pub(super) a: ActivationBuffers<B>,
    shared_tokens: usize,
}

/// Selects tokens by argmax or by each row's sampler and supplied uniform.
#[derive(Clone, Copy)]
pub(crate) enum RowSelection<'a> {
    Argmax,
    Sample(&'a [SampleRow<'a>]),
}

impl RowSelection<'_> {
    /// Returns the number of words written before the optional digests.
    fn write<B: Backend>(
        self,
        backend: &mut B,
        logits: Rows<'_, B::Buffer>,
        output: &mut B::Buffer,
    ) -> Result<usize, BackendError> {
        match self {
            Self::Argmax => {
                backend.argmax_rows(logits, output, 0)?;
                Ok(logits.rows())
            }
            Self::Sample(policies) => {
                crate::backend::fallback::validate_sample_rows(logits, policies, 0)?;
                backend.sample_rows(logits, policies, output, 0)?;
                Ok(2 * logits.rows())
            }
        }
    }
}

/// Selection words and row-major digests of the same raw logits.
/// The digest slice is empty when digests are disabled.
pub(crate) struct SelectionStep<'a> {
    pub(crate) words: &'a [u32],
    pub(crate) digests: &'a [[u32; 8]],
}

/// Retains logits for the next selection after a session resumes.
#[derive(Debug)]
pub(crate) struct RowWorkspaceSnapshot {
    logits: BufferSnapshot,
    capacity: NonZeroUsize,
    logits_mode: LogitRows,
}

impl RowWorkspaceSnapshot {
    pub(crate) fn restore_metadata_bytes<B: Backend>(&self) -> Result<u64, BackendError> {
        RowWorkspace::<B>::metadata_bytes(self.capacity)
    }

    pub(crate) fn payload_bytes(&self) -> Result<u64, BackendError> {
        u64::try_from(self.logits.bytes().len()).map_err(|_| BackendError::SizeOverflow {
            field: "hybrid snapshot bytes",
        })
    }
}

impl<B: Backend> RowWorkspace<B> {
    pub(crate) fn metadata_bytes(rows: NonZeroUsize) -> Result<u64, BackendError> {
        readback_host_bytes(hybrid_readback_words(rows.get())?)?
            .checked_add(size_of::<Self>() as u64)
            .ok_or(BackendError::SizeOverflow {
                field: "hybrid workspace metadata bytes",
            })
    }

    /// Prepares backend scratch and allocates every engine activation buffer.
    pub(crate) fn new(
        backend: &mut B,
        weights: &ModelWeights<B>,
        staging: &HostStaging,
        rows: NonZeroUsize,
        logits: LogitRows,
    ) -> Result<Self, HybridStateError> {
        let (config, layers) = weights
            .hybrid_layers()
            .ok_or(HybridStateError::StateLayout)?;
        let shape = HybridPlan::new(config.descriptor())?;
        let plan = RowWorkspacePlan {
            rows,
            logits,
            vocabulary: weights.token_embedding.shape.rows(),
            hidden: shape.hidden.columns(),
            recurrent: shape.recurrent,
            attention: shape.attention,
        };
        backend.prepare_row_workspace(plan)?;
        let projections = Projections::new(backend, weights, layers, shape, rows.get())?;
        Ok(Self::allocate(backend, staging, plan, shape, projections)?)
    }

    /// Admits one fixed-capacity prefill workspace with last-row logits.
    pub(crate) fn new_prefill(
        backend: &mut B,
        weights: &ModelWeights<B>,
        staging: &HostStaging,
        rows: NonZeroUsize,
        context_tokens: usize,
    ) -> Result<Self, HybridStateError> {
        Self::new_prefill_with_logits(
            backend,
            weights,
            staging,
            rows,
            context_tokens,
            LogitRows::Last,
        )
    }

    /// Admits one fixed-capacity prefill workspace with the requested logit rows.
    pub(crate) fn new_prefill_with_logits(
        backend: &mut B,
        weights: &ModelWeights<B>,
        staging: &HostStaging,
        rows: NonZeroUsize,
        context_tokens: usize,
        logits: LogitRows,
    ) -> Result<Self, HybridStateError> {
        Self::new_prefill_with_logits_plan_rows(
            backend,
            weights,
            staging,
            rows,
            rows,
            context_tokens,
            logits,
        )
    }

    /// Admits a row workspace whose prefill scratch has a larger fixed plan.
    pub(crate) fn new_prefill_with_logits_plan_rows(
        backend: &mut B,
        weights: &ModelWeights<B>,
        staging: &HostStaging,
        rows: NonZeroUsize,
        plan_rows: NonZeroUsize,
        context_tokens: usize,
        logits: LogitRows,
    ) -> Result<Self, HybridStateError> {
        let plan = Self::prefill_plan(weights, plan_rows, context_tokens)?;
        let mut work = Self::new(backend, weights, staging, rows, logits)?;
        work.prefill = Some((backend.prepare_prefill(plan)?, rows, plan));
        Ok(work)
    }

    /// Returns the prefill plan that [`Self::new_prefill`] prepares for `rows` and `context_tokens`.
    pub(crate) fn prefill_plan(
        weights: &ModelWeights<B>,
        rows: NonZeroUsize,
        context_tokens: usize,
    ) -> Result<PrefillPlan, HybridStateError> {
        let (config, layers) = weights
            .hybrid_layers()
            .ok_or(HybridStateError::StateLayout)?;
        let shape = HybridPlan::new(config.descriptor())?;
        prefill_plan(shape, layers, rows, context_tokens).map_err(Into::into)
    }

    pub(super) fn select_prefill(&mut self, backend: &mut B) -> Result<(), BackendError> {
        let (workspace, _, plan) = self.prefill.as_mut().ok_or_else(|| {
            BackendError::operation(
                "select prefill plan",
                "workspace was not admitted for prefill",
            )
        })?;
        *workspace = backend.prepare_prefill(*plan)?;
        Ok(())
    }

    pub(crate) const fn capacity(&self) -> NonZeroUsize {
        self.plan.rows
    }

    pub(crate) fn prefill_workspace(&self) -> Option<PrefillWorkspace> {
        self.prefill.map(|(workspace, _, _)| workspace)
    }

    pub(crate) fn prefill_chunk_rows(&self) -> Option<NonZeroUsize> {
        self.prefill.map(|(_, rows, _)| rows)
    }

    pub(crate) fn set_prefill_chunk_rows(
        &mut self,
        rows: NonZeroUsize,
    ) -> Result<(), BackendError> {
        if rows > self.capacity() {
            return Err(BackendError::RowOutOfBounds {
                row: rows.get() - 1,
                rows: self.capacity().get(),
            });
        }
        let (_, current, _) = self.prefill.as_mut().ok_or_else(|| {
            BackendError::operation(
                "set prefill chunk rows",
                "workspace was not admitted for prefill",
            )
        })?;
        *current = rows;
        Ok(())
    }

    fn allocate(
        backend: &mut B,
        staging: &HostStaging,
        plan: RowWorkspacePlan,
        shape: HybridPlan,
        projections: Projections<B>,
    ) -> Result<Self, BackendError> {
        let rows = plan.rows.get();
        let (readback, readback_host, allocation) = allocate_readback(backend, staging, rows)?;
        Ok(Self {
            plan,
            prefill: None,
            shape,
            projections,
            kv_groups: kv_groups(backend, shape, rows)?,
            a: ActivationBuffers::new(backend, shape, rows)?,
            token: allocate_u32(backend, rows)?,
            token_host: zero_host(rows)?,
            logits: allocate(backend, plan.logit_rows(), plan.vocabulary)?,
            zero: zero_buffer(backend, rows, maximum_width(shape)?)?,
            readback,
            readback_host,
            _readback_host_allocation: allocation,
            staging: staging.clone(),
            shared_tokens: 0,
        })
    }

    pub(super) fn reset_inactive(
        &mut self,
        backend: &mut B,
        active: usize,
    ) -> Result<(), BackendError> {
        let count = self.plan.rows.get() - active;
        if count == 0 {
            return Ok(());
        }
        let hidden = self.plan.hidden;
        let ffn = self.shape.feed_forward;
        let packed = self.shape.heads.packed_qkv_elements();
        let value = self.shape.recurrent.delta().value_elements();
        let heads = self.shape.recurrent.delta().value_heads();
        let query = self.shape.attention.query_elements()?;
        let key = self.shape.attention.projected_kv_elements()?;
        // A workspace reused after failure may retain non-finite values outside the active rows.
        for (buffer, width) in [
            (&mut self.a.hidden, hidden),
            (&mut self.a.next_hidden, hidden),
            (&mut self.a.norm, hidden),
            (&mut self.a.post_attention, hidden),
            (&mut self.a.ffn_gate, ffn),
            (&mut self.a.ffn_up, ffn),
            (&mut self.a.ffn, ffn),
            (&mut self.a.qkv, packed),
            (&mut self.a.rec_gate, value),
            (&mut self.a.alpha, heads),
            (&mut self.a.beta, heads),
            (&mut self.a.recurrent, value),
            (&mut self.a.rec_gated, value),
            (&mut self.a.query_gate, query * 2),
            (&mut self.a.query, query),
            (&mut self.a.att_gate, query),
            (&mut self.a.query_rotary, query),
            (&mut self.a.key, key),
            (&mut self.a.key_rotary, key),
            (&mut self.a.value, key),
            (&mut self.a.attended, query),
            (&mut self.a.att_gated, query),
        ] {
            copy_rows(backend, &self.zero, buffer, count, width, 0, active)?;
        }
        Ok(())
    }

    pub(crate) const fn plan(&self) -> RowWorkspacePlan {
        self.plan
    }

    /// Shared KV prefix length for the current decode step.
    pub(crate) const fn shared_tokens(&self) -> usize {
        self.shared_tokens
    }

    pub(super) fn set_shared_tokens(&mut self, tokens: usize) {
        self.shared_tokens = tokens;
    }
    pub(crate) fn logits(&self, rows: usize) -> Result<Rows<'_, B::Buffer>, BackendError> {
        active_logits(&self.logits, self.plan, rows)
    }
    pub(crate) fn logit_buffer(&self) -> &B::Buffer {
        &self.logits
    }
    pub(crate) fn retain_logit_row(
        &mut self,
        backend: &mut B,
        source: Rows<'_, B::Buffer>,
        row: usize,
    ) -> Result<(), BackendError> {
        if self.plan.logit_rows() != 1
            || source.width() != self.plan.vocabulary
            || row >= source.rows()
        {
            return Err(BackendError::operation(
                "retain hybrid logits",
                "row layout differs",
            ));
        }
        backend.copy_f32_row(source.buffer(), row, source.width(), &mut self.logits)
    }

    /// Copies one vocabulary-width source row into the destination logit row.
    ///
    /// The source must contain one row with matching vocabulary width, and the
    /// destination must be below `plan.logit_rows()`. Invalid layouts do not write.
    /// The destination starts at `row * vocabulary`.
    ///
    /// Use [`Self::selection_step`] to select from the gathered rows.
    pub(crate) fn write_logit_row(
        &mut self,
        backend: &mut B,
        source: Rows<'_, B::Buffer>,
        row: usize,
    ) -> Result<(), BackendError> {
        if source.rows() != 1
            || source.width() != self.plan.vocabulary
            || row >= self.plan.logit_rows()
        {
            return Err(BackendError::operation(
                "write hybrid logit row",
                "row layout differs",
            ));
        }
        backend.write_f32_row(source.buffer(), &mut self.logits, row, source.width())
    }

    /// Selects tokens and reads the current step in one `read_u32_at` call.
    ///
    /// Sampling requires one device-eligible sampler and uniform per active row.
    /// The backend leaves logits unchanged. Enabled digests hash each raw row
    /// with `sha256-tree-4k-1`. A failed read returns neither tokens nor digests.
    pub(crate) fn selection_step(
        &mut self,
        backend: &mut B,
        rows: usize,
        selection: RowSelection<'_>,
        digests: bool,
    ) -> Result<SelectionStep<'_>, BackendError> {
        let logits = active_logits(&self.logits, self.plan, rows)?;
        let count = selection.write(backend, logits, &mut self.readback)?;
        let digest_rows = if digests {
            backend.logit_digest_rows(logits, &mut self.readback, count)?;
            rows
        } else {
            0
        };
        let host = &mut self.readback_host[..count + 8 * digest_rows];
        backend.read_u32_at(&self.readback, 0, host)?;
        let (words, digest_words) = host.split_at(count);
        let digests = readback_digest_rows(digest_words, digest_rows)?;
        Ok(SelectionStep { words, digests })
    }

    pub(crate) fn device_bytes(&self) -> Result<u64, BackendError> {
        activation_bytes(
            self.shape,
            self.plan.vocabulary,
            self.plan.rows,
            self.plan.logits,
        )
    }
    pub(crate) fn snapshot_payload_bytes(&self) -> Result<u64, BackendError> {
        Ok(BufferLayout::f32(self.plan.logit_rows() * self.plan.vocabulary)?.bytes() as u64)
    }
    pub(crate) fn snapshot(&self, backend: &mut B) -> Result<RowWorkspaceSnapshot, BackendError> {
        Ok(RowWorkspaceSnapshot {
            logits: backend.download_buffer(&self.logits)?,
            capacity: self.plan.rows,
            logits_mode: self.plan.logits,
        })
    }
    pub(crate) fn from_snapshot(
        backend: &mut B,
        weights: &ModelWeights<B>,
        staging: &HostStaging,
        snapshot: &RowWorkspaceSnapshot,
    ) -> Result<Self, HybridStateError> {
        let mut work = Self::new(
            backend,
            weights,
            staging,
            snapshot.capacity,
            snapshot.logits_mode,
        )?;
        if snapshot.logits.layout()
            != BufferLayout::f32(work.plan.logit_rows() * work.plan.vocabulary)?
        {
            return Err(HybridStateError::StateLayout);
        }
        work.logits =
            backend.restore_buffer_classified(&snapshot.logits, MemoryClass::Activation)?;
        Ok(work)
    }

    pub(crate) fn fork(&self, backend: &mut B) -> Result<Self, BackendError> {
        let context = backend.allocation_context()?.clone();
        let mut staging = self.staging.clone();
        *staging.allocation_context() = context;
        backend.prepare_row_workspace(self.plan)?;
        let projections = self
            .projections
            .fork(backend, self.shape, self.plan.rows.get())?;
        let mut work = Self::allocate(backend, &staging, self.plan, self.shape, projections)?;
        backend.write_f32_row(
            &self.logits,
            &mut work.logits,
            0,
            self.plan.logit_rows() * self.plan.vocabulary,
        )?;
        Ok(work)
    }
}

fn readback_digest_rows(words: &[u32], rows: usize) -> Result<&[[u32; 8]], BackendError> {
    let (digests, remainder) = words.as_chunks::<8>();
    exact_len("hybrid digest word remainder", 0, remainder.len())?;
    exact_len("hybrid digest rows", rows, digests.len())?;
    Ok(digests)
}

fn active_logits<T>(
    logits: &T,
    plan: RowWorkspacePlan,
    rows: usize,
) -> Result<Rows<'_, T>, BackendError> {
    if rows > plan.logit_rows() {
        return Err(BackendError::RowOutOfBounds {
            row: rows - 1,
            rows: plan.logit_rows(),
        });
    }
    Rows::new(logits, rows, plan.vocabulary)
}

pub(in crate::model::hybrid_forward) fn activation_bytes(
    shape: HybridPlan,
    vocabulary: usize,
    rows: NonZeroUsize,
    logits: LogitRows,
) -> Result<u64, BackendError> {
    let widths = activation_widths(shape)?;
    let activation = widths
        .into_iter()
        .try_fold(0u64, |sum, width| add_buffer(sum, rows.get(), width))?;
    let logit_rows = match logits {
        LogitRows::All => rows.get(),
        LogitRows::Last => 1,
    };
    let activation = add_buffer(activation, logit_rows, vocabulary)?;
    let activation = add_readback_bytes(activation, rows.get())?;
    let activation = add_buffer(activation, rows.get(), maximum_width(shape)?)?;
    projection_bytes(shape, vocabulary, rows, activation)
}

type ReadbackStorage<B> = (<B as Backend>::Buffer, Vec<u32>, MemoryAllocation);

fn allocate_readback<B: Backend>(
    backend: &mut B,
    staging: &HostStaging,
    rows: usize,
) -> Result<ReadbackStorage<B>, BackendError> {
    let words = hybrid_readback_words(rows)?;
    let (host, allocation) = allocate_readback_host(staging, words)?;
    let mut buffer = allocate_u32(backend, words)?;
    backend.write_u32(&mut buffer, &host)?;
    Ok((buffer, host, allocation))
}

fn allocate_readback_host(
    staging: &HostStaging,
    words: usize,
) -> Result<(Vec<u32>, MemoryAllocation), BackendError> {
    let reservation = staging.reserve(readback_host_bytes(words)?)?;
    let host = zero_host(words)?;
    let bytes = readback_host_bytes(host.capacity())?;
    let reservation = if bytes == reservation.bytes() {
        reservation
    } else {
        drop(reservation);
        staging.reserve(bytes)?
    };
    Ok((host, reservation.commit()?))
}

fn readback_host_bytes(words: usize) -> Result<u64, BackendError> {
    words
        .checked_mul(size_of::<u32>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(BackendError::SizeOverflow {
            field: "hybrid readback host bytes",
        })
}

fn add_readback_bytes(total: u64, rows: usize) -> Result<u64, BackendError> {
    let total = add_buffer(total, 1, rows)?;
    add_buffer(total, 1, hybrid_readback_words(rows)?)
}

fn projection_bytes(
    shape: HybridPlan,
    vocabulary: usize,
    rows: NonZeroUsize,
    mut total: u64,
) -> Result<u64, BackendError> {
    let hidden = shape.hidden.columns();
    let value = shape.recurrent.delta().value_elements();
    let query = shape.attention.query_elements()?;
    let key = shape.attention.projected_kv_elements()?;
    let dimensions = [
        (hidden, shape.heads.packed_qkv_elements()),
        (hidden, value),
        (hidden, shape.recurrent.delta().value_heads()),
        (value, hidden),
        (hidden, 2 * query),
        (hidden, key),
        (query, hidden),
        (hidden, shape.feed_forward),
        (shape.feed_forward, hidden),
        (hidden, vocabulary),
    ];
    let groups = rows.get().min(8);
    let group_rows = groups * (groups + 1) / 2;
    for (index, &(input, output)) in dimensions.iter().enumerate() {
        if !dimensions[..index].contains(&(input, output)) {
            total = add_buffer(total, group_rows, input)?;
            total = add_buffer(total, group_rows, output)?;
            total = add_buffer(total, group_rows, output)?;
        }
    }
    total = add_buffer(total, group_rows, 2 * key)?;
    add_buffer(total, group_rows, 3 * shape.feed_forward)
}

fn add_buffer(total: u64, rows: usize, width: usize) -> Result<u64, BackendError> {
    let elements = rows.checked_mul(width).ok_or(BackendError::SizeOverflow {
        field: "hybrid activation elements",
    })?;
    total
        .checked_add(BufferLayout::f32(elements)?.bytes() as u64)
        .ok_or(BackendError::SizeOverflow {
            field: "hybrid activation bytes",
        })
}

fn maximum_width(shape: HybridPlan) -> Result<usize, BackendError> {
    Ok([
        shape.hidden.columns(),
        shape.feed_forward,
        shape.heads.packed_qkv_elements(),
        shape.recurrent.delta().value_elements(),
        shape.recurrent.delta().value_heads(),
        shape.attention.query_elements()? * 2,
        shape.attention.projected_kv_elements()?,
    ]
    .into_iter()
    .max()
    .unwrap())
}

fn zero_buffer<B: Backend>(
    backend: &mut B,
    rows: usize,
    width: usize,
) -> Result<B::Buffer, BackendError> {
    let elements = rows.checked_mul(width).ok_or(BackendError::SizeOverflow {
        field: "hybrid zero buffer",
    })?;
    let layout = BufferLayout::f32(elements)?;
    backend.restore_buffer_classified(
        &BufferSnapshot::new(layout, zero_host(layout.bytes())?)?,
        MemoryClass::Activation,
    )
}

#[derive(Debug)]
pub(super) struct ActivationBuffers<B: Backend> {
    pub(super) hidden: B::Buffer,
    pub(super) next_hidden: B::Buffer,
    pub(super) norm: B::Buffer,
    pub(super) post_attention: B::Buffer,
    pub(super) ffn_gate: B::Buffer,
    pub(super) ffn_up: B::Buffer,
    pub(super) ffn: B::Buffer,
    pub(super) qkv: B::Buffer,
    pub(super) rec_gate: B::Buffer,
    pub(super) alpha: B::Buffer,
    pub(super) beta: B::Buffer,
    pub(super) recurrent: B::Buffer,
    pub(super) rec_gated: B::Buffer,
    pub(super) query_gate: B::Buffer,
    pub(super) query: B::Buffer,
    pub(super) att_gate: B::Buffer,
    pub(super) query_rotary: B::Buffer,
    pub(super) key: B::Buffer,
    pub(super) key_rotary: B::Buffer,
    pub(super) value: B::Buffer,
    pub(super) attended: B::Buffer,
    pub(super) att_gated: B::Buffer,
}
impl<B: Backend> ActivationBuffers<B> {
    fn new(backend: &mut B, shape: HybridPlan, rows: usize) -> Result<Self, BackendError> {
        let hidden = shape.hidden.columns();
        let ffn = shape.feed_forward;
        let packed = shape.heads.packed_qkv_elements();
        let value = shape.recurrent.delta().value_elements();
        let heads = shape.recurrent.delta().value_heads();
        let query = shape.attention.query_elements()?;
        let key = shape.attention.projected_kv_elements()?;
        let [hidden, next_hidden, norm, post_attention] =
            allocate_buffers(backend, rows, [hidden; 4])?;
        let [ffn_gate, ffn_up, ffn] = allocate_buffers(backend, rows, [ffn; 3])?;
        let [qkv, rec_gate, alpha, beta, recurrent, rec_gated] =
            allocate_buffers(backend, rows, [packed, value, heads, heads, value, value])?;
        let [query_gate, query, att_gate, query_rotary, key, key_rotary, value, attended, att_gated] =
            allocate_buffers(
                backend,
                rows,
                [2 * query, query, query, query, key, key, key, query, query],
            )?;
        Ok(Self {
            hidden,
            next_hidden,
            norm,
            post_attention,
            ffn_gate,
            ffn_up,
            ffn,
            qkv,
            rec_gate,
            alpha,
            beta,
            recurrent,
            rec_gated,
            query_gate,
            query,
            att_gate,
            query_rotary,
            key,
            key_rotary,
            value,
            attended,
            att_gated,
        })
    }
}

fn allocate_buffers<B: Backend, const N: usize>(
    backend: &mut B,
    rows: usize,
    widths: [usize; N],
) -> Result<[B::Buffer; N], BackendError> {
    let buffers: Vec<_> = widths
        .into_iter()
        .map(|width| allocate(backend, rows, width))
        .collect::<Result<_, _>>()?;
    buffers
        .try_into()
        .map_err(|_| BackendError::operation("allocate hybrid activations", "buffer count differs"))
}

fn kv_groups<B: Backend>(
    backend: &mut B,
    shape: HybridPlan,
    rows: usize,
) -> Result<KvGroups<B>, BackendError> {
    let key = shape.attention.projected_kv_elements()?;
    let mut groups = Vec::new();
    for count in 1..=rows.min(8) {
        groups.push((
            allocate(backend, count, key)?,
            allocate(backend, count, key)?,
        ));
    }
    Ok(groups)
}

fn activation_widths(shape: HybridPlan) -> Result<[usize; 22], BackendError> {
    let hidden = shape.hidden.columns();
    let ffn = shape.feed_forward;
    let packed = shape.heads.packed_qkv_elements();
    let value = shape.recurrent.delta().value_elements();
    let heads = shape.recurrent.delta().value_heads();
    let query = shape.attention.query_elements()?;
    let key = shape.attention.projected_kv_elements()?;
    Ok([
        hidden,
        hidden,
        hidden,
        hidden,
        ffn,
        ffn,
        ffn,
        packed,
        value,
        heads,
        heads,
        value,
        value,
        query * 2,
        query,
        query,
        query,
        key,
        key,
        key,
        query,
        query,
    ])
}

type KvGroups<B> = Vec<(<B as Backend>::Buffer, <B as Backend>::Buffer)>;

fn zero_host<T: Default + Clone>(elements: usize) -> Result<Vec<T>, BackendError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|error| BackendError::operation("allocate hybrid host staging", error))?;
    values.resize(elements, T::default());
    Ok(values)
}

fn allocate_u32<B: Backend>(backend: &mut B, elements: usize) -> Result<B::Buffer, BackendError> {
    backend.allocate_classified(BufferLayout::u32(elements)?, MemoryClass::Activation)
}

fn prefill_plan<B: Backend>(
    shape: HybridPlan,
    layers: &[HybridLayer<B>],
    rows: NonZeroUsize,
    context_tokens: usize,
) -> Result<PrefillPlan, BackendError> {
    if context_tokens > shape.attention.max_context() {
        return Err(BackendError::PositionOutOfBounds {
            position: context_tokens - 1,
            max_context: shape.attention.max_context(),
        });
    }
    let hidden = shape.hidden.columns();
    let mut max_columns = hidden;
    let mut max_rows = hidden;
    for matrix in super::projections::layer_matrix_shapes(layers) {
        max_columns = max_columns.max(matrix.columns());
        let elements =
            matrix
                .rows()
                .checked_mul(matrix.columns())
                .ok_or(BackendError::SizeOverflow {
                    field: "prefill matrix elements",
                })?;
        max_rows = max_rows.max(matrix.rows()).max(elements.div_ceil(hidden));
    }
    PrefillPlan::new(
        rows.get(),
        context_tokens,
        shape.attention.n_head(),
        shape.attention.n_head_kv(),
        shape.attention.head_dim(),
        hidden,
        max_columns,
        max_rows,
    )
}

#[cfg(test)]
#[path = "workspace_tests.rs"]
mod tests;
