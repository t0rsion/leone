//! Runs recurrent and attention state updates for active rows.
use super::*;
use crate::backend::{
    DecodeRow, DecodeRows, KvAppendRow, KvAppendRows, QueryGateShape, RecurrentRowInputs,
    RecurrentRows, RowPositions, RowsMut,
};
use crate::model::{hybrid::HybridMixer, HybridLayerSlot};
use crate::{KvReadView, Position};

#[allow(clippy::too_many_arguments)]
pub(super) fn run<B: Backend>(
    backend: &mut B,
    mixer: &HybridMixer<B>,
    slot: HybridLayerSlot,
    plan: &mut RowPlan<'_, '_, B>,
    ranges: &[KvAppendRange],
    work: &mut RowWorkspace<B>,
    rows: usize,
) -> Result<(), HybridStateError> {
    match (mixer, slot) {
        (
            HybridMixer::Recurrent { state_index, .. },
            HybridLayerSlot::Recurrent {
                state_index: mapped,
            },
        ) if *state_index == mapped => recurrent(backend, mixer, mapped, plan, work, rows),
        (
            HybridMixer::FullAttention { kv_index, .. },
            HybridLayerSlot::FullAttention { kv_index: mapped },
        ) if *kv_index == mapped => attention(backend, mixer, mapped, plan, ranges, work, rows),
        _ => Err(HybridStateError::StateLayout),
    }
}

fn recurrent<B: Backend>(
    backend: &mut B,
    mixer: &HybridMixer<B>,
    layer: usize,
    plan: &mut RowPlan<'_, '_, B>,
    work: &mut RowWorkspace<B>,
    rows: usize,
) -> Result<(), HybridStateError> {
    project_recurrent(backend, mixer, work, rows)?;
    scan_recurrent(backend, mixer, layer, plan, work, rows)?;
    let HybridMixer::Recurrent { norm, output, .. } = mixer else {
        return Err(HybridStateError::StateLayout);
    };
    let delta = work.shape.recurrent.delta();
    backend.gated_rms_norm(
        &work.a.recurrent,
        &work.a.rec_gate,
        norm,
        &mut work.a.rec_gated,
        VectorShape::new(
            work.plan.rows.get() * delta.value_heads(),
            delta.value_dim(),
        )?,
        work.shape.epsilon,
    )?;
    work.projections.residual(
        backend,
        output,
        &work.a.rec_gated,
        &work.a.hidden,
        &mut work.a.post_attention,
        &mut work.a.norm,
        rows,
        false,
    )?;
    Ok(())
}

fn project_recurrent<B: Backend>(
    backend: &mut B,
    mixer: &HybridMixer<B>,
    work: &mut RowWorkspace<B>,
    rows: usize,
) -> Result<(), HybridStateError> {
    let HybridMixer::Recurrent {
        qkv,
        gate,
        alpha,
        beta,
        ..
    } = mixer
    else {
        return Err(HybridStateError::StateLayout);
    };
    let p = &mut work.projections;
    p.pair(
        backend,
        qkv,
        gate,
        &work.a.norm,
        &mut work.a.qkv,
        &mut work.a.rec_gate,
        rows,
    )?;
    p.pair(
        backend,
        alpha,
        beta,
        &work.a.norm,
        &mut work.a.alpha,
        &mut work.a.beta,
        rows,
    )?;
    Ok(())
}

fn scan_recurrent<B: Backend>(
    backend: &mut B,
    mixer: &HybridMixer<B>,
    layer: usize,
    plan: &mut RowPlan<'_, '_, B>,
    work: &mut RowWorkspace<B>,
    rows: usize,
) -> Result<(), HybridStateError> {
    let HybridMixer::Recurrent {
        convolution,
        negative_exp_a,
        dt_bias,
        ..
    } = mixer
    else {
        return Err(HybridStateError::StateLayout);
    };
    let count = plan.sequence_rows(rows);
    let mut sequences = plan.sequences_mut();
    let slab = sequences[0].slab().layout();
    let mut states: Vec<_> = sequences
        .iter_mut()
        .enumerate()
        .map(|(index, sequence)| RecurrentRows {
            state: sequence.slab_mut().buffer_mut(),
            layer,
            first_row: index * count,
            rows: NonZeroUsize::new(count).unwrap(),
        })
        .collect();
    let delta = work.shape.recurrent.delta();
    backend.recurrent_rows(
        RecurrentRowInputs {
            qkv: Rows::new(&work.a.qkv, rows, work.shape.heads.packed_qkv_elements())?,
            alpha: Rows::new(&work.a.alpha, rows, delta.value_heads())?,
            beta: Rows::new(&work.a.beta, rows, delta.value_heads())?,
            convolution,
            negative_exp_a,
            dt_bias,
        },
        &mut states,
        RowsMut::new(&mut work.a.recurrent, rows, delta.value_elements())?,
        slab,
        work.shape.heads,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attention<B: Backend>(
    backend: &mut B,
    mixer: &HybridMixer<B>,
    layer: usize,
    plan: &mut RowPlan<'_, '_, B>,
    ranges: &[KvAppendRange],
    work: &mut RowWorkspace<B>,
    rows: usize,
) -> Result<(), HybridStateError> {
    project_attention(backend, mixer, work, rows)?;
    let positions: Vec<_> = ranges
        .iter()
        .flat_map(|r| r.start..r.start + r.tokens.get())
        .collect();
    rotate_attention(backend, mixer, work, &positions)?;
    append_kv(backend, plan, ranges, layer, work, rows)?;
    attend(backend, plan, layer, work, &positions)?;
    gate_attention(backend, mixer, work, rows)
}

fn project_attention<B: Backend>(
    backend: &mut B,
    mixer: &HybridMixer<B>,
    work: &mut RowWorkspace<B>,
    rows: usize,
) -> Result<(), HybridStateError> {
    let HybridMixer::FullAttention {
        query_gate,
        key,
        value,
        ..
    } = mixer
    else {
        return Err(HybridStateError::StateLayout);
    };
    work.projections.triple(
        backend,
        [query_gate, key, value],
        &work.a.norm,
        [&mut work.a.query_gate, &mut work.a.key, &mut work.a.value],
        rows,
    )?;
    Ok(())
}

fn gate_attention<B: Backend>(
    backend: &mut B,
    mixer: &HybridMixer<B>,
    work: &mut RowWorkspace<B>,
    rows: usize,
) -> Result<(), HybridStateError> {
    let HybridMixer::FullAttention { output, .. } = mixer else {
        return Err(HybridStateError::StateLayout);
    };
    backend.sigmoid_gate(
        &work.a.attended,
        &work.a.att_gate,
        &mut work.a.att_gated,
        VectorShape::new(work.plan.rows.get(), work.shape.attention.query_elements()?)?,
    )?;
    work.projections.residual(
        backend,
        output,
        &work.a.att_gated,
        &work.a.hidden,
        &mut work.a.post_attention,
        &mut work.a.norm,
        rows,
        false,
    )?;
    Ok(())
}

fn rotate_attention<B: Backend>(
    backend: &mut B,
    mixer: &HybridMixer<B>,
    work: &mut RowWorkspace<B>,
    positions: &[usize],
) -> Result<(), HybridStateError> {
    let HybridMixer::FullAttention {
        query_norm,
        key_norm,
        ..
    } = mixer
    else {
        return Err(HybridStateError::StateLayout);
    };
    let shape = work.shape;
    backend.split_query_gate(
        &work.a.query_gate,
        &mut work.a.query,
        &mut work.a.att_gate,
        QueryGateShape::new(
            work.plan.rows.get() * shape.attention.n_head(),
            shape.attention.head_dim(),
        )?,
    )?;
    rotate_heads(
        backend,
        &work.a.query,
        query_norm,
        &mut work.a.query_rotary,
        shape.query_rope,
        positions,
    )?;
    rotate_heads(
        backend,
        &work.a.key,
        key_norm,
        &mut work.a.key_rotary,
        shape.key_rope,
        positions,
    )?;
    Ok(())
}

fn rotate_heads<B: Backend>(
    backend: &mut B,
    input: &B::Buffer,
    norm: &B::Buffer,
    output: &mut B::Buffer,
    shape: crate::backend::HeadNormRopeShape,
    positions: &[usize],
) -> Result<(), BackendError> {
    let width = shape.heads() * shape.head_dim();
    backend.head_norm_rope_rows(
        Rows::new(input, positions.len(), width)?,
        norm,
        RowsMut::new(output, positions.len(), width)?,
        shape,
        RowPositions::Host(positions),
    )
}

fn append_kv<B: Backend>(
    backend: &mut B,
    plan: &mut RowPlan<'_, '_, B>,
    ranges: &[KvAppendRange],
    layer: usize,
    work: &mut RowWorkspace<B>,
    rows: usize,
) -> Result<(), HybridStateError> {
    let shape = work.shape.attention;
    let width = shape.projected_kv_elements()?;
    match plan {
        RowPlan::Decode { sequences } => {
            let mut targets = Vec::new();
            for (sequence, &range) in sequences.iter_mut().zip(ranges) {
                targets.push(KvAppendRow {
                    target: sequence.kv_mut().write_span(layer, range)?,
                    position: Position::Host(range.start),
                });
            }
            backend.kv_append_rows(KvAppendRows {
                key: Rows::new(&work.a.key_rotary, rows, width)?,
                value: Rows::new(&work.a.value, rows, width)?,
                rows: &mut targets,
                shape,
            })?;
        }
        RowPlan::Chunk { sequence } | RowPlan::Prefill { sequence } => {
            append_chunk(backend, sequence, ranges[0], layer, work, rows)?
        }
    }
    Ok(())
}

fn append_chunk<B: Backend>(
    backend: &mut B,
    sequence: &mut HybridSequence<B>,
    range: KvAppendRange,
    layer: usize,
    work: &mut RowWorkspace<B>,
    rows: usize,
) -> Result<(), BackendError> {
    let shape = work.shape.attention;
    if rows == work.plan.rows.get() {
        return backend.kv_append_chunk_span(
            &work.a.key_rotary,
            &work.a.value,
            sequence.kv_mut().write_span(layer, range)?,
            shape,
            range.start,
            rows,
        );
    }
    // The chunk append interface requires exact-length buffers, including a short final chunk.
    for start in (0..rows).step_by(8) {
        let count = (rows - start).min(8);
        let (key, value) = &mut work.kv_groups[count - 1];
        copy_rows(
            backend,
            &work.a.key_rotary,
            key,
            count,
            shape.projected_kv_elements()?,
            start,
            0,
        )?;
        copy_rows(
            backend,
            &work.a.value,
            value,
            count,
            shape.projected_kv_elements()?,
            start,
            0,
        )?;
        backend.kv_append_chunk_span(
            key,
            value,
            sequence.kv_mut().write_span(layer, range)?,
            shape,
            range.start + start,
            count,
        )?;
    }
    Ok(())
}

fn attend<B: Backend>(
    backend: &mut B,
    plan: &RowPlan<'_, '_, B>,
    layer: usize,
    work: &mut RowWorkspace<B>,
    positions: &[usize],
) -> Result<(), BackendError> {
    let sequences = plan.sequences();
    let spans: Vec<_> = sequences
        .iter()
        .map(|s| s.attention().read_spans(layer))
        .collect::<Result<_, _>>()?;
    if matches!(plan, RowPlan::Prefill { .. }) {
        return backend.attention_prefill_spans(
            &work.a.query_rotary,
            KvReadView::new(&spans[0])?,
            &mut work.a.attended,
            work.shape.attention,
            positions[0],
            positions.len(),
        );
    }
    attend_decode(backend, plan, &spans, work, positions)
}

fn attend_decode<B: Backend>(
    backend: &mut B,
    plan: &RowPlan<'_, '_, B>,
    spans: &[Vec<crate::KvReadSpan<'_, B::Buffer>>],
    work: &mut RowWorkspace<B>,
    positions: &[usize],
) -> Result<(), BackendError> {
    let mut rows = Vec::new();
    for (row, &position) in positions.iter().enumerate() {
        let index = match plan {
            RowPlan::Decode { .. } => row,
            RowPlan::Chunk { .. } | RowPlan::Prefill { .. } => 0,
        };
        rows.push(DecodeRow {
            cache: KvReadView::new(&spans[index])?,
            position: Position::Host(position),
        });
    }
    let width = work.shape.attention.query_elements()?;
    let shared_tokens = work.shared_tokens();
    let shape = work.shape.attention;
    backend.attention_decode_rows(DecodeRows {
        query: Rows::new(&work.a.query_rotary, rows.len(), width)?,
        output: RowsMut::new(&mut work.a.attended, rows.len(), width)?,
        rows: &rows,
        shared_tokens,
        shape,
    })
}
