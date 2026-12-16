use super::{MetalBackend, MetalBuffer};
use crate::ffi::DispatchArgs;
use leone::backend::{KvAppendRows, Rows};
use leone::{AttentionShape, BackendError, BufferStorage};

pub(super) fn kv_append_rows(
    backend: &mut MetalBackend,
    batch: KvAppendRows<'_, '_, MetalBuffer>,
) -> Result<(), BackendError> {
    let KvAppendRows {
        key,
        value,
        rows,
        shape,
    } = batch;
    let width = shape.projected_kv_elements()?;
    validate_sources(backend, key, value, rows.len(), width)?;
    let args = validate_and_pack_args(backend, rows, shape)?;
    for (row, args) in rows.iter_mut().zip(args) {
        dispatch_row(backend, key, value, row, args)?;
    }
    Ok(())
}

fn validate_sources(
    backend: &MetalBackend,
    key: Rows<'_, MetalBuffer>,
    value: Rows<'_, MetalBuffer>,
    rows: usize,
    width: usize,
) -> Result<(), BackendError> {
    exact_rows("KV append key rows", rows, key.rows())?;
    exact_rows("KV append value rows", rows, value.rows())?;
    exact_rows("KV append key width", width, key.width())?;
    exact_rows("KV append value width", width, value.width())?;
    let elements = super::batch_elements(rows, width, "KV append source scalar index")?;
    super::check_u32_index_range(elements, "KV append source scalar index")?;
    backend.check_extent(
        key.buffer(),
        BufferStorage::F32,
        key.elements(),
        "KV append row key",
    )?;
    backend.check_extent(
        value.buffer(),
        BufferStorage::F32,
        value.elements(),
        "KV append row value",
    )
}

fn validate_and_pack_args(
    backend: &mut MetalBackend,
    rows: &mut [leone::backend::KvAppendRow<'_, MetalBuffer>],
    shape: AttentionShape,
) -> Result<Vec<DispatchArgs>, BackendError> {
    let mut args = Vec::new();
    args.try_reserve_exact(rows.len()).map_err(|error| {
        BackendError::operation(
            "pack Metal KV append rows",
            format!("host allocation failed: {error}"),
        )
    })?;
    for (source_row, row) in rows.iter_mut().enumerate() {
        let (physical_shape, local_position) = validate_target(backend, row, shape)?;
        args.push(kv_append_row_args(
            physical_shape,
            local_position,
            source_row,
        )?);
    }
    Ok(args)
}

fn validate_target(
    backend: &mut MetalBackend,
    row: &mut leone::backend::KvAppendRow<'_, MetalBuffer>,
    shape: AttentionShape,
) -> Result<(AttentionShape, usize), BackendError> {
    let position = backend.checked_position(row.position)?;
    super::check_context_position(position, shape.max_context())?;
    let (key_cache, value_cache, _, capacity) = row.target.reborrow().into_parts();
    backend.check_owner(key_cache, "write Metal KV rows")?;
    backend.check_owner(value_cache, "write Metal KV rows")?;
    let physical_shape =
        MetalBackend::check_span_write_buffers(key_cache, value_cache, shape, capacity.get())?;
    Ok((physical_shape, row.target.local_position(position)?))
}

fn dispatch_row(
    backend: &MetalBackend,
    key: Rows<'_, MetalBuffer>,
    value: Rows<'_, MetalBuffer>,
    row: &mut leone::backend::KvAppendRow<'_, MetalBuffer>,
    args: DispatchArgs,
) -> Result<(), BackendError> {
    let (key_cache, value_cache, _, _) = row.target.reborrow().into_parts();
    backend.dispatch(
        args,
        [
            None,
            Some(key.buffer()),
            None,
            Some(value.buffer()),
            None,
            None,
            Some(key_cache),
            Some(value_cache),
            None,
            None,
            None,
            None,
        ],
    )
}

fn kv_append_row_args(
    shape: AttentionShape,
    position: usize,
    source_row: usize,
) -> Result<DispatchArgs, BackendError> {
    let mut args = MetalBackend::kv_append_args(shape, position)?;
    args.row = super::as_u32("KV append source row", source_row)?;
    Ok(args)
}

fn exact_rows(name: &'static str, expected: usize, actual: usize) -> Result<(), BackendError> {
    if expected == actual {
        Ok(())
    } else {
        Err(BackendError::SizeMismatch {
            name,
            expected,
            actual,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_append_row_args_pack_source_row_offset() {
        let shape = AttentionShape::new(4, 2, 8, 32).expect("attention shape");
        let args = kv_append_row_args(shape, 7, 5).expect("append arguments");
        assert_eq!(args.op, super::super::OP_KV_APPEND);
        assert_eq!(args.start_position, 7);
        assert_eq!(args.max_context, 32);
        assert_eq!(args.n_head_kv, 2);
        assert_eq!(args.head_dim, 8);
        assert_eq!(args.row, 5);
        assert_eq!(args.threads, 16);
    }

    #[test]
    fn kv_append_row_args_reject_source_row_overflow() {
        let shape = AttentionShape::new(1, 1, 1, 1).expect("attention shape");
        assert!(kv_append_row_args(shape, 0, usize::MAX).is_err());
    }
}
