use super::*;

impl MetalBackend {
    pub(super) fn check_embedding_buffers(
        &self,
        table: &MetalBuffer,
        rows: &MetalBuffer,
        output: &MetalBuffer,
        shape: QuantMatrix,
    ) -> Result<(), BackendError> {
        Self::check_quant(table, shape, "embedding table")?;
        Self::check_storage(rows, BufferStorage::U32, "embedding rows")?;
        Self::check_storage(output, BufferStorage::F32, "embedding output")?;
        Ok(())
    }

    pub(super) fn validate_embedding_rows(
        &mut self,
        rows: &MetalBuffer,
        table_rows: usize,
    ) -> Result<(), BackendError> {
        let elements = rows.layout.elements();
        let mut indices = Vec::new();
        indices.try_reserve_exact(elements).map_err(|error| {
            BackendError::operation(
                "validate embedding rows",
                format!("host allocation failed: {error}"),
            )
        })?;
        indices.resize(elements, 0);
        self.read_u32(rows, &mut indices)?;
        for value in indices {
            let row = usize::try_from(value)
                .map_err(|error| BackendError::operation("convert embedding row", error))?;
            if row >= table_rows {
                return Err(BackendError::RowOutOfBounds {
                    row,
                    rows: table_rows,
                });
            }
        }
        Ok(())
    }

    pub(super) fn check_embedding_batch_buffers(
        &mut self,
        table: &MetalBuffer,
        rows: &MetalBuffer,
        output: &MetalBuffer,
        shape: QuantMatrix,
        tokens: usize,
    ) -> Result<usize, BackendError> {
        self.check_embedding_buffers(table, rows, output, shape)?;
        Self::check_elements(rows, tokens, "embedding rows")?;
        self.validate_embedding_rows(rows, shape.rows())?;
        let elements = batch_elements(tokens, shape.columns(), "embedding output elements")?;
        Self::check_elements(output, elements, "embedding output")?;
        Ok(elements)
    }

    pub(super) fn embedding_batch_args(
        shape: QuantMatrix,
        tokens: usize,
        elements: usize,
    ) -> Result<DispatchArgs, BackendError> {
        let mut args = Self::args(OP_EMBED_GATHER_BATCH, elements)?;
        Self::configure_quant_args(&mut args, shape)?;
        args.tokens = as_u32("embedding tokens", tokens)?;
        args.table_rows = as_u32("embedding rows", shape.rows())?;
        Ok(args)
    }
}
