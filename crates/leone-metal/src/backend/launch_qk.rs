use super::*;

pub(super) struct VerifierShapes {
    pub(super) query_batch: VectorShape,
    pub(super) key_batch: VectorShape,
    query_rope: RopeShape,
    key_rope: RopeShape,
}

impl MetalBackend {
    fn batched_vector_shape(
        shape: VectorShape,
        tokens: usize,
        field: &'static str,
    ) -> Result<VectorShape, BackendError> {
        check_nonzero_tokens(tokens, field)?;
        let rows = shape
            .rows()
            .checked_mul(tokens)
            .ok_or(BackendError::SizeOverflow {
                field: "Metal verifier vector rows",
            })?;
        VectorShape::new(rows, shape.columns())
    }

    fn check_qk_shape(
        shape: VectorShape,
        expected_rows: usize,
        expected_columns: usize,
        name: &'static str,
    ) -> Result<(), BackendError> {
        if shape.rows() != expected_rows {
            return Err(BackendError::SizeMismatch {
                name,
                expected: expected_rows,
                actual: shape.rows(),
            });
        }
        if shape.columns() != expected_columns {
            return Err(BackendError::SizeMismatch {
                name,
                expected: expected_columns,
                actual: shape.columns(),
            });
        }
        Ok(())
    }

    fn verifier_shapes(
        &self,
        query_shape: VectorShape,
        key_shape: VectorShape,
        attention_shape: AttentionShape,
        positions: usize,
    ) -> Result<VerifierShapes, BackendError> {
        Self::check_qk_shape(
            query_shape,
            attention_shape.n_head(),
            attention_shape.head_dim(),
            "verifier query shape",
        )?;
        Self::check_qk_shape(
            key_shape,
            attention_shape.n_head_kv(),
            attention_shape.head_dim(),
            "verifier key shape",
        )?;
        let query_rope = RopeShape::new(positions, query_shape.rows(), query_shape.columns())?;
        let key_rope = RopeShape::new(positions, key_shape.rows(), key_shape.columns())?;
        self.check_rope_shape(query_rope)?;
        self.check_rope_shape(key_rope)?;
        Ok(VerifierShapes {
            query_batch: Self::batched_vector_shape(
                query_shape,
                positions,
                "verifier query positions",
            )?,
            key_batch: Self::batched_vector_shape(key_shape, positions, "verifier key positions")?,
            query_rope,
            key_rope,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_verifier_qk_buffers(
        &self,
        query: &MetalBuffer,
        query_weight: &MetalBuffer,
        query_output: &MetalBuffer,
        query_shape: VectorShape,
        key: &MetalBuffer,
        key_weight: &MetalBuffer,
        key_output: &MetalBuffer,
        key_shape: VectorShape,
    ) -> Result<(), BackendError> {
        let query_elements =
            self.check_rms_buffers(query, query_weight, query_output, query_shape)?;
        let key_elements = self.check_rms_buffers(key, key_weight, key_output, key_shape)?;
        as_u32("Metal verifier query elements", query_elements)?;
        as_u32("Metal verifier key elements", key_elements)?;
        Ok(())
    }

    pub(super) fn check_verifier_value(
        value: &MetalBuffer,
        attention_shape: AttentionShape,
        positions: usize,
    ) -> Result<(), BackendError> {
        let elements = batch_elements(
            positions,
            attention_shape.projected_kv_elements()?,
            "Metal verifier value elements",
        )?;
        Self::check_storage(value, BufferStorage::F32, "Metal verifier value")?;
        Self::check_elements(value, elements, "Metal verifier value")
    }

    pub(super) fn verifier_cache_parts(
        target: KvWriteSpan<'_, MetalBuffer>,
        attention_shape: AttentionShape,
        start_position: usize,
        positions: usize,
    ) -> Result<(&mut MetalBuffer, &mut MetalBuffer, usize, AttentionShape), BackendError> {
        let local_range = target.local_range(start_position, positions)?;
        let capacity = target.capacity_token_count();
        let (key_cache, value_cache, _, _) = target.into_parts();
        let physical_shape =
            Self::check_span_write_buffers(key_cache, value_cache, attention_shape, capacity)?;
        Ok((key_cache, value_cache, local_range.start, physical_shape))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_verifier_kv_buffers(
        &self,
        key_output: &MetalBuffer,
        value: &MetalBuffer,
        key_cache: &MetalBuffer,
        value_cache: &MetalBuffer,
        shape: AttentionShape,
        local_start: usize,
        positions: usize,
    ) -> Result<(), BackendError> {
        self.check_kv_buffers(key_output, value, key_cache, value_cache, shape)?;
        let elements = batch_elements(
            positions,
            shape.projected_kv_elements()?,
            "Metal verifier KV elements",
        )?;
        self.check_kv_inputs(
            key_output,
            value,
            elements,
            "Metal verifier key",
            "Metal verifier value",
        )?;
        Self::kv_append_chunk_args(shape, local_start, positions, elements)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_verifier_parameters(
        &self,
        query_shape: VectorShape,
        key_shape: VectorShape,
        attention_shape: AttentionShape,
        start_position: usize,
        positions: usize,
        epsilon: f32,
        theta: f32,
    ) -> Result<VerifierShapes, BackendError> {
        check_nonzero_tokens(positions, "verifier KV append positions")?;
        check_context_range(start_position, positions, attention_shape.max_context())?;
        check_rope_position(start_position, positions)?;
        validate_positive("epsilon", epsilon)?;
        validate_positive("RoPE theta", theta)?;
        self.verifier_shapes(query_shape, key_shape, attention_shape, positions)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_verifier_qk_norm_rope(
        &mut self,
        query: &MetalBuffer,
        query_weight: &MetalBuffer,
        query_output: &mut MetalBuffer,
        key: &MetalBuffer,
        key_weight: &MetalBuffer,
        key_output: &mut MetalBuffer,
        start_position: usize,
        shapes: VerifierShapes,
        epsilon: f32,
        theta: f32,
    ) -> Result<(), BackendError> {
        self.rms_norm(
            query,
            query_weight,
            query_output,
            shapes.query_batch,
            epsilon,
        )?;
        self.rms_norm(key, key_weight, key_output, shapes.key_batch, epsilon)?;
        self.rope(query_output, start_position, shapes.query_rope, theta)?;
        self.rope(key_output, start_position, shapes.key_rope, theta)
    }
}
