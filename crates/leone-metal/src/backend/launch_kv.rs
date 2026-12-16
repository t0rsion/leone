use super::*;

impl MetalBackend {
    pub(super) fn check_kv_buffers(
        &self,
        key: &MetalBuffer,
        value: &MetalBuffer,
        key_cache: &MetalBuffer,
        value_cache: &MetalBuffer,
        shape: AttentionShape,
    ) -> Result<(), BackendError> {
        Self::check_kv_storage(key, value, key_cache, value_cache)?;
        as_u32("KV projected elements", shape.projected_kv_elements()?)?;
        let cache_elements = shape.cache_elements()?;
        as_u32("KV cache elements", cache_elements)?;
        Self::check_cache_elements(
            key_cache,
            value_cache,
            cache_elements,
            "KV key cache",
            "KV value cache",
        )
    }

    fn check_kv_storage(
        key: &MetalBuffer,
        value: &MetalBuffer,
        key_cache: &MetalBuffer,
        value_cache: &MetalBuffer,
    ) -> Result<(), BackendError> {
        Self::check_storage_pair(
            key,
            BufferStorage::F32,
            "KV key",
            value,
            BufferStorage::F32,
            "KV value",
        )?;
        Self::check_storage_pair(
            key_cache,
            BufferStorage::F16,
            "KV key cache",
            value_cache,
            BufferStorage::F16,
            "KV value cache",
        )
    }

    pub(super) fn check_storage_pair(
        first: &MetalBuffer,
        first_storage: BufferStorage,
        first_name: &'static str,
        second: &MetalBuffer,
        second_storage: BufferStorage,
        second_name: &'static str,
    ) -> Result<(), BackendError> {
        Self::check_storage(first, first_storage, first_name)?;
        Self::check_storage(second, second_storage, second_name)
    }

    pub(super) fn check_cache_elements(
        key_cache: &MetalBuffer,
        value_cache: &MetalBuffer,
        elements: usize,
        key_name: &'static str,
        value_name: &'static str,
    ) -> Result<(), BackendError> {
        Self::check_elements(key_cache, elements, key_name)?;
        Self::check_elements(value_cache, elements, value_name)
    }

    pub(super) fn kv_append_args(
        shape: AttentionShape,
        position: usize,
    ) -> Result<DispatchArgs, BackendError> {
        let mut args = Self::args(OP_KV_APPEND, shape.projected_kv_elements()?)?;
        args.n_head_kv = as_u32("KV heads", shape.n_head_kv())?;
        args.head_dim = as_u32("KV head_dim", shape.head_dim())?;
        args.max_context = as_u32("KV max context", shape.max_context())?;
        args.start_position = as_u32("KV position", position)?;
        Ok(args)
    }

    pub(super) fn kv_append_chunk_args(
        shape: AttentionShape,
        start_position: usize,
        tokens: usize,
        elements: usize,
    ) -> Result<DispatchArgs, BackendError> {
        let mut args = Self::args(OP_KV_APPEND_CHUNK, elements)?;
        args.tokens = as_u32("KV chunk tokens", tokens)?;
        args.n_head_kv = as_u32("KV heads", shape.n_head_kv())?;
        args.head_dim = as_u32("KV head_dim", shape.head_dim())?;
        args.max_context = as_u32("KV max context", shape.max_context())?;
        args.start_position = as_u32("KV chunk start", start_position)?;
        Ok(args)
    }

    pub(super) fn check_kv_inputs(
        &self,
        key: &MetalBuffer,
        value: &MetalBuffer,
        elements: usize,
        key_name: &'static str,
        value_name: &'static str,
    ) -> Result<(), BackendError> {
        Self::check_elements(key, elements, key_name)?;
        Self::check_elements(value, elements, value_name)
    }
}
