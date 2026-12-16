#![deny(unsafe_code)]

//! Runs the Leone CUDA kernels through checked Rust wrappers.
//!
//! The crate targets SM89 and uses the CUDA runtime API. The build does not
//! enable `--use_fast_math`. Q4_K uploads are losslessly repacked into the
//! decode layout. Q4_K GEMV uses q8_1 activations and one fixed warp reduction
//! per row. Canonical batched-row decode attention reduces logical 256-token chunks
//! in a fixed binary tree. Aligned CTA blocks and cache span allocation do not
//! change the arithmetic. Span tables admit one span per logical token.
//! The decode attention paths use no atomics.
//!
//! Chunked prefill dequantizes one quantized matrix at a time into reusable
//! FP16 storage. cuBLASLt reads FP16 activations and weights, accumulates with
//! `CUBLAS_COMPUTE_32F`, and writes FP32 outputs. FP32 output keeps RMSNorm and
//! elementwise buffers common with decode. Attention folds each grouped-query
//! head group into the GEMM row dimension. The extra rounding occurs only at
//! the tensor-core inputs and the declared FP16 KV cache.
//!
//! Prefill caches the first cuBLASLt heuristic algorithm per handle and matrix
//! shape. The algorithm is not pinned across devices or library versions.
//! The reduction-scheme mask excludes split reductions but does not fix the
//! algorithm's internal accumulation order. Device selection can change output
//! bits. Chunked prefill (FP16 activations) and decode (q8 activations) differ
//! at model level by design. Neither path is the reference for the other; see
//! N4 in `docs/branch-numerics.md`. Chunked prefill does not promise bitwise
//! equality with sequential prefill or other devices.

mod backend;
#[allow(unsafe_code)]
mod cuda;
mod error;
#[allow(unsafe_code)]
mod ffi;
mod repack;
mod shape;

pub use backend::{
    CudaAttentionBatchPath, CudaAttentionBatchStats, CudaBackend, CudaBuffer, CudaDecodeRowStats,
};
pub use cuda::{
    argmax, attention_decode, attention_prefill_f16, attention_prefill_f32, attention_prefill_q8,
    copy_f32_row, dequantize_k_f16, embedding_gather_batch, embedding_gather_q4_k,
    embedding_gather_q4_k_device_row, embedding_gather_q6_k, embedding_gather_q6_k_device_row,
    embedding_gather_q8_0, embedding_gather_q8_0_device_row, gemm_rows, gemv_pair_q4_k,
    gemv_pair_swiglu_q4_k, gemv_q4_k, gemv_q4_k_residual, gemv_q6_k, gemv_q6_k_residual, gemv_q8_0,
    gemv_q8_0_residual, increment_u32_scalar, kv_append, kv_append_chunk, kv_append_chunk_f16,
    kv_append_chunk_q8, prefill_gemm, qk_norm_rope, qk_norm_rope_kv_append,
    qk_norm_rope_kv_append_device_position, qk_norm_rope_kv_append_f16,
    qk_norm_rope_kv_append_f16_device_position, qkv_gemv, residual_add, rms_norm,
    rms_norm_q8_parallel, rms_norm_residual, rms_norm_residual_store, rms_norm_rope,
    rms_norm_rope_device_position, rope_at_frequencies, rope_at_frequencies_device_position,
    rope_neox, swiglu, swiglu_q8, write_f32_row, write_u32_scalar, ArgmaxScratch, AttentionScratch,
    Context, CublasLt, CudaDeviceInfo, DeviceBuffer, DeviceCopy, Event, GemvScratch, Graph,
    KvCacheMut, KvCacheRef, NvtxRange, PrefillScratch, RopeScratch, Stream,
    PREPARED_ATTENTION_HEAD_DIM,
};
pub(crate) use cuda::{
    attention_decode_batch_spans_f16, attention_decode_spans, kv_append_chunk_span, kv_append_span,
    kv_append_span_device_position, kv_span_allocation, kv_span_owners,
    qk_norm_rope_kv_append_span, verify_qk_norm_rope_kv_append_span, BatchDecodeGroup,
    BatchDecodeRow, KvSpanAllocation, KvSpanDescriptor, KvSpanOwners, KvSpanTable,
};
pub use error::{Error, Result};
pub use repack::{
    dequantize_q4_k, repack_q4_k, Q4_K_BLOCK_ELEMENTS, Q4_K_CODE_BYTES, Q4_K_GGUF_BLOCK_BYTES,
    Q4_K_METADATA_BYTES,
};
pub use shape::{
    AttentionShape, QuantFormat, QuantizedMatrixShape, RopeShape, VectorShape,
    ARGMAX_ITEMS_PER_THREAD, ATTENTION_KV_TILE, ATTENTION_SPLIT_KV_MAX, CUDA_BLOCK_SIZE,
};
