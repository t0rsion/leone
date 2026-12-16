//! Keeps dispatch identifiers and profile names in one table.

macro_rules! operations {
    ($($constant:ident = $id:literal => $name:literal),+ $(,)?) => {
        $(pub(crate) const $constant: u32 = $id;)+
        pub(crate) const OP_NAMES: &[(u32, &str)] = &[$(($constant, $name)),+];
    };
}

operations! {
    OP_GEMV_Q4_1 = 1 => "gemv_q4_1",
    OP_GEMV_Q4_2 = 2 => "gemv_q4_2",
    OP_PREFILL_GEMM_T8 = 3 => "prefill_gemm_t8",
    OP_RMS_NORM = 4 => "rms_norm",
    OP_RMS_NORM_ROPE = 5 => "rms_norm_rope",
    OP_RMS_NORM_RESIDUAL = 6 => "rms_norm_residual",
    OP_RMS_NORM_RESIDUAL_STORE = 7 => "rms_norm_residual_store",
    OP_ROPE = 8 => "rope",
    OP_SWIGLU = 9 => "swiglu",
    OP_RESIDUAL_ADD = 10 => "residual_add",
    OP_KV_APPEND = 11 => "kv_append",
    OP_KV_APPEND_CHUNK = 12 => "kv_append_chunk",
    OP_ATTENTION_DECODE = 13 => "attention_decode",
    OP_ATTENTION_PREFILL = 14 => "attention_prefill",
    OP_EMBED_GATHER = 15 => "embed_gather",
    OP_EMBED_GATHER_BATCH = 16 => "embed_gather_batch",
    OP_COPY_ROW = 17 => "copy_row",
    OP_WRITE_ROW = 18 => "write_row",
    OP_ARGMAX = 19 => "argmax",
    OP_INCREMENT = 20 => "increment",
    OP_ATTENTION_DECODE_SPANS = 21 => "attention_decode_spans",
    OP_ATTENTION_PREFILL_SPANS = 22 => "attention_prefill_spans",
    OP_KV_COPY_SPAN = 23 => "kv_copy_span",
    OP_ATTENTION_BATCH_FIXED_TILE = 24 => "attention_batch_fixed_tile",
    OP_ATTENTION_BATCH_SHARED = 25 => "attention_batch_shared",
    OP_ATTENTION_BATCH_FIXED_SHARED = 26 => "attention_batch_fixed_shared",
    OP_PREFILL_RMS_NORM_ROPE = 27 => "prefill_rms_norm_rope",
    OP_SPLIT_QUERY_GATE = 28 => "split_query_gate",
    OP_SIGMOID_GATE = 29 => "sigmoid_gate",
    OP_HEAD_NORM_ROPE = 30 => "head_norm_rope",
    OP_UNPACK_RECURRENT_QKV = 31 => "unpack_recurrent_qkv",
    OP_REORDER_RECURRENT_VALUES = 32 => "reorder_recurrent_values",
    OP_RECURRENT_GATES = 33 => "recurrent_gates",
    OP_GATED_RMS_NORM = 34 => "gated_rms_norm",
    OP_GATED_DELTA = 35 => "gated_delta",
    OP_CAUSAL_CONV = 36 => "causal_conv",
    OP_DENSE = 37 => "draft_dense",
    OP_ROTARY = 38 => "draft_rope",
    OP_ATTENTION = 39 => "draft_attention",
    OP_COPY = 40 => "draft_copy_rows",
    OP_GEMV_Q6_1 = 41 => "gemv_q6_1",
    OP_GEMV_Q6_2 = 42 => "gemv_q6_2",
    OP_GEMV_Q8_1 = 43 => "gemv_q8_1",
    OP_GEMV_Q8_2 = 44 => "gemv_q8_2",
    OP_PREFILL_GEMM_T32 = 45 => "prefill_gemm_t32",
    OP_RECURRENT_GATE_ROWS = 46 => "recurrent_gate_rows",
    OP_RECURRENT_CONV_ROWS = 47 => "recurrent_conv_rows",
    OP_RECURRENT_NORM_ROWS = 48 => "recurrent_norm_rows",
    OP_RECURRENT_SCAN_ROWS = 49 => "recurrent_scan_rows",
    OP_RECURRENT_SCAN_REGISTERS = 50 => "recurrent_scan_rows_registers",
    OP_ATTENTION_ROWS = 51 => "attention_rows",
    OP_ATTENTION_ROWS_COMBINE = 52 => "attention_rows_combine",
    OP_ARGMAX_ROWS = 53 => "argmax_rows",
}

pub(crate) const GEMV_OPS: [[u32; 2]; 3] = [
    [OP_GEMV_Q4_1, OP_GEMV_Q4_2],
    [OP_GEMV_Q6_1, OP_GEMV_Q6_2],
    [OP_GEMV_Q8_1, OP_GEMV_Q8_2],
];

pub(crate) fn name(op: u32) -> &'static str {
    op.checked_sub(1)
        .and_then(|index| OP_NAMES.get(index as usize))
        .map_or("unknown_op", |(_, name)| name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn operation_table_has_no_gaps_or_duplicates() {
        let mut names = HashSet::new();
        for (index, &(op, op_name)) in OP_NAMES.iter().enumerate() {
            assert_eq!(op as usize, index + 1);
            assert!(!op_name.is_empty());
            assert!(names.insert(op_name), "duplicate name {op_name}");
            assert_eq!(name(op), op_name);
        }
        assert_eq!(name(0), "unknown_op");
        assert_eq!(name(u32::MAX), "unknown_op");
    }

    #[test]
    fn operation_table_covers_every_native_pipeline() {
        let bridge = include_str!("../metal/metal_bridge.m");
        let pipelines = bridge
            .split_once("const char *pipeline_names[] = {")
            .unwrap()
            .1
            .split_once("};")
            .unwrap()
            .0
            .lines()
            .filter_map(|line| line.trim().strip_prefix('"')?.strip_suffix("\","))
            .skip(1)
            .collect::<Vec<_>>();
        assert_eq!(pipelines.len(), OP_NAMES.len());
        assert!(bridge.contains(&format!(
            "#define LEONE_METAL_OPERATION_COUNT {}\n",
            OP_NAMES.len()
        )));
        for (&(op, op_name), pipeline) in OP_NAMES.iter().zip(pipelines) {
            assert_eq!(format!("leone_{op_name}"), pipeline, "op {op}");
        }
    }
}
