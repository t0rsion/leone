use std::ffi::{c_int, c_void};

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct RecurrentSequence {
    pub matrix: *mut f32,
    pub window: *mut f32,
    pub first_row: u32,
    pub rows: u32,
}

#[repr(C)]
pub(crate) struct RecurrentRowsLaunch {
    pub sequences: [RecurrentSequence; 8],
    pub sequence_count: u32,
    pub rows: u32,
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_dim: u32,
    pub value_dim: u32,
    pub width: u32,
    pub tiled: u32,
    pub qkv: *const f32,
    pub alpha: *const f32,
    pub beta: *const f32,
    pub conv: *const f32,
    pub negative_exp_a: *const f32,
    pub dt_bias: *const f32,
    pub output: *mut f32,
    pub convolved: *mut f32,
    pub staged_window: *mut f32,
    pub decay: *mut f32,
    pub gate_beta: *mut f32,
    pub query_scale: *mut f32,
    pub key_scale: *mut f32,
    pub status: *mut u32,
}

const _: () = assert!(std::mem::size_of::<RecurrentRowsLaunch>() == 336);

// SAFETY: Each declaration matches the `extern "C"` definition in
// `cuda/ie_cuda.cu` and its includes. The `cuda` module checks pointers and sizes.
unsafe extern "C" {
    pub(crate) fn ie_launch_logit_digest_rows(
        logits: *const f32,
        width: usize,
        rows: usize,
        output: *mut u32,
        output_offset: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_recurrent_rows(
        launch: *const RecurrentRowsLaunch,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_split_query_gate(
        input: *const f32,
        query: *mut f32,
        gate: *mut f32,
        elements: usize,
        head_dim: usize,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_sigmoid_gate(
        input: *const f32,
        gate: *const f32,
        output: *mut f32,
        elements: usize,
        status: *mut u32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_gated_rms_norm(
        input: *const f32,
        gate: *const f32,
        weights: *const f32,
        output: *mut f32,
        rows: usize,
        columns: usize,
        epsilon: f32,
        status: *mut u32,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn ie_launch_head_norm_rope(
        input: *const f32,
        weights: *const f32,
        output: *mut f32,
        rows: usize,
        heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        height_section: usize,
        width_section: usize,
        axes: *const usize,
        device_position: *const u32,
        row_positions: *const u32,
        theta: f32,
        epsilon: f32,
        status: *mut u32,
        stream: *mut c_void,
    ) -> c_int;
}
