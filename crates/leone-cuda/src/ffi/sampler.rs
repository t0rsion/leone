use crate::cuda::sampler::Configuration;
use std::ffi::{c_int, c_void};

unsafe extern "C" {
    pub(crate) fn ie_launch_sample_rows(
        logits: *const f32,
        width: usize,
        rows: usize,
        stride: usize,
        configuration: Configuration,
        output: *mut u32,
        weights: *mut f64,
        keys: *mut f64,
        statistics: *mut f64,
        debug: *mut f64,
        stream: *mut c_void,
    ) -> c_int;
    #[cfg(test)]
    pub(crate) fn ie_sampler_exp(
        input: *const f64,
        output: *mut f64,
        count: usize,
        stream: *mut c_void,
    ) -> c_int;
}
