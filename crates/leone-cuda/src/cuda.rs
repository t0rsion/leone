use crate::ffi;
use crate::shape::{argmax_blocks, validate_element_grid};
use crate::{
    AttentionShape, Error, QuantFormat, QuantizedMatrixShape, Result, RopeShape, VectorShape,
};
use leone::backend::{
    AllocationContext, MemoryAccounting, MemoryAllocation, MemoryBudget, MemoryClass, MemoryError,
    MemoryReservation, MemoryTracker, MemoryTrackerRoot, Position,
};
use std::ffi::{c_void, CStr};
use std::marker::PhantomData;
use std::mem;
use std::ptr::{self, NonNull};
use std::rc::Rc;

mod argmax;
mod attention;
pub(crate) mod attention_rows;
pub(crate) mod draft;
mod elementwise;
mod embedding;
mod gemv;
pub(crate) mod hybrid;
mod kv_append;
mod memory;
mod norm_rope;
mod prefill;
mod qk_norm_rope;
mod runtime;
pub(crate) mod sampler;
pub(crate) mod upload_ring;
mod util;

pub use argmax::*;
pub use attention::*;
pub use elementwise::*;
pub use embedding::*;
pub use gemv::*;
pub use kv_append::*;
pub use memory::*;
pub use norm_rope::*;
pub use prefill::*;
pub use qk_norm_rope::*;
pub use runtime::*;
use util::*;

#[cfg(test)]
mod tests;
