#![cfg(target_os = "macos")]

use leone::{Backend, BackendError, BufferLayout, MemoryTopology};
use leone_metal::MetalBackend;

#[test]
fn owner_validation_is_read_only_and_rejects_foreign_contexts() {
    let mut owner = MetalBackend::new().expect("owner backend");
    let foreign = MetalBackend::new().expect("foreign backend");
    let buffer = owner
        .allocate(BufferLayout::f32(8).expect("buffer layout"))
        .expect("owned buffer");
    let owner_before = owner.memory_accounting();
    let foreign_before = foreign.memory_accounting();
    assert_eq!(owner.memory_topology(), MemoryTopology::Unified);
    owner.validate_buffer_owner(&buffer).expect("owned buffer");
    assert!(matches!(
        foreign.validate_buffer_owner(&buffer),
        Err(BackendError::Operation { operation: "validate buffer owner", message })
            if message == "buffer belongs to another backend"
    ));
    assert_eq!(owner.memory_accounting(), owner_before);
    assert_eq!(foreign.memory_accounting(), foreign_before);
}
