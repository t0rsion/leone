#![cfg(target_os = "macos")]

use leone::{Backend, BufferLayout};
use std::process::Command;

#[test]
fn host_memory_snapshot_matches_macos_memory_contract() {
    let snapshot = leone_metal::host_memory_snapshot().expect("macOS host memory bridge");
    let independent_total = independent_memsize_bytes();
    let total = snapshot.system_total_bytes.expect("host memory total");
    assert_eq!(total, independent_total);

    let resident = snapshot
        .process_resident_bytes
        .expect("process resident bytes");
    let virtual_bytes = snapshot
        .process_virtual_bytes
        .expect("process virtual bytes");
    assert!(resident > 0);
    assert!(virtual_bytes >= resident);

    let available = snapshot
        .system_available_bytes
        .expect("system available bytes");
    let used = snapshot.system_used_bytes.expect("system used bytes");
    assert!(available <= total);
    assert!(used <= total);
    assert_eq!(used.checked_add(available), Some(total));
}

fn independent_memsize_bytes() -> u64 {
    let output = Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .expect("sysctl hw.memsize");
    assert!(output.status.success());
    String::from_utf8(output.stdout)
        .expect("sysctl output")
        .trim()
        .parse()
        .expect("sysctl memory size")
}

#[test]
fn host_swapout_counter_is_bracketed_by_vm_stat() {
    let before = independent_swapouts();
    let snapshot = leone_metal::host_memory_snapshot().expect("macOS host memory bridge");
    let after = independent_swapouts();
    let observed = snapshot.system_swapouts_pages.expect("host swapout pages");
    assert!(before <= observed && observed <= after);
}

fn independent_swapouts() -> u64 {
    let output = Command::new("vm_stat").output().expect("vm_stat");
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).expect("vm_stat output");
    text.lines()
        .find_map(|line| line.strip_prefix("Swapouts:"))
        .expect("vm_stat swapouts")
        .trim()
        .trim_end_matches('.')
        .parse()
        .expect("swapout pages")
}

#[test]
fn device_observation_reads_the_live_allocation() {
    let mut backend = leone_metal::MetalBackend::new().expect("Metal backend");
    let initial = backend.device_info();
    let layout = BufferLayout::f32(4 * 1024 * 1024).expect("allocation layout");
    let buffer = backend.allocate(layout).expect("Metal allocation");
    let observed = backend
        .observed_device_info()
        .expect("native device observation");
    assert!(observed.recommended_working_set > 0);
    assert!(observed.current_allocated >= layout.bytes() as u64);
    assert!(observed.current_allocated > initial.current_allocated);
    drop(buffer);
}
