use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-env-changed=LEONE_BUILD_CHECKOUT_ROOT");
    println!("cargo:rerun-if-changed=metal/leone.metal");
    println!("cargo:rerun-if-changed=metal/hybrid.metal");
    println!("cargo:rerun-if-changed=metal/draft.metal");
    println!("cargo:rerun-if-changed=metal/rows.metal");
    println!("cargo:rerun-if-changed=metal/metal_bridge.m");
    println!("cargo:rerun-if-changed=metal/metal_bridge_stub.c");
    let mut shader = fs::read("metal/leone.metal").expect("read Metal shader");
    shader.extend_from_slice(b"\n#line 1 \"hybrid.metal\"\n");
    shader.extend(fs::read("metal/hybrid.metal").expect("read hybrid Metal shader"));
    shader.extend_from_slice(b"\n#line 1 \"draft.metal\"\n");
    shader.extend(fs::read("metal/draft.metal").expect("read draft Metal shader"));
    shader.extend_from_slice(b"\n#line 1 \"rows.metal\"\n");
    shader.extend(fs::read("metal/rows.metal").expect("read row Metal shader"));
    let output = env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR");
    fs::write(Path::new(&output).join("leone.metal"), &shader)
        .expect("write combined Metal shader");
    println!(
        "cargo:rustc-env=LEONE_METAL_SHADER_SHA256={:x}",
        Sha256::digest(&shader)
    );

    if cfg!(target_os = "macos") {
        cc::Build::new()
            .file("metal/metal_bridge.m")
            .flag("-fobjc-arc")
            .flag("-fmodules")
            .flag("-Wno-deprecated-declarations")
            .compile("leone_metal_bridge");
        println!("cargo:rustc-link-framework=Metal");
        println!("cargo:rustc-link-framework=Foundation");
    } else {
        cc::Build::new()
            .file("metal/metal_bridge_stub.c")
            .compile("leone_metal_bridge");
    }
}
