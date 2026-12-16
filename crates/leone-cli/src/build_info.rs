use serde::Serialize;

/// Identity of this executable that `leone --build-info` prints as `leone.build-info.v2`.
///
/// `build-support/provenance.rs` sets the source and build fields. Outside a Git checkout,
/// `source_commit` and `source_tree_sha256` are `unknown` and `source_tree_dirty` is `true`.
#[derive(Debug, Serialize)]
struct BuildInfo {
    schema_version: &'static str,
    version: &'static str,
    source_commit: &'static str,
    source_tree_dirty: bool,
    source_tree_sha256: &'static str,
    target: &'static str,
    profile: &'static str,
    features: &'static str,
    #[cfg(feature = "metal")]
    metal_shader: serde_json::Value,
}

pub fn print() {
    println!(
        "{}",
        serde_json::to_string(&value()).expect("build info is serializable")
    );
}

pub(crate) fn value() -> serde_json::Value {
    let info = BuildInfo {
        schema_version: "leone.build-info.v2",
        version: env!("CARGO_PKG_VERSION"),
        source_commit: env!("LEONE_SOURCE_COMMIT"),
        source_tree_dirty: env!("LEONE_SOURCE_DIRTY") == "true",
        source_tree_sha256: env!("LEONE_SOURCE_TREE_SHA256"),
        target: env!("LEONE_BUILD_TARGET"),
        profile: env!("LEONE_BUILD_PROFILE"),
        features: env!("LEONE_BUILD_FEATURES"),
        #[cfg(feature = "metal")]
        metal_shader: {
            let shader = leone_metal::shader_identity();
            serde_json::json!({
                "name": shader.name,
                "sha256": shader.sha256,
                "bytes": shader.bytes,
            })
        },
    };
    serde_json::to_value(info).expect("build info is serializable")
}
