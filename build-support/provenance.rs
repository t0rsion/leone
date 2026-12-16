//! Build identity that `leone --build-info`, `leone bench`, and quality records embed.
//!
//! `emit` sets `LEONE_SOURCE_COMMIT`, `LEONE_SOURCE_DIRTY`, `LEONE_SOURCE_TREE_SHA256`,
//! `LEONE_BUILD_TARGET`, `LEONE_BUILD_PROFILE`, and `LEONE_BUILD_FEATURES`. Outside a Git
//! checkout whose top level is `root`, the commit and the tree digest are `unknown` and the
//! dirty flag is `true`.

use sha2::{Digest, Sha256};
use std::env;
use std::fs;
use std::path::Path;
use std::process::Command;

const UNKNOWN: &str = "unknown";
/// Repository paths that the dirty flag and the tree digest cover.
const SOURCE_PATHS: [&str; 8] = [
    "Cargo.toml",
    "Cargo.lock",
    "crates",
    "fixtures",
    ".cargo",
    "rust-toolchain",
    "rust-toolchain.toml",
    "build-support",
];

pub fn emit(root: &Path) {
    watch_sources(root);
    let checkout = is_checkout_root(root);
    if checkout {
        watch_git_head(root);
    }
    let commit = checkout.then(|| source_commit(root)).flatten();
    let tree = commit.as_ref().and_then(|_| source_tree_sha256(root));
    let dirty = tree.is_none() || source_dirty(root);
    emit_value("LEONE_SOURCE_COMMIT", commit.as_deref().unwrap_or(UNKNOWN));
    emit_value("LEONE_SOURCE_DIRTY", if dirty { "true" } else { "false" });
    emit_value(
        "LEONE_SOURCE_TREE_SHA256",
        tree.as_deref().unwrap_or(UNKNOWN),
    );
    emit_value("LEONE_BUILD_TARGET", &cargo_value("TARGET"));
    emit_value("LEONE_BUILD_PROFILE", &cargo_value("PROFILE"));
    emit_value("LEONE_BUILD_FEATURES", &feature_list());
}

// Cargo reruns a script that names a missing path on every build, so only existing paths
// are watched. Naming any path also stops Cargo from watching the whole package.
fn watch_sources(root: &Path) {
    for relative in SOURCE_PATHS {
        watch_if_exists(&root.join(relative));
    }
}

// The commit changes only through HEAD, the branch it names, or `packed-refs`. A branch
// that exists only in `packed-refs` gains a loose file on its next commit; `logs/HEAD`
// records that commit, so it is watched too. The index is not watched: `git status`
// rewrites it without changing the commit or the dirty flag.
fn watch_git_head(root: &Path) {
    let mut names = vec![
        "HEAD".to_owned(),
        "logs/HEAD".to_owned(),
        "packed-refs".to_owned(),
    ];
    names.extend(git_text(root, &["symbolic-ref", "-q", "HEAD"]));
    for name in names {
        if let Some(path) = git_text(root, &["rev-parse", "--git-path", &name]) {
            watch_if_exists(&root.join(path));
        }
    }
}

fn watch_if_exists(path: &Path) {
    if path.exists() {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

// A source archive unpacked inside another repository must not take that repository's
// commit.
fn is_checkout_root(root: &Path) -> bool {
    let Some(top) = git_text(root, &["rev-parse", "--show-toplevel"]) else {
        return false;
    };
    match (fs::canonicalize(top), fs::canonicalize(root)) {
        (Ok(top), Ok(root)) => top == root,
        _ => false,
    }
}

fn source_commit(root: &Path) -> Option<String> {
    let commit = git_text(root, &["rev-parse", "--verify", "--quiet", "HEAD^{commit}"])?;
    (commit.len() == 40 && commit.bytes().all(|byte| byte.is_ascii_hexdigit())).then_some(commit)
}

fn source_dirty(root: &Path) -> bool {
    let arguments = with_source_paths(&["status", "--porcelain=v1", "--untracked-files=all"]);
    git_bytes(root, &arguments).is_none_or(|status| !status.is_empty())
}

// The digest covers the tracked and untracked files under SOURCE_PATHS: the file count,
// then each path and its bytes, sorted by path, each prefixed by its u64 little-endian
// length. An ignored file under SOURCE_PATHS makes the digest unknown, because the build
// can read it and the digest cannot name it.
fn source_tree_sha256(root: &Path) -> Option<String> {
    if has_ignored_sources(root)? {
        return None;
    }
    let listed = with_source_paths(&[
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
    ]);
    let listing = git_bytes(root, &listed)?;
    let mut paths = nul_separated(&listing);
    paths.sort_unstable();
    let mut hasher = Sha256::new();
    hasher.update((paths.len() as u64).to_le_bytes());
    for path in paths {
        let bytes = fs::read(root.join(std::str::from_utf8(path).ok()?)).ok()?;
        update_length_prefixed(&mut hasher, path);
        update_length_prefixed(&mut hasher, &bytes);
    }
    Some(
        hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
    )
}

fn has_ignored_sources(root: &Path) -> Option<bool> {
    let arguments = with_source_paths(&[
        "ls-files",
        "-z",
        "--others",
        "--ignored",
        "--exclude-standard",
    ]);
    Some(!nul_separated(&git_bytes(root, &arguments)?).is_empty())
}

fn with_source_paths<'a>(command: &[&'a str]) -> Vec<&'a str> {
    let mut arguments = command.to_vec();
    arguments.push("--");
    arguments.extend(SOURCE_PATHS);
    arguments
}

fn nul_separated(bytes: &[u8]) -> Vec<&[u8]> {
    bytes
        .split(|byte| *byte == 0)
        .filter(|path| !path.is_empty())
        .collect()
}

fn update_length_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn cargo_value(name: &str) -> String {
    env::var(name)
        .ok()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| UNKNOWN.to_owned())
}

fn feature_list() -> String {
    let mut features: Vec<String> = env::vars()
        .filter(|(_, value)| value == "1")
        .filter_map(|(name, _)| {
            name.strip_prefix("CARGO_FEATURE_")
                .map(str::to_ascii_lowercase)
        })
        .collect();
    features.sort_unstable();
    if features.is_empty() {
        "none".to_owned()
    } else {
        features.join(",")
    }
}

fn git_text(root: &Path, arguments: &[&str]) -> Option<String> {
    let output = git_bytes(root, arguments)?;
    Some(String::from_utf8(output).ok()?.trim().to_owned())
}

fn git_bytes(root: &Path, arguments: &[&str]) -> Option<Vec<u8>> {
    let output = Command::new("git")
        .current_dir(root)
        .args(arguments)
        .output()
        .ok()?;
    output.status.success().then_some(output.stdout)
}

fn emit_value(name: &str, value: &str) {
    println!("cargo:rustc-env={name}={value}");
}
