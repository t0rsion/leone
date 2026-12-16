#!/usr/bin/env bash
set -euo pipefail

root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P)
dist=${LEONE_PACKAGE_DIST:-$root/dist}
platform=${LEONE_PACKAGE_PLATFORM:-}
target_override=${LEONE_PACKAGE_TARGET:-}
cargo_bin=${LEONE_CARGO:-${CARGO:-cargo}}
binary_override=${LEONE_RELEASE_BINARY:-}
cargo_target_dir=${CARGO_TARGET_DIR:-$root/target}
case "$cargo_target_dir" in
    /*) ;;
    *) cargo_target_dir="$root/$cargo_target_dir" ;;
esac

usage() {
    echo "usage: package-release.sh [--platform linux-x86_64|darwin-arm64] [--target TRIPLE]" >&2
}

while (($# > 0)); do
    case "$1" in
        --platform)
            (($# >= 2)) || { usage; exit 2; }
            platform=$2
            shift 2
            ;;
        --target)
            (($# >= 2)) || { usage; exit 2; }
            target_override=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage
            exit 2
            ;;
    esac
done

if [[ -z $platform && -n $target_override ]]; then
    case "$target_override" in
        x86_64-unknown-linux-gnu) platform=linux-x86_64 ;;
        aarch64-apple-darwin) platform=darwin-arm64 ;;
        *)
            echo "error: unsupported package target: $target_override" >&2
            exit 1
            ;;
    esac
fi
if [[ -z $platform ]]; then
    case "$(uname -s):$(uname -m)" in
        Linux:x86_64) platform=linux-x86_64 ;;
        Darwin:arm64|Darwin:aarch64) platform=darwin-arm64 ;;
        *)
            echo "error: release packaging supports Linux x86_64 and Darwin arm64" >&2
            exit 1
            ;;
    esac
fi

case "$platform" in
    linux-x86_64)
        rust_target=x86_64-unknown-linux-gnu
        backend=cuda
        expected_features=cuda,default
        cargo_features=()
        binary="$cargo_target_dir/$rust_target/release/leone"
        ;;
    darwin-arm64)
        rust_target=aarch64-apple-darwin
        backend=metal
        expected_features=metal
        cargo_features=(--no-default-features --features metal)
        binary="$cargo_target_dir/$rust_target/release/leone"
        ;;
    *)
        echo "error: unsupported package platform: $platform" >&2
        exit 1
        ;;
esac
if [[ -n $target_override && $target_override != "$rust_target" ]]; then
    echo "error: platform $platform requires target $rust_target" >&2
    exit 1
fi

source_commit=$(git -C "$root" rev-parse HEAD)
if [[ -n $binary_override ]]; then
    if [[ $binary_override == /* ]]; then
        binary=$binary_override
    else
        binary="$root/$binary_override"
    fi
fi

canonicalize_binary_parent() {
    local parent name
    case "$binary" in
        */*)
            parent=${binary%/*}
            name=${binary##*/}
            ;;
        *)
            parent=.
            name=$binary
            ;;
    esac
    [[ -n $parent ]] || parent=/
    parent=$(CDPATH='' cd -- "$parent" && pwd -P) || {
        echo "error: binary parent is unavailable: $binary" >&2
        exit 1
    }
    binary="$parent/$name"
}

ensure_clean_source() {
    if [[ -n $(git -C "$root" status --porcelain --untracked-files=all) ]]; then
        echo "error: release packaging requires a clean source tree" >&2
        exit 2
    fi
    if ! git -C "$root" diff --quiet "$source_commit" -- ||
        ! git -C "$root" diff --cached --quiet; then
        echo "error: release source changed during packaging" >&2
        exit 2
    fi
}

ensure_regular_source() {
    local source=$1
    [[ -f $source && ! -L $source ]] || {
        echo "error: package input is not a regular file: $source" >&2
        exit 1
    }
    local parent=$source
    while [[ $parent == */* ]]; do
        parent=${parent%/*}
        [[ -n $parent ]] || parent=.
        [[ ! -L $parent ]] || {
            echo "error: package input contains a symlink parent: $source" >&2
            exit 1
        }
        [[ $parent != . ]] || break
    done
}

version=$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$root/Cargo.toml" | head -1)
if [[ -z $version ]]; then
    echo "error: workspace version is missing" >&2
    exit 1
fi

ensure_clean_source

if [[ -z $binary_override ]]; then
    if [[ $cargo_bin == */* ]]; then
        [[ -x $cargo_bin ]] || {
            echo "error: cargo executable is not runnable: $cargo_bin; set CARGO or LEONE_CARGO" >&2
            exit 2
        }
    else
        cargo_bin=$(command -v "$cargo_bin" || true)
        [[ -n $cargo_bin && -x $cargo_bin ]] || {
            echo "error: cargo executable is unavailable; set CARGO or LEONE_CARGO to a cargo path" >&2
            exit 2
        }
    fi
fi

epoch=${SOURCE_DATE_EPOCH:-$(git -C "$root" show -s --format=%ct HEAD)}
if [[ ! $epoch =~ ^[0-9]+$ ]]; then
    echo "error: SOURCE_DATE_EPOCH must be an integer" >&2
    exit 1
fi

name="leone-$version-$platform"
plans=()
if [[ $platform == linux-x86_64 ]]; then
    plans=(
        plans/llama3.2-1b-sm89.json
        plans/qwen3-8b-sm89.json
    )
fi
runtime_docs=(
    docs/models.md
    docs/openai-api.md
    docs/oracle.md
    docs/audit.md
    docs/branch-numerics.md
    docs/client-workflow.md
    docs/memory-accounting.md
)
licenses=(LICENSE-APACHE LICENSE-MIT)
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT HUP INT TERM
path_remaps=(
    "--remap-path-prefix=$root=/source/leone"
    "--remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"
    "--remap-path-prefix=${RUSTUP_HOME:-$HOME/.rustup}=/rustup"
)
release_rustflags="${RUSTFLAGS:-}"
for remap in "${path_remaps[@]}"; do
    release_rustflags+=" ${remap}"
done

run_build() {
    if [[ -n ${LEONE_BUILD_CPUSET:-} && $(command -v taskset || true) ]]; then
        taskset -c "$LEONE_BUILD_CPUSET" "$@"
    else
        "$@"
    fi
}

copy_files() {
    local destination=$1
    shift
    local source
    for source in "$@"; do
        ensure_regular_source "$source"
        cp "$source" "$destination/"
    done
}

build() {
    if [[ -n $binary_override ]]; then
        return
    fi
    local -a command=("$cargo_bin" build --release -p leone-cli --locked --target "$rust_target")
    if ((${#cargo_features[@]} > 0)); then
        command+=("${cargo_features[@]}")
    fi
    if [[ $platform == darwin-arm64 ]]; then
        CFLAGS="${CFLAGS:-} -ffile-prefix-map=$root=/source/c -fdebug-prefix-map=$root=/source/c" \
            CXXFLAGS="${CXXFLAGS:-} -ffile-prefix-map=$root=/source/c -fdebug-prefix-map=$root=/source/c" \
            OBJCFLAGS="${OBJCFLAGS:-} -ffile-prefix-map=$root=/source/objc -fdebug-prefix-map=$root=/source/objc" \
            RUSTFLAGS="$release_rustflags" run_build "${command[@]}"
    else
        RUSTFLAGS="$release_rustflags" run_build "${command[@]}"
    fi
    ensure_clean_source
}

validate_prebuilt() {
    if [[ -z $binary_override ]]; then
        return 0
    fi
    local build_info
    if ! build_info=$("$binary" --build-info); then
        echo "error: prebuilt binary did not report build info" >&2
        exit 2
    fi
    if ! LEONE_BUILD_INFO="$build_info" python3 - \
        "$source_commit" "$version" "$rust_target" "$expected_features" <<'PY'
import json
import os
import sys

try:
    info = json.loads(os.environ["LEONE_BUILD_INFO"])
except (KeyError, json.JSONDecodeError):
    raise SystemExit(1)

expected = {
    "schema_version": "leone.build-info.v2",
    "version": sys.argv[2],
    "source_commit": sys.argv[1],
    "source_tree_dirty": False,
    "target": sys.argv[3],
    "profile": "release",
    "features": sys.argv[4],
}
if any(info.get(key) != value for key, value in expected.items()):
    raise SystemExit(1)
PY
    then
        echo "error: prebuilt binary is not a clean build of HEAD" >&2
        exit 2
    fi
}

manifest() {
    local artifact=$1
    local output="$stage/$artifact/MANIFEST.sha256"
    python3 "$root/packaging/write-manifest.py" "$stage/$artifact" "$output"
}

archive() {
    local artifact=$1
    local output="$dist/$artifact.tar.gz"
    python3 "$root/packaging/make-archive.py" "$stage" "$artifact" "$output" "$epoch"
    (
        cd "$dist"
        "$root/packaging/checksum.sh" "$(basename "$output")" >"$(basename "$output").sha256"
    )
}

cd "$root"
ensure_clean_source
build
canonicalize_binary_parent
ensure_regular_source "$binary"
validate_prebuilt
ensure_regular_source packaging/install.sh
ensure_regular_source packaging/checksum.sh
ensure_regular_source packaging/README.md
ensure_regular_source packaging/compatibility.json
ensure_regular_source scripts/check-branches.py
for runtime_doc in "${runtime_docs[@]}"; do
    ensure_regular_source "$runtime_doc"
done

mkdir -p "$stage/$name/bin" "$stage/$name/docs" "$stage/$name/tools"
if ((${#plans[@]} > 0)); then
    mkdir -p "$stage/$name/plans"
    copy_files "$stage/$name/plans" "${plans[@]}"
fi
install -m 0755 "$binary" "$stage/$name/bin/leone"
install -m 0755 packaging/install.sh "$stage/$name/install.sh"
install -m 0755 packaging/checksum.sh "$stage/$name/tools/checksum.sh"
install -m 0755 scripts/check-branches.py "$stage/$name/tools/check-branches.py"
cp packaging/README.md packaging/compatibility.json "$stage/$name/"
printf '%s\n' "$rust_target" >"$stage/$name/archive-target"
chmod 0644 "$stage/$name/archive-target"
python3 packaging/write-package-info.py \
    --package "$stage/$name/package-info.json" \
    --environment "$stage/$name/environment.json" \
    --version "$version" --platform "$platform" --target "$rust_target" \
    --backend "$backend" --epoch "$epoch"
copy_files "$stage/$name/docs" "${runtime_docs[@]}"
copy_files "$stage/$name" "${licenses[@]}"

manifest "$name"
mkdir -p "$dist"
archive "$name"

printf '%s\n' "$dist/$name.tar.gz"
