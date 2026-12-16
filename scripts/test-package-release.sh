#!/usr/bin/env bash
set -euo pipefail

source_repo=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P)
if ! git -C "$source_repo" diff --quiet || ! git -C "$source_repo" diff --cached --quiet; then
    echo "packaging fixtures require a clean source commit" >&2
    exit 2
fi
temporary=$(mktemp -d)
repo="$temporary/source"
cleanup() {
    git -C "$source_repo" worktree remove --force "$repo" >/dev/null 2>&1 || true
    rm -rf "$temporary"
}
trap cleanup EXIT HUP INT TERM
# The fake compiler writes target binaries, so it needs a disposable checkout.
git -C "$source_repo" worktree add --quiet --detach "$repo" HEAD
fixture="$repo/tests/fixtures"
version=$(sed -n 's/^version = "\([^"]*\)"/\1/p' "$repo/Cargo.toml" | head -1)
ln -s "$fixture/fake-cargo" "$temporary/cargo"

PATH="$temporary:$PATH" \
LEONE_FAKE_BINARY="$fixture/fake-leone" \
LEONE_FAKE_CARGO_LOG="$temporary/linux-cargo-args" \
LEONE_PACKAGE_DIST="$temporary/linux-dist" \
SOURCE_DATE_EPOCH=1700000000 \
CARGO="$temporary/cargo" \
    "$repo/scripts/package-release.sh" --platform linux-x86_64 >/dev/null

mkdir "$temporary/linux-target-real"
ln -s "$temporary/linux-target-real" "$temporary/linux-target"
PATH="$temporary:$PATH" \
LEONE_FAKE_BINARY="$fixture/fake-leone" \
LEONE_FAKE_CARGO_LOG="$temporary/linux-cargo-args-second" \
LEONE_PACKAGE_DIST="$temporary/linux-dist-second" \
SOURCE_DATE_EPOCH=1700000000 \
CARGO_TARGET_DIR="$temporary/linux-target" \
CARGO_BUILD_TARGET=x86_64-unknown-linux-gnu \
CARGO="$temporary/cargo" \
    "$repo/scripts/package-release.sh" --platform linux-x86_64 >/dev/null

cmp "$temporary/linux-dist/leone-$version-linux-x86_64.tar.gz" \
    "$temporary/linux-dist-second/leone-$version-linux-x86_64.tar.gz"
cmp "$temporary/linux-dist/leone-$version-linux-x86_64.tar.gz.sha256" \
    "$temporary/linux-dist-second/leone-$version-linux-x86_64.tar.gz.sha256"

prebuilt="$temporary/prebuilt-leone"
commit=$(git -C "$repo" rev-parse HEAD)
cat >"$prebuilt" <<EOF
#!/bin/sh
set -eu
case "\${1:-}" in
    --version) printf 'leone fixture\\n' ;;
    --build-info) printf '{"schema_version":"leone.build-info.v2","version":"$version","source_commit":"$commit","source_tree_dirty":false,"target":"x86_64-unknown-linux-gnu","profile":"release","features":"cuda,default"}\\n' ;;
    *) printf 'fixture binary\\n' ;;
esac
EOF
chmod 0755 "$prebuilt"
PATH="$temporary:$PATH" \
LEONE_RELEASE_BINARY="$prebuilt" \
LEONE_CARGO="$temporary/missing-cargo" \
LEONE_FAKE_CARGO_LOG="$temporary/prebuilt-cargo-log" \
LEONE_PACKAGE_DIST="$temporary/prebuilt-dist" \
SOURCE_DATE_EPOCH=1700000000 \
    "$repo/scripts/package-release.sh" --platform linux-x86_64 >/dev/null
test ! -e "$temporary/prebuilt-cargo-log"

bad_prebuilt="$temporary/bad-prebuilt-leone"
cat >"$bad_prebuilt" <<EOF
#!/bin/sh
set -eu
case "\${1:-}" in
    --build-info) printf '{"schema_version":"leone.build-info.v2","version":"$version","source_commit":"$commit","source_tree_dirty":true,"target":"x86_64-unknown-linux-gnu","profile":"release","features":"cuda,default"}\\n' ;;
    *) printf 'fixture binary\\n' ;;
esac
EOF
chmod 0755 "$bad_prebuilt"
if LEONE_RELEASE_BINARY="$bad_prebuilt" \
    LEONE_CARGO="$temporary/missing-cargo" \
    LEONE_PACKAGE_DIST="$temporary/bad-prebuilt-dist" \
    SOURCE_DATE_EPOCH=1700000000 \
    "$repo/scripts/package-release.sh" --platform linux-x86_64 \
    >"$temporary/bad-prebuilt-output" 2>&1; then
    echo "invalid prebuilt provenance was accepted" >&2
    exit 1
fi
grep -F 'not a clean build of HEAD' "$temporary/bad-prebuilt-output" >/dev/null

wrong_target="$temporary/wrong-target-leone"
sed 's/x86_64-unknown-linux-gnu/aarch64-apple-darwin/' "$prebuilt" >"$wrong_target"
chmod 0755 "$wrong_target"
if LEONE_RELEASE_BINARY="$wrong_target" \
    LEONE_CARGO="$temporary/missing-cargo" \
    LEONE_PACKAGE_DIST="$temporary/wrong-target-dist" \
    SOURCE_DATE_EPOCH=1700000000 \
    "$repo/scripts/package-release.sh" --platform linux-x86_64 \
    >"$temporary/wrong-target-output" 2>&1; then
    echo "wrong prebuilt target was accepted" >&2
    exit 1
fi
grep -F 'not a clean build of HEAD' "$temporary/wrong-target-output" >/dev/null

linux_archive="$temporary/linux-dist/leone-$version-linux-x86_64.tar.gz"
linux_extract="$temporary/linux-extract"
mkdir "$linux_extract"
tar -xzf "$linux_archive" -C "$linux_extract"
linux_runtime="$linux_extract/leone-$version-linux-x86_64"
test -d "$linux_runtime/plans"
test -f "$linux_runtime/plans/llama3.2-1b-sm89.json"
test -f "$linux_runtime/plans/qwen3-8b-sm89.json"
test -x "$linux_runtime/tools/check-branches.py"
test -f "$linux_runtime/docs/audit.md"
test -f "$linux_runtime/docs/branch-numerics.md"
grep -Fx -- '--target' "$temporary/linux-cargo-args" >/dev/null
grep -Fx -- 'x86_64-unknown-linux-gnu' "$temporary/linux-cargo-args" >/dev/null
(cd "$linux_runtime" && tools/checksum.sh -c --quiet MANIFEST.sha256)
test ! -e "$linux_runtime/receipts"
grep -F '"backend": "cuda"' "$linux_runtime/package-info.json" >/dev/null
grep -F '"target": "x86_64-unknown-linux-gnu"' "$linux_runtime/package-info.json" >/dev/null
grep -F '"workload": "concurrent-branch-text"' "$linux_runtime/compatibility.json" >/dev/null
grep -F '"qwen3.5"' "$linux_runtime/compatibility.json" >/dev/null
grep -F '"Q8_0"' "$linux_runtime/compatibility.json" >/dev/null
grep -F '"default_features": true' "$linux_runtime/compatibility.json" >/dev/null
grep -F 'Serve chat completions' "$linux_runtime/README.md" >/dev/null

PATH="$temporary:$PATH" \
LEONE_FAKE_BINARY="$fixture/fake-leone" \
LEONE_FAKE_CARGO_LOG="$temporary/cargo-args" \
LEONE_PACKAGE_DIST="$temporary/dist" \
SOURCE_DATE_EPOCH=1700000000 \
CARGO="$temporary/cargo" \
    "$repo/scripts/package-release.sh" --platform darwin-arm64 >/dev/null

PATH="$temporary:$PATH" \
LEONE_FAKE_BINARY="$fixture/fake-leone" \
LEONE_FAKE_CARGO_LOG="$temporary/cargo-args-second" \
LEONE_PACKAGE_DIST="$temporary/dist-second" \
SOURCE_DATE_EPOCH=1700000000 \
CARGO_TARGET_DIR="$temporary/darwin-target" \
CARGO="$temporary/cargo" \
    "$repo/scripts/package-release.sh" --platform darwin-arm64 >/dev/null

cmp "$temporary/dist/leone-$version-darwin-arm64.tar.gz" \
    "$temporary/dist-second/leone-$version-darwin-arm64.tar.gz"
cmp "$temporary/dist/leone-$version-darwin-arm64.tar.gz.sha256" \
    "$temporary/dist-second/leone-$version-darwin-arm64.tar.gz.sha256"

grep -Fx -- '--target' "$temporary/cargo-args" >/dev/null
grep -Fx -- 'aarch64-apple-darwin' "$temporary/cargo-args" >/dev/null
grep -Fx -- '--no-default-features' "$temporary/cargo-args" >/dev/null
grep -Fx -- '--features' "$temporary/cargo-args" >/dev/null
grep -Fx -- 'metal' "$temporary/cargo-args" >/dev/null

archive="$temporary/dist/leone-$version-darwin-arm64.tar.gz"
extract="$temporary/extract"
mkdir "$extract"
tar -xzf "$archive" -C "$extract"
runtime="$extract/leone-$version-darwin-arm64"
grep -F '"backend": "metal"' "$runtime/package-info.json" >/dev/null
grep -F '"target": "aarch64-apple-darwin"' "$runtime/package-info.json" >/dev/null
grep -F '"signature": null' "$runtime/package-info.json" >/dev/null
grep -F '"default_features": false' "$runtime/compatibility.json" >/dev/null
test ! -d "$runtime/plans"
host=$(uname -s):$(uname -m)
case "$host" in
    Linux:x86_64)
        native_runtime=$linux_runtime
        foreign_runtime=$runtime
        ;;
    Darwin:arm64|Darwin:aarch64)
        native_runtime=$runtime
        foreign_runtime=$linux_runtime
        ;;
    *)
        echo "packaging fixture does not support host $host" >&2
        exit 2
        ;;
esac
PREFIX="$temporary/install" "$native_runtime/install.sh" >/dev/null
test -x "$temporary/install/bin/leone"
test "$("$temporary/install/bin/leone" --version)" = 'leone fixture'
test -x "$temporary/install/share/leone/tools/check-branches.py"
cmp "$native_runtime/compatibility.json" "$temporary/install/share/leone/compatibility.json"
test -f "$temporary/install/share/leone/docs/audit.md"
test -f "$temporary/install/share/leone/docs/branch-numerics.md"
grep -F 'Serve chat completions' "$temporary/install/share/leone/README.md" >/dev/null

foreign_prefix="$temporary/foreign-install"
mkdir "$foreign_prefix"
printf 'sentinel\n' >"$foreign_prefix/sentinel"
if PREFIX="$foreign_prefix" "$foreign_runtime/install.sh" \
    >"$temporary/foreign-install-output" 2>&1; then
    echo "foreign archive was installed" >&2
    exit 1
fi
grep -F 'does not match host' "$temporary/foreign-install-output" >/dev/null
test "$(cat "$foreign_prefix/sentinel")" = sentinel
test ! -e "$foreign_prefix/bin"

dirty_marker="$repo/tests/fixtures/.package-release-dirty"
printf 'dirty\n' >"$dirty_marker"
if PATH="$temporary:$PATH" \
    LEONE_FAKE_BINARY="$fixture/fake-leone" \
    LEONE_PACKAGE_DIST="$temporary/dirty-dist" \
    CARGO="$temporary/cargo" \
    "$repo/scripts/package-release.sh" --platform darwin-arm64 \
    >"$temporary/dirty-output" 2>&1; then
    echo "dirty source tree was accepted" >&2
    exit 1
fi
grep -F 'requires a clean source tree' "$temporary/dirty-output" >/dev/null
rm -f "$dirty_marker"

echo "Native packaging fixtures passed"
