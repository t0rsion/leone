#!/usr/bin/env bash
set -euo pipefail

repo=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd -P)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
fixture="$tmp/fixture"
mkdir -p "$fixture/scripts" "$fixture/metal" "$fixture/crate/src" "$fixture/crate/tests"
cp "$repo/scripts/check-rust-complexity.sh" "$fixture/scripts/"

# Prints a Rust function whose cyclomatic complexity is branches + 1.
rust_function() {
  local name=$1 branches=$2 indent=${3:-}
  printf '%sfn %s(value: u32) -> u32 {\n' "$indent" "$name"
  printf '%s    let mut result = value;\n' "$indent"
  for branch in $(seq 1 "$branches"); do
    printf '%s    if result == %d { result += 1; }\n' "$indent" "$branch"
  done
  printf '%s    result\n%s}\n' "$indent" "$indent"
}

metal_kernel() {
  local name=$1 branches=$2
  printf '%s\n' \
    '' \
    "kernel void $name(" \
    '    device uint *values [[buffer(0)]],' \
    '    uint index [[thread_position_in_grid]]) {' \
    '    uint value = values[index];'
  for branch in $(seq 1 "$branches"); do
    printf '    if (value == %d) { value += 1; }\n' "$branch"
  done
  printf '%s\n' \
    '    values[index] = value;' \
    '}'
}

run_gate() {
  (cd "$fixture" && env -u LEONE_SWIFTLINT_BIN scripts/check-rust-complexity.sh) >"$1" 2>&1
}

expect_pass() {
  local output=$1 message=$2
  if ! run_gate "$output"; then
    cat "$output" >&2
    echo "$message" >&2
    exit 1
  fi
}

{
  printf '%s\n' \
    '#include <metal_stdlib>' \
    'using namespace metal;' \
    '' \
    'kernel void simple_kernel(' \
    '    device uint *values [[buffer(0)]],' \
    '    uint index [[thread_position_in_grid]]) {' \
    '    values[index] += 1;' \
    '}'
} >"$fixture/metal/kernels.metal"

git -C "$fixture" init -q
git -C "$fixture" add scripts/check-rust-complexity.sh metal/kernels.metal
fixture_email=fixture
fixture_email+="@example.invalid"
git -C "$fixture" -c user.email="$fixture_email" -c user.name=fixture commit -qm fixture

output="$tmp/simple-output"
expect_pass "$output" "expected the Metal fixture with one attributed kernel to pass"
grep -F 'source category=metal files=1 functions=1' "$output" >/dev/null
grep -F 'metal(cpp)' "$output" >/dev/null

metal_kernel watched_kernel 11 >>"$fixture/metal/kernels.metal"
{
  printf '%s\n' 'pub mod helpers;' ''
  rust_function watched_library 11
  printf '%s\n' '' '#[cfg(test)]' 'mod tests {'
  rust_function inline_test_helper 16 '    '
  printf '%s\n' '}' '' '#[cfg(test)]' 'mod heavy_tests;'
} >"$fixture/crate/src/lib.rs"
rust_function test_module_helper 16 >"$fixture/crate/src/heavy_tests.rs"
rust_function library_helper 3 >"$fixture/crate/src/helpers.rs"
rust_function integration_helper 16 >"$fixture/crate/tests/integration.rs"
git -C "$fixture" add metal crate

output="$tmp/watch-output"
expect_pass "$output" "expected complexity 11 through 15 and exempt tests to pass"
grep -F 'source category=metal files=1 functions=2' "$output" >/dev/null
grep -F 'watch_11_15=2 split_16_plus=0' "$output" >/dev/null
grep -F 'tests_exempt=3' "$output" >/dev/null
grep -F 'inline_modules=1 module_files=1' "$output" >/dev/null
grep -F 'watched_kernel [metal]' "$output" >/dev/null
grep -F 'watched_library [rust]' "$output" >/dev/null
grep -F 'cyclomatic complexity gate passed (maximum=15)' "$output" >/dev/null
if grep -E 'inline_test_helper|test_module_helper|integration_helper' "$output" >/dev/null; then
  cat "$output" >&2
  echo "expected test functions to stay out of the watch list" >&2
  exit 1
fi

metal_kernel branchy_kernel 16 >>"$fixture/metal/kernels.metal"
{
  printf '\n'
  rust_function branchy_library 16
  printf '%s\n' '' '#[cfg(any(test, feature = "fixtures"))]' 'mod fixtures {'
  rust_function branchy_fixture 16 '    '
  printf '%s\n' '}'
} >>"$fixture/crate/src/lib.rs"
git -C "$fixture" add metal crate

output="$tmp/branch-output"
if run_gate "$output"; then
  cat "$output" >&2
  echo "expected library functions above 15 to fail" >&2
  exit 1
fi
grep -F 'cyclomatic complexity exceeds 15 in 3 functions' "$output" >/dev/null
grep -F 'branchy_kernel [metal]' "$output" >/dev/null
grep -F 'branchy_library [rust]' "$output" >/dev/null
grep -F 'branchy_fixture [rust]' "$output" >/dev/null

if [[ "$(uname -s)" != Darwin ]] && ! command -v swiftlint >/dev/null 2>&1; then
  git -C "$fixture" rm -rq --cached metal crate
  rm -r "$fixture/metal" "$fixture/crate"
  printf '%s\n' 'func simple() -> Int {' '  return 0' '}' >"$fixture/simple.swift"
  git -C "$fixture" add simple.swift
  output="$tmp/swift-output"
  expect_pass "$output" "expected tracked Swift without SwiftLint to skip, not fail"
  grep -F 'swift coverage=skipped files=1' "$output" >/dev/null
  grep -F 'Swift skipped: SwiftLint not found' "$output" >/dev/null
fi

echo "complexity gate fixtures passed"
