#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/check.sh [--gpu]

Runs rustfmt, clippy, the workspace tests, rustdoc, and the Python tests on
cores 16-31.

--gpu also runs the ignored tests in release mode under /tmp/leone-gpu.lock.
It runs every test binary (--no-fail-fast). It needs an idle CUDA GPU, the
models those tests name, and three files:
  LEONE_CORE_MATH_EXP_WC, LEONE_CORE_MATH_LOG_WC  CORE-MATH worst-case files
  LEONE_E4_LOGITS                                 leone eval logits of 8192 Qwen3.5 tokens
LEONE_CUDA_DIAGNOSTIC_MODEL defaults to models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf.
leone-metal is excluded: its ignored tests need an Apple GPU. exhaustive_f32_cpu_math
is skipped: it runs for hours, in partitions set by LEONE_CPU_MATH_START and _END.
EOF
}

gpu=0
case "${1:-}" in
    "") ;;
    --gpu) gpu=1 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
cd "$(dirname -- "$0")/.."
cpu=(taskset -c 16-31)

"${cpu[@]}" cargo +1.92 fmt --all --check
"${cpu[@]}" cargo +1.92 clippy --workspace --all-targets -- -D warnings
"${cpu[@]}" cargo +1.92 test --workspace
RUSTDOCFLAGS="-D warnings" "${cpu[@]}" cargo +1.92 doc --workspace --no-deps
"${cpu[@]}" python3 -m unittest discover -s tests

if ((gpu)); then
    for fixture in LEONE_CORE_MATH_EXP_WC LEONE_CORE_MATH_LOG_WC LEONE_E4_LOGITS; do
        [[ -f ${!fixture:-} ]] || { echo "error: set $fixture to an existing file" >&2; exit 2; }
    done
    diagnostic=$(mktemp)
    trap 'rm -f "$diagnostic"' EXIT
    LEONE_CUDA_DIAGNOSTIC_MODEL=${LEONE_CUDA_DIAGNOSTIC_MODEL:-$PWD/models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf} \
    LEONE_CUDA_DIAGNOSTIC_OUTPUT=$diagnostic \
        flock /tmp/leone-gpu.lock "${cpu[@]}" cargo +1.92 test --release --workspace \
        --exclude leone-metal --no-fail-fast -- --ignored --test-threads=1 --skip exhaustive_f32_cpu_math
fi
