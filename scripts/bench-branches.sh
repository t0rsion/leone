#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/bench-branches.sh [model.gguf]

Runs `leone bench branches` on CUDA (5 branches, 1024 decode tokens, F16 KV)
at each context and prints its result lines under the build commit, the model
SHA-256, and the GPU. Writes no files.
Each run holds /tmp/leone-gpu.lock and runs on cores 0-3,12-15.

Environment:
  LEONE     Binary. Default: target/release/leone. Builds nothing.
  REPS      Repetitions per context. Default: 5.
  CONTEXTS  Context tokens. Default: "8192 32768 131072".
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    -*) usage >&2; exit 2 ;;
esac
cd "$(dirname -- "$0")/.."
model=$(realpath -- "${1:-models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf}")
leone=$(realpath -- "${LEONE:-target/release/leone}")
corpus=$PWD/corpus/quality-long-v3.txt
for file in "$leone" "$model"; do
    [[ -f $file ]] || { echo "error: missing $file" >&2; exit 1; }
done

build=$("$leone" --build-info)
echo "commit: $(jq -r '.source_commit' <<<"$build") (dirty: $(jq -r '.source_tree_dirty' <<<"$build"))"
echo "model: $(basename -- "$model") sha256 $(sha256sum -- "$model" | cut -d' ' -f1)"
echo "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
for context in ${CONTEXTS:-8192 32768 131072}; do
    flock /tmp/leone-gpu.lock taskset -c 0-3,12-15 "$leone" bench branches \
        -m "$model" --backend cuda --context "$context" --branches 5 \
        --decode-tokens 1024 --repetitions "${REPS:-5}" --kv f16 \
        --corpus "$corpus"
done
