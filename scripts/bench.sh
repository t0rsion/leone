#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: scripts/bench.sh [model.gguf]

Prints single-stream prefill and decode throughput of `leone generate` as a
table with the build commit, the model SHA-256, and the GPU. Writes no files.
Each run holds /tmp/leone-gpu.lock and runs on cores 0-3,12-15.

Environment:
  LEONE        Binary. Default: target/release/leone. Builds nothing.
  REPS         Runs. Default: 5.
  TOKENS       Decode tokens per run. Default: 128.
  PROMPT_FILE  Prompt text. Default: benchmarks/single-stream-qwen35-prompt.txt
               (8197 Qwen3.5 tokens).
  LLAMA_BENCH  llama-bench binary. When set, also prints llama.cpp prefill and
               decode rows for PROMPT_TOKENS (default 8197) and TOKENS.
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    -*) usage >&2; exit 2 ;;
esac
cd "$(dirname -- "$0")/.."
model=${1:-models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf}
leone=${LEONE:-target/release/leone}
reps=${REPS:-5}
tokens=${TOKENS:-128}
prompt_file=${PROMPT_FILE:-benchmarks/single-stream-qwen35-prompt.txt}
for file in "$leone" "$model" "$prompt_file"; do
    [[ -f $file ]] || { echo "error: missing $file" >&2; exit 1; }
done

gpu() {
    flock /tmp/leone-gpu.lock taskset -c 0-3,12-15 "$@"
}

# Command substitution drops the trailing newline, as the prompt fixture expects.
prompt=$(cat -- "$prompt_file")
build=$("$leone" --build-info)
echo "commit: $(jq -r '.source_commit' <<<"$build") (dirty: $(jq -r '.source_tree_dirty' <<<"$build"))"
echo "model: $(basename -- "$model") sha256 $(sha256sum -- "$model" | cut -d' ' -f1)"
echo "gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
echo "prompt: $prompt_file, decode tokens: $tokens"
echo
echo "| run | prefill tok/s | decode tok/s |"
echo "|---|---|---|"
for run in $(seq "$reps"); do
    stats=$(gpu "$leone" generate -m "$model" -p "$prompt" -n "$tokens" 2>&1 >/dev/null) || {
        printf '%s\n' "$stats" >&2
        exit 1
    }
    prefill=$(sed -n 's/^prefill: \([0-9.]*\) tok\/s$/\1/p' <<<"$stats")
    decode=$(sed -n 's/^decode: \([0-9.]*\) tok\/s$/\1/p' <<<"$stats")
    echo "| $run | ${prefill:-unavailable} | ${decode:-unavailable} |"
done

if [[ -n ${LLAMA_BENCH:-} ]]; then
    echo
    echo "| llama.cpp build | test | tok/s mean | tok/s stddev |"
    echo "|---|---|---|---|"
    gpu "$LLAMA_BENCH" -m "$model" -p "${PROMPT_TOKENS:-8197}" -n "$tokens" -r "$reps" -ngl 99 -o json |
        jq -r '.[] | "| \(.build_commit) | \(if .n_gen > 0 then "tg\(.n_gen)" else "pp\(.n_prompt)" end) | \(.avg_ts) | \(.stddev_ts) |"'
fi
