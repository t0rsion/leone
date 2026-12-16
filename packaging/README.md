# Leone binary archive

| Archive | Backend | Runtime requirement |
|---|---|---|
| `leone-VERSION-linux-x86_64.tar.gz` | CUDA | NVIDIA CUDA 13, cuBLAS, and glibc 2.39 or newer |
| `leone-VERSION-darwin-arm64.tar.gz` | Metal | Apple silicon and macOS |

Archives are unsigned. The adjacent `.sha256` file and the manifest check
content. They do not identify the publisher.

From the extracted directory, verify the files and check the binary.

```sh
tools/checksum.sh -c MANIFEST.sha256
./bin/leone --build-info
```

## Check five branches

The branch example uses AtomicChat's Qwen3.5-9B Q4_K_M. The model ID and
SHA-256 are in `compatibility.json` under `branching`.

```sh
./bin/leone pull qwen3.5:9b-atomicchat
python3 tools/check-branches.py qwen3.5:9b-atomicchat --keep trial
./bin/leone audit check -m qwen3.5:9b-atomicchat trial/receipts/audit
```

If you have a local Qwen3.5-9B GGUF, use its path for both checks.

```sh
python3 tools/check-branches.py ./model.gguf --keep local-trial
./bin/leone audit check -m ./model.gguf local-trial/receipts/audit
```

The checker uses Python's standard library. It sends five seeded choices,
cancels one, compares the others with solo requests, restarts them, and
replays the saved logit digests. Use a new `--keep` directory for each run.
Saved token IDs can reveal prompts and replies.

## Install for one user

If upgrading from v0.4, keep the old binary, store, and plans for rollback.
Unset `LEONE_PLAN` and use a new `--session-store` directory.

```sh
PREFIX="$HOME/.local" ./install.sh
export PATH="$HOME/.local/bin:$PATH"
leone --version
```

The installer copies the binary to `$PREFIX/bin` and the checker, metadata,
and guides to `$PREFIX/share/leone`. It leaves shell startup files unchanged.

After the default install, check the cached model from any directory.

```sh
python3 "$HOME/.local/share/leone/tools/check-branches.py" qwen3.5:9b-atomicchat
```

## Serve chat completions

Start a local server with the cached model.

```sh
leone run qwen3.5:9b-atomicchat --serve \
  --bind 127.0.0.1:8080 --sessions 8 --session-store .leone-sessions
```

Send a chat request from another terminal.

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"leone","messages":[{"role":"user","content":"Define KV reuse."}]}'
```

The server binds to loopback by default. It has no authentication or TLS.
See `docs/openai-api.md` for streaming, sessions, receipts, and limits.

## Runtime requirements

The Linux binary dynamically links `libcudart.so.13`, `libcublasLt.so.13`,
and `libcublas.so.13`. Install the CUDA 13 runtime and make those libraries
visible to the dynamic loader. For a nonstandard CUDA installation, set
`LD_LIBRARY_PATH` to its `lib64` directory before starting `leone`. The
archive build uses the Ubuntu 24.04 glibc 2.39 baseline.

The Linux archive includes schema 2 CUDA plans for Qwen3-8B and Llama 3.2-1B
under `plans/`. Each plan requires its exact model SHA-256 and compute
capability. The Metal archive omits CUDA plans. The Qwen3.5 branch example
runs without a plan.
