# Leone

Leone runs local language models on an RTX 4090 with CUDA or an Apple M4
with Metal. Both backends use the same runtime for branching, cancellation,
and replay. Kernel tests compare GPU results with CPU references.

Start with one prompt, sample five continuations, and cancel one. After a
restart, check the other four against solo runs. The [branch example](#check-five-branches)
compares token IDs and logit digests.

## Install

Choose the Linux x86_64 archive for CUDA 13, cuBLAS 13, and glibc 2.39 or
newer. Choose the macOS arm64 archive for Apple silicon. Both archives are
unsigned. See the [archive guide](packaging/README.md) for library paths
and checksum limits.

If upgrading from v0.5.0 on Metal, check the [server memory limits](CHANGELOG.md#upgrade-from-050).
If upgrading from v0.4, keep the old binary, session store, and plans for
rollback. Unset `LEONE_PLAN` and use a new store. See the
[upgrade notes](CHANGELOG.md#upgrade-from-040).

From the extracted directory, verify the manifest and install for one user.

```sh
tools/checksum.sh -c MANIFEST.sha256
PREFIX="$HOME/.local" ./install.sh
export PATH="$HOME/.local/bin:$PATH"
leone --version
```

## First prompt

Download AtomicChat's Qwen3.5-9B Q4_K_M once. Leone checks its hash.
The shorter ID `qwen3.5:9b` requires a different, local conversion.

```sh
leone pull qwen3.5:9b-atomicchat
leone models --local
leone generate -m qwen3.5:9b-atomicchat -n 64 \
  -p 'State one invariant of exact speculative decoding.'
```

For an interactive chat, run `leone run qwen3.5:9b-atomicchat`. If you already
have a GGUF file, inspect it with `leone doctor -m model.gguf` and pass its
path to `generate -m`. See [model workflows](docs/models.md) for cache paths
and backend probes.

To check a JSON field, pipe the generated object to `jq`.

```sh
leone generate -m qwen3.5:9b-atomicchat --json-object -n 32 \
  -p 'Return a JSON object with one key "answer" and the number 42.' \
  | jq -e '.answer == 42'
```

If the token limit cuts the object short, `generate` exits with an error
and leaves standard output empty. Use `--debug-logits path` to record top
scores and selected token IDs.

## Check five branches

The checker uses the Python standard library and starts a server on
loopback. After the default install, run it from any directory. Use a
new directory for each run.

```sh
python3 "$HOME/.local/share/leone/tools/check-branches.py" qwen3.5:9b-atomicchat --keep trial
leone audit check -m qwen3.5:9b-atomicchat trial/receipts/audit
```

From a source checkout, use `python3 scripts/check-branches.py` and
`./target/release/leone audit check` with the same arguments.

The checker streams five seeded choices and cancels choice 1. After a restart,
it compares each survivor with a solo run and checks the restored continuation
against a live continuation. The second command repeats the audit offline.

The records contain token IDs that can reveal prompts and replies. Omit
`--keep` for a temporary check.

Use `--prompt-file prompt.txt` for a fixed UTF-8 prompt. A GGUF path can
replace the registry ID. CUDA accepts `--kv f16` or `--kv q8`. Metal uses
`--kv f16`.

Exact replay requires the same model bytes, backend, and execution settings.
A match does not establish answer quality. To compare sampler settings,
[fork one parent session](docs/openai-api.md#reuse-a-long-qwen35-prompt)
and give each child its own settings.

## Run a local server

The server implements a documented OpenAI chat subset. It binds to loopback
unless `--allow-remote` is set. It has no authentication or TLS.

```sh
leone run qwen3.5:9b-atomicchat --serve \
  --bind 127.0.0.1:8080 --sessions 8 --session-store .leone-sessions
```

Metal reserves [shared KV scratch](docs/memory-accounting.md) at startup.
If memory is tight and each session fits in 4096 tokens, add
`--context-limit 4096` to the server command.

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"leone","messages":[{"role":"user","content":"Define KV reuse."}]}'
```

In a Python virtual environment, try the same endpoint with the OpenAI client.

```sh
python3 -m pip install openai==3.16.2
python3 - <<'PY'
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
reply = client.chat.completions.create(
    model="leone",
    messages=[{"role": "user", "content": "Define KV reuse."}],
)
print(reply.choices[0].message.content)
PY
```

Set `--receipt-dir` or `--signing-key` to enable signed response receipts. Add
`--audit-digests` when each receipt needs per-token logit digests. It requires
receipts. Run `leone receipt verify-response response.json` to check a saved
receipt signature.

The [client check](docs/client-workflow.md) uses a source checkout to test
streaming, tools, disconnect recovery, and receipt fields. See the
[OpenAI subset](docs/openai-api.md) for request fields, sessions, backpressure,
and status codes.

## Research checks

Use `leone audit check` to replay saved responses. Use `leone quality` to
locate the first changed logit and the first changed winner against a pinned
reference. Use `leone bench branches` to measure one stream and five branches
from a resident prefix. The benchmark reports its commit, model hash, device,
and numerical check. See [branch numerics](docs/branch-numerics.md).

The [oracle contract](docs/oracle.md) defines the checks for GPU operations
and quantized formats.

## Build from source

Source builds require Rust 1.92. The Linux default enables CUDA and cuBLAS.
Apple silicon uses Metal. A CPU-only build omits accelerator features.

```sh
cargo +1.92 build --release -p leone-cli
./target/release/leone doctor -m model.gguf
```

```sh
cargo +1.92 build --release -p leone-cli \
  --no-default-features --features metal
./target/release/leone doctor --backend metal -m model.gguf
```

Workspace tests require the GMP and MPFR development packages
(`libgmp-dev` and `libmpfr-dev` on Ubuntu).
On the Linux test host, `scripts/check.sh` runs formatting, Clippy, tests,
rustdoc, and Python checks on cores 16 to 31. See
[release checks](docs/release.md) for CUDA and Metal commands.

## Scope and limits

- Supported text families are dense Qwen3 and Llama 3, plus hybrid Qwen3.5.
- Supported weights include Q4_K, Q6_K, and Q8_0. KV types depend on backend.
- Metal uses eager decode. CUDA uses graph replay where the model supports it.
- The OpenAI endpoint is a subset. Other interfaces can change before 1.0.
- JSON choices currently decode serially. A capped stream can end inside an
  object.
- Chunked prefill and decode use different activation precision by design.
- If a request exceeds the memory budget, the server can return HTTP 429.
  Retry with fewer choices or a shorter context. Session stores retain
  records and can contain temporary files after a crash.
- AMD, Vulkan, Windows packages, vision, MoE, multi-GPU execution, and
  speculative model deployment are outside this release.

## License

Leone is dual-licensed under Apache-2.0 and MIT.
