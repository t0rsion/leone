# Model workflows

Leone acquires registry models with `pull` and stores each verified artifact in
the Leone data directory. `run` combines acquisition with `chat` or `serve`.
`models` lists the targets and drafters in the selected registry.

## List the registry

The built-in registry contains pinned artifact entries. List them with:

```sh
leone models
```

Target rows contain the ID, artifact file name, SHA-256 digest, and source.
`https` and `http` download a file. `local` reads from `LEONE_MODEL_SOURCE_DIR`.
`file` reads a path from the registry. Drafter rows start with `draft` and
end with the target ID. Fields are tab-separated.

Use `leone models --local` to check the cache without downloading or hashing
files. Each row shows the ID, state, byte count, and path. A file can be
`present`, `partial`, or `missing`. If both the final file and a partial
download exist, they get separate rows. Run `leone pull <id>` to verify
the digest or resume a download.

A custom registry can replace the built-in registry:

```sh
leone models --registry <registry.toml>
```

The registry uses schema version `1`:

```toml
schema_version = 1

[[models]]
id = "my-model"
aliases = ["my-alias"]
artifact = "my-model.gguf"
url = "https://example.invalid/my-model.gguf"
sha256 = "<64 lowercase hexadecimal digits>"
```

Each ID and alias is nonempty and unique. `artifact` contains one file name.
`url` starts with `https://`, `http://`, `file://`, or `local://`. The digest
contains 64 lowercase hexadecimal digits. Targets may include `size_bytes`.
Drafters require `target`, `target_sha256`, and `size_bytes`:

```toml
[[drafts]]
id = "my-drafter"
aliases = []
target = "my-model"
target_sha256 = "<target SHA-256>"
artifact = "model.safetensors"
url = "https://example.invalid/model.safetensors"
sha256 = "<draft SHA-256>"
size_bytes = <exact artifact byte count>
```

The target ID and digest must match a target in the same registry.

## Pull a model

Pull a built-in entry by ID or alias:

```sh
leone pull qwen3:8b
leone pull qwen3-8b
```

Pull a target and its listed drafter with `--drafter`:

```sh
leone pull qwen3:8b --drafter qwen3:8b-dflash
```

Use a custom registry with `--registry <toml>`:

```sh
leone pull my-model --registry <registry.toml>
```

`pull` accepts one target, an optional drafter, and an optional registry.
It rejects a drafter listed for another target before downloading either artifact.
Remote pulls and local copies resume a SHA-bound partial file. A pair pull
prints `ready target` and `ready drafter` paths after verification.

To download Qwen3.5-9B, run `leone pull qwen3.5:9b-atomicchat`. This entry
pins [AtomicChat's Q4_K_M conversion](https://huggingface.co/AtomicChat/Qwen3.5-9B-GGUF/tree/3635572b484af90311b3e44e2d2fecb6760b46ab).
AtomicChat uses an importance matrix during quantization. The registry pairs
the Qwen3.5 drafter only with the local conversion.

The `qwen3.5:9b` entry uses a pinned local conversion. Set
`LEONE_MODEL_SOURCE_DIR` to the directory containing
`Qwen3.5-9B-official-c2022362-Q4_K_M.gguf` before pulling that target. The
conversion identity is recorded in `research/model_quality/qwen35-conversion-manifest.json`.
The Qwen3.8-27B target and all three drafters use pinned remote artifact
digests. A local source is copied into the same content-addressed cache.
Registry pairing binds acquisition identities. Runtime pairing also requires
trusted conversion lineage and device admission.

## Run a model

`run` pulls the selected entry, then starts interactive chat:

```sh
leone run qwen3:8b --backend cpu --tokens 64
```

The command accepts `--registry <toml>` and `--serve`. Without `--serve`, all
remaining options use the `chat` parser. With `--serve`, all remaining options
use the `serve` parser:

```sh
leone run qwen3:8b --serve --backend cuda --bind 127.0.0.1:8080
```

`--serve` has no value. `--registry <toml>` and `--serve` are removed before
the selected parser receives the remaining arguments. `run` supplies the
verified `-m` path. Passing `-m` or `--model` to `run` returns an error.

`run --drafter <name>` validates the pair and then returns an execution
unavailable error. `run` does not execute trained drafters. Use `pull` to cache
the verified pair.

## Inspect pair memory

`fit` reports the draft allocation plan without loading a target:

```sh
leone fit qwen3.5:9b --drafter qwen3.5:9b-dflash \
  --context 8192 --json
```

The feature chunk and verify width default to the smallest of eight tokens,
the checkpoint block size, and the context. Set `--feature-chunk` or
`--verify-width` to study another policy.
`--budget-bytes <bytes>` compares the device budget with the draft
resident plan. If a SHA-verified target is already in the cache, `fit`
also inspects its GGUF metadata. Hybrid targets report compact attention KV,
recurrent state, and target scratch for the default `f16` policy. The official
Qwen3-8B artifact reports dense attention KV and ordinary activation bytes.
It does not download a missing target. Target uploaded weight bytes, complete
load peak, backend workspace, and device headroom remain unknown. The JSON
result has `scope: "metadata_plan_only"` and `runtime_admitted: false`.
`unresolved` does not establish fit. `insufficient_drafter_bound` means the
draft plan alone exceeds the stated budget.

## Check load memory

Use `--probe` to load a local model and print tracked backend bytes:

```sh
leone doctor -m <model.gguf> --backend cuda --probe
```

The output separates resident model weights, live bytes after load, and the
load peak. It counts external backend objects without assigning byte sizes.
The probe creates no session or drafter. It does not establish service memory fit.

## Select a CUDA execution plan

For `generate`, `chat`, and `serve`, `--plan` takes precedence over
`LEONE_PLAN`. A CUDA build checks the model hash, backend, and compute
capability before applying the plan. The command writes the selected plan
to stderr.

If `--kv` conflicts with the plan, the command fails. A graph plan also
rejects `--eager-decode` in `generate` and `chat`. To disable the plan,
omit `--plan` and unset `LEONE_PLAN`.

## Chat options

Use a local artifact directly with `chat`:

```sh
leone chat -m <model.gguf> [options]
```

The parser accepts these path and runtime flags:

| Flag | Value or default |
| --- | --- |
| `-m`, `--model` | GGUF path. Required. |
| `-n`, `--tokens` | Maximum response length. Default `512`. |
| `--backend` | `cuda`, `cpu`, or `metal`. Default follows the build. |
| `--eager-decode` | Disable decode graph replay. |
| `--kv` | `q8`, `f16`, or `f32`. Default `f16`. |
| `--plan` | JSON execution plan path. |

Truncation stages run in flag order. Temperature and seed are separate controls:

| Flag | Value |
| --- | --- |
| `--temp`, `--temperature` | Temperature. The default is greedy sampling. |
| `--seed` | Unsigned sampler seed. Default `0`. |
| `--top-k` | Nonzero token count. |
| `--top-p` | Probability mass. |
| `--min-p` | Minimum probability relative to the maximum. |
| `--top-a` | Probability threshold relative to the maximum squared. |
| `--tfs` | Tail-free sampling value. |
| `--typical` | Typical sampling mass. |
| `--epsilon` | Probability floor. |
| `--eta` | Entropy-relaxed probability floor. |
| `--min-k` | Raw-logit minimum-k value. |
| `--top-n-sigma` | Raw-logit deviation bound. |

Penalty flags rewrite logits before truncation:

| Flag | Value or default |
| --- | --- |
| `--repeat-penalty` | Repetition value. `1.0` is off. |
| `--presence-penalty` | Presence value. |
| `--frequency-penalty` | Frequency value. |
| `--penalty-window` | History length. Default `64`. |
| `--dry-multiplier` | DRY multiplier. `0.0` is off. |
| `--dry-base` | DRY growth per matching token. Default `1.75`. |
| `--dry-allowed-length` | Free matching length. Default `2`. |
| `--dry-window` | History length searched by DRY. Default `64`. |

Speculation flags are:

| Flag | Meaning |
| --- | --- |
| `--draft` | Use suffix drafting with a nonzero proposal length. |
| `--no-draft` | Disable the default adaptive drafter. |

## Serve options through `run`

Use `--serve` to pass server flags through `run`. On shared hosts, check the
[memory limits](memory-accounting.md) before keeping large snapshots.

| Flag | Value or default |
| --- | --- |
| `-m`, `--model` | GGUF path. `run` supplies the verified path. |
| `--bind` | Listen address. Default `127.0.0.1:8080`. |
| `--sessions` | Limit for each: admitted requests and resident idle sessions. Default `2`. |
| `--context-limit` | Per-session context bound. Default is the model context. |
| `--prefill-chunk` | Prompt tokens per scheduler chunk. Default is the plan or `4096`. |
| `--batch-size` | Maximum requests per decode pass. Default `min(8, backend maximum)`. |
| `--memory-budget-bytes` | Backend allocation limit in bytes. Default `auto`. |
| `--host-memory-budget-bytes` | Tracked host allocation limit in bytes. Default `auto`. |
| `--kv-reservation-budget-bytes` | Logical KV reservation limit in bytes. Default `auto`. |
| `--hibernated-sessions` | Maximum host sessions. Default `8`. |
| `--backend` | `cuda`, `cpu`, or `metal`. Default follows the build. |
| `--kv` | `q8`, `f16`, or `f32`. Default `f16`. |
| `--plan` | JSON execution plan path. |
| `--receipt-dir` | Signed response receipt directory. Enables receipts. Default off; with `--signing-key` alone, `receipts`. |
| `--audit-digests` | Per-token logit digests for signed replay. Requires receipts. |
| `--signing-key` | 32-byte Ed25519 key file. Enables receipts. Default off; with `--receipt-dir` alone, `$HOME/.config/leone/response.key`. |
| `--session-store` | Model-bound session replay directory. |
| `--allow-remote` | Permit a non-loopback listen address. |
| `--max-connections` | Maximum socket workers. Default `64`. |
| `--max-connections-per-client` | Maximum workers for one client IP. Default `4`. |
| `--max-pending-requests` | Maximum queued engine requests. Default `64`. |
| `--max-output-bytes` | Maximum bytes in one response queue. Default `262144`. |
| `--request-timeout-ms` | Request and service deadline. Default `30000`. |
| `--cors-origin` | Explicit browser origin. Repeatable. |
| `--proxy-origin` | Browser origin allowed at a trusted proxy boundary. |
| `--trusted-proxy` | Proxy IP trusted for `X-Forwarded-For`. Repeatable. |

## Cache and recovery

The cache root is selected in this order:

1. `LEONE_HOME`, when set and nonempty.
2. `$XDG_DATA_HOME/leone`, when `XDG_DATA_HOME` is set and nonempty.
3. `$HOME/.local/share/leone`.

Leone stores an artifact at
`<cache-root>/models-v04/<sha256>/<artifact>`. The digest directory makes the
artifact path independent of model ID spelling and separates it from older
cache layouts.

Every pull and run hashes an existing artifact against the registry SHA-256.
The cache does not use modification time or file size as identity. A matching
artifact skips network access. A mismatch moves the artifact to
`<artifact>.invalid-<12-hex-digits>` before a new download starts.

Downloads use a same-directory partial file named `<artifact>.part`. HTTPS and
HTTP downloads resume with `curl --continue-at -` after an interrupted run. A
sidecar records hashes of the URL and expected SHA-256. Leone resumes a partial
only when that identity matches the selected registry entry. A partial with
another or invalid identity starts again. If the server rejects the resume,
Leone retries once from an empty partial. A local `file://` or `local://`
source checks the source size and compares the partial prefix byte for byte.
It resumes from that prefix, or restarts at byte zero if the prefix differs.
For an artifact named `model` without an extension, the partial path is
`model.model.part`; the lock remains in the digest lock namespace.

The completed partial is hashed before installation. A mismatch moves it to
`<artifact>.part.invalid-<12-hex-digits>` and returns an error. Leone never
publishes an artifact before this check passes.

The `source` line removes URL userinfo, query parameters, and fragments. The
partial identity stores a URL digest, so credentials and signed query values do
not enter the cache metadata.

The lock file is `<cache-root>/models-v04/.locks/<sha256>.lock`. Every artifact
with the same digest uses that digest-level lock. It remains after a pull, but
the active lock belongs to the operating system. Valid pulls and runs use a
shared lock. Repairs and installs use an exclusive lock. If a process exits,
the operating system releases its lock, so a later pull can reuse the existing
lock file. A repair requested while a reader holds the lock returns an error.
Leone does not trust a PID in the file.

Installation uses an atomic same-directory rename. If another artifact already
exists when the rename fails, Leone hashes it. A matching artifact is retained.
An invalid artifact is quarantined, then the verified partial is installed. A
rename or quarantine error leaves the source file for a later recovery attempt.

The cache can contain quarantined files and partial files after failures. They
are retained so the digest and failed input remain available for diagnosis.
