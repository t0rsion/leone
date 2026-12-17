# Changelog

## 0.5.1 - 2026-12-17

### Fixed

- Reserve shared Metal KV scratch at server startup. A short first request
  could return HTTP 500 when the session budget could not also cover this
  scratch.
- Release partial Metal KV allocations after a failed preparation. A retry
  can reuse the previous view without allocating its buffers again.

### Upgrade from 0.5.0

The Metal server holds this scratch until shutdown. If the workspace
exceeds the memory budget at startup, reduce `--context-limit`.
If `--kv-reservation-budget-bytes` exceeds the new maximum, lower it
or omit it for automatic sizing.

## 0.5.0 - 2026-12-16

### Added

- Add Qwen3.5-9B hybrid inference on CPU, CUDA, and Metal.
- Add branching decode for `n` choices from one shared prompt. Branches share
  immutable prefix KV and projection work while keeping private recurrent state.
- Add cancellation, forks, hibernation, checkpoints, and restart recovery for
  hybrid sessions.
- Add `leone audit check` to verify signed responses, replay tokens, and
  compare logit digests. It writes no receipt.
- Add `leone audit` to compare a replay with a reference and write a
  quality receipt.
- Add `leone quality` to find the first logit and top-1 differences between
  two captures.
- Add `leone generate --json-object` with an empty stdout contract when the
  generated object is incomplete.
- Add registry model downloads, local model inspection, Q8_0 weights, and
  scalar block-code checks on CPU, CUDA, and Metal.
- Include the five-choice replay example and audit guides in both archives.
- Add `leone bench branches` for one-stream and shared-prefix branch checks.
  Each row prints the commit, model hash, hardware, and N2 result.
- Add `leone sessions inspect`, `leone sessions forget`, and memory
  counters for resident session snapshots.
- Add Qwen3.5 chat templates and the documented OpenAI-compatible chat subset.

### Changed

- Receipt timestamps use `jiff::Timestamp` in Rust. Signed JSON keeps its
  fractional precision. The reader rejects leap seconds.
- `leone models` adds a source column to target rows. The `local` source
  requires a file in `LEONE_MODEL_SOURCE_DIR`.
- CUDA batches compatible decode rows and samples supported temperature,
  top-k, top-p, and min-p chains on the device. Metal and unsupported chains
  keep the host path.
- `leone serve` accepts multiple choices up to the selected backend batch
  size. The HTTP subset remains stable.
- Set `--receipt-dir` or `--signing-key` to record signed responses. Add
  `--audit-digests` to include per-token logit digests.
- Session archives use format 2 and record hybrid prefill chunks. A restored
  hybrid session replays its generated tokens before continuing.
- Execution plans use schema 2. `leone tune` writes the plan, model hash,
  hardware, and source commit without the removed evidence object.
- `RequestSpec::memory_plan` supplies model-specific admission bounds.
  `check_admission` returns the reservation on success.
- `leone --build-info` emits schema `leone.build-info.v2` with source,
  target, profile, feature, and Metal shader identity fields.
- `scripts/check.sh` replaces the retired release checker and runs formatting,
  Clippy, workspace tests, rustdoc, and Python tests. Its `--gpu` mode runs
  ignored CUDA tests.
- CUDA decode-row attention uses logical token positions and a fixed merge
  order across KV spans. Metal hybrid decode supports up to eight rows.
- `TensorClass` is exported from `leone`. The pre-1.0 Rust API has no
  compatibility promise.

### Removed

- Remove `leone verify` and its session, scheduler, fork, hibernation, and
  correctable subcommands.
- Remove receipt capture and quality flags from `leone bench` and
  `leone generate`. `leone receipt verify-response` remains.
- Remove the separate receipt verifier binary, runtime receipt schema, plan
  evidence object, and retired evidence scripts.
- Remove the PyPI packaging files and unused state allocator exports.

### Fixed

- Reserve host metadata before serving a hybrid request. If the reservation
  cannot fit, return HTTP 429 before streaming. Keep the source session
  during eviction.
- Keep idle snapshots when evicting them cannot cover a failed allocation.
  If a fork exceeds the resident limit and a larger snapshot cannot fit,
  return the parent to hibernation.
- Reject a chat fork from a busy parent with HTTP 409.
- Reserve a request group in one ledger update. A competing allocation
  can no longer leave part of the group queued.
- Apply prefix credit to each group member from the same virtual runtime.
- On a group deadline after the fork, keep the parent prompt and stop
  unfinished choices. Do not issue completion receipts for those choices.
- Check token order in `leone quality` with and without sampling flags.
  Resolve ties between positive and negative zero by the lowest token ID.
- Release pending admission state after a failed KV reclaim and preserve the
  original error.
- Reject unsupported q8 KV spans before CUDA workspace allocation.
- Preserve token checkpoints and the original prefill method during hybrid
  restore.
- Recompute dense logits after a shortened prefix.
- Preserve UTF-8 across token boundaries and stop on the terminal stop-sequence
  token in streaming and nonstreaming chat.
- Match device greedy selection with the CPU sampler for non-finite logits and
  ties.
- Invalidate prepared CUDA q8 inputs after their source buffer changes.
- Validate Qwen3.5 tensor names, shapes, and types in `leone doctor`.
- Disable CPU flash attention in the standalone oracle by default. The pinned
  reference can accumulate F16 values in F16.

### Known limits

- Prefill logits depend on chunk layout. A restored session requires the same
  `--prefill-chunk` to remain exact.
- Chunked prefill uses FP16 activations and decode uses q8 activations.
  Their logits can differ by design. Compare each path with the BF16 oracle.
- JSON choices still decode serially. A capped stream can end inside an
  incomplete object. Validate application fields after parsing.
- Session archives retain tokens and replay state, not KV tensor snapshots.
  HTTP has no authentication or TLS.
- CUDA and Metal support the measured hardware in the release plan. Other
  GPU families, Windows packages, MoE, and vision are outside this release.
- A matching digest checks the recorded computation. It does not establish
  answer quality, signer identity, or the original batch schedule.
- Seeded output can change from earlier releases because the sampler's
  correctly rounded math is now independent of the system math library.

### Upgrade from 0.4.0

- The OpenAI chat subset remains stable. Internal Rust APIs and stored formats
  can break before 1.0.
- Keep the v0.4 binary, session store, and execution plans for rollback. Point
  `--session-store` at a new directory for format 2.
- Unset `LEONE_PLAN` before the first run. Use `leone tune` to generate a
  schema 2 plan for the model and device.
- Update Rust callers to set `RequestSpec::memory_plan` before admission and
  use `check_admission`. Import `TensorClass` from `leone`.
- Remove calls to `leone verify`, receipt capture commands, and removed
  quality and benchmark receipt flags.
- Re-run seeded comparisons when upgrading. The corrected sampler math can
  change token choices.
- `leone --build-info` changed to schema v2. The archive contains no receipts
  or evidence bundle.

## 0.4.0 - 2026-09-28

### Added

- Add native Metal kernels and scalar differential tests for Apple silicon.
- Share immutable KV segments between forked generation sessions.
- Add shared parent memory budgets for unified memory.
- Report macOS process memory and system memory estimates through the native bridge.
- Add exhaustive quantized block field tests against the scalar decoder.
- Add macOS package construction and offline archive checks.
- Include the current runtime source manifest in both native packages.
- Add an opt-in runtime driver for four shared-prefix attention paths.
  Its raw records report unverified quality until an independent oracle is attached.
- Freeze runtime numerical criteria from calibration and compare against a pinned
  CPU BF16 oracle. Timing labels flag differences for review and make no speed claim.
- Add `realized_prompt_tokens` to `/debug/service-metrics`. It sums the reused,
  replayed, and computed prompt tokens when requests end with a recorded replay.
  `prefix_reuse_sources.reused_tokens` stays the plan-time credit.

### Changed

- Tile Metal quantized prefill across tokens. Use FP32 SIMD-group matrix operations
  on supported devices, with a token-tile fallback.
- Use decode-equivalent chunked prefill for warm Metal sessions with F16 KV.
- Reduce Metal attention synchronization while preserving the reduction order.
- Batch Metal submissions and fence before host access or buffer release.
- Parallelize Metal argmax while preserving ties and non-finite value handling.
- Skip intermediate output projections during sequential prefill.
- Enable hardware SHA-256 for Apple silicon executables. Keep full-file identity checks.
- Reduce each plain Metal RMSNorm row in one threadgroup. The FP32 summation order changes.
- Make CUDA optional in the CLI build.
- Reuse bounded CUDA prefill scratch and retry allocation failures after release.
- Keep shared decode active during mixed prefill ticks.
- Select graph execution from the active backend's capabilities.
- Replace `AdaptiveObservation::emitted_tokens` with `produced_tokens` so a
  partial stop does not bias the measured cost of a speculative round.
- Remove the unused `CorrectableObservation::emitted_tokens` field.
  Correctable round costs use `produced_tokens`.
- Borrow `HibernatedSession` in `Runtime::wake_session`. Failed wake leaves the
  snapshot available for another attempt.
- Give automatic prefix reuse a fresh session ID and separate request state.
- Treat OpenAI `user` as caller metadata. Use `leone_session` or
  `X-Leone-Session` for explicit continuation.
- Replace `Penalties::window: usize` with typed `PenaltyWindow`. Zero disables
  counting penalties, and an omitted OpenAI window uses full history.
- Add the `official` chat template mode with pinned Llama and Qwen fixtures.
  Named and required tool choices filter definitions or add Leone instructions,
  so those requests extend the upstream templates.

### Fixed

- Restore blocking mode on accepted sockets before reading requests on macOS.
- Report prefill as `reused` when the request performs no prefill work.
- Reserve session metadata for admitted tokens instead of the full context limit.
- Tokenize Qwen reasoning markers in retained legacy chat history.
- Preserve CUDA constructor allocations when installing service memory budgets.
- Validate run options and compiled backends before downloading a model.
- Report model download progress and bounded, URL-redacted failures.
- Check the selected backend during every doctor invocation.
- Inspect metadata-only GGUF architectures without requiring a text runtime.
- Preserve verified model identity across downloads and runtime loading.
- Count decode telemetry only after successful dispatch.
- Bound session archive serialization capacity and recovered blob size by the
  canonical JSON schema. Return `SessionArchiveError::Buffer` if reservation fails.
- Derive Metal service capacity from the backend memory contract.
- Implement position-major Metal matrix operations for opt-in research batches.
- Include the embedded Metal shader identity in `--build-info` for quality checks.
- Hash tokenizer model files in bounded chunks and publish quality tasks without replacement.
- Preserve resident sessions when the macOS checkpoint lookup fails before retirement.
- Preserve failed batching studies and reject receipt replacement, stale binaries, and occupied ports.
- Require `ss` for batching studies and verify that the measured process owns the listener.
- Include batching samples, workload identity, and quality links in the release evidence gate.
- Reject archive installation on a mismatched host before changing the destination.
- Name the CUDA generation record and the Metal shader, doctor, and eval output
  files in the planned v0.4 quality records. Offline concurrent-study checks
  hash each recorded source file that the archive holds and no longer require the
  source crates.
- Add a branching study record for each backend to the planned v0.4 evidence. The
  release check runs canonical quality validation on the record each study binds,
  then the study harness offline. It pins the harness, the history helpers, and
  the shell wrappers in the source inputs.

## 0.3.0 - 2026-09-11

### Added

- Verify measured source contents independently of development history.

- Batch compatible request rows into shared CUDA decode operations.
- Add page-rounded KV admission and typed HTTP overload reasons.
- Add exact Qwen3 and Llama batched-to-isolated CUDA differentials.
- Add a five-run concurrent service study with a batch-limit-one baseline.
- Add resumable prefill and typed progress without emitted tokens.
- Track physical allocation lifetimes by buffer class.
- Add graph lifecycle checks for arrivals, cancellation, forks, and host wake.
- Add a mixed streaming comparison with pinned llama.cpp and a common oracle.
- Add an OpenAI Python client check for streaming, forks, and recovery.
- Add `--build-info` with source, target, profile, and dirty-tree status.

### Changed

- Disable adaptive speculation by default for server requests.
- Record comparative streaming evidence separately from the existing batching
  gate and execution-plan records.
- Apply whole-codebase complexity, abstraction, and prose review to each release.
- Audit personal paths and release references after package generation.
- Identify package contents through SHA-256 manifests. Remove duplicate package
  build records and release labels from the compatibility descriptor. Receipts
  retain each measurement's source identity.

### Removed

- Remove historical performance packets from the source tree.

## 0.2.0 - 2026-09-04

### Added

- Add chunked CUDA prefill for F16 and Q8 KV caches.
- Add proof-gated SM89 plan search, inspection, and loading.
- Add Llama graph decode and an independent llama.cpp F16 quality oracle.
- Add a reproducible live scheduled-server study.

### Changed

- Use typed prefill chunk sizes in generation and serving.
- Permit release plans to select graph mode, KV format, and prefill chunk size.

### Fixed

- Fall back to ordinary verifier GEMV when a model head width cannot prepare attention output.
- Resolve installed execution-plan receipts outside the current directory.
- Return an OpenAI-shaped `400` response for invalid scheduled chat requests.

## 0.1.0

First public research preview.

- Add dense Qwen3 and Llama 3 GGUF inference.
- Add CPU reference and handwritten CUDA backends.
- Add checked `Q4_K` and `Q6_K` import and execution.
- Add tiled prefill, graph-replayed decode, and typed KV cache storage.
- Add FP64 sampling oracles and exact speculative verification.
- Add persistent, hibernated, and forked sessions.
- Add bounded scheduling and an OpenAI-compatible chat subset.
- Add signed response receipts and linked runtime and quality receipts.

No earlier version was public.
