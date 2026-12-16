# Audit a response

## Check exact replay

Start the server with `--receipt-dir receipts --audit-digests`. After a request,
use the same GGUF to check the audit directory.

```sh
leone audit check -m model.gguf receipts/audit
```

For a cached model, pass its built-in registry ID or alias instead of a
path. An existing path takes precedence. The check verifies the model
against the registry and never downloads weights. If the model is missing,
run `leone pull <registry-id>` first.

The command reads regular `.json` files directly in the directory. It skips
symlinks and subdirectories. To order turns, it matches the hash of each
cached prefix to a previous turn's evaluated tokens. The final sampled token
has no evaluated row. Cold starts and branch choices start separate histories,
even if the session ID repeats.

If a continuation lacks a parent, include the earlier turns. If several
parents or continuations match the same prefix, pass individual files in
turn order. Explicit files keep their argument order. A shell wildcard can
put random receipt IDs in the wrong order.

```sh
leone audit check -m model.gguf first.json continuation.json
```

The command loads the model once. All files must name the same model SHA-256
and backend. For each generated token, it checks the raw logit digest and
runs the recorded sampler. A cancelled choice covers only its recorded tokens.

Each result names the source of the prefix in `prefix_source`.
Before reusing a prefix, the command verifies the previous response and
checks the signer, session ID, KV type, cached length, and exact tokens.

- `session` reuses the previous replay's live state.
- `checkpoint` reconstructs that state after a recorded restart.
- `standalone` starts from an empty session. It uses default chunking for
  reused tokens and the recorded prefill chunks for the rest. A different
  prefill boundary can change the first logit digest.

Each match prints one JSON line. A failure stops the command with a nonzero
exit status. A mismatch names the receipt, choice, zero-based step, and
position in the transcript. For `json_object`, the check rebuilds the mask
from the model's tokenizer and the tokens generated since the prompt.
Each turn starts a fresh object, including after a restart. A cancelled
or length-limited response can end inside an object. The check covers
recorded draws only. It rejects unknown constraints and empty responses.
It writes no receipt and reports `quality: unverified`.

The embedded public key checks the signature without establishing the signer's
identity. Replay tests the current binary and device in isolation. The result
says nothing about the original batch schedule, latency, or answer quality.

## Compare with a reference

`leone audit` compares replayed logits with a reference on a signed response's
transcript. The server exposes the same job through `POST /v1/leone/audits`.
An audit writes a quality schema v6 receipt. The command exits successfully
when the audit runs, including when a digest differs or a threshold is crossed.
Binding, replay, and receipt errors produce a nonzero exit status.

## Claims and coverage

A `served-output` audit requires a response served with `--audit-digests` and
its audit transcript. It verifies the signature, model SHA-256, token hashes,
digest sequence, and execution record before replay. Each replayed raw logit
row is compared with the corresponding served digest. Equality is evidence
of equal raw logits under the digest's collision resistance assumption. It
does not prove identical execution or delivery to a client. A mismatch ends
the served-output claim at that position. Later digests are still compared.
Reference metrics describe the replayed subject rows, including after a mismatch.

A `replay` audit compares a subject replay with a reference on the transcript.
It does not bind replayed logits to the original computation. Its digest
comparison and sampling check counts are zero. Its tokens come from an audit
transcript, a JSON token array, or the resident session named in the receipt.

Positions are absolute, zero-based transcript token positions. If the prompt
has P tokens, the first audited position is P. The row read before appending
generated token j predicts that token. The half-open `scope` interval contains
at most `--positions` generated positions. Without the flag, it covers all
generated positions. A request larger than the generated token count is a
binding error. Zero selects empty coverage. Tokens beyond that interval are
outside coverage. Within the interval, `scored_positions` and
`unscored_positions` sum to `scope.positions`.
The receipt also records `total_generated_positions` and
`out_of_scope_positions`, the count of generated positions outside the audited
interval.

The `sequential` reference uses the same model and KV dtype. It calls
`Runtime::begin_prefill` with one-token chunks and advances from position zero.
Generated tokens are teacher-forced through the same API. A one-token chunk
does not force `PrefillMethod::SequentialDecode`. For dense models, the current
methods are:

| Backend | KV dtype | Initial prompt | Generated-token appends |
| --- | --- | --- | --- |
| CPU | F16 or q8 | `sequential-decode` | `sequential-decode` |
| CUDA | F16 or q8 | `tiled-cublaslt-fp16` (backend-preferred numerics) | `sequential-decode` |
| Metal | F16 | `chunked-gpu` (backend-preferred numerics) | `chunked-gpu` (decode-equivalent numerics) |

Hybrid models use `sequential-decode` on each supported backend.
The public resumable prefill API has no method selector. It needs an explicit
`PrefillMethod::SequentialDecode` override for `Runtime::begin_prefill`, preserved
by `advance_prefill` and applied to subsequent teacher-forced appends.
`GenerateOptions::decode_execution` controls decode graph execution, not prefill
method selection. `Runtime::evaluate_logits` evaluates sequentially, but exposes
no resumable session for the server's bounded idle turns. Until that API exists,
the `sequential` reference does not guarantee sequential decode on every backend.

The subject uses the recorded prefill chunks for served-output audits. Reused
prompt tokens are reconstructed first with runtime default chunking. If the
server retains the exact branch parent prompt, the subject forks that session.
Replay audits without an execution record use runtime default prefill chunking.

The oracle reference reads consecutive full-vocabulary little-endian FP32 rows
and a little-endian u32 token file. The token file must equal the transcript or a
prefix of it. Row i predicts token i + 1. The logit file must contain exactly
one fewer row than the token file contains tokens. Positions beyond the
artifact are unscored. The caller supplies provenance in a required JSON metadata
file with exactly `description`, `engine`, and `dtype`. The `engine` object
contains exactly `name` and `git_commit`. Unknown fields are rejected, including
`artifact_sha256`, which the audit computes from the logits file. Missing metadata
is a binding error. These fields record caller assertions; token binding alone
does not establish how the oracle was produced.

## Digest and sampling definitions

The recorded digest definition is `LOGIT_DIGEST_DEFINITION`,
`sha256-tree-4k-1`. `leone::digest::logit_digest_sha256_tree` defines it:

1. Encode raw FP32 logit bits as little-endian bytes in vocabulary order.
2. Divide the bytes into consecutive 4 KiB chunks.
3. Hash each leaf as SHA-256 of `0x00 || chunk`.
4. Hash the row as SHA-256 of `0x01 || ordered leaf digests`.

The digest has no vocabulary-size or position prefix. Serving, audit replay, and
branch N2 checks share `session_logit_digest`. Each successful batch step appends enabled
digests to `GenerationSession::logit_digests()` before returning. Hybrid
device sampling reads the current token and digest in one transfer. CUDA
queues the digest on the stream that wrote the logits.
Host-sampled batches record the raw digest before penalties.

Single-stream generation and teacher-forced prefill record no digest. The shared
helper uses `leone::backend::fallback::logit_digest` for those rows, including the
dense first token after prefill, replay at context capacity, and constrained
(`output_constraint`) requests. Replay uses retained-row batch sampling when
available; its full-row read remains necessary for divergence metrics. A recorded
digest needs no additional full-row download. Serving enables digest recording
only with `--audit-digests`.

Both sources implement `sha256-tree-4k-1`. `leone::backend::fallback::logit_digest`
calls `leone::digest::logit_digest_sha256_tree`. The test
`digest_matches_python_hashlib_vectors` pins that digest to vectors computed
with Python `hashlib`. The test `runtime_logit_digest_matches_receipt_reference`
checks that the runtime and `leone-receipt` record the same
`LOGIT_DIGEST_DEFINITION`. It and `replay_digest_matches_receipt_digest` also
compare `logit_digest` with the function it calls, so that comparison covers
only the call. Hybrid session tests also
compare every emitted row, including stop tokens and two-choice groups.

`sampling_check.sampler_definition` records `SAMPLER_DEFINITION`. The
execution record stores the temperature, truncation stages, penalty
coefficients and windows, DRY parameters, Mirostat parameters, output
constraint, seed, and Mirostat state at the branch start. For each served
position whose replayed digest matches, the audit applies the recorded
penalties to the replayed row with the transcript before that position as
history, then selects a token with the recorded sampler at draw position
`position - 1`. `checked` counts these positions, and `mismatched` counts
those whose selected token differs from the served token.

The digest and KLD use the raw logit row. For `json-object`, the sampler
applies the mask after penalties on a copy of that row. The audit skips
sampling on a digest mismatch and skips all draws for an unknown constraint.
For JSON or Mirostat, the first unchecked or mismatched draw ends the
sampling check. Digest and KLD comparisons continue.

## Threshold and result

The default threshold is `first-top1-disagreement`. `--kld-threshold <nats>`
selects `kld-nats`; a position crosses it when its KLD is strictly greater
than the supplied value. The threshold is declared before replay and recorded.
KL(reference || subject) uses `KLD_DEFINITION`: full-vocabulary softmax, FP64
accumulation, and nats, through the same helpers as `leone quality`.

The outcome is one of:

- `threshold-crossed`: `first_crossing_position` identifies the first crossing.
- `no-crossing`: none was observed in the stated coverage. This includes empty
  coverage and does not establish agreement outside scored positions.
- `digest-mismatch-before-scoring`: a served digest differs and no position
  has reference coverage to score.

The `audit` section records the kind, outcome, response claim hash, transcript
hash, execution record hash, session, choice, scope, total generated positions,
out-of-scope positions, reference, threshold, first crossing, digest counts,
sampling counts, per-position KLD, and top-1 disagreement positions.
`corpus` names the `transcript` and uses its signed hash. `oracle`, `subject`,
and `execution` identify artifacts and execution provenance. The CLI reports
the scored, unscored, and out-of-scope counts from the receipt.

Wall time starts when the replay job is created and ends when scoring finishes.
It excludes model loading, input binding, and receipt writing. GPU time is a
typed `unavailable` value with the runtime's reason because the runtime does
not expose per-job GPU timing. Quality schema v6 records a source-tree
SHA-256 and an execution purpose. Dirty execution is readable only with
`purpose: smoke`. Quality schemas v4 and v5 still reject dirty execution
provenance.

## Run an audit

Response receipts are off by default. An audit needs a signed response receipt,
so start `serve` with `--receipt-dir` or `--signing-key`. `--audit-digests`
fails at startup without either flag.

First, serve responses with receipts and digest capture enabled. With only
`--signing-key`, receipts go to the default directory `receipts`:

```sh
leone serve -m model.gguf --backend cpu --kv f16 \
  --signing-key server.key --audit-digests
```

Save the response receipt and locate
`receipts/audit/<response-receipt-id>.json`. Run a served-output audit with the
same model, backend, and KV dtype:

```sh
leone audit -m model.gguf --backend cpu --kv f16 \
  --receipt response.json --kind served-output \
  --transcript receipts/audit/<response-receipt-id>.json \
  --reference sequential --receipt-dir receipts
```

For a replay audit, supply the full prompt followed by generated tokens as a
JSON array, such as `[1, 2, 3, 4]`:

```sh
leone audit -m model.gguf --backend cpu --receipt response.json \
  --kind replay --tokens transcript.json --reference sequential --positions 1
```

To score against an oracle artifact, supply its logits, tokens, and metadata:

```sh
leone audit -m model.gguf --backend cpu --receipt response.json \
  --kind replay --tokens transcript.json --reference oracle \
  --oracle-logits oracle.f32 --oracle-tokens oracle.tokens \
  --oracle-metadata oracle.json \
  --kld-threshold 0.01
```

The metadata file has this shape. Replace the values with the artifact's provenance:

```json
{
  "description": "Reference logits for this transcript",
  "engine": {"name": "reference-engine", "git_commit": "<producer-commit>"},
  "dtype": "bf16"
}
```

The CLI verifies the receipt against its embedded public key. Establish trust
in that key separately. The server verifies against its own signing key.

## Queue an audit on the server

Submit the signed response receipt as a JSON object:

```sh
jq -n --slurpfile receipt response.json \
  '{receipt: $receipt[0], kind: "served-output", reference: "sequential"}' | \
  curl http://localhost:8080/v1/leone/audits \
    -H 'Content-Type: application/json' --data-binary @-
```

The server returns HTTP 202 with `audit_id` and `status: "queued"`. A server
started without receipts returns HTTP 400 with code `receipts-disabled` for this
request and for `GET /v1/leone/audits/<audit_id>`. Optional
`kld_threshold` and `positions` fields have the CLI semantics. Unknown fields
and duplicate keys are rejected. For `oracle`, install
`<receipts>/oracle/<model-sha256>.f32`,
`<receipts>/oracle/<model-sha256>.tokens`, and
`<receipts>/oracle/<model-sha256>.json` before submission. The JSON file uses the
same metadata format as `--oracle-metadata`.

Poll `GET /v1/leone/audits/<audit_id>`. The response includes `status`,
`positions_done`, and `positions_total`. Status is `queued`, `running`, `done`,
or `failed`. A completed response includes `quality_receipt`. A failed response
includes an `error` object with `type` and `message`. Memory budget failures use
`memory_capacity`. The server retains the latest 32 completed or failed jobs.
Their quality receipts remain on disk when writing succeeded.

At most four audits may be queued or running. Excess submissions receive HTTP
429. Jobs run only when the scheduler has no runnable chat request. Each idle
turn advances at most one generated position, one recorded subject prefill
chunk, or one reference prefill token. A generated position can evaluate both
the subject and reference. Prefill chunk cost depends on the recorded schedule.
Allocation, parent forking, and receipt writing also run on the executor thread.
The bound limits work per turn; it is not a wall-clock latency guarantee.

Audit sessions allocate through the runtime's memory budget. Queued inputs reserve
host memory at admission. A submission that cannot reserve returns HTTP 503 with
error type `memory_capacity`. Running replay storage and retained completed
results also charge the host ledger. Each completed result keeps its allocation
until eviction from the 32-entry history. A job that cannot allocate its running
state becomes `failed`. Replay audits require a resident session whose evaluated
tokens start with the full signed transcript; a sampled but unevaluated final
token does not satisfy that condition.

## Cost

Serving with digest capture uses one-token decode and records the runtime
digest for supported batch emissions, including terminal tokens. It downloads
and hashes a host row only when the runtime records no digest. Auditing
performs a full subject replay. A sequential reference adds one-token prefill
advances from position zero and teacher-forced appends through the methods
listed above. Only the current subject, reference, and penalized sampling rows
are retained on the host; token streams, digests, and per-position metrics
remain proportional to the audited coverage.

## Native branch benchmark N2

`leone bench branches` times decode from one resident prefix for each
`--context`, then checks N2 equivalence. Both timing runs start from the same resident
prefix. The single stream uses `--single-stream-path run-call` by default.
It requests all decode tokens at once and continues after a stop token to
reach the same length as the group. Use `step-calls` to request one token
per call. `batch-width-one` requires a batch-ready session and fails at the
first step that cannot use that path.

The group decodes one token per active branch per step. It uses serial
decode when the batch exceeds the backend limit or a branch is unready.
The benchmark checks the single stream against branch zero and each
repetition against the previous one. After timing, it checks the timed
tokens against a group run with digests. It compares each branch's tokens
and logit digests with a serial run from the same prefix. These comparisons
use the same engine and precision. They do not measure BF16 accuracy.

The grouped run uses the runtime digest for recorded batch emissions. The
single-branch reference stays on serial decode and uses the host digest for
each row. The shared helper also uses the host digest when the runtime records
no digest.

The command prints the commit, the model SHA-256, and the hardware, then one
line per context: the median one-branch and N-branch decode times and their
ratio, the cold prefill time and the median warm prefill time, the tokens
emitted, the batched and serial N-branch decode steps, and the N2 row count
(`quality: N2 <matched>/<compared> rows`). A mismatch prints the first mismatching
branch and step, and the command exits nonzero. It writes no file.
`--eager-decode` disables graph replay.
