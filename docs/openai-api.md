# OpenAI API subset

Leone implements a stable subset of the OpenAI chat API. Unknown top-level
request fields fail with a client error.

## Endpoints

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`
- `POST /v1/leone/requests/{id}/cancel`
- `POST /v1/leone/sessions/inspect`
- `POST /v1/leone/sessions/forget`
- `POST /v1/leone/sessions/fork`
- `POST /v1/leone/audits`
- `GET /v1/leone/audits/{audit_id}`

The audit endpoints queue and inspect replay jobs. They require response
receipts (see [Receipts](#receipts)). Without receipts, both return HTTP 400 with
code `receipts-disabled`. See [Audit a response](audit.md) for request fields,
coverage, memory limits, and receipt semantics.

The server answers `OPTIONS` for local browser clients.
The diagnostic `GET /debug/service-trace` endpoint reports bounded scheduler
events and [memory samples](memory-accounting.md).
`GET /debug/service-metrics` reports cumulative request, prefix reuse, and memory
counters. These diagnostic endpoints are outside the OpenAI subset.

## Chat request

Required fields:

- `model`
- `messages`

The server accepts `leone` or the model ID from `GET /v1/models`.
With `leone run <id> --serve`, it also accepts the verified registry ID.
Loading a file directly does not enable registry IDs.

Supported controls:

- `max_tokens` or `max_completion_tokens`
- `ignore_eos`, default `false`: when true, each choice retains and counts EOS
  tokens and continues decoding until another stop condition or the token limit.
  It cannot be combined with constrained output or forced tool calls.
- `add_generation_prompt`, a Leone extension, defaults to `true`. When false,
  the template omits the assistant generation prompt or chat suffix.
  With `false`, a final assistant message returns HTTP 400. The default supports
  assistant continuation.
  Tools are allowed because their system block does not depend on this flag.
  Qwen3.5 thinking and reasoning controls still apply to the system block.
- `seed`
- `temperature`
- `top_k`, `top_p`, `min_p`, `top_a`, `tfs_z`, and `typical_p`
- `mirostat_tau` and `mirostat_eta`, supplied together to enable Mirostat
- `presence_penalty`, `frequency_penalty`, `repetition_penalty`, and `repetition_window`
- `stream`
- `stream_options: {"include_usage": true}` with `stream: true`
- `stream_options: {"include_usage": false}` with `stream: true`
- `stop` as one nonempty string or an array of at most four nonempty strings,
  with a total limit of 4096 UTF-8 bytes
- `tools` and `tool_choice`
- JSON object response constraints
- `leone_template`: `legacy` or `official`, with a model-specific default
- `enable_thinking`, `reasoning_effort`, and `preserve_thinking` for the supported
  Qwen3.5 architecture profiles
- `leone_session` and `leone_fork_session`
- `draft_tokens`
- `adaptive_speculation`, default `false`

Limits:

- `n` defaults to `1` and must be between `1` and the effective `--batch-size`.
  The limit cannot exceed the backend batch limit. `leone_fork_session` requires `n=1`.
- The JSON body is at most 4 MiB, with at most 32,768 JSON nodes and 64 levels
  of nesting. Duplicate object fields fail before request parsing.
- `logprobs` and `top_logprobs` are not supported.
- `draft_tokens` is an integer in `[1, 7]`. It cannot be combined with
  `adaptive_speculation: true`.
- Output constraints, user stop sequences, official Llama tool-header
  termination, and the Qwen3.5 architecture disable speculation.
- `top_k` is positive. Probability truncations are greater than zero and at most one.
- `repetition_penalty` is positive. An omitted `repetition_window` uses full
  history. Zero disables it. A positive value bounds penalty history.
- `presence_penalty` and `frequency_penalty` are finite values in `[-2, 2]`.
- `mirostat_tau` and `mirostat_eta` cannot be combined with draft or adaptive
  speculation.
- `tool_choice: "required"` needs at least one function tool. A named choice
  needs the named function. `tool_choice: "none"` disables tool calls.
- `response_format: {"type": "json_object"}` cannot be combined with function
  tools.
- Each assistant tool call needs one matching later tool result before the next
  message. Call IDs and result IDs must match and remain unique.
- Official Llama history supports one tool call per assistant message.
- `function.strict: true` is rejected because constrained tool decoding is not
  part of this subset. `strict: false` is accepted.
- Response-only message fields `refusal`, `annotations`, `audio`, and
  `function_call` may be null for OpenAI SDK round trips.
- `stop` cannot be combined with `tools`.

JSON constraints apply across all decode quanta in one completion. A new
completion starts a fresh JSON object, including when it reuses a session.
Token limits, stop sequences, and cancellation can end the response before
the object is complete.

When request policy disables `draft_tokens` or `adaptive_speculation: true`, the
response includes `leone_speculation.disabled_reason`. Streaming responses put
this field in the terminal choice event. Other responses omit the field.

| Reason | Request policy |
|---|---|
| `output-constraint` | JSON output constraints require ordinary decode. |
| `stop-sequences` | User stop sequences require ordinary decode. |
| `tool-termination` | Official Llama tool calls stop at the next header token. |
| `model-architecture` | The Qwen3.5 architecture requires ordinary decode. |

The first applicable reason wins in this order. This field reports request
policy. It does not report runtime adaptive decisions or change the signed
response receipt.

## Prompt rendering

The `qwen35` architecture uses the pinned Qwen3.5-9B or Qwen3.8-27B template by
default. Other model shapes and explicit `legacy` mode fail before session
selection. Both profiles accept `enable_thinking`, which defaults to `true`.
Assistant history may include `reasoning_content`.

Qwen3.8-27B also accepts `reasoning_effort`: `xhigh` (default), `medium`, or `low`.
An explicit effort requires `enable_thinking: true`. Its `preserve_thinking`
control defaults to `true` and retains reasoning in prior assistant messages.
Qwen3.5-9B rejects these two controls. Other architectures reject all reasoning
controls and message `reasoning_content`.

The source tree's `fixtures/qwen35-chat-template-parity.json` records exact
prompts and token IDs from the pinned Hugging Face templates. It covers both
profiles, reasoning controls, system messages, and tool history.

For Qwen3 and Llama, the default `legacy` mode preserves the documented
prompt format. Qwen tool calls use the XML markers documented in the tool
response format. The mode keeps these bytes across sessions.

Set `leone_template` to `official` during migration. This mode renders the
model's pinned GGUF template. Qwen keeps XML tool calls. Llama adds its
knowledge and current date lines, puts tool definitions in the first user
message, and uses native `parameters` and `ipython` fields.

For these two architectures, an assistant message that ends a request remains
open for continuation in both modes. A new assistant header is added only after
a user or tool message.

Official mode matches the pinned template for the independent fixture cases.
Qwen required and named choices add Leone instructions. Llama named choices
filter the rendered definitions to the selected function. These choice
extensions are outside the byte-identical fixture cases.

The source tree's `fixtures/openai-chat-template-tokens.json` records the
official model output from pinned llama.cpp CPU `/apply-template` and
`/tokenize` calls. The fixture stores the GGUF template hash, the pinned
tokenizer source hash, a fixed date, and tool history for both model families.
The independent fixture catches changes in model templates.

The source tree records the default adapter's bytes separately in
`fixtures/openai-chat-template-leone.json`. Its Qwen JSON spacing is a
stable byte contract. Leone generated this fixture, so it pins the adapter's
tokens and does not compare them with the official template. Use `official`
when the model's exact native bytes are required.

## Scheduling and backpressure

The server batches compatible active requests up to `--batch-size`. The default
uses the backend limit, capped at eight decode rows. CUDA accepts eight rows.
Metal accepts eight rows for Qwen3.5 and one for dense models by default.
CPU accepts one. The server rejects a batch size above the model's backend
limit. Attention, sampling, and session state remain separate.
Explicit speculation and output constraints use the serial decode path.

`--prefill-chunk` sets the prompt positions evaluated before returning to the
service loop. It overrides the execution plan's prefill chunk size. The service
trace records prefill chunks and resident decode progress separately.

`--sessions` separately limits admitted requests and resident idle sessions.
To keep one parent and five choices resident, allow at least six slots.
Use `--session-store` to recover saved sessions after a restart. On macOS,
Leone can release a saved session without copying it into unified memory.
Admission can evict unrelated idle sessions even if the request later fails.

Memory budgets cap their combined allocations. KV reservations round up to
fixed token pages. If admission would exceed a configured bound, the server
returns HTTP `429` with this shape:

```json
{
  "error": {
    "message": "the server cannot admit this request",
    "type": "server_overloaded",
    "code": "kv-capacity"
  }
}
```

The `code` is one of `active-limit`, `queue-limit`, `kv-capacity`,
`session-capacity`, `prompt-limit`, `output-limit`, `decode-width-limit`,
`invalid-prefix`, `invalid-priority`, or `expired-deadline`.

If a hybrid request cannot reserve host memory for its session copies,
the server returns `session-capacity` before streaming. Try fewer choices
or a smaller `--context-limit`.

## Sessions

Set a session with `leone_session` or the `x-leone-session` header. Session
identifiers must be nonempty visible ASCII and at most 128 bytes. The `user`
field is request metadata and does not select a session.
With `n=1`, the response returns `x-leone-session` for the continuing session.
With `n>1`, the named session is the parent; each choice returns its child session ID.

Set `leone_fork_session` to fork an existing live or persisted session. The new
session identifier must differ from the parent and must not already exist.
If a request is running on the parent or the requested session, the server
returns HTTP 409. Retry after that request finishes.

With `--session-store <path>`, Leone persists model-bound replay checkpoints.
The store uses format 2, whose archives record the hybrid prompt chunk layout.
Startup refuses a store written by an earlier version and names the store. Move
that store aside as in [session store disk recovery](#session-store-disk-recovery).
A restored hybrid session replays its prompt in the recorded chunks and its
generated tokens through decode, so it continues as the live session would.
Restore time grows with the number of generated tokens. A restore under a
different `--prefill-chunk` than the live run used is not exact.
A cancelled or failed generation invalidates its response session and removes
its persisted reference. A matched stop retains committed session state.
Multiple-choice requests retain the parent after the children fork.

### Reuse a long Qwen3.5 prompt

For identical requests that differ only by seed, use `n`. For separate
requests with different sampler settings, keep one parent session resident.
End the parent after the shared user message. On Qwen3.5-9B, a later user
message can remove the previous assistant's thinking block. A hybrid session
can reuse its state only if all retained token IDs still match.

Start the server with `--sessions 8 --context-limit 12288`. On slower
hardware, add `--request-timeout-ms 600000` for long prompts. Run this example
from the repository root with the [OpenAI Python client](../README.md#serve-chat-completions).

```python
from pathlib import Path
from uuid import uuid4
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
chat = client.chat.completions.create
prompt = "Summarize these API docs.\n" + Path("docs/openai-api.md").read_text()
args = dict(model="leone", messages=[{"role": "user", "content": prompt}], seed=7)
parent = uuid4().hex
chat(**args, max_tokens=1, extra_body={
    "leone_session": parent, "add_generation_prompt": False, "enable_thinking": False,
})
for temperature in (0.2, 0.8):
    reply = chat(**args, temperature=temperature, max_tokens=64, extra_body={
        "leone_session": uuid4().hex, "leone_fork_session": parent, "enable_thinking": False,
    })
    print(reply.choices[0].message.content)
```

The parent samples one token. Its saved state ends before that token.
Keep the prompt, tools, and template settings identical. Check
[`reused_tokens`](#prefix-reuse-metrics) before and after each child.
A warm hybrid session processes the remaining prompt through decode.
On short prompts the extra request can cost more than it saves.

### Session inspection and forgetting

Inspect or forget one session on a running server:

```sh
leone sessions inspect work-session --server 127.0.0.1:8080
leone sessions forget work-session --server 127.0.0.1:8080
```

Successful commands print JSON. The server address defaults to `127.0.0.1:8080`.
The HTTP routes are `POST /v1/leone/sessions/inspect` and
`POST /v1/leone/sessions/forget`. Each accepts one JSON object:

```json
{"session_id":"work-session"}
```

The body is limited to 1 KiB. The session ID follows the chat session ID
contract. Unknown fields and duplicate fields are rejected.

Responses contain `schema_version`, `session_id`, `state`, and `persistence`.
The schema version is `1`.

| `state` | Meaning |
| --- | --- |
| `in_use` | An admitted request owns the session, including between scheduler quanta. |
| `resident` | The idle session holds backend state. |
| `hibernated` | The idle session holds a host snapshot. |
| `persisted` | A persisted reference or recovery lease remains. |
| `cleanup_pending` | A failed discard remains pending. |
| `absent` | No session state or persisted reference remains. |

`persistence` is `disabled`, `absent`, `referenced`, `leased`, or
`cleanup_pending`. `referenced` means a valid reference record exists.
Inspection does not read or validate its checkpoint blob. `leased` means
an owner or recovery operation holds the reference. Inspection leaves leases
and recovery state unchanged.

Forgetting rejects admitted requests with HTTP 409 and code `session-busy`.
Successful forgetting returns `state: absent`. It removes backend state,
host snapshots, and the persisted reference. Repeating it is safe. Restart
does not restore the forgotten checkpoint. A later chat request can create
a new session with the same ID.

HTTP 500 with code `session-cleanup-pending` means cleanup needs a retry.
Inspect the session, then repeat `forget` after correcting the storage failure.
Other storage errors use `session-cleanup-failed` or
`session-inspection-failed`. Responses do not expose internal paths.
Forgetting retains checkpoint blobs, including blobs shared by other sessions.

### Session forking

`POST /v1/leone/sessions/fork` creates resident children at the parent's current
evaluated-token position. The parent is not advanced. The request body is:

```json
{"parent":"work-session","children":["branch-a","branch-b"]}
```

Every ID follows the chat session ID contract. `children` is nonempty, contains
no duplicates, and excludes the parent. Unknown fields and duplicate keys are
rejected. There is no position argument, including for hybrid models.
The parent and all children must fit within the resident session limit
(`--sessions`). The body limit is at least 1 KiB and grows only to fit that
limit's maximum child count with maximum-length, JSON-escaped IDs.

The parent may be resident, hibernated, or persisted. A hibernated parent wakes.
Each child ID must be absent from resident, hibernated, persisted, admitted,
and cleanup-pending sessions. All children are created or none are. With
`--session-store`, children are persisted like finished single-choice sessions.

HTTP 200 returns `schema_version: 1`, `parent`, `position` (the parent's evaluated
token count), and `children`. Each child has the inspect response fields and
`state: resident`:

```json
{"schema_version":1,"parent":"work-session","position":4,"children":[{"schema_version":1,"session_id":"branch-a","state":"resident","persistence":"disabled"},{"schema_version":1,"session_id":"branch-b","state":"resident","persistence":"disabled"}]}
```

Invalid bodies and resident-limit violations return HTTP 400 with
`invalid_request_error`. An admitted parent returns HTTP 409 `session-busy`;
an existing child returns HTTP 409 `session-exists`. An absent parent returns
HTTP 404 `session-absent`. Pending parent cleanup returns HTTP 500
`session-cleanup-pending`. Fork memory-budget failures return HTTP 507;
other fork failures return HTTP 500.

### Session store disk recovery

The session store does not reclaim unreferenced checkpoint blobs or
crash-left temporary files. Its disk use can grow and is not bounded by
`--sessions` or the memory budgets. Do not delete individual files while Leone
uses the store. An operating-system disk quota can limit the store's disk use.

If the store fills its filesystem or prevents startup, replace it as a unit:

1. Stop Leone.
2. Move the directory passed to `--session-store` to a backup. If the filesystem
   is full, move the backup to another filesystem.
3. Start Leone with the original path. Leone creates a new empty store.
4. Keep the backup unchanged until it is no longer needed for recovery or
   diagnosis.

The new store cannot continue or fork sessions from the backup. Prefix reuse
starts cold.

## Multiple choices

Set `n` to a value from `2` to the effective `--batch-size` to generate choices
from one prompt. Choice `i` uses `seed.wrapping_add(i)` and has session ID
`{completion_id}-{i}`. To continue one choice, pass its `leone_session` in the
next request.

The server admits the group as one scheduler request before changing the parent.
Its KV reservation covers the shared prompt and `n * max_tokens` output tokens.
Prefill runs once into the parent, then children fork and decode as one group.
Each decode quantum advances the least-advanced live choices first, with ties
ordered by choice index. Each emitted choice token consumes one budget token.

Without a requested session, the server creates a parent and may reuse a cached
prefix. The parent retains the prompt, and each completed child becomes an
ordinary session. Parent and child sessions use the existing persistence,
hibernation, and expiry rules. Before the fork, failure restores an existing
parent and drops a newly created parent. After the fork, the parent remains
available even if children fail or are cancelled.

Non-streaming responses return choices in index order. Each choice contains
`index`, `message`, `finish_reason`, and `leone_session`. With receipts enabled,
it also contains `leone_receipt`.
The top-level `leone_branch_group` contains `id`, `parent`, and an ordered
`choices` array of child IDs. There is no `x-leone-session` response header or
top-level `leone_receipt`. Usage counts the prompt once and sums generated tokens
across choices. Telemetry records the parent's prefill and the group's decode quanta.

Streaming responses interleave indexed role, content or tool, and terminal
chunks. Each terminal chunk contains that choice's `leone_session` and, with
receipts enabled, its `leone_receipt`. After all terminal chunks, the server
emits optional usage, a chunk with empty `choices` and `leone_branch_group`, and
`[DONE]`.
All choices share the bounded output queue. A disconnect or full queue cancels
the group at the next boundary.

A choice-local failure ends that choice with `finish_reason: "error"` and an
`error` object containing `message` and `type`. Other choices continue. A batch
execution failure ends every choice selected in that step with an error.

### Cancel requests or choices

Send `POST /v1/leone/requests/{id}/cancel`, using the completion ID as `{id}`.
An empty body or `{}` cancels the request. For a multiple-choice request, send
`{"choice": 1}` to cancel only choice 1 at the next step boundary. The response
is HTTP 202 with `request_id`, `status`, and `choice` when supplied.
The diagnostic `/debug/service-requests/{id}/cancel` route uses the same handler.

If the whole request is cancelled before prefill commits, the original chat
returns HTTP 409 with code `request-cancelled`. An open stream sends the same
error followed by `[DONE]`. Leone writes no receipt for this request. A group
that has yet to fork keeps its previous parent session.

A cancelled choice returns `finish_reason: "cancelled"`. Leone discards its
child session. With receipts enabled, its receipt has `cancelled: true`. An
inactive choice, an out-of-range index, or a choice index on an `n=1` request
returns HTTP 404 with `choice is not active`. Unknown body fields and duplicate
keys return HTTP 400.

## Streaming

Set `stream` to `true` for server-sent events. Leone emits a role chunk, content
or tool-call chunks, a terminal chunk, and `[DONE]`. A TCP reset, failed
response write, or output queue failure cancels generation at the next runtime
boundary. Read EOF alone permits the client to finish sending its request and
keep reading the response.

The terminal chunk contains `finish_reason`. Completion chunks include
`usage: null`. With `include_usage: true`, a later chunk has an empty `choices`
array and usage counts. False, null, or an omitted option omits that usage
chunk.

Both response modes match `stop` on the original bytes, even across token
boundaries. Content ends before the matched sequence. Usage includes the
token that completes the match. The server replaces invalid UTF-8 after
matching.

If validation fails after stream headers, the server sends one SSE error event
and `[DONE]`. It does not send a second HTTP response.

Cancellation checks run between prefill chunks and decode quanta. Socket reads
and writes run in bounded transport workers. A slow sender uses one connection
slot. A slow reader fills its response queue and cancels at the next boundary.
The default request deadline is 30 seconds from accept. Queue saturation returns
HTTP 429, and deadline expiry before a response starts returns HTTP 408. Set
`--request-timeout-ms` to change the read, service, and ordinary write
deadlines. A terminal HTTP or SSE frame has a fixed 250 millisecond grace period
after the request deadline. The transport writes a fallback deadline response
without waiting for executor cleanup. If stream headers were sent, the fallback
is an SSE error, `[DONE]`, and the final chunk. The writer queues complete HTTP
responses and complete chunked frames. A socket write can still end partway
through a frame when its absolute deadline expires. It drops frames queued after
the deadline and closes when the grace period ends.

Each response queue holds at most `--max-output-bytes` payload bytes and 256
complete frames. The application-owned transport memory is bounded by
`max_connections * (64 KiB + 8 MiB + max-output-bytes + 256 frame slots)` plus
request metadata. The 8 MiB term covers the transient input copy while a
4 MiB body is parsed. Kernel socket buffers, thread stacks, and the bounded
rejection socket queue are outside this bound.

## Tools

Leone accepts function tools. Qwen3 uses JSON inside `<tool_call>`
markers. The Qwen3.5 architecture uses its native `<function=name>` and
`<parameter=name>` XML form. Official Llama mode also accepts its native JSON
`parameters` form. Leone parses the text into a `tool_calls` response.
Streaming requests send parsed calls in `delta.tool_calls`. Leone does not
execute tools. Assistant tool-call history must include matching tool results
before another message.

## Receipts

Response receipts are off by default. `leone serve` then creates no signing key,
writes no receipt file, and omits `leone_receipt` from every response, including
streaming, tool-call, and error responses. Pass `--receipt-dir <path>` or
`--signing-key <path>` to enable receipts. The other flag takes its default:
directory `receipts` and key `$HOME/.config/leone/response.key`, which `serve`
creates when absent. With receipts enabled, startup hashes the whole model file
(`leone run --serve` uses the registry hash instead), and each completed choice
carries a signed receipt. `leone receipt verify-response <json>` checks a written
receipt. `--audit-digests` requires receipts and fails at startup without them.

A session store or an execution plan also requires the model hash. The
server reuses the verified hash for these checks. An archive written for
another model fails to restore.

Audit digests default to off. With `n=1` and audit disabled, each completed
response includes a top-level `leone_receipt` with schema version 1 and no
`prefill`, `branch_group`, `audit`, or `sampler_definition`.
With `n=1` and `--audit-digests`, the response uses schema version 2 and carries
an audit binding. With `n>1` and audit disabled, each choice has a schema version
2 receipt. Its `branch_group` binds the group ID, parent session, choice index,
and choice count; `audit` is absent. With audit enabled, each choice also carries
an audit binding. Each receipt records the child replay, shared prompt, and choice
seed. Every receipt is also written under the receipt directory.

Version 2 requires `sampler_definition: "leone-sampler-2"`; sampler bits depend
only on logits, seed, and settings, with correctly rounded `exp` and exact sums.
Execution records carry the same identifier in `sampler.definition`.

`leone serve --audit-digests` binds each choice to raw FP32 logit digests and an
execution record in a schema version 2 receipt. Each digest covers the row
before penalties and sampling, including the row that produces a terminal EOS
or retained stop-sequence token. Each choice also writes
`<receipt-dir>/audit/<receipt_id>.json`, without an `INDEX.md` row. The audit
transcript contains the signed response, prompt tokens, generated tokens,
ordered digests, and execution record. Validation checks the signature and
all token, digest, and execution record hashes.

`sha256-tree-4k-1` splits little-endian FP32 row bytes into consecutive 4 KiB chunks
(last possibly shorter), hashes each `0x00 || chunk`, then hashes
`0x01 || ordered leaf digests` using SHA-256, without a vocabulary-size prefix.

`--audit-digests` adds a per-token digest cost. [Audit a response](audit.md#cost)
states it.

Execution records report runtime prefill advances and decode batch membership.
The runtime has no public KV span-plan or shared-token query, so records use
one private span covering the transcript and `shared_tokens: 0`.
Audited choices from separate requests run separately because choice indexes
identify batch rows only within one completion group.

Schema version 2 requires a `claim.prefill` object with these fields:

| Field | Meaning |
|---|---|
| `wall_ns` | Monotonic wall time summed across prefill calls attributed to the request. |
| `quanta` | Number of attributed prefill calls. |
| `computed_tokens` | Prompt tokens evaluated by prefill, including replayed tokens and excluding reused tokens. |
| `clock` | The clock name. It is always `"monotonic"`. |

The measurement excludes admission queueing, other requests' quanta, and HTTP
overhead. A branch group prefills its parent once. Each choice carries the
shared parent value. A fully reused prompt has zero `wall_ns`, `quanta`, and
`computed_tokens`. Validation requires `quanta <= computed_tokens <= prompt_tokens`.
Schema version 1 keeps its canonical serialization and omits
`prefill`.

The receipt records server-side inference completion. It does not prove client
delivery. If Leone cannot queue the final response, it invalidates the session
and keeps the immutable receipt. A later delivery failure leaves the completed
session and receipt available.

The response claim's `created_utc` is a receipt creation timestamp, not a
duration. `/debug/service-metrics` reports TTFT and completion latency, which
include scheduling time. `/debug/service-trace` records prefill chunk timestamps
without execution durations. The signed `claim.prefill` object reports isolated
prefill time for schema version 2.

The receipt contains its Ed25519 public key. Self-verification proves that its
claim and signature agree. To establish signer identity, compare that key with
a trusted key distributed separately.

## Security

The default bind address is `127.0.0.1:8080`. A non-loopback address requires
`--allow-remote`.

Leone does not implement authentication, authorization, application quotas, or
TLS. Before exposing it to a network, put a trusted proxy in front of it.
Browser origins are denied by default. Set `--cors-origin <origin>` for each allowed origin.
Set `--proxy-origin <origin>` only when the proxy boundary controls that origin.
Allowed origins receive `Access-Control-Expose-Headers: X-Leone-Session`, so
browser code can read the session identifier returned by the server.
Connections are bounded per client IP. Set `--trusted-proxy <ip>` only for a
proxy address that appends `X-Forwarded-For`. Leone scans that header from
right to left, skips configured trusted proxy addresses, and uses the first
untrusted address. Missing, invalid, or all-trusted values use the proxy IP.

## Context and terminal state

`--context-limit <n>` caps each session at a nonzero value within the model context.
A request whose prompt or output budget exceeds that limit receives HTTP 400.
The server does not shorten a requested output budget.

Prefix admission credit uses the runtime reuse check, including context capacity
and KV type. Host wake and archive replay receive no credit before leasing.
The server removes terminal scheduler records and output copies after each loop.
Cumulative counters and bounded debug traces remain available.

If no output limit is supplied, the same context check applies to the default
512-token budget. A failed host wake invalidates that in-memory session;
a configured session store can retain its replay archive.

## Prefix reuse metrics

Inspect the prompt token counts with:

```sh
curl -sS http://127.0.0.1:8080/debug/service-metrics | jq '.realized_prompt_tokens'
```

The counters include requests that ended with a recorded `SessionReplay`,
including requests cancelled after prefill. In-flight requests and requests
without a replay record contribute nothing.

| Field | Count |
|---|---|
| `reused_tokens` | Prompt tokens served from retained KV state. |
| `replayed_tokens` | Archived prompt tokens recomputed during restore. |
| `computed_tokens` | Remaining prompt tokens computed by prefill. |
| `planned_credit_tokens` | Admission credit for the same recorded requests. |
| `credit_shortfall_tokens` | Sum of positive differences between planned credit and realized reuse. |

`prefix_reuse_sources.reused_tokens` records plan-time credit for leased
requests. Host wake can reuse more tokens than admission credited. These
counters do not measure hardware cache hits or prove client delivery.
If `counter_overflowed` is true, cumulative counts have saturated.

## Agent adapter

`scripts/agent-adapter.py` runs unmodified aider 0.86.2 processes in isolated
Git worktrees. The proxy waits for every agent's first request, finds their
common prefix of whole messages, prefills one parent, and forks one child per
agent. It injects `leone_session` at `/agents/<k>/v1/chat/completions` and forwards
SSE bytes as they arrive. `--max-tokens` caps both output limit fields. Other
agent request fields stay unchanged. `requests.jsonl` records the actual request
bodies before and after injection.

The adapter reads `leone_receipt`, so the server must run with `--receipt-dir`.
The warm-up renders the common messages through the last non-assistant message
with `add_generation_prompt: false` and `max_tokens=1`. It omits trailing
assistant messages and the generation prompt. The retained messages must
contain the shared context file. The launch recipe enables `--audit-digests`,
so this `n=1` parent response uses schema version 2 and includes `prefill`.
The adapter checks that the parent's archive and fork position contain only its prompt tokens.
Each child's first receipt must report `session.reused_tokens` at least equal
to the parent's receipt prompt count. The archived prompt must also have the
parent as a strict token prefix. A mismatch stops setup and records the first
differing position and token IDs. The adapter requires read access to the
server's `--session-store` directory for this check. Archive read, parse, and
hash verification errors fail setup, appear in `run.json`, and set a nonzero
demo exit status.

Reuse is verified per child. A model whose template changes earlier messages
based on later ones fails the strict-prefix check, which stops setup.

Prepare the small fixture as a temporary Git repository, then start the CPU
server. These commands use the supplied release binary and an existing aider
installation. Set `AIDER` to its executable path.

Start the server in its own process group. On every shell exit, `cleanup_server`
signals the group, waits for the leader, then kills any remaining group member.
Disable shell job control so `setsid` keeps `$!` as the server PGID.

```sh
export LEONE="$PWD/target/release/leone"
: "${AIDER:?Set AIDER to an existing aider executable}"
S9_ROOT=$(mktemp -d)
cp -R scripts/agent-adapter-fixtures/repo "$S9_ROOT/repo"
git -C "$S9_ROOT/repo" init -q
git -C "$S9_ROOT/repo" add .
git -C "$S9_ROOT/repo" -c user.name=Demo -c user.email=demo@localhost \
  -c commit.gpgsign=false commit -qm fixture
S9_PORT=$(python3.12 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')
set +m
setsid "$LEONE" serve -m models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  --backend cpu --bind "127.0.0.1:$S9_PORT" --sessions 8 --batch-size 1 \
  --context-limit 8192 --prefill-chunk 128 --max-connections-per-client 16 \
  --request-timeout-ms 600000 --receipt-dir "$S9_ROOT/receipts" \
  --session-store "$S9_ROOT/sessions" --audit-digests >"$S9_ROOT/server.log" 2>&1 &
S9_PID=$!
cleanup_server() {
  kill -TERM -- "-$S9_PID" 2>/dev/null || true
  for _ in 1 2 3 4 5; do
    kill -0 "$S9_PID" 2>/dev/null || break
    sleep 1
  done
  kill -KILL -- "-$S9_PID" 2>/dev/null || true
  wait "$S9_PID" 2>/dev/null || true
}
trap cleanup_server EXIT
trap 'cleanup_server; exit 130' INT
trap 'cleanup_server; exit 143' TERM
trap 'cleanup_server; exit 129' HUP
until curl -fsS "http://127.0.0.1:$S9_PORT/health" >/dev/null; do
  kill -0 "$S9_PID" || exit 1
  sleep 1
done
python3.12 scripts/agent-adapter.py demo --repo "$S9_ROOT/repo" \
  --tasks scripts/agent-adapter-fixtures/tasks.json --work-dir "$S9_ROOT/run" \
  --aider "$AIDER" --upstream "http://127.0.0.1:$S9_PORT" \
  --session-store "$S9_ROOT/sessions" --agents 2 --context-tokens 256 \
  --max-tokens 64 --setup-timeout 600 --agent-timeout 600
```

Use `--agents 5` for the five-task demo. The adapter pins `HEAD` once and records
its commit ID in `run.json` as `commit`. Context and agent worktrees use that
commit, excluding staged, unstaged, and untracked changes.
The context file concatenates committed UTF-8 text files in path order with
path headers. It excludes symlinks, submodules, and files containing NUL bytes.
Sizing probes use server receipts, including the probe's chat-template tokens,
to enforce `--context-tokens`. These probes run before the parent warm-up and appear in
`run.json`. Context truncation retains a prefix of whole files.
`context.outcome` is `complete` or `truncated`. The context record includes
`original_bytes`, `retained_bytes`, `original_files`, and `retained_files`.
Byte counts include path headers and separators. File counts include only
eligible text files. If only the chat template fits, setup fails and records
zero retained counts.

Context probes are included in the cold-start clock. The clock starts at
`demo` entry and records the parent response, completed fork, and each agent's
first SSE content delta. Agent finish events use the same monotonic clock.
It excludes server startup and model loading.

Each agent records these finish events in `run.json`:

| Field | Event |
|---|---|
| `last_sse_byte_seconds` | The proxy's last successful SSE byte-block write and flush, across all requests from that agent. This includes terminal events and `[DONE]`. |
| `process_exit_seconds` | The adapter observes aider exit after the process wait returns, including a timeout kill, before running task tests. |

Both fields contain `{"status": "measured", "value": <seconds since demo entry>}`
when observed. A successful flush marks proxy forwarding; it does not prove
that aider consumed the bytes. EOF waiting and receipt validation do not advance
the recorded SSE event. If the agent never forwarded SSE bytes,
`last_sse_byte_seconds` contains `{"status": "unavailable", "reason": "no_sse_bytes_forwarded"}`.
An unobserved process exit uses `reason: "process_exit_not_observed"`, including
an agent that never launched.

`cold_start.parent_request_duration_seconds` measures the client warm-up call
through reading and parsing its response. Its measured value names
`source: "client_monotonic_parent_request"`. It includes request overhead,
queueing, and server work. It excludes earlier setup and the later fork.
`cold_start.parent_response_seconds` remains elapsed time since demo entry.
An incomplete warm-up duration has `status: "unavailable"` and
`reason: "parent_request_not_completed"`.

`cold_start.parent_prefill_duration_seconds` consumes the signed
`leone_receipt.claim.prefill.wall_ns` field and converts it to seconds. Its
measured value names `source: "leone_receipt.claim.prefill.wall_ns"`. The value
excludes admission queueing, other requests' quanta, and HTTP overhead. The
client request duration remains in `parent_request_duration_seconds`.
When a legacy schema version 1 receipt omits `prefill`, the adapter records
`status: "unavailable"`, `reason: "server_prefill_duration_not_reported"`, and
`missing_server_field: "leone_receipt.claim.prefill.wall_ns"`. It does not infer
isolated prefill from the client duration or change the receipt.
The adapter rejects unsupported schemas and malformed prefill fields before
reporting a measured duration.

`run.json` records tool versions, server identity, model, context hash and token
count, receipts, reuse, process results, test results, and failures. Paths to
artifacts are relative to the work directory. Worktrees remain available for
inspection. Agent and test failures do not set the demo's exit status; setup
failures do. The small model need not solve the fixture tasks.

Common-prefix detection needs all first requests before `--setup-timeout`.
The common prefix must contain the shared context file. A completed fork alone
does not prove reuse.
Run `python3.12 scripts/agent-adapter.py --self-test` for the socket-free HTTP
handler tests, archive failure regressions, commit pinning, and context outcome
checks. Finish event and parent duration checks use a synthetic clock.
The tests use synthetic tokens and do not establish model reuse.

The OpenAI client checks run `n=2` only when service capabilities report a
choice or batch limit of at least two. If the endpoint omits that limit,
`check-openai-client.py --max-choices 2` enables them explicitly. The default is
one. `check-openai-client.sh` passes its configured server batch size.
Run `python3.12 -m unittest scripts/check-openai-client-test.py` with the OpenAI
client dependencies installed for the in-process SDK checks.
