# Concurrent service evidence

This page records a study from an earlier release. The complete record is
[concurrent-service-study.json](../receipts/concurrent-service-study.json). It
records source commit `6956ca4f8a6d994a8ec05207875adf975155abd7`. Values below are copied from that record,
[quality-concurrent-service.json](../receipts/quality-concurrent-service.json), and
[quality-llama-v03.json](../receipts/quality-llama-v03.json).

![Streaming comparison](concurrent-service.svg)

Model SHA-256: `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`.

## Streaming comparison

The frozen workload uses 12 repetitions and 6 requests per repetition.
Each run starts a fresh server. Variant order is balanced.
TTFT ends at the first nonempty content event. Throughput includes prompt processing and stream completion.

| Variant | Completed | Losses | TTFT p50 (ms) | TTFT p95 (ms) | Completion p95 (ms) | Aggregate throughput p50 (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| leone_batch1 | 72 | 0 | 637.2648045000001 | 1332.62178865 | 2092.8790927 | 129.89597350837536 |
| leone_batch4 | 72 | 0 | 402.0929075 | 804.41072055 | 1347.18630395 | 192.33364930404306 |
| llama_server | 72 | 0 | 25.180988499999998 | 33.450080050000004 | 780.1260029499999 | 298.77452527906877 |

llama.cpp can decode all active slots. Leone limits each dispatch to one or four requests.
The shared limits cover context, KV type, request schedule, sampling controls, and chat template.
Prompt token counts match. The API does not expose prompt token identities.

## Resident progress and physical memory

| Variant | Runs with resident progress | Runs with disconnect recovery | Maximum tracked device bytes |
|---|---:|---:|---:|
| leone_batch1 | 12 | 12 | 5720288144 |
| leone_batch4 | 12 | 12 | 5710180892 |

The trace requires decode between two positive prefill chunks of a different request.
Device bytes include model weights, KV, activations, and retained workspaces.
CUDA library and graph object byte sizes remain untracked. See [memory accounting](memory-accounting.md).

## Common quality reference

| Model | Subject | Scored positions | Mean KLD (nats) | Top-1 agreement |
|---|---|---:|---:|---:|
| Qwen3 8B | leone_q4 | 2399 | 0.03085331714411758 | 0.9162150896206753 |
| Qwen3 8B | llama_q4 | 2399 | 0.03252519597837535 | 0.9145477282200917 |
| Llama 3.2 1B | leone_q4 | 2399 | 0.05048989915226688 | 0.8595248020008337 |
| Llama 3.2 1B | llama_q4 | 2399 | 0.05303592062784794 | 0.8553563984993747 |

The BF16 or F16 llama.cpp oracle is independent of Leone. It shares code with the llama.cpp subject.
Quality covers direct chunked evaluation. Exact CUDA differential tests cover the concurrent runtime path.

## Limits

- The comparison covers one RTX 4090 and one Qwen3 GGUF workload.
- Content-event intervals use socket read-completion timestamps. They are not token intervals.
- The harness records clocks and power during service. It does not lock clocks.
- The recorded runs use blocking HTTP I/O. Current transport workers isolate reads and writes. The workload uses local clients that read responses without an injected delay.
- Disconnect recovery observes a fresh session. The lifecycle tests separately check state release.
- Results do not establish superiority over other engines, models, or hardware.
