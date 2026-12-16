# Evidence index

The checked-in evidence is linked below.
[Source inputs](./source-inputs.json) records the measured file hashes and executable modes.

- [Frozen streaming comparison](./concurrent-service-study.json): mixed requests, resident progress, memory, and all outcomes.
- [Internal batching gate](./batched-service-study.json): repeated batch-limit-one and shared-batch comparisons.
- [Qwen3 common-oracle comparison](./quality-concurrent-service.json): Leone and llama.cpp Q4 against the same BF16 reference.
- [Llama common-oracle comparison](./quality-llama-v03.json): Leone and llama.cpp Q4 against the same F16 reference.
- [OpenAI Python client workflow](./openai-client-check.json): forks, context growth, reset isolation, and recovery.
- [Metal RMSNorm profiles](./metal-rms-reduction/): paired operation measurements before and after the parallel row reduction.
  Durations include host dispatch and backend wait. Quality: unverified.
- [Qwen3.8-27B hybrid memory, 8K context](./hybrid-memory-estimate-4090-fp32-conv.json) and
  [32K context](./hybrid-memory-estimate-4090-32k-fp32-conv.json): tensor estimates
  with the current FP32 convolution history. Target and drafter residency,
  scratch, and device headroom remain unmeasured.
- [Proposed BF16 convolution history, 8K context](./hybrid-memory-estimate-4090.json)
  and [32K context](./hybrid-memory-estimate-4090-32k.json): layout comparisons.
  The current recurrent sequence implementation does not use this layout.
- [Metal decode, multi-row GEMV and asynchronous submission](./metal-decode-wp6/): paired M4
  model runs before and after the change for Llama-3.2-1B, Qwen3-8B, and Qwen3.5-9B.
  Dense runs use the benchmark API (schema v1). Qwen3.5 runs use the generation API
  (schema v2); their baseline source is the earlier tree with only the harness change
  applied. Durations include host dispatch and backend wait. Quality: unverified.
- [Metal prefill chunk order](./metal-prefill-chunk-order/): paired M4 model runs at
  prefill chunks of 1, 8, and 15 tokens. The baseline selects the product order by
  chunk length; the candidate selects the SIMD-group matrix order for every chunk.
  Durations include host dispatch and backend wait. Quality: unverified.
- [Metal prefill matrix staging](./metal-prefill-matrix-staging/): paired M4 model
  runs at prefill chunks of 1, 8, and 15 tokens. The baseline selects the product
  order by chunk length. The candidate stages SIMD-group matrix weights in spans
  and selects only the token tile by chunk length. Durations include host dispatch
  and backend wait. Quality: unverified.
- [Metal hybrid chunk prefill](./metal-hybrid-chunk-prefill/): Qwen3.5-9B Q4_K_M
  runs on the M4 with the first 4096 and 32768 tokens of
  [the recorded prompt](./metal-hybrid-chunk-prefill/prompt.txt), prefill chunks
  of 4096 rows through decode-row GEMV and decode attention rows, and 16 decode
  tokens. That chunk path is removed. Each run has one warmup and one measured
  generation. Durations include host dispatch and backend wait. Memory peaks are
  Leone-owned tracked allocations, not physical Metal peaks. Quality: unverified.
- [Metal hybrid prefill GEMM](./metal-hybrid-prefill-gemm/): the same model,
  prompt, token counts, and decode length as the chunk prefill records, through
  the runtime's adaptive prefill chunks (`prefill_gemm`, partitioned span
  attention, and recurrent rows). Hybrid records omit `prefill_chunk_tokens`
  because the runtime sizes chunks. Each run has one warmup and one measured
  generation. Durations include host dispatch and backend wait. Memory peaks are
  Leone-owned tracked allocations, not physical Metal peaks. Quality: unverified.
- [M4 branch gate qualification run](./v0.5-experiments/G6-m4-qualification/):
  Qwen3.5-9B Q4_K_M, five branches of 1024 decode tokens from one resident
  32768-token prefix through batched hybrid decode, against one branch from the
  same prefix, with five repetitions of each arm. The source is a clean release
  tree. The recorded ratio exceeds
  `ratio_limit`, so `gate_met` is false. The linked N2 record compares every
  batched row with the same branch decoded alone. Memory peaks are Leone-owned
  tracked allocations since backend creation, including model load, not physical
  Metal peaks.
- [M4 branch gate development run](./v0.5-experiments/G6-m4/): Qwen3.5-9B
  Q4_K_M, five branches of 1024 decode tokens from one resident 32768-token
  prefix through batched hybrid decode, against one branch from the same prefix.
  This is a development qualification with one repetition, not the release gate
  run. The recorded ratio exceeds `ratio_limit`, so `gate_met` is false. The
  linked N2 record compares every batched row with the same branch decoded alone.
  Memory peaks are Leone-owned tracked allocations, not physical Metal peaks.
- [M4 baseline profiles](./metal-baseline/): unchanged source, fixed prompt,
  Qwen3-8B and Llama-3.2-1B model runs, and separate synthetic operations.
  Linked quality records remain unverified. Tracked allocation peaks exclude
  external Metal memory. Power and physical device traffic were not measured.
- [I1 integrated hybrid decode harness](./v0.5-experiments/I1/): raw traces and harness only,
  with no reduced receipt. Workload: Qwen3.5-9B Q4_K_M
  through the public hybrid batch runtime at 8K and 32K contexts, widths 1 and 5,
  greedy and top-p sampling (temperature 0.8, probability 0.95, row index as seed),
  with deferred digests and session-record persistence. Each arm starts with cold
  chunked prefill on an empty session; width 5 forks it into five leaf sessions,
  each with `reserve_hybrid_decode` for its warmup and measured steps. Each steady
  step must contain zero runtime `cudaMalloc*` calls and one runtime device-to-host
  `cudaMemcpy*` call, counted by nsys/CUPTI inside the `i1.step` ranges.
  `I1/harness/run.sh MODEL WORK_DIR` builds `i1_hybrid_decode` from a clean
  committed tree into a fresh `target/i1/` directory and runs the arms;
  `I1/harness/reduce.sh WORKTREE MODEL WORK_DIR` reduces the traces with E5's
  analysis code. Both accept `--output-dir DIR` and refuse an existing receipt.
- [CUDA baseline profiles](./cuda-baseline/): unchanged source and pinned
  llama.cpp captures. The ordinary engine runs use different prompt inputs.
- [Greedy batch comparison](./cuda-baseline/greedy-service-candidate.json):
  matched requests and transcripts, linked baseline, reverse-order recheck,
  and separate transfer profiles. This single-workload study has unverified
  quality. Profiler transfer totals cover the observed trace interval.
- [Qwen3.8-27B NInfer reproduction](./competitor-qwen38/): the complete pinned
  Spec-Bench first-turn workload, terminal stream checks, and GPU telemetry.
  Quality remains unverified. No locally measured comparison denominator is
  included. The directory retains the raw rows, summaries, and logs.

The comparison manifests link the full precision quality records:

- [Qwen3, leone_q4](./2026-09-11T18:18:33Z-quality-db8f6bb8.json)
- [Qwen3, llama_q4](./2026-09-11T18:18:52Z-quality-d76766b1.json)
- [Llama, leone_q4](./2026-09-11T18:20:26Z-quality-3e839ef9.json)
- [Llama, llama_q4](./2026-09-11T18:20:36Z-quality-b5b405af.json)

The timestamped plan-search records authenticate the checked-in SM89 plans.
`quality-qwen3-8b.json` is the historical quality reference for the earlier service study.

Model files, full logits, temporary HTTP responses, and signing keys remain
outside the public tree. Published experiment logs pass the public-tree audit.

To reproduce a Metal operation profile, check out `source.git_commit` from its
runtime record. Match the recorded hardware and build settings. On Apple silicon, run:

```sh
cargo +1.92 run --locked --release -p leone-metal --example metal_profile -- \
  --repetitions 16 --receipt-dir receipts
cargo +1.92 test --locked --release -p leone-metal --test rms_oracle
```

The operation profiles do not measure end-to-end decode speed.
