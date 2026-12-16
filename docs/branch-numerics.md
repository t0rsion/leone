# Branch numerics

This page defines the numerical criteria for batched branch decode,
shared-prefix attention, and chunked prefill. Each criterion names its oracle
and its comparison. Kernel tests specify their tolerances.

Every comparison uses Q4_K_M weights, F16 KV, and FP32 recurrent state.
Activation precision follows the path. On CUDA, chunked prefill runs the
projection GEMMs as FP16 cuBLASLt matrix products (`tiled-cublaslt-fp16`).
Decode, and sequential prefill through decode, quantize activations to q8
(`q8_1` blocks) for the Q4_K GEMV.

## N1. Row independence, bitwise

For rows of distinct sequences, every row-batched backend method gives row r
the same bits alone or in a batch.

- Scope: every row-batched method on CPU, CUDA, and Metal:
  `recurrent_rows`, `head_norm_rope_rows`, `rms_norm_rows_q8`,
  `attention_decode_rows`, `kv_append_rows`, `argmax_rows`,
  `logit_digest_rows`, and the `gemm_rows` family.
- Inputs: random batches of 1 to 8 rows, random positions and span layouts,
  and random row order.
- Pass: each row's output bits equal a single-row call on that row.
- Limit: rows of one sequence inside a chunk depend on earlier rows by
  definition. N1 does not apply to them.
- CPU test: `crates/leone/tests/rows_independence.rs`.

## N2. Branch equivalence, bitwise

N-branch decode from one shared prefix produces, per branch, the same tokens
and logit digests as that branch decoded alone through the same engine and
span structure.

- Scope: N from 2 to 8, greedy and seeded temperature sampling, rows leaving
  the batch mid-run.
- Use `leone bench branches` to check a specific context on one device.
- Pass: identical token streams and identical `sha256-tree-4k-1` digests
  per branch.

## N3. Kernel oracles, bounded

Compare kernel outputs with the scalar reference on the same inputs.
Use the tolerance and accumulation precision in the kernel test.

- `gated_delta_scan_kernel` over T rows equals T chained one-row calls
  bitwise, outputs and slab. The CUDA tests are
  `recurrent_rows_equal_chained_single_row_calls_short` and `_long`. The Metal
  test is `recurrent_rows_equal_chained_single_token_kernels`.
- The CPU fallback bodies in `leone::backend::fallback` are the reference
  for row structure. The scalar CPU kernels are the reference for arithmetic.

## N4. Chunked prefill and decode against the BF16 oracle

Chunked prefill uses FP16 activations for projection GEMMs. Sequential
prefill through decode uses q8 activations. The recurrent scan keeps the
per-token arithmetic in both paths. Compare each path with a BF16 oracle
at the same positions. A difference between the two paths alone does not
measure either path's distance to the oracle.

CUDA prefill uses the first cuBLASLt heuristic algorithm, cached per handle
and matrix shape. The algorithm is not pinned across devices or library
versions. The reduction-scheme mask excludes split reductions but does not
fix internal accumulation order. Chunked prefill greedy tokens depend on the
SM count through the cuBLASLt algorithm choice. Attention splits are
device-independent through the canonical split rule. Prefill logits also
depend on the chunk layout; see the known limits in `CHANGELOG.md`.

The example `crates/leone-cuda/examples/n4_tail_logits.rs` writes logits
for `--arm sequential` or `--arm chunked`. The sidecar records chunk sizes,
the prefill method, and `quality: unverified`. The example computes no KL.

### Reading the historical comparison

`receipts/v0.5/correctness/n4.json` records the last 512 teacher-forced
positions before the final token of each context. It reports
KL(BF16 oracle || sequential Q4) and KL(sequential Q4 || chunked Q4)
in nats. It omits KL(BF16 oracle || chunked Q4). Use `exact_top1_rows`
for exact agreement and `top1_agreement_rows` for the near-tie rule.

Rule `near-tie-v1`. At scored position i, let s, c, and o be the sequential
Q4, chunked Q4, and BF16 oracle logit rows. Let a_s = argmax s and
a_c = argmax c. Let u1 and u2 be the two highest-ranked tokens of o.

- The quantization error of the leading gap is
  e_i = |(s[u1] - s[u2]) - (o[u1] - o[u2])|, in logits.
- The margin m is the median of e_i over the 512 scored positions of the
  same context and oracle device.
- Position i is a top-1 disagreement when a_c differs from a_s and either
  a_c is not among the two highest-ranked tokens of s, or
  s[a_s] - s[a_c] > m.
- Top-1 agreement is the count of positions that are not disagreements.

Ties in an argmax break toward the lower token id.

Stream `heldout-v1`. The document takes every `crates/**/*.rs` file of the
oracle source revision strictly after
`crates/leone/src/pretrained_draft/device/prepared.rs`, in component-wise path
order (Python `pathlib` order). That path is the last file of the earlier
`long` stream. A file is skipped when more than 20% of its lines of at least
40 characters repeat a line of an earlier kept file, counting the files before
that path. The document stops at 1,200,000 bytes. It shares no source file
with the `long` stream. The oracle record holds the document and token hashes.

## N5. State isolation

Fork, cancel, checkpoint, restore, nested fork, and parent eviction leave
other branches' KV storages, recurrent slabs, and workspace rows bitwise
unchanged.

- A failed hybrid step poisons its sequences
  (`HybridStateError::Poisoned`). A poisoned sequence is restored from a
  checkpoint or dropped.
- A failed `recurrent_rows` call publishes nothing to any slab. The CPU test
  in `crates/leone/tests/rows_independence.rs` checks every slab, windows
  included.

## Logit digest

`sha256-tree-4k-1` is a two-level SHA-256 tree over the row's bytes: each
logit's FP32 bit pattern as 4 little-endian bytes in vocabulary order.
Leaves are consecutive 4,096-byte chunks; the last chunk may be shorter.
Each leaf digest is SHA-256 over `0x00` then the chunk. The row digest is
SHA-256 over `0x01` then the leaf digests in order.
`leone::digest::logit_digest_sha256_tree` is the reference. Every backend's
`logit_digest_rows` matches it bitwise. Row identity is not hashed.
