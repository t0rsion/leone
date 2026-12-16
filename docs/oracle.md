# Correctness oracles

A result ships only when an implementation-independent oracle can reject it.
The production path and oracle must not share the operation under test.
Script and fixture paths name files in a source checkout.

## Quantized blocks

Each supported GGUF block format has a scalar decoder. Tests enumerate every
payload byte code for the format and compare full decoded blocks. Partial blocks
return a typed error.

The CPU, CUDA, and Metal quantized import paths compare against the same scalar
contract. Parser recognition of a GGUF type does not make it a runtime format.

## CUDA kernels

Kernel tests use FP64 or composed scalar references. Tests cover production
shapes, boundary shapes, ties, cancellation points, and deterministic reruns.
Bitwise equality is required where the contract fixes reduction order. Other
operations state an absolute or relative error bound.

## Sampling

The sampling oracle computes each distribution in FP64. It materializes the
full categorical row and applies truncation in the documented order. Greedy
sampling chooses the lowest token identifier on a finite tie. A row without a
finite logit fails.

The CPU test
`correction_residual_reconstructs_the_target_over_ten_million_random_cases`
in `crates/leone/tests/correctable_oracle.rs` checks ten million random cases.
For target distribution `p` and draft distribution `q`, speculative
verification checks that

```text
min(p, q) + (1 - sum(min(p, q))) * normalize(max(p - q, 0)) = p.
```

## Sessions and scheduling

The ignored CUDA tests in `crates/leone-cuda/tests/model_exactness.rs` run on
Qwen3 8B and Qwen3.5 9B. The session tests compare uninterrupted generation
with live and restored sessions at randomized cut points. The fork and
hibernation tests compare each child with an independently evaluated
continuation. Cancellation must release the child state.

The ignored test `cuda_qwen35_9b_scheduler_transcripts_match_isolated`
compares each interleaved transcript with isolated execution. Admission, KV
reservation, cancellation overshoot, and quantum size are explicit bounds.

## Quality

A quality receipt binds four values:

- corpus SHA-256,
- oracle model SHA-256 and recorded dtype,
- KLD definition,
- sample count.

## Quantized quality against a BF16 oracle

`leone quality` compares Leone logits with logits from the pinned llama.cpp
BF16 or F16 oracle on one token stream. It prints the sample count, the KLD
mean, p50, p99, and maximum in nats, and the top-1 agreement.

To locate a change in decode, compare two captures of the same model
with the same token history. The first logit difference gives the
zero-based row, token ID, and both FP32 bit patterns. The first top-1
difference gives each winning token ID and its logit margin over the
runner-up. A change in bits can leave the winner unchanged. Both row
numbers refer to the full input, even with `--score-row-first` and
`--score-row-last`.

Tokenize with the Q4 subject model, then reuse the little-endian u32 token
file for every run. Each 512-token window starts with an empty context, so a
2,400-token stream scores 2,399 rows across overlapping windows:

```text
scripts/fetch-llama-cpp.sh
scripts/build-llama-oracle.sh
mkdir -p target/quality
leone eval -m models/Qwen3-8B-Q4_K_M.gguf --corpus corpus/quality-v03.txt \
  --token-limit 2400 --tokens-out target/quality/tokens.bin
scripts/run-llama-oracle.sh models/Qwen3-8B-BF16.gguf target/quality/tokens.bin \
  target/quality/oracle.f32 target/quality/oracle.json 512
leone eval -m models/Qwen3-8B-Q4_K_M.gguf --tokens target/quality/tokens.bin \
  --window 512 --logits target/quality/subject.f32
leone quality --oracle target/quality/oracle.f32 --subject target/quality/subject.f32 \
  --tokens target/quality/tokens.bin --oracle-model models/Qwen3-8B-BF16.gguf \
  --subject-model models/Qwen3-8B-Q4_K_M.gguf
```

Add `--temperature 0.8 --top-p 0.95` to the quality command to compare
sampling at each scored row. The two models must list the same token strings
in the same order. Apply `--top-k`, `--top-p`, and `--min-p` in command-line
order. These flags leave the raw KLD and top-1 comparison unchanged.

Total variation measures the probability mass that moves between tokens.
Same-seed token disagreement is the fraction of seeds for which Leone's
sampler picks different tokens at the same position.

Support is the set of tokens with positive probability after sampling
filters. Subject mass outside oracle support sums the subject probabilities
for tokens the oracle assigns zero. The reverse comparison counts mass the
subject excludes. Both use the filtered probabilities before draw rounding.
For example, top-p can drop a token that has positive probability under the
full softmax. The command reports both means and the maximum in each
direction with its zero-based row.

Both rows must follow the same token history. The command checks file
sizes and vocabulary order. It cannot check how the rows were produced.

The sampler scans in token ID order. At each token it compares one draw with
the rounded cumulative probability. There are 2^53 equally likely draws for
a uniform 64-bit seed. The comparison counts the draws where the intervals
for the same token overlap. The last eligible token receives any rounding
remainder. The result covers one fixed position. It does not predict the
probability of matching a whole response.

The oracle runs on the CPU by default. `scripts/run-llama-oracle.sh` writes a
manifest with the model, token, window, executable, and device identities. Pass
`--backend metal` to `leone eval` on Apple silicon to measure the Metal path
against the same oracle files. The comparison covers direct eval logits. It
does not certify concurrent server numerics. `leone generate` and `leone bench`
have no oracle and print `quality: unverified`.

### Check the CPU attention reference

The pinned llama.cpp CPU flash attention kernel can accumulate F16 values
in F16 on short query batches. This can change decode and the last
microbatch of a window. [Upstream fixed the reduction](https://github.com/ggml-org/llama.cpp/pull/29810)
after the pinned revision.

The standalone oracle defaults to flash attention off on CPU and auto on
CUDA and Metal. Set `LLAMA_ORACLE_FLASH_ATTN=on`, `auto`, or `off` to
override it. The final script argument takes precedence. Check
`execution.flash_attention` in the manifest before reusing CPU results.
If the request was auto, enabled, or unknown, regenerate with flash attention
off. The manifest records the request. It cannot identify the kernel that ran.

To check the pinned library without a model, run this probe against its
shared CPU libraries. The probe uses one thread, a zero query, zero keys,
and unit values. The normalized weighted sum must be one in every lane.
The probe exits 1 on a mismatch and 2 on a setup or execution error.

```sh
src=external/llama.cpp
lib=${LLAMA_CPP_LIBRARY_DIR:-"$src/build/bin"}
mkdir -p target
c++ -std=c++17 -O2 -I"$src/ggml/include" research/oracle/constant_attention.cpp \
  -L"$lib" -Wl,-rpath,"$lib" -lggml-cpu -lggml-base -o target/check-cpu-attention
target/check-cpu-attention
```

Leone runs the same constant-value check in
`long_uniform_attention_preserves_constant_values` on CPU, CUDA, and Metal.
The FP64 tests with varying values also check the attention weights.
