# Roadmap

Leone has two goals: a contribution to the FOSS local LLM community, and a path
to a company. Both need users, so shipped and visible work comes before
internal evidence.

## Hardware

Leone targets one RTX 4090 (SM89) and one M4 Mac mini. SM120 is a correctness
and non-regression target. Leone does not claim breadth across GPUs.

## Niche 1: checked kernels

Every GPU kernel is tested against CPU reference code: a scalar reference for
each kernel, an exhaustive block-code test for each quantized format, and a
slow FP64 oracle for the sampler. See [the oracle contract](docs/oracle.md).

The same oracles can test other engines. A reproducible bug report filed
upstream counts as shipped work.

## Niche 2: features other engines lack

Leone builds one workload at a time. Before work starts, check what llama.cpp
and its forks ship. v0.5 ships branching decode on the hybrid Qwen3.5-9B model:
`n` continuations from one shared prefix in one batch step, with each branch
checked against the same branch decoded alone (N2 in
[branch numerics](docs/branch-numerics.md)).

## Parity with llama.cpp

Parity with llama.cpp on the supported models is a threshold, not a goal.
Leone borrows its ideas and credits them. A parity claim names the
`scripts/bench.sh` command and the commit that produced the table.

## Release cadence

The target is one release every two weeks. A release ships when the workspace
tests and the GPU differential tests pass on the release commit; see
[release checks](docs/release.md). Known limits ship as lines in
`CHANGELOG.md` when they cannot corrupt output on a default path.

## Next (proposed)

These items are proposals, not the owner's stated direction.

- Proposed: run the CPU reference oracles against llama.cpp kernels on the
  supported formats and file each reproducible disagreement upstream.
- Proposed: measure single-stream decode and prefill against llama.cpp on
  Qwen3-8B and Qwen3.5-9B Q4_K_M with `scripts/bench.sh` and `LLAMA_BENCH`
  set, then close any gap.
- Proposed: pick the next niche-2 workload after checking llama.cpp and its
  forks. MoE residency is one candidate.

## Outside the current hardware

AMD, Vulkan, multi-GPU execution, and Windows packages need hardware Leone
does not have. Kernels are reached through a backend trait that the CPU
reference path also implements, so a new backend does not change the runtime
core.
