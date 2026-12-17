# Release checks

A release ships when the workspace tests and the GPU differential tests pass on
the release commit. The target is one release every two weeks.

## Tests

On the release commit, run the checks on the RTX 4090 with the GPU otherwise
idle:

```sh
LEONE_CORE_MATH_EXP_WC=<exp.wc> LEONE_CORE_MATH_LOG_WC=<log.wc> \
LEONE_E4_LOGITS=<logits.f32> \
  scripts/check.sh --gpu
```

`scripts/check.sh` runs rustfmt, clippy, `cargo test --workspace`, rustdoc,
and the Python tests on cores 16 to 31. `--gpu` adds the ignored tests in
release mode under `/tmp/leone-gpu.lock`. The first two variables name the
CORE-MATH worst-case files that the sampler tests pin by SHA-256.
`LEONE_E4_LOGITS` names `leone eval` logits of 8192 Qwen3.5 tokens for the
captured-row sampler tests. `LEONE_CUDA_DIAGNOSTIC_MODEL` defaults to
`models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf`. The ignored tests skip
`exhaustive_f32_cpu_math`, which runs in partitions set by
`LEONE_CPU_MATH_START` and `LEONE_CPU_MATH_END`.

`--gpu` passes only when every file that the ignored tests read is present.
Those files include `models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf`,
`models/Qwen3-8B-Q4_K_M.gguf`, `models/Llama-3.2-1B-Instruct-Q4_K_M.gguf`, and
the tokenizer directories `models/Qwen3.5-9B-official-c2022362` and
`models/Qwen3.8-27B-official-1d4bf0f2`. Some tests print a skip line and pass
when their file is absent; others fail. `git grep -n 'models/' -- crates`
lists every path that the tests and sources name.

On the M4, run the Metal and CLI tests. Set `LEONE_METAL_QWEN35_MODEL` to
the Qwen3.5 GGUF above. The dense tests use Llama 3.2 and Qwen3 separately.

```sh
cargo +1.92 test --release -p leone-metal
cargo +1.92 test -p leone-cli --no-default-features --features metal
LEONE_METAL_MODEL=models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  cargo +1.92 test --release -p leone-cli --no-default-features --features metal -- \
  --ignored serve_budget::metal_ --test-threads=1
LEONE_METAL_MODEL=models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  cargo +1.92 test --release -p leone-metal -- \
  --ignored --skip qwen_metal_ --test-threads=1
LEONE_METAL_MODEL=models/Qwen3-8B-Q4_K_M.gguf \
  cargo +1.92 test --release -p leone-metal -- \
  --ignored qwen_metal_ --test-threads=1
```

With the installed Metal binary, run the [client check](client-workflow.md)
to test streaming and session recovery on the M4.

## Complexity

```sh
taskset -c 16-31 scripts/check-rust-complexity.sh
```

The gate requires `rust-code-analysis-cli 0.0.25`. A library or binary function
fails above complexity 15. Functions at 11 through 15 are watch-listed:
refactor one when it changes for another reason. Tests and examples are exempt.
Swift source uses the pinned SwiftLint `0.65.1` `cyclomatic_complexity` rule
with the same limit. Set `LEONE_SWIFTLINT_BIN` to the installed binary. Without
SwiftLint on Linux, the gate skips Swift and prints `swift coverage=skipped`.
Set `LEONE_COMPLEXITY_BASELINE` to a saved source directory to report the line
count change.

## Package

```sh
LEONE_BUILD_CPUSET=16-31 scripts/package-release.sh --platform linux-x86_64
scripts/package-release.sh --platform darwin-arm64
```

Run the second command on Apple silicon. Each command builds one runtime
archive. Run `scripts/test-package-release.sh` to test the packager.

On each host, extract the native archive into an empty directory. Follow
the [archive guide](../packaging/README.md) to verify the manifest, check
five branches, replay the audit, and test the installer. Confirm that both
binaries report the same clean source commit with `leone --build-info`.

## PII check

After the archives exist, run:

```sh
scripts/check-public-tree.sh
```

It rejects personal paths, email addresses, secrets, and local-only files in
the tracked tree.

## Changelog and README

- Move the `Unreleased` entries in `CHANGELOG.md` under the version and date.
- A known defect ships as a line under "Known limits" only when it cannot
  corrupt output on a default path. A defect on a default path blocks the
  release until it is fixed or the path is off by default.
- The README describes the release it ships with.
- A number in the README, the CHANGELOG, or a public post is copied from the
  output of a benchmark script and names the command. `scripts/bench.sh` and
  `scripts/bench-branches.sh` print a table with the commit, the model SHA-256,
  and the GPU.
