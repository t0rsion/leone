# Attention experiments

E2 measures shared-prefix decode for 1 and 5 rows at a 128K prefix.
E3 measures causal prefill at 32K tokens. Both compare device-generated inputs
against a multithreaded FP64 CPU oracle. Both harnesses include
`crates/leone-cuda/cuda/ie_cuda.cu` and launch the production kernels
(`attention_rows_launch`, `ie_flash_prefill_f16`).

From the repository root, compile without accessing the GPU:

```sh
python3 research/v05_attention/run.py e2 --build-only
python3 research/v05_attention/run.py e3 --build-only
taskset -c 16-31 target/v05_attention/e2_decode_rows --oracle-self-test
taskset -c 16-31 target/v05_attention/e3_flash_prefill --oracle-self-test
```

The self-tests execute CPU code only. They compare two-pass and online FP64
softmax to `1e-12`. E2 also checks planner coverage and false sharing claims.
The build requires CUDA 13 and targets SM89.

Run either experiment on the GPU:

```sh
python3 research/v05_attention/run.py e2
python3 research/v05_attention/run.py e3 --out-dir receipts/v0.5-experiments/E3
```

The runner locks `/tmp/leone-gpu.lock` only during GPU execution. It records
compiler resources, source hashes, GPU state, raw samples, and independently
recomputed criteria in a new timestamped receipt. Existing receipts remain
unchanged. Other compute processes mark `gpu_idle: false`.

Both binaries accept `--correctness-only` or `--timing-only`. The default runs
both. Timing-only output has `quality: unverified` and cannot pass overall.
Diagnostics use stderr; each binary writes one JSON object to stdout.

E2 freezes maximum absolute error at `1e-5` and requires bitwise equality across
sharing and batch changes. At each suffix length (0, 512, 1024), the 5-row
median must reach `0.8 TB/s` and stay within `1.1` times the 1-row median.
The byte count includes mapped K and V plus partial writes and reads.
Eight distinct layers prevent consecutive calls from reusing KV through L2.

E3 freezes maximum absolute error at `2e-3` and mean absolute error at `1e-4`,
against the unrounded FP32 query oracle. At least 60 TFLOPS means adopt;
40 through less than 60 means adopt and report. Below 40 means use the bounded
cuBLASLt fallback and report. Oracle success is required in either adoption band.
The causal FLOP count includes QK and PV, counts each multiply-add as 2 FLOPs,
and includes each query's own key. Tolerances must not change during kernel tuning.
