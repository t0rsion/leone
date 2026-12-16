# Check the OpenAI Python client

The client check sends requests to a local Leone HTTP server. It covers two
concurrent streaming forks, response receipts, a matched stop sequence, an
official-template streamed function call, a truncated tool request, and
recovery after a client disconnect.

Run these commands from a source checkout. Use Python 3.11 or later. Create a
separate environment and install the pinned client:

```sh
python3 -m venv target/client-venv
target/client-venv/bin/python -m pip install -r scripts/client-requirements.txt
```

On the Linux test host, run the check with the GPU idle.

```sh
taskset -c 16-31 scripts/check-openai-client.sh \
  target/release/leone \
  models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  receipts/openai-client-check.json
```

On Apple silicon, omit `taskset -c 16-31` and use the Metal binary.
The wrapper starts the supplied binary on loopback with `--signing-key` and
`--receipt-dir`, so each response carries a receipt. It removes temporary
sessions and response files when the check ends. It preserves the server log
beside the output as `OUTPUT.server.log`. Neither output path may already exist.

The generated record includes the binary and model hashes, build provenance,
client version, installed environment versions, and every response receipt
with its digest. Streaming requests opt into the canonical usage event. The tool
workflow checks streamed deltas, uses the returned SDK assistant message for
the follow-up, and verifies that a one-token tool failure leaves the server
healthy.

The check does not verify receipt signatures; `leone receipt verify-response`
does. A receipt does not establish model quality.

The disconnect probe verifies subsequent service availability. It does not
observe cancellation cleanup. The CUDA lifecycle tests check buffer release.
This check does not measure performance.

The check also grows a conversation beyond its initial context bucket.
It sends TCP resets while another stream runs and rejects a cancelled survivor.
Reset timing does not identify the exact scheduler phase.

## Check installation and session recovery

`scripts/local_agent_workflow.py` extends the frozen client check without
changing its source. It uses the pinned `llama3.2:1b` registry entry. It requires
a native runtime package built from clean source and the pinned client
environment above.

Extract the runtime archive into a separate directory. With the GPU idle, run
the CUDA workflow:

```sh
taskset -c 16-31 target/client-venv/bin/python scripts/local_agent_workflow.py \
  --package path/to/extracted-runtime --backend cuda \
  --work-dir target/client-cuda-private --output receipts/client-cuda
```

On Apple silicon, use the native Metal package, `--backend metal`, and separate
work and output directories. Omit `taskset`.

The work and output directories must be new. The work directory retains the
installation, model cache, signing key, and session store. Keep it private.
The output directory contains redacted command logs, an append-only event
journal, and `workflow.json`. A failed stage produces `passed: false` and a
nonzero exit status. Existing directories fail before execution.

The workflow runs the package installer, interrupts a real model download,
and resumes the observed partial file. A restart from zero fails the resume
check. The downloaded model must match the registry hash.

The installed binary runs the frozen OpenAI client checks with the server's
default request deadline. Additional requests check the speculation disable
notice in ordinary and streamed responses. The workflow then:

- Restarts the server and restores a persisted continuation and fork.
- Compares greedy output token hashes for the same fork and continuation prompt.
- Kills the server after session inspection observes an active persisted lease.
- Restarts again and checks the committed checkpoint hashes before replay.
- Forgets the parent and child through the CLI, restarts, and requires absence.

Checkpoint identity checks read reference metadata from the private session
store. The store format is internal and can change. Each server process reports
the expected executable and model hashes. Input hashes are checked again
after the workflow.

These checks provide evidence only after execution on the named backend.
They do not measure performance, device buffer release, or general model
quality. A CUDA record does not establish Metal behavior.
