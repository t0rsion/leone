#!/usr/bin/env python3
"""Check five seeded choices on CUDA or Metal against solo runs across cancellation and restart."""

import argparse
import json
import math
import os
import queue
import shlex
import shutil
import subprocess
import tempfile
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

CHAT = "/v1/chat/completions"
CHUNK = 64
STARTUP_TIMEOUT = 600
REQUEST_TIMEOUT = 130
SERVER_TIMEOUT_MS = 120000
PROMPT = "Reference example for the next question. " * 15 + (
    "Write an original short story in 500 words about a botanist sailing north. "
    "Start with a character's name. Begin immediately."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def resolve_binary(explicit):
    """Returns the binary path for a source checkout, archive, or install."""
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"leone binary is not a regular file: {path}")
        return path
    directory = Path(__file__).resolve().parent
    root = directory.parent
    if directory.name == "tools":
        prefix = root.parent.parent if root.parts[-2:] == ("share", "leone") else root
        binary = prefix / "bin" / "leone"
    else:
        binary = root / "target" / "release" / "leone"
    if binary.is_file():
        return binary
    installed = shutil.which("leone")
    if installed:
        return Path(installed).resolve()
    raise FileNotFoundError(f"could not find {binary} or leone on PATH. Pass --leone PATH")


def local_model(model):
    """Returns a local GGUF path, or None for a registry ID."""
    value = os.fspath(model)
    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()
    require(
        os.sep not in value and not value.lower().endswith(".gguf"),
        f"local model path is not a regular file: {value}",
    )
    return None


def model_command(model):
    path = local_model(model)
    return ["serve", "-m", str(path)] if path else ["run", os.fspath(model), "--serve"]


def replay_model(model):
    return os.fspath(local_model(model) or model)


def clean_environment():
    """Returns the child environment without a stale execution plan."""
    environment = os.environ.copy()
    environment.pop("LEONE_PLAN", None)
    return environment


@contextmanager
def server(args, root, model, scratch):
    command = [
        args.leone,
        *model,
        "--bind",
        "127.0.0.1:0",
        "--sessions",
        "12",
        "--context-limit",
        "2048",
        "--prefill-chunk",
        str(CHUNK),
        "--batch-size",
        "5",
        "--kv",
        args.kv,
        "--receipt-dir",
        root / "receipts",
        "--signing-key",
        scratch / "response.key",
        "--audit-digests",
        "--session-store",
        scratch / "sessions",
        "--request-timeout-ms",
        str(SERVER_TIMEOUT_MS),
    ]
    with subprocess.Popen(
        command, env=clean_environment(), stdout=subprocess.PIPE, text=True
    ) as child:
        ready = queue.SimpleQueue()

        def drain_stdout():
            try:
                for line in child.stdout:
                    if line.startswith("Leone serves http://127.0.0.1:"):
                        ready.put(line.split()[-1])
            finally:
                ready.put(None)

        reader = threading.Thread(target=drain_stdout, daemon=True)
        reader.start()
        try:
            try:
                base = ready.get(timeout=args.startup_timeout)
            except queue.Empty:
                raise TimeoutError(
                    "Leone did not accept requests within "
                    f"{args.startup_timeout:g} seconds. "
                    "Increase --startup-timeout for a slow first model download."
                )
            if base is None:
                try:
                    status = child.wait(5)
                except subprocess.TimeoutExpired:
                    raise ValueError("Leone closed stdout before it accepted requests")
                raise ValueError(f"Leone exited before it accepted requests (status {status})")
            yield base
        finally:
            child.terminate()
            try:
                child.wait(10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            reader.join(10)


def post(url, body):
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        request, timeout=REQUEST_TIMEOUT
    )


def call(url, body):
    with post(url, body) as response:
        return json.load(response)


def read_events(response):
    for line in response:
        if line.startswith(b"data:"):
            data = line[5:].strip()
            if data == b"[DONE]":
                return
            event = json.loads(data)
            require("error" not in event, event.get("error"))
            yield event
    raise ValueError("stream ended before [DONE]")


def finish(event, choice, finished):
    index = choice["index"]
    expected = "cancelled" if index == 1 else "length"
    require(choice["finish_reason"] == expected, f"choice {index}: {choice}")
    claim = event["leone_receipt"]["claim"]
    require(
        event["leone_session"] == claim["session"]["session_id"],
        f"choice {index} session differs from its receipt",
    )
    group = claim["branch_group"]
    require(group["choice"] == index and group["choices"] == 5, "wrong branch receipt")
    finished[index] = claim


def collect_choice(event, choice, text, finished):
    index = choice["index"]
    require(0 <= index < 5, f"unexpected choice {index}")
    require(index not in finished, f"choice {index} emitted after terminal event")
    content = choice["delta"].get("content")
    if content:
        text[index].append(content)
    if choice["finish_reason"]:
        finish(event, choice, finished)


def check_group(finished, sessions, cancelled):
    require(cancelled and set(finished) == set(range(5)), "incomplete branch group")
    ids = [finished[i]["session"]["session_id"] for i in range(5)]
    require(ids == sessions and len(set(ids)) == 5, "branch group session IDs differ")


def choices(base, body):
    finished, text = {}, [[] for _ in range(5)]
    cancelled = False
    with post(base + CHAT, dict(body, n=5, leone_session="parent", stream=True)) as response:
        sessions = []
        for event in read_events(response):
            if "leone_branch_group" in event:
                sessions = event["leone_branch_group"]["choices"]
            for choice in event["choices"]:
                collect_choice(event, choice, text, finished)
            if not cancelled and all(len(parts) >= 2 for parts in text):
                result = call(f"{base}/v1/leone/requests/{event['id']}/cancel", {"choice": 1})
                require(
                    result.get("status") == "cancelled" and result.get("choice") == 1,
                    f"choice cancellation was not accepted: {result}",
                )
                cancelled = True
    check_group(finished, sessions, cancelled)
    return finished, ["".join(parts) for parts in text]


def audit(root, claim):
    path = root / "receipts" / "audit" / (claim["receipt_id"] + ".json")
    return json.loads(path.read_bytes())


def check_schedule(root, claim):
    record = audit(root, claim)["execution_record"]
    chunks = record["prefill"]["chunks"]
    require(
        sum(chunks) == claim["prompt_tokens"] and all(0 < size <= CHUNK for size in chunks),
        f"unexpected prefill chunks {chunks}",
    )
    steps = [run["members"] for run in record["decode"] if run["steps"] > 0]
    require([0, 1, 2, 3, 4] in steps and [0, 2, 3, 4] in steps, f"unexpected batch rows {steps}")
    print(f"Prefill chunks {chunks}. Decode used five rows, then four.")


def compare(root, left, right, label, count):
    for field in ("model_sha256", "seed", "prompt_tokens_sha256"):
        require(left[field] == right[field], f"{label} differs in {field}")
    for claim in (left, right):
        require(
            claim["generated_tokens"] == claim["audit"]["digest_count"] == count,
            f"{label} has incomplete logit coverage",
        )
    a, b = audit(root, left), audit(root, right)
    for key in ("generated_tokens", "logit_digests"):
        require(len(a[key]) == len(b[key]) == count, f"{label} has incomplete {key}")
        for index, (x, y) in enumerate(zip(a[key], b[key])):
            if x != y:
                raise ValueError(f"{label} {key}[{index}] differs: {x} vs {y}")
    require(left["response_tokens_sha256"] == right["response_tokens_sha256"], "token hash differs")
    field = "logit_digests_sha256"
    require(
        left["audit"][field] and left["audit"][field] == right["audit"][field],
        f"{label} logit digest hash differs",
    )
    print(f"{label} matched {count} tokens and logit digests")


def collect(args, root, scratch, prompt):
    model = model_command(args.model)
    messages = [{"role": "user", "content": prompt}]
    body = {
        "model": "leone",
        "messages": messages,
        "seed": 77,
        "temperature": 0.8,
        "top_p": 0.95,
        "enable_thinking": False,
        "max_tokens": 48,
        "ignore_eos": True,
    }
    with server(args, root, model, scratch) as base:
        group, continuation = choices(base, body)
        require(group[1]["cancelled"], "choice 1 was not cancelled")
        require(
            0 < group[1]["generated_tokens"] < body["max_tokens"],
            "choice 1 cancellation did not shorten the requested branch",
        )
        session = group[1]["session"]["session_id"]
        state = call(base + "/v1/leone/sessions/inspect", {"session_id": session})
        require(state["state"] == "absent", "cancelled session survived")
        print(f"Model SHA-256 {group[0]['model_sha256']}")
        print("Choice 1 cancelled and discarded")
        check_schedule(root, group[0])
    checks = {claim["receipt_id"]: (claim, "standalone") for claim in group.values()}
    with server(args, root, model, scratch) as base:
        for index in (0, 2, 3, 4):
            solo = dict(body, seed=body["seed"] + index, leone_session=f"solo-{index}")
            claim = call(base + CHAT, solo)["leone_receipt"]["claim"]
            compare(root, group[index], claim, f"Choice {index}", body["max_tokens"])
            checks[claim["receipt_id"]] = (claim, "standalone")
            answer = {"role": "assistant", "content": continuation[index]}
            follow = dict(solo, messages=[*messages, answer], max_tokens=12)
            live = call(base + CHAT, follow)["leone_receipt"]["claim"]
            child = group[index]["session"]["session_id"]
            restored = call(base + CHAT, dict(follow, leone_session=child))["leone_receipt"]["claim"]
            compare(root, live, restored, f"Choice {index} after restart", follow["max_tokens"])
            reused = live["session"]["reused_tokens"]
            replayed = restored["session"]["replayed_tokens"]
            expected = group[index]["prompt_tokens"] + group[index]["generated_tokens"] - 1
            require(
                reused == replayed == expected,
                f"branch history changed ({reused} reused, {replayed} replayed, expected {expected})",
            )
            print(f"Live session reused {reused} tokens. Restart replayed {replayed}.")
            checks[live["receipt_id"]] = (live, "session")
            checks[restored["receipt_id"]] = (restored, "checkpoint")
    return checks


def check_replay(args, root, checks):
    require(len(checks) == 17, "expected 5 choices, 4 solo requests and 8 continuations")
    command = [
        args.leone,
        "audit",
        "check",
        "-m",
        replay_model(args.model),
        root.resolve() / "receipts" / "audit",
    ]
    if args.keep:
        print("Replay with", shlex.join(map(str, command)))
    for line in subprocess.check_output(command, env=clean_environment()).splitlines():
        row = json.loads(line)
        claim, source = checks.pop(row["receipt_id"])
        require(row["prefix_source"] == source, f"expected {source} for replay")
        require(
            row["matched_tokens"] == row["matched_digests"] == claim["generated_tokens"],
            "incomplete replay",
        )
    require(not checks, f"missing replay results for {list(checks)}")
    print("Exact replay matched every choice, solo request, and continuation")


def check(args, temporary, build):
    root = args.keep or temporary
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file else PROMPT
    require(prompt.strip(), "the prompt is empty")
    if args.keep:
        root.mkdir(mode=0o700, parents=True)
    try:
        if args.keep:
            (root / "build-info.json").write_bytes(build)
            print(f"Saving signed responses and token histories in {root}")
        with tempfile.TemporaryDirectory() as scratch:
            checks = collect(args, root, Path(scratch), prompt)
        check_replay(args, root, checks)
    except BaseException:
        if args.keep:
            shutil.rmtree(root)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Qwen3.5-9B registry ID or path to its GGUF")
    parser.add_argument("--leone", help="path to the leone binary")
    parser.add_argument("--kv", choices=("f16", "q8"), default="f16", help="q8 requires CUDA")
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=STARTUP_TIMEOUT,
        metavar="SECONDS",
        help="maximum time to wait for model loading and server startup (default: 600)",
    )
    parser.add_argument("--prompt-file", type=Path, help="UTF-8 user message for all five choices")
    parser.add_argument(
        "--keep", type=Path, metavar="DIR",
        help="save build info, signed responses, and token histories in a new directory",
    )
    args = parser.parse_args()
    try:
        require(
            math.isfinite(args.startup_timeout) and args.startup_timeout > 0,
            "--startup-timeout must be positive",
        )
        args.leone = str(resolve_binary(args.leone))
        raw_build = subprocess.check_output(
            [args.leone, "--build-info"], env=clean_environment()
        )
        build = json.loads(raw_build)
        features = build["features"]
        require("cuda" in features or "metal" in features, "five choices require CUDA or Metal")
        require("metal" not in features or args.kv == "f16", "Metal requires --kv f16")
        print(f"Leone {build['source_commit']} ({features})")
        with tempfile.TemporaryDirectory() as directory:
            check(args, Path(directory), raw_build)
    except urllib.error.HTTPError as error:
        raise SystemExit(f"HTTP {error.code}: {error.read().decode()}") from error
    except (KeyError, ValueError, OSError, TypeError, IndexError,
            subprocess.CalledProcessError) as error:
        raise SystemExit(f"Branch check failed: {error}") from error


if __name__ == "__main__":
    main()
