#!/usr/bin/env python3
"""Run isolated aider tasks through a shared Leone parent session.

The server must persist sessions in the directory passed with --session-store.
The adapter reads those archives to diagnose token mismatches without estimating.
"""

import argparse
import concurrent.futures
import contextlib
import hashlib
import http.server
import io
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request
import uuid
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
CHAT = "/v1/chat/completions"


def require(condition, message):
    if not condition:
        raise ValueError(message)


class InvalidAgentRequest(ValueError):
    """A chat request conflicts with the sessions managed by the adapter."""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def common_messages(requests):
    """Return the longest shared prefix of whole messages."""
    prefix = []
    for messages in zip(*(request["messages"] for request in requests)):
        if any(message != messages[0] for message in messages[1:]):
            break
        prefix.append(messages[0])
    return prefix


def warmup_body(requests, parent):
    """Warm the shared prefix through its last non-assistant message."""
    common = common_messages(requests)
    require(common, "first requests have no common messages")
    while common and common[-1]["role"] == "assistant":
        common.pop()
    require(common, "common messages have no non-assistant message")
    body = dict(requests[0])
    body.pop("max_completion_tokens", None)
    body.pop("stream_options", None)
    body.update(messages=common, leone_session=parent, stream=False, max_tokens=1,
                add_generation_prompt=False)
    return body


def forwarded_body(body, session, cap):
    forwarded = dict(body, leone_session=session)
    if cap is not None:
        forwarded["max_tokens"] = min(body.get("max_tokens") or cap, cap)
        if "max_completion_tokens" in body:
            forwarded["max_completion_tokens"] = min(body["max_completion_tokens"] or cap, cap)
    return forwarded


class Upstream:
    """Send JSON requests directly to one Leone server."""

    def __init__(self, url, timeout):
        self.url = url.rstrip("/").removesuffix("/v1")
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def open(self, path, body=None, timeout=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data=data,
                                         headers={"Content-Type": "application/json"})
        return self.opener.open(request, timeout=self.timeout if timeout is None else timeout)

    def json(self, path, body=None, timeout=None):
        with self.open(path, body, timeout) as response:
            return json.load(response)


def archived_tokens(directory, session):
    key = sha256(session.encode())
    reference = json.loads((directory / "refs" / f"{key}.json").read_text())
    blob = directory / "blobs" / (reference["blob_sha256"] + ".json")
    encoded = blob.read_bytes()
    require(sha256(encoded) == reference["blob_sha256"], "session archive hash differs")
    return json.loads(encoded)["evaluated_tokens"]


def response_receipt(value):
    """Return the response receipt that `leone serve --receipt-dir` attaches."""
    require("leone_receipt" in value, "the response has no leone_receipt; start leone serve with --receipt-dir")
    return value["leone_receipt"]


def prompt_tokens(tokens, claim):
    tokens = tokens[:claim["prompt_tokens"]]
    encoded = b"".join(token.to_bytes(4, "little") for token in tokens)
    require(sha256(encoded) == claim["prompt_tokens_sha256"],
            "session archive does not match the receipt prompt")
    return tokens


def parent_prefill_duration(claim):
    """Return the parent prefill duration from the signed receipt."""
    require(isinstance(claim, dict), "parent receipt claim is invalid")
    version = claim.get("schema_version")
    require(type(version) is int and version in (1, 2), "parent receipt schema_version is invalid")
    if version == 1:
        require("prefill" not in claim, "schema version 1 parent receipt forbids prefill")
        return {"status": "unavailable", "reason": "server_prefill_duration_not_reported",
                "missing_server_field": "leone_receipt.claim.prefill.wall_ns"}
    wall_ns = validated_prefill_wall_ns(claim)
    return {"status": "measured", "value": wall_ns / 1_000_000_000,
            "source": "leone_receipt.claim.prefill.wall_ns"}


def receipt_u64(record, field):
    """Read a required unsigned 64-bit integer from a receipt object."""
    value = record.get(field)
    require(type(value) is int and 0 <= value < (1 << 64), f"parent receipt {field} is invalid")
    return value


def validated_prefill_wall_ns(claim):
    """Validate a version 2 prefill object and return its wall time."""
    prefill = claim.get("prefill")
    require(isinstance(prefill, dict), "parent receipt prefill is invalid")
    require(set(prefill) == {"wall_ns", "quanta", "computed_tokens", "clock"},
            "parent receipt prefill fields are invalid")
    require(prefill.get("clock") == "monotonic", "parent receipt prefill clock is invalid")
    wall_ns = receipt_u64(prefill, "wall_ns")
    quanta = receipt_u64(prefill, "quanta")
    computed_tokens = receipt_u64(prefill, "computed_tokens")
    prompt_tokens = receipt_u64(claim, "prompt_tokens")
    require((wall_ns == 0) == (quanta == 0) == (computed_tokens == 0),
            "parent receipt prefill wall_ns, quanta, and computed_tokens must be all zero or all nonzero")
    require(quanta <= computed_tokens <= prompt_tokens,
            "parent receipt prefill requires quanta <= computed_tokens <= prompt_tokens")
    return wall_ns


def token_difference(parent, child):
    for position, (left, right) in enumerate(zip(parent, child)):
        if left != right:
            return {"position": position, "parent_token": left, "child_token": right}
    if len(child) < len(parent):
        return {"position": len(child), "parent_token": parent[len(child)], "child_token": None}
    return None


def new_agent(index):
    return {"index": index, "exit_code": None, "timeout": False,
            "test_exit_code": None, "test_timeout": False, "responses": [],
            "total_tokens": 0, "first_streamed_token_seconds": None,
            "last_sse_byte_seconds": {"status": "unavailable", "reason": "no_sse_bytes_forwarded"},
            "process_exit_seconds": {"status": "unavailable", "reason": "process_exit_not_observed"},
            "first_reuse_verified": None, "failures": []}


class Adapter:
    """Hold first requests until a measured parent session has been forked."""

    def __init__(self, args, upstream, started=None):
        self.args, self.upstream = args, upstream
        self.started = started if started is not None else time.monotonic()
        self.run_id = "adapter-" + uuid.uuid4().hex
        self.parent = self.run_id + "-parent"
        self.children = [f"{self.run_id}-{k}" for k in range(args.agents)]
        self.agents = [new_agent(k) for k in range(args.agents)]
        self.condition = threading.Condition()
        self.agent_locks = [threading.Lock() for _ in self.children]
        self.log_lock = threading.Lock()
        self.first = {}
        self.ready = False
        self.setup_error = None
        self.setup_deadline = None
        self.parent_tokens = []
        self.context_text = None
        self.record = {"run_id": self.run_id, "agents": self.agents, "failures": [],
                       "versions": {"python": platform.python_version(), "aider": None},
                       "server_identity": None, "model": None, "commit": None, "context": None,
                       "context_probes": [], "parent": None, "fork": None,
                       "cold_start": {
                           "parent_response_seconds": None, "fork_seconds": None,
                           "parent_request_duration_seconds": {
                               "status": "unavailable", "reason": "parent_request_not_completed"},
                           "parent_prefill_duration_seconds": {
                               "status": "unavailable", "reason": "server_prefill_duration_not_reported",
                               "missing_server_field": "leone_receipt.claim.prefill.wall_ns"}}}

    def elapsed(self):
        return time.monotonic() - self.started

    def log(self, event, **fields):
        entry = {"event": event, "seconds": self.elapsed(), **fields}
        with self.log_lock:
            with self.args.debug_log.open("a", encoding="utf-8") as output:
                output.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def fail(self, kind, error, agent=None):
        failure = {"kind": kind, "message": str(error)}
        with self.condition:
            target = self.record if agent is None else self.agents[agent]
            target["failures"].append(failure)
        self.log("failure", agent=agent, **failure)

    def abort(self, error):
        if isinstance(error, urllib.error.HTTPError):
            error = f"Leone HTTP {error.code}: {error.read().decode(errors='replace')}"
        if isinstance(error, subprocess.CalledProcessError):
            error = f"{error}\n{error.stderr!r}"
        with self.condition:
            if self.setup_error is None:
                self.setup_error = str(error)
                self.fail("setup", error)
            self.condition.notify_all()

    def arrive(self, agent, body):
        choices = body.get("n")
        if choices is not None and (type(choices) is not int or choices != 1):
            raise InvalidAgentRequest("the agent adapter requires n=1")
        if body.get("leone_fork_session") is not None:
            raise InvalidAgentRequest("leone_fork_session conflicts with the adapter's session fork")
        with self.condition:
            if self.setup_error is not None:
                raise ValueError(self.setup_error)
            if self.setup_deadline is None:
                self.setup_deadline = time.monotonic() + self.args.setup_timeout
            first = agent not in self.first
            self.first.setdefault(agent, body)
            leader = first and len(self.first) == self.args.agents
            self.condition.notify_all()
        if leader:
            self.prepare()
        with self.condition:
            arrived = self.condition.wait_for(
                lambda: self.ready or self.setup_error is not None,
                max(0, self.setup_deadline - time.monotonic()))
            if not arrived:
                self.abort("setup timeout while waiting for all first requests and the fork")
            if self.setup_error is not None:
                raise ValueError(self.setup_error)
        return first

    def setup_remaining(self):
        remaining = self.setup_deadline - time.monotonic()
        require(remaining > 0, "setup timeout during parent preparation")
        require(self.setup_error is None, "setup stopped during parent preparation")
        return remaining

    def prepare(self):
        try:
            self.warm_and_fork()
            with self.condition:
                require(self.setup_error is None, "setup expired before the fork completed")
                self.ready = True
                self.condition.notify_all()
        except Exception as error:
            self.abort(error)

    def warm_and_fork(self):
        requests = [self.first[k] for k in range(self.args.agents)]
        body = warmup_body(requests, self.parent)
        if self.context_text is not None:
            require(any(isinstance(message.get("content"), str) and self.context_text in message["content"]
                        for message in body["messages"]), "the common prefix does not contain the shared context file")
        self.log("parent_request", body=body)
        timeout = self.setup_remaining()
        started = self.elapsed()
        response = self.upstream.json(CHAT, body, timeout=timeout)
        completed = self.elapsed()
        self.record["cold_start"]["parent_response_seconds"] = completed
        self.record["cold_start"]["parent_request_duration_seconds"] = {
            "status": "measured", "value": completed - started,
            "source": "client_monotonic_parent_request"}
        receipt = response_receipt(response)
        claim = receipt["claim"]
        self.record["parent"] = receipt
        self.record["cold_start"]["parent_prefill_duration_seconds"] = parent_prefill_duration(claim)
        self.log("parent_response", receipt=receipt)
        require(claim["session"]["session_id"] == self.parent, "parent receipt names another session")
        evaluated = self.tokens(self.parent)
        self.parent_tokens = prompt_tokens(evaluated, claim)
        require(len(evaluated) == len(self.parent_tokens),
                "max_tokens=1 evaluated tokens beyond the parent prompt")
        fork = self.upstream.json("/v1/leone/sessions/fork",
                                  {"parent": self.parent, "children": self.children},
                                  timeout=self.setup_remaining())
        self.record["cold_start"]["fork_seconds"] = self.elapsed()
        self.record["fork"] = fork
        require(fork["position"] == claim["prompt_tokens"], "fork position differs from the parent prompt count")
        require([child["session_id"] for child in fork["children"]] == self.children,
                "fork response does not contain the requested children")
        self.log("fork", response=fork)

    def tokens(self, session):
        return archived_tokens(self.args.session_store, session)

    def receipt(self, agent, value, first):
        receipt = value["leone_receipt"]
        claim = receipt["claim"]
        require(claim["session"]["session_id"] == self.children[agent], "child receipt names another session")
        record = {"receipt_id": claim["receipt_id"], "reused_tokens": claim["session"]["reused_tokens"],
                  "prompt_tokens": claim["prompt_tokens"], "generated_tokens": claim["generated_tokens"],
                  "leone_receipt": receipt}
        self.agents[agent]["responses"].append(record)
        self.agents[agent]["total_tokens"] += claim["prompt_tokens"] + claim["generated_tokens"]
        self.log("receipt", agent=agent, **record)
        if first:
            try:
                self.verify_reuse(agent, claim)
            except Exception as error:
                self.agents[agent]["first_reuse_verified"] = False
                self.abort(error)
                raise
        if claim.get("cancelled"):
            self.fail("leone", "response was cancelled", agent)

    def verify_reuse(self, agent, claim):
        child = prompt_tokens(self.tokens(self.children[agent]), claim)
        mismatch = token_difference(self.parent_tokens, child)
        reused = claim["session"]["reused_tokens"]
        expected = self.record["parent"]["claim"]["prompt_tokens"]
        valid = mismatch is None and len(child) > expected and reused >= expected
        self.agents[agent]["first_reuse_verified"] = valid
        if not valid:
            message = (f"child {agent}: reused_tokens={reused}, parent_prompt_tokens={expected}, "
                       f"child_prompt_tokens={len(child)}, token_mismatch={mismatch}")
            self.fail("reuse", message, agent)
            self.abort(message)


class Events:
    """Observe SSE events while forwarding each received byte block immediately."""

    def __init__(self, state, agent, first):
        self.state, self.agent, self.first = state, agent, first
        self.pending = b""
        self.receipts = 0
        self.upstream_error = None
        self.done = False

    def feed(self, block):
        self.pending += block
        while b"\n" in self.pending:
            line, self.pending = self.pending.split(b"\n", 1)
            if line.startswith(b"data: "):
                self.event(line[6:].rstrip(b"\r"))

    def event(self, data):
        if data == b"[DONE]":
            self.done = True
            return
        value = json.loads(data)
        if "error" in value:
            self.upstream_error = json.dumps(value["error"])
            self.state.fail("leone", self.upstream_error, self.agent)
        for choice in value.get("choices", []):
            self.observe_token(choice.get("delta", {}))
        if "leone_receipt" in value:
            self.receipts += 1
            self.state.receipt(self.agent, value, self.first)

    def observe_token(self, delta):
        record = self.state.agents[self.agent]
        content = delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")
        if content and record["first_streamed_token_seconds"] is None:
            record["first_streamed_token_seconds"] = self.state.elapsed()

    def finish(self):
        require(self.done, "Leone stream ended without [DONE]")
        if self.upstream_error is not None and self.receipts == 0:
            if self.first:
                self.state.abort(self.upstream_error)
            return
        require(self.receipts == 1, "Leone stream did not contain one response receipt; start leone serve with --receipt-dir")


class ProxyHandler(http.server.BaseHTTPRequestHandler):
    """Forward agent API calls and observe response receipts."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):
        pass

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch()

    def route(self):
        match = re.fullmatch(r"/agents/(\d+)/v1/(chat/completions|models)", self.path)
        require(match is not None, "unknown agent route")
        agent, route = int(match[1]), match[2]
        require(0 <= agent < self.server.adapter.args.agents, "unknown agent index")
        require((self.command, route) in (("GET", "models"), ("POST", "chat/completions")),
                "method does not match the agent route")
        return agent, "/v1/" + route

    def dispatch(self):
        self.sent_headers = False
        state = self.server.adapter
        agent = None
        try:
            agent, path = self.route()
            if self.command == "GET":
                return self.reply_json(200, state.upstream.json(path))
            with state.agent_locks[agent]:
                self.chat(agent)
        except Exception as error:
            self.report_error(agent, error)
        finally:
            self.close_connection = True

    def report_error(self, agent, error):
        state = self.server.adapter
        status, kind, message = 502, "proxy", str(error)
        if isinstance(error, InvalidAgentRequest):
            status, kind = 400, "invalid_request"
        elif isinstance(error, urllib.error.HTTPError):
            status, kind = error.code, "leone"
            message = error.read().decode(errors="replace")
        state.fail(kind, message, agent)
        if agent is not None and not state.agents[agent]["responses"]:
            state.abort(message)
        if not self.sent_headers:
            self.reply_json(status, {"error": {"message": message, "type": kind + "_error"}})

    def reply_json(self, status, value):
        encoded = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.sent_headers = True
        self.wfile.write(encoded)

    def chat(self, agent):
        state = self.server.adapter
        length = int(self.headers.get("Content-Length", "0"))
        require(length > 0, "request needs Content-Length")
        raw = self.rfile.read(length)
        body = json.loads(raw)
        state.log("agent_request", agent=agent, raw_body=raw.decode(), body=body)
        first = state.arrive(agent, body)
        forwarded = forwarded_body(body, state.children[agent], state.args.max_tokens)
        state.log("forwarded_request", agent=agent, body=forwarded)
        with state.upstream.open(CHAT, forwarded) as response:
            if body.get("stream"):
                self.stream_response(response, agent, first)
            else:
                value = json.load(response)
                state.receipt(agent, value, first)
                self.reply_json(response.status, value)

    def stream_response(self, response, agent, first):
        events = Events(self.server.adapter, agent, first)
        self.send_response(response.status)
        self.send_header("Content-Type", response.headers.get("Content-Type", "text/event-stream"))
        self.send_header("Connection", "close")
        self.end_headers()
        self.sent_headers = True
        while block := response.read1(8192):
            self.wfile.write(block)
            self.wfile.flush()
            self.server.adapter.agents[agent]["last_sse_byte_seconds"] = {
                "status": "measured", "value": self.server.adapter.elapsed()}
            events.feed(block)
        events.finish()


@contextlib.contextmanager
def running_proxy(state):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", state.args.port), ProxyHandler)
    server.daemon_threads = False
    server.adapter = state
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield server.server_port
    finally:
        if not state.ready:
            state.abort("proxy stopped before setup completed")
        server.shutdown()
        server.server_close()
        worker.join()


def tracked_context(repo, commit):
    entries = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "-rz", "--full-tree", commit])
    entries = sorted(filter(None, entries.split(b"\0")), key=lambda entry: entry.split(b"\t", 1)[1])
    pieces = []
    for entry in entries:
        metadata, raw = entry.split(b"\t", 1)
        if metadata.split()[0] not in (b"100644", b"100755"):
            continue
        path = os.fsdecode(raw)
        data = subprocess.check_output(["git", "-C", str(repo), "show", f"{commit}:{path}"])
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if "\0" not in text:
            pieces.append(f"\n### {path}\n{text}\n")
    return pieces


def measure_context(state, text):
    session = state.run_id + "-context"
    body = {"model": state.record["model"]["id"], "messages": [{"role": "user", "content": text}],
            "max_tokens": 1, "leone_session": session, "temperature": 0}
    try:
        value = state.upstream.json(CHAT, body)
        receipt = response_receipt(value)
        state.record["context_probes"].append(receipt)
        return receipt
    finally:
        state.upstream.json("/v1/leone/sessions/forget", {"session_id": session})


def context_probe(state, text):
    try:
        receipt = measure_context(state, text)
        if receipt["claim"]["prompt_tokens"] <= state.args.context_tokens:
            return receipt
    except urllib.error.HTTPError as error:
        message = error.read().decode(errors="replace")
        if error.code != 400 or "context limit" not in message:
            raise ValueError(message) from error
    return None


def write_context(state, repo, work):
    pieces = tracked_context(repo, state.record["commit"])
    text = "".join(pieces)
    low, high = 0, len(pieces)
    best = context_probe(state, "")
    require(best is not None, "context token budget is smaller than the chat template")
    full = context_probe(state, text)
    if full is not None:
        low, best = high, full
    else:
        while low < high:
            middle = (low + high + 1) // 2
            receipt = context_probe(state, "".join(pieces[:middle]))
            if receipt is None:
                high = middle - 1
            else:
                low, best = middle, receipt
    path = work / "context.txt"
    state.context_text = "".join(pieces[:low])
    encoded = state.context_text.encode()
    state.record["context"] = {"path": path.name, "sha256": sha256(encoded),
                               "outcome": "complete" if low == len(pieces) else "truncated",
                               "original_bytes": len(text.encode()), "retained_bytes": len(encoded),
                               "original_files": len(pieces), "retained_files": low,
                               "token_count": best["claim"]["prompt_tokens"],
                               "count_includes_chat_template": True, "receipt": best}
    require(state.context_text.strip(), "context token budget contains no complete repository file")
    path.write_bytes(encoded)
    return path


def run_process(command, cwd, log, timeout, shell=False, env=None):
    with log.open("wb") as output:
        process = subprocess.Popen(command, cwd=cwd, stdout=output, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, shell=shell, start_new_session=True, env=env)
        try:
            return process.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            return process.wait(), True


def aider_command(args, model, port, index, context, task):
    return [str(args.aider), "--openai-api-base", f"http://127.0.0.1:{port}/agents/{index}/v1",
            "--openai-api-key", "local", "--model", "openai/" + model,
            "--read", str(context), "--yes-always", "--no-auto-commits", "--no-show-model-warnings",
            "--map-tokens", "0", "--no-check-update", "--no-analytics", "--no-suggest-shell-commands",
            "--edit-format", "whole", "--message", task["message"]]


def log_failure(state, index, kind, code, timed_out, log):
    if code != 0 or timed_out:
        tail = log.read_text(errors="replace")[-4000:]
        state.fail(kind, f"exit_code={code}, timeout={timed_out}\n{tail}", index)


def execute_agent(state, index, task, worktree, context, port):
    record = state.agents[index]
    record.update(name=task["name"], worktree=f"agent-{index}", log=f"agent-{index}.log",
                  test_log=f"test-{index}.log", test=task["test"])
    work = worktree.parent
    command = aider_command(state.args, state.record["model"]["id"], port, index, context, task)
    env = dict(os.environ, AIDER_ANALYTICS="false", PYTHONIOENCODING="utf-8")
    try:
        code, timeout = run_process(command, worktree, work / record["log"], state.args.agent_timeout, env=env)
        record["process_exit_seconds"] = {"status": "measured", "value": state.elapsed()}
        record.update(exit_code=code, timeout=timeout)
        log_failure(state, index, "agent", code, timeout, work / record["log"])
    except OSError as error:
        state.fail("agent", error, index)
    finally:
        execute_test(state, index, task, worktree)
    if not record["responses"]:
        state.fail("agent", "agent produced no response receipts", index)
        state.abort(f"agent {index} produced no response receipts")


def execute_test(state, index, task, worktree):
    record = state.agents[index]
    log = worktree.parent / record["test_log"]
    try:
        code, timeout = run_process(task["test"], worktree, log, state.args.test_timeout, shell=True)
        record.update(test_exit_code=code, test_timeout=timeout)
        log_failure(state, index, "test", code, timeout, log)
    except OSError as error:
        state.fail("test", error, index)


def setup_demo(state, work):
    args = state.args
    tasks = json.loads(args.tasks.read_text())
    require(isinstance(tasks, list) and len(tasks) >= args.agents, "tasks must contain at least N entries")
    tasks = tasks[:args.agents]
    for task in tasks:
        require(all(isinstance(task.get(key), str) and task[key] for key in ("name", "message", "test")),
                "each task needs name, message, and test strings")
    version = subprocess.check_output([str(args.aider), "--version"], text=True, timeout=30).strip()
    require(re.search(r"\b0\.86\.2\b", version), "the demo requires aider 0.86.2")
    state.record["versions"] = {"aider": version, "python": platform.python_version()}
    state.record["server_identity"] = state.upstream.json("/debug/service-identity")
    state.record["model"] = state.upstream.json("/v1/models")["data"][0]
    commit = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD^{commit}"], text=True).strip()
    state.record["commit"] = commit
    context = write_context(state, args.repo, work)
    worktrees = []
    for index in range(args.agents):
        path = work / f"agent-{index}"
        subprocess.run(["git", "-C", str(args.repo), "worktree", "add", "--detach", str(path), commit],
                       check=True, capture_output=True)
        worktrees.append(path)
    return tasks, context, worktrees


def relative_record(value, work):
    if isinstance(value, dict):
        return {key: relative_record(item, work) for key, item in value.items()}
    if isinstance(value, list):
        return [relative_record(item, work) for item in value]
    if isinstance(value, str):
        value = value.replace(str(work) + "/", "").replace(str(work), ".")
        return re.sub(r"/(?:home|Users)/[^\s\"'<>]+", "<external-path>", value)
    return value


def save_record(state, work):
    state.record.update(schema_version="leone.agent-adapter.v1", setup_failed=state.setup_error is not None,
                        elapsed_seconds=state.elapsed(), debug_log=state.args.debug_log.name)
    (work / "run.json").write_text(json.dumps(relative_record(state.record, work), indent=2) + "\n")
    print("agent  exit  timeout  test  receipts  reused")
    for agent in state.agents:
        counts = [response["reused_tokens"] for response in agent["responses"]]
        print(f"{agent['index']:5}  {str(agent['exit_code']):4}  {str(agent['timeout']):7}  "
              f"{str(agent['test_exit_code']):4}  {len(counts):8}  {counts}")
    print("record: run.json")


def demo(args):
    started = time.monotonic()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=False)
    args.debug_log = work / "requests.jsonl"
    state = Adapter(args, Upstream(args.upstream, args.setup_timeout), started)
    try:
        tasks, context, worktrees = setup_demo(state, work)
        with running_proxy(state) as port:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.agents) as executor:
                futures = [executor.submit(execute_agent, state, k, task, worktrees[k], context, port)
                           for k, task in enumerate(tasks)]
                for future in futures:
                    future.result()
    except Exception as error:
        state.abort(error)
    finally:
        save_record(state, work)
    return int(state.setup_error is not None)


def proxy(args):
    args.debug_log.parent.mkdir(parents=True, exist_ok=True)
    state = Adapter(args, Upstream(args.upstream, args.setup_timeout))
    with running_proxy(state) as port:
        print(f"agent API: http://127.0.0.1:{port}/agents/<k>/v1", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
    return int(state.setup_error is not None)


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--self-test", action="store_true", help="Check the proxy with a socket-free Leone stub.")
    commands = result.add_subparsers(dest="command")
    for name in ("proxy", "demo"):
        command = commands.add_parser(name)
        command.add_argument("--upstream", default="http://127.0.0.1:8080")
        command.add_argument("--agents", type=positive, default=5, help="Number of agents. Default: 5.")
        command.add_argument("--port", type=int, default=0, help="Loopback proxy port. Default: an unused port.")
        command.add_argument("--max-tokens", type=positive, help="Cap both output token limits.")
        command.add_argument("--setup-timeout", type=positive, default=600)
        command.add_argument("--session-store", type=Path, required=True, help="The running server's session archive directory.")
        if name == "proxy":
            command.add_argument("--debug-log", type=Path, default=Path("agent-requests.jsonl"))
        else:
            demo_arguments(command)
    return result


def demo_arguments(command):
    command.add_argument("--repo", type=Path, required=True)
    command.add_argument("--tasks", type=Path, required=True, help="JSON list with name, message, and test strings.")
    command.add_argument("--work-dir", type=Path, required=True, help="New directory for worktrees and run.json.")
    command.add_argument("--aider", type=Path, default=ROOT / ".venv-agent/bin/aider")
    command.add_argument("--context-tokens", type=positive, default=128000,
                         help="Context probe prompt token limit, including its chat template.")
    command.add_argument("--agent-timeout", type=positive, default=600)
    command.add_argument("--test-timeout", type=positive, default=60)


def main():
    arguments = parser()
    args = arguments.parse_args()
    if args.self_test:
        return self_test()
    if args.command is None:
        arguments.error("select proxy, demo, or --self-test")
    if args.command == "demo":
        args.repo, args.aider = args.repo.resolve(), args.aider.resolve()
        return demo(args)
    return proxy(args)


class StubResponse(io.BytesIO):
    """Return a fake Leone response in deliberately fragmented byte blocks."""

    def __init__(self, payload, streaming=False):
        super().__init__(payload)
        self.status = 200
        self.headers = {"Content-Type": "text/event-stream" if streaming else "application/json"}

    def read1(self, size=-1):
        return self.read(min(size, 17))


class LeoneStub:
    """Record requests and persist synthetic token archives for proxy tests."""

    def __init__(self, directory, missing_reuse=False, prefill=None):
        self.directory, self.missing_reuse, self.prefill = directory, missing_reuse, prefill
        self.calls = []
        self.streams = {}
        self.parent_tokens = [11, 12, 13]
        self.lock = threading.Lock()
        self.child_barrier = threading.Barrier(2, timeout=2)

    def json(self, path, body=None, timeout=None):
        with self.open(path, body) as response:
            return json.load(response)

    def open(self, path, body=None):
        with self.lock:
            self.calls.append((path, body))
        if path == "/v1/models":
            value = {"data": [{"id": "stub-model"}]}
        elif path == "/v1/leone/sessions/fork":
            value = {"position": len(self.parent_tokens),
                     "children": [{"session_id": child} for child in body["children"]]}
        elif path == CHAT:
            return self.completion(body)
        else:
            raise ValueError(f"unexpected stub route: {path}")
        return StubResponse(json.dumps(value).encode())

    def completion(self, body):
        parent = body["leone_session"].endswith("-parent")
        if not parent and body.get("stream"):
            self.child_barrier.wait()
        tokens = self.parent_tokens if parent else self.parent_tokens + [14, 15]
        self.persist(body["leone_session"], tokens)
        reused = 0 if parent or self.missing_reuse else len(self.parent_tokens)
        prefill = self.prefill or {"wall_ns": 2_500_000_000, "quanta": 2,
                                   "computed_tokens": len(tokens), "clock": "monotonic"}
        claim = {"schema_version": 2,
                 "session": {"session_id": body["leone_session"], "reused_tokens": reused},
                 "receipt_id": str(uuid.uuid4()), "prompt_tokens": len(tokens), "generated_tokens": 1,
                 "prefill": prefill,
                 "prompt_tokens_sha256": sha256(b"".join(token.to_bytes(4, "little") for token in tokens))}
        terminal = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                    "leone_receipt": {"claim": claim}}
        if not body.get("stream"):
            return StubResponse(json.dumps(terminal).encode())
        first = {"choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": None}]}
        payload = b"".join(b"data: " + json.dumps(value).encode() + b"\n\n" for value in (first, terminal))
        payload += b"data: [DONE]\n\n"
        self.streams[body["leone_session"]] = payload
        return StubResponse(payload, streaming=True)

    def persist(self, session, tokens):
        payload = json.dumps({"evaluated_tokens": tokens}).encode()
        digest = sha256(payload)
        for name in ("refs", "blobs"):
            (self.directory / name).mkdir(exist_ok=True)
        reference = json.dumps({"blob_sha256": digest}).encode()
        # Children share one blob, so a reader must never see a partly rewritten file.
        for path, data in ((self.directory / "blobs" / f"{digest}.json", payload),
                           (self.directory / "refs" / (sha256(session.encode()) + ".json"), reference)):
            temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
            temporary.write_bytes(data)
            os.replace(temporary, path)


class MemorySocket:
    """Supply HTTP bytes to the real handler without opening a socket."""

    def __init__(self, request):
        self.request = io.BytesIO(request)
        self.response = bytearray()
        self.writes = []

    def makefile(self, *_args):
        return self.request

    def sendall(self, data):
        self.response.extend(data)
        self.writes.append(len(data))


def memory_request(state, agent, body=None):
    method, route = ("GET", "models") if body is None else ("POST", "chat/completions")
    payload = b"" if body is None else json.dumps(body).encode()
    header = (f"{method} /agents/{agent}/v1/{route} HTTP/1.1\r\nHost: localhost\r\n"
              f"Content-Length: {len(payload)}\r\nConnection: close\r\n\r\n")
    connection = MemorySocket(header.encode() + payload)
    server = types.SimpleNamespace(adapter=state)
    ProxyHandler(connection, ("127.0.0.1", 1), server)
    header, body = bytes(connection.response).split(b"\r\n\r\n", 1)
    return header, body, connection.writes


def stub_args(directory):
    return argparse.Namespace(agents=2, setup_timeout=2, max_tokens=3,
                              session_store=directory, debug_log=directory / "debug.jsonl")


def stub_requests():
    common = [{"role": "system", "content": "shared rules"},
              {"role": "user", "content": "shared repository"},
              {"role": "assistant", "content": "I will use these files."}]
    bodies = [{"model": "stub-model", "messages": common + [{"role": "user", "content": task}],
               "stream": True, "temperature": 0, "max_tokens": 20, "max_completion_tokens": 12}
              for task in ("first task", "second task")]
    return common, bodies


def check_stub_forwarding(state, stub, bodies, responses):
    calls = [body for path, body in stub.calls if path == CHAT]
    require(len(calls) == 3, "self-test: parent was not evaluated exactly once")
    for index, response in enumerate(responses):
        expected = dict(bodies[index], leone_session=state.children[index], max_tokens=3, max_completion_tokens=3)
        require(expected in calls, "self-test: forwarded fields differ")
        require(response[1] == stub.streams[state.children[index]], "self-test: SSE bytes changed")
        require(len(response[2]) > 2, "self-test: SSE response was buffered")
        require(state.agents[index]["first_streamed_token_seconds"] is not None,
                "self-test: first token clock is missing")
    common, _ = stub_requests()
    expected = dict(bodies[0], messages=common[:-1], leone_session=state.parent,
                    stream=False, max_tokens=1, add_generation_prompt=False)
    expected.pop("max_completion_tokens")
    require(calls[0] == expected, "self-test: warm-up body differs")


def check_stub_run(directory, missing):
    stub = LeoneStub(directory, missing)
    state = Adapter(stub_args(directory), stub)
    common, bodies = stub_requests()
    state.context_text = "shared repository"
    require(common_messages(bodies) == common, "self-test: common prefix differs")
    require(common_messages([{"messages": []}, bodies[0]]) == [], "self-test: empty prefix differs")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(memory_request, state, 0, bodies[0])
        with state.condition:
            arrived = state.condition.wait_for(lambda: 0 in state.first, timeout=1)
        require(arrived and not first.done() and not stub.calls, "self-test: barrier released early")
        second = executor.submit(memory_request, state, 1, bodies[1])
        responses = [first.result(timeout=5), second.result(timeout=5)]
    check_stub_forwarding(state, stub, bodies, responses)
    require(bool(state.setup_error) == missing, "self-test: missing reuse was not reported")
    require(all(bool(agent["failures"]) == missing for agent in state.agents), "self-test: child failure record differs")
    header, response, _ = memory_request(state, 0)
    require(b"200 OK" in header and json.loads(response)["data"], "self-test: models route failed")


def check_stub_timeout(directory):
    state = Adapter(stub_args(directory), LeoneStub(directory))
    state.args.setup_timeout = 0.02
    _, bodies = stub_requests()
    header, _, _ = memory_request(state, 0, bodies[0])
    require(b"502" in header and state.setup_error, "self-test: setup wait is not bounded")
    require(not state.upstream.calls, "self-test: incomplete barrier warmed the parent")


def check_request_preflight(directory, fields, message):
    _, bodies = stub_requests()
    stub = LeoneStub(directory)
    state = Adapter(stub_args(directory), stub)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(memory_request, state, 0, bodies[0])
        with state.condition:
            arrived = state.condition.wait_for(lambda: 0 in state.first, timeout=1)
        require(arrived, "self-test: the valid agent did not reach the barrier")
        header, body, _ = memory_request(state, 1, dict(bodies[1], **fields))
        first_header, _, _ = first.result(timeout=5)
    require(not stub.calls, "self-test: invalid agent request reached Leone")
    require(b"400 Bad Request" in header and json.loads(body)["error"]["message"] == message,
            "self-test: the invalid agent did not get its validation error")
    require(b"502 Bad Gateway" in first_header and state.setup_error == message,
            "self-test: the waiting agent did not get the setup failure")


def check_terminal_stream_error(directory):
    _, bodies = stub_requests()
    error = {"message": "the request deadline expired"}
    payload = b"data: " + json.dumps({"error": error}).encode() + b"\n\ndata: [DONE]\n\n"
    for first in (True, False):
        args = stub_args(directory)
        args.agents = 1
        stub = LeoneStub(directory)
        stub.child_barrier = threading.Barrier(1, timeout=2)
        state = Adapter(args, stub)
        if not first:
            memory_request(state, 0, bodies[0])
            require(state.agents[0]["responses"], "self-test: the initial request has no receipt")
        completion = stub.completion

        def fail_child(body):
            if body["leone_session"] == state.children[0]:
                return StubResponse(payload, streaming=True)
            return completion(body)

        with patch.object(stub, "completion", fail_child):
            header, forwarded, _ = memory_request(state, 0, bodies[0])
        require(b"200 OK" in header and forwarded == payload,
                "self-test: the terminal SSE error changed during forwarding")
        require(state.agents[0]["failures"] == [{"kind": "leone", "message": json.dumps(error)}],
                "self-test: the terminal SSE error acquired a second failure")
        require(state.setup_error == (json.dumps(error) if first else None),
                "self-test: the terminal SSE error has the wrong setup outcome")


def check_token_mismatch(directory):
    stub = LeoneStub(directory)
    state = Adapter(stub_args(directory), stub)
    state.parent_tokens = [11, 99, 13]
    state.record["parent"] = {"claim": {"prompt_tokens": len(state.parent_tokens)}}
    _, bodies = stub_requests()
    response = stub.json(CHAT, dict(bodies[0], leone_session=state.children[0], stream=False))
    state.receipt(0, response, True)
    require("'position': 1, 'parent_token': 99, 'child_token': 12" in state.setup_error,
            "self-test: exact token mismatch is missing")


def check_warmup_boundaries(directory):
    common, bodies = stub_requests()
    for messages in (common[:2], common, common + [{"role": "assistant", "content": "Ok."}]):
        requests = [dict(body, messages=messages + body["messages"][-1:],
                         add_generation_prompt=True, stream_options={"include_usage": True})
                    for body in bodies]
        original = json.dumps(requests)
        body = warmup_body(requests, "parent")
        require(body["messages"] == common[:2], "self-test: warm-up boundary differs")
        require(body["add_generation_prompt"] is False, "self-test: warm-up suffix is enabled")
        require("stream_options" not in body, "self-test: warm-up retains stream options")
        require(json.dumps(requests) == original, "self-test: warm-up mutated agent requests")
    check_warmup_rejections(directory)


def check_warmup_rejections(directory):
    for messages in ([], [{"role": "assistant", "content": "Ok."}]):
        try:
            warmup_body([{"messages": messages}], "parent")
        except ValueError:
            pass
        else:
            raise ValueError("self-test: warm-up accepted no non-assistant message")
    stub = LeoneStub(directory)
    state = Adapter(stub_args(directory), stub)
    _, bodies = stub_requests()
    state.first = dict(enumerate(bodies))
    state.context_text = "I will use these files."
    try:
        state.warm_and_fork()
    except ValueError as error:
        require(str(error) == "the common prefix does not contain the shared context file",
                "self-test: trimmed context error differs")
    else:
        raise ValueError("self-test: warm-up discarded the shared context")
    require(not stub.calls, "self-test: missing context warmed the parent")


class BrokenArchiveStub(LeoneStub):
    """Damage child archives after persistence to test verification failures."""

    def __init__(self, directory, fault):
        super().__init__(directory)
        self.fault = fault
        self.child_barrier = threading.Barrier(1, timeout=2)

    def persist(self, session, tokens):
        super().persist(session, tokens)
        if session.endswith("-parent"):
            return
        reference = self.directory / "refs" / (sha256(session.encode()) + ".json")
        blob = self.directory / "blobs" / (json.loads(reference.read_text())["blob_sha256"] + ".json")
        if self.fault == "missing":
            reference.unlink()
        elif self.fault == "json":
            reference.write_text("{")
        elif self.fault == "hash":
            blob.write_bytes(b"corrupt")
        else:
            super().persist(session, [99] + tokens[1:])


def check_archive_failure(directory, fault, streaming):
    args = stub_args(directory)
    args.agents, args.work_dir, args.upstream = 1, directory / "run", "stub"
    stub = BrokenArchiveStub(directory, fault)
    _, bodies = stub_requests()
    body = dict(bodies[0], stream=streaming)
    replacements = {
        "Upstream": lambda *_: stub,
        "setup_demo": lambda *_: ([{}], None, [directory]),
        "running_proxy": lambda *_: contextlib.nullcontext(0),
        "execute_agent": lambda state, *_: memory_request(state, 0, body),
    }
    with patch.multiple(sys.modules[__name__], **replacements), contextlib.redirect_stdout(io.StringIO()):
        code = demo(args)
    record = json.loads((args.work_dir / "run.json").read_text())
    require(code != 0, "self-test: archive verification failure exited successfully")
    require(record["setup_failed"], "self-test: archive verification did not fail setup")
    require(len(record["agents"][0]["responses"]) == 1,
            "self-test: archive verification discarded the first receipt")
    require(record["agents"][0]["first_reuse_verified"] is False,
            "self-test: archive verification failure has no reuse outcome")
    require(any(failure["kind"] == "setup" for failure in record["failures"]),
            "self-test: archive verification has no setup failure record")
    finish = record["agents"][0]["last_sse_byte_seconds"]
    if streaming:
        require(finish["status"] == "measured" and finish["value"] >= 0,
                "self-test: receipt validation failure lost forwarded SSE timing")
    else:
        require(finish == {"status": "unavailable", "reason": "no_sse_bytes_forwarded"},
                "self-test: non-streaming response fabricated an SSE event")


def fixture_git(repo, *arguments):
    return subprocess.check_output(["git", "-C", str(repo), "-c", "user.name=Test",
                                    "-c", "user.email=test@localhost", "-c", "commit.gpgsign=false",
                                    *arguments], stderr=subprocess.PIPE).decode().strip()


def context_fixture(directory):
    repo = directory / "repo"
    repo.mkdir()
    fixture_git(repo, "init", "-q")
    (repo / "a.txt").write_text("committed café\n", encoding="utf-8")
    (repo / "b.txt").write_text("second committed file\n", encoding="utf-8")
    (repo / "binary").write_bytes(b"\xff\0")
    (repo / "link").symlink_to("a.txt")
    fixture_git(repo, "add", ".")
    fixture_git(repo, "commit", "-qm", "fixture")
    args = stub_args(directory)
    args.repo, args.context_tokens = repo, 10000
    state = Adapter(args, None)
    state.record["model"] = {"id": "stub-model"}
    return state, fixture_git(repo, "rev-parse", "HEAD")


def stub_context_probe(state, text):
    count = len(text.encode("utf-8"))
    if count <= state.args.context_tokens:
        return {"claim": {"prompt_tokens": count}}
    return None


def advance_context_head(state, text):
    if not text:
        fixture_git(state.args.repo, "commit", "-qm", "advance fixture")
    return stub_context_probe(state, text)


def saved_stub_record(state, directory):
    with contextlib.redirect_stdout(io.StringIO()):
        save_record(state, directory)
    return json.loads((directory / "run.json").read_text())


def check_parent_timing(directory):
    stub = LeoneStub(directory)
    state = Adapter(stub_args(directory), stub, started=100)
    _, bodies = stub_requests()
    state.first = dict(enumerate(bodies))
    state.setup_deadline = 1000
    clock = types.SimpleNamespace(now=130)
    request_duration, fork_duration = 7, 11
    request = stub.json

    def timed_request(path, body=None, timeout=None):
        clock.now += request_duration if path == CHAT else fork_duration
        return request(path, body, timeout)

    with patch.object(time, "monotonic", lambda: clock.now), patch.object(stub, "json", timed_request):
        state.warm_and_fork()
        record = saved_stub_record(state, directory)
    cold = record["cold_start"]
    require(cold["parent_response_seconds"] == 130 + request_duration - state.started,
            "self-test: parent response lost the demo clock origin")
    require(cold["fork_seconds"] == cold["parent_response_seconds"] + fork_duration,
            "self-test: fork clock differs")
    require(cold["parent_request_duration_seconds"] == {
        "status": "measured", "value": request_duration, "source": "client_monotonic_parent_request"},
        "self-test: parent request duration includes setup or fork time")
    require(cold["parent_prefill_duration_seconds"] == {
        "status": "measured", "value": 2.5,
        "source": "leone_receipt.claim.prefill.wall_ns"},
        "self-test: adapter did not consume receipt prefill.wall_ns")
    require(record["parent"]["claim"]["prefill"] == {
        "wall_ns": 2_500_000_000, "quanta": 2, "computed_tokens": 3, "clock": "monotonic"},
        "self-test: adapter changed the receipt prefill object")


def check_parent_prefill_zero(directory):
    prefill = {"wall_ns": 0, "quanta": 0, "computed_tokens": 0, "clock": "monotonic"}
    stub = LeoneStub(directory, prefill=prefill)
    state = Adapter(stub_args(directory), stub, started=100)
    _, bodies = stub_requests()
    state.first = dict(enumerate(bodies))
    state.setup_deadline = time.monotonic() + 10
    state.warm_and_fork()
    record = saved_stub_record(state, directory)
    require(record["cold_start"]["parent_prefill_duration_seconds"] == {
        "status": "measured", "value": 0.0,
        "source": "leone_receipt.claim.prefill.wall_ns"},
        "self-test: zero prefill timing was not consumed")
    require(parent_prefill_duration({"schema_version": 1}) == {
        "status": "unavailable", "reason": "server_prefill_duration_not_reported",
        "missing_server_field": "leone_receipt.claim.prefill.wall_ns"},
        "self-test: legacy receipt prefill absence is not explicit")
    try:
        parent_prefill_duration({"schema_version": 2})
    except ValueError:
        pass
    else:
        raise ValueError("self-test: schema version 2 accepted missing prefill")


def invalid_prefill_claims():
    claim = {"schema_version": 2, "prompt_tokens": 1,
             "prefill": {"wall_ns": 1, "quanta": 1, "computed_tokens": 1, "clock": "monotonic"}}
    prefill = claim["prefill"]
    for field in prefill:
        yield f"missing {field}", dict(claim, prefill={key: value for key, value in prefill.items() if key != field})
    for field in ("wall_ns", "quanta", "computed_tokens"):
        for value in (-1, True, 1.0, "1", None, 1 << 64):
            yield f"{field}={value!r}", dict(claim, prefill=dict(prefill, **{field: value}))
    for value in (-1, True, 1.0, "1", None, 1 << 64):
        yield f"prompt_tokens={value!r}", dict(claim, prompt_tokens=value)
    yield "missing prompt_tokens", {key: value for key, value in claim.items() if key != "prompt_tokens"}
    for wall, quanta, tokens in ((0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0),
                                (1, 2, 1), (1, 1, 2)):
        yield f"counts={wall},{quanta},{tokens}", dict(
            claim, prefill=dict(prefill, wall_ns=wall, quanta=quanta, computed_tokens=tokens))


def invalid_prefill_schemas():
    claim = {"schema_version": 2, "prompt_tokens": 1,
             "prefill": {"wall_ns": 1, "quanta": 1, "computed_tokens": 1, "clock": "monotonic"}}
    for version in (None, True, 2.0, "2", 0, 3, 1 << 32):
        yield f"schema={version!r}", dict(claim, schema_version=version)
        yield f"schema-only={version!r}", {"schema_version": version}
    yield "missing schema", {key: value for key, value in claim.items() if key != "schema_version"}
    yield "v1 prefill", dict(claim, schema_version=1)
    yield "v1 null prefill", {"schema_version": 1, "prefill": None}
    yield "non-object claim", []
    yield "missing prefill", {"schema_version": 2, "prompt_tokens": 1}
    for value in (None, [], "prefill", {}, dict(claim["prefill"], clock="utc"),
                  dict(claim["prefill"], extra=1)):
        yield f"prefill={value!r}", dict(claim, prefill=value)


def check_parent_prefill_validation(_directory):
    accepted = []
    for name, claim in (*invalid_prefill_claims(), *invalid_prefill_schemas()):
        try:
            parent_prefill_duration(claim)
        except ValueError:
            continue
        accepted.append(name)
    require(not accepted, f"self-test: malformed parent prefill accepted: {accepted}")
    maximum = (1 << 64) - 1
    claim = {"schema_version": 2, "prompt_tokens": maximum,
             "prefill": {"wall_ns": maximum, "quanta": maximum,
                         "computed_tokens": maximum, "clock": "monotonic"}}
    require(parent_prefill_duration(claim)["value"] == maximum / 1_000_000_000,
            "self-test: valid u64 prefill bounds were rejected")
    claim = {"schema_version": 2, "prompt_tokens": 0,
             "prefill": {"wall_ns": 0, "quanta": 0, "computed_tokens": 0, "clock": "monotonic"}}
    require(parent_prefill_duration(claim)["value"] == 0,
            "self-test: valid zero prefill bounds were rejected")


class TimedStream(StubResponse):
    """Advance a synthetic clock on reads, including EOF, for finish event tests."""

    def __init__(self, payload, clock):
        super().__init__(payload, streaming=True)
        self.clock = clock

    def read1(self, size=-1):
        self.clock.now += 1
        return super().read1(size)


def check_stream_finish(directory):
    stub = LeoneStub(directory)
    stub.child_barrier = threading.Barrier(1, timeout=2)
    state = Adapter(stub_args(directory), stub, started=100)
    state.ready = True
    _, bodies = stub_requests()
    state.first = dict(enumerate(bodies))
    clock = types.SimpleNamespace(now=130)
    flushed = []
    handler = object.__new__(ProxyHandler)
    handler.server, handler.wfile = types.SimpleNamespace(adapter=state), io.BytesIO()
    handler.send_response = handler.send_header = handler.end_headers = lambda *_: None

    def flush():
        clock.now += 2
        flushed.append(clock.now - state.started)

    previous = 0
    with patch.object(time, "monotonic", lambda: clock.now), patch.object(handler.wfile, "flush", flush):
        for _ in range(2):
            response = stub.open(CHAT, dict(bodies[0], leone_session=state.children[0]))
            handler.stream_response(TimedStream(response.read(), clock), 0, False)
            finish = state.agents[0]["last_sse_byte_seconds"]
            require(finish == {"status": "measured", "value": flushed[-1]},
                    "self-test: last SSE byte does not mark the last successful flush")
            require(previous < finish["value"] < state.elapsed(),
                    "self-test: SSE finish was not updated or includes EOF wait")
            previous = finish["value"]
        memory_request(state, 0, dict(bodies[0], stream=False))
        require(state.agents[0]["last_sse_byte_seconds"] == finish,
                "self-test: non-streaming response replaced the last SSE event")
        memory_request(state, 1, dict(bodies[1], stream=False))
        record = saved_stub_record(state, directory)
    require(record["agents"][0]["last_sse_byte_seconds"] == finish,
            "self-test: saved record lost the SSE finish event")
    require(record["agents"][1]["last_sse_byte_seconds"] == {
        "status": "unavailable", "reason": "no_sse_bytes_forwarded"},
        "self-test: agent without a stream has no absence reason")


def check_process_finish(directory, outcome):
    state = Adapter(stub_args(directory), None, started=100)
    state.record["model"] = {"id": "stub-model"}
    state.args.aider, state.args.agent_timeout = Path("aider"), 1
    clock = types.SimpleNamespace(now=130)
    task = {"name": "timing", "message": "task", "test": "test"}
    exit_at = clock.now + 7

    def process(*_args, **_kwargs):
        if outcome == "launch-error":
            raise OSError("synthetic launch failure")
        clock.now = exit_at
        return (1 if outcome == "failure" else 0), outcome == "timeout"

    def test(*_args):
        clock.now += 11

    replacements = {"run_process": process, "execute_test": test, "log_failure": lambda *_: None}
    with patch.object(time, "monotonic", lambda: clock.now), patch.multiple(sys.modules[__name__], **replacements):
        execute_agent(state, 0, task, directory / "agent-0", directory / "context.txt", 0)
        record = saved_stub_record(state, directory)["agents"][0]
    expected = {"status": "unavailable", "reason": "process_exit_not_observed"}
    if outcome != "launch-error":
        expected = {"status": "measured", "value": exit_at - state.started}
    require(record["process_exit_seconds"] == expected,
            "self-test: process exit includes test time or records an unobserved exit")
    require(record["last_sse_byte_seconds"] == {
        "status": "unavailable", "reason": "no_sse_bytes_forwarded"},
        "self-test: process exit fabricated a stream event")


def check_pinned_context(directory):
    state, commit = context_fixture(directory)
    repo = state.args.repo
    (repo / "a.txt").write_text("staged edit\n")
    fixture_git(repo, "add", "a.txt")
    (repo / "a.txt").write_text("unstaged edit\n")
    (repo / "b.txt").unlink()
    (repo / "untracked.txt").write_text("untracked\n")
    state.args.aider = directory / "aider"
    state.args.aider.write_text("#!/bin/sh\nprintf 'aider 0.86.2\\n'\n")
    state.args.aider.chmod(0o755)
    state.args.tasks = directory / "tasks.json"
    state.args.tasks.write_text(json.dumps([{"name": "test", "message": "test", "test": "true"}] * 2))
    state.upstream = types.SimpleNamespace(json=lambda _: {"data": [state.record["model"]]})
    with patch.object(sys.modules[__name__], "context_probe", side_effect=advance_context_head):
        _, context, worktrees = setup_demo(state, directory)
    expected = "\n### a.txt\ncommitted café\n\n\n### b.txt\nsecond committed file\n\n"
    require(context.read_text() == expected, "self-test: context differs from the pinned commit")
    require(saved_stub_record(state, directory)["commit"] == commit,
            "self-test: context commit is not recorded")
    require(fixture_git(repo, "rev-parse", "HEAD") != commit, "self-test: fixture HEAD did not advance")
    for worktree in worktrees:
        require(fixture_git(worktree, "rev-parse", "HEAD") == commit,
                "self-test: worktree commit differs from context")


def check_context_outcome(directory, truncated):
    state, commit = context_fixture(directory)
    state.record["commit"] = commit
    first = "\n### a.txt\ncommitted café\n\n"
    full = first + "\n### b.txt\nsecond committed file\n\n"
    if truncated:
        state.args.context_tokens = len(first.encode()) + len("\n### b.txt\nsecond".encode())
    with patch.object(sys.modules[__name__], "context_probe", side_effect=stub_context_probe):
        path = write_context(state, state.args.repo, directory)
    context = saved_stub_record(state, directory)["context"]
    expected = first if truncated else full
    require(context.get("outcome") == ("truncated" if truncated else "complete"),
            "self-test: context outcome is missing or incorrect")
    require(path.read_bytes() == expected.encode(), "self-test: context cuts a file mid-content")
    require((context["original_bytes"], context["retained_bytes"]) == (len(full.encode()), len(expected.encode())),
            "self-test: context byte counts differ")
    require((context["original_files"], context["retained_files"]) == (2, 1 if truncated else 2),
            "self-test: context file counts differ")


def check_context_no_file_fits(directory):
    state, commit = context_fixture(directory)
    state.record["commit"] = commit
    state.args.context_tokens = len("\n### a.txt\ncommitted".encode())
    with patch.object(sys.modules[__name__], "context_probe", side_effect=stub_context_probe):
        try:
            write_context(state, state.args.repo, directory)
        except ValueError as error:
            state.abort(error)
        else:
            raise ValueError("self-test: context accepted a partial first file")
    record = saved_stub_record(state, directory)
    context = record["context"]
    require(record["setup_failed"] and context["outcome"] == "truncated",
            "self-test: empty context has no truncation failure record")
    require(context["original_files"] == 2 and context["original_bytes"] > 0,
            "self-test: empty context lost original counts")
    require(context["retained_bytes"] == context["retained_files"] == 0,
            "self-test: empty context has nonzero retained counts")


def self_test():
    """Check HTTP forwarding, synchronization, and failure evidence without sockets."""
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for name, operation in (("success", lambda path: check_stub_run(path, False)),
                                ("missing-reuse", lambda path: check_stub_run(path, True)),
                                ("timeout", check_stub_timeout), ("mismatch", check_token_mismatch),
                                ("branch-preflight", lambda path: check_request_preflight(
                                    path, {"n": 2}, "the agent adapter requires n=1")),
                                ("fork-preflight", lambda path: check_request_preflight(
                                    path, {"leone_fork_session": "other"},
                                    "leone_fork_session conflicts with the adapter's session fork")),
                                ("terminal-stream-error", check_terminal_stream_error),
                                ("warmup-boundaries", check_warmup_boundaries),
                                ("parent-timing", check_parent_timing),
                                ("parent-prefill-zero", check_parent_prefill_zero),
                                ("parent-prefill-validation", check_parent_prefill_validation),
                                ("stream-finish", check_stream_finish),
                                ("process-finish", lambda path: check_process_finish(path, "success")),
                                ("process-failure", lambda path: check_process_finish(path, "failure")),
                                ("process-timeout", lambda path: check_process_finish(path, "timeout")),
                                ("process-launch-error", lambda path: check_process_finish(path, "launch-error")),
                                ("pinned-context", check_pinned_context),
                                ("complete-context", lambda path: check_context_outcome(path, False)),
                                ("truncated-context", lambda path: check_context_outcome(path, True)),
                                ("empty-context", check_context_no_file_fits)):
            directory = root / name
            directory.mkdir()
            operation(directory)
            print(f"self-test: {name}: passed")
        for fault in ("missing", "json", "hash", "prompt"):
            for streaming in (False, True):
                directory = root / f"archive-{fault}-{streaming}"
                directory.mkdir()
                check_archive_failure(directory, fault, streaming)
                print(f"self-test: {directory.name}: passed")
    require(forwarded_body({"model": "x"}, "child", 2) == {"model": "x", "leone_session": "child", "max_tokens": 2},
            "self-test: absent output limit was not capped")
    require(forwarded_body({"max_tokens": 1}, "child", 3)["max_tokens"] == 1,
            "self-test: output limit was increased")
    return 0


if __name__ == "__main__":
    sys.exit(main())
