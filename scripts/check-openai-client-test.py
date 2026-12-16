"""Check n=2 SDK parsing and rejection paths with an in-process HTTP transport."""

import copy
import importlib.util
import io
import json
from pathlib import Path
import types
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI


SPEC = importlib.util.spec_from_file_location(
    "client_check", Path(__file__).resolve().parent / "check-openai-client.py")
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)
GROUP = {"id": "group", "parent": "parent", "choices": ["child-0", "child-1"]}
USAGE = {"prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9}


def extras(index):
    session = GROUP["choices"][index]
    return {"leone_session": session, "leone_receipt": {"claim": {
        "schema_version": 2, "cancelled": False,
        "prompt_tokens": 7, "generated_tokens": 1,
        "session": {"session_id": session},
        "branch_group": {"group_id": GROUP["id"], "parent_session": GROUP["parent"],
                         "choice": index, "choices": 2},
    }}}


def envelope(choices, **extra):
    return {"id": "group", "created": 0, "model": "leone", "object": "chat.completion.chunk",
            "choices": choices, **extra}


def stream_events():
    events = [envelope([{"index": index, "delta": {"content": "a"}, "finish_reason": None}])
              for index in (1, 0)]
    events += [envelope([{"index": index, "delta": {}, "finish_reason": "length"}], **extras(index))
               for index in (0, 1)]
    return events + [envelope([], usage=USAGE), envelope([], leone_branch_group=GROUP)]


class FragmentedStream(httpx.SyncByteStream):
    def __init__(self, payload):
        self.payload = payload

    def __iter__(self):
        for offset in range(0, len(self.payload), 11):
            yield self.payload[offset:offset + 11]


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.events = stream_events()
        self.done = True
        self.usage = copy.deepcopy(USAGE)
        self.client = OpenAI(api_key="test", base_url="http://localhost/v1", max_retries=0,
                             http_client=httpx.Client(transport=httpx.MockTransport(self.respond)))
        self.addCleanup(self.client.close)

    def respond(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        if body.get("stream"):
            payload = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in self.events)
            if self.done:
                payload += b"data: [DONE]\n\n"
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  stream=FragmentedStream(payload))
        choices = [{"index": index, "message": {"role": "assistant", "content": "a"},
                    "finish_reason": "length", **extras(index)} for index in (0, 1)]
        return httpx.Response(200, json=envelope(choices, usage=self.usage, leone_branch_group=GROUP))

    def test_nonstream_sdk_extras(self):
        record = CHECK.check_two_choices(self.client, Path("leone"), [])
        self.assertEqual({key: record["usage"][key] for key in USAGE}, USAGE)
        self.assertEqual(self.requests[0]["n"], 2)

    def test_interleaved_stream_and_done(self):
        record = CHECK.check_two_choices_stream(self.client, Path("leone"), [])
        self.assertEqual(record["chunks_per_index"], [2, 2])
        self.assertTrue(record["done"])
        self.assertEqual(self.requests[0]["n"], 2)

    def test_prompt_must_count_once(self):
        self.usage.update(prompt_tokens=14, total_tokens=16)
        with self.assertRaisesRegex(ValueError, "usage differs"):
            CHECK.check_two_choices(self.client, Path("leone"), [])

    def test_missing_done(self):
        self.done = False
        with self.assertRaisesRegex(ValueError, r"no \[DONE\]"):
            CHECK.check_two_choices_stream(self.client, Path("leone"), [])

    def test_missing_terminal(self):
        del self.events[2]
        with self.assertRaisesRegex(ValueError, "both terminal"):
            CHECK.check_two_choices_stream(self.client, Path("leone"), [])

    def test_wrong_schema(self):
        self.events[2]["leone_receipt"]["claim"]["schema_version"] = 1
        with self.assertRaisesRegex(ValueError, "invalid claim"):
            CHECK.check_two_choices_stream(self.client, Path("leone"), [])

    def test_wrong_branch_binding(self):
        self.events[2]["leone_receipt"]["claim"]["branch_group"]["choice"] = 1
        with self.assertRaisesRegex(ValueError, "signed branch binding"):
            CHECK.check_two_choices_stream(self.client, Path("leone"), [])

    def test_missing_branch_group(self):
        self.events.pop()
        with self.assertRaisesRegex(ValueError, "two choices and a branch group"):
            CHECK.check_two_choices_stream(self.client, Path("leone"), [])

    def test_duplicate_terminal(self):
        self.events.insert(3, copy.deepcopy(self.events[2]))
        with self.assertRaisesRegex(ValueError, "duplicate terminal"):
            CHECK.check_two_choices_stream(self.client, Path("leone"), [])

    def test_duplicate_sessions(self):
        self.events[3]["leone_session"] = "child-0"
        self.events[3]["leone_receipt"]["claim"]["session"]["session_id"] = "child-0"
        with self.assertRaisesRegex(ValueError, "not distinct"):
            CHECK.check_two_choices_stream(self.client, Path("leone"), [])

    def test_capability_limit_and_fallback(self):
        args = types.SimpleNamespace(base_url="http://localhost/v1/", max_choices=1)
        with patch.object(CHECK.urllib.request, "urlopen", return_value=httpx_response({"max_batch_size": 2})):
            self.assertEqual(CHECK.choice_limit(args), 2)
        with patch.object(CHECK.urllib.request, "urlopen", return_value=httpx_response({})):
            result = CHECK.check_multiple_choices(args, self.client, [])
        self.assertTrue(result[0]["skipped"])
        self.assertFalse(self.requests)


def httpx_response(value):
    return io.BytesIO(json.dumps(value).encode())


if __name__ == "__main__":
    unittest.main()
