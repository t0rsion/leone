#!/usr/bin/env python3
"""Pin additional Hugging Face Qwen3.5 HTTP tool-template cases."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import tokenizers
import transformers
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "fixtures/qwen35-server-template-parity.json"
BASE = ROOT / "scripts/generate-qwen35-chat-template-fixture.py"


def base_generator():
    spec = importlib.util.spec_from_file_location("qwen35_chat_fixture", BASE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cases() -> list[dict]:
    unicode_tool = {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Météo pour Oslo ☀️",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    scalar_tool = {
        "type": "function",
        "function": {
            "name": "inspect",
            "parameters": {
                "type": "object",
                "properties": {"empty": {"type": "null"}, "flag": {"type": "boolean"}},
            },
        },
    }
    return [
        {
            "name": "unicode_tool_definition",
            "messages": [{"role": "user", "content": "Météo à Oslo ☀️?"}],
            "options": {"tools": [unicode_tool]},
            "cli": False,
        },
        {
            "name": "scalar_tool_history_final",
            "messages": [
                {"role": "user", "content": "Inspect values."},
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "inspect", "arguments": {"empty": None, "flag": True}}}]},
                {"role": "tool", "content": "Done ☀️"},
            ],
            "options": {"tools": [scalar_tool]},
            "cli": False,
        },
    ]


def build() -> dict:
    if transformers.__version__ != "4.57.6" or tokenizers.__version__ != "0.22.2":
        raise ValueError("pinned Hugging Face tokenizer versions differ")
    base = base_generator()
    profiles = {}
    for profile, source in base.SOURCES.items():
        directory = base.checked_source(profile, source)
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
        profiles[profile] = {"source": source, "cases": [base.render_case(tokenizer, case) for case in cases()]}
    return {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__, "profiles": profiles}


def main() -> None:
    base_generator().write_fixture(OUTPUT, build, "pinned Qwen3.5 server fixture differs", __doc__)


if __name__ == "__main__":
    main()
