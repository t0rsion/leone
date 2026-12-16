#!/usr/bin/env python3
"""Pin Hugging Face chat-template output for the two supported Qwen3.5 profiles."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tokenizers
import transformers
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "fixtures/qwen35-chat-template-parity.json"
SOURCES = {
    "qwen35_9b": {
        "directory": "models/Qwen3.5-9B-official-c2022362",
        "revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "chat_template_sha256": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
        "tokenizer_json_sha256": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        "tokenizer_config_sha256": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
    },
    "qwen38_27b": {
        "directory": "models/Qwen3.8-27B-official-1d4bf0f2",
        "revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        "chat_template_sha256": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
        "tokenizer_json_sha256": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
        "tokenizer_config_sha256": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    },
}
TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get a weather report",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
USER = {"role": "user", "content": "What is the weather in Oslo?"}
ASSISTANT_TOOL = {
    "role": "assistant",
    "content": "",
    "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}],
}


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checked_source(profile: str, source: dict) -> Path:
    directory = ROOT / source["directory"]
    expected = {
        "chat_template.jinja": source["chat_template_sha256"],
        "tokenizer.json": source["tokenizer_json_sha256"],
        "tokenizer_config.json": source["tokenizer_config_sha256"],
    }
    for name, digest in expected.items():
        if sha256(directory / name) != digest:
            raise ValueError(f"{profile} {name} SHA-256 differs")
    config = json.loads((directory / "tokenizer_config.json").read_text())
    if config["chat_template"] != (directory / "chat_template.jinja").read_text():
        raise ValueError(f"{profile} chat template differs from tokenizer config")
    return directory


def cases() -> list[dict]:
    ordinary = [{"role": "user", "content": "  Hello, 世界!  "}]
    multi_turn = [
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4", "reasoning_content": "Add two and two."},
        {"role": "user", "content": "Thanks."},
    ]
    tool_history = [USER, ASSISTANT_TOOL, {"role": "tool", "content": "Sunny"}, {"role": "user", "content": "Summarize it."}]
    return [
        {"name": "ordinary", "messages": ordinary, "options": {}, "cli": True},
        {"name": "no_thinking", "messages": ordinary, "options": {"enable_thinking": False}, "cli": True},
        {"name": "multi_turn", "messages": multi_turn, "options": {}, "cli": True},
        {"name": "multi_turn_no_thinking", "messages": multi_turn, "options": {"enable_thinking": False}, "cli": True},
        {"name": "explicit_system", "messages": [{"role": "system", "content": "Be concise."}, *ordinary], "options": {}, "cli": False},
        {"name": "tool_prompt", "messages": [USER], "options": {"tools": [TOOL]}, "cli": False},
        {"name": "tool_history", "messages": tool_history, "options": {"tools": [TOOL]}, "cli": False},
    ]


def profile_cases(profile: str) -> list[dict]:
    selected = cases()
    if profile == "qwen38_27b":
        selected.extend([
            {"name": "medium", "messages": [{"role": "user", "content": "Hello"}], "options": {"reasoning_effort": "medium"}, "cli": True},
            {"name": "low", "messages": [{"role": "user", "content": "Hello"}], "options": {"reasoning_effort": "low"}, "cli": True},
            {"name": "no_prior_thinking", "messages": cases()[2]["messages"], "options": {"preserve_thinking": False}, "cli": False},
        ])
    return selected


def render_case(tokenizer, case: dict) -> dict:
    options = {"add_generation_prompt": True, **case["options"]}
    rendered = tokenizer.apply_chat_template(case["messages"], tokenize=False, **options)
    ids = tokenizer.apply_chat_template(case["messages"], tokenize=True, **options)
    return {**case, "rendered": rendered, "token_ids": ids}


def build() -> dict:
    if transformers.__version__ != "4.57.6" or tokenizers.__version__ != "0.22.2":
        raise ValueError("pinned Hugging Face tokenizer versions differ")
    profiles = {}
    for profile, source in SOURCES.items():
        directory = checked_source(profile, source)
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, use_fast=True)
        profiles[profile] = {"source": source, "cases": [render_case(tokenizer, case) for case in profile_cases(profile)]}
    return {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__, "profiles": profiles}


def write_fixture(output: Path, builder, mismatch: str, description: str) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    encoded = (json.dumps(builder(), indent=2, ensure_ascii=False) + "\n").encode()
    if args.check:
        if output.read_bytes() != encoded:
            raise ValueError(mismatch)
        return
    with output.open("xb") as target:
        target.write(encoded)


def main() -> None:
    write_fixture(OUTPUT, build, "pinned Qwen3.5 chat fixture differs", __doc__)


if __name__ == "__main__":
    main()
