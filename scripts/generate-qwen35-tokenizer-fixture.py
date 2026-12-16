#!/usr/bin/env python3
"""Generate pinned Hugging Face token IDs for the Qwen3.5 tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile

import tokenizers
import transformers


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models/Qwen3.5-9B-official-c2022362"
GGUF_SOURCE = ROOT / "models/Qwen3.8-27B-official-1d4bf0f2"
HEADER = ROOT / "research/model_configs/qwen3.8-27b-q4_k_m-gguf-header.json"
OUTPUT = ROOT / "fixtures/qwen35-tokenizer-parity.json"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SOURCE_HASHES = {
    "config.json": "d0883072e01861ed0b2d47be3c16c36a8e81c224c7ffaa310c6558fb3f932b05",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
}
GGUF_SOURCE_HASHES = {
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
}
CORPORA = (
    ("corpus/quality-v03.txt", "5ffe6a5add1432254f5a2a4da6596941177af7a94fa8c8b432b4a48ac2fcdad3", 2400),
    ("corpus/quality-long-v3.txt", "a4f81b97182b0fb2f48c1e58c14e9ffee8f8e4472aa2742ecf39dd84ac8d95b8", 8192),
)
CASES = (
    ("empty", ""),
    ("english", "Hello, world! The quick brown fox jumps over 13 lazy dogs."),
    ("contractions", "don't I'LL we're it's she'd 1234567"),
    ("unicode_contraction", "'ſt"),
    ("multilingual", "smørbrød på blåbærtur 中文测试 日本語の文 Привет, мир مرحبا بالعالم"),
    ("marks", "नमस्ते दुनिया a\u0301 e\u0301 o\u0308 Z\u035c"),
    ("emoji", "emoji: 😀🚀🧪 ☺️ 👩🏽‍💻"),
    ("code", "def f(x: int) -> str:\n    return f\"{x:04d}\\n\"\n"),
    ("whitespace", "  leading\tand  trailing \n\n\r\n next\u00a0line "),
    ("literal_special", "<|im_start|>user<|im_end|> <|endoftext|>"),
)
SPECIALS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
ADDED_MARKER_CASES = ("<tool_call>", "<tool_response>", "<think>", "<|fim_prefix|>", "a<tool_call>b")


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def u32le_sha256(values: list[int]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(struct.pack("<I", value))
    return digest.hexdigest()


def checked_source() -> None:
    require(transformers.__version__ == "4.57.6", "transformers version differs")
    require(tokenizers.__version__ == "0.22.2", "tokenizers version differs")
    for name, expected in SOURCE_HASHES.items():
        require(sha256(SOURCE / name) == expected, f"official {name} SHA-256 differs")
    for name, expected in GGUF_SOURCE_HASHES.items():
        require(sha256(GGUF_SOURCE / name) == expected, f"official 27B {name} SHA-256 differs")


def checked_header() -> tuple[dict, dict]:
    header = json.loads(HEADER.read_text())
    metadata = header["metadata"]
    expected = {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen35",
        "tokenizer.ggml.eos_token_id": 248046,
        "tokenizer.ggml.bos_token_id": 248044,
        "tokenizer.ggml.add_bos_token": False,
    }
    for key, value in expected.items():
        require(metadata[key]["value"] == value, f"GGUF {key} differs")
    require(metadata["tokenizer.ggml.tokens"]["element_count"] == 248320, "GGUF token count differs")
    require(metadata["tokenizer.ggml.merges"]["element_count"] == 247587, "GGUF merge count differs")
    record = {
        "header_sha256": sha256(HEADER),
        "token_count": 248320,
        "merge_count": 247587,
        "model": "gpt2",
        "pre": "qwen35",
        "bos_token_id": 248044,
        "eos_token_id": 248046,
        "add_bos_token": False,
    }
    return header, record


def gguf_prefix(header: dict):
    candidate = ROOT / "models/Qwen3.8-27B-Q4_K_M.gguf"
    if not candidate.is_file():
        candidate = candidate.with_suffix(".gguf.part")
    with candidate.open("rb") as source:
        prefix = source.read(16 * 1024 * 1024)
    require(bytes_sha256(prefix) == header["range_request"]["sha256"], "GGUF prefix SHA-256 differs")
    require(bytes_sha256(prefix[:header["header_bytes"]]) == header["header_sha256"], "GGUF header SHA-256 differs")
    inspector_path = ROOT / "scripts/inspect-qwen38-gguf.py"
    spec = importlib.util.spec_from_file_location("qwen38_gguf_inspector", inspector_path)
    inspector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inspector)
    reader, _, _ = inspector.load_reader()
    with tempfile.TemporaryDirectory(prefix="leone-qwen35-tokenizer-") as directory:
        file = Path(directory) / "prefix.gguf"
        file.write_bytes(prefix)
        parsed = inspector.header_reader(reader)(file)
        result = {}
        for key in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"):
            record = header["metadata"][key]
            start = record["offset"]
            end = start + record["serialized_bytes"]
            require(bytes_sha256(prefix[start:end]) == record["serialized_sha256"], f"GGUF {key} SHA-256 differs")
            result[key] = list(parsed.fields[key].contents())
    return result


def checked_gguf_arrays(header: dict, source_json: dict) -> dict:
    fields = gguf_prefix(header)
    vocab = source_json["model"]["vocab"]
    active = [None] * len(vocab)
    for token, index in vocab.items():
        require(active[index] is None, "official vocabulary has duplicate IDs")
        active[index] = token
    added = sorted(source_json["added_tokens"], key=lambda token: token["id"])
    require([token["id"] for token in added] == list(range(len(active), len(active) + len(added))), "official added token IDs have gaps")
    active.extend(token["content"] for token in added)
    tokens = fields["tokenizer.ggml.tokens"]
    types = [int(value) for value in fields["tokenizer.ggml.token_type"]]
    merges = fields["tokenizer.ggml.merges"]
    require(tokens[:len(active)] == active, "GGUF active tokens differ from official source")
    require(merges == source_json["model"]["merges"], "GGUF merges differ from official source")
    require(set(types[:len(vocab)]) == {1}, "GGUF normal token types differ")
    require(len(tokens) == len(types) == 248320, "GGUF token/type count differs")
    mismatches = {token["id"] for token in added if types[token["id"]] != (3 if token["special"] else 4)}
    require(mismatches == set(range(248060, 248066)), "GGUF FIM control types differ")
    padding_tokens = tokens[len(active):]
    padding_types = types[len(active):]
    require(all(token == f"[PAD{index}]" for index, token in enumerate(padding_tokens, len(active))), "GGUF padding tokens differ")
    require(set(padding_types) == {5}, "GGUF padding token types differ")
    return {
        "active_token_count": len(active),
        "added_token_types": types[len(vocab):len(active)],
        "padding_tokens": padding_tokens,
        "padding_types": padding_types,
    }


def token_case(tokenizer, name: str, text: str) -> dict:
    ids = tokenizer.encode(text, add_special_tokens=False)
    normalized = tokenizer.backend_tokenizer.normalizer.normalize_str(text)
    require(tokenizer.decode(ids, clean_up_tokenization_spaces=False) == normalized, f"{name} decode differs")
    return {"name": name, "text": text, "normalized_text": normalized, "ids": ids}


def corpus_record(tokenizer, path: str, expected_hash: str, prefix: int) -> dict:
    source = ROOT / path
    require(sha256(source) == expected_hash, f"{path} SHA-256 differs")
    ids = tokenizer.encode(source.read_text(), add_special_tokens=False)
    require(len(ids) >= prefix, f"{path} has too few tokens")
    return {
        "path": path,
        "sha256": expected_hash,
        "add_special_tokens": False,
        "total_token_count": len(ids),
        "prefix_token_count": prefix,
        "prefix_u32le_sha256": u32le_sha256(ids[:prefix]),
    }


def added_marker_case(tokenizer, source_json: dict, text: str) -> dict:
    added = [token for token in source_json["added_tokens"] if not token["special"] and token["content"] in text]
    added_ids = [token["id"] for token in added]
    ids = tokenizer.encode(text, add_special_tokens=False)
    require(added_ids and any(value in ids for value in added_ids), "HF added-marker recognition differs")
    return {"text": text, "hf_ids": ids, "added_ids": added_ids, "leone_policy": "plain_text"}


def fixture() -> dict:
    checked_source()
    header, gguf = checked_header()
    config = json.loads((SOURCE / "config.json").read_text())
    tokenizer_config = json.loads((SOURCE / "tokenizer_config.json").read_text())
    source_json = json.loads((SOURCE / "tokenizer.json").read_text())
    gguf_source_json = json.loads((GGUF_SOURCE / "tokenizer.json").read_text())
    require(source_json["model"] == gguf_source_json["model"], "9B and 27B BPE models differ")
    require(gguf_source_json["added_tokens"][:len(source_json["added_tokens"])] == source_json["added_tokens"], "9B and 27B text tokens differ")
    gguf.update(checked_gguf_arrays(header, gguf_source_json))
    require(config["text_config"]["eos_token_id"] == 248044, "official config EOS differs")
    require(tokenizer_config["eos_token"] == "<|im_end|>", "official tokenizer EOS differs")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        SOURCE, local_files_only=True, use_fast=True, split_special_tokens=True
    )
    gguf_tokenizer = transformers.AutoTokenizer.from_pretrained(
        GGUF_SOURCE, local_files_only=True, use_fast=True, split_special_tokens=True
    )
    require(tokenizer.is_fast, "official tokenizer is not fast")
    require(gguf_tokenizer.is_fast, "official 27B tokenizer is not fast")
    require(tokenizer.eos_token_id == 248046, "official tokenizer EOS ID differs")
    require(gguf_tokenizer.eos_token_id == 248046, "official 27B tokenizer EOS ID differs")
    special_ids = {token: tokenizer.convert_tokens_to_ids(token) for token in SPECIALS}
    require(special_ids == {"<|endoftext|>": 248044, "<|im_start|>": 248045, "<|im_end|>": 248046}, "special IDs differ")
    cases = [token_case(tokenizer, name, text) for name, text in CASES]
    require([case["ids"] for case in cases] == [gguf_tokenizer.encode(text, add_special_tokens=False) for _, text in CASES], "9B and 27B text cases differ")
    corpora = [corpus_record(tokenizer, *args) for args in CORPORA]
    gguf_corpora = [corpus_record(gguf_tokenizer, *args) for args in CORPORA]
    require([(row["total_token_count"], row["prefix_u32le_sha256"]) for row in corpora] == [(row["total_token_count"], row["prefix_u32le_sha256"]) for row in gguf_corpora], "9B and 27B corpus streams differ")
    return {
        "schema_version": "leone.qwen35-tokenizer-parity.v1",
        "source": {
            "repository": "Qwen/Qwen3.5-9B",
            "revision": REVISION,
            "sha256": SOURCE_HASHES,
            "transformers_version": transformers.__version__,
            "tokenizers_version": tokenizers.__version__,
            "config_eos_token_id": 248044,
            "tokenizer_eos_token_id": 248046,
        },
        "gguf_source": {
            "repository": "Qwen/Qwen3.8-27B",
            "revision": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
            "sha256": GGUF_SOURCE_HASHES,
        },
        "gguf": gguf,
        "cases": cases,
        "added_marker_policy": [added_marker_case(gguf_tokenizer, gguf_source_json, text) for text in ADDED_MARKER_CASES],
        "special_token_ids": special_ids,
        "corpora": corpora,
        "gguf_source_corpora": gguf_corpora,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare the pinned fixture without writing")
    args = parser.parse_args()
    data = (json.dumps(fixture(), indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode()
    if args.check:
        require(OUTPUT.read_bytes() == data, "Qwen3.5 tokenizer fixture differs")
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open("xb") as output:
            output.write(data)


if __name__ == "__main__":
    main()
