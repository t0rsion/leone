#!/usr/bin/env python3
"""Write and verify a pinned model-quality token stream."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research.prefix_attention import common_oracle

POLICIES = {
    "short": ROOT / "research/model_quality/frozen-policy.json",
    "long": ROOT / "research/model_quality/frozen-long-policy.json",
}
POLICY_SHA256 = {
    "short": "b0d920f8d5a030c8bf64f7e5ec297fca42e0e6b34a6f30f2ce3a330747932f90",
    "long": "66f18865cc8fbe1ad704b99412742ec7ddb089debdef1a234248068a60e3c176",
}
TOKENIZER = ROOT / "external/llama.cpp/build/bin/llama-tokenize"
NINE_B_MANIFEST = ROOT / "models/Qwen3.5-9B-official-c2022362/quality-artifacts.json"
NINE_B_TRACKED_MANIFEST = ROOT / "research/model_quality/qwen35-conversion-manifest.json"
NINE_B_METADATA_PIN = ROOT / "research/model_quality/qwen35-source-metadata.json"
TWENTY_SEVEN_B_METADATA_PIN = ROOT / "research/model_quality/qwen38-source-metadata.json"
METADATA_PIN_SHA256 = {
    "qwen3.5-9b": "a8bf05b9c29c07b41a6af464f394ed471ed2da62cc5eaabdef5c9bd4df89615e",
    "qwen3.8-27b": "d4300feaa09a4c8ca42426524376d9083c049e8dc33aa8e422c398ec4d0ecbc5",
}
HF_PARITY_FIXTURE = ROOT / "fixtures/qwen35-tokenizer-parity.json"
HF_PARITY_EXECUTOR = ROOT / "scripts/generate-qwen35-tokenizer-fixture.py"
HF_PARITY_FIXTURE_SHA256 = "a871462258328dd310b7d3d33ad9d78aed09a1821cd8354816d5f18137b65890"
HF_PARITY_EXECUTOR_SHA256 = "df5c51c1a7504b49fed814ff14ed2b0b084c178c9a92b277c92888cfccf50cc3"
QUANTIZER = ROOT / "external/llama.cpp/build-cpu/bin/llama-quantize"
SCHEMA = "leone.model-quality-tokens.v1"


def digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_json(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"JSON record is not an object: {path}")
    return value


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def validate_policy(policy: dict, contract: str = "short") -> dict:
    require(contract in POLICIES, "quality contract is unknown")
    require(digest(POLICIES[contract]) == POLICY_SHA256[contract], "frozen quality policy SHA-256 differs")
    if contract == "long":
        return validate_long_policy(policy)
    require(policy.get("schema_version") == "leone.model-quality-policy.v1", "quality policy schema differs")
    corpus = policy["corpus"]
    require(corpus["path"] == "corpus/quality-v03.txt", "quality corpus path differs")
    require(digest(ROOT / corpus["path"]) == corpus["sha256"], "quality corpus SHA-256 differs")
    tokenization = policy["tokenization"]
    require(tokenization["source_commit"] == (ROOT / "external/PINNED").read_text().strip(), "tokenizer source pin differs")
    require(tokenization["producer"] == "llama-tokenize", "tokenizer producer differs")
    require(tokenization["add_bos"] is False, "quality token stream adds BOS")
    require(tokenization["parse_special"] is False, "quality token stream parses special tokens")
    require(tokenization["escape_processing"] is False, "quality token stream processes escapes")
    require(tokenization["selection"] == "first_2400_token_ids", "token selection differs")
    require(tokenization["token_count"] == 2400, "quality token count differs")
    evaluation = policy["evaluation"]
    require(evaluation["window_tokens"] == 512, "quality window differs")
    require(evaluation["stride_tokens"] == 511, "quality stride differs")
    require(evaluation["scored_positions"] == tokenization["token_count"] - 1, "quality row count differs")
    require(evaluation["logit_scope"] == "full_vocabulary_pre_softmax", "quality logit scope differs")
    require(evaluation["window_state"] == "reset_each_window", "quality state reset differs")
    require(evaluation["kld_accumulation"] == "fp64", "quality KLD precision differs")
    require(evaluation["kld_definition"] == "mean over scored positions of KL(P_oracle || P_subject) in nats, full softmax over full vocab", "quality KLD definition differs")
    validate_bounds(policy["bounds"])
    require(policy == load_json(POLICIES[contract]), "quality policy input differs from frozen file")
    return policy


def validate_bounds(bounds: dict) -> None:
    require(bounds == {
        "absolute_mean_kld_nats_max": 0.10,
        "same_artifact_leone_excess_mean_kld_nats_max": 0.001,
        "quality_matched_peer_mean_kld_gap_nats_max": 0.005,
    }, "quality bounds differ")


def validate_long_policy(policy: dict) -> dict:
    require(policy.get("schema_version") == "leone.model-quality-long-policy.v1", "long quality policy schema differs")
    require(policy["model_identity_policy"] == "research/model_quality/frozen-policy.json", "long model identity policy differs")
    require(policy["families"] == ["qwen3.8-27b", "qwen3.5-9b"], "long quality families differ")
    corpus = policy["corpus"]
    require(corpus["path"] == "corpus/quality-long-v3.txt", "long quality corpus path differs")
    require(digest(ROOT / corpus["path"]) == corpus["sha256"], "long quality corpus SHA-256 differs")
    tokenization = policy["tokenization"]
    require(tokenization["source_commit"] == (ROOT / "external/PINNED").read_text().strip(), "long tokenizer source pin differs")
    require(tokenization["producer"] == "llama-tokenize", "long tokenizer producer differs")
    require(tokenization["add_bos"] is False, "long quality token stream adds BOS")
    require(tokenization["parse_special"] is False, "long quality token stream parses special tokens")
    require(tokenization["escape_processing"] is False, "long quality token stream processes escapes")
    require(tokenization["selection"] == "first_8192_token_ids", "long token selection differs")
    require(tokenization["token_count"] == 8192, "long quality token count differs")
    evaluation = policy["evaluation"]
    require(evaluation["context_tokens"] == 8192, "long quality context differs")
    require(evaluation["window_state"] == "one_cold_context", "long quality state differs")
    require(evaluation["available_logit_rows"] == 8191, "long quality available row count differs")
    require(evaluation["scored_row_first"] == 7935, "long quality first row differs")
    require(evaluation["scored_row_last"] == 8190, "long quality last row differs")
    require(evaluation["scored_positions"] == 256, "long quality scored row count differs")
    require(evaluation["scored_row_last"] - evaluation["scored_row_first"] + 1 == evaluation["scored_positions"], "long quality scored range differs")
    require(evaluation["row_meaning"] == "row i predicts target token i+1", "long quality row convention differs")
    require(evaluation["logit_scope"] == "full_vocabulary_pre_softmax", "long quality logit scope differs")
    require(evaluation["kld_accumulation"] == "fp64", "long quality KLD precision differs")
    require(evaluation["per_position_kld"] is True, "long quality per-position KLD is missing")
    require(evaluation["kld_definition"] == "mean over scored positions of KL(P_oracle || P_subject) in nats, full softmax over full vocab", "long quality KLD definition differs")
    validate_bounds(policy["bounds"])
    require(policy == load_json(POLICIES["long"]), "quality policy input differs from frozen file")
    return policy


def pinned_tokenizer(path: Path, policy: dict) -> None:
    require(path.is_file(), f"tokenizer executable is missing: {path}")
    checkout = ROOT / "external/llama.cpp"
    commit = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True, timeout=30).strip()
    require(commit == policy["tokenization"]["source_commit"], "llama.cpp checkout differs from tokenizer pin")
    status = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=all"], text=True, timeout=30)
    require(not status.strip(), "llama.cpp checkout has local changes")


def tokenize(binary: Path, model: Path, corpus: bytes) -> list[int]:
    command = [
        str(binary), "-m", str(model), "--stdin", "--ids", "--no-bos",
        "--no-parse-special", "--no-escape", "--device", "none",
        "--gpu-layers", "0", "--threads", "1",
    ]
    result = subprocess.run(command, input=corpus, capture_output=True, check=True, timeout=120)
    values = ast.literal_eval(result.stdout.decode("utf-8"))
    require(isinstance(values, list), "tokenizer did not return a token list")
    require(all(isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**32 for value in values), "tokenizer returned an invalid token ID")
    return values


def write_new(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.exists() and not path.is_symlink(), f"refusing to replace artifact: {path}")
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as target:
            target.write(data)
            target.flush()
            os.fsync(target.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def evaluation_record(policy: dict, contract: str) -> dict:
    evaluation = policy["evaluation"]
    if contract == "long":
        return {
            "context_tokens": evaluation["context_tokens"],
            "available_logit_rows": evaluation["available_logit_rows"],
            "scored_row_first": evaluation["scored_row_first"],
            "scored_row_last": evaluation["scored_row_last"],
            "scored_positions": evaluation["scored_positions"],
        }
    return {
        "window_tokens": evaluation["window_tokens"],
        "stride_tokens": evaluation["stride_tokens"],
        "scored_positions": evaluation["scored_positions"],
    }


def tokenizer_metadata(path: Path) -> dict:
    entries = common_oracle.gguf_metadata(path)
    keys = sorted(key for key in entries if key.startswith("tokenizer.ggml."))
    required = set(common_oracle.GGUF_TOKENIZER_KEYS)
    require(required.issubset(keys), "GGUF tokenizer lacks a required full-vocabulary field")
    vocab_size = entries["tokenizer.ggml.tokens"][1]
    require(isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0, "GGUF tokenizer vocabulary size is invalid")
    return {
        "keys": keys,
        "sha256": common_oracle.gguf_digest(entries, keys),
        "core_keys": sorted(required),
        "core_sha256": common_oracle.gguf_digest(entries, list(required)),
        "vocab_size": vocab_size,
    }


def matching_tokenizer_metadata(oracle_model: Path, subject_model: Path) -> dict:
    oracle = tokenizer_metadata(oracle_model)
    subject = tokenizer_metadata(subject_model)
    require(oracle["core_keys"] == subject["core_keys"] and oracle["core_sha256"] == subject["core_sha256"] and oracle["vocab_size"] == subject["vocab_size"], "BF16 and subject GGUF tokenizer metadata differ")
    return {
        "tokenizer_keys": oracle["core_keys"],
        "tokenizer_sha256": oracle["core_sha256"],
        "vocab_size": oracle["vocab_size"],
        "oracle_metadata": {"keys": oracle["keys"], "sha256": oracle["sha256"]},
        "subject_metadata": {"keys": subject["keys"], "sha256": subject["sha256"]},
    }


def source_corpus_prefix_parity(family: str, policy: dict, prefix_sha256: str) -> dict:
    require(digest(HF_PARITY_FIXTURE) == HF_PARITY_FIXTURE_SHA256, "source tokenizer fixture SHA-256 differs")
    require(digest(HF_PARITY_EXECUTOR) == HF_PARITY_EXECUTOR_SHA256, "source tokenizer executor SHA-256 differs")
    subprocess.run(
        [str(ROOT / "target/quality-venv/bin/python"), str(HF_PARITY_EXECUTOR), "--check"],
        cwd=ROOT, capture_output=True, check=True, timeout=180,
    )
    fixture = load_json(HF_PARITY_FIXTURE)
    require(fixture["schema_version"] == "leone.qwen35-tokenizer-parity.v1", "source tokenizer fixture schema differs")
    if family == "qwen3.5-9b":
        source = fixture["source"]
        rows = fixture["corpora"]
        pin_path = NINE_B_METADATA_PIN
    else:
        source = fixture["gguf_source"]
        rows = fixture["gguf_source_corpora"]
        pin_path = TWENTY_SEVEN_B_METADATA_PIN
    identity = validate_policy(load_json(POLICIES["short"]))["oracles"][family]
    require(source["repository"] == identity["source_repository"] and source["revision"] == identity["source_revision"], "source tokenizer revision differs")
    pin = load_json(pin_path)
    require(digest(pin_path) == METADATA_PIN_SHA256[family], "source tokenizer metadata pin SHA-256 differs")
    require(pin["repository"] == source["repository"] and pin["revision"] == source["revision"], "source tokenizer metadata pin differs")
    metadata = {item["name"]: item["sha256"] for item in pin["files"]}
    require(all(metadata.get(name) == sha for name, sha in source["sha256"].items()), "source tokenizer metadata SHA-256 differs")
    matches = [item for item in rows if item["path"] == policy["corpus"]["path"]]
    require(len(matches) == 1, "source tokenizer corpus record is missing")
    row = matches[0]
    count = policy["tokenization"]["token_count"]
    require(row["sha256"] == policy["corpus"]["sha256"] and row["add_special_tokens"] is False, "source tokenizer corpus policy differs")
    require(row["prefix_token_count"] == count and row["total_token_count"] >= count, "source tokenizer prefix length differs")
    require(row["prefix_u32le_sha256"] == prefix_sha256, "source and GGUF corpus token IDs differ")
    return {
        "fixture": {"path": str(HF_PARITY_FIXTURE.relative_to(ROOT)), "sha256": digest(HF_PARITY_FIXTURE)},
        "executor_sha256": digest(HF_PARITY_EXECUTOR),
        "metadata_pin": {"path": str(pin_path.relative_to(ROOT)), "sha256": digest(pin_path)},
        "source_repository": source["repository"],
        "source_revision": source["revision"],
        "source_total_token_count": row["total_token_count"],
        "prefix_u32le_sha256": prefix_sha256,
    }


def current_quantizer_libraries() -> list[dict]:
    command = [
        sys.executable, str(ROOT / "scripts/linked_libraries.py"),
        str(QUANTIZER), str(QUANTIZER.parent), "cpu",
    ]
    return json.loads(subprocess.check_output(command, cwd=ROOT, text=True, timeout=120))


def validate_derived_source(record: dict, oracle: dict) -> None:
    source = record["source"]
    require(source["repository"] == oracle["source_repository"] and source["revision"] == oracle["source_revision"], "9B source revision differs")
    require(source["weight_shards"] == oracle["source_shards"], "9B source shard identities differ")
    pin = load_json(NINE_B_METADATA_PIN)
    require(pin["schema_version"] == "leone.qwen35-source-metadata.v1", "9B metadata pin schema differs")
    require(pin["repository"] == source["repository"] and pin["revision"] == source["revision"], "9B metadata pin revision differs")
    require(source["metadata_pin"] == {"path": str(NINE_B_METADATA_PIN.relative_to(ROOT)), "sha256": digest(NINE_B_METADATA_PIN)}, "9B metadata pin identity differs")
    files = [{key: item[key] for key in ("name", "bytes", "sha256")} for item in pin["files"]]
    require(source["metadata_files"] == files, "9B source metadata identities differ")
    metadata = {item["name"]: item["sha256"] for item in files}
    require(metadata["config.json"] == oracle["source_config_sha256"], "9B source config differs")
    require(metadata["tokenizer.json"] == oracle["source_tokenizer_sha256"], "9B source tokenizer differs")
    require(metadata["model.safetensors.index.json"] == oracle["source_index_sha256"], "9B source index differs")


def validate_derived_converter(record: dict, oracle: dict) -> None:
    converter = record["converter"]
    require(converter["engine"] == "llama.cpp", "9B converter engine differs")
    require(converter["source_commit"] == oracle["conversion_commit"], "9B converter source differs")
    require(converter["script_sha256"] == digest(ROOT / "external/llama.cpp/convert_hf_to_gguf.py"), "9B converter script differs")
    require(converter["python_sha256"] == digest(ROOT / "target/quality-venv/bin/python"), "9B converter Python differs")
    versions = converter["dependency_versions"]
    require(all(isinstance(versions.get(name), str) and versions[name] for name in (
        "python", "torch", "transformers", "safetensors", "numpy", "sentencepiece",
    )), "9B converter dependency versions are missing")
    require(converter["arguments"] == [
        "target/quality-venv/bin/python", "external/llama.cpp/convert_hf_to_gguf.py",
        "--outtype", "bf16", "--no-nextn", "--outfile",
        "models/Qwen3.5-9B-official-c2022362-BF16.gguf.part",
        "models/Qwen3.5-9B-official-c2022362",
    ], "9B conversion command differs")


def validate_derived_quantizer(record: dict, subject: dict) -> None:
    quantizer = record["quantizer"]
    require(quantizer["engine"] == "llama.cpp", "9B quantizer engine differs")
    require(quantizer["source_commit"] == subject["quantization_commit"], "9B quantizer source differs")
    require(quantizer["executable_sha256"] == digest(QUANTIZER), "9B quantizer executable differs")
    libraries = quantizer["linked_libraries"]
    require(isinstance(libraries, list) and libraries, "9B quantizer libraries are missing")
    require(all(isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"] and "/" not in item["name"] and isinstance(item.get("sha256"), str) and len(item["sha256"]) == 64 and all(c in "0123456789abcdef" for c in item["sha256"]) for item in libraries), "9B quantizer library identity is invalid")
    require(libraries == current_quantizer_libraries(), "9B quantizer library inventory differs")
    require(quantizer["arguments"] == [
        "external/llama.cpp/build-cpu/bin/llama-quantize",
        "models/Qwen3.5-9B-official-c2022362-BF16.gguf",
        "models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf.part", "Q4_K_M", "8",
    ], "9B quantization command differs")
    require(quantizer["importance_matrix"] is False, "9B quantization used an importance matrix")


def derived_model_record(
    family: str, identity: dict, oracle_model: Path, subject_model: Path,
    oracle_sha256: str, subject_sha256: str,
) -> dict | None:
    if family != "qwen3.5-9b":
        return None
    record = load_json(NINE_B_MANIFEST)
    oracle = identity["oracles"][family]
    subject = identity["subjects"][family]
    require(record.get("schema_version") == "leone.qwen35-quality-artifacts.v1", "9B artifact manifest schema differs")
    require(record["policy"] == {"path": "research/model_quality/frozen-policy.json", "sha256": digest(POLICIES["short"])}, "9B artifact policy identity differs")
    validate_derived_source(record, oracle)
    validate_derived_converter(record, oracle)
    validate_derived_quantizer(record, subject)
    require(record["oracle_model"] == {
        "name": oracle_model.name, "bytes": oracle_model.stat().st_size,
        "sha256": oracle_sha256, "storage_type": "BF16",
    }, "9B BF16 artifact identity differs")
    require(record["subject_model"] == {
        "name": subject_model.name, "bytes": subject_model.stat().st_size,
        "sha256": subject_sha256, "storage_type": "Q4_K_M",
    }, "9B Q4 artifact identity differs")
    require(digest(NINE_B_MANIFEST) == digest(NINE_B_TRACKED_MANIFEST), "9B public conversion manifest differs")
    return {"path": str(NINE_B_TRACKED_MANIFEST.relative_to(ROOT)), "sha256": digest(NINE_B_TRACKED_MANIFEST)}


def create(args: argparse.Namespace) -> None:
    identity = validate_policy(load_json(POLICIES["short"]))
    policy = validate_policy(load_json(POLICIES[args.contract]), args.contract)
    require(args.family in identity["oracles"], "quality family is not declared")
    if args.contract == "long":
        require(args.family in policy["families"], "long quality family is not declared")
    pinned_tokenizer(args.tokenizer, policy)
    vocabulary = matching_tokenizer_metadata(args.oracle_model, args.subject_model)
    corpus_path = ROOT / policy["corpus"]["path"]
    corpus = corpus_path.read_bytes()
    source_tokens = tokenize(args.tokenizer, args.oracle_model, corpus)
    token_count = policy["tokenization"]["token_count"]
    require(len(source_tokens) >= token_count, "corpus has fewer than the frozen token count")
    subject_tokens = tokenize(args.tokenizer, args.subject_model, corpus)
    require(subject_tokens[:token_count] == source_tokens[:token_count], "subject tokenizer differs within the scored prefix")
    chosen = source_tokens[:token_count]
    payload = struct.pack(f"<{token_count}I", *chosen)
    prefix_sha256 = hashlib.sha256(payload).hexdigest()
    source_parity = source_corpus_prefix_parity(args.family, policy, prefix_sha256)
    output = args.output_dir / "tokens.u32le"
    manifest = args.output_dir / "tokenization.json"
    require(not output.exists() and not manifest.exists(), "quality token output already exists")
    oracle_sha256 = digest(args.oracle_model)
    subject_sha256 = digest(args.subject_model)
    declared_oracle = identity["oracles"][args.family].get("publisher_sha256")
    require(declared_oracle is None or declared_oracle == oracle_sha256, "oracle model SHA-256 differs from policy")
    declared_subject = identity["subjects"][args.family].get("publisher_sha256")
    require(declared_subject is None or declared_subject == subject_sha256, "subject model SHA-256 differs from policy")
    derived_model = derived_model_record(args.family, identity, args.oracle_model, args.subject_model, oracle_sha256, subject_sha256)
    record = {
        "schema_version": SCHEMA,
        "contract": args.contract,
        "family": args.family,
        "policy_sha256": digest(POLICIES[args.contract]),
        "corpus": {"path": policy["corpus"]["path"], "sha256": policy["corpus"]["sha256"]},
        "producer": {
            "name": "llama-tokenize",
            "source_commit": policy["tokenization"]["source_commit"],
            "executable_sha256": digest(args.tokenizer),
            "add_bos": False,
            "parse_special": False,
            "escape_processing": False,
        },
        "oracle_model": {"name": args.oracle_model.name, "sha256": oracle_sha256},
        "subject_model": {"name": args.subject_model.name, "sha256": subject_sha256},
        "vocabulary": vocabulary,
        "source_corpus_prefix_parity": source_parity,
        "derived_model": derived_model,
        "selection": policy["tokenization"]["selection"],
        "full_corpus_token_count": len(source_tokens),
        "tokens": {"path": output.name, "sha256": prefix_sha256, "encoding": "u32le", "count": token_count, "bytes": len(payload)},
        "evaluation": evaluation_record(policy, args.contract),
    }
    write_new(output, payload)
    write_new(manifest, (json.dumps(record, indent=2, sort_keys=True) + "\n").encode())
    print(manifest)


def verify(args: argparse.Namespace, announce: bool = True) -> dict:
    identity = validate_policy(load_json(POLICIES["short"]))
    policy = validate_policy(load_json(POLICIES[args.contract]), args.contract)
    record = load_json(args.output_dir / "tokenization.json")
    require(record.get("schema_version") == SCHEMA, "tokenization schema differs")
    require(record["contract"] == args.contract, "tokenization contract differs")
    require(record["family"] in identity["oracles"], "tokenization family is undeclared")
    require(args.family is None or record["family"] == args.family, "tokenization family differs from request")
    if args.contract == "long":
        require(record["family"] in policy["families"], "long tokenization family is undeclared")
    require(record["policy_sha256"] == digest(POLICIES[args.contract]), "tokenization policy SHA-256 differs")
    require(record["corpus"] == policy["corpus"], "tokenization corpus differs")
    require(record["producer"]["source_commit"] == policy["tokenization"]["source_commit"], "tokenization source pin differs")
    require(record["producer"]["name"] == "llama-tokenize", "tokenization producer differs")
    for flag in ("add_bos", "parse_special", "escape_processing"):
        require(record["producer"][flag] is False, f"tokenization {flag} flag differs")
    require(record["selection"] == policy["tokenization"]["selection"], "tokenization selection differs")
    require(record["evaluation"] == evaluation_record(policy, args.contract), "tokenization evaluation differs")
    token = record["tokens"]
    require(token["path"] == "tokens.u32le" and token["encoding"] == "u32le", "token artifact format differs")
    require(token["count"] == policy["tokenization"]["token_count"], "token artifact count differs")
    source = args.output_dir / token["path"]
    require(source.stat().st_size == token["bytes"] == token["count"] * 4, "token artifact byte count differs")
    require(digest(source) == token["sha256"], "token artifact SHA-256 differs")
    pinned_tokenizer(args.tokenizer, policy)
    require(digest(args.tokenizer) == record["producer"]["executable_sha256"], "tokenizer executable SHA-256 differs")
    require(digest(args.oracle_model) == record["oracle_model"]["sha256"], "oracle model SHA-256 differs")
    require(digest(args.subject_model) == record["subject_model"]["sha256"], "subject model SHA-256 differs")
    require(record["vocabulary"] == matching_tokenizer_metadata(args.oracle_model, args.subject_model), "full-vocabulary tokenizer metadata differs")
    declared_oracle = identity["oracles"][record["family"]].get("publisher_sha256")
    require(declared_oracle is None or declared_oracle == record["oracle_model"]["sha256"], "oracle model differs from policy")
    declared_subject = identity["subjects"][record["family"]].get("publisher_sha256")
    require(declared_subject is None or declared_subject == record["subject_model"]["sha256"], "subject model differs from policy")
    derived_model = derived_model_record(
        record["family"], identity, args.oracle_model, args.subject_model,
        record["oracle_model"]["sha256"], record["subject_model"]["sha256"],
    )
    require(record["derived_model"] == derived_model, "derived model manifest differs")
    corpus = (ROOT / policy["corpus"]["path"]).read_bytes()
    oracle_tokens = tokenize(args.tokenizer, args.oracle_model, corpus)
    subject_tokens = tokenize(args.tokenizer, args.subject_model, corpus)
    require(len(oracle_tokens) == record["full_corpus_token_count"], "full corpus token count differs")
    require(oracle_tokens[:token["count"]] == subject_tokens[:token["count"]], "subject tokenizer differs within the scored prefix")
    expected = struct.pack(f"<{token['count']}I", *oracle_tokens[:token["count"]])
    require(source.read_bytes() == expected, "token artifact differs from fresh tokenization")
    require(record["source_corpus_prefix_parity"] == source_corpus_prefix_parity(record["family"], policy, token["sha256"]), "source tokenizer parity record differs")
    if announce:
        print(args.output_dir / "tokenization.json")
    return record


def bound_oracle_record(source: dict, tokens: dict, policy: dict, logits: Path) -> dict:
    require(source.get("schema_version") == "leone.llama-oracle.v2", "standalone oracle schema differs")
    require("corpus" not in source, "standalone oracle already has a corpus")
    require(source["engine"] == {"name": "llama.cpp", "git_commit": policy["tokenization"]["source_commit"]}, "standalone oracle engine differs")
    require(source["execution"]["device"] == "cpu", "standalone oracle is not a CPU oracle")
    model = source["model"]
    require(model["sha256"] == tokens["oracle_model"]["sha256"] and model["storage_type"] == "BF16", "standalone oracle model differs")
    require(model["vocab_size"] == tokens["vocabulary"]["vocab_size"], "standalone oracle vocabulary differs")
    input_record = source["input"]
    require(all(input_record["tokens"][key] == tokens["tokens"][key] for key in ("sha256", "bytes", "count", "encoding")), "standalone oracle tokens differ")
    expected = evaluation_record(policy, tokens["contract"])
    window = expected.get("window_tokens", expected.get("context_tokens"))
    rows = tokens["tokens"]["count"] - 1
    require(input_record["window_tokens"] == window and input_record["stride_tokens"] == window - 1 and input_record["rows"] == rows and input_record["vocab_size"] == model["vocab_size"], "standalone oracle evaluation differs")
    artifact = source["logits"]
    require(artifact["encoding"] == "row-major-f32-le" and artifact["bytes"] == rows * model["vocab_size"] * 4, "standalone oracle logit shape differs")
    require(logits.stat().st_size == artifact["bytes"] and digest(logits) == artifact["sha256"], "standalone oracle logits differ")
    bound = dict(source)
    bound["corpus"] = {"name": Path(policy["corpus"]["path"]).name, "sha256": policy["corpus"]["sha256"]}
    return bound


def bind_oracle_corpus(args: argparse.Namespace) -> None:
    require(args.oracle_manifest is not None and args.oracle_logits is not None and args.bound_manifest is not None, "bind-oracle-corpus needs oracle inputs and --bound-manifest")
    tokens = verify(args, announce=False)
    policy = validate_policy(load_json(POLICIES[args.contract]), args.contract)
    source = load_json(args.oracle_manifest)
    bound = bound_oracle_record(source, tokens, policy, args.oracle_logits)
    payload = (json.dumps(bound, sort_keys=True, separators=(",", ":")) + "\n").encode()
    write_new(args.bound_manifest, payload)
    print(args.bound_manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("create", "verify", "bind-oracle-corpus"))
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--contract", choices=tuple(POLICIES), default="short")
    parser.add_argument("--family")
    parser.add_argument("--oracle-model", type=Path)
    parser.add_argument("--subject-model", type=Path)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--oracle-manifest", type=Path)
    parser.add_argument("--oracle-logits", type=Path)
    parser.add_argument("--bound-manifest", type=Path)
    args = parser.parse_args()
    require(args.oracle_model is not None and args.subject_model is not None, "oracle and subject models are required")
    if args.mode == "create":
        require(args.family is not None, "create needs a family")
        create(args)
    elif args.mode == "verify":
        verify(args)
    else:
        bind_oracle_corpus(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError, subprocess.TimeoutExpired, SyntaxError, UnicodeDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
