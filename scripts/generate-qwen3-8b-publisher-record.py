#!/usr/bin/env python3
"""Generate the published-artifact record for the existing Qwen3-8B GGUF pair.

The Qwen GGUF object is the target authority. The official HF source revision
supplies a checked feature and tokenizer reference, not a conversion claim.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

from publisher_files import digest, git_blob_sha1, require

ROOT = Path(__file__).resolve().parents[1]
API_DIR = ROOT / "research/model_quality/qwen3-8b-api"
SOURCE_DIR = ROOT / "models/Qwen3-8B-official-b968826d"
OUTPUT = ROOT / "research/model_quality/qwen3-8b-publisher-record.json"
REVISIONS = {
    "official_gguf": ("Qwen/Qwen3-8B-GGUF", "7c41481f57cb95916b40956ab2f0b139b296d974", "official-gguf.json"),
    "official_hf": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "official-hf.json"),
    "bf16_unsloth": ("unsloth/Qwen3-8B-GGUF", "a6adef130ffb23ddaf1a62fec9dced968c9bc482", "bf16-unsloth.json"),
}
TARGET_SHA256 = "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"
ORACLE_SHA256 = "5e416a2020fe63e76ea13c8979be35fc6070aaf3578f7876400c55c2f5c3eb30"
LLAMA_COMMIT = "d7fa69b7de2186b16c1024572273130d631038d7"
SOURCE_FILES = (
    "config.json", "generation_config.json", "merges.txt", "model.safetensors.index.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json",
)
GEOMETRY = {
    "qwen3.block_count": "num_hidden_layers",
    "qwen3.context_length": "max_position_embeddings",
    "qwen3.embedding_length": "hidden_size",
    "qwen3.feed_forward_length": "intermediate_size",
    "qwen3.attention.head_count": "num_attention_heads",
    "qwen3.attention.head_count_kv": "num_key_value_heads",
    "qwen3.attention.key_length": "head_dim",
    "qwen3.attention.value_length": "head_dim",
    "qwen3.rope.freq_base": "rope_theta",
    "qwen3.attention.layer_norm_rms_epsilon": "rms_norm_eps",
}


def relative(path):
    return path.relative_to(ROOT).as_posix()


def load_api(key):
    repo, revision, filename = REVISIONS[key]
    path = API_DIR / filename
    raw = path.read_bytes()
    api = json.loads(raw)
    require(api["modelId"] == repo and api["sha"] == revision, f"{key} API identity differs")
    require(not api["private"] and not api["gated"], f"{key} publisher is not public")
    return api, {"path": relative(path), "sha256": hashlib.sha256(raw).hexdigest(),
                 "url": f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"}


def sibling(api, name):
    matches = [entry for entry in api["siblings"] if entry["rfilename"] == name]
    require(len(matches) == 1, f"publisher file {name} is missing or repeated")
    return matches[0]


def published_artifact(api, path, filename, expected_sha):
    entry = sibling(api, filename)
    lfs = entry.get("lfs") or {}
    actual = digest(path)
    require(actual == expected_sha == lfs.get("sha256"), f"{filename} SHA differs")
    require(path.stat().st_size == entry["size"] == lfs.get("size"), f"{filename} size differs")
    return {"path": relative(path), "filename": filename, "sha256": actual,
            "bytes": entry["size"], "publisher_lfs_sha256": lfs["sha256"]}


def source_file(api, name):
    entry = sibling(api, name)
    path = SOURCE_DIR / name
    require(path.stat().st_size == entry["size"], f"{name} size differs")
    sha = digest(path)
    if "lfs" in entry:
        require(sha == entry["lfs"]["sha256"], f"{name} LFS SHA differs")
    else:
        require(git_blob_sha1(path) == entry["blobId"], f"{name} Git blob differs")
    return {"filename": name, "bytes": entry["size"], "sha256": sha,
            "publisher_object_id": entry["lfs"]["sha256"] if "lfs" in entry else entry["blobId"],
            "publisher_object_type": "lfs_sha256" if "lfs" in entry else "git_blob_sha1"}


def source_shards(api):
    shards = [entry for entry in api["siblings"] if entry["rfilename"].startswith("model-")
              and entry["rfilename"].endswith(".safetensors")]
    require(len(shards) == 5, "official source must list five weight shards")
    return [{"filename": entry["rfilename"], "bytes": entry["size"],
             "publisher_lfs_sha256": entry["lfs"]["sha256"],
             "verification": "publisher_reported_not_locally_downloaded"}
            for entry in sorted(shards, key=lambda item: item["rfilename"])]


def load_gguf_tools():
    repository = ROOT / "external/llama.cpp"
    commit = subprocess.check_output(("git", "-C", str(repository), "rev-parse", "HEAD"),
                                     text=True, timeout=15).strip()
    changed = subprocess.check_output(("git", "-C", str(repository), "status", "--porcelain",
                                       "--untracked-files=no"), text=True, timeout=15).strip()
    require(commit == LLAMA_COMMIT and not changed, "GGUF parser source differs")
    path = repository / "gguf-py"
    sys.path.insert(0, str(path))
    from gguf import GGUFReader
    source = ROOT / "research/prefix_attention/common_oracle.py"
    spec = importlib.util.spec_from_file_location("qwen3_gguf_identity", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return GGUFReader, module.gguf_identity


def fetch_source_metadata():
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    repo, revision, _ = REVISIONS["official_hf"]
    for name in SOURCE_FILES:
        path = SOURCE_DIR / name
        if not path.exists():
            path.write_bytes(urlopen(f"https://huggingface.co/{repo}/resolve/{revision}/{name}",
                                     timeout=120).read())


def compare_geometry(config, reader):
    observed = {}
    require(reader.fields["general.architecture"].contents() == config["model_type"],
            "GGUF architecture differs from official source")
    for field, key in GEOMETRY.items():
        value = reader.fields[field].contents()
        require(math.isclose(value, config[key], rel_tol=0, abs_tol=1e-12),
                f"GGUF {field} differs from official source")
        observed[field] = value
    require(len(reader.fields["tokenizer.ggml.tokens"].data) == config["vocab_size"],
            "GGUF vocabulary size differs from official source")
    return observed


def compare_tokenizer(tokenizer, reader):
    tokens = reader.fields["tokenizer.ggml.tokens"].contents()
    merges = reader.fields["tokenizer.ggml.merges"].contents()
    token_types = reader.fields["tokenizer.ggml.token_type"].contents()
    expected = [None] * len(tokens)
    for token, token_id in tokenizer["model"]["vocab"].items():
        expected[token_id] = token
    for token in tokenizer["added_tokens"]:
        token_id = token["id"]
        require(expected[token_id] in (None, token["content"]), "official token ID conflicts")
        expected[token_id] = token["content"]
    known = sum(token is not None for token in expected)
    require(all(observed == token for observed, token in zip(tokens, expected)
                if token is not None), "GGUF token differs from official tokenizer")
    require(all(kind == 5 for kind, token in zip(token_types, expected) if token is None),
            "GGUF reserved token lacks placeholder type")
    require(len(merges) == len(tokenizer["model"]["merges"]), "GGUF merge count differs")
    require(all(observed == " ".join(pair) for observed, pair in
                zip(merges, tokenizer["model"]["merges"])), "GGUF merge differs")
    return {"matched_official_token_ids": known, "reserved_gguf_placeholders": len(tokens) - known,
            "matched_merges": len(merges)}


def generate():
    official, official_api = load_api("official_gguf")
    source, source_api = load_api("official_hf")
    unsloth, unsloth_api = load_api("bf16_unsloth")
    require(official["cardData"]["base_model"] == "Qwen/Qwen3-8B", "Qwen base_model differs")
    require(unsloth["cardData"]["base_model"] == "Qwen/Qwen3-8B", "BF16 base_model differs")
    require(source["sha"] == REVISIONS["official_hf"][1], "source revision differs")
    q4_path = ROOT / "models/Qwen3-8B-Q4_K_M.gguf"
    bf16_path = ROOT / "models/Qwen3-8B-BF16.gguf"
    q4 = published_artifact(official, q4_path, q4_path.name, TARGET_SHA256)
    bf16 = published_artifact(unsloth, bf16_path, bf16_path.name, ORACLE_SHA256)
    GGUFReader, gguf_identity = load_gguf_tools()
    q4_identity, bf16_identity = gguf_identity(q4_path), gguf_identity(bf16_path)
    require(q4_identity["architecture_sha256"] == bf16_identity["architecture_sha256"],
            "Q4 and BF16 architecture differ")
    require(q4_identity["tokenizer_sha256"] == bf16_identity["tokenizer_sha256"],
            "Q4 and BF16 core tokenizers differ")
    config = json.loads((SOURCE_DIR / "config.json").read_text())
    tokenizer = json.loads((SOURCE_DIR / "tokenizer.json").read_text())
    q4_reader = GGUFReader(q4_path)
    bf16_reader = GGUFReader(bf16_path)
    geometry = compare_geometry(config, q4_reader)
    require(compare_geometry(config, bf16_reader) == geometry, "BF16 source geometry differs")
    matched = compare_tokenizer(tokenizer, q4_reader)
    require(compare_tokenizer(tokenizer, bf16_reader) == matched, "BF16 source tokenizer differs")
    source_files = [source_file(source, name) for name in SOURCE_FILES]
    return {
        "schema_version": "leone.qwen3-8b-published-artifact.v1",
        "official_published_target": {**q4, "repository": REVISIONS["official_gguf"][0],
                                      "revision": REVISIONS["official_gguf"][1],
                                      "card_base_model": official["cardData"]["base_model"],
                                      "api_response": official_api, "gguf_identity": q4_identity},
        "official_source_reference": {"repository": REVISIONS["official_hf"][0],
                                      "revision": REVISIONS["official_hf"][1],
                                      "api_response": source_api, "metadata_files": source_files,
                                      "weight_shards": source_shards(source),
                                      "feature_geometry": geometry,
                                      "tokenizer_comparison": matched},
        "bf16_quality_oracle": {**bf16, "repository": REVISIONS["bf16_unsloth"][0],
                                "revision": REVISIONS["bf16_unsloth"][1],
                                "card_base_model": unsloth["cardData"]["base_model"],
                                "api_response": unsloth_api, "gguf_identity": bf16_identity},
        "method": {"gguf_parser_repository": "ggerganov/llama.cpp", "gguf_parser_commit": LLAMA_COMMIT,
                   "gguf_identity_source": "research/prefix_attention/common_oracle.py",
                   "source_metadata_verification": "Git blob SHA-1 or LFS SHA-256 and byte count",
                   "artifact_verification": "Local SHA-256 and byte count match publisher LFS object"},
        "limits": ["Qwen names Qwen/Qwen3-8B as the GGUF base model but does not publish the exact source revision or conversion command.",
                   "The official HF revision is a checked feature and tokenizer reference, not a claimed Q4 conversion input.",
                   "The five official HF weight shard hashes are publisher reported; the shards were not downloaded for this record.",
                   "The BF16 oracle comes from Unsloth. Its matching architecture and tokenizer do not prove equal weights."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Reject a record that differs from local and publisher evidence.")
    parser.add_argument("--fetch-metadata", action="store_true",
                        help="Fetch pinned official config and tokenizer files before verification.")
    args = parser.parse_args()
    if args.fetch_metadata:
        fetch_source_metadata()
    record = generate()
    output = json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.check:
        require(OUTPUT.read_text() == output, "published artifact record differs")
    else:
        OUTPUT.write_text(output)
    print(f"Qwen3-8B published Q4 {record['official_published_target']['sha256']}; source conversion unknown")


if __name__ == "__main__":
    main()
