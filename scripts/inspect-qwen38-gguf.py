#!/usr/bin/env python3
"""Inspect a bounded remote GGUF prefix with the pinned llama.cpp reader."""

import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.request import Request, urlopen


REPOSITORY = "ggml-org/Qwen3.8-27B-GGUF"
REVISION = "71bc7b627595dc8a91039addd9c791ae548d6747"
FILENAME = "Qwen3.8-27B-Q4_K_M.gguf"
READER_REVISION = "d7fa69b7de2186b16c1024572273130d631038d7"
MAX_PREFIX_BYTES = 16 * 1024 * 1024
MAX_API_BYTES = 1024 * 1024
ROOT = Path(__file__).resolve().parents[1]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_small(url, limit):
    with urlopen(Request(url, headers={"Accept-Encoding": "identity"}), timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("source response exceeds byte bound")
    return data


def validate_range(start, length, total):
    if not 0 < length <= MAX_PREFIX_BYTES or length >= total:
        raise ValueError("range length must stay below the file size and byte bound")
    if start < 0 or start + length > total:
        raise ValueError("range exceeds the declared file span")


def validate_range_response(response, expected, length):
    if response.status != 206 or response.headers.get("Content-Range") != expected:
        raise ValueError("server did not honor the exact bounded range")
    if response.headers.get("Content-Encoding", "identity") != "identity":
        raise ValueError("range response has an unexpected content encoding")
    if int(response.headers.get("Content-Length", length)) != length:
        raise ValueError("range response has an unexpected content length")


def read_range(url, length, total, opener=urlopen, *, start=0):
    validate_range(start, length, total)
    end = start + length - 1
    request = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with opener(request, timeout=30) as response:
        expected = f"bytes {start}-{end}/{total}"
        validate_range_response(response, expected, length)
        data = response.read(length + 1)
    if len(data) != length:
        raise ValueError("range response body length differs from its declared range")
    return data, {"range": request.headers["Range"], "content_range": expected,
                  "response_bytes": len(data), "sha256": sha256(data)}


def publisher_identity():
    url = f"https://huggingface.co/api/models/{REPOSITORY}/revision/{REVISION}?blobs=true"
    raw = read_small(url, MAX_API_BYTES)
    info = json.loads(raw)
    if info["sha"] != REVISION:
        raise ValueError("publisher returned a different repository revision")
    artifact = next(item for item in info["siblings"] if item["rfilename"] == FILENAME)
    if artifact["size"] != artifact["lfs"]["size"]:
        raise ValueError("publisher size fields disagree")
    return {
        "repository": REPOSITORY, "revision": REVISION, "filename": FILENAME,
        "url": f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{FILENAME}",
        "size_bytes": artifact["size"], "publisher_sha256": artifact["lfs"]["sha256"],
        "full_file_hash_status": "publisher_reported_not_locally_verified",
        "api_url": url, "api_response_sha256": sha256(raw),
    }


def load_reader():
    checkout = ROOT / "external/llama.cpp"
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != READER_REVISION:
        raise ValueError("llama.cpp reader revision differs from the inspection pin")
    package_identity = reader_package_identity(checkout)
    sys.path.insert(0, str(checkout / "gguf-py"))
    reader = importlib.import_module("gguf.gguf_reader")
    constants = importlib.import_module("gguf.constants")
    reader.GGUF_MAX_ARRAY_ELEMENTS = 1_000_000
    reader.GGUF_MAX_STRING_LENGTH = MAX_PREFIX_BYTES
    return reader, constants, {"repository": "https://github.com/ggml-org/llama.cpp",
                               "revision": revision, **package_identity}


def reader_package_identity(checkout):
    subprocess.run(["git", "-C", str(checkout), "diff", "HEAD", "--quiet", "--", "gguf-py"], check=True)
    listed = subprocess.check_output(["git", "-C", str(checkout), "ls-files", "--", "gguf-py"], text=True)
    tracked = {name for name in listed.splitlines() if name.endswith(".py")}
    present = {str(path.relative_to(checkout)) for path in (checkout / "gguf-py").rglob("*.py")}
    if tracked != present or len(tracked) > 512:
        raise ValueError("reader package has untracked, missing, or excess Python sources")
    sources = {name: bounded_source_hash(checkout / name) for name in sorted(tracked)}
    return {"source_count": len(sources),
            "source_manifest_sha256": sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()),
            "source_sha256": sources}


def bounded_source_hash(path):
    with path.open("rb") as source:
        data = source.read(MAX_API_BYTES + 1)
    if len(data) > MAX_API_BYTES:
        raise ValueError("reader source exceeds byte bound")
    return sha256(data)


def header_reader(reader_module):
    class HeaderReader(reader_module.GGUFReader):
        def _get(self, offset, dtype, count=1, override_order=None):
            size = int(reader_module.np.dtype(dtype).itemsize) * int(count)
            if offset < 0 or size < 0 or offset + size > self.data.nbytes:
                raise ValueError("GGUF header exceeds downloaded prefix")
            return super()._get(offset, dtype, count, override_order)

        def _build_tensors(self, start_offs, fields):
            if start_offs > self.data.nbytes:
                raise ValueError("aligned GGUF header exceeds downloaded prefix")
            self.tensor_fields = fields

    return HeaderReader


def metadata_record(field, data):
    size = sum(int(part.nbytes) for part in field.parts)
    result = {"types": [kind.name for kind in field.types], "offset": int(field.offset),
              "serialized_bytes": size, "serialized_sha256": sha256(data[field.offset:field.offset + size])}
    if field.types[0].name == "ARRAY":
        result["element_count"] = len(field.data)
        if len(field.data) <= 128:
            result["value"] = field.contents()
        return result
    value = field.contents()
    if isinstance(value, str) and (len(value) > 512 or re.search(r"/(home|Users)/|[A-Za-z]:\\", value)):
        result["utf8_bytes"] = len(value.encode("utf-8"))
        result["value_sha256"] = sha256(value.encode("utf-8"))
    else:
        result["value"] = value
    return result


def tensor_record(field, reader, constants, total):
    dimensions = [int(value) for value in field.parts[3]]
    kind = constants.GGMLQuantizationType(int(field.parts[4][0]))
    block, width = constants.GGML_QUANT_SIZES[kind]
    if not dimensions or any(value <= 0 for value in dimensions) or dimensions[0] % block:
        raise ValueError("tensor dimensions do not match the dtype block")
    elements = 1
    for dimension in dimensions:
        elements *= dimension
    size = elements // block * width
    offset = int(reader.data_offset) + int(field.parts[5][0])
    if offset % reader.alignment or offset + size > total:
        raise ValueError("tensor span exceeds the declared artifact or alignment")
    return {"name": field.name, "dimensions": dimensions, "dtype": kind.name,
            "elements": elements, "bytes": size, "file_offset": offset}


def tensor_records(reader, constants, total):
    result = [tensor_record(field, reader, constants, total) for field in reader.tensor_fields]
    if len({tensor["name"] for tensor in result}) != len(result):
        raise ValueError("duplicate tensor name")
    spans = sorted(result, key=lambda tensor: tensor["file_offset"])
    for previous, current in zip(spans, spans[1:]):
        if previous["file_offset"] + previous["bytes"] > current["file_offset"]:
            raise ValueError("tensor spans overlap")
    return result


def inspect_prefix(data, total, reader_module, constants):
    with tempfile.TemporaryDirectory(prefix="leone-gguf-header-") as directory:
        path = Path(directory) / "prefix.gguf"
        path.write_bytes(data)
        reader = header_reader(reader_module)(path)
        metadata = {name: metadata_record(field, data) for name, field in reader.fields.items()}
        tensors = tensor_records(reader, constants, total)
        offset = int(reader.data_offset)
        return {"header_bytes": offset, "header_sha256": sha256(data[:offset]),
                "alignment": int(reader.alignment), "metadata": metadata,
                "tensor_count": len(tensors), "tensor_dtype_counts": dict(sorted(Counter(t["dtype"] for t in tensors).items())),
                "tensor_bytes": sum(tensor["bytes"] for tensor in tensors), "tensors": tensors}


def source_binding():
    url = f"https://huggingface.co/{REPOSITORY}/raw/{REVISION}/.src_sha"
    data = read_small(url, 4096)
    bindings = dict(line.split("=", 1) for line in data.decode("ascii").splitlines())
    if any(re.fullmatch(r"[0-9a-f]{40}", value) is None for value in bindings.values()):
        raise ValueError("source model binding is not a pinned revision")
    sources = json.loads((ROOT / "research/model_configs/qwen3.8-import-contract.json").read_text())["sources"]
    expected = {label: sources[name]["url"].split("/raw/", 1)[1].split("/", 1)[0]
                for label, name in (("PRIMARY", "target_config"), ("DFLASH", "draft_config"))}
    if bindings != expected:
        raise ValueError("GGUF source revisions differ from the pinned import contract")
    return {"url": url, "sha256": sha256(data), "model_revisions": bindings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    reader, constants, reader_source = load_reader()
    artifact = publisher_identity()
    data, transfer = read_range(artifact["url"], MAX_PREFIX_BYTES, artifact["size_bytes"])
    manifest = {"schema": "leone.remote-gguf-header.v1", "artifact": artifact,
                "source_binding": source_binding(), "range_request": transfer,
                "inspection": {"script": "scripts/inspect-qwen38-gguf.py", "script_sha256": sha256(Path(__file__).read_bytes()),
                               "reader": reader_source, "tensor_payload_validation": "not_performed"},
                **inspect_prefix(data, artifact["size_bytes"], reader, constants)}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    print(json.dumps({"output": str(args.output), "header_bytes": manifest["header_bytes"],
                      "tensor_count": manifest["tensor_count"], "dtypes": manifest["tensor_dtype_counts"]}))


if __name__ == "__main__":
    main()
