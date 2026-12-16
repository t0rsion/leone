#!/usr/bin/env python3
"""Record a bounded safetensors header from a pinned Hugging Face revision."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen


MAX_API_BYTES = 1024 * 1024
MAX_HEADER_BYTES = 1024 * 1024


def sha256(data: bytes) -> str:
    """Return the SHA-256 digest of one byte string."""
    return hashlib.sha256(data).hexdigest()


def read_small(url: str, limit: int) -> bytes:
    """Read at most the byte bound from a remote source."""
    with urlopen(Request(url, headers={"Accept-Encoding": "identity"}), timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("source response exceeds byte bound")
    return data


def validate_range(start: int, count: int, total: int) -> None:
    """Reject any range outside the artifact or the header byte bound."""
    if start < 0 or count < 1 or count > MAX_HEADER_BYTES or start + count > total:
        raise ValueError("range exceeds the declared artifact or byte bound")


def validate_range_response(response, expected: str, count: int) -> None:
    """Reject a response that does not match the requested range."""
    if response.status != 206 or response.headers.get("Content-Range") != expected:
        raise ValueError("server did not honor the exact bounded range")
    if response.headers.get("Content-Encoding", "identity") != "identity":
        raise ValueError("range response has an unexpected content encoding")
    if int(response.headers.get("Content-Length", count)) != count:
        raise ValueError("range response has an unexpected content length")


def read_range(url: str, start: int, count: int, total: int, opener=urlopen) -> tuple[bytes, dict]:
    """Read an exact bounded HTTP range with a verified response span."""
    validate_range(start, count, total)
    end = start + count - 1
    expected = f"bytes {start}-{end}/{total}"
    request = Request(url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with opener(request, timeout=30) as response:
        validate_range_response(response, expected, count)
        data = response.read(count + 1)
    if len(data) != count:
        raise ValueError("range response body length differs from its declared range")
    return data, {"range": request.headers["Range"], "content_range": expected,
                  "response_bytes": len(data), "sha256": sha256(data)}


def validate_hub_identity(repository: str, revision: str, filename: str) -> None:
    """Accept one pinned repository and safetensors filename."""
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository) is None:
        raise ValueError("repository must be an owner/name pair")
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("revision must be a 40-digit commit hash")
    if re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors", filename) is None:
        raise ValueError("filename must name one safetensors file")


def publisher_artifact(info: dict, revision: str, filename: str) -> tuple[int, str]:
    """Check one file's size and LFS digest in a publisher response."""
    if info.get("sha") != revision:
        raise ValueError("publisher returned a different repository revision")
    matches = [item for item in info.get("siblings", []) if item.get("rfilename") == filename]
    if len(matches) != 1:
        raise ValueError("artifact name is absent or ambiguous")
    artifact = matches[0]
    lfs = artifact.get("lfs", {})
    size = artifact.get("size")
    if type(size) is not int or size < 16 or lfs.get("size") != size:
        raise ValueError("publisher size fields disagree")
    if re.fullmatch(r"[0-9a-f]{64}", lfs.get("sha256", "")) is None:
        raise ValueError("publisher LFS SHA-256 is missing")
    return size, lfs["sha256"]


def publisher_identity(repository: str, revision: str, filename: str) -> dict:
    """Pin a remote file to its declared LFS identity and repository revision."""
    validate_hub_identity(repository, revision, filename)
    api_url = f"https://huggingface.co/api/models/{repository}/revision/{revision}?blobs=true"
    api_response = read_small(api_url, MAX_API_BYTES)
    size, digest = publisher_artifact(json.loads(api_response), revision, filename)
    return {"repository": repository, "revision": revision, "filename": filename,
            "url": f"https://huggingface.co/{repository}/resolve/{revision}/{filename}",
            "size_bytes": size, "publisher_sha256": digest,
            "full_file_hash_status": "publisher_reported_not_locally_verified",
            "api_url": api_url, "api_response_sha256": sha256(api_response)}


def bf16_shape(name: str, entry: dict) -> tuple[list[int], int]:
    """Check a BF16 shape and return its element count."""
    if not isinstance(entry, dict) or entry.get("dtype") != "BF16":
        raise ValueError(f"{name} requires BF16 tensor metadata")
    shape = entry.get("shape")
    if not isinstance(shape, list) or not shape or any(type(dim) is not int or dim < 1 for dim in shape):
        raise ValueError(f"{name} has invalid dimensions")
    elements = 1
    for dimension in shape:
        elements *= dimension
    return shape, elements


def tensor_record(name: str, entry: dict, payload_bytes: int) -> dict:
    """Check one tensor's BF16 shape and payload span."""
    shape, elements = bf16_shape(name, entry)
    offsets = entry.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2 or any(type(offset) is not int for offset in offsets):
        raise ValueError(f"{name} has invalid data offsets")
    start, end = offsets
    if start < 0 or end - start != elements * 2 or end > payload_bytes:
        raise ValueError(f"{name} tensor span differs from its BF16 shape")
    return {"name": name, "dtype": "BF16", "shape": shape, "elements": elements,
            "bytes": end - start, "data_offsets": offsets}


def tensor_records(header: bytes, payload_bytes: int) -> list[dict]:
    """Validate BF16 tensor spans without reading payload bytes."""
    fields = json.loads(header)
    if not isinstance(fields, dict):
        raise ValueError("safetensors header must be a JSON object")
    tensors = [tensor_record(name, entry, payload_bytes) for name, entry in fields.items() if name != "__metadata__"]
    ordered = sorted(tensors, key=lambda item: item["data_offsets"][0])
    if not ordered or ordered[0]["data_offsets"][0] != 0:
        raise ValueError("tensor payload does not start at zero")
    for previous, current in zip(ordered, ordered[1:]):
        if previous["data_offsets"][1] != current["data_offsets"][0]:
            raise ValueError("tensor payload contains a gap or overlap")
    if ordered[-1]["data_offsets"][1] != payload_bytes:
        raise ValueError("tensor payload does not cover the declared artifact")
    return tensors


def inspect(artifact: dict, opener=urlopen) -> dict:
    """Read and validate the eight-byte length and bounded JSON header."""
    length_bytes, length_request = read_range(artifact["url"], 0, 8, artifact["size_bytes"], opener)
    header_length = int.from_bytes(length_bytes, "little")
    if header_length < 2 or header_length > MAX_HEADER_BYTES:
        raise ValueError("safetensors header length exceeds the byte bound")
    header, header_request = read_range(artifact["url"], 8, header_length, artifact["size_bytes"], opener)
    payload_bytes = artifact["size_bytes"] - 8 - header_length
    tensors = tensor_records(header, payload_bytes)
    return {"header_bytes": 8 + header_length, "header_sha256": sha256(length_bytes + header),
            "payload_bytes": payload_bytes, "tensor_count": len(tensors),
            "tensor_dtype_counts": dict(Counter(item["dtype"] for item in tensors)),
            "tensors": tensors, "range_requests": [length_request, header_request]}


def main() -> None:
    """Write one new header manifest with source and inspection hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--filename", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifact = publisher_identity(args.repository, args.revision, args.filename)
    manifest = {"schema": "leone.remote-safetensors-header.v1", "artifact": artifact,
                "inspection": {"script": "scripts/inspect-safetensors-header.py",
                               "script_sha256": sha256(Path(__file__).read_bytes()),
                               "tensor_payload_validation": "not_performed"}, **inspect(artifact)}
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")
    print(json.dumps({"output": str(args.output), "tensor_count": manifest["tensor_count"],
                      "header_bytes": manifest["header_bytes"]}))


if __name__ == "__main__":
    main()
