#!/usr/bin/env python3
"""Record a verified local GGUF header with the pinned llama.cpp reader."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INSPECTOR = ROOT / "scripts/inspect-qwen38-gguf.py"


def digest_file(path: Path) -> str:
    """Hash the complete artifact before recording its tensor layout."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def repository_path(path: Path) -> str:
    """Reject paths outside the repository before writing a public record."""
    return path.resolve().relative_to(ROOT).as_posix()


def load_inspector():
    """Load the pinned bounded-prefix reader without its remote entry point."""
    spec = importlib.util.spec_from_file_location("pinned_gguf_inspector", INSPECTOR)
    if spec is None or spec.loader is None:
        raise ValueError("pinned GGUF inspector is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def artifact_identity(model: Path, manifest: Path) -> dict:
    """Bind the local artifact to the official-source conversion manifest."""
    raw = manifest.read_bytes()
    source = json.loads(raw)
    subject = source["subject_model"]
    size = model.stat().st_size
    if model.name != subject["name"] or size != subject["bytes"]:
        raise ValueError("local GGUF name or size differs from conversion manifest")
    digest = digest_file(model)
    if digest != subject["sha256"]:
        raise ValueError("local GGUF hash differs from conversion manifest")
    return {"path": repository_path(model), "size_bytes": size, "sha256": digest,
            "conversion_manifest_path": repository_path(manifest),
            "conversion_manifest_sha256": hashlib.sha256(raw).hexdigest()}


def inspect(model: Path, manifest: Path) -> dict:
    """Parse only the file prefix after checking the full model identity."""
    artifact = artifact_identity(model, manifest)
    inspector = load_inspector()
    reader, constants, reader_source = inspector.load_reader()
    with model.open("rb") as source:
        prefix = source.read(inspector.MAX_PREFIX_BYTES)
    layout = inspector.inspect_prefix(prefix, artifact["size_bytes"], reader, constants)
    return {"schema_version": "leone.local-gguf-header.v1", "classification": "file_header_inspection",
            "artifact": artifact, "reader": reader_source,
            "inspection": {"script_path": repository_path(Path(__file__)),
                           "script_sha256": digest_file(Path(__file__)),
                           "bounded_reader_path": repository_path(INSPECTOR),
                           "bounded_reader_sha256": digest_file(INSPECTOR),
                           "prefix_bytes_read": len(prefix),
                           "tensor_payload_validation": "not_performed"}, **layout}


def main() -> None:
    """Write one generated header manifest without replacing an earlier result."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--conversion-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    result = inspect(args.model, args.conversion_manifest)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, ensure_ascii=False, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
