#!/usr/bin/env python3
"""Execute the pinned four-layer oracle with hidden width 32 and attention head width 256."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import generate_qwen35_model as base


BASE_CONFIGURATION = base.configuration
BASE_METADATA = base.model_metadata
PREFIX = "qwen35-head256-four-layer"


def configuration():
    cfg = BASE_CONFIGURATION()
    cfg.head_dim = 256
    cfg.rope_parameters = dict(cfg.rope_parameters, mrope_section=[12, 10, 10])
    return cfg


def model_metadata(writer, cfg):
    from gguf import TokenType

    BASE_METADATA(writer, cfg)
    # The base fixture fixes these two fields at rotary width 8.
    writer.add_rope_dimension_count(int(cfg.head_dim * cfg.rope_parameters["partial_rotary_factor"]))
    writer.add_rope_dimension_sections(cfg.rope_parameters["mrope_section"])
    writer.add_token_list([f"synthetic_{index}" for index in range(30)] +
                          ["<|endoftext|>", "<|im_end|>"])
    writer.add_token_types([TokenType.NORMAL] * 30 + [TokenType.CONTROL] * 2)
    writer.add_eos_token_id(31)


def copy_fixture(source, output, suffix):
    destination = output / f"{PREFIX}{suffix}"
    destination.write_bytes((source / f"qwen35-four-layer{suffix}").read_bytes())
    return base.checked_file(destination)


def write_outputs(source, args):
    args.output.mkdir(parents=True, exist_ok=True)
    fixtures = [copy_fixture(source, args.output, suffix)
                for suffix in (".gguf", "-gguf.hex", "-oracle.json")]
    manifest = json.loads((source / "qwen35-four-layer-manifest.json").read_text())
    manifest["scope"] = (
        "synthetic untrained four-layer text model; hidden width 32; attention head width 256; "
        "CPU FP32 upstream execution; exact Q8_0 matrix roundtrip"
    )
    manifest["scripts"][Path(__file__).name] = base.sha256(Path(__file__).read_bytes())
    manifest["fixtures"] = fixtures
    path = args.output / f"{PREFIX}-manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    if not args.keep_gguf:
        (args.output / f"{PREFIX}.gguf").unlink()
    print(json.dumps({"status": "executed", "fixtures": fixtures}))


def generate(args):
    # The base generator owns tensor initialization, upstream execution, and GGUF conversion.
    base.configuration = configuration
    base.model_metadata = model_metadata
    try:
        with TemporaryDirectory(prefix="leone-head256-oracle-") as temporary:
            source = Path(temporary)
            options = SimpleNamespace(source_cache=args.source_cache, output=source, keep_gguf=True)
            with contextlib.redirect_stdout(io.StringIO()):
                base.generate(options)
            write_outputs(source, args)
    finally:
        base.configuration = BASE_CONFIGURATION
        base.model_metadata = BASE_METADATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "fixtures")
    parser.add_argument("--keep-gguf", action="store_true")
    generate(parser.parse_args())


if __name__ == "__main__":
    main()
