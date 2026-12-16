"""Shared provenance and receipt publication helpers for prefix runners."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from common_oracle import case_digests

LEGACY_SOURCE_LAYOUT = "legacy"
SOURCE_LAYOUT = "runner_support_v1"


def public_command(command: list[str], roles: dict[str, str]) -> list[str]:
    """Replace private command paths with stable public roles."""
    public = []
    for argument in command:
        if argument in roles:
            public.append(roles[argument])
        elif Path(argument).is_absolute():
            raise ValueError("unmapped private command path")
        else:
            public.append(argument)
    return public


def publish_json(output: Path, value: object) -> None:
    """Publish one complete JSON file without replacing an existing file."""
    payload = json.dumps(value, indent=2) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    try:
        descriptor_to_close: int | None = descriptor
        with os.fdopen(descriptor, "w", encoding="utf-8") as temporary:
            descriptor_to_close = None
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.link(temporary_name, output)
    except FileExistsError as error:
        raise FileExistsError("refusing to replace existing receipt") from error
    finally:
        if descriptor_to_close is not None:
            os.close(descriptor_to_close)
        Path(temporary_name).unlink(missing_ok=True)


def validate_run_options(args: argparse.Namespace, manifest: dict) -> tuple[int, int]:
    """Return `(warmups, repetitions)` after checking the run options."""
    warmups = args.warmups if args.warmups is not None else manifest["warmup_runs"]
    repetitions = args.repetitions if args.repetitions is not None else manifest["measured_runs"]
    if warmups < 0 or repetitions <= 0:
        raise SystemExit("warmups must be nonnegative and repetitions must be positive")
    if args.phase == "evaluation" and args.criteria is None:
        raise SystemExit("evaluation requires --criteria")
    if args.criteria is not None and not args.criteria.exists():
        raise SystemExit(f"criteria file does not exist: {args.criteria}")
    return warmups, repetitions


def bind_common_case_digests(receipt: dict) -> None:
    """Check each backend input digest and replace the oracle digest with the common one."""
    for case in receipt["cases"]:
        expected_input, expected_oracle = case_digests(case["spec"])
        if case["input_digest"] != expected_input:
            raise SystemExit(f"{case['name']}: backend input digest differs from common oracle")
        case["backend_oracle_digest"] = case["oracle_digest"]
        case["oracle_digest"] = expected_oracle
