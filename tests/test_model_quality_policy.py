"""Check the frozen model-quality policy and token artifact verification."""

import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/model-quality-tokens.py"
CONVERTER = ROOT / "external/llama.cpp/convert_hf_to_gguf.py"
SPEC = importlib.util.spec_from_file_location("model_quality_tokens", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ModelQualityPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = json.loads((ROOT / "research/model_quality/frozen-policy.json").read_text())
        self.long_policy = json.loads((ROOT / "research/model_quality/frozen-long-policy.json").read_text())

    def test_frozen_policy_matches_corpus_and_bounds(self):
        MODULE.validate_policy(self.policy)

    def test_changed_bound_is_rejected(self):
        self.policy["bounds"]["absolute_mean_kld_nats_max"] = 1.0
        with self.assertRaisesRegex(ValueError, "quality bounds differ"):
            MODULE.validate_policy(self.policy)

    def test_changed_corpus_digest_is_rejected(self):
        self.policy["corpus"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "quality corpus SHA-256 differs"):
            MODULE.validate_policy(self.policy)

    def test_frozen_long_policy_scores_only_final_256_rows(self):
        MODULE.validate_policy(self.long_policy, "long")

    def test_changed_long_row_range_is_rejected(self):
        self.long_policy["evaluation"]["scored_row_first"] = 7934
        with self.assertRaisesRegex(ValueError, "long quality first row differs"):
            MODULE.validate_policy(self.long_policy, "long")

    def test_bool_token_id_is_rejected(self):
        with mock.patch.object(MODULE.subprocess, "run") as run:
            run.return_value.stdout = b"[True]"
            with self.assertRaisesRegex(ValueError, "invalid token ID"):
                MODULE.tokenize(Path("llama-tokenize"), Path("model.gguf"), b"x")
            self.assertEqual(run.call_args.kwargs["timeout"], 120)

    def test_full_vocabulary_mapping_difference_is_rejected(self):
        base = {"keys": ["tokenizer.ggml.tokens"], "sha256": "a" * 64,
                "core_keys": ["tokenizer.ggml.tokens"], "core_sha256": "b" * 64,
                "vocab_size": 248320}
        changed = {**base, "core_sha256": "c" * 64}
        with mock.patch.object(MODULE, "tokenizer_metadata", side_effect=[base, changed]):
            with self.assertRaisesRegex(ValueError, "GGUF tokenizer metadata differ"):
                MODULE.matching_tokenizer_metadata(Path("oracle.gguf"), Path("subject.gguf"))

    def test_corpus_binding_checks_full_oracle_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            logits = Path(directory) / "oracle.f32"
            logits.write_bytes(b"\x00" * (2399 * 3 * 4))
            artifact = {"sha256": MODULE.digest(logits), "bytes": logits.stat().st_size, "encoding": "row-major-f32-le"}
            token = {"sha256": "a" * 64, "bytes": 9600, "count": 2400, "encoding": "u32le"}
            tokens = {"contract": "short", "oracle_model": {"sha256": "b" * 64}, "vocabulary": {"vocab_size": 3}, "tokens": token}
            source = {
                "schema_version": "leone.llama-oracle.v2",
                "engine": {"name": "llama.cpp", "git_commit": self.policy["tokenization"]["source_commit"]},
                "execution": {"device": "cpu"},
                "model": {"sha256": "b" * 64, "storage_type": "BF16", "vocab_size": 3},
                "input": {"tokens": dict(token), "window_tokens": 512, "stride_tokens": 511, "rows": 2399, "vocab_size": 3},
                "logits": artifact,
            }
            bound = MODULE.bound_oracle_record(source, tokens, self.policy, logits)
            self.assertEqual(bound["corpus"]["sha256"], self.policy["corpus"]["sha256"])
            self.assertNotIn("corpus", source)
            source["input"]["tokens"]["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "tokens differ"):
                MODULE.bound_oracle_record(source, tokens, self.policy, logits)
            source["input"]["tokens"]["sha256"] = token["sha256"]
            logits.write_bytes(b"short")
            with self.assertRaisesRegex(ValueError, "logits differ"):
                MODULE.bound_oracle_record(source, tokens, self.policy, logits)

    @unittest.skipUnless(
        CONVERTER.is_file(),
        "external/llama.cpp/convert_hf_to_gguf.py is absent: check out the commit in external/PINNED",
    )
    def test_derived_9b_manifest_rejects_changed_quantization_command(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            oracle_model = root / "Qwen3.5-9B-official-c2022362-BF16.gguf"
            subject_model = root / "Qwen3.5-9B-official-c2022362-Q4_K_M.gguf"
            oracle_model.write_bytes(b"bf16")
            subject_model.write_bytes(b"q4")
            oracle = self.policy["oracles"]["qwen3.5-9b"]
            subject = self.policy["subjects"]["qwen3.5-9b"]
            metadata_pin = json.loads(MODULE.NINE_B_METADATA_PIN.read_text())
            metadata_files = [{key: item[key] for key in ("name", "bytes", "sha256")} for item in metadata_pin["files"]]
            record = {
                "schema_version": "leone.qwen35-quality-artifacts.v1",
                "policy": {"path": "research/model_quality/frozen-policy.json", "sha256": MODULE.digest(MODULE.POLICIES["short"])},
                "source": {
                    "repository": oracle["source_repository"],
                    "revision": oracle["source_revision"],
                    "weight_shards": oracle["source_shards"],
                    "metadata_pin": {"path": str(MODULE.NINE_B_METADATA_PIN.relative_to(ROOT)), "sha256": MODULE.digest(MODULE.NINE_B_METADATA_PIN)},
                    "metadata_files": metadata_files,
                },
                "converter": {
                    "engine": "llama.cpp",
                    "source_commit": oracle["conversion_commit"],
                    "script_sha256": MODULE.digest(ROOT / "external/llama.cpp/convert_hf_to_gguf.py"),
                    "python_sha256": "f" * 64,
                    "dependency_versions": {
                        "python": "test", "torch": "test", "transformers": "test",
                        "safetensors": "test", "numpy": "test", "sentencepiece": "test",
                    },
                    "arguments": [
                        "target/quality-venv/bin/python", "external/llama.cpp/convert_hf_to_gguf.py",
                        "--outtype", "bf16", "--no-nextn", "--outfile",
                        "models/Qwen3.5-9B-official-c2022362-BF16.gguf.part",
                        "models/Qwen3.5-9B-official-c2022362",
                    ],
                },
                "oracle_model": {"name": oracle_model.name, "bytes": 4, "sha256": MODULE.digest(oracle_model), "storage_type": "BF16"},
                "quantizer": {
                    "engine": "llama.cpp",
                    "source_commit": subject["quantization_commit"],
                    "executable_sha256": "d" * 64,
                    "linked_libraries": [{"name": "libllama.so", "sha256": "e" * 64}],
                    "arguments": [
                        "external/llama.cpp/build-cpu/bin/llama-quantize",
                        "models/Qwen3.5-9B-official-c2022362-BF16.gguf",
                        "models/Qwen3.5-9B-official-c2022362-Q4_K_M.gguf.part", "Q4_K_M", "8",
                    ],
                    "importance_matrix": False,
                },
                "subject_model": {"name": subject_model.name, "bytes": 2, "sha256": MODULE.digest(subject_model), "storage_type": "Q4_K_M"},
            }
            manifest = root / "quality-artifacts.json"
            manifest.write_text(json.dumps(record))
            original_digest = MODULE.digest

            def tool_digest(path):
                if path == ROOT / "target/quality-venv/bin/python":
                    return "f" * 64
                if path == ROOT / "external/llama.cpp/build-cpu/bin/llama-quantize":
                    return "d" * 64
                return original_digest(path)

            with mock.patch.object(MODULE, "NINE_B_MANIFEST", manifest), mock.patch.object(MODULE, "NINE_B_TRACKED_MANIFEST", manifest), mock.patch.object(MODULE, "digest", side_effect=tool_digest), mock.patch.object(MODULE, "current_quantizer_libraries", return_value=[{"name": "libllama.so", "sha256": "e" * 64}]):
                MODULE.derived_model_record("qwen3.5-9b", self.policy, oracle_model, subject_model, MODULE.digest(oracle_model), MODULE.digest(subject_model))
                record["source"]["metadata_files"][3]["sha256"] = "0" * 64
                manifest.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "source metadata identities differ"):
                    MODULE.derived_model_record("qwen3.5-9b", self.policy, oracle_model, subject_model, MODULE.digest(oracle_model), MODULE.digest(subject_model))
                record["source"]["metadata_files"][3]["sha256"] = metadata_pin["files"][3]["sha256"]
                record["quantizer"]["arguments"].insert(-2, "--imatrix")
                manifest.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "quantization command differs"):
                    MODULE.derived_model_record("qwen3.5-9b", self.policy, oracle_model, subject_model, MODULE.digest(oracle_model), MODULE.digest(subject_model))

    def test_changed_token_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            token_file = output / "tokens.u32le"
            token_file.write_bytes(b"\x00" * 9600)
            record = {
                "schema_version": MODULE.SCHEMA,
                "contract": "short",
                "family": "qwen3.8-27b",
                "policy_sha256": MODULE.digest(MODULE.POLICIES["short"]),
                "corpus": self.policy["corpus"],
                "producer": {
                    "name": "llama-tokenize",
                    "source_commit": self.policy["tokenization"]["source_commit"],
                    "add_bos": False,
                    "parse_special": False,
                    "escape_processing": False,
                },
                "selection": self.policy["tokenization"]["selection"],
                "evaluation": MODULE.evaluation_record(self.policy, "short"),
                "tokens": {
                    "path": "tokens.u32le", "encoding": "u32le", "count": 2400,
                    "bytes": 9600, "sha256": "0" * 64,
                },
            }
            (output / "tokenization.json").write_text(json.dumps(record))
            args = argparse.Namespace(output_dir=output, contract="short", family=None)
            with self.assertRaisesRegex(ValueError, "token artifact SHA-256 differs"):
                MODULE.verify(args)


if __name__ == "__main__":
    unittest.main()
