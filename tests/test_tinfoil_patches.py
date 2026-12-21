"""Tests for the stdlib-only unified-diff patch applier and 19-patch Inkling-2 bundle."""

from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATCHES_DIR = ROOT / "patches"
sys.path.insert(0, str(ROOT / "scripts"))

import apply_tinfoil_patches  # noqa: E402

ACTIVE_VLLM_PATCHES = (
    "0008-fail-one-request-on-unusable-multimodal-input.patch",
    "0011-clear-every-newly-allocated-cache-block.patch",
    "0012-encode-each-requests-media-in-a-batch-of-its-own.patch",
    "0013-share-the-tokenizer-pool-when-it-is-deep-copied.patch",
    "0014-wait-for-a-graph-captures-stream-before-it-ends.patch",
    "0015-bound-the-time-a-requests-grammar-may-take.patch",
    "0017-time-speculative-steps-with-events-that-stay-timeable.patch",
    "0021-fail-a-start-that-must-find-its-kernel-choices.patch",
    "0052-inkling2-warm-up-the-attention-kernels-requests-use.patch",
    "0063-keep-the-type-of-a-tool-argument-its-schema-admits.patch",
    "0067-follow-a-reference-to-the-schema-of-a-nested-tool-argument.patch",
    "0101-upstream-69945-fix-cuda-fallback-under-cc.patch",
    "0107-upstream-60233-fix-sanitize-message-redos.patch",
    "0108-upstream-69078-validate-image-file-sizes-before-loading.patch",
    "0109-upstream-69846-harden-decoded-image-size-checks.patch",
    "0110-upstream-70473-inkling-short-conv-prefix-cache-determinism.patch",
    "0111-upstream-73751-scan-json-wrapped-tool-args-incrementally.patch",
)

ACTIVE_FLASHINFER_PATCHES = (
    "flashinfer/0007-flashinfer-globaltimer-include.patch",
    "flashinfer/0016-keep-the-profiling-graph-pool-in-use-during-a-tuning-pass.patch",
)


class TinfoilPatchBundleTests(unittest.TestCase):
    def test_vendored_sha256sums_match_all_20_files(self):
        sums_path = PATCHES_DIR / "SHA256SUMS"
        self.assertTrue(sums_path.is_file())
        entries = 0
        for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            expected_hash, rel = line.split(None, 1)
            target = PATCHES_DIR / rel
            self.assertTrue(target.is_file(), f"Missing file listed in SHA256SUMS: {rel}")
            actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertEqual(actual_hash, expected_hash, f"Checksum mismatch for {rel}")
            entries += 1
        self.assertEqual(entries, 20)

    def test_all_19_vendored_patches_parse_cleanly(self):
        for rel in ACTIVE_VLLM_PATCHES:
            with self.subTest(patch=rel):
                parsed = apply_tinfoil_patches.parse_unified_diff(
                    (PATCHES_DIR / rel).read_text(encoding="utf-8")
                )
                self.assertTrue(len(parsed) >= 1)
                for diff in parsed:
                    self.assertTrue(diff.rel_path.startswith("vllm/"), diff.rel_path)

        for rel in ACTIVE_FLASHINFER_PATCHES:
            with self.subTest(patch=rel):
                parsed = apply_tinfoil_patches.parse_unified_diff(
                    (PATCHES_DIR / rel).read_text(encoding="utf-8")
                )
                self.assertTrue(len(parsed) >= 1)
                for diff in parsed:
                    self.assertTrue(diff.rel_path.startswith("flashinfer/"), diff.rel_path)

    def test_all_17_vllm_patches_apply_zero_fuzz_and_scan_linear_if_v035_present(self):
        vllm_git = Path(
            "/Users/anthony/.gemini/antigravity-cli/brain/"
            "e5b8a92f-1117-40ff-ad2f-2068db3f9bb5/scratch/vllm-researcher/vllm-v035-test"
        )
        if not (vllm_git / ".git").exists():
            self.skipTest("Local vLLM v0.35.0 git reference checkout not present")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            archive = subprocess.run(
                [
                    "git",
                    "-C",
                    str(vllm_git),
                    "archive",
                    "4cc0dd4cb95e7cbe783e2532778520cfda95b914",
                    "vllm",
                ],
                capture_output=True,
                check=True,
            )
            subprocess.run(["tar", "-x", "-C", str(root)], input=archive.stdout, check=True)
            for rel in ACTIVE_VLLM_PATCHES:
                with self.subTest(patch=rel):
                    written = apply_tinfoil_patches.apply_patch_file(root, PATCHES_DIR / rel)
                    self.assertTrue(len(written) >= 1)

            # Behavioral check on patch 0111 (JsonMemberScan incremental linear time).
            utils_code = (root / "vllm/parser/utils.py").read_text(encoding="utf-8")
            tree = ast.parse(utils_code)
            selected = [
                node
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                and node.name in ("json_member_value_extender", "_open_value_extender", "JsonMemberScan")
            ]
            ns = {"_JSON_WS": " \t\r\n", "ArgValueExtender": object}
            exec(compile(ast.Module(body=selected, type_ignores=[]), "utils.py", "exec"), ns)
            payload = '{"name":"write_file","args":{"content":"' + ("x" * 20_000) + '","path":"/tmp/a"}}'
            t0 = time.perf_counter()
            scan = ns["JsonMemberScan"]("args")
            for ch in payload:
                scan.feed(ch)
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 0.25, f"JsonMemberScan took {elapsed * 1000:.1f}ms")
            self.assertEqual(
                scan.span(payload),
                '{"content":"' + ("x" * 20_000) + '","path":"/tmp/a"}',
            )
            self.assertEqual(scan.last_key, "path")


if __name__ == "__main__":
    unittest.main()
