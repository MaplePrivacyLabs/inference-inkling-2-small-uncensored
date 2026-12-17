"""Tests for the stdlib-only Tinfoil unified-diff patch applier (patches 0008 and 0012)."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import apply_tinfoil_patches  # noqa: E402

SAMPLE_DIFF = """diff --git a/vllm/sample.py b/vllm/sample.py
index 1111111..2222222 100644
--- a/vllm/sample.py
+++ b/vllm/sample.py
@@ -2,2 +2,3 @@ def hello():
     x = 1
-    return x
+    y = 2
+    return x + y
"""


class TinfoilPatchApplier(unittest.TestCase):
    def test_vendored_patches_parse_cleanly(self):
        expected_min_files = (
            ("0008-fail-one-request-on-unusable-multimodal-input.patch", 3),
            ("0012-encode-each-requests-media-in-a-batch-of-its-own.patch", 3),
            ("0107-upstream-60233-fix-sanitize-message-redos.patch", 1),
        )
        for name, min_files in expected_min_files:
            patch_path = ROOT / "patches" / name
            self.assertTrue(patch_path.is_file(), f"Missing vendored patch {name}")
            parsed = apply_tinfoil_patches.parse_unified_diff(patch_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(parsed), min_files)
            for rel_path, hunks in parsed:
                self.assertTrue(rel_path.startswith("vllm/"), rel_path)
                self.assertTrue(len(hunks) >= 1)

    def test_applies_exact_hunk_and_validates_syntax(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "vllm").mkdir()
            target = root / "vllm" / "sample.py"
            target.write_text("def hello():\n    x = 1\n    return x\n", encoding="utf-8")
            patch_file = root / "test.patch"
            patch_file.write_text(SAMPLE_DIFF, encoding="utf-8")

            written = apply_tinfoil_patches.apply_patch_file(root, patch_file)
            self.assertEqual(written, [target])
            self.assertEqual(
                target.read_text(encoding="utf-8"),
                "def hello():\n    x = 1\n    y = 2\n    return x + y\n",
            )

    def test_fails_loudly_on_context_drift(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "vllm").mkdir()
            target = root / "vllm" / "sample.py"
            target.write_text("def hello():\n    x = 999\n    return x\n", encoding="utf-8")
            patch_file = root / "test.patch"
            patch_file.write_text(SAMPLE_DIFF, encoding="utf-8")

            with self.assertRaises(ValueError):
                apply_tinfoil_patches.apply_patch_file(root, patch_file)

    def test_refuses_paths_outside_vllm(self):
        bad_diff = SAMPLE_DIFF.replace("b/vllm/sample.py", "b/etc/passwd")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            patch_file = root / "bad.patch"
            patch_file.write_text(bad_diff, encoding="utf-8")
            with self.assertRaises(ValueError):
                apply_tinfoil_patches.apply_patch_file(root, patch_file)


if __name__ == "__main__":
    unittest.main()
