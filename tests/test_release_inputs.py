"""Tests for Inkling-2-Small-Uncensored CC config invariants and release inputs."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import check_config  # noqa: E402

SAMPLE_HASH = "a" * 64
SAMPLE_MPK = f"{SAMPLE_HASH}_393700000000_12345678-1234-5678-1234-567812345678"
PINNED_IMAGE_LINE = (
    f'  image: "{check_config.IMAGE}@sha256:{"b" * 64}" # v0.1.0\n'
)


def materialize(config_text: str, *, pin_image: bool = False) -> str:
    text = config_text.replace(check_config.TARGET_MPK_PLACEHOLDER, SAMPLE_MPK).replace(
        check_config.TARGET_HASH_PLACEHOLDER, SAMPLE_HASH
    )
    if pin_image:
        text = text.replace(check_config.IMAGE_TEMPLATE_LINE, PINNED_IMAGE_LINE)
    return text


class ReleaseInputs(unittest.TestCase):
    def test_all_committed_configs_pass_strict_and_pinned_modes(self):
        configs = [
            (ROOT / "tinfoil-config.yml", "arm-d1"),
            (ROOT / "configs" / "arm-a-stock.yml", "arm-a"),
            (ROOT / "configs" / "arm-b1-dspark-k5.yml", "arm-b1"),
            (ROOT / "configs" / "arm-b2-block-rej.yml", "arm-b2"),
            (ROOT / "configs" / "arm-b3-dspark-k4.yml", "arm-b3"),
            (ROOT / "configs" / "arm-b4-dspark-k7.yml", "arm-b4"),
            (ROOT / "configs" / "arm-b5-dynamic-sd.yml", "arm-b5"),
            (ROOT / "configs" / "arm-b6-seqs256-block.yml", "arm-b6"),
            (ROOT / "configs" / "arm-b7-dynsd-seqs384-block.yml", "arm-b7"),
            (ROOT / "configs" / "arm-c1-1m-bf16.yml", "arm-c1"),
            (ROOT / "configs" / "arm-c2-1m-seqs512-dynsd.yml", "arm-c2"),
            (ROOT / "configs" / "arm-c3-1m-greedy-block.yml", "arm-c3"),
            (ROOT / "configs" / "arm-c4-1m-dynsd384-tuned.yml", "arm-c4"),
            (ROOT / "configs" / "arm-d1-kv-offload-256g.yml", "arm-d1"),
        ]
        for path, variant in configs:
            with self.subTest(config=path.name, variant=variant):
                self.assertEqual(check_config.detect_variant(path), variant)
                raw = path.read_text(encoding="utf-8")
                self.assertNotIn(check_config.PLACEHOLDER_PREFIX, raw)
                check_config.check(raw, allow_placeholders=False, variant=variant)
                check_config.check(
                    materialize(raw, pin_image=True),
                    require_pinned_image=True,
                    variant=variant,
                )

    def test_rejects_flashinfer_allreduce_cc_landmine(self):
        raw = materialize((ROOT / "configs" / "arm-b1-dspark-k5.yml").read_text(encoding="utf-8"))
        broken = raw.replace(
            "VLLM_ALLREDUCE_USE_FLASHINFER: '0'",
            "VLLM_ALLREDUCE_USE_FLASHINFER: '1'",
        )
        with self.assertRaises(ValueError):
            check_config.check(broken, variant="arm-b1")

    def test_rejects_fp8_kv_cache_dtype_sm103_landmine(self):
        raw = materialize((ROOT / "configs" / "arm-b1-dspark-k5.yml").read_text(encoding="utf-8"))
        broken = raw.replace(
            "  - --port\n",
            "  - --kv-cache-dtype\n  - fp8\n  - --port\n",
        )
        with self.assertRaises(ValueError):
            check_config.check(broken, variant="arm-b1")

    def test_rejects_adaptive_verification_true(self):
        raw = materialize((ROOT / "configs" / "arm-b1-dspark-k5.yml").read_text(encoding="utf-8"))
        broken = raw.replace(
            '"enable_adaptive_verification":false',
            '"enable_adaptive_verification":true',
        )
        with self.assertRaises(ValueError):
            check_config.check(broken, variant="arm-b1")

    def test_rejects_explicit_shm_size(self):
        raw = materialize((ROOT / "configs" / "arm-b1-dspark-k5.yml").read_text(encoding="utf-8"))
        broken = raw.replace("  read_only: true\n", "  read_only: true\n  shm_size: 384g\n")
        with self.assertRaises(ValueError):
            check_config.check(broken, variant="arm-b1")

    def test_rejects_read_only_false_and_shim_authenticated_true(self):
        raw = materialize((ROOT / "configs" / "arm-b1-dspark-k5.yml").read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            check_config.check(raw.replace("read_only: true", "read_only: false"), variant="arm-b1")
        with self.assertRaises(ValueError):
            check_config.check(
                raw.replace("authenticated: false", "authenticated: true"), variant="arm-b1"
            )

    def test_rejects_missing_metrics_middleware_or_exposed_tokenize(self):
        raw = materialize((ROOT / "configs" / "arm-b1-dspark-k5.yml").read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            check_config.check(
                raw.replace("maple_metrics_auth.MetricsAuthMiddleware", "other.Middleware"),
                variant="arm-b1",
            )
        with self.assertRaises(ValueError):
            check_config.check(raw + "  - /tokenize\n", variant="arm-b1")

    def test_dockerfile_pins_exact_upstream_and_sidecar_digests_and_patches(self):
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn(f"ARG VLLM_BASE_IMAGE={check_config.UPSTREAM_VLLM_IMAGE}", dockerfile)
        self.assertIn(f"ARG SIDECAR_IMAGE={check_config.SIDECAR_IMAGE}", dockerfile)
        self.assertIn("install_metrics_auth.py", dockerfile)
        self.assertIn("patch_kv_cache_zeroing.py", dockerfile)
        self.assertIn("0008-fail-one-request-on-unusable-multimodal-input.patch", dockerfile)
        self.assertIn("0012-encode-each-requests-media-in-a-batch-of-its-own.patch", dockerfile)
        self.assertIn("0042-finish-a-cache-transfer-whose-time-cannot-be-read.patch", dockerfile)
        self.assertIn("PYTHONNOUSERSITE=1", dockerfile)


if __name__ == "__main__":
    unittest.main()
