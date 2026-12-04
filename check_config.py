"""Validate Maple's Inkling-2-Small-Uncensored (Ben v4) Tinfoil configuration and CC invariants.

Uses only the Python standard library so CI and release workflows run without
installing third-party packages.

Two placeholder modes:
- Default (strict / release mode): rejects any Modelwrap placeholders. Used by
  `tinfoil-release.yml` and `tinfoil-release-publish.yml` so no un-packed
  configuration can ever be released or measured.
- `--allow-placeholders`: permits the explicit `REPLACE_AFTER_MODELWRAP_*`
  host-generated `.mpk` placeholders during pre-Modelwrap development/CI, while
  still enforcing every confidential-compute, auth, airgap, and CLI invariant.
"""

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

IMAGE = "ghcr.io/mapleprivacylabs/inference-inkling-2-small-uncensored"
UPSTREAM_VLLM_IMAGE = (
    "vllm/vllm-openai:nightly-3d7020db2ea8e435eee38150c48bb758d9e34749"
    "@sha256:a57f7e1d94c31e332f8845d5cd4387606521d4bdec7ae7a15c1636c8d6d65078"
)
SIDECAR_IMAGE = (
    "ghcr.io/tinfoilsh/inference-sidecar"
    "@sha256:65ce23d6560c46a1e8614ede187fcbf9798b267aa33878905b4872404787f47d"
)

IMAGE_TEMPLATE_LINE = (
    f'  image: "{IMAGE}:build-required" '
    "# source template; the release workflow pins the built digest\n"
)
IMAGE_PINNED_LINE = (
    rf'  image: "{re.escape(IMAGE)}@sha256:[0-9a-f]{{64}}" '
    r"# v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\n"
)

TARGET_REPO = (
    "benthecarman/Inkling-2-Small-uncensored@71d34fecf8627cb6bb747574141aebb3141933fb"
)

PLACEHOLDER_PREFIX = "REPLACE_AFTER_MODELWRAP_"
TARGET_MPK_PLACEHOLDER = "REPLACE_AFTER_MODELWRAP_INKLING_2_SMALL_UNCENSORED_HASH_BYTES_UUID"
TARGET_HASH_PLACEHOLDER = "REPLACE_AFTER_MODELWRAP_INKLING_2_SMALL_UNCENSORED_HASH"

MPK_RE = re.compile(
    r"^(?P<hash>[0-9a-f]{64})_(?P<bytes>[1-9][0-9]*)_"
    r"(?P<uuid>[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$"
)

ALLOWED_TOP_LEVEL_KEYS = {
    "cvm-version",
    "cpus",
    "memory",
    "gpus",
    "models",
    "containers",
    "shim",
}

# `shm_size` is intentionally forbidden here: cvmimage automatically sizes /dev/shm
# to 50% of CVM RAM (384 GiB) when omitted, and an explicit value pins unnecessary risk.
FORBIDDEN_CONTAINER_KEYS = {
    "cvm_admin",
    "privileged",
    "cap_drop",
    "security_opt",
    "pid",
    "devices",
    "networks",
    "ports",
    "shm_size",
}

ALLOWED_CONTAINER_KEYS = {
    "name",
    "image",
    "runtime",
    "read_only",
    "gpus",
    "restart",
    "secrets",
    "env",
    "command",
    "tmpfs",
    "healthcheck",
}

# Note: VLLM_ALLREDUCE_USE_FLASHINFER MUST be '0' on Inkling-2-Small B300 CC!
# Setting it to '1' triggers AssertionError in vllm/models/inkling2/dspark.py:90
# on trtllm backend and NVLS faults on mnnvl backend.
REQUIRED_ENV = {
    "VLLM_CONFIDENTIAL_COMPUTE": "1",
    "VLLM_DISABLE_UVA": "1",
    "NCCL_NVLS_ENABLE": "0",
    "VLLM_ALLREDUCE_USE_SYMM_MEM": "0",
    "VLLM_USE_NCCL_SYMM_MEM": "0",
    "VLLM_ALLREDUCE_USE_FLASHINFER": "0",
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC": "0",
    "VLLM_ENABLE_GEMM_RS": "0",
    "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
    "VLLM_USE_RUST_FRONTEND": "0",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
    "PYTORCH_ALLOC_CONF": "expandable_segments:False",
    "HF_HUB_OFFLINE": "1",
    "FLASHINFER_NO_DOWNLOAD": "1",
    "VLLM_MAX_IMAGE_PIXELS": "13107200",
    "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES": "209715200",
    "VLLM_CACHE_ROOT": "/root/.cache/vllm",
    "TRITON_CACHE_DIR": "/root/.cache/triton",
    "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/inductor",
    "TORCH_EXTENSIONS_DIR": "/root/.cache/torch-extensions",
    "FLASHINFER_WORKSPACE_BASE": "/root/.cache/flashinfer",
    "NUMBA_CACHE_DIR": "/root/.cache/numba",
    "DG_JIT_CACHE_DIR": "/root/.cache/deep_gemm",
}

EXPECTED_PUBLIC_PATHS = [
    "/v1/chat/completions",
    "/v1/models",
    "/v1/responses",
    "/health",
    "/metrics",
]

# Explicit Inkling-2-Small B300 CC landmines:
# - --kv-cache-dtype: fp8 raises ValueError in inkling2/attention.py:298 on SM103;
#   lossless BF16 KV fits 24.4x full-512K or 12.3x full-1M sessions.
# - --moe-backend / --mm-encoder-tp-mode: no-ops on Inkling-2 B300 that mask intent.
# - --trust-remote-code / --quantization / --enable-flashinfer-autotune: forbidden.
FORBIDDEN_CLI_FLAGS = {
    "--trust-remote-code",
    "--quantization",
    "--enable-flashinfer-autotune",
    "--kv-cache-dtype",
    "--moe-backend",
    "--mm-encoder-tp-mode",
}

ALLOWED_CVM_VERSIONS = {"0.14.17", "0.15.6"}

VALID_VARIANTS = (
    "arm-a",
    "arm-b1",
    "arm-b2",
    "arm-b3",
    "arm-b4",
    "arm-b5",
    "arm-b6",
    "arm-b7",
    "arm-c1",
    "arm-c2",
    "arm-c3",
    "arm-c4",
    "arm-d1",
)

VARIANT_SPECS = {
    "arm-a": {
        "max_model_len": "524288",
        "max_num_seqs": "64",
        "max_num_batched_tokens": "8192",
        "gpu_memory_utilization": "0.90",
        "dspark": None,
        "batch_sharded_sampling": False,
    },
    "arm-b1": {
        "max_model_len": "524288",
        "max_num_seqs": "128",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.92",
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 5,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "standard",
            "enable_adaptive_verification": False,
        },
        "batch_sharded_sampling": True,
    },
    "arm-b2": {
        "max_model_len": "524288",
        "max_num_seqs": "128",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.92",
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
        },
        "batch_sharded_sampling": True,
    },
    "arm-b3": {
        "max_model_len": "524288",
        "max_num_seqs": "128",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.92",
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 4,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "standard",
            "enable_adaptive_verification": False,
        },
        "batch_sharded_sampling": True,
    },
    "arm-b4": {
        "max_model_len": "524288",
        "max_num_seqs": "128",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.92",
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "standard",
            "enable_adaptive_verification": False,
        },
        "batch_sharded_sampling": True,
    },
    "arm-b5": {
        "max_model_len": "524288",
        "max_num_seqs": "256",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.92",
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "num_speculative_tokens_per_batch_size": [[1, 64, 7], [65, 160, 5], [161, 256, 3]],
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
        },
        "batch_sharded_sampling": True,
    },
    "arm-b6": {
        "max_model_len": "524288",
        "max_num_seqs": "256",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.92",
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
        },
        "batch_sharded_sampling": True,
    },
    "arm-b7": {
        "max_model_len": "524288",
        "max_num_seqs": "384",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.92",
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "num_speculative_tokens_per_batch_size": [[1, 48, 7], [49, 128, 5], [129, 256, 3], [257, 384, 2]],
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
        },
        "batch_sharded_sampling": True,
    },
    "arm-c1": {
        "max_model_len": "1048576",
        "max_num_seqs": "384",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.94",
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "num_speculative_tokens_per_batch_size": [[1, 48, 7], [49, 128, 5], [129, 256, 3], [257, 384, 2]],
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
        },
        "batch_sharded_sampling": True,
    },
    "arm-c2": {
        "max_model_len": "1048576",
        "max_num_seqs": "512",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.94",
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "num_speculative_tokens_per_batch_size": [[1, 48, 7], [49, 128, 5], [129, 256, 3], [257, 384, 2], [385, 512, 1]],
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
        },
        "batch_sharded_sampling": True,
    },
    "arm-c3": {
        "max_model_len": "1048576",
        "max_num_seqs": "384",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.94",
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "num_speculative_tokens_per_batch_size": [[1, 48, 7], [49, 128, 5], [129, 256, 3], [257, 384, 2]],
            "draft_sample_method": "greedy",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
        },
        "batch_sharded_sampling": True,
    },
    "arm-c4": {
        "max_model_len": "1048576",
        "max_num_seqs": "384",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.94",
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "num_speculative_tokens_per_batch_size": [[1, 32, 7], [33, 96, 5], [97, 192, 3], [193, 384, 2]],
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
        },
        "batch_sharded_sampling": True,
    },
    "arm-d1": {
        "max_model_len": "1048576",
        "max_num_seqs": "384",
        "max_num_batched_tokens": "16384",
        "gpu_memory_utilization": "0.94",
        "dspark": {
            "method": "dspark",
            "num_speculative_tokens": 7,
            "num_speculative_tokens_per_batch_size": [[1, 48, 7], [49, 128, 5], [129, 256, 3], [257, 384, 2]],
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
        },
        "batch_sharded_sampling": True,
        "kv_offloading_size": "256",
        "kv_cache_metrics": True,
    },
}


def _strip_comment(line: str) -> str:
    """Strip an unquoted `# ...` comment from a YAML line."""
    in_single = False
    in_double = False
    for index, char in enumerate(line):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == "#" and not in_single and not in_double:
            if index == 0 or line[index - 1].isspace():
                return line[:index].rstrip()
    return line.rstrip()


def _parse_scalar(raw: str):
    """Parse a scalar YAML value used in tinfoil-config.yml."""
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        return raw[1:-1].replace("''", "'")
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        return json.loads(raw)
    if raw == "true":
        return True
    if raw == "false":
        return False
    if re.fullmatch(r"-?[0-9]+", raw):
        return int(raw)
    return raw


def _split_kv(text: str) -> tuple[str, str]:
    """Split `key: value` outside quotes."""
    in_single = False
    in_double = False
    for index, char in enumerate(text):
        if char == "'" and not in_double:
            in_single = not in_single
        elif char == '"' and not in_single:
            in_double = not in_double
        elif char == ":" and not in_single and not in_double:
            if index + 1 == len(text) or text[index + 1].isspace():
                return text[:index].strip(), text[index + 1 :].strip()
    raise ValueError(f"Invalid YAML mapping entry: {text!r}")


def _parse_yaml_subset(text: str) -> dict:
    """Parse the YAML subset used by Tinfoil configs without third-party deps."""
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        if "\t" in cleaned[:indent]:
            raise ValueError(f"Tab indentation is not allowed in YAML: {raw_line!r}")
        lines.append((indent, cleaned.lstrip(" ")))

    def parse_block(index: int, expected_indent: int):
        if index >= len(lines):
            raise ValueError("Unexpected end of YAML document")
        indent, content = lines[index]
        if indent != expected_indent:
            raise ValueError(f"Unexpected indentation at {content!r}")
        if content.startswith("- ") or content == "-":
            return parse_list(index, expected_indent)
        return parse_map(index, expected_indent)

    def parse_list(index: int, list_indent: int):
        items = []
        while index < len(lines):
            indent, content = lines[index]
            if indent < list_indent:
                break
            if indent > list_indent or not (content.startswith("- ") or content == "-"):
                break
            rest = content[2:].strip() if content.startswith("- ") else ""
            index += 1
            if not rest:
                if index >= len(lines) or lines[index][0] <= list_indent:
                    items.append(None)
                else:
                    value, index = parse_block(index, lines[index][0])
                    items.append(value)
                continue

            if not rest.startswith(("'", '"')) and (": " in rest or rest.endswith(":")):
                item_indent = list_indent + 2
                key, raw_val = _split_kv(rest)
                mapping = {}
                if raw_val:
                    mapping[key] = _parse_scalar(raw_val)
                elif index < len(lines) and lines[index][0] > item_indent:
                    mapping[key], index = parse_block(index, lines[index][0])
                else:
                    mapping[key] = None
                while index < len(lines) and lines[index][0] == item_indent:
                    sub_content = lines[index][1]
                    if sub_content.startswith("- "):
                        break
                    sub_key, sub_raw = _split_kv(sub_content)
                    index += 1
                    if sub_raw:
                        mapping[sub_key] = _parse_scalar(sub_raw)
                    elif index < len(lines) and lines[index][0] > item_indent:
                        mapping[sub_key], index = parse_block(index, lines[index][0])
                    elif (
                        index < len(lines)
                        and lines[index][0] == item_indent
                        and lines[index][1].startswith("- ")
                    ):
                        mapping[sub_key], index = parse_list(index, item_indent)
                    else:
                        mapping[sub_key] = None
                items.append(mapping)
            else:
                items.append(_parse_scalar(rest))
        return items, index

    def parse_map(index: int, map_indent: int):
        mapping = {}
        while index < len(lines):
            indent, content = lines[index]
            if indent < map_indent:
                break
            if indent > map_indent:
                raise ValueError(f"Unexpected indentation at {content!r}")
            if content.startswith("- "):
                break
            key, raw_val = _split_kv(content)
            if key in mapping:
                raise ValueError(f"Duplicate YAML key {key!r}")
            index += 1
            if raw_val:
                mapping[key] = _parse_scalar(raw_val)
            elif index < len(lines) and lines[index][0] > map_indent:
                mapping[key], index = parse_block(index, lines[index][0])
            elif (
                index < len(lines)
                and lines[index][0] == map_indent
                and lines[index][1].startswith("- ")
            ):
                mapping[key], index = parse_list(index, map_indent)
            else:
                mapping[key] = None
        return mapping, index

    if not lines:
        raise ValueError("Empty YAML configuration")
    doc, consumed = parse_map(0, lines[0][0])
    if consumed != len(lines):
        raise ValueError(f"Trailing YAML content near {lines[consumed][1]!r}")
    return doc


def _parse_command_flags(command: list[str]) -> tuple[dict[str, list[str]], set[str]]:
    """Parse `--flag [value]` entries from vLLM's argv list."""
    values: dict[str, list[str]] = {}
    booleans: set[str] = set()
    index = 0
    while index < len(command):
        token = command[index]
        if not isinstance(token, str) or not token.startswith("--"):
            raise ValueError(f"Unexpected positional command argument: {token!r}")
        if index + 1 < len(command) and not str(command[index + 1]).startswith("--"):
            values.setdefault(token, []).append(str(command[index + 1]))
            index += 2
        else:
            if token in booleans:
                raise ValueError(f"Duplicate boolean flag: {token}")
            booleans.add(token)
            index += 1
    return values, booleans


def _require_single_flag(values: dict[str, list[str]], flag: str) -> str:
    found = values.get(flag)
    if not found or len(found) != 1:
        raise ValueError(f"Expected exactly one {flag} argument, found {found!r}")
    return found[0]


def _check_mpk(
    mpk: object,
    *,
    expected_placeholder: str,
    expected_hash_placeholder: str,
    allow_placeholders: bool,
    label: str,
) -> str:
    if not isinstance(mpk, str):
        raise ValueError(f"Model {label!r} mpk must be a string")
    if PLACEHOLDER_PREFIX in mpk:
        if not allow_placeholders:
            raise ValueError(
                f"Model {label!r} still contains a Modelwrap placeholder ({mpk!r}); "
                "replace it with real Modelwrap output before release"
            )
        if mpk != expected_placeholder:
            raise ValueError(
                f"Model {label!r} placeholder must be {expected_placeholder!r}, got {mpk!r}"
            )
        return expected_hash_placeholder
    match = MPK_RE.fullmatch(mpk)
    if match is None:
        raise ValueError(
            f"Model {label!r} mpk must match <64-hex>_<bytes>_<uuid>, got {mpk!r}"
        )
    return match.group("hash")


def detect_variant(config_path: Path) -> str:
    name = config_path.name
    mapping = {
        "tinfoil-config.yml": "arm-d1",
        "arm-a-stock.yml": "arm-a",
        "arm-b1-dspark-k5.yml": "arm-b1",
        "arm-b2-block-rej.yml": "arm-b2",
        "arm-b3-dspark-k4.yml": "arm-b3",
        "arm-b4-dspark-k7.yml": "arm-b4",
        "arm-b5-dynamic-sd.yml": "arm-b5",
        "arm-b6-seqs256-block.yml": "arm-b6",
        "arm-b7-dynsd-seqs384-block.yml": "arm-b7",
        "arm-c1-1m-bf16.yml": "arm-c1",
        "arm-c2-1m-seqs512-dynsd.yml": "arm-c2",
        "arm-c3-1m-greedy-block.yml": "arm-c3",
        "arm-c4-1m-dynsd384-tuned.yml": "arm-c4",
        "arm-d1-kv-offload-256g.yml": "arm-d1",
    }
    return mapping.get(name, "arm-a")


def check(
    config_text: str,
    *,
    require_pinned_image: bool = False,
    allow_placeholders: bool = False,
    variant: str = "arm-a",
) -> None:
    """Raise ValueError unless `config_text` satisfies all Inkling-2-Small-Uncensored CC invariants."""
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VALID_VARIANTS}")

    effective_allow_placeholders = allow_placeholders and not require_pinned_image
    spec = VARIANT_SPECS[variant]

    if not effective_allow_placeholders and PLACEHOLDER_PREFIX in config_text:
        raise ValueError(
            "Configuration contains Modelwrap placeholders; substitute real "
            "Modelwrap root/bytes/UUID values (or pass --allow-placeholders for pre-Modelwrap checks)"
        )

    pinned_matches = re.findall(IMAGE_PINNED_LINE, config_text)
    template_count = config_text.count(IMAGE_TEMPLATE_LINE)
    if len(pinned_matches) + template_count != 1:
        raise ValueError(
            "Expected exactly one image line matching either the build-required "
            f"template or a release-pinned digest for {IMAGE}"
        )
    if require_pinned_image and len(pinned_matches) != 1:
        raise ValueError(
            f"Release configuration must pin an immutable {IMAGE}@sha256:... image digest"
        )

    doc = _parse_yaml_subset(config_text)

    extra_top = set(doc.keys()) - ALLOWED_TOP_LEVEL_KEYS
    if extra_top:
        raise ValueError(f"Disallowed top-level keys (e.g. egress/network): {sorted(extra_top)}")
    missing_top = ALLOWED_TOP_LEVEL_KEYS - set(doc.keys())
    if missing_top:
        raise ValueError(f"Missing required top-level keys: {sorted(missing_top)}")

    if doc["cvm-version"] not in ALLOWED_CVM_VERSIONS:
        raise ValueError(
            f"Expected cvm-version in {sorted(ALLOWED_CVM_VERSIONS)}, got {doc['cvm-version']!r}"
        )
    if doc["cpus"] != 56:
        raise ValueError(f"Expected cpus 56 (i02 half of inf23), got {doc['cpus']!r}")
    if doc["memory"] != 786432:
        raise ValueError(f"Expected memory 786432 (768 GiB), got {doc['memory']!r}")
    if doc["gpus"] != 4:
        raise ValueError(f"Expected gpus 4, got {doc['gpus']!r}")

    # Single schema: 2 MPK pack (mtp.safetensors is bundled inside).
    models = doc["models"]
    if not isinstance(models, list) or len(models) != 1:
        raise ValueError("Expected exactly one model entry (mtp.safetensors is bundled inside)")
    target_model = models[0]
    if (
        target_model.get("name") != "inkling-2-small-uncensored"
        or target_model.get("repo") != TARGET_REPO
    ):
        raise ValueError(f"Unexpected target model entry: {target_model!r}")
    if target_model.get("schema") != 2:
        raise ValueError(f"Expected target model schema 2, got {target_model.get('schema')!r}")
    target_hash = _check_mpk(
        target_model.get("mpk"),
        expected_placeholder=TARGET_MPK_PLACEHOLDER,
        expected_hash_placeholder=TARGET_HASH_PLACEHOLDER,
        allow_placeholders=effective_allow_placeholders,
        label="inkling-2-small-uncensored",
    )

    containers = doc["containers"]
    if not isinstance(containers, list) or len(containers) != 1:
        raise ValueError("Expected exactly one container entry")
    container = containers[0]

    forbidden_present = set(container.keys()) & FORBIDDEN_CONTAINER_KEYS
    if forbidden_present:
        raise ValueError(f"Forbidden container keys present: {sorted(forbidden_present)}")
    unknown_container = set(container.keys()) - ALLOWED_CONTAINER_KEYS
    if unknown_container:
        raise ValueError(f"Unexpected container keys: {sorted(unknown_container)}")

    if container.get("name") != "inkling-2-small-uncensored":
        raise ValueError(
            f"Expected container name 'inkling-2-small-uncensored', got {container.get('name')!r}"
        )
    if container.get("runtime") != "nvidia":
        raise ValueError(f"Expected runtime 'nvidia', got {container.get('runtime')!r}")
    if container.get("read_only") is not True:
        raise ValueError("Container must set read_only: true")
    if container.get("gpus") != "all":
        raise ValueError(f"Expected gpus 'all', got {container.get('gpus')!r}")
    if container.get("restart") != "always":
        raise ValueError(f"Expected restart 'always', got {container.get('restart')!r}")
    if container.get("secrets") != ["VLLM_API_KEY", "METRICS_API_KEY"]:
        raise ValueError(
            f"Expected secrets ['VLLM_API_KEY', 'METRICS_API_KEY'], got {container.get('secrets')!r}"
        )

    tmpfs = container.get("tmpfs")
    if not isinstance(tmpfs, dict) or set(tmpfs.keys()) != {"/tmp", "/root"}:
        raise ValueError(f"Expected tmpfs mounts for /tmp and /root, got {tmpfs!r}")
    if tmpfs["/tmp"] != "size=4g,mode=1777,exec":
        raise ValueError(f"Unexpected /tmp tmpfs mount options: {tmpfs['/tmp']!r}")
    if tmpfs["/root"] != "size=40g,mode=0700,exec":
        raise ValueError(f"Unexpected /root tmpfs mount options: {tmpfs['/root']!r}")

    healthcheck = container.get("healthcheck")
    if healthcheck != {
        "test": ["CMD", "curl", "-sf", "http://localhost:8001/health"],
        "interval": "30s",
        "timeout": "5s",
        "start_period": "120m",
    }:
        raise ValueError(f"Unexpected healthcheck configuration: {healthcheck!r}")

    raw_env = container.get("env")
    if not isinstance(raw_env, list):
        raise ValueError("Container env must be a list of single-key mappings")
    env_map: dict[str, str] = {}
    for entry in raw_env:
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError(f"Each env entry must be a single-key map, got {entry!r}")
        key, val = next(iter(entry.items()))
        if key in env_map:
            raise ValueError(f"Duplicate env variable {key!r}")
        if not isinstance(val, str):
            raise ValueError(f"Env value for {key!r} must be a string, got {val!r}")
        env_map[key] = val

    if env_map != REQUIRED_ENV:
        missing = {k: v for k, v in REQUIRED_ENV.items() if env_map.get(k) != v}
        extra = {k: v for k, v in env_map.items() if k not in REQUIRED_ENV}
        raise ValueError(
            f"Env mismatch for {variant}: missing/wrong={missing!r}, extra={extra!r}"
        )

    command = container.get("command")
    if not isinstance(command, list) or not command:
        raise ValueError("Container command must be a non-empty list")
    flags, booleans = _parse_command_flags(command)

    for forbidden in FORBIDDEN_CLI_FLAGS:
        if forbidden in flags or forbidden in booleans:
            raise ValueError(f"Forbidden CLI flag present: {forbidden}")

    expected_target_path = f"/tinfoil/mpk/mpk-{target_hash}"
    if _require_single_flag(flags, "--model") != expected_target_path:
        raise ValueError(
            f"--model must match models[0].mpk ({expected_target_path!r}), "
            f"got {flags.get('--model')!r}"
        )

    expected_value_flags = {
        "--served-model-name": "inkling-2-small-uncensored",
        "--tensor-parallel-size": "4",
        "--load-format": "fastsafetensors",
        "--tool-call-parser": "inkling",
        "--reasoning-parser": "inkling",
        "--scheduling-policy": "priority",
        "--allowed-media-domains": "disabled.invalid",
        "--middleware": "maple_metrics_auth.MetricsAuthMiddleware",
        "--port": "8001",
        "--max-model-len": spec["max_model_len"],
        "--max-num-seqs": spec["max_num_seqs"],
        "--max-num-batched-tokens": spec["max_num_batched_tokens"],
        "--gpu-memory-utilization": spec["gpu_memory_utilization"],
    }
    if spec["dspark"] is None:
        expected_value_flags["--ignore-patterns"] = "mtp.safetensors"
    elif "--ignore-patterns" in flags:
        raise ValueError("DSpark arms must NOT pass --ignore-patterns mtp.safetensors")

    if spec.get("kv_offloading_size") is not None:
        expected_value_flags["--kv-offloading-size"] = spec["kv_offloading_size"]
    elif "--kv-offloading-size" in flags:
        raise ValueError("Non-offload arms must NOT pass --kv-offloading-size")

    if int(spec["max_num_batched_tokens"]) >= 32768:
        raise ValueError("max-num-batched-tokens >= 32768 blows ShortConv memory reserve (54+ GiB)")

    for flag, expected_val in expected_value_flags.items():
        actual = _require_single_flag(flags, flag)
        if actual != expected_val:
            raise ValueError(f"Expected {flag} {expected_val!r}, got {actual!r}")

    expected_booleans = {
        "--disable-custom-all-reduce",
        "--no-enable-flashinfer-autotune",
        "--enable-auto-tool-choice",
        "--enable-prompt-tokens-details",
        "--enable-force-include-usage",
        "--enable-prefix-caching",
        "--async-scheduling",
    }
    if spec["batch_sharded_sampling"]:
        expected_booleans.add("--enable-batch-sharded-sampling")
    if spec.get("kv_cache_metrics"):
        expected_booleans.add("--kv-cache-metrics")
    if booleans != expected_booleans:
        raise ValueError(
            f"Boolean flags mismatch: missing={sorted(expected_booleans - booleans)}, "
            f"extra={sorted(booleans - expected_booleans)}"
        )

    expected_json_flags = {"--compilation-config"}
    if spec["dspark"] is not None:
        expected_json_flags.add("--speculative-config")
    elif "--speculative-config" in flags:
        raise ValueError("Arm A control must omit --speculative-config")

    allowed_value_flags = set(expected_value_flags.keys()) | {"--model"} | expected_json_flags
    extra_flags = set(flags.keys()) - allowed_value_flags
    if extra_flags:
        raise ValueError(f"Unexpected CLI flags: {sorted(extra_flags)}")

    # Validate --speculative-config when DSpark is enabled
    max_k = 0
    if spec["dspark"] is not None:
        try:
            spec_cfg = json.loads(_require_single_flag(flags, "--speculative-config"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid --speculative-config JSON: {exc}") from exc
        if spec_cfg.get("enable_adaptive_verification") is not False:
            raise ValueError(
                "enable_adaptive_verification must be explicitly false "
                "(Inkling2 speculator.py:20 AssertionError + vLLM #54011 TP desync)"
            )
        if spec_cfg != spec["dspark"]:
            raise ValueError(
                f"Expected --speculative-config {spec['dspark']!r}, got {spec_cfg!r}"
            )
        max_k = int(spec_cfg["num_speculative_tokens"])

    # Validate --compilation-config
    try:
        comp_cfg = json.loads(_require_single_flag(flags, "--compilation-config"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid --compilation-config JSON: {exc}") from exc
    if set(comp_cfg.keys()) != {"pass_config", "cudagraph_mode", "cudagraph_capture_sizes"}:
        raise ValueError(f"Unexpected --compilation-config keys: {sorted(comp_cfg.keys())}")
    if comp_cfg.get("pass_config") != {"fuse_allreduce_rms": False}:
        raise ValueError(
            "compilation-config pass_config must explicitly set {'fuse_allreduce_rms': False}, "
            f"got {comp_cfg.get('pass_config')!r}"
        )
    if comp_cfg["cudagraph_mode"] != "FULL_AND_PIECEWISE":
        raise ValueError(
            f"Expected cudagraph_mode FULL_AND_PIECEWISE, got {comp_cfg['cudagraph_mode']!r}"
        )
    sizes = comp_cfg["cudagraph_capture_sizes"]
    if (
        not isinstance(sizes, list)
        or not sizes
        or any(not isinstance(s, int) or isinstance(s, bool) or s <= 0 for s in sizes)
        or sizes != sorted(set(sizes))
    ):
        raise ValueError("cudagraph_capture_sizes must be a strictly increasing list of positive ints")
    min_required_batch = int(expected_value_flags["--max-num-seqs"]) * (1 + max_k)
    if min_required_batch not in sizes or max(sizes) < min_required_batch:
        raise ValueError(
            f"cudagraph_capture_sizes must include max_num_seqs*(1+k)={min_required_batch}"
        )

    # Validate shim
    shim = doc["shim"]
    if not isinstance(shim, dict) or set(shim.keys()) != {
        "upstream-port",
        "authenticated",
        "paths",
    }:
        raise ValueError(f"Unexpected shim configuration: {shim!r}")
    if shim["upstream-port"] != 8001:
        raise ValueError(f"Expected shim upstream-port 8001, got {shim['upstream-port']!r}")
    if shim["authenticated"] is not False:
        raise ValueError("shim.authenticated must be false (native vLLM + metrics auth)")
    if shim["paths"] != EXPECTED_PUBLIC_PATHS:
        raise ValueError(
            f"Expected shim.paths {EXPECTED_PUBLIC_PATHS!r}, got {shim['paths']!r}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "tinfoil-config.yml")
    parser.add_argument(
        "--require-pinned-image",
        action="store_true",
        help="Require an immutable @sha256 image digest and forbid Modelwrap placeholders",
    )
    parser.add_argument(
        "--allow-placeholders",
        action="store_true",
        help="Allow pre-Modelwrap REPLACE_AFTER_MODELWRAP_* placeholders (ignored with --require-pinned-image)",
    )
    parser.add_argument(
        "--variant",
        choices=("auto",) + VALID_VARIANTS,
        default="auto",
        help="Config variant to validate (default: infer from filename)",
    )
    args = parser.parse_args()
    variant = detect_variant(args.config) if args.variant == "auto" else args.variant
    try:
        check(
            args.config.read_bytes().decode("utf-8"),
            require_pinned_image=args.require_pinned_image,
            allow_placeholders=args.allow_placeholders,
            variant=variant,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
