"""Patch vLLM to zero every newly allocated KV cache block unconditionally.

Ports Tinfoil's `vllm/patches/0011-clear-every-newly-allocated-cache-block.patch`
from `tinfoilsh/inference` into the pinned vLLM nightly image.

Without this patch, `KVCacheConfig.__post_init__` only sets
`self.needs_kv_cache_zeroing = True` when `has_mamba_layers` or
`has_mixed_precision_kv_cache` is true. Inkling-2-Small uses uniform BF16
attention KV pools, so without this patch newly allocated blocks can expose
residual tail slots from prior requests.

Runs once at Docker build time and fails loudly if the upstream source drifts.
"""

import ast
import importlib.util
from pathlib import Path

RELATIVE_TARGET = Path("v1/kv_cache_interface.py")

TARGET = (
    "    def __post_init__(self) -> None:\n"
    "        self.needs_kv_cache_zeroing = (\n"
    "            self.has_mamba_layers or self.has_mixed_precision_kv_cache\n"
    "        )\n"
)

REPLACEMENT = (
    "    def __post_init__(self) -> None:\n"
    "        # A block keeps what its last request wrote, and a request does not\n"
    "        # write every slot of its last block. Every newly allocated block is\n"
    "        # cleared, not only those of the models named here before.\n"
    "        self.needs_kv_cache_zeroing = True\n"
)


def patch_source(text: str) -> str:
    """Apply the KV cache zeroing patch to `text`, failing loudly on any drift."""
    count = text.count(TARGET)
    if count != 1:
        raise ValueError(
            f"Expected exactly 1 occurrence of KVCacheConfig.__post_init__ "
            f"needs_kv_cache_zeroing block in {RELATIVE_TARGET}, found {count}"
        )
    patched = text.replace(TARGET, REPLACEMENT, 1)
    if patched.count(REPLACEMENT) != 1 or TARGET in patched:
        raise ValueError(f"Post-patch verification failed for {RELATIVE_TARGET}")
    try:
        ast.parse(patched, filename=str(RELATIVE_TARGET))
    except SyntaxError as exc:
        raise ValueError(f"Patched {RELATIVE_TARGET} has invalid syntax: {exc}") from exc
    return patched


def main() -> None:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("The vllm package is not importable by this interpreter")
    package = Path(next(iter(spec.submodule_search_locations)))
    target_path = package / RELATIVE_TARGET
    if not target_path.is_file():
        raise SystemExit(f"Expected file not found: {target_path}")

    original = target_path.read_text(encoding="utf-8")
    try:
        patched = patch_source(original)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    target_path.write_text(patched, encoding="utf-8")
    print(f"Patched {target_path} to force needs_kv_cache_zeroing = True")


if __name__ == "__main__":
    main()
