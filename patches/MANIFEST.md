# Verified Patch Bundle — Inkling-2-Small-Uncensored on vLLM `v0.35.0`

- **Base image / commit:** `vllm/vllm-openai:v0.35.0` (`4cc0dd4cb95e7cbe783e2532778520cfda95b914`), FlashInfer `0.7.6.post1`
- **Target repo:** `MaplePrivacyLabs/inference-inkling-2-small-uncensored` targeting `benthecarman/Inkling-2-Small-uncensored@71d34fecf8627cb6bb747574141aebb3141933fb`
- **Verification status:** ALL 17 main `vllm/` patches (11 Tinfoil + 6 upstream cherry-picks) + 2 `flashinfer/` patches verified against clean `v0.35.0` (`4cc0dd4cb95e`) with:
  - Maple's `scripts/apply_tinfoil_patches.py --package-root vllm=...`: **17/17 exact pass, 0 fuzz**, Python 3.14 `ast.parse` clean on all touched files
  - `flashinfer/0007` & `flashinfer/0016`: strictly parsed by `apply_tinfoil_patches.parse_unified_diff` under `ALLOWED_ROOTS = ("vllm", "flashinfer")`
  - Patch `0107` unit + build-time verifier (`tests/test_0107_sanitize_message_redos.py`, `scripts/verify_sanitize_message.py`): **PASSED** (`CVE-2026-154355` / `vllm#60233` ReDoS regex removed, `< 50 ms` on 20 KB synthetic `.` payloads)

---

## 1. Main Production Bundle (19 patches total: 17 `vllm/` + 2 `flashinfer/`)

Apply in strict lexicographical order via Maple's `scripts/apply_tinfoil_patches.py --recompile`.

### A. Tinfoil `v0.35.0` patches for `vllm/` (11 patches, Apache-2.0 — include `LICENSE`)

| # | Patch | Purpose | Files |
|---|---|---|---|
| 1 | `0008-fail-one-request-on-unusable-multimodal-input.patch` | Isolate malformed image/multimodal inputs to 400 per-request instead of crashing worker | 7 `vllm/` files |
| 2 | `0011-clear-every-newly-allocated-cache-block.patch` | Zero-fill newly allocated KV cache blocks (CC cross-tenant memory hygiene) | `vllm/v1/kv_cache_interface.py` |
| 3 | `0012-encode-each-requests-media-in-a-batch-of-its-own.patch` | Per-request media encoder batch isolation (prevents cross-request media side-channels/faults) | 3 `vllm/` files |
| 4 | `0013-share-the-tokenizer-pool-when-it-is-deep-copied.patch` | Avoid duplicating tokenizer thread pool on deepcopy | `vllm/tokenizers/hf.py` |
| 5 | `0014-wait-for-a-graph-captures-stream-before-it-ends.patch` | Wait for CUDA graph capture stream before exiting capture | `vllm/distributed/parallel_state.py` |
| 6 | `0015-bound-the-time-a-requests-grammar-may-take.patch` | Bound xgrammar compilation / per-request structured-output time (DoS protection) | 4 `vllm/` files |
| 7 | `0017-time-speculative-steps-with-events-that-stay-timeable.patch` | Keep speculative step CUDA events timeable under CC (required for DSpark under CC) | `vllm/v1/worker/gpu/async_utils.py` |
| 8 | `0021-fail-a-start-that-must-find-its-kernel-choices.patch` | Fail-closed startup via `VLLM_FLASHINFER_AUTOTUNE_REQUIRE_CACHE=1` if autotune cache misses | `vllm/envs.py`, `vllm/model_executor/warmup/kernel_warmup.py` |
| 9 | `0052-inkling2-warm-up-the-attention-kernels-requests-use.patch` | Warm up Inkling 2 FA4 split-KV merge kernels and bound KV block sizes at startup | `vllm/models/inkling2/nvidia/ops/attention.py` |
| 10 | `0063-keep-the-type-of-a-tool-argument-its-schema-admits.patch` | Keep decoded tool-argument JSON types admitted by `const`, local `$ref`, or untyped schemas (`tinfoilsh/inference#145`) | `vllm/parser/engine/parser_engine.py`, `vllm/tool_parsers/utils.py` |
| 11 | `0067-follow-a-reference-to-the-schema-of-a-nested-tool-argument.patch` | Follow local `$ref` and single-branch `anyOf`/`oneOf`/`allOf` wrappers for nested object/array tool arguments (`tinfoilsh/inference#150`) | `vllm/parser/engine/parser_engine.py` |

### B. Upstream `vllm-project/vllm` cherry-picks for `vllm/` (6 patches, `vllm/`-only)

| # | Patch | Upstream PR / Commit | Purpose | Files |
|---|---|---|---|---|
| 12 | `0101-upstream-69945-fix-cuda-fallback-under-cc.patch` | `#69945` (`52c7dea8ab`) | Pass `memory_format` as keyword-only arg in `conf_compute_utils._cuda()` fallback under NVIDIA CC | `vllm/v1/conf_compute_utils.py` |
| 13 | `0107-upstream-60233-fix-sanitize-message-redos.patch` | `#60233` (`8dff5b38a5`, adapted to `v0.35.0`) | Fix `CVE-2026-154355` (`GHSA-f2g9-pmwr-xwc7`) CWE-1333 ReDoS in `sanitize_message()` | `vllm/entrypoints/serve/exception_handling/utils.py` |
| 14 | `0108-upstream-69078-validate-image-file-sizes-before-loading.patch` | `#69078` | Validate encoded image file / base64 size (256 MiB cap) before decode/read | `vllm/connections.py`, `vllm/multimodal/media/{audio,base,image}.py`, `vllm/utils/math_utils.py` |
| 15 | `0109-upstream-69846-harden-decoded-image-size-checks.patch` | `#69846` | Pre-validate WebP canvas & TIFF tile decode dimensions before Pillow allocates pixels; drop AVIF/BLP/ICO | `vllm/multimodal/image.py`, `vllm/multimodal/media/image.py` |
| 16 | `0110-upstream-70473-inkling-short-conv-prefix-cache-determinism.patch` | `#70473` | Prevent same-step prefix-cache hit races on Inkling short-conv state blocks (`same_step_hits=False`) | 7 `vllm/` files (`inkling` + `v1/core/`) |
| 17 | `0111-upstream-73751-scan-json-wrapped-tool-args-incrementally.patch` | `#73751` (`8498899ac1dd`) + helper/prefix-guard from `#72841` (`a86a7c071617`) | Eliminate O(n²) streaming re-scan of JSON-wrapped Inkling tool arguments via incremental `JsonMemberScan` (re-anchored cleanly on `v0.35.0` + `0063`/`0067`) | `vllm/parser/{inkling,utils}.py`, `vllm/parser/engine/{parser_engine,parser_engine_config}.py` |

### C. Tinfoil FlashInfer `0.7.6.post1` patches (`flashinfer/`, 2 patches)

| # | Patch | Purpose | Files |
|---|---|---|---|
| 18 | `flashinfer/0007-flashinfer-globaltimer-include.patch` | Include `<c10/cuda/CUDAStream.h>` in FlashInfer globaltimer kernel | `flashinfer/utils.py` |
| 19 | `flashinfer/0016-keep-the-profiling-graph-pool-in-use-during-a-tuning-pass.patch` | Hold `torch.cuda.MemPool` for duration of tuning pass | `flashinfer/autotuner/_graph_timing.py` |

---

## 2. Checksum Verification

```bash
shasum -a 256 -c SHA256SUMS
```

See [`SHA256SUMS`](./SHA256SUMS) for exact SHA-256 digests of all 20 files (17 main `vllm/`, 2 `flashinfer/`, and `LICENSE`).
