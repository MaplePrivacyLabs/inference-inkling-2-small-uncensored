# `inference-inkling-2-small-uncensored`

Hardened Gen-2 Tinfoil Confidential Compute (`0.15.9+gpu`, `EmbeddedConfigV3`, 4× NVIDIA B300 SM103, `TP=4`) serving image and release configuration for **`benthecarman/Inkling-2-Small-uncensored@71d34fecf8627cb6bb747574141aebb3141933fb`** (`56` CPUs, `768 GiB` RAM, `4×` B300).

## Highlights

- **Unified `vllm/vllm-openai:v0.35.0` base (`4cc0dd4cb95e`):** Aligned with Maple's DeepSeek-V4.1-Flash-1214 fleet (`inference-deepseek` and `inference-deepseek-1214-uncensored`), using FlashInfer `0.7.6.post1` and `19` verified zero-fuzz patches (see [`patches/MANIFEST.md`](patches/MANIFEST.md)).
- **Gen-2 Maple sidecar (`Go 1.27.5`) + `single_use` confined workers:**
  - Fail-closed dual-key bearer auth (`SIDECAR_AUTH_MODE=dual-key`: `VLLM_API_KEY` on `/v1/*`, `METRICS_API_KEY` on `/metrics`, `/health` exempt; keys stripped from headers and environment before worker launch).
  - Strict request policy (`SIDECAR_REQUEST_POLICY=strict`, `SIDECAR_REQUEST_ROUTES=chat-completions`) with HMAC `cache_salt` isolation (fail-closed `401` on unsalted chat requests), `/v1/responses` & `/tokenize` removed.
  - Per-request confined workers (`SIDECAR_WORKER_IDS=unique`, Landlock ABI 5/6, `SINGLE_USE_SECCOMP_REFUSE_UNLISTED=1`, MDWE, non-root `65534:65534` engine).
  - Track 2 DoS & CVE hardenings: `0015` grammar compilation budgets, `VLLM_MAX_N_SEQUENCES=8`, `--override-generation-config '{"max_new_tokens":131072}'`, `0107` (`CVE-2026-154355` / `vllm#60233` ReDoS), `0108`/`0109` (`#69078`/`#69846` image decode bounds), `0110` (`#70473` short-conv prefix-cache determinism), `0111` (`#73751` incremental JSON tool-arg scan), `0052` (Inkling-2 FA4 attention warmup), and `0063`/`0067` (schema-aware JSON tool-argument types).
- **Arm C1 winning TP4 recipe (`tinfoil-config.json`):** `1M` lossless BF16 context (`--max-model-len 1048576`, `--gpu-memory-utilization 0.94`), `--max-num-seqs 384`, `--max-num-batched-tokens 16384`, `--enable-batch-sharded-sampling`, 4-tier Dynamic DSpark (`7/5/3/2`, `block` rejection, `enable_adaptive_verification: false`), `VLLM_ALLREDUCE_USE_FLASHINFER=0`.

## Local Verification

```bash
(cd patches && shasum -a 256 -c SHA256SUMS)
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
python3 check_config.py --allow-placeholders --config tinfoil-config.json
```
