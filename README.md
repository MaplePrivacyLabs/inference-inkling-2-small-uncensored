# `inference-inkling-2-small-uncensored`

Tinfoil Confidential Compute (NVIDIA B300 SM103, 4× GPU, TP=4) serving image and hill-climb release configurations for **`benthecarman/Inkling-2-Small-uncensored@71d34fecf8627cb6bb747574141aebb3141933fb`** (Ben v4) on Maple's dedicated `i02.tfinf.maple.ai` (`inf23` slice: `56` CPUs, `768 GiB` RAM, `4×` B300).

## Highlights

- **Single `schema: 2` Modelwrap pack:** `mtp.safetensors` (`3.19 GiB` DSpark draft head) is bundled inside the `366.67 GiB` checkpoint — no second draft pack needed, zero `--trust-remote-code`.
- **Recent pinned vLLM nightly (`linux/amd64` digest):** `vllm/vllm-openai:nightly-3d7020db2ea8e435eee38150c48bb758d9e34749@sha256:a57f7e1d94c31e332f8845d5cd4387606521d4bdec7ae7a15c1636c8d6d65078` (CUDA `13.2.1`, FlashInfer `0.7.6` w/ SM103 static tile scheduler fix `ceb7af3`, `#70342` `--enable-batch-sharded-sampling`, `#70200` Lean-verified decode mbarrier fix, `#70246` conv padding fix, `#69297` long tool args, `#70511` `image_pil`).
- **Full Ergo-parity `/metrics` bearer authentication & privacy hardening:**
  - Maple's stdlib-only ASGI `maple_metrics_auth.MetricsAuthMiddleware` (`METRICS_API_KEY`) + vLLM native `VLLM_API_KEY` + Tinfoil `v0.0.1` sidecar (`shim.authenticated: false`).
  - Tinfoil patches **`0011`** (unconditional KV cache block zeroing) + **`0008`** / **`0012`** (multimodal per-request fault & encoder batch isolation), `--allowed-media-domains disabled.invalid`, `VLLM_MAX_IMAGE_PIXELS=13107200`, `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES=209715200`.
  - Strict CC-safe invariants enforced by `check_config.py` (`VLLM_CONFIDENTIAL_COMPUTE=1`, `VLLM_DISABLE_UVA=1`, `NCCL_NVLS_ENABLE=0`, `VLLM_ALLREDUCE_USE_FLASHINFER=0`, lossless BF16 KV, `enable_adaptive_verification: false`, `fuse_allreduce_rms: false`, `read_only: true`, omitted `shm_size` for automatic `384 GiB`).

## Hill-Climb Arm Matrix

| Config | Purpose | DSpark | `seqs` / `mbt` / `util` | Max Len |
| --- | --- | --- | --- | --- |
| `configs/arm-a-stock.yml` (active `v0.1.0`) | Hardened CC control matching Tinfoil stock CLI perf flags | OFF (`--ignore-patterns mtp.safetensors`) | `64` / `8192` / `0.90` | `512K` |
| `configs/arm-b1-dspark-k5.yml` (primary candidate) | Native DSpark `k=5` + batch-sharded sampling (`128×6=768` tile-64 sweet spot) | `k=5`, `probabilistic`, `standard` | `128` / `16384` / `0.92` | `512K` |
| `configs/arm-b2-block-rej.yml` | Lossless Sun et al. block verification A/B | `k=5`, `probabilistic`, `block` | `128` / `16384` / `0.92` | `512K` |
| `configs/arm-b3-dspark-k4.yml` | Lower verify-row overhead (`640` rows) high-concurrency sweep | `k=4`, `probabilistic`, `standard` | `128` / `16384` / `0.92` | `512K` |
| `configs/arm-b4-dspark-k7.yml` | Full 7-position draft head (`1,024` rows) peak single-user sweep | `k=7`, `probabilistic`, `standard` | `128` / `16384` / `0.92` | `512K` |
| `configs/arm-b5-dynamic-sd.yml` | Dynamic batch-size DSpark schedule `[[1,32,7],[33,80,5],[81,128,4]]` | Dynamic `7→5→4`, `probabilistic`, `standard` | `128` / `16384` / `0.92` | `512K` |
| `configs/arm-c1-1m-bf16.yml` | 1M lossless BF16 KV (`9.08 GiB/GPU` per full-1M session) | `k=5`, `probabilistic`, `standard` | `128` / `16384` / `0.92` | `1M` |

## Local Verification

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
python3 check_config.py --allow-placeholders --config tinfoil-config.yml
```

See [STAGING_RUNBOOK.md](STAGING_RUNBOOK.md) for the full zero-downtime `i02` cutover, Modelwrap packing, Stage-0 qualification (`scripts/stage0_qualify.py`), and hill-climb protocol.
