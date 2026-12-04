# Inkling-2-Small-Uncensored (`i02` / `inf23`) Staging & Hill-Climb Runbook

Zero-downtime drain of stock DeepSeek V4.1 Flash on `i02.tfinf.maple.ai` (`inf23`, host ID `8c23cdfd-f84f-43d1-9c25-4e6ddf51277d`, 4× NVIDIA B300, `56` CPUs, `786432 MiB` RAM), single `schema: 2` Modelwrap pack, Stage-0 qualification, and Arm A → B1–B5 → C1 hill-climb.

---

## Phase 1: Drain `i02` Stock DeepSeek FIRST (Strict Ordering)

1. Merge & deploy **`MaplePrivacyLabs/Maple#1749`** to Dev and Prod:
   - Routes Free / Quick / default users to **Amazon Ergo** (`i03`).
   - Shifts stock `deepseek-v4-1-flash` **100% to shared Tinfoil** (removes `maple-i02` from production routing).
2. Confirm `i02.tfinf.maple.ai` is fully drained for >= 5 minutes (`vllm:num_requests_running == 0`, `vllm:num_requests_waiting == 0`) **before** stopping or reprovisioning `i02`.

---

## Phase 2: Single `schema: 2` Modelwrap Pack on `inf23` (Safe While `i02` Is Live)

`benthecarman/Inkling-2-Small-uncensored@71d34fecf8627cb6bb747574141aebb3141933fb` is `366.67 GiB` and bundles `mtp.safetensors` (`3.19 GiB`) inside the same repo — only **one** `schema: 2` pack is required.

1. Submit a `schema: 2` Modelwrap job on `inf23` (`8c23cdfd-f84f-43d1-9c25-4e6ddf51277d`) for:
   - Repo: `benthecarman/Inkling-2-Small-uncensored`
   - Revision: `71d34fecf8627cb6bb747574141aebb3141933fb`
   - Schema: `2`
2. Record the returned tuple `<64-hex-hash>_<bytes>_<uuid>` and substitute both placeholders across `tinfoil-config.yml` and all `configs/arm-*.yml`:
   - `REPLACE_AFTER_MODELWRAP_INKLING_2_SMALL_UNCENSORED_HASH_BYTES_UUID` → `<tuple>`
   - `REPLACE_AFTER_MODELWRAP_INKLING_2_SMALL_UNCENSORED_HASH` → `<64-hex-hash>`
3. Remove `--allow-placeholders` from `.github/workflows/ci.yml` and run strict local checks:
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v
   for f in tinfoil-config.yml configs/arm-*.yml; do python3 check_config.py --config "$f"; done
   ```

---

## Phase 3: Build, Attest, and Hill-Climb on `i02`

1. **Cut `v0.1.0` (Arm A — Hardened CC Control):**
   - Dispatch `Tinfoil Release` workflow with `version: v0.1.0` (reproducible `SOURCE_DATE_EPOCH=0` build, digest pin, automatic measurement & publication).
   - Deploy `v0.1.0` to `i02` with `VLLM_API_KEY` and `METRICS_API_KEY` secrets.
   - Run Stage-0 qualification gate:
     ```bash
     python3 scripts/stage0_qualify.py --base-url https://i02.tfinf.maple.ai --model inkling-2-small-uncensored
     ```
   - Capture baseline concurrency throughput / TTFT / ITL / `/metrics` curves (`c=1, 4, 16, 32, 64`).
2. **Promote `configs/arm-b1-dspark-k5.yml` → `tinfoil-config.yml` and cut `v0.2.0`:**
   - Update `check_config.py`'s `detect_variant("tinfoil-config.yml")` to `"arm-b1"`.
   - Re-run `scripts/stage0_qualify.py` (confirming DSpark Prometheus `spec_decode_*` counters advance cleanly, zero NaNs, 100% needle recall, streaming `#71307` tool-arg gate passes, and Ben v2 `pi` session stability).
   - Measure `c=1, 4, 16, 32, 64, 128` throughput, TTFT, ITL, mean accepted tokens, and KV occupancy vs Arm A.
3. **DSpark & Context Hill-Climb Sweeps:**
   - **Arm B2 (`block` rejection):** compare acceptance rate and output quality vs Arm B1 (`standard`).
   - **Arm B3 (`k=4`) / Arm B4 (`k=7`) / Arm B5 (dynamic `[[1,32,7],[33,80,5],[81,128,4]]`):** sweep concurrency curves to pick the optimal Pareto frontier on 4× B300 CC.
   - **Arm C1 (`1M` lossless BF16 KV):** qualify `250K / 500K / 900K` needle recall (and optional `log_scaling_n_floor: 8192` A/B) before enabling 1M in production.

---

## Phase 4: OpenSecret Pinning & Rollout (Separate PR)

Once the winning release tag & measured attestation digest are finalized on `i02`:
1. Pin `MaplePrivacyLabs/inference-inkling-2-small-uncensored` release measurement in `Maple/services/opensecret/src/maple_inference.rs` (`I02_CURRENT_RELEASE`).
2. Register `inkling-2-small-uncensored` in `model_config.rs` (`ModelGroup::Uncensored`, `Pro` access, `524_288` or `1_048_576` context window, Inkling reasoning tiers, `with_developer_role_as_system()`) and `provider_registry.rs` (`MapleInstanceId::I02`).
3. Add `("maple", "inkling-2-small-uncensored")` pricing in `maple-billing-server`.
