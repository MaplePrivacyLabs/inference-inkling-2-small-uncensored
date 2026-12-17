# syntax=docker/dockerfile:1.6
# Reproducible (SOURCE_DATE_EPOCH=0) Tinfoil confidential-compute image for
# benthecarman/Inkling-2-Small-uncensored (Ben v4) on 4x NVIDIA B300 (SM103).
#
# Base image notes (verified from OCI manifest + upstream commit ancestry):
# - vllm/vllm-openai:nightly-3d7020db2ea8e435eee38150c48bb758d9e34749 (linux/amd64)
#   built 2026-12-03T06:25:24Z (CUDA 13.2.1, FlashInfer 0.7.6 with SM103 static
#   tile scheduler fix ceb7af3, +127 commits ahead of c98998bb4e including
#   #70342 --enable-batch-sharded-sampling, #70200 Lean-verified decode mbarrier
#   fix, #70246 conv padding fix, #69297 long tool args, and #70511 image_pil).
# - Layers Tinfoil's static inference-sidecar (v0.0.1) at /opt/tinfoil/inference-sidecar,
#   Maple's stdlib-only /metrics bearer guard (maple_metrics_auth.py), Tinfoil's
#   unconditional KV cache block-zeroing patch (0011 via patch_kv_cache_zeroing.py),
#   and Tinfoil's multimodal request isolation patches (0008 + 0012) plus the
#   upstream vLLM #60233 ReDoS fix (0107 / CVE-2026-154355) via apply_tinfoil_patches.py.
ARG VLLM_BASE_IMAGE=vllm/vllm-openai:nightly-3d7020db2ea8e435eee38150c48bb758d9e34749@sha256:a57f7e1d94c31e332f8845d5cd4387606521d4bdec7ae7a15c1636c8d6d65078
ARG SIDECAR_IMAGE=ghcr.io/tinfoilsh/inference-sidecar@sha256:65ce23d6560c46a1e8614ede187fcbf9798b267aa33878905b4872404787f47d

FROM ${SIDECAR_IMAGE} AS sidecar
FROM ${VLLM_BASE_IMAGE}

# /root is a writable exec tmpfs at runtime, so Python must not import
# user site-packages from it (PYTHONNOUSERSITE=1).
ENV PYTHONNOUSERSITE=1 \
    VLLM_CONFIDENTIAL_COMPUTE=1 \
    VLLM_DISABLE_UVA=1 \
    HF_HUB_OFFLINE=1 \
    FLASHINFER_NO_DOWNLOAD=1

COPY maple_metrics_auth.py scripts/install_metrics_auth.py scripts/patch_kv_cache_zeroing.py scripts/apply_tinfoil_patches.py scripts/verify_sanitize_message.py /tmp/
COPY patches/0008-fail-one-request-on-unusable-multimodal-input.patch \
     patches/0012-encode-each-requests-media-in-a-batch-of-its-own.patch \
     patches/0107-upstream-60233-fix-sanitize-message-redos.patch \
     /tmp/patches/
RUN python3 -B /tmp/install_metrics_auth.py && \
    python3 -B /tmp/patch_kv_cache_zeroing.py && \
    python3 -B /tmp/apply_tinfoil_patches.py \
      /tmp/patches/0008-fail-one-request-on-unusable-multimodal-input.patch \
      /tmp/patches/0012-encode-each-requests-media-in-a-batch-of-its-own.patch \
      /tmp/patches/0107-upstream-60233-fix-sanitize-message-redos.patch && \
    python3 -c "import inspect, py_compile; from vllm.entrypoints.serve.exception_handling import utils; py_compile.compile(inspect.getsourcefile(utils), doraise=True)" && \
    python3 -B /tmp/verify_sanitize_message.py && \
    rm -rf /tmp/install_metrics_auth.py /tmp/patch_kv_cache_zeroing.py /tmp/apply_tinfoil_patches.py /tmp/verify_sanitize_message.py /tmp/maple_metrics_auth.py /tmp/patches

COPY --from=sidecar /inference-sidecar /opt/tinfoil/inference-sidecar
ENTRYPOINT ["/opt/tinfoil/inference-sidecar", "vllm", "serve"]
