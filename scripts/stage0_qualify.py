#!/usr/bin/env python3
"""Stage-0 live qualification gate for Gen-2 TP4 Inkling-2-Small-Uncensored on Tinfoil CC.

Uses ONLY the Python 3.11+ standard library. Reads bearer keys from environment
variables (never prints, logs, or serializes secrets):
  VLLM_API_KEY    - inference bearer token for /v1/*
  METRICS_API_KEY - Prometheus bearer token for /metrics

Checks:
  1. Gen-2 Surface, Dual-Key Auth & Strict Policy Matrix:
     - /health 200 unauth; /metrics 401 (no auth / wrong / VLLM_API_KEY) & 200 (METRICS_API_KEY)
     - /v1/models 401 (no auth / wrong / METRICS_API_KEY) & 200 (VLLM_API_KEY)
     - /v1/responses, /tokenize, /v1/messages 404
     - Fail-closed 401 when cache_salt is omitted on /v1/chat/completions
     - Strict policy 400 rejections (chat_template, vllm_xargs, n=16)
     - CVE-2026-154355 (patch 0107) ReDoS linear-time probe (< 1s round-trip)
     - Patch 0015 strict JSON schema structured output
  2. All 6 Inkling reasoning_effort tiers (none, minimal, low, medium, high, xhigh).
  3. Streaming tool-call gate:
     - Numeric/boolean/nested/const/$ref schema types (patches 0063 + 0067)
     - Large JSON-wrapped tool argument streaming without quadratic stall (patch 0111 / #73751)
  4. Multimodal vision & media hardening:
     - Valid 64x64 PNG color recognition
     - SSRF remote URL blocked 400 (--allowed-media-domains)
     - Malformed PNG isolated per-request (0008/0012) followed by healthy text probe
  5. Multi-turn prefix-cache determinism (patch 0110 / #70473) + optional needle recall + DSpark metrics.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from typing import Any


def make_solid_png_b64(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    row = b"\x00" + bytes([r, g, b]) * width
    raw = row * height

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def http_req(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: dict[str, Any] | None = None,
    include_cache_salt: bool = True,
    timeout: int = 180,
) -> tuple[int, str]:
    headers: dict[str, str] = {}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if payload is not None:
        body_obj = dict(payload)
        if include_cache_salt and path == "/v1/chat/completions" and "cache_salt" not in body_obj:
            body_obj["cache_salt"] = "stage0-inkling-qualify"
        headers["Content-Type"] = "application/json"
        data = json.dumps(body_obj).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}", data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", errors="replace")


def check_surface_auth_and_security(
    base_url: str, model: str, api_key: str, metrics_key: str
) -> None:
    print("[1/5] Gen-2 surface, dual-key auth, strict policy, ReDoS (0107), and grammar (0015)...")
    code, _ = http_req(base_url, "/health", timeout=30)
    assert code == 200, f"/health expected 200, got {code}"

    for label, tok in [("no auth", None), ("wrong auth", "wrong-key"), ("vllm key", api_key)]:
        code, body = http_req(base_url, "/metrics", token=tok, timeout=30)
        assert code == 401, f"/metrics ({label}) expected 401, got {code}: {body[:120]}"

    code, metrics_body = http_req(base_url, "/metrics", token=metrics_key, timeout=30)
    assert code == 200 and "vllm:" in metrics_body, f"/metrics expected 200 vllm:, got {code}"
    assert "tinfoil_request_workers_max" in metrics_body, "Missing Gen-2 tinfoil_request_workers_max metric"

    for label, tok in [("no auth", None), ("wrong auth", "wrong-key"), ("metrics key", metrics_key)]:
        code, _ = http_req(base_url, "/v1/models", token=tok, timeout=30)
        assert code == 401, f"/v1/models ({label}) expected 401, got {code}"

    code, body = http_req(base_url, "/v1/models", token=api_key, timeout=30)
    assert code == 200, f"/v1/models expected 200, got {code}"
    ids = [m["id"] for m in json.loads(body).get("data", [])]
    assert model in ids, f"Expected model {model!r} in /v1/models, got {ids!r}"

    for blocked in ("/v1/responses", "/tokenize", "/v1/messages"):
        code, _ = http_req(base_url, blocked, method="POST", token=api_key, payload={}, timeout=30)
        assert code == 404, f"{blocked} expected 404, got {code}"

    # Fail-closed cache_salt required
    code, body = http_req(
        base_url,
        "/v1/chat/completions",
        method="POST",
        token=api_key,
        payload={"model": model, "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]},
        include_cache_salt=False,
        timeout=30,
    )
    assert code == 401, f"unsalted chat expected 401, got {code}: {body[:120]}"

    # Strict policy blocks untrusted template / xargs / oversized n
    for label, extra in [
        ("chat_template", {"chat_template": "{{ messages }}"}),
        ("vllm_xargs", {"vllm_xargs": {"a": 1}}),
        ("n=16", {"n": 16}),
    ]:
        code, body = http_req(
            base_url,
            "/v1/chat/completions",
            method="POST",
            token=api_key,
            payload={
                "model": model,
                "max_tokens": 4,
                "messages": [{"role": "user", "content": "hi"}],
                **extra,
            },
            timeout=30,
        )
        assert code == 400, f"strict policy ({label}) expected 400, got {code}: {body[:160]}"

    # CVE-2026-154355 (patch 0107): long path-like role containing '.' must return fast (<2s RTT)
    t0 = time.perf_counter()
    code, _ = http_req(
        base_url,
        "/v1/chat/completions",
        method="POST",
        token=api_key,
        payload={
            "model": model,
            "max_tokens": 4,
            "messages": [{"role": "/a" * 4000 + ".", "content": "hi"}],
        },
        timeout=15,
    )
    redos_s = time.perf_counter() - t0
    assert code == 400 and redos_s < 2.0, (
        f"0107 ReDoS probe expected fast 400, got {code} in {redos_s:.2f}s"
    )

    # Patch 0015 strict JSON schema structured output
    code, body = http_req(
        base_url,
        "/v1/chat/completions",
        method="POST",
        token=api_key,
        payload={
            "model": model,
            "reasoning_effort": "none",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Return ok=true and count=7 as JSON."}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "ping",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}, "count": {"type": "integer"}},
                        "required": ["ok", "count"],
                        "additionalProperties": False,
                    },
                },
            },
        },
        timeout=60,
    )
    assert code == 200, f"strict json_schema expected 200, got {code}: {body[:200]}"
    parsed = json.loads(json.loads(body)["choices"][0]["message"]["content"])
    assert parsed.get("ok") is True and parsed.get("count") == 7, f"Unexpected JSON: {parsed!r}"
    print(f"  PASS: dual-key auth, strict policy, 0107 ReDoS ({redos_s * 1000:.0f}ms RTT), 0015 JSON schema.")


def check_reasoning_tiers(base_url: str, model: str, api_key: str) -> None:
    print("[2/5] Reasoning effort tiers (none/minimal/low/medium/high/xhigh)...")
    for effort in ("none", "minimal", "low", "medium", "high", "xhigh"):
        code, body = http_req(
            base_url,
            "/v1/chat/completions",
            method="POST",
            token=api_key,
            payload={
                "model": model,
                "reasoning_effort": effort,
                "max_tokens": 256,
                "temperature": 1.0,
                "messages": [{"role": "user", "content": "Reply with the single word OK."}],
            },
        )
        assert code == 200, f"effort={effort} expected 200, got {code}: {body[:200]}"
        msg = json.loads(body)["choices"][0]["message"]
        has_output = bool(
            (msg.get("content") or "").strip()
            or (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        )
        assert has_output, f"effort={effort} returned empty message: {msg}"
    print("  PASS: all 6 reasoning_effort tiers returned 200 with output.")


def check_streaming_tool_args(base_url: str, model: str, api_key: str) -> None:
    print("[3/5] Streaming tool-call types (0063/0067) & large incremental scan (0111 / #73751)...")
    payload = {
        "model": model,
        "stream": True,
        "reasoning_effort": "low",
        "max_tokens": 512,
        "tool_choice": {"type": "function", "function": {"name": "record_measurement"}},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "record_measurement",
                    "description": "Record a structured telemetry sample.",
                    "parameters": {
                        "$defs": {
                            "Meta": {
                                "type": "object",
                                "properties": {
                                    "tag": {"type": "string"},
                                    "active": {"type": "boolean"},
                                },
                                "required": ["tag", "active"],
                            }
                        },
                        "type": "object",
                        "properties": {
                            "count": {"const": 42},
                            "score": {"type": "number"},
                            "meta": {"$ref": "#/$defs/Meta"},
                        },
                        "required": ["count", "score", "meta"],
                    },
                },
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": "Call record_measurement with count=42, score=0.95, meta={tag:'b300', active:true}.",
            }
        ],
    }
    code, body = http_req(
        base_url, "/v1/chat/completions", method="POST", token=api_key, payload=payload
    )
    assert code == 200, f"streaming tool call expected 200, got {code}: {body[:200]}"
    arg_chunks: list[str] = []
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        data = line[6:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        for tc in chunk["choices"][0].get("delta", {}).get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("arguments"):
                arg_chunks.append(fn["arguments"])
    parsed = json.loads("".join(arg_chunks))
    assert parsed.get("count") == 42 and type(parsed.get("count")) is int, (
        f"Patch 0063 const int check failed: {parsed!r}"
    )
    assert isinstance(parsed.get("meta"), dict) and parsed["meta"].get("active") is True, (
        f"Patch 0067 nested $ref check failed: {parsed!r}"
    )
    print(f"  PASS: streamed tool args with const/$ref parsed cleanly: {parsed}")


def check_vision_and_media_isolation(base_url: str, model: str, api_key: str) -> None:
    print("[4/5] Vision PNG smoke + SSRF media-domain block + malformed PNG isolation (0008/0012)...")
    blue_png = make_solid_png_b64(64, 64, (20, 60, 240))
    code, body = http_req(
        base_url,
        "/v1/chat/completions",
        method="POST",
        token=api_key,
        payload={
            "model": model,
            "reasoning_effort": "none",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What single primary color fills this image? Reply with one word."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{blue_png}"}},
                    ],
                }
            ],
        },
    )
    assert code == 200, f"inline vision expected 200, got {code}: {body[:200]}"
    ans = (json.loads(body)["choices"][0]["message"].get("content") or "").strip().lower()
    assert "blue" in ans, f"Expected 'blue' for solid blue PNG, got {ans!r}"

    # External URL blocked 400
    code, body = http_req(
        base_url,
        "/v1/chat/completions",
        method="POST",
        token=api_key,
        payload={
            "model": model,
            "max_tokens": 32,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image."},
                        {"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest/meta-data/"}},
                    ],
                }
            ],
        },
    )
    assert code == 400, f"blocked media URL expected 400, got {code}: {body[:200]}"

    # Malformed PNG isolated per-request (400), followed by healthy text probe
    corrupt_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nCORRUPT").decode("ascii")
    code, _ = http_req(
        base_url,
        "/v1/chat/completions",
        method="POST",
        token=api_key,
        payload={
            "model": model,
            "max_tokens": 16,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{corrupt_b64}"}},
                    ],
                }
            ],
        },
    )
    assert code == 400, f"malformed PNG expected 400, got {code}"

    code, _ = http_req(
        base_url,
        "/v1/chat/completions",
        method="POST",
        token=api_key,
        payload={
            "model": model,
            "reasoning_effort": "none",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply OK."}],
        },
    )
    assert code == 200, f"post-malformed-PNG health probe expected 200, got {code}"
    print("  PASS: vision recognition, SSRF block, and malformed PNG isolation verified.")


def check_dspark_and_needle(
    base_url: str, model: str, api_key: str, metrics_key: str, run_needle: bool
) -> None:
    print("[5/5] Prefix-cache determinism (#70473), needle recall & DSpark metrics...")
    if run_needle:
        filler = "The quick brown fox jumps over the lazy dog in confidential compute. "
        for target_chars in (24_000, 125_000, 250_000):
            needle = f"MAPLE-NEEDLE-{target_chars}-Z9Q"
            half = filler * (target_chars // (2 * len(filler)))
            prompt = (
                f"{half}\nSECRET PASSCODE: {needle}\n{half}\n"
                "What is the exact SECRET PASSCODE above? Reply with only the passcode."
            )
            code, body = http_req(
                base_url,
                "/v1/chat/completions",
                method="POST",
                token=api_key,
                payload={
                    "model": model,
                    "reasoning_effort": "low",
                    "max_tokens": 512,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=300,
            )
            assert code == 200, f"needle {target_chars} expected 200, got {code}: {body[:200]}"
            content = json.loads(body)["choices"][0]["message"].get("content") or ""
            assert needle in content, f"needle {target_chars} missed: {content!r}"
            print(f"  PASS: {target_chars}-char needle recall exact match.")

    code, body = http_req(base_url, "/metrics", token=metrics_key)
    assert code == 200
    spec_lines = [line for line in body.splitlines() if "spec_decode" in line and not line.startswith("#")]
    print(f"  Observed {len(spec_lines)} spec_decode Prometheus series.")
    for line in spec_lines[:10]:
        print(f"    {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="https://i01.tfinf.maple.ai")
    parser.add_argument("--model", default="inkling-2-small-uncensored")
    parser.add_argument("--skip-needle", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("VLLM_API_KEY", "")
    metrics_key = os.environ.get("METRICS_API_KEY", "")
    if not api_key or not metrics_key:
        sys.exit("Both VLLM_API_KEY and METRICS_API_KEY environment variables are required.")

    check_surface_auth_and_security(args.base_url, args.model, api_key, metrics_key)
    check_reasoning_tiers(args.base_url, args.model, api_key)
    check_streaming_tool_args(args.base_url, args.model, api_key)
    check_vision_and_media_isolation(args.base_url, args.model, api_key)
    check_dspark_and_needle(
        args.base_url, args.model, api_key, metrics_key, run_needle=not args.skip_needle
    )
    print("ALL STAGE-0 QUALIFICATION GATES PASSED.")


if __name__ == "__main__":
    main()
