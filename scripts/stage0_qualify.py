#!/usr/bin/env python3
"""Stage-0 live qualification gate for Inkling-2-Small-Uncensored on Tinfoil CC (i02).

Uses only the Python standard library. Reads bearer keys from environment
variables (never prints them):
  VLLM_API_KEY    - inference bearer token for /v1/*
  METRICS_API_KEY - Prometheus bearer token for /metrics

Checks:
  1. Surface & auth matrix: /health 200, /metrics 401 without/wrong key & 200 with
     METRICS_API_KEY, /v1/models 401 without key & 200 with VLLM_API_KEY,
     /tokenize & /v1/messages 404.
  2. All Inkling reasoning_effort tiers (none, minimal, low, medium, high, xhigh).
  3. Streaming tool-call gate for vLLM #71307 (numeric + nested object tool args).
  4. Vision inline data-URL smoke + SSRF media-domain rejection (--allowed-media-domains).
  5. Optional long-context exact needle recall (24K / 125K / 250K chars) & DSpark metrics.
"""

import argparse
import base64
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

# Tiny 1x1 solid red PNG (68 bytes) for offline vision smoke test.
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def http_req(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: dict[str, Any] | None = None,
    timeout: int = 120,
) -> tuple[int, str]:
    headers = {}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}", data=data, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8", errors="replace")


def check_surface_and_auth(base_url: str, model: str, api_key: str, metrics_key: str) -> None:
    print("[1/5] Surface & auth matrix...")
    code, _ = http_req(base_url, "/health")
    assert code == 200, f"/health expected 200, got {code}"

    for label, tok in [("no auth", None), ("wrong auth", "wrong-key"), ("vllm key", api_key)]:
        code, body = http_req(base_url, "/metrics", token=tok)
        assert code == 401, f"/metrics ({label}) expected 401, got {code}: {body[:120]}"

    code, body = http_req(base_url, "/metrics", token=metrics_key)
    assert code == 200 and "vllm:" in body, f"/metrics (valid key) expected 200 vllm:, got {code}"

    code, _ = http_req(base_url, "/v1/models")
    assert code == 401, f"/v1/models (no auth) expected 401, got {code}"

    code, body = http_req(base_url, "/v1/models", token=api_key)
    assert code == 200, f"/v1/models expected 200, got {code}"
    ids = [m["id"] for m in json.loads(body).get("data", [])]
    assert model in ids, f"Expected model {model!r} in /v1/models, got {ids!r}"

    for blocked in ("/tokenize", "/v1/messages"):
        code, _ = http_req(base_url, blocked, method="POST", token=api_key, payload={})
        assert code == 404, f"{blocked} expected 404 at shim, got {code}"
    print("  PASS: auth, /metrics bearer guard, and shim path allowlist verified.")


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
                "max_tokens": 128,
                "temperature": 1.0,
                "messages": [{"role": "user", "content": "Reply with the single word OK."}],
            },
        )
        assert code == 200, f"effort={effort} expected 200, got {code}: {body[:200]}"
        msg = json.loads(body)["choices"][0]["message"]
        has_output = bool((msg.get("content") or "").strip() or (msg.get("reasoning") or "").strip())
        assert has_output, f"effort={effort} returned empty message: {msg}"
    print("  PASS: all 6 reasoning_effort tiers returned 200 with output.")


def check_streaming_tool_args(base_url: str, model: str, api_key: str) -> None:
    print("[3/5] Streaming numeric+object tool-call gate (#71307 regression check)...")
    payload = {
        "model": model,
        "stream": True,
        "reasoning_effort": "low",
        "max_tokens": 256,
        "tool_choice": {"type": "function", "function": {"name": "record_measurement"}},
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "record_measurement",
                    "description": "Record a structured telemetry sample.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "count": {"type": "integer"},
                            "score": {"type": "number"},
                            "meta": {
                                "type": "object",
                                "properties": {
                                    "tag": {"type": "string"},
                                    "active": {"type": "boolean"},
                                },
                                "required": ["tag", "active"],
                            },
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
    raw_args = "".join(arg_chunks)
    parsed = json.loads(raw_args)
    assert parsed.get("count") == 42 and isinstance(parsed.get("meta"), dict), (
        f"Unexpected streamed tool arguments: {parsed!r}"
    )
    print(f"  PASS: streamed tool args parsed cleanly: {parsed}")


def check_vision_and_media_isolation(base_url: str, model: str, api_key: str) -> None:
    print("[4/5] Vision data-URL smoke + SSRF media-domain block...")
    code, body = http_req(
        base_url,
        "/v1/chat/completions",
        method="POST",
        token=api_key,
        payload={
            "model": model,
            "reasoning_effort": "minimal",
            "max_tokens": 128,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What solid color is this 1x1 pixel?"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64}"},
                        },
                    ],
                }
            ],
        },
    )
    assert code == 200, f"inline vision expected 200, got {code}: {body[:200]}"

    # External URL must be rejected by --allowed-media-domains disabled.invalid.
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
                        {
                            "type": "image_url",
                            "image_url": {"url": "http://169.254.169.254/latest/meta-data/"},
                        },
                    ],
                }
            ],
        },
    )
    assert code == 400, f"blocked media URL expected 400, got {code}: {body[:200]}"
    print("  PASS: inline base64 vision passed and remote media URL blocked (400).")


def check_dspark_and_needle(
    base_url: str, model: str, api_key: str, metrics_key: str, run_needle: bool
) -> None:
    print("[5/5] DSpark metrics & needle recall...")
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
                    "reasoning_effort": "minimal",
                    "max_tokens": 128,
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
    parser.add_argument("--base-url", default="https://i02.tfinf.maple.ai")
    parser.add_argument("--model", default="inkling-2-small-uncensored")
    parser.add_argument("--skip-needle", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("VLLM_API_KEY", "")
    metrics_key = os.environ.get("METRICS_API_KEY", "")
    if not api_key or not metrics_key:
        sys.exit("Both VLLM_API_KEY and METRICS_API_KEY environment variables are required.")

    check_surface_and_auth(args.base_url, args.model, api_key, metrics_key)
    check_reasoning_tiers(args.base_url, args.model, api_key)
    check_streaming_tool_args(args.base_url, args.model, api_key)
    check_vision_and_media_isolation(args.base_url, args.model, api_key)
    check_dspark_and_needle(
        args.base_url, args.model, api_key, metrics_key, run_needle=not args.skip_needle
    )
    print("ALL STAGE-0 QUALIFICATION GATES PASSED.")


if __name__ == "__main__":
    main()
