"""Install the metrics guard into the image, after checking what it relies on.

Runs once while the image is built. It refuses to continue if the vLLM build is
not the expected commit or if the middleware/metrics hooks the guard relies on
have changed, so a changed base image fails the build instead of shipping a
guard that no longer covers /metrics.
"""

import importlib
import importlib.util
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

# From OCI label ai.vllm.build.commit on
# vllm/vllm-openai:nightly-3d7020db2ea8e435eee38150c48bb758d9e34749@sha256:a57f7e1d94c31e332f8845d5cd4387606521d4bdec7ae7a15c1636c8d6d65078.
EXPECTED_VLLM_COMMIT_PREFIX = "3d7020d"
SOURCE = Path("/tmp/maple_metrics_auth.py")

# Exact text the guard depends on, by file under the installed vllm package.
REQUIRED_SOURCE = {
    # How `--middleware` loads a class: added with add_middleware, no wrapping.
    "entrypoints/serve/middleware/register.py": (
        "for middleware in args.middleware:",
        "if inspect.isclass(imported):",
        "app.add_middleware(imported)",
    ),
    # Where Prometheus is served: every path that starts with /metrics.
    "entrypoints/serve/instrumentator/metrics.py": (
        'Mount("/metrics", make_asgi_app(registry=registry))',
        're.compile("^/metrics(?P<path>.*)$")',
    ),
    # vLLM's own bearer check does not cover /metrics, which is why this exists.
    "entrypoints/serve/middleware/authenticate.py": (
        'GUARDED_PREFIX = ("/v1", "/v2", "/inference", "/cohere")',
    ),
}


def verify_vllm_commit(installed_version: str) -> None:
    """Ensure the installed vLLM matches EXPECTED_VLLM_COMMIT_PREFIX."""
    if f"+g{EXPECTED_VLLM_COMMIT_PREFIX}" in installed_version:
        return
    try:
        version_mod = importlib.import_module("vllm._version")
        commit = getattr(version_mod, "__commit__", "") or getattr(version_mod, "commit_id", "")
        if isinstance(commit, str) and commit.startswith(EXPECTED_VLLM_COMMIT_PREFIX):
            return
    except Exception:
        pass
    raise SystemExit(
        f"Expected vllm commit prefix {EXPECTED_VLLM_COMMIT_PREFIX!r}, "
        f"found version {installed_version!r}"
    )


def main():
    installed = version("vllm")
    verify_vllm_commit(installed)

    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("The vllm package is not importable by this interpreter")
    package = Path(next(iter(spec.submodule_search_locations)))

    for relative, needles in REQUIRED_SOURCE.items():
        text = (package / relative).read_text()
        for needle in needles:
            if text.count(needle) != 1:
                raise SystemExit(f"{relative} no longer contains exactly one {needle!r}")

    target = package.parent / SOURCE.name
    if target.exists():
        raise SystemExit(f"{target} already exists")
    shutil.copyfile(SOURCE, target)
    target.chmod(0o644)

    # Import it the way the server will: a fresh interpreter that cannot see
    # this script's directory, where the source copy still sits.
    probe = subprocess.run(
        [
            sys.executable,
            "-B",
            "-I",
            "-c",
            "import inspect, maple_metrics_auth as m; "
            "assert inspect.isclass(m.MetricsAuthMiddleware); print(m.__file__)",
        ],
        cwd="/",
        capture_output=True,
        text=True,
        check=False,
    )
    imported = probe.stdout.strip()
    if probe.returncode != 0 or Path(imported).resolve() != target.resolve():
        raise SystemExit(
            f"The installed guard does not import from {target}: "
            f"exit {probe.returncode}, imported {imported!r}, {probe.stderr.strip()!r}"
        )
    print(f"Installed {target} for vllm {installed}")


if __name__ == "__main__":
    main()
