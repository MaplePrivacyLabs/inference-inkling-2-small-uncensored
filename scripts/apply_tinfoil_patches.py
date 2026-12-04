"""Strictly apply Tinfoil unified-diff patches to the installed `vllm` package.

Uses only the Python standard library (zero apt/network dependencies) so the
Docker build stays airgapped and reproducible. Every hunk must match verbatim
(exact context and removals); after patching, every touched `.py` file is
parsed with `ast.parse` so syntax errors fail the build immediately.
"""

import ast
import importlib.util
import re
import sys
from pathlib import Path

HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_unified_diff(patch_text: str) -> list[tuple[str, list[tuple[int, list[str]]]]]:
    """Parse a git-formatted unified diff into [(relative_path, [(old_start, hunk_lines)])]."""
    files: list[tuple[str, list[tuple[int, list[str]]]]] = []
    lines = patch_text.splitlines(keepends=True)
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if not line.startswith("--- "):
            idx += 1
            continue
        if idx + 1 >= len(lines) or not lines[idx + 1].startswith("+++ "):
            raise ValueError(f"Malformed diff header near line {idx + 1}: {line!r}")
        new_header = lines[idx + 1][4:].strip().split("\t", 1)[0]
        if not new_header.startswith("b/"):
            raise ValueError(f"Expected b/<path> header, got {new_header!r}")
        rel_path = new_header[2:]
        idx += 2

        hunks: list[tuple[int, list[str]]] = []
        while idx < len(lines):
            if lines[idx].startswith(("diff --git ", "--- ")):
                break
            match = HUNK_HEADER_RE.match(lines[idx])
            if not match:
                if lines[idx].startswith(("-- ", "index ", "new file ", "deleted file ")):
                    break
                idx += 1
                continue
            old_start = int(match.group(1))
            old_count = int(match.group(2)) if match.group(2) is not None else 1
            new_count = int(match.group(4)) if match.group(4) is not None else 1
            idx += 1

            hunk_lines: list[str] = []
            seen_old = 0
            seen_new = 0
            while idx < len(lines) and (seen_old < old_count or seen_new < new_count):
                hline = lines[idx]
                if hline.startswith(" "):
                    seen_old += 1
                    seen_new += 1
                elif hline.startswith("-"):
                    seen_old += 1
                elif hline.startswith("+"):
                    seen_new += 1
                elif hline.startswith("\\ No newline at end of file"):
                    idx += 1
                    continue
                else:
                    raise ValueError(
                        f"Unexpected line inside hunk for {rel_path} at line {idx + 1}: {hline!r}"
                    )
                hunk_lines.append(hline)
                idx += 1
            if seen_old != old_count or seen_new != new_count:
                raise ValueError(
                    f"Incomplete hunk for {rel_path}: expected (-{old_count}, +{new_count}), "
                    f"got (-{seen_old}, +{seen_new})"
                )
            hunks.append((old_start, hunk_lines))

        if not hunks:
            raise ValueError(f"No hunks found for {rel_path}")
        files.append((rel_path, hunks))

    if not files:
        raise ValueError("Patch contains no file diffs")
    return files


def apply_hunks_to_text(rel_path: str, original: str, hunks: list[tuple[int, list[str]]]) -> str:
    """Apply parsed hunks to `original` using strict exact-line matching."""
    src_lines = original.splitlines(keepends=True)
    out_lines: list[str] = []
    cursor = 0

    for old_start, hunk_lines in hunks:
        expected_old = [line[1:] for line in hunk_lines if line[0] in (" ", "-")]
        replacement_new = [line[1:] for line in hunk_lines if line[0] in (" ", "+")]
        hint = max(cursor, old_start - 1)

        # Search nearest exact match at or after cursor (allowing line-number offset only,
        # never fuzzy context mismatch).
        match_pos = None
        window = len(expected_old)
        candidates = [
            pos
            for pos in range(cursor, len(src_lines) - window + 1)
            if src_lines[pos : pos + window] == expected_old
        ]
        if not candidates:
            raise ValueError(
                f"Failed to match hunk at {rel_path}:{old_start} "
                f"(first expected line: {expected_old[0]!r})"
            )
        match_pos = min(candidates, key=lambda pos: abs(pos - hint))
        # Reject ambiguous matches equidistant from the hint.
        best_dist = abs(match_pos - hint)
        if sum(1 for pos in candidates if abs(pos - hint) == best_dist) > 1:
            raise ValueError(f"Ambiguous hunk match at {rel_path}:{old_start}")

        out_lines.extend(src_lines[cursor:match_pos])
        out_lines.extend(replacement_new)
        cursor = match_pos + window

    out_lines.extend(src_lines[cursor:])
    return "".join(out_lines)


def apply_patch_file(package_parent: Path, patch_path: Path) -> list[Path]:
    """Apply one patch file under `package_parent` (where `vllm/` lives)."""
    patch_text = patch_path.read_text(encoding="utf-8")
    file_diffs = parse_unified_diff(patch_text)
    pending: list[tuple[Path, str]] = []

    for rel_path, hunks in file_diffs:
        if not rel_path.startswith("vllm/"):
            raise ValueError(f"Refusing to patch path outside vllm/: {rel_path!r}")
        target = package_parent / rel_path
        if not target.is_file():
            raise ValueError(f"Expected target file not found: {target}")
        original = target.read_text(encoding="utf-8")
        patched = apply_hunks_to_text(rel_path, original, hunks)
        if target.suffix == ".py":
            try:
                ast.parse(patched, filename=rel_path)
            except SyntaxError as exc:
                raise ValueError(f"Patched {rel_path} has invalid syntax: {exc}") from exc
        pending.append((target, patched))

    written: list[Path] = []
    for target, patched in pending:
        target.write_text(patched, encoding="utf-8")
        written.append(target)
    return written


def main(argv: list[str]) -> None:
    if not argv:
        raise SystemExit("Usage: apply_tinfoil_patches.py <patch1> [<patch2> ...]")
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("The vllm package is not importable by this interpreter")
    package_parent = Path(next(iter(spec.submodule_search_locations))).parent

    for raw in argv:
        patch_path = Path(raw)
        try:
            written = apply_patch_file(package_parent, patch_path)
        except (OSError, ValueError) as error:
            raise SystemExit(f"{patch_path.name}: {error}") from error
        print(f"Applied {patch_path.name} ({len(written)} files)")


if __name__ == "__main__":
    main(sys.argv[1:])
