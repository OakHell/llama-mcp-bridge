"""Enforce minimum total and per-file branch coverage from coverage.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def check_coverage(
    coverage_path: Path,
    *,
    min_file: float = 75.0,
    min_total: float = 80.0,
) -> list[str]:
    """Return a list of coverage failure messages (empty if all thresholds pass)."""
    data = json.loads(coverage_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    total_pct = float(data.get("totals", {}).get("percent_covered", 0.0))
    if total_pct < min_total:
        failures.append(f"Total coverage {total_pct:.2f}% < {min_total:.2f}%")

    for filename, info in sorted(data.get("files", {}).items()):
        pct = float(info.get("summary", {}).get("percent_covered", 0.0))
        if pct < min_file:
            failures.append(f"{filename}: {pct:.2f}% < {min_file:.2f}%")
    return failures


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for per-file coverage enforcement."""
    parser = argparse.ArgumentParser(description="Check per-file and total coverage thresholds.")
    parser.add_argument("--coverage-file", default="coverage.json", help="Path to coverage.json.")
    parser.add_argument("--min-file", type=float, default=75.0, help="Minimum per-file coverage percentage.")
    parser.add_argument("--min-total", type=float, default=80.0, help="Minimum total coverage percentage.")
    args = parser.parse_args(argv)

    failures = check_coverage(Path(args.coverage_file), min_file=args.min_file, min_total=args.min_total)
    if failures:
        for msg in failures:
            print(f"COVERAGE FAIL: {msg}", file=sys.stderr)
        return 1
    print(f"Coverage gate passed: all files >= {args.min_file:.1f}% and total >= {args.min_total:.1f}%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
