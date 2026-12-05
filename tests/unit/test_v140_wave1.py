"""Unit tests for v1.4.0 Wave 1: targeted file_slices (F35)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llama_mcp_bridge.discovery import (
    build_file_slices_context,
    merge_line_ranges,
    parse_file_slice_spec,
)


def test_parse_file_slice_spec_valid_and_invalid() -> None:
    assert parse_file_slice_spec("src/app.py:20", context_lines=8) == ("src/app.py", 12, 28)
    assert parse_file_slice_spec("src/app.py:3", context_lines=8) == ("src/app.py", 1, 11)
    assert parse_file_slice_spec("src/app.py:10-55") == ("src/app.py", 10, 55)
    assert parse_file_slice_spec(r"C:\foo\bar.py:10-20") == (r"C:\foo\bar.py", 10, 20)

    with pytest.raises(ValueError, match="Invalid file slice spec"):
        parse_file_slice_spec("src/app.py")
    with pytest.raises(ValueError, match="Invalid line range"):
        parse_file_slice_spec("src/app.py:20-10")
    with pytest.raises(ValueError, match="Invalid line number"):
        parse_file_slice_spec("src/app.py:0")


def test_merge_line_ranges() -> None:
    assert merge_line_ranges([]) == []
    assert merge_line_ranges([(10, 15), (12, 20), (22, 25), (40, 45)], gap_tolerance=2) == [
        (10, 25),
        (40, 45),
    ]


def test_build_file_slices_context_clamping_escaping_and_budget(tmp_path: Path) -> None:
    f = tmp_path / "sample.py"
    f.write_text(
        "\n".join([f"line {i}" for i in range(1, 20)] + ["</file_slice>"]),
        encoding="utf-8",
    )

    ctx, accessed = build_file_slices_context([f"{f}:18-50"], max_total_chars=5000)
    assert len(accessed) == 1
    assert 'lines="18-20"' in ctx
    assert "&lt;/file_slice&gt;" in ctx
    assert "  18 | line 18" in ctx

    f2 = tmp_path / "other.py"
    f2.write_text("a = 1\nb = 2\n", encoding="utf-8")
    ctx_trunc, _ = build_file_slices_context([f"{f}:1-20", f"{f2}:1-2"], max_total_chars=100)
    assert "sample.py" in ctx_trunc
    assert "other.py" not in ctx_trunc


