"""Unit tests for v1.6.0 shared atomic_write_bytes, atomic_write_text, and link_or_copy_file."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from llama_mcp_bridge.paths import atomic_write_bytes, atomic_write_text, link_or_copy_file


def test_atomic_write_text_and_bytes_create_parents_and_skip_unchanged(tmp_path: Path) -> None:
    """atomic_write_text/bytes create parent dirs, leave no .tmp files, and preserve mtime_ns when unchanged."""
    target = tmp_path / "nested" / "dir" / "config.ini"
    assert atomic_write_text(target, "hello\n", skip_if_unchanged=True) is True
    assert target.read_text(encoding="utf-8") == "hello\n"
    assert list(target.parent.glob("*.tmp")) == []

    mtime_before = target.stat().st_mtime_ns
    assert atomic_write_text(target, "hello\n", skip_if_unchanged=True) is False
    assert target.stat().st_mtime_ns == mtime_before

    assert atomic_write_bytes(target, b"world\n", skip_if_unchanged=True) is True
    assert target.read_bytes() == b"world\n"
    assert list(target.parent.glob("*.tmp")) == []


def test_atomic_write_bytes_cleans_temp_file_on_replace_failure(tmp_path: Path) -> None:
    """Simulated os.replace failure cleans up the sibling .tmp file."""
    target = tmp_path / "out.bin"
    with (
        patch("llama_mcp_bridge.paths.os.replace", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        atomic_write_bytes(target, b"payload")
    assert not target.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_link_or_copy_file_symlink_and_windows_fallback(tmp_path: Path) -> None:
    """link_or_copy_file creates a symlink when supported and falls back to shutil.copy2 on OSError."""
    src = tmp_path / "source.txt"
    src.write_text("skill content", encoding="utf-8")

    sym_dst = tmp_path / "sub1" / "link.txt"
    mode = link_or_copy_file(src, sym_dst)
    assert mode == "symlink"
    assert sym_dst.is_symlink()
    assert sym_dst.read_text(encoding="utf-8") == "skill content"

    copy_dst = tmp_path / "sub2" / "copy.txt"
    with patch("llama_mcp_bridge.paths.os.symlink", side_effect=OSError("privilege not held")):
        mode2 = link_or_copy_file(src, copy_dst)
    assert mode2 == "copy"
    assert not copy_dst.is_symlink()
    assert copy_dst.read_text(encoding="utf-8") == "skill content"
