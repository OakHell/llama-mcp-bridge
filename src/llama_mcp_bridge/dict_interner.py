"""Append-only lossless ``[DICT]`` symbol interner for chat sessions.

Interns repeated file paths (``⟦F<n>⟧``), slice coordinate spans (``⟦S<n>⟧``),
and repeated prompt/task stems (``⟦Q<n>⟧``) into an append-only ``[DICT]``
header block at pre-flight serialisation time while keeping on-disk
``session.json`` completely human-readable.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_CODE_SEGMENT_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")
_FILE_PATH_RE = re.compile(r"(?<![A-Za-z0-9_./-])(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+(?:\.[A-Za-z0-9]+)?")
_WIN_PATH_RE = re.compile(r"(?<![A-Za-z0-9_\\-])(?:[A-Za-z]:\\(?:[A-Za-z0-9_.-]+\\)*|(?:[A-Za-z0-9_.-]+\\)+)[A-Za-z0-9_.-]+(?:\.[A-Za-z0-9]+)?")
_FILE_SLICE_PATH_RE = re.compile(r'<file_slice\s+[^>]*path="([^"]+)"')
_SLICE_SPAN_RE = re.compile(r"(?:\blines?\s+\d+\s*[-–]\s*\d+\b|:\d+-\d+\b)")
_IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9_./\\:-])"
    r"(?:(?:[A-Za-z_][A-Za-z0-9_]*::)+[A-Za-z_][A-Za-z0-9_]*"
    r"|[a-z][a-z0-9_]*\.[a-zA-Z_][a-zA-Z0-9_.]*"
    r"|[a-z][a-z0-9]*(?:_[a-z0-9]+){2,})"
    r"(?![A-Za-z0-9_./\\:-])"
)
_STEM_RE = re.compile(r"(?:[A-Z][a-z]+(?:\s+[a-z0-9_.-]+){3,}|[a-z]+(?:\s+[a-z0-9_.-]+){4,})")
_ANY_SYMBOL_RE = re.compile(r"⟦([FSQ]\d+)⟧")
_ESCAPED_SYMBOL_RE = re.compile(r"\\⟦([FSQ]\d+)⟧")


def _default_token_estimator(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


@dataclass(frozen=True)
class DictInternResult:
    """Result of pre-flight ``[DICT]`` interning over outbound messages."""

    messages: list[dict[str, str]]
    dict_table: dict[str, str]
    saved_tokens: int


def _split_code_and_prose(text: str) -> list[tuple[bool, str]]:
    """Split *text* into ``(is_code, segment)`` pairs, preserving fenced and inline code."""
    if not text:
        return []
    parts: list[tuple[bool, str]] = []
    last = 0
    for match in _CODE_SEGMENT_RE.finditer(text):
        if match.start() > last:
            parts.append((False, text[last : match.start()]))
        parts.append((True, match.group(0)))
        last = match.end()
    if last < len(text):
        parts.append((False, text[last:]))
    return parts


def _extract_candidates(prose_segments: list[str]) -> list[tuple[str, str, int]]:
    """Return ``(prefix, literal, count)`` candidates sorted by total character weight."""
    counts: Counter[tuple[str, str]] = Counter()
    for seg in prose_segments:
        for m in _FILE_PATH_RE.finditer(seg):
            val = m.group(0).rstrip(".")
            if len(val) >= 12:
                counts[("F", val)] += 1
        for m in _WIN_PATH_RE.finditer(seg):
            val = m.group(0).rstrip(".")
            if len(val) >= 12:
                counts[("F", val)] += 1
        for m in _FILE_SLICE_PATH_RE.finditer(seg):
            val = m.group(1)
            if len(val) >= 12:
                counts[("F", val)] += 1
        for m in _SLICE_SPAN_RE.finditer(seg):
            val = m.group(0)
            if len(val) >= 5:
                counts[("S", val)] += 1
        for m in _IDENT_RE.finditer(seg):
            val = m.group(0)
            if len(val) >= 12:
                counts[("Q", val)] += 1
        for m in _STEM_RE.finditer(seg):
            val = m.group(0).strip()
            if len(val) >= 24:
                counts[("Q", val)] += 1
    ranked = [
        (prefix, val, cnt)
        for (prefix, val), cnt in counts.items()
        if cnt >= 2
    ]
    ranked.sort(key=lambda item: (item[2] * len(item[1]), len(item[1])), reverse=True)
    return ranked


def _next_safe_symbol(
    prefix: str,
    existing_symbols: set[str],
    all_prose: str,
    counters: dict[str, int],
) -> str:
    """Allocate the next ``F<n>``/``S<n>``/``Q<n>`` ID not colliding with prior prose."""
    idx = counters.get(prefix, 1)
    while True:
        sym = f"{prefix}{idx}"
        idx += 1
        token = f"⟦{sym}⟧"
        if sym in existing_symbols or token in all_prose:
            continue
        counters[prefix] = idx
        existing_symbols.add(sym)
        return sym


def format_dict_header(dict_table: dict[str, str]) -> str:
    """Render the deterministic ``[DICT]...[/DICT]`` header block."""
    if not dict_table:
        return ""
    lines = ["[DICT]", "escape = \\⟦"]
    for sym, val in dict_table.items():
        lines.append(f"⟦{sym}⟧ = {val}")
    lines.append("[/DICT]")
    return "\n".join(lines)


def _rewrite_prose(prose: str, value_to_sym: dict[str, str]) -> str:
    """Escape literal ``⟦...⟧`` collisions and substitute interned values in *prose*."""
    # Escape any pre-existing or post-allocation literal ⟦F1⟧/⟦S1⟧/⟦Q1⟧ in prose
    escaped = _ANY_SYMBOL_RE.sub(r"\\⟦\1⟧", prose)
    if not value_to_sym:
        return escaped
    # Replace longest values first to avoid partial-prefix clobbering
    ordered = sorted(value_to_sym.items(), key=lambda kv: len(kv[0]), reverse=True)
    for val, sym in ordered:
        escaped = escaped.replace(val, f"⟦{sym}⟧")
    return escaped


def decode_text(text: str, dict_table: dict[str, str]) -> str:
    """Bijectively decode *text* using *dict_table* while preserving code spans."""
    if not text or not dict_table:
        return text
    out: list[str] = []
    for is_code, seg in _split_code_and_prose(text):
        if is_code:
            out.append(seg)
            continue
        # Temporarily protect escaped \⟦...⟧, expand ⟦...⟧, then unescape \⟦...⟧ -> ⟦...⟧
        placeholder = "\x00ESC_OPEN\x00"
        protected = seg.replace("\\⟦", placeholder)
        expanded = _ANY_SYMBOL_RE.sub(
            lambda m: dict_table.get(m.group(1), m.group(0)),
            protected,
        )
        out.append(expanded.replace(placeholder, "⟦"))
    return "".join(out)


class SessionDictInterner:
    """Stateful, append-only ``[DICT]`` symbol interner for a ``ChatSession``."""

    def __init__(
        self,
        dict_table: dict[str, str] | None = None,
        *,
        token_estimator: Callable[[str], int] | None = None,
    ) -> None:
        self.dict_table: dict[str, str] = dict(dict_table or {})
        self._estimator = token_estimator or _default_token_estimator

    def intern_messages(self, messages: list[dict[str, str]]) -> DictInternResult:
        """Return interned outbound *messages*, updated append-only ``dict_table``, and net ``saved_tokens``."""
        if not messages:
            return DictInternResult(messages=[], dict_table=dict(self.dict_table), saved_tokens=0)

        prose_segments: list[str] = []
        for msg in messages:
            for is_code, seg in _split_code_and_prose(msg.get("content", "")):
                if not is_code:
                    prose_segments.append(seg)

        all_prose = "\n".join(prose_segments)
        value_to_sym: dict[str, str] = {val: sym for sym, val in self.dict_table.items()}
        existing_syms = set(self.dict_table.keys())
        counters: dict[str, int] = {"F": 1, "S": 1, "Q": 1}
        for sym in existing_syms:
            p, num_str = sym[0], sym[1:]
            if num_str.isdigit():
                counters[p] = max(counters.get(p, 1), int(num_str) + 1)

        # Promote new candidates that pass uses >= 2 and net saved_tokens >= 6
        for prefix, val, count in _extract_candidates(prose_segments):
            if val in value_to_sym:
                continue
            sym = _next_safe_symbol(prefix, existing_syms, all_prose, counters)
            token_literal = f"⟦{sym}⟧"
            def_line = f"{token_literal} = {val}\n"
            raw_cost = count * self._estimator(val)
            interned_cost = count * self._estimator(token_literal) + self._estimator(def_line)
            net_saved = raw_cost - interned_cost
            if net_saved >= 6:
                self.dict_table[sym] = val
                value_to_sym[val] = sym

        if not self.dict_table:
            return DictInternResult(
                messages=[dict(m) for m in messages],
                dict_table={},
                saved_tokens=0,
            )

        header = format_dict_header(self.dict_table)
        rewritten: list[dict[str, str]] = []
        for msg in messages:
            new_segs = [
                seg if is_code else _rewrite_prose(seg, value_to_sym)
                for is_code, seg in _split_code_and_prose(msg.get("content", ""))
            ]
            rewritten.append({"role": msg["role"], "content": "".join(new_segs)})

        # Prepend [DICT] header to system message if present, else as leading system message
        if rewritten and rewritten[0].get("role") == "system":
            rewritten[0]["content"] = f"{header}\n\n{rewritten[0]['content']}"
        else:
            rewritten.insert(0, {"role": "system", "content": header})

        before_toks = sum(self._estimator(m.get("content", "")) for m in messages)
        after_toks = sum(self._estimator(m.get("content", "")) for m in rewritten)
        saved_tokens = max(0, before_toks - after_toks)
        return DictInternResult(
            messages=rewritten,
            dict_table=dict(self.dict_table),
            saved_tokens=saved_tokens,
        )

    def prune_orphaned_symbols(self, messages: list[dict[str, str]]) -> list[str]:
        """Evict symbols from ``dict_table`` whose post-compaction usage drops below 2."""
        if not self.dict_table:
            return []
        prose = "\n".join(
            seg
            for msg in messages
            for is_code, seg in _split_code_and_prose(msg.get("content", ""))
            if not is_code
        )
        evicted: list[str] = []
        for sym, val in list(self.dict_table.items()):
            if prose.count(val) < 2:
                del self.dict_table[sym]
                evicted.append(sym)
        return evicted


def deintern_text(text: str, dict_table: dict[str, str]) -> str:
    """Expand interned ``⟦F<n>⟧``/``⟦S<n>⟧``/``⟦Q<n>⟧`` markers and unescape ``\\⟦...⟧``."""
    if not text or ("⟦" not in text):
        return text

    def _replace(match: re.Match[str]) -> str:
        full = match.group(0)
        if full.startswith("\\"):
            return full[1:]
        sym = match.group(1)
        return dict_table.get(sym, full)

    return re.sub(r"\\?⟦([FSQ]\d+)⟧", _replace, text)


def compute_file_revision_fingerprint(path: Path) -> str:
    """Return a lightweight ``mtime_ns:size`` revision fingerprint for *path*."""
    try:
        st = path.stat()
    except OSError:
        return ""
    return f"{st.st_mtime_ns}:{st.st_size}"


class RevisionSliceTracker:
    """Track and coalesce line-range slices keyed by ``(canonical_path, revision_fingerprint)``."""

    def __init__(self) -> None:
        self._revisions: dict[str, str] = {}
        self._intervals: dict[tuple[str, str], list[tuple[int, int]]] = {}

    def add_slice(
        self,
        canonical_path: str,
        revision_fingerprint: str,
        start: int,
        end: int,
    ) -> tuple[list[tuple[int, int]], bool]:
        """Record ``[start, end]`` for *(canonical_path, revision_fingerprint)*.

        Returns ``(coalesced_intervals, superseded)`` where *superseded* is True
        if an older revision's intervals for *canonical_path* were invalidated.
        """
        lo, hi = (start, end) if start <= end else (end, start)
        superseded = False
        prev_rev = self._revisions.get(canonical_path)
        if prev_rev is not None and prev_rev != revision_fingerprint:
            self._intervals.pop((canonical_path, prev_rev), None)
            superseded = True
        self._revisions[canonical_path] = revision_fingerprint
        key = (canonical_path, revision_fingerprint)
        existing = list(self._intervals.get(key, []))
        existing.append((lo, hi))
        existing.sort()
        merged: list[tuple[int, int]] = []
        for s, e in existing:
            if merged and s <= merged[-1][1] + 1:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        self._intervals[key] = merged
        return list(merged), superseded

    def get_intervals(self, canonical_path: str, revision_fingerprint: str) -> list[tuple[int, int]]:
        """Return coalesced intervals for *(canonical_path, revision_fingerprint)*."""
        return list(self._intervals.get((canonical_path, revision_fingerprint), []))


def compute_snippet_minihash(path: str | Path, start: int, end: int) -> str:
    """Compute a 6-byte BLAKE2b hex digest over lines ``start..end`` (1-based inclusive)."""
    import hashlib

    p = Path(path)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    lo = max(1, start)
    hi = max(lo, end)
    snippet = "".join(lines[lo - 1 : hi]).encode("utf-8")
    return hashlib.blake2b(snippet, digest_size=6).hexdigest()


def check_slice_status(path: str | Path, start: int, end: int, expected_hash: str) -> str:
    """Return ``'OK'``, ``'STALE'``, or ``'BROKEN'`` for a tracked ``(path, start, end)`` slice."""

    p = Path(path)
    try:
        if not p.is_file():
            return "BROKEN"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    except OSError:
        return "BROKEN"
    if start < 1 or len(lines) < end:
        return "STALE"
    import hashlib as _hashlib

    lo = max(1, start)
    hi = max(lo, end)
    current = _hashlib.blake2b("".join(lines[lo - 1 : hi]).encode("utf-8"), digest_size=6).hexdigest()
    return "OK" if current == expected_hash else "STALE"
