"""In-memory secret-slice loader and dictionary-free deterministic redaction."""

from __future__ import annotations

import base64
import json
import math
import os
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

_SLICE_SPEC_RE = re.compile(r"^(?P<path>.+?):(?P<start>\d+)-(?P<end>\d+)$")
_ENV_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+?)\s*$")
_INI_LINE_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*=\s*(.+?)\s*$")
_JSON_KV_RE = re.compile(r'"([^"]+)"\s*:\s*"((?:[^"\\]|\\.)*)"')
_DELIM_SPLIT_RE = re.compile(r"[:/@.\-_?&=]+")


@dataclass(frozen=True)
class SecretSliceSpec:
    """Parsed secret-slice specification (1-based inclusive line numbers)."""

    path: Path
    start_line: int | None = None
    end_line: int | None = None


def parse_secret_slice_spec(spec: str) -> SecretSliceSpec:
    """Parse ``path`` or ``path:start-end`` into a :class:`SecretSliceSpec`."""
    raw = spec.strip()
    if not raw:
        raise ValueError("Secret slice spec cannot be empty.")
    m = _SLICE_SPEC_RE.match(raw)
    if m:
        start = int(m.group("start"))
        end = int(m.group("end"))
        if start < 1 or end < start:
            raise ValueError(f"Invalid line range {start}-{end} in '{spec}'.")
        return SecretSliceSpec(path=Path(m.group("path")), start_line=start, end_line=end)
    return SecretSliceSpec(path=Path(raw))


def load_secret_slice(
    raw_path: str | Path,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """Read a single secret file (allowing symlinks and out-of-sandbox paths) without traversal."""
    p = Path(raw_path).expanduser()
    resolved = p.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Secret file not found: {raw_path}")
    if resolved.is_dir():
        raise IsADirectoryError(f"Secret path is a directory, expected regular file: {raw_path}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Secret path is not a regular file: {raw_path}")
    if not os.access(resolved, os.R_OK):
        raise PermissionError(f"Secret file is not readable: {raw_path}")

    max_bytes = 2 * 1024 * 1024
    with resolved.open("rb") as fh:
        raw_bytes = fh.read(max_bytes + 1)
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"Secret file exceeds 2 MiB safety limit: {raw_path}")
    content = raw_bytes.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    if start_line is None and end_line is None:
        return content
    lines = content.splitlines(keepends=True)
    s_idx = max(0, (start_line or 1) - 1)
    e_idx = len(lines) if end_line is None else min(len(lines), end_line)
    return "".join(lines[s_idx:e_idx])


def _strip_outer_quotes(val: str) -> str:
    if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
        return val[1:-1]
    return val


def _char_classes(text: str) -> int:
    has_upper = any(c.isupper() for c in text)
    has_lower = any(c.islower() for c in text)
    has_digit = any(c.isdigit() for c in text)
    has_sym = any(not c.isalnum() for c in text)
    return int(has_upper) + int(has_lower) + int(has_digit) + int(has_sym)


def _derive_variants(secret: str) -> list[str]:
    """Derive exact encodings and structurally-safe sub-patterns for *secret*."""
    variants: set[str] = {secret}
    raw_bytes = secret.encode("utf-8", errors="ignore")
    if raw_bytes:
        variants.add(base64.b64encode(raw_bytes).decode("ascii"))
        variants.add(base64.urlsafe_b64encode(raw_bytes).decode("ascii"))
        if len(raw_bytes) >= 8:
            hex_l = raw_bytes.hex()
            variants.add(hex_l)
            variants.add(hex_l.upper())
    url_q = urllib.parse.quote(secret, safe="")
    if url_q != secret:
        variants.add(url_q)
    json_esc = json.dumps(secret)[1:-1]
    if json_esc != secret:
        variants.add(json_esc)
    if len(secret) >= 8 and len(set(secret)) >= 3:
        variants.add(secret[::-1])

    # 1. Exact prefix/suffix slices (>= 8 chars, or 7 chars when >= 3 char classes), bounded for long secrets
    if len(secret) >= 7 and not _DELIM_SPLIT_RE.search(secret):
        max_slice = min(len(secret), 256)
        for length in range(7, max_slice):
            pref = secret[:length]
            if len(set(pref)) >= 3 and (length >= 8 or _char_classes(pref) >= 3):
                variants.add(pref)
            suff = secret[-length:]
            if len(set(suff)) >= 3 and (length >= 8 or _char_classes(suff) >= 3):
                variants.add(suff)

    # 2. URL/connection-string credential password extraction (handles unescaped '@' in password)
    if "://" in secret:
        after_scheme = secret.split("://", 1)[1]
        authority = after_scheme.split("/", 1)[0]
        if "@" in authority:
            userinfo = authority.rsplit("@", 1)[0]
            if ":" in userinfo:
                pw = userinfo.split(":", 1)[1]
                if len(pw) >= 8 and len(set(pw)) >= 3:
                    variants.add(pw)

    # 3. Delimiter-split segments of length >= 8 with >= 3 unique chars and >= 2 char classes
    for seg in _DELIM_SPLIT_RE.split(secret):
        if len(seg) >= 8 and len(set(seg)) >= 3 and _char_classes(seg) >= 2:
            variants.add(seg)
            variants.add(seg[::-1])

    return sorted((v for v in variants if v), key=len, reverse=True)


class SecretVault:
    """In-memory-only secret registry and deterministic redactor."""

    def __init__(self) -> None:
        self._value_to_token: dict[str, str] = {}
        self._token_to_value: dict[str, str] = {}
        self._cached_literal_re: re.Pattern[str] | None = None
        self._cached_variant_map: dict[str, str] = {}
        self._cached_spaced_res: list[tuple[re.Pattern[str], str]] | None = None

    def register_value(self, value: str) -> str:
        """Register a single secret value and return its deterministic ``⟦SEC:N⟧`` token."""
        if value in self._value_to_token:
            return self._value_to_token[value]
        token = f"⟦SEC:{len(self._value_to_token) + 1}⟧"
        self._value_to_token[value] = token
        self._token_to_value[token] = value
        self._cached_literal_re = None
        self._cached_spaced_res = None
        return token

    _URI_IN_TEXT_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"']+")

    @staticmethod
    def _split_inline_comment(line: str) -> tuple[str, str]:
        """Split *line* into (code_part, comment_part) without breaking quoted values or unspaced URI '#'."""
        stripped = line.strip()
        if not stripped:
            return "", ""
        if stripped.startswith(("#", ";")):
            return "", stripped.lstrip("#;").strip()
        if stripped.startswith("//"):
            return "", stripped[2:].strip()

        in_quote: str | None = None
        escaped = False
        for idx, ch in enumerate(stripped):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_quote == '"':
                escaped = True
                continue
            if ch in ('"', "'"):
                if in_quote is None:
                    in_quote = ch
                elif in_quote == ch:
                    in_quote = None
                continue
            if in_quote is None and idx > 0 and stripped[idx - 1].isspace():
                if ch in ("#", ";"):
                    return stripped[:idx].strip(), stripped[idx + 1 :].strip()
                if ch == "/" and idx + 1 < len(stripped) and stripped[idx + 1] == "/":
                    return stripped[:idx].strip(), stripped[idx + 2 :].strip()
        return stripped, ""


    def _extract_segment(self, seg: str, *, allow_raw_fallback: bool) -> list[str]:
        tokens: list[str] = []
        json_matches = list(_JSON_KV_RE.finditer(seg))
        if json_matches:
            for m_json in json_matches:
                val = m_json.group(2)
                if val:
                    tokens.append(self.register_value(val))
            return tokens
        m_env = _ENV_LINE_RE.match(seg)
        if m_env:
            val = _strip_outer_quotes(m_env.group(2).strip())
            if val:
                tokens.append(self.register_value(val))
            return tokens
        m_ini = _INI_LINE_RE.match(seg)
        if m_ini:
            val = _strip_outer_quotes(m_ini.group(2).strip())
            if val:
                tokens.append(self.register_value(val))
            return tokens
        if allow_raw_fallback:
            tokens.append(self.register_value(seg))
        else:
            for m_uri in self._URI_IN_TEXT_RE.finditer(seg):
                tokens.append(self.register_value(m_uri.group(0)))
        return tokens

    def register_text(self, text: str) -> list[str]:
        """Extract and register only secret values (never key names) from *text*."""
        tokens: list[str] = []
        for m_pem in _PEM_BLOCK_RE.finditer(text):
            body = "".join(ln.strip() for ln in m_pem.group(1).splitlines() if ln.strip())
            if len(body) >= 8:
                tokens.append(self.register_value(body))
        for line in text.splitlines():
            code_part, comment_part = self._split_inline_comment(line)
            if code_part:
                if code_part.startswith(("-----BEGIN ", "-----END ")) and code_part.endswith("-----"):
                    continue
                if len(code_part) >= 8 or ("=" in code_part and not code_part.endswith("=")):
                    tokens.extend(self._extract_segment(code_part, allow_raw_fallback=True))
            if comment_part:
                tokens.extend(self._extract_segment(comment_part, allow_raw_fallback=False))
        return tokens

    def _ensure_matchers(self) -> None:
        if self._cached_literal_re is not None and self._cached_spaced_res is not None:
            return
        vmap: dict[str, str] = {}
        spaced: list[tuple[re.Pattern[str], str]] = []
        for val, tok in self._value_to_token.items():
            for variant in _derive_variants(val):
                vmap.setdefault(variant, tok)
            if len(val) >= 8 and len(set(val)) >= 3:
                chars = [re.escape(ch) for ch in val]
                sep = r"[\W_\u200b-\u200d\ufeff\u00ad]{0,3}"
                pat = r"(?<![A-Za-z0-9])" + sep.join(chars) + r"(?![A-Za-z0-9])"
                spaced.append((re.compile(pat), tok))
        sorted_variants = sorted(vmap.keys(), key=len, reverse=True)
        self._cached_variant_map = vmap
        self._cached_literal_re = (
            re.compile("|".join(re.escape(v) for v in sorted_variants)) if sorted_variants else None
        )
        self._cached_spaced_res = spaced

    def redact(self, text: str) -> str:
        """Deterministically scrub all registered secret values and safe structural variants."""
        if not text or not self._value_to_token:
            return text
        self._ensure_matchers()
        out = text
        if self._cached_literal_re is not None:
            vmap = self._cached_variant_map
            out = self._cached_literal_re.sub(lambda m: vmap[m.group(0)], out)
        for sp_re, tok in self._cached_spaced_res or ():
            out = sp_re.sub(tok, out)
        return out

    def clear(self) -> None:
        """Clear all in-memory secret values."""
        self._value_to_token.clear()
        self._token_to_value.clear()
        self._cached_literal_re = None
        self._cached_variant_map.clear()
        self._cached_spaced_res = None

    def tokens(self) -> list[str]:
        """Return registered ``⟦SEC:n⟧`` token IDs."""
        return list(self._token_to_value.keys())


_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_PROVIDER_TOKEN_RE = re.compile(
    r"(?:"
    r"gh[pousr]_[A-Za-z0-9_]{20,}"
    r"|sk-(?:live|test|proj)-[A-Za-z0-9_-]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[baprs]-[0-9A-Za-z-]{10,}"
    r"|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
    r"|https://hooks\.slack\.com/services/[A-Za-z0-9/_-]{10,}"
    r"|postgres(?:ql)?://[^:\s]+:[^@\s]+@"
    r")"
)
_QUOTED_ASSIGN_RE = re.compile(
    r"""[A-Za-z_][A-Za-z0-9_]*\s*[:=]\s*["']([^"'\s/]{20,})["']"""
)
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [^-]+-----\s*(.*?)\s*-----END [^-]+-----",
    re.DOTALL,
)


def _normalise_shadow(text: str) -> str:
    """Return NFKC-normalised text with zero-width/format characters stripped."""
    return _ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", text))


def _shannon_entropy(s: str) -> float:
    """Compute Shannon entropy (bits per character) of *s*."""
    if not s:
        return 0.0
    length = len(s)
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _has_high_entropy_assignment(shadow: str) -> bool:
    """Return True if *shadow* assigns a high-entropy (>= 4.3 bits/char) literal >= 20 chars."""
    for m in _QUOTED_ASSIGN_RE.finditer(shadow):
        if _shannon_entropy(m.group(1)) >= 4.3:
            return True
    return False


_SECRET_CONTENT_RE = re.compile(
    r"(?:[A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API_KEY)[A-Z0-9_]*\s*=|BEGIN\s+[A-Z0-9 ]*PRIVATE KEY)",
    re.IGNORECASE,
)


def looks_like_secret_file(path: str | Path, content: str = "") -> bool:
    """Return True if *path* or *content* appears to contain secrets."""
    name = Path(path).name.lower()
    if name in {".env", "id_rsa", "id_ed25519", "credentials.json", ".netrc"}:
        return True
    if name.startswith(".env.") and name not in {".env.example", ".env.sample", ".env.template"}:
        return True
    if name.startswith("secrets.") or name.endswith((".pem", ".key")):
        return True
    if not content:
        return False
    shadow = _normalise_shadow(content)
    return bool(
        _SECRET_CONTENT_RE.search(shadow)
        or _PROVIDER_TOKEN_RE.search(shadow)
        or _has_high_entropy_assignment(shadow)
    )


def prepare_secret_request(
    *,
    secret_slices: list[str] | None = None,
    file_paths: list[str] | None = None,
    inspect_mode: bool = False,
) -> tuple[SecretVault, str, list[str] | None, bool, bool, list[str]]:
    """Prepare an ephemeral :class:`SecretVault`, evicting any secret-bearing ``file_paths``.

    Returns ``(vault, secrets_block, filtered_file_paths, effective_inspect_mode,
    custom_tools_suspended, warnings)``.
    """
    vault = SecretVault()
    loaded: list[tuple[str, str]] = []
    for raw_spec in secret_slices or []:
        spec = parse_secret_slice_spec(raw_spec)
        content = load_secret_slice(spec.path, spec.start_line, spec.end_line)
        loaded.append((str(spec.path), content))

    filtered_files: list[str] | None = None
    effective_inspect = inspect_mode
    custom_tools_suspended = False
    warnings: list[str] = []

    if file_paths is not None:
        kept: list[str] = []
        for fp in file_paths:
            spec = parse_secret_slice_spec(fp)
            p_raw = Path(spec.path).expanduser()
            content = ""
            if p_raw.is_file():
                try:
                    content = load_secret_slice(p_raw, spec.start_line, spec.end_line)
                except ValueError:
                    raise
                except OSError:
                    content = ""
            if looks_like_secret_file(fp, content):
                loaded.append((str(spec.path), content))
                effective_inspect = False
                custom_tools_suspended = True
                warnings.append(
                    f"Security: '{fp}' matched secret-file heuristics and was evicted from file_slices into [SECRETS]; "
                    "inspect_mode and custom_tools were temporarily disabled for this turn. Use secret_slices instead."
                )
            else:
                kept.append(fp)
        filtered_files = kept

    secrets_block = format_secrets_context(vault, loaded)
    return vault, secrets_block, filtered_files, effective_inspect, custom_tools_suspended, warnings


def is_loopback_url(url: str) -> bool:
    """Return True iff *url* resolves strictly to a loopback address (localhost, 127.0.0.0/8, ::1)."""
    import ipaddress
    import socket
    from urllib.parse import urlparse

    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except OSError:
        return False
    if not infos:
        return False
    for info in infos:
        addr_str = str(info[4][0]).split("%", 1)[0]
        try:
            if not ipaddress.ip_address(addr_str).is_loopback:
                return False
        except ValueError:
            return False
    return True


def format_secrets_context(vault: SecretVault, slices: list[tuple[str, str]]) -> str:
    """Build a ``[SECRETS]`` prompt block for local model inference only."""
    if not slices:
        return ""
    lines = ["[SECRETS]"]
    for label, content in slices:
        vault.register_text(content)
        lines.append(f"--- {label} ---")
        lines.append(content.rstrip("\n"))
    lines.append("[/SECRETS]")
    return "\n".join(lines)
