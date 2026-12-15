"""Unit tests for in-memory secret-slice loading and dictionary-free redaction."""

from __future__ import annotations

import base64
import secrets as py_secrets
import urllib.parse
from pathlib import Path

import pytest

from llama_mcp_bridge.secrets import (
    SecretVault,
    format_secrets_context,
    load_secret_slice,
    parse_secret_slice_spec,
)


def test_load_secret_slice_symlinks_out_of_sandbox_and_ranges(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    secret_file = outside_dir / ".env.prod"
    secret_file.write_text("LINE1=a\nLINE2=b\nLINE3=c\nLINE4=d\n", encoding="utf-8", newline="\n")

    # Symlink inside workspace pointing outside
    link = ws / ".env"
    link.symlink_to(secret_file)

    assert "LINE2=b" in load_secret_slice(link)
    assert load_secret_slice(secret_file, start_line=2, end_line=3) == "LINE2=b\nLINE3=c\n"

    crlf_file = outside_dir / ".env.crlf"
    crlf_file.write_bytes(b"LINE1=a\r\nLINE2=b\r\nLINE3=c\r\nLINE4=d\r\n")
    assert load_secret_slice(crlf_file, start_line=2, end_line=3) == "LINE2=b\nLINE3=c\n"

    spec = parse_secret_slice_spec(f"{link}:2-3")
    assert spec.start_line == 2
    assert spec.end_line == 3

    with pytest.raises(IsADirectoryError):
        load_secret_slice(outside_dir)
    with pytest.raises(FileNotFoundError):
        load_secret_slice(outside_dir / "missing.env")


def test_secret_vault_key_preserving_and_collision_safe_redaction() -> None:
    vault = SecretVault()
    vault.register_text('ADMIN_PASSWORD="bfdkbdshjf########"\nexport DB_URL=postgres://user:P@ssW0rd99@localhost:5432/app\n')

    sample = (
        "##### Headings\n"
        "######## divider\n"
        "Connect to postgres on localhost using password.\n"
        "ADMIN_PASSWORD=bfdkbdshjf########\n"
        "Partial leak: bfdkbdshjf\n"
        f"B64: {base64.b64encode(b'bfdkbdshjf########').decode('ascii')}\n"
        f"URL: {urllib.parse.quote('bfdkbdshjf########', safe='')}\n"
    )
    redacted = vault.redact(sample)
    assert "##### Headings" in redacted
    assert "######## divider" in redacted
    assert "Connect to postgres on localhost using password." in redacted
    assert "ADMIN_PASSWORD=⟦SEC:1⟧" in redacted
    assert "Partial leak: ⟦SEC:1⟧" in redacted
    assert "bfdkbdshjf" not in redacted
    assert "B64: ⟦SEC:1⟧" in redacted
    assert "URL: ⟦SEC:1⟧" in redacted
    # Idempotent re-redaction
    assert vault.redact(redacted) == redacted

    ctx = format_secrets_context(vault, [(".env", "API_KEY=secret_value_123")])
    assert "[SECRETS]" in ctx
    assert "[/SECRETS]" in ctx

    # JSON & INI key-preserving extraction
    vault2 = SecretVault()
    vault2.register_text('{"api_token": "tok_AbCdEfGh1234"}\n; comment\nplain_secret_line_xyz\n')
    assert vault2.redact('{"api_token": "tok_AbCdEfGh1234"}') == '{"api_token": "⟦SEC:1⟧"}'


_gh_tok = "ghp" + "_" + py_secrets.token_urlsafe(24)
_stripe_tok = "sk" + "_live_" + py_secrets.token_hex(16)
_slack_tail = py_secrets.token_hex(12)
_slack_url = "https://hooks." + "slack.com/services/T00000000/B00000000/" + _slack_tail


@pytest.mark.parametrize(
    ("env_line", "leak_text", "must_preserve", "must_scrub"),
    [
        ("ADMIN_PASSWORD=bfdkbdshjf########", "##### H\n########\nADMIN_PASSWORD=bfdkbdshjf", "##### H", "bfdkbdshjf"),
        ("JWT=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c", "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c", "Bearer ", "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"),
        ("AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "key=", "EXAMPLEKEY"),
        (f"GITHUB_TOKEN={_gh_tok}", f"auth {_gh_tok}", "auth ", _gh_tok[:14]),
        (f"STRIPE_KEY={_stripe_tok}", _stripe_tok, "", _stripe_tok[:16]),
        ("DB_URL=postgres://admin:S3cr3tP@ss!@db.internal:5432/prod", "postgres localhost S3cr3tP@ss!", "postgres localhost", "S3cr3tP@ss!"),
        (f"SLACK_WEBHOOK={_slack_url}", _slack_url, "", _slack_tail),
        ('{"client_secret": "cs_99887766554433221100aabbccddeeff"}', "secret=cs_99887766554433221100aabbccddeeff", "secret=", "cs_99887766554433221100aabbccddeeff"),
        ("smtp_pass = 'MailPass!987654'", "smtp_pass=MailPass!987654", "smtp_pass=", "MailPass!987654"),
        ("RAW_TOKEN=AbCdEfGh12345678", f"b64={base64.b64encode(b'AbCdEfGh12345678').decode('ascii')}", "b64=", "AbCdEfGh12345678"),
        ("URL_SECRET=p@ss#word$9988", f"q={urllib.parse.quote('p@ss#word$9988', safe='')}", "q=", "p%40ss%23word%249988"),
        ("JSON_ESC=val\\\"with\\\\slash", "val\\\"with\\\\slash", "", "val\\\"with\\\\slash"),
    ],
)
def test_secret_vault_evil_inputs_and_collision_safety(
    env_line: str, leak_text: str, must_preserve: str, must_scrub: str
) -> None:
    vault = SecretVault()
    vault.register_text(env_line)
    out = vault.redact(leak_text)
    if must_preserve:
        assert must_preserve in out
    assert must_scrub not in out
    assert "⟦SEC:1⟧" in out


def test_secret_vault_generated_real_world_keys() -> None:
    api_key = "sk" + "_live_" + py_secrets.token_urlsafe(24)
    hex_secret = py_secrets.token_hex(20)
    vault = SecretVault()
    vault.register_text(f"API_KEY={api_key}\nSIGNING_KEY={hex_secret}\n")

    leaked = f"Header Authorization: Bearer {api_key} | sig={hex_secret}"
    redacted = vault.redact(leaked)
    assert api_key not in redacted
    assert hex_secret not in redacted
    assert "⟦SEC:1⟧" in redacted
    assert "⟦SEC:2⟧" in redacted


def test_looks_like_secret_file_and_unsafe_audit_event(tmp_path: Path) -> None:
    from llama_mcp_bridge.enterprise.audit import AuditLogger
    from llama_mcp_bridge.secrets import looks_like_secret_file

    assert looks_like_secret_file(".env") is True
    assert looks_like_secret_file(".env.prod") is True
    assert looks_like_secret_file(".env.example") is False
    assert looks_like_secret_file(".env.sample") is False
    assert looks_like_secret_file("server.key") is True
    assert looks_like_secret_file("config.py", "API_KEY=xyz") is True
    assert looks_like_secret_file("app.py", "x = 1\n") is False

    logger = AuditLogger(log_path=tmp_path / "audit.jsonl")
    try:
        ev = logger.record_unsafe_secret_usage(
            evicted_tokens=["⟦SEC:1⟧"],
            penalties=["inspect_mode=False", "custom_tools_suspended=True"],
            workspace=str(tmp_path),
        )
        assert ev["event"] == "unsafe_secret_in_file_slice"
        assert ev["evicted_tokens"] == ["⟦SEC:1⟧"]
    finally:
        logger.close()


def test_prepare_secret_request_eviction_penalties_and_hygiene_redaction(tmp_path: Path) -> None:
    from llama_mcp_bridge.hygiene import clean_mcp_output
    from llama_mcp_bridge.secrets import prepare_secret_request

    env_file = tmp_path / ".env"
    env_file.write_text("ADMIN_PASSWORD=bfdkbdshjf########\n", encoding="utf-8")
    app_file = tmp_path / "app.py"
    app_file.write_text("print('hi')\n", encoding="utf-8")

    vault, block, filtered, eff_inspect, suspended, warns = prepare_secret_request(
        file_paths=[str(env_file), str(app_file)],
        inspect_mode=True,
    )
    try:
        assert filtered == [str(app_file)]
        assert eff_inspect is False
        assert suspended is True
        assert len(warns) == 1
        assert "evicted" in warns[0]
        assert "[SECRETS]" in block
        cleaned = clean_mcp_output("##### Heading\nADMIN_PASSWORD=bfdkbdshjf########", include_audit_notice=False, secret_vault=vault)
        assert "##### Heading" in cleaned
        assert "ADMIN_PASSWORD=⟦SEC:1⟧" in cleaned
        assert "bfdkbdshjf" not in cleaned
    finally:
        vault.clear()


def test_ask_preset_end_to_end_secret_redaction_and_eviction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import patch

    from llama_mcp_bridge.bridge import ask_preset

    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_ini = {tmp_path / 'models.ini'}\nport = 8080\n",
        encoding="utf-8",
    )
    gguf = tmp_path / "digest.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    (tmp_path / "models.ini").write_text(
        f"[*]\n\n[digest]\nmodel = {gguf}\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text("ADMIN_PASSWORD=bfdkbdshjf########\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    with patch(
        "llama_mcp_bridge.bridge.query_llama",
        return_value="##### Result\nADMIN_PASSWORD=bfdkbdshjf########",
    ):
        out = ask_preset(
            preset="digest",
            prompt="Check config",
            file_paths=[str(env_file)],
            inspect_mode=True,
        )
    assert "bfdkbdshjf" not in out
    assert "ADMIN_PASSWORD=⟦SEC:1⟧" in out
    assert "##### Result" in out
    assert "evicted" in out


def test_ask_preset_secret_slices_blocks_render_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import patch

    from llama_mcp_bridge.bridge import ask_preset

    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_ini = {tmp_path / 'models.ini'}\nport = 8080\n",
        encoding="utf-8",
    )
    gguf = tmp_path / "digest.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    (tmp_path / "models.ini").write_text(
        f"[*]\n\n[digest]\nmodel = {gguf}\nmodalities_in = text\nmodalities_out = text\n",
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text("ADMIN_PASSWORD=bfdkbdshjf########\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    with patch("llama_mcp_bridge.bridge.query_llama") as mock_query:
        out = ask_preset(
            preset="digest",
            prompt="Render this",
            secret_slices=[str(env_file)],
            render_paths=["doc.pdf"],
        )
    mock_query.assert_not_called()
    assert "multimodal output (render_paths) is disabled" in out


def test_ask_preset_secret_slices_blocks_audio_output_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import patch

    from llama_mcp_bridge.bridge import ask_preset

    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_ini = {tmp_path / 'models.ini'}\nport = 8080\n",
        encoding="utf-8",
    )
    gguf = tmp_path / "tts.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    (tmp_path / "models.ini").write_text(
        f"[*]\n\n[tts]\nmodel = {gguf}\nmodalities_in = text\nmodalities_out = audio\n",
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text("ADMIN_PASSWORD=bfdkbdshjf########\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    with patch("llama_mcp_bridge.bridge._query_llama_tts") as mock_tts:
        out = ask_preset(
            preset="tts",
            prompt="Speak",
            secret_slices=[str(env_file)],
            output_path="out.wav",
        )
    mock_tts.assert_not_called()
    assert "multimodal output" in out.lower()
    assert "disabled" in out.lower()


def test_ask_preset_secret_slices_downgrades_audio_without_output_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import patch

    from llama_mcp_bridge.bridge import ask_preset

    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_ini = {tmp_path / 'models.ini'}\nport = 8080\n",
        encoding="utf-8",
    )
    gguf = tmp_path / "tts.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    (tmp_path / "models.ini").write_text(
        f"[*]\n\n[tts]\nmodel = {gguf}\nmodalities_in = text\nmodalities_out = audio\n",
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text("ADMIN_PASSWORD=bfdkbdshjf########\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    with (
        patch("llama_mcp_bridge.bridge._query_llama_tts") as mock_tts,
        patch(
            "llama_mcp_bridge.bridge.query_llama",
            return_value="ADMIN_PASSWORD=bfdkbdshjf########",
        ) as mock_query,
    ):
        out = ask_preset(
            preset="tts",
            prompt="Speak",
            secret_slices=[str(env_file)],
        )
    mock_tts.assert_not_called()
    mock_query.assert_called_once()
    assert "[Security notice: multimodal output disabled because secret_slices are active]" in out
    assert "bfdkbdshjf" not in out
    assert "ADMIN_PASSWORD=⟦SEC:1⟧" in out


def test_ask_preset_file_paths_eviction_drops_audio_and_output_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import patch

    from llama_mcp_bridge.bridge import ask_preset

    (tmp_path / "bridge.ini").write_text(
        f"[bridge]\nworkspace = {tmp_path}\nmodels_ini = {tmp_path / 'models.ini'}\nport = 8080\n",
        encoding="utf-8",
    )
    gguf = tmp_path / "tts.gguf"
    gguf.write_bytes(b"GGUF" + b"\x00" * 32)
    (tmp_path / "models.ini").write_text(
        f"[*]\n\n[tts]\nmodel = {gguf}\nmodalities_in = text\nmodalities_out = audio\n",
        encoding="utf-8",
    )
    env_file = tmp_path / ".env"
    env_file.write_text("ADMIN_PASSWORD=bfdkbdshjf########\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_HOME", str(tmp_path))

    with (
        patch("llama_mcp_bridge.bridge._query_llama_tts") as mock_tts,
        patch(
            "llama_mcp_bridge.bridge.query_llama",
            return_value="ADMIN_PASSWORD=bfdkbdshjf########",
        ) as mock_query,
    ):
        out = ask_preset(
            preset="tts",
            prompt="Speak",
            file_paths=[str(env_file)],
            output_path="out.wav",
        )
    mock_tts.assert_not_called()
    mock_query.assert_called_once()
    assert "Security: multimodal output disabled due to secret-bearing file in file_paths." in out
    assert "bfdkbdshjf" not in out
    assert "ADMIN_PASSWORD=⟦SEC:1⟧" in out


def test_secret_vault_minified_json_inline_comments_and_commented_secrets() -> None:
    """Verify multi-pair JSON, inline comment @ isolation, unspaced URI #, and commented-out secrets."""
    from llama_mcp_bridge.secrets import SecretVault

    vault = SecretVault()
    payload = (
        '{"api_key": "secret_json_one", "db_pass": "secret_json_two"}\n'
        "DATABASE_URL=postgres://admin:S3cr3tP@ss!@db.internal:5432/prod # alert ops@example.com\n"
        "URI_HASH=postgres://user:p#ss@w0rd@db2.internal:5432/prod\n"
        "# OLD_API_KEY=sk_old_secret_999\n"
        "HOST=ok # backup: postgres://admin:BackupPass@db3.internal/prod\n"
    )
    tokens = vault.register_text(payload)
    assert len(tokens) >= 6

    redacted = vault.redact(
        "secret_json_one secret_json_two S3cr3tP@ss! p#ss@w0rd sk_old_secret_999 BackupPass db.internal ops@example.com"
    )
    for raw in ("secret_json_one", "secret_json_two", "S3cr3tP@ss!", "p#ss@w0rd", "sk_old_secret_999", "BackupPass"):
        assert raw not in redacted
    assert "db.internal" in redacted
    assert "ops@example.com" in redacted


def test_secret_smuggling_detection_and_egress_variants(tmp_path: Path) -> None:
    """Verify slice smuggling detection (NFKC, provider prefixes, entropy) and egress variant redaction."""
    import secrets as py_secrets

    from llama_mcp_bridge.secrets import SecretVault, looks_like_secret_file, prepare_secret_request

    # 1. Smuggling in ordinary .py/.txt files
    tok_gh = "ghp" + "_" + py_secrets.token_urlsafe(20).replace("-", "A")[:22]
    smuggled_py = tmp_path / "helper.py"
    smuggled_py.write_text(f'TOKEN = "{tok_gh}"\n', encoding="utf-8")
    assert looks_like_secret_file(smuggled_py, smuggled_py.read_text(encoding="utf-8"))

    # Fullwidth NFKC homoglyph + zero-width padding
    homoglyph = "ＡＰＩ\u200b＿ＫＥＹ=super_secret_val_123"
    assert looks_like_secret_file(tmp_path / "notes.txt", homoglyph)

    # High-entropy quoted assignment vs normal path/prose
    high_ent = 'x = "9aB7cD5eF3gH1iJ8kL6mN4oP2qR0sT9uV"'
    assert looks_like_secret_file(tmp_path / "config.py", high_ent)
    assert not looks_like_secret_file(tmp_path / "config.py", 'x = "hello_world_configuration_value"')
    assert not looks_like_secret_file(tmp_path / "config.py", 'path = "/usr/local/share/llama-mcp-bridge/models"')

    # prepare_secret_request evicts smuggled .py file
    vault_req, _, filtered, eff_inspect, suspended, warns = prepare_secret_request(
        file_paths=[str(smuggled_py)],
        inspect_mode=True,
    )
    assert filtered == [] and not eff_inspect and suspended and warns
    assert tok_gh not in vault_req.redact(f"leaked {tok_gh}")

    # 2. Egress variants: hex (lower/upper), reversed, spaced/zero-width, PEM block, 7-char 3-class, cache invalidation
    vault = SecretVault()
    raw_sec = "Bf1kBd9s#!"
    vault.register_value(raw_sec)
    hex_l = raw_sec.encode("utf-8").hex()
    assert raw_sec not in vault.redact(raw_sec)
    assert hex_l not in vault.redact(hex_l)
    assert hex_l.upper() not in vault.redact(hex_l.upper())
    assert raw_sec[::-1] not in vault.redact(raw_sec[::-1])
    assert "B f 1 k B d 9 s # !" not in vault.redact("B f 1 k B d 9 s # !")
    assert "B\u200bf\u200b1\u200bk\u200bB\u200bd\u200b9\u200bs\u200b#\u200b!" not in vault.redact(
        "B\u200bf\u200b1\u200bk\u200bB\u200bd\u200b9\u200bs\u200b#\u200b!"
    )
    # 7-char 3-class prefix
    assert raw_sec[:7] not in vault.redact(raw_sec[:7])

    # Cache invalidation after registering a second secret
    vault.register_value("SecondSecret99!")
    assert "SecondSecret99!" not in vault.redact("SecondSecret99!")

    # PEM block concatenation + header/footer/short-padding exclusion
    pem = "-----BEGIN PRIVATE KEY-----\nAAAA1111BBBB2222\nCCCC3333DDDD4444\nab==\n-----END PRIVATE KEY-----\n"
    vault.register_text(pem)
    assert "AAAA1111BBBB2222CCCC3333DDDD4444ab==" not in vault.redact("AAAA1111BBBB2222CCCC3333DDDD4444ab==")
    assert "AAAA1111BBBB2222" not in vault.redact("AAAA1111BBBB2222")
    preserved = vault.redact("-----BEGIN PRIVATE KEY----- if x == y: pass -----END PRIVATE KEY-----")
    assert "-----BEGIN PRIVATE KEY-----" in preserved
    assert "-----END PRIVATE KEY-----" in preserved
    assert "x == y" in preserved


def test_secret_vault_redacts_prefix_of_long_secret_over_256_chars() -> None:
    """Verify secrets longer than 256 chars still generate bounded prefix/suffix redaction candidates."""
    from llama_mcp_bridge.secrets import SecretVault

    long_secret = "A1b2C3d4" * 40  # 320 chars
    vault = SecretVault()
    vault.register_text(f"API_KEY={long_secret}\n")
    redacted = vault.redact(f"prefix={long_secret[:40]} suffix={long_secret[-40:]}")
    assert long_secret[:40] not in redacted
    assert long_secret[-40:] not in redacted
    assert "⟦SEC:" in redacted


def test_prepare_secret_request_propagates_oversized_file_value_error(tmp_path: Path) -> None:
    """Verify prepare_secret_request propagates ValueError for >2 MiB attachments instead of passing them unscreened."""
    from llama_mcp_bridge.secrets import prepare_secret_request

    big = tmp_path / "huge.txt"
    big.write_bytes(b"x" * (2 * 1024 * 1024 + 16))
    with pytest.raises(ValueError, match="2 MiB"):
        prepare_secret_request(secret_slices=None, file_paths=[str(big)])


def test_secrets_all_edge_branches_and_loopback_url(tmp_path: Path) -> None:
    """Cover edge branches in slice parsing, vault extraction/redaction, entropy, and is_loopback_url."""
    from unittest.mock import patch

    from llama_mcp_bridge.secrets import (
        SecretVault,
        _derive_variants,
        _shannon_entropy,
        format_secrets_context,
        is_loopback_url,
        load_secret_slice,
        parse_secret_slice_spec,
        prepare_secret_request,
    )

    with pytest.raises(ValueError, match="empty"):
        parse_secret_slice_spec("   ")
    with pytest.raises(ValueError, match="Invalid line range"):
        parse_secret_slice_spec("a.env:5-2")

    f = tmp_path / "sample.txt"
    f.write_text("hello\n", encoding="utf-8")
    with patch("pathlib.Path.is_file", return_value=False), pytest.raises(FileNotFoundError, match="regular file"):
        load_secret_slice(f)
    with patch("llama_mcp_bridge.secrets.os.access", return_value=False), pytest.raises(PermissionError):
        load_secret_slice(f)

    assert _derive_variants("") == []
    assert "https://user@host/path" in _derive_variants("https://user@host/path")
    assert "https://user:ab@host/path" in _derive_variants("https://user:ab@host/path")

    vault = SecretVault()
    assert vault.redact("hello") == "hello"
    t1 = vault.register_value("dupSecret12345")
    assert vault.register_value("dupSecret12345") == t1
    assert vault.tokens() == [t1]
    assert SecretVault._split_inline_comment("   ") == ("", "")
    assert SecretVault._split_inline_comment("// cmt") == ("", "cmt")
    assert SecretVault._split_inline_comment('KEY="a\'b"') == ('KEY="a\'b"', "")
    assert SecretVault._split_inline_comment("KEY=val // inline") == ("KEY=val", "inline")

    assert vault._extract_segment('{"k": ""}', allow_raw_fallback=True) == []
    assert vault._extract_segment('EMPTY_KEY=""', allow_raw_fallback=True) == []
    assert len(vault._extract_segment("my.key = SecretVal12345", allow_raw_fallback=True)) == 1
    assert vault._extract_segment('my.key = ""', allow_raw_fallback=True) == []
    vault.register_text("-----BEGIN KEY-----\nabc\n-----END KEY-----")

    empty_vault = SecretVault()
    empty_vault.register_value("")
    assert empty_vault.redact("hello") == "hello"
    assert _shannon_entropy("") == 0.0
    assert format_secrets_context(vault, []) == ""

    # prepare_secret_request with missing file and OSError on load_secret_slice
    _, _, kept1, _, _, _ = prepare_secret_request(file_paths=[str(tmp_path / "missing.txt")])
    assert kept1 == [str(tmp_path / "missing.txt")]
    with patch("llama_mcp_bridge.secrets.load_secret_slice", side_effect=OSError("io err")):
        _, _, kept2, _, _, _ = prepare_secret_request(file_paths=[str(f)])
    assert kept2 == [str(f)]

    # is_loopback_url edge cases
    assert is_loopback_url("") is False
    assert is_loopback_url("http://localhost:8080") is True
    with patch("socket.getaddrinfo", side_effect=OSError("dns fail")):
        assert is_loopback_url("http://local.test:8080") is False
    with patch("socket.getaddrinfo", return_value=[]):
        assert is_loopback_url("http://local.test:8080") is False
    with patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 0))]):
        assert is_loopback_url("http://local.test:8080") is True
    with patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("10.0.0.1", 0))]):
        assert is_loopback_url("http://local.test:8080") is False
    with patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("not-an-ip", 0))]):
        assert is_loopback_url("http://local.test:8080") is False
