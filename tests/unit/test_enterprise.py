"""Unit tests for enterprise/probes.py (B21) and enterprise/tenant.py (B22)."""

from __future__ import annotations

import builtins
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from llama_mcp_bridge.enterprise.probes import check_readiness
from llama_mcp_bridge.enterprise.tenant import advisory_file_lock


def test_b21_check_readiness_catches_exceptions_and_returns_503() -> None:
    """B21: check_readiness must catch health_check() exceptions and return 503."""

    def _boom() -> tuple[bool, str]:
        raise RuntimeError("supervisor crashed")

    code, payload = check_readiness(_boom)
    assert code == 503
    assert payload["status"] == "error"
    assert "supervisor crashed" in payload["reason"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only msvcrt advisory file lock")
def test_b22_advisory_file_lock_windows_initializes_empty_file(tmp_path: Path) -> None:
    """B22: On Windows, advisory_file_lock must ensure >=1 byte before msvcrt.locking."""
    lock_file = tmp_path / "empty.lock"
    fake_msvcrt = types.SimpleNamespace(LK_LOCK=1, LK_UNLCK=0, locking=MagicMock())
    real_import = builtins.__import__

    def _fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "msvcrt":
            return fake_msvcrt
        return real_import(name, *args, **kwargs)  # type: ignore[arg-type]

    with (
        patch("builtins.__import__", side_effect=_fake_import),
        advisory_file_lock(lock_file),
    ):
        assert lock_file.stat().st_size >= 1

    assert fake_msvcrt.locking.call_count == 2


def test_s9_audit_hashes_files_accessed_and_n14_enterprise_exports(tmp_path: Path) -> None:
    """S9: AuditLogger hashes files_accessed; N14: enterprise.__all__ exports submodules."""
    import llama_mcp_bridge.enterprise as ent
    from llama_mcp_bridge.enterprise.audit import AuditLogger

    assert hasattr(ent, "audit")
    assert hasattr(ent, "probes")
    assert hasattr(ent, "tenant")

    logger = AuditLogger(tmp_path / "audit.jsonl")
    try:
        entry = logger.record(
            request_id="r1",
            workspace=str(tmp_path),
            tenant="t1",
            tool="ask_digest",
            preset="digest",
            input_text="hello",
            files_accessed=["/secret/dir/file.py"],
            duration_ms=1.0,
            status="ok",
        )
    finally:
        logger.close()

    assert entry["files_accessed"] != ["/secret/dir/file.py"]
    assert len(entry["files_accessed"][0]) == 16


def test_enterprise_probes_af_unix_and_watchdog_loop() -> None:
    """Exercise sd_notify AF_UNIX/OSError paths and start_watchdog_loop explicit interval_s."""
    import socket
    import threading
    from unittest.mock import MagicMock, patch

    from llama_mcp_bridge.enterprise.probes import sd_notify, start_watchdog_loop

    mock_sock = MagicMock()
    mock_sock.__enter__.return_value = mock_sock
    with (
        patch.object(socket, "AF_UNIX", 1, create=True),
        patch.object(socket, "socket", return_value=mock_sock),
    ):
        assert sd_notify("READY=1", notify_socket="@abstract_sock") is True
        mock_sock.connect.assert_called_once_with("\0abstract_sock")
        mock_sock.sendall.assert_called_once_with(b"READY=1")

    err_sock = MagicMock()
    err_sock.__enter__.return_value = err_sock
    err_sock.connect.side_effect = OSError("conn refused")
    with (
        patch.object(socket, "AF_UNIX", 1, create=True),
        patch.object(socket, "socket", return_value=err_sock),
    ):
        assert sd_notify("READY=1", notify_socket="/tmp/missing.sock") is False

    ev = threading.Event()
    called = threading.Event()

    def _fake_sd_notify(_state: str, notify_socket: str | None = None) -> bool:
        called.set()
        ev.set()
        return True

    with patch("llama_mcp_bridge.enterprise.probes.sd_notify", side_effect=_fake_sd_notify):
        t = start_watchdog_loop(interval_s=0.01, notify_socket="/tmp/s", stop_event=ev)
        assert t is not None
        assert called.wait(timeout=2.0)
        t.join(timeout=2.0)


def test_enterprise_tenant_quota_manager_concurrency_tokens_and_vram() -> None:
    """Exercise TenantQuotaManager concurrency slots, rolling-window tokens, and VRAM ceilings."""
    import pytest

    from llama_mcp_bridge.enterprise.quotas import (
        QuotaExceededError,
        TenantQuotaConfig,
        TenantQuotaManager,
    )

    mgr = TenantQuotaManager(
        default_quota=TenantQuotaConfig(
            max_concurrent_requests=1,
            max_tokens_per_window=100,
            window_seconds=10.0,
            max_vram_mb=4096,
        )
    )
    assert mgr.get_quota("t1").max_concurrent_requests == 1
    mgr.set_quota(
        "t2",
        TenantQuotaConfig(max_concurrent_requests=2, max_tokens_per_window=50, window_seconds=10.0, max_vram_mb=2048),
    )

    # Concurrency slot releases even on exception
    with pytest.raises(RuntimeError, match="boom"), mgr.acquire_slot("t1"):
        with pytest.raises(QuotaExceededError) as exc_info, mgr.acquire_slot("t1"):
            pass
        assert exc_info.value.to_dict()["quota_type"] == "concurrency"
        raise RuntimeError("boom")
    assert mgr.snapshot("t1")["active_requests"] == 0

    # Rolling-window token budget
    assert mgr.consume_tokens("t2", 30, now=100.0) == 30
    with pytest.raises(QuotaExceededError) as tok_exc:
        mgr.consume_tokens("t2", 25, now=105.0)
    assert tok_exc.value.quota_type == "tokens"
    # Window slides past 10s
    assert mgr.consume_tokens("t2", 25, now=111.0) == 25

    # VRAM ceiling
    mgr.check_vram("t2", 1024, active_vram_mb=1024)
    with pytest.raises(QuotaExceededError) as vram_exc:
        mgr.check_vram("t2", 1025, active_vram_mb=1024)
    assert vram_exc.value.quota_type == "vram"


def test_enterprise_chained_ledger_signing_and_anti_downgrade_ratchet(tmp_path: Path) -> None:
    """Exercise pre-parse raw-byte signing, ChainedAuditLedger tamper/truncation detection, and ratchet quarantine."""
    import pytest

    from llama_mcp_bridge.enterprise.audit import ChainedAuditLedger
    from llama_mcp_bridge.enterprise.policy import (
        evaluate_integrity_policy,
        normalise_integrity_mode,
        resolve_effective_integrity_mode,
    )
    from llama_mcp_bridge.signing import read_and_verify_raw_bytes, sign_bytes_hmac

    key = b"test-enterprise-hmac-key-32bytes!"
    cfg_file = tmp_path / "bridge.ini"
    sig_file = tmp_path / "bridge.ini.sig"
    raw_bytes = b"[enterprise]\nintegrity_mode = chained\n"
    cfg_file.write_bytes(raw_bytes)
    sig_file.write_text(sign_bytes_hmac(raw_bytes, key), encoding="utf-8")

    assert read_and_verify_raw_bytes(cfg_file, sig_file, key) == raw_bytes
    sig_file.write_text("0" * 64, encoding="utf-8")
    with pytest.raises(ValueError, match="Detached signature verification failed"):
        read_and_verify_raw_bytes(cfg_file, sig_file, key)

    ledger = ChainedAuditLedger(tmp_path / "audit_chain.jsonl", key)
    assert ledger.verify_chain() == (True, "empty")
    ledger.append("config_load", {"file": "bridge.ini"})
    ledger.append("policy_eval", {"mode": "chained"})
    assert ledger.verify_chain() == (True, "ok")

    # Tamper detection
    lines = ledger.ledger_path.read_text(encoding="utf-8").splitlines()
    tampered = lines[0].replace("bridge.ini", "evil.ini")
    ledger.ledger_path.write_text("\n".join([tampered, lines[1]]) + "\n", encoding="utf-8")
    ok, msg = ledger.verify_chain()
    assert not ok and "Payload hash mismatch" in msg

    # Tail truncation detection
    ledger.ledger_path.write_text(lines[0] + "\n", encoding="utf-8")
    ok_trunc, msg_trunc = ledger.verify_chain()
    assert not ok_trunc and "Head anchor mismatch" in msg_trunc

    # Anti-downgrade ratchet & external floor
    assert resolve_effective_integrity_mode("none", external_floor="static", ratchet_hwm="chained") == "chained"
    with pytest.raises(ValueError, match="Invalid integrity_mode"):
        normalise_integrity_mode("bogus")

    ratchet_path = tmp_path / "ratchet.json"
    res_up = evaluate_integrity_policy("chained", ratchet_path=ratchet_path, key=key, ledger=ledger)
    assert not res_up.quarantined and res_up.effective_mode == "chained"

    res_down = evaluate_integrity_policy("static", ratchet_path=ratchet_path, key=key, ledger=ledger)
    assert res_down.quarantined and "violates ratchet HWM" in res_down.reason

    res_floor = evaluate_integrity_policy("none", external_floor="static", ledger=ledger)
    assert res_floor.quarantined and "violates external floor" in res_floor.reason


def test_enterprise_prometheus_witness_and_admin_cli(
    tmp_path: Path,
    capsys: object,
) -> None:
    """Exercise Prometheus chain-head witness/quota gauges and llama-mcp-admin CLI."""
    from llama_mcp_bridge.enterprise import admin_cli
    from llama_mcp_bridge.metrics import BridgeMetrics

    m = BridgeMetrics()
    m.set_enterprise_witness(seq=7, block_hash="abc123def", integrity_mode="chained", quarantined=False)
    m.set_tenant_quota_usage("acme", active_requests=2, window_tokens=500)
    prom = m.render_prometheus()
    assert 'llama_mcp_chain_head_info{seq="7",block_hash="abc123def"} 1' in prom
    assert 'llama_mcp_integrity_mode{mode="chained",quarantined="false"} 1' in prom
    assert 'llama_mcp_tenant_active_requests{tenant="acme"} 2' in prom
    assert 'llama_mcp_tenant_window_tokens{tenant="acme"} 500' in prom

    ledger_p = tmp_path / "audit_chain.jsonl"
    ratchet_p = tmp_path / "ratchet.json"
    base_args = ["--ledger", str(ledger_p), "--ratchet", str(ratchet_p), "--signing-key", "k1"]

    assert admin_cli.main([*base_args, "init-chain"]) == 0
    assert "Initialised genesis block" in capsys.readouterr().out
    assert admin_cli.main([*base_args, "verify-chain"]) == 0
    assert "VERIFY OK" in capsys.readouterr().out
    assert admin_cli.main([*base_args, "set-integrity-mode", "static"]) == 0
    assert "Integrity mode set to static" in capsys.readouterr().out
    assert admin_cli.main([*base_args, "audit-rewind"]) == 0
    assert "integrity_mode_transition" in capsys.readouterr().out

    # Break-glass reset with recovery token
    assert admin_cli.main([*base_args, "--break-glass-reset-integrity", "--recovery-token", "tok"]) == 0
    assert ratchet_p.with_suffix(".break_glass_warning").is_file()


def test_enterprise_admin_cli_error_and_break_glass_branches(tmp_path: Path) -> None:
    """Exercise admin_cli.py error paths, tampered chain handling, and break-glass TTY guard."""
    from llama_mcp_bridge.enterprise import admin_cli

    ledger_p = tmp_path / "audit_chain.jsonl"
    ratchet_p = tmp_path / "ratchet.json"
    base_args = ["--ledger", str(ledger_p), "--ratchet", str(ratchet_p), "--signing-key", "k1"]

    assert admin_cli.main(base_args) == 1
    assert admin_cli.main([*base_args, "init-chain"]) == 0
    assert admin_cli.main([*base_args, "init-chain"]) == 0

    # Tamper ledger
    ledger_p.write_text('{"seq": 0, "prev_hash": "bad"}\n', encoding="utf-8")
    assert admin_cli.main([*base_args, "init-chain"]) == 1
    assert admin_cli.main([*base_args, "verify-chain"]) == 1
    assert admin_cli.main([*base_args, "audit-rewind"]) == 1
    assert admin_cli.main([*base_args, "set-integrity-mode", "static"]) == 1

    # Break-glass without TTY or recovery-token
    assert admin_cli.main([*base_args, "--break-glass-reset-integrity"]) == 1


def test_enterprise_audit_policy_admin_and_tenant_100pct(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    """Cover every remaining branch in audit.py, policy.py, admin_cli.py, and tenant.py."""
    import json
    import sys
    from types import SimpleNamespace

    import pytest

    from llama_mcp_bridge.enterprise import admin_cli
    from llama_mcp_bridge.enterprise.audit import ChainedAuditLedger
    from llama_mcp_bridge.enterprise.policy import (
        default_integrity_ratchet_path,
        evaluate_integrity_policy,
    )

    assert default_integrity_ratchet_path(tmp_path) == tmp_path / "integrity_ratchet.json"
    assert default_integrity_ratchet_path().name == "integrity_ratchet.json"
    from llama_mcp_bridge.enterprise.tenant import resolve_tenant_workspace

    key = b"k-100pct-enterprise"
    ledger = ChainedAuditLedger(tmp_path / "chain.jsonl", key)
    ledger.append("ev1", {"a": 1})
    orig = ledger.ledger_path.read_text(encoding="utf-8")

    # 1. Invalid JSON in ledger
    ledger.ledger_path.write_text("{bad\n", encoding="utf-8")
    assert not ledger.verify_chain()[0]

    # 2. Empty ledger while head exists
    ledger.ledger_path.write_text("", encoding="utf-8")
    assert "truncated" in ledger.verify_chain()[1]

    # 3. Sequence mismatch
    blk = json.loads(orig.splitlines()[0])
    blk_seq = dict(blk, seq=9)
    ledger.ledger_path.write_text(json.dumps(blk_seq) + "\n", encoding="utf-8")
    assert "Sequence mismatch" in ledger.verify_chain()[1]

    # 4. Block hash mismatch
    blk_hash = dict(blk, block_hash="0" * 64)
    ledger.ledger_path.write_text(json.dumps(blk_hash) + "\n", encoding="utf-8")
    assert "Block hash mismatch" in ledger.verify_chain()[1]

    # 5. Invalid block signature
    blk_sig = dict(blk, signature="0" * 64)
    ledger.ledger_path.write_text(json.dumps(blk_sig) + "\n", encoding="utf-8")
    assert "Invalid block signature" in ledger.verify_chain()[1]

    # 6. Missing head anchor
    ledger.ledger_path.write_text(orig, encoding="utf-8")
    head_bak = ledger.head_path.read_text(encoding="utf-8")
    ledger.head_path.unlink()
    assert "Missing signed head anchor" in ledger.verify_chain()[1]

    # 7. Corrupt head anchor
    ledger.head_path.write_text("{bad", encoding="utf-8")
    assert "Corrupt head anchor" in ledger.verify_chain()[1]

    # 8. Invalid head signature
    head_obj = json.loads(head_bak)
    head_obj["signature"] = "0" * 64
    ledger.head_path.write_text(json.dumps(head_obj), encoding="utf-8")
    assert "Invalid head anchor signature" in ledger.verify_chain()[1]
    ledger.head_path.write_text(head_bak, encoding="utf-8")

    # Policy: corrupt ratchet, invalid ratchet sig, no-ledger quarantine
    ratchet = tmp_path / "ratchet.json"
    ratchet.write_text("{bad", encoding="utf-8")
    res_corrupt = evaluate_integrity_policy("static", ratchet_path=ratchet, key=key, ledger=ledger)
    assert res_corrupt.quarantined
    assert evaluate_integrity_policy("static", ratchet_path=ratchet, key=key, ledger=None).quarantined

    ratchet.write_text(json.dumps({"hwm": "chained", "signature": "0" * 64}), encoding="utf-8")
    assert evaluate_integrity_policy("static", ratchet_path=ratchet, key=key).quarantined

    # No-ledger floor & hwm violations
    ratchet.unlink()
    evaluate_integrity_policy("chained", ratchet_path=ratchet, key=key)
    assert not evaluate_integrity_policy("chained", ratchet_path=ratchet, key=key).quarantined
    assert evaluate_integrity_policy("static", ratchet_path=ratchet, key=key, ledger=None).quarantined
    assert evaluate_integrity_policy("none", external_floor="static", ledger=None).quarantined

    # admin_cli: default key + interactive TTY break-glass abort & confirm
    mp = monkeypatch  # type: ignore[assignment]
    mp.delenv("LLAMA_MCP_SIGNING_KEY", raising=False)
    mp.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
    mp.setattr("builtins.input", lambda _p="": "no")
    assert admin_cli.main(["--ledger", str(tmp_path / "a.jsonl"), "--ratchet", str(ratchet), "--break-glass-reset-integrity"]) == 1
    mp.setattr("builtins.input", lambda _p="": "RESET-INTEGRITY")
    assert admin_cli.main(["--ledger", str(tmp_path / "a.jsonl"), "--ratchet", str(ratchet), "--break-glass-reset-integrity"]) == 0

    # tenant.py edge cases
    from unittest.mock import patch

    with patch("os.chmod", side_effect=OSError("perm")):
        assert resolve_tenant_workspace(tmp_path, "acme").is_dir()
    with pytest.raises(ValueError, match="Invalid tenant"):
        resolve_tenant_workspace(tmp_path, "../bad")
    with pytest.raises(ValueError, match="Invalid tenant"):
        resolve_tenant_workspace(tmp_path, "   ")


def test_check_per_file_coverage_normalizes_windows_backslashes(tmp_path: Path) -> None:
    """Verify check_per_file_coverage.py matches Windows backslash paths against forward-slash --group rules."""
    import json
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    try:
        from check_per_file_coverage import check_coverage
    finally:
        sys.path.pop(0)

    cov_json = tmp_path / "coverage.json"
    cov_json.write_text(
        json.dumps(
            {
                "files": {
                    r"src\llama_mcp_bridge\enterprise\audit.py": {
                        "executed_lines": [1, 2, 3, 4],
                        "missing_lines": [],
                        "executed_branches": [],
                        "missing_branches": [],
                    },
                    r"src\llama_mcp_bridge\enterprise\tenant.py": {
                        "executed_lines": [1, 2, 3, 4],
                        "missing_lines": [],
                        "executed_branches": [],
                        "missing_branches": [],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    rc = check_coverage(
        cov_json,
        min_file=85.0,
        min_total=90.0,
        groups=[
            "95:src/llama_mcp_bridge/enterprise",
            "100:src/llama_mcp_bridge/enterprise/audit.py",
        ],
    )
    assert rc == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only msvcrt advisory file lock")
def test_enterprise_tenant_advisory_lock_windows_branch(tmp_path: Path) -> None:
    """Exercise advisory_file_lock on Windows (msvcrt)."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from llama_mcp_bridge.enterprise.tenant import advisory_file_lock

    lock_file = tmp_path / "locks" / "t1.lock"
    calls: list[str] = []
    fake_msvcrt = SimpleNamespace(
        LK_LOCK=1,
        LK_UNLCK=2,
        locking=lambda _fd, mode, _n: calls.append(f"msvcrt:{mode}"),
    )
    with (
        patch.dict(sys.modules, {"msvcrt": fake_msvcrt}),
        advisory_file_lock(lock_file),
    ):
        calls.append("inside_nt")
    assert calls == ["msvcrt:1", "inside_nt", "msvcrt:2"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-only fcntl advisory file lock")
def test_enterprise_tenant_advisory_lock_posix_branch(tmp_path: Path) -> None:
    """Exercise advisory_file_lock on POSIX (fcntl)."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from llama_mcp_bridge.enterprise.tenant import advisory_file_lock

    lock_file = tmp_path / "locks" / "t1.lock"
    posix_calls: list[str] = []
    fake_fcntl = SimpleNamespace(
        LOCK_EX=2,
        LOCK_UN=8,
        flock=lambda _fd, mode: posix_calls.append(f"fcntl:{mode}"),
    )
    with (
        patch.dict(sys.modules, {"fcntl": fake_fcntl}),
        advisory_file_lock(lock_file),
    ):
        posix_calls.append("inside_posix")
    assert posix_calls == ["fcntl:2", "inside_posix", "fcntl:8"]


def test_enterprise_tenant_symlink_guards_and_nonempty_lock(tmp_path: Path) -> None:
    """Cover symlinked tenants_root/tenant_dir guards (lines 28-35)."""
    from unittest.mock import patch

    from llama_mcp_bridge.enterprise.tenant import resolve_tenant_workspace

    target_dir = tmp_path / "real_target"
    target_dir.mkdir()

    # 1. Symlinked tenants_root
    ws1 = tmp_path / "ws1"
    ws1.mkdir()
    try:
        (ws1 / "tenants").symlink_to(target_dir, target_is_directory=True)
    except OSError:
        pass
    else:
        with pytest.raises(ValueError, match="Refusing symlinked tenants root"):
            resolve_tenant_workspace(ws1, "acme")

    # 2. Symlinked tenant_dir before mkdir
    ws2 = tmp_path / "ws2"
    (ws2 / "tenants").mkdir(parents=True)
    try:
        (ws2 / "tenants" / "acme").symlink_to(target_dir, target_is_directory=True)
    except OSError:
        pass
    else:
        with pytest.raises(ValueError, match="Refusing symlinked tenant directory"):
            resolve_tenant_workspace(ws2, "acme")

    # 3. Symlinked tenant_dir after mkdir (TOCTOU)
    ws3 = tmp_path / "ws3"
    ws3.mkdir()
    orig_is_symlink = Path.is_symlink

    def _toctou_symlink(self: Path) -> bool:
        if self.name == "acme" and self.exists():
            return True
        return orig_is_symlink(self)

    with (
        patch.object(Path, "is_symlink", _toctou_symlink),
        pytest.raises(ValueError, match="Refusing symlinked tenant directory"),
    ):
        resolve_tenant_workspace(ws3, "acme")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only non-empty msvcrt lock file")
def test_enterprise_tenant_nonempty_lock_windows(tmp_path: Path) -> None:
    """Cover non-empty lock file on Windows (msvcrt)."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from llama_mcp_bridge.enterprise.tenant import advisory_file_lock

    lock_file = tmp_path / "nonempty.lock"
    lock_file.write_bytes(b"\x01")
    fake_msvcrt = SimpleNamespace(LK_LOCK=1, LK_UNLCK=2, locking=lambda *_a: None)
    with (
        patch.dict(sys.modules, {"msvcrt": fake_msvcrt}),
        advisory_file_lock(lock_file),
    ):
        pass
    assert lock_file.read_bytes() == b"\x01"


def test_gui_integration_schema_valid_and_covers_all_scripts() -> None:
    """Validate docs/gui-integration-schema.json parses cleanly and documents all [project.scripts]."""
    import json
    import tomllib

    root = Path(__file__).resolve().parents[2]
    schema = json.loads((root / "docs" / "gui-integration-schema.json").read_text(encoding="utf-8"))
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    assert schema["schema_version"] == pyproject["project"]["version"]
    scripts = set(pyproject["project"]["scripts"].keys())
    assert scripts.issubset(set(schema["binaries"].keys()))


def test_enterprise_audit_and_policy_non_dict_json_and_authorized_downgrade(tmp_path: Path) -> None:
    """Verify non-object JSON in ledger/head/ratchet fails cleanly and authorized downgrade excludes old HWM."""
    from llama_mcp_bridge.enterprise.audit import ChainedAuditLedger
    from llama_mcp_bridge.enterprise.policy import (
        default_integrity_ratchet_path,
        evaluate_integrity_policy,
    )

    assert default_integrity_ratchet_path(tmp_path) == tmp_path / "integrity_ratchet.json"
    assert default_integrity_ratchet_path().name == "integrity_ratchet.json"

    key = b"unit-test-hmac-key-32-bytes-long"
    ledger_path = tmp_path / "audit.jsonl"
    head_path = tmp_path / "audit.head.json"
    ratchet_path = tmp_path / "ratchet.json"

    ledger = ChainedAuditLedger(ledger_path, key)
    head_path = ledger.head_path
    ledger.append("boot", {"ok": True})

    # Non-dict head anchor
    head_path.write_text("null", encoding="utf-8")
    ok_h, msg_h = ledger.verify_chain()
    assert not ok_h and "JSON object" in msg_h

    # Non-dict ledger block
    ledger_path.write_text("null\n", encoding="utf-8")
    ok_b, msg_b = ledger.verify_chain()
    assert not ok_b and "JSON object" in msg_b

    # Non-dict ratchet anchor -> quarantined
    ratchet_path.write_text("[]", encoding="utf-8")
    res_bad = evaluate_integrity_policy("static", ratchet_path=ratchet_path, key=key)
    assert res_bad.quarantined is True

    # Authorized downgrade from chained -> static
    ratchet_path.unlink()
    res_up = evaluate_integrity_policy("chained", ratchet_path=ratchet_path, key=key)
    assert res_up.effective_mode == "chained"
    res_down = evaluate_integrity_policy(
        "static", ratchet_path=ratchet_path, key=key, signed_downgrade=True
    )
    assert res_down.quarantined is False
    assert res_down.effective_mode == "static"


def test_quota_check_and_reserve_and_tenant_isolation() -> None:
    """TenantQuotaManager.check_and_reserve enforces token budgets and isolate_tenant_backend_url scopes URLs."""
    from llama_mcp_bridge.enterprise.quotas import TenantQuotaConfig, TenantQuotaManager
    from llama_mcp_bridge.enterprise.tenant import isolate_tenant_backend_url

    assert isolate_tenant_backend_url("http://127.0.0.1:8080/", "acme") == "http://127.0.0.1:8080#tenant=acme"

    mgr = TenantQuotaManager(TenantQuotaConfig(max_tokens_per_window=10))
    ok, msg = mgr.check_and_reserve("acme", tokens=6)
    assert ok is True
    assert msg == "ok"
    ok2, msg2 = mgr.check_and_reserve("acme", tokens=6)
    assert ok2 is False
    assert "exceeded" in msg2.lower()
    ok3, _ = mgr.check_and_reserve("acme", tokens=0)
    assert ok3 is True


def test_admin_cli_explicit_key_and_recovery_token(tmp_path: Path, monkeypatch) -> None:
    """admin_cli rejects missing explicit key when required and rejects mismatched recovery token."""
    from llama_mcp_bridge.enterprise.admin_cli import main as admin_main

    ledger = tmp_path / "audit_chain.jsonl"
    ratchet = tmp_path / "ratchet.json"
    ratchet.write_text("{}", encoding="utf-8")

    monkeypatch.setenv("LLAMA_MCP_REQUIRE_EXPLICIT_KEY", "1")
    monkeypatch.delenv("LLAMA_MCP_SIGNING_KEY", raising=False)
    assert admin_main(["--ledger", str(ledger), "--ratchet", str(ratchet), "init-chain"]) == 1

    monkeypatch.setenv("LLAMA_MCP_SIGNING_KEY", "prod-secret-key")
    monkeypatch.setenv("LLAMA_MCP_RECOVERY_TOKEN", "expected-token")
    rc_bad = admin_main(
        ["--ledger", str(ledger), "--ratchet", str(ratchet), "--break-glass-reset-integrity", "--recovery-token", "wrong"]
    )
    assert rc_bad == 1
    assert ratchet.exists()


def test_admin_cli_audit_rewind_corrupt_tail_returns_nonzero(tmp_path: Path, monkeypatch) -> None:
    """Verify audit-rewind handles corrupt JSON tail gracefully and returns 1."""
    from llama_mcp_bridge.enterprise.admin_cli import main as admin_main

    ledger = tmp_path / "audit_chain.jsonl"
    ledger.write_text("{not-valid-json\n", encoding="utf-8")
    monkeypatch.setenv("LLAMA_MCP_SIGNING_KEY", "test-secret-key")
    rc = admin_main(["--ledger", str(ledger), "audit-rewind"])
    assert rc == 1


def test_admin_cli_rolls_back_ratchet_when_transition_append_fails(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify set-integrity-mode restores previous ratchet bytes if ledger.append raises OSError."""
    from unittest.mock import patch

    import pytest

    from llama_mcp_bridge.enterprise.admin_cli import main as admin_main
    from llama_mcp_bridge.enterprise.policy import evaluate_integrity_policy

    ledger = tmp_path / "audit_chain.jsonl"
    ratchet = tmp_path / "ratchet.json"
    monkeypatch.setenv("LLAMA_MCP_SIGNING_KEY", "prod-secret-key")
    assert admin_main(["--ledger", str(ledger), "--ratchet", str(ratchet), "init-chain"]) == 0
    evaluate_integrity_policy("chained", ratchet_path=ratchet, key=b"prod-secret-key")
    original = ratchet.read_bytes()

    with (
        patch("llama_mcp_bridge.enterprise.audit.ChainedAuditLedger.append", side_effect=OSError("disk full")),
        pytest.raises(OSError, match="disk full"),
    ):
        admin_main(["--ledger", str(ledger), "--ratchet", str(ratchet), "set-integrity-mode", "static"])
    assert ratchet.read_bytes() == original


def test_admin_cli_keeps_ratchet_when_post_append_head_write_fails(
    tmp_path: Path, monkeypatch
) -> None:
    """Verify set-integrity-mode does NOT roll back ratchet if ledger.append already persisted the block."""
    from unittest.mock import patch

    import pytest

    from llama_mcp_bridge.enterprise.admin_cli import main as admin_main
    from llama_mcp_bridge.enterprise.policy import evaluate_integrity_policy

    ledger = tmp_path / "audit_chain.jsonl"
    ratchet = tmp_path / "ratchet.json"
    monkeypatch.setenv("LLAMA_MCP_SIGNING_KEY", "prod-secret-key")
    assert admin_main(["--ledger", str(ledger), "--ratchet", str(ratchet), "init-chain"]) == 0
    evaluate_integrity_policy("chained", ratchet_path=ratchet, key=b"prod-secret-key")
    original = ratchet.read_bytes()

    def _append_then_fail(self, event: str, payload: dict) -> None:
        with self.ledger_path.open("a", encoding="utf-8") as fh:
            fh.write('{"event":"integrity_mode_transition"}\n')
        raise OSError("head write failed")

    with (
        patch("llama_mcp_bridge.enterprise.audit.ChainedAuditLedger.append", new=_append_then_fail),
        pytest.raises(OSError, match="head write failed"),
    ):
        admin_main(["--ledger", str(ledger), "--ratchet", str(ratchet), "set-integrity-mode", "static"])
    assert ratchet.read_bytes() != original
