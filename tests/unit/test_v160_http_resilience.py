"""Unit tests for v1.6.0 shared build_auth_headers and post_json_with_error_classification."""

from __future__ import annotations

from types import SimpleNamespace

import requests

from llama_mcp_bridge.http_resilience import (
    build_auth_headers,
    post_json_with_error_classification,
)
from llama_mcp_bridge.supervisor import classify_inference_error


def test_build_auth_headers_variants_and_immutability() -> None:
    """build_auth_headers handles None, empty, non-empty api_key, and extra without mutating caller dict."""
    assert build_auth_headers(None) == {}
    assert build_auth_headers("") == {}
    assert build_auth_headers("secret-123") == {"Authorization": "Bearer secret-123"}

    extra = {"Content-Type": "application/json"}
    merged = build_auth_headers("secret-123", extra=extra)
    assert merged == {
        "Content-Type": "application/json",
        "Authorization": "Bearer secret-123",
    }
    assert extra == {"Content-Type": "application/json"}


def test_post_json_with_error_classification_oom_timeout_and_connection() -> None:
    """post_json_with_error_classification routes transport errors through classify_inference_error."""
    profile = SimpleNamespace(tier="8gb")

    # 1. Timeout
    def raise_timeout(*args, **kwargs):
        raise requests.exceptions.ReadTimeout("timed out")

    resp, err = post_json_with_error_classification(
        "http://127.0.0.1:8080/v1/chat/completions",
        {"model": "digest"},
        classifier=lambda exc: classify_inference_error(exc, "", "digest", profile, "stingy"),
        post_fn=raise_timeout,
    )
    assert resp is None
    assert err is not None
    is_oom, diag = err
    assert is_oom is False
    assert "timed out" in diag.lower() or "timeout" in diag.lower()

    # 2. Connection error with OOM stderr tail
    def raise_conn(*args, **kwargs):
        raise requests.exceptions.ConnectionError("connection reset")

    resp2, err2 = post_json_with_error_classification(
        "http://127.0.0.1:8080/v1/chat/completions",
        {"model": "coder"},
        classifier=lambda exc: classify_inference_error(exc, "CUDA out of memory", "coder", profile, "stingy"),
        post_fn=raise_conn,
    )
    assert resp2 is None
    assert err2 is not None
    assert err2[0] is True
