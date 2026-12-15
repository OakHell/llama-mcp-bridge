"""Deterministic AST duplicate-function detection across src/llama_mcp_bridge/."""

from __future__ import annotations

import ast
import difflib
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "llama_mcp_bridge"

# Documented allowlist for genuinely distinct domain functions with similar names/signatures.
ALLOWED_SIMILAR_FUNCTIONS: frozenset[tuple[str, str]] = frozenset(
    {
        # Non-destructive backfill vs full in-place regeneration
        ("llama_mcp_bridge.presets:migrate_models_ini", "llama_mcp_bridge.presets:regenerate_models_ini"),
        # Distinct modality preflight checks (audio vs vision)
        (
            "llama_mcp_bridge.presets:_validate_audio_preset_preflight",
            "llama_mcp_bridge.presets:_validate_vision_preset_preflight",
        ),
        # Opposite domain operations (mask vs unmask)
        ("llama_mcp_bridge.hygiene:mask", "llama_mcp_bridge.hygiene:unmask"),
        # Distinct session lifecycle operations
        ("llama_mcp_bridge.chat_lite:delete_session", "llama_mcp_bridge.chat_lite:reset_session"),
        (
            "llama_mcp_bridge.os_auth:verify_tools_registration",
            "llama_mcp_bridge.os_auth:write_tools_registration",
        ),
        (
            "llama_mcp_bridge.os_auth:verify_and_read_tools_registration",
            "llama_mcp_bridge.os_auth:verify_tools_registration",
        ),
    }
)

ALLOWED_EXACT_DUPLICATE_NAMES: frozenset[str] = frozenset(
    {"save", "_resolve_preset_ctx_size", "resolve_sandbox_path"}
)


def _iter_all_functions() -> list[tuple[str, str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Yield (module, qualified_path, node) for all top-level and nested functions."""
    funcs: list[tuple[str, str, ast.FunctionDef | ast.AsyncFunctionDef]] = []

    def _visit(mod: str, node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = f"{prefix}.{child.name}" if prefix else child.name
                funcs.append((mod, qual, child))
                _visit(mod, child, qual)
            else:
                _visit(mod, child, prefix)

    for p in sorted(SRC_ROOT.rglob("*.py")):
        rel = ".".join(p.relative_to(SRC_ROOT.parent).with_suffix("").parts)
        tree = ast.parse(p.read_text(encoding="utf-8"))
        _visit(rel, tree, "")
    return funcs


def _param_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = node.args
    names = {a.arg for a in args.posonlyargs + args.args + args.kwonlyargs}
    if args.vararg:
        names.add(args.vararg.arg)
    if args.kwarg:
        names.add(args.kwarg.arg)
    return names


def _normalize_ast_body(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    class _Norm(ast.NodeTransformer):
        def visit_Name(self, n: ast.Name) -> ast.Name:
            return ast.copy_location(ast.Name(id="VAR", ctx=n.ctx), n)

        def visit_arg(self, a: ast.arg) -> ast.arg:
            return ast.copy_location(ast.arg(arg="ARG", annotation=None), a)

    copied = ast.Module(body=list(node.body), type_ignores=[])
    normed = _Norm().visit(copied)
    return ast.dump(normed, include_attributes=False)


def test_no_exact_duplicate_function_names_across_modules() -> None:
    """Rule 1: No bare function name (excluding main and dunders) defined multiple times."""
    by_name: dict[str, list[str]] = {}
    funcs = _iter_all_functions()
    assert len(funcs) > 0, f"No source functions discovered under {SRC_ROOT}"
    for mod, qual, node in funcs:
        if (
            node.name == "main"
            or node.name in ALLOWED_EXACT_DUPLICATE_NAMES
            or (node.name.startswith("__") and node.name.endswith("__"))
        ):
            continue
        by_name.setdefault(node.name, []).append(f"{mod}:{qual}")
    dups = {name: locs for name, locs in by_name.items() if len(locs) > 1}
    assert dups == {}, f"Exact duplicate function names: {dups}"


def test_no_similar_names_with_similar_signatures() -> None:
    """Rule 2: No functions with >=0.80 name similarity and >=0.75 parameter Jaccard similarity."""
    funcs = _iter_all_functions()
    flagged: list[tuple[str, str, float, float]] = []
    for i in range(len(funcs)):
        mod_a, qual_a, fn_a = funcs[i]
        params_a = _param_names(fn_a)
        if len(params_a) < 2:
            continue
        name_a = fn_a.name.lstrip("_")
        for j in range(i + 1, len(funcs)):
            mod_b, qual_b, fn_b = funcs[j]
            params_b = _param_names(fn_b)
            if len(params_b) < 2:
                continue
            pair = tuple(sorted((f"{mod_a}:{qual_a}", f"{mod_b}:{qual_b}")))
            if pair in ALLOWED_SIMILAR_FUNCTIONS:
                continue
            name_b = fn_b.name.lstrip("_")
            name_ratio = difflib.SequenceMatcher(None, name_a, name_b).ratio()
            if name_ratio < 0.80:
                continue
            jaccard = len(params_a & params_b) / len(params_a | params_b)
            if jaccard >= 0.75:
                flagged.append((pair[0], pair[1], round(name_ratio, 2), round(jaccard, 2)))
    assert flagged == [], f"Similar functions with similar signatures: {flagged}"


def test_no_identical_normalized_ast_bodies() -> None:
    """Rule 3: No functions (>=8 statements) with identical normalized AST bodies."""
    by_body: dict[str, list[str]] = {}
    for mod, qual, node in _iter_all_functions():
        if len(node.body) < 8:
            continue
        key = _normalize_ast_body(node)
        by_body.setdefault(key, []).append(f"{mod}:{qual}")
    dups = [locs for locs in by_body.values() if len(locs) > 1]
    assert dups == [], f"Identical normalized AST bodies: {dups}"
