"""Unit tests for append-only ``[DICT]`` symbol interning (F47)."""

from __future__ import annotations

from llama_mcp_bridge.dict_interner import SessionDictInterner, decode_text


def test_dict_interner_gates_low_frequency_and_low_savings() -> None:
    interner = SessionDictInterner()
    # Single use -> never promoted
    res1 = interner.intern_messages([{"role": "user", "content": "Inspect src/llama_mcp_bridge/chat_lite.py please."}])
    assert res1.dict_table == {}
    assert res1.saved_tokens == 0

    # Two uses of a qualifying (>=12 chars) but unprofitable path -> saved_tokens < 6 -> never promoted
    res2 = interner.intern_messages([
        {"role": "user", "content": "Check a/b/c_def.py and a/b/c_def.py."},
    ])
    assert res2.dict_table == {}


def test_dict_interner_append_only_stability_code_exclusion_and_roundtrip() -> None:
    interner = SessionDictInterner()
    long_path = "src/llama_mcp_bridge/very_long_module_name_for_testing.py"
    span = "lines 100-145"
    msgs_turn1 = [
        {"role": "system", "content": "You are a helper."},
        {
            "role": "user",
            "content": (
                f"Review {long_path} {span} and compare with {long_path} {span}. "
                f"Also keep `{long_path}` in inline code and:\n```python\npath = '{long_path}'\n```"
            ),
        },
        {"role": "assistant", "content": f"Checked {long_path} ({span})."},
    ]
    res1 = interner.intern_messages(msgs_turn1)
    assert "F1" in res1.dict_table
    assert res1.dict_table["F1"] == long_path
    assert res1.saved_tokens >= 6
    # Code spans must remain untouched
    user_out = res1.messages[1]["content"]
    assert f"`{long_path}`" in user_out
    assert f"path = '{long_path}'" in user_out
    # Bijective round-trip on user message
    assert decode_text(user_out, res1.dict_table) == msgs_turn1[1]["content"]

    # Turn 2: append-only ID stability (F1 remains long_path) + post-allocation literal collision escaping
    msgs_turn2 = msgs_turn1 + [
        {"role": "user", "content": f"Literal ⟦F1⟧ in prose plus {long_path} again."},
    ]
    res2 = interner.intern_messages(msgs_turn2)
    assert res2.dict_table["F1"] == long_path
    t2_out = res2.messages[-1]["content"]
    assert "\\⟦F1⟧" in t2_out
    assert decode_text(t2_out, res2.dict_table) == msgs_turn2[-1]["content"]


def test_dict_interner_pre_allocation_literal_collision_skips_to_f2() -> None:
    interner = SessionDictInterner()
    long_path = "src/llama_mcp_bridge/another_very_long_module_path.py"
    msgs = [
        {"role": "user", "content": f"Note ⟦F1⟧ already exists. Read {long_path} and {long_path} and {long_path}."},
    ]
    res = interner.intern_messages(msgs)
    assert "F1" not in res.dict_table
    assert "F2" in res.dict_table
    assert res.dict_table["F2"] == long_path
    assert decode_text(res.messages[1]["content"], res.dict_table) == msgs[0]["content"]


def test_revision_slice_tracker_coalescing_and_invalidation(tmp_path) -> None:
    from llama_mcp_bridge.dict_interner import (
        RevisionSliceTracker,
        compute_file_revision_fingerprint,
    )

    f = tmp_path / "mod.py"
    f.write_text("a\n" * 200, encoding="utf-8")
    rev1 = compute_file_revision_fingerprint(f)
    assert rev1

    tracker = RevisionSliceTracker()
    ivs1, sup1 = tracker.add_slice(str(f), rev1, 100, 145)
    assert ivs1 == [(100, 145)]
    assert sup1 is False

    # Overlapping merge: 100-145 + 130-175 -> 100-175
    ivs2, sup2 = tracker.add_slice(str(f), rev1, 130, 175)
    assert ivs2 == [(100, 175)]
    assert sup2 is False

    # Adjacent merge: 176-200 -> 100-200
    ivs3, sup3 = tracker.add_slice(str(f), rev1, 176, 200)
    assert ivs3 == [(100, 200)]
    assert sup3 is False

    # Edit file -> new revision fingerprint -> never merge, invalidate old
    f.write_text("b\n" * 250, encoding="utf-8")
    rev2 = compute_file_revision_fingerprint(f)
    assert rev2 != rev1
    ivs_new, sup_new = tracker.add_slice(str(f), rev2, 10, 20)
    assert sup_new is True
    assert ivs_new == [(10, 20)]
    assert tracker.get_intervals(str(f), rev1) == []


def test_dict_interner_post_compaction_gc_evicts_orphaned_symbols() -> None:
    interner = SessionDictInterner()
    long_path = "src/llama_mcp_bridge/very_long_module_name_for_testing.py"
    msgs = [
        {"role": "user", "content": f"Check {long_path} and {long_path}."},
        {"role": "assistant", "content": f"Done with {long_path}."},
    ]
    res = interner.intern_messages(msgs)
    assert "F1" in res.dict_table

    # Post-compaction: only 1 reference remains -> uses < 2 -> evicted
    evicted = interner.prune_orphaned_symbols([{"role": "user", "content": f"Only {long_path} left."}])
    assert evicted == ["F1"]
    assert interner.dict_table == {}


def test_t46_kv_prefix_invariance_and_sublinear_repo_traversal() -> None:
    interner = SessionDictInterner()
    p1 = "src/llama_mcp_bridge/very_long_repository_module_alpha.py"
    p2 = "src/llama_mcp_bridge/very_long_repository_module_beta.py"
    stem = "Please audit the error handling and edge cases in"

    history: list[dict[str, str]] = [
        {"role": "system", "content": "You are a code reviewer."},
        {"role": "user", "content": f"{stem} {p1} lines 100-145 and {p1} lines 100-145."},
        {"role": "assistant", "content": f"Reviewed {p1} lines 100-145."},
    ]
    res1 = interner.intern_messages(history)
    turn1_user_prefix = res1.messages[1]["content"]

    # Subsequent turn adds new content without mutating earlier turn's interned prefix
    history.append({"role": "user", "content": f"{stem} {p2} lines 200-245 and {p2} lines 200-245."})
    history.append({"role": "assistant", "content": f"Reviewed {p2} lines 200-245."})
    res2 = interner.intern_messages(history)
    assert res2.messages[1]["content"] == turn1_user_prefix

    # Verify net token savings across multi-turn traversal
    raw_chars = sum(len(m["content"]) for m in history)
    interned_chars = sum(len(m["content"]) for m in res2.messages)
    assert interned_chars < raw_chars
    assert res2.saved_tokens > 0


def test_deintern_text_and_extended_candidate_extraction() -> None:
    from llama_mcp_bridge.dict_interner import deintern_text

    interner = SessionDictInterner()
    line = (
        "Inspect src/llama_mcp_bridge/chat_lite.py:1000-2000 and "
        "llama_mcp_bridge.dict_interner plus C:\\workspace\\project\\alpha_module.py."
    )
    msgs = [
        {"role": "user", "content": " ".join([line] * 6)},
        {"role": "assistant", "content": " ".join([line] * 6)},
    ]
    res = interner.intern_messages(msgs)
    vals = set(res.dict_table.values())
    assert "src/llama_mcp_bridge/chat_lite.py" in vals
    assert ":1000-2000" in vals
    assert "llama_mcp_bridge.dict_interner" in vals
    assert "C:\\workspace\\project\\alpha_module.py" in vals

    # Round-trip deintern_text expands symbols and unescapes \⟦F1⟧
    table = {"F1": "src/llama_mcp_bridge/chat_lite.py", "Q1": "llama_mcp_bridge.dict_interner"}
    rendered = deintern_text(r"Fixed ⟦F1⟧ using ⟦Q1⟧ (literal \⟦F1⟧ and unknown ⟦F99⟧).", table)
    assert rendered == "Fixed src/llama_mcp_bridge/chat_lite.py using llama_mcp_bridge.dict_interner (literal ⟦F1⟧ and unknown ⟦F99⟧)."
