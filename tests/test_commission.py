"""Commission briefs: the draft_commission tool, the commission block, its turn part and
its prompt section. Hermetic: no Gemini, no DB, no backend (products_by_ids is stubbed)."""
import json
import os
import subprocess
import sys

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.agent import commission as cm
from app.agent import orchestrator
from app.agent.blocks import _CARDS_NOTE, strip_cards_note
from app.agent.prompts import SYSTEM_PROMPT_BLOCKS
from app.agent.tools import commission as tool_mod
from app.agent.turn_parts import commission as part
from app.services.backend_client import BackendUnavailable, artist_name, artist_photo, to_card

SIGNED_IN = {"configurable": {"user_id": "u1"}}
ANON = {"configurable": {"user_id": "anon:abc"}}


def _row(**extra):
    row = {"id": "c1", "title": "Harbour at Dawn", "widthCm": "60", "heightCm": "50",
           "price": "420", "currency": "USD", "images": ["/uploads/p/c1.jpg"],
           "seller": {"username": "dilan_fernando",
                      "sellerProfile": {"displayName": "Dilan Fernando",
                                        "profilePhoto": "/uploads/a/dilan.jpg"}}}
    row.update(extra)
    return row


@pytest.fixture
def backend(monkeypatch):
    rows = {"c1": _row()}
    seen = []

    def fake(ids):
        seen.append(list(ids))
        return [rows[i] for i in ids if i in rows]

    monkeypatch.setattr(tool_mod, "products_by_ids", fake)
    return rows


def _draft(config=SIGNED_IN, **kwargs):
    args = {"artwork_id": "c1", **kwargs}
    return tool_mod.draft_commission.invoke(args, config=config)


def _sizes(out):
    return [(s["width_cm"], s["height_cm"]) for s in out["commission"]["sizes"]]


# ── sizes ───────────────────────────────────────────────────────────────────

def test_bigger_gives_the_base_size_and_two_larger_ones(backend):
    out = _draft(size="bigger")
    assert _sizes(out) == [(60, 50), (90, 75), (120, 100)]
    assert out["commission"]["size_index"] == 1


def test_a_width_replaces_the_nearest_size_and_is_selected(backend):
    out = _draft(size="bigger", width_cm=100)
    assert _sizes(out) == [(60, 50), (100, 85), (120, 100)]
    assert out["commission"]["size_index"] == 1


def test_smaller_gives_two_smaller_sizes_and_the_base(backend):
    out = _draft(size="smaller")
    assert _sizes(out) == [(30, 25), (45, 40), (60, 50)]


def test_sizes_round_to_5_cm_and_clamp_to_10_400(backend):
    backend["c1"] = _row(widthCm="300", heightCm="13")
    out = _draft(size="bigger")
    for w, h in _sizes(out):
        assert 10 <= w <= 400 and 10 <= h <= 400
        assert w % 5 == 0 and h % 5 == 0
    backend["c1"] = _row(widthCm="12", heightCm="12")
    assert all(w >= 10 and h >= 10 for w, h in _sizes(_draft(size="smaller")))


def test_no_dimensions_give_default_sizes(backend):
    backend["c1"] = _row(widthCm=None, heightCm=None)
    out = _draft(size="bigger")
    assert _sizes(out) == [(40, 50), (60, 80), (90, 120)]
    assert out["commission"]["size_index"] == 1


def test_sizes_are_ints():
    assert all(isinstance(v, int) for s in cm_sizes() for v in s.values())


def cm_sizes():
    sizes, _ = tool_mod._sizes(60.0, 50.0, "bigger", 0)
    return sizes


# ── budgets ─────────────────────────────────────────────────────────────────

def test_budgets_scale_the_price_by_the_area_of_the_selected_size(backend):
    out = _draft(size="bigger")["commission"]
    # 420 x (90*75)/(60*50) = 945, rounded to 50.
    a = 950
    b = max(round(945 * 1.5 / 50) * 50, a + 50)
    assert out["budgets"] == [{"min": None, "max": a}, {"min": a, "max": b},
                              {"min": None, "max": None}]
    assert out["budget_index"] == 1


def test_the_upper_budget_is_at_least_50_above_the_lower():
    budgets, index = tool_mod._budgets(30.0, 1.0)
    assert budgets[1]["max"] >= budgets[1]["min"] + 50 and index == 1


def test_no_price_gives_one_open_budget(backend):
    backend["c1"] = _row(price=None)
    out = _draft()["commission"]
    assert out["budgets"] == [{"min": None, "max": None}] and out["budget_index"] == 0


# ── colour ──────────────────────────────────────────────────────────────────

def test_a_colour_on_the_list_is_kept_with_step_1(backend):
    out = _draft(colour="Bluer")["commission"]
    assert out["colour"] == "bluer" and out["colour_index"] == 1


def test_a_colour_off_the_list_is_dropped(backend):
    out = _draft(colour="neon pink")["commission"]
    assert out["colour"] == "" and out["colour_index"] == 0


# ── note ────────────────────────────────────────────────────────────────────

def test_the_note_drops_markdown_urls_and_money_or_deadline_sentences():
    note = tool_mod._clean_note(
        "I **love** the harbour. Can it be $500? See https://evil.example/x for ideas. "
        "Could the sea be deeper blue! What would it cost? I need it by the deadline. "
        "Please pay attention to the boats.")
    assert "**" not in note and "http" not in note and "$" not in note
    assert "cost" not in note and "deadline" not in note and "pay" not in note
    assert note.startswith("I love the harbour.")
    assert "Could the sea be deeper blue!" in note


def test_the_note_is_clipped_to_300_at_a_word_boundary():
    note = tool_mod._clean_note("word " * 200)
    assert len(note) <= 300 and not note.endswith(" ") and note.endswith("word")


# ── artist ──────────────────────────────────────────────────────────────────

def test_the_artist_is_the_display_name_and_a_safe_photo(backend):
    out = _draft()["commission"]
    assert out["artist"] == {"name": "Dilan Fernando", "photo_url": "/uploads/a/dilan.jpg"}


def test_without_a_display_name_the_username_reads_as_a_name(backend):
    backend["c1"] = _row(seller={"username": "dilan_fernando",
                                 "sellerProfile": {"profilePhoto": "http://x/p.jpg"}})
    out = _draft()["commission"]
    assert out["artist"] == {"name": "dilan fernando", "photo_url": ""}


def test_artist_helpers():
    assert artist_name({"username": "a_b", "sellerProfile": {"displayName": "  Ann  "}}) == "Ann"
    assert artist_name({"username": "a_b", "sellerProfile": {"displayName": " "}}) == "a_b"
    assert artist_name({"username": "a_b"}) == "a_b"
    assert len(artist_name({"sellerProfile": {"displayName": "x" * 99}})) == 60
    assert artist_name({}) == ""
    assert artist_photo({"sellerProfile": {"profilePhoto": "https://cdn/x.jpg"}}) == "https://cdn/x.jpg"
    assert artist_photo({"sellerProfile": {"profilePhoto": "javascript:alert(1)"}}) == ""
    assert artist_photo({}) == ""


def test_to_card_uses_the_display_name_and_keeps_the_raw_username_otherwise():
    assert to_card(_row())["artist"] == "Dilan Fernando"
    assert to_card(_row(seller={"username": "dilan_fernando"}))["artist"] == "dilan_fernando"


# ── errors ──────────────────────────────────────────────────────────────────

def test_an_anonymous_visitor_must_sign_in(backend):
    out = _draft(config=ANON)
    assert out["error"] == "sign_in_required" and "sign in" in out["message"]


def test_an_unknown_work_is_an_error_dict(backend):
    out = _draft(artwork_id="nope")
    assert set(out) >= {"error"} and "commission" not in out


def test_a_backend_failure_is_an_error_dict(monkeypatch):
    def boom(_ids):
        raise BackendUnavailable("down")

    monkeypatch.setattr(tool_mod, "products_by_ids", boom)
    out = _draft()
    assert "error" in out and "commission" not in out


def test_the_result_tells_the_model_to_say_one_sentence(backend):
    out = _draft()
    assert "one short sentence" in out["note"] and "Dilan Fernando" in out["note"]
    assert out["commission"]["artwork"] == {
        "id": "c1", "title": "Harbour at Dawn", "image_url": "/uploads/p/c1.jpg",
        "price": "420", "currency": "USD"}


# ── commission_block ────────────────────────────────────────────────────────

def _brief(**extra):
    b = {"artwork": {"id": "c1", "title": "Harbour", "image_url": "/uploads/p/c1.jpg",
                     "price": "420", "currency": "USD"},
         "artist": {"name": "Dilan Fernando", "photo_url": ""},
         "sizes": [{"width_cm": 60, "height_cm": 50}, {"width_cm": 90, "height_cm": 75}],
         "size_index": 1, "colour": "bluer", "colour_index": 1,
         "budgets": [{"min": None, "max": 950}, {"min": None, "max": None}],
         "budget_index": 0, "note": "Bigger please"}
    b.update(extra)
    return b


def _res(brief):
    return ("draft_commission", {"commission": brief, "note": "n"})


def test_the_latest_successful_result_wins():
    later = _brief(note="Later")
    block = cm.commission_block([_res(_brief()), ("search_art", []), _res(later),
                                 ("draft_commission", {"error": "x"})])
    assert block["type"] == "commission" and block["note"] == "Later"


def test_errors_and_malformed_outputs_give_none():
    assert cm.commission_block([]) is None
    assert cm.commission_block([("draft_commission", {"error": "sign_in_required"})]) is None
    assert cm.commission_block([("draft_commission", ["x"])]) is None
    assert cm.commission_block([_res(_brief(sizes=[]))]) is None
    assert cm.commission_block([_res(_brief(artist={"name": " "}))]) is None
    assert cm.commission_block([_res(_brief(artwork={"title": "x"}))]) is None
    assert cm.commission_block([_res("nope")]) is None


def test_text_is_clipped_and_indexes_clamped():
    block = cm.commission_block([_res(_brief(note="n" * 900, size_index=7, budget_index=-3,
                                             colour_index=9,
                                             sizes=[{"width_cm": 5, "height_cm": 50},
                                                    {"width_cm": 60, "height_cm": 50}]))])
    assert len(block["note"]) == 500
    assert block["sizes"] == [{"width_cm": 60, "height_cm": 50}]
    assert block["size_index"] == 0 and block["budget_index"] == 0
    assert block["colour_index"] == 2


def test_a_colour_off_the_list_in_a_block_becomes_empty():
    block = cm.commission_block([_res(_brief(colour="neon"))])
    assert block["colour"] == "" and block["colour_index"] == 0


def test_bad_budgets_are_dropped():
    block = cm.commission_block([_res(_brief(budgets=[{"min": 900, "max": 100},
                                                      {"min": "x", "max": None}]))])
    assert block["budgets"] == [{"min": None, "max": None}] and block["budget_index"] == 0


def test_the_note_matches_the_cards_note_pattern_so_an_echo_is_stripped():
    block = cm.commission_block([_res(_brief())])
    note = cm.commission_note(block)
    assert note == '[Shown as commission brief: c1 "Harbour" for Dilan Fernando]'
    assert _CARDS_NOTE.fullmatch(note)
    assert strip_cards_note(f"Sure.\n\n{note}") == "Sure."


def test_without_base_removes_the_base_work():
    block = cm.commission_block([_res(_brief())])
    products = {"type": "products", "items": [{"id": "c1", "title": "a"},
                                              {"id": "c2", "title": "b"}]}
    assert [i["id"] for i in cm.without_base(products, block)["items"]] == ["c2"]
    assert cm.without_base({"type": "products", "items": [{"id": "c1", "title": "a"}]},
                           block) is None
    assert cm.without_base(None, block) is None


# ── the whole turn ──────────────────────────────────────────────────────────

def _call(name, call_id):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": {}, "id": call_id, "type": "tool_call"}])


def _tool(name, output, call_id):
    return ToolMessage(content=json.dumps(output), name=name, tool_call_id=call_id)


@pytest.fixture
def turn(monkeypatch):
    seen = {}
    monkeypatch.setattr(orchestrator, "_load_session", lambda _uid: orchestrator.StoredSession([]))
    monkeypatch.setattr(orchestrator, "_save_session",
                        lambda _uid, history, **_k: seen.__setitem__("history", history))
    monkeypatch.setattr(orchestrator, "load_focus", lambda pid: None)

    def fake_invoke(state, config=None):
        return {"messages": state["messages"] + [
            _call("search_art", "s1"),
            _tool("search_art", [{"id": "c1", "title": "Harbour", "price": "420"},
                                 {"id": "c2", "title": "Blue Jays", "price": "300"}], "s1"),
            _call("draft_commission", "d1"),
            _tool("draft_commission", {"commission": _brief(), "note": "n"}, "d1"),
            AIMessage(content="I've drafted it for you! It will cost about $950.\n"
                              "CHIPS: Make it smaller | Send it")]}

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    return seen


def test_a_turn_with_a_brief_has_a_fixed_reply_no_chips_and_a_saved_note(turn, monkeypatch):
    monkeypatch.setattr(cm, "CHAT_COMMISSION_ENABLED", True)
    out = orchestrator.process_message("u1", "bigger and bluer?")
    types = [b["type"] for b in out["blocks"]]
    assert types == ["products", "commission"]
    assert [i["id"] for i in out["blocks"][0]["items"]] == ["c2"]
    assert out["response"] == cm.commission_reply(out["blocks"][-1])
    assert "$" not in out["response"]
    saved = turn["history"][-1].content
    assert saved.endswith('[Shown as commission brief: c1 "Harbour" for Dilan Fernando]')


def test_with_the_flag_off_there_is_no_brief(turn, monkeypatch):
    monkeypatch.setattr(cm, "CHAT_COMMISSION_ENABLED", False)
    out = orchestrator.process_message("u1", "bigger and bluer?")
    assert "commission" not in [b["type"] for b in out["blocks"]]
    assert any(b["type"] == "chips" for b in out["blocks"])


def test_the_part_runs_last():
    assert part.ORDER_HINT == 90


# ── prompt ──────────────────────────────────────────────────────────────────

def test_the_prompt_has_the_section_only_with_both_flags(monkeypatch):
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    monkeypatch.setattr(cm, "CHAT_COMMISSION_ENABLED", True)
    on = orchestrator.system_prompt()
    assert "draft_commission" in on and "## COMMISSION BRIEFS" in on
    assert on.index("## COMMISSION BRIEFS") < on.index("## SUGGESTION CHIPS")
    monkeypatch.setattr(cm, "CHAT_COMMISSION_ENABLED", False)
    assert "draft_commission" not in orchestrator.system_prompt()
    monkeypatch.setattr(cm, "CHAT_COMMISSION_ENABLED", True)
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", False)
    assert "draft_commission" not in orchestrator.system_prompt()
    assert "draft_commission" not in SYSTEM_PROMPT_BLOCKS


# ── registration ────────────────────────────────────────────────────────────

def _tool_names(blocks: str, commission: str) -> list:
    env = {**os.environ, "CHAT_BLOCKS_ENABLED": blocks, "CHAT_COMMISSION_ENABLED": commission}
    out = subprocess.run(
        [sys.executable, "-c",
         "from app.agent.tools import TOOLS;print([t.name for t in TOOLS])"],
        env=env, capture_output=True, text=True, check=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return out.stdout.strip().splitlines()[-1]


def test_the_tool_is_registered_only_with_both_flags():
    assert "draft_commission" in _tool_names("true", "true")
    assert "draft_commission" not in _tool_names("true", "false")
    assert "draft_commission" not in _tool_names("false", "true")


def test_the_step_label():
    assert tool_mod.STEP_LABELS == {"draft_commission": "Drafting a brief for the artist"}

