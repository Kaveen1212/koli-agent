"""Choices and compare: the pure block builders, the two tools and apply_picks.
Hermetic: no Gemini, no DB, no backend."""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import choices as choices_mod
from app.agent.blocks import strip_cards_note, turn_tool_messages
from app.agent.choices import (DEFAULT_TOPICS, TOPICS, asked_last_turn, build_choices,
                               choices_block, choices_note, clean_groups, invite_text)
from app.agent.compare import (compare_block, compare_note, compare_rows, drop_table_lines,
                               format_price, format_size, shape_of)
from app.agent.picks import apply_picks, pick_notes
from app.agent.steps import StepEmitter
from app.agent.tools import picks as pick_tools_mod
from app.services.backend_client import BackendUnavailable, to_card
from app.services.catalogue_facets import FIXED_BANDS

DASH = "—"


def _row(pid, **extra):
    return {"id": pid, "title": f"Work {pid}", "price": "1200.00", "currency": "USD",
            "medium": "Oil on canvas", "size": "60x50 cm", "widthCm": "60.00",
            "heightCm": "50.00", "framing": "FRAMED", "images": [f"/uploads/{pid}.jpg"],
            "seller": {"username": "ana"}, "category": "Painting", **extra}


def _compare_output(*ids):
    rows = [_row(i) for i in ids]
    return {"items": [to_card(r) for r in rows], "rows": compare_rows(rows), "note": "n"}


def _group(key="style", **extra):
    return {"key": key, "label": "Style", "multi": True, "options": ["Abstract", "Minimal"],
            **extra}


# ── compare: formatting ─────────────────────────────────────────────────────

@pytest.mark.parametrize("price,currency,text", [
    ("1200.00", "USD", "$1,200"), ("420.5", "USD", "$420.50"), (35, None, "$35"),
    ("1200", "EUR", "1,200 EUR"), ("99.99", "gbp", "99.99 GBP"),
    ("", "USD", DASH), (None, "USD", DASH), ("abc", "USD", DASH), (True, "USD", DASH),
    ("NaN", "USD", DASH)])
def test_format_price(price, currency, text):
    assert format_price(price, currency) == text


def test_format_size_from_cm_text_and_missing():
    assert format_size({"widthCm": "60.00", "heightCm": "50.50"}) == "60 × 50.5 cm"
    assert format_size({"size": "60x50 cm"}) == "60 × 50 cm"
    assert format_size({"size": "24 x 36 in", "widthCm": None}) == "24 × 36 in"
    assert format_size({"size": "Extra large"}) == "Extra large"
    assert format_size({}) == DASH


@pytest.mark.parametrize("w,h,shape", [("109", "100", "Landscape"), ("108", "100", "Square"),
                                       ("92", "100", "Square"), ("91", "100", "Portrait"),
                                       (None, "100", DASH), ("0", "100", DASH)])
def test_shape_thresholds(w, h, shape):
    assert shape_of({"widthCm": w, "heightCm": h}) == shape


def test_rows_in_order_with_framing_and_all_dash_rows_dropped():
    rows = compare_rows([_row("a", framing="UNFRAMED"),
                         _row("b", framing=None, medium="x" * 100)])
    assert [r["key"] for r in rows] == ["price", "size", "shape", "medium", "framing"]
    assert rows[-1]["values"] == ["Unframed", DASH]
    assert len(rows[3]["values"][1]) == 80
    bare = compare_rows([{"id": "a"}, {"id": "b", "price": "10"}])
    assert [r["key"] for r in bare] == ["price"]
    assert bare[0]["values"] == [DASH, "$10"]


# ── compare: block, note, text ──────────────────────────────────────────────

def _tool(name, output, call_id="c1"):
    return ToolMessage(content=json.dumps(output), name=name, tool_call_id=call_id)


def test_block_from_tool_messages_uses_the_latest_success():
    messages = [HumanMessage(content="compare", id="u1"),
                _tool("compare_works", _compare_output("a", "b"), "c1"),
                _tool("compare_works", _compare_output("c", "d", "e"), "c2"),
                _tool("compare_works", {"error": "x"}, "c3")]
    block = compare_block(turn_tool_messages(messages, "u1"))
    assert block["type"] == "compare"
    assert [i["id"] for i in block["items"]] == ["c", "d", "e"]
    assert block["items"][0] == {"id": "c", "title": "Work c", "artist": "ana",
                                 "medium": "Oil on canvas", "size": "60x50 cm",
                                 "price": "1200.00", "currency": "USD",
                                 "image_url": "/uploads/c.jpg"}
    assert block["rows"][0] == {"key": "price", "label": "Price",
                                "values": ["$1,200", "$1,200", "$1,200"]}


def test_no_block_for_a_bad_item_one_item_or_no_rows():
    out = _compare_output("a", "b")
    bad = {**out, "items": [out["items"][0], {**out["items"][1], "title": None}]}
    assert compare_block([("compare_works", bad)]) is None
    one = _compare_output("a")
    assert compare_block([("compare_works", one)]) is None
    dup = {**out, "items": [out["items"][0], out["items"][0]]}
    assert compare_block([("compare_works", dup)]) is None
    wrong = {**out, "rows": [{"key": "price", "label": "Price", "values": ["$1"]}]}
    assert compare_block([("compare_works", wrong)]) is None


def test_note_and_strip():
    block = compare_block([("compare_works", _compare_output("a", "b"))])
    note = compare_note(block)
    assert note == '[Shown as comparison: a "Work a"; b "Work b"]'
    assert strip_cards_note(f"I'd pick the first.\n{note}") == "I'd pick the first."


def test_table_lines_dropped():
    text = ("Here they are:\n\n| | A | B |\n|---|:---:|---|\n| Price | $1 | $2 |\n"
            "Price | $1 | $2\n\nI'd pick A for the light.")
    assert drop_table_lines(text) == "Here they are:\n\nI'd pick A for the light."
    assert drop_table_lines("| a | b |\n|---|---|") == "Here they are side by side."
    assert drop_table_lines("A or B? Both lovely - truly.") == "A or B? Both lovely - truly."


# ── choices ─────────────────────────────────────────────────────────────────

def test_clean_groups_rules():
    groups = [
        _group("budget", multi=False, options=["Under $150", "Under $150", "Any budget"]),
        _group("one", options=["Only"]),                    # too few options
        _group("Bad"),                                       # bad key
        _group("budget"),                                    # duplicate key
        _group("multi", multi="yes"),                        # not a boolean
        _group("long", label="L" * 41),                      # label too long
        _group("many", options=[f"o{i}" for i in range(12)] + ["x" * 41]),
        _group("g3"), _group("g4"), _group("g5"),
    ]
    out = clean_groups(groups)
    assert [g["key"] for g in out] == ["budget", "many", "g3", "g4"]
    assert out[0]["options"] == ["Under $150", "Any budget"]
    assert len(out[1]["options"]) == 8
    assert clean_groups("junk") == []


def test_build_choices_needs_groups_and_a_submit_label():
    assert build_choices([_group()], "Show matches") == {
        "groups": [_group()], "submit_label": "Show matches"}
    assert build_choices([], "Show matches") is None
    assert build_choices([_group()], "x" * 25) is None
    assert build_choices([_group()], "") is None


def test_choices_block_from_the_latest_choice_tool_and_note():
    out = {"choices": {"groups": [_group(), {"bad": 1}], "submit_label": "Go"}, "note": "n"}
    results = [("ask_choices", out), ("search_art", [{"id": "p1"}]),
               ("ask_choices", {"note": "no choices"})]
    block = choices_block(results)
    assert block == {"type": "choices", "groups": [_group()], "submit_label": "Go"}
    assert choices_note(block) == "[Shown as choices: Style]"
    assert choices_block([("search_art", out)]) is None


def test_other_tools_can_register_as_choice_tools(monkeypatch):
    monkeypatch.setattr(choices_mod, "CHOICE_TOOLS", {"ask_choices", "draft_commission"})
    out = {"choices": {"groups": [_group()], "submit_label": "Go"}}
    assert choices_block([("draft_commission", out)])["type"] == "choices"


def test_asked_last_turn_reads_the_last_finished_reply():
    asked = AIMessage(content="Pick a few.\n\n[Shown as choices: Budget, Style]")
    later = AIMessage(content="Here are some.")
    call = AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "1",
                                              "type": "tool_call"}])
    assert asked_last_turn([HumanMessage(content="hi"), asked, HumanMessage(content="Budget")])
    assert asked_last_turn([asked, call])
    assert not asked_last_turn([asked, HumanMessage(content="x"), later])
    assert not asked_last_turn([])


@pytest.mark.parametrize("reply,text", [
    ("Lovely! Pick a few:\n- Budget\n- Style", "Lovely! Pick a few."),
    ("Happy to help.\n\nSecond paragraph.", "Happy to help."),
    ("- only a list\n- of things", choices_mod.INVITE_FALLBACK),
    ("", choices_mod.INVITE_FALLBACK),
])
def test_invite_text(reply, text):
    assert invite_text(reply) == text


def test_invite_text_cuts_at_a_sentence_end():
    long = "First short sentence. " + "word " * 60 + "end."
    assert invite_text(long) == "First short sentence."
    no_end = "word " * 60
    cut = invite_text(no_end)
    assert len(cut) <= 200 and cut.endswith("…")


# ── ask_choices ─────────────────────────────────────────────────────────────

FACETS = {"categories": ["Painting", "Print"], "mediums": ["Oil", "Ink", "Giclee"],
          "prices": [60, 90, 120, 180, 240, 300, 420, 600, 900, 1500]}


def _ask(monkeypatch, topics, facets=FACETS):
    monkeypatch.setattr(pick_tools_mod, "catalogue_facets", lambda: facets)
    return pick_tools_mod.ask_choices.invoke({"topics": topics})


def test_ask_choices_output_shape(monkeypatch):
    out = _ask(monkeypatch, ["budget", "medium"])
    assert [g["key"] for g in out["choices"]["groups"]] == ["budget", "medium"]
    assert out["choices"]["groups"][0]["options"][0] == "Under $200"
    assert out["choices"]["submit_label"] == "Show matches"
    assert "Budget, Medium" in out["note"] and "Do not list the options" in out["note"]


def test_ask_choices_drops_unknown_and_duplicate_topics_and_keeps_three(monkeypatch):
    monkeypatch.setattr(pick_tools_mod, "catalogue_facets", lambda: FACETS)
    out = pick_tools_mod.ask_choices.func(
        topics=["room", "nope", "room", "style", "size", "budget"])
    assert [g["key"] for g in out["choices"]["groups"]] == ["room", "style", "size"]


def test_ask_choices_falls_back_to_the_default_topics(monkeypatch):
    monkeypatch.setattr(pick_tools_mod, "catalogue_facets", lambda: None)
    out = pick_tools_mod.ask_choices.func(topics=["category", "medium", "bogus"])
    assert tuple(g["key"] for g in out["choices"]["groups"]) == DEFAULT_TOPICS
    assert out["choices"]["groups"][0]["options"] == FIXED_BANDS


def test_facets_down_still_gives_budget_size_and_style(monkeypatch):
    out = _ask(monkeypatch, ["budget", "size", "style"], facets=None)
    groups = out["choices"]["groups"]
    assert [g["key"] for g in groups] == ["budget", "size", "style"]
    assert groups[0]["options"] == FIXED_BANDS
    assert groups[2]["multi"] is True


def test_every_topic_builds_a_valid_group():
    for key, build in TOPICS.items():
        group = build(FACETS)
        assert clean_groups([group]) == [group], key


# ── compare_works ───────────────────────────────────────────────────────────

def test_compare_works_rejects_bad_duplicate_and_comma_ids(monkeypatch):
    calls = []
    monkeypatch.setattr(pick_tools_mod.backend_client, "products_by_ids",
                        lambda ids: calls.append(ids) or [])
    for ids in (["a"], ["a", "a", " a "], ["a,b", "c d"], ["x" * 41, "b"], []):
        out = pick_tools_mod.compare_works.invoke({"artwork_ids": ids})
        assert out == {"error": "Pass two or three artwork ids from the cards shown or a search."}
    assert calls == []


def test_compare_works_keeps_the_first_three(monkeypatch):
    calls = []
    monkeypatch.setattr(pick_tools_mod.backend_client, "products_by_ids",
                        lambda ids: calls.append(ids) or [_row(i) for i in ids])
    out = pick_tools_mod.compare_works.invoke({"artwork_ids": [" a", "b", "a", "c", "d"]})
    assert calls == [["a", "b", "c"]]
    assert [i["id"] for i in out["items"]] == ["a", "b", "c"]
    assert [r["key"] for r in out["rows"]] == ["price", "size", "shape", "medium", "framing"]
    assert "Do not repeat it" in out["note"]
    assert compare_block([("compare_works", out)]) is not None


def test_compare_works_backend_down(monkeypatch):
    def down(ids):
        raise BackendUnavailable("down")
    monkeypatch.setattr(pick_tools_mod.backend_client, "products_by_ids", down)
    out = pick_tools_mod.compare_works.invoke({"artwork_ids": ["a", "b"]})
    assert "temporarily unavailable" in out["error"]


def test_compare_works_with_only_one_sellable_work(monkeypatch):
    monkeypatch.setattr(pick_tools_mod.backend_client, "products_by_ids",
                        lambda ids: [_row("a")])
    out = pick_tools_mod.compare_works.invoke({"artwork_ids": ["a", "b"]})
    assert "offer to find similar works" in out["error"]


def test_compare_works_reports_its_own_row(monkeypatch):
    monkeypatch.setattr(pick_tools_mod.backend_client, "products_by_ids",
                        lambda ids: [_row(i) for i in ids])
    rows = []
    pick_tools_mod.compare_works.invoke({"artwork_ids": ["a", "b"]},
                                        config={"callbacks": [StepEmitter(rows.append)]})
    assert rows and rows[0]["label"] == "Setting the works side by side"


def test_compare_works_config_is_hidden_from_the_model():
    schema = pick_tools_mod.compare_works.tool_call_schema.model_json_schema()
    assert "config" not in schema["properties"]
    assert set(schema["properties"]) == {"artwork_ids"}


# ── tool registration ───────────────────────────────────────────────────────

def test_pick_tools_and_flags(monkeypatch):
    names = lambda ts: [t.name for t in ts]  # noqa: E731
    assert names(pick_tools_mod.pick_tools(False, False)) == []
    assert names(pick_tools_mod.pick_tools(True, True)) == ["ask_choices", "compare_works"]
    monkeypatch.setattr(pick_tools_mod.app_config, "CHAT_BLOCKS_ENABLED", False)
    monkeypatch.setattr(pick_tools_mod.pick_flags, "CHAT_CHOICES_ENABLED", True)
    monkeypatch.setattr(pick_tools_mod.pick_flags, "CHAT_COMPARE_ENABLED", True)
    assert pick_tools_mod.tools() == []
    monkeypatch.setattr(pick_tools_mod.app_config, "CHAT_BLOCKS_ENABLED", True)
    monkeypatch.setattr(pick_tools_mod.pick_flags, "CHAT_CHOICES_ENABLED", False)
    assert names(pick_tools_mod.tools()) == ["compare_works"]


# ── apply_picks ─────────────────────────────────────────────────────────────

CHOICES_OUT = {"choices": {"groups": [_group()], "submit_label": "Go"}}
PRODUCTS = {"type": "products", "items": [{"id": "p1", "title": "Blue Hour"}]}
CHIPS = [{"label": "More", "message": "More"}]


def test_compare_drops_cards_choices_and_tables():
    results = [("compare_works", _compare_output("a", "b")), ("ask_choices", CHOICES_OUT)]
    reply = "Both work:\n- Work a\n- Work b\n\n| | a | b |\n|---|---|---|\n\nI'd pick a."
    picks = apply_picks(results, reply, PRODUCTS, CHIPS, [], False)
    assert picks.products is None and picks.choices is None
    assert picks.compare["type"] == "compare" and picks.chips == CHIPS
    assert "|" not in picks.reply and "Work a" not in picks.reply
    assert pick_notes(picks) == ['[Shown as comparison: a "Work a"; b "Work b"]']


def test_choices_replace_chips_and_cut_the_text():
    picks = apply_picks([("ask_choices", CHOICES_OUT)], "Lovely! Pick a few:\n- Budget",
                        None, CHIPS, [], False)
    assert picks.choices["type"] == "choices" and picks.chips == []
    assert picks.reply == "Lovely! Pick a few."
    assert pick_notes(picks) == ["[Shown as choices: Style]"]


@pytest.mark.parametrize("products,has_image,earlier", [
    (PRODUCTS, False, []),
    (None, True, []),
    (None, False, [AIMessage(content="x\n\n[Shown as choices: Style]")]),
])
def test_choices_dropped_with_cards_a_photo_or_choices_just_before(products, has_image,
                                                                   earlier):
    picks = apply_picks([("ask_choices", CHOICES_OUT)], "Pick:", products, CHIPS, earlier,
                        has_image)
    assert picks.choices is None and picks.chips == CHIPS and picks.reply == "Pick:"


def test_room_preview_compare_chips_stay_within_four_blocks():
    results = [("compare_works", _compare_output("a", "b", "c")), ("ask_choices", CHOICES_OUT),
               ("search_art", [{"id": "p1"}])]
    picks = apply_picks(results, "I'd pick a.", PRODUCTS, CHIPS, [], True)
    blocks = ["room", "preview"] + [k for k, v in (("compare", picks.compare),
                                                   ("products", picks.products),
                                                   ("chips", picks.chips),
                                                   ("choices", picks.choices)) if v]
    assert blocks == ["room", "preview", "compare", "chips"]
