"""Reply blocks (products cards and chips) built from this turn's tool results."""
import json
import logging

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent import blocks, orchestrator
from app.agent.blocks import (cards_note, clean_title, products_block, split_chips,
                              turn_tool_messages)
from app.agent.prompts import SYSTEM_PROMPT, SYSTEM_PROMPT_BLOCKS
from app.agent.tools import artwork
from app.services.backend_client import to_card


def _card(i, **extra):
    return {"id": f"p{i}", "title": f"Title {i}", "artist": f"artist{i}", "price": "120.00",
            "currency": "USD", "medium": "Oil", "size": "50x70 cm", "category": "painting",
            "image_url": f"/uploads/p{i}.jpg", **extra}


def _call(name, call_id="c1"):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": {}, "id": call_id, "type": "tool_call"}])


def _tool(name, output, call_id="c1", status="success"):
    content = output if isinstance(output, str) else json.dumps(output)
    return ToolMessage(content=content, name=name, tool_call_id=call_id, status=status)


# ── turn_tool_messages ──────────────────────────────────────────────────────

def test_only_tool_results_after_this_turns_user_message_are_used():
    messages = [
        HumanMessage(content="old", id="u-old"), _call("search_art"),
        _tool("search_art", [_card(1)]), AIMessage(content="earlier"),
        HumanMessage(content="new", id="u-new"), _call("search_art", "c2"),
        _tool("search_art", [_card(2)], "c2"),
    ]
    assert turn_tool_messages(messages, "u-new") == [("search_art", [_card(2)])]


def test_falls_back_to_after_the_last_human_message_when_the_id_is_missing():
    messages = [
        HumanMessage(content="old"), _tool("search_art", [_card(1)]),
        HumanMessage(content="new"), _tool("search_art", [_card(2)]),
    ]
    assert turn_tool_messages(messages, "not-there") == [("search_art", [_card(2)])]
    assert turn_tool_messages(messages, None) == [("search_art", [_card(2)])]


def test_failed_and_non_json_tool_messages_are_skipped():
    messages = [
        HumanMessage(content="hi", id="u"),
        _tool("search_art", "Error: boom", status="error"),
        _tool("search_art", "plain text, not json"),
        _tool("filter_by_category", [_card(3)]),
    ]
    assert turn_tool_messages(messages, "u") == [("filter_by_category", [_card(3)])]


def test_a_real_tool_node_stores_tool_output_as_json(monkeypatch):
    rows = [{"id": "p1", "title": "Blue Hour", "price": 99, "images": ["/uploads/a.jpg"],
             "seller": {"username": "mira"}, "currency": "EUR"}]
    monkeypatch.setattr(artwork, "search_artworks", lambda *a, **k: rows)
    call = AIMessage(content="", tool_calls=[
        {"name": "search_art", "args": {"query": "blue"}, "id": "c1", "type": "tool_call"}])
    builder = StateGraph(MessagesState)  # ToolNode needs a graph run around it
    builder.add_node("tools", ToolNode([artwork.search_art]))
    builder.set_entry_point("tools")
    msgs = builder.compile().invoke({"messages": [HumanMessage(content="x", id="u"), call]})
    assert isinstance(msgs["messages"][-1], ToolMessage)
    block = products_block(turn_tool_messages(msgs["messages"], "u"))
    assert block == {"type": "products", "items": [{
        "id": "p1", "title": "Blue Hour", "artist": "mira", "medium": "", "size": "",
        "price": "99", "currency": "EUR", "image_url": "/uploads/a.jpg"}]}


# ── products_block ──────────────────────────────────────────────────────────

def test_products_dedupe_by_id_and_cap_at_five():
    results = [("search_art", [_card(1), _card(2), _card(1, title="dupe")]),
               ("get_item_details", {"id": "p9", "title": "details are not cards"}),
               ("find_artwork_by_title", _card(3))]
    block = products_block(results)
    assert block["type"] == "products"
    assert [i["id"] for i in block["items"]] == ["p3", "p1", "p2"]
    assert block["items"][1]["title"] == "Title 1"  # first of each id wins
    many = products_block([("filter_by_category", [_card(i) for i in range(1, 10)])])
    assert [i["id"] for i in many["items"]] == ["p1", "p2", "p3", "p4", "p5"]


def test_a_second_search_in_one_turn_comes_first():
    # The model rejected the first results and searched again: its text describes these.
    results = [("search_art", [_card(1), _card(2), _card(3)]),
               ("search_art", [_card(4), _card(2), _card(5)])]
    block = products_block(results)
    assert [i["id"] for i in block["items"]] == ["p4", "p2", "p5", "p1", "p3"]
    assert set(block["items"][0]) == {"id", "title", "artist", "medium", "size", "price",
                                       "currency", "image_url"}


def test_errors_notes_and_non_product_tools_give_no_block():
    results = [
        ("search_art", {"error": "unavailable"}),
        ("search_art", {"results": [], "note": "No artworks matched."}),
        ("filter_by_category", [{"error": "unavailable"}]),
        ("find_artwork_by_title", {"error": "No artwork found"}),
        ("visualize_on_wall", {"preview_url": "https://x/y.png"}),
        ("search_art", [{"title": "no id"}, "junk"]),
    ]
    assert products_block(results) is None


def test_missing_currency_defaults_to_usd():
    item = products_block([("search_art", [{"id": "p1", "title": "T", "price": "5"}])])["items"][0]
    assert item["currency"] == "USD" and item["artist"] == "" and item["image_url"] == ""


def test_to_card_carries_artist_and_currency():
    card = to_card({"id": "p1", "title": "T", "price": 10, "images": ["/uploads/a.jpg"],
                    "seller": {"id": "s1", "username": "mira"}, "currency": "EUR"})
    assert card["artist"] == "mira" and card["currency"] == "EUR"
    bare = to_card({"id": "p2", "title": "T", "price": 10})
    assert bare["artist"] == "" and bare["currency"] == "USD"


# ── split_chips ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw,text,chips", [
    ("Two calm pieces.\nCHIPS: Smaller ones | Warmer tones | Under budget",
     "Two calm pieces.", ["Smaller ones", "Warmer tones", "Under budget"]),
    ("No chips here.", "No chips here.", []),
    ("Hi.\n**CHIPS:** a | b | c | d", "Hi.", ["a", "b", "c"]),
    ("Hi.\nCHIPS: ok | " + "x" * 41 + " | see https://evil.example | www.x.com | ok",
     "Hi.", ["ok"]),
    ("Hi.\nchips: \"Quoted one\" |  | /uploads/a.jpg", "Hi.", ["Quoted one"]),
    ("CHIPS: only chips", "", ["only chips"]),
    ("Here you go.\n\n[Shown as cards: p1 \"Blue\"; p2 \"Red\"]\nCHIPS: More",
     "Here you go.", ["More"]),
    ("Want more? CHIPS: Smaller | Warmer", "Want more?", ["Smaller", "Warmer"]),
    ("Two parts joined by _text_of **CHIPS:** a | b", "Two parts joined by _text_of", ["a", "b"]),
    ("I love these chips: crisp lines.", "I love these chips: crisp lines.", []),
    ("Nice.\n---\nCHIPS: a", "Nice.\n---", ["a"]),
    ("Nice.\n✨✨\nCHIPS: a | b", "Nice.\n✨✨", ["a", "b"]),
])
def test_split_chips(raw, text, chips):
    got_text, got_chips = split_chips(raw)
    assert got_text == text
    assert got_chips == [{"label": c, "message": c} for c in chips]


def test_cards_note_lists_ids_and_titles_on_one_line():
    block = products_block([("search_art", [_card(1, title='Say "hi"\n[x]'), _card(2)])])
    note = cards_note(block)
    assert note == "[Shown as cards: p1 \"Say 'hi' (x)\"; p2 \"Title 2\"]"
    assert split_chips(f"Reply.\n{note}") == ("Reply.", [])


@pytest.mark.parametrize("value, limit, out", [
    (None, 80, ""),
    (42, 80, ""),
    ("  Blue\n\tnight   sky ", 80, "Blue night sky"),
    ("abcdefghij", 4, "abcd"),
    ('Say "hi"', 80, "Say 'hi'"),
    ("[a]", 80, "(a)"),
    ("<b>", 80, "(b)"),
])
def test_clean_title_is_one_safe_clipped_line(value, limit, out):
    assert clean_title(value, limit) == out


def test_clean_title_clips_before_replacing():
    assert clean_title("x" * 79 + '"tail', 80) == "x" * 79 + "'"


# ── the chat turn, flag on and off ──────────────────────────────────────────

@pytest.fixture
def turn(monkeypatch):
    seen = {"prompts": []}
    monkeypatch.setattr(orchestrator, "_load_session", lambda _uid: orchestrator.StoredSession([
        HumanMessage(content="earlier", id="old"), _call("search_art", "c0"),
        _tool("search_art", [_card(7)], "c0"), AIMessage(content="earlier reply")]))
    monkeypatch.setattr(orchestrator, "_save_session",
                        lambda _uid, history, **_k: seen.__setitem__("history", history))
    seen["reply"] = "Two calm pieces for a quiet room.\nCHIPS: Smaller ones | Warmer tones"

    def fake_invoke(state, config=None):
        seen["prompts"].append(orchestrator.system_prompt())
        return {"messages": state["messages"] + [
            _call("search_art", "c1"),
            _tool("search_art", [_card(1), _card(2)], "c1"),
            AIMessage(content=seen["reply"])]}

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    return seen


def test_flag_off_keeps_todays_reply_prompt_and_history(turn, monkeypatch):
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", False)
    out = orchestrator.process_message("anon:x", "calm art")
    assert out == {"response": turn["reply"], "blocks": [], "title": None}
    assert turn["prompts"] == [SYSTEM_PROMPT]
    assert turn["history"][-1].content == turn["reply"]


def test_flag_on_returns_cards_and_chips_and_remembers_the_cards(turn, monkeypatch):
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    out = orchestrator.process_message("anon:x", "calm art")
    assert out["response"] == "Two calm pieces for a quiet room."
    assert [b["type"] for b in out["blocks"]] == ["products", "chips"]
    assert [i["id"] for i in out["blocks"][0]["items"]] == ["p1", "p2"]  # not p7 from history
    assert out["blocks"][1]["items"] == [{"label": "Smaller ones", "message": "Smaller ones"},
                                         {"label": "Warmer tones", "message": "Warmer tones"}]
    assert turn["prompts"][0] != SYSTEM_PROMPT and "CHIPS:" in turn["prompts"][0]
    saved = turn["history"][-1].content
    assert saved.startswith("Two calm pieces for a quiet room.")
    assert saved.endswith('[Shown as cards: p1 "Title 1"; p2 "Title 2"]')
    assert "CHIPS" not in saved


def test_flag_off_still_strips_an_echoed_cards_note(turn, monkeypatch):
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", False)
    turn["reply"] = 'The first one is lovely.\n[Shown as cards: p1 "Title 1"]'
    out = orchestrator.process_message("anon:x", "the first one")
    assert out == {"response": "The first one is lovely.", "blocks": [], "title": None}
    assert turn["history"][-1].content == "The first one is lovely."


def test_blocks_prompt_has_no_preview_line():
    # The preview block shows the image: the text must not carry its URL.
    assert "PREVIEW: {preview_url" not in SYSTEM_PROMPT_BLOCKS
    assert "PREVIEW: {preview_url" in SYSTEM_PROMPT  # flag off: unchanged
    assert "Never write a PREVIEW line" in SYSTEM_PROMPT_BLOCKS
    assert "AI preview" in SYSTEM_PROMPT_BLOCKS
    assert "no artwork image URLs" in SYSTEM_PROMPT_BLOCKS


def test_flag_on_chips_only_reply_goes_to_recovery(turn, monkeypatch):
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    turn["reply"] = "CHIPS: a | b"
    monkeypatch.setattr(orchestrator, "_recover_reply",
                        lambda *_a, **_k: "Recovered text.\nCHIPS: Try prints")
    out = orchestrator.process_message("anon:x", "calm art")
    assert out["response"] == "Recovered text."
    assert out["blocks"][1] == {"type": "chips",
                                "items": [{"label": "Try prints", "message": "Try prints"}]}


def test_flag_on_fixed_fallback_gets_no_chips(turn, monkeypatch):
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    turn["reply"] = ""
    monkeypatch.setattr(orchestrator, "_recover_reply", lambda *_a, **_k: "CHIPS: x")
    out = orchestrator.process_message("anon:x", "calm art")
    assert out["response"] == orchestrator._FALLBACK_REPLY
    assert [b["type"] for b in out["blocks"]] == ["products"]


def test_turn_log_counts_blocks_and_never_names_a_card(turn, monkeypatch):
    lines = []

    class _H(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    handler, log = _H(), logging.getLogger("koli.turn")
    old = log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
        orchestrator.process_message("anon:x", "calm art")
        monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", False)
        orchestrator.process_message("anon:x", "calm art")
    finally:
        log.removeHandler(handler)
        log.setLevel(old)
    on, off = (json.loads(line) for line in lines)
    assert on["blocks"] == {"products": 2, "chips": 2, "room": 0, "preview": 0}
    assert off["blocks"] == {"products": 0, "chips": 0, "room": 0, "preview": 0}
    assert "Title 1" not in lines[0] and "Smaller ones" not in lines[0]


def test_blocks_module_has_no_logging():
    assert "logger" not in vars(blocks) and "logging" not in vars(blocks)
