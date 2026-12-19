"""Taste and colour moments in the whole turn (taste-colour): the moment's cards win over
the model's search, block order, a deck turn drops its chips, history notes are saved, and
with the flags off the turn is unchanged. Hermetic: no Gemini, no DB, no backend."""
import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.agent import moments, orchestrator
from app.agent import turn_parts
from app.agent.turn_parts import moments as moments_part


def _call(name, call_id):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": {}, "id": call_id, "type": "tool_call"}])


def _tool(name, output, call_id):
    return ToolMessage(content=json.dumps(output), name=name, tool_call_id=call_id)


def _card(pid, title=None):
    return {"id": pid, "title": title or f"Work {pid}", "artist": "", "price": "100",
            "currency": "USD", "medium": "Oil", "size": "", "category": "Painting",
            "image_url": f"/uploads/{pid}.jpg"}


ROOM = {"palette": [{"name": "Clay", "hex": "#b5653b"}], "light": "Soft", "style": "Calm",
        "advice": "Warm tones suit it."}


@pytest.fixture
def turn(monkeypatch):
    """A turn whose model calls the given tools and answers with `reply`."""
    seen = {"tools": [], "reply": "Here they are.\nCHIPS: More like these | Cheaper"}
    monkeypatch.setattr(orchestrator, "_load_session", lambda _uid: orchestrator.StoredSession([]))
    monkeypatch.setattr(orchestrator, "_save_session",
                        lambda _uid, history, **_k: seen.__setitem__("history", history))
    monkeypatch.setattr(orchestrator, "load_focus", lambda pid: None)
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    monkeypatch.setattr(turn_parts, "_parts", lambda: (moments_part,))
    monkeypatch.setattr(moments, "CHAT_BLOCKS_ENABLED", True)
    monkeypatch.setattr(moments, "CHAT_TASTE_ENABLED", True)
    monkeypatch.setattr(moments, "CHAT_COLOUR_MATCH_ENABLED", True)
    monkeypatch.setattr(moments.colour_service, "ready", lambda: True)

    def fake_invoke(state, config=None):
        seen["config"] = config
        msgs = []
        for i, (name, output) in enumerate(seen["tools"]):
            msgs += [_call(name, f"t{i}"), _tool(name, output, f"t{i}")]
        return {"messages": state["messages"] + msgs + [AIMessage(content=seen["reply"])]}

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    return seen


def _infer(monkeypatch):
    monkeypatch.setattr(moments.taste_service, "infer", lambda liked, passed: {
        "picks": [_card("n1"), _card("n2")], "liked": [_card("l1"), _card("l2")],
        "passed": [_card("p1")], "traits": ["Painting", "Under $200"]})


def test_on_a_taste_turn_only_the_picks_show_even_when_the_model_searched(turn, monkeypatch):
    _infer(monkeypatch)
    turn["tools"] = [("search_art", [_card("s1"), _card("s2")])]
    out = orchestrator.process_message(
        "anon:x", "These are the ones I'd hang.",
        context={"taste": {"liked": ["l1", "l2"], "passed": ["p1"]}})
    assert [b["type"] for b in out["blocks"]] == ["taste", "products", "chips"]
    assert [i["id"] for i in out["blocks"][1]["items"]] == ["n1", "n2"]
    assert out["blocks"][0]["traits"] == ["Painting", "Under $200"]
    # The note reached the model through the run config.
    assert "[Taste picks]" in turn["config"]["configurable"]["focus_note"]
    saved = turn["history"][-1].content
    assert '[Shown as cards: n1 "Work n1"; n2 "Work n2"]' in saved
    assert "[Shown as taste: picked l1" in saved
    assert "Taste picks" not in saved   # the note itself is never saved


def test_a_colour_turn_shows_the_colour_then_its_matches(turn, monkeypatch):
    monkeypatch.setattr(moments.colour_service, "colour_matches",
                        lambda h: [{"id": "m1", "title": "Dune", "images": []}])
    turn["reply"] = "Dune picks up your clay wall."
    out = orchestrator.process_message(
        "anon:x", "Show me works that carry clay",
        context={"colour": {"hex": "#b5653b", "name": "Clay"}})
    assert out["blocks"] == [
        {"type": "colour", "hex": "#b5653b", "name": "Clay"},
        {"type": "products", "items": [{"id": "m1", "title": "Dune", "artist": "",
                                        "medium": "", "size": "", "price": "",
                                        "currency": "USD", "image_url": ""}]}]
    assert "[Shown as colour match: #b5653b Clay]" in turn["history"][-1].content


def test_a_colour_turn_whose_only_match_is_the_open_work_shows_no_colour_block(
        turn, monkeypatch):
    monkeypatch.setattr(moments.colour_service, "colour_matches",
                        lambda h: [{"id": "c1", "title": "Open", "images": []}])
    out = orchestrator.process_message(
        "anon:x", "Show me works that carry clay", focus_id="c1",
        context={"colour": {"hex": "#b5653b", "name": "Clay"}})
    assert [b["type"] for b in out["blocks"]] == ["chips"]


def test_a_deck_turn_shows_the_deck_and_drops_its_chips(turn):
    turn["tools"] = [("taste_deck", {"pairs": [[_card("a"), _card("b")],
                                               [_card("c"), _card("d")],
                                               [_card("e"), _card("f")]], "note": "3 pairs"})]
    turn["reply"] = "Three quick picks will show your taste.\nCHIPS: Skip | Show me prints"
    out = orchestrator.process_message("anon:x", "Help me find my taste")
    assert [b["type"] for b in out["blocks"]] == ["taste_deck"]
    assert len(out["blocks"][0]["pairs"]) == 3
    assert out["response"] == "Three quick picks will show your taste."
    assert '[Shown as taste deck: a "Work a"; b "Work b"' in turn["history"][-1].content


def test_the_room_card_is_matchable_when_ready(turn, monkeypatch):
    turn["tools"] = [("analyze_room", ROOM)]
    out = orchestrator.process_message("anon:x", "what suits my room?")
    assert out["blocks"][0]["type"] == "room" and out["blocks"][0]["matchable"] is True
    monkeypatch.setattr(moments.colour_service, "ready", lambda: False)
    out = orchestrator.process_message("anon:x", "what suits my room?")
    assert "matchable" not in out["blocks"][0]


def test_with_the_flags_off_the_turn_is_unchanged(turn, monkeypatch):
    monkeypatch.setattr(moments, "CHAT_TASTE_ENABLED", False)
    monkeypatch.setattr(moments, "CHAT_COLOUR_MATCH_ENABLED", False)
    monkeypatch.setattr(moments.taste_service, "infer", lambda *a: pytest.fail("off"))
    turn["tools"] = [("analyze_room", ROOM), ("search_art", [_card("s1")])]
    with_moment = orchestrator.process_message(
        "anon:x", "hi", context={"taste": {"liked": ["l1"], "passed": []}})
    saved_with = turn["history"][-1].content
    monkeypatch.setattr(turn_parts, "_parts", lambda: ())
    plain = orchestrator.process_message("anon:x", "hi")
    assert with_moment == plain
    assert saved_with == turn["history"][-1].content
    assert [b["type"] for b in plain["blocks"]] == ["room", "products", "chips"]
    assert "matchable" not in plain["blocks"][0]
    assert turn["config"]["configurable"]["focus_note"] is None


def test_the_prompt_section_follows_the_taste_flag(turn, monkeypatch):
    prompt = orchestrator.system_prompt()
    assert "## TASTE PICKS" in prompt
    assert prompt.index("## TASTE PICKS") < prompt.index("## SUGGESTION CHIPS")
    monkeypatch.setattr(moments, "CHAT_TASTE_ENABLED", False)
    assert "## TASTE PICKS" not in orchestrator.system_prompt()
    assert orchestrator.system_prompt() == orchestrator.SYSTEM_PROMPT_BLOCKS
