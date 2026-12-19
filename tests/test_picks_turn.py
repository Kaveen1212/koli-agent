"""Choices and compare through a whole turn (orchestrator + turn_parts/picks.py), with a
fake graph. Hermetic: no Gemini, no DB, no backend."""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import orchestrator, picks as pick_flags
from app.agent.compare import compare_rows
from app.services.backend_client import to_card

ROOM_URL = "/uploads/chat/room.jpg"


def _row(pid):
    return {"id": pid, "title": f"Work {pid}", "price": "300.00", "currency": "USD",
            "medium": "Ink", "widthCm": "40", "heightCm": "50", "framing": "UNFRAMED",
            "images": [], "seller": {"username": "ana"}}


COMPARE = {"items": [to_card(_row("a")), to_card(_row("b"))],
           "rows": compare_rows([_row("a"), _row("b")]), "note": "n"}
CHOICES = {"choices": {"groups": [
    {"key": "budget", "label": "Budget", "multi": False, "options": ["Under $150", "Any budget"]},
    {"key": "style", "label": "Style", "multi": True, "options": ["Abstract", "Minimal"]}],
    "submit_label": "Show matches"}, "note": "n"}
CARD = {"id": "p1", "title": "Blue Hour", "price": "10", "image_url": ""}


def _call(name, call_id):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": {}, "id": call_id, "type": "tool_call"}])


def _tool(name, output, call_id):
    return ToolMessage(content=json.dumps(output), name=name, tool_call_id=call_id)


@pytest.fixture
def turn(monkeypatch):
    seen = {"earlier": [], "tools": [], "reply": "Hi"}
    monkeypatch.setattr(orchestrator, "_load_session", lambda _uid: orchestrator.StoredSession(list(seen["earlier"])))
    monkeypatch.setattr(orchestrator, "_save_session",
                        lambda _uid, history, **_k: seen.__setitem__("history", history))

    def fake_invoke(state, config=None):
        extra = []
        for i, (name, output) in enumerate(seen["tools"]):
            extra += [_call(name, f"c{i}"), _tool(name, output, f"c{i}")]
        return {"messages": state["messages"] + extra + [AIMessage(content=seen["reply"])]}

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    monkeypatch.setattr(pick_flags, "CHAT_CHOICES_ENABLED", True)
    monkeypatch.setattr(pick_flags, "CHAT_COMPARE_ENABLED", True)
    return seen


def test_compare_turn(turn):
    turn["tools"] = [("compare_works", COMPARE)]
    turn["reply"] = ("Here they are:\n- **Work a**\n- Work b\n\n| | A | B |\n|---|---|---|\n"
                     "| Price | $300 | $300 |\n\nI'd pick Work a for the hallway.\n"
                     "CHIPS: More like Work a")
    out = orchestrator.process_message("u1", "a or b?")
    assert [b["type"] for b in out["blocks"]] == ["compare", "chips"]
    assert not any(line.lstrip().startswith("|") or line.count("|") >= 2
                   for line in out["response"].split("\n"))
    assert out["response"] == "Here they are.\n\nI'd pick Work a for the hallway."
    saved = turn["history"][-1].content
    assert saved.endswith('[Shown as comparison: a "Work a"; b "Work b"]')
    assert "[Shown as cards:" not in saved


def test_compare_turn_drops_the_cards(turn):
    turn["tools"] = [("search_art", [CARD]), ("compare_works", COMPARE)]
    turn["reply"] = "I'd pick Work a."
    out = orchestrator.process_message("u1", "compare the first two")
    assert [b["type"] for b in out["blocks"]] == ["compare"]


def test_choices_turn(turn):
    turn["tools"] = [("ask_choices", CHOICES)]
    turn["reply"] = "Lovely! Pick a few:\n- Budget\n- Style\nCHIPS: x"
    out = orchestrator.process_message("u1", "a gift for my sister")
    assert [b["type"] for b in out["blocks"]] == ["choices"]
    assert out["response"] == "Lovely! Pick a few."
    assert out["blocks"][0]["submit_label"] == "Show matches"
    assert turn["history"][-1].content.endswith("[Shown as choices: Budget, Style]")


@pytest.mark.parametrize("case", ["cards", "photo", "asked"])
def test_choices_dropped(turn, case):
    turn["tools"] = [("ask_choices", CHOICES)]
    turn["reply"] = "Some ideas.\nCHIPS: More"
    kwargs = {}
    if case == "cards":
        turn["tools"].append(("search_art", [CARD]))
    elif case == "photo":
        kwargs["image_url"] = ROOM_URL
    else:
        turn["earlier"] = [HumanMessage(content="gift"),
                           AIMessage(content="Pick.\n\n[Shown as choices: Budget]")]
    out = orchestrator.process_message("u1", "Budget: Any budget.", **kwargs)
    types = [b["type"] for b in out["blocks"]]
    assert "choices" not in types and "chips" in types


def test_blocks_off_sends_nothing_and_keeps_the_text(turn, monkeypatch):
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", False)
    turn["tools"] = [("compare_works", COMPARE)]
    turn["reply"] = "| a | b |\nI'd pick a."
    out = orchestrator.process_message("u1", "a or b?")
    assert out == {"response": "| a | b |\nI'd pick a.", "blocks": [], "title": None}


def test_flags_off_leave_the_turn_alone(turn, monkeypatch):
    monkeypatch.setattr(pick_flags, "CHAT_CHOICES_ENABLED", False)
    monkeypatch.setattr(pick_flags, "CHAT_COMPARE_ENABLED", False)
    turn["tools"] = [("ask_choices", CHOICES)]
    turn["reply"] = "Pick:\n- Budget"
    out = orchestrator.process_message("u1", "gift")
    assert out["blocks"] == [] and out["response"] == "Pick:\n• Budget"


def test_system_prompt_sections_follow_their_flags(monkeypatch):
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    monkeypatch.setattr(pick_flags, "CHAT_CHOICES_ENABLED", True)
    monkeypatch.setattr(pick_flags, "CHAT_COMPARE_ENABLED", False)
    prompt = orchestrator.system_prompt()
    assert "ask_choices" in prompt and "compare_works" not in prompt
    assert prompt.index("## TAPPABLE CHOICES") < prompt.index("## SUGGESTION CHIPS")
    monkeypatch.setattr(pick_flags, "CHAT_CHOICES_ENABLED", False)
    monkeypatch.setattr(pick_flags, "CHAT_COMPARE_ENABLED", True)
    prompt = orchestrator.system_prompt()
    assert "ask_choices" not in prompt and "compare_works" in prompt
    monkeypatch.setattr(pick_flags, "CHAT_COMPARE_ENABLED", False)
    assert orchestrator.system_prompt() == orchestrator.SYSTEM_PROMPT_BLOCKS
    monkeypatch.setattr(pick_flags, "CHAT_COMPARE_ENABLED", True)
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", False)
    assert orchestrator.system_prompt() == orchestrator.SYSTEM_PROMPT
