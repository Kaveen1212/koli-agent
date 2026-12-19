"""Chat focus in the turn: the note reaches the model as a second SystemMessage via
the run config, is never saved, the user message keeps `[Viewing: …]`, and the open
work never shows as a card. Hermetic: no Gemini, no DB, no backend."""
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent import focus, orchestrator
from app.agent.blocks import products_block, strip_cards_note

WORK = {"id": "c1", "title": "Heavenly Skies", "artist": "demo gallery",
        "medium": "Oil on canvas", "size": "60×75 cm", "price": "$820"}


def _call(name, call_id):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": {}, "id": call_id, "type": "tool_call"}])


def _tool(name, output, call_id):
    return ToolMessage(content=json.dumps(output), name=name, tool_call_id=call_id)


def _card(pid, title):
    return {"id": pid, "title": title, "price": "500", "image_url": ""}


class _Model:
    def __init__(self):
        self.seen = []

    def invoke(self, messages, config=None):
        self.seen.append(messages)
        return AIMessage(content="ok")


# ── the model call ──────────────────────────────────────────────────────────

def test_agent_node_adds_the_focus_note_as_a_second_system_message(monkeypatch):
    fake = _Model()
    monkeypatch.setattr(orchestrator, "model_with_tools", fake)
    orchestrator.agent_node({"messages": [HumanMessage(content="what size?")]},
                            {"configurable": {"focus_note": "NOTE"}})
    sent = fake.seen[0]
    assert [type(m) for m in sent] == [SystemMessage, SystemMessage, HumanMessage]
    assert sent[0].content == orchestrator.system_prompt() and sent[1].content == "NOTE"


def test_agent_node_without_a_focus_sends_only_the_prompt(monkeypatch):
    fake = _Model()
    monkeypatch.setattr(orchestrator, "model_with_tools", fake)
    orchestrator.agent_node({"messages": [HumanMessage(content="hi")]}, {"configurable": {}})
    assert [type(m) for m in fake.seen[0]] == [SystemMessage, HumanMessage]


def test_recovery_keeps_the_focus_note(monkeypatch):
    fake = _Model()

    class _Base:
        def bind_tools(self, tools, tool_choice=None):
            return fake

    monkeypatch.setattr(orchestrator, "model", _Base())
    assert orchestrator._recover_reply([HumanMessage(content="it?")], note="NOTE") == "ok"
    assert isinstance(fake.seen[0][1], SystemMessage) and fake.seen[0][1].content == "NOTE"


# ── the whole turn ──────────────────────────────────────────────────────────

@pytest.fixture
def turn(monkeypatch):
    seen = {}
    monkeypatch.setattr(orchestrator, "_load_session", lambda _uid: orchestrator.StoredSession([]))
    monkeypatch.setattr(orchestrator, "_save_session",
                        lambda _uid, history, **_k: seen.__setitem__("history", history))
    monkeypatch.setattr(orchestrator, "load_focus",
                        lambda pid: dict(WORK) if pid == "c1" else None)

    def fake_invoke(state, config=None):
        seen["config"] = config
        return {"messages": state["messages"] + [
            _call("similar_to", "s1"),
            _tool("similar_to", [_card("c1", "Heavenly Skies"), _card("c2", "Blue Jays")], "s1"),
            AIMessage(content="Here is one in the same warm palette.")]}

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    return seen


def test_a_turn_with_focus_sends_the_note_saves_the_viewing_note_and_drops_the_open_work(turn):
    out = orchestrator.process_message("anon:x", "similar works under $1,000", focus_id="c1")
    assert turn["config"]["configurable"]["focus_note"] == focus.focus_note(WORK)
    assert turn["config"]["configurable"]["user_id"] == "anon:x"
    assert [i["id"] for i in out["blocks"][0]["items"]] == ["c2"]
    user_msg, reply = turn["history"][-2], turn["history"][-1]
    assert user_msg.content == 'similar works under $1,000\n\n[Viewing: c1 "Heavenly Skies"]'
    assert "Viewing" not in out["response"]
    # The focus note is never saved: no stored message carries its text.
    saved = [orchestrator._text_of(m) for m in turn["history"]]
    assert not any("Shopper is viewing" in t or "catalogue_data" in t for t in saved)
    assert reply.content.endswith('[Shown as cards: c2 "Blue Jays"]')


def test_a_streamed_turn_with_focus_gets_the_same_note_viewing_note_and_exclusion(turn):
    rows = []
    out = orchestrator.process_message("anon:x", "similar works under $1,000", focus_id="c1",
                                       on_step=rows.append)
    configurable = turn["config"]["configurable"]
    assert configurable["focus_note"] == focus.focus_note(WORK)
    assert any(type(cb).__name__ == "StepEmitter" for cb in turn["config"]["callbacks"])
    assert [i["id"] for i in out["blocks"][0]["items"]] == ["c2"]
    assert turn["history"][-2].content == 'similar works under $1,000\n\n[Viewing: c1 "Heavenly Skies"]'


def test_an_unknown_work_gives_a_normal_turn(turn):
    out = orchestrator.process_message("anon:x", "what size is it?", focus_id="c404")
    assert turn["config"]["configurable"]["focus_note"] is None
    assert turn["history"][-2].content == "what size is it?"
    assert out["response"] == "Here is one in the same warm palette."


def test_no_page_gives_a_normal_turn(turn):
    orchestrator.process_message("anon:x", "hello")
    assert turn["config"]["configurable"]["focus_note"] is None
    assert turn["history"][-2].content == "hello"


# ── the safety net and the echo ─────────────────────────────────────────────

def test_products_block_drops_the_open_work():
    results = [("search_art", [_card("c1", "Heavenly Skies"), _card("c2", "Blue Jays")])]
    assert [i["id"] for i in products_block(results, exclude_id="c1")["items"]] == ["c2"]
    assert products_block([("similar_to", [_card("c1", "Heavenly Skies")])],
                          exclude_id="c1") is None
    assert [i["id"] for i in products_block(results)["items"]] == ["c1", "c2"]


def test_an_echoed_viewing_note_is_stripped_from_the_reply():
    assert strip_cards_note('It is 60×75 cm.\n[Viewing: c1 "Heavenly Skies"]') == "It is 60×75 cm."
