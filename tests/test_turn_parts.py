"""Turn parts (app/agent/turn_parts): the registry that lets a feature add a note, run
config, blocks, counts and a prompt section to the turn from its own module.
Hermetic: fake part modules, no Gemini, no DB, no backend."""
import json
import logging
import pkgutil
import types

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import focus, orchestrator, turn_parts
from app.agent.prompts import SYSTEM_PROMPT, SYSTEM_PROMPT_BLOCKS
from app.agent.steps import TurnCancelled
from app.agent.turn_parts import BLOCK_ORDER, Turn, ordered_blocks
from app.main import app
from app.observability import TurnTracker
from app.routers import agent as agent_router

WORK = {"id": "c1", "title": "Heavenly Skies", "artist": "demo gallery",
        "medium": "Oil on canvas", "size": "60×75 cm", "price": "$820"}


def _part(name, **hooks):
    module = types.ModuleType(f"app.agent.turn_parts.{name}")
    for key, value in hooks.items():
        setattr(module, key, value)
    return module


def _use(monkeypatch, *parts):
    monkeypatch.setattr(turn_parts, "_parts", lambda: parts)


def _card(i):
    return {"id": f"p{i}", "title": f"Title {i}", "price": "120.00", "image_url": ""}


def _call(name, call_id):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": {}, "id": call_id, "type": "tool_call"}])


def _tool(name, output, call_id):
    return ToolMessage(content=json.dumps(output), name=name, tool_call_id=call_id)


@pytest.fixture
def turn(monkeypatch):
    seen = {"reply": "Two calm pieces.\nCHIPS: Smaller ones | Warmer tones"}
    monkeypatch.setattr(orchestrator, "_load_history",
                        lambda _uid: [HumanMessage(content="earlier", id="old"),
                                      AIMessage(content="earlier reply")])
    monkeypatch.setattr(orchestrator, "_save_history",
                        lambda _uid, history: seen.__setitem__("history", history))
    monkeypatch.setattr(focus, "load_focus", lambda pid: WORK if pid == "c1" else None)
    monkeypatch.setattr(orchestrator, "load_focus", focus.load_focus)

    def fake_invoke(state, config=None):
        seen["config"] = config
        return {"messages": state["messages"] + [
            _call("search_art", "c1"), _tool("search_art", [_card(1), _card(2)], "c1"),
            AIMessage(content=seen["reply"])]}

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    return seen


# ── before ──────────────────────────────────────────────────────────────────

def test_before_note_follows_the_focus_note_and_configurable_reaches_the_graph(turn, monkeypatch):
    seen = {}

    def before(context, focus_note):
        seen.update(context=context, focus_note=focus_note)
        return {"note": "PART NOTE", "state": {"x": 1},
                "configurable": {"shop": "q", "user_id": "evil", "focus_note": "evil"}}

    def after(t):
        seen["state"] = t.state

    _use(monkeypatch, _part("a_part", before=before, after=after))
    orchestrator.process_message("anon:x", "hi", focus_id="c1", context={"k": "v"})
    configurable = turn["config"]["configurable"]
    assert configurable["focus_note"] == focus.focus_note(WORK) + "\n\nPART NOTE"
    assert configurable["user_id"] == "anon:x"
    assert configurable["shop"] == "q"
    assert seen["context"] == {"k": "v"}
    assert seen["focus_note"] == focus.focus_note(WORK)
    assert seen["state"] == {"a_part": {"x": 1}}


def test_before_note_alone_without_a_focus(turn, monkeypatch):
    _use(monkeypatch, _part("a_part", before=lambda c, n: {"note": "PART NOTE"}))
    orchestrator.process_message("anon:x", "hi")
    assert turn["config"]["configurable"]["focus_note"] == "PART NOTE"


def test_parts_do_not_run_with_blocks_off(turn, monkeypatch):
    called = []
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", False)
    _use(monkeypatch, _part("a_part", before=lambda c, n: called.append("before"),
                            after=lambda t: called.append("after")))
    out = orchestrator.process_message("anon:x", "hi")
    assert called == [] and out["blocks"] == []


# ── after ───────────────────────────────────────────────────────────────────

def test_after_sets_reply_drops_products_and_adds_a_block_note_and_count(turn, monkeypatch):
    lines = []

    class _H(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    def after(t):
        assert t.earlier and t.earlier[-1].content == "earlier reply"
        assert [name for name, _ in t.results] == ["search_art"]
        assert [c["label"] for c in t.chips] == ["Smaller ones", "Warmer tones"]
        t.reply = "Pick one below."
        t.products = None
        t.blocks["choices"] = {"type": "choices", "groups": []}
        t.notes.append("[Shown choices]")
        t.counts["choices"] = 1

    _use(monkeypatch, _part("a_part", after=after))
    handler, log = _H(), logging.getLogger("koli.turn")
    old = log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        out = orchestrator.process_message("anon:x", "hi")
    finally:
        log.removeHandler(handler)
        log.setLevel(old)
    assert out["response"] == "Pick one below."
    assert [b["type"] for b in out["blocks"]] == ["chips", "choices"]
    assert turn["history"][-1].content == "Pick one below.\n\n[Shown choices]"
    assert json.loads(lines[0])["blocks"] == {"products": 0, "chips": 2, "room": 0,
                                              "preview": 0, "choices": 1}


def test_blocks_follow_block_order():
    blocks = {k: {"type": k} for k in BLOCK_ORDER if k not in ("products", "chips")}
    t = Turn(results=[], reply="", products={"type": "products", "items": []},
             chips=["a"], earlier=[], has_image=False, focus_id=None,
             blocks=dict(reversed(list(blocks.items()))))
    assert [b["type"] for b in ordered_blocks(t)] == list(BLOCK_ORDER)


def test_an_unknown_block_key_raises():
    t = Turn(results=[], reply="", products=None, chips=[], earlier=[], has_image=False,
             focus_id=None, blocks={"galery": {"type": "galery"}})
    with pytest.raises(ValueError, match="galery"):
        ordered_blocks(t)


# ── a part never breaks a turn ──────────────────────────────────────────────

def test_a_raising_part_is_skipped_and_logged_by_name(turn, monkeypatch, caplog):
    def boom(*_a):
        raise RuntimeError("secret message text")

    ok = _part("b_ok", after=lambda t: t.counts.__setitem__("taste", 1))
    _use(monkeypatch, _part("a_bad", before=boom, after=boom, prompt_section=boom), ok)
    with caplog.at_level(logging.WARNING, logger="app.agent.turn_parts"):
        out = orchestrator.process_message("anon:x", "hi")
        assert turn_parts.prompt_sections() == []
    assert out["response"] == "Two calm pieces."
    assert [b["type"] for b in out["blocks"]] == ["products", "chips"]
    assert "turn part a_bad failed" in caplog.text
    assert "secret message text" not in caplog.text


def _bad_after_turn(turn, monkeypatch, caplog, bad):
    """Run a turn with part `a_bad` (after=bad) then `b_ok`, which adds a taste count."""
    ok = _part("b_ok", after=lambda t: t.counts.__setitem__("taste", 1))
    _use(monkeypatch, _part("a_bad", after=bad), ok)
    with caplog.at_level(logging.WARNING, logger="app.agent.turn_parts"):
        out = orchestrator.process_message("anon:x", "hi")
    assert "turn part a_bad failed" in caplog.text
    assert out["response"] == "Two calm pieces."
    assert [b["type"] for b in out["blocks"]] == ["products", "chips"]
    assert [i["id"] for i in out["blocks"][0]["items"]] == ["p1", "p2"]
    assert [c["label"] for c in out["blocks"][1]["items"]] == ["Smaller ones", "Warmer tones"]
    return out


def test_a_typo_block_key_is_undone_not_raised(turn, monkeypatch, caplog):
    def after(t):
        t.reply = "Changed."
        t.blocks["galery"] = {"type": "galery"}

    _bad_after_turn(turn, monkeypatch, caplog, after)


@pytest.mark.parametrize("bad", [
    lambda t: setattr(t, "chips", None),
    lambda t: setattr(t, "reply", None),
    lambda t: setattr(t, "reply", "   "),
    lambda t: setattr(t, "products", {"type": "products"}),
    lambda t: setattr(t, "products", {"type": "products", "items": [{"id": "x"}]}),
    lambda t: t.blocks.__setitem__("choices", {"type": "compare"}),
    lambda t: t.blocks.__setitem__("choices", ["not", "a", "dict"]),
    lambda t: t.blocks.__setitem__("products", {"type": "products", "items": []}),
    lambda t: t.blocks.__setitem__("chips", {"type": "chips", "items": []}),
    lambda t: t.counts.__setitem__("choices", "two"),
    lambda t: t.counts.__setitem__("choices", True),
    lambda t: t.notes.append(None),
], ids=["chips None", "reply None", "reply blank", "products no items", "item no title",
        "block type mismatch", "block not a dict", "products in blocks", "chips in blocks",
        "count not int", "count bool", "note not text"])
def test_a_part_that_leaves_the_turn_malformed_is_undone(turn, monkeypatch, caplog, bad):
    _bad_after_turn(turn, monkeypatch, caplog, bad)


def test_a_part_that_changes_the_turn_then_raises_is_undone(turn, monkeypatch, caplog):
    def after(t):
        t.reply = "Half done."
        t.products["items"].pop()
        t.chips.clear()
        t.blocks["choices"] = {"type": "choices", "groups": []}
        t.notes.append("[half]")
        t.counts["choices"] = 1
        raise RuntimeError("boom")

    _bad_after_turn(turn, monkeypatch, caplog, after)
    assert "[half]" not in turn["history"][-1].content


def test_the_part_after_an_undone_one_still_runs(turn, monkeypatch, caplog):
    lines = []

    class _H(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    handler, log = _H(), logging.getLogger("koli.turn")
    old = log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        _bad_after_turn(turn, monkeypatch, caplog, lambda t: setattr(t, "chips", None))
    finally:
        log.removeHandler(handler)
        log.setLevel(old)
    assert json.loads(lines[0])["blocks"]["taste"] == 1


def test_a_part_that_fails_to_import_is_skipped_and_logged(monkeypatch, caplog):
    infos = [types.SimpleNamespace(name="a_broken"), types.SimpleNamespace(name="b_fine"),
             types.SimpleNamespace(name="_private")]
    fine = _part("b_fine")
    imported = []

    def fake_import(name):
        imported.append(name)
        if name.endswith("a_broken"):
            raise ImportError("secret detail")
        return fine

    monkeypatch.setattr(turn_parts.pkgutil, "iter_modules", lambda _path: infos)
    monkeypatch.setattr(turn_parts.importlib, "import_module", fake_import)
    turn_parts._discover.cache_clear()
    try:
        with caplog.at_level(logging.WARNING, logger="app.agent.turn_parts"):
            assert turn_parts._discover() == (fine,)
            assert turn_parts._discover() == (fine,)
    finally:
        turn_parts._discover.cache_clear()
    assert imported == ["app.agent.turn_parts.a_broken", "app.agent.turn_parts.b_fine"]
    assert "turn part a_broken failed to import" in caplog.text
    assert "secret detail" not in caplog.text


def test_turn_cancelled_propagates(monkeypatch):
    def cancel(*_a):
        raise TurnCancelled()

    _use(monkeypatch, _part("a_part", before=cancel, after=cancel))
    with pytest.raises(TurnCancelled):
        turn_parts.run_before({}, None)
    with pytest.raises(TurnCancelled):
        turn_parts.run_after(Turn(results=[], reply="r", products=None, chips=[], earlier=[],
                                  has_image=False, focus_id=None))


def test_parts_run_in_order_hint_then_name_order():
    b, a, late, early = (_part("b"), _part("a"), _part("c", ORDER_HINT=90),
                         _part("z", ORDER_HINT=10))
    assert turn_parts._in_order([late, b, early, a]) == (early, a, b, late)


def test_every_shipped_part_module_has_a_hook():
    # Track parts (filter-shop: page_action) each define at least one hook.
    for module in turn_parts._discover():
        assert any(hasattr(module, h) for h in ("before", "after", "prompt_section")), module
def test_no_part_modules_ship_with_the_scaffold():
    # Feature tracks add part modules; every one of them must import.
    names = {i.name for i in pkgutil.iter_modules(turn_parts.__path__)
             if not i.name.startswith("_")}
    assert {turn_parts._part_name(m) for m in turn_parts._discover()} == names
def test_shipped_part_modules_add_no_prompt_with_their_flags_off():
    # Part modules ship (wall-true-size: wall); with their flags at the default (off)
    # they add no prompt section.
    assert all(not m.__name__.rsplit(".", 1)[-1].startswith("_") for m in turn_parts._discover())
    assert turn_parts.prompt_sections() == []


# ── prompt sections ─────────────────────────────────────────────────────────

def test_sections_go_before_the_chips_section_with_blocks_on(monkeypatch):
    _use(monkeypatch, _part("a_part", prompt_section=lambda: "## PART A\nrule a"),
         _part("b_part", prompt_section=lambda: ""))
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    prompt = orchestrator.system_prompt()
    assert "## PART A\nrule a\n\n## SUGGESTION CHIPS" in prompt
    assert prompt.replace("## PART A\nrule a\n\n", "", 1) == SYSTEM_PROMPT_BLOCKS


def test_sections_are_absent_with_blocks_off(monkeypatch):
    _use(monkeypatch, _part("a_part", prompt_section=lambda: "## PART A"))
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", False)
    assert orchestrator.system_prompt() == SYSTEM_PROMPT


def test_no_parts_means_todays_blocks_prompt(monkeypatch):
    _use(monkeypatch)
    monkeypatch.setattr(orchestrator, "CHAT_BLOCKS_ENABLED", True)
    assert orchestrator.system_prompt() == SYSTEM_PROMPT_BLOCKS


# ── observability ───────────────────────────────────────────────────────────

def test_an_extra_block_count_is_logged_only_when_non_zero(caplog):
    tracker = TurnTracker("req-1", "anon:x")
    tracker.blocks = {"products": 2, "chips": 0, "room": 0, "preview": 0,
                      "choices": 1, "compare": 0}
    assert tracker.finish("ok")["blocks"] == {"products": 2, "chips": 0, "room": 0,
                                              "preview": 0, "choices": 1}


@pytest.mark.parametrize("bad", ["two", None, object(), [1]])
def test_a_bad_extra_count_is_skipped_not_raised(bad):
    tracker = TurnTracker("req-1", "anon:x")
    tracker.blocks = {"products": 1, "chips": 0, "room": 0, "preview": 0,
                      "choices": bad, "taste": 2}
    assert tracker.finish("ok")["blocks"] == {"products": 1, "chips": 0, "room": 0,
                                              "preview": 0, "taste": 2}


# ── router ──────────────────────────────────────────────────────────────────

def test_a_plain_body_passes_no_context_kwarg(monkeypatch):
    seen = []

    def fake(*args, **kwargs):
        seen.append(kwargs)
        return {"response": "ok", "blocks": []}

    monkeypatch.setattr(agent_router, "process_message", fake)
    client = TestClient(app)
    headers = {"X-Service-Token": "test-service-token"}
    body = {"user_id": "u1", "message": "hi", "page": {"product_id": "c1"}}
    assert client.post("/agent/message", headers=headers, json=body).status_code == 200
    assert client.post("/agent/message/stream", headers=headers, json=body).status_code == 200
    assert seen[0] == {"focus_id": "c1"}
    assert set(seen[1]) == {"focus_id", "on_step", "cancel"}


def test_every_context_key_is_a_declared_request_field():
    """A ctx line keyed by anything but a declared field would never get a value: the
    agent refuses unknown request fields. Every field set, so every ctx line fires."""
    from unittest.mock import MagicMock
    body = agent_router.AgentRequest.model_construct(
        **{name: MagicMock() for name in agent_router.AgentRequest.model_fields})
    declared = (set(agent_router.AgentRequest.model_fields)
                | set(agent_router.PageContext.model_fields)
                | {"shop_filters"})  # filter-shop: page.shop arrives as shop_filters
    ctx = agent_router._turn_kwargs(body).get("context", {})
    assert set(ctx) <= declared - {"user_id", "message", "image_url", "page", "product_id"}


def test_turn_kwargs_without_a_page():
    body = agent_router.AgentRequest(user_id="u1", message="hi")
    assert agent_router._turn_kwargs(body) == {"focus_id": None}


# ── config ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("raw, want", [("true", True), (" On ", True), ("1", True),
                                       ("yes", True), ("false", False), ("", False),
                                       ("nope", False)])
def test_env_flag_parses_like_chat_blocks_enabled(monkeypatch, raw, want):
    from app.config import env_flag
    monkeypatch.setenv("SCAFFOLD_TEST_FLAG", raw)
    assert env_flag("SCAFFOLD_TEST_FLAG") is want


def test_env_flag_default(monkeypatch):
    from app.config import env_flag
    monkeypatch.delenv("SCAFFOLD_TEST_FLAG", raising=False)
    assert env_flag("SCAFFOLD_TEST_FLAG") is False
    assert env_flag("SCAFFOLD_TEST_FLAG", default=True) is True
