"""Progress rows for the stream route (app/agent/steps.py). Hermetic: no Gemini, no DB.

The tool tests go through a real ToolNode, the production path, so the run ids and the
config a tool sees are LangChain's own.
"""
import threading
import uuid

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.steps import (StepEmitter, ToolSteps, TurnCancelled, has_step_listener,
                             report_step)


def _emitter(**kw):
    rows = []
    return StepEmitter(rows.append, **kw), rows


def _states(rows):
    return [(r["id"], r["label"], r["detail"], r["state"]) for r in rows]


def _llm_result():
    return LLMResult(generations=[[ChatGeneration(message=AIMessage(content="x"))]])


def run_tools(tools, message, config):
    """A ToolNode inside a one-node graph, as orchestrator.graph runs it."""
    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode(tools))
    builder.set_entry_point("tools")
    return builder.compile().invoke({"messages": [message]}, config=config)


def _call(name, args=None, call_id="c1"):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args or {}, "id": call_id, "type": "tool_call"}])


@tool
def filter_by_category(category: str) -> list:
    """test double"""
    return [{"id": "1", "title": "A"}, {"id": "2", "title": "B"}]


@tool
def analyze_room(room_image_url: str) -> dict:
    """test double"""
    return {"error": "could not read the photo"}


ran = []


@tool
def search_art(query: str, config: RunnableConfig) -> list:
    """test double that reports its own rows"""
    ran.append(query)
    steps = ToolSteps(config)
    steps.show("First look")
    steps.show("Second look", "more")
    return [{"id": "1"}]


def test_model_and_tool_rows_in_order():
    em, rows = _emitter(has_photo=True)
    first, second = uuid.uuid4(), uuid.uuid4()
    em.on_chat_model_start({}, [[]], run_id=first)
    em.on_llm_end(_llm_result(), run_id=first)
    run_tools([filter_by_category], _call("filter_by_category", {"category": "prints"}), {"callbacks": [em]})
    em.on_chat_model_start({}, [[]], run_id=second)
    em.on_llm_end(_llm_result(), run_id=second)
    assert _states(rows) == [
        ("s1", "Looking at your photo", "", "running"),
        ("s1", "Looking at your photo", "", "done"),
        ("s2", "Browsing the collection", "", "running"),
        ("s2", "Browsing the collection", "2 found", "done"),
        ("s3", "Putting it together", "", "running"),
        ("s3", "Putting it together", "", "done"),
    ]


def test_first_model_call_without_a_photo_has_no_row():
    em, rows = _emitter()
    run = uuid.uuid4()
    em.on_chat_model_start({}, [[]], run_id=run)
    em.on_llm_end(_llm_result(), run_id=run)
    assert rows == []


def test_error_results_mark_the_row_failed():
    em, rows = _emitter()
    run_tools([analyze_room], _call("analyze_room", {"room_image_url": "u"}), {"callbacks": [em]})
    assert _states(rows)[-1] == ("s1", "Reading your room photo", "", "failed")

    em, rows = _emitter()
    run = uuid.uuid4()
    em.on_chat_model_start({}, [[]], run_id=run)
    em.on_chat_model_start({}, [[]], run_id=run)
    em.on_llm_error(RuntimeError("x"), run_id=run)
    assert _states(rows)[-1] == ("s1", "Putting it together", "", "failed")

    em, rows = _emitter()
    run = uuid.uuid4()
    em.on_tool_start({"name": "filter_by_category"}, "x", run_id=run)
    em.on_tool_end([{"error": "catalogue unavailable"}], run_id=run)
    assert rows[-1]["state"] == "failed"


def test_a_tool_reports_its_own_rows_under_its_own_run_id():
    """dispatch_custom_event inside a tool carries the tool's run id (the plan's open question)."""
    seen = {}

    class Recording(StepEmitter):
        def on_tool_start(self, serialized, input_str, *, run_id, **kw):
            seen["tool"] = run_id
            super().on_tool_start(serialized, input_str, run_id=run_id, **kw)

        def on_custom_event(self, name, data, *, run_id, **kw):
            seen.setdefault("events", []).append(run_id)
            super().on_custom_event(name, data, run_id=run_id, **kw)

    rows = []
    em = Recording(rows.append)
    run_tools([search_art], _call("search_art", {"query": "q"}), {"callbacks": [em]})
    assert seen["events"] == [seen["tool"], seen["tool"]]  # the tool run, not the ToolNode
    # No generic row for a self-reporting tool; each new row closes the previous one.
    assert _states(rows) == [
        ("s1", "First look", "", "running"),
        ("s1", "First look", "", "done"),
        ("s2", "Second look", "more", "running"),
        ("s2", "Second look", "1 found", "done"),
    ]


def test_parallel_tools_keep_their_rows_apart():
    em, rows = _emitter()
    msg = AIMessage(content="", tool_calls=[
        {"name": "search_art", "args": {"query": "a"}, "id": "c1", "type": "tool_call"},
        {"name": "filter_by_category", "args": {"category": "b"}, "id": "c2", "type": "tool_call"},
    ])
    run_tools([search_art, filter_by_category], msg, {"callbacks": [em]})
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"], []).append(r["state"])
    assert all(states[-1] == "done" for states in by_id.values())
    assert len({r["id"] for r in rows}) == 3


def test_cancel_stops_before_the_next_tool():
    ran.clear()
    cancel = threading.Event()
    em, rows = _emitter(cancel=cancel)
    cancel.set()
    with pytest.raises(TurnCancelled):
        run_tools([search_art], _call("search_art", {"query": "q"}), {"callbacks": [em]})
    assert ran == [] and rows == []


def test_cancel_stops_before_the_next_model_call():
    cancel = threading.Event()
    em, _rows = _emitter(cancel=cancel)
    model = GenericFakeChatModel(messages=iter([AIMessage(content="hi")]))
    assert model.invoke("x", config={"callbacks": [em]}).content == "hi"
    cancel.set()
    with pytest.raises(TurnCancelled):
        model.invoke("x", config={"callbacks": [em]})


def test_emitter_bugs_never_break_a_tool_or_the_turn():
    def broken_sink(_row):
        raise RuntimeError("sink down")

    em = StepEmitter(broken_sink, has_photo=True)
    out = run_tools([search_art], _call("search_art", {"query": "q"}), {"callbacks": [em]})
    assert out["messages"][-1].status != "error"
    run = uuid.uuid4()
    em.on_chat_model_start({}, [[]], run_id=run)
    em.on_llm_end(_llm_result(), run_id=run)
    em.on_tool_end(object(), run_id=uuid.uuid4())
    em.on_custom_event("koli_step", None, run_id=uuid.uuid4())
    em.on_tool_error(RuntimeError("x"), run_id=uuid.uuid4())


def test_no_listener_means_no_rows_and_no_errors():
    assert has_step_listener(None) is False
    assert has_step_listener({"callbacks": []}) is False
    # Outside a run there is no parent run id: report_step says so instead of raising.
    assert report_step({}, "x") is False
    steps = ToolSteps({})
    steps.show("x")
    assert steps.shown is False


def test_long_labels_and_details_are_clipped():
    em, rows = _emitter()
    run = uuid.uuid4()
    em.on_custom_event("koli_step", {"label": "x" * 200, "detail": "y" * 200}, run_id=run)
    assert len(rows[0]["label"]) <= 80 and len(rows[0]["detail"]) <= 60


def test_cancel_only_emitter_reports_no_steps(monkeypatch):
    """/agent/message under CHAT_STOP_ON_DISCONNECT passes only `cancel`: no step rows, so a
    tool skips the work that only a step label needs."""
    from app.agent.tools import artwork

    em = StepEmitter(None, threading.Event())
    assert has_step_listener({"callbacks": [em]}) is False
    counted = []
    monkeypatch.setattr(artwork, "catalogue_size", lambda: counted.append(1) or 15)
    monkeypatch.setattr(artwork, "search_artworks", lambda *a, **k: [])
    run_tools([artwork.search_art], _call("search_art", {"query": "q"}), {"callbacks": [em]})
    assert counted == []
