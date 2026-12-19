import pytest

from app.agent.orchestrator import process_message


@pytest.mark.needs_gemini
def test_process_message_returns_response_and_blocks():
    out = process_message(user_id="test_user", message="Hello")
    assert isinstance(out["response"], str), "response must be a string"
    assert len(out["response"]) > 0, "Response must not be empty"
    assert isinstance(out["blocks"], list)


@pytest.mark.needs_gemini
def test_process_message_no_image():
    out = process_message(user_id="test_user_2", message="Show me some art", image_url=None)
    assert isinstance(out["response"], str) and isinstance(out["blocks"], list)


# ── steps and cancel (stream route); hermetic ───────────────────────────────
import json  # noqa: E402
import logging  # noqa: E402
import threading  # noqa: E402
import uuid  # noqa: E402

from langchain_core.messages import AIMessage  # noqa: E402

from app.agent import orchestrator  # noqa: E402
from app.agent.steps import StepEmitter, TurnCancelled  # noqa: E402


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


@pytest.fixture
def turn_log():
    handler, log = _Lines(), logging.getLogger("koli.turn")
    old = log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    yield handler.lines
    log.removeHandler(handler)
    log.setLevel(old)


@pytest.fixture
def saves(monkeypatch):
    saved = []
    monkeypatch.setattr(orchestrator, "_load_session", lambda _uid: orchestrator.StoredSession([]))
    monkeypatch.setattr(orchestrator, "_save_session", lambda uid, h, **_k: saved.append(h))
    return saved


def test_cancel_before_the_next_call_saves_nothing(monkeypatch, saves, turn_log):
    cancel = threading.Event()
    reached = []

    def fake_invoke(state, config=None):
        emitter = config["callbacks"][1]
        emitter.on_chat_model_start({}, [[]], run_id=uuid.uuid4())
        cancel.set()  # the caller goes away while the first call runs
        emitter.on_tool_start({"name": "visualize_on_wall"}, "x", run_id=uuid.uuid4())
        reached.append("tool")  # never: the tool start raised
        return {"messages": state["messages"] + [AIMessage(content="x")]}

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    with pytest.raises(TurnCancelled):
        orchestrator.process_message("u1", "hi", on_step=lambda _r: None, cancel=cancel)
    assert reached == [] and saves == []
    assert json.loads(turn_log[-1])["status"] == "cancelled"


def test_cancel_after_the_last_call_still_saves_nothing(monkeypatch, saves, turn_log):
    cancel = threading.Event()

    def fake_invoke(state, config=None):
        cancel.set()
        return {"messages": state["messages"] + [AIMessage(content="Here you go.")]}

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    with pytest.raises(TurnCancelled):
        orchestrator.process_message("u1", "hi", cancel=cancel)
    assert saves == [] and json.loads(turn_log[-1])["status"] == "cancelled"


def test_steps_reach_the_caller_and_the_reply_is_unchanged(monkeypatch, saves):
    rows = []

    def fake_invoke(state, config=None):
        tracker, emitter = config["callbacks"]
        assert isinstance(emitter, StepEmitter)
        run = uuid.uuid4()
        emitter.on_chat_model_start({}, [[]], run_id=run)
        return {"messages": state["messages"] + [AIMessage(content="Here you go.")]}

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    out = orchestrator.process_message("u1", "hi", image_url="https://x.example/r.jpg",
                                       on_step=rows.append)
    assert out == {"response": "Here you go.", "blocks": [], "title": None}
    assert rows[0]["label"] == "Looking at your photo" and len(saves) == 1


def test_without_steps_the_turn_runs_as_before(monkeypatch, saves):
    seen = {}

    def fake_invoke(state, config=None):
        seen["callbacks"] = config["callbacks"]
        return {"messages": state["messages"] + [AIMessage(content="ok")]}

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    orchestrator.process_message("u1", "hi")
    assert len(seen["callbacks"]) == 1 and len(saves) == 1


def test_real_graph_streams_rows_from_model_and_tools(monkeypatch, saves):
    """The compiled graph with a fake model: callbacks reach agent_node and the tools."""
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from app.agent.tools import artwork

    monkeypatch.setattr(orchestrator, "model_with_tools", GenericFakeChatModel(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "search_art", "args": {"query": "calm"},
                                           "id": "c1", "type": "tool_call"}]),
        AIMessage(content="Two calm pieces."),
    ])))
    monkeypatch.setattr(artwork, "catalogue_size", lambda: 15)
    monkeypatch.setattr(artwork, "search_artworks",
                        lambda *a, **k: [{"id": "1", "title": "A"}, {"id": "2", "title": "B"}])
    rows = []
    out = orchestrator.process_message("u1", "calm art please", on_step=rows.append,
                                       cancel=threading.Event())
    assert out["response"] == "Two calm pieces."
    assert [(r["id"], r["label"], r["detail"], r["state"]) for r in rows] == [
        ("s1", "Looking through 15 works", "", "running"),
        ("s1", "Looking through 15 works", "2 found", "done"),
        ("s2", "Putting it together", "", "running"),
        ("s2", "Putting it together", "", "done"),
    ]
    assert len(saves) == 1


def test_cancel_during_recovery_is_not_logged_as_a_failure(monkeypatch, saves, turn_log,
                                                           caplog):
    cancel = threading.Event()

    def fake_invoke(state, config=None):
        return {"messages": state["messages"] + [AIMessage(content="")]}

    class _TextOnly:
        def invoke(self, msgs, config=None):
            cancel.set()  # Stop while the recovery call runs
            config["callbacks"][1].on_chat_model_start({}, [[]], run_id=uuid.uuid4())
            return AIMessage(content="never")

    class _Model:
        def bind_tools(self, *a, **k):
            return _TextOnly()

    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    monkeypatch.setattr(orchestrator, "model", _Model())
    caplog.set_level(logging.INFO, logger="app.agent.orchestrator")
    with pytest.raises(TurnCancelled):
        orchestrator.process_message("u1", "hi", on_step=lambda _r: None, cancel=cancel)
    assert saves == [] and json.loads(turn_log[-1])["status"] == "cancelled"
    assert not any("Empty-reply recovery failed" in r.getMessage() for r in caplog.records)


def test_cancel_before_the_first_call_starts_no_prefetch(monkeypatch, saves):
    cancel = threading.Event()
    cancel.set()
    prefetched = []

    def fake_invoke(state, config=None):
        config["callbacks"][1].on_chat_model_start({}, [[]], run_id=uuid.uuid4())
        return {"messages": state["messages"] + [AIMessage(content="x")]}

    monkeypatch.setattr(orchestrator, "_prefetch_measurement",
                        lambda *a, **k: prefetched.append(a))
    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    with pytest.raises(TurnCancelled):
        orchestrator.process_message("u1", "hi", image_url="https://x.example/r.jpg",
                                     cancel=cancel)
    assert prefetched == [] and saves == []
