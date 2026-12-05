"""Feature tool modules (app/agent/tools/_extra.py): a new tool is a new file whose
tools(), STEP_LABELS and SELF_REPORTING are picked up. Hermetic."""
import logging
import types
import uuid

import pytest

from app.agent import steps
from app.agent.tools import TOOLS, _extra

CORE = ["search_art", "similar_to", "get_item_details", "filter_by_category",
        "find_artwork_by_title", "analyze_room", "visualize_on_wall", "stage_decor"]


def _fake_tool():
    return types.SimpleNamespace(name="fake_tool")


FAKE = types.ModuleType("app.agent.tools.fake_feature")
FAKE.tools = lambda: [_fake_tool()]
FAKE.STEP_LABELS = {"fake_tool": "Doing the fake thing", "other_tool": "Other"}
FAKE.SELF_REPORTING = {"other_tool"}


@pytest.fixture
def with_fake(monkeypatch):
    monkeypatch.setattr(_extra, "_modules", lambda: (FAKE,))
    steps._tool_labels.cache_clear()
    yield
    steps._tool_labels.cache_clear()


def test_with_feature_flags_off_tools_are_todays_eight(monkeypatch):
    # Feature modules ship (filter-shop: shop), but their tools() are empty with flags off.
    # Flags pinned off here, so a developer .env with them on does not fail this test.
    from app.agent import page_actions
    if not page_actions.page_actions_on():   # TOOLS was built at import, from the .env
        assert [t.name for t in TOOLS] == CORE
    assert [t.name for t in TOOLS][:len(CORE)] == CORE
    monkeypatch.setattr(page_actions, "CHAT_PAGE_ACTIONS_ENABLED", False)
    assert _extra.extra_tools(taken=CORE) == []


def test_core_and_private_modules_are_not_feature_modules():
    for name in ("artwork", "room", "visualize", "decor", "_identity", "_extra"):
        assert not _extra._wanted(name)
    assert _extra._wanted("filter_shop")


def test_a_fake_modules_tools_labels_and_self_reporting_are_picked_up(with_fake):
    assert [t.name for t in _extra.extra_tools()] == ["fake_tool"]
    assert _extra.step_labels() == FAKE.STEP_LABELS
    assert _extra.self_reporting() == {"other_tool"}


def test_a_module_without_hooks_adds_nothing(monkeypatch):
    monkeypatch.setattr(_extra, "_modules",
                        lambda: (types.ModuleType("app.agent.tools.bare"),))
    assert (_extra.extra_tools(), _extra.step_labels(), _extra.self_reporting()) == (
        [], {}, set())


def test_the_step_emitter_uses_extra_labels_and_self_reporting(with_fake):
    rows = []
    emitter = steps.StepEmitter(rows.append)
    emitter.on_tool_start({"name": "fake_tool"}, "", run_id=uuid.uuid4())
    emitter.on_tool_start({"name": "other_tool"}, "", run_id=uuid.uuid4())
    emitter.on_tool_start({"name": "similar_to"}, "", run_id=uuid.uuid4())
    assert [r["label"] for r in rows] == ["Doing the fake thing", "Finding similar works"]


def _module(name, **attrs):
    module = types.ModuleType(f"app.agent.tools.{name}")
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def test_a_colliding_tool_name_is_skipped_and_core_labels_win(monkeypatch, caplog):
    clash = _module("clash", tools=lambda: [types.SimpleNamespace(name="similar_to"),
                                            types.SimpleNamespace(name="fake_tool")],
                    STEP_LABELS={"similar_to": "Hijacked", "fake_tool": "Faking"})
    again = _module("again", tools=lambda: [types.SimpleNamespace(name="fake_tool")])
    monkeypatch.setattr(_extra, "_modules", lambda: (clash, again))
    with caplog.at_level(logging.WARNING, logger="app.agent.tools._extra"):
        made = _extra.extra_tools(taken=set(CORE))
    assert [t.name for t in made] == ["fake_tool"]
    assert "clash: tool name taken" in caplog.text
    assert "again: tool name taken" in caplog.text
    steps._tool_labels.cache_clear()
    try:
        labels, _ = steps._tool_labels()
        assert labels["similar_to"] == steps.TOOL_LABELS["similar_to"] != "Hijacked"
        assert labels["fake_tool"] == "Faking"
    finally:
        steps._tool_labels.cache_clear()


def test_tool_names_are_unique():
    assert len({t.name for t in TOOLS}) == len(TOOLS)


def test_a_raising_tools_hook_is_skipped_and_logged(monkeypatch, caplog):
    def boom():
        raise RuntimeError("secret detail")

    bad = _module("bad", tools=boom, STEP_LABELS=["not", "a", "dict"], SELF_REPORTING=1)
    good = _module("good", tools=lambda: [types.SimpleNamespace(name="good_tool")])
    monkeypatch.setattr(_extra, "_modules", lambda: (bad, good))
    with caplog.at_level(logging.WARNING, logger="app.agent.tools._extra"):
        assert [t.name for t in _extra.extra_tools()] == ["good_tool"]
        assert _extra.step_labels() == {}
        assert _extra.self_reporting() == set()
    assert "feature tool module bad failed" in caplog.text
    assert "secret detail" not in caplog.text


def test_a_feature_module_that_fails_to_import_is_skipped(monkeypatch, caplog):
    infos = [types.SimpleNamespace(name="broken"), types.SimpleNamespace(name="fine"),
             types.SimpleNamespace(name="artwork")]
    fine = _module("fine")

    def fake_import(name):
        if name.endswith(".broken"):
            raise ImportError("secret detail")
        return fine

    monkeypatch.setattr(_extra.pkgutil, "iter_modules", lambda _path: infos)
    monkeypatch.setattr(_extra.importlib, "import_module", fake_import)
    _extra._discover.cache_clear()
    try:
        with caplog.at_level(logging.WARNING, logger="app.agent.tools._extra"):
            assert _extra._discover() == (fine,)
    finally:
        _extra._discover.cache_clear()
    assert "feature tool module broken failed to import" in caplog.text
    assert "secret detail" not in caplog.text
