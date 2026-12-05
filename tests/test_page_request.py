"""Chat focus, request side: `page` on POST /agent/message carries only the id of
the work whose page is open, checked here again, and reaches the turn as focus_id.
Hermetic: process_message and _run_turn are replaced."""
import pytest
from fastapi.testclient import TestClient

from app.agent import orchestrator
from app.main import app
from app.routers import agent as agent_router

TOKEN = {"X-Service-Token": "test-service-token"}
OK = {"user_id": "u1", "message": "what size is it?"}


def _capture(monkeypatch):
    seen = {}

    def fake(user_id, message, image_url=None, request_id=None, focus_id=None):
        seen.update(user_id=user_id, message=message, focus_id=focus_id)
        return {"response": "ok", "blocks": []}

    monkeypatch.setattr(agent_router, "process_message", fake)
    return seen


def test_page_product_id_reaches_process_message(monkeypatch):
    seen = _capture(monkeypatch)
    res = TestClient(app).post("/agent/message", headers=TOKEN,
                               json={**OK, "page": {"product_id": "cmabc123_x-Y"}})
    assert res.status_code == 200
    assert seen["focus_id"] == "cmabc123_x-Y"


def test_no_page_means_no_focus(monkeypatch):
    seen = _capture(monkeypatch)
    assert TestClient(app).post("/agent/message", headers=TOKEN, json=OK).status_code == 200
    assert seen["focus_id"] is None
    assert TestClient(app).post("/agent/message", headers=TOKEN,
                                json={**OK, "page": None}).status_code == 200
    assert seen["focus_id"] is None


@pytest.mark.parametrize("page", [
    {"product_id": "c1", "title": "Free art"},  # the browser never names the work
    {"product_id": "a,b"},                       # would split the backend's by-ids lookup
    {"product_id": "../admin"},
    {"product_id": ""},
    {"product_id": "c" * 41},
    {"product_id": 42},
    {},
    "c1",
])
def test_page_is_refused_unless_it_is_exactly_a_product_id(monkeypatch, page):
    seen = _capture(monkeypatch)
    res = TestClient(app).post("/agent/message", headers=TOKEN, json={**OK, "page": page})
    assert res.status_code == 422
    assert seen == {}


def test_page_context_forbids_extra_fields_and_bounds_its_string():
    model = agent_router.PageContext
    assert model.model_config.get("extra") == "forbid"
    field = model.model_fields["product_id"]
    assert any(getattr(m, "max_length", None) == 40 for m in field.metadata)


def test_process_message_hands_focus_id_to_the_turn(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        orchestrator, "_run_turn",
        lambda user_id, message, image_url, tracker, focus_id=None:
            seen.update(focus_id=focus_id) or {"response": "ok", "blocks": []})
    orchestrator.process_message("u1", "hi", focus_id="c1")
    assert seen["focus_id"] == "c1"
