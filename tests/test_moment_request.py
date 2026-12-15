"""Taste and colour moments, request side (taste-colour): `taste` and `colour` on both
routes, checked here again, reach the turn as context["taste"] and context["colour"]. Absent, no context kwarg.
Hermetic: process_message is replaced."""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routers import agent as agent_router

TOKEN = {"X-Service-Token": "test-service-token"}
OK = {"user_id": "u1", "message": "These are the ones I'd hang."}
TASTE = {"liked": ["cmabc123_x-Y", "c2"], "passed": ["c3"]}
COLOUR = {"hex": "#b5653b", "name": "Terracotta"}


def _capture(monkeypatch):
    seen = {}

    def fake(user_id, message, image_url=None, request_id=None, focus_id=None,
             on_step=None, cancel=None, **kwargs):
        seen.update(focus_id=focus_id, kwargs=kwargs, streamed=on_step is not None)
        return {"response": "ok", "blocks": []}

    monkeypatch.setattr(agent_router, "process_message", fake)
    return seen


@pytest.mark.parametrize("route", ["/agent/message", "/agent/message/stream"])
def test_taste_reaches_the_turn_as_the_moment(monkeypatch, route):
    seen = _capture(monkeypatch)
    res = TestClient(app).post(route, headers=TOKEN, json={**OK, "taste": TASTE})
    assert res.status_code == 200
    assert seen["kwargs"] == {"context": {"taste": TASTE}}
    assert seen["streamed"] is (route.endswith("stream"))


@pytest.mark.parametrize("route", ["/agent/message", "/agent/message/stream"])
def test_colour_reaches_the_turn_as_the_moment(monkeypatch, route):
    seen = _capture(monkeypatch)
    res = TestClient(app).post(route, headers=TOKEN, json={**OK, "colour": COLOUR})
    assert res.status_code == 200
    assert seen["kwargs"] == {"context": {"colour": COLOUR}}


def test_both_fields_are_passed_on_and_the_turn_picks_taste(monkeypatch):
    seen = _capture(monkeypatch)
    res = TestClient(app).post("/agent/message", headers=TOKEN,
                               json={**OK, "taste": TASTE, "colour": COLOUR,
                                     "page": {"product_id": "c9"}})
    assert res.status_code == 200
    assert seen["kwargs"] == {"context": {"taste": TASTE, "colour": COLOUR}}
    assert seen["focus_id"] == "c9"


@pytest.mark.parametrize("extra", [{}, {"taste": None, "colour": None}])
def test_absent_fields_send_no_context_kwarg(monkeypatch, extra):
    seen = _capture(monkeypatch)
    assert TestClient(app).post("/agent/message", headers=TOKEN,
                                json={**OK, **extra}).status_code == 200
    assert seen["kwargs"] == {}


def test_accents_spaces_hyphens_and_apostrophes_are_fine_in_a_name(monkeypatch):
    seen = _capture(monkeypatch)
    colour = {"hex": "#a0b1c2", "name": "Bleu d'été-gris"}
    assert TestClient(app).post("/agent/message", headers=TOKEN,
                                json={**OK, "colour": colour}).status_code == 200
    assert seen["kwargs"]["context"]["colour"] == colour


@pytest.mark.parametrize("body", [
    {"taste": {**TASTE, "extra": 1}},
    {"taste": {"liked": ["a,b"], "passed": []}},
    {"taste": {"liked": ["../x"], "passed": []}},
    {"taste": {"liked": [f"c{i}" for i in range(13)], "passed": []}},
    {"taste": {"liked": [], "passed": [f"c{i}" for i in range(13)]}},
    {"taste": {"liked": ["c1"]}},
    {"taste": {"liked": [1], "passed": []}},
    {"colour": {**COLOUR, "extra": 1}},
    {"colour": {"hex": "#B5653B", "name": "Terracotta"}},
    {"colour": {"hex": "#b5653", "name": "Terracotta"}},
    {"colour": {"hex": "b5653b", "name": "Terracotta"}},
    {"colour": {"hex": "#b5653b", "name": "Terra 2"}},
    {"colour": {"hex": "#b5653b", "name": "<b>red"}},
    {"colour": {"hex": "#b5653b", "name": "Red]"}},
    {"colour": {"hex": "#b5653b", "name": " red"}},
    {"colour": {"hex": "#b5653b", "name": ""}},
    {"colour": {"hex": "#b5653b", "name": "a" * 25}},
    {"colour": {"hex": "#b5653b"}},
])
@pytest.mark.parametrize("route", ["/agent/message", "/agent/message/stream"])
def test_bad_fields_are_refused_with_422(monkeypatch, body, route):
    seen = _capture(monkeypatch)
    res = TestClient(app).post(route, headers=TOKEN, json={**OK, **body})
    assert res.status_code == 422
    assert seen == {}


def test_twelve_ids_each_is_the_limit(monkeypatch):
    seen = _capture(monkeypatch)
    taste = {"liked": [f"l{i}" for i in range(12)], "passed": [f"p{i}" for i in range(12)]}
    assert TestClient(app).post("/agent/message", headers=TOKEN,
                                json={**OK, "taste": taste}).status_code == 200
    assert seen["kwargs"]["context"]["taste"] == taste
