"""Input-validation guard for the agent's HTTP API.

Every JSON body is a Pydantic model that refuses unknown fields and bounds
every string; uploads are checked by content, not by the client's word.
The first test walks the live route table, so a new endpoint with a loose
model fails here, not in production.
"""
import typing

from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.main import app
from app.routers import uploads

TOKEN = {"X-Service-Token": "test-service-token"}
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def _is_str(annotation) -> bool:
    return annotation is str or str in typing.get_args(annotation)


def _api_routes(routes):
    for route in routes:
        # FastAPI >= 0.140 wraps each include_router() in an object holding it.
        included = getattr(route, "original_router", None)
        if included is not None:
            yield from _api_routes(included.routes)
        elif hasattr(route, "dependant"):
            yield route


def _body_models():
    for route in _api_routes(app.routes):
        for param in route.dependant.body_params:
            model = param.field_info.annotation
            if isinstance(model, type) and issubclass(model, BaseModel):
                yield route.path, model


def test_every_json_body_forbids_extra_fields_and_bounds_strings():
    models = list(_body_models())
    assert {path for path, _ in models} >= {"/agent/message", "/agent/message/stream",
                                            "/visualize/wall"}
    for path, model in models:
        assert model.model_config.get("extra") == "forbid", f"{path}: {model.__name__} allows unknown fields"
        for name, field in model.model_fields.items():
            if _is_str(field.annotation):
                assert any(getattr(m, "max_length", None) for m in field.metadata), (
                    f"{path}: {model.__name__}.{name} is an unbounded string"
                )


def test_agent_message_rejects_unknown_fields_and_oversized_text():
    client = TestClient(app)
    ok = {"user_id": "u1", "message": "hi"}
    extra = client.post("/agent/message", headers=TOKEN, json={**ok, "role": "admin"})
    assert extra.status_code == 422
    huge = client.post("/agent/message", headers=TOKEN, json={**ok, "message": "x" * 4001})
    assert huge.status_code == 422


def test_visualize_rejects_unknown_fields(monkeypatch):
    monkeypatch.setattr("app.routers.visualize.check_daily_limits", lambda _uid: None)
    res = TestClient(app).post(
        "/visualize/wall", headers=TOKEN,
        json={"room_image_url": "r", "artwork_image_url": "a", "artwork_id": "1",
              "user_id": "u1", "cost": 0})
    assert res.status_code == 422


def _upload(monkeypatch, content: bytes, filename: str, content_type: str):
    saved = {}

    def fake_save(data, prefix, filename):
        saved["filename"] = filename
        return f"{prefix}/{filename}", f"/uploads/{filename}"

    monkeypatch.setattr(uploads, "save_image", fake_save)
    res = TestClient(app).post(
        "/images/upload", headers=TOKEN,
        files={"file": (filename, content, content_type)})
    return res, saved


def test_upload_names_the_file_by_its_checked_type(monkeypatch):
    res, saved = _upload(monkeypatch, PNG, "evil.html", "image/png")
    assert res.status_code == 200
    assert saved["filename"].endswith(".png")


def test_upload_rejects_content_that_is_not_the_claimed_image(monkeypatch):
    res, saved = _upload(monkeypatch, b"<html><script>alert(1)</script>", "a.png", "image/png")
    assert res.status_code == 400 and saved == {}


def test_upload_rejects_files_over_the_size_cap(monkeypatch):
    monkeypatch.setattr(uploads, "MAX_UPLOAD_BYTES", 64)
    res, saved = _upload(monkeypatch, PNG + b"\x00" * 64, "a.png", "image/png")
    assert res.status_code == 413 and saved == {}


# ── POST /agent/message/stream ──────────────────────────────────────────────
import asyncio  # noqa: E402
import json  # noqa: E402
import threading  # noqa: E402

from app import security  # noqa: E402
from app.agent.steps import TurnCancelled  # noqa: E402
from app.routers import agent as agent_router  # noqa: E402

STREAM = "/agent/message/stream"
SECRET = "my-secret-message-text"


def _frames(text: str) -> list[dict]:
    """Every frame is `data: <json>` and ends with a blank line."""
    assert text.endswith("\n\n")
    chunks = text[:-2].split("\n\n")
    assert all(c.startswith("data: ") and "\n" not in c for c in chunks)
    return [json.loads(c[len("data: "):]) for c in chunks]


def test_stream_needs_the_service_token(monkeypatch):
    called = []
    monkeypatch.setattr(agent_router, "process_message", lambda *a, **k: called.append(1))
    client = TestClient(app)
    body = {"user_id": "u1", "message": "hi"}
    assert client.post(STREAM, json=body).status_code == 401
    assert client.post(STREAM, json=body,
                       headers={"X-Service-Token": "wrong"}).status_code == 401
    monkeypatch.setattr(security, "INTERNAL_SERVICE_TOKEN", "")
    assert client.post(STREAM, json=body, headers=TOKEN).status_code == 503
    assert called == []


def test_stream_validates_the_body_like_message():
    client = TestClient(app)
    ok = {"user_id": "u1", "message": "hi"}
    assert client.post(STREAM, headers=TOKEN, json={**ok, "role": "admin"}).status_code == 422
    assert client.post(STREAM, headers=TOKEN, json={**ok, "message": "x" * 4001}).status_code == 422


def test_stream_sends_steps_then_exactly_one_done(monkeypatch):
    def fake(user_id, message, image_url, request_id, focus_id=None, on_step=None,
             cancel=None):
        assert isinstance(cancel, threading.Event)
        on_step({"type": "step", "id": "s1", "label": "Measuring your wall", "detail": "",
                 "state": "running"})
        on_step({"type": "step", "id": "s1", "label": "Measuring your wall",
                 "detail": "45 × 65 cm", "state": "done"})
        return {"response": "Here it is.", "blocks": [{"type": "chips", "items": ["More"]}]}

    monkeypatch.setattr(agent_router, "process_message", fake)
    res = TestClient(app).post(STREAM, headers={**TOKEN, "X-Request-ID": "req-1"},
                               json={"user_id": "u1", "message": "hi"})
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/event-stream")
    assert res.headers["x-request-id"] == "req-1"
    frames = _frames(res.text)
    assert [f["type"] for f in frames] == ["step", "step", "done"]
    assert frames[1]["detail"] == "45 × 65 cm"
    assert frames[-1] == {"type": "done", "response": "Here it is.",
                          "blocks": [{"type": "chips", "items": ["More"]}], "title": None}
    assert res.text.isascii()


def test_stream_failure_is_one_bare_error_frame(monkeypatch):
    def fake(*_a, on_step=None, **_k):
        on_step({"type": "step", "id": "s1", "label": "x", "detail": "", "state": "running"})
        raise RuntimeError(f"gemini said: {SECRET}")

    monkeypatch.setattr(agent_router, "process_message", fake)
    res = TestClient(app).post(STREAM, headers=TOKEN, json={"user_id": "u1", "message": SECRET})
    frames = _frames(res.text)
    assert [f["type"] for f in frames] == ["step", "error"]
    assert frames[-1] == {"type": "error"} and SECRET not in res.text


def test_client_disconnect_cancels_the_turn(monkeypatch):
    """The real ASGI path: the backend drops the connection after the first frame."""
    finished = threading.Event()
    seen = {}

    def fake(*_a, on_step=None, cancel=None, **_k):
        on_step({"type": "step", "id": "s1", "label": "x", "detail": "", "state": "running"})
        seen["cancelled"] = cancel.wait(5)
        finished.set()
        raise TurnCancelled()

    monkeypatch.setattr(agent_router, "process_message", fake)
    body = json.dumps({"user_id": "u1", "message": "hi"}).encode()

    async def run():
        sent, first = [], asyncio.Event()
        calls = 0

        async def receive():
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"type": "http.request", "body": body, "more_body": False}
            await first.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                first.set()

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                 "http_version": "1.1", "method": "POST", "scheme": "http",
                 "path": STREAM, "raw_path": STREAM.encode(), "query_string": b"",
                 "root_path": "", "client": ("test", 1), "server": ("test", 80),
                 "headers": [(b"content-type", b"application/json"),
                             (b"content-length", str(len(body)).encode()),
                             (b"x-service-token", TOKEN["X-Service-Token"].encode())]}
        await asyncio.wait_for(app(scope, receive, send), 5)
        return sent

    sent = asyncio.run(run())
    assert finished.wait(5) and seen["cancelled"] is True
    bodies = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    assert b'"done"' not in bodies


def test_message_route_is_unchanged(monkeypatch):
    # Pin the flag off: it is read from .env at import, so a developer's .env must not decide this.
    monkeypatch.setattr(agent_router, "CHAT_STOP_ON_DISCONNECT", False)
    got = {}

    def fake(*args, **kwargs):
        got["args"], got["kwargs"] = args, kwargs
        return {"response": "ok", "blocks": []}

    monkeypatch.setattr(agent_router, "process_message", fake)
    res = TestClient(app).post("/agent/message", headers=TOKEN,
                               json={"user_id": "u1", "message": "hi"})
    assert res.json() == {"response": "ok", "blocks": []}
    # No on_step, no cancel; focus_id (chat focus) is the only keyword.
    assert got["kwargs"] == {"focus_id": None} and len(got["args"]) == 4


def test_message_route_cancels_on_disconnect_when_the_flag_is_on(monkeypatch):
    """The real ASGI path: the backend drops /agent/message while the turn runs."""
    monkeypatch.setattr(agent_router, "CHAT_STOP_ON_DISCONNECT", True)
    started, finished = threading.Event(), threading.Event()
    seen = {}

    def fake(*_a, cancel=None, **_k):
        started.set()
        seen["c"] = cancel.wait(5)
        finished.set()
        raise TurnCancelled()

    monkeypatch.setattr(agent_router, "process_message", fake)
    body = json.dumps({"user_id": "u1", "message": "hi"}).encode()
    path = "/agent/message"

    async def run():
        sent = []
        calls = 0

        async def receive():
            nonlocal calls
            calls += 1
            if calls == 1:
                return {"type": "http.request", "body": body, "more_body": False}
            if started.is_set():
                return {"type": "http.disconnect"}
            await asyncio.sleep(3600)  # is_disconnected's pre-cancelled scope cuts this short

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                 "http_version": "1.1", "method": "POST", "scheme": "http",
                 "path": path, "raw_path": path.encode(), "query_string": b"",
                 "root_path": "", "client": ("test", 1), "server": ("test", 80),
                 "headers": [(b"content-type", b"application/json"),
                             (b"content-length", str(len(body)).encode()),
                             (b"x-service-token", TOKEN["X-Service-Token"].encode())]}
        await asyncio.wait_for(app(scope, receive, send), 5)
        return sent

    sent = asyncio.run(run())
    assert finished.wait(5) and seen["c"] is True
    starts = [m for m in sent if m["type"] == "http.response.start"]
    assert starts and starts[0]["status"] == 499
    bodies = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    assert b'"response"' not in bodies


def test_message_route_with_the_flag_answers_as_before(monkeypatch):
    monkeypatch.setattr(agent_router, "CHAT_STOP_ON_DISCONNECT", True)
    got = {}

    def fake(*args, **kwargs):
        got["args"], got["kwargs"] = args, kwargs
        return {"response": "ok", "blocks": []}

    monkeypatch.setattr(agent_router, "process_message", fake)
    res = TestClient(app).post("/agent/message", headers=TOKEN,
                               json={"user_id": "u1", "message": "hi"})
    assert res.json() == {"response": "ok", "blocks": []}
    assert isinstance(got["kwargs"]["cancel"], threading.Event)
    assert got["kwargs"]["focus_id"] is None and "context" not in got["kwargs"]
    assert len(got["args"]) == 4
