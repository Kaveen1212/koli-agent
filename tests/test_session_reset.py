"""Session reset (koli-agent #7): POST /agent/session/reset and the generation guard that
stops a turn still running from writing the old history back."""
import uuid

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app import database, security
from app.agent import orchestrator
from app.main import app
from app.routers import agent as agent_router

TOKEN = {"X-Service-Token": "test-service-token"}
RESET = "/agent/session/reset"


# ── the route ─────────────────────────────────────────────────────────────────

@pytest.fixture
def resets(monkeypatch):
    calls = []
    monkeypatch.setattr(agent_router, "reset_session", calls.append)
    return calls


def test_reset_answers_204_with_no_body(resets):
    res = TestClient(app).post(RESET, headers=TOKEN, json={"user_id": "anon:abc"})
    assert res.status_code == 204 and res.content == b""
    assert resets == ["anon:abc"]


def test_reset_needs_the_service_token(resets, monkeypatch):
    client = TestClient(app)
    body = {"user_id": "u1"}
    assert client.post(RESET, json=body).status_code == 401
    assert client.post(RESET, json=body, headers={"X-Service-Token": "wrong"}).status_code == 401
    monkeypatch.setattr(security, "INTERNAL_SERVICE_TOKEN", "")
    assert client.post(RESET, json=body, headers=TOKEN).status_code == 503
    assert resets == []


@pytest.mark.parametrize("body", [{}, {"user_id": ""}, {"user_id": "x" * 129},
                                  {"user_id": "u1", "all": True}, {"user_id": 7}])
def test_reset_refuses_a_bad_body(resets, body):
    assert TestClient(app).post(RESET, headers=TOKEN, json=body).status_code == 422
    assert resets == []


def test_reset_logs_a_hashed_key_never_the_raw_id(resets, caplog):
    caplog.set_level("INFO", logger="app.routers.agent")
    TestClient(app).post(RESET, headers=TOKEN, json={"user_id": "anon:raw-secret-id"})
    assert "raw-secret-id" not in caplog.text and "chat session reset" in caplog.text


# ── the race, against the in-memory store (same rules as the SQL) ─────────────

def _graph_replying(monkeypatch, reply="Here you go.", during=None):
    def fake_invoke(state, config=None):
        if during:
            during()
        return {"messages": state["messages"] + [AIMessage(content=reply)]}
    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)


def test_a_turn_that_finishes_after_a_reset_saves_nothing(chat_store, monkeypatch):
    chat_store.rows["u1"] = {"messages": [HumanMessage(content="old")], "generation": 0,
                             "title": "Old chat"}
    _graph_replying(monkeypatch, during=lambda: chat_store.reset("u1"))
    out = orchestrator.process_message("u1", "hi")
    assert out["response"] == "Here you go." and out["title"] is None
    assert chat_store.rows["u1"] == {"messages": [], "generation": 1, "title": None}
    assert chat_store.saves[0][2] == 0  # it tried to save at the generation it loaded


def test_the_next_turn_after_a_reset_starts_empty(chat_store, monkeypatch):
    chat_store.rows["u1"] = {"messages": [HumanMessage(content="old")], "generation": 3,
                             "title": None}
    chat_store.reset("u1")
    seen = {}

    def fake_invoke(state, config=None):
        seen["messages"] = list(state["messages"])
        return {"messages": state["messages"] + [AIMessage(content="Hello.")]}
    monkeypatch.setattr(orchestrator.graph, "invoke", fake_invoke)
    orchestrator.process_message("u1", "new chat")
    assert [m.content for m in seen["messages"]] == ["new chat"]
    assert chat_store.rows["u1"]["generation"] == 4
    assert [m.content for m in chat_store.rows["u1"]["messages"]] == ["new chat", "Hello."]


# ── live database (skipped without one) ──────────────────────────────────────
# A TEMP chat_sessions shaped like the migrated table, on one connection: Postgres looks in
# pg_temp first, so the real SQL runs without touching agent.chat_sessions rows, and the
# cases run whether or not a06b8d2f4c19 is applied yet.

def _live_engine():
    try:
        eng = create_engine(database.DATABASE_URL, connect_args={
            "connect_timeout": 2, "options": database.SEARCH_PATH_OPTIONS})
        with eng.connect() as c:
            c.execute(text("SELECT 1"))
        return eng
    except Exception:
        return None


@pytest.fixture
def live(monkeypatch):
    eng = _live_engine()
    if eng is None:
        pytest.skip("no reachable database")
    conn = eng.connect()
    try:
        conn.execute(text("""
            CREATE TEMP TABLE chat_sessions (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
                messages_json TEXT NOT NULL DEFAULT '[]',
                created_at TIMESTAMP DEFAULT now(), updated_at TIMESTAMP DEFAULT now(),
                title TEXT, generation INTEGER NOT NULL DEFAULT 0)
        """))
        conn.commit()
    except Exception as exc:
        conn.close()
        eng.dispose()
        pytest.skip(f"cannot create a temp table: {type(exc).__name__}")
    monkeypatch.setattr(orchestrator, "SessionLocal", sessionmaker(bind=conn))
    yield conn
    conn.close()
    eng.dispose()


def _uid():
    return f"test-reset-{uuid.uuid4().hex[:12]}"


def _row(conn, uid):
    return conn.execute(text("SELECT messages_json, title, generation FROM chat_sessions "
                             "WHERE id = :id"), {"id": f"session-{uid}"}).mappings().first()


def _history(*texts):
    return [HumanMessage(content=t) if i % 2 == 0 else AIMessage(content=t)
            for i, t in enumerate(texts)]


def test_live_load_reset_save_leaves_the_row_empty(live):
    uid = _uid()
    assert orchestrator._save_session(uid, _history("a", "b"), generation=0, title="Old") == "Old"
    loaded = orchestrator._load_session(uid)
    assert [m.content for m in loaded.messages] == ["a", "b"]
    assert (loaded.generation, loaded.title) == (0, "Old")
    orchestrator.reset_session(uid)
    late = orchestrator._save_session(uid, _history("a", "b", "c", "d"),
                                      generation=loaded.generation, title="New")
    assert late is None
    row = _row(live, uid)
    assert (row["messages_json"], row["title"], row["generation"]) == ("[]", None, 1)


def test_live_reset_with_no_row_still_beats_a_turn_that_loaded_nothing(live):
    uid = _uid()
    loaded = orchestrator._load_session(uid)
    assert (loaded.messages, loaded.generation, loaded.title) == ([], 0, None)
    orchestrator.reset_session(uid)
    assert orchestrator._save_session(uid, _history("x", "y"), generation=0, title="T") is None
    row = _row(live, uid)
    assert (row["messages_json"], row["title"], row["generation"]) == ("[]", None, 1)


def test_live_reset_leaves_other_users_alone(live):
    mine, theirs = _uid(), _uid()
    orchestrator._save_session(mine, _history("m"), generation=0, title="Mine")
    orchestrator._save_session(theirs, _history("t"), generation=0, title="Theirs")
    orchestrator.reset_session(mine)
    other = orchestrator._load_session(theirs)
    assert [m.content for m in other.messages] == ["t"]
    assert (other.generation, other.title) == (0, "Theirs")


def test_live_next_load_after_reset_is_empty_and_saves_again(live):
    uid = _uid()
    orchestrator._save_session(uid, _history("a", "b"), generation=0, title="Old")
    orchestrator.reset_session(uid)
    fresh = orchestrator._load_session(uid)
    assert (fresh.messages, fresh.generation, fresh.title) == ([], 1, None)
    assert orchestrator._save_session(uid, _history("c", "d"), generation=1, title="New") == "New"
    assert [m.content for m in orchestrator._load_session(uid).messages] == ["c", "d"]


def test_live_first_title_wins(live):
    uid = _uid()
    assert orchestrator._save_session(uid, _history("a"), generation=0, title=None) is None
    assert orchestrator._save_session(uid, _history("a", "b"), generation=0,
                                      title="First") == "First"
    assert orchestrator._save_session(uid, _history("a", "b", "c"), generation=0,
                                      title="Second") == "First"
    assert _row(live, uid)["title"] == "First"
