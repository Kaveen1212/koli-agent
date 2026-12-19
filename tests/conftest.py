import os

import pytest

# App modules build their clients at import time (SQLAlchemy engine, Gemini
# clients). Placeholders let the unit tests import them without a database or
# key; the integration tests still pick up real values from the environment.
os.environ.setdefault("DATABASE_URL", "postgresql://test:test@localhost:5432/test")
os.environ.setdefault("GEMINI_API_KEY", "test-key")
os.environ.setdefault("INTERNAL_SERVICE_TOKEN", "test-service-token")


def _has_real_gemini_key() -> bool:
    # conftest sets the "test-key" placeholder above, so an unset variable and
    # the placeholder both mean "no real key".
    key = os.environ.get("GEMINI_API_KEY", "")
    return bool(key) and key != "test-key"


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "needs_gemini: calls the live Gemini API; skipped unless GEMINI_API_KEY is a real key",
    )


def pytest_collection_modifyitems(config, items):
    if _has_real_gemini_key():
        return
    skip = pytest.mark.skip(reason="needs a real GEMINI_API_KEY (live Gemini call); none set")
    for item in items:
        if "needs_gemini" in item.keywords:
            item.add_marker(skip)


# Feature flags read from .env at import (env_flag). Every test starts with them off, so a
# developer .env with a feature on cannot change what a test sees; a test that needs a flag
# on sets it itself with monkeypatch.
_FEATURE_FLAGS = (
    ("app.routers.agent", "CHAT_STOP_ON_DISCONNECT"),
    ("app.agent.page_actions", "CHAT_PAGE_ACTIONS_ENABLED"),
    ("app.agent.picks", "CHAT_CHOICES_ENABLED"),
    ("app.agent.picks", "CHAT_COMPARE_ENABLED"),
    ("app.agent.moments", "CHAT_TASTE_ENABLED"),
    ("app.services.colour_service", "CHAT_COLOUR_MATCH_ENABLED"),
    ("app.agent.moments", "CHAT_COLOUR_MATCH_ENABLED"),       # each imports its own copy
    ("app.services.taste_service", "CHAT_COLOUR_MATCH_ENABLED"),
    ("app.services.indexer", "CHAT_COLOUR_MATCH_ENABLED"),
    ("app.services.wall_config", "CHAT_TRUE_SIZE_ENABLED"),
    ("app.services.wall_config", "CHAT_GALLERY_WALL_ENABLED"),
    ("app.agent.commission", "CHAT_COMMISSION_ENABLED"),
    ("app.agent.titles", "CHAT_TITLES_ENABLED"),  # default on in production
)


@pytest.fixture(autouse=True)
def _feature_flags_off(monkeypatch):
    import importlib
    for module, name in _FEATURE_FLAGS:
        monkeypatch.setattr(importlib.import_module(module), name, False)


class FakeChatStore:
    """In-memory stand-in for agent.chat_sessions with the same generation rules as
    orchestrator._save_session / reset_session (the SQL itself: test_session_reset.py)."""

    def __init__(self):
        self.rows: dict = {}   # user_id -> {"messages", "generation", "title"}
        self.saves: list = []  # (user_id, history, generation, title) per save call

    def load(self, user_id):
        from app.agent.orchestrator import StoredSession
        row = self.rows.get(user_id)
        if row is None:
            return StoredSession()
        return StoredSession(list(row["messages"]), row["generation"], row["title"])

    def save(self, user_id, history, *, generation, title=None):
        self.saves.append((user_id, history, generation, title))
        row = self.rows.get(user_id)
        if row is None:
            row = self.rows[user_id] = {"messages": [], "generation": generation, "title": None}
        elif row["generation"] != generation:
            return None
        row["messages"] = list(history)
        row["title"] = row["title"] or title
        return row["title"]

    def reset(self, user_id):
        row = self.rows.get(user_id)
        if row is None:
            self.rows[user_id] = {"messages": [], "generation": 1, "title": None}
        else:
            row.update(messages=[], title=None, generation=row["generation"] + 1)


@pytest.fixture
def chat_store(monkeypatch):
    """Patches the orchestrator's session load/save/reset onto a FakeChatStore."""
    from app.agent import orchestrator
    store = FakeChatStore()
    monkeypatch.setattr(orchestrator, "_load_session", store.load)
    monkeypatch.setattr(orchestrator, "_save_session", store.save)
    monkeypatch.setattr(orchestrator, "reset_session", store.reset)
    return store
