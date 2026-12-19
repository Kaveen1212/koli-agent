"""Migration a06b8d2f4c19 (session reset, chat titles): title and generation on chat_sessions."""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _migration():
    path = next((ROOT / "migrations" / "versions").glob("a06b8d2f4c19_*.py"))
    spec = importlib.util.spec_from_file_location("a06_migration", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, " ".join(path.read_text().split())


def test_a06_follows_a05_and_adds_both_columns_qualified():
    mod, src = _migration()
    assert mod.revision == "a06b8d2f4c19"
    assert mod.down_revision == "a05c3f9e1b27"
    assert "ALTER TABLE agent.chat_sessions" in src
    # TEXT, not VARCHAR: a too-long title must never fail the save (and so the turn).
    for needle in ("ADD COLUMN IF NOT EXISTS title TEXT",
                   "ADD COLUMN IF NOT EXISTS generation INTEGER NOT NULL DEFAULT 0",
                   "DROP COLUMN IF EXISTS generation", "DROP COLUMN IF EXISTS title"):
        assert needle in src
    assert "VARCHAR" not in src.upper().split('"""')[-1]


def test_the_model_maps_both_columns():
    from app.models.chat_session import ChatSession
    cols = ChatSession.__table__.columns
    assert cols["title"].nullable
    assert not cols["generation"].nullable
    assert str(cols["generation"].server_default.arg) == "0"
