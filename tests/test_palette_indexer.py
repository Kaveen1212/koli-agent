"""The indexer's palette pass (taste-colour): only with CHAT_COLOUR_MATCH_ENABLED, under
the advisory lock, after the embedding sync. Plus the backfill script's loop.
Hermetic: the engine and sync are replaced."""
import importlib.util
import pathlib

from app.services import indexer

ROOT = pathlib.Path(__file__).resolve().parent.parent


class _Scalar:
    def scalar(self):
        return True


class _Conn:
    def __init__(self):
        self.sql = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, stmt, params=None):
        self.sql.append(str(stmt))
        return _Scalar()

    def commit(self):
        pass

    def rollback(self):
        pass


class _Engine:
    def __init__(self):
        self.conn = _Conn()

    def connect(self):
        return self.conn


def _setup(monkeypatch, flag):
    eng = _Engine()
    calls = []
    monkeypatch.setattr(indexer, "engine", eng)
    monkeypatch.setattr(indexer, "sync", lambda store, max_embeds: {"embedded": 0})
    monkeypatch.setattr(indexer, "CHAT_COLOUR_MATCH_ENABLED", flag)
    monkeypatch.setattr(indexer, "INDEX_PALETTE_MAX_PER_RUN", 9)
    monkeypatch.setattr(indexer, "fill_palettes",
                        lambda conn, limit: calls.append((conn, limit)) or {"filled": 2})
    return eng, calls


def test_palettes_are_filled_after_the_sync_when_the_flag_is_on(monkeypatch):
    eng, calls = _setup(monkeypatch, True)
    stats = indexer.index_catalog()
    assert calls == [(eng.conn, 9)]
    assert stats == {"embedded": 0, "palettes": {"filled": 2}}
    # Still under the lock: the unlock comes after.
    assert "pg_advisory_unlock" in eng.conn.sql[-1]


def test_no_palette_pass_and_no_new_key_when_the_flag_is_off(monkeypatch):
    _, calls = _setup(monkeypatch, False)
    assert indexer.index_catalog() == {"embedded": 0}
    assert calls == []


def _script():
    path = ROOT / "scripts" / "backfill_palettes.py"
    spec = importlib.util.spec_from_file_location("backfill_palettes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_backfill_loops_until_nothing_is_left_and_adds_up(monkeypatch):
    mod = _script()
    rounds = iter([{"checked": 100, "filled": 90, "empty": 8, "failed": 2},
                   {"checked": 3, "filled": 1, "empty": 1, "failed": 1},
                   {"checked": 0, "filled": 0, "empty": 0, "failed": 0}])
    monkeypatch.setattr(mod, "fill_palettes", lambda conn, n: next(rounds))
    out = mod.backfill(connect=_Conn)
    assert out == {"checked": 103, "filled": 91, "empty": 9, "failed": 3}


def test_backfill_stops_when_a_round_writes_nothing(monkeypatch):
    mod = _script()
    seen = []
    monkeypatch.setattr(mod, "fill_palettes", lambda conn, n: seen.append(n) or
                        {"checked": 5, "filled": 0, "empty": 0, "failed": 5})
    assert mod.backfill(connect=_Conn)["failed"] == 5
    assert seen == [100]
