"""Colour service (taste-colour): filling palettes, readiness and colour matching.
Hermetic: a fake connection records SQL and parameters; no database, backend or network."""
import json
from types import SimpleNamespace

import httpx
import pytest

from app.services import colour_service as cs
from app.services.backend_client import BackendUnavailable


class _Result:
    def __init__(self, rows=None):
        self._rows = rows or []

    def mappings(self):
        return self

    def all(self):
        return list(self._rows)

    def first(self):
        return self._rows[0] if self._rows else None


class _Conn:
    """A SQLAlchemy Connection stand-in: the first SELECT returns `pending`."""

    def __init__(self, pending):
        self.pending = pending
        self.calls = []
        self.commits = 0
        self.rollbacks = 0

    def execute(self, stmt, params=None):
        sql = " ".join(str(stmt).split())
        self.calls.append((sql, params))
        if sql.startswith("SELECT"):
            return _Result([{"artwork_id": a, "content_hash": h} for a, h in self.pending])
        return _Result()

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def writes(self):
        return [p for sql, p in self.calls if sql.startswith("UPDATE")]


@pytest.fixture(autouse=True)
def _fresh_caches():
    cs._clear_caches()
    yield
    cs._clear_caches()


def _products(monkeypatch, rows):
    seen = []

    def by_ids(ids):
        seen.append(list(ids))
        return [r for r in rows if r["id"] in ids]

    monkeypatch.setattr(cs, "products_by_ids", by_ids)
    return seen


def _images(monkeypatch, fetch=None, palette=None):
    monkeypatch.setattr(cs, "absolute_media_url", lambda p: "http://backend" + p)
    monkeypatch.setattr(cs, "fetch_image", fetch or (lambda url: SimpleNamespace(content=b"img")))
    monkeypatch.setattr(cs, "palette_of",
                        palette or (lambda data: [{"hex": "#b5653b", "share": 0.7}]))


# ── fill_palettes ───────────────────────────────────────────────────────────

def test_fill_selects_with_bind_parameters_and_writes_palette_and_hash(monkeypatch):
    conn = _Conn([("c1", "h1")])
    _products(monkeypatch, [{"id": "c1", "images": ["/uploads/a.jpg"]}])
    _images(monkeypatch)
    out = cs.fill_palettes(conn, 7)
    assert out == {"checked": 1, "filled": 1, "empty": 0, "failed": 0}
    select_sql, select_params = conn.calls[0]
    assert select_params == {"n": 7}
    assert "WHERE sold_at IS NULL" in select_sql
    assert "(palette IS NULL OR palette_hash IS DISTINCT FROM content_hash)" in select_sql
    assert "ORDER BY random() LIMIT :n" in select_sql
    update_sql, params = conn.calls[1]
    assert "SET palette = CAST(:p AS jsonb), palette_hash = :h" in update_sql
    assert "WHERE artwork_id = :id AND content_hash IS NOT DISTINCT FROM :h" in update_sql
    assert params == {"p": json.dumps([{"hex": "#b5653b", "share": 0.7}]), "h": "h1",
                      "id": "c1"}
    assert "c1" not in update_sql
    assert conn.commits >= 2


def test_fill_fetches_only_the_first_image(monkeypatch):
    conn = _Conn([("c1", "h1")])
    _products(monkeypatch, [{"id": "c1", "images": ["/uploads/a.jpg", "/uploads/b.jpg"]}])
    urls = []
    _images(monkeypatch, fetch=lambda url: urls.append(url) or SimpleNamespace(content=b"x"))
    cs.fill_palettes(conn, 5)
    assert urls == ["http://backend/uploads/a.jpg"]


def test_imageless_and_unreadable_works_store_an_empty_palette(monkeypatch):
    conn = _Conn([("c1", "h1"), ("c2", "h2")])
    _products(monkeypatch, [{"id": "c1", "images": []}, {"id": "c2", "images": ["/uploads/b"]}])

    def bad(data):
        raise ValueError("not an image")

    _images(monkeypatch, palette=bad)
    out = cs.fill_palettes(conn, 5)
    assert out == {"checked": 2, "filled": 0, "empty": 2, "failed": 0}
    assert [w["p"] for w in conn.writes()] == ["[]", "[]"]


def test_a_fetch_error_skips_the_row_and_the_rest_carry_on(monkeypatch):
    conn = _Conn([("c1", "h1"), ("c2", "h2")])
    _products(monkeypatch, [{"id": "c1", "images": ["/uploads/a"]},
                            {"id": "c2", "images": ["/uploads/b"]}])

    def fetch(url):
        if url.endswith("/a"):
            raise httpx.ConnectError("boom")
        return SimpleNamespace(content=b"x")

    _images(monkeypatch, fetch=fetch)
    out = cs.fill_palettes(conn, 5)
    assert out == {"checked": 2, "filled": 1, "empty": 0, "failed": 1}
    assert [w["id"] for w in conn.writes()] == ["c2"]


def _status_error(code):
    req = httpx.Request("GET", "http://backend/uploads/a")
    return httpx.HTTPStatusError("status", request=req, response=httpx.Response(code, request=req))


@pytest.mark.parametrize("exc", [
    cs.UnsafeImageURL("image is too large"),
    cs.UnsafeImageURL("not a public address"),
    cs.UnsafeImageURL("malformed image URL"),
    _status_error(404),
    _status_error(403),
], ids=["too-large", "not-public", "malformed", "404", "403"])
def test_a_never_fetchable_image_stores_an_empty_palette(monkeypatch, exc):
    conn = _Conn([("c1", "h1")])
    _products(monkeypatch, [{"id": "c1", "images": ["/uploads/a"]}])

    def fetch(url):
        raise exc

    _images(monkeypatch, fetch=fetch)
    out = cs.fill_palettes(conn, 5)
    assert out == {"checked": 1, "filled": 0, "empty": 1, "failed": 0}
    assert [(w["id"], w["p"], w["h"]) for w in conn.writes()] == [("c1", "[]", "h1")]


@pytest.mark.parametrize("exc", [
    httpx.ReadTimeout("slow"),
    httpx.ConnectError("refused"),
    _status_error(500),
    _status_error(503),
    _status_error(408),
    _status_error(429),
], ids=["timeout", "connect", "500", "503", "408", "429"])
def test_a_transient_fetch_error_is_retried_later(monkeypatch, exc):
    conn = _Conn([("c1", "h1")])
    _products(monkeypatch, [{"id": "c1", "images": ["/uploads/a"]}])

    def fetch(url):
        raise exc

    _images(monkeypatch, fetch=fetch)
    out = cs.fill_palettes(conn, 5)
    assert out == {"checked": 1, "filled": 0, "empty": 0, "failed": 1}
    assert conn.writes() == []


def test_a_down_backend_stops_the_pass_without_raising(monkeypatch):
    conn = _Conn([("c1", "h1")])

    def down(ids):
        raise BackendUnavailable("down")

    monkeypatch.setattr(cs, "products_by_ids", down)
    out = cs.fill_palettes(conn, 5)
    assert out == {"checked": 0, "filled": 0, "empty": 0, "failed": 0}
    assert conn.writes() == [] and conn.rollbacks == 1


def test_a_database_error_stops_the_pass_without_raising(monkeypatch):
    class Broken(_Conn):
        def execute(self, stmt, params=None):
            raise RuntimeError("column palette does not exist")

    assert cs.fill_palettes(Broken([]), 5) == {"checked": 0, "filled": 0, "empty": 0,
                                               "failed": 0}


def test_lookups_go_50_ids_per_call_and_missing_products_are_skipped(monkeypatch):
    conn = _Conn([(f"c{i}", f"h{i}") for i in range(120)])
    seen = _products(monkeypatch, [{"id": "c0", "images": ["/uploads/a"]}])
    _images(monkeypatch)
    out = cs.fill_palettes(conn, 120)
    assert [len(c) for c in seen] == [50, 50, 20]
    assert out["checked"] == 120 and out["filled"] == 1
    assert [w["id"] for w in conn.writes()] == ["c0"]


# ── ready ───────────────────────────────────────────────────────────────────

def _session(monkeypatch, rows_for):
    queries = []

    class _DB:
        def execute(self, stmt, params=None):
            sql = " ".join(str(stmt).split())
            queries.append(sql)
            return _Result(rows_for(sql))

        def close(self):
            pass

    monkeypatch.setattr(cs, "SessionLocal", _DB)
    return queries


@pytest.mark.parametrize("n, expected", [(5, False), (6, True), (40, True)])
def test_ready_needs_six_unsold_works_with_a_palette(monkeypatch, n, expected):
    queries = _session(monkeypatch, lambda sql: [{"n": n}])
    assert cs.ready() is expected
    assert "jsonb_array_length(palette) > 0" in queries[0] and "sold_at IS NULL" in queries[0]


def test_ready_is_cached_for_a_minute(monkeypatch):
    queries = _session(monkeypatch, lambda sql: [{"n": 10}])
    clock = [1000.0]
    monkeypatch.setattr(cs.time, "monotonic", lambda: clock[0])
    assert cs.ready() and cs.ready()
    assert len(queries) == 1
    clock[0] += 61
    assert cs.ready()
    assert len(queries) == 2


def test_ready_is_false_when_the_column_does_not_exist_yet(monkeypatch):
    class _DB:
        def execute(self, stmt, params=None):
            raise RuntimeError("column palette does not exist")

        def close(self):
            pass

    monkeypatch.setattr(cs, "SessionLocal", _DB)
    assert cs.ready() is False


# ── colour_matches ──────────────────────────────────────────────────────────

def _palette_rows(rows):
    return lambda sql: [{"artwork_id": a, "palette": p} for a, p in rows]


def test_terracotta_ranks_above_blue_and_a_3_percent_area_is_excluded(monkeypatch):
    _session(monkeypatch, _palette_rows([
        ("blue", [{"hex": "#2050c0", "share": 0.9}]),
        ("half", [{"hex": "#2050c0", "share": 0.5}, {"hex": "#b86840", "share": 0.4}]),
        ("terra", [{"hex": "#b5653b", "share": 0.8}]),
        ("speck", [{"hex": "#2050c0", "share": 0.97}, {"hex": "#b5653b", "share": 0.03}]),
    ]))
    asked = []
    monkeypatch.setattr(cs, "products_by_ids",
                        lambda ids: asked.append(list(ids)) or [{"id": i} for i in ids])
    out = cs.colour_matches("#b5653b")
    assert asked == [["terra", "half"]]
    assert [r["id"] for r in out] == ["terra", "half"]


def test_the_backend_order_is_kept_and_cut_to_the_limit(monkeypatch):
    _session(monkeypatch, _palette_rows(
        [(f"c{i}", [{"hex": "#b5653b", "share": 0.5 + i / 100}]) for i in range(30)]))
    asked = []

    def by_ids(ids):
        asked.append(list(ids))
        return [{"id": i} for i in reversed(ids)]   # the backend drops or reorders

    monkeypatch.setattr(cs, "products_by_ids", by_ids)
    out = cs.colour_matches("#b5653b", limit=3)
    assert len(asked[0]) == 12 and asked[0][0] == "c29"
    assert [r["id"] for r in out] == [i for i in reversed(asked[0])][:3]


def test_no_match_makes_no_backend_call(monkeypatch):
    _session(monkeypatch, _palette_rows([("blue", [{"hex": "#2050c0", "share": 0.9}])]))
    monkeypatch.setattr(cs, "products_by_ids", lambda ids: pytest.fail("nothing to look up"))
    assert cs.colour_matches("#b5653b") == []


def test_a_down_backend_is_passed_to_the_caller(monkeypatch):
    _session(monkeypatch, _palette_rows([("terra", [{"hex": "#b5653b", "share": 0.9}])]))

    def down(ids):
        raise BackendUnavailable("down")

    monkeypatch.setattr(cs, "products_by_ids", down)
    with pytest.raises(BackendUnavailable):
        cs.colour_matches("#b5653b")


def test_palettes_stored_as_text_and_bad_swatches_are_tolerated(monkeypatch):
    _session(monkeypatch, _palette_rows([
        ("terra", json.dumps([{"hex": "#b5653b", "share": 0.8}, {"hex": "nope"}])),
        ("junk", "not json"),
    ]))
    monkeypatch.setattr(cs, "products_by_ids", lambda ids: [{"id": i} for i in ids])
    assert [r["id"] for r in cs.colour_matches("#b5653b")] == ["terra"]


def test_palettes_are_cached_for_a_minute(monkeypatch):
    queries = _session(monkeypatch, _palette_rows([("t", [{"hex": "#b5653b", "share": 1}])]))
    monkeypatch.setattr(cs, "products_by_ids", lambda ids: [{"id": i} for i in ids])
    cs.colour_matches("#b5653b")
    cs.colour_matches("#2050c0")
    assert len(queries) == 1
