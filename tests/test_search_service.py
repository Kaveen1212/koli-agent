import pytest

from app.services import search_service
from app.services.search_service import search_artworks, get_product_by_id


def test_search_artworks_returns_list():
    results = search_artworks("calm earthy")
    assert isinstance(results, list), "search_artworks must return a list"


def test_search_artworks_row_has_required_keys():
    results = search_artworks("art")
    if results:
        row = results[0]
        for key in ("id", "title", "price", "images"):
            assert key in row, f"Missing key '{key}' in search result"


def test_get_product_by_id_returns_empty_for_unknown():
    result = get_product_by_id("nonexistent-id-000")
    assert result == {}, "Unknown ID must return empty dict"



# ── similar_artworks: neighbours of one work, from its stored vector ──────────

class _Rows:
    def __init__(self, ids):
        self._ids = ids

    def mappings(self):
        return self

    def all(self):
        return [{"artwork_id": i} for i in self._ids]


def _fake_db(monkeypatch, ids):
    seen = {}

    class _DB:
        def execute(self, stmt, params):
            seen["sql"], seen["params"] = str(stmt), params
            return _Rows(ids)

        def close(self):
            seen["closed"] = True

    monkeypatch.setattr(search_service, "SessionLocal", _DB)
    return seen


def test_neighbour_ids_reads_the_stored_vector_with_bind_parameters_only(monkeypatch):
    seen = _fake_db(monkeypatch, ["c2", "c3"])
    assert search_service._neighbour_ids("c1", 20) == ["c2", "c3"]
    assert seen["params"] == {"id": "c1", "limit": 20}
    sql = " ".join(seen["sql"].split())
    assert "WHERE artwork_id = :id AND text_vector IS NOT NULL" in sql
    assert "e.artwork_id <> :id" in sql and "e.sold_at IS NULL" in sql
    assert "ORDER BY e.text_vector <=> src.text_vector" in sql
    assert "c1" not in seen["sql"]  # the id is a parameter, never part of the text
    assert seen["closed"]


def test_similar_artworks_excludes_the_work_applies_price_max_and_caps_at_five(monkeypatch):
    calls = {}
    monkeypatch.setattr(search_service, "embed_query",
                        lambda q: pytest.fail("similar_artworks must not embed anything"))
    monkeypatch.setattr(search_service, "_neighbour_ids",
                        lambda artwork_id, limit: calls.update(id=artwork_id, limit=limit)
                        or ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8"])
    rows = [{"id": i, "price": p} for i, p in
            [("c1", "100"), ("c2", "1200"), ("c3", "900"), ("c4", "650.50"), ("c5", "80"),
             ("c6", "999"), ("c7", "10"), ("c8", "20")]]
    monkeypatch.setattr(search_service, "products_by_ids",
                        lambda ids: [r for r in rows if r["id"] in ids])
    out = search_service.similar_artworks("c1", price_max=1000)
    assert calls == {"id": "c1", "limit": 20}
    assert [r["id"] for r in out] == ["c3", "c4", "c5", "c6", "c7"]


def test_similar_artworks_without_price_max_keeps_every_price(monkeypatch):
    monkeypatch.setattr(search_service, "_neighbour_ids", lambda artwork_id, limit: ["c2", "c3"])
    monkeypatch.setattr(search_service, "products_by_ids",
                        lambda ids: [{"id": "c2", "price": "5000"}, {"id": "c3", "price": "1"}])
    assert [r["id"] for r in search_service.similar_artworks("c1")] == ["c2", "c3"]


def test_similar_artworks_is_empty_for_an_unindexed_work(monkeypatch):
    monkeypatch.setattr(search_service, "_neighbour_ids", lambda artwork_id, limit: [])
    monkeypatch.setattr(search_service, "products_by_ids",
                        lambda ids: pytest.fail("nothing to hydrate"))
    assert search_service.similar_artworks("c1") == []


def test_similar_artworks_lets_a_down_backend_propagate(monkeypatch):
    def down(ids):
        raise search_service.BackendUnavailable("down")

    monkeypatch.setattr(search_service, "_neighbour_ids", lambda artwork_id, limit: ["c2"])
    monkeypatch.setattr(search_service, "products_by_ids", down)
    with pytest.raises(search_service.BackendUnavailable):
        search_service.similar_artworks("c1")


def test_catalogue_size_is_cached_for_a_minute(monkeypatch):
    from types import SimpleNamespace
    from app.services import search_service as ss
    queries = []

    class DB:
        def execute(self, *a, **k):
            queries.append(1)
            return SimpleNamespace(mappings=lambda: SimpleNamespace(first=lambda: {"n": 7}))

        def close(self):
            pass

    now = [1000.0]
    monkeypatch.setattr(ss, "SessionLocal", DB)
    monkeypatch.setattr(ss.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(ss, "_catalogue_cache", None)
    assert ss.catalogue_size() == 7 and ss.catalogue_size() == 7 and len(queries) == 1
    now[0] += 61
    assert ss.catalogue_size() == 7 and len(queries) == 2
