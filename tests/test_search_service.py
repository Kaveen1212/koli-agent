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
