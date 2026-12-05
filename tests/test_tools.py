from app.agent.tools.artwork import search_art, get_item_details, filter_by_category


def _cards(result):
    """Search tools return a list of cards, or a dict explaining an empty result."""
    if isinstance(result, dict):
        assert result.get("results") == [] and "note" in result
        return []
    assert isinstance(result, list)
    return result


def test_search_art_returns_cards_or_explanation():
    _cards(search_art.invoke({"query": "abstract"}))


def test_search_art_row_shape():
    for row in _cards(search_art.invoke({"query": "art"}))[:1]:
        for key in ("id", "title", "price", "image_url"):
            assert key in row, f"Missing key '{key}'"


def test_get_item_details_unknown_id():
    result = get_item_details.invoke({"artwork_id": "nonexistent-000"})
    assert "error" in result, "Unknown artwork_id must return error key"


def test_filter_by_category_returns_cards_or_explanation():
    _cards(filter_by_category.invoke({"category": "art"}))


# ── search_art's progress row (stream route) ────────────────────────────────
from app.agent.steps import StepEmitter  # noqa: E402
from app.agent.tools import artwork  # noqa: E402


def _search_rows(monkeypatch, size, found):
    rows, counted = [], []

    def fake_size():
        counted.append(1)
        if isinstance(size, Exception):
            raise size
        return size

    monkeypatch.setattr(artwork, "catalogue_size", fake_size)
    monkeypatch.setattr(artwork, "search_artworks", lambda *a, **k: found)
    artwork.search_art.invoke({"query": "calm earthy"},
                              config={"callbacks": [StepEmitter(rows.append)]})
    return [(r["label"], r["detail"], r["state"]) for r in rows], counted


def test_search_art_row_counts_the_catalogue_and_the_results(monkeypatch):
    rows, _ = _search_rows(monkeypatch, 15, [{"id": "1"}, {"id": "2"}])
    assert rows == [("Looking through 15 works", "", "running"),
                    ("Looking through 15 works", "2 found", "done")]
    rows, _ = _search_rows(monkeypatch, 1, [])
    assert rows[0][0] == "Looking through 1 work" and rows[-1][1] == "none found"
    rows, _ = _search_rows(monkeypatch, RuntimeError("db down"), [{"id": "1"}])
    assert rows[0][0] == "Looking through the collection" and rows[-1][2] == "done"


def test_search_art_skips_the_count_without_a_listener(monkeypatch):
    counted = []
    monkeypatch.setattr(artwork, "catalogue_size", lambda: counted.append(1) or 15)
    monkeypatch.setattr(artwork, "search_artworks", lambda *a, **k: [])
    artwork.search_art.invoke({"query": "x"})
    assert counted == []


def test_search_art_config_is_hidden_from_the_model():
    assert "config" not in artwork.search_art.tool_call_schema.model_json_schema()["properties"]
