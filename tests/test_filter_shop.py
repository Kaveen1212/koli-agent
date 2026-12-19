"""filter-shop, the tool (app/agent/tools/shop.py): patches the shop filters the shopper
has open, counts the result with the same public list the grid calls, and returns an
action only when something matches. Hermetic: the backend count is replaced."""
import pytest

from app.agent import page_actions
from app.agent.tools import shop
from app.agent.tools.shop import filter_shop
from app.services.backend_client import BackendUnavailable


@pytest.fixture
def counted(monkeypatch):
    seen = {}

    def fake(params):
        seen["params"] = params
        return seen.get("total", 12)

    monkeypatch.setattr(shop, "count_shop_products", fake)
    return seen


def _run(args, current=None):
    config = {"configurable": {"shop_filters": current} if current is not None else {}}
    return filter_shop.invoke(args, config=config)


def test_a_match_gives_the_action(counted):
    out = _run({"category": "paintings", "price_max": 500}, current={"q": "harbour"})
    params = {"q": "harbour", "category": "Painting", "max_price": 500}
    assert counted["params"] == params
    assert out["action"] == "filter_shop" and out["params"] == params
    assert out["summary"] == "Paintings matching “harbour” under $500"
    assert out["total"] == 12
    assert "12 works" in out["note"] and "undo" in out["note"]


def test_no_match_changes_nothing_and_says_so(counted):
    counted["total"] = 0
    out = _run({"category": "sculpture", "price_max": 10})
    assert "action" not in out and out["results"] == [] and out["unchanged"] is True
    assert "not changed" in out["note"]


def test_a_second_call_in_the_turn_patches_the_first_calls_result(counted):
    shop_filters = {"q": "harbour"}
    config = {"configurable": {"shop_filters": shop_filters}}
    filter_shop.invoke({"category": "paintings"}, config=config)
    out = filter_shop.invoke({"price_max": 500}, config=config)
    assert out["params"] == {"q": "harbour", "category": "Painting", "max_price": 500}
    assert shop_filters == out["params"]


def test_a_failed_call_leaves_the_turns_filters_alone(counted):
    shop_filters = {"category": "Painting"}
    counted["total"] = 0
    filter_shop.invoke({"price_max": 10}, config={"configurable": {"shop_filters": shop_filters}})
    assert shop_filters == {"category": "Painting"}


def test_a_backend_failure_is_an_error(monkeypatch):
    def down(_params):
        raise BackendUnavailable("down")
    monkeypatch.setattr(shop, "count_shop_products", down)
    assert set(_run({"category": "prints"})) == {"error", "unchanged"}


def test_a_bad_category_is_an_error(counted):
    out = _run({"category": "furniture"})
    assert set(out) == {"error"} and "Painting" in out["error"]
    assert "params" not in counted


def test_unchanged_filters_give_a_note_only(counted):
    out = _run({"category": "Painting"}, current={"category": "Painting"})
    assert out == {"note": "The shop already shows that."}
    assert "params" not in counted


def test_tools_offers_filter_shop_only_with_actions_on(monkeypatch):
    monkeypatch.setattr(page_actions, "page_actions_on", lambda: False)
    monkeypatch.setattr(shop, "page_actions_on", lambda: False)
    assert shop.tools() == []
    monkeypatch.setattr(shop, "page_actions_on", lambda: True)
    assert [t.name for t in shop.tools()] == ["filter_shop"]
    assert shop.SELF_REPORTING == {"filter_shop"}


def test_the_model_cannot_pass_a_seller_or_the_current_filters():
    fields = set(filter_shop.tool_call_schema.model_json_schema()["properties"])
    assert fields == {"category", "medium", "search", "price_min", "price_max", "sort",
                      "start_over"}


def test_count_shop_products_maps_to_the_public_list(monkeypatch):
    from app.services import backend_client
    seen = {}

    def fake_get(path, params):
        seen.update(path=path, params=params)
        return {"items": [], "total": 7}

    monkeypatch.setattr(backend_client, "_get", fake_get)
    assert backend_client.count_shop_products(
        {"q": "sea", "category": "Painting", "seller_id": "s1", "min_price": 100,
         "max_price": 99.5, "sort": "price_asc"}) == 7
    assert seen == {"path": "/products", "params": {
        "limit": 1, "q": "sea", "category": "Painting", "sellerId": "s1", "minPrice": 100,
        "maxPrice": 99.5, "sort": "price_asc"}}
    for bad in ({"items": []}, {"total": -1}, {"total": "7"}, [], {"total": True}):
        monkeypatch.setattr(backend_client, "_get", lambda p, q, bad=bad: bad)
        with pytest.raises(BackendUnavailable):
            backend_client.count_shop_products({})
