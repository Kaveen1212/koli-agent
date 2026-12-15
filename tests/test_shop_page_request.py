"""filter-shop, request side: `page.shop` on POST /agent/message (and the streamed
/agent/message/stream) carries the /shop filters the shopper has open, checked here again,
and reaches the turn as context["shop_filters"] (snake_case, None values dropped).
`page` holds exactly one of product_id and shop. Hermetic: process_message is replaced."""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.routers import agent as agent_router

TOKEN = {"X-Service-Token": "test-service-token"}
OK = {"user_id": "u1", "message": "only paintings under $500"}
FULL = {"q": "harbour", "category": "Painting", "medium": "Oil", "seller_id": "seller_1",
        "min_price": 100, "max_price": 500.5, "sort": "price_asc"}


def _capture(monkeypatch, stream=False):
    seen = {}

    def fake(user_id, message, image_url=None, request_id=None, focus_id=None,
             on_step=None, cancel=None, **kwargs):
        seen.update(focus_id=focus_id, kwargs=kwargs)
        return {"response": "ok", "blocks": []}

    monkeypatch.setattr(agent_router, "process_message", fake)
    return seen


def _post(path, page):
    return TestClient(app).post(path, headers=TOKEN, json={**OK, "page": page})


PATHS = ["/agent/message", "/agent/message/stream"]


@pytest.mark.parametrize("path", PATHS)
def test_a_full_shop_page_reaches_the_turn_as_shop_filters(monkeypatch, path):
    seen = _capture(monkeypatch)
    res = _post(path, {"shop": FULL})
    assert res.status_code == 200
    assert seen["focus_id"] is None
    assert seen["kwargs"] == {"context": {"shop_filters": FULL}}


@pytest.mark.parametrize("path", PATHS)
def test_an_empty_shop_means_on_the_shop_with_no_filters(monkeypatch, path):
    seen = _capture(monkeypatch)
    assert _post(path, {"shop": {}}).status_code == 200
    assert seen["kwargs"] == {"context": {"shop_filters": {}}}


def test_none_values_are_dropped(monkeypatch):
    seen = _capture(monkeypatch)
    assert _post("/agent/message",
                 {"shop": {"category": "Drawing", "q": None, "max_price": None}}).status_code == 200
    assert seen["kwargs"] == {"context": {"shop_filters": {"category": "Drawing"}}}


@pytest.mark.parametrize("path", PATHS)
def test_a_product_page_passes_only_focus_id(monkeypatch, path):
    seen = _capture(monkeypatch)
    assert _post(path, {"product_id": "c1"}).status_code == 200
    assert seen == {"focus_id": "c1", "kwargs": {}}


BAD = [
    {"product_id": "c1", "shop": {}},           # both kinds
    {},                                         # neither
    {"shop": {"title": "x"}},                   # unknown key
    {"shop": {"sort": "newest"}},
    {"shop": {"q": "a" * 81}},
    {"shop": {"category": "c" * 61}},
    {"shop": {"medium": "m" * 61}},
    {"shop": {"seller_id": "a,b"}},
    {"shop": {"min_price": -1}},
    {"shop": {"max_price": 1e8}},
    {"shop": {"max_price": "500"}},
    {"shop": {"min_price": True}},
    {"shop": "Painting"},
]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("page", BAD)
def test_a_bad_shop_page_is_refused(monkeypatch, path, page):
    seen = _capture(monkeypatch)
    assert _post(path, page).status_code == 422
    assert seen == {}


def test_shop_context_forbids_extra_fields():
    assert agent_router.ShopContext.model_config.get("extra") == "forbid"
    assert agent_router.PageContext.model_config.get("extra") == "forbid"
