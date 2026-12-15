"""catalogue_facets: categories, mediums and budget bands from the newest sellable works.
Hermetic: lookup_products is replaced."""
import pytest

from app.services import backend_client, catalogue_facets as facets_mod
from app.services.backend_client import BackendUnavailable
from app.services.catalogue_facets import (FIXED_BANDS, _nice, budget_bands, catalogue_facets,
                                           top_values)


@pytest.fixture(autouse=True)
def fresh_cache():
    facets_mod.reset_cache()
    yield
    facets_mod.reset_cache()


def test_bands_from_a_spread_of_prices():
    prices = [60, 90, 120, 180, 240, 300, 420, 600, 900, 1500]
    assert budget_bands(prices) == ["Under $200", "$200–450", "Over $450", "Any budget"]


def test_bands_use_thousands_separators():
    prices = [800, 1200, 1500, 2200, 3000, 4100]
    assert budget_bands(prices) == ["Under $1,400", "$1,400\u20132,500", "Over $2,500",
                                    "Any budget"]


@pytest.mark.parametrize("prices", [[], [100, 200, 300], [0, -5, 100, 200, 300],
                                    [100, 100, 100, 100, 100]])
def test_fixed_bands_with_too_few_prices_or_equal_cuts(prices):
    assert budget_bands(prices) == FIXED_BANDS


@pytest.mark.parametrize("value,nice", [(12, 25), (61, 50), (88, 100), (130, 150),
                                        (480, 500), (1234, 1200), (2600, 2500), (3800, 4000)])
def test_nice_rounding(value, nice):
    assert _nice(value) == nice


def test_top_values_fold_case_keep_common_spelling_and_limit():
    values = ["Oil", "oil", "Oil", "Acrylic", "  ", None, "Ink", "ink ", "ink", "Print",
              "Photo", "Pastel", "Charcoal", "x" * 60]
    out = top_values(values, limit=4)
    assert out[:2] == ["Oil", "ink"]
    assert len(out) == 4
    assert all(len(v) <= 40 for v in top_values(values, limit=10))


def test_facets_are_cached(monkeypatch):
    calls = []

    def lookup(limit=10, **_kw):
        calls.append(limit)
        return [{"category": "Painting", "medium": "Oil", "price": "120.00"},
                {"category": "Print", "medium": "Giclee", "price": "60"},
                {"category": "painting", "medium": "Oil", "price": "900", "currency": "EUR"}]

    monkeypatch.setattr(backend_client, "lookup_products", lookup)
    first = catalogue_facets()
    assert catalogue_facets() is first
    assert calls == [50]
    assert first == {"categories": ["Painting", "Print"], "mediums": ["Oil", "Giclee"],
                     "prices": [120.0, 60.0]}


def test_none_on_backend_failure_and_cached_briefly(monkeypatch):
    calls = []

    def down(**_kw):
        calls.append(1)
        raise BackendUnavailable("down")

    monkeypatch.setattr(backend_client, "lookup_products", down)
    assert catalogue_facets() is None
    assert catalogue_facets() is None
    assert calls == [1]
