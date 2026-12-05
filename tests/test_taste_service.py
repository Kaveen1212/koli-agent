"""Taste service (taste-colour): the deck of contrasting pairs, and what the picks say.
Hermetic: a fake SessionLocal answers by SQL; the backend lookup is replaced."""
import json

import numpy as np
import pytest

from app.services import taste_service as ts


def _vec(*xs):
    return json.dumps(list(xs))


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def mappings(self):
        return self

    def all(self):
        return list(self._rows)


def _db(monkeypatch, sample=(), vectors=(), nearest=(), palettes=()):
    """`sample`/`vectors`: [(id, vector json)]; `nearest`: ids; `palettes`: [(id, list)]."""
    calls = []

    class _DB:
        def execute(self, stmt, params=None):
            sql = " ".join(str(stmt).split())
            calls.append((sql, params))
            if "ORDER BY random()" in sql:
                rows = [{"artwork_id": a, "v": v} for a, v in sample][:params["n"]]
            elif "<=>" in sql:
                rows = [{"artwork_id": a} for a in nearest]
            elif "palette" in sql:
                rows = [{"artwork_id": a, "palette": p} for a, p in palettes
                        if a in params["ids"]]
            else:
                rows = [{"artwork_id": a, "v": v} for a, v in vectors if a in params["ids"]]
            return _Result(rows)

        def close(self):
            pass

    monkeypatch.setattr(ts, "SessionLocal", _DB)
    return calls


def _backend(monkeypatch, imageless=(), extra=None):
    asked = []

    def by_ids(ids):
        asked.append(list(ids))
        return [{"id": i, "title": f"T {i}", "price": "100", "currency": "USD",
                 "images": [] if i in imageless else [f"/uploads/{i}.jpg"],
                 **((extra or {}).get(i, {}))} for i in ids]

    monkeypatch.setattr(ts, "products_by_ids", by_ids)
    return asked


# ── deck ────────────────────────────────────────────────────────────────────

def _spread(n):
    """n unit-ish vectors spread around a circle."""
    return [(f"c{i}", _vec(np.cos(i), np.sin(i), 0.1)) for i in range(n)]


def test_fifteen_works_give_three_pairs_of_cards(monkeypatch):
    monkeypatch.setattr(ts, "catalogue_size", lambda: 15)
    _db(monkeypatch, sample=_spread(15))
    asked = _backend(monkeypatch)
    pairs = ts.deck()
    assert len(pairs) == 3
    assert all(len(p) == 2 and p[0]["id"] != p[1]["id"] for p in pairs)
    assert set(pairs[0][0]) >= {"id", "title", "price", "image_url"}
    assert len(asked[0]) == 10   # 2 * rounds + 4, in farthest-first order


def test_sixteen_or_more_works_give_four_pairs(monkeypatch):
    monkeypatch.setattr(ts, "catalogue_size", lambda: 40)
    _db(monkeypatch, sample=_spread(40))
    _backend(monkeypatch)
    assert len(ts.deck()) == 4


def test_ten_works_give_no_deck_and_no_query(monkeypatch):
    monkeypatch.setattr(ts, "catalogue_size", lambda: 10)
    calls = _db(monkeypatch, sample=_spread(10))
    _backend(monkeypatch)
    assert ts.deck() == []
    assert calls == []


def test_the_sample_query_reads_unsold_vectors_with_a_bound_limit(monkeypatch):
    monkeypatch.setattr(ts, "catalogue_size", lambda: 15)
    calls = _db(monkeypatch, sample=_spread(15))
    _backend(monkeypatch)
    ts.deck()
    sql, params = calls[0]
    assert params == {"n": 40}
    assert "COALESCE(image_vector, text_vector)::text AS v" in sql
    assert "WHERE sold_at IS NULL AND COALESCE(image_vector, text_vector) IS NOT NULL" in sql


def test_two_clusters_every_pair_has_one_work_from_each(monkeypatch):
    rng = np.random.default_rng(3)
    sample = []
    for i in range(8):
        sample.append((f"a{i}", _vec(*(np.array([1, 0, 0]) + rng.normal(0, .02, 3)))))
        sample.append((f"b{i}", _vec(*(np.array([0, 1, 0]) + rng.normal(0, .02, 3)))))
    monkeypatch.setattr(ts, "catalogue_size", lambda: 16)
    _db(monkeypatch, sample=sample)
    _backend(monkeypatch)
    pairs = ts.deck()
    assert len(pairs) == 4
    for a, b in pairs:
        assert {a["id"][0], b["id"][0]} == {"a", "b"}


def test_works_without_an_image_are_dropped(monkeypatch):
    monkeypatch.setattr(ts, "catalogue_size", lambda: 15)
    _db(monkeypatch, sample=_spread(15))
    _backend(monkeypatch, imageless={f"c{i}" for i in range(15) if i % 2})
    pairs = ts.deck()
    ids = [c["id"] for p in pairs for c in p]
    assert ids and all(int(i[1:]) % 2 == 0 for i in ids)
    assert all(c["image_url"] for p in pairs for c in p)


def test_too_few_works_with_images_gives_no_deck(monkeypatch):
    monkeypatch.setattr(ts, "catalogue_size", lambda: 15)
    _db(monkeypatch, sample=_spread(15))
    _backend(monkeypatch, imageless={f"c{i}" for i in range(15) if i > 2})
    assert ts.deck() == []


# ── infer ───────────────────────────────────────────────────────────────────

def test_the_query_vector_moves_away_from_the_passed_works(monkeypatch):
    calls = _db(monkeypatch, vectors=[("l1", _vec(1, 0, 0)), ("l2", _vec(1, 0.2, 0)),
                                      ("p1", _vec(0, 1, 0))],
                nearest=["n1", "n2"])
    _backend(monkeypatch)
    out = ts.infer(["l1", "l2"], ["p1"])
    near_sql, params = next(c for c in calls if "<=>" in c[0])
    vec = np.array(json.loads(params["vec"]))
    liked_only = np.array([1, 0.1, 0]) / np.linalg.norm([1, 0.1, 0])
    assert vec[1] < liked_only[1]                      # pushed away from p1
    assert np.linalg.norm(vec) == pytest.approx(1, abs=1e-5)
    assert [c["id"] for c in out["picks"]] == ["n1", "n2"]
    assert [c["id"] for c in out["liked"]] == ["l1", "l2"]
    assert [c["id"] for c in out["passed"]] == ["p1"]


def test_seen_ids_are_bound_parameters_never_part_of_the_sql(monkeypatch):
    calls = _db(monkeypatch, vectors=[("l1", _vec(1, 0, 0))], nearest=["n1"])
    _backend(monkeypatch)
    ts.infer(["l1"], ["p1", "p2"])
    vec_sql, vec_params = calls[0]
    assert "WHERE artwork_id = ANY(:ids)" in vec_sql and vec_params == {"ids": ["l1", "p1", "p2"]}
    near_sql, params = next(c for c in calls if "<=>" in c[0])
    assert params["seen"] == ["l1", "p1", "p2"] and params["n"] == 20
    assert "NOT (artwork_id = ANY(:seen))" in near_sql and "sold_at IS NULL" in near_sql
    assert "CAST(:vec AS vector)" in near_sql
    assert "l1" not in near_sql and "p1" not in near_sql


def test_picks_are_capped_at_five(monkeypatch):
    _db(monkeypatch, vectors=[("l1", _vec(1, 0, 0))], nearest=[f"n{i}" for i in range(9)])
    _backend(monkeypatch)
    assert len(ts.infer(["l1"], [])["picks"]) == 5


def test_no_vectors_for_the_liked_works_gives_none(monkeypatch):
    _db(monkeypatch, vectors=[("p1", _vec(0, 1, 0))])
    _backend(monkeypatch)
    assert ts.infer(["l1"], ["p1"]) is None


# ── traits ──────────────────────────────────────────────────────────────────

def _card(i, **kw):
    return {"id": i, "title": f"T {i}", "category": "", "medium": "", "price": "",
            "currency": "USD", **kw}


def test_a_category_and_a_medium_shared_by_two_become_traits(monkeypatch):
    monkeypatch.setattr(ts, "CHAT_COLOUR_MATCH_ENABLED", False)
    out = ts.traits([_card("a", category="Painting", medium="Oil on canvas"),
                     _card("b", category="painting", medium="oil on canvas"),
                     _card("c", category="Print", medium="Giclée")])
    assert out == ["Painting", "Oil on canvas"]


def test_a_category_held_by_only_one_work_is_not_a_trait(monkeypatch):
    monkeypatch.setattr(ts, "CHAT_COLOUR_MATCH_ENABLED", False)
    assert ts.traits([_card("a", category="Painting"), _card("b", category="Print")]) == []


@pytest.mark.parametrize("prices, currency, expected", [
    (["420", "180"], "USD", "Under $500"),
    (["400"], "USD", "Under $500"),
    (["1250.50"], "USD", "Under $1,300"),
    (["90"], "EUR", "Under 100 EUR"),
])
def test_the_price_trait_is_the_next_hundred_above_the_highest_price(
        monkeypatch, prices, currency, expected):
    monkeypatch.setattr(ts, "CHAT_COLOUR_MATCH_ENABLED", False)
    out = ts.traits([_card(f"c{i}", price=p, currency=currency) for i, p in enumerate(prices)])
    assert out == [expected]


def test_mixed_currencies_give_no_price_trait(monkeypatch):
    monkeypatch.setattr(ts, "CHAT_COLOUR_MATCH_ENABLED", False)
    assert ts.traits([_card("a", price="100", currency="USD"),
                      _card("b", price="100", currency="EUR")]) == []


def test_a_colour_family_shared_by_two_is_a_trait_only_with_colour_match_on(monkeypatch):
    palettes = [("a", [{"hex": "#dc143c", "share": .6}, {"hex": "#f5f3ee", "share": .3}]),
                ("b", [{"hex": "#c01020", "share": .5}, {"hex": "#f5f3ee", "share": .4}]),
                ("c", [{"hex": "#2050c0", "share": .9}])]
    _db(monkeypatch, palettes=palettes)
    liked = [_card("a"), _card("b"), _card("c")]
    monkeypatch.setattr(ts, "CHAT_COLOUR_MATCH_ENABLED", True)
    assert ts.traits(liked) == ["Warm reds"]   # Soft neutrals is shared too, but skipped
    monkeypatch.setattr(ts, "CHAT_COLOUR_MATCH_ENABLED", False)
    assert ts.traits(liked) == []


def test_a_colour_family_held_by_one_work_is_not_a_trait(monkeypatch):
    _db(monkeypatch, palettes=[("a", [{"hex": "#dc143c", "share": .6}]),
                               ("b", [{"hex": "#2050c0", "share": .6}])])
    monkeypatch.setattr(ts, "CHAT_COLOUR_MATCH_ENABLED", True)
    assert ts.traits([_card("a"), _card("b")]) == []


def test_a_missing_palette_column_just_drops_the_colour_trait(monkeypatch):
    class _DB:
        def execute(self, stmt, params=None):
            raise RuntimeError("column palette does not exist")

        def close(self):
            pass

    monkeypatch.setattr(ts, "SessionLocal", _DB)
    monkeypatch.setattr(ts, "CHAT_COLOUR_MATCH_ENABLED", True)
    out = ts.traits([_card("a", medium="Oil"), _card("b", medium="Oil")])
    assert out == ["Oil"]


def test_at_most_four_traits_each_at_most_24_chars(monkeypatch):
    _db(monkeypatch, palettes=[("a", [{"hex": "#dc143c", "share": .6}]),
                               ("b", [{"hex": "#dc143c", "share": .6}])])
    monkeypatch.setattr(ts, "CHAT_COLOUR_MATCH_ENABLED", True)
    long = "Acrylic and mixed media on wood panel"
    out = ts.traits([_card("a", category="Painting", medium=long, price="10"),
                     _card("b", category="Painting", medium=long, price="20")])
    assert len(out) == 4 and all(len(t) <= 24 for t in out)
    assert out[0] == "Warm reds" and out[-1] == "Under $100"
