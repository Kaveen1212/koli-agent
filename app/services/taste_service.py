"""Taste picks (taste-colour): pairs of contrasting works, then what the picks say.

`deck()` samples unsold works from the vector index and pairs works that are far apart,
so each round asks a real question. `infer(liked, passed)` moves towards the liked works
and away from the passed ones, finds the nearest unseen works and names a few plain
traits, all facts from the catalogue (category, medium, price, colour family).

Vectors are the agent's own (artwork_embeddings, image vector first); product facts come
from the backend. SQL uses bind parameters only. Nothing here logs ids or titles.
"""
import json
import math
from collections import Counter

import numpy as np
from sqlalchemy import text

from app.database import SessionLocal
from app.services.backend_client import products_by_ids, to_card
from app.services.colour_service import CHAT_COLOUR_MATCH_ENABLED
from app.services.palette import colour_family
from app.services.search_service import catalogue_size

MAX_ROUNDS = 4
MIN_ROUNDS = 3
_SAMPLE = 40
_PASSED_WEIGHT = 0.3
_NEIGHBOURS = 20
MAX_PICKS = 5
MAX_TRAITS = 4
_TRAIT_CHARS = 24
_FAMILY_SKIP = {"Soft neutrals"}

_SAMPLE_SQL = """
    SELECT artwork_id, COALESCE(image_vector, text_vector)::text AS v
    FROM artwork_embeddings
    WHERE sold_at IS NULL AND COALESCE(image_vector, text_vector) IS NOT NULL
    ORDER BY random()
    LIMIT :n
"""
_VECTORS_SQL = """
    SELECT artwork_id, COALESCE(image_vector, text_vector)::text AS v
    FROM artwork_embeddings
    WHERE artwork_id = ANY(:ids) AND COALESCE(image_vector, text_vector) IS NOT NULL
"""
_NEAREST_SQL = """
    SELECT artwork_id
    FROM artwork_embeddings
    WHERE sold_at IS NULL
      AND COALESCE(image_vector, text_vector) IS NOT NULL
      AND NOT (artwork_id = ANY(:seen))
    ORDER BY COALESCE(image_vector, text_vector) <=> CAST(:vec AS vector)
    LIMIT :n
"""
_PALETTES_SQL = """
    SELECT artwork_id, palette
    FROM artwork_embeddings
    WHERE artwork_id = ANY(:ids) AND palette IS NOT NULL
"""


def _query(sql: str, params: dict) -> list:
    db = SessionLocal()
    try:
        return db.execute(text(sql), params).mappings().all()
    finally:
        db.close()


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else None


def _vectors(rows) -> dict[str, np.ndarray]:
    out = {}
    for r in rows:
        try:
            v = _unit(np.asarray(json.loads(r["v"]), dtype=float))
        except (TypeError, ValueError):
            continue
        if v is not None:
            out[r["artwork_id"]] = v
    return out


def _farthest_first(ids: list[str], vecs: dict) -> list[str]:
    """Farthest-point order: each next id is the one farthest from all chosen so far."""
    if not ids:
        return []
    order = [ids[0]]
    rest = ids[1:]
    gap = {i: 1 - float(vecs[i] @ vecs[ids[0]]) for i in rest}
    while rest:
        nxt = max(rest, key=lambda i: gap[i])
        order.append(nxt)
        rest.remove(nxt)
        for i in rest:
            gap[i] = min(gap[i], 1 - float(vecs[i] @ vecs[nxt]))
    return order


def _pairs(ids: list[str], vecs: dict) -> list[tuple[str, str]]:
    """Each next id in order, with the remaining id farthest from it."""
    rest = list(ids)
    out = []
    while len(rest) >= 2:
        a = rest.pop(0)
        b = max(rest, key=lambda i: 1 - float(vecs[i] @ vecs[a]))
        rest.remove(b)
        out.append((a, b))
    return out


def deck() -> list[list[dict]]:
    """3-4 pairs of contrasting works as [[card, card], ...] (backend_client.to_card), or
    [] when the catalogue is too small. BackendUnavailable propagates."""
    rounds = min(MAX_ROUNDS, catalogue_size() // 4)
    if rounds < MIN_ROUNDS:
        return []
    vecs = _vectors(_query(_SAMPLE_SQL, {"n": _SAMPLE}))
    order = _farthest_first(list(vecs), vecs)[:2 * rounds + 4]
    if len(order) < 2 * MIN_ROUNDS:
        return []
    rows = [r for r in products_by_ids(order)
            if isinstance(r, dict) and r.get("id") in vecs and r.get("images")]
    pairs = _pairs([r["id"] for r in rows], vecs)
    if len(pairs) < MIN_ROUNDS:
        return []
    cards = {r["id"]: to_card(r) for r in rows}
    return [[cards[a], cards[b]] for a, b in pairs[:rounds]]


def _vec_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def _centre(liked_v: list, passed_v: list) -> np.ndarray | None:
    centre = _unit(np.mean(liked_v, axis=0))
    if centre is None:
        return None
    if passed_v:
        away = _unit(np.mean(passed_v, axis=0))
        if away is not None:
            centre = centre - _PASSED_WEIGHT * away
    return _unit(centre)


def _price(card: dict) -> float | None:
    try:
        value = float(card.get("price"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _label(value) -> str:
    value = " ".join(str(value or "").split())[:_TRAIT_CHARS]
    return value[:1].upper() + value[1:]


def _shared(values: list[str]) -> str | None:
    """The most common value (case-insensitive) held by 2 or more works, as first written."""
    first: dict[str, str] = {}
    keys = []
    for v in values:
        label = _label(v)
        if not label:
            continue
        key = label.lower()
        first.setdefault(key, label)
        keys.append(key)
    if not keys:
        return None
    key, n = Counter(keys).most_common(1)[0]
    return first[key] if n >= 2 else None


def _palettes(ids: list[str]) -> dict[str, list]:
    rows = _query(_PALETTES_SQL, {"ids": list(ids)})
    out = {}
    for r in rows:
        p = r["palette"]
        if isinstance(p, str):
            try:
                p = json.loads(p)
            except ValueError:
                continue
        if isinstance(p, list):
            out[r["artwork_id"]] = p
    return out


def _colour_trait(liked: list[dict]) -> str | None:
    try:
        palettes = _palettes([c["id"] for c in liked])
    except Exception:
        return None  # before migration a05c3f9e1b27, or the database is down
    counts: Counter = Counter()
    for card in liked:
        families = set()
        for sw in palettes.get(card["id"], []):
            try:
                families.add(colour_family(sw["hex"]))
            except (KeyError, TypeError, ValueError):
                continue
        counts.update(families - _FAMILY_SKIP)
    if not counts:
        return None
    family, n = counts.most_common(1)[0]
    return family if n >= 2 else None


def traits(liked: list[dict]) -> list[str]:
    """At most 4 plain facts the liked works share: a colour family (with colour match on),
    a category and a medium each held by 2 or more, then "Under $X" from the prices."""
    out = []
    if CHAT_COLOUR_MATCH_ENABLED:
        out.append(_colour_trait(liked))
    out.append(_shared([c.get("category") for c in liked]))
    out.append(_shared([c.get("medium") for c in liked]))
    prices = [p for p in (_price(c) for c in liked) if p is not None]
    currencies = {(c.get("currency") or "USD").upper() for c in liked if _price(c) is not None}
    if prices and len(currencies) == 1:
        top = (int(max(prices)) // 100 + 1) * 100
        cur = currencies.pop()
        out.append(f"Under ${top:,}" if cur == "USD" else f"Under {top:,} {cur}")
    seen, result = set(), []
    for t in out:
        if t and t.lower() not in seen and len(t) <= _TRAIT_CHARS:
            seen.add(t.lower())
            result.append(t)
    return result[:MAX_TRAITS]


def infer(liked: list[str], passed: list[str]) -> dict | None:
    """{"picks": cards, "liked": cards, "passed": cards, "traits": [...]}, or None when no
    liked work has a vector. Only works the backend returns appear. BackendUnavailable
    propagates."""
    liked = list(dict.fromkeys(liked))
    passed = [p for p in dict.fromkeys(passed) if p not in liked]
    vecs = _vectors(_query(_VECTORS_SQL, {"ids": liked + passed}))
    liked_v = [vecs[i] for i in liked if i in vecs]
    if not liked_v:
        return None
    centre = _centre(liked_v, [vecs[i] for i in passed if i in vecs])
    if centre is None:
        return None
    rows = _query(_NEAREST_SQL, {"seen": liked + passed, "vec": _vec_literal(centre),
                                 "n": _NEIGHBOURS})
    near = [r["artwork_id"] for r in rows]
    picks = [to_card(r) for r in products_by_ids(near)][:MAX_PICKS] if near else []
    known = {r.get("id"): to_card(r) for r in products_by_ids(liked + passed)
             if isinstance(r, dict)}
    liked_cards = [known[i] for i in liked if i in known]
    return {"picks": picks, "liked": liked_cards,
            "passed": [known[i] for i in passed if i in known],
            "traits": traits(liked_cards)}
