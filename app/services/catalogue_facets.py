"""What the shop actually sells, for the choices picker: its categories, mediums and the
budget bands its prices fall into.

One backend call (the newest 50 sellable works), cached for 10 minutes; a backend that is
down is remembered for a minute so the picker never waits on it twice. Logs counts only.
"""
import logging
import threading
import time
from collections import Counter
from decimal import Decimal, InvalidOperation

from app.services import backend_client
from app.services.backend_client import BackendUnavailable

logger = logging.getLogger(__name__)

_TTL_S = 600.0
_DOWN_TTL_S = 60.0
_SAMPLE = 50
_MAX_LABEL = 40
_cache: tuple[float, dict | None, float] | None = None  # (monotonic time, facets, ttl)
_lock = threading.Lock()

FIXED_BANDS = ["Under $150", "$150–500", "$500–1,500", "Over $1,500", "Any budget"]


def top_values(values, limit: int = 6) -> list[str]:
    """The most common values, case ignored and blanks dropped. Each label is the most
    common spelling, clipped to 40 characters; sorted by count, then by label."""
    groups: dict[str, Counter] = {}
    for value in values:
        if not isinstance(value, str) or not value.strip():
            continue
        text = " ".join(value.split())
        groups.setdefault(text.casefold(), Counter())[text] += 1
    ranked = []
    for spellings in groups.values():
        label = sorted(spellings.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        ranked.append((sum(spellings.values()), label[:_MAX_LABEL]))
    ranked.sort(key=lambda kv: (-kv[0], kv[1]))
    return [label for _count, label in ranked[:limit]]


def _nice(value: float) -> int:
    """Round to a step a person would pick: 25 under 100, 50 under 500, 100 under 2,000,
    500 above. Never below one step."""
    step = 25 if value < 100 else 50 if value < 500 else 100 if value < 2000 else 500
    return max(step, int(round(value / step)) * step)


def _percentile(sorted_values: list[float], q: float) -> float:
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def _money(value: int) -> str:
    return f"{value:,}"


def budget_bands(prices) -> list[str]:
    """Three bands cut at the 33rd and 67th percentiles of the prices, plus "Any budget".
    Fewer than 4 positive prices, or cut points that round to the same number, give the
    fixed bands."""
    clean = sorted(p for p in (prices or [])
                   if isinstance(p, (int, float)) and not isinstance(p, bool) and p > 0)
    if len(clean) < 4:
        return list(FIXED_BANDS)
    low, high = _nice(_percentile(clean, 0.33)), _nice(_percentile(clean, 0.67))
    if low >= high:
        return list(FIXED_BANDS)
    return [f"Under ${_money(low)}", f"${_money(low)}–{_money(high)}",
            f"Over ${_money(high)}", "Any budget"]


def _price(row: dict) -> float | None:
    currency = row.get("currency") or "USD"
    if currency != "USD":
        return None   # the bands are written in dollars
    try:
        value = float(Decimal(str(row.get("price"))))
    except (InvalidOperation, ValueError, TypeError):
        return None
    return value if value > 0 else None


def _build(rows: list) -> dict:
    rows = [r for r in rows if isinstance(r, dict)]
    prices = [p for p in (_price(r) for r in rows) if p is not None]
    return {"categories": top_values(r.get("category") for r in rows),
            "mediums": top_values(r.get("medium") for r in rows),
            "prices": prices}


def catalogue_facets() -> dict | None:
    """{categories, mediums, prices} from the newest sellable works, or None when the
    backend is down."""
    global _cache
    with _lock:
        cached = _cache
    if cached is not None and time.monotonic() - cached[0] < cached[2]:
        return cached[1]
    try:
        facets = _build(backend_client.lookup_products(limit=_SAMPLE))
        ttl = _TTL_S
        logger.info("catalogue facets: %d categories, %d mediums, %d prices",
                    len(facets["categories"]), len(facets["mediums"]), len(facets["prices"]))
    except BackendUnavailable:
        facets, ttl = None, _DOWN_TTL_S
        logger.info("catalogue facets: backend unavailable")
    with _lock:
        _cache = (time.monotonic(), facets, ttl)
    return facets


def reset_cache() -> None:
    """For tests."""
    global _cache
    with _lock:
        _cache = None
