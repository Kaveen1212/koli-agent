"""Colour match (taste-colour): which works carry a colour from the shopper's room.

Each indexed work gets a palette (palette.palette_of of its first image), stored in
agent.artwork_embeddings.palette with the content_hash it was built from (palette_hash,
migration a05c3f9e1b27). The indexer fills a few per pass (`fill_palettes`, only with
CHAT_COLOUR_MATCH_ENABLED); scripts/backfill_palettes.py fills the rest. Downloading an
image costs no Gemini call.

`colour_matches` scores every unsold work against one swatch: Σ share · max(0, 1 - ΔE/25).
SQL uses bind parameters only. Logs carry counts, never ids, titles or URLs.
"""
import json
import logging
import os
import threading
import time

import httpx
from sqlalchemy import text

from app.config import env_flag
from app.database import SessionLocal
from app.services.backend_client import absolute_media_url, products_by_ids
from app.services.net import UnsafeImageURL, fetch_image
from app.services.palette import delta_e, hex_to_lab, palette_of

logger = logging.getLogger(__name__)

# Needs migration a05c3f9e1b27, then scripts/backfill_palettes.py (see .env.example).
CHAT_COLOUR_MATCH_ENABLED: bool = env_flag("CHAT_COLOUR_MATCH_ENABLED")
# Palettes one indexer pass may fill (each is one image download).
INDEX_PALETTE_MAX_PER_RUN: int = int(os.getenv("INDEX_PALETTE_MAX_PER_RUN", "50"))

_BY_IDS_MAX = 50          # the backend rejects more ids than this per call
_READY_MIN = 6            # works with a palette before the room card offers colour taps
_CACHE_TTL_S = 60.0
_MATCH_DE = 25.0          # ΔE at which a swatch stops counting at all
_MIN_SCORE = 0.06
_FETCH_ERRORS = (UnsafeImageURL, httpx.HTTPError, OSError)
_RETRY_4XX = {408, 429}   # client errors that may pass on a later try

_PENDING_SQL = """
    SELECT artwork_id, content_hash
    FROM artwork_embeddings
    WHERE sold_at IS NULL
      AND (palette IS NULL OR palette_hash IS DISTINCT FROM content_hash)
    ORDER BY random()
    LIMIT :n
"""
_WRITE_SQL = """
    UPDATE artwork_embeddings
    SET palette = CAST(:p AS jsonb), palette_hash = :h
    WHERE artwork_id = :id AND content_hash IS NOT DISTINCT FROM :h
"""
_READY_SQL = """
    SELECT count(*) AS n
    FROM artwork_embeddings
    WHERE sold_at IS NULL AND palette IS NOT NULL AND jsonb_array_length(palette) > 0
"""
_PALETTES_SQL = """
    SELECT artwork_id, palette
    FROM artwork_embeddings
    WHERE sold_at IS NULL AND palette IS NOT NULL AND jsonb_array_length(palette) > 0
"""


def _write(conn, artwork_id: str, palette: list, content_hash) -> None:
    conn.execute(text(_WRITE_SQL), {"p": json.dumps(palette), "h": content_hash,
                                    "id": artwork_id})
    conn.commit()


def _never_fetchable(exc: Exception) -> bool:
    """A refused URL (unsafe, malformed, too large) or a 4xx answer will not pass on a later
    pass. Timeouts, 5xx, 408, 429 and connection errors may."""
    if isinstance(exc, UnsafeImageURL):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return 400 <= code < 500 and code not in _RETRY_4XX
    return False


def _palette_for(product: dict) -> list | None:
    """The palette of a product's first image: [] when it has none, it cannot be read, or
    its URL can never be fetched (refused, or a 4xx); None when the download failed in a
    way that may pass later (the row is retried on a later pass)."""
    images = product.get("images") or []
    first = images[0] if images and isinstance(images[0], str) else ""
    if not first:
        return []
    try:
        data = fetch_image(absolute_media_url(first)).content
    except _FETCH_ERRORS as exc:
        return [] if _never_fetchable(exc) else None
    try:
        return palette_of(data)
    except ValueError:
        return []


def fill_palettes(conn, limit: int) -> dict:
    """Fill up to `limit` missing or stale palettes. Returns {checked, filled, empty, failed}.
    Never raises: a down backend or any other error stops the pass with the counts so far.
    `conn` is a SQLAlchemy Connection; each write commits at once."""
    stats = {"checked": 0, "filled": 0, "empty": 0, "failed": 0}
    try:
        rows = conn.execute(text(_PENDING_SQL), {"n": int(limit)}).mappings().all()
        conn.commit()
        pending = [(r["artwork_id"], r["content_hash"]) for r in rows]
        for start in range(0, len(pending), _BY_IDS_MAX):
            chunk = pending[start:start + _BY_IDS_MAX]
            found = {p.get("id"): p for p in products_by_ids([pid for pid, _ in chunk])
                     if isinstance(p, dict)}
            for pid, content_hash in chunk:
                stats["checked"] += 1
                product = found.get(pid)
                if product is None:
                    continue  # no longer sellable: the indexer prunes it
                palette = _palette_for(product)
                if palette is None:
                    stats["failed"] += 1
                    continue
                _write(conn, pid, palette, content_hash)
                stats["filled" if palette else "empty"] += 1
    except Exception as exc:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.warning("palette pass stopped (%s): checked %d, filled %d, empty %d, failed %d",
                       type(exc).__name__, stats["checked"], stats["filled"], stats["empty"],
                       stats["failed"])
        return stats
    if stats["checked"]:
        logger.info("palette pass: checked %d, filled %d, empty %d, failed %d",
                    stats["checked"], stats["filled"], stats["empty"], stats["failed"])
    return stats


# ── reads, cached 60 s (search_service.catalogue_size does the same) ─────────

_lock = threading.Lock()
_ready_cache: tuple[float, bool] | None = None
_palettes_cache: tuple[float, list] | None = None


def _clear_caches() -> None:
    global _ready_cache, _palettes_cache
    with _lock:
        _ready_cache = _palettes_cache = None


def ready() -> bool:
    """True when at least 6 unsold works have a palette. False (never an error) before the
    migration or with the database down."""
    global _ready_cache
    with _lock:
        cached = _ready_cache
    if cached is not None and time.monotonic() - cached[0] < _CACHE_TTL_S:
        return cached[1]
    ok = False
    try:
        db = SessionLocal()
        try:
            row = db.execute(text(_READY_SQL)).mappings().first()
            ok = bool(row) and int(row["n"]) >= _READY_MIN
        finally:
            db.close()
    except Exception as exc:
        logger.warning("colour match readiness check failed: %s", type(exc).__name__)
    with _lock:
        _ready_cache = (time.monotonic(), ok)
    return ok


def _parse(palette) -> list[tuple[tuple, float]]:
    if isinstance(palette, str):
        try:
            palette = json.loads(palette)
        except ValueError:
            return []
    out = []
    for sw in palette if isinstance(palette, list) else []:
        try:
            share = float(sw["share"])
            out.append((hex_to_lab(sw["hex"]), share))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _palettes() -> list[tuple[str, list]]:
    """(artwork_id, [(lab, share)]) for every unsold work with a palette."""
    global _palettes_cache
    with _lock:
        cached = _palettes_cache
    if cached is not None and time.monotonic() - cached[0] < _CACHE_TTL_S:
        return cached[1]
    db = SessionLocal()
    try:
        rows = db.execute(text(_PALETTES_SQL)).mappings().all()
    finally:
        db.close()
    loaded = [(r["artwork_id"], _parse(r["palette"])) for r in rows]
    loaded = [(aid, sws) for aid, sws in loaded if sws]
    with _lock:
        _palettes_cache = (time.monotonic(), loaded)
    return loaded


def score(swatches: list[tuple[tuple, float]], target_lab) -> float:
    return sum(share * max(0.0, 1 - delta_e(lab, target_lab) / _MATCH_DE)
               for lab, share in swatches)


def colour_matches(hex_: str, limit: int = 5) -> list[dict]:
    """Sellable works that carry the colour `hex_`, best first, at most `limit` (backend
    product rows). BackendUnavailable propagates to the caller."""
    target = hex_to_lab(hex_)
    scored = [(score(sws, target), aid) for aid, sws in _palettes()]
    ranked = sorted(((s, aid) for s, aid in scored if s >= _MIN_SCORE),
                    key=lambda t: (-t[0], t[1]))
    ids = [aid for _, aid in ranked[:limit * 4]]
    if not ids:
        return []
    return products_by_ids(ids)[:limit]
