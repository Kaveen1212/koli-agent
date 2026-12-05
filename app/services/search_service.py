"""Semantic search over the artwork catalogue.

Split of responsibilities:
  - the vector index (artwork_embeddings) is the agent's own table, queried here
  - product facts come from the backend API, never from its tables

Previously this JOINed Prisma's "Product" table directly, which coupled the two
services through the database schema and would silently break on any backend
migration.
"""
import threading
import time

from sqlalchemy import text

from app.database import SessionLocal
from app.services.embedding_service import embed_query
from app.services.backend_client import products_by_ids, lookup_products, BackendUnavailable


# Over-fetch from the vector index because some nearest neighbours will have
# been delisted or sold out; the backend drops those, and we still want `limit`
# results back.
_CANDIDATE_MULTIPLIER = 4


def _nearest_ids(query_vector: list[float], limit: int) -> list[str]:
    """Nearest artwork ids from the local vector index, closest first."""
    vector_literal = "[" + ",".join(str(v) for v in query_vector) + "]"

    db = SessionLocal()
    try:
        rows = db.execute(
            text(
                """
                SELECT artwork_id
                FROM artwork_embeddings
                WHERE sold_at IS NULL
                ORDER BY text_vector <=> CAST(:vec AS vector)
                LIMIT :limit
                """
            ),
            {"vec": vector_literal, "limit": limit},
        )
        return [row["artwork_id"] for row in rows.mappings().all()]
    finally:
        db.close()


def _neighbour_ids(artwork_id: str, limit: int) -> list[str]:
    """Ids nearest to one indexed artwork, closest first, the artwork itself left out.

    Uses that artwork's own stored text_vector, so no embedding call. An artwork
    that is not indexed, or has no text vector, has no neighbours. The id is a
    bind parameter: it may come from the model, and so from the visitor.
    """
    db = SessionLocal()
    try:
        rows = db.execute(
            text(
                """
                WITH src AS (
                    SELECT text_vector
                    FROM artwork_embeddings
                    WHERE artwork_id = :id AND text_vector IS NOT NULL
                )
                SELECT e.artwork_id
                FROM artwork_embeddings e, src
                WHERE e.sold_at IS NULL
                  AND e.text_vector IS NOT NULL
                  AND e.artwork_id <> :id
                ORDER BY e.text_vector <=> src.text_vector
                LIMIT :limit
                """
            ),
            {"id": artwork_id, "limit": limit},
        )
        return [row["artwork_id"] for row in rows.mappings().all()]
    finally:
        db.close()


_CATALOGUE_TTL_S = 60.0
_catalogue_cache: tuple[float, int] | None = None  # (monotonic time, count)
_catalogue_lock = threading.Lock()


def catalogue_size() -> int:
    """How many works the search can find (unsold rows in the vector index).
    Cached for 60 s: it only labels a progress step, so it need not be exact.
    """
    global _catalogue_cache
    with _catalogue_lock:
        cached = _catalogue_cache
    if cached is not None and time.monotonic() - cached[0] < _CATALOGUE_TTL_S:
        return cached[1]
    db = SessionLocal()
    try:
        row = db.execute(
            text("SELECT count(*) AS n FROM artwork_embeddings WHERE sold_at IS NULL")
        ).mappings().first()
        n = int(row["n"]) if row else 0
    finally:
        db.close()
    with _catalogue_lock:
        _catalogue_cache = (time.monotonic(), n)
    return n


def search_artworks(query: str, category: str = "",
                    price_max: float = 0, limit: int = 5) -> list:
    """Find artworks by meaning — 'calm earthy tones' works, not just keywords."""
    try:
        query_vector = embed_query(query)
    except Exception:
        # Embedding failed — fall back to a plain category lookup rather than
        # returning nothing at all.
        return _fallback(category, limit)

    candidate_ids = _nearest_ids(query_vector, limit * _CANDIDATE_MULTIPLIER)
    if not candidate_ids:
        return _fallback(category, limit)

    try:
        products = products_by_ids(candidate_ids)
    except BackendUnavailable:
        return []

    # Filters the vector index can't apply — it stores no price or category.
    if category:
        needle = category.lower()
        products = [p for p in products if needle in (p.get("category") or "").lower()]
    if price_max:
        products = [p for p in products if float(p.get("price") or 0) <= price_max]

    return products[:limit]


def similar_artworks(artwork_id: str, price_max: float = 0, limit: int = 5) -> list:
    """Sellable works closest to `artwork_id`, never that work itself.

    Same rows as search_artworks (backend products, similarity order), so the tool
    turns them into the same cards. price_max 0 means no limit. Raises BackendUnavailable
    when the product lookup fails.
    """
    candidate_ids = _neighbour_ids(artwork_id, limit * _CANDIDATE_MULTIPLIER)
    if not candidate_ids:
        return []
    # BackendUnavailable propagates: the tool reports it as an error, not as "no similar works".
    products = products_by_ids(candidate_ids)
    products = [p for p in products if p.get("id") != artwork_id]
    if price_max:
        products = [p for p in products if float(p.get("price") or 0) <= price_max]
    return products[:limit]


def _fallback(category: str, limit: int) -> list:
    try:
        return lookup_products(category=category, limit=limit)
    except BackendUnavailable:
        return []


def get_product_by_id(artwork_id: str) -> dict:
    """Direct lookup by id. Returns {} when the artwork is no longer sellable."""
    try:
        rows = products_by_ids([artwork_id])
    except BackendUnavailable:
        return {}
    return rows[0] if rows else {}
