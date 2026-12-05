"""Single source of truth for producing a wall/decor visualization.

Both the synchronous agent tool and the asynchronous RQ worker call into here so
behavior (Gemini render → watermark → storage → generations record → cost) is
identical regardless of entry point.
"""
import logging
import uuid
from datetime import datetime, timezone
from typing import Protocol
from sqlalchemy import text
from app.database import SessionLocal
from app.observability import record_quota_rejection
from app.config import (
    MAX_GENERATIONS_PER_DAY, MAX_GLOBAL_GENERATIONS_PER_DAY, COST_PER_GENERATION,
    PREVIEW_SOURCE,
)
from app.services.image_service import generate_wall_visualization
from app.services.measured_preview import MeasuredPreview
from app.services.preview_types import Rendered
from app.services.watermark import apply_watermark
from app.services.storage_service import save_image

logger = logging.getLogger(__name__)


class RateLimitExceeded(Exception):
    pass


def count_today(user_id: str | None = None) -> int:
    """Generations since midnight UTC — for one user, or for everyone when None."""
    params = {"start": datetime.now(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0)}
    sql = "SELECT COUNT(*) AS n FROM generations WHERE created_at >= :start"
    if user_id is not None:
        sql += " AND user_id = :uid"
        params["uid"] = user_id
    db = SessionLocal()
    try:
        row = db.execute(text(sql), params).mappings().first()
        return int(row["n"]) if row else 0
    finally:
        db.close()


def check_daily_limits(user_id: str) -> int:
    """Raise RateLimitExceeded if this user, or the whole site, is at today's cap.
    Returns the user's generations today (0 when the per-user cap is off).
    """
    used = count_today(user_id) if MAX_GENERATIONS_PER_DAY else 0
    if MAX_GENERATIONS_PER_DAY and used >= MAX_GENERATIONS_PER_DAY:
        record_quota_rejection("user")
        raise RateLimitExceeded(
            f"Daily visualization limit of {MAX_GENERATIONS_PER_DAY} reached.")
    if MAX_GLOBAL_GENERATIONS_PER_DAY and count_today() >= MAX_GLOBAL_GENERATIONS_PER_DAY:
        record_quota_rejection("global")
        raise RateLimitExceeded(
            "Visualizations are unavailable for the rest of today. Please try again tomorrow.")
    return used


class PreviewSource(Protocol):
    """Where a preview image comes from. A real-time AR source plugs in here later.
    _render watermarks whatever a source returns, and visualize_now caps it.
    A source may return plain bytes (recorded as this source at COST_PER_GENERATION) or a
    Rendered, which says which source really made the image and what it cost.
    """
    name: str

    def render(self, room_url: str, artwork_url: str, placement: str, *,
               width_cm: float | None = None, height_cm: float | None = None,
               framing: str | None = None,
               gen_type: str = "wall") -> "bytes | Rendered": ...


class GeminiPreview:
    name = "gemini"

    def render(self, room_url: str, artwork_url: str, placement: str, *,
               width_cm: float | None = None, height_cm: float | None = None,
               framing: str | None = None, gen_type: str = "wall") -> bytes:
        result = generate_wall_visualization(
            room_image_url=room_url,
            artwork_image_url=artwork_url,
            placement_hint=placement,
            width_cm=width_cm,
            height_cm=height_cm,
            framing=framing,
            gen_type=gen_type,
        )
        if "error" in result:
            raise RuntimeError(result["error"])
        return result["image_bytes"]


_gemini = GeminiPreview()
_SOURCES: dict[str, PreviewSource] = {"gemini": _gemini, "measured": MeasuredPreview(_gemini)}


def preview_source() -> PreviewSource:
    """The source PREVIEW_SOURCE names (measured by default); gemini when it names none."""
    source = _SOURCES.get(PREVIEW_SOURCE)
    if source is None:
        logger.warning("PREVIEW_SOURCE names no known source; using gemini")
        source = _SOURCES["gemini"]
    return source


def _render(room_url: str, artwork_url: str, placement: str,
            source: PreviewSource | None = None, *, width_cm: float | None = None,
            height_cm: float | None = None, framing: str | None = None,
            gen_type: str = "wall") -> "bytes | Rendered":
    """Render the composite with `source` (default: the configured one) and apply
    the Artnuss watermark. Size and framing reach the source only when known.
    Returns bytes for a source that returned bytes, a Rendered for one that returned that.
    """
    source = source or preview_source()
    size = {k: v for k, v in (("width_cm", width_cm), ("height_cm", height_cm),
                              ("framing", framing)) if v is not None}
    if gen_type != "wall":
        size["gen_type"] = gen_type
    out = source.render(room_url, artwork_url, placement, **size)
    if isinstance(out, Rendered):
        return Rendered(apply_watermark(out.image), out.source, out.cost)
    return apply_watermark(out)


def visualize_now(user_id: str, room_url: str, artwork_url: str,
                  placement: str, gen_type: str = "wall", *, width_cm: float | None = None,
                  height_cm: float | None = None, framing: str | None = None) -> dict:
    """Synchronous path (used by the agent tool). Enforces the daily limits,
    renders, stores, records the generation, and returns the preview URL.
    """
    used = check_daily_limits(user_id)

    generation_id = str(uuid.uuid4())
    db = SessionLocal()
    try:
        db.execute(text("""
            INSERT INTO generations
                (id, user_id, type, room_image_url, artwork_image_url,
                 placement_hint, artwork_ids, status)
            VALUES (:id, :uid, :type, :room, :art, :place, :ids, 'processing')
        """), {
            "id": generation_id, "uid": user_id, "type": gen_type,
            "room": room_url, "art": artwork_url, "place": placement,
            "ids": "[]",
        })
        db.commit()

        source = preview_source()
        rendered = _render(room_url, artwork_url, placement, source, width_cm=width_cm,
                           height_cm=height_cm, framing=framing, gen_type=gen_type)
        if not isinstance(rendered, Rendered):  # legacy: bytes from the configured source
            rendered = Rendered(rendered, source.name, COST_PER_GENERATION)
        _, preview_url = save_image(rendered.image, prefix="generations",
                                    filename=f"{generation_id}.jpg")

        db.execute(text("""
            UPDATE generations
            SET status = 'done', preview_url = :url,
                result_object_key = :key, cost = :cost
            WHERE id = :id
        """), {"url": preview_url, "key": f"generations/{generation_id}.jpg",
               "cost": rendered.cost, "id": generation_id})
        db.commit()

        return {"generation_id": generation_id, "preview_url": preview_url,
                "label": "AI visualization preview — actual artwork may vary slightly.",
                # This one is already counted: the row above was inserted first.
                "remaining_today": (max(0, MAX_GENERATIONS_PER_DAY - used - 1)
                                    if MAX_GENERATIONS_PER_DAY else None),
                "source": rendered.source}

    except Exception:
        db.execute(text("UPDATE generations SET status = 'failed' WHERE id = :id"),
                   {"id": generation_id})
        db.commit()
        raise
    finally:
        db.close()
