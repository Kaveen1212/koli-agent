"""Single source of truth for producing a wall/decor visualization.

Both the synchronous agent tool and the asynchronous RQ worker call into here so
behavior (Gemini render → watermark → storage → generations record → cost) is
identical regardless of entry point.
"""
import json
import logging
import uuid
import threading
from datetime import date, datetime, timezone
from typing import Protocol
from sqlalchemy import text
from app.database import SessionLocal
from app.observability import record_quota_rejection, user_key
from app.config import (
    MAX_GENERATIONS_PER_DAY, MAX_GLOBAL_GENERATIONS_PER_DAY, COST_PER_GENERATION,
    PREVIEW_SOURCE, MEASURE_PREFETCH_PER_USER_DAY, MEASURE_PREFETCH_SITE_DAY,
)
from app.services import wall_config
from app.services.gallery_wall import GroupUnavailable, MeasuredGroup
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


def check_daily_limits(user_id: str, *, record: bool = True) -> int:
    """Raise RateLimitExceeded if this user, or the whole site, is at today's cap.
    Returns the user's generations today (0 when the per-user cap is off).
    record=False skips the quota-rejection metric (the measure prefetch counts its own).
    """
    used = count_today(user_id) if MAX_GENERATIONS_PER_DAY else 0
    if MAX_GENERATIONS_PER_DAY and used >= MAX_GENERATIONS_PER_DAY:
        if record:
            record_quota_rejection("user")
        raise RateLimitExceeded(
            f"Daily visualization limit of {MAX_GENERATIONS_PER_DAY} reached.")
    if MAX_GLOBAL_GENERATIONS_PER_DAY and count_today() >= MAX_GLOBAL_GENERATIONS_PER_DAY:
        if record:
            record_quota_rejection("global")
        raise RateLimitExceeded(
            "Visualizations are unavailable for the rest of today. Please try again tomorrow.")
    return used


class _DailyCounter:
    """In-process count of paid measure prefetches today, per user (hashed key) and
    site-wide. Thread-safe; only today's counts are kept, so memory is bounded by one day's
    users. Per process: the backend's chat quota is the hard bound.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._day: date | None = None
        self._users: dict[str, int] = {}
        self._site = 0

    def take(self, user_id: str, per_user: int, site: int, today: date | None = None) -> None:
        """Count one paid prefetch, or raise RateLimitExceeded (nothing counted) when the
        user or the site is already at its limit (a limit of 0 or less is off)."""
        today = today or datetime.now(timezone.utc).date()
        key = user_key(user_id)
        with self._lock:
            if self._day != today:  # a new UTC day: drop yesterday's counts
                self._day, self._users, self._site = today, {}, 0
            n = self._users.get(key, 0)
            if (per_user > 0 and n >= per_user) or (site > 0 and self._site >= site):
                raise RateLimitExceeded("Daily measure prefetch limit reached.")
            self._users[key] = n + 1
            self._site += 1


_prefetch_counter = _DailyCounter()


def allow_measure_prefetch(user_id: str) -> None:
    """The gate a measure prefetch passes before its paid call: today's generation caps
    (no rejection metric), then the in-process prefetch counter. Raises RateLimitExceeded.
    """
    check_daily_limits(user_id, record=False)
    _prefetch_counter.take(user_id, MEASURE_PREFETCH_PER_USER_DAY, MEASURE_PREFETCH_SITE_DAY)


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
            gen_type: str = "wall", on_step=None) -> "bytes | Rendered":
    """Render the composite with `source` (default: the configured one) and apply
    the Artnuss watermark. Size and framing reach the source only when known.
    Returns bytes for a source that returned bytes, a Rendered for one that returned that.
    """
    source = source or preview_source()
    size = {k: v for k, v in (("width_cm", width_cm), ("height_cm", height_cm),
                              ("framing", framing)) if v is not None}
    if gen_type != "wall":
        size["gen_type"] = gen_type
    if on_step is not None:  # only then, so sources without the keyword keep working
        size["on_step"] = on_step
    out = source.render(room_url, artwork_url, placement, **size)
    if isinstance(out, Rendered):
        return Rendered(apply_watermark(out.image), out.source, out.cost, out.meta)
    return apply_watermark(out)


def visualize_now(user_id: str, room_url: str, artwork_url: str,
                  placement: str, gen_type: str = "wall", *, width_cm: float | None = None,
                  height_cm: float | None = None, framing: str | None = None,
                  on_step=None) -> dict:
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
        extra = {"on_step": on_step} if on_step is not None else {}
        rendered = _render(room_url, artwork_url, placement, source, width_cm=width_cm,
                           height_cm=height_cm, framing=framing, gen_type=gen_type, **extra)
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

        result = {"generation_id": generation_id, "preview_url": preview_url,
                  "label": "AI visualization preview — actual artwork may vary slightly.",
                  # This one is already counted: the row above was inserted first.
                  "remaining_today": (max(0, MAX_GENERATIONS_PER_DAY - used - 1)
                                      if MAX_GENERATIONS_PER_DAY else None),
                  "source": rendered.source}
        scale = (rendered.meta or {}).get("scale")
        if wall_config.CHAT_TRUE_SIZE_ENABLED and scale:
            result["scale"] = scale
        return result

    except Exception:
        db.execute(text("UPDATE generations SET status = 'failed' WHERE id = :id"),
                   {"id": generation_id})
        db.commit()
        raise
    finally:
        db.close()


# ── gallery walls (wall-true-size) ───────────────────────────────────────────

class GroupPreviewSource(Protocol):
    """Where a gallery-wall image set comes from: one image per arrangement. Keyed by the
    single-preview source's name (PREVIEW_SOURCE), so a real-time AR source can add its own
    group renderer next to its preview. Raises gallery_wall.GroupUnavailable when it cannot.
    """
    name: str

    def render_group(self, room_url: str, works: list[dict], layouts: dict, *,
                     on_step=None) -> "list[tuple[str, Rendered]]": ...


_GROUP_SOURCES: dict[str, GroupPreviewSource] = {"measured": MeasuredGroup()}


def visualize_group_now(user_id: str, room_url: str, works: list[dict], layouts: dict, *,
                        on_step=None) -> dict:
    """A gallery wall, synchronously (the hang_gallery_wall tool). Like visualize_now:
    the daily caps first, one `generations` row (type "gallery", counted as ONE generation
    whatever the number of arrangements), every image watermarked and stored, the row done
    with the first image and the total cost, or failed (and the error re-raised).

    works: [{"id", "image_url", "w_cm", "h_cm", "framing"}]; layouts: {name: (rects, gw, gh)}.
    Returns {generation_id, variants: [{layout, image_id, preview_url, scale?}], label,
    remaining_today, source}. The first variant's image_id is the generation id; the others
    are fresh ids with no row of their own.
    """
    used = check_daily_limits(user_id)

    generation_id = str(uuid.uuid4())
    db = SessionLocal()
    try:
        db.execute(text("""
            INSERT INTO generations
                (id, user_id, type, room_image_url, artwork_image_url,
                 placement_hint, artwork_ids, status)
            VALUES (:id, :uid, 'gallery', :room, :art, :place, :ids, 'processing')
        """), {
            "id": generation_id, "uid": user_id, "room": room_url,
            "art": works[0]["image_url"] if works else None,
            "place": ",".join(layouts), "ids": json.dumps([w["id"] for w in works]),
        })
        db.commit()

        source = _GROUP_SOURCES.get(getattr(preview_source(), "name", ""))
        if source is None or not callable(getattr(source, "render_group", None)):
            raise GroupUnavailable("no_source")
        extra = {"on_step": on_step} if on_step is not None else {}
        rendered = source.render_group(room_url, works, layouts, **extra)
        if not rendered:
            raise GroupUnavailable("does_not_fit")

        variants, total, first_url = [], 0.0, None
        for i, (layout, out) in enumerate(rendered):
            image_id = generation_id if i == 0 else str(uuid.uuid4())
            _, url = save_image(apply_watermark(out.image), prefix="generations",
                                filename=f"{image_id}.jpg")
            first_url = first_url or url
            total += out.cost
            variant = {"layout": layout, "image_id": image_id, "preview_url": url}
            scale = (out.meta or {}).get("scale")
            if wall_config.CHAT_TRUE_SIZE_ENABLED and scale:
                variant["scale"] = scale
            variants.append(variant)

        db.execute(text("""
            UPDATE generations
            SET status = 'done', preview_url = :url,
                result_object_key = :key, cost = :cost
            WHERE id = :id
        """), {"url": first_url, "key": f"generations/{generation_id}.jpg",
               "cost": total, "id": generation_id})
        db.commit()

        return {"generation_id": generation_id, "variants": variants,
                "label": "AI visualization preview — actual artwork may vary slightly.",
                "remaining_today": (max(0, MAX_GENERATIONS_PER_DAY - used - 1)
                                    if MAX_GENERATIONS_PER_DAY else None),
                "source": rendered[0][1].source}

    except Exception as e:
        spent = e.cost if isinstance(e, GroupUnavailable) else 0.0
        db.execute(text("UPDATE generations SET status = 'failed', cost = :cost WHERE id = :id"),
                   {"cost": spent or None, "id": generation_id})
        db.commit()
        raise
    finally:
        db.close()
