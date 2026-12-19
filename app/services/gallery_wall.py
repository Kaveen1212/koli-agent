"""Gallery wall: 2-5 works hung together at their real size on the shopper's own photo.

The measured source's method, for a set: one measurement of the room (reused from the
cache or a prefetch, exactly like a single preview), the set placed as one artwork of the
group's size (so it follows the wall's perspective and sits over the furniture), then each
work pasted into its own part of that box. Each arrangement (row, grid, salon, stack) is
one more image from the same measurement: no extra model call, no extra cost.

There is no Gemini fallback: a set that cannot be measured or does not fit raises
GroupUnavailable with a reason code, and the tool tells the shopper in its own words.
"""
import io
import logging
import time
from collections.abc import Callable

from PIL import Image

from app.services import image_service, wall_config
from app.services import measured_preview as mp
from app.services.preview_types import Rendered
from app.services.true_size import scale_info

logger = logging.getLogger(__name__)

_clock = time.monotonic


class GroupUnavailable(Exception):
    """No gallery wall for this request. `reason` is a code, never shopper text; `cost` is
    what was already spent (a measurement), so the failed generation row can carry it."""

    def __init__(self, reason: str, cost: float = 0.0):
        super().__init__(reason)
        self.reason, self.cost = reason, cost


def _apply(c, x: float, y: float) -> tuple[float, float]:
    d = c[6] * x + c[7] * y + 1
    if abs(d) < 1e-12:
        raise ArithmeticError("point at infinity")
    return (c[0] * x + c[1] * y + c[2]) / d, (c[3] * x + c[4] * y + c[5]) / d


def _edge_ratio_ok(q) -> bool:
    left, right = mp._dist(q[0], q[3]), mp._dist(q[1], q[2])
    return min(left, right) > 0 and max(left, right) <= mp.MAX_EDGE_RATIO * min(left, right)


def group_quads(m: dict, rects, gw: float, gh: float, size, f35: float = mp.DEFAULT_F35):
    """Where the set and each of its works land in the photo.

    Returns (group_quad, [quad per rect], near_side, persp): persp is (vx, vy, f, s) for
    place_artwork, None (with near_side None) on a frontal wall. Raises ValueError when the
    set does not fit the photo, a work leaves it by more than 1 px, or a work is warped
    implausibly (MAX_EDGE_RATIO).
    """
    W, H = size
    res = mp._perspective_quad(m, gw, gh, W, H, f35)
    if res is None:
        gq, near, persp = mp._frontal_quad(m, gw, gh, W, H), None, None
    else:
        gq, near, (vx, vy, f, s, _xc) = res
        persp = (vx, vy, f, s)
    c = mp.perspective_coeffs([(0.0, 0.0), (gw, 0.0), (gw, gh), (0.0, gh)],
                              [(float(x), float(y)) for x, y in gq])
    quads = []
    for x, y, w, h in rects:
        q = [_apply(c, px, py) for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))]
        if any(px < -1 or px > W + 1 or py < -1 or py > H + 1 for px, py in q):
            raise ValueError("a work leaves the photo")
        if not _edge_ratio_ok(q):
            raise ValueError("implausible warp")
        quads.append(q)
    return gq, quads, near, persp


class MeasuredGroup:
    """GroupPreviewSource for the measured source (visualization_service._GROUP_SOURCES)."""
    name = "measured"

    def render_group(self, room_url: str, works: list[dict], layouts: dict, *,
                     on_step: Callable[[str, str], None] | None = None
                     ) -> list[tuple[str, Rendered]]:
        """One image per arrangement, in the order of `layouts`.

        works: [{"image_url", "w_cm", "h_cm", "framing"}] (absolute image URLs).
        layouts: {name: (rects, gw, gh)} from gallery_layout.layout, rects in works' order.
        The measurement's cost sits on the first image only. Raises GroupUnavailable.
        """
        try:
            room_bytes = image_service._fetch(room_url)
            room = mp._open_small(room_bytes, mp.MAX_ROOM_PX)
            arts = [mp._open_small(image_service._fetch(w["image_url"]), mp.MAX_ART_PX)
                    for w in works]
        except mp._TooLarge:
            raise GroupUnavailable("image_too_large") from None
        except Exception:
            raise GroupUnavailable("fetch_failed") from None

        mp._step(on_step, "measuring")
        # With the photo's bytes, a re-uploaded photo hits measure-speed's alias cache.
        entry, how = mp.MeasuredPreview._reuse(room_url, mp.DEFAULT_HINT, data=room_bytes)
        if how == "timeout":  # a prefetch is still paying for it; never pay twice
            raise GroupUnavailable("measure_timeout")
        if entry is None:
            entry = mp._Measured(mp.measure_wall(mp._jpeg(room), mp.DEFAULT_HINT))
            cost = mp._measure_cost()
            if entry.m is not None:
                mp._cache.put(mp._measure_key(room_url, mp.DEFAULT_HINT), entry)
                mp._alias(room_bytes, room_url, mp.DEFAULT_HINT)
        else:
            cost = entry.claim()
        m = entry.m
        if m is None:
            raise GroupUnavailable("measure_failed", cost)

        mp._step(on_step, "placing", f"{len(works)} works")
        f35 = mp.exif_f35(room_bytes)
        start = _clock()
        out: list[tuple[str, Rendered]] = []
        for name, (rects, gw, gh) in layouts.items():
            if out and _clock() - start > wall_config.GALLERY_RENDER_BUDGET_S:
                logger.info("gallery wall: render budget reached")
                break
            try:
                gq, quads, near, persp = group_quads(m, rects, gw, gh, room.size, f35)
                canvas = room
                for art, work, q in zip(arts, works, quads):
                    canvas, _ = mp.place_artwork(
                        canvas, art, work["w_cm"], work["h_cm"], work.get("framing"), m, f35,
                        quad=q, near_side=near, persp=persp, light_ref=room)
            except (ValueError, ArithmeticError):
                logger.info("gallery wall: layout skipped (does_not_fit)")
                continue
            meta = None
            if wall_config.CHAT_TRUE_SIZE_ENABLED:
                scale = scale_info(m, [(q, w["w_cm"], w["h_cm"]) for q, w in zip(quads, works)],
                                   room.size, group=(gq, gw, gh))
                meta = {"scale": scale} if scale else None
            out.append((name, Rendered(_encode(canvas), self.name,
                                       cost if not out else 0.0, meta)))
        mp._step(on_step, "lighting")  # no relight: the code-placed light match is the light
        if not out:
            raise GroupUnavailable("does_not_fit", cost)
        return out


def _encode(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=90)
    return buf.getvalue()
