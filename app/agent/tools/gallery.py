"""hang_gallery_wall: 2-5 works hung together at their real size on the shopper's photo.

A feature tool module (tools/_extra.py discovers it): `tools()` is empty unless
CHAT_GALLERY_WALL_ENABLED. It reports its own step rows (SELF_REPORTING).
Every error text here is written by code: never an exception message, never tool arguments.
"""
import logging
import re

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app.agent.steps import ToolSteps
from app.agent.tools._identity import SIGN_IN_REQUIRED, signed_in_user_id
from app.config import CHAT_BLOCKS_ENABLED
from app.services import backend_client, wall_config
from app.services.backend_client import BackendUnavailable, absolute_media_url, to_card
from app.services.gallery_layout import LAYOUTS, layout as arrange, layouts_for
from app.services.gallery_wall import GroupUnavailable
from app.services.image_service import positive_cm
from app.services.visualization_service import RateLimitExceeded, visualize_group_now

logger = logging.getLogger(__name__)

MIN_WORKS, MAX_WORKS = 2, 5
_ID = re.compile(r"^[A-Za-z0-9_-]{1,40}$")

_STEP_ROWS = {"measuring": "Measuring your wall",
              "placing": "Hanging {n} works at their real size",
              "lighting": "Matching the light"}

_OFF = "Gallery walls are not available right now. Offer a single wall preview instead."
_TOO_FEW = ("Pick 2 to 5 artworks, by their ids from your search results, to hang together.")
_UNAVAILABLE = ("The catalogue is temporarily unavailable. Tell the customer and ask them to "
                "try again shortly.")
_NO_SIZES = ("Fewer than two of these works have a known size, so they cannot be hung to "
             "scale together. Suggest other works or a single wall preview.")
_FAILED = "The gallery wall preview failed. Apologise and offer a single wall preview instead."
_REASONS = {
    "does_not_fit": ("This set is too large for the wall in the photo at its real size. "
                     "Suggest fewer or smaller works."),
    "measure_failed": ("The wall in this photo could not be measured. Ask for a straighter, "
                       "wider photo of the wall."),
    "measure_timeout": ("Measuring the wall is taking too long. Ask the customer to try again "
                        "in a moment."),
    "image_too_large": "The room photo is too large. Ask for a smaller photo.",
}

STEP_LABELS = {"hang_gallery_wall": "Hanging the set on your wall"}
SELF_REPORTING = {"hang_gallery_wall"}


@tool
def hang_gallery_wall(room_image_url: str, artwork_ids: list[str], config: RunnableConfig,
                      layout: str = "row") -> dict:
    """Hang 2 to 5 real catalog artworks together on the customer's wall photo, each at its
    true size, as a gallery wall. Use only artwork ids that came back from your tools in this
    conversation. room_image_url must be the customer's uploaded room photo URL.
    Use it when the customer asks for a set, a pair or a gallery wall. Do not use it for one
    artwork (use visualize_on_wall) or without a room photo (ask for one first).
    layout is the arrangement to show first: "row", "grid", "salon" or "stack"; the
    customer can switch between the arrangements in the preview.
    Returns the preview set; the gallery card shows the works, so do not list them.
    """
    steps = ToolSteps(config)
    try:
        return _hang(room_image_url, artwork_ids, config, layout, steps)
    finally:
        if not steps.shown:
            steps.show(STEP_LABELS["hang_gallery_wall"])


def _ids(raw) -> list[str]:
    out: list[str] = []
    for value in raw if isinstance(raw, list) else []:
        if isinstance(value, str) and _ID.fullmatch(value) and value not in out:
            out.append(value)
    return out[:MAX_WORKS]


def _reporter(steps: ToolSteps, n: int):
    def on_step(kind: str, _detail: str = "") -> None:
        label = _STEP_ROWS.get(kind)
        if label:
            steps.show(label.format(n=n))
    return on_step


def _layouts(sizes, wanted) -> dict:
    """{name: (rects, gw, gh)}: the requested arrangement first, then the ones that suit
    this many works, then the rest; only those that apply; at most MAX_GALLERY_VARIANTS."""
    order = ([wanted] if wanted in LAYOUTS else []) + layouts_for(len(sizes)) + list(LAYOUTS)
    out: dict = {}
    for name in order:
        if name in out:
            continue
        laid = arrange(sizes, name)
        if laid is not None:
            out[name] = laid
        if len(out) == wall_config.MAX_GALLERY_VARIANTS:
            break
    return out


def _hang(room_image_url, artwork_ids, config, layout, steps: ToolSteps) -> dict:
    user_id = signed_in_user_id(config)
    if not user_id:
        return dict(SIGN_IN_REQUIRED)
    if not wall_config.CHAT_GALLERY_WALL_ENABLED:
        return {"error": _OFF}
    ids = _ids(artwork_ids)
    if len(ids) < MIN_WORKS or not isinstance(room_image_url, str) or not room_image_url:
        return {"error": _TOO_FEW}
    try:
        rows = backend_client.products_by_ids(ids)
    except BackendUnavailable:
        return {"error": _UNAVAILABLE}
    by_id = {r.get("id"): r for r in rows if isinstance(r, dict)}

    works, kept, left_out = [], [], []
    for pid in ids:
        row = by_id.get(pid)
        if row is None:
            continue
        w, h = positive_cm(row.get("widthCm")), positive_cm(row.get("heightCm"))
        images = row.get("images") or []
        if w is None or h is None or not images or not isinstance(images[0], str):
            left_out.append(row.get("title") or pid)
            continue
        works.append({"id": pid, "image_url": absolute_media_url(images[0]),
                      "w_cm": w, "h_cm": h, "framing": row.get("framing")})
        kept.append(row)
    if len(works) < MIN_WORKS:
        return {"error": _NO_SIZES, "left_out": left_out}

    layouts = _layouts([(w["w_cm"], w["h_cm"]) for w in works], layout)
    try:
        result = visualize_group_now(user_id, room_image_url, works, layouts,
                                     on_step=_reporter(steps, len(works)))
    except RateLimitExceeded as e:
        return {"error": str(e)}  # code-written cap messages (check_daily_limits)
    except GroupUnavailable as e:
        logger.info("gallery wall unavailable: %s", e.reason)
        return {"error": _REASONS.get(e.reason, _FAILED)}
    except Exception:
        logger.warning("gallery wall failed")
        return {"error": _FAILED}

    variants = result["variants"]
    titles = [r.get("title") or "" for r in kept]
    if not CHAT_BLOCKS_ENABLED:
        return {"generation_id": result["generation_id"],
                "preview_url": variants[0]["preview_url"],
                "label": result["label"], "works": titles}
    first_scale = variants[0].get("scale") or {}
    return {"generation_id": result["generation_id"], "variants": variants,
            "layouts": [v["layout"] for v in variants],
            "items": [to_card(r) for r in kept], "left_out": left_out,
            "label": result["label"], "remaining_today": result["remaining_today"],
            "source": result["source"], "room_image_url": room_image_url,
            "fit": first_scale.get("fit", "") if isinstance(first_scale, dict) else ""}


def tools() -> list:
    # Like every block feature, the gallery wall also needs CHAT_BLOCKS_ENABLED: without it
    # the model would get a paid tool with no prompt rules and no card to show.
    return [hang_gallery_wall] if (CHAT_BLOCKS_ENABLED and wall_config.CHAT_GALLERY_WALL_ENABLED) else []
