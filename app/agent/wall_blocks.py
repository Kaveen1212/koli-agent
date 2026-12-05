"""Reply blocks for true size and gallery walls (wall-true-size): the preview's `scale`
and the `gallery` block. Built in code from this turn's tool results, like blocks.py.
Contract: docs/INTERACTIVE_UI.md. Nothing here logs.
"""
import math
import re
from typing import Literal, NotRequired, TypedDict

from app.agent.blocks import ProductItem, _latest, _s, clean_title, products_block

LAYOUTS = frozenset({"row", "grid", "salon", "stack"})
BAR_CM = frozenset({10, 20, 50, 100})
MAX_SIZE_PX = 10_000
MAX_WORKS = 5
MAX_CM = 1000.0
MAX_FIT_CHARS = 120
MAX_VARIANTS = 3
MIN_ITEMS = 2
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


class GalleryVariant(TypedDict):
    layout: str                 # row | grid | salon | stack
    image_id: str               # uuid; the first variant's is the generation id
    preview_url: str
    scale: NotRequired[dict]    # as preview.scale


class GalleryBlock(TypedDict):
    type: Literal["gallery"]
    generation_id: str
    variants: list[GalleryVariant]   # 1-3, first = default
    items: list[ProductItem]         # 2-5
    before_url: str                  # the room photo, only if it is this chat's own upload
    remaining_today: int | None
    source: str


def _int(v, lo: int, hi: int) -> int | None:
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return v if lo <= v <= hi else None


def _cm(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) and 0 < v <= MAX_CM else None


def clean_scale(raw) -> dict | None:
    """A copy of a `scale` that keeps to the contract, or None:
    size [W, H] ints; 1-5 works, each a quad of 4 int points inside the image and its cm
    size; bar null or {cm: 10|20|50|100, px: int 1..W}; fit a string of at most 120."""
    if not isinstance(raw, dict):
        return None
    size = raw.get("size")
    if not isinstance(size, list) or len(size) != 2:
        return None
    W, H = _int(size[0], 1, MAX_SIZE_PX), _int(size[1], 1, MAX_SIZE_PX)
    if W is None or H is None:
        return None
    works = raw.get("works")
    if not isinstance(works, list) or not 1 <= len(works) <= MAX_WORKS:
        return None
    out_works = []
    for work in works:
        if not isinstance(work, dict):
            return None
        quad = work.get("quad")
        if not isinstance(quad, list) or len(quad) != 4:
            return None
        points = []
        for p in quad:
            if not isinstance(p, list) or len(p) != 2:
                return None
            x, y = _int(p[0], 0, W), _int(p[1], 0, H)
            if x is None or y is None:
                return None
            points.append([x, y])
        w, h = _cm(work.get("w_cm")), _cm(work.get("h_cm"))
        if w is None or h is None:
            return None
        out_works.append({"quad": points, "w_cm": w, "h_cm": h})
    bar = raw.get("bar")
    if bar is not None:
        if not isinstance(bar, dict) or _int(bar.get("cm"), 1, 100) not in BAR_CM:
            return None
        px = _int(bar.get("px"), 1, W)
        if px is None:
            return None
        bar = {"cm": bar["cm"], "px": px}
    fit = raw.get("fit", "")
    if not isinstance(fit, str) or len(fit) > MAX_FIT_CHARS:
        return None
    return {"size": [W, H], "works": out_works, "bar": bar, "fit": " ".join(fit.split())}


def gallery_block(results: list[tuple[str, object]],
                  own_images: set[str]) -> GalleryBlock | None:
    """The gallery wall from this turn's latest successful hang_gallery_wall, or None.
    Needs at least 1 usable variant (the first one's image_id is the generation id) and 2
    product items. `before_url` only for the chat's own uploads, as for the preview."""
    out = _latest(results, {"hang_gallery_wall"})
    if not out:
        return None
    gen_id = out.get("generation_id")
    if not isinstance(gen_id, str) or not _UUID.fullmatch(gen_id):
        return None
    variants: list[GalleryVariant] = []
    seen: set[str] = set()
    for raw in out.get("variants") if isinstance(out.get("variants"), list) else []:
        if not isinstance(raw, dict):
            continue
        layout, image_id, url = raw.get("layout"), raw.get("image_id"), raw.get("preview_url")
        if (layout not in LAYOUTS or layout in seen or not isinstance(image_id, str)
                or not _UUID.fullmatch(image_id) or not isinstance(url, str) or not url):
            continue
        seen.add(layout)
        variant: GalleryVariant = {"layout": layout, "image_id": image_id, "preview_url": url}
        scale = clean_scale(raw.get("scale"))
        if scale:
            variant["scale"] = scale
        variants.append(variant)
        if len(variants) == MAX_VARIANTS:
            break
    if not variants or variants[0]["image_id"] != gen_id:
        return None
    items = out.get("items")
    products = products_block([("search_art", items if isinstance(items, list) else [])])
    if not products or len(products["items"]) < MIN_ITEMS:
        return None
    room = out.get("room_image_url")
    left = out.get("remaining_today")
    return {"type": "gallery", "generation_id": gen_id, "variants": variants,
            "items": products["items"],
            "before_url": room if isinstance(room, str) and room in own_images else "",
            "remaining_today": left if isinstance(left, int) and not isinstance(left, bool)
            else None,
            "source": _s(out.get("source")) or "measured"}


def gallery_note(block: GalleryBlock) -> str:
    """`[Shown as gallery wall: <generation_id>; id "title"; ...]`, saved in history."""
    shown = "; ".join(f'{i["id"]} "{clean_title(i["title"])}"' for i in block["items"])
    return f"[Shown as gallery wall: {block['generation_id']}; {shown}]"


def without_ids(products: dict | None, ids) -> dict | None:
    """The products block without the given ids; None when nothing is left."""
    if not products:
        return products
    ids = set(ids)
    items = [i for i in products.get("items", []) if i.get("id") not in ids]
    return {**products, "items": items} if items else None
