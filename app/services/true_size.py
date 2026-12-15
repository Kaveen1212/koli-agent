"""True-size facts for a measured wall preview: where each work sits, a scale bar and a
plain fit line ("Covers 65% of the sofa: close to the two-thirds rule").

Pure code, no I/O. Everything comes from the measurement and the quads code already
computed for the render, so the marks line up with the pasted works. Any failure gives
None and the preview simply shows no marks.

Shape (the preview block's `scale`, docs/INTERACTIVE_UI.md):
  {"size": [W, H],
   "works": [{"quad": [[x, y] x4 TL, TR, BR, BL], "w_cm": 60.0, "h_cm": 50.0}],   # 1-5
   "bar": {"cm": 50, "px": 123} | None,
   "fit": "..." (<= 120 characters, or "")}
Points are integer pixels of the saved image.
"""
import logging
import math

from app.services.measured_preview import perspective_coeffs

logger = logging.getLogger(__name__)

MAX_WORKS = 5
BAR_CM = (100, 50, 20, 10)       # the first whose length is 5-30 % of the image width
BAR_MIN_FRACTION, BAR_MAX_FRACTION = 0.05, 0.30
FIT_MIN_CM, FIT_MAX_CM = 40.0, 400.0   # a furniture width outside this is not trusted
MAX_FIT_CHARS = 120

_FIT_LOW = "Covers {p}% of the {name}: a larger work or a pair would fill it better"
_FIT_GOOD = "Covers {p}% of the {name}: close to the two-thirds rule"
_FIT_BOLD = "Covers {p}% of the {name}: bold, it will own the wall"
_FIT_WIDER = "Wider than the {name}"
_GROUP = "The set spans {w:g} × {h:g} cm"


def _apply(c, x: float, y: float) -> tuple[float, float]:
    """A PIL PERSPECTIVE coefficient set applied to one point."""
    d = c[6] * x + c[7] * y + 1
    if abs(d) < 1e-12:
        raise ArithmeticError("point at infinity")
    return (c[0] * x + c[1] * y + c[2]) / d, (c[3] * x + c[4] * y + c[5]) / d


def _corners(w: float, h: float) -> list[tuple[float, float]]:
    return [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]


def _bar(cm2px, w: float, h: float, W: int) -> dict | None:
    for cm in BAR_CM:
        a = _apply(cm2px, w / 2 - cm / 2, h)
        b = _apply(cm2px, w / 2 + cm / 2, h)
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        if BAR_MIN_FRACTION * W <= length <= BAR_MAX_FRACTION * W:
            return {"cm": cm, "px": int(round(length))}
    return None


def _fit(m: dict, px2cm, quad, w_ref: float, W: int, H: int) -> str:
    furniture = m.get("furniture")
    if not isinstance(furniture, dict):
        return ""
    name = furniture.get("name")
    left, right = furniture.get("left_x"), furniture.get("right_x")
    if not isinstance(name, str) or not name:
        return ""
    top = m.get("furniture_top_y")
    y = top * H / 1000 if isinstance(top, (int, float)) else (quad[2][1] + quad[3][1]) / 2
    xl, _ = _apply(px2cm, left * W / 1000, y)
    xr, _ = _apply(px2cm, right * W / 1000, y)
    width = abs(xr - xl)
    if not (math.isfinite(width) and FIT_MIN_CM <= width <= FIT_MAX_CM):
        return ""
    pct = int(5 * round(100 * w_ref / width / 5))
    if pct > 100:
        return _FIT_WIDER.format(name=name)
    if pct > 80:
        return _FIT_BOLD.format(p=pct, name=name)
    if pct >= 45:
        return _FIT_GOOD.format(p=pct, name=name)
    return _FIT_LOW.format(p=pct, name=name)


def _point(p, W: int, H: int) -> list[int]:
    x, y = float(p[0]), float(p[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("non-finite point")
    return [int(round(min(max(x, 0.0), W))), int(round(min(max(y, 0.0), H)))]


def scale_info(m: dict, works, size, group=None) -> dict | None:
    """The `scale` facts for works placed with measurement `m` on an image of `size`.

    works: [(quad, w_cm, h_cm)], quads as placed (TL, TR, BR, BL, in pixels), 1-5 of them.
    group: (quad, w_cm, h_cm) of the whole set for a gallery wall: the scale bar and the
    fit line then follow the set, and the fit line starts with its overall size.
    Returns None when anything is off; never raises.
    """
    try:
        W, H = int(size[0]), int(size[1])
        works = list(works)
        if W <= 0 or H <= 0 or not 1 <= len(works) <= MAX_WORKS:
            return None
        ref_quad, ref_w, ref_h = group or works[0]
        ref_w, ref_h = float(ref_w), float(ref_h)
        if not (ref_w > 0 and ref_h > 0):
            return None
        ref_quad = [(float(x), float(y)) for x, y in ref_quad]
        cm2px = perspective_coeffs(_corners(ref_w, ref_h), ref_quad)
        px2cm = perspective_coeffs(ref_quad, _corners(ref_w, ref_h))
        fit = _fit(m, px2cm, ref_quad, ref_w, W, H)
        if group is not None:
            fit = " · ".join(t for t in (_GROUP.format(w=round(ref_w, 1), h=round(ref_h, 1)),
                                         fit) if t)
        out_works = []
        for quad, w, h in works:
            w, h = float(w), float(h)
            if not (math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0) or len(quad) != 4:
                return None
            out_works.append({"quad": [_point(p, W, H) for p in quad],
                              "w_cm": round(w, 1), "h_cm": round(h, 1)})
        return {"size": [W, H], "works": out_works, "bar": _bar(cm2px, ref_w, ref_h, W),
                "fit": fit[:MAX_FIT_CHARS]}
    except Exception:
        logger.info("true size: no scale")
        return None
