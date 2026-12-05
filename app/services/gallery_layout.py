"""Gallery-wall arrangements: where 2-5 works go relative to each other, in cm.

Pure code. A layout keeps every work at its exact size, never overlaps two works and keeps
at least `gap` cm between them. Rects are (x, y, w, h) in cm, top-left origin, y down, in
the order the sizes were given; the group box starts at (0, 0) and is (gw, gh) cm.
"""
import math

from app.services import wall_config

LAYOUTS = ("row", "grid", "salon", "stack")
_FOR_N = {2: ["row", "stack"], 3: ["row", "salon"], 4: ["row", "grid", "salon"],
          5: ["grid", "salon", "row"]}

Rect = tuple[float, float, float, float]


def layouts_for(n: int) -> list[str]:
    """The arrangements worth showing for n works, best first. [] outside 2-5."""
    return list(_FOR_N.get(n, []))


def _row(sizes, gap: float) -> tuple[list[Rect], float, float]:
    gh = max(h for _, h in sizes)
    rects, x = [], 0.0
    for w, h in sizes:
        rects.append((x, (gh - h) / 2, w, h))
        x += w + gap
    return rects, x - gap, gh


def _stack(sizes, gap: float) -> tuple[list[Rect], float, float]:
    gw = max(w for w, _ in sizes)
    rects, y = [], 0.0
    for w, h in sizes:
        rects.append(((gw - w) / 2, y, w, h))
        y += h + gap
    return rects, gw, y - gap


def _grid(sizes, gap: float):
    n = len(sizes)
    if n not in (4, 5):
        return None
    split = 2 if n == 4 else 3
    rows = [list(range(split)), list(range(split, n))]
    laid = [_row([sizes[i] for i in idx], gap) for idx in rows]
    gw = max(rw for _, rw, _ in laid)
    out: dict[int, Rect] = {}
    y = 0.0
    for idx, (rects, rw, rh) in zip(rows, laid):
        dx = (gw - rw) / 2
        for i, (x, ry, w, h) in zip(idx, rects):
            out[i] = (x + dx, y + ry, w, h)
        y += rh + gap
    return [out[i] for i in range(n)], gw, y - gap


def _salon(sizes, gap: float):
    n = len(sizes)
    main = max(range(n), key=lambda i: (sizes[i][0] * sizes[i][1], -i))
    others = sorted((i for i in range(n) if i != main),
                    key=lambda i: (-sizes[i][0] * sizes[i][1], i))
    left, right = others[0::2], others[1::2]
    mw, mh = sizes[main]
    out: dict[int, Rect] = {main: (0.0, 0.0, mw, mh)}
    mid = mh / 2
    for column, side in ((left, -1), (right, 1)):
        if not column:
            continue
        rects, cw, ch = _stack([sizes[i] for i in column], gap)
        x0 = -gap - cw if side < 0 else mw + gap
        y0 = mid - ch / 2
        for i, (x, y, w, h) in zip(column, rects):
            out[i] = (x0 + x, y0 + y, w, h)
    xs = [r[0] for r in out.values()]
    ys = [r[1] for r in out.values()]
    ox, oy = min(xs), min(ys)
    rects = [(x - ox, y - oy, w, h) for x, y, w, h in (out[i] for i in range(n))]
    gw = max(x + w for x, _, w, _ in rects)
    gh = max(y + h for _, y, _, h in rects)
    return rects, gw, gh


def layout(sizes, name: str, gap: float | None = None):
    """(rects, gw, gh) for `sizes` [(w_cm, h_cm)] in arrangement `name`, or None when the
    arrangement does not apply (an unknown name, fewer than 2 or more than 5 works, a grid
    of other than 4 or 5) or a size is not positive."""
    gap = wall_config.GALLERY_GAP_CM if gap is None else gap
    sizes = [(float(w), float(h)) for w, h in sizes]
    if not 2 <= len(sizes) <= 5 or any(not (0 < w < math.inf and 0 < h < math.inf)
                                              for w, h in sizes):
        return None
    if name == "row":
        return _row(sizes, gap)
    if name == "stack":
        return _stack(sizes, gap)
    if name == "grid":
        return _grid(sizes, gap)
    if name == "salon":
        return _salon(sizes, gap)
    return None
