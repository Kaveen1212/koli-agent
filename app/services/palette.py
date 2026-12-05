"""The colours an artwork image carries, and the colour maths around them (taste-colour).

Pure functions: no I/O, no logging. Pillow reads the image, numpy is not needed for so few
colours. `palette_of` gives the main colours of an image with their share of its area;
the colour service stores them per work (agent.artwork_embeddings.palette) and scores
works against a room swatch with `delta_e`. `colour_family` names a colour for the taste
traits ("Warm reds").
"""
import io
import math

from PIL import Image

_THUMB_PX = 160
_CROP = 0.08          # each side: frames, mounts and margins do not count
_QUANT_COLOURS = 8
_MERGE_DE = 8.0       # ΔE76 below this is "the same colour"
_MIN_SHARE = 0.04


def _channel(c: float) -> float:
    c /= 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _f(t: float) -> float:
    return t ** (1 / 3) if t > (6 / 29) ** 3 else t / (3 * (6 / 29) ** 2) + 4 / 29


def rgb_to_lab(rgb) -> tuple[float, float, float]:
    """sRGB (0-255) → linear → XYZ (D65) → CIE Lab."""
    r, g, b = (_channel(float(v)) for v in rgb)
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    fx, fy, fz = _f(x), _f(y), _f(z)
    return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)


def hex_to_rgb(hex_: str) -> tuple[int, int, int]:
    h = hex_.lstrip("#")
    if len(h) != 6:
        raise ValueError("expected #rrggbb")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def hex_to_lab(hex_: str) -> tuple[float, float, float]:
    return rgb_to_lab(hex_to_rgb(hex_))


def delta_e(lab1, lab2) -> float:
    """CIE76 colour difference: the plain distance in Lab."""
    return math.dist(lab1, lab2)


def _hex(rgb) -> str:
    return "#" + "".join(f"{int(v):02x}" for v in rgb)


def palette_of(data: bytes, k: int = 5) -> list[dict]:
    """The top `k` colours of an image as [{"hex": "#rrggbb", "share": 0.0-1.0}], largest
    first. Shares are of the image without its outer 8 % on each side, so they need not add
    up to 1 once small colours are dropped. ValueError when the bytes are not an image."""
    try:
        img = Image.open(io.BytesIO(data))
        img.draft("RGB", (_THUMB_PX * 2, _THUMB_PX * 2))
        img = img.convert("RGB")
        img.thumbnail((_THUMB_PX, _THUMB_PX))
    except Exception as exc:
        raise ValueError("not a readable image") from exc
    w, h = img.size
    dx, dy = round(w * _CROP), round(h * _CROP)
    if w - 2 * dx >= 1 and h - 2 * dy >= 1:
        img = img.crop((dx, dy, w - dx, h - dy))
    quant = img.quantize(colors=_QUANT_COLOURS, method=Image.Quantize.MEDIANCUT)
    flat = quant.getpalette() or []
    counts = quant.getcolors() or []
    total = sum(n for n, _ in counts) or 1
    colours = sorted(((n / total, tuple(flat[3 * i:3 * i + 3])) for n, i in counts),
                     key=lambda c: -c[0])
    merged: list[dict] = []   # the largest colour of each group stands for it
    for share, rgb in colours:
        lab = rgb_to_lab(rgb)
        for group in merged:
            if delta_e(group["lab"], lab) < _MERGE_DE:
                group["share"] += share
                break
        else:
            merged.append({"rgb": rgb, "lab": lab, "share": share})
    kept = sorted((g for g in merged if g["share"] >= _MIN_SHARE), key=lambda g: -g["share"])
    return [{"hex": _hex(g["rgb"]), "share": round(g["share"], 3)} for g in kept[:k]]


def colour_family(hex_: str) -> str:
    """A fixed, plain name for the family a colour belongs to (at most 24 characters)."""
    lightness, a, b = hex_to_lab(hex_)
    chroma = math.hypot(a, b)
    if lightness > 85 and chroma < 12:
        return "Soft neutrals"
    if lightness < 25:
        return "Deep darks"
    if chroma < 12:
        return "Greys and neutrals"
    hue = math.degrees(math.atan2(b, a)) % 360
    if hue < 45 or hue >= 355:
        return "Warm reds"
    if hue < 75:
        return "Earthy browns" if lightness < 55 else "Warm oranges"
    if hue < 110:
        return "Golden yellows"
    if hue < 190:
        return "Greens"
    if hue < 310:
        return "Cool blues"
    return "Purples and pinks"
