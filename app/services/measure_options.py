"""Options of the wall-measuring model call, and how several calls are combined.

The defaults reproduce the call exactly as it was before these knobs existed: the model's own
thinking, the photo as sent, no response schema, one call. scripts/bench_measure.py compares
other settings; nothing here switches a default by itself.
"""
import io
import logging
import statistics
from dataclasses import dataclass

from google.genai import types
from PIL import Image

from app.config import (MEASURE_ENSEMBLE, MEASURE_INPUT_PX, MEASURE_MEDIA_RESOLUTION,
                        MEASURE_MODEL, MEASURE_SCHEMA, MEASURE_THINKING)

logger = logging.getLogger(__name__)

MAX_ENSEMBLE = 5
SHORT_LABELS = "\nKeep every label to 3 words."
_FURNITURE_NAMES = ["sofa", "bed", "console", "sideboard", "dresser", "desk", "bench",
                    "fireplace", "table"]
_LEVELS = {"minimal": types.ThinkingLevel.MINIMAL, "low": types.ThinkingLevel.LOW,
           "medium": types.ThinkingLevel.MEDIUM, "high": types.ThinkingLevel.HIGH}
_RESOLUTIONS = {"low": types.MediaResolution.MEDIA_RESOLUTION_LOW,
                "medium": types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
                "high": types.MediaResolution.MEDIA_RESOLUTION_HIGH}


@dataclass(frozen=True)
class MeasureOptions:
    model: str
    thinking: str        # "", minimal|low|medium|high, or an integer budget
    input_px: int        # long edge of the photo the model sees
    media_resolution: str  # "", low|medium|high
    schema: bool
    ensemble: int        # parallel calls whose median is used, 1..MAX_ENSEMBLE


def current() -> MeasureOptions:
    """The options from the environment. Reads the module names at call time (tests patch them)."""
    return MeasureOptions(
        model=MEASURE_MODEL, thinking=MEASURE_THINKING, input_px=MEASURE_INPUT_PX,
        media_resolution=MEASURE_MEDIA_RESOLUTION, schema=MEASURE_SCHEMA,
        ensemble=max(1, min(MAX_ENSEMBLE, MEASURE_ENSEMBLE)))


def thinking_config(spec: str) -> types.ThinkingConfig | None:
    """A ThinkingConfig for "minimal|low|medium|high" or an integer budget (0 and -1 included);
    None for "" (the model's default). An unknown value logs one warning and means default."""
    spec = (spec or "").strip().lower()
    if not spec:
        return None
    if spec in _LEVELS:
        return types.ThinkingConfig(thinking_level=_LEVELS[spec])
    try:
        return types.ThinkingConfig(thinking_budget=int(spec))
    except ValueError:
        logger.warning("MEASURE_THINKING %r is not minimal|low|medium|high or an integer; "
                       "using the model's default", spec[:20])
        return None


def gen_config(opts: MeasureOptions, timeout_ms: int) -> types.GenerateContentConfig:
    kw = {}
    thinking = thinking_config(opts.thinking)
    if thinking is not None:
        kw["thinking_config"] = thinking
    res = (opts.media_resolution or "").strip().lower()
    if res in _RESOLUTIONS:
        kw["media_resolution"] = _RESOLUTIONS[res]
    elif res:
        logger.warning("MEASURE_MEDIA_RESOLUTION %r is not low|medium|high; ignored", res[:20])
    if opts.schema:
        kw["response_json_schema"] = MEASURE_JSON_SCHEMA
    return types.GenerateContentConfig(
        response_mime_type="application/json", temperature=0,
        http_options=types.HttpOptions(timeout=timeout_ms), **kw)


def model_jpeg(jpeg: bytes, input_px: int) -> bytes:
    """The photo as the model should see it: the same bytes when its long edge is at most
    input_px, else a LANCZOS downscale as JPEG (quality 85). Coordinates are 0-1000, so the
    answer does not depend on the size. Snapping still uses the full-size photo."""
    if not input_px or input_px <= 0:
        return jpeg
    with Image.open(io.BytesIO(jpeg)) as im:
        if max(im.size) <= input_px:
            return jpeg
        small = im.convert("RGB")
        small.thumbnail((input_px, input_px), Image.LANCZOS)
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=85)
    return buf.getvalue()


# ── response schema (mirrors measured_preview._PROMPT) ──────────────────────────────────

_COORD = {"type": "integer", "minimum": 0, "maximum": 1000}
_POINT = {"type": "array", "items": _COORD, "minItems": 2, "maxItems": 2}
_LABEL = {"type": "string", "maxLength": 24}

MEASURE_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "wall": {
            "type": "object",
            "properties": {"top_y": _COORD, "bottom_y": _COORD,
                           "left_x": _COORD, "right_x": _COORD},
            "required": ["top_y", "bottom_y", "left_x", "right_x"]},
        "horizontal_lines": {
            "type": "array", "maxItems": 4,
            "items": {"type": "object",
                      "properties": {"label": _LABEL, "a": _POINT, "b": _POINT},
                      "required": ["label", "a", "b"]}},
        "center_x": _COORD,
        "furniture_top_y": {"anyOf": [_COORD, {"type": "null"}]},
        # optional: the main piece of furniture under the art spot (wall-true-size reads it)
        "furniture": {"anyOf": [
            {"type": "null"},
            {"type": "object",
             "properties": {"name": {"type": "string", "enum": _FURNITURE_NAMES},
                            "left_x": _COORD, "right_x": _COORD},
             "required": ["name", "left_x", "right_x"]}]},
        "references": {
            "type": "array", "minItems": 2, "maxItems": 6,
            "items": {"type": "object",
                      "properties": {
                          "label": _LABEL,
                          "axis": {"type": "string", "enum": ["horizontal", "vertical"]},
                          "a": _POINT, "b": _POINT,
                          "real_cm": {"type": "number", "minimum": 0, "maximum": 1000},
                          "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
                      "required": ["label", "axis", "a", "b", "real_cm", "confidence"]}},
    },
    "required": ["wall", "horizontal_lines", "center_x", "furniture_top_y", "references"],
}


# ── combining several measurements ──────────────────────────────────────────────────────

def combine(ms) -> dict | None:
    """One measurement from several parsed ones (None entries are skipped). None when none is
    valid; the only valid one as it is. Otherwise the median of px_per_cm, center_x and each
    wall field; furniture_top_y is the median of the non-null values when more than half are
    non-null, else None. horizontal_lines (and furniture, when present) come from the member
    whose px_per_cm is nearest the median; image_size from the first."""
    ok = [m for m in ms if m is not None]
    if not ok:
        return None
    if len(ok) == 1:
        return ok[0]
    ppc = statistics.median(m["px_per_cm"] for m in ok)
    nearest = min(ok, key=lambda m: abs(m["px_per_cm"] - ppc))
    tops = [m["furniture_top_y"] for m in ok if m["furniture_top_y"] is not None]
    out = {
        "px_per_cm": ppc,
        "center_x": statistics.median(m["center_x"] for m in ok),
        "furniture_top_y": statistics.median(tops) if len(tops) * 2 > len(ok) else None,
        "wall": {k: statistics.median(m["wall"][k] for m in ok)
                 for k in ("top_y", "bottom_y", "left_x", "right_x")},
        "image_size": ok[0]["image_size"],
        "horizontal_lines": nearest.get("horizontal_lines", []),
    }
    if any("furniture" in m for m in ok):
        out["furniture"] = nearest.get("furniture")
    return out
