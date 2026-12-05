import io
import json
import re
from PIL import Image
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY, IMAGE_MODEL, VISION_MODEL
from app.services.gemini_retry import with_retry
from app.services.net import fetch_image

client = genai.Client(api_key=GEMINI_API_KEY)


def _fetch(url: str) -> bytes:
    # The URL comes from a visitor or a tool argument: see net.fetch_image.
    return fetch_image(url).content


def _compress(image_bytes: bytes, max_size: int = 1024) -> bytes:
    img = Image.open(io.BytesIO(image_bytes))
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def analyze_room_image(image_url: str) -> dict:
    """Download a room photo and ask Gemini to describe it for art recommendations.
    Returns wall color, lighting, style, and what art would suit the space.
    """
    image_bytes = _compress(_fetch(image_url))

    response = with_retry(
        client.models.generate_content,
        model=VISION_MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            (
                "Analyze this room for art recommendations. Return exactly these four things: "
                "1. Wall color (e.g. warm white, light grey, deep navy). "
                "2. Lighting style (warm, cool, or natural). "
                "3. Room style (minimalist, modern, traditional, eclectic, industrial, etc). "
                "4. One sentence: what kind of art would complement this room."
            ),
        ],
    )
    return {"room_analysis": response.text}


_ROOM_PROMPT = (
    "Analyze this room for art recommendations. Return JSON with: "
    "palette: 3 to 5 colours seen in the room, the main wall colour first, each with a short "
    "plain name (at most 24 characters, e.g. warm white) and its hex code (#rrggbb); "
    "light: the lighting in a few words (warm, cool or natural); "
    "style: the room style in a few words (minimalist, modern, traditional, eclectic, ...); "
    "advice: one sentence on what kind of art would complement this room."
)
_STR = types.Schema(type="STRING")
_ROOM_SCHEMA = types.Schema(type="OBJECT", required=["palette", "light", "style", "advice"],
                            properties={
    "palette": types.Schema(type="ARRAY", min_items=3, max_items=5, items=types.Schema(
        type="OBJECT", required=["name", "hex"], properties={"name": _STR, "hex": _STR})),
    "light": _STR, "style": _STR, "advice": _STR,
})
_HEX = re.compile(r"#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})")


def _hex(value) -> str | None:
    """"#RRGGBB", "rrggbb" or "#rgb" as lowercase "#rrggbb"; None otherwise."""
    m = _HEX.fullmatch(value.strip()) if isinstance(value, str) else None
    if not m:
        return None
    h = m.group(1).lower()
    return "#" + (h if len(h) == 6 else "".join(c * 2 for c in h))


def _clip(value, limit: int) -> str:
    text = " ".join(value.split()) if isinstance(value, str) else ""
    if len(text) <= limit:
        return text
    return text[:limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:.") + "…"


def _room_fields(raw: str) -> dict | None:
    """The structured room analysis from Gemini's JSON, or None if it is not usable."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    palette = []
    for sw in data.get("palette") if isinstance(data.get("palette"), list) else []:
        hex_ = _hex(sw.get("hex")) if isinstance(sw, dict) else None
        name = _clip(sw.get("name"), 24) if hex_ else ""
        if name:
            palette.append({"name": name, "hex": hex_})
    advice = _clip(data.get("advice"), 200)
    if not palette or not advice:
        return None
    return {"palette": palette[:5], "light": _clip(data.get("light"), 40),
            "style": _clip(data.get("style"), 40), "advice": advice}


def room_analysis_text(fields: dict) -> str:
    """The `room_analysis` text the model reads, written from the structured fields."""
    colours = ", ".join(f'{s["name"]} ({s["hex"]})' for s in fields["palette"])
    return (f"1. Wall color: {fields['palette'][0]['name']}. "
            f"2. Lighting: {fields['light'] or 'not clear'}. "
            f"3. Room style: {fields['style'] or 'not clear'}. "
            f"4. {fields['advice']} Room palette: {colours}.")


def analyze_room_structured(image_url: str) -> dict:
    """Like analyze_room_image, but Gemini answers in JSON: palette (3-5 swatches,
    main wall colour first), light, style and advice, plus the `room_analysis` text.
    If the JSON is not usable, only `room_analysis` (Gemini's raw text) comes back.
    """
    image_bytes = _compress(_fetch(image_url))

    response = with_retry(
        client.models.generate_content,
        model=VISION_MODEL,
        contents=[types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"), _ROOM_PROMPT],
        config=types.GenerateContentConfig(response_mime_type="application/json",
                                           response_schema=_ROOM_SCHEMA),
    )
    fields = _room_fields(response.text)
    if fields is None:
        return {"room_analysis": response.text}
    return {"room_analysis": room_analysis_text(fields), **fields}


_NO_MURAL = ("never turn it into a mural, wallpaper or wall covering: "
             "the wall must stay visible all around it.")


def positive_cm(value) -> float | None:
    """A backend Decimal arrives as a string ("60.00"); None when absent or unusable."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v > 0 and v != float("inf") else None


def wall_prompt(placement_hint: str, width_cm: float | None = None,
                height_cm: float | None = None, framing: str | None = None) -> str:
    """The wall-preview prompt. With real dimensions it pins the artwork to its true size
    and proportions; without them it asks for a realistic single-artwork size.
    """
    w, h = positive_cm(width_cm), positive_cm(height_cm)
    if framing == "FRAMED":
        frame = ("It is framed: keep the frame visible as it appears in image 2, "
                 "or a slim simple frame if none shows.")
    else:  # UNFRAMED, FRAME_AVAILABLE or unknown: sold without a frame
        frame = "It is an unframed canvas: show the canvas edge and add no frame."
    if w is None or h is None:
        return (
            "Image 1 is a photo of a room. Image 2 is an artwork. Hang exactly this artwork, "
            f"as one single piece, {placement_hint} in image 1.\n"
            "Draw it at a realistic size for a single artwork in a home, judged against things "
            "in the room whose size is known, such as a bed, a door or a bedside table.\n"
            "Keep the proportions of image 2 exactly. Do not crop, stretch, extend, tile or "
            f"repaint it, and {_NO_MURAL}\n"
            f"{frame}\n"
            "Match the room's lighting and perspective. Keep everything else in the room unchanged."
        )
    shape = "portrait" if h > w else "landscape" if w > h else "square"
    return (
        f"Image 1 is a photo of a room. Image 2 is an artwork that is {w:g} cm wide and "
        f"{h:g} cm tall ({shape}). Hang exactly this artwork, as one single piece, "
        f"{placement_hint} in image 1.\n"
        f"Real-world scale matters most. Draw it at {w:g} x {h:g} cm, judged against things in "
        "the room whose size is known: a double or king bed is 140 to 200 cm wide, a door is "
        "about 200 cm tall, a bedside table about 50 cm tall and 50 cm wide, a ceiling about "
        f"250 to 280 cm high. For example, it should be about {w / 180:.0%} of the width of a "
        "king-size bed.\n"
        f"Keep its proportions exactly {w:g}:{h:g}. Do not crop, stretch, extend, tile or "
        f"repaint it, and {_NO_MURAL}\n"
        f"{frame}\n"
        "Match the room's lighting and perspective. Keep everything else in the room unchanged."
    )


def _decor_prompt(placement_hint: str) -> str:
    """The original prompt, still used for décor staging (gen_type "decor")."""
    return (
        f"Place the artwork from image 2 {placement_hint} in image 1. "
        "Match the room lighting and perspective. "
        "Do not change the artwork's colors or composition. "
        "Keep all other room contents unchanged."
    )


def generate_wall_visualization(
    room_image_url: str,
    artwork_image_url: str,
    placement_hint: str = "centered on the main wall",
    width_cm: float | None = None,
    height_cm: float | None = None,
    framing: str | None = None,
    gen_type: str = "wall",
) -> dict:
    """Download both images and ask Gemini to composite the artwork onto the wall.
    Returns the generated image bytes, mime type, and a preview label.
    """
    room_bytes    = _compress(_fetch(room_image_url))
    artwork_bytes = _compress(_fetch(artwork_image_url))

    response = with_retry(
        client.models.generate_content,
        model=IMAGE_MODEL,
        contents=[
            types.Part.from_bytes(data=room_bytes,    mime_type="image/jpeg"),
            types.Part.from_bytes(data=artwork_bytes, mime_type="image/jpeg"),
            (wall_prompt(placement_hint, width_cm, height_cm, framing)
             if gen_type == "wall" else _decor_prompt(placement_hint)),
        ],
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE", "TEXT"],
        ),
    )

    for part in response.candidates[0].content.parts:
        if part.inline_data:
            return {
                "image_bytes": part.inline_data.data,
                "mime_type":   part.inline_data.mime_type,
                "label":       "AI visualization preview — actual artwork may vary slightly.",
            }

    return {"error": "Gemini did not return an image."}
