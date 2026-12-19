"""draft_commission: a pre-filled brief asking a catalogue work's artist for a variation
("bigger and bluer"). The shopper edits and sends it from the card; nothing is sent here.

Flag-gated (CHAT_BLOCKS_ENABLED and CHAT_COMMISSION_ENABLED) and discovered by
tools/_extra.py. The block is built by app/agent/commission.py.
"""
import re

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app import config as app_config
from app.agent import commission as cm
from app.agent.blocks import _URLISH, plain_text
from app.agent.tools._identity import signed_in_user_id
from app.services.backend_client import (BackendUnavailable, artist_name, artist_photo,
                                         products_by_ids)
from app.services.image_service import positive_cm

STEP_LABELS = {"draft_commission": "Drafting a brief for the artist"}

SIGN_IN_REQUIRED = {
    "error": "sign_in_required",
    "message": (
        "Commission briefs are only available to signed-in customers. Invite the customer "
        "to sign in (Login, top right of the page) and then ask again."
    ),
}

MAX_NOTE = 300
_DEFAULT_SIZES = ((40, 50), (60, 80), (90, 120))
_SCALES = {"bigger": (1.0, 1.5, 2.0), "smaller": (0.5, 0.75, 1.0), "same": (0.75, 1.0, 1.5)}
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_MONEY_OR_TIME = re.compile(
    r"[$€£]|\b(?:price[sd]?|pricing|costs?|costing|pay|pays|paid|paying|payment|"
    r"deadlines?)\b", re.IGNORECASE)


def _round5(value: float) -> int:
    return max(cm.MIN_CM, min(cm.MAX_CM, int(value / 5 + 0.5) * 5))


def _round50(value: float) -> int:
    return max(50, int(value / 50 + 0.5) * 50)


def _dedupe(sizes: list, index: int) -> tuple[list, int]:
    out, chosen = [], sizes[index]
    for s in sizes:
        if s not in out:
            out.append(s)
    return out, out.index(chosen)


def _sizes(width: float | None, height: float | None, size: str,
           width_cm: float) -> tuple[list[dict], int]:
    """1-3 sizes and the selected index. With the work's real size: scaled from it
    ("bigger" 1x/1.5x/2x, "smaller" 0.5x/0.75x/1x, else 0.75x/1x/1.5x), the middle one
    selected. Without: 40x50, 60x80, 90x120. A `width_cm` replaces the size nearest in
    width (same proportions) and is selected. Rounded to 5 cm, clamped to 10-400."""
    if width and height:
        scales = _SCALES.get((size or "").strip().lower(), _SCALES["same"])
        pairs = [(_round5(width * k), _round5(height * k)) for k in scales]
        ratio = height / width
    else:
        pairs = list(_DEFAULT_SIZES)
        ratio = _DEFAULT_SIZES[1][1] / _DEFAULT_SIZES[1][0]
    index = 1
    if isinstance(width_cm, (int, float)) and width_cm > 0:
        index = min(range(len(pairs)), key=lambda i: abs(pairs[i][0] - width_cm))
        pairs[index] = (_round5(width_cm), _round5(width_cm * ratio))
    pairs, index = _dedupe(pairs, index)
    return [{"width_cm": w, "height_cm": h} for w, h in pairs], index


def _budgets(price: float | None, area_ratio: float) -> tuple[list[dict], int]:
    """"Up to a", "a to b", "Open", the middle one selected; a = price x area ratio,
    rounded to 50. Without a price, only "Open"."""
    if not price:
        return [{"min": None, "max": None}], 0
    a = _round50(price * area_ratio)
    b = max(_round50(price * area_ratio * 1.5), a + 50)
    return [{"min": None, "max": a}, {"min": a, "max": b}, {"min": None, "max": None}], 1


def _clean_note(text: str) -> str:
    """The shopper's wishes as plain text: no markdown, no URLs, no sentence about money
    or deadlines (the artist proposes those). At most 300 characters, cut at a word."""
    text = plain_text(text if isinstance(text, str) else "")
    words = [w for w in text.split() if not _URLISH.search(w)]
    sentences = _SENTENCE.split(" ".join(words))
    text = " ".join(s for s in sentences if s and not _MONEY_OR_TIME.search(s)).strip()
    if len(text) > MAX_NOTE:
        cut = text[:MAX_NOTE + 1]
        text = cut[:cut.rfind(" ")] if " " in cut else text[:MAX_NOTE]
    return text.strip()


def _artist(seller) -> dict:
    profile = seller.get("sellerProfile") if isinstance(seller, dict) else None
    named = isinstance(profile, dict) and isinstance(profile.get("displayName"), str) \
        and profile["displayName"].strip()
    name = artist_name(seller)
    return {"name": name if named else name.replace("_", " ").strip(),
            "photo_url": artist_photo(seller)}


@tool
def draft_commission(artwork_id: str, config: RunnableConfig, width_cm: float = 0,
                     size: str = "same", colour: str = "", note: str = "") -> dict:
    """Draft a commission brief: the customer wants a catalogue work changed by its artist
    ("I love this, but bigger and bluer?", "could the artist paint this smaller?", "one like
    this in warmer tones?"). Only call it when you know which work they mean (its id from a
    tool result, a [Shown as cards] note or the work they are viewing); otherwise ask one
    short question first.
    Arguments: size is "bigger", "smaller" or "same"; width_cm only when they gave a width
    in centimetres; colour is one of warmer, cooler, bluer, greener, brighter, softer,
    darker, lighter, or empty; note is their wishes in their own words, with no prices or
    dates.
    The customer sees an editable brief and sends it themselves: you never send it, order it
    or take payment. Never state a price or a timeline. After it succeeds, say one short
    sentence. If it returns sign_in_required, ask the customer to sign in.
    """
    if not signed_in_user_id(config):
        return dict(SIGN_IN_REQUIRED)
    try:
        rows = products_by_ids([artwork_id])
    except BackendUnavailable:
        return {"error": "The catalogue is not available right now. Try again in a moment."}
    row = next((r for r in rows or [] if isinstance(r, dict) and r.get("id") == artwork_id),
               None)
    if not row:
        return {"error": f"Artwork {artwork_id} was not found or is no longer available."}

    width, height = positive_cm(row.get("widthCm")), positive_cm(row.get("heightCm"))
    sizes, size_index = _sizes(width, height, size, width_cm)
    chosen = sizes[size_index]
    ratio = (chosen["width_cm"] * chosen["height_cm"]) / (width * height) \
        if width and height else 1.0
    budgets, budget_index = _budgets(positive_cm(row.get("price")), ratio)
    picked = (colour or "").strip().lower()
    colour = picked if picked in cm.COLOURS else ""
    artist = _artist(row.get("seller"))
    images = row.get("images") or []
    brief = {
        "artwork": {"id": artwork_id, "title": row.get("title") or "",
                    "image_url": images[0] if images and isinstance(images[0], str) else "",
                    "price": str(row.get("price") or ""),
                    "currency": row.get("currency") or "USD"},
        "artist": artist,
        "sizes": sizes,
        "size_index": size_index,
        "colour": colour,
        "colour_index": 1 if colour else 0,
        "budgets": budgets,
        "budget_index": budget_index,
        "note": _clean_note(note),
    }
    return {"commission": brief,
            "note": (f"The customer now sees an editable brief for {artist['name']}. Say one "
                     "short sentence. Never state a price or a timeline.")}


def tools() -> list:
    """The tool, only when blocks and commission briefs are both on."""
    if app_config.CHAT_BLOCKS_ENABLED and cm.CHAT_COMMISSION_ENABLED:
        return [draft_commission]
    return []
