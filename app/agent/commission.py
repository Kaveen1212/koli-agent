"""Commission briefs: the `commission` block, its history note, its fixed reply and its
prompt section.

The shopper asks for a catalogue work "but bigger and bluer"; draft_commission
(app/agent/tools/commission.py) returns a pre-filled brief, and the turn part
(app/agent/turn_parts/commission.py) turns it into the block below. The shopper edits and
sends the brief themselves (backend POST /v1/commissions); the agent never sends it.

Built in code from the tool result, never from the model's text. The backend sanitises the
block again (src/modules/chat/blocks/commission.ts). Contract: docs/INTERACTIVE_UI.md.
Nothing here logs: block contents are customer-facing text.
"""
from typing import Literal, TypedDict

from app.agent.blocks import clean_title
from app.config import env_flag

# Needs CHAT_BLOCKS_ENABLED too. The backend has its own flag of the same name.
CHAT_COMMISSION_ENABLED = env_flag("CHAT_COMMISSION_ENABLED")

COLOURS = ("warmer", "cooler", "bluer", "greener", "brighter", "softer", "darker", "lighter")
MIN_CM, MAX_CM = 10, 400
MAX_SIZES = 3
MAX_BUDGETS = 3
MAX_NOTE = 500
_MAX_TITLE = 120
_MAX_NAME = 80
_MAX_URL = 500
_MAX_PRICE = 20
_SAFE_URL = ("/uploads/", "https://")


class Artwork(TypedDict):
    id: str
    title: str
    image_url: str
    price: str      # decimal string from the backend, "" when none
    currency: str


class Artist(TypedDict):
    name: str
    photo_url: str  # "/uploads/..." or https, else ""


class Size(TypedDict):
    width_cm: int
    height_cm: int


class Budget(TypedDict):
    min: int | None
    max: int | None  # both None means "Open"


class CommissionBlock(TypedDict):
    type: Literal["commission"]
    artwork: Artwork
    artist: Artist
    sizes: list[Size]        # 1-3
    size_index: int
    colour: str              # "" or one of COLOURS
    colour_index: int        # 0 as painted, 1 a little, 2 much
    budgets: list[Budget]    # 1-3
    budget_index: int
    note: str                # <= 500


def _text(value, limit: int) -> str:
    return " ".join(value.split())[:limit] if isinstance(value, str) else ""


def _url(value) -> str:
    return value[:_MAX_URL] if isinstance(value, str) and value.startswith(_SAFE_URL) else ""


def _int(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _index(value, count: int) -> int:
    i = _int(value)
    return 0 if i is None else max(0, min(i, count - 1))


def _sizes(raw) -> list[Size]:
    out: list[Size] = []
    for s in raw if isinstance(raw, list) else []:
        if not isinstance(s, dict):
            continue
        w, h = _int(s.get("width_cm")), _int(s.get("height_cm"))
        if w is None or h is None or not (MIN_CM <= w <= MAX_CM and MIN_CM <= h <= MAX_CM):
            continue
        out.append({"width_cm": w, "height_cm": h})
    return out[:MAX_SIZES]


def _budgets(raw) -> list[Budget]:
    out: list[Budget] = []
    for b in raw if isinstance(raw, list) else []:
        if not isinstance(b, dict):
            continue
        lo, hi = b.get("min"), b.get("max")
        if (lo is not None and (_int(lo) is None or lo < 0)) or (
                hi is not None and (_int(hi) is None or hi < 0)):
            continue
        if lo is not None and hi is not None and lo > hi:
            continue
        out.append({"min": lo, "max": hi})
    return out[:MAX_BUDGETS] or [{"min": None, "max": None}]


def commission_block(tool_results: list[tuple[str, object]]) -> CommissionBlock | None:
    """The brief from this turn's latest successful draft_commission, checked field by
    field, or None when there is none or it is malformed."""
    out = next((o for name, o in reversed(tool_results)
                if name == "draft_commission" and isinstance(o, dict) and "error" not in o),
               None)
    brief = out.get("commission") if out else None
    if not isinstance(brief, dict):
        return None
    art, artist = brief.get("artwork"), brief.get("artist")
    if not isinstance(art, dict) or not isinstance(artist, dict):
        return None
    art_id, title, name = _text(art.get("id"), 40), _text(art.get("title"), _MAX_TITLE), \
        _text(artist.get("name"), _MAX_NAME)
    sizes = _sizes(brief.get("sizes"))
    if not art_id or not title or not name or not sizes:
        return None
    colour = brief.get("colour") if brief.get("colour") in COLOURS else ""
    budgets = _budgets(brief.get("budgets"))
    return {
        "type": "commission",
        "artwork": {"id": art_id, "title": title, "image_url": _url(art.get("image_url")),
                    "price": _text(art.get("price"), _MAX_PRICE),
                    "currency": _text(art.get("currency"), 3) or "USD"},
        "artist": {"name": name, "photo_url": _url(artist.get("photo_url"))},
        "sizes": sizes,
        "size_index": _index(brief.get("size_index"), len(sizes)),
        "colour": colour,
        "colour_index": _index(brief.get("colour_index"), 3) if colour else 0,
        "budgets": budgets,
        "budget_index": _index(brief.get("budget_index"), len(budgets)),
        "note": (brief.get("note") or "")[:MAX_NOTE] if isinstance(brief.get("note"), str)
        else "",
    }


def commission_note(block: CommissionBlock) -> str:
    """`[Shown as commission brief: <id> "<title>" for <name>]`, saved in history. It
    matches blocks._CARDS_NOTE, so an echoed note is stripped from a later reply."""
    return (f'[Shown as commission brief: {block["artwork"]["id"]} '
            f'"{clean_title(block["artwork"]["title"])}" for '
            f'{clean_title(block["artist"]["name"], _MAX_NAME)}]')


def commission_reply(block: CommissionBlock) -> str:
    """The fixed reply under the brief: flash-lite does not keep to the prompt's rules
    (no price, no timeline), so the text is set in code."""
    return (f"Here's a draft brief for {block['artist']['name']}. Change anything you like, "
            "then send it when you're ready.")


def without_base(products: dict | None, block: CommissionBlock) -> dict | None:
    """The products block without the brief's base work (the brief already shows it)."""
    if not products:
        return products
    base = block["artwork"]["id"]
    items = [i for i in products.get("items", []) if i.get("id") != base]
    return {**products, "items": items} if items else None


COMMISSION_PROMPT = """## COMMISSION BRIEFS

Use draft_commission when the customer wants a catalogue work changed by its artist:
"I love this, but bigger and bluer?", "could the artist paint this smaller?", "can I get one
like this in warmer tones?", "could the artist make one for me?".
- artwork_id: the id of the work they mean. When the shopper is viewing a work (the turn's
  [Viewing: ...] note) and says "this", "like this" or names no other work, use the viewed
  work, even if other works were shown as cards earlier. Use another work (from a tool
  result or a [Shown as cards: ...] note) only when the shopper names or clearly points to
  it, such as "the second one". If you do not know which work they mean, ask one short
  question instead of calling the tool.
- size: "bigger", "smaller" or "same". width_cm: only when they gave a width in centimetres.
- colour: one of warmer, cooler, bluer, greener, brighter, softer, darker, lighter; leave it
  empty when they asked for no colour change.
- note: what they want, briefly, in their own words. No prices, budgets or dates.
- The customer sees an editable brief and sends it to the artist themselves. You never send
  it, order it or take payment. Never state a price, a budget or a timeline: the artist
  replies with those.
- After it succeeds, say one short sentence. Do not describe the brief: they can see it.
- If it returns sign_in_required, ask the customer to sign in (Login, top right of the
  page) and then ask again."""
