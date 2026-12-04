"""Reply blocks: product cards and suggestion chips sent next to the text reply.

Built in code from this turn's tool results, never from the model's text, so a
card can only show a product the backend returned. The backend sanitises the
blocks again before the browser sees them (chat-blocks.ts). Contract:
docs/INTERACTIVE_UI.md. Nothing here logs: block contents are customer-facing text.
"""
import json
import re
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, ToolMessage


class ProductItem(TypedDict):
    id: str
    title: str
    artist: str
    medium: str
    size: str
    price: str       # decimal string from the backend
    currency: str    # ISO 4217, default "USD"
    image_url: str   # "/uploads/..." or https URL, "" when none


class ProductsBlock(TypedDict):
    type: Literal["products"]
    items: list[ProductItem]


class Chip(TypedDict):
    label: str
    message: str


class ChipsBlock(TypedDict):
    type: Literal["chips"]
    items: list[Chip]


class AgentResponse(TypedDict):
    response: str
    blocks: list[ProductsBlock | ChipsBlock]


# Tools whose results are product cards (backend_client.to_card).
PRODUCT_TOOLS = frozenset({"search_art", "filter_by_category", "find_artwork_by_title"})
MAX_PRODUCTS = 5  # the prompt presents 3 to 5 options
MAX_CHIPS = 3
MAX_CHIP_CHARS = 40

# A line of its own, after any markdown or bullet symbols on that same line.
_CHIPS_LINE = re.compile(r"^(?:[^\w\n]|_)*chips\s*:(.*)$", re.IGNORECASE | re.MULTILINE)
# Or tacked onto the end of the last sentence ("... want more? CHIPS: a | b"):
# _text_of joins content parts with spaces, so the line break can be lost.
_CHIPS_TAIL = re.compile(r"[ \t*_]*\bCHIPS\s*:([^\n]*)\Z")
_CARDS_NOTE = re.compile(r"\[Shown as cards:[^\]]*\]")
_URLISH = re.compile(r"https?:|www\.|://|/uploads/", re.IGNORECASE)


def turn_tool_messages(messages: list, user_msg_id: str | None) -> list[tuple[str, object]]:
    """(tool name, parsed output) for this turn's successful tool calls, in order.

    This turn starts after the user message with `user_msg_id`; if it is not
    found, after the last HumanMessage. ToolNode stores dict and list outputs as
    JSON text; anything that does not parse is skipped.
    """
    start = None
    for i, m in enumerate(messages):
        if user_msg_id and getattr(m, "id", None) == user_msg_id:
            start = i + 1
    if start is None:
        start = next((i + 1 for i in range(len(messages) - 1, -1, -1)
                      if isinstance(messages[i], HumanMessage)), 0)
    out = []
    for m in messages[start:]:
        if not isinstance(m, ToolMessage) or m.status == "error":
            continue
        try:
            out.append((m.name, json.loads(m.content)))
        except (TypeError, ValueError):
            continue
    return out


def _s(value) -> str:
    return value if isinstance(value, str) else ("" if value is None else str(value))


def products_block(tool_results: list[tuple[str, object]]) -> ProductsBlock | None:
    """Cards from the product tools, latest call first (if the model searched again,
    its text describes the last results), items in each call's own order, first of
    each id kept, at most 5.
    """
    items: list[ProductItem] = []
    seen: set[str] = set()
    for name, output in reversed(tool_results):
        if name not in PRODUCT_TOOLS:
            continue
        for row in output if isinstance(output, list) else [output]:
            if not isinstance(row, dict) or "error" in row or "note" in row:
                continue
            pid = row.get("id")
            if not isinstance(pid, str) or not pid or pid in seen:
                continue
            seen.add(pid)
            items.append({
                "id": pid,
                "title": _s(row.get("title")),
                "artist": _s(row.get("artist")),
                "medium": _s(row.get("medium")),
                "size": _s(row.get("size")),
                "price": _s(row.get("price")),
                "currency": _s(row.get("currency")) or "USD",
                "image_url": _s(row.get("image_url")),
            })
            if len(items) == MAX_PRODUCTS:
                return {"type": "products", "items": items}
    return {"type": "products", "items": items} if items else None


def strip_cards_note(text: str) -> str:
    """Remove a `[Shown as cards: ...]` note the model echoed from history."""
    return re.sub(r"\n{3,}", "\n\n", _CARDS_NOTE.sub("", text or "")).strip()


def split_chips(text: str) -> tuple[str, list[Chip]]:
    """Strip the model's `CHIPS: a | b | c` line (and any echoed cards note) from
    the reply. Returns the remaining text and at most 3 chips: short, no URLs,
    label == message.
    """
    text = strip_cards_note(text)
    found = _CHIPS_LINE.findall(text)
    text = re.sub(r"\n{3,}", "\n\n", _CHIPS_LINE.sub("", text)).strip()
    tail = None if found else _CHIPS_TAIL.search(text)
    if tail:
        found, text = [tail.group(1)], text[:tail.start()].rstrip()
    chips: list[Chip] = []
    if found:
        for raw in found[-1].split("|"):
            label = " ".join(raw.split()).strip(" *_\"'`")
            if (not label or len(label) > MAX_CHIP_CHARS or _URLISH.search(label)
                    or any(c["label"] == label for c in chips)):
                continue
            chips.append({"label": label, "message": label})
            if len(chips) == MAX_CHIPS:
                break
    return text, chips


def cards_note(block: ProductsBlock) -> str:
    """One line saved with the assistant's reply in history, so "the second one"
    still means something on the next turn: `[Shown as cards: id "title"; ...]`.
    """
    def clean(title: str) -> str:
        title = " ".join(title.split())[:80]
        return title.replace('"', "'").replace("[", "(").replace("]", ")")
    shown = "; ".join(f'{i["id"]} "{clean(i["title"])}"' for i in block["items"])
    return f"[Shown as cards: {shown}]"
