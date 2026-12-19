"""Reply blocks sent next to the text reply: room card, wall preview, product
cards and suggestion chips.

Built in code from this turn's tool results, never from the model's text, so a
card can only show a product the backend returned. The backend sanitises the
blocks again before the browser sees them (chat-blocks.ts). Contract:
docs/INTERACTIVE_UI.md. Nothing here logs: block contents are customer-facing text.
"""
import json
import re
from typing import Literal, NotRequired, TypedDict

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


class Swatch(TypedDict):
    name: str  # <= 24 chars
    hex: str   # "#rrggbb", lowercase


class RoomBlock(TypedDict):
    type: Literal["room"]
    palette: list[Swatch]  # 1-5 (Gemini is asked for 3-5), main wall colour first
    light: str             # <= 40 chars
    style: str             # <= 40 chars
    advice: str            # <= 200 chars


class PreviewBlock(TypedDict):
    type: Literal["preview"]
    generation_id: str
    preview_url: str
    before_url: str  # the room photo, only if it is this chat's own upload; else ""
    artwork_id: str
    remaining_today: int | None  # None when the per-user cap is off
    source: str                  # visualization_service.PreviewSource.name
    scale: NotRequired[dict]     # true-size marks (wall_blocks.clean_scale), measured only


class AgentResponse(TypedDict):
    response: str
    blocks: list[RoomBlock | PreviewBlock | ProductsBlock | ChipsBlock]
    title: str | None  # the chat's AI title (app/agent/titles.py); None when it has none


# Tools whose results are product cards (backend_client.to_card).
PRODUCT_TOOLS = frozenset({"search_art", "similar_to", "filter_by_category",
                           "find_artwork_by_title"})
MAX_PRODUCTS = 5  # the prompt presents 3 to 5 options
MAX_CHIPS = 3
MAX_CHIP_CHARS = 40
PREVIEW_TOOLS = frozenset({"visualize_on_wall", "stage_decor"})
_HEX = re.compile(r"#[0-9a-f]{6}")

# A line of its own, after any markdown or bullet symbols on that same line.
_CHIPS_LINE = re.compile(r"^(?:[^\w\n]|_)*chips\s*:(.*)$", re.IGNORECASE | re.MULTILINE)
# Or tacked onto the end of the last sentence ("... want more? CHIPS: a | b"):
# _text_of joins content parts with spaces, so the line break can be lost.
_CHIPS_TAIL = re.compile(r"[ \t*_]*\bCHIPS\s*:([^\n]*)\Z")
# Any history note: "[Shown as cards: ...]", "[Shown as wall preview: ...]" or
# "[Shown room: ...]" from this module, "[Viewing: ...]" from focus.py.
_CARDS_NOTE = re.compile(r"\[(?:Shown (?:as |room:)|Viewing:)[^\]]*\]")
# Slice-1 prompts asked for "PREVIEW: <url>"; with the preview block the URL must
# not reach the text. On a line of its own, or joined onto a sentence.
_PREVIEW_LINE = re.compile(r"^(?:[^\w\n]|_)*PREVIEW\s*:.*$\n?", re.MULTILINE)
_PREVIEW_INLINE = re.compile(r"[ \t*_]*\bPREVIEW\s*:\s*\S*")
_LINK = re.compile(r"\[([^\]\n]+)\]\([^)\s]*\)")
_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE)
_BULLET = re.compile(r"^([ \t]*)[*-][ \t]+", re.MULTILINE)
_BOLD = re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*")
_BOLD_US = re.compile(r"(?<!\w)__(?=\S)(.+?)(?<=\S)__(?!\w)")
_ITALIC = re.compile(r"(?<![\w*])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\w*])")
_ITALIC_US = re.compile(r"(?<!\w)_(?=[^\s_])([^_\n]+?)(?<=[^\s_])_(?!\w)")
_LIST_ITEM = re.compile(r"^[ \t]*(?:[*\-\u2022]|\d+[.)])[ \t]+(.*)$")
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


def products_block(tool_results: list[tuple[str, object]],
                   exclude_id: str | None = None) -> ProductsBlock | None:
    """Cards from the product tools, latest call first (if the model searched again,
    its text describes the last results), items in each call's own order, first of
    each id kept, at most 5. `exclude_id` is the work whose page is open: it never
    shows as a card, whatever the model asked for (flash-lite does not always follow
    the prompt).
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
            if not isinstance(pid, str) or not pid or pid in seen or pid == exclude_id:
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


def clean_title(value, limit: int = 80) -> str:
    """Seller text made safe for a note: one line, at most `limit` characters, no `"`,
    `[`, `]`, `<` or `>` (it must not close a quote, a `[...]` note or a tag).
    "" when `value` is not a string.
    """
    if not isinstance(value, str):
        return ""
    text = " ".join(value.split())[:limit]
    return (text.replace('"', "'").replace("[", "(").replace("]", ")")
            .replace("<", "(").replace(">", ")"))


def cards_note(block: ProductsBlock) -> str:
    """One line saved with the assistant's reply in history, so "the second one"
    still means something on the next turn: `[Shown as cards: id "title"; ...]`.
    """
    shown = "; ".join(f'{i["id"]} "{clean_title(i["title"])}"' for i in block["items"])
    return f"[Shown as cards: {shown}]"


def _latest(tool_results, names):
    """The latest successful result of one of `names`, as a dict, or None."""
    for name, output in reversed(tool_results):
        if name in names and isinstance(output, dict) and "error" not in output:
            return output
    return None


def _clip(text: str, limit: int) -> str:
    return " ".join(_s(text).split())[:limit]


def room_block(tool_results: list[tuple[str, object]]) -> RoomBlock | None:
    """The room card from this turn's latest analyze_room, or None when it has no
    usable palette and advice (Gemini's JSON did not parse, or the flag was off).
    """
    out = _latest(tool_results, {"analyze_room"})
    if not out or not isinstance(out.get("palette"), list):
        return None
    palette: list[Swatch] = []
    for sw in out["palette"]:
        if isinstance(sw, dict) and isinstance(sw.get("hex"), str) and _HEX.fullmatch(sw["hex"]):
            name = _clip(sw.get("name"), 24)
            if name:
                palette.append({"name": name, "hex": sw["hex"]})
    advice = _clip(out.get("advice"), 200)
    if not palette or not advice:
        return None
    return {"type": "room", "palette": palette[:5], "light": _clip(out.get("light"), 40),
            "style": _clip(out.get("style"), 40), "advice": advice}


def own_image_urls(messages: list) -> set[str]:
    """URLs of the image parts of the user's messages in this conversation. The
    backend puts them there (its own uploads), never the model.
    """
    urls = set()
    for m in messages:
        if isinstance(m, HumanMessage) and isinstance(m.content, list):
            for part in m.content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url")
                    if isinstance(url, str) and url and not url.startswith("data:"):
                        urls.add(url)
    return urls


def preview_block(tool_results: list[tuple[str, object]],
                  own_images: set[str]) -> PreviewBlock | None:
    """The wall preview from this turn's latest successful visualize_on_wall or
    stage_decor. `before_url` is the room photo only when it is one of the user's
    own uploads in this chat (`own_image_urls`): the model chose the tool argument.
    """
    out = _latest(tool_results, PREVIEW_TOOLS)
    if not out:
        return None
    gen_id, url, art = out.get("generation_id"), out.get("preview_url"), out.get("artwork_id")
    if not all(isinstance(v, str) and v for v in (gen_id, url, art)):
        return None
    room = out.get("room_image_url")
    left = out.get("remaining_today")
    block: PreviewBlock = {
        "type": "preview", "generation_id": gen_id, "preview_url": url,
        "before_url": room if isinstance(room, str) and room in own_images else "",
        "artwork_id": art,
        "remaining_today": left if isinstance(left, int) and not isinstance(left, bool)
        else None,
        "source": _s(out.get("source")) or "gemini"}
    from app.agent.wall_blocks import clean_scale  # it imports this module
    scale = clean_scale(out.get("scale"))
    if scale:
        block["scale"] = scale
    return block


def strip_preview_lines(text: str) -> str:
    """Remove `PREVIEW: <url>` from the reply: the preview block shows the image."""
    text = _PREVIEW_INLINE.sub("", _PREVIEW_LINE.sub("", text or ""))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def plain_text(text: str) -> str:
    """The chat bubble renders plain text, so drop markdown: emphasis markers that wrap
    words, `[label](url)` links (keeps the label) and heading marks; a leading `* ` or
    `- ` becomes `• `. A lone `*` (5 * 3) and snake_case words are left alone."""
    text = _HEADING.sub("", _LINK.sub(r"\1", text or ""))
    text = _BULLET.sub(lambda m: m.group(1) + "\u2022 ", text)
    for pattern in (_BOLD, _BOLD_US, _ITALIC, _ITALIC_US):
        text = pattern.sub(r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _norm(text: str) -> str:
    return plain_text(text).lower().strip(" \t\"'.,;:!?()[]*_-\u2014\u2022")


def drop_card_list(text: str, titles: list[str]) -> str:
    """Remove list items that name a card title: the cards already show them. Items
    naming no card stay. A paragraph left ending in `:` before the removed items ends
    in `.` instead. Returns the input unchanged if nothing would be left."""
    wanted = [t for t in (_norm(t) for t in titles) if t]
    if not wanted or not text:
        return text
    out: list[str] = []
    anchors: set[int] = set()  # lines just before a removed item
    for line in text.split("\n"):
        item = _LIST_ITEM.match(line)
        if item and any(t in _norm(item.group(1)) for t in wanted):
            prev = next((i for i in range(len(out) - 1, -1, -1) if out[i].strip()), None)
            if prev is not None:
                anchors.add(prev)
            continue
        out.append(line)
    # A colon only introduces a list; with the list gone it ends the sentence.
    for i in anchors:
        nxt = next((m for m in out[i + 1:] if m.strip()), "")
        if out[i].rstrip().endswith(":") and not _LIST_ITEM.match(nxt):
            out[i] = out[i].rstrip()[:-1] + "."
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return result or text


def room_note(block: RoomBlock) -> str:
    """`[Shown room: <palette names>; <light>; <style>]`, saved in history."""
    def clean(text: str) -> str:
        return text.replace("[", "(").replace("]", ")").replace(";", ",")
    names = ", ".join(clean(s["name"]) for s in block["palette"])
    return f"[Shown room: {names}; {clean(block['light'])}; {clean(block['style'])}]"


def preview_note(block: PreviewBlock) -> str:
    """`[Shown as wall preview: <generation_id>]`, saved in history."""
    return f"[Shown as wall preview: {block['generation_id']}]"
