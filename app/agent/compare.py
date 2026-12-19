"""The `compare` block: two or three works side by side, as a ledger of catalogue facts.

Every value comes from the backend row (compare_works), never from the model's text. Pure
functions, no logging: the values are customer-facing text. Contract:
docs/INTERACTIVE_UI.md (`compare`).
"""
import re
from decimal import Decimal, InvalidOperation
from typing import Literal, TypedDict

from app.agent.blocks import ProductItem, clean_title

DASH = "\u2014"
MIN_ITEMS, MAX_ITEMS = 2, 3
MAX_VALUE = 80
COMPARE_TOOL = "compare_works"
FRAMING = {"FRAMED": "Framed", "UNFRAMED": "Unframed", "FRAME_AVAILABLE": "Frame available"}
_ROW_LABELS = (("price", "Price"), ("size", "Size"), ("shape", "Shape"),
               ("medium", "Medium"), ("framing", "Framing"))
_KEY = re.compile(r"[a-z][a-z0-9_]{0,23}")
_TIMES = re.compile(r"(\d)\s*[xX\u00d7]\s*(?=\d)")  # as the storefront's formatSize
# A markdown table row ("| a | b |", "a | b | c") or its separator ("|---|:--:|").
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


class CompareRow(TypedDict):
    key: str
    label: str
    values: list[str]


class CompareBlock(TypedDict):
    type: Literal["compare"]
    items: list[ProductItem]
    rows: list[CompareRow]


def _decimal(value) -> Decimal | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def format_price(price, currency) -> str:
    """"$1,200" or "$420.50" in USD (the storefront's shortMoney), "1,200 EUR" otherwise,
    and "—" for anything that is not a number."""
    amount = _decimal(price)
    if amount is None:
        return DASH
    cents = amount.quantize(Decimal("0.01"))
    text = f"{cents:,.0f}" if cents == cents.to_integral_value() else f"{cents:,.2f}"
    code = currency.strip().upper() if isinstance(currency, str) and currency.strip() else "USD"
    if code == "USD":
        return f"-${text[1:]}" if text.startswith("-") else f"${text}"
    return f"{text} {code}"


def _cm(value) -> str:
    return f"{value.normalize():f}"


def _dimensions(row: dict) -> tuple[Decimal, Decimal] | None:
    width, height = _decimal(row.get("widthCm")), _decimal(row.get("heightCm"))
    if width is None or height is None or width <= 0 or height <= 0:
        return None
    return width, height


def format_size(row: dict) -> str:
    """"60 × 50 cm" (width × height) from widthCm and heightCm; else the size text with
    its "x" turned into " × "; else "—"."""
    dims = _dimensions(row)
    if dims:
        return f"{_cm(dims[0])} \u00d7 {_cm(dims[1])} cm"
    size = row.get("size")
    if isinstance(size, str) and size.strip():
        return _TIMES.sub("\\1 \u00d7 ", " ".join(size.split()))
    return DASH


def shape_of(row: dict) -> str:
    dims = _dimensions(row)
    if not dims:
        return DASH
    ratio = dims[0] / dims[1]
    if ratio > Decimal("1.08"):
        return "Landscape"
    if ratio < Decimal("0.92"):
        return "Portrait"
    return "Square"


def _medium(row: dict) -> str:
    medium = row.get("medium")
    return medium if isinstance(medium, str) and medium.strip() else DASH


def _clip(value: str) -> str:
    return " ".join(value.split())[:MAX_VALUE] or DASH


def compare_rows(rows: list[dict]) -> list[CompareRow]:
    """Price, Size, Shape, Medium and Framing for each backend row, in that order. A row
    whose every value is "—" is left out."""
    values = {
        "price": [format_price(r.get("price"), r.get("currency")) for r in rows],
        "size": [format_size(r) for r in rows],
        "shape": [shape_of(r) for r in rows],
        "medium": [_medium(r) for r in rows],
        "framing": [FRAMING.get(r.get("framing"), DASH) for r in rows],
    }
    out: list[CompareRow] = []
    for key, label in _ROW_LABELS:
        clipped = [_clip(v) for v in values[key]]
        if any(v != DASH for v in clipped):
            out.append({"key": key, "label": label, "values": clipped})
    return out


def _s(value) -> str:
    return value if isinstance(value, str) else ("" if value is None else str(value))


def _latest_compare(results: list[tuple[str, object]]) -> dict | None:
    for name, output in reversed(results):
        if name == COMPARE_TOOL and isinstance(output, dict) and "error" not in output:
            return output
    return None


def compare_block(results: list[tuple[str, object]]) -> CompareBlock | None:
    """The comparison from this turn's latest successful compare_works, or None. Values
    line up with the items by position, so one bad item drops the whole block."""
    out = _latest_compare(results)
    if not out or not isinstance(out.get("items"), list) or not isinstance(out.get("rows"), list):
        return None
    raw_items = out["items"]
    if not MIN_ITEMS <= len(raw_items) <= MAX_ITEMS:
        return None
    items: list[ProductItem] = []
    for row in raw_items:
        if not isinstance(row, dict):
            return None
        pid, title = row.get("id"), row.get("title")
        if not isinstance(pid, str) or not pid or not isinstance(title, str) or not title:
            return None
        items.append({"id": pid, "title": title, "artist": _s(row.get("artist")),
                      "medium": _s(row.get("medium")), "size": _s(row.get("size")),
                      "price": _s(row.get("price")),
                      "currency": _s(row.get("currency")) or "USD",
                      "image_url": _s(row.get("image_url"))})
    if len({i["id"] for i in items}) != len(items):
        return None
    rows: list[CompareRow] = []
    for row in out["rows"]:
        if not isinstance(row, dict):
            continue
        key, label, values = row.get("key"), row.get("label"), row.get("values")
        if (not isinstance(key, str) or not _KEY.fullmatch(key) or not isinstance(label, str)
                or not label.strip() or not isinstance(values, list)
                or len(values) != len(items) or not all(isinstance(v, str) for v in values)):
            continue
        rows.append({"key": key, "label": label.strip()[:24],
                     "values": [_clip(v) for v in values]})
    if not rows:
        return None
    return {"type": "compare", "items": items, "rows": rows[:8]}


def compare_note(block: CompareBlock) -> str:
    """`[Shown as comparison: id "title"; ...]`, saved in history so "the first one"
    still resolves. blocks._CARDS_NOTE strips it when the model echoes it."""
    shown = "; ".join(f'{i["id"]} "{clean_title(i["title"])}"' for i in block["items"])
    return f"[Shown as comparison: {shown}]"


def _table_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if _TABLE_SEPARATOR.match(stripped) and "-" in stripped:
        return True
    return stripped.startswith("|") or stripped.endswith("|") or stripped.count("|") >= 2


def drop_table_lines(text: str) -> str:
    """Remove markdown table rows and separators: the compare block is the table."""
    kept = [line for line in (text or "").split("\n") if not _table_line(line)]
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return result or "Here they are side by side."
