"""The `choices` block: a small picker of tappable options under the reply.

Generic on purpose: any tool listed in CHOICE_TOOLS that returns `{"choices": ...}` (built
with `build_choices`) has its picker drawn. ask_choices (tools/picks.py) is the first; the
commission track reuses `build_choices` and CHOICE_TOOLS. The rules match the backend's
sanitiser (koli-art-backend src/modules/chat/blocks/choices.ts). Pure, no logging.
"""
import re
from collections.abc import Callable
from typing import Literal, TypedDict

from langchain_core.messages import AIMessage

from app.agent.blocks import clean_title
from app.services.catalogue_facets import FIXED_BANDS, budget_bands

MAX_GROUPS = 4
MIN_OPTIONS, MAX_OPTIONS = 2, 8
MAX_LABEL = 40
MAX_OPTION = 40
MAX_SUBMIT = 24
MAX_INVITE = 200
_KEY = re.compile(r"[a-z][a-z0-9_]{0,23}")
_LIST_LINE = re.compile(r"^[ \t]*(?:[*\-•]|\d+[.)])[ \t]+")
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
CHOICES_NOTE_PREFIX = "[Shown as choices:"
INVITE_FALLBACK = "Tap a few choices and I'll narrow it down."

# Tools whose `{"choices": {...}}` output is drawn as a picker.
CHOICE_TOOLS: set[str] = {"ask_choices"}


class ChoiceGroup(TypedDict):
    key: str
    label: str
    multi: bool
    options: list[str]


class ChoicesBlock(TypedDict):
    type: Literal["choices"]
    groups: list[ChoiceGroup]
    submit_label: str


def _label(value, limit: int) -> str | None:
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    return text if 1 <= len(text) <= limit else None


def _group(raw) -> ChoiceGroup | None:
    if not isinstance(raw, dict):
        return None
    key, label, multi = raw.get("key"), _label(raw.get("label"), MAX_LABEL), raw.get("multi")
    if not isinstance(key, str) or not _KEY.fullmatch(key) or label is None:
        return None
    if not isinstance(multi, bool) or not isinstance(raw.get("options"), list):
        return None
    options: list[str] = []
    for value in raw["options"]:
        option = _label(value, MAX_OPTION)
        if option is not None and option not in options:
            options.append(option)
    if len(options) < MIN_OPTIONS:
        return None
    return {"key": key, "label": label, "multi": multi, "options": options[:MAX_OPTIONS]}


def clean_groups(raw) -> list[ChoiceGroup]:
    """The valid groups, at most 4: a key `^[a-z][a-z0-9_]{0,23}$` used once, a 1-40 char
    label, a real boolean `multi`, and 2-8 distinct options of 1-40 chars."""
    groups: list[ChoiceGroup] = []
    for item in raw if isinstance(raw, list) else []:
        group = _group(item)
        if group and all(g["key"] != group["key"] for g in groups):
            groups.append(group)
        if len(groups) == MAX_GROUPS:
            break
    return groups


def build_choices(groups, submit_label: str) -> dict | None:
    """`{"groups", "submit_label"}` for a tool to return under "choices", or None when no
    group survives or the submit label is not 1-24 chars."""
    cleaned = clean_groups(groups)
    label = _label(submit_label, MAX_SUBMIT)
    if not cleaned or label is None:
        return None
    return {"groups": cleaned, "submit_label": label}


def _fixed(key: str, label: str, multi: bool, options: list[str]) -> ChoiceGroup:
    return {"key": key, "label": label, "multi": multi, "options": options}


def _budget(facets: dict | None) -> ChoiceGroup:
    bands = budget_bands(facets.get("prices")) if facets else list(FIXED_BANDS)
    return _fixed("budget", "Budget", False, bands)


def _from_facets(key: str, label: str, multi: bool, field: str):
    def build(facets: dict | None) -> ChoiceGroup | None:
        values = (facets or {}).get(field) or []
        return _fixed(key, label, multi, list(values)) if len(values) >= 2 else None
    return build


TOPICS: dict[str, Callable[[dict | None], ChoiceGroup | None]] = {
    "budget": _budget,
    "size": lambda _f: _fixed("size", "Wall space", False, [
        "Small · under 60 cm", "Medium · 60–100 cm", "Large · over 100 cm"]),
    "style": lambda _f: _fixed("style", "Style", True, [
        "Abstract", "Botanical", "Landscape", "Figurative", "Minimal", "Bold colour"]),
    "category": _from_facets("category", "Kind of work", False, "categories"),
    "medium": _from_facets("medium", "Medium", True, "mediums"),
    "room": lambda _f: _fixed("room", "Room", False, [
        "Living room", "Bedroom", "Hallway", "Office", "Kitchen"]),
}
DEFAULT_TOPICS = ("budget", "size", "style")


def choices_block(results: list[tuple[str, object]]) -> ChoicesBlock | None:
    """The picker from this turn's latest CHOICE_TOOLS output that carries `choices`,
    checked again, or None."""
    for name, output in reversed(results):
        if name not in CHOICE_TOOLS or not isinstance(output, dict) or "error" in output:
            continue
        raw = output.get("choices")
        if not isinstance(raw, dict):
            continue
        built = build_choices(raw.get("groups"), raw.get("submit_label"))
        if built:
            return {"type": "choices", **built}
    return None


def choices_note(block: ChoicesBlock) -> str:
    """`[Shown as choices: Budget, Wall space, Style]`, saved in history."""
    labels = ", ".join(clean_title(g["label"], MAX_LABEL) for g in block["groups"])
    return f"{CHOICES_NOTE_PREFIX} {labels}]"


def _text(message) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, list):
        content = " ".join(p.get("text", "") for p in content
                           if isinstance(p, dict) and isinstance(p.get("text"), str))
    return content if isinstance(content, str) else ""


def asked_last_turn(earlier: list) -> bool:
    """True when the last finished assistant reply before this turn showed choices, so
    the shopper's message is most likely their answer."""
    for message in reversed(earlier or []):
        if isinstance(message, AIMessage) and not message.tool_calls:
            return CHOICES_NOTE_PREFIX in _text(message)
    return False


def invite_text(reply: str) -> str:
    """The reply cut to one short invitation: list lines dropped, the first paragraph
    kept, a trailing ":" made ".", at most 200 chars ending at a sentence end."""
    lines = [line for line in (reply or "").split("\n") if not _LIST_LINE.match(line)]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(lines)) if p.strip()]
    if not paragraphs:
        return INVITE_FALLBACK
    text = " ".join(paragraphs[0].split())
    if text.endswith(":"):
        text = text[:-1].rstrip() + "."
    if len(text) > MAX_INVITE:
        ends = [m.end() for m in _SENTENCE_END.finditer(text) if m.end() <= MAX_INVITE]
        if ends:
            text = text[:ends[-1]]
        else:
            cut = text[:MAX_INVITE - 1].rsplit(" ", 1)[0].rstrip(" ,;:")
            text = cut + "…"
    return text or INVITE_FALLBACK
