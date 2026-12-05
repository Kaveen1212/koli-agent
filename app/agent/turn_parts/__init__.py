"""Turn parts: optional per-feature hooks around one chat turn (blocks on only).

A part is a module in this package (a name not starting with "_"). Every hook is optional:

  ORDER_HINT = 50                                     # lower runs first; ties by name
  def before(context: dict, focus_note: str | None) -> dict | None
      # before the graph runs; may return {"note": str, "configurable": dict, "state": any}
  def after(turn: Turn) -> None
      # after the graph runs; may change turn.reply/products/chips, add turn.blocks[type],
      # turn.notes (saved to history) and turn.counts (logged in the turn line)
  def prompt_section() -> str
      # a prompt section, inserted before "## SUGGESTION CHIPS" (empty = none).
      # Called on every model call (system_prompt()), so it must be cheap and pure: no I/O.

The orchestrator calls these only when CHAT_BLOCKS_ENABLED is on. With no part modules
the turn, its blocks and its prompt are exactly what they were before this package.
A part never breaks a turn: anything it raises, except TurnCancelled, is logged by part
name (never the message) and that part is skipped for this hook. After each `after`, the
turn is checked (see _turn_ok); if the part raised or left it malformed, its changes are
undone. A part module that fails to import is logged by name and skipped for good.
"""
import functools
import importlib
import logging
import pkgutil
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from app.agent.steps import TurnCancelled

logger = logging.getLogger(__name__)

# The order blocks leave in. Every block type a part may set in Turn.blocks is listed here.
BLOCK_ORDER = ("room", "preview", "gallery", "taste_deck", "taste", "colour", "compare",
               "products", "page_action", "commission", "chips", "choices")


@dataclass
class Turn:
    """One finished graph run, as the parts' `after` hooks see and change it."""
    results: list                  # (tool name, parsed output) for this turn's tool calls
    reply: str                     # the cleaned reply text, before card/markdown cleanup
    products: dict | None          # the products block, or None
    chips: list                    # suggestion chips ({"label", "message"} dicts)
    earlier: list                  # history before this turn's user message
    has_image: bool
    focus_id: str | None
    context: dict = field(default_factory=dict)       # the request's extra fields
    own_images: set = field(default_factory=set)      # this chat's own upload URLs
    blocks: dict = field(default_factory=dict)        # block type -> block (room, preview, ...)
    notes: list = field(default_factory=list)         # extra notes saved with the reply
    counts: dict = field(default_factory=dict)        # extra counts for the turn log
    state: dict = field(default_factory=dict)         # part name -> its `before` state


def _part_name(module: ModuleType) -> str:
    return module.__name__.rsplit(".", 1)[-1]


def _in_order(modules) -> tuple:
    return tuple(sorted(modules, key=lambda m: (getattr(m, "ORDER_HINT", 50), _part_name(m))))


def _import(name: str) -> ModuleType | None:
    try:
        return importlib.import_module(f"{__name__}.{name}")
    except Exception:
        # Skipped, not retried: the result of _discover is cached, failure included.
        logger.warning("turn part %s failed to import", name)
        return None


@functools.lru_cache(maxsize=1)
def _discover() -> tuple:
    modules = (_import(info.name) for info in pkgutil.iter_modules(__path__)
               if not info.name.startswith("_"))
    return _in_order(m for m in modules if m is not None)


def _parts() -> tuple:
    """The part modules, in run order. Tests replace this."""
    return _discover()


def _call(module: ModuleType, hook: str, *args) -> Any:
    fn = getattr(module, hook, None)
    if fn is None:
        return None
    try:
        return fn(*args)
    except TurnCancelled:
        raise
    except Exception:
        logger.warning("turn part %s failed", _part_name(module))
        return None


def run_before(context: dict, focus_note: str | None) -> tuple[list, dict, dict]:
    """(notes, configurable, state) from every part's `before`."""
    notes, configurable, state = [], {}, {}
    for module in _parts():
        out = _call(module, "before", context, focus_note)
        if not isinstance(out, dict):
            continue
        if out.get("note"):
            notes.append(out["note"])
        if isinstance(out.get("configurable"), dict):
            configurable.update(out["configurable"])
        if "state" in out:
            state[_part_name(module)] = out["state"]
    return notes, configurable, state


_CORE_KEYS = ("products", "chips")       # these come from turn.products / turn.chips


def _snapshot(turn: Turn) -> dict:
    products = turn.products
    if isinstance(products, dict) and isinstance(products.get("items"), list):
        products = {**products, "items": list(products["items"])}
    return {"reply": turn.reply, "products": products,
            "chips": list(turn.chips) if isinstance(turn.chips, list) else turn.chips,
            "blocks": dict(turn.blocks), "notes": list(turn.notes),
            "counts": dict(turn.counts)}


def _restore(turn: Turn, snap: dict) -> None:
    for key, value in snap.items():
        setattr(turn, key, value)


def _turn_ok(turn: Turn) -> bool:
    """The shape the rest of the turn relies on (drop_card_list, plain_text, ordered_blocks,
    the turn log). A part that leaves anything else has its changes undone."""
    if not isinstance(turn.reply, str) or not turn.reply.strip():
        return False
    if turn.products is not None:
        if not isinstance(turn.products, dict):
            return False
        items = turn.products.get("items")
        if turn.products.get("type") != "products" or not isinstance(items, list) or not all(
                isinstance(i, dict) and isinstance(i.get("id"), str)
                and isinstance(i.get("title"), str) for i in items):
            return False
    if not isinstance(turn.chips, list):
        return False
    if not isinstance(turn.blocks, dict) or not isinstance(turn.notes, list):
        return False
    for kind, block in turn.blocks.items():
        if kind not in BLOCK_ORDER or kind in _CORE_KEYS:
            return False
        if block is not None and not (isinstance(block, dict) and block.get("type") == kind):
            return False
    if not all(isinstance(n, str) for n in turn.notes):
        return False
    return isinstance(turn.counts, dict) and all(
        isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
        for k, v in turn.counts.items())


def run_after(turn: Turn) -> None:
    """Each part's `after`, in order. A part that raises or leaves the turn malformed is
    logged by name and its changes are undone; the parts after it still run."""
    for module in _parts():
        if getattr(module, "after", None) is None:
            continue
        snap = _snapshot(turn)
        try:
            module.after(turn)
            ok = _turn_ok(turn)
        except TurnCancelled:
            raise
        except Exception:
            ok = False
        if not ok:
            logger.warning("turn part %s failed", _part_name(module))
            _restore(turn, snap)
    # A colour block only heads a card list, and a later part (compare, gallery wall,
    # commission) may have cleared the cards: then drop the block and its history note.
    if not turn.products and turn.blocks.pop("colour", None) is not None:
        turn.notes[:] = [n for n in turn.notes if not str(n).startswith("[Shown as colour match")]


def prompt_sections() -> list[str]:
    sections = []
    for module in _parts():
        section = _call(module, "prompt_section")
        if isinstance(section, str) and section.strip():
            sections.append(section)
    return sections


def ordered_blocks(turn: Turn) -> list:
    """The turn's blocks in BLOCK_ORDER. An unknown key in turn.blocks raises ValueError."""
    unknown = set(turn.blocks) - set(BLOCK_ORDER)
    if unknown:
        raise ValueError(f"unknown block type(s): {sorted(unknown)}")
    out = []
    for kind in BLOCK_ORDER:
        if kind == "products":
            block = turn.products
        elif kind == "chips":
            block = {"type": "chips", "items": turn.chips} if turn.chips else None
        else:
            block = turn.blocks.get(kind)
        if block:
            out.append(block)
    return out
