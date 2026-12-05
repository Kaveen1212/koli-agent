"""ask_choices and compare_works: the tools behind the `choices` and `compare` blocks.

Feature module (tools/_extra.py): `tools()` binds them only when CHAT_BLOCKS_ENABLED and
their own flag (app/agent/picks.py) are on, so with the flags off the model sees exactly
the core tools.
"""
import logging
import re
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from app import config as app_config
from app.agent import picks as pick_flags
from app.agent.choices import DEFAULT_TOPICS, TOPICS, build_choices
from app.agent.compare import MAX_ITEMS, MIN_ITEMS, compare_rows
from app.agent.steps import ToolSteps, has_step_listener
from app.services import backend_client
from app.services.backend_client import BackendUnavailable, to_card
from app.services.catalogue_facets import catalogue_facets

logger = logging.getLogger(__name__)

_UNAVAILABLE = ("The catalogue is temporarily unavailable. Tell the customer and ask them to "
                "try again shortly.")
_ID = re.compile(r"[A-Za-z0-9_-]{1,40}")
_MAX_TOPICS = 3
SUBMIT_LABEL = "Show matches"

Topic = Literal["budget", "size", "style", "category", "medium", "room"]

# compare_works reports its own step row; ask_choices is instant and shows none.
SELF_REPORTING = {"compare_works"}


def _topics(raw) -> list[str]:
    out: list[str] = []
    for topic in raw if isinstance(raw, list) else []:
        if isinstance(topic, str) and topic in TOPICS and topic not in out:
            out.append(topic)
    return out[:_MAX_TOPICS]


def _groups(topics, facets) -> list:
    return [g for g in (TOPICS[t](facets) for t in topics) if g]


@tool
def ask_choices(topics: list[Topic]) -> dict:
    """Show the customer a few tappable choices to narrow a vague request.
    Use when the request is too vague to search well (a gift, "something for my flat")
    and they gave no style, subject, colour or budget. Pick 2-3 topics:
    budget, size (wall space), style, category (kind of work), medium, room.
    Do not use it after a photo, or right after the customer answered choices.
    Returns what the customer now sees; do not list the options yourself.
    """
    wanted = _topics(topics)
    facets = catalogue_facets() if {"budget", "category", "medium"} & set(wanted) else None
    groups = _groups(wanted, facets) or _groups(DEFAULT_TOPICS, facets)
    labels = ", ".join(g["label"] for g in groups)
    return {
        "choices": build_choices(groups, SUBMIT_LABEL),
        "note": (f"The customer now sees tappable choices for {labels}. Reply in one short "
                 "sentence inviting them to pick or describe what they want. Do not list "
                 "the options. Do not search yet."),
    }


def _ids(raw) -> list[str]:
    out: list[str] = []
    for value in raw if isinstance(raw, list) else []:
        pid = value.strip() if isinstance(value, str) else ""
        if _ID.fullmatch(pid) and pid not in out:
            out.append(pid)
    return out[:MAX_ITEMS]


@tool
def compare_works(artwork_ids: list[str], config: RunnableConfig) -> dict:
    """Set two or three specific works side by side: price, size, shape, medium, framing.
    Use when the customer asks which of 2-3 pieces to choose ("A or B?", "compare the
    first two"). Take the ids from [Shown as cards: ...], a search, or the open work.
    The customer sees the comparison table: never write one yourself.
    """
    ids = _ids(artwork_ids)
    if len(ids) < MIN_ITEMS:
        return {"error": "Pass two or three artwork ids from the cards shown or a search."}
    if has_step_listener(config):
        ToolSteps(config).show("Setting the works side by side")
    try:
        rows = [r for r in backend_client.products_by_ids(ids) if isinstance(r, dict)]
    except BackendUnavailable:
        return {"error": _UNAVAILABLE}
    if len(rows) < MIN_ITEMS:
        return {"error": ("Fewer than two of those works are still for sale. Tell the "
                          "customer so and offer to find similar works.")}
    return {
        "items": [to_card(r) for r in rows],
        "rows": compare_rows(rows),
        "note": ("The customer sees a side-by-side table of price, size, shape, medium and "
                 "framing. Do not repeat it or write a table: say in one or two sentences "
                 "which you would choose for them and why."),
    }


def pick_tools(choices: bool, compare: bool) -> list:
    """The tools to bind for these flags."""
    return [t for t, on in ((ask_choices, choices), (compare_works, compare)) if on]


def tools() -> list:
    blocks = app_config.CHAT_BLOCKS_ENABLED
    return pick_tools(blocks and pick_flags.CHAT_CHOICES_ENABLED,
                      blocks and pick_flags.CHAT_COMPARE_ENABLED)
