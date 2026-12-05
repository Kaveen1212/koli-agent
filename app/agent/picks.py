"""Choices and compare: the flags, and how their blocks reshape a finished turn.

Both need CHAT_BLOCKS_ENABLED too. The turn part (turn_parts/picks.py) calls `apply_picks`;
the tools are in tools/picks.py. Pure, no logging.
"""
from typing import NamedTuple

from app.agent.blocks import drop_card_list
from app.agent.choices import asked_last_turn, choices_block, choices_note, invite_text
from app.agent.compare import compare_block, compare_note, drop_table_lines
from app.config import env_flag

# Each works only when CHAT_BLOCKS_ENABLED is also on.
CHAT_CHOICES_ENABLED = env_flag("CHAT_CHOICES_ENABLED")
CHAT_COMPARE_ENABLED = env_flag("CHAT_COMPARE_ENABLED")


class Picks(NamedTuple):
    reply: str
    products: dict | None
    chips: list
    compare: dict | None
    choices: dict | None


def apply_picks(results: list, reply: str, products: dict | None, chips: list,
                earlier: list, has_image: bool) -> Picks:
    """A compare block replaces the cards and any table in the text. A choices block
    shows only on a turn with no compare, no cards, no photo and no choices just before;
    it replaces the chips, and the text becomes a one-line invitation."""
    compare = compare_block(results)
    if compare:
        products = None
        reply = drop_table_lines(drop_card_list(reply, [i["title"] for i in compare["items"]]))
    choices = choices_block(results)
    if choices and (compare or products or has_image or asked_last_turn(earlier)):
        choices = None
    if choices:
        chips = []
        reply = invite_text(reply)
    return Picks(reply, products, chips, compare, choices)


def pick_notes(picks: Picks) -> list[str]:
    """The history notes for the blocks shown, so the next turn can refer to them."""
    return [n for n in (picks.compare and compare_note(picks.compare),
                        picks.choices and choices_note(picks.choices)) if n]
