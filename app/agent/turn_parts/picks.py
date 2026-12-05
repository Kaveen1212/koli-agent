"""Turn part for choices and compare (see turn_parts/__init__.py for the hooks).

`prompt_section` tells the model when to call ask_choices and compare_works; `after` turns
their results into the `choices` and `compare` blocks and reshapes the reply around them
(app/agent/picks.py). Each half runs only with its own flag on.
"""
from app.agent import picks as pick_flags
from app.agent.picks import apply_picks, pick_notes

CHOICES_SECTION = """## TAPPABLE CHOICES

When the request is too vague to search well (a gift, "something for my flat") and the
customer gave no style, subject, colour or budget, call ask_choices with the 2-3 topics that
would help most. Do not call it after a photo, or right after the customer has answered
choices: search with what they picked instead. After it, write one short sentence inviting
them to pick. Never list the options: the customer sees them.

---"""

COMPARE_SECTION = """## COMPARING WORKS

When the customer asks which of two or three specific pieces to choose ("A or B?",
"compare the first two"), call compare_works with their ids, taken from
[Shown as cards: ...], a search or the open work. The customer sees a side-by-side table of
the facts. Then give one or two sentences: which one you would pick for them and why.
Never write a table or repeat the prices and sizes.

---"""


def prompt_section() -> str:
    sections = [s for s, on in ((CHOICES_SECTION, pick_flags.CHAT_CHOICES_ENABLED),
                                (COMPARE_SECTION, pick_flags.CHAT_COMPARE_ENABLED)) if on]
    return "\n\n".join(sections)


def after(turn) -> None:
    if not (pick_flags.CHAT_CHOICES_ENABLED or pick_flags.CHAT_COMPARE_ENABLED):
        return
    picks = apply_picks(turn.results, turn.reply, turn.products, turn.chips, turn.earlier,
                        turn.has_image)
    turn.reply, turn.products, turn.chips = picks.reply, picks.products, picks.chips
    if picks.compare:
        turn.blocks["compare"] = picks.compare
    if picks.choices:
        turn.blocks["choices"] = picks.choices
    turn.notes.extend(pick_notes(picks))
