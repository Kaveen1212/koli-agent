"""Turn part for taste picks and colour match (taste-colour; logic in app/agent/moments.py).

before: a taste or colour moment looks its works up and gives the model a note.
after:  a moment's cards replace whatever the model searched, and its taste/colour block
        joins them; otherwise a taste_deck tool call becomes the deck (and drops the chips).
        The room card is marked matchable when colour match is ready.
"""
from app.agent import moments


def prompt_section() -> str:
    return moments.TASTE_SECTION if moments.taste_on() else ""


def before(context: dict, focus_note: str | None) -> dict | None:
    picked = moments.run(context)  # reads its "taste" and "colour" keys
    if not picked:
        return None
    return {"note": picked["note"], "state": picked}


def after(turn) -> None:
    picked = turn.state.get("moments")
    deck = None
    if picked:
        if picked["results"]:
            turn.products = moments.picks_block(picked["results"], exclude_id=turn.focus_id)
        for block in picked["blocks"]:
            # A colour block only heads a card list: none left, no colour block.
            if block["type"] == "colour" and not turn.products:
                continue
            turn.blocks[block["type"]] = block
    else:
        deck = moments.deck_block(turn.results)
        if deck:
            turn.blocks["taste_deck"] = deck
    room = turn.blocks.get("room")
    if room:
        turn.blocks["room"] = moments.matchable(room)
    if deck:
        turn.chips = []
    turn.notes.extend(n for n in (deck and moments.deck_note(deck),
                                  picked and picked.get("history")) if n)
