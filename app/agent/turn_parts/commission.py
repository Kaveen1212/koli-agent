"""Turn part: the commission brief (app/agent/commission.py).

Runs last (ORDER_HINT 90), so its fixed reply wins over any other part's text: flash-lite
does not keep to the prompt's "never state a price or timeline", so the reply under a
brief is set in code, and the chips go (the brief is the next step).
"""
from app.agent import commission as cm

ORDER_HINT = 90


def prompt_section() -> str:
    return cm.COMMISSION_PROMPT if cm.CHAT_COMMISSION_ENABLED else ""


def after(turn) -> None:
    if not cm.CHAT_COMMISSION_ENABLED:
        return
    block = cm.commission_block(turn.results)
    if not block:
        return
    turn.blocks["commission"] = block
    turn.products = cm.without_base(turn.products, block)
    turn.reply = cm.commission_reply(block)
    turn.chips = []
    turn.notes.append(cm.commission_note(block))
    turn.counts["commission"] = 1
