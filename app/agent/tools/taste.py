"""taste_deck (taste-colour): pairs of contrasting works for a shopper who does not know
what they like. A feature tool module (see _extra.py): on only with CHAT_BLOCKS_ENABLED and
CHAT_TASTE_ENABLED. The pairs become the taste_deck block (app/agent/moments.py); the
shopper's picks come back next turn as the request's `taste` field.
"""
import logging

from langchain_core.tools import tool

from app.agent import moments
from app.agent.tools.artwork import _UNAVAILABLE
from app.services.taste_service import deck

logger = logging.getLogger(__name__)

STEP_LABELS = {"taste_deck": "Choosing works to show you"}

_NO_DECK = ("There are not enough works in the shop yet to compare. Ask the customer one "
            "short question about the colours or mood they like instead.")


@tool
def taste_deck() -> dict:
    """Show the customer pairs of contrasting works to tap the one they would hang, so you
    can learn their taste. Use when they do not know what they like, ask you to find or learn
    their taste, or say "surprise me". Not for a customer who already described what they
    want: search for that instead. Returns {"pairs", "note"}: the pairs are shown as cards
    by the app. Follow the note."""
    try:
        pairs = deck()
    except Exception:
        logger.exception("taste_deck failed")
        return {"error": _UNAVAILABLE}
    if not pairs:
        return {"pairs": [], "note": _NO_DECK}
    n = len(pairs)
    return {"pairs": pairs, "note": (
        f"The customer now sees {n} pairs of works. Say in one short sentence that {n} quick "
        "picks will show their taste. Do not name the works.")}


def tools() -> list:
    return [taste_deck] if moments.taste_on() else []
