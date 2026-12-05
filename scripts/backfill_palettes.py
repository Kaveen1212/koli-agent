"""
Fill the colour palette of every indexed work that has none yet (or a stale one), now.

Colour match (CHAT_COLOUR_MATCH_ENABLED) reads agent.artwork_embeddings.palette,
added by migration a05c3f9e1b27. The indexer fills a few per pass once the flag
is on; run this once after the migration to fill the rest. It only downloads
each work's first image: no Gemini call, nothing to pay. Safe to run again.

Usage: DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib uv run --frozen --no-sync python scripts/backfill_palettes.py
   or: docker exec koli-agent python scripts/backfill_palettes.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.database import engine
from app.services.colour_service import fill_palettes

BATCH = 100


def backfill(connect=engine.connect, batch: int = BATCH) -> dict:
    totals = {"checked": 0, "filled": 0, "empty": 0, "failed": 0}
    with connect() as conn:
        while True:
            stats = fill_palettes(conn, batch)
            for key in totals:
                totals[key] += stats.get(key, 0)
            # Done, or nothing could be written this round (backend down, all failing).
            if stats["checked"] == 0 or stats["filled"] + stats["empty"] == 0:
                return totals


if __name__ == "__main__":
    print(backfill())
