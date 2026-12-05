"""artwork palette for colour match (taste-colour)

Revision ID: a05c3f9e1b27
Revises: a04d7b3e9c52
Create Date: 2026-12-05

* `artwork_embeddings.palette`: the main colours of the work's first image,
  `[{"hex": "#rrggbb", "share": 0.0-1.0}]` (app/services/palette.py). `[]` for a
  work with no readable image. Filled by the indexer (CHAT_COLOUR_MATCH_ENABLED)
  and scripts/backfill_palettes.py.
* `artwork_embeddings.palette_hash`: the `content_hash` the palette was built
  from, so a changed image is read again.

Additive and nullable: older code never reads these columns. Run the backfill
after upgrading, before turning CHAT_COLOUR_MATCH_ENABLED on.
"""
from typing import Sequence, Union
from alembic import op


revision: str = 'a05c3f9e1b27'
down_revision: Union[str, Sequence[str], None] = 'a04d7b3e9c52'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Qualified with `agent.`, like a04: never alter a stray `public` copy.
    op.execute("""
        ALTER TABLE agent.artwork_embeddings
            ADD COLUMN IF NOT EXISTS palette JSONB,
            ADD COLUMN IF NOT EXISTS palette_hash CHAR(64)
    """)


def downgrade() -> None:
    # Derived data: the backfill rebuilds it.
    op.execute("""
        ALTER TABLE agent.artwork_embeddings
            DROP COLUMN IF EXISTS palette_hash,
            DROP COLUMN IF EXISTS palette
    """)
