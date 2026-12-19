"""chat session title and generation (session reset, chat titles)

Revision ID: a06b8d2f4c19
Revises: a05c3f9e1b27
Create Date: 2026-12-19

* `chat_sessions.title`: a short AI title for the chat (app/agent/titles.py). NULL until
  one is made; the first one saved is kept. TEXT, not VARCHAR: a length error at save
  would fail the turn.
* `chat_sessions.generation`: bumped by every reset (orchestrator.reset_session). A turn
  saves only while the generation it loaded is still current, so a reply that finishes
  after a reset never writes the old history back.

Additive: older code never reads these columns. Apply before deploying the code that
reads them (it selects both on every turn).
"""
from typing import Sequence, Union
from alembic import op


revision: str = 'a06b8d2f4c19'
down_revision: Union[str, Sequence[str], None] = 'a05c3f9e1b27'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Qualified with `agent.`, like a04 and a05: never alter a stray `public` copy.
    op.execute("""
        ALTER TABLE agent.chat_sessions
            ADD COLUMN IF NOT EXISTS title TEXT,
            ADD COLUMN IF NOT EXISTS generation INTEGER NOT NULL DEFAULT 0
    """)


def downgrade() -> None:
    op.execute("""
        ALTER TABLE agent.chat_sessions
            DROP COLUMN IF EXISTS generation,
            DROP COLUMN IF EXISTS title
    """)
