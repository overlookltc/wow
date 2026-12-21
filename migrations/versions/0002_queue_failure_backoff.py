"""Track consecutive generation failures in the publishing queue.

Revision ID: 0002_queue_failure_backoff
Revises: 0001_initial_schema
Create Date: 2026-12-21 12:00:00+00:00
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_queue_failure_backoff"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE publishing_queue
            ADD COLUMN consecutive_failures INTEGER NOT NULL DEFAULT 0
                CHECK (consecutive_failures >= 0),
            ADD COLUMN last_failed_at TIMESTAMPTZ,
            ADD COLUMN last_error TEXT
        """
    )


def downgrade() -> None:
    op.execute(
        """
        ALTER TABLE publishing_queue
            DROP COLUMN last_error,
            DROP COLUMN last_failed_at,
            DROP COLUMN consecutive_failures
        """
    )
