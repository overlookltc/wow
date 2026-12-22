"""Give new projects English defaults for the season and the update schedule.

Revision ID: 0003_english_project_defaults
Revises: 0002_queue_failure_backoff
Create Date: 2026-12-21 20:00:00+00:00

Existing rows change only where a column still holds the old default; text that
someone entered is left alone. The downgrade restores the column defaults but not
the rows: a row that says "Season 1" may have been written that way by the app.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_english_project_defaults"
down_revision: Union[str, None] = "0002_queue_failure_backoff"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute(
        """
        ALTER TABLE projects
            ALTER COLUMN season SET DEFAULT 'Season 1',
            ALTER COLUMN update_schedule SET DEFAULT 'New chapters weekly'
        """
    )
    op.execute("UPDATE projects SET season = 'Season 1' WHERE season = '第一季'")
    op.execute("UPDATE projects SET update_schedule = 'New chapters weekly' WHERE update_schedule = '每周一更'")


def downgrade() -> None:
    op.execute(
        """
        ALTER TABLE projects
            ALTER COLUMN season SET DEFAULT '第一季',
            ALTER COLUMN update_schedule SET DEFAULT '每周一更'
        """
    )
