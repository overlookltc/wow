"""Size the semantic index for the English embedding model (384 dimensions).

Revision ID: 0004_english_embeddings
Revises: 0003_english_project_defaults
Create Date: 2026-12-21 21:00:00+00:00

A vector from one model means nothing to another, so both directions empty the column. The
passages stay, and searches skip those without a vector until `ai-novel reindex --all` has
computed new ones from the published chapters.
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0004_english_embeddings"
down_revision: Union[str, None] = "0003_english_project_defaults"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _resize(dimensions: int) -> None:
    op.execute("DROP INDEX idx_l3_chunks_embedding_hnsw")
    op.execute(f"ALTER TABLE l3_chunks ALTER COLUMN embedding TYPE vector({dimensions}) USING NULL")
    op.execute(
        """
        CREATE INDEX idx_l3_chunks_embedding_hnsw
            ON l3_chunks USING hnsw (embedding vector_ip_ops)
            WITH (m = 16, ef_construction = 64)
        """
    )


def upgrade() -> None:
    _resize(384)


def downgrade() -> None:
    _resize(512)
