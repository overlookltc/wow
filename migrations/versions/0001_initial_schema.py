"""Initial PostgreSQL 16 + pgvector schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-21 00:00:00+00:00
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


_UPGRADE_SQL = """
-- ============================================================
-- 0. Extensions and common trigger functions
-- ============================================================
CREATE EXTENSION IF NOT EXISTS vector;

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ============================================================
-- 1. Global scheduler configuration
-- ============================================================
CREATE TABLE scheduler_config (
    id SMALLINT PRIMARY KEY DEFAULT 1 CHECK (id = 1),
    timezone TEXT NOT NULL DEFAULT 'America/Los_Angeles',
    cooldown_minutes DOUBLE PRECISION NOT NULL DEFAULT 5.0 CHECK (cooldown_minutes >= 0),
    lock_timeout_minutes DOUBLE PRECISION NOT NULL DEFAULT 30.0 CHECK (lock_timeout_minutes > 0),
    default_window_hours DOUBLE PRECISION NOT NULL DEFAULT 4.0 CHECK (default_window_hours > 0),
    extra JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_scheduler_config_updated_at
BEFORE UPDATE ON scheduler_config
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- ============================================================
-- 2. Projects
-- ============================================================
CREATE TABLE projects (
    project_id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('init', 'serializing', 'suspended', 'completed')),
    title TEXT NOT NULL,
    genre TEXT NOT NULL,
    synopsis TEXT NOT NULL DEFAULT '',
    tags TEXT[] NOT NULL DEFAULT '{}',
    season TEXT NOT NULL DEFAULT '第一季',
    update_schedule TEXT NOT NULL DEFAULT '每周一更',
    schedule JSONB NOT NULL DEFAULT '{
        "frequency_hours": 24,
        "preferred_time_window": null,
        "max_chapters_per_day": 1
    }'::jsonb,
    progress JSONB NOT NULL DEFAULT '{
        "current_chapter": 0,
        "total_published_words": 0
    }'::jsonb,
    quality_gate JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    confirmed_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_projects_status ON projects (status);

CREATE TRIGGER trg_projects_updated_at
BEFORE UPDATE ON projects
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- ============================================================
-- 3. Chapters
-- ============================================================
CREATE TABLE chapters (
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL CHECK (seq > 0),
    chapter_id TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    word_count INTEGER NOT NULL CHECK (word_count >= 0),
    status TEXT NOT NULL DEFAULT 'published' CHECK (status IN ('draft', 'published')),
    fallbacks TEXT[] NOT NULL DEFAULT '{}',
    published_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, seq),
    UNIQUE (project_id, chapter_id)
);

CREATE INDEX idx_chapters_project_published ON chapters (project_id, seq DESC)
    WHERE status = 'published';

-- ============================================================
-- 4. L2 global state memory
-- ============================================================
CREATE TABLE l2_documents (
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    module_name TEXT NOT NULL,
    ams_version TEXT NOT NULL DEFAULT '1.0',
    agent_id TEXT NOT NULL,
    module_type TEXT NOT NULL DEFAULT 'L2_GLOBAL_STATE',
    updated_by TEXT NOT NULL,
    data_freshness TEXT NOT NULL DEFAULT 'high',
    downstream_dependencies TEXT[] NOT NULL DEFAULT '{}',
    upstream_dependencies TEXT[] NOT NULL DEFAULT '{}',
    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    update_timestamp TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, module_name)
);

CREATE INDEX idx_l2_documents_payload_gin ON l2_documents USING GIN (payload);

CREATE TABLE l2_archives (
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    module_name TEXT NOT NULL,
    array_field TEXT NOT NULL,
    entries JSONB NOT NULL DEFAULT '[]'::jsonb,
    summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, module_name, array_field)
);

CREATE TRIGGER trg_l2_archives_updated_at
BEFORE UPDATE ON l2_archives
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- ============================================================
-- 5. L1 short-term memory and chapter summaries
-- ============================================================
CREATE TABLE l1_buffers (
    project_id TEXT PRIMARY KEY REFERENCES projects(project_id) ON DELETE CASCADE,
    beat_sheet_history JSONB NOT NULL DEFAULT '[]'::jsonb,
    event_nodes JSONB NOT NULL DEFAULT '[]'::jsonb,
    recent_prose JSONB NOT NULL DEFAULT '[]'::jsonb,
    compressed_history JSONB,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_l1_buffers_updated_at
BEFORE UPDATE ON l1_buffers
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE chapter_summaries (
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    chapter_seq INTEGER NOT NULL CHECK (chapter_seq > 0),
    chapter_id TEXT NOT NULL,
    summary JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, chapter_seq),
    UNIQUE (project_id, chapter_id)
);

-- ============================================================
-- 6. L3 semantic retrieval and pgvector store
-- ============================================================
CREATE TABLE l3_chunks (
    id BIGSERIAL PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    partition TEXT NOT NULL DEFAULT 'prose',
    doc_id TEXT,
    chapter_seq INTEGER,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(512),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX idx_l3_chunks_partition_doc
    ON l3_chunks (project_id, partition, doc_id)
    WHERE doc_id IS NOT NULL;
CREATE INDEX idx_l3_chunks_project_partition ON l3_chunks (project_id, partition);
CREATE INDEX idx_l3_chunks_project_chapter ON l3_chunks (project_id, chapter_seq);
CREATE INDEX idx_l3_chunks_metadata_gin ON l3_chunks USING GIN (metadata);
CREATE INDEX idx_l3_chunks_embedding_hnsw
    ON l3_chunks USING hnsw (embedding vector_ip_ops)
    WITH (m = 16, ef_construction = 64);

-- ============================================================
-- 7. Publishing queue and checkpoints
-- ============================================================
CREATE TABLE publishing_queue (
    project_id TEXT PRIMARY KEY REFERENCES projects(project_id) ON DELETE CASCADE,
    scheduled_at TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'running', 'paused', 'error')),
    last_run_at TIMESTAMPTZ,
    last_chapter_seq INTEGER,
    chapters_today INTEGER NOT NULL DEFAULT 0 CHECK (chapters_today >= 0),
    today_date DATE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_publishing_queue_due
    ON publishing_queue (scheduled_at)
    WHERE status = 'pending';

CREATE TRIGGER trg_publishing_queue_updated_at
BEFORE UPDATE ON publishing_queue
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE checkpoints (
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    chapter_seq INTEGER NOT NULL CHECK (chapter_seq > 0),
    state JSONB NOT NULL DEFAULT '{}'::jsonb,
    l2_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (project_id, chapter_seq)
);

-- ============================================================
-- 8. Users, reading progress and interactions
-- ============================================================
CREATE TABLE users (
    user_id TEXT PRIMARY KEY,
    openid TEXT UNIQUE,
    nickname TEXT,
    avatar_url TEXT,
    settings JSONB NOT NULL DEFAULT '{}'::jsonb,
    api_token TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TRIGGER trg_users_updated_at
BEFORE UPDATE ON users
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE reading_progress (
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    chapter_seq INTEGER NOT NULL DEFAULT 0 CHECK (chapter_seq >= 0),
    chapter_title TEXT NOT NULL DEFAULT '',
    percent INTEGER NOT NULL DEFAULT 0 CHECK (percent BETWEEN 0 AND 100),
    last_read_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, project_id)
);

CREATE INDEX idx_reading_progress_project ON reading_progress (project_id);

CREATE TABLE plot_choices (
    choice_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    chapter_seq INTEGER NOT NULL CHECK (chapter_seq > 0),
    chapter_title TEXT,
    question TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'resolved', 'closed')),
    deadline TIMESTAMPTZ,
    total_votes INTEGER NOT NULL DEFAULT 0 CHECK (total_votes >= 0),
    winner_option_id TEXT,
    options JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_plot_choices_project_status ON plot_choices (project_id, status);
CREATE INDEX idx_plot_choices_project_chapter ON plot_choices (project_id, chapter_seq);

CREATE TABLE plot_votes (
    vote_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    choice_id TEXT NOT NULL REFERENCES plot_choices(choice_id) ON DELETE CASCADE,
    option_id TEXT NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    voted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, choice_id)
);

CREATE INDEX idx_plot_votes_choice ON plot_votes (choice_id);
CREATE INDEX idx_plot_votes_project ON plot_votes (project_id);

CREATE TABLE character_polls (
    poll_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    week_label TEXT NOT NULL,
    question TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'closed')),
    total_votes INTEGER NOT NULL DEFAULT 0 CHECK (total_votes >= 0),
    closed_at TIMESTAMPTZ,
    candidates JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_character_polls_project_week ON character_polls (project_id, week_label);
CREATE INDEX idx_character_polls_project_status ON character_polls (project_id, status);

CREATE TABLE character_votes (
    vote_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    poll_id TEXT NOT NULL REFERENCES character_polls(poll_id) ON DELETE CASCADE,
    candidate_id TEXT NOT NULL,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    voted_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (user_id, poll_id)
);

CREATE INDEX idx_character_votes_poll ON character_votes (poll_id);
CREATE INDEX idx_character_votes_project ON character_votes (project_id);

CREATE TABLE subscriptions (
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    project_id TEXT NOT NULL REFERENCES projects(project_id) ON DELETE CASCADE,
    enabled BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, project_id)
);

CREATE TRIGGER trg_subscriptions_updated_at
BEFORE UPDATE ON subscriptions
FOR EACH ROW EXECUTE FUNCTION set_updated_at();

CREATE TABLE feedbacks (
    feedback_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    project_id TEXT REFERENCES projects(project_id) ON DELETE SET NULL,
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_feedbacks_user ON feedbacks (user_id);

CREATE TABLE user_interactions (
    interaction_id BIGSERIAL PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    type TEXT NOT NULL,
    data JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_user_interactions_user ON user_interactions (user_id, created_at DESC);
"""


_DOWNGRADE_SQL = """
DROP TRIGGER IF EXISTS trg_subscriptions_updated_at ON subscriptions;
DROP TRIGGER IF EXISTS trg_users_updated_at ON users;
DROP TRIGGER IF EXISTS trg_publishing_queue_updated_at ON publishing_queue;
DROP TRIGGER IF EXISTS trg_l1_buffers_updated_at ON l1_buffers;
DROP TRIGGER IF EXISTS trg_l2_archives_updated_at ON l2_archives;
DROP TRIGGER IF EXISTS trg_projects_updated_at ON projects;
DROP TRIGGER IF EXISTS trg_scheduler_config_updated_at ON scheduler_config;

DROP TABLE IF EXISTS user_interactions;
DROP TABLE IF EXISTS feedbacks;
DROP TABLE IF EXISTS subscriptions;
DROP TABLE IF EXISTS character_votes;
DROP TABLE IF EXISTS character_polls;
DROP TABLE IF EXISTS plot_votes;
DROP TABLE IF EXISTS plot_choices;
DROP TABLE IF EXISTS reading_progress;
DROP TABLE IF EXISTS users;
DROP TABLE IF EXISTS checkpoints;
DROP TABLE IF EXISTS publishing_queue;
DROP TABLE IF EXISTS l3_chunks;
DROP TABLE IF EXISTS chapter_summaries;
DROP TABLE IF EXISTS l1_buffers;
DROP TABLE IF EXISTS l2_archives;
DROP TABLE IF EXISTS l2_documents;
DROP TABLE IF EXISTS chapters;
DROP TABLE IF EXISTS projects;
DROP TABLE IF EXISTS scheduler_config;

DROP FUNCTION IF EXISTS set_updated_at();
DROP EXTENSION IF EXISTS vector;
"""


def upgrade() -> None:
    op.execute(_UPGRADE_SQL)


def downgrade() -> None:
    op.execute(_DOWNGRADE_SQL)
