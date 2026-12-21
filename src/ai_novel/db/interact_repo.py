"""Single-database PostgreSQL repository for plot choices, character polls, and votes."""
from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

import psycopg
from psycopg.types.json import Jsonb

from ai_novel.db.pg_pool import PGPool
from ai_novel.db.project_repo import PROJECT_DELETE_LOCK_PREFIX
from ai_novel.db.user_repo import _require_user
from ai_novel.utils import validate_path_segment


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _to_utc(value: datetime | None) -> datetime:
    if value is None:
        return _now_utc()
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _strict_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _jsonb(value: Any) -> Jsonb:
    return Jsonb(value, dumps=_strict_json_dumps)


@contextmanager
def _read_conn(conn: psycopg.Connection[Any] | None) -> Iterator[psycopg.Connection[Any]]:
    if conn is not None:
        yield conn
        return
    with PGPool.connection() as pooled:
        yield pooled


@contextmanager
def _write_conn(conn: psycopg.Connection[Any] | None) -> Iterator[psycopg.Connection[Any]]:
    if conn is not None:
        yield conn
        return
    with PGPool.transaction() as pooled:
        yield pooled


def _share_project_delete_lock(
    conn: psycopg.Connection[Any], table: str, id_column: str, row_id: str
) -> None:
    """Hold off a project delete before locking one of its choice/poll rows.

    A delete locks ``projects`` and cascades to these rows; a vote locks the row and
    then needs ``projects`` for its foreign key, so the two would deadlock. A row lock
    on ``projects`` would fix the order but lets a stream of votes starve the delete,
    whereas advisory locks queue fairly. See ``ProjectRepository.delete``.
    """
    conn.execute(
        f"""
        SELECT pg_advisory_xact_lock_shared(hashtextextended(%s || project_id, 0))
        FROM {table} WHERE {id_column} = %s
        """,
        (PROJECT_DELETE_LOCK_PREFIX, row_id),
    )


def _row_to_plot_choice(row: dict[str, Any]):
    from ai_novel.interact.models import PlotChoice, PlotOption

    raw_options = row["options"] if isinstance(row["options"], list) else []
    options = [PlotOption.model_validate(opt) for opt in raw_options]
    return PlotChoice(
        choice_id=row["choice_id"],
        project_id=row["project_id"],
        chapter_seq=row["chapter_seq"],
        chapter_title=row["chapter_title"] or "",
        question=row["question"],
        description=row["description"] or "",
        status=row["status"],
        deadline=_to_utc(row["deadline"]),
        total_votes=row["total_votes"],
        winner_option_id=row["winner_option_id"],
        options=options,
        created_at=_to_utc(row["created_at"]),
    )


def _row_to_character_poll(row: dict[str, Any]):
    from ai_novel.interact.models import CharacterCandidate, CharacterPoll

    raw_candidates = row["candidates"] if isinstance(row["candidates"], list) else []
    candidates = [CharacterCandidate.model_validate(c) for c in raw_candidates]
    closed_at = _to_utc(row["closed_at"]) if row["closed_at"] is not None else None
    return CharacterPoll(
        poll_id=row["poll_id"],
        project_id=row["project_id"],
        week_label=row["week_label"],
        question=row["question"],
        description=row["description"] or "",
        status=row["status"],
        total_votes=row["total_votes"],
        candidates=candidates,
        created_at=_to_utc(row["created_at"]),
        closed_at=closed_at,
    )


class InteractRepository:
    """Stateless PostgreSQL repository uniting choices/polls and votes in one DB."""

    # ---- plot choices ----

    def save_plot_choice(
        self,
        choice,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        from ai_novel.interact.models import PlotChoice

        if not isinstance(choice, PlotChoice):
            raise TypeError(f"expected PlotChoice, got {type(choice).__name__}")
        project_id = validate_path_segment(choice.project_id, field_name="project_id")
        options = [opt.model_dump(mode="json") for opt in choice.options]
        deadline = _to_utc(choice.deadline)
        created_at = _to_utc(choice.created_at)
        winner = getattr(choice, "winner_option_id", None)

        with _write_conn(conn) as c:
            c.execute(
                """
                INSERT INTO plot_choices (
                    choice_id, project_id, chapter_seq, chapter_title, question,
                    description, status, deadline, total_votes, winner_option_id,
                    options, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (choice_id) DO UPDATE SET
                    project_id = EXCLUDED.project_id,
                    chapter_seq = EXCLUDED.chapter_seq,
                    chapter_title = EXCLUDED.chapter_title,
                    question = EXCLUDED.question,
                    description = EXCLUDED.description,
                    status = EXCLUDED.status,
                    deadline = EXCLUDED.deadline,
                    total_votes = EXCLUDED.total_votes,
                    winner_option_id = EXCLUDED.winner_option_id,
                    options = EXCLUDED.options
                """,
                (
                    choice.choice_id,
                    project_id,
                    choice.chapter_seq,
                    getattr(choice, "chapter_title", ""),
                    choice.question,
                    getattr(choice, "description", ""),
                    choice.status,
                    deadline,
                    choice.total_votes,
                    winner,
                    _jsonb(options),
                    created_at,
                ),
            )

    def get_plot_choice(
        self,
        choice_id: str,
        *,
        for_update: bool = False,
        conn: psycopg.Connection[Any] | None = None,
    ):
        lock_sql = " FOR UPDATE" if for_update else ""
        ctx = _write_conn(conn) if for_update else _read_conn(conn)
        with ctx as c:
            if for_update:
                _share_project_delete_lock(c, "plot_choices", "choice_id", choice_id)
            row = c.execute(
                f"SELECT * FROM plot_choices WHERE choice_id = %s{lock_sql}",
                (choice_id,),
            ).fetchone()
        if row is None:
            return None
        return _row_to_plot_choice(row)

    def list_plot_choices(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list:
        safe_project_id = validate_path_segment(project_id, field_name="project_id")
        with _read_conn(conn) as c:
            rows = c.execute(
                """
                SELECT * FROM plot_choices
                WHERE project_id = %s
                ORDER BY chapter_seq ASC, created_at ASC, choice_id ASC
                """,
                (safe_project_id,),
            ).fetchall()
        return [_row_to_plot_choice(row) for row in rows]

    # ---- character polls ----

    def save_character_poll(
        self,
        poll,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        from ai_novel.interact.models import CharacterPoll

        if not isinstance(poll, CharacterPoll):
            raise TypeError(f"expected CharacterPoll, got {type(poll).__name__}")
        project_id = validate_path_segment(poll.project_id, field_name="project_id")
        candidates = [cand.model_dump(mode="json") for cand in poll.candidates]
        raw_closed = getattr(poll, "closed_at", None)
        closed_at = _to_utc(raw_closed) if raw_closed is not None else None
        created_at = _to_utc(poll.created_at)

        with _write_conn(conn) as c:
            c.execute(
                """
                INSERT INTO character_polls (
                    poll_id, project_id, week_label, question, description,
                    status, total_votes, closed_at, candidates, created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (poll_id) DO UPDATE SET
                    project_id = EXCLUDED.project_id,
                    week_label = EXCLUDED.week_label,
                    question = EXCLUDED.question,
                    description = EXCLUDED.description,
                    status = EXCLUDED.status,
                    total_votes = EXCLUDED.total_votes,
                    closed_at = EXCLUDED.closed_at,
                    candidates = EXCLUDED.candidates
                """,
                (
                    poll.poll_id,
                    project_id,
                    poll.week_label,
                    poll.question,
                    getattr(poll, "description", ""),
                    poll.status,
                    poll.total_votes,
                    closed_at,
                    _jsonb(candidates),
                    created_at,
                ),
            )

    def close_active_character_polls(
        self,
        project_id: str,
        closed_at: datetime,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        """Close all active polls for a project without overwriting their counts."""
        safe_project_id = validate_path_segment(project_id, field_name="project_id")
        with _write_conn(conn) as c:
            cur = c.execute(
                """
                UPDATE character_polls
                SET status = 'closed', closed_at = %s
                WHERE project_id = %s AND status = 'active'
                """,
                (_to_utc(closed_at), safe_project_id),
            )
            return int(cur.rowcount or 0)

    def get_character_poll(
        self,
        poll_id: str,
        *,
        for_update: bool = False,
        conn: psycopg.Connection[Any] | None = None,
    ):
        lock_sql = " FOR UPDATE" if for_update else ""
        ctx = _write_conn(conn) if for_update else _read_conn(conn)
        with ctx as c:
            if for_update:
                _share_project_delete_lock(c, "character_polls", "poll_id", poll_id)
            row = c.execute(
                f"SELECT * FROM character_polls WHERE poll_id = %s{lock_sql}",
                (poll_id,),
            ).fetchone()
        if row is None:
            return None
        return _row_to_character_poll(row)

    def list_character_polls(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list:
        safe_project_id = validate_path_segment(project_id, field_name="project_id")
        with _read_conn(conn) as c:
            rows = c.execute(
                """
                SELECT * FROM character_polls
                WHERE project_id = %s
                ORDER BY week_label ASC, created_at ASC, poll_id ASC
                """,
                (safe_project_id,),
            ).fetchall()
        return [_row_to_character_poll(row) for row in rows]

    def list_all_character_polls(
        self,
        *,
        status: str | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list:
        with _read_conn(conn) as c:
            if status is not None:
                rows = c.execute(
                    """
                    SELECT * FROM character_polls
                    WHERE status = %s
                    ORDER BY project_id ASC, week_label ASC, poll_id ASC
                    """,
                    (status,),
                ).fetchall()
            else:
                rows = c.execute(
                    """
                    SELECT * FROM character_polls
                    ORDER BY project_id ASC, week_label ASC, poll_id ASC
                    """
                ).fetchall()
        return [_row_to_character_poll(row) for row in rows]

    # ---- vote counts (derived from vote records under FOR UPDATE row lock) ----

    def _recompute_plot_choice_counts_locked(
        self,
        conn: psycopg.Connection[Any],
        choice_id: str,
    ) -> int | None:
        row = conn.execute(
            "SELECT options FROM plot_choices WHERE choice_id = %s FOR UPDATE",
            (choice_id,),
        ).fetchone()
        if row is None:
            return None
        counts_rows = conn.execute(
            "SELECT option_id, COUNT(*) AS n FROM plot_votes WHERE choice_id = %s GROUP BY option_id",
            (choice_id,),
        ).fetchall()
        counts = {r["option_id"]: int(r["n"]) for r in counts_rows}
        items = list(row["options"]) if isinstance(row["options"], list) else []
        for item in items:
            item["vote_count"] = counts.get(item["option_id"], 0)
        total = sum(int(item["vote_count"]) for item in items)
        conn.execute(
            "UPDATE plot_choices SET options = %s, total_votes = %s WHERE choice_id = %s",
            (_jsonb(items), total, choice_id),
        )
        return total

    def _recompute_character_poll_counts_locked(
        self,
        conn: psycopg.Connection[Any],
        poll_id: str,
    ) -> int | None:
        row = conn.execute(
            "SELECT candidates FROM character_polls WHERE poll_id = %s FOR UPDATE",
            (poll_id,),
        ).fetchone()
        if row is None:
            return None
        counts_rows = conn.execute(
            "SELECT candidate_id, COUNT(*) AS n FROM character_votes WHERE poll_id = %s GROUP BY candidate_id",
            (poll_id,),
        ).fetchall()
        counts = {r["candidate_id"]: int(r["n"]) for r in counts_rows}
        items = list(row["candidates"]) if isinstance(row["candidates"], list) else []
        for item in items:
            item["vote_count"] = counts.get(item["candidate_id"], 0)
        total = sum(int(item["vote_count"]) for item in items)
        conn.execute(
            "UPDATE character_polls SET candidates = %s, total_votes = %s WHERE poll_id = %s",
            (_jsonb(items), total, poll_id),
        )
        return total

    def recompute_plot_choice_counts(
        self,
        choice_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        with _write_conn(conn) as c:
            self._recompute_plot_choice_counts_locked(c, choice_id)

    def recompute_character_poll_counts(
        self,
        poll_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        with _write_conn(conn) as c:
            self._recompute_character_poll_counts_locked(c, poll_id)

    # ---- votes ----

    def record_plot_vote(
        self,
        user_id: str,
        choice_id: str,
        option_id: str,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
        *,
        recompute: bool = True,
    ) -> None:
        safe_project_id = validate_path_segment(project_id, field_name="project_id")
        with _write_conn(conn) as c:
            _require_user(c, user_id)
            _share_project_delete_lock(c, "plot_choices", "choice_id", choice_id)
            locked = c.execute(
                "SELECT choice_id FROM plot_choices WHERE choice_id = %s FOR UPDATE",
                (choice_id,),
            ).fetchone()
            if locked is None:
                raise ValueError(f"PlotChoice not found: {choice_id}")
            c.execute(
                """
                INSERT INTO plot_votes (user_id, choice_id, option_id, project_id, voted_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (user_id, choice_id) DO UPDATE SET
                    option_id = EXCLUDED.option_id,
                    project_id = EXCLUDED.project_id,
                    voted_at = EXCLUDED.voted_at
                """,
                (user_id, choice_id, option_id, safe_project_id, _now_utc()),
            )
            if recompute:
                self._recompute_plot_choice_counts_locked(c, choice_id)

    def record_character_vote(
        self,
        user_id: str,
        poll_id: str,
        candidate_id: str,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
        *,
        recompute: bool = True,
    ) -> None:
        safe_project_id = validate_path_segment(project_id, field_name="project_id")
        with _write_conn(conn) as c:
            _require_user(c, user_id)
            _share_project_delete_lock(c, "character_polls", "poll_id", poll_id)
            locked = c.execute(
                "SELECT poll_id FROM character_polls WHERE poll_id = %s FOR UPDATE",
                (poll_id,),
            ).fetchone()
            if locked is None:
                raise ValueError(f"CharacterPoll not found: {poll_id}")
            c.execute(
                """
                INSERT INTO character_votes (user_id, poll_id, candidate_id, project_id, voted_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (user_id, poll_id) DO UPDATE SET
                    candidate_id = EXCLUDED.candidate_id,
                    project_id = EXCLUDED.project_id,
                    voted_at = EXCLUDED.voted_at
                """,
                (user_id, poll_id, candidate_id, safe_project_id, _now_utc()),
            )
            if recompute:
                self._recompute_character_poll_counts_locked(c, poll_id)

    def get_plot_vote(
        self,
        user_id: str,
        choice_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ):
        from ai_novel.interact.models import VoteRecord

        with _read_conn(conn) as c:
            row = c.execute(
                """
                SELECT user_id, choice_id, option_id, project_id, voted_at
                FROM plot_votes
                WHERE user_id = %s AND choice_id = %s
                """,
                (user_id, choice_id),
            ).fetchone()
        if row is None:
            return None
        return VoteRecord(
            vote_id=f"pv_{row['choice_id']}_{row['user_id']}",
            user_id=row["user_id"],
            poll_type="plot_choice",
            poll_id=row["choice_id"],
            option_id=row["option_id"],
            candidate_id=None,
            created_at=_to_utc(row["voted_at"]),
        )

    def get_character_vote(
        self,
        user_id: str,
        poll_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ):
        from ai_novel.interact.models import VoteRecord

        with _read_conn(conn) as c:
            row = c.execute(
                """
                SELECT user_id, poll_id, candidate_id, project_id, voted_at
                FROM character_votes
                WHERE user_id = %s AND poll_id = %s
                """,
                (user_id, poll_id),
            ).fetchone()
        if row is None:
            return None
        return VoteRecord(
            vote_id=f"cv_{row['poll_id']}_{row['user_id']}",
            user_id=row["user_id"],
            poll_type="character_poll",
            poll_id=row["poll_id"],
            option_id=None,
            candidate_id=row["candidate_id"],
            created_at=_to_utc(row["voted_at"]),
        )

    def list_plot_votes(
        self,
        choice_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list:
        from ai_novel.interact.models import VoteRecord

        with _read_conn(conn) as c:
            rows = c.execute(
                """
                SELECT user_id, choice_id, option_id, project_id, voted_at
                FROM plot_votes
                WHERE choice_id = %s
                ORDER BY voted_at ASC, vote_id ASC
                """,
                (choice_id,),
            ).fetchall()
        return [
            VoteRecord(
                vote_id=f"pv_{r['choice_id']}_{r['user_id']}",
                user_id=r["user_id"],
                poll_type="plot_choice",
                poll_id=r["choice_id"],
                option_id=r["option_id"],
                candidate_id=None,
                created_at=_to_utc(r["voted_at"]),
            )
            for r in rows
        ]

    def list_character_votes(
        self,
        poll_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list:
        from ai_novel.interact.models import VoteRecord

        with _read_conn(conn) as c:
            rows = c.execute(
                """
                SELECT user_id, poll_id, candidate_id, project_id, voted_at
                FROM character_votes
                WHERE poll_id = %s
                ORDER BY voted_at ASC, vote_id ASC
                """,
                (poll_id,),
            ).fetchall()
        return [
            VoteRecord(
                vote_id=f"cv_{r['poll_id']}_{r['user_id']}",
                user_id=r["user_id"],
                poll_type="character_poll",
                poll_id=r["poll_id"],
                option_id=None,
                candidate_id=r["candidate_id"],
                created_at=_to_utc(r["voted_at"]),
            )
            for r in rows
        ]
