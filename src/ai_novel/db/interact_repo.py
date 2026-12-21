from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path

from ai_novel.db.connection import DBManager
from ai_novel.db.user_repo import _require_user


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_utc_iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.isoformat()


def _parse_utc(value: str) -> datetime:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class InteractRepository:
    def __init__(self, db_path: Path | str, platform_db_path: Path | str | None = None):
        self.db_path = Path(db_path)
        if self.db_path.is_symlink():
            raise ValueError("symlink database path is not allowed")
        if not self.db_path.parent.is_dir():
            raise ValueError(f"database directory does not exist: {self.db_path.parent}")
        self.platform_db_path = Path(platform_db_path) if platform_db_path else self.db_path
        if self.platform_db_path != self.db_path:
            if self.platform_db_path.is_symlink():
                raise ValueError("symlink platform database path is not allowed")
            if not self.platform_db_path.parent.is_dir():
                raise ValueError(f"database directory does not exist: {self.platform_db_path.parent}")
        from ai_novel.db.schema import init_project_db, init_platform_db
        init_project_db(self.db_path)
        init_platform_db(self.platform_db_path)

    # ---- plot choices ----

    def save_plot_choice(self, choice) -> None:
        from ai_novel.interact.models import PlotChoice
        if not isinstance(choice, PlotChoice):
            raise TypeError(f"expected PlotChoice, got {type(choice).__name__}")
        options_json = json.dumps(
            [opt.model_dump(mode="json") for opt in choice.options],
            ensure_ascii=False,
        )
        deadline_iso = _to_utc_iso(choice.deadline) if choice.deadline else _now_iso()
        created_iso = _to_utc_iso(choice.created_at) if choice.created_at else _now_iso()
        winner = getattr(choice, "winner_option_id", None)

        with DBManager.transaction(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO plot_choices
                (choice_id, project_id, chapter_seq, chapter_title, question, description, status, deadline, total_votes, winner_option_id, options_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(choice_id) DO UPDATE SET
                    project_id=excluded.project_id,
                    chapter_seq=excluded.chapter_seq,
                    chapter_title=excluded.chapter_title,
                    question=excluded.question,
                    description=excluded.description,
                    status=excluded.status,
                    deadline=excluded.deadline,
                    total_votes=excluded.total_votes,
                    winner_option_id=excluded.winner_option_id,
                    options_json=excluded.options_json
                """,
                (
                    choice.choice_id,
                    choice.project_id,
                    choice.chapter_seq,
                    getattr(choice, "chapter_title", ""),
                    choice.question,
                    getattr(choice, "description", ""),
                    choice.status,
                    deadline_iso,
                    choice.total_votes,
                    winner,
                    options_json,
                    created_iso,
                ),
            )

    def get_plot_choice(self, choice_id: str):
        from ai_novel.interact.models import PlotChoice, PlotOption
        conn = DBManager.get(self.db_path)
        row = conn.execute(
            "SELECT * FROM plot_choices WHERE choice_id = ?",
            (choice_id,),
        ).fetchone()
        if not row:
            return None
        options = [PlotOption.model_validate(opt) for opt in json.loads(row["options_json"])]
        return PlotChoice(
            choice_id=row["choice_id"],
            project_id=row["project_id"],
            chapter_seq=row["chapter_seq"],
            chapter_title=row["chapter_title"] or "",
            question=row["question"],
            description=row["description"] or "",
            status=row["status"],
            deadline=_parse_utc(row["deadline"]),
            total_votes=row["total_votes"],
            winner_option_id=row["winner_option_id"],
            options=options,
            created_at=_parse_utc(row["created_at"]),
        )

    def list_plot_choices(self, project_id: str) -> list:
        from ai_novel.interact.models import PlotChoice, PlotOption
        conn = DBManager.get(self.db_path)
        rows = conn.execute(
            "SELECT * FROM plot_choices WHERE project_id = ? ORDER BY chapter_seq",
            (project_id,),
        ).fetchall()
        result = []
        for row in rows:
            options = [PlotOption.model_validate(opt) for opt in json.loads(row["options_json"])]
            result.append(PlotChoice(
                choice_id=row["choice_id"],
                project_id=row["project_id"],
                chapter_seq=row["chapter_seq"],
                chapter_title=row["chapter_title"] or "",
                question=row["question"],
                description=row["description"] or "",
                status=row["status"],
                deadline=_parse_utc(row["deadline"]),
                total_votes=row["total_votes"],
                winner_option_id=row["winner_option_id"],
                options=options,
                created_at=_parse_utc(row["created_at"]),
            ))
        return result

    # ---- character polls ----

    def save_character_poll(self, poll) -> None:
        from ai_novel.interact.models import CharacterPoll
        if not isinstance(poll, CharacterPoll):
            raise TypeError(f"expected CharacterPoll, got {type(poll).__name__}")
        candidates_json = json.dumps(
            [c.model_dump(mode="json") for c in poll.candidates],
            ensure_ascii=False,
        )
        _closed = getattr(poll, "closed_at", None)
        closed_at_iso = _to_utc_iso(_closed) if _closed else None
        created_iso = _to_utc_iso(poll.created_at) if poll.created_at else _now_iso()

        with DBManager.transaction(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO character_polls
                (poll_id, project_id, week_label, question, description, status, total_votes, closed_at, candidates_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(poll_id) DO UPDATE SET
                    project_id=excluded.project_id,
                    week_label=excluded.week_label,
                    question=excluded.question,
                    description=excluded.description,
                    status=excluded.status,
                    total_votes=excluded.total_votes,
                    closed_at=excluded.closed_at,
                    candidates_json=excluded.candidates_json
                """,
                (
                    poll.poll_id,
                    poll.project_id,
                    poll.week_label,
                    poll.question,
                    getattr(poll, "description", ""),
                    poll.status,
                    poll.total_votes,
                    closed_at_iso,
                    candidates_json,
                    created_iso,
                ),
            )

    def close_active_character_polls(self, project_id: str, closed_at: datetime) -> None:
        """Close all active polls for a project without overwriting their counts."""
        closed_iso = _to_utc_iso(closed_at)
        with DBManager.transaction(self.db_path) as conn:
            conn.execute(
                "UPDATE character_polls SET status = 'closed', closed_at = ? "
                "WHERE project_id = ? AND status = 'active'",
                (closed_iso, project_id),
            )

    def get_character_poll(self, poll_id: str):
        from ai_novel.interact.models import CharacterPoll, CharacterCandidate
        conn = DBManager.get(self.db_path)
        row = conn.execute(
            "SELECT * FROM character_polls WHERE poll_id = ?",
            (poll_id,),
        ).fetchone()
        if not row:
            return None
        candidates = [CharacterCandidate.model_validate(c) for c in json.loads(row["candidates_json"])]
        closed_at = _parse_utc(row["closed_at"]) if row["closed_at"] else None
        return CharacterPoll(
            poll_id=row["poll_id"],
            project_id=row["project_id"],
            week_label=row["week_label"],
            question=row["question"],
            description=row["description"] or "",
            status=row["status"],
            total_votes=row["total_votes"],
            candidates=candidates,
            created_at=_parse_utc(row["created_at"]),
            closed_at=closed_at,
        )

    def list_character_polls(self, project_id: str) -> list:
        from ai_novel.interact.models import CharacterPoll, CharacterCandidate
        conn = DBManager.get(self.db_path)
        rows = conn.execute(
            "SELECT * FROM character_polls WHERE project_id = ? ORDER BY week_label",
            (project_id,),
        ).fetchall()
        result = []
        for row in rows:
            candidates = [CharacterCandidate.model_validate(c) for c in json.loads(row["candidates_json"])]
            closed_at = _parse_utc(row["closed_at"]) if row["closed_at"] else None
            result.append(CharacterPoll(
                poll_id=row["poll_id"],
                project_id=row["project_id"],
                week_label=row["week_label"],
                question=row["question"],
                description=row["description"] or "",
                status=row["status"],
                total_votes=row["total_votes"],
                candidates=candidates,
                created_at=_parse_utc(row["created_at"]),
                closed_at=closed_at,
            ))
        return result

    # ---- vote counts (derived from vote records) ----

    def recompute_plot_choice_counts(self, choice_id: str) -> None:
        """Rewrite a choice's per-option counts from the plot_votes records.

        Vote records (platform.db) are the source of truth; the counts stored in
        options_json are a cache. Recomputing inside a novel.db write
        transaction serializes concurrent recomputes, so the last one to commit
        always reflects every vote recorded before it started.
        """
        self._recompute(
            "plot_choices", "choice_id", "options_json", "option_id",
            "SELECT option_id, COUNT(*) AS n FROM plot_votes WHERE choice_id = ? GROUP BY option_id",
            choice_id,
        )

    def recompute_character_poll_counts(self, poll_id: str) -> None:
        self._recompute(
            "character_polls", "poll_id", "candidates_json", "candidate_id",
            "SELECT candidate_id, COUNT(*) AS n FROM character_votes WHERE poll_id = ? GROUP BY candidate_id",
            poll_id,
        )

    def _recompute(self, table: str, id_col: str, json_col: str, item_key: str, count_sql: str, item_id: str) -> None:
        with DBManager.transaction(self.db_path) as conn:
            row = conn.execute(f"SELECT {json_col} FROM {table} WHERE {id_col} = ?", (item_id,)).fetchone()
            if not row:
                return
            counts = {r[0]: r[1] for r in DBManager.get(self.platform_db_path).execute(count_sql, (item_id,)).fetchall()}
            items = json.loads(row[json_col])
            for item in items:
                item["vote_count"] = counts.get(item[item_key], 0)
            total = sum(item["vote_count"] for item in items)
            conn.execute(
                f"UPDATE {table} SET {json_col} = ?, total_votes = ? WHERE {id_col} = ?",
                (json.dumps(items, ensure_ascii=False), total, item_id),
            )

    # ---- votes ----

    def record_plot_vote(self, user_id: str, choice_id: str, option_id: str, project_id: str) -> None:
        with DBManager.transaction(self.platform_db_path) as conn:
            _require_user(conn, user_id)
            conn.execute(
                """
                INSERT INTO plot_votes (user_id, choice_id, option_id, project_id, voted_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, choice_id) DO UPDATE SET
                    option_id=excluded.option_id,
                    project_id=excluded.project_id,
                    voted_at=excluded.voted_at
                """,
                (user_id, choice_id, option_id, project_id, _now_iso()),
            )

    def record_character_vote(self, user_id: str, poll_id: str, candidate_id: str, project_id: str) -> None:
        with DBManager.transaction(self.platform_db_path) as conn:
            _require_user(conn, user_id)
            conn.execute(
                """
                INSERT INTO character_votes (user_id, poll_id, candidate_id, project_id, voted_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, poll_id) DO UPDATE SET
                    candidate_id=excluded.candidate_id,
                    project_id=excluded.project_id,
                    voted_at=excluded.voted_at
                """,
                (user_id, poll_id, candidate_id, project_id, _now_iso()),
            )

    def get_plot_vote(self, user_id: str, choice_id: str):
        from ai_novel.interact.models import VoteRecord
        conn = DBManager.get(self.platform_db_path)
        row = conn.execute(
            "SELECT user_id, choice_id, option_id, project_id, voted_at FROM plot_votes WHERE user_id = ? AND choice_id = ?",
            (user_id, choice_id),
        ).fetchone()
        if not row:
            return None
        return VoteRecord(
            vote_id=f"pv_{row['choice_id']}_{row['user_id']}",
            user_id=row["user_id"],
            poll_type="plot_choice",
            poll_id=row["choice_id"],
            option_id=row["option_id"],
            candidate_id=None,
            created_at=_parse_utc(row["voted_at"]),
        )

    def get_character_vote(self, user_id: str, poll_id: str):
        from ai_novel.interact.models import VoteRecord
        conn = DBManager.get(self.platform_db_path)
        row = conn.execute(
            "SELECT user_id, poll_id, candidate_id, project_id, voted_at FROM character_votes WHERE user_id = ? AND poll_id = ?",
            (user_id, poll_id),
        ).fetchone()
        if not row:
            return None
        return VoteRecord(
            vote_id=f"cv_{row['poll_id']}_{row['user_id']}",
            user_id=row["user_id"],
            poll_type="character_poll",
            poll_id=row["poll_id"],
            option_id=None,
            candidate_id=row["candidate_id"],
            created_at=_parse_utc(row["voted_at"]),
        )

    def list_plot_votes(self, choice_id: str) -> list:
        from ai_novel.interact.models import VoteRecord
        conn = DBManager.get(self.platform_db_path)
        rows = conn.execute(
            "SELECT user_id, choice_id, option_id, project_id, voted_at FROM plot_votes WHERE choice_id = ?",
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
                created_at=_parse_utc(r["voted_at"]),
            )
            for r in rows
        ]

    def list_character_votes(self, poll_id: str) -> list:
        from ai_novel.interact.models import VoteRecord
        conn = DBManager.get(self.platform_db_path)
        rows = conn.execute(
            "SELECT user_id, poll_id, candidate_id, project_id, voted_at FROM character_votes WHERE poll_id = ?",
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
                created_at=_parse_utc(r["voted_at"]),
            )
            for r in rows
        ]
