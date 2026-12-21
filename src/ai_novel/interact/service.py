"""Stateless PostgreSQL-backed interaction service using row locks and ACID transactions."""
from __future__ import annotations

import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

import psycopg

from ai_novel.db.pg_pool import PGPool
from ai_novel.interact.models import (
    CharacterCandidate,
    CharacterPoll,
    PlotChoice,
    PlotOption,
    VoteRecord,
)
from ai_novel.interact.store import InteractStore
from ai_novel.utils import validate_path_segment


@contextmanager
def _tx(conn: psycopg.Connection[Any] | None) -> Iterator[psycopg.Connection[Any]]:
    if conn is not None:
        yield conn
        return
    with PGPool.transaction() as pooled:
        yield pooled


class InteractService:
    """Reader plot choices and character polls serialized by PostgreSQL row locks."""

    def __init__(self) -> None:
        self.store = InteractStore()

    @staticmethod
    def _validate_choice_id(choice_id: str, message: str) -> None:
        try:
            validate_path_segment(choice_id, field_name="choice_id")
        except ValueError:
            raise ValueError(message) from None

    @staticmethod
    def _validate_poll_id(poll_id: str, message: str) -> None:
        try:
            validate_path_segment(poll_id, field_name="poll_id")
        except ValueError:
            raise ValueError(message) from None

    def create_plot_choice(
        self,
        project_id: str,
        chapter_seq: int,
        chapter_title: str,
        question: str,
        description: str,
        options: list[PlotOption],
        deadline_days: int = 7,
        deadline: datetime | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> PlotChoice:
        validate_path_segment(project_id, field_name="project_id")
        choice = PlotChoice(
            choice_id=f"pc_{uuid.uuid4().hex[:8]}",
            project_id=project_id,
            chapter_seq=chapter_seq,
            chapter_title=chapter_title,
            question=question,
            description=description,
            deadline=deadline or datetime.now(timezone.utc) + timedelta(days=deadline_days),
            options=options,
        )
        self.store.save_plot_choice(choice, conn=conn)
        return choice

    def get_plot_choice(
        self,
        choice_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> PlotChoice | None:
        try:
            validate_path_segment(choice_id, field_name="choice_id")
        except ValueError:
            return None
        return self.store.get_plot_choice(choice_id, conn=conn)

    def list_plot_choices(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[PlotChoice]:
        return self.store.list_plot_choices(project_id, conn=conn)

    @staticmethod
    def _require_plot_option(choice: PlotChoice, option_id: str) -> None:
        if not any(opt.option_id == option_id for opt in choice.options):
            raise ValueError("Plot choice option not found")

    def vote_plot_choice(
        self,
        user_id: str,
        choice_id: str,
        option_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> PlotChoice:
        self._validate_choice_id(choice_id, "Plot choice not found or not active")
        with _tx(conn) as c:
            choice = self.store.get_plot_choice(choice_id, for_update=True, conn=c)
            if choice is None or choice.status != "active":
                raise ValueError("Plot choice not found or not active")
            deadline = choice.deadline
            if deadline is not None:
                if deadline.tzinfo is None:
                    deadline = deadline.replace(tzinfo=timezone.utc)
                if deadline <= datetime.now(timezone.utc):
                    raise ValueError("Plot choice voting has closed")
            self._require_plot_option(choice, option_id)
            existing = self.store.get_user_vote(user_id, choice_id, conn=c)
            if existing and existing.option_id == option_id:
                self.store.recompute_counts("plot_choice", choice_id, conn=c)
                return self.store.get_plot_choice(choice_id, conn=c)  # type: ignore[return-value]
            self.store.record_vote(
                VoteRecord(
                    vote_id=f"v_{uuid.uuid4().hex[:8]}",
                    user_id=user_id,
                    poll_type="plot_choice",
                    poll_id=choice_id,
                    option_id=option_id,
                ),
                conn=c,
            )
            return self.store.get_plot_choice(choice_id, conn=c)  # type: ignore[return-value]

    def close_plot_choice(
        self,
        choice_id: str,
        winner_option_id: str | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> PlotChoice:
        """Resolve a plot choice atomically under a row lock.

        If ``winner_option_id`` is given (e.g. from the weighted-vote rule) it is
        used as-is; otherwise the option with the most raw votes wins.
        """
        self._validate_choice_id(choice_id, "Plot choice not found")
        with _tx(conn) as c:
            choice = self.store.get_plot_choice(choice_id, for_update=True, conn=c)
            if choice is None:
                raise ValueError("Plot choice not found")
            if choice.status != "active":
                return choice
            self.store.recompute_counts("plot_choice", choice_id, conn=c)
            choice = self.store.get_plot_choice(choice_id, conn=c)
            if choice is None:
                raise ValueError("Plot choice not found")
            if winner_option_id is not None:
                self._require_plot_option(choice, winner_option_id)
                winner = winner_option_id
            else:
                winner = None
                max_votes = -1
                for opt in choice.options:
                    if opt.vote_count > max_votes:
                        max_votes = opt.vote_count
                        winner = opt.option_id
            choice.status = "resolved"
            choice.winner_option_id = winner
            self.store.save_plot_choice(choice, conn=c)
            return choice

    def create_character_poll(
        self,
        project_id: str,
        week_label: str,
        question: str,
        candidates: list[CharacterCandidate],
        conn: psycopg.Connection[Any] | None = None,
        *,
        once_per_week: bool = False,
    ) -> CharacterPoll | None:
        """Close the project's active poll and open a new one.

        With ``once_per_week`` (scheduled maintenance) nothing changes and ``None``
        is returned if the project already has a poll for ``week_label``.
        """
        validate_path_segment(project_id, field_name="project_id")
        poll = CharacterPoll(
            poll_id=f"cp_{uuid.uuid4().hex[:8]}",
            project_id=project_id,
            week_label=week_label,
            question=question,
            description="",
            candidates=candidates,
        )
        with _tx(conn) as c:
            # Lock the owning project row with FOR NO KEY UPDATE so concurrent
            # poll creation on the same project cannot leave two polls active
            # simultaneously, while staying compatible with FOR KEY SHARE locks
            # acquired by foreign-key checks during concurrent voting.
            proj = c.execute(
                "SELECT project_id FROM projects WHERE project_id = %s FOR NO KEY UPDATE",
                (project_id,),
            ).fetchone()
            if proj is None:
                raise ValueError(f"Project not found: {project_id}")
            # Check under the row lock: another worker may have just created it.
            if once_per_week and any(
                p.week_label == week_label
                for p in self.store.list_character_polls(project_id, conn=c)
            ):
                return None
            self.store.close_active_character_polls(
                project_id, datetime.now(timezone.utc), conn=c
            )
            self.store.save_character_poll(poll, conn=c)
        return poll

    def get_character_poll(
        self,
        poll_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> CharacterPoll | None:
        try:
            validate_path_segment(poll_id, field_name="poll_id")
        except ValueError:
            return None
        return self.store.get_character_poll(poll_id, conn=conn)

    def list_character_polls(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[CharacterPoll]:
        return self.store.list_character_polls(project_id, conn=conn)

    @staticmethod
    def _require_poll_candidate(poll: CharacterPoll, candidate_id: str) -> None:
        if not any(c.candidate_id == candidate_id for c in poll.candidates):
            raise ValueError("Character poll candidate not found")

    def vote_character_poll(
        self,
        user_id: str,
        poll_id: str,
        candidate_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> CharacterPoll:
        self._validate_poll_id(poll_id, "Character poll not found or not active")
        with _tx(conn) as c:
            poll = self.store.get_character_poll(poll_id, for_update=True, conn=c)
            if poll is None or poll.status != "active":
                raise ValueError("Character poll not found or not active")
            self._require_poll_candidate(poll, candidate_id)
            existing = self.store.get_user_vote(user_id, poll_id, conn=c)
            if existing and existing.candidate_id == candidate_id:
                self.store.recompute_counts("character_poll", poll_id, conn=c)
                return self.store.get_character_poll(poll_id, conn=c)  # type: ignore[return-value]
            self.store.record_vote(
                VoteRecord(
                    vote_id=f"v_{uuid.uuid4().hex[:8]}",
                    user_id=user_id,
                    poll_type="character_poll",
                    poll_id=poll_id,
                    candidate_id=candidate_id,
                ),
                conn=c,
            )
            return self.store.get_character_poll(poll_id, conn=c)  # type: ignore[return-value]

    def get_heat_ranking(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[dict[str, Any]]:
        all_votes: dict[str, int] = {}
        for poll in self.store.list_character_polls(project_id, conn=conn):
            for cand in poll.candidates:
                all_votes[cand.candidate_id] = all_votes.get(cand.candidate_id, 0) + cand.vote_count
        ranking = sorted(all_votes.items(), key=lambda x: x[1], reverse=True)
        return [{"candidate_id": cid, "heat": heat} for cid, heat in ranking]
