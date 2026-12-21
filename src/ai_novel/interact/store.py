"""Stateless PostgreSQL store wrapping ``InteractRepository``."""
from __future__ import annotations

from datetime import datetime
from typing import Any

import psycopg

from ai_novel.db.interact_repo import InteractRepository
from ai_novel.interact.models import CharacterPoll, PlotChoice, VoteRecord
from ai_novel.utils import validate_path_segment


class InteractStore:
    """Single-database PostgreSQL store for choices, polls, and votes."""

    def __init__(self) -> None:
        self._db = InteractRepository()

    # PlotChoice CRUD
    def save_plot_choice(
        self,
        choice: PlotChoice,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        validate_path_segment(choice.project_id, field_name="project_id")
        self._db.save_plot_choice(choice, conn=conn)

    def get_plot_choice(
        self,
        choice_id: str,
        *,
        for_update: bool = False,
        conn: psycopg.Connection[Any] | None = None,
    ) -> PlotChoice | None:
        return self._db.get_plot_choice(choice_id, for_update=for_update, conn=conn)

    def list_plot_choices(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[PlotChoice]:
        validate_path_segment(project_id, field_name="project_id")
        return self._db.list_plot_choices(project_id, conn=conn)

    # CharacterPoll CRUD
    def save_character_poll(
        self,
        poll: CharacterPoll,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        validate_path_segment(poll.project_id, field_name="project_id")
        self._db.save_character_poll(poll, conn=conn)

    def close_active_character_polls(
        self,
        project_id: str,
        closed_at: datetime,
        conn: psycopg.Connection[Any] | None = None,
    ) -> int:
        validate_path_segment(project_id, field_name="project_id")
        return self._db.close_active_character_polls(project_id, closed_at, conn=conn)

    def get_character_poll(
        self,
        poll_id: str,
        *,
        for_update: bool = False,
        conn: psycopg.Connection[Any] | None = None,
    ) -> CharacterPoll | None:
        return self._db.get_character_poll(poll_id, for_update=for_update, conn=conn)

    def list_character_polls(
        self,
        project_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[CharacterPoll]:
        validate_path_segment(project_id, field_name="project_id")
        return self._db.list_character_polls(project_id, conn=conn)

    def list_all_character_polls(
        self,
        *,
        status: str | None = None,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[CharacterPoll]:
        return self._db.list_all_character_polls(status=status, conn=conn)

    # VoteRecord
    def record_vote(
        self,
        vote: VoteRecord,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        if vote.poll_type == "plot_choice":
            choice = self._db.get_plot_choice(vote.poll_id, conn=conn)
            if choice is None:
                raise ValueError(f"Plot choice {vote.poll_id} not found; cannot record vote")
            self._db.record_plot_vote(
                vote.user_id,
                vote.poll_id,
                vote.option_id or "",
                choice.project_id,
                conn=conn,
            )
        else:
            poll = self._db.get_character_poll(vote.poll_id, conn=conn)
            if poll is None:
                raise ValueError(f"Character poll {vote.poll_id} not found; cannot record vote")
            self._db.record_character_vote(
                vote.user_id,
                vote.poll_id,
                vote.candidate_id or "",
                poll.project_id,
                conn=conn,
            )

    def recompute_counts(
        self,
        poll_type: str,
        poll_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> None:
        """Refresh cached vote counts from the vote records (source of truth)."""
        if poll_type == "plot_choice":
            self._db.recompute_plot_choice_counts(poll_id, conn=conn)
        else:
            self._db.recompute_character_poll_counts(poll_id, conn=conn)

    def get_user_vote(
        self,
        user_id: str,
        poll_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> VoteRecord | None:
        vote = self._db.get_plot_vote(user_id, poll_id, conn=conn)
        if vote is not None:
            return vote
        return self._db.get_character_vote(user_id, poll_id, conn=conn)

    def list_votes(
        self,
        poll_id: str,
        conn: psycopg.Connection[Any] | None = None,
    ) -> list[VoteRecord]:
        plot_votes = self._db.list_plot_votes(poll_id, conn=conn)
        if plot_votes:
            return plot_votes
        return self._db.list_character_votes(poll_id, conn=conn)
