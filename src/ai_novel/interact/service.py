from __future__ import annotations
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

from filelock import FileLock

from ai_novel.interact.models import PlotChoice, PlotOption, CharacterPoll, CharacterCandidate, VoteRecord
from ai_novel.interact.store import InteractStore
from ai_novel.utils import validate_path_segment


class InteractService:
    def __init__(self, project_dir: Path | str):
        self.store = InteractStore(project_dir)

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

    def _choice_lock(self, choice_id: str) -> FileLock:
        workspace = Path(getattr(self.store, "_workspace", self.store.root))
        return FileLock(str(workspace / f".choice_{choice_id}.lock"))

    def _poll_lock(self, project_id: str) -> FileLock:
        validate_path_segment(project_id, field_name="project_id")
        workspace = Path(getattr(self.store, "_workspace", self.store.root))
        return FileLock(str(workspace / f".poll_{project_id}.lock"))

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
    ) -> PlotChoice:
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
        self.store.save_plot_choice(choice)
        return choice

    def get_plot_choice(self, choice_id: str) -> PlotChoice | None:
        return self.store.get_plot_choice(choice_id)

    def list_plot_choices(self, project_id: str) -> list[PlotChoice]:
        return self.store.list_plot_choices(project_id)

    def _require_plot_option(self, choice: PlotChoice, option_id: str) -> None:
        if not any(opt.option_id == option_id for opt in choice.options):
            raise ValueError("Plot choice option not found")

    def vote_plot_choice(self, user_id: str, choice_id: str, option_id: str) -> PlotChoice:
        self._validate_choice_id(choice_id, "Plot choice not found or not active")
        if self.store.get_plot_choice(choice_id) is None:
            raise ValueError("Plot choice not found or not active")
        with self._choice_lock(choice_id):
            choice = self.store.get_plot_choice(choice_id)
            if choice is None or choice.status != "active":
                raise ValueError("Plot choice not found or not active")
            deadline = choice.deadline
            if deadline is not None:
                if deadline.tzinfo is None:
                    deadline = deadline.replace(tzinfo=timezone.utc)
                if deadline <= datetime.now(timezone.utc):
                    raise ValueError("Plot choice voting has closed")
            self._require_plot_option(choice, option_id)
            existing = self.store.get_user_vote(user_id, choice_id)
            if existing and existing.option_id == option_id:
                self.store.recompute_counts("plot_choice", choice_id)
                return self.store.get_plot_choice(choice_id)
            # The vote record (one per user per choice, upserted) is the source of truth;
            # counts are recomputed from the records rather than incremented in place.
            self.store.record_vote(VoteRecord(
                vote_id=f"v_{uuid.uuid4().hex[:8]}",
                user_id=user_id,
                poll_type="plot_choice",
                poll_id=choice_id,
                option_id=option_id,
            ))
            self.store.recompute_counts("plot_choice", choice_id)
            return self.store.get_plot_choice(choice_id)

    def close_plot_choice(self, choice_id: str, winner_option_id: str | None = None) -> PlotChoice:
        """Resolve a plot choice.

        If ``winner_option_id`` is given (e.g. from the weighted-vote rule) it is
        used as-is; otherwise the option with the most raw votes wins.
        """
        self._validate_choice_id(choice_id, "Plot choice not found")
        if self.store.get_plot_choice(choice_id) is None:
            raise ValueError("Plot choice not found")
        with self._choice_lock(choice_id):
            choice = self.store.get_plot_choice(choice_id)
            if choice is None:
                raise ValueError("Plot choice not found")
            if choice.status != "active":
                return choice
            self.store.recompute_counts("plot_choice", choice_id)
            choice = self.store.get_plot_choice(choice_id)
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
            self.store.save_plot_choice(choice)
            return choice

    def create_character_poll(
        self,
        project_id: str,
        week_label: str,
        question: str,
        candidates: list[CharacterCandidate],
    ) -> CharacterPoll:
        poll = CharacterPoll(
            poll_id=f"cp_{uuid.uuid4().hex[:8]}",
            project_id=project_id,
            week_label=week_label,
            question=question,
            description="",
            candidates=candidates,
        )
        validate_path_segment(project_id, field_name="project_id")
        with self._poll_lock(project_id):
            self.store.close_active_character_polls(project_id, datetime.now(timezone.utc))
            self.store.save_character_poll(poll)
        return poll

    def get_character_poll(self, poll_id: str) -> CharacterPoll | None:
        return self.store.get_character_poll(poll_id)

    def list_character_polls(self, project_id: str) -> list[CharacterPoll]:
        return self.store.list_character_polls(project_id)

    def _require_poll_candidate(self, poll: CharacterPoll, candidate_id: str) -> None:
        if not any(c.candidate_id == candidate_id for c in poll.candidates):
            raise ValueError("Character poll candidate not found")

    def vote_character_poll(self, user_id: str, poll_id: str, candidate_id: str) -> CharacterPoll:
        self._validate_poll_id(poll_id, "Character poll not found or not active")
        poll = self.store.get_character_poll(poll_id)
        if poll is None:
            raise ValueError("Character poll not found or not active")
        with self._poll_lock(poll.project_id):
            poll = self.store.get_character_poll(poll_id)
            if poll is None or poll.status != "active":
                raise ValueError("Character poll not found or not active")
            self._require_poll_candidate(poll, candidate_id)
            existing = self.store.get_user_vote(user_id, poll_id)
            if existing and existing.candidate_id == candidate_id:
                self.store.recompute_counts("character_poll", poll_id)
                return self.store.get_character_poll(poll_id)
            self.store.record_vote(VoteRecord(
                vote_id=f"v_{uuid.uuid4().hex[:8]}",
                user_id=user_id,
                poll_type="character_poll",
                poll_id=poll_id,
                candidate_id=candidate_id,
            ))
            self.store.recompute_counts("character_poll", poll_id)
            return self.store.get_character_poll(poll_id)

    def get_heat_ranking(self, project_id: str) -> list[dict[str, Any]]:
        all_votes: dict[str, int] = {}
        for poll in self.store.list_character_polls(project_id):
            for c in poll.candidates:
                all_votes[c.candidate_id] = all_votes.get(c.candidate_id, 0) + c.vote_count
        ranking = sorted(all_votes.items(), key=lambda x: x[1], reverse=True)
        return [{"candidate_id": cid, "heat": heat} for cid, heat in ranking]
