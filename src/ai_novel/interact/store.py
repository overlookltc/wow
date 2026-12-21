from __future__ import annotations
import logging
from pathlib import Path

from ai_novel.interact.models import PlotChoice, CharacterPoll, VoteRecord
from ai_novel.interact import index
from ai_novel.db.interact_repo import InteractRepository
from ai_novel.utils import (
    load_manifest_data,
    resolve_project_location,
    validate_path_segment,
)

logger = logging.getLogger(__name__)


class InteractStore:
    def __init__(self, project_dir: Path | str):
        self.root = Path(project_dir)
        # 检测传入的是 project root 还是 workspace root
        manifest_path = self.root / "manifest.json"
        self._is_project = manifest_path.exists() or manifest_path.is_symlink()

        if self._is_project:
            # project root: platform.db 在父目录（workspace）
            self._workspace = self.root.parent
            self._platform_db = self._workspace / "platform.db"
        else:
            # workspace root: platform.db 在 workspace 根目录
            self._workspace = self.root
            self._platform_db = self._workspace / "platform.db"

        self._db: InteractRepository | None = None
        self._project_repos: dict[str, InteractRepository] = {}

    def _repo(self, project_id: str | None = None) -> InteractRepository:
        """获取对应 project 的 InteractRepository。"""
        if self._is_project:
            if project_id is not None:
                validate_path_segment(project_id, field_name="project_id")
                if project_id != self.root.name:
                    raise ValueError(
                        f"project_id {project_id!r} does not match project directory {self.root.name!r}"
                    )
            load_manifest_data(self.root)
            if self._db is None:
                db_path = self.root / "novel.db"
                if db_path.is_symlink():
                    raise ValueError("symlink novel.db is not allowed")
                self._db = InteractRepository(db_path, self._platform_db)
            return self._db
        if project_id is None:
            raise ValueError("workspace root 访问需要 project_id")
        located = resolve_project_location(self.root, project_id)
        if located is None:
            raise ValueError(f"Project '{project_id}' not found")
        project_dir, _canonical_id = located
        db_path = project_dir / "novel.db"
        if db_path.is_symlink():
            raise ValueError("symlink novel.db is not allowed")
        key = str(db_path.resolve())
        if key not in self._project_repos:
            self._project_repos[key] = InteractRepository(db_path, self._platform_db)
        return self._project_repos[key]

    def _read_repo(self, project_id: str) -> InteractRepository | None:
        if self._is_project:
            return self._repo(project_id)
        try:
            return self._repo(project_id)
        except ValueError as exc:
            logger.warning(
                "Skipping stale interact index entry for project %r: %s",
                project_id,
                exc,
                exc_info=True,
            )
            return None

    # PlotChoice CRUD
    def save_plot_choice(self, choice: PlotChoice) -> None:
        repo = self._repo(choice.project_id)
        repo.save_plot_choice(choice)
        index.register_choice(choice.choice_id, choice.project_id, workspace=self._workspace)

    def get_plot_choice(self, choice_id: str) -> PlotChoice | None:
        project_id = index.get_choice_project(choice_id, workspace=self._workspace)
        if project_id:
            repo = self._read_repo(project_id)
            if repo is None:
                return None
            choice = repo.get_plot_choice(choice_id)
            if choice:
                return choice
        return None

    def list_plot_choices(self, project_id: str) -> list[PlotChoice]:
        return self._repo(project_id).list_plot_choices(project_id)

    # CharacterPoll CRUD
    def save_character_poll(self, poll: CharacterPoll) -> None:
        repo = self._repo(poll.project_id)
        repo.save_character_poll(poll)
        index.register_poll(poll.poll_id, poll.project_id, workspace=self._workspace)

    def close_active_character_polls(self, project_id: str, closed_at) -> None:
        self._repo(project_id).close_active_character_polls(project_id, closed_at)

    def get_character_poll(self, poll_id: str) -> CharacterPoll | None:
        project_id = index.get_poll_project(poll_id, workspace=self._workspace)
        if project_id:
            repo = self._read_repo(project_id)
            if repo is None:
                return None
            poll = repo.get_character_poll(poll_id)
            if poll:
                return poll
        return None

    def list_character_polls(self, project_id: str) -> list[CharacterPoll]:
        return self._repo(project_id).list_character_polls(project_id)

    # VoteRecord
    def record_vote(self, vote: VoteRecord) -> None:
        if vote.poll_type == "plot_choice":
            project_id = index.get_choice_project(vote.poll_id, workspace=self._workspace)
            if not project_id:
                raise ValueError(f"Plot choice {vote.poll_id} is not registered; cannot record vote")
            repo = self._repo(project_id)
            if repo.get_plot_choice(vote.poll_id) is None:
                raise ValueError(f"Plot choice {vote.poll_id} not found; cannot record vote")
            repo.record_plot_vote(vote.user_id, vote.poll_id, vote.option_id or "", project_id)
        else:
            project_id = index.get_poll_project(vote.poll_id, workspace=self._workspace)
            if not project_id:
                raise ValueError(f"Character poll {vote.poll_id} is not registered; cannot record vote")
            repo = self._repo(project_id)
            if repo.get_character_poll(vote.poll_id) is None:
                raise ValueError(f"Character poll {vote.poll_id} not found; cannot record vote")
            repo.record_character_vote(vote.user_id, vote.poll_id, vote.candidate_id or "", project_id)

    def recompute_counts(self, poll_type: str, poll_id: str) -> None:
        """Refresh cached vote counts from the vote records (source of truth)."""
        if poll_type == "plot_choice":
            project_id = index.get_choice_project(poll_id, workspace=self._workspace)
            if project_id:
                self._repo(project_id).recompute_plot_choice_counts(poll_id)
        else:
            project_id = index.get_poll_project(poll_id, workspace=self._workspace)
            if project_id:
                self._repo(project_id).recompute_character_poll_counts(poll_id)

    def get_user_vote(self, user_id: str, poll_id: str) -> VoteRecord | None:
        project_id = (
            index.get_choice_project(poll_id, workspace=self._workspace)
            or index.get_poll_project(poll_id, workspace=self._workspace)
        )
        if project_id:
            repo = self._read_repo(project_id)
            if repo is None:
                return None
            vote = repo.get_plot_vote(user_id, poll_id)
            if vote:
                return vote
            return repo.get_character_vote(user_id, poll_id)
        return None

    def list_votes(self, poll_id: str) -> list[VoteRecord]:
        project_id = (
            index.get_choice_project(poll_id, workspace=self._workspace)
            or index.get_poll_project(poll_id, workspace=self._workspace)
        )
        if project_id:
            repo = self._read_repo(project_id)
            if repo is None:
                return []
            plot_votes = repo.list_plot_votes(poll_id)
            if plot_votes:
                return plot_votes
            return repo.list_character_votes(poll_id)
        return []
