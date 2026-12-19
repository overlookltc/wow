"""InteractStore/InteractService opened at the workspace root (not a project dir)."""
import json
from pathlib import Path

import pytest

from ai_novel.db.connection import DBManager
from ai_novel.interact.store import InteractStore
from ai_novel.interact.service import InteractService
from ai_novel.interact.models import PlotOption, CharacterCandidate


@pytest.fixture(autouse=True)
def close_db_after_each():
    yield
    DBManager.close_all()


class TestWorkspaceRootInteractAccess:
    """workspace root 下的 list/get 能正确路由到对应 project DB"""

    def test_list_plot_choices_from_workspace_root(self, tmp_path: Path):
        workspace = tmp_path / "workspace"
        project_dir = workspace / "proj1"
        project_dir.mkdir(parents=True)
        (project_dir / "manifest.json").write_text(
            json.dumps({"project_id": "proj1", "title": "Test Novel"}), encoding="utf-8"
        )

        # 通过 project root 创建数据
        svc = InteractService(project_dir)
        opts = [PlotOption(option_id="a", label="A", title="方案A", description="", hint="")]
        svc.create_plot_choice("proj1", 1, "第一章", "选什么？", "", opts)

        # 通过 workspace root 读取
        ws_store = InteractStore(workspace)
        choices = ws_store.list_plot_choices("proj1")
        assert len(choices) == 1
        assert choices[0].question == "选什么？"

    def test_get_plot_choice_from_workspace_root(self, tmp_path: Path):
        workspace = tmp_path / "workspace"
        project_dir = workspace / "proj1"
        project_dir.mkdir(parents=True)
        (project_dir / "manifest.json").write_text(
            json.dumps({"project_id": "proj1"}), encoding="utf-8"
        )

        svc = InteractService(project_dir)
        opts = [PlotOption(option_id="a", label="A", title="方案A", description="", hint="")]
        pc = svc.create_plot_choice("proj1", 1, "第一章", "选什么？", "", opts)

        ws_store = InteractStore(workspace)
        choice = ws_store.get_plot_choice(pc.choice_id)
        assert choice is not None
        assert choice.choice_id == pc.choice_id

    def test_workspace_root_novel_db_not_created(self, tmp_path: Path):
        """从 workspace root 访问不应该创建 workspace/novel.db"""
        workspace = tmp_path / "workspace"
        project_dir = workspace / "proj1"
        project_dir.mkdir(parents=True)
        (project_dir / "manifest.json").write_text(
            json.dumps({"project_id": "proj1"}), encoding="utf-8"
        )

        ws_store = InteractStore(workspace)
        ws_store.list_plot_choices("proj1")

        assert not (workspace / "novel.db").exists()

    def test_get_heat_ranking_from_workspace_root(self, tmp_path: Path):
        """InteractService(workspace_root).get_heat_ranking(project_id) aggregates votes."""
        workspace = tmp_path / "workspace"
        project_dir = workspace / "proj1"
        project_dir.mkdir(parents=True)
        (project_dir / "manifest.json").write_text(
            json.dumps({"project_id": "proj1"}), encoding="utf-8"
        )

        # 通过 project root 创建 character poll 和投票
        svc = InteractService(project_dir)
        candidates = [
            CharacterCandidate(
                candidate_id="c1",
                name="角色1",
                role="主角",
                quote="",
                avatar_gradient=["#000", "#fff"],
                heat=0,
            ),
            CharacterCandidate(
                candidate_id="c2",
                name="角色2",
                role="配角",
                quote="",
                avatar_gradient=["#000", "#fff"],
                heat=0,
            ),
        ]
        poll = svc.create_character_poll("proj1", "W1", "谁最帅？", candidates)
        from tests.conftest import register_users
        register_users(project_dir, "u1", "u2", "u3")
        svc.vote_character_poll("u1", poll.poll_id, "c1")
        svc.vote_character_poll("u2", poll.poll_id, "c1")
        svc.vote_character_poll("u3", poll.poll_id, "c2")

        # 通过 workspace root 获取 heat ranking
        ws_svc = InteractService(workspace)
        ranking = ws_svc.get_heat_ranking("proj1")

        assert len(ranking) == 2
        assert ranking[0]["candidate_id"] == "c1"
        assert ranking[0]["heat"] == 2
        assert ranking[1]["candidate_id"] == "c2"
        assert ranking[1]["heat"] == 1
