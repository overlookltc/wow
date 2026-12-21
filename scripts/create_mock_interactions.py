#!/usr/bin/env python3
"""
为已有 PostgreSQL 项目创建模拟的互动数据（剧情抉择、角色投票）。
"""
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Add src to path so we can import ai_novel when running as script
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ai_novel.db.pg_pool import PGPool
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.interact.models import CharacterCandidate, PlotOption
from ai_novel.interact.service import InteractService
from ai_novel.utils import validate_path_segment


def _get_database_url() -> str:
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise ValueError("DATABASE_URL must be set to a PostgreSQL connection URL.")
    return url


def create_mock_plot_choice(project_id: str) -> None:
    interact = InteractService()
    options = [
        PlotOption(option_id="opt_a", label="选择一", title="推门而入", description="她撑开旧伞，走进雨中...", hint="→ 故事将进入「重逢」篇章"),
        PlotOption(option_id="opt_b", label="选择二", title="留在原地", description="她缓缓关上门，把伞放回原处...", hint="→ 故事将进入「释然」篇章"),
        PlotOption(option_id="opt_c", label="选择三", title="写一封回信", description="她没有出门，而是坐回书桌前...", hint="→ 故事将进入「独白」篇章"),
    ]
    interact.create_plot_choice(
        project_id=project_id,
        chapter_seq=12,
        chapter_title="雨夜的回信",
        question="她是否该打开那扇门？",
        description="林晚舟手握旧伞，站在雨夜的门口...",
        options=options,
        deadline_days=7,
    )
    print("Created mock plot choice")


def create_mock_character_poll(project_id: str) -> None:
    interact = InteractService()
    candidates = [
        CharacterCandidate(candidate_id="cand_1", name="林晚舟", role="寻找者 · 主视角", quote="我不是在找她，我是在找那个愿意等待的自己。", avatar_gradient=["#8B7355", "#A0937B"]),
        CharacterCandidate(candidate_id="cand_2", name="苏迟", role="消失的人 · 被等待的谜", quote="门外有一把旧伞。如果你愿意，就拿着它来找我。", avatar_gradient=["#6B7B6B", "#8A9A8A"]),
        CharacterCandidate(candidate_id="cand_3", name="陈落", role="旁观者 · 第三只眼", quote="有些真相，只有不在场的人才看得清。", avatar_gradient=["#7B6B8B", "#9A8A9A"]),
    ]
    week_label = datetime.now(timezone.utc).strftime("%Y-W%W")
    interact.create_character_poll(
        project_id=project_id,
        week_label=week_label,
        question="谁的命运最让你牵挂？",
        candidates=candidates,
    )
    print("Created mock character poll")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python create_mock_interactions.py <project_id>")
        sys.exit(1)
    raw_project_id = sys.argv[1]
    try:
        project_id = validate_path_segment(raw_project_id, field_name="project_id")
        database_url = _get_database_url()
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    PGPool.configure(database_url, min_size=1, max_size=2)
    try:
        project = ProjectRepository().get(project_id)
        if project is None:
            print(f"Error: Project '{project_id}' not found.", file=sys.stderr)
            sys.exit(1)
        create_mock_plot_choice(project.project_id)
        create_mock_character_poll(project.project_id)
    finally:
        PGPool.close()


if __name__ == "__main__":
    main()
