#!/usr/bin/env python3
"""
Create mock reader interactions (a plot choice and a character poll) for an existing project.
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
        PlotOption(option_id="opt_a", label="Choice A", title="Open the door", description="She puts up the old umbrella and steps out into the rain...", hint="→ Leads to the reunion"),
        PlotOption(option_id="opt_b", label="Choice B", title="Stay inside", description="She eases the door shut and puts the umbrella back in its stand...", hint="→ Leads to letting go"),
        PlotOption(option_id="opt_c", label="Choice C", title="Write back", description="She doesn't go out. She sits down at the desk again...", hint="→ Leads to her side of the story"),
    ]
    interact.create_plot_choice(
        project_id=project_id,
        chapter_seq=12,
        chapter_title="A Letter in the Rain",
        question="Should she open the door?",
        description="Claire Whitman stands at the front door, the old umbrella in her hand...",
        options=options,
        deadline_days=7,
    )
    print("Created mock plot choice")


def create_mock_character_poll(project_id: str) -> None:
    interact = InteractService()
    candidates = [
        CharacterCandidate(candidate_id="cand_1", name="Claire Whitman", role="The one who searches", quote="I'm not looking for her. I'm looking for the woman I was when I could still wait.", avatar_gradient=["#8B7355", "#A0937B"]),
        CharacterCandidate(candidate_id="cand_2", name="June Avery", role="The one who vanished", quote="There's an old umbrella by the door. Take it, if you want to come find me.", avatar_gradient=["#6B7B6B", "#8A9A8A"]),
        CharacterCandidate(candidate_id="cand_3", name="Sam Doyle", role="The one who watches", quote="Some things you only see clearly if you weren't there.", avatar_gradient=["#7B6B8B", "#9A8A9A"]),
    ]
    week_label = datetime.now(timezone.utc).strftime("%Y-W%W")
    interact.create_character_poll(
        project_id=project_id,
        week_label=week_label,
        question="Whose fate matters most to you?",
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
