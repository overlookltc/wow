import logging
from fastapi import APIRouter, HTTPException
import json

from ai_novel.api.dependencies import get_workspace_root, resolve_project
from ai_novel.interact.store import InteractStore

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/api/novels/{project_id}/stats")
def get_stats(project_id: str):
    project_dir, canonical_id = resolve_project(project_id)
    manifest_path = project_dir / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Novel not found")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("invalid manifest for project %s", project_id, exc_info=True)
        raise HTTPException(status_code=500, detail="Invalid project manifest")
    if not isinstance(data, dict):
        logger.warning("invalid manifest for project %s: not a JSON object", project_id)
        raise HTTPException(status_code=500, detail="Invalid project manifest")
    progress = data.get("progress", {})
    if not isinstance(progress, dict):
        logger.warning("invalid manifest progress for project %s", project_id)
        raise HTTPException(status_code=500, detail="Invalid project manifest")
    total_chapters = progress.get("current_chapter", 0)
    total_words = progress.get("total_published_words", 0)

    store = InteractStore(project_dir)
    plot_choices = store.list_plot_choices(canonical_id)
    polls = store.list_character_polls(canonical_id)

    total_interactions = len(plot_choices) + len(polls)
    total_votes = sum(pc.total_votes for pc in plot_choices) + sum(p.total_votes for p in polls)

    # count distinct readers from reading_progress
    total_readers = 0
    try:
        from ai_novel.db.connection import DBManager
        platform_db = get_workspace_root() / "platform.db"
        if platform_db.exists():
            conn = DBManager.get(platform_db)
            row = conn.execute(
                "SELECT COUNT(DISTINCT user_id) FROM reading_progress WHERE project_id = ?",
                (canonical_id,),
            ).fetchone()
            total_readers = row[0] if row else 0
    except Exception:
        logger.warning("reader count failed for %s", project_id, exc_info=True)

    return {
        "code": 0,
        "data": {
            "total_chapters": total_chapters,
            "total_words": total_words,
            "total_readers": total_readers,
            "total_interactions": total_interactions,
            "total_votes": total_votes,
        },
        "message": "success",
    }
