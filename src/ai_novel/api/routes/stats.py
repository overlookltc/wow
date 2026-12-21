from fastapi import APIRouter

from ai_novel.api.dependencies import require_pg_project
from ai_novel.db.pg_pool import PGPool
from ai_novel.db.user_repo import UserRepository
from ai_novel.interact.store import InteractStore

router = APIRouter()


@router.get("/api/novels/{project_id}/stats")
def get_stats(project_id: str):
    project = require_pg_project(project_id)
    total_chapters = project.progress.get("current_chapter", 0)
    total_words = project.progress.get("total_published_words", 0)

    store = InteractStore()
    user_repo = UserRepository()
    with PGPool.connection() as conn:
        plot_choices = store.list_plot_choices(project.project_id, conn=conn)
        polls = store.list_character_polls(project.project_id, conn=conn)
        total_readers = user_repo.count_project_readers(project.project_id, conn=conn)

    total_interactions = len(plot_choices) + len(polls)
    total_votes = sum(pc.total_votes for pc in plot_choices) + sum(p.total_votes for p in polls)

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
