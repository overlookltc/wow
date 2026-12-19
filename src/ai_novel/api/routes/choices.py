import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

from ai_novel.api.dependencies import get_workspace_root, require_user, resolve_project
from ai_novel.interact.index import get_choice_project
from ai_novel.interact.service import InteractService

logger = logging.getLogger(__name__)

router = APIRouter()


class VoteRequest(BaseModel):
    user_id: str
    option_id: str


@router.get("/api/novels/{project_id}/choices/current")
def get_current_choice(project_id: str):
    project_dir, canonical_id = resolve_project(project_id)
    interact = InteractService(project_dir)
    choices = interact.list_plot_choices(canonical_id)
    now = datetime.now(timezone.utc)
    active = []
    for c in choices:
        if c.status != "active" or c.deadline is None:
            continue
        deadline = c.deadline
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        if deadline >= now:
            active.append(c)
    if not active:
        return {"code": 0, "data": None, "message": "success"}
    choice = active[-1]
    data = {
        "choice_id": choice.choice_id,
        "chapter_seq": choice.chapter_seq,
        "chapter_title": choice.chapter_title,
        "question": choice.question,
        "description": choice.description,
        "deadline": choice.deadline.isoformat(),
        "total_votes": choice.total_votes,
        "options": [
            {
                "option_id": opt.option_id,
                "label": opt.label,
                "title": opt.title,
                "description": opt.description,
                "hint": opt.hint,
                "vote_count": opt.vote_count,
                "percent": round(opt.vote_count / choice.total_votes * 100, 1) if choice.total_votes > 0 else 0,
            }
            for opt in choice.options
        ],
    }
    return {"code": 0, "data": data, "message": "success"}


@router.post("/api/choices/{choice_id}/vote")
def vote_choice(
    choice_id: str,
    req: VoteRequest,
    x_user_token: str | None = Header(default=None, alias="X-User-Token"),
):
    indexed_project_id = get_choice_project(choice_id, workspace=get_workspace_root())
    if not indexed_project_id:
        raise HTTPException(status_code=404, detail="Choice not found")
    require_user(req.user_id, x_user_token)
    project_dir, canonical_id = resolve_project(indexed_project_id)
    interact = InteractService(project_dir)
    try:
        choice = interact.vote_plot_choice(req.user_id, choice_id, req.option_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    # record user interaction (upsert — one record per user per choice)
    try:
        from ai_novel.user.service import UserService
        from ai_novel.user.models import UserInteraction
        voted_option = next((o for o in choice.options if o.option_id == req.option_id), None)
        status_text = voted_option.title if voted_option else req.option_id
        UserService(get_workspace_root()).upsert_interaction(UserInteraction(
            user_id=req.user_id, interaction_type="plot_choice",
            project_id=canonical_id, chapter_seq=choice.chapter_seq,
            choice_id=choice_id, status=status_text
        ))
    except Exception:
        # The vote itself succeeded; only the per-user history entry failed.
        logger.warning("recording user interaction failed (choice=%s user=%s)", choice_id, req.user_id, exc_info=True)
    return {"code": 0, "data": {"choice_id": choice.choice_id, "total_votes": choice.total_votes}, "message": "success"}


@router.get("/api/novels/{project_id}/choices/resolved")
def get_last_resolved_choice(project_id: str):
    """Return the most recent resolved (finished) plot choice result."""
    project_dir, canonical_id = resolve_project(project_id)
    interact = InteractService(project_dir)
    choices = interact.list_plot_choices(canonical_id)
    resolved = [c for c in choices if c.status == "resolved"]
    if not resolved:
        return {"code": 0, "data": None, "message": "success"}
    choice = sorted(resolved, key=lambda c: c.created_at, reverse=True)[0]
    winner = next((o for o in choice.options if o.option_id == choice.winner_option_id), None)
    data = {
        "choice_id": choice.choice_id,
        "chapter_seq": choice.chapter_seq,
        "chapter_title": choice.chapter_title,
        "question": choice.question,
        "total_votes": choice.total_votes,
        "winner_option_id": choice.winner_option_id,
        "winner": {
            "title": winner.title if winner else "",
            "hint": winner.hint if winner else "",
            "vote_count": winner.vote_count if winner else 0,
            "percent": round(winner.vote_count / choice.total_votes * 100, 1) if winner and choice.total_votes > 0 else 0,
        } if winner else None,
        "options": [
            {
                "title": opt.title,
                "percent": round(opt.vote_count / choice.total_votes * 100, 1) if choice.total_votes > 0 else 0,
                "vote_count": opt.vote_count,
                "hint": opt.hint,
                "is_winner": opt.option_id == choice.winner_option_id,
            }
            for opt in choice.options
        ],
        "resolved_at": choice.created_at.isoformat(),
    }
    return {"code": 0, "data": data, "message": "success"}
