import logging

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

from ai_novel.api.dependencies import require_pg_project, require_user
from ai_novel.db.interact_repo import InteractRepository
from ai_novel.db.pg_pool import PGPool
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.user_repo import UserRepository
from ai_novel.interact.service import InteractService
from ai_novel.user.models import UserInteraction
from ai_novel.user.service import UserService

logger = logging.getLogger(__name__)

router = APIRouter()


class PollVoteRequest(BaseModel):
    user_id: str
    candidate_id: str


@router.get("/api/novels/{project_id}/polls/current")
def get_current_poll(project_id: str):
    project = require_pg_project(project_id)
    interact = InteractService()
    polls = interact.list_character_polls(project.project_id)
    active = [p for p in polls if p.status == "active"]
    if not active:
        return {"code": 0, "data": None, "message": "success"}
    poll = active[-1]
    data = {
        "poll_id": poll.poll_id,
        "week_label": poll.week_label,
        "question": poll.question,
        "description": poll.description,
        "total_votes": poll.total_votes,
        "candidates": [
            {
                "candidate_id": c.candidate_id,
                "name": c.name,
                "role": c.role,
                "quote": c.quote,
                "avatar_gradient": c.avatar_gradient,
                "vote_count": c.vote_count,
                "percent": (
                    round(c.vote_count / poll.total_votes * 100, 1)
                    if poll.total_votes > 0
                    else 0
                ),
            }
            for c in poll.candidates
        ],
    }
    return {"code": 0, "data": data, "message": "success"}


@router.get("/api/novels/{project_id}/polls/recent")
def get_recent_polls(project_id: str):
    project = require_pg_project(project_id)
    interact = InteractService()
    polls = interact.list_character_polls(project.project_id)
    closed = [p for p in polls if p.status == "closed"]
    recent = sorted(closed, key=lambda p: p.closed_at or p.created_at, reverse=True)[:3]
    data = []
    for poll in recent:
        winner = (
            max(poll.candidates, key=lambda c: c.vote_count, default=None)
            if poll.total_votes > 0
            else None
        )
        data.append(
            {
                "poll_id": poll.poll_id,
                "week_label": poll.week_label,
                "question": poll.question,
                "total_votes": poll.total_votes,
                "options": [
                    {
                        "name": c.name,
                        "percent": (
                            round(c.vote_count / poll.total_votes * 100, 1)
                            if poll.total_votes > 0
                            else 0
                        ),
                        "winner": bool(winner and c.candidate_id == winner.candidate_id),
                    }
                    for c in poll.candidates
                ],
            }
        )
    return {"code": 0, "data": data, "message": "success"}


@router.post("/api/polls/{poll_id}/vote")
def vote_poll(
    poll_id: str,
    req: PollVoteRequest,
    x_user_token: str | None = Header(default=None, alias="X-User-Token"),
):
    # Authenticate strictly before probing poll/project existence.
    require_user(req.user_id, x_user_token)
    interact = InteractService()
    existing_poll = interact.get_character_poll(poll_id)
    if existing_poll is None:
        raise HTTPException(status_code=404, detail="Poll not found")
    try:
        poll = interact.vote_character_poll(req.user_id, poll_id, req.candidate_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    # record user interaction (upsert — one record per user per poll)
    try:
        voted_candidate = next(
            (c for c in poll.candidates if c.candidate_id == req.candidate_id), None
        )
        status_text = voted_candidate.name if voted_candidate else req.candidate_id
        UserService().upsert_interaction(
            UserInteraction(
                user_id=req.user_id,
                interaction_type="character_vote",
                project_id=poll.project_id,
                poll_id=poll_id,
                candidate_id=req.candidate_id,
                status=status_text,
            )
        )
    except Exception:
        # The vote itself succeeded; only the per-user history entry failed.
        logger.warning(
            "recording user interaction failed (poll=%s user=%s)",
            poll_id,
            req.user_id,
            exc_info=True,
        )
    return {
        "code": 0,
        "data": {"poll_id": poll.poll_id, "total_votes": poll.total_votes},
        "message": "success",
    }


@router.get("/api/novels/{project_id}/heat-ranking")
def get_heat_ranking(project_id: str):
    """Aggregate character popularity across all polls (all-time ranking)."""
    project = require_pg_project(project_id)
    interact = InteractService()
    polls = interact.list_character_polls(project.project_id)
    if not polls:
        return {"code": 0, "data": {"ranking": []}, "message": "success"}

    candidate_map: dict[str, dict] = {}
    for poll in polls:
        for c in poll.candidates:
            key = c.candidate_id
            if key not in candidate_map:
                candidate_map[key] = {
                    "candidate_id": key,
                    "name": c.name,
                    "role": c.role,
                    "avatar_gradient": c.avatar_gradient,
                    "total_votes": 0,
                    "weeks_won": 0,
                }
            candidate_map[key]["total_votes"] += c.vote_count
        if poll.candidates and poll.status == "closed" and poll.total_votes > 0:
            winner = max(poll.candidates, key=lambda c: c.vote_count)
            key = winner.candidate_id
            if key in candidate_map:
                candidate_map[key]["weeks_won"] += 1

    ranking = sorted(candidate_map.values(), key=lambda c: c["total_votes"], reverse=True)

    if len(polls) >= 2:
        sorted_polls = sorted(polls, key=lambda p: p.created_at)
        last_week = sorted_polls[-2]
        this_week = sorted_polls[-1]
        for item in ranking:
            last_votes = sum(
                c.vote_count
                for c in last_week.candidates
                if c.candidate_id == item["candidate_id"]
            )
            this_votes = sum(
                c.vote_count
                for c in this_week.candidates
                if c.candidate_id == item["candidate_id"]
            )
            if this_votes > last_votes + 1:
                item["trend"] = "up"
            elif this_votes < last_votes - 1:
                item["trend"] = "down"
            else:
                item["trend"] = "stable"

    return {"code": 0, "data": {"ranking": ranking}, "message": "success"}


@router.get("/api/battle-ranking")
def get_battle_ranking():
    """Cross-novel character PK from PostgreSQL (top 3 per project's active poll)."""
    project_repo = ProjectRepository()
    interact_repo = InteractRepository()
    user_repo = UserRepository()

    all_chars: list[dict] = []
    with PGPool.connection() as conn:
        projects = {p.project_id: p for p in project_repo.list_all(conn=conn)}
        active_polls = interact_repo.list_all_character_polls(status="active", conn=conn)
        latest_active: dict[str, object] = {}
        for poll in active_polls:
            if poll.project_id in projects:
                latest_active[poll.project_id] = poll

        for pid, poll in latest_active.items():
            manifest = projects[pid]
            novel_title = manifest.title or pid
            top3 = sorted(poll.candidates, key=lambda c: c.vote_count, reverse=True)[:3]
            readers = user_repo.count_project_readers(pid, conn=conn)
            for c in top3:
                all_chars.append(
                    {
                        "name": c.name,
                        "role": c.role,
                        "novel": novel_title,
                        "votes": c.vote_count,
                        "avatar_gradient": c.avatar_gradient,
                        "readers": readers,
                    }
                )

    raw = [dict(c) for c in sorted(all_chars, key=lambda c: c["votes"], reverse=True)]
    for i, c in enumerate(raw):
        c["rank"] = i + 1

    normalized = [
        dict(c)
        for c in sorted(
            all_chars,
            key=lambda c: c["votes"] / max(c.get("readers", 1), 1),
            reverse=True,
        )
    ]
    for i, c in enumerate(normalized):
        c["rank"] = i + 1
        c["score"] = round(c["votes"] / max(c.get("readers", 1), 1) * 100, 1)

    return {
        "code": 0,
        "data": {
            "raw_ranking": raw,
            "normalized_ranking": normalized,
        },
        "message": "success",
    }
