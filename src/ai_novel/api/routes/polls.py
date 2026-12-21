import logging
import sqlite3
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel

from ai_novel.api.dependencies import get_workspace_root, require_user, resolve_project
from ai_novel.interact.index import get_poll_project
from ai_novel.interact.service import InteractService
from ai_novel.utils import load_project_manifest

logger = logging.getLogger(__name__)

router = APIRouter()


class PollVoteRequest(BaseModel):
    user_id: str
    candidate_id: str


@router.get("/api/novels/{project_id}/polls/current")
def get_current_poll(project_id: str):
    project_dir, canonical_id = resolve_project(project_id)
    interact = InteractService(project_dir)
    polls = interact.list_character_polls(canonical_id)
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
                "percent": round(c.vote_count / poll.total_votes * 100, 1) if poll.total_votes > 0 else 0,
            }
            for c in poll.candidates
        ],
    }
    return {"code": 0, "data": data, "message": "success"}


@router.get("/api/novels/{project_id}/polls/recent")
def get_recent_polls(project_id: str):
    project_dir, canonical_id = resolve_project(project_id)
    interact = InteractService(project_dir)
    polls = interact.list_character_polls(canonical_id)
    closed = [p for p in polls if p.status == "closed"]
    recent = sorted(closed, key=lambda p: p.closed_at or p.created_at, reverse=True)[:3]
    data = []
    for poll in recent:
        winner = max(poll.candidates, key=lambda c: c.vote_count, default=None) if poll.total_votes > 0 else None
        data.append({
            "poll_id": poll.poll_id,
            "week_label": poll.week_label,
            "question": poll.question,
            "total_votes": poll.total_votes,
            "options": [
                {
                    "name": c.name,
                    "percent": round(c.vote_count / poll.total_votes * 100, 1) if poll.total_votes > 0 else 0,
                    "winner": bool(winner and c.candidate_id == winner.candidate_id),
                }
                for c in poll.candidates
            ],
        })
    return {"code": 0, "data": data, "message": "success"}


@router.post("/api/polls/{poll_id}/vote")
def vote_poll(
    poll_id: str,
    req: PollVoteRequest,
    x_user_token: str | None = Header(default=None, alias="X-User-Token"),
):
    indexed_project_id = get_poll_project(poll_id, workspace=get_workspace_root())
    if not indexed_project_id:
        raise HTTPException(status_code=404, detail="Poll not found")
    require_user(req.user_id, x_user_token)
    project_dir, canonical_id = resolve_project(indexed_project_id)
    interact = InteractService(project_dir)
    try:
        poll = interact.vote_character_poll(req.user_id, poll_id, req.candidate_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    # record user interaction (upsert — one record per user per poll)
    try:
        from ai_novel.user.service import UserService
        from ai_novel.user.models import UserInteraction
        voted_candidate = next((c for c in poll.candidates if c.candidate_id == req.candidate_id), None)
        status_text = voted_candidate.name if voted_candidate else req.candidate_id
        UserService(get_workspace_root()).upsert_interaction(UserInteraction(
            user_id=req.user_id, interaction_type="character_vote",
            project_id=canonical_id, poll_id=poll_id,
            candidate_id=req.candidate_id, status=status_text
        ))
    except Exception:
        # The vote itself succeeded; only the per-user history entry failed.
        logger.warning("recording user interaction failed (poll=%s user=%s)", poll_id, req.user_id, exc_info=True)
    return {"code": 0, "data": {"poll_id": poll.poll_id, "total_votes": poll.total_votes}, "message": "success"}


@router.get("/api/novels/{project_id}/heat-ranking")
def get_heat_ranking(project_id: str):
    """Aggregate character popularity across all polls (all-time ranking)."""
    project_dir, canonical_id = resolve_project(project_id)
    interact = InteractService(project_dir)
    polls = interact.list_character_polls(canonical_id)
    if not polls:
        return {"code": 0, "data": {"ranking": []}, "message": "success"}

    # aggregate votes per candidate across all polls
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
        # count wins for this poll
        if poll.candidates and poll.status == "closed" and poll.total_votes > 0:
            winner = max(poll.candidates, key=lambda c: c.vote_count)
            key = winner.candidate_id
            if key in candidate_map:
                candidate_map[key]["weeks_won"] += 1

    ranking = sorted(candidate_map.values(), key=lambda c: c["total_votes"], reverse=True)

    # add trend indicator (compare to last week if available)
    if len(polls) >= 2:
        sorted_polls = sorted(polls, key=lambda p: p.created_at)
        last_week = sorted_polls[-2]
        this_week = sorted_polls[-1]
        for item in ranking:
            last_votes = sum(c.vote_count for c in last_week.candidates if c.candidate_id == item["candidate_id"])
            this_votes = sum(c.vote_count for c in this_week.candidates if c.candidate_id == item["candidate_id"])
            if this_votes > last_votes + 1:
                item["trend"] = "up"
            elif this_votes < last_votes - 1:
                item["trend"] = "down"
            else:
                item["trend"] = "stable"

    return {"code": 0, "data": {"ranking": ranking}, "message": "success"}


@router.get("/api/battle-ranking")
def get_battle_ranking():
    """Cross-novel character PK: top 3 from each novel's current active poll."""
    workspace = get_workspace_root()
    if not workspace.is_dir():
        return {
            "code": 0,
            "data": {"raw_ranking": [], "normalized_ranking": []},
            "message": "success",
        }
    all_chars: list[dict] = []

    for d in sorted(workspace.iterdir()):
        if d.is_symlink() or not d.is_dir():
            continue
        manifest_path = d / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            continue
        novel_db = d / "novel.db"
        if novel_db.is_symlink() or not novel_db.is_file():
            continue
        try:
            manifest = load_project_manifest(d)
        except Exception:
            logger.warning("skipping project with invalid manifest: %s", d.name, exc_info=True)
            continue
        pid = manifest.project_id
        novel_title = manifest.title or pid

        # get active poll directly from the project directory
        try:
            interact = InteractService(d)
            polls = interact.list_character_polls(pid)
        except sqlite3.DatabaseError:
            logger.warning("skipping project with corrupt novel.db: %s", d.name, exc_info=True)
            continue
        active = [p for p in polls if p.status == "active"]
        if not active:
            continue
        poll = active[-1]
        top3 = sorted(poll.candidates, key=lambda c: c.vote_count, reverse=True)[:3]

        # get reader count for normalization
        readers = 0
        try:
            from ai_novel.db.connection import DBManager
            platform_db = workspace / "platform.db"
            if platform_db.exists():
                conn = DBManager.get(platform_db)
                row = conn.execute(
                    "SELECT COUNT(DISTINCT user_id) FROM reading_progress WHERE project_id = ?",
                    (pid,),
                ).fetchone()
                readers = row[0] if row else 0
        except Exception:
            logger.warning("reader count failed for %s", pid, exc_info=True)

        for c in top3:
            all_chars.append({
                "name": c.name,
                "role": c.role,
                "novel": novel_title,
                "votes": c.vote_count,
                "avatar_gradient": c.avatar_gradient,
                "readers": readers,
            })

    # raw ranking (by total votes). Copy before writing rank so the two lists do not share rows.
    raw = [dict(c) for c in sorted(all_chars, key=lambda c: c["votes"], reverse=True)]
    for i, c in enumerate(raw):
        c["rank"] = i + 1

    # normalized ranking (votes ÷ readers × 100)
    normalized = [
        dict(c) for c in sorted(
            all_chars, key=lambda c: c["votes"] / max(c.get("readers", 1), 1), reverse=True,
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
