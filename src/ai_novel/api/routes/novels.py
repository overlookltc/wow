import logging
from fastapi import APIRouter, HTTPException

from ai_novel.api.dependencies import get_workspace_root, resolve_project
from ai_novel.models import ProjectManifest

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/api/novels")
def list_novels():
    """List all available novels in the workspace."""
    workspace = get_workspace_root()
    novels: list[dict] = []
    if not workspace.exists():
        return {"code": 0, "data": {"novels": novels}, "message": "success"}
    for d in sorted(workspace.iterdir()):
        if d.is_symlink() or not d.is_dir():
            continue
        mf = d / "manifest.json"
        if mf.is_symlink() or not mf.exists():
            continue
        try:
            manifest = ProjectManifest.model_validate_json(mf.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("skipping project with invalid manifest: %s", d.name, exc_info=True)
            continue
        novels.append({
            "project_id": manifest.project_id,
            "title": manifest.title,
            "synopsis": manifest.synopsis,
            "tags": manifest.tags,
            "season": manifest.season,
            "update_schedule": manifest.update_schedule,
            "status": manifest.status,
            "total_chapters": manifest.progress.get("current_chapter", 0),
            "total_words": manifest.progress.get("total_published_words", 0),
            "created_at": manifest.created_at.isoformat() if manifest.created_at else None,
        })
    return {"code": 0, "data": {"novels": novels}, "message": "success"}


@router.get("/api/novels/{project_id}/profile")
def get_novel_profile(project_id: str):
    project_dir, _canonical_id = resolve_project(project_id)
    manifest_path = project_dir / "manifest.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Novel not found")
    try:
        manifest = ProjectManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        logger.warning("invalid manifest for project %s", project_id, exc_info=True)
        raise HTTPException(status_code=500, detail="Invalid project manifest")
    return {
        "code": 0,
        "data": {
            "novel_id": manifest.project_id,
            "title": manifest.title,
            "synopsis": manifest.synopsis,
            "tags": manifest.tags,
            "season": manifest.season,
            "update_schedule": manifest.update_schedule,
            "status": manifest.status,
            "total_chapters": manifest.progress.get("current_chapter", 0),
            "total_words": manifest.progress.get("total_published_words", 0),
        },
        "message": "success",
    }
