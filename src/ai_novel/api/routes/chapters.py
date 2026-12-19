from pathlib import Path
from fastapi import APIRouter, HTTPException

from ai_novel.api.dependencies import require_novel

router = APIRouter()


from ai_novel.utils import parse_frontmatter


def _seq_from_stem(stem: str) -> int | None:
    try:
        return int(stem.split("_")[1])
    except (IndexError, ValueError):
        return None


def _chapter_dir(project_id: str) -> Path:
    return require_novel(project_id) / "chapters"


def _word_count(meta: dict, body: str) -> int:
    try:
        counted = int(meta.get("word_count", 0))
    except (TypeError, ValueError):
        counted = 0
    return counted or len(body)


def _build_chapter_response(md_path: Path, seq: int) -> dict:
    text = md_path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(text)
    return {
        "chapter_id": meta.get("chapter_id", md_path.stem),
        "seq": seq,
        "title": meta.get("title", f"第 {seq} 章"),
        "word_count": _word_count(meta, body),
        "published_at": meta.get("published_at", ""),
        "body": body,
    }


@router.get("/api/novels/{project_id}/chapters")
def list_chapters(project_id: str):
    chapters_dir = require_novel(project_id) / "chapters"
    chapters = []
    paths = []
    if chapters_dir.is_dir():
        paths = sorted(
            chapters_dir.glob("CH_*.md"),
            key=lambda path: (_seq_from_stem(path.stem) is None, _seq_from_stem(path.stem) or 0),
        )
    next_fallback_seq = max(
        (seq for path in paths if (seq := _seq_from_stem(path.stem)) is not None),
        default=0,
    )
    for md_path in paths:
        parsed_seq = _seq_from_stem(md_path.stem)
        if parsed_seq is None:
            next_fallback_seq += 1
            seq = next_fallback_seq
        else:
            seq = parsed_seq
        chapters.append(_build_chapter_summary(md_path, seq))
    return {"code": 0, "data": {"chapters": chapters}, "message": "success"}


def _build_chapter_summary(md_path: Path, seq: int) -> dict:
    text = md_path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(text)
    return {
        "chapter_id": md_path.stem,
        "seq": seq,
        "title": meta.get("title", f"第 {seq} 章"),
        "word_count": _word_count(meta, body),
        "published_at": meta.get("published_at", ""),
    }


@router.get("/api/novels/{project_id}/chapters/latest")
def get_latest_chapter(project_id: str):
    chapters_dir = _chapter_dir(project_id)
    if not chapters_dir.exists():
        raise HTTPException(status_code=404, detail="No chapters found")
    md_paths = list(chapters_dir.glob("CH_*.md"))
    if not md_paths:
        raise HTTPException(status_code=404, detail="No chapters found")
    latest_path = None
    latest_seq = -1
    for p in md_paths:
        seq = _seq_from_stem(p.stem)
        if seq is not None and seq > latest_seq:
            latest_seq = seq
            latest_path = p
    if latest_path is None:
        raise HTTPException(status_code=404, detail="No chapters found")
    return {"code": 0, "data": _build_chapter_response(latest_path, latest_seq), "message": "success"}


@router.get("/api/novels/{project_id}/chapters/{chapter_seq}")
def get_chapter(project_id: str, chapter_seq: int):
    chapters_dir = _chapter_dir(project_id)
    if not chapters_dir.exists():
        raise HTTPException(status_code=404, detail="Chapter not found")
    md_path = None
    for p in chapters_dir.glob("CH_*.md"):
        if _seq_from_stem(p.stem) == chapter_seq:
            md_path = p
            break
    if md_path is None:
        raise HTTPException(status_code=404, detail="Chapter not found")
    return {"code": 0, "data": _build_chapter_response(md_path, chapter_seq), "message": "success"}
