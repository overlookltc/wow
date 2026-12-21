import logging
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ai_novel.api.dependencies import require_novel
from ai_novel.utils import (
    InvalidManifestError,
    parse_frontmatter,
    read_manifest_current_chapter,
)

logger = logging.getLogger(__name__)

router = APIRouter()

_CHAPTER_STEM_RE = re.compile(r"^CH_(\d+)$")


def _seq_from_stem(stem: str) -> int | None:
    match = _CHAPTER_STEM_RE.fullmatch(stem)
    if match is None:
        return None
    return int(match.group(1))


def _word_count(meta: dict, body: str) -> int:
    try:
        counted = int(meta.get("word_count", 0))
    except (TypeError, ValueError):
        counted = 0
    return counted or len(body)


def _published_limit(project_id: str) -> tuple[Path, int]:
    project_dir = require_novel(project_id)
    try:
        current = read_manifest_current_chapter(project_dir)
    except InvalidManifestError as exc:
        logger.warning("invalid manifest for project %s: %s", project_id, exc)
        raise HTTPException(status_code=500, detail="Invalid project manifest")
    return project_dir, current


def _valid_chapter_paths(project_dir: Path, current_chapter: int) -> list[tuple[int, Path]]:
    chapters_dir = project_dir / "chapters"
    if chapters_dir.is_symlink() or not chapters_dir.is_dir():
        return []
    try:
        entries = list(chapters_dir.iterdir())
    except OSError:
        logger.warning("failed to list chapters directory for %s", project_dir.name, exc_info=True)
        return []
    chapters_by_seq: dict[int, Path] = {}
    for path in entries:
        if path.suffix != ".md":
            continue
        seq = _seq_from_stem(path.stem)
        if seq is None or seq < 1 or seq > current_chapter:
            continue
        try:
            if path.is_symlink() or not path.is_file():
                continue
        except OSError:
            continue
        standard_name = f"CH_{seq:03d}.md"
        current = chapters_by_seq.get(seq)
        if current is None:
            chapters_by_seq[seq] = path
        elif path.name == standard_name and current.name != standard_name:
            chapters_by_seq[seq] = path
        elif (
            current.name != standard_name
            and path.name != standard_name
            and path.name < current.name
        ):
            chapters_by_seq[seq] = path
    return sorted(chapters_by_seq.items(), key=lambda item: item[0])


def _read_chapter_text(md_path: Path) -> str:
    try:
        return md_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Chapter not found")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("failed to read chapter %s: %s", md_path, exc)
        raise HTTPException(status_code=500, detail="Failed to read chapter")


def _build_chapter_summary(md_path: Path, seq: int) -> dict:
    text = _read_chapter_text(md_path)
    meta, body = parse_frontmatter(text)
    return {
        "chapter_id": md_path.stem,
        "seq": seq,
        "title": meta.get("title", f"第 {seq} 章"),
        "word_count": _word_count(meta, body),
        "published_at": meta.get("published_at", ""),
    }


def _build_chapter_response(md_path: Path, seq: int) -> dict:
    text = _read_chapter_text(md_path)
    meta, body = parse_frontmatter(text)
    return {
        "chapter_id": md_path.stem,
        "seq": seq,
        "title": meta.get("title", f"第 {seq} 章"),
        "word_count": _word_count(meta, body),
        "published_at": meta.get("published_at", ""),
        "body": body,
    }


@router.get("/api/novels/{project_id}/chapters")
def list_chapters(project_id: str):
    project_dir, current_chapter = _published_limit(project_id)
    chapters = [
        _build_chapter_summary(path, seq)
        for seq, path in _valid_chapter_paths(project_dir, current_chapter)
    ]
    return {"code": 0, "data": {"chapters": chapters}, "message": "success"}


@router.get("/api/novels/{project_id}/chapters/latest")
def get_latest_chapter(project_id: str):
    project_dir, current_chapter = _published_limit(project_id)
    paths = _valid_chapter_paths(project_dir, current_chapter)
    if not paths:
        raise HTTPException(status_code=404, detail="No chapters found")
    seq, md_path = paths[-1]
    return {"code": 0, "data": _build_chapter_response(md_path, seq), "message": "success"}


@router.get("/api/novels/{project_id}/chapters/{chapter_seq}")
def get_chapter(project_id: str, chapter_seq: int):
    project_dir, current_chapter = _published_limit(project_id)
    paths = _valid_chapter_paths(project_dir, current_chapter)
    md_path = next((path for seq, path in paths if seq == chapter_seq), None)
    if md_path is None:
        raise HTTPException(status_code=404, detail="Chapter not found")
    return {"code": 0, "data": _build_chapter_response(md_path, chapter_seq), "message": "success"}
