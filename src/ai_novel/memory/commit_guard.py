"""Make final_commit all-or-nothing for the file-based memory subsystem.

final_commit touches many files (L1 buffers, L2 modules, the L3 vector index,
the chapter markdown) before advancing manifest.json, which is the commit
point. CommitGuard backs up the memory directories first and writes a marker;
on an exception it rolls everything back, and if the process died mid-commit
the next run's ``recover()`` either rolls back (manifest not advanced) or just
cleans up (manifest advanced = commit had completed).
"""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

from ai_novel.utils import atomic_write_json

logger = logging.getLogger(__name__)

MEMORY_DIRS = ("l1_buffer", "l2_nusg", "l3_rag_index")


class CommitGuard:
    def __init__(self, project_dir: Path | str):
        self.root = Path(project_dir)
        self.marker = self.root / ".commit_in_progress.json"
        self.backup_dir = self.root / ".commit_backup"

    def _chapter_path(self, chapter_seq: int) -> Path:
        return self.root / "chapters" / f"CH_{chapter_seq:03d}.md"

    @property
    def in_progress(self) -> bool:
        return self.marker.exists()

    def _backup_dirs(self) -> list[str]:
        return [name for name in MEMORY_DIRS if (self.backup_dir / name).is_dir()]

    def _read_marker_info(self) -> dict[str, Any]:
        fallback = {
            "chapter_seq": None,
            "dirs_existed": self._backup_dirs(),
            "chapter_file_existed": True,
        }
        try:
            data = json.loads(self.marker.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            return fallback
        if not isinstance(data, dict):
            return fallback

        raw_seq = data.get("chapter_seq")
        seq: int | None = None
        if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) and raw_seq >= 1:
            seq = raw_seq
        elif isinstance(raw_seq, str):
            try:
                parsed = int(raw_seq)
                if parsed >= 1:
                    seq = parsed
            except ValueError:
                pass

        raw_dirs = data.get("dirs_existed")
        if isinstance(raw_dirs, list) and all(isinstance(name, str) for name in raw_dirs):
            dirs_existed = raw_dirs
        else:
            dirs_existed = self._backup_dirs()

        chapter_file_existed = data.get("chapter_file_existed")
        if not isinstance(chapter_file_existed, bool):
            # Unknown: never delete a chapter file blindly.
            chapter_file_existed = True

        return {
            "chapter_seq": seq,
            "dirs_existed": dirs_existed,
            "chapter_file_existed": chapter_file_existed,
        }

    def begin(self, chapter_seq: int) -> None:
        if self.in_progress:
            raise RuntimeError(f"commit already in progress for {self.root.name}; call recover() first")
        if self.backup_dir.exists():
            shutil.rmtree(self.backup_dir)
        self.backup_dir.mkdir(parents=True)
        existed = []
        for name in MEMORY_DIRS:
            src = self.root / name
            if src.exists():
                shutil.copytree(src, self.backup_dir / name)
                existed.append(name)
        # Marker is written last: its presence means the backup is complete.
        atomic_write_json(self.marker, {
            "chapter_seq": chapter_seq,
            "dirs_existed": existed,
            "chapter_file_existed": self._chapter_path(chapter_seq).exists(),
        })

    def complete(self) -> None:
        self.marker.unlink(missing_ok=True)
        shutil.rmtree(self.backup_dir, ignore_errors=True)

    def rollback(self) -> None:
        if not self.in_progress:
            return
        info = self._read_marker_info()
        if self.backup_dir.is_dir():
            for name in MEMORY_DIRS:
                live = self.root / name
                if live.exists():
                    shutil.rmtree(live)
                if name in info["dirs_existed"]:
                    backup = self.backup_dir / name
                    if backup.exists():
                        shutil.copytree(backup, live)
        else:
            logger.warning(
                "Commit marker for %s has no backup directory; preserving live memory dirs",
                self.root.name,
            )
        seq = info.get("chapter_seq")
        if info.get("chapter_file_existed") is False and isinstance(seq, int):
            self._chapter_path(seq).unlink(missing_ok=True)
        logger.warning("Rolled back partial commit of chapter %s in %s", seq, self.root.name)
        self.complete()

    def recover(self, committed_chapter: int) -> str | None:
        """Resolve a commit interrupted by a crash.

        ``committed_chapter`` is manifest.progress.current_chapter. Returns
        "rolled_back", "completed", or None when nothing was pending.
        """
        if not self.in_progress:
            return None
        info = self._read_marker_info()
        seq = info.get("chapter_seq")
        if isinstance(seq, int) and committed_chapter >= seq:
            self.complete()
            return "completed"
        self.rollback()
        return "rolled_back"
