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
        self.marker.write_text(json.dumps({
            "chapter_seq": chapter_seq,
            "dirs_existed": existed,
            "chapter_file_existed": self._chapter_path(chapter_seq).exists(),
        }), encoding="utf-8")

    def complete(self) -> None:
        self.marker.unlink(missing_ok=True)
        shutil.rmtree(self.backup_dir, ignore_errors=True)

    def rollback(self) -> None:
        if not self.in_progress:
            return
        try:
            info = json.loads(self.marker.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            # Marker is written after the backup, so the backup itself is complete.
            info = {
                "chapter_seq": None,
                "dirs_existed": [n for n in MEMORY_DIRS if (self.backup_dir / n).exists()],
                "chapter_file_existed": True,  # unknown — never delete a chapter file blindly
            }
        for name in MEMORY_DIRS:
            live = self.root / name
            if live.exists():
                shutil.rmtree(live)
            if name in info.get("dirs_existed", []):
                shutil.copytree(self.backup_dir / name, live)
        if not info.get("chapter_file_existed", False):
            self._chapter_path(int(info["chapter_seq"])).unlink(missing_ok=True)
        logger.warning("Rolled back partial commit of chapter %s in %s", info.get("chapter_seq"), self.root.name)
        self.complete()

    def recover(self, committed_chapter: int) -> str | None:
        """Resolve a commit interrupted by a crash.

        ``committed_chapter`` is manifest.progress.current_chapter. Returns
        "rolled_back", "completed", or None when nothing was pending.
        """
        if not self.in_progress:
            return None
        try:
            seq = int(json.loads(self.marker.read_text(encoding="utf-8"))["chapter_seq"])
        except (ValueError, KeyError, json.JSONDecodeError):
            seq = committed_chapter + 1  # unreadable marker: assume not committed
        if committed_chapter >= seq:
            self.complete()
            return "completed"
        self.rollback()
        return "rolled_back"
