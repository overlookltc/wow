import shutil
from pathlib import Path


class CheckpointManager:
    def __init__(self, project_root: Path | str):
        self.root = Path(project_root)
        self.checkpoint_dir = self.root / "l2_checkpoint"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._live = self.root / "l2_nusg"
        self._tmp = self.root / "l2_nusg.tmp"
        self._tmp_marker = self.root / "l2_nusg.tmp.complete"
        self._backup = self.root / "l2_nusg.bak"

    @staticmethod
    def _is_empty_dir(path: Path) -> bool:
        if not path.is_dir():
            return False
        try:
            return next(path.iterdir(), None) is None
        except OSError:
            return False

    def _clear_path(self, path: Path) -> None:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.exists() or path.is_symlink():
            path.unlink()

    def save(self, chapter_seq: int) -> Path:
        target = self.checkpoint_dir / f"ch{chapter_seq:03d}"
        source = self.root / "l2_nusg"
        tmp_target = target.with_suffix(".tmp")
        try:
            if tmp_target.exists():
                shutil.rmtree(tmp_target)
            shutil.copytree(source, tmp_target)
            if target.exists():
                shutil.rmtree(target)
            tmp_target.rename(target)
        except Exception as e:
            if tmp_target.exists():
                shutil.rmtree(tmp_target)
            raise RuntimeError(f"Failed to save checkpoint for chapter {chapter_seq}: {e}") from e
        return target

    def recover_interrupted(self) -> None:
        """Put live L2 back if a restore died between rename steps."""
        live = self._live
        tmp_target = self._tmp
        backup = self._backup
        marker = self._tmp_marker

        if live.exists() and not self._is_empty_dir(live):
            if tmp_target.exists():
                self._clear_path(tmp_target)
            if backup.exists():
                self._clear_path(backup)
            marker.unlink(missing_ok=True)
            return

        if live.exists():
            self._clear_path(live)

        if tmp_target.exists():
            if marker.exists():
                tmp_target.rename(live)
                marker.unlink(missing_ok=True)
                if backup.exists():
                    self._clear_path(backup)
                return
            # Incomplete copy: never promote partial data.
            self._clear_path(tmp_target)
        marker.unlink(missing_ok=True)

        if backup.exists():
            backup.rename(live)

    def restore(self, chapter_seq: int) -> None:
        source = self.checkpoint_dir / f"ch{chapter_seq:03d}"
        target = self._live
        if not source.exists():
            raise FileNotFoundError(f"Checkpoint not found: {source}")
        tmp_target = self._tmp
        backup = self._backup
        try:
            self.recover_interrupted()
            if tmp_target.exists():
                self._clear_path(tmp_target)
            self._tmp_marker.unlink(missing_ok=True)
            shutil.copytree(source, tmp_target)
            self._tmp_marker.write_text("complete", encoding="utf-8")
            if backup.exists():
                self._clear_path(backup)
            if target.exists():
                target.rename(backup)
            tmp_target.rename(target)
            self._tmp_marker.unlink(missing_ok=True)
            if backup.exists():
                self._clear_path(backup)
        except Exception as e:
            self.recover_interrupted()
            raise RuntimeError(f"Failed to restore checkpoint for chapter {chapter_seq}: {e}") from e
