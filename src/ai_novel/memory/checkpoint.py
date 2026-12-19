import shutil
from pathlib import Path


class CheckpointManager:
    def __init__(self, project_root: Path | str):
        self.root = Path(project_root)
        self.checkpoint_dir = self.root / "l2_checkpoint"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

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
        live = self.root / "l2_nusg"
        tmp_target = self.root / "l2_nusg.tmp"
        backup = self.root / "l2_nusg.bak"
        if live.exists():
            if tmp_target.exists():
                shutil.rmtree(tmp_target)
            if backup.exists():
                shutil.rmtree(backup)
            return
        if tmp_target.exists():
            tmp_target.rename(live)
            if backup.exists():
                shutil.rmtree(backup)
            return
        if backup.exists():
            backup.rename(live)

    def restore(self, chapter_seq: int) -> None:
        source = self.checkpoint_dir / f"ch{chapter_seq:03d}"
        target = self.root / "l2_nusg"
        if not source.exists():
            raise FileNotFoundError(f"Checkpoint not found: {source}")
        tmp_target = self.root / "l2_nusg.tmp"
        backup = self.root / "l2_nusg.bak"
        try:
            self.recover_interrupted()
            if tmp_target.exists():
                shutil.rmtree(tmp_target)
            shutil.copytree(source, tmp_target)
            if backup.exists():
                shutil.rmtree(backup)
            if target.exists():
                target.rename(backup)
            tmp_target.rename(target)
            if backup.exists():
                shutil.rmtree(backup)
        except Exception as e:
            self.recover_interrupted()
            raise RuntimeError(f"Failed to restore checkpoint for chapter {chapter_seq}: {e}") from e
