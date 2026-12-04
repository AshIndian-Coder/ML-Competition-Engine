from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ml_engine.core.contracts import utc_now_iso
from ml_engine.tracking.artifact_store import atomic_write_bytes, atomic_write_json


class CheckpointManager:
    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.checkpoint_dir / "cv_state.json"

    def save_fold_checkpoint(
        self,
        fold_idx: int,
        val_indices: np.ndarray,
        val_preds: np.ndarray,
        test_preds: np.ndarray,
    ) -> None:
        fold_file = self.checkpoint_dir / f"fold_{fold_idx}.npz"
        tmp_path = self.checkpoint_dir / f".fold_{fold_idx}.tmp.npz"
        np.savez(
            tmp_path,
            val_indices=val_indices,
            val_preds=val_preds,
            test_preds=test_preds,
        )
        atomic_write_bytes(fold_file, tmp_path.read_bytes())
        tmp_path.unlink(missing_ok=True)
        state = self.load_state()
        completed = set(state.get("completed_folds", []))
        completed.add(int(fold_idx))
        atomic_write_json(
            self.state_file,
            {
                "completed_folds": sorted(completed),
                "updated_at": utc_now_iso(),
            },
        )

    def load_state(self) -> dict[str, Any]:
        if not self.state_file.exists():
            return {"completed_folds": []}
        return json.loads(self.state_file.read_text(encoding="utf-8"))

    def load_fold_checkpoint(self, fold_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        fold_file = self.checkpoint_dir / f"fold_{fold_idx}.npz"
        if not fold_file.exists():
            return None
        with np.load(fold_file, allow_pickle=False) as data:
            return (
                np.asarray(data["val_indices"]),
                np.asarray(data["val_preds"]),
                np.asarray(data["test_preds"]),
            )
