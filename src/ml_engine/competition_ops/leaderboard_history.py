from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml_engine.core.contracts import utc_now_iso


class LeaderboardHistory:
    def __init__(self, history_path: Path) -> None:
        self.history_path = history_path
        self.history_path.parent.mkdir(parents=True, exist_ok=True)

    def record_observation(
        self,
        run_id: str,
        submission_id: str,
        public_score: float,
        metric: str,
        rank: int | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        entry = {
            "observed_at": utc_now_iso(),
            "run_id": run_id,
            "submission_id": submission_id,
            "public_score": float(public_score),
            "metric": metric,
            "rank": rank,
            "notes": notes,
            "used_for_champion_selection": False,
        }
        with self.history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def list_observations(self) -> list[dict[str, Any]]:
        if not self.history_path.exists():
            return []
        items: list[dict[str, Any]] = []
        for line in self.history_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                items.append(json.loads(line))
        return items
