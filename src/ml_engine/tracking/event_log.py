from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml_engine.core.contracts import utc_now_iso


class EventLog:
    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event_type: str, entity_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        record = {
            "timestamp": utc_now_iso(),
            "event_type": event_type,
            "entity_id": entity_id,
            "payload": payload or {},
        }
        line = json.dumps(record, sort_keys=True, default=str) + "\n"
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line)
        return record

    def read_all(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        events: list[dict[str, Any]] = []
        for raw_line in self.log_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.strip()
            if stripped:
                events.append(json.loads(stripped))
        return events
