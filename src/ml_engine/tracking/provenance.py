from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml_engine.core.contracts import sha256_file, utc_now_iso


class ProvenanceTracker:
    def __init__(self, provenance_path: Path) -> None:
        self.provenance_path = provenance_path
        self.provenance_path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        category: str,
        identifier: str,
        source: str,
        metadata: dict[str, Any] | None = None,
        file_path: Path | None = None,
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "recorded_at": utc_now_iso(),
            "category": category,
            "identifier": identifier,
            "source": source,
            "metadata": metadata or {},
        }
        if file_path is not None and file_path.exists() and file_path.is_file():
            entry["sha256"] = sha256_file(file_path)
            entry["size_bytes"] = file_path.stat().st_size
        with self.provenance_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        return entry

    def list_records(self) -> list[dict[str, Any]]:
        if not self.provenance_path.exists():
            return []
        records: list[dict[str, Any]] = []
        for line in self.provenance_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
        return records
