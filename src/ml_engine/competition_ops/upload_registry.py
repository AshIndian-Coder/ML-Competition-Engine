from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml_engine.core.contracts import sha256_file, utc_now_iso
from ml_engine.core.exceptions import ArtifactError, ComplianceViolationError


class UploadRegistry:
    def __init__(self, registry_path: Path, max_daily_submissions: int = 5) -> None:
        self.registry_path = registry_path
        self.max_daily_submissions = max_daily_submissions
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)

    def list_uploads(self) -> list[dict[str, Any]]:
        if not self.registry_path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line in self.registry_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(json.loads(line))
        return entries

    def uploads_today_count(self, reference_day: str | None = None) -> int:
        day_prefix = reference_day or datetime.now(UTC).strftime("%Y-%m-%d")
        return sum(
            1 for item in self.list_uploads() if str(item.get("uploaded_at", "")).startswith(day_prefix)
        )

    def record_upload(
        self,
        run_id: str,
        submission_id: str,
        submission_csv_path: Path,
        notes: str = "",
        uploaded_at: str | None = None,
    ) -> dict[str, Any]:
        if not submission_csv_path.exists():
            raise ArtifactError(f"Submission file missing: {submission_csv_path}")
        stamp = uploaded_at or utc_now_iso()
        day_prefix = stamp[:10]
        if self.uploads_today_count(day_prefix) >= self.max_daily_submissions:
            raise ComplianceViolationError(
                f"Daily submission upload limit ({self.max_daily_submissions}) reached for {day_prefix}"
            )
        entry = {
            "run_id": run_id,
            "submission_id": submission_id,
            "file_sha256": sha256_file(submission_csv_path),
            "uploaded_at": stamp,
            "notes": notes,
        }
        with self.registry_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry
