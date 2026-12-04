from __future__ import annotations

from pathlib import Path
from typing import Any

from ml_engine.competition_ops.rules import CompetitionRules
from ml_engine.core.contracts import utc_now_iso
from ml_engine.core.exceptions import ComplianceViolationError
from ml_engine.tracking.artifact_store import atomic_write_json


class ComplianceAuditor:
    def __init__(self, rules: CompetitionRules, report_path: Path | None = None) -> None:
        self.rules = rules
        self.report_path = report_path

    def verify_resource(
        self,
        resource_name: str,
        is_external_data: bool = False,
        uses_pretrained_weights: bool = False,
        license_name: str = "MIT",
    ) -> dict[str, Any]:
        violations: list[str] = []
        if is_external_data:
            if not self.rules.allow_external_data:
                violations.append(f"External dataset {resource_name!r} is prohibited by competition rules")
            elif self.rules.permitted_sources and resource_name not in self.rules.permitted_sources:
                violations.append(
                    f"External resource {resource_name!r} is not in permitted_sources {list(self.rules.permitted_sources)}"
                )
        if uses_pretrained_weights and not self.rules.allow_pretrained_weights:
            violations.append(f"Pretrained weights in {resource_name!r} are prohibited by competition rules")

        record = {
            "checked_at": utc_now_iso(),
            "resource_name": resource_name,
            "is_external_data": is_external_data,
            "uses_pretrained_weights": uses_pretrained_weights,
            "license": license_name,
            "compliant": len(violations) == 0,
            "violations": violations,
        }
        if self.report_path is not None:
            atomic_write_json(self.report_path, record)
        if violations:
            raise ComplianceViolationError("; ".join(violations), details=record)
        return record
