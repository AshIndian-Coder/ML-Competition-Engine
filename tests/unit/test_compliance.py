from __future__ import annotations

from pathlib import Path

import pytest

from ml_engine.competition_ops.compliance import ComplianceAuditor
from ml_engine.competition_ops.leaderboard_history import LeaderboardHistory
from ml_engine.competition_ops.rules import CompetitionRules
from ml_engine.competition_ops.upload_registry import UploadRegistry
from ml_engine.core.config import CompetitionOpsConfig
from ml_engine.core.exceptions import ComplianceViolationError


@pytest.mark.unit
def test_compliance_upload_quota_and_leaderboard_isolation(tmp_path: Path) -> None:
    ops_cfg = CompetitionOpsConfig(
        max_daily_submissions=2,
        allow_external_data=False,
        allow_pretrained_weights=False,
    )
    rules = CompetitionRules.from_config(ops_cfg)
    auditor = ComplianceAuditor(rules, report_path=tmp_path / "compliance.json")

    ok = auditor.verify_resource("lightgbm", is_external_data=False, uses_pretrained_weights=False)
    assert ok["compliant"] is True

    with pytest.raises(ComplianceViolationError):
        auditor.verify_resource("external_scraped_csv", is_external_data=True)

    with pytest.raises(ComplianceViolationError):
        auditor.verify_resource("imagenet_weights", uses_pretrained_weights=True)

    dummy_sub = tmp_path / "sub.csv"
    dummy_sub.write_text("id,target\n1,0.5\n", encoding="utf-8")
    uploads = UploadRegistry(tmp_path / "uploads.jsonl", max_daily_submissions=2)
    uploads.record_upload("RUN_1", "SUB_1", dummy_sub, uploaded_at="2026-11-30T08:00:00+00:00")
    uploads.record_upload("RUN_1", "SUB_2", dummy_sub, uploaded_at="2026-11-30T09:00:00+00:00")
    with pytest.raises(ComplianceViolationError):
        uploads.record_upload("RUN_1", "SUB_3", dummy_sub, uploaded_at="2026-11-30T10:00:00+00:00")

    lb = LeaderboardHistory(tmp_path / "lb.jsonl")
    obs = lb.record_observation("RUN_1", "SUB_1", public_score=0.912, metric="roc_auc", rank=12)
    assert obs["used_for_champion_selection"] is False
    assert len(lb.list_observations()) == 1
