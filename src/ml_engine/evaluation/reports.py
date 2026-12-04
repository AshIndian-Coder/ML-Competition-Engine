from __future__ import annotations

import json
from typing import Any

from ml_engine.core.contracts import utc_now_iso
from ml_engine.core.enums import ExperimentStatus, MetricDirection
from ml_engine.tracking.artifact_store import ArtifactStore, atomic_write_json


def build_model_comparison_report(artifact_store: ArtifactStore, run_id: str) -> dict[str, Any]:
    run_manifest = artifact_store.load_run_manifest(run_id)
    reverse = run_manifest.metric_direction == MetricDirection.MAXIMIZE
    rows: list[dict[str, Any]] = []
    for exp in artifact_store.list_experiments(run_id):
        if exp.status not in {ExperimentStatus.COMPLETED, ExperimentStatus.IMPORTED}:
            continue
        metrics_path = artifact_store.experiment_dir(run_id, exp.experiment_id) / "metrics.json"
        metrics_data = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        rows.append(
            {
                "experiment_id": exp.experiment_id,
                "worker_id": exp.worker_id,
                "model_family": exp.model_family,
                "status": exp.status.value,
                "selected_metric": run_manifest.selected_metric,
                "selected_score": exp.selected_score,
                "fold_score_std": metrics_data.get("fold_score_std", 0.0),
                "execution_seconds": exp.execution_seconds,
            }
        )
    rows.sort(
        key=lambda item: float(item["selected_score"]) if item["selected_score"] is not None else 0.0,
        reverse=reverse,
    )
    report = {
        "generated_at": utc_now_iso(),
        "run_id": run_id,
        "selected_metric": run_manifest.selected_metric,
        "metric_direction": run_manifest.metric_direction.value,
        "experiment_count": len(rows),
        "ranking": rows,
    }
    atomic_write_json(artifact_store.reports_dir(run_id) / "model_comparison.json", report)
    return report


def build_run_summary(artifact_store: ArtifactStore, run_id: str) -> dict[str, Any]:
    run_manifest = artifact_store.load_run_manifest(run_id)
    experiments = artifact_store.list_experiments(run_id)
    ensembles = artifact_store.list_ensembles(run_id)
    champion_info: dict[str, Any] | None = None
    if artifact_store.champion_manifest_path(run_id).exists():
        champion_info = artifact_store.load_champion(run_id).model_dump(mode="json")
    submissions_dir = artifact_store.submissions_dir(run_id)
    submission_ids = (
        sorted(p.name for p in submissions_dir.iterdir() if p.is_dir()) if submissions_dir.exists() else []
    )
    summary = {
        "generated_at": utc_now_iso(),
        "run_id": run_id,
        "competition_id": run_manifest.competition_id,
        "status": run_manifest.status.value,
        "selected_metric": run_manifest.selected_metric,
        "metric_direction": run_manifest.metric_direction.value,
        "total_experiments": len(experiments),
        "completed_experiments": sum(
            1 for e in experiments if e.status in {ExperimentStatus.COMPLETED, ExperimentStatus.IMPORTED}
        ),
        "total_ensembles": len(ensembles),
        "champion": champion_info,
        "submissions": submission_ids,
    }
    atomic_write_json(artifact_store.reports_dir(run_id) / "run_summary.json", summary)
    return summary
