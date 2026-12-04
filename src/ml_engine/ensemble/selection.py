from __future__ import annotations

import json
from typing import Any

from ml_engine.core.contracts import ChampionManifest
from ml_engine.core.enums import ChampionSourceType, ExperimentStatus, RunStatus
from ml_engine.core.exceptions import ArtifactError
from ml_engine.evaluation.metrics import is_better_score
from ml_engine.tracking.artifact_store import ArtifactStore, atomic_write_json


def select_and_promote_champion(
    artifact_store: ArtifactStore,
    run_id: str,
) -> ChampionManifest:
    run_manifest = artifact_store.load_run_manifest(run_id)
    direction = run_manifest.metric_direction
    metric_name = run_manifest.selected_metric

    candidates: list[dict[str, Any]] = []
    for exp in artifact_store.list_experiments(run_id):
        if exp.status not in {ExperimentStatus.COMPLETED, ExperimentStatus.IMPORTED}:
            continue
        if exp.selected_score is None:
            continue
        mpath = artifact_store.experiment_dir(run_id, exp.experiment_id) / "metrics.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
        candidates.append(
            {
                "source_type": ChampionSourceType.EXPERIMENT,
                "source_id": exp.experiment_id,
                "score": float(exp.selected_score),
                "validation_metrics": {k: float(v) for k, v in mdata.get("overall_metrics", {}).items()},
                "refs": {
                    "oof_predictions": f"experiments/{exp.experiment_id}/oof_predictions.parquet",
                    "test_predictions": f"experiments/{exp.experiment_id}/test_predictions.parquet",
                    "config": f"experiments/{exp.experiment_id}/config.json",
                },
            }
        )

    for ens in artifact_store.list_ensembles(run_id):
        mpath = artifact_store.ensemble_dir(run_id, ens.ensemble_id) / "ensemble_metrics.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
        candidates.append(
            {
                "source_type": ChampionSourceType.ENSEMBLE,
                "source_id": ens.ensemble_id,
                "score": float(ens.selected_score),
                "validation_metrics": {k: float(v) for k, v in mdata.get("overall_metrics", {}).items()},
                "refs": {
                    "oof_predictions": f"ensembles/{ens.ensemble_id}/oof_predictions.parquet",
                    "test_predictions": f"ensembles/{ens.ensemble_id}/test_predictions.parquet",
                    "config": f"ensembles/{ens.ensemble_id}/blend_config.json",
                },
            }
        )

    if not candidates:
        raise ArtifactError(f"No validated experiments or ensembles available for selection in run {run_id}")

    best = candidates[0]
    for item in candidates[1:]:
        if is_better_score(item["score"], best["score"], direction):
            best = item

    ensemble_report = {
        "run_id": run_id,
        "selected_metric": metric_name,
        "candidates_evaluated": len(candidates),
        "winner": {
            "source_type": best["source_type"].value,
            "source_id": best["source_id"],
            "score": best["score"],
        },
    }
    atomic_write_json(artifact_store.reports_dir(run_id) / "ensemble_comparison.json", ensemble_report)

    champion = artifact_store.promote_champion(
        run_id=run_id,
        source_type=best["source_type"],
        source_id=best["source_id"],
        selected_metric=metric_name,
        metric_direction=direction,
        selected_score=best["score"],
        validation_metrics=best["validation_metrics"],
        artifact_refs=best["refs"],
        rationale=f"Selected strictly by validated OOF {metric_name} ({best['score']:.6f})",
    )
    if run_manifest.status in {RunStatus.RUNNING, RunStatus.EVALUATED}:
        next_state = (
            RunStatus.ENSEMBLED if best["source_type"] == ChampionSourceType.ENSEMBLE else RunStatus.EVALUATED
        )
        artifact_store.transition_run_status(run_id, next_state, "Champion promoted")
    return champion
