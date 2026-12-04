from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml_engine.core.enums import ExperimentStatus
from ml_engine.core.exceptions import EnsembleCompatibilityError
from ml_engine.problem.spec import ProblemSpec
from ml_engine.tracking.artifact_store import ArtifactStore


@dataclass
class AlignedPredictionBundle:
    experiment_ids: list[str]
    model_families: list[str]
    dataset_hash: str
    split_hash: str
    oof_sample_ids: list[str]
    oof_folds: np.ndarray
    test_sample_ids: list[str]
    prediction_columns: list[str]
    oof_matrices: list[np.ndarray]
    test_matrices: list[np.ndarray]


def align_experiment_predictions(
    artifact_store: ArtifactStore,
    run_id: str,
    experiment_ids: list[str],
    problem: ProblemSpec,
) -> AlignedPredictionBundle:
    if len(experiment_ids) < 2:
        raise EnsembleCompatibilityError("At least 2 experiments are required for ensemble alignment")

    expected_cols = problem.prediction_column_names()
    manifests = [artifact_store.load_experiment_manifest(run_id, eid) for eid in experiment_ids]
    for m in manifests:
        if m.status not in {ExperimentStatus.COMPLETED, ExperimentStatus.IMPORTED}:
            raise EnsembleCompatibilityError(
                f"Experiment {m.experiment_id} has status {m.status}, cannot be ensembled"
            )

    ds_hashes = {m.dataset_hash for m in manifests}
    if len(ds_hashes) != 1:
        raise EnsembleCompatibilityError(f"Incompatible dataset hashes across experiments: {ds_hashes}")
    split_hashes = {m.split_hash for m in manifests}
    if len(split_hashes) != 1:
        raise EnsembleCompatibilityError(f"Incompatible split hashes across experiments: {split_hashes}")

    canonical_oof_ids: list[str] | None = None
    canonical_folds: np.ndarray | None = None
    canonical_test_ids: list[str] | None = None
    oof_matrices: list[np.ndarray] = []
    test_matrices: list[np.ndarray] = []

    for exp_id in experiment_ids:
        exp_dir = artifact_store.experiment_dir(run_id, exp_id)
        oof_df = pd.read_parquet(exp_dir / "oof_predictions.parquet")
        test_df = pd.read_parquet(exp_dir / "test_predictions.parquet")

        actual_oof_cols = [c for c in oof_df.columns if c not in {"sample_id", "fold"}]
        actual_test_cols = [c for c in test_df.columns if c not in {"sample_id", "row_order"}]
        if actual_oof_cols != expected_cols or actual_test_cols != expected_cols:
            raise EnsembleCompatibilityError(
                f"Experiment {exp_id} prediction columns {actual_oof_cols} != expected {expected_cols}"
            )

        oof_ids = oof_df["sample_id"].astype(str).tolist()
        test_ids = test_df["sample_id"].astype(str).tolist()

        if canonical_oof_ids is None or canonical_folds is None or canonical_test_ids is None:
            canonical_oof_ids = oof_ids
            canonical_folds = oof_df["fold"].to_numpy(dtype=np.int64)
            canonical_test_ids = test_ids
            oof_matrices.append(oof_df[expected_cols].to_numpy(dtype=np.float64))
            test_matrices.append(test_df[expected_cols].to_numpy(dtype=np.float64))
        else:
            if set(oof_ids) != set(canonical_oof_ids) or len(oof_ids) != len(canonical_oof_ids):
                raise EnsembleCompatibilityError(f"OOF sample ID mismatch in experiment {exp_id}")
            if set(test_ids) != set(canonical_test_ids) or len(test_ids) != len(canonical_test_ids):
                raise EnsembleCompatibilityError(f"Test sample ID mismatch in experiment {exp_id}")

            aligned_oof = oof_df.set_index(oof_df["sample_id"].astype(str)).loc[canonical_oof_ids]
            if not np.array_equal(aligned_oof["fold"].to_numpy(dtype=np.int64), canonical_folds):
                raise EnsembleCompatibilityError(f"Fold assignment mismatch in experiment {exp_id}")

            aligned_test = test_df.set_index(test_df["sample_id"].astype(str)).loc[canonical_test_ids]
            oof_matrices.append(aligned_oof[expected_cols].to_numpy(dtype=np.float64))
            test_matrices.append(aligned_test[expected_cols].to_numpy(dtype=np.float64))

    return AlignedPredictionBundle(
        experiment_ids=list(experiment_ids),
        model_families=[m.model_family for m in manifests],
        dataset_hash=manifests[0].dataset_hash,
        split_hash=manifests[0].split_hash,
        oof_sample_ids=canonical_oof_ids or [],
        oof_folds=canonical_folds if canonical_folds is not None else np.array([], dtype=np.int64),
        test_sample_ids=canonical_test_ids or [],
        prediction_columns=expected_cols,
        oof_matrices=oof_matrices,
        test_matrices=test_matrices,
    )
