from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.core.config import CompetitionConfig
from ml_engine.core.contracts import (
    SubmissionManifest,
    SubmissionSchemaSpec,
    SubmissionValidationReport,
    generate_id,
)
from ml_engine.core.enums import ChampionSourceType, RunStatus, TaskType
from ml_engine.core.exceptions import SubmissionValidationError
from ml_engine.problem.spec import ProblemSpec
from ml_engine.submission.validator import validate_submission_dataframe
from ml_engine.tracking.artifact_store import ArtifactStore


def format_submission_dataframe(
    test_pred_df: pd.DataFrame,
    competition: CompetitionConfig,
    problem: ProblemSpec,
    sample_submission_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    sub_id_col = competition.submission.id_column
    sub_target_cols = list(competition.submission.target_columns)
    pred_cols = problem.prediction_column_names()

    if sample_submission_df is not None:
        ordered_ids = sample_submission_df[sub_id_col].astype(str).tolist()
        id_values = sample_submission_df[sub_id_col].tolist()
        sub_target_cols = [c for c in sample_submission_df.columns if c != sub_id_col]
    else:
        ordered_ids = test_pred_df["sample_id"].astype(str).tolist()
        id_values = test_pred_df["sample_id"].tolist()

    indexed = test_pred_df.set_index(test_pred_df["sample_id"].astype(str))
    missing_ids = [sid for sid in ordered_ids if sid not in indexed.index]
    if missing_ids:
        raise SubmissionValidationError(
            f"Test predictions missing {len(missing_ids)} sample IDs required by submission contract"
        )
    aligned = indexed.loc[ordered_ids]
    mat = aligned[pred_cols].to_numpy(dtype=np.float64)

    out = pd.DataFrame({sub_id_col: id_values})
    if problem.task_type == TaskType.REGRESSION:
        out[sub_target_cols[0]] = mat[:, 0]
        return out

    if problem.task_type == TaskType.MULTILABEL:
        for idx, tcol in enumerate(sub_target_cols):
            if competition.submission.probabilities:
                out[tcol] = mat[:, idx]
            else:
                out[tcol] = (mat[:, idx] >= 0.5).astype(int)
        return out

    if problem.task_type == TaskType.BINARY:
        if competition.submission.probabilities:
            if len(sub_target_cols) == 1:
                out[sub_target_cols[0]] = mat[:, 1]
            else:
                for idx, tcol in enumerate(sub_target_cols):
                    out[tcol] = mat[:, idx]
        else:
            pred_idx = np.argmax(mat, axis=1)
            labels = [problem.class_ordering[int(i)] for i in pred_idx]
            if all(lbl.isdigit() for lbl in problem.class_ordering):
                out[sub_target_cols[0]] = [int(lbl) for lbl in labels]
            else:
                out[sub_target_cols[0]] = labels
        return out

    if competition.submission.probabilities and len(sub_target_cols) == len(problem.class_ordering):
        for idx, tcol in enumerate(sub_target_cols):
            out[tcol] = mat[:, idx]
    else:
        pred_idx = np.argmax(mat, axis=1)
        labels = [problem.class_ordering[int(i)] for i in pred_idx]
        if all(lbl.isdigit() for lbl in problem.class_ordering):
            out[sub_target_cols[0]] = [int(lbl) for lbl in labels]
        else:
            out[sub_target_cols[0]] = labels
    return out


def build_and_record_submission(
    artifact_store: ArtifactStore,
    run_id: str,
    competition: CompetitionConfig,
    problem: ProblemSpec,
    expected_test_ids: list[str],
    sample_submission_df: pd.DataFrame | None = None,
    source_type: ChampionSourceType | None = None,
    source_id: str | None = None,
    output_submissions_dir: Path | None = None,
    submission_id: str | None = None,
    strict: bool = True,
) -> tuple[str, Path, SubmissionValidationReport]:
    if source_type is None or source_id is None:
        champion = artifact_store.load_champion(run_id)
        resolved_type = champion.source_type
        resolved_id = champion.source_id
    else:
        resolved_type = source_type
        resolved_id = source_id

    if resolved_type == ChampionSourceType.EXPERIMENT:
        pred_path = artifact_store.experiment_dir(run_id, resolved_id) / "test_predictions.parquet"
        config_ref = f"experiments/{resolved_id}/config.json"
    else:
        pred_path = artifact_store.ensemble_dir(run_id, resolved_id) / "test_predictions.parquet"
        config_ref = f"ensembles/{resolved_id}/blend_config.json"

    test_pred_df = pd.read_parquet(pred_path)
    sub_df = format_submission_dataframe(test_pred_df, competition, problem, sample_submission_df)

    sub_id = submission_id or generate_id("SUB")
    report = validate_submission_dataframe(
        submission_id=sub_id,
        submission_df=sub_df,
        competition=competition,
        problem=problem,
        expected_ids=expected_test_ids,
        sample_submission_df=sample_submission_df,
        strict=False,
    )

    ds_manifest = artifact_store.load_dataset_manifest(run_id)
    target_cols = [c for c in sub_df.columns if c != competition.submission.id_column]
    schema_spec = SubmissionSchemaSpec(
        id_column=competition.submission.id_column,
        target_columns=target_cols,
        expected_rows=len(expected_test_ids),
        probabilities_required=competition.submission.probabilities,
        allow_nan=False,
    )
    manifest = SubmissionManifest(
        submission_id=sub_id,
        run_id=run_id,
        source_type=resolved_type,
        source_id=resolved_id,
        dataset_hash=ds_manifest.dataset_hash,
        file_sha256="",
        schema_spec=schema_spec,
        config_ref=config_ref,
        is_valid=report.is_valid,
    )
    sdir = artifact_store.save_submission_record(
        run_id=run_id,
        submission_id=sub_id,
        submission_df=sub_df,
        manifest=manifest,
        validation_report=report,
    )

    if strict and not report.is_valid:
        raise SubmissionValidationError(
            f"Submission {sub_id} failed validation: {'; '.join(report.errors)}",
            details={"submission_id": sub_id, "errors": report.errors},
        )

    if report.is_valid and output_submissions_dir is not None:
        output_submissions_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sdir / "submission.csv", output_submissions_dir / f"{sub_id}.csv")

    run_manifest = artifact_store.load_run_manifest(run_id)
    if report.is_valid and run_manifest.status in {
        RunStatus.RUNNING,
        RunStatus.EVALUATED,
        RunStatus.ENSEMBLED,
    }:
        artifact_store.transition_run_status(run_id, RunStatus.COMPLETED, f"Validated submission {sub_id}")

    return sub_id, sdir, report
