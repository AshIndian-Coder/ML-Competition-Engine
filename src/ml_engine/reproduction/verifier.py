from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ml_engine.core.config import CompetitionConfig
from ml_engine.core.contracts import (
    DatasetManifest,
    ReproductionManifest,
    VerificationReport,
    sha256_file,
)
from ml_engine.core.enums import ChampionSourceType
from ml_engine.core.exceptions import ReproductionVerificationError
from ml_engine.data.io import LoadedDatasetBundle
from ml_engine.data.manifest import build_dataset_manifest
from ml_engine.evaluation.evaluator import evaluate_cv_predictions
from ml_engine.inference.predictor import InferencePredictor
from ml_engine.problem.spec import build_problem_spec
from ml_engine.submission.builder import format_submission_dataframe
from ml_engine.tracking.artifact_store import ArtifactStore
from ml_engine.workers.protocol import safe_extract_zip


def verify_reproduction_bundle(
    artifact_store: ArtifactStore,
    run_id: str,
    bundle_id: str,
    bundle: LoadedDatasetBundle,
    competition_config: CompetitionConfig,
    root_dir: Path,
    strict: bool = True,
) -> VerificationReport:
    bdir = artifact_store.bundle_dir(run_id, bundle_id)
    zip_path = bdir / "reproduction_bundle.zip"
    mpath = bdir / "reproduction_manifest.json"
    if not zip_path.exists() or not mpath.exists():
        raise ReproductionVerificationError(f"Reproduction bundle missing in {bdir}")

    repro_manifest = ReproductionManifest.model_validate(json.loads(mpath.read_text(encoding="utf-8")))
    errors: list[str] = []
    compared: list[str] = []
    max_oof_diff = 0.0
    max_test_diff = 0.0
    metric_diff = 0.0

    with tempfile.TemporaryDirectory(prefix="ml_repro_verify_") as tmp_str:
        tmp_dir = Path(tmp_str)
        safe_extract_zip(zip_path, tmp_dir)

        for rel_arc, expected_sha in repro_manifest.included_files.items():
            extracted_file = tmp_dir / rel_arc
            if not extracted_file.exists():
                errors.append(f"Missing bundled file: {rel_arc}")
                continue
            if sha256_file(extracted_file) != expected_sha:
                errors.append(f"Checksum mismatch for bundled file: {rel_arc}")
        compared.append("bundle_file_checksums")

        actual_ds = build_dataset_manifest(bundle, competition_config, root_dir)
        if actual_ds.dataset_hash != repro_manifest.dataset_hash:
            errors.append(f"Dataset hash mismatch: {actual_ds.dataset_hash} != {repro_manifest.dataset_hash}")
        compared.append("dataset_hash")

        isolated_runs_root = tmp_dir / "isolated_artifacts"
        isolated_run_dir = isolated_runs_root / "runs" / run_id
        isolated_run_dir.parent.mkdir(parents=True, exist_ok=True)
        import shutil

        shutil.copytree(tmp_dir / "run", isolated_run_dir)
        isolated_store = ArtifactStore(isolated_runs_root)

        ds_manifest = DatasetManifest.model_validate(
            json.loads((isolated_run_dir / "data" / "dataset_manifest.json").read_text(encoding="utf-8"))
        )
        problem = build_problem_spec(competition_config, ds_manifest)
        pred_cols = problem.prediction_column_names()

        if repro_manifest.source_type == ChampionSourceType.EXPERIMENT:
            src_dir = isolated_store.experiment_dir(run_id, repro_manifest.source_id)
        else:
            src_dir = isolated_store.ensemble_dir(run_id, repro_manifest.source_id)

        stored_oof = pd.read_parquet(src_dir / "oof_predictions.parquet")
        stored_test = pd.read_parquet(src_dir / "test_predictions.parquet")

        eval_check = evaluate_cv_predictions(stored_oof, bundle.train_df, problem)
        metric_diff = abs(float(eval_check.selected_score) - float(repro_manifest.expected_score))
        if not np.isclose(
            eval_check.selected_score,
            repro_manifest.expected_score,
            rtol=repro_manifest.rtol,
            atol=repro_manifest.atol,
        ):
            errors.append(
                f"Recomputed OOF metric {eval_check.selected_score} differs from expected {repro_manifest.expected_score}"
            )
        compared.append("oof_metric_recomputation")

        predictor = InferencePredictor(isolated_store)
        reproduced_test = predictor.predict_champion(run_id, bundle, problem)
        test_ids = stored_test["sample_id"].astype(str).tolist()
        s_mat = (
            stored_test.set_index(stored_test["sample_id"].astype(str))
            .loc[test_ids][pred_cols]
            .to_numpy(dtype=np.float64)
        )
        r_mat = (
            reproduced_test.set_index(reproduced_test["sample_id"].astype(str))
            .loc[test_ids][pred_cols]
            .to_numpy(dtype=np.float64)
        )
        max_test_diff = float(np.max(np.abs(s_mat - r_mat))) if s_mat.size else 0.0
        if not np.allclose(s_mat, r_mat, rtol=repro_manifest.rtol, atol=repro_manifest.atol):
            errors.append(f"Reproduced test predictions exceed tolerance: max_abs_diff={max_test_diff}")
        compared.append("champion_model_test_inference")

        if repro_manifest.submission_id is not None:
            reproduced_sub = format_submission_dataframe(
                reproduced_test,
                competition_config,
                problem,
                bundle.sample_submission_df,
            )
            orig_sub_csv = (
                isolated_store.submission_dir(run_id, repro_manifest.submission_id) / "submission.csv"
            )
            if orig_sub_csv.exists():
                orig_sub_df = pd.read_csv(orig_sub_csv)
                tcols = [c for c in orig_sub_df.columns if c != competition_config.submission.id_column]
                if pd.api.types.is_numeric_dtype(orig_sub_df[tcols[0]]):
                    o_vals = orig_sub_df[tcols].to_numpy(dtype=np.float64)
                    n_vals = reproduced_sub[tcols].to_numpy(dtype=np.float64)
                    if not np.allclose(o_vals, n_vals, rtol=repro_manifest.rtol, atol=repro_manifest.atol):
                        errors.append("Reproduced submission numeric values differ beyond tolerance")
                else:
                    if not orig_sub_df.equals(reproduced_sub):
                        errors.append("Reproduced discrete submission labels differ from original")
                compared.append("submission_reproduction")

    verified = len(errors) == 0
    report = VerificationReport(
        bundle_id=bundle_id,
        run_id=run_id,
        verified=verified,
        compared_artifacts=compared,
        max_oof_abs_diff=round(max_oof_diff, 10),
        max_test_abs_diff=round(max_test_diff, 10),
        metric_diff=round(metric_diff, 10),
        rtol=repro_manifest.rtol,
        atol=repro_manifest.atol,
        errors=errors,
    )
    artifact_store.save_verification_report(run_id, bundle_id, report)
    if strict and not verified:
        raise ReproductionVerificationError(
            f"Reproduction verification failed: {'; '.join(errors)}",
            details={"errors": errors},
        )
    return report
