from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from ml_engine.core.config import CompetitionConfig
from ml_engine.core.contracts import (
    IncomingWorkerManifest,
    ModelManifest,
    WorkerImportReport,
    sha256_file,
)
from ml_engine.core.enums import ExperimentStatus, PackageDirection
from ml_engine.core.exceptions import (
    ChecksumMismatchError,
    DataValidationError,
    SecurityViolationError,
    SplitCompatibilityError,
    WorkerPackageError,
)
from ml_engine.evaluation.oof import validate_oof_predictions, validate_test_predictions
from ml_engine.problem.spec import build_problem_spec
from ml_engine.tracking.artifact_store import ArtifactStore, atomic_write_json
from ml_engine.tracking.experiment_store import ExperimentStore
from ml_engine.workers.protocol import (
    INCOMING_REQUIRED_PATHS,
    safe_extract_zip,
    verify_checksums_file,
)


def _stage_incoming_package(
    source_path: Path,
    incoming_root: Path,
) -> Path:
    incoming_root.mkdir(parents=True, exist_ok=True)
    if source_path.is_file():
        pkg_name = source_path.stem
        staged = incoming_root / pkg_name
        if staged.exists():
            shutil.rmtree(staged)
        return safe_extract_zip(source_path, staged)
    if not source_path.is_dir():
        raise WorkerPackageError(f"Incoming package source does not exist: {source_path}")
    resolved_src = source_path.resolve()
    if resolved_src.parent == incoming_root.resolve():
        return resolved_src
    staged = incoming_root / resolved_src.name
    if not staged.exists():
        shutil.copytree(resolved_src, staged)
    return staged


def import_worker_package(
    artifact_store: ArtifactStore,
    run_id: str,
    package_source: Path,
    competition_config: CompetitionConfig,
    expected_test_ids: list[str],
    strict: bool = True,
) -> WorkerImportReport:
    artifact_store.ensure_base_dirs()
    staged_dir = _stage_incoming_package(package_source, artifact_store.incoming_root)
    package_id = staged_dir.name

    checks: dict[str, bool] = {
        "required_files": False,
        "checksums": False,
        "direction_incoming": False,
        "run_id_match": False,
        "known_experiment": False,
        "dataset_hash_match": False,
        "split_hash_match": False,
        "oof_valid": False,
        "test_predictions_valid": False,
        "models_verified": True,
    }
    rejected_files: list[str] = []
    reasons: list[str] = []
    worker_id = "UNKNOWN_WORKER"
    platform_val = None

    try:
        missing_req = [rel for rel in INCOMING_REQUIRED_PATHS if not (staged_dir / rel).exists()]
        if missing_req:
            rejected_files.extend(missing_req)
            raise WorkerPackageError(f"Incoming package missing required files: {missing_req}")
        checks["required_files"] = True

        verify_checksums_file(staged_dir)
        checks["checksums"] = True

        raw_w_manifest = json.loads((staged_dir / "worker_manifest.json").read_text(encoding="utf-8"))
        if raw_w_manifest.get("direction") != PackageDirection.INCOMING.value:
            raise WorkerPackageError("Package is not an incoming worker result package")
        w_manifest = IncomingWorkerManifest.model_validate(raw_w_manifest)
        worker_id = w_manifest.worker_id
        platform_val = w_manifest.platform
        checks["direction_incoming"] = True

        if w_manifest.run_id != run_id:
            raise WorkerPackageError(
                f"Package run_id {w_manifest.run_id!r} does not match target run {run_id!r}"
            )
        checks["run_id_match"] = True

        if len(w_manifest.experiment_ids) != 1:
            raise WorkerPackageError("Incoming package must reference exactly one experiment_id")
        exp_id = w_manifest.experiment_ids[0]

        known_ids = {exp.experiment_id for exp in artifact_store.list_experiments(run_id)}
        if exp_id not in known_ids:
            raise WorkerPackageError(f"Unknown experiment ID {exp_id!r} for run {run_id!r}")
        checks["known_experiment"] = True

        existing_exp = artifact_store.load_experiment_manifest(run_id, exp_id)
        w_refs_path = artifact_store.worker_dir(run_id, worker_id) / "experiment_refs.json"
        if w_refs_path.exists():
            existing_refs = json.loads(w_refs_path.read_text(encoding="utf-8"))
            if (
                package_id in existing_refs.get("package_ids", [])
                and existing_exp.status == ExperimentStatus.IMPORTED
            ):
                exp_dir = artifact_store.experiment_dir(run_id, exp_id)
                existing_oof = exp_dir / "oof_predictions.parquet"
                incoming_oof = staged_dir / "predictions" / "oof_predictions.parquet"
                if existing_oof.exists() and sha256_file(existing_oof) == sha256_file(incoming_oof):
                    return WorkerImportReport(
                        package_id=package_id,
                        worker_id=worker_id,
                        run_id=run_id,
                        status="already_imported",
                        checksum_verified=True,
                        compatibility_checks={k: True for k in checks},
                        accepted_experiment_ids=[exp_id],
                        idempotent_skip=True,
                    )

        ds_manifest = artifact_store.load_dataset_manifest(run_id)
        split_manifest = artifact_store.load_split_manifest(run_id)
        fold_assignments = artifact_store.load_fold_assignments(run_id)

        if w_manifest.dataset_hash != ds_manifest.dataset_hash:
            raise SplitCompatibilityError(
                f"Incompatible dataset hash: package={w_manifest.dataset_hash}, run={ds_manifest.dataset_hash}"
            )
        checks["dataset_hash_match"] = True

        if w_manifest.split_hash != split_manifest.split_hash:
            raise SplitCompatibilityError(
                f"Incompatible split hash: package={w_manifest.split_hash}, run={split_manifest.split_hash}"
            )
        checks["split_hash_match"] = True

        problem = build_problem_spec(competition_config, ds_manifest)
        oof_df = pd.read_parquet(staged_dir / "predictions" / "oof_predictions.parquet")
        test_df = pd.read_parquet(staged_dir / "predictions" / "test_predictions.parquet")

        validate_oof_predictions(oof_df, fold_assignments, problem)
        checks["oof_valid"] = True

        validate_test_predictions(test_df, expected_test_ids, problem)
        checks["test_predictions_valid"] = True

        incoming_model_manifest_path = staged_dir / "models" / "model_manifest.json"
        parsed_model_manifest: ModelManifest | None = None
        if incoming_model_manifest_path.exists():
            parsed_model_manifest = ModelManifest.model_validate(
                json.loads(incoming_model_manifest_path.read_text(encoding="utf-8"))
            )
            for mf in parsed_model_manifest.files:
                mfile = staged_dir / "models" / "model_artifacts" / mf.filename
                if not mfile.exists() or sha256_file(mfile) != mf.sha256:
                    checks["models_verified"] = False
                    rejected_files.append(f"models/model_artifacts/{mf.filename}")
                    raise ChecksumMismatchError(f"Model file checksum mismatch: {mf.filename}")

        exp_dir = artifact_store.experiment_dir(run_id, exp_id)
        env_payload = json.loads((staged_dir / "environment.json").read_text(encoding="utf-8"))
        metrics_payload = json.loads((staged_dir / "metrics.json").read_text(encoding="utf-8"))
        exp_cfg = json.loads((staged_dir / "experiment_config.json").read_text(encoding="utf-8"))
        fold_metrics_path = staged_dir / "predictions" / "fold_metrics.parquet"
        fold_metrics_df = (
            pd.read_parquet(fold_metrics_path)
            if fold_metrics_path.exists()
            else pd.DataFrame([{"fold": 0, problem.metric: metrics_payload.get("selected_score", 0.0)}])
        )

        atomic_write_json(exp_dir / "config.json", exp_cfg)
        refs = artifact_store.save_experiment_outputs(
            run_id=run_id,
            experiment_id=exp_id,
            metrics_payload=metrics_payload,
            fold_metrics_df=fold_metrics_df,
            oof_df=oof_df,
            test_df=test_df,
            model_manifest=parsed_model_manifest,
        )
        if (staged_dir / "models" / "model_artifacts").exists():
            shutil.copytree(
                staged_dir / "models",
                exp_dir / "model",
                dirs_exist_ok=True,
            )
        if (staged_dir / "preprocessing").exists():
            shutil.copytree(
                staged_dir / "preprocessing",
                exp_dir / "preprocessing",
                dirs_exist_ok=True,
            )
        if (staged_dir / "checkpoints").exists():
            shutil.copytree(
                staged_dir / "checkpoints",
                exp_dir / "checkpoints",
                dirs_exist_ok=True,
            )
        if (staged_dir / "logs").exists():
            shutil.copytree(staged_dir / "logs", exp_dir / "logs", dirs_exist_ok=True)

        exp_store = ExperimentStore(artifact_store)
        selected_score = float(metrics_payload["selected_score"])
        exp_store.mark_completed(
            run_id=run_id,
            experiment_id=exp_id,
            selected_score=selected_score,
            execution_seconds=float(metrics_payload.get("execution_seconds", 0.0)),
            artifact_refs=refs,
            status=ExperimentStatus.IMPORTED,
        )

        report = WorkerImportReport(
            package_id=package_id,
            worker_id=worker_id,
            run_id=run_id,
            status="accepted",
            checksum_verified=True,
            compatibility_checks=checks,
            accepted_experiment_ids=[exp_id],
        )
        artifact_store.record_worker_import(
            run_id=run_id,
            worker_id=worker_id,
            platform=platform_val,
            environment=env_payload,
            report=report,
            artifact_refs={exp_id: f"experiments/{exp_id}"},
        )
        artifact_store.event_log(run_id).emit(
            "worker_package_imported",
            package_id,
            {"worker_id": worker_id, "experiment_id": exp_id, "score": selected_score},
        )
        return report

    except (
        WorkerPackageError,
        ChecksumMismatchError,
        SecurityViolationError,
        SplitCompatibilityError,
        DataValidationError,
    ) as exc:
        reasons.append(str(exc))
        if hasattr(exc, "details") and "corrupted_or_unlisted_files" in exc.details:
            rejected_files.extend(exc.details["corrupted_or_unlisted_files"])
        report = WorkerImportReport(
            package_id=package_id,
            worker_id=worker_id,
            run_id=run_id,
            status="rejected",
            checksum_verified=checks["checksums"],
            compatibility_checks=checks,
            rejected_files=sorted(set(rejected_files)),
            rejection_reasons=reasons,
            accepted_experiment_ids=[],
        )
        if worker_id != "UNKNOWN_WORKER" and platform_val is not None:
            artifact_store.record_worker_import(
                run_id=run_id,
                worker_id=worker_id,
                platform=platform_val,
                environment={},
                report=report,
            )
        if strict:
            raise
        return report
