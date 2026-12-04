from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

import ml_engine
from ml_engine.core.contracts import (
    IncomingWorkerManifest,
    InputSpec,
    ModelManifest,
    OutgoingPackageManifest,
    generate_id,
)
from ml_engine.core.enums import WorkerPlatform
from ml_engine.runtime.environment import capture_environment, detect_code_version
from ml_engine.tracking.artifact_store import (
    ArtifactStore,
    atomic_write_json,
    atomic_write_parquet,
    atomic_write_text,
)
from ml_engine.tracking.experiment_store import ExperimentStore
from ml_engine.workers.protocol import verify_input_spec_portability, write_checksums_file


def _bundle_engine_source(bootstrap_dist_dir: Path) -> Path:
    bootstrap_dist_dir.mkdir(parents=True, exist_ok=True)
    pkg_root = Path(ml_engine.__file__).resolve().parent
    archive_path = bootstrap_dist_dir / "ml_engine_src.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py_file in sorted(pkg_root.rglob("*.py")):
            rel = Path("ml_engine") / py_file.relative_to(pkg_root)
            zf.write(py_file, arcname=rel.as_posix())
    return archive_path


def _sanitize_portable_config(resolved_config: dict[str, Any]) -> dict[str, Any]:
    import copy

    portable = copy.deepcopy(resolved_config)
    engine_sec = portable.get("engine", {})
    if "paths" in engine_sec:
        engine_sec["paths"] = {
            "data_dir": "data",
            "artifacts_dir": "artifacts",
            "outputs_dir": "outputs",
        }
    comp_sec = engine_sec.get("competition", {})
    ds_sec = comp_sec.get("dataset", {})
    for path_key in (
        "train_path",
        "test_path",
        "sample_submission_path",
        "image_dir",
        "signal_path",
        "test_signal_path",
    ):
        val = ds_sec.get(path_key)
        if isinstance(val, str) and val:
            ds_sec[path_key] = os.path.basename(val.rstrip("/\\"))
    return portable


def export_outgoing_package(
    artifact_store: ArtifactStore,
    run_id: str,
    experiment_id: str,
    destination_worker_id: str,
    destination_platform: WorkerPlatform = WorkerPlatform.KAGGLE,
    kaggle_requirements_path: Path | None = None,
    package_id: str | None = None,
) -> tuple[str, Path]:
    artifact_store.ensure_base_dirs()
    exp_store = ExperimentStore(artifact_store)
    ds_manifest = artifact_store.load_dataset_manifest(run_id)
    split_manifest = artifact_store.load_split_manifest(run_id)
    fold_assignments = artifact_store.load_fold_assignments(run_id)
    raw_exp_cfg = exp_store.get_experiment_config(run_id, experiment_id)
    portable_cfg = _sanitize_portable_config(raw_exp_cfg)

    pkg_id = package_id or generate_id("WPKG")
    pkg_dir = artifact_store.outgoing_root / pkg_id
    pkg_dir.mkdir(parents=True, exist_ok=False)

    comp_dict = portable_cfg["engine"]["competition"]
    logical_files: dict[str, str] = {}
    for entry in ds_manifest.files:
        logical_files[entry.role] = os.path.basename(entry.relative_path.rstrip("/\\"))

    input_spec = InputSpec(
        competition_id=ds_manifest.competition_id,
        modality=ds_manifest.modality,
        logical_files=logical_files,
        id_column=ds_manifest.id_column,
        target_columns=list(comp_dict["target_columns"]),
        group_column=ds_manifest.group_column,
        time_column=ds_manifest.time_column,
        kaggle_dataset_slug=comp_dict.get("dataset", {}).get("kaggle_dataset_slug"),
    )
    verify_input_spec_portability(input_spec)

    manifest = OutgoingPackageManifest(
        package_id=pkg_id,
        run_id=run_id,
        experiment_id=experiment_id,
        destination_worker_id=destination_worker_id,
        destination_platform=destination_platform,
        dataset_hash=ds_manifest.dataset_hash,
        split_hash=split_manifest.split_hash,
        code_version=detect_code_version(),
    )

    atomic_write_json(pkg_dir / "package_manifest.json", manifest.model_dump(mode="json"))
    atomic_write_json(pkg_dir / "experiment_config.json", portable_cfg)
    atomic_write_json(pkg_dir / "dataset_manifest.json", ds_manifest.model_dump(mode="json"))
    atomic_write_json(pkg_dir / "split_manifest.json", split_manifest.model_dump(mode="json"))
    atomic_write_parquet(pkg_dir / "fold_assignments.parquet", fold_assignments)
    atomic_write_json(pkg_dir / "input_spec.json", input_spec.model_dump(mode="json"))

    if split_manifest.custom_split_ref:
        custom_src = artifact_store.run_dir(run_id) / split_manifest.custom_split_ref
        if custom_src.exists():
            custom_dst = pkg_dir / split_manifest.custom_split_ref
            custom_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(custom_src, custom_dst)

    bootstrap_dir = pkg_dir / "bootstrap"
    _bundle_engine_source(bootstrap_dir / "engine_distribution")
    if kaggle_requirements_path is not None and kaggle_requirements_path.exists():
        shutil.copy2(kaggle_requirements_path, bootstrap_dir / "kaggle_requirements.txt")
    else:
        atomic_write_text(
            bootstrap_dir / "kaggle_requirements.txt",
            "pydantic>=2.7.0\npyyaml>=6.0.1\nnumpy>=1.26.4\npandas>=2.2.2\npyarrow>=16.0.0\nscikit-learn>=1.5.0\noptuna>=3.6.1\n",
        )

    readme_text = (
        f"ML Competition Engine Worker Package: {pkg_id}\n"
        f"Run ID: {run_id}\n"
        f"Experiment ID: {experiment_id}\n"
        f"Destination Worker: {destination_worker_id} ({destination_platform.value})\n\n"
        "Execution:\n"
        "  ml-engine worker-run --package-dir <PATH_TO_THIS_PACKAGE> --data-dir <INPUT_DATA_DIR>\n"
    )
    atomic_write_text(pkg_dir / "README.txt", readme_text)
    write_checksums_file(pkg_dir)

    artifact_store.register_worker(
        run_id=run_id,
        worker_id=destination_worker_id,
        platform=destination_platform,
        assigned_experiment_ids=[experiment_id],
    )
    exp_store.mark_exported(run_id, experiment_id, destination_worker_id)
    artifact_store.event_log(run_id).emit(
        "worker_package_exported",
        pkg_id,
        {"experiment_id": experiment_id, "worker_id": destination_worker_id},
    )
    return pkg_id, pkg_dir


def export_incoming_package(
    destination_dir: Path,
    package_id: str,
    worker_id: str,
    platform: WorkerPlatform,
    run_id: str,
    experiment_id: str,
    dataset_hash: str,
    split_hash: str,
    experiment_config: dict[str, Any],
    metrics_payload: dict[str, Any],
    fold_metrics_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    test_pred_df: pd.DataFrame,
    source_model_dir: Path | None = None,
    source_preprocessing_dir: Path | None = None,
    source_checkpoints_dir: Path | None = None,
    source_logs_dir: Path | None = None,
    model_manifest: ModelManifest | None = None,
) -> Path:
    destination_dir.mkdir(parents=True, exist_ok=True)
    for subdir in (
        destination_dir / "predictions",
        destination_dir / "models",
        destination_dir / "checkpoints",
        destination_dir / "logs",
    ):
        subdir.mkdir(parents=True, exist_ok=True)

    env_payload = capture_environment()
    w_manifest = IncomingWorkerManifest(
        package_id=package_id,
        worker_id=worker_id,
        platform=platform,
        run_id=run_id,
        experiment_ids=[experiment_id],
        dataset_hash=dataset_hash,
        split_hash=split_hash,
        code_version=str(env_payload.get("code_version", "unknown")),
        environment_summary={
            "python_version": env_payload.get("python_version"),
            "os_system": env_payload.get("os_system"),
            "gpu_available": env_payload.get("hardware", {}).get("gpu_available", False),
        },
    )

    atomic_write_json(destination_dir / "worker_manifest.json", w_manifest.model_dump(mode="json"))
    atomic_write_json(destination_dir / "experiment_config.json", experiment_config)
    atomic_write_json(destination_dir / "environment.json", env_payload)
    atomic_write_json(destination_dir / "metrics.json", metrics_payload)
    atomic_write_parquet(destination_dir / "predictions" / "fold_metrics.parquet", fold_metrics_df)
    atomic_write_parquet(destination_dir / "predictions" / "oof_predictions.parquet", oof_df)
    atomic_write_parquet(destination_dir / "predictions" / "test_predictions.parquet", test_pred_df)

    if source_model_dir is not None and source_model_dir.exists():
        shutil.copytree(source_model_dir, destination_dir / "models", dirs_exist_ok=True)
    elif model_manifest is not None:
        atomic_write_json(
            destination_dir / "models" / "model_manifest.json",
            model_manifest.model_dump(mode="json"),
        )

    if source_preprocessing_dir is not None and source_preprocessing_dir.exists():
        shutil.copytree(
            source_preprocessing_dir,
            destination_dir / "preprocessing",
            dirs_exist_ok=True,
        )

    if source_checkpoints_dir is not None and source_checkpoints_dir.exists():
        shutil.copytree(source_checkpoints_dir, destination_dir / "checkpoints", dirs_exist_ok=True)

    if source_logs_dir is not None and source_logs_dir.exists():
        shutil.copytree(source_logs_dir, destination_dir / "logs", dirs_exist_ok=True)
    else:
        atomic_write_text(destination_dir / "logs" / "worker.log", f"Completed {experiment_id}\n")

    write_checksums_file(destination_dir)
    return destination_dir
