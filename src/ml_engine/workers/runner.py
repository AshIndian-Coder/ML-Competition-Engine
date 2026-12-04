from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd

from ml_engine.core.config import EngineConfig
from ml_engine.core.contracts import (
    DatasetManifest,
    InputSpec,
    OutgoingPackageManifest,
    SplitManifest,
)
from ml_engine.core.enums import PackageDirection, WorkerPlatform
from ml_engine.core.exceptions import SplitCompatibilityError, WorkerPackageError
from ml_engine.data.integrity import run_integrity_checks
from ml_engine.data.io import load_competition_bundle
from ml_engine.data.manifest import build_dataset_manifest
from ml_engine.evaluation.error_analysis import generate_error_analysis
from ml_engine.problem.spec import build_problem_spec
from ml_engine.runtime.logging import configure_logger
from ml_engine.runtime.paths import ProjectPaths
from ml_engine.runtime.reproducibility import seed_everything
from ml_engine.training.cross_validation import run_cross_validation
from ml_engine.validation.manifest import resolve_fold_indices
from ml_engine.workers.exporter import export_incoming_package
from ml_engine.workers.protocol import verify_checksums_file


class PackageExperimentRunner:
    def execute_package(
        self,
        outgoing_package_dir: Path,
        input_data_dir: Path,
        output_incoming_dir: Path,
        worker_id: str | None = None,
        platform: WorkerPlatform = WorkerPlatform.LOCAL,
    ) -> Path:
        verify_checksums_file(outgoing_package_dir)
        pkg_manifest_path = outgoing_package_dir / "package_manifest.json"
        if not pkg_manifest_path.exists():
            raise WorkerPackageError(
                f"Outgoing package missing package_manifest.json: {outgoing_package_dir}"
            )

        pkg_manifest = OutgoingPackageManifest.model_validate(
            json.loads(pkg_manifest_path.read_text(encoding="utf-8"))
        )
        if pkg_manifest.direction != PackageDirection.OUTGOING:
            raise WorkerPackageError("Cannot execute a non-outgoing package")

        exp_cfg_raw = json.loads(
            (outgoing_package_dir / "experiment_config.json").read_text(encoding="utf-8")
        )
        expected_ds_manifest = DatasetManifest.model_validate(
            json.loads((outgoing_package_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
        )
        split_manifest = SplitManifest.model_validate(
            json.loads((outgoing_package_dir / "split_manifest.json").read_text(encoding="utf-8"))
        )
        fold_assignments = pd.read_parquet(outgoing_package_dir / "fold_assignments.parquet")
        _ = InputSpec.model_validate(
            json.loads((outgoing_package_dir / "input_spec.json").read_text(encoding="utf-8"))
        )

        engine_cfg = EngineConfig.model_validate(exp_cfg_raw["engine"])
        ds_cfg = engine_cfg.competition.dataset
        resolved_data_dir = input_data_dir.resolve()
        for attr in (
            "train_path",
            "test_path",
            "sample_submission_path",
            "image_dir",
            "signal_path",
            "test_signal_path",
        ):
            val = getattr(ds_cfg, attr)
            if val:
                candidate = resolved_data_dir / Path(val).name
                if candidate.exists():
                    setattr(ds_cfg, attr, str(candidate))

        with tempfile.TemporaryDirectory(prefix="ml_worker_exec_") as tmp_str:
            tmp_root = Path(tmp_str)
            worker_paths = ProjectPaths(
                root_dir=resolved_data_dir,
                data_dir=resolved_data_dir,
                artifacts_dir=tmp_root / "artifacts",
                outputs_dir=tmp_root / "outputs",
            )
            img_size = (
                int(engine_cfg.preprocessing.image_size[0]),
                int(engine_cfg.preprocessing.image_size[1]),
            )
            bundle = load_competition_bundle(engine_cfg.competition, worker_paths, image_size=img_size)
            run_integrity_checks(bundle, engine_cfg.competition, strict=True)
            actual_ds = build_dataset_manifest(bundle, engine_cfg.competition, resolved_data_dir)
            if actual_ds.dataset_hash != expected_ds_manifest.dataset_hash:
                raise SplitCompatibilityError(
                    f"Worker dataset hash {actual_ds.dataset_hash} != assigned {expected_ds_manifest.dataset_hash}"
                )

            problem = build_problem_spec(engine_cfg.competition, expected_ds_manifest)
            fold_pairs = resolve_fold_indices(
                train_df=bundle.train_df,
                id_column=problem.id_column,
                split_manifest=split_manifest,
                fold_assignments=fold_assignments,
                run_dir=outgoing_package_dir,
            )

            scratch_exp_dir = tmp_root / "exp_work"
            for sub in ("model/model_artifacts", "preprocessing", "checkpoints", "logs"):
                (scratch_exp_dir / sub).mkdir(parents=True, exist_ok=True)
            logger = configure_logger(
                f"worker.{pkg_manifest.package_id}",
                log_file=scratch_exp_dir / "logs" / "worker.log",
                console=False,
            )
            seed = int(exp_cfg_raw.get("seed", engine_cfg.seed))
            seed_everything(seed, deterministic=engine_cfg.deterministic)
            model_family = str(exp_cfg_raw["model_family"])
            model_params = dict(exp_cfg_raw.get("model_params", {}))

            logger.info(f"Worker executing experiment {pkg_manifest.experiment_id} ({model_family})")
            cv_res = run_cross_validation(
                experiment_id=pkg_manifest.experiment_id,
                bundle=bundle,
                problem=problem,
                engine_config=engine_cfg,
                fold_assignments=fold_assignments,
                fold_pairs=fold_pairs,
                model_family=model_family,
                model_params=model_params,
                experiment_dir=scratch_exp_dir,
            )
            metrics_payload = cv_res.evaluation.to_metrics_json()
            metrics_payload["error_analysis"] = generate_error_analysis(
                cv_res.oof_df, bundle.train_df, problem
            )
            logger.info(
                f"Worker completed experiment {pkg_manifest.experiment_id} score={cv_res.evaluation.selected_score:.6f}"
            )
            for h in list(logger.handlers):
                h.close()
                logger.removeHandler(h)

            return export_incoming_package(
                destination_dir=output_incoming_dir,
                package_id=pkg_manifest.package_id,
                worker_id=worker_id or pkg_manifest.destination_worker_id,
                platform=platform,
                run_id=pkg_manifest.run_id,
                experiment_id=pkg_manifest.experiment_id,
                dataset_hash=expected_ds_manifest.dataset_hash,
                split_hash=split_manifest.split_hash,
                experiment_config=exp_cfg_raw,
                metrics_payload=metrics_payload,
                fold_metrics_df=cv_res.evaluation.fold_metrics_df,
                oof_df=cv_res.oof_df,
                test_pred_df=cv_res.test_pred_df,
                source_model_dir=scratch_exp_dir / "model",
                source_preprocessing_dir=scratch_exp_dir / "preprocessing",
                source_checkpoints_dir=scratch_exp_dir / "checkpoints",
                source_logs_dir=scratch_exp_dir / "logs",
                model_manifest=cv_res.model_manifest,
            )
