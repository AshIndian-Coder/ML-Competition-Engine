from __future__ import annotations

import time
from typing import Any

from ml_engine.core.config import EngineConfig
from ml_engine.core.contracts import ExperimentManifest
from ml_engine.core.enums import ExperimentStatus, RunStatus, WorkerPlatform
from ml_engine.data.io import LoadedDatasetBundle
from ml_engine.evaluation.error_analysis import generate_error_analysis
from ml_engine.problem.spec import ProblemSpec, build_problem_spec
from ml_engine.runtime.environment import capture_environment, detect_code_version
from ml_engine.runtime.logging import configure_logger
from ml_engine.runtime.reproducibility import seed_everything
from ml_engine.tracking.artifact_store import ArtifactStore, atomic_write_json
from ml_engine.tracking.experiment_store import ExperimentStore
from ml_engine.training.cross_validation import run_cross_validation
from ml_engine.validation.manifest import resolve_fold_indices


class ExperimentTrainer:
    def __init__(
        self,
        engine_config: EngineConfig,
        artifact_store: ArtifactStore,
        bundle: LoadedDatasetBundle,
    ) -> None:
        self.engine_config = engine_config
        self.artifact_store = artifact_store
        self.experiment_store = ExperimentStore(artifact_store)
        self.bundle = bundle

    def _resolve_problem(self, run_id: str) -> ProblemSpec:
        ds_manifest = self.artifact_store.load_dataset_manifest(run_id)
        return build_problem_spec(self.engine_config.competition, ds_manifest)

    def plan_experiment(
        self,
        run_id: str,
        model_family: str,
        model_params: dict[str, Any] | None = None,
        worker_id: str = "LOCAL_001",
        experiment_id: str | None = None,
    ) -> ExperimentManifest:
        ds_manifest = self.artifact_store.load_dataset_manifest(run_id)
        split_manifest = self.artifact_store.load_split_manifest(run_id)
        resolved_cfg = {
            "engine": self.engine_config.model_dump(mode="json"),
            "model_family": model_family,
            "model_params": dict(model_params or {}),
            "seed": self.engine_config.seed,
        }
        return self.experiment_store.register_experiment(
            run_id=run_id,
            worker_id=worker_id,
            model_family=model_family,
            model_version="1.0.0",
            dataset_hash=ds_manifest.dataset_hash,
            split_hash=split_manifest.split_hash,
            code_version=detect_code_version(),
            resolved_config=resolved_cfg,
            selected_metric=self.engine_config.competition.metric.lower(),
            experiment_id=experiment_id,
            status=ExperimentStatus.PLANNED,
        )

    def execute_registered_experiment(
        self,
        run_id: str,
        experiment_id: str,
        worker_id: str | None = None,
        platform: WorkerPlatform = WorkerPlatform.LOCAL,
    ) -> ExperimentManifest:
        run_manifest = self.artifact_store.load_run_manifest(run_id)
        if run_manifest.status in {RunStatus.INITIALIZED, RunStatus.DATA_VALIDATED, RunStatus.SPLITS_READY}:
            self.artifact_store.transition_run_status(run_id, RunStatus.RUNNING, f"Executing {experiment_id}")

        exp_manifest = self.artifact_store.load_experiment_manifest(run_id, experiment_id)
        effective_worker = worker_id or exp_manifest.worker_id
        self.artifact_store.register_worker(
            run_id=run_id,
            worker_id=effective_worker,
            platform=platform,
            environment=capture_environment(),
            assigned_experiment_ids=[experiment_id],
        )

        exp_dir = self.artifact_store.experiment_dir(run_id, experiment_id)
        logger = configure_logger(
            f"ml_engine.exp.{experiment_id}",
            log_file=exp_dir / "logs" / "experiment.log",
            console=False,
        )
        resolved_cfg = self.experiment_store.get_experiment_config(run_id, experiment_id)
        model_family = str(resolved_cfg["model_family"])
        model_params = dict(resolved_cfg.get("model_params", {}))
        seed = int(resolved_cfg.get("seed", self.engine_config.seed))

        seed_everything(seed, deterministic=self.engine_config.deterministic)
        self.experiment_store.mark_running(run_id, experiment_id, worker_id=effective_worker)
        logger.info(f"Starting experiment {experiment_id} with model {model_family}")

        started = time.perf_counter()
        try:
            problem = self._resolve_problem(run_id)
            split_manifest = self.artifact_store.load_split_manifest(run_id)
            fold_assignments = self.artifact_store.load_fold_assignments(run_id)
            fold_pairs = resolve_fold_indices(
                train_df=self.bundle.train_df,
                id_column=problem.id_column,
                split_manifest=split_manifest,
                fold_assignments=fold_assignments,
                run_dir=self.artifact_store.run_dir(run_id),
            )
            cv_result = run_cross_validation(
                experiment_id=experiment_id,
                bundle=self.bundle,
                problem=problem,
                engine_config=self.engine_config,
                fold_assignments=fold_assignments,
                fold_pairs=fold_pairs,
                model_family=model_family,
                model_params=model_params,
                experiment_dir=exp_dir,
            )
            err_analysis = generate_error_analysis(cv_result.oof_df, self.bundle.train_df, problem)
            metrics_payload = cv_result.evaluation.to_metrics_json()
            metrics_payload["error_analysis"] = err_analysis
            refs = self.artifact_store.save_experiment_outputs(
                run_id=run_id,
                experiment_id=experiment_id,
                metrics_payload=metrics_payload,
                fold_metrics_df=cv_result.evaluation.fold_metrics_df,
                oof_df=cv_result.oof_df,
                test_df=cv_result.test_pred_df,
                model_manifest=cv_result.model_manifest,
            )
            elapsed = time.perf_counter() - started
            updated = self.experiment_store.mark_completed(
                run_id=run_id,
                experiment_id=experiment_id,
                selected_score=cv_result.evaluation.selected_score,
                execution_seconds=elapsed,
                artifact_refs=refs,
            )
            logger.info(
                f"Completed experiment {experiment_id} score={cv_result.evaluation.selected_score:.6f}"
            )
            return updated
        except KeyboardInterrupt:
            elapsed = time.perf_counter() - started
            logger.warning("Experiment paused by operator; completed folds remain checkpointed")
            atomic_write_json(
                exp_dir / "logs" / "paused.json",
                {
                    "experiment_id": experiment_id,
                    "reason": "Interrupted by operator",
                    "elapsed_seconds": round(elapsed, 4),
                },
            )
            self.experiment_store.mark_paused(run_id, experiment_id)
            raise
        except Exception as exc:
            elapsed = time.perf_counter() - started
            logger.exception(f"Experiment {experiment_id} failed: {exc}")
            atomic_write_json(
                exp_dir / "logs" / "failure.json",
                {"experiment_id": experiment_id, "error": str(exc)},
            )
            self.experiment_store.mark_failed(run_id, experiment_id, str(exc), elapsed)
            raise

    def run_new_experiment(
        self,
        run_id: str,
        model_family: str,
        model_params: dict[str, Any] | None = None,
        worker_id: str = "LOCAL_001",
        experiment_id: str | None = None,
    ) -> ExperimentManifest:
        planned = self.plan_experiment(
            run_id=run_id,
            model_family=model_family,
            model_params=model_params,
            worker_id=worker_id,
            experiment_id=experiment_id,
        )
        return self.execute_registered_experiment(
            run_id=run_id,
            experiment_id=planned.experiment_id,
            worker_id=worker_id,
        )
