from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from ml_engine.competition_ops.compliance import ComplianceAuditor
from ml_engine.competition_ops.leaderboard_history import LeaderboardHistory
from ml_engine.competition_ops.rules import CompetitionRules
from ml_engine.competition_ops.time_budget import TimeBudgetManager
from ml_engine.competition_ops.upload_registry import UploadRegistry
from ml_engine.core.config import EngineConfig, load_search_space_config
from ml_engine.core.contracts import (
    ChampionManifest,
    EnsembleManifest,
    ExperimentManifest,
    RunManifest,
    SubmissionValidationReport,
    VerificationReport,
    canonical_json_hash,
)
from ml_engine.core.enums import EnsembleStrategy, WorkerPlatform
from ml_engine.data.integrity import IntegrityReport, run_integrity_checks
from ml_engine.data.io import LoadedDatasetBundle, load_competition_bundle
from ml_engine.data.manifest import build_dataset_manifest
from ml_engine.data.profiling import generate_data_profile, render_profile_html
from ml_engine.ensemble.blending import build_ensemble_candidate
from ml_engine.ensemble.selection import select_and_promote_champion
from ml_engine.evaluation.reports import build_model_comparison_report, build_run_summary
from ml_engine.inference.predictor import InferencePredictor
from ml_engine.optimization.study import OptimizationResult, run_optuna_study
from ml_engine.orchestration.experiment_planner import ExperimentPlanner
from ml_engine.orchestration.worker_coordinator import WorkerCoordinator
from ml_engine.problem.analyzer import analyze_problem
from ml_engine.problem.spec import ProblemSpec, build_problem_spec, resolve_metric_direction
from ml_engine.reproduction.bundle import create_reproduction_bundle
from ml_engine.reproduction.verifier import verify_reproduction_bundle
from ml_engine.runtime.environment import capture_environment, detect_code_version, detect_lockfile_hash
from ml_engine.runtime.logging import configure_logger
from ml_engine.runtime.paths import ProjectPaths
from ml_engine.submission.builder import build_and_record_submission
from ml_engine.tracking.artifact_store import ArtifactStore, atomic_write_json, atomic_write_text
from ml_engine.training.baseline import run_baseline_experiments
from ml_engine.training.trainer import ExperimentTrainer
from ml_engine.validation.manifest import create_and_validate_splits, resolve_fold_indices


class CompetitionOrchestrator:
    def __init__(self, engine_config: EngineConfig, root_dir: Path | None = None) -> None:
        self.engine_config = engine_config
        self.paths = ProjectPaths.from_root(
            root_dir=root_dir,
            data_rel=engine_config.paths.data_dir,
            artifacts_rel=engine_config.paths.artifacts_dir,
            outputs_rel=engine_config.paths.outputs_dir,
        )
        self.artifact_store = ArtifactStore(self.paths.artifacts_dir)
        self.time_budget = TimeBudgetManager(engine_config.competition_ops)
        self.rules = CompetitionRules.from_config(engine_config.competition_ops)
        self._bundle_cache: LoadedDatasetBundle | None = None

    def load_bundle(self) -> LoadedDatasetBundle:
        if self._bundle_cache is None:
            img_size = (
                int(self.engine_config.preprocessing.image_size[0]),
                int(self.engine_config.preprocessing.image_size[1]),
            )
            self._bundle_cache = load_competition_bundle(
                self.engine_config.competition,
                self.paths,
                image_size=img_size,
            )
        return self._bundle_cache

    def inspect_dataset(self) -> IntegrityReport:
        bundle = self.load_bundle()
        return run_integrity_checks(bundle, self.engine_config.competition, strict=True)

    def initialize_competition_run(self, run_id: str | None = None) -> RunManifest:
        self.paths.ensure_runtime_directories()
        bundle = self.load_bundle()
        run_integrity_checks(bundle, self.engine_config.competition, strict=True)

        comp = self.engine_config.competition
        direction = resolve_metric_direction(comp.metric)
        cfg_hash = canonical_json_hash(self.engine_config.model_dump(mode="json"))
        env_meta = capture_environment(self.paths.root_dir)

        run_manifest = self.artifact_store.initialize_run(
            competition_id=comp.competition_id,
            config_hash=cfg_hash,
            code_version=detect_code_version(self.paths.root_dir),
            dependency_lock_hash=detect_lockfile_hash(self.paths.root_dir),
            validation_strategy=self.engine_config.validation.strategy,
            selected_metric=comp.metric.lower(),
            metric_direction=direction,
            task_type=comp.task_type,
            modality=comp.modality,
            runtime_metadata=env_meta,
            run_id=run_id,
        )
        rid = run_manifest.run_id
        logger = configure_logger(
            f"ml_engine.run.{rid}",
            log_file=self.artifact_store.run_log_path(rid),
            console=False,
        )
        logger.info(f"Initialized competition run {rid} for {comp.competition_id}")

        ds_manifest = build_dataset_manifest(bundle, comp, self.paths.root_dir)
        self.artifact_store.save_dataset_manifest(rid, ds_manifest)
        self.artifact_store.provenance(rid).record(
            category="dataset",
            identifier=ds_manifest.dataset_id,
            source=comp.competition_id,
            metadata={"dataset_hash": ds_manifest.dataset_hash},
        )

        split_manifest, generated_splits = create_and_validate_splits(
            run_id=rid,
            train_df=bundle.train_df,
            test_df=bundle.test_df,
            id_column=comp.id_column,
            target_columns=comp.target_columns,
            task_type=comp.task_type,
            dataset_hash=ds_manifest.dataset_hash,
            validation_config=self.engine_config.validation,
        )
        self.artifact_store.save_splits(
            run_id=rid,
            split_manifest=split_manifest,
            fold_assignments=generated_splits.fold_assignments,
            custom_payload=generated_splits.custom_payload,
        )
        logger.info(f"Saved split manifest {split_manifest.split_id} ({split_manifest.strategy.value})")
        return self.artifact_store.load_run_manifest(rid)

    def run_eda(self, run_id: str) -> dict[str, Any]:
        bundle = self.load_bundle()
        profile = generate_data_profile(bundle, self.engine_config.competition)
        recommendations = analyze_problem(self.engine_config, profile)
        profile["problem_analysis"] = recommendations

        rep_dir = self.artifact_store.reports_dir(run_id)
        json_path = rep_dir / "data_profile.json"
        html_path = rep_dir / "data_profile.html"
        atomic_write_json(json_path, profile)
        atomic_write_text(html_path, render_profile_html(profile))

        self.paths.output_reports_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(json_path, self.paths.output_reports_dir / f"{run_id}_data_profile.json")
        shutil.copy2(html_path, self.paths.output_reports_dir / f"{run_id}_data_profile.html")
        return profile

    def trainer(self) -> ExperimentTrainer:
        return ExperimentTrainer(
            engine_config=self.engine_config,
            artifact_store=self.artifact_store,
            bundle=self.load_bundle(),
        )

    def coordinator(self) -> WorkerCoordinator:
        req_file = self.paths.root_dir / "requirements" / "kaggle.txt"
        return WorkerCoordinator(
            artifact_store=self.artifact_store,
            trainer=self.trainer(),
            kaggle_requirements_path=req_file if req_file.exists() else None,
        )

    def problem_spec(self, run_id: str) -> ProblemSpec:
        ds_manifest = self.artifact_store.load_dataset_manifest(run_id)
        return build_problem_spec(self.engine_config.competition, ds_manifest)

    def run_baselines(self, run_id: str, worker_id: str = "LOCAL_001") -> list[str]:
        self.time_budget.assert_training_permitted()
        return run_baseline_experiments(self.trainer(), run_id=run_id, worker_id=worker_id)

    def run_candidate_experiment(
        self,
        run_id: str,
        model_family: str,
        model_params: dict[str, Any] | None = None,
        worker_id: str = "LOCAL_001",
    ) -> ExperimentManifest:
        self.time_budget.assert_training_permitted()
        auditor = ComplianceAuditor(
            self.rules,
            report_path=self.artifact_store.reports_dir(run_id) / "compliance_report.json",
        )
        uses_pretrained = bool((model_params or {}).get("pretrained", False))
        auditor.verify_resource(model_family, is_external_data=False, uses_pretrained_weights=uses_pretrained)
        return self.trainer().run_new_experiment(
            run_id=run_id,
            model_family=model_family,
            model_params=model_params,
            worker_id=worker_id,
        )

    def resume_experiment(
        self,
        run_id: str,
        experiment_id: str,
        worker_id: str = "LOCAL_001",
    ) -> ExperimentManifest:
        self.time_budget.assert_training_permitted()
        manifest = self.artifact_store.load_experiment_manifest(run_id, experiment_id)
        if manifest.status in {ExperimentStatus.COMPLETED, ExperimentStatus.IMPORTED}:
            raise ValueError(f"Experiment {experiment_id} is already complete and cannot be resumed")
        return self.trainer().execute_registered_experiment(
            run_id=run_id,
            experiment_id=experiment_id,
            worker_id=worker_id,
        )

    def optimize_and_train(
        self,
        run_id: str,
        model_family: str,
        n_trials: int | None = None,
        worker_id: str = "LOCAL_001",
    ) -> tuple[OptimizationResult, ExperimentManifest]:
        self.time_budget.assert_training_permitted()
        space_file = self.paths.configs_dir / "search_spaces" / f"{model_family}.yaml"
        if not space_file.exists() and model_family in {"cnn", "cnn_1d", "resnet", "efficientnet"}:
            space_file = self.paths.configs_dir / "search_spaces" / "neural_network.yaml"
        search_space = load_search_space_config(space_file)

        bundle = self.load_bundle()
        problem = self.problem_spec(run_id)
        split_manifest = self.artifact_store.load_split_manifest(run_id)
        fold_assignments = self.artifact_store.load_fold_assignments(run_id)
        fold_pairs = resolve_fold_indices(
            bundle.train_df,
            problem.id_column,
            split_manifest,
            fold_assignments,
            self.artifact_store.run_dir(run_id),
        )
        opt_res = run_optuna_study(
            bundle=bundle,
            problem=problem,
            engine_config=self.engine_config,
            fold_assignments=fold_assignments,
            fold_pairs=fold_pairs,
            model_family=model_family,
            search_space=search_space,
            n_trials=n_trials,
            output_path=self.artifact_store.reports_dir(run_id) / f"optuna_{model_family}.json",
        )
        manifest = self.run_candidate_experiment(
            run_id=run_id,
            model_family=model_family,
            model_params=opt_res.best_params,
            worker_id=worker_id,
        )
        return opt_res, manifest

    def build_ensembles(
        self,
        run_id: str,
        experiment_ids: list[str] | None = None,
        strategies: list[EnsembleStrategy] | None = None,
    ) -> list[EnsembleManifest]:
        bundle = self.load_bundle()
        problem = self.problem_spec(run_id)
        if experiment_ids is None:
            completed = [
                e.experiment_id
                for e in self.artifact_store.list_experiments(run_id)
                if e.selected_score is not None and e.model_family != "dummy"
            ]
            if len(completed) < 2:
                completed = [
                    e.experiment_id
                    for e in self.artifact_store.list_experiments(run_id)
                    if e.selected_score is not None
                ]
            experiment_ids = completed
        chosen_strategies = strategies or [EnsembleStrategy.MEAN, EnsembleStrategy.WEIGHTED]
        built: list[EnsembleManifest] = []
        for strat in chosen_strategies:
            built.append(
                build_ensemble_candidate(
                    artifact_store=self.artifact_store,
                    run_id=run_id,
                    experiment_ids=experiment_ids,
                    train_df=bundle.train_df,
                    problem=problem,
                    strategy=strat,
                    seed=self.engine_config.seed,
                )
            )
        return built

    def promote_best(self, run_id: str) -> ChampionManifest:
        build_model_comparison_report(self.artifact_store, run_id)
        return select_and_promote_champion(self.artifact_store, run_id)

    def generate_submission(
        self,
        run_id: str,
        submission_id: str | None = None,
    ) -> tuple[str, Path, SubmissionValidationReport]:
        bundle = self.load_bundle()
        problem = self.problem_spec(run_id)
        test_ids = bundle.test_df[problem.id_column].astype(str).tolist()
        sub_id, sdir, report = build_and_record_submission(
            artifact_store=self.artifact_store,
            run_id=run_id,
            competition=self.engine_config.competition,
            problem=problem,
            expected_test_ids=test_ids,
            sample_submission_df=bundle.sample_submission_df,
            output_submissions_dir=self.paths.output_submissions_dir,
            submission_id=submission_id,
            strict=True,
        )
        build_run_summary(self.artifact_store, run_id)
        return sub_id, sdir, report

    def create_and_verify_reproduction(
        self,
        run_id: str,
        submission_id: str | None = None,
    ) -> tuple[str, VerificationReport]:
        bundle_id, _, _ = create_reproduction_bundle(
            artifact_store=self.artifact_store,
            run_id=run_id,
            submission_id=submission_id,
            rtol=self.engine_config.reproduction.rtol,
            atol=self.engine_config.reproduction.atol,
            root_dir=self.paths.root_dir,
        )
        v_report = verify_reproduction_bundle(
            artifact_store=self.artifact_store,
            run_id=run_id,
            bundle_id=bundle_id,
            bundle=self.load_bundle(),
            competition_config=self.engine_config.competition,
            root_dir=self.paths.root_dir,
            strict=True,
        )
        return bundle_id, v_report

    def upload_registry(self, run_id: str) -> UploadRegistry:
        return UploadRegistry(
            self.artifact_store.reports_dir(run_id) / "upload_registry.jsonl",
            max_daily_submissions=self.rules.max_daily_submissions,
        )

    def leaderboard_history(self, run_id: str) -> LeaderboardHistory:
        return LeaderboardHistory(self.artifact_store.reports_dir(run_id) / "leaderboard_history.jsonl")

    def run_full_local_pipeline(self, run_id: str | None = None) -> dict[str, Any]:
        run_manifest = self.initialize_competition_run(run_id=run_id)
        rid = run_manifest.run_id
        self.run_eda(rid)
        self.run_baselines(rid)
        planner = ExperimentPlanner(self.engine_config)
        for item in planner.build_plan([("LOCAL_001", WorkerPlatform.LOCAL)]):
            if item.model_family not in {"dummy", "linear"}:
                self.run_candidate_experiment(rid, item.model_family, item.params, item.target_worker_id)
        self.build_ensembles(rid)
        champion = self.promote_best(rid)
        sub_id, sdir, _ = self.generate_submission(rid)
        bundle_id, v_report = self.create_and_verify_reproduction(rid, submission_id=sub_id)
        _ = InferencePredictor(self.artifact_store)
        return {
            "run_id": rid,
            "champion_id": champion.source_id,
            "champion_type": champion.source_type.value,
            "champion_score": champion.selected_score,
            "submission_id": sub_id,
            "submission_csv": str(sdir / "submission.csv"),
            "reproduction_bundle_id": bundle_id,
            "reproduction_verified": v_report.verified,
        }
