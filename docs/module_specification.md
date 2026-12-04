# Module Specification — ML Competition Engine v1.3

## `ml_engine.core`
- **`enums.py`**: `TaskType`, `DataModality`, `ValidationStrategyType`, `RunStatus`, `ExperimentStatus`, `WorkerPlatform`, `ArtifactType`, `PackageDirection`, `MetricDirection`, `EnsembleStrategy`, `ChampionSourceType`.
- **`exceptions.py`**: `MLEngineError` hierarchy with deterministic CLI exit codes (`ConfigurationError`, `DataValidationError`, `DataIntegrityError`, `LeakageDetectedError`, `SplitCompatibilityError`, `PreprocessingError`, `ModelAdapterError`, `OptionalDependencyError`, `SecurityViolationError`, `ArtifactError`, `ChecksumMismatchError`, `InvalidStateTransitionError`, `WorkerPackageError`, `EnsembleCompatibilityError`, `SubmissionValidationError`, `TimeBudgetExceededError`, `ComplianceViolationError`, `ReproductionVerificationError`, `ResourceExhaustedError`).
- **`contracts.py`**: Strict Pydantic v2 contracts (`DatasetManifest`, `SplitManifest`, `RunManifest`, `ModelManifest`, `ExperimentManifest`, `WorkerManifest`, `WorkerExperimentRefs`, `WorkerImportReport`, `EnsembleManifest`, `BlendConfig`, `ChampionManifest`, `PromotionRecord`, `SubmissionManifest`, `SubmissionValidationReport`, `ReproductionManifest`, `VerificationReport`, `OutgoingPackageManifest`, `InputSpec`, `IncomingWorkerManifest`) plus `generate_id`, `sha256_file`, and `canonical_json_hash`.
- **`config.py`**: Typed YAML configuration schemas and `resolve_engine_config`, `load_runtime_config`, `load_model_config`, `load_search_space_config`.

## `ml_engine.runtime`
- **`paths.py`**: `ProjectPaths`, dynamic runtime directory creation, and `ensure_within_directory` path-traversal protection.
- **`hardware.py`**: `detect_hardware()` returning `HardwareSummary` (CPU cores, RAM, CUDA/NVIDIA GPUs, VRAM).
- **`environment.py`**: `capture_environment()`, `detect_code_version()`, `detect_lockfile_hash()`, `is_kaggle_environment()`.
- **`logging.py`**: `configure_logger()` with structured JSON log formatting.
- **`reproducibility.py`**: `seed_everything()` seeding Python, NumPy, and PyTorch deterministically.
- **`resource_policy.py`**: `ResourcePolicy` for automatic CPU fallback, VRAM-aware batch sizing, and OOM batch reduction.

## `ml_engine.data`
- **`io.py`**: `LoadedDatasetBundle`, `load_competition_bundle()`, `load_tabular_file()`, `load_array_file()`, `load_images_from_manifest()`.
- **`schema.py`**: `verify_required_columns()`, `infer_feature_schema()`, `infer_target_spec()` with canonical sorted class labels.
- **`integrity.py`**: `run_integrity_checks()` returning `IntegrityReport` (duplicates, train/test overlap, NaN/Inf, shape alignment).
- **`manifest.py`**: `build_dataset_manifest()` creating immutable file references and `dataset_hash`.
- **`profiling.py`**: `generate_data_profile()` and `render_profile_html()`.
- **`cache.py`**: `DatasetCache` keyed by `dataset_hash` + transformation specification hash.

## `ml_engine.problem` & `ml_engine.validation`
- **`problem/spec.py`**: `ProblemSpec`, `build_problem_spec()`, `resolve_metric_direction()`.
- **`problem/analyzer.py`**: `analyze_problem()` producing human-reviewed strategy recommendations without overriding explicit config.
- **`validation/strategies.py`**: `generate_splits()` supporting `kfold`, `stratified_kfold`, `group_kfold`, `stratified_group_kfold`, `timeseries_split`, and `purged_temporal`.
- **`validation/manifest.py`**: `create_and_validate_splits()`, `resolve_fold_indices()`.
- **`validation/leakage_checks.py`**: `verify_no_split_leakage()`, `verify_preprocessor_fold_scope()`.

## `ml_engine.preprocessing`, `ml_engine.features`, & `ml_engine.models`
- **`preprocessing/*`**: `BasePreprocessor`, `TabularPreprocessor`, `TimeSeriesPreprocessor`, `VisionPreprocessor` with SHA-256 verified persistence.
- **`features/*`**: `BaseFeatureEngineer`, `TabularFeatureEngineer`, `TimeSeriesFeatureExtractor`.
- **`models/*`**: `BaseModelAdapter`, `create_model_adapter()`, `LinearModelAdapter`, `RandomForestAdapter`, `XGBoostAdapter`, `LightGBMAdapter`, `CatBoostAdapter`, `TimeSeriesFeatureModelAdapter`, `CNN1DAdapter`, `SimpleCNNAdapter`, `ResNetAdapter`, `EfficientNetAdapter`.

## `ml_engine.training`, `ml_engine.optimization`, & `ml_engine.evaluation`
- **`evaluation/*`**: `compute_metric()`, `evaluate_cv_predictions()`, `validate_oof_predictions()`, `validate_test_predictions()`, `generate_error_analysis()`, `build_model_comparison_report()`, `build_run_summary()`.
- **`training/*`**: `DummyModelAdapter`, `run_baseline_experiments()`, `CheckpointManager`, `run_cross_validation()`, `ExperimentTrainer`, `fit_full_training_model()`.
- **`optimization/*`**: `suggest_params_from_space()`, `build_cv_objective()`, `run_optuna_study()`.

## `ml_engine.workers`, `ml_engine.ensemble`, `ml_engine.inference`, `ml_engine.submission`
- **`workers/*`**: `write_checksums_file()`, `verify_checksums_file()`, `safe_extract_zip()`, `export_outgoing_package()`, `export_incoming_package()`, `PackageExperimentRunner`, `LocalWorkerAdapter`, `KaggleWorkerAdapter`, `import_worker_package()`.
- **`ensemble/*`**: `align_experiment_predictions()`, `build_ensemble_candidate()`, `select_and_promote_champion()`.
- **`inference/predictor.py`**: `InferencePredictor` (`predict_experiment`, `predict_ensemble`, `predict_champion`).
- **`submission/*`**: `format_submission_dataframe()`, `build_and_record_submission()`, `validate_submission_dataframe()`.

## `ml_engine.competition_ops`, `ml_engine.reproduction`, `ml_engine.orchestration`, `ml_engine.cli`
- **`competition_ops/*`**: `CompetitionRules`, `TimeBudgetManager`, `UploadRegistry`, `LeaderboardHistory`, `ComplianceAuditor`.
- **`reproduction/*`**: `build_reproduction_manifest()`, `create_reproduction_bundle()`, `verify_reproduction_bundle()`.
- **`orchestration/*`**: `ExperimentPlanner`, `WorkerCoordinator`, `CompetitionOrchestrator`.
- **`cli.py`**: Unified Typer CLI (`ml-engine`).
