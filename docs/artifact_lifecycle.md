# Artifact Lifecycle Specification

Every competition execution is isolated inside `artifacts/runs/<RUN_ID>/` with collision-resistant UTC+UUID identifiers.

## 1. Run Container (`artifacts/runs/<RUN_ID>/`)
- **`run_manifest.json`**: Tracks `run_id`, `competition_id`, `status`, `config_hash`, `dataset_manifest_ref`, `dataset_hash`, `split_manifest_ref`, `split_hash`, `code_version`, `dependency_lock_hash`, `validation_strategy`, `selected_metric`, `metric_direction`, `runtime_metadata`, and full `state_history`.
- **`data/dataset_manifest.json`**: Immutable SHA-256 digests, file shapes, feature schema, and target specification referencing raw datasets without duplicating them.
- **`splits/`**: `split_manifest.json`, `fold_assignments.parquet`, and `custom_splits/` ensuring local and remote workers train on identical folds.

## 2. Experiments (`artifacts/runs/<RUN_ID>/experiments/<EXP_ID>/`)
Each experiment maintains isolated artifacts:
- `experiment_manifest.json` & `config.json` (exact resolved runtime configuration).
- `metrics.json` & `fold_metrics.parquet`.
- `oof_predictions.parquet` & `test_predictions.parquet`.
- `model/model_manifest.json` & `model/model_artifacts/`.
- `preprocessing/`, `checkpoints/`, and `logs/`.
Failed experiments preserve their `logs/` and `failure.json` without corrupting other experiments.

## 3. Worker Registry (`artifacts/runs/<RUN_ID>/workers/<WORKER_ID>/`)
- `worker_manifest.json`: Platform, environment summary, assigned and completed experiment IDs.
- `experiment_refs.json`: Package IDs and relative pointers to `experiments/<EXP_ID>/` without duplicating large parquet/model files.
- `import_report.json`: Verification results, checksum status, compatibility checks, and rejected files/reasons.

## 4. Ensembles (`artifacts/runs/<RUN_ID>/ensembles/<ENSEMBLE_ID>/`)
- `ensemble_manifest.json`, `blend_config.json`, `ensemble_metrics.json`, `oof_predictions.parquet`, `test_predictions.parquet`, and `meta_model/`.

## 5. Champion (`artifacts/runs/<RUN_ID>/champion/`)
- `champion_manifest.json`: Current validated champion (`experiment` or `ensemble`), metrics, artifact references, and `previous_source_id`.
- `promotion_history.jsonl`: Append-only audit log of every promotion and rollback. Previous champion artifacts are never overwritten or deleted.

## 6. Submissions (`artifacts/runs/<RUN_ID>/submissions/<SUBMISSION_ID>/`)
- `submission.csv`, `submission_manifest.json` (including SHA-256), and `validation_report.json`. Submission directories are immutable once written; rejected submissions preserve their `validation_report.json`.

## 7. Reproduction (`artifacts/runs/<RUN_ID>/reproduction/<BUNDLE_ID>/`)
- `reproduction_manifest.json`, `reproduction_bundle.zip`, and `verification_report.json`.

## 8. Reports & Logs (`reports/` & `logs/`)
- `reports/data_profile.json`, `reports/data_profile.html`, `reports/model_comparison.json`, `reports/ensemble_comparison.json`, `reports/run_summary.json`.
- `logs/run.log`, `logs/events.jsonl`, `logs/provenance.jsonl`.
