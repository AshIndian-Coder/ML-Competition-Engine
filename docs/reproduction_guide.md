# Reproduction Guide

## 1. What a Reproduction Bundle Contains

When `ml-engine build-reproduction` is executed for `<RUN_ID>`, the engine creates `artifacts/runs/<RUN_ID>/reproduction/<BUNDLE_ID>/` with:
1. `reproduction_manifest.json`: Machine-readable record of `run_id`, `source_type` (`experiment` or `ensemble`), `source_id`, `submission_id`, `code_version`, `dependency_lock_hash`, `dataset_hash`, `split_hash`, `expected_metric`, `expected_score`, `expected_submission_sha256`, numerical tolerances (`rtol`, `atol`), and SHA-256 digests of all bundled files.
2. `reproduction_bundle.zip`: Portable archive containing:
   - `run/run_manifest.json`, `run/data/dataset_manifest.json`, `run/splits/split_manifest.json`, `run/splits/fold_assignments.parquet` (plus `custom_splits/`).
   - `run/champion/champion_manifest.json`.
   - Complete champion experiment (or ensemble + constituent experiments) configurations, fitted `preprocessing/` artifacts, and `model/` artifacts.
   - Reference `submissions/<SUBMISSION_ID>/` record when `submission_id` is supplied.
   - `environment/pyproject.toml` and `environment/uv.lock`.
   - `source/ml_engine_src.zip`.

Sensitive files (`.env`, credentials, keys) and raw datasets are excluded by design.

## 2. Verifying a Reproduction Bundle

Execute:

```bash
ml-engine verify-reproduction \
  --config configs/competitions/<comp>.yaml \
  --run-id <RUN_ID> \
  --bundle-id <BUNDLE_ID>
```

`verify_reproduction_bundle()` performs five verification stages inside a clean temporary directory:
1. Safely extracts `reproduction_bundle.zip` and verifies every file's SHA-256 digest against `reproduction_manifest.json`.
2. Recomputes the immutable `dataset_hash` of the raw competition dataset and confirms exact identity.
3. Recomputes the official competition metric on OOF predictions and verifies agreement within `(rtol, atol)`.
4. Instantiates `InferencePredictor` inside the isolated directory, reloads every fold preprocessor, feature transformer, model weight artifact (verifying model SHA-256 digests), and stacking meta-model, and regenerates unseen test predictions from scratch.
5. Compares regenerated test predictions and formatted `submission.csv` against the original artifacts within `(rtol, atol)` and writes `verification_report.json`.
