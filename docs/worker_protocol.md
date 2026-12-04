# Offline Worker Exchange Protocol

## 1. Lifecycle Overview

```text
Central Coordinator
   └── export_outgoing_package() -> artifacts/worker_packages/outgoing/<WORKER_PACKAGE_ID>/
         └── Transferred to Kaggle or Local Worker
               └── PackageExperimentRunner.execute_package()
                     └── export_incoming_package() -> artifacts/worker_packages/incoming/<WORKER_PACKAGE_ID>/
                           └── import_worker_package() -> Verified & materialized into:
                                 ├── artifacts/runs/<RUN_ID>/workers/<WORKER_ID>/
                                 └── artifacts/runs/<RUN_ID>/experiments/<EXP_ID>/
```

## 2. Outgoing Package Specification (`artifacts/worker_packages/outgoing/<WORKER_PACKAGE_ID>/`)

| Path | Description |
|---|---|
| `package_manifest.json` | Identifies `package_id`, `direction="outgoing"`, `run_id`, `experiment_id`, `destination_worker_id`, `dataset_hash`, `split_hash`, `code_version`. |
| `experiment_config.json` | Sanitized, portable resolved experiment configuration (no local machine absolute paths). |
| `dataset_manifest.json` | Expected file hashes, schema, and `dataset_hash`. |
| `split_manifest.json` | Exact split strategy and `split_hash`. |
| `fold_assignments.parquet` | Canonical sample-to-fold mapping (plus `splits/custom_splits/` when temporal splits are used). |
| `input_spec.json` | Logical relative dataset file names and optional `kaggle_dataset_slug`. |
| `bootstrap/engine_distribution/ml_engine_src.zip` | Self-contained `ml_engine` Python package for offline execution on Kaggle without internet access. |
| `bootstrap/kaggle_requirements.txt` | Pinned dependency specification. |
| `README.txt` | Operator execution instructions. |
| `checksums.sha256` | SHA-256 digests of every file in the outgoing package. |

## 3. Incoming Package Specification (`artifacts/worker_packages/incoming/<WORKER_PACKAGE_ID>/`)

| Path | Description |
|---|---|
| `worker_manifest.json` | Identifies `worker_id`, `package_id`, `direction="incoming"`, `run_id`, `experiment_ids`, `dataset_hash`, `split_hash`, `code_version`. |
| `experiment_config.json` | Exact resolved configuration executed by the worker. |
| `environment.json` | Captured OS, Python, library versions, CPU/RAM, GPU, and CUDA metadata. |
| `metrics.json` | Overall CV metrics, `selected_score`, `fold_score_std`, and error analysis. |
| `predictions/oof_predictions.parquet` | Full out-of-fold predictions preserving `sample_id`, `fold`, and canonical class columns. |
| `predictions/test_predictions.parquet` | Unlabeled test predictions preserving `sample_id` and `row_order`. |
| `models/` | Serialized fold models and `model_manifest.json` with SHA-256 hashes. |
| `checkpoints/` | Recoverable fold checkpoints. |
| `logs/` | Structured worker execution logs. |
| `checksums.sha256` | SHA-256 digests of every file in the incoming package. |

## 4. Central Importer Verification Gates

`import_worker_package()` rejects packages failing any of the following checks:
1. Archive corruption, symlinks, or path traversal (`..` or absolute paths).
2. Missing required files or any SHA-256 mismatch against `checksums.sha256` (including unlisted extra files).
3. Wrong package direction (e.g., passing an outgoing package to the importer).
4. Unknown `experiment_id` not registered in `runs/<RUN_ID>/experiments/`.
5. `dataset_hash` mismatch against `runs/<RUN_ID>/data/dataset_manifest.json`.
6. `split_hash` or fold assignment mismatch against `runs/<RUN_ID>/splits/split_manifest.json`.
7. Duplicate or missing sample IDs, incomplete OOF coverage, invalid shapes, NaN/Inf values, or non-canonical probability class ordering.
8. Model artifact SHA-256 mismatch against `models/model_manifest.json`.

Importing an already-accepted package with identical OOF digest is idempotent (`status="already_imported"`, `idempotent_skip=True`).
