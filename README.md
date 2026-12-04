# ML-Competition-Engine (v1.3)

A modular, multi-worker machine learning competition platform designed for reproducible experimentation, leakage-safe cross-validation, offline local/Kaggle worker exchange, OOF prediction-level ensembling, competition compliance operations, and deterministic submission reproduction.

## Core Capabilities

- **Supported Tasks**: Binary classification, multiclass classification, regression, and multi-label classification.
- **Supported Modalities**: Tabular, time-series (tabular + raw 1D/multi-channel signal arrays), vision (RGB/grayscale images), and spectrograms.
- **Validation & Leakage Prevention**: K-Fold, Stratified K-Fold, Group K-Fold, Stratified Group K-Fold, TimeSeriesSplit, and Purged Temporal validation with persisted `fold_assignments.parquet` and `custom_splits/`.
- **Offline Multi-Worker Execution**: Independent training across Local (e.g., HP Victus RTX 5050 8 GB VRAM / 24 GB RAM) and Kaggle runtimes via SHA-256 checksummed outgoing/incoming worker packages without duplicating training code.
- **Prediction-Level Ensembling**: Strict sample-ID, fold, and canonical class-order alignment supporting uniform mean, SLSQP simplex-weighted blending, rank averaging, and out-of-fold meta-model stacking.
- **Run-Specific Artifact Hierarchy**: Complete auditable lifecycle under `artifacts/runs/<RUN_ID>/` and `artifacts/worker_packages/{outgoing,incoming}/`.

## Installation

Using `uv` (canonical dependency manager):

```bash
uv sync --extra all --extra dev
```

Or standard `pip`:

```bash
pip install -e ".[all,dev]"
```

## Configuration

- `configs/defaults.yaml`: Engine-wide default validation, preprocessing, feature, training, optimization, ensemble, and ops settings.
- `configs/competitions/example.yaml`: Pre-announcement placeholder. Populate only after official dataset release.
- `configs/runtimes/{local,kaggle}.yaml`: Hardware and memory policies.
- `configs/models/*.yaml` & `configs/search_spaces/*.yaml`: Model defaults and Optuna TPE search spaces.

## CLI Workflow

All workflows are exposed through the single `ml-engine` (`python -m ml_engine`) CLI:

```bash
# 1. Inspect runtime & validate competition config
ml-engine env-info
ml-engine validate-config --config configs/competitions/<comp>.yaml
ml-engine inspect-dataset --config configs/competitions/<comp>.yaml

# 2. Initialize run, register dataset manifest, and persist splits
ml-engine init-run --config configs/competitions/<comp>.yaml --run-id RUN_001
ml-engine eda --config configs/competitions/<comp>.yaml --run-id RUN_001

# 3. Train baselines & local candidates (with optional Optuna TPE tuning)
ml-engine train-baseline --config configs/competitions/<comp>.yaml --run-id RUN_001
ml-engine train-local --config configs/competitions/<comp>.yaml --run-id RUN_001 --model lightgbm --optimize

# 4. Offline Kaggle worker roundtrip
ml-engine worker-export --config configs/competitions/<comp>.yaml --run-id RUN_001 --model xgboost --worker-id KAGGLE_001
ml-engine worker-run --package-dir artifacts/worker_packages/outgoing/<PKG_ID> --data-dir /kaggle/input/<slug> --output-dir /kaggle/working/incoming/<PKG_ID> --platform kaggle
ml-engine worker-import --config configs/competitions/<comp>.yaml --run-id RUN_001 --package-path artifacts/worker_packages/incoming/<PKG_ID>

# 5. Evaluate ensembles, select champion, generate & validate submission
ml-engine compare-experiments --config configs/competitions/<comp>.yaml --run-id RUN_001
ml-engine evaluate-ensemble --config configs/competitions/<comp>.yaml --run-id RUN_001 --strategy weighted
ml-engine select-champion --config configs/competitions/<comp>.yaml --run-id RUN_001
ml-engine build-submission --config configs/competitions/<comp>.yaml --run-id RUN_001

# 6. Record uploads/leaderboard & verify deterministic reproduction bundle
ml-engine record-upload --config configs/competitions/<comp>.yaml --run-id RUN_001 --submission-id <SUB_ID>
ml-engine record-leaderboard --config configs/competitions/<comp>.yaml --run-id RUN_001 --submission-id <SUB_ID> --public-score 0.8912
ml-engine build-reproduction --config configs/competitions/<comp>.yaml --run-id RUN_001 --submission-id <SUB_ID>
ml-engine verify-reproduction --config configs/competitions/<comp>.yaml --run-id RUN_001 --bundle-id <BUNDLE_ID>
```

## Factory Doctor Production Trainer

The Factory Doctor round uses a dedicated, leakage-safe CatBoost trainer that
keeps splits, imputation, feature extraction, early stopping, OOF scoring, and
submission generation auditable and resumable:

```powershell
# Safe smoke test (1,200-row stratified subset)
.venv\Scripts\python.exe scripts\train_factory_doctor.py --smoke --fresh

# Full 5-fold, 3-seed GPU run
.venv\Scripts\python.exe scripts\train_factory_doctor.py --run-dir artifacts\factory_doctor\run_prod --device gpu
```

Press `Ctrl+C` to stop; rerun the same command to resume completed folds and
in-progress CatBoost snapshots. See `docs/factory_doctor_training.md` for the
leakage protocol, artifacts, metrics, sanity gates, and tuning options.

There is also an experimental 1D-CNN trainer on the raw vibration signal that
stacks fold-isolated CNN probabilities with the CatBoost OOF and selects the
best honest candidate:

```powershell
# Plumbing-only smoke test
.venv\Scripts\python.exe scripts\train_factory_doctor_cnn.py --smoke --fresh --device gpu

# Full CNN + CatBoost stack, resumable with the same command
.venv\Scripts\python.exe scripts\train_factory_doctor_cnn.py --run-dir artifacts\factory_doctor\run_cnn --device gpu
```

The full run requires the same 5-fold split as `run_prod_v2` and aborts if the
CatBoost fold assignment does not match. It re-scores CatBoost with the same
nested bias protocol, so if the CNN/stack does not beat 0.95829 honest OOF,
keep the existing `run_prod_v2/submission.csv`. See the training guide for
checkpoint/resume and stacking details.

## Testing & Quality Verification

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy src
uv run pytest
```

## Documentation

Detailed engineering specifications are located in `docs/`:
- `docs/architecture.md`
- `docs/module_specification.md`
- `docs/worker_protocol.md`
- `docs/artifact_lifecycle.md`
- `docs/competition_playbook.md`
- `docs/kaggle_setup.md`
- `docs/reproduction_guide.md`
- `docs/factory_doctor_training.md`
- `docs/adr/ADR-001` through `ADR-004`
