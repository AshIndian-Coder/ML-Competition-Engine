# Architecture Overview — ML Competition Engine v1.3

## 1. Architectural Pattern

`ML-Competition-Engine` is implemented as a **modular monolith** packaged under `src/ml_engine/`. Every domain subsystem exposes typed contracts (`pydantic>=2.7`) and communicates across strictly acyclic layer boundaries.

## 2. Dependency Direction (Bottom-Up)

```text
cli
 └── orchestration
      ├── workers ──┬── training ──┬── models (lazy optional imports)
      ├── ensemble  │              ├── preprocessing
      ├── inference ┘              ├── features
      ├── submission               └── evaluation
      ├── competition_ops          ├── optimization
      └── reproduction             └── validation / problem / data
                                         └── tracking
                                              └── runtime
                                                   └── core
```

- **`core`** (`enums`, `exceptions`, `contracts`, `config`) depends only on the Python standard library, `pydantic`, and `pyyaml`.
- **`runtime`** (`paths`, `hardware`, `environment`, `logging`, `reproducibility`, `resource_policy`) depends only on `core` and `psutil`/`numpy` (with optional lazy `torch.cuda` probing).
- **`tracking`** (`artifact_store`, `experiment_store`, `event_log`, `provenance`) depends on `core` and `runtime`, implementing atomic writes and nested run-level artifact persistence.
- **`data` / `problem` / `validation`** depend on `core`, `runtime`, and `tracking`.
- **`preprocessing` / `features` / `models`** depend on `core` and `tracking`. Optional heavy ML libraries (`xgboost`, `lightgbm`, `catboost`, `torch`, `torchvision`) are imported lazily inside their respective adapter classes so importing `ml_engine` never requires optional frameworks.
- **`evaluation` / `training` / `optimization`** orchestrate fold-scoped feature engineering, fold-scoped preprocessing, cross-validation, OOF verification, Optuna TPE tuning, and checkpointing.
- **`workers` / `ensemble` / `inference` / `submission` / `competition_ops` / `reproduction`** build on validated experiment outputs and run manifests.
- **`orchestration` & `cli`** sit at the top, providing a unified single entry point (`ml-engine`).

## 3. Multi-Worker & Ensembling Principles

1. **No Synchronised Distributed Gradients or Weight Averaging**: Independent workers (e.g., local HP Victus RTX 5050 8 GB VRAM / 24 GB RAM and remote Kaggle GPU/CPU sessions) execute self-contained experiments on identical persisted split definitions (`fold_assignments.parquet` / `custom_splits/`).
2. **Offline Artifact Exchange**: Workers exchange experiments via SHA-256 verified outgoing assignment packages and incoming result packages without requiring a live central server.
3. **OOF Prediction-Level Blending**: Central aggregation aligns predictions strictly by `sample_id`, `fold`, and canonical `class_ordering`, combining models via mean, SLSQP simplex-weighted blending, rank averaging, or fold-safe meta-learner stacking.
