# ADR-001: Modular Monolith with Lazy Optional ML Frameworks

## Status
Accepted (v1.3)

## Context
Competition workflows span data validation, CV splitting, tabular/timeseries/vision preprocessing, GBDTs, neural networks, Optuna optimization, offline multi-worker execution, OOF ensembling, compliance tracking, and submission verification. Splitting into microservices adds operational overhead without benefit, whereas a flat script repository causes tight coupling and circular imports.

## Decision
Adopt a `src/ml_engine/` modular monolith with strict bottom-up dependency layering (`core -> runtime -> tracking -> data/problem/validation -> preprocessing/features/models -> evaluation/training/optimization -> workers/ensemble/inference/submission/ops/reproduction -> orchestration -> cli`). Isolate optional heavy libraries (`xgboost`, `lightgbm`, `catboost`, `torch`, `torchvision`) behind lazy adapter imports.

## Consequences
- Core engine, CLI, data validation, and artifact management run in lightweight CPU environments without GPU frameworks installed.
- Both local and Kaggle runtimes execute the exact same package without code duplication.
