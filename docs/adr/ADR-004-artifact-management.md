# ADR-004: Run-Scoped Nested Artifact Hierarchy and Immutable Records

## Status
Accepted (v1.3)

## Context
Flat `models/` or `submissions/` directories overwrite prior results, lose provenance between submissions and CV experiments, and prevent reliable champion rollback or post-competition reproduction.

## Decision
Store all execution state inside `artifacts/runs/<RUN_ID>/` with dedicated subdirectories for `data/`, `splits/`, `experiments/<EXP_ID>/`, `workers/<WORKER_ID>/`, `ensembles/<ENSEMBLE_ID>/`, `champion/`, `submissions/<SUBMISSION_ID>/`, `reproduction/<BUNDLE_ID>/`, `reports/`, and `logs/`. Use atomic temporary-file-and-rename writes, immutable submission directories, and append-only `promotion_history.jsonl`.

## Consequences
- Multiple simultaneous or sequential competition runs coexist cleanly.
- Previous champions and validated/rejected submissions are preserved permanently for audit and rollback.
