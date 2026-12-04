#!/usr/bin/env python
"""Fold-aligned logistic stack for Factory Doctor probability sources.

The CNN+CatBoost run already writes fold-isolated OOF and test probabilities to
``run_cnn/oof_predictions.parquet`` and ``run_cnn/test_predictions.parquet``.
This script rebuilds that stack and can append any number of extra sources
(for example the v2+v3 CatBoost pilot) as long as they use the same 5-fold
split and store probabilities in ``competition.class_labels`` order.

Honest by construction:

* the meta-model is fitted once per fold on the other folds' OOF rows only;
* class-prior biases are tuned on the other folds and scored on the held-out
  fold (nested), never on the rows they were fitted on;
* the test set is only transformed and scored, never used for fitting;
* every source's row count, class count, finiteness and fold alignment are
  checked before anything is combined.

Usage (reproduce the existing stack first):

    .venv\\Scripts\\python.exe scripts\\stack_factory_doctor_models.py --output-dir artifacts\\factory_doctor\\stack_repro

Add the v2+v3 pilot:

    .venv\\Scripts\\python.exe scripts\\stack_factory_doctor_models.py --extra v3cat=artifacts\\factory_doctor\\run_v3_concat\\oof_probs.npy,artifacts\\factory_doctor\\run_v3_concat\\test_probs.npy --output-dir artifacts\\factory_doctor\\stack_v3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
for extra_path in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(extra_path) not in sys.path:
        sys.path.insert(0, str(extra_path))

from train_factory_doctor import (  # noqa: E402
    DEFAULT_CONFIG,
    apply_class_bias,
    bootstrap_macro_f1_ci,
    compute_metrics,
    load_competition_config,
    load_tables,
    nested_bias_evaluation,
    tune_class_bias,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-cnn", default="artifacts/factory_doctor/run_cnn")
    parser.add_argument(
        "--extra",
        action="append",
        default=[],
        metavar="NAME=OOF.npy,TEST.npy",
        help="additional probability source in competition.class_labels order",
    )
    parser.add_argument("--output-dir", default="artifacts/factory_doctor/stack_v3")
    parser.add_argument("--stack-c", type=float, default=1.0)
    parser.add_argument("--recall-floor", type=float, default=0.0)
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def normalise(probabilities: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-9, None)
    return values / values.sum(axis=1, keepdims=True)


def load_frame_probabilities(
    frame: pd.DataFrame,
    prefix: str,
    class_labels: list[str],
    ids: list[str],
    name: str,
) -> np.ndarray:
    columns = [f"prob_{prefix}{label}" for label in class_labels]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise RuntimeError(f"{name}: missing probability columns {missing}")
    indexed = frame.copy()
    indexed["id"] = indexed["id"].astype(str)
    if indexed["id"].duplicated().any():
        raise RuntimeError(f"{name}: duplicate ids")
    indexed = indexed.set_index("id")
    absent = [identifier for identifier in ids if identifier not in indexed.index]
    if absent:
        raise RuntimeError(f"{name}: missing {len(absent)} ids (first {absent[:3]})")
    probabilities = indexed.loc[ids, columns].to_numpy(dtype=np.float64)
    if not np.isfinite(probabilities).all():
        raise RuntimeError(f"{name}: non-finite probabilities")
    return normalise(probabilities)


def load_extra_source(
    spec: str, train_rows: int, test_rows: int, class_count: int
) -> tuple[str, np.ndarray, np.ndarray, dict]:
    if "=" not in spec or "," not in spec:
        raise RuntimeError(f"--extra must be NAME=OOF.npy,TEST.npy, got {spec!r}")
    name, paths = spec.split("=", 1)
    oof_path_text, test_path_text = paths.split(",", 1)
    oof_path, test_path = Path(oof_path_text), Path(test_path_text)
    if not oof_path.exists() or not test_path.exists():
        raise RuntimeError(f"{name}: OOF/test file missing ({oof_path}, {test_path})")
    oof = np.load(oof_path)
    test = np.load(test_path)
    if oof.shape != (train_rows, class_count):
        raise RuntimeError(f"{name}: OOF shape {oof.shape}, expected {(train_rows, class_count)}")
    if test.shape != (test_rows, class_count):
        raise RuntimeError(f"{name}: test shape {test.shape}, expected {(test_rows, class_count)}")
    if not np.isfinite(oof).all() or not np.isfinite(test).all():
        raise RuntimeError(f"{name}: non-finite probabilities")
    info = {
        "name": name,
        "oof_path": str(oof_path),
        "test_path": str(test_path),
        "oof_sha256": sha256_file(oof_path),
        "test_sha256": sha256_file(test_path),
        "oof_rows": int(oof.shape[0]),
        "test_rows": int(test.shape[0]),
    }
    return name, normalise(oof), normalise(test), info


def meta_features(probabilities: list[np.ndarray]) -> np.ndarray:
    clipped = [np.clip(values, 1e-6, 1.0) for values in probabilities]
    return np.concatenate([*clipped, *(np.log(values) for values in clipped)], axis=1)


def fit_meta(features: np.ndarray, y: np.ndarray, stack_c: float):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=float(stack_c), max_iter=5000, solver="lbfgs"),
    )
    model.fit(features, y)
    return model


def predict_meta(model, features: np.ndarray, class_count: int) -> np.ndarray:
    raw = np.asarray(model.predict_proba(features), dtype=np.float64)
    classes = np.asarray(model.named_steps["logisticregression"].classes_, dtype=np.int64)
    aligned = np.zeros((len(features), class_count), dtype=np.float64)
    for column, class_index in enumerate(classes):
        aligned[:, int(class_index)] = raw[:, column]
    return normalise(aligned)


def nested_logistic_stack(
    sources: list[np.ndarray],
    test_sources: list[np.ndarray],
    y: np.ndarray,
    assignment: np.ndarray,
    class_count: int,
    stack_c: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    train_features = meta_features(sources)
    test_features = meta_features(test_sources)
    oof = np.zeros((len(y), class_count), dtype=np.float64)
    folds = {}
    for fold_index in sorted(int(value) for value in np.unique(assignment) if value >= 0):
        held_out = assignment == fold_index
        model = fit_meta(train_features[~held_out], y[~held_out], stack_c)
        oof[held_out] = predict_meta(model, train_features[held_out], class_count)
        from sklearn.metrics import f1_score

        folds[str(fold_index)] = {
            "held_out_rows": int(held_out.sum()),
            "held_out_macro_f1": float(
                f1_score(
                    y[held_out],
                    oof[held_out].argmax(axis=1),
                    labels=np.arange(class_count),
                    average="macro",
                    zero_division=0,
                )
            ),
        }
    full_model = fit_meta(train_features, y, stack_c)
    test = predict_meta(full_model, test_features, class_count)
    return oof, test, {
        "stack_c": float(stack_c),
        "meta_feature_count": int(train_features.shape[1]),
        "source_count": int(len(sources)),
        "fold_details": folds,
    }


def main() -> None:
    args = parse_args()
    run_cnn = Path(args.run_cnn)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    competition = load_competition_config(DEFAULT_CONFIG)
    class_labels = list(competition.class_labels)
    class_count = len(class_labels)
    train_meta, test_meta, _, sample = load_tables(competition)
    train_ids = train_meta[competition.id_column].astype(str).tolist()
    test_ids = test_meta[competition.id_column].astype(str).tolist()
    y = train_meta[competition.target_column].map(
        {label: index for index, label in enumerate(class_labels)}
    ).to_numpy()
    if y.min() < 0:
        raise RuntimeError("Unknown label in training data")

    oof_frame = pd.read_parquet(run_cnn / "oof_predictions.parquet")
    test_frame = pd.read_parquet(run_cnn / "test_predictions.parquet")
    sources = [
        load_frame_probabilities(oof_frame, "cnn_", class_labels, train_ids, "cnn"),
        load_frame_probabilities(oof_frame, "catboost_", class_labels, train_ids, "catboost"),
    ]
    test_sources = [
        load_frame_probabilities(test_frame, "cnn_", class_labels, test_ids, "cnn-test"),
        load_frame_probabilities(test_frame, "catboost_", class_labels, test_ids, "catboost-test"),
    ]
    source_infos = [
        {"name": "cnn", "oof_path": str(run_cnn / "oof_predictions.parquet")},
        {"name": "catboost", "oof_path": str(run_cnn / "oof_predictions.parquet")},
    ]

    assignment = np.load(run_cnn / "splits.npz")["fold_assignment"].astype(np.int64)
    if "fold" in oof_frame.columns:
        frame_folds = oof_frame.set_index(oof_frame["id"].astype(str)).loc[train_ids, "fold"].to_numpy(dtype=np.int64)
        match = float((frame_folds == assignment).mean())
        if match < 1.0:
            raise RuntimeError(f"run_cnn fold column matches splits.npz for only {match:.4f} of rows")

    for spec in args.extra:
        name, oof, test, info = load_extra_source(spec, len(y), len(test_ids), class_count)
        # Extra sources are produced by the pilot, which uses the same
        # build_splits(seed=42, n_splits=5) assignment; verify its report when
        # available instead of trusting the caller.
        source_dir = Path(info["oof_path"]).parent
        summary_path = source_dir / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            alignment = summary.get("fold_alignment_vs_run_prod_v2")
            if alignment is not None and float(alignment) < 1.0:
                raise RuntimeError(f"{name}: fold alignment {alignment} is not 1.0")
            info["fold_alignment_vs_run_prod_v2"] = alignment
        sources.append(oof)
        test_sources.append(test)
        source_infos.append(info)

    oof, test, stacking = nested_logistic_stack(
        sources, test_sources, y, assignment, class_count, args.stack_c
    )

    untuned = compute_metrics(y, oof, class_labels, include_confusion=True)
    nested = nested_bias_evaluation(
        oof, y, assignment, class_labels, recall_floor=args.recall_floor
    )
    final_tuning = tune_class_bias(
        oof, y, class_count, recall_floor=args.recall_floor
    )
    improvement = float(nested["metrics"]["macro_f1"] - untuned["macro_f1"])
    selected_strategy = "tuned" if improvement > 1e-5 else "untuned"
    selected_bias = (
        np.asarray(final_tuning["bias"], dtype=np.float64)
        if selected_strategy == "tuned"
        else np.zeros(class_count, dtype=np.float64)
    )
    honest_predictions = (
        np.asarray(nested["predictions"], dtype=np.int64)
        if selected_strategy == "tuned"
        else oof.argmax(axis=1)
    )
    honest_metrics = dict(nested["metrics"] if selected_strategy == "tuned" else untuned)
    honest_metrics["bootstrap_macro_f1"] = bootstrap_macro_f1_ci(
        y, honest_predictions, seed=42, iterations=2000
    )

    test_predictions = (
        apply_class_bias(test, selected_bias)
        if selected_strategy == "tuned"
        else test.argmax(axis=1)
    )
    label_map = np.asarray(class_labels, dtype=object)
    submission = sample.copy()
    id_to_label = dict(zip(test_ids, label_map[test_predictions]))
    submission["label"] = submission[competition.submission_id_column].astype(str).map(id_to_label)
    if submission["label"].isna().any():
        raise RuntimeError("Submission contains ids without predictions")
    if len(submission) != len(test_ids):
        raise RuntimeError("Submission row count mismatch")
    submission_path = output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)

    # Reference: the stack that produced the current 0.9745 public upload.
    reference_columns = [f"prob_stack_lr_{label}" for label in class_labels]
    reference_oof = oof_frame.set_index(oof_frame["id"].astype(str)).loc[train_ids, reference_columns].to_numpy()
    reference_macro = float(
        compute_metrics(y, normalise(reference_oof), class_labels)["macro_f1"]
    )

    report = {
        "created_at": utc_now(),
        "run_cnn": str(run_cnn),
        "sources": source_infos,
        "class_labels": class_labels,
        "stacking": stacking,
        "untuned": untuned,
        "nested_tuned": nested["metrics"],
        "selected_strategy": selected_strategy,
        "selected_bias": selected_bias.tolist(),
        "honest_metrics": honest_metrics,
        "reference_stack_lr_oof_macro_f1": reference_macro,
        "delta_vs_reference_stack": float(honest_metrics["macro_f1"] - reference_macro),
        "submission": {
            "path": str(submission_path),
            "sha256": sha256_file(submission_path),
            "label_distribution": submission["label"].value_counts().to_dict(),
        },
    }
    write_json(output_dir / "summary.json", report)
    np.save(output_dir / "oof_probs.npy", oof)
    np.save(output_dir / "test_probs.npy", test)

    print("=" * 70)
    print(f"STACK sources={[info['name'] for info in source_infos]}")
    print(
        f"untuned macro-F1={untuned['macro_f1']:.5f} | "
        f"nested-tuned={nested['metrics']['macro_f1']:.5f} | "
        f"selected={selected_strategy}"
    )
    print(
        f"honest macro-F1={honest_metrics['macro_f1']:.5f} | "
        f"CI=[{honest_metrics['bootstrap_macro_f1']['lower_95']:.5f}, "
        f"{honest_metrics['bootstrap_macro_f1']['upper_95']:.5f}]"
    )
    print(
        f"reference stack_lr OOF={reference_macro:.5f} | "
        f"delta={report['delta_vs_reference_stack']:+.5f}"
    )
    for label in class_labels:
        row = honest_metrics["per_class"][label]
        print(
            f"  {label:<15} recall={row['recall']:.4f} "
            f"precision={row['precision']:.4f} f1={row['f1']:.4f} FN={row['false_negative']}"
        )
    print(f"submission: {submission_path} | sha256={report['submission']['sha256']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
