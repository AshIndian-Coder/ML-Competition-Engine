from __future__ import annotations

import html
from typing import Any

import numpy as np

from ml_engine.core.config import CompetitionConfig
from ml_engine.core.contracts import utc_now_iso
from ml_engine.core.enums import TaskType
from ml_engine.data.io import LoadedDatasetBundle
from ml_engine.data.schema import infer_feature_schema, verify_required_columns


def generate_data_profile(
    bundle: LoadedDatasetBundle,
    competition: CompetitionConfig,
) -> dict[str, Any]:
    train_df = bundle.train_df
    test_df = bundle.test_df
    feature_cols = verify_required_columns(train_df, test_df, competition)
    schema = infer_feature_schema(train_df, feature_cols)

    numeric_stats: dict[str, dict[str, float]] = {}
    categorical_stats: dict[str, dict[str, Any]] = {}
    for spec in schema:
        series = train_df[spec.name]
        if spec.semantic_type == "numeric":
            clean = series.dropna().astype(float)
            if not clean.empty:
                numeric_stats[spec.name] = {
                    "mean": round(float(clean.mean()), 6),
                    "std": round(float(clean.std(ddof=0)), 6),
                    "min": round(float(clean.min()), 6),
                    "p50": round(float(clean.median()), 6),
                    "max": round(float(clean.max()), 6),
                    "missing_fraction": spec.missing_fraction,
                }
        else:
            vc = series.astype(str).value_counts().head(5)
            categorical_stats[spec.name] = {
                "cardinality": spec.cardinality,
                "missing_fraction": spec.missing_fraction,
                "top_values": {str(k): int(v) for k, v in vc.items()},
            }

    target_summary: dict[str, Any] = {"columns": competition.target_columns}
    if competition.task_type in {TaskType.BINARY, TaskType.MULTICLASS}:
        tcol = competition.target_columns[0]
        counts = train_df[tcol].astype(str).value_counts()
        ratios = (counts / max(len(train_df), 1)).round(6)
        min_ratio = float(ratios.min()) if not ratios.empty else 0.0
        target_summary["class_counts"] = {str(k): int(v) for k, v in counts.items()}
        target_summary["class_ratios"] = {str(k): float(v) for k, v in ratios.items()}
        target_summary["minority_ratio"] = min_ratio
        target_summary["is_imbalanced"] = bool(min_ratio < 0.2)
    elif competition.task_type == TaskType.REGRESSION:
        tcol = competition.target_columns[0]
        clean_t = train_df[tcol].astype(float)
        target_summary["mean"] = round(float(clean_t.mean()), 6)
        target_summary["std"] = round(float(clean_t.std(ddof=0)), 6)
        target_summary["min"] = round(float(clean_t.min()), 6)
        target_summary["max"] = round(float(clean_t.max()), 6)
        target_summary["skew"] = round(float(clean_t.skew()) if len(clean_t) > 2 else 0.0, 6)
    else:
        pos_rates = {
            col: round(float(train_df[col].astype(float).mean()), 6) for col in competition.target_columns
        }
        target_summary["positive_rates"] = pos_rates

    array_summary: dict[str, Any] = {}
    if bundle.train_arrays is not None:
        arr = bundle.train_arrays
        array_summary = {
            "train_shape": list(arr.shape),
            "test_shape": list(bundle.test_arrays.shape) if bundle.test_arrays is not None else [],
            "dtype": str(arr.dtype),
            "mean": round(float(np.mean(arr)), 6),
            "std": round(float(np.std(arr)), 6),
            "min": round(float(np.min(arr)), 6),
            "max": round(float(np.max(arr)), 6),
        }

    group_summary: dict[str, Any] = {}
    if competition.group_column and competition.group_column in train_df.columns:
        g_counts = train_df[competition.group_column].value_counts()
        group_summary = {
            "group_column": competition.group_column,
            "unique_groups": int(g_counts.shape[0]),
            "max_group_size": int(g_counts.max()),
            "min_group_size": int(g_counts.min()),
        }

    return {
        "generated_at": utc_now_iso(),
        "competition_id": competition.competition_id,
        "task_type": competition.task_type.value,
        "modality": competition.modality.value,
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "feature_count": len(feature_cols),
        "numeric_feature_count": len(numeric_stats),
        "categorical_feature_count": len(categorical_stats),
        "numeric_stats": numeric_stats,
        "categorical_stats": categorical_stats,
        "target_summary": target_summary,
        "group_summary": group_summary,
        "array_summary": array_summary,
    }


def render_profile_html(profile: dict[str, Any]) -> str:
    comp_id = html.escape(str(profile.get("competition_id", "")))
    task = html.escape(str(profile.get("task_type", "")))
    modality = html.escape(str(profile.get("modality", "")))
    train_shape = html.escape(str(profile.get("train_shape", [])))
    test_shape = html.escape(str(profile.get("test_shape", [])))

    num_rows = []
    for name, stats in profile.get("numeric_stats", {}).items():
        num_rows.append(
            f"<tr><td>{html.escape(name)}</td><td>{stats['mean']}</td>"
            f"<td>{stats['std']}</td><td>{stats['min']}</td><td>{stats['p50']}</td>"
            f"<td>{stats['max']}</td><td>{stats['missing_fraction']}</td></tr>"
        )
    num_table = "\n".join(num_rows) or "<tr><td colspan='7'>None</td></tr>"

    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>EDA Profile - {comp_id}</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:2rem;color:#1f2937;}"
        "table{border-collapse:collapse;width:100%;margin-top:1rem;}"
        "th,td{border:1px solid #d1d5db;padding:0.5rem;text-align:left;}"
        "th{background:#f3f4f6;}</style></head><body>"
        f"<h1>Dataset Profile: {comp_id}</h1>"
        f"<p><strong>Task:</strong> {task} | <strong>Modality:</strong> {modality} | "
        f"<strong>Train:</strong> {train_shape} | <strong>Test:</strong> {test_shape}</p>"
        "<h2>Target Summary</h2>"
        f"<pre>{html.escape(str(profile.get('target_summary', {})))}</pre>"
        "<h2>Numeric Features</h2>"
        "<table><thead><tr><th>Feature</th><th>Mean</th><th>Std</th><th>Min</th>"
        "<th>Median</th><th>Max</th><th>Missing</th></tr></thead>"
        f"<tbody>{num_table}</tbody></table>"
        "</body></html>\n"
    )
