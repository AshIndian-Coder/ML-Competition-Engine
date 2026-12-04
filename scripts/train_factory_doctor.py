#!/usr/bin/env python
"""Production-grade Factory Doctor training pipeline.

This script is deliberately self-contained and competition-specific.  It keeps
every step auditable instead of hiding decisions inside a generic engine:

* splits are created before any feature engineering, imputation or scaling;
* every fold fits its own metadata imputer and feature extractor on that fold's
  training rows only, then transforms validation/test rows;
* early stopping uses an inner holdout carved out of the training fold, never
  the outer validation fold, so OOF scores are honest;
* the competition test set is never used for fitting or model selection;
* a dummy classifier and a shuffled-target permutation run are hard gates;
* CatBoost snapshots plus per-fold artifacts make Ctrl+C safe to resume;
* class-prior biases are tuned for macro-F1, and the reported tuned score is
  nested (biases fitted on other folds' OOF rows), not an optimistic in-sample
  number;
* per-class recall, false-negative counts and confusion matrices are reported;
* the submission is checked against the sample-submission ID order before it is
  written.

Usage (from the repository root):

    .venv\\Scripts\\python.exe scripts\\train_factory_doctor.py --smoke

    .venv\\Scripts\\python.exe scripts\\train_factory_doctor.py ^
        --run-dir artifacts\\factory_doctor\\run_prod --device gpu

Resume after Ctrl+C by running the exact same command again.  Use --fresh only
when you intentionally want to discard the run directory.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import random
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sklearn.feature_selection import mutual_info_classif  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

from ml_engine.features.factory_doctor import FactoryDoctorFeatureExtractor  # noqa: E402

SCRIPT_VERSION = "1.0.0"
STATE_VERSION = 1
CACHE_VERSION = 2
LOGGER = logging.getLogger("factory_doctor")

DEFAULT_CONFIG = REPO_ROOT / "configs/competitions/factory_doctor_round1.yaml"
DEFAULT_MODEL_CONFIG = REPO_ROOT / "configs/models/factory_doctor_catboost.yaml"
DEFAULT_SEEDS = "42,2024,7"


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def format_seconds(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    hours, remainder = divmod(int(round(seconds)), 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(payload), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp.npy")
    np.save(temp, array, allow_pickle=False)
    os.replace(temp, path)


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp.npz")
    np.savez(temp, **arrays)
    os.replace(temp, path)


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


class TeeStream:
    """Duplicate writes to the terminal and the run log file.

    CatBoost fits run on a background thread when the progress monitor is
    active, so writes are serialised to avoid interleaved log lines.
    """

    def __init__(self, *streams: Any) -> None:
        self._streams = streams
        self._lock = threading.Lock()

    def write(self, data: str) -> int:
        with self._lock:
            for stream in self._streams:
                try:
                    stream.write(data)
                except Exception:  # pragma: no cover - terminal edge cases
                    pass
        return len(data)

    def flush(self) -> None:
        with self._lock:
            for stream in self._streams:
                try:
                    stream.flush()
                except Exception:  # pragma: no cover
                    pass

    def isatty(self) -> bool:
        return False

    @property
    def encoding(self) -> str:
        return getattr(self._streams[0], "encoding", "utf-8") or "utf-8"


def configure_logging(log_path: Path, verbose: bool = True) -> tuple[Any, Any]:
    """Configure logging and tee stdout/stderr into the run log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)
    LOGGER.handlers.clear()
    LOGGER.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    LOGGER.addHandler(stream_handler)

    log_handle = log_path.open("a", encoding="utf-8", buffering=1)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)

    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = TeeStream(original_stdout, log_handle)  # type: ignore[assignment]
    sys.stderr = TeeStream(original_stderr, log_handle)  # type: ignore[assignment]
    return original_stdout, original_stderr


class TrainingProgressMonitor:
    """Print CatBoost progress by tailing the TSV files CatBoost writes.

    CatBoost's GPU implementation does not support Python callbacks, so per-iteration
    values cannot be collected through ``callbacks=[...]``.  CatBoost does write
    ``learn_error.tsv``, ``test_error.tsv`` and ``time_left.tsv`` into ``train_dir``
    when ``allow_writing_files=True``, so a small daemon thread polls those files
    and prints one compact line per ``log_every`` completed iteration.  A monitor
    failure can never interrupt training; it only suppresses progress output.
    """

    def __init__(
        self,
        train_dir: Path,
        log_every: int,
        *,
        stage_label: str,
        device: str,
        total_iterations: int,
        learning_rate: float,
        started_at: float | None = None,
        poll_seconds: float = 0.5,
    ) -> None:
        self.train_dir = train_dir
        self.log_every = max(1, int(log_every))
        self.stage_label = stage_label
        self.device = device
        self.total_iterations = max(1, int(total_iterations))
        self.learning_rate = float(learning_rate)
        self.started_at = time.perf_counter() if started_at is None else started_at
        self.poll_seconds = max(0.1, float(poll_seconds))
        self._stop_event = threading.Event()
        self._poll_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._printed_iteration = -1
        self._printed_rows = 0
        self._rows_seen = 0
        self._first_iteration: int | None = None

    @property
    def printed_rows(self) -> int:
        return self._printed_rows

    @property
    def saw_rows(self) -> bool:
        return self._rows_seen > 0

    def start(self) -> "TrainingProgressMonitor":
        self._thread = threading.Thread(
            target=self._loop,
            name=f"progress-{self.stage_label}".replace("/", "-").replace(" ", "_"),
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        # Capture the final rows even if the fit finished between two polls.
        try:
            self._poll()
        except Exception:  # diagnostics must never break training
            pass
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._poll()
            except Exception:  # diagnostics must never break training
                pass
            self._stop_event.wait(self.poll_seconds)

    @staticmethod
    def _column_indexes(header: Sequence[str]) -> dict[str, int]:
        indexes: dict[str, int] = {}
        for index, name in enumerate(header):
            lowered = name.strip().lower()
            if lowered in {"iter", "iteration", "tree"} and "iter" not in indexes:
                indexes["iter"] = index
            elif "totalf1" in lowered and "macro_f1" not in indexes:
                indexes["macro_f1"] = index
            elif "multiclass" in lowered and "loss" not in indexes:
                indexes["loss"] = index
            elif "accuracy" in lowered and "accuracy" not in indexes:
                indexes["accuracy"] = index
        return indexes

    @classmethod
    def _read_tsv(cls, path: Path) -> list[dict[str, float]]:
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                lines = [line.rstrip("\r\n") for line in handle]
        except OSError:
            return []
        if len(lines) < 2:
            return []
        header = [part.strip() for part in lines[0].split("\t")]
        indexes = cls._column_indexes(header)
        if "iter" not in indexes:
            return []
        rows: list[dict[str, float]] = []
        for line in lines[1:]:
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < len(header):
                continue
            try:
                iteration = int(float(parts[indexes["iter"]]))
            except (TypeError, ValueError):
                continue
            row: dict[str, float] = {"iter": float(iteration)}
            for name in ("loss", "macro_f1", "accuracy"):
                column = indexes.get(name)
                if column is None:
                    continue
                try:
                    row[name] = float(parts[column])
                except (TypeError, ValueError):
                    pass
            rows.append(row)
        return rows

    @classmethod
    def _read_time_left(cls, path: Path) -> dict[int, float]:
        """Return CatBoost's own remaining-time estimates, in seconds."""
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                lines = [line.rstrip("\r\n") for line in handle]
        except OSError:
            return {}
        if len(lines) < 2:
            return {}
        header = [part.strip().lower() for part in lines[0].split("\t")]
        try:
            iter_index = header.index("iter")
        except ValueError:
            return {}
        remaining_index = header.index("remaining") if "remaining" in header else None
        if remaining_index is None:
            return {}
        values: dict[int, float] = {}
        for line in lines[1:]:
            parts = line.split("\t")
            if len(parts) < len(header):
                continue
            try:
                iteration = int(float(parts[iter_index]))
                values[iteration] = float(parts[remaining_index]) / 1000.0
            except (TypeError, ValueError):
                continue
        return values

    def _poll(self) -> None:
        with self._poll_lock:
            self._poll_rows()

    def _poll_rows(self) -> None:
        learn_rows = self._read_tsv(self.train_dir / "learn_error.tsv")
        if not learn_rows:
            return
        self._rows_seen = max(self._rows_seen, len(learn_rows))
        test_rows = {
            int(row["iter"]): row for row in self._read_tsv(self.train_dir / "test_error.tsv")
        }
        time_left = self._read_time_left(self.train_dir / "time_left.tsv")
        for row in learn_rows:
            iteration = int(row["iter"])
            if self._first_iteration is None:
                self._first_iteration = iteration
            if iteration % self.log_every != 0 or iteration <= self._printed_iteration:
                continue
            test_row = test_rows.get(iteration, {})
            elapsed = time.perf_counter() - self.started_at
            remaining = self._estimate_remaining(iteration, elapsed, time_left.get(iteration))
            LOGGER.info(
                "PROGRESS [%s][%s] iter %4d/%d | learn_loss=%s | val_loss=%s | "
                "val_macroF1=%s | val_acc=%s | lr=%.5f | elapsed=%s | eta=%s",
                self.stage_label,
                self.device,
                iteration,
                self.total_iterations,
                self._format_value(row.get("loss")),
                self._format_value(test_row.get("loss")),
                self._format_value(test_row.get("macro_f1")),
                self._format_value(test_row.get("accuracy")),
                self.learning_rate,
                format_seconds(elapsed),
                format_seconds(remaining) if remaining is not None else "n/a",
            )
            self._printed_iteration = iteration
            self._printed_rows += 1

    @staticmethod
    def _format_value(value: float | None, digits: int = 5) -> str:
        if value is None:
            return "n/a"
        return f"{float(value):.{digits}f}"

    def _estimate_remaining(
        self,
        iteration: int,
        elapsed: float,
        catboost_remaining_seconds: float | None,
    ) -> float | None:
        if catboost_remaining_seconds is not None:
            return max(0.0, catboost_remaining_seconds)
        completed = iteration - (self._first_iteration or iteration) + 1
        remaining = self.total_iterations - 1 - iteration
        if remaining <= 0:
            return 0.0
        if completed <= 0:
            return None
        return max(0.0, elapsed / completed * remaining)


def reset_catboost_tsv_files(train_dir: Path) -> None:
    """Remove stale per-iteration files so a fallback/resume cannot print old rows."""
    train_dir.mkdir(parents=True, exist_ok=True)
    for name in ("learn_error.tsv", "test_error.tsv", "time_left.tsv"):
        (train_dir / name).unlink(missing_ok=True)


def log_section(title: str) -> None:
    LOGGER.info("")
    LOGGER.info("=" * 78)
    LOGGER.info(title)
    LOGGER.info("=" * 78)


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing YAML file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return payload


def resolve_path(path_text: str, base: Path = REPO_ROOT) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else (base / path).resolve()


def parse_seeds(text: str) -> tuple[int, ...]:
    seeds: list[int] = []
    for chunk in str(text).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        seeds.append(int(chunk))
    if not seeds:
        raise ValueError("At least one seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds are not allowed: {seeds}")
    return tuple(seeds)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CompetitionConfig:
    path: Path
    seed: int
    n_splits: int
    task_type: str
    metric: str
    id_column: str
    target_column: str
    class_labels: tuple[str, ...]
    data_dir: Path
    train_meta_path: Path
    test_meta_path: Path
    train_signal_path: Path
    test_signal_path: Path
    bearings_path: Path
    sample_submission_path: Path
    submission_id_column: str
    submission_target_column: str
    raw: dict[str, Any] = field(repr=False)


@dataclass
class TrainSettings:
    config_path: Path
    run_dir: Path
    device: str
    smoke: bool
    fresh: bool
    n_splits: int
    seeds: tuple[int, ...]
    iterations: int
    depth: int
    learning_rate: float
    l2_leaf_reg: float
    early_stopping_rounds: int
    inner_holdout: float
    log_every: int
    snapshot_interval: int
    thread_count: int
    class_weight_power: float
    recall_floor: float
    tune_biases: bool
    refit_full: bool
    run_permutation: bool
    permutation_iterations: int
    max_train_rows: int | None
    submission_name: str
    feature_cache: bool
    allow_sanity_failure: bool
    time_budget_minutes: float | None
    fingerprint: str = ""

    @property
    def is_smoke(self) -> bool:
        return self.smoke

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "script_version": SCRIPT_VERSION,
            "run_dir": str(self.run_dir),
            "device_requested": self.device,
            "smoke": self.smoke,
            "n_splits": self.n_splits,
            "seeds": list(self.seeds),
            "iterations": self.iterations,
            "depth": self.depth,
            "learning_rate": self.learning_rate,
            "l2_leaf_reg": self.l2_leaf_reg,
            "early_stopping_rounds": self.early_stopping_rounds,
            "inner_holdout": self.inner_holdout,
            "log_every": self.log_every,
            "snapshot_interval_seconds": self.snapshot_interval,
            "thread_count": self.thread_count,
            "class_weight_power": self.class_weight_power,
            "recall_floor": self.recall_floor,
            "tune_biases": self.tune_biases,
            "refit_full": self.refit_full,
            "run_permutation": self.run_permutation,
            "permutation_iterations": self.permutation_iterations,
            "max_train_rows": self.max_train_rows,
            "submission_name": self.submission_name,
            "feature_cache": self.feature_cache,
            "allow_sanity_failure": self.allow_sanity_failure,
            "time_budget_minutes": self.time_budget_minutes,
        }


class InterruptedTraining(RuntimeError):
    """User interrupted training or the optional time budget expired."""


def load_competition_config(path: Path) -> CompetitionConfig:
    raw = load_yaml(path)
    dataset = raw.get("dataset", {})
    paths = raw.get("paths", {})
    validation = raw.get("validation", {})
    submission = raw.get("submission", {})

    target_columns = raw.get("target_columns") or []
    class_labels = tuple(str(label) for label in raw.get("class_labels") or [])
    if len(target_columns) != 1:
        raise ValueError("This trainer expects exactly one target column")
    if raw.get("task_type") != "multiclass":
        raise ValueError("This trainer expects task_type: multiclass")
    if raw.get("metric") != "f1_macro":
        raise ValueError("This trainer expects metric: f1_macro")
    if len(class_labels) < 2:
        raise ValueError("At least two class labels are required")

    data_dir = resolve_path(paths.get("data_dir", "data"))
    required_dataset_keys = (
        "train_path",
        "test_path",
        "signal_path",
        "test_signal_path",
        "sample_submission_path",
    )
    missing = [key for key in required_dataset_keys if not dataset.get(key)]
    if missing:
        raise ValueError(f"Competition config is missing dataset keys: {missing}")
    auxiliary = dataset.get("auxiliary_paths") or {}
    bearings_rel = auxiliary.get("bearings")
    if not bearings_rel:
        raise ValueError("Competition config is missing auxiliary_paths.bearings")

    submission_id = str(submission.get("id_column") or raw.get("id_column") or "id")
    submission_target = str((submission.get("target_columns") or target_columns)[0])

    return CompetitionConfig(
        path=path,
        seed=int(raw.get("seed", 42)),
        n_splits=int(validation.get("n_splits", 5)),
        task_type=str(raw["task_type"]),
        metric=str(raw["metric"]),
        id_column=str(raw.get("id_column", "id")),
        target_column=str(target_columns[0]),
        class_labels=class_labels,
        data_dir=data_dir,
        train_meta_path=(data_dir / str(dataset["train_path"])).resolve(),
        test_meta_path=(data_dir / str(dataset["test_path"])).resolve(),
        train_signal_path=(data_dir / str(dataset["signal_path"])).resolve(),
        test_signal_path=(data_dir / str(dataset["test_signal_path"])).resolve(),
        bearings_path=(data_dir / str(bearings_rel)).resolve(),
        sample_submission_path=(data_dir / str(dataset["sample_submission_path"])).resolve(),
        submission_id_column=submission_id,
        submission_target_column=submission_target,
        raw=raw,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Leakage-safe, resumable Factory Doctor CatBoost trainer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Competition YAML")
    parser.add_argument(
        "--model-config", type=Path, default=DEFAULT_MODEL_CONFIG, help="Reference CatBoost YAML"
    )
    parser.add_argument("--run-dir", type=Path, default=None, help="Artifact directory for this run")
    parser.add_argument(
        "--device", choices=("auto", "gpu", "cpu"), default=None, help="Training device (auto prefers GPU)"
    )
    parser.add_argument("--smoke", action="store_true", help="Small end-to-end pipeline validation")
    parser.add_argument("--fresh", action="store_true", help="Delete the run directory before starting")
    parser.add_argument("--n-splits", type=int, default=None, help="Stratified CV folds")
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated CatBoost seeds")
    parser.add_argument("--iterations", type=int, default=None, help="Maximum boosting iterations")
    parser.add_argument("--depth", type=int, default=None, help="Tree depth")
    parser.add_argument("--learning-rate", type=float, default=None, help="Constant learning rate")
    parser.add_argument("--l2-leaf-reg", type=float, default=None, help="L2 regularisation")
    parser.add_argument(
        "--early-stopping", type=int, default=None, help="Early-stopping patience on inner holdout"
    )
    parser.add_argument(
        "--inner-holdout",
        type=float,
        default=None,
        help="Fraction of each training fold used only for early stopping",
    )
    parser.add_argument("--log-every", type=int, default=None, help="Print training metrics every N iterations")
    parser.add_argument(
        "--snapshot-interval", type=int, default=None, help="CatBoost snapshot interval in seconds"
    )
    parser.add_argument("--thread-count", type=int, default=None, help="CPU threads")
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=None,
        help="Per-class weight exponent (0=none, 0.5=mild, 1=fully balanced)",
    )
    parser.add_argument(
        "--recall-floor",
        type=float,
        default=None,
        help="Optional minimum per-class recall targeted during bias tuning",
    )
    parser.add_argument("--no-bias-tuning", action="store_true", help="Disable OOF class-bias tuning")
    parser.add_argument(
        "--no-refit-full", action="store_true", help="Reuse probe models instead of refitting on each full fold"
    )
    parser.add_argument("--skip-permutation", action="store_true", help="Skip the shuffled-label sanity gate")
    parser.add_argument(
        "--permutation-iterations", type=int, default=None, help="Iterations for the shuffled-label check"
    )
    parser.add_argument(
        "--max-train-rows", type=int, default=None, help="Stratified smoke/debug subset of training rows"
    )
    parser.add_argument("--submission-name", type=str, default=None, help="Submission CSV filename")
    parser.add_argument("--no-feature-cache", action="store_true", help="Disable per-fold feature caching")
    parser.add_argument(
        "--allow-sanity-failure",
        action="store_true",
        help="Do not abort when the shuffled-label gate fails (not recommended)",
    )
    parser.add_argument(
        "--time-budget-minutes",
        type=float,
        default=None,
        help="Stop cleanly between fits after this many minutes (resume later)",
    )
    return parser


def build_settings(args: argparse.Namespace, competition: CompetitionConfig) -> TrainSettings:
    model_raw = load_yaml(args.model_config) if args.model_config.exists() else {}
    model_params = model_raw.get("params", {}) if isinstance(model_raw, dict) else {}

    smoke = bool(args.smoke)
    n_splits = args.n_splits
    if n_splits is None:
        n_splits = 2 if smoke else competition.n_splits
    seeds = parse_seeds(args.seeds) if args.seeds else parse_seeds("42" if smoke else DEFAULT_SEEDS)
    iterations = args.iterations if args.iterations is not None else int(model_params.get("iterations", 1200))
    if smoke and args.iterations is None:
        iterations = 80
    depth = args.depth if args.depth is not None else int(model_params.get("depth", 7))
    if smoke and args.depth is None:
        depth = 4
    learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else float(model_params.get("learning_rate", 0.035))
    )
    l2_leaf_reg = (
        args.l2_leaf_reg if args.l2_leaf_reg is not None else float(model_params.get("l2_leaf_reg", 5.0))
    )
    early_stopping = (
        args.early_stopping
        if args.early_stopping is not None
        else int(model_params.get("early_stopping_rounds", 150))
    )
    if smoke and args.early_stopping is None:
        early_stopping = 20
    inner_holdout = args.inner_holdout if args.inner_holdout is not None else (0.15 if smoke else 0.10)
    log_every = args.log_every if args.log_every is not None else (10 if smoke else 50)
    snapshot_interval = (
        args.snapshot_interval
        if args.snapshot_interval is not None
        else (5 if smoke else 30)
    )
    thread_count = (
        args.thread_count
        if args.thread_count is not None
        else int(model_params.get("thread_count", min(8, os.cpu_count() or 8)))
    )
    class_weight_power = args.class_weight_power if args.class_weight_power is not None else 0.0
    recall_floor = args.recall_floor if args.recall_floor is not None else 0.0
    permutation_iterations = (
        args.permutation_iterations
        if args.permutation_iterations is not None
        else (40 if smoke else 300)
    )
    max_train_rows = args.max_train_rows if args.max_train_rows is not None else (1200 if smoke else None)

    if args.run_dir is not None:
        run_dir = resolve_path(str(args.run_dir))
    else:
        run_dir = (REPO_ROOT / "artifacts/factory_doctor" / ("smoke" if smoke else "run_prod")).resolve()
    submission_name = args.submission_name or ("smoke_submission.csv" if smoke else "submission.csv")

    settings = TrainSettings(
        config_path=resolve_path(str(args.config)),
        run_dir=run_dir,
        device=args.device or "auto",
        smoke=smoke,
        fresh=bool(args.fresh),
        n_splits=int(n_splits),
        seeds=seeds,
        iterations=int(iterations),
        depth=int(depth),
        learning_rate=float(learning_rate),
        l2_leaf_reg=float(l2_leaf_reg),
        early_stopping_rounds=int(early_stopping),
        inner_holdout=float(inner_holdout),
        log_every=int(log_every),
        snapshot_interval=int(snapshot_interval),
        thread_count=int(thread_count),
        class_weight_power=float(class_weight_power),
        recall_floor=float(recall_floor),
        tune_biases=not bool(args.no_bias_tuning),
        refit_full=not bool(args.no_refit_full),
        run_permutation=not bool(args.skip_permutation),
        permutation_iterations=int(permutation_iterations),
        max_train_rows=max_train_rows,
        submission_name=submission_name,
        feature_cache=not bool(args.no_feature_cache),
        allow_sanity_failure=bool(args.allow_sanity_failure),
        time_budget_minutes=args.time_budget_minutes,
    )
    validate_settings(settings, competition)
    settings.fingerprint = compute_settings_fingerprint(settings, competition)
    return settings


def validate_settings(settings: TrainSettings, competition: CompetitionConfig) -> None:
    if not 2 <= settings.n_splits <= 10:
        raise ValueError("--n-splits must be between 2 and 10")
    if settings.iterations < 1:
        raise ValueError("--iterations must be positive")
    if not 2 <= settings.depth <= 12:
        raise ValueError("--depth must be between 2 and 12")
    if not 0.0005 <= settings.learning_rate <= 1.0:
        raise ValueError("--learning-rate must be in [0.0005, 1.0]")
    if not 0.02 <= settings.inner_holdout <= 0.4:
        raise ValueError("--inner-holdout must be in [0.02, 0.4]")
    if settings.early_stopping_rounds < 1:
        raise ValueError("--early-stopping must be positive")
    if settings.log_every < 1:
        raise ValueError("--log-every must be positive")
    if settings.snapshot_interval < 1:
        raise ValueError("--snapshot-interval must be positive")
    if not 0.0 <= settings.class_weight_power <= 1.0:
        raise ValueError("--class-weight-power must be in [0, 1]")
    if not 0.0 <= settings.recall_floor <= 1.0:
        raise ValueError("--recall-floor must be in [0, 1]")
    if settings.max_train_rows is not None and settings.max_train_rows < settings.n_splits * len(
        competition.class_labels
    ):
        raise ValueError("--max-train-rows is too small for stratified folds")
    for label in ("bearing_fault", "healthy", "imbalance", "looseness", "misalignment"):
        if label not in competition.class_labels:
            LOGGER.warning("Configured class labels differ from the expected Factory Doctor set: missing %s", label)


def compute_settings_fingerprint(settings: TrainSettings, competition: CompetitionConfig) -> str:
    payload = {
        "state_version": STATE_VERSION,
        "cache_version": CACHE_VERSION,
        "competition_config_sha": sha256_file(competition.path),
        "split_seed": competition.seed,
        "n_splits": settings.n_splits,
        "seeds": list(settings.seeds),
        "iterations": settings.iterations,
        "depth": settings.depth,
        "learning_rate": settings.learning_rate,
        "l2_leaf_reg": settings.l2_leaf_reg,
        "early_stopping": settings.early_stopping_rounds,
        "inner_holdout": settings.inner_holdout,
        "class_weight_power": settings.class_weight_power,
        "recall_floor": settings.recall_floor,
        "tune_biases": settings.tune_biases,
        "refit_full": settings.refit_full,
        "run_permutation": settings.run_permutation,
        "permutation_iterations": settings.permutation_iterations,
        "max_train_rows": settings.max_train_rows,
        "smoke": settings.smoke,
    }
    return sha256_text(json.dumps(payload, sort_keys=True))


# ---------------------------------------------------------------------------
# Data loading, leakage audit and split-first protocol
# ---------------------------------------------------------------------------
def compute_dataset_fingerprint(competition: CompetitionConfig) -> str:
    files = (
        competition.train_meta_path,
        competition.test_meta_path,
        competition.bearings_path,
        competition.sample_submission_path,
        competition.train_signal_path,
        competition.test_signal_path,
    )
    digest = hashlib.sha256()
    for path in files:
        if not path.exists():
            raise FileNotFoundError(f"Dataset file missing: {path}")
        digest.update(path.name.encode("utf-8"))
        digest.update(sha256_file(path).encode("ascii"))
    return digest.hexdigest()


def load_tables(competition: CompetitionConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(competition.train_meta_path)
    test = pd.read_csv(competition.test_meta_path)
    bearings = pd.read_csv(competition.bearings_path)
    sample = pd.read_csv(competition.sample_submission_path)
    return train, test, bearings, sample


def required_metadata_columns() -> tuple[str, ...]:
    return (
        *FactoryDoctorFeatureExtractor.numerical_metadata_columns,
        *FactoryDoctorFeatureExtractor.categorical_metadata_columns,
    )


def _append_check(report: dict[str, Any], checks: list[dict[str, Any]], name: str, ok: bool, detail: Any) -> None:
    status = "pass" if ok else "fail"
    checks.append({"check": name, "status": status, "detail": to_jsonable(detail)})
    if not ok:
        report["critical"].append(f"{name}: {detail}")


def audit_metadata(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample: pd.DataFrame,
    competition: CompetitionConfig,
    bearings: pd.DataFrame,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "generated_at": utc_now(),
        "train_rows": len(train),
        "test_rows": len(test),
        "checks": [],
        "warnings": [],
        "critical": [],
    }
    checks = report["checks"]

    required_train = [competition.id_column, competition.target_column, *required_metadata_columns()]
    missing_train = [column for column in required_train if column not in train.columns]
    missing_test = [column for column in required_train if column not in test.columns and column != competition.target_column]
    _append_check(report, checks, "required_columns", not missing_train and not missing_test, {
        "missing_train": missing_train,
        "missing_test": missing_test,
    })
    if report["critical"]:
        return report

    required_bearing_columns = [
        "bearing_model",
        *FactoryDoctorFeatureExtractor.bearing_order_columns,
    ]
    missing_bearing_columns = [
        column for column in required_bearing_columns if column not in bearings.columns
    ]
    bearing_models = bearings["bearing_model"].astype(str) if "bearing_model" in bearings.columns else pd.Series(dtype=str)
    duplicate_bearings = int(bearing_models.duplicated().sum()) if len(bearing_models) else 0
    train_bearings = set(train["bearing_model"].astype(str))
    test_bearings = set(test["bearing_model"].astype(str))
    unknown_train_bearings = sorted(train_bearings - set(bearing_models))
    unknown_test_bearings = sorted(test_bearings - set(bearing_models))
    _append_check(
        report,
        checks,
        "bearing_reference",
        not missing_bearing_columns and duplicate_bearings == 0,
        {
            "missing_columns": missing_bearing_columns,
            "duplicate_models": duplicate_bearings,
        },
    )
    _append_check(
        report,
        checks,
        "bearing_models_known",
        not unknown_train_bearings and not unknown_test_bearings,
        {
            "unknown_train": unknown_train_bearings,
            "unknown_test": unknown_test_bearings,
        },
    )
    report["bearing_reference"] = {
        "models": sorted(set(bearing_models)),
        "unknown_train": unknown_train_bearings,
        "unknown_test": unknown_test_bearings,
    }
    if report["critical"]:
        return report

    train_ids = train[competition.id_column].astype(str)
    test_ids = test[competition.id_column].astype(str)
    _append_check(report, checks, "train_id_unique", not train_ids.duplicated().any(), {
        "duplicates": int(train_ids.duplicated().sum())
    })
    _append_check(report, checks, "test_id_unique", not test_ids.duplicated().any(), {
        "duplicates": int(test_ids.duplicated().sum())
    })
    overlap = sorted(set(train_ids) & set(test_ids))
    _append_check(report, checks, "train_test_id_disjoint", not overlap, {"overlap_count": len(overlap)})

    y_values = train[competition.target_column].astype(str)
    unknown = sorted(set(y_values) - set(competition.class_labels))
    _append_check(report, checks, "target_labels_known", not unknown, {"unknown": unknown})
    _append_check(
        report,
        checks,
        "target_non_null",
        not train[competition.target_column].isna().any(),
        {"missing": int(train[competition.target_column].isna().sum())},
    )

    sample_ids = sample[competition.submission_id_column].astype(str)
    _append_check(
        report,
        checks,
        "sample_submission_matches_test",
        len(sample_ids) == len(test_ids) and set(sample_ids) == set(test_ids),
        {
            "sample_rows": len(sample_ids),
            "test_rows": len(test_ids),
            "missing_from_sample": len(set(test_ids) - set(sample_ids)),
            "extra_in_sample": len(set(sample_ids) - set(test_ids)),
        },
    )

    class_counts = y_values.value_counts().reindex(competition.class_labels, fill_value=0)
    report["class_counts"] = {str(key): int(value) for key, value in class_counts.items()}
    if (class_counts == 0).any():
        report["critical"].append("At least one configured class has zero training rows")

    missing_by_split: dict[str, dict[str, int]] = {}
    for split_name, frame in (("train", train), ("test", test)):
        missing = frame.isna().sum()
        missing_by_split[split_name] = {
            str(column): int(count) for column, count in missing.items() if int(count) > 0
        }
    report["missing_values"] = missing_by_split
    if missing_by_split["train"] or missing_by_split["test"]:
        report["warnings"].append(
            f"Missing metadata values detected; fold-local imputation will be used: {missing_by_split}"
        )

    numeric_columns = list(FactoryDoctorFeatureExtractor.numerical_metadata_columns)
    categorical_columns = list(FactoryDoctorFeatureExtractor.categorical_metadata_columns)
    drift: dict[str, Any] = {}
    for column in numeric_columns:
        train_values = pd.to_numeric(train[column], errors="coerce").dropna().to_numpy()
        test_values = pd.to_numeric(test[column], errors="coerce").dropna().to_numpy()
        if len(train_values) < 2 or len(test_values) < 2:
            continue
        result = ks_2samp(train_values, test_values)
        drift[column] = {
            "kind": "numeric",
            "ks_statistic": float(result.statistic),
            "p_value": float(result.pvalue),
        }
        if result.statistic > 0.10 and result.pvalue < 1e-4:
            report["warnings"].append(
                f"Covariate drift in {column}: KS={result.statistic:.3f}, p={result.pvalue:.2e}"
            )
    for column in categorical_columns:
        train_counts = train[column].astype(str).value_counts(normalize=True)
        test_counts = test[column].astype(str).value_counts(normalize=True)
        levels = sorted(set(train_counts.index) | set(test_counts.index))
        tv = 0.5 * float(
            sum(abs(float(train_counts.get(level, 0.0)) - float(test_counts.get(level, 0.0))) for level in levels)
        )
        unseen = sorted(set(test_counts.index) - set(train_counts.index))
        drift[column] = {"kind": "categorical", "total_variation": tv, "unseen_in_train": unseen}
        if tv > 0.10:
            report["warnings"].append(f"Categorical drift in {column}: total variation={tv:.3f}")
        if unseen:
            report["warnings"].append(f"Test contains unseen {column} levels: {unseen}")
    report["drift"] = drift

    id_like: list[str] = []
    for column in train.columns:
        if column == competition.target_column:
            continue
        is_name_id = bool(re.search(r"(^id$|_id$|uuid|guid|^key$|_key$|^index$|_index$)", column, re.I))
        is_unique = train[column].nunique(dropna=False) == len(train) and column != competition.id_column
        if is_name_id or is_unique:
            id_like.append(column)
    report["id_like_columns"] = id_like
    if id_like:
        report["warnings"].append(
            f"ID-like/high-cardinality columns detected and excluded from model input: {id_like}"
        )

    metadata_columns = [*numeric_columns, *categorical_columns]
    duplicate_signature = train.loc[:, metadata_columns].astype(str).agg("|".join, axis=1)
    conflict_groups = 0
    conflict_rows = 0
    for _, group in train.assign(__signature=duplicate_signature).groupby("__signature", sort=False):
        if len(group) > 1 and group[competition.target_column].nunique() > 1:
            conflict_groups += 1
            conflict_rows += len(group)
    report["metadata_duplicate_conflicts"] = {
        "groups": conflict_groups,
        "rows": conflict_rows,
    }
    if conflict_groups:
        report["warnings"].append(
            f"{conflict_groups} identical metadata signatures have conflicting labels "
            f"({conflict_rows} rows); verify these are genuinely different machines/signals"
        )

    # A cheap target-association probe on raw metadata.  This is diagnostic only;
    # high values are expected for physics-linked metadata such as rpm.
    raw_features = train.loc[:, metadata_columns].copy()
    for column in categorical_columns:
        raw_features[column] = raw_features[column].astype("category").cat.codes
    for column in numeric_columns:
        raw_features[column] = pd.to_numeric(raw_features[column], errors="coerce")
    raw_features = raw_features.fillna(raw_features.median(numeric_only=True)).fillna(0.0)
    y_encoded = y_values.map({label: index for index, label in enumerate(competition.class_labels)}).to_numpy()
    discrete_mask = np.array([column in categorical_columns for column in metadata_columns])
    try:
        mi = mutual_info_classif(
            raw_features.to_numpy(dtype=np.float64),
            y_encoded,
            discrete_features=discrete_mask,
            random_state=competition.seed,
        )
        entropy = float(
            -sum(
                (count / len(y_encoded)) * np.log(max(count / len(y_encoded), 1e-12))
                for count in np.bincount(y_encoded)
            )
        )
        associations = {
            column: {
                "mutual_information": float(value),
                "normalised_mi": float(value / entropy) if entropy > 0 else 0.0,
            }
            for column, value in zip(metadata_columns, mi)
        }
        report["metadata_target_association"] = associations
        suspicious = [
            column
            for column, value in associations.items()
            if value["normalised_mi"] > 0.75
        ]
        if suspicious:
            report["warnings"].append(
                "Metadata features with unusually high target association "
                f"(verify they are physically available at inference): {suspicious}"
            )
    except Exception as error:  # diagnostic only
        report["warnings"].append(f"Metadata target-association probe failed: {error}")

    if report["critical"]:
        raise RuntimeError("Metadata audit failed: " + "; ".join(report["critical"]))
    return report


def stratified_subset_indices(y: np.ndarray, max_rows: int, seed: int) -> np.ndarray:
    if max_rows >= len(y):
        return np.arange(len(y), dtype=np.int64)
    indices = np.arange(len(y), dtype=np.int64)
    selected, _ = train_test_split(
        indices,
        train_size=int(max_rows),
        stratify=y,
        random_state=seed,
        shuffle=True,
    )
    return np.sort(selected.astype(np.int64))


def load_signals(
    competition: CompetitionConfig,
    train_rows_full: int,
    test_rows_full: int,
    subset_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train_signals_raw = np.load(competition.train_signal_path, mmap_mode="r")
    test_signals_raw = np.load(competition.test_signal_path, mmap_mode="r")
    expected_timesteps = int(FactoryDoctorFeatureExtractor.sampling_rate_hz)
    if train_signals_raw.ndim != 2 or train_signals_raw.shape[1] != expected_timesteps:
        raise ValueError(f"Unexpected train signal shape: {train_signals_raw.shape}")
    if test_signals_raw.ndim != 2 or test_signals_raw.shape[1] != expected_timesteps:
        raise ValueError(f"Unexpected test signal shape: {test_signals_raw.shape}")
    if train_signals_raw.shape[0] != train_rows_full:
        raise ValueError(
            f"Train signals ({train_signals_raw.shape[0]}) do not match metadata ({train_rows_full})"
        )
    if test_signals_raw.shape[0] != test_rows_full:
        raise ValueError(
            f"Test signals ({test_signals_raw.shape[0]}) do not match metadata ({test_rows_full})"
        )
    train_signals = np.asarray(train_signals_raw[subset_indices], dtype=np.float32)
    test_signals = np.asarray(test_signals_raw, dtype=np.float32)
    return train_signals, test_signals


def audit_signals(
    train_signals: np.ndarray,
    test_signals: np.ndarray,
    y: np.ndarray,
    class_labels: Sequence[str],
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "train_shape": list(train_signals.shape),
        "test_shape": list(test_signals.shape),
        "dtype": str(train_signals.dtype),
        "warnings": [],
        "critical": [],
    }
    train_finite = bool(np.isfinite(train_signals).all())
    test_finite = bool(np.isfinite(test_signals).all())
    report["train_finite"] = train_finite
    report["test_finite"] = test_finite
    if not train_finite or not test_finite:
        report["critical"].append("Non-finite values detected in signal arrays")

    train_std = np.asarray(train_signals.std(axis=1))
    test_std = np.asarray(test_signals.std(axis=1))
    report["train_constant_rows"] = int((train_std <= 1e-12).sum())
    report["test_constant_rows"] = int((test_std <= 1e-12).sum())
    if report["train_constant_rows"] or report["test_constant_rows"]:
        report["warnings"].append(
            f"Constant signal rows found: train={report['train_constant_rows']}, "
            f"test={report['test_constant_rows']}"
        )

    def row_hashes(signals: np.ndarray) -> list[str]:
        return [hashlib.blake2b(np.ascontiguousarray(row).tobytes(), digest_size=16).hexdigest() for row in signals]

    train_hashes = row_hashes(train_signals)
    test_hashes = row_hashes(test_signals)
    train_duplicates = len(train_hashes) - len(set(train_hashes))
    test_duplicates = len(test_hashes) - len(set(test_hashes))
    cross_duplicates = len(set(train_hashes) & set(test_hashes))
    report["duplicate_train_signals"] = int(train_duplicates)
    report["duplicate_test_signals"] = int(test_duplicates)
    report["train_test_signal_overlap"] = int(cross_duplicates)
    if train_duplicates:
        hash_to_index: dict[str, int] = {}
        conflicting = 0
        for index, digest in enumerate(train_hashes):
            previous = hash_to_index.get(digest)
            if previous is None:
                hash_to_index[digest] = index
            elif y[previous] != y[index]:
                conflicting += 1
        report["duplicate_train_signal_label_conflicts"] = int(conflicting)
        report["warnings"].append(
            f"Duplicate signals inside train: {train_duplicates}; label conflicts: {conflicting}"
        )
        if conflicting:
            report["critical"].append(
                "Identical signals occur with different labels; this is target leakage or corrupted data"
            )
    if cross_duplicates:
        report["warnings"].append(
            f"{cross_duplicates} identical signals appear in both train and test; verify dataset construction"
        )
    if report["critical"]:
        raise RuntimeError("Signal audit failed: " + "; ".join(report["critical"]))
    return report


def build_splits(y: np.ndarray, n_splits: int, seed: int) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    counts = np.bincount(y, minlength=int(y.max()) + 1)
    if counts.min() < n_splits:
        raise ValueError(
            f"Stratified {n_splits}-fold CV needs at least {n_splits} rows per class; counts={counts.tolist()}"
        )
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    assignment = np.full(len(y), -1, dtype=np.int16)
    for fold_index, (train_index, val_index) in enumerate(splitter.split(np.zeros(len(y)), y)):
        if np.intersect1d(train_index, val_index).size:
            raise RuntimeError("Internal split error: train/validation overlap")
        if assignment[val_index].max(initial=-1) != -1:
            raise RuntimeError("Internal split error: a row appears in multiple validation folds")
        assignment[val_index] = fold_index
        folds.append((np.sort(train_index), np.sort(val_index)))
    if (assignment < 0).any():
        raise RuntimeError("Internal split error: rows missing from all validation folds")
    return folds, assignment


def save_splits(
    run_dir: Path,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    y: np.ndarray,
    class_labels: Sequence[str],
    train_source_indices: np.ndarray,
    subset_applied: bool,
) -> None:
    arrays: dict[str, np.ndarray] = {
        "train_source_indices": train_source_indices,
        "subset_applied": np.array([int(subset_applied)], dtype=np.int8),
        "fold_assignment": np.full(len(y), -1, dtype=np.int16),
    }
    manifest: dict[str, Any] = {
        "created_at": utc_now(),
        "protocol": "stratified_kfold_split_first",
        "n_splits": len(folds),
        "rows": int(len(y)),
        "subset_applied": bool(subset_applied),
        "folds": [],
    }
    for fold_index, (train_index, val_index) in enumerate(folds):
        arrays[f"fold_{fold_index}_train"] = train_index
        arrays[f"fold_{fold_index}_val"] = val_index
        arrays["fold_assignment"][val_index] = fold_index
        manifest["folds"].append(
            {
                "fold": fold_index,
                "train_rows": int(len(train_index)),
                "val_rows": int(len(val_index)),
                "train_class_counts": np.bincount(y[train_index], minlength=len(class_labels)).tolist(),
                "val_class_counts": np.bincount(y[val_index], minlength=len(class_labels)).tolist(),
            }
        )
    atomic_save_npz(run_dir / "splits.npz", **arrays)
    atomic_write_json(run_dir / "split_manifest.json", manifest)
    LOGGER.info("Split manifest written to %s", run_dir / "split_manifest.json")
    for fold in manifest["folds"]:
        LOGGER.info(
            "  fold %d | train=%5d | val=%5d | val counts=%s",
            fold["fold"],
            fold["train_rows"],
            fold["val_rows"],
            dict(zip(class_labels, fold["val_class_counts"])),
        )


# ---------------------------------------------------------------------------
# Fold-isolated preprocessing and feature engineering
# ---------------------------------------------------------------------------
class FoldMetadataImputer:
    """Median/mode imputer fitted strictly on one fold's training metadata."""

    def __init__(self) -> None:
        self.numeric_fill_: dict[str, float] = {}
        self.categorical_fill_: dict[str, str] = {}
        self.numeric_columns = tuple(FactoryDoctorFeatureExtractor.numerical_metadata_columns)
        self.categorical_columns = tuple(FactoryDoctorFeatureExtractor.categorical_metadata_columns)

    def fit(self, metadata: pd.DataFrame) -> "FoldMetadataImputer":
        for column in self.numeric_columns:
            values = pd.to_numeric(metadata[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            median = values.median()
            self.numeric_fill_[column] = 0.0 if pd.isna(median) else float(median)
        for column in self.categorical_columns:
            values = metadata[column].astype("string").str.strip()
            modes = values.dropna().mode()
            self.categorical_fill_[column] = str(modes.iloc[0]) if len(modes) else "missing"
        return self

    def transform(self, metadata: pd.DataFrame) -> pd.DataFrame:
        if not self.numeric_fill_ or not self.categorical_fill_:
            raise RuntimeError("FoldMetadataImputer must be fitted before transform")
        metadata = metadata.reset_index(drop=True)
        result = pd.DataFrame(index=np.arange(len(metadata)))
        for column in self.numeric_columns:
            values = pd.to_numeric(metadata[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            result[column] = values.fillna(self.numeric_fill_[column]).astype(np.float32)
        for column in self.categorical_columns:
            values = metadata[column].astype("string").str.strip()
            result[column] = values.fillna(self.categorical_fill_[column]).astype(str)
        return result


@dataclass
class FoldFeatureBundle:
    fold_index: int
    x_train: np.ndarray
    y_train: np.ndarray
    x_probe_train: np.ndarray
    y_probe_train: np.ndarray
    x_probe_val: np.ndarray
    y_probe_val: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    test_ids: np.ndarray
    feature_names: tuple[str, ...]
    inner_train_index: np.ndarray
    inner_val_index: np.ndarray
    cache_path: Path | None = None
    build_seconds: float = 0.0

    @property
    def probe_train_rows(self) -> int:
        return int(len(self.x_probe_train))

    @property
    def val_rows(self) -> int:
        return int(len(self.x_val))

    @property
    def test_rows(self) -> int:
        return int(len(self.x_test))


def _feature_cache_key(
    dataset_fingerprint: str,
    settings: TrainSettings,
    split_seed: int,
    fold_index: int,
    train_source_indices: np.ndarray,
) -> str:
    payload = {
        "cache_version": CACHE_VERSION,
        "dataset_fingerprint": dataset_fingerprint,
        "fold": fold_index,
        "n_splits": settings.n_splits,
        "split_seed": int(split_seed),
        "inner_holdout": settings.inner_holdout,
        "train_rows": int(len(train_source_indices)),
        "subset_hash": sha256_bytes(train_source_indices.tobytes())[:16],
        "extractor": "factory_doctor_physics_v2",
    }
    return sha256_text(json.dumps(payload, sort_keys=True))[:20]


def _feature_association_audit(
    x_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: Sequence[str],
    seed: int,
) -> dict[str, Any]:
    entropy = float(
        -sum(
            (count / len(y_train)) * np.log(max(count / len(y_train), 1e-12))
            for count in np.bincount(y_train)
        )
    )
    mi = mutual_info_classif(
        x_train,
        y_train,
        discrete_features=False,
        random_state=seed,
    )
    normalised = mi / entropy if entropy > 0 else np.zeros_like(mi)
    order = np.argsort(normalised)[::-1]
    top = [
        {
            "feature": str(feature_names[index]),
            "mutual_information": float(mi[index]),
            "normalised_mi": float(normalised[index]),
        }
        for index in order[:20]
    ]
    suspicious = [
        str(feature_names[index]) for index in order if float(normalised[index]) > 0.95
    ]
    return {
        "top_features": top,
        "suspicious_features": suspicious,
        "warning": (
            "Individual features have extremely high target association. Physics features can "
            "legitimately be this predictive, but verify no target-derived column was added."
            if suspicious
            else None
        ),
    }


def _assert_imputation_alignment(
    source: pd.DataFrame,
    ready: pd.DataFrame,
    split_name: str,
) -> None:
    """Fail loudly if imputation ever changes row alignment (a silent-leakage class of bug)."""
    source = source.reset_index(drop=True)
    ready = ready.reset_index(drop=True)
    if len(source) != len(ready):
        raise RuntimeError(f"Imputation row mismatch in {split_name}: {len(source)} != {len(ready)}")
    for column in FactoryDoctorFeatureExtractor.numerical_metadata_columns:
        original = pd.to_numeric(source[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        mask = original.notna()
        if mask.any():
            expected = original[mask].to_numpy(dtype=np.float64)
            actual = ready.loc[mask, column].to_numpy(dtype=np.float64)
            if not np.allclose(expected, actual, rtol=1e-5, atol=1e-6):
                raise RuntimeError(f"Numeric imputation misaligned rows in {split_name}:{column}")
    for column in FactoryDoctorFeatureExtractor.categorical_metadata_columns:
        original = source[column].astype("string").str.strip()
        mask = original.notna()
        if mask.any():
            expected = original[mask].astype(str).reset_index(drop=True)
            actual = ready.loc[mask, column].astype(str).reset_index(drop=True)
            if not expected.equals(actual):
                raise RuntimeError(f"Categorical imputation misaligned rows in {split_name}:{column}")


def _build_fold_features(
    fold_index: int,
    train_index: np.ndarray,
    val_index: np.ndarray,
    y: np.ndarray,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    train_signals: np.ndarray,
    test_signals: np.ndarray,
    bearings: pd.DataFrame,
    settings: TrainSettings,
    competition: CompetitionConfig,
    cache_path: Path,
) -> FoldFeatureBundle:
    started = time.perf_counter()
    imputer = FoldMetadataImputer().fit(train_meta.iloc[train_index])
    train_source = train_meta.iloc[train_index]
    val_source = train_meta.iloc[val_index]
    train_meta_ready = imputer.transform(train_source)
    val_meta_ready = imputer.transform(val_source)
    test_meta_ready = imputer.transform(test_meta)
    _assert_imputation_alignment(train_source, train_meta_ready, "fold-train")
    _assert_imputation_alignment(val_source, val_meta_ready, "fold-val")
    _assert_imputation_alignment(test_meta, test_meta_ready, "test")
    expected_rows = {
        "fold-train": len(train_index),
        "fold-val": len(val_index),
        "test": len(test_meta),
    }
    for split_name, frame in (
        ("fold-train", train_meta_ready),
        ("fold-val", val_meta_ready),
        ("test", test_meta_ready),
    ):
        if frame.isna().any().any():
            raise RuntimeError(f"Metadata imputation left missing values in {split_name}")
        if len(frame) != expected_rows[split_name]:
            raise RuntimeError(
                f"Metadata imputation changed the row count in {split_name}: "
                f"{len(frame)} != {expected_rows[split_name]}"
            )

    extractor = FactoryDoctorFeatureExtractor(batch_size=512)
    extractor.fit(train_signals[train_index], train_meta_ready, bearings)
    x_train = extractor.transform(train_signals[train_index], train_meta_ready).to_numpy(dtype=np.float32)
    x_val = extractor.transform(train_signals[val_index], val_meta_ready).to_numpy(dtype=np.float32)
    x_test = extractor.transform(test_signals, test_meta_ready).to_numpy(dtype=np.float32)
    feature_names = tuple(str(name) for name in extractor.generated_columns)
    if x_train.shape[1] != len(feature_names):
        raise RuntimeError("Feature extractor returned an inconsistent number of columns")
    if len(feature_names) != len(set(feature_names)):
        raise RuntimeError("Feature extractor returned duplicate feature names")
    forbidden_names = {
        competition.id_column.lower(),
        competition.target_column.lower(),
        "target",
        "target_label",
        "label",
    }
    leaked_names = [name for name in feature_names if name.lower() in forbidden_names]
    if leaked_names:
        raise RuntimeError(f"Target/ID columns reached the feature matrix: {leaked_names}")

    y_train = y[train_index].astype(np.int64)
    y_val = y[val_index].astype(np.int64)
    relative_indices = np.arange(len(train_index), dtype=np.int64)
    try:
        probe_train_rel, probe_val_rel = train_test_split(
            relative_indices,
            test_size=settings.inner_holdout,
            stratify=y_train,
            random_state=competition.seed,
            shuffle=True,
        )
    except ValueError as error:
        raise ValueError(
            "Could not create a stratified early-stopping holdout. Reduce --inner-holdout "
            "or increase the training subset."
        ) from error
    if len(np.unique(y_train[probe_train_rel])) != len(competition.class_labels):
        raise RuntimeError("Early-stopping training split is missing at least one class")
    if len(np.unique(y_train[probe_val_rel])) != len(competition.class_labels):
        raise RuntimeError("Early-stopping validation split is missing at least one class")

    bundle = FoldFeatureBundle(
        fold_index=fold_index,
        x_train=x_train,
        y_train=y_train,
        x_probe_train=x_train[probe_train_rel],
        y_probe_train=y_train[probe_train_rel],
        x_probe_val=x_train[probe_val_rel],
        y_probe_val=y_train[probe_val_rel],
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        test_ids=test_meta[competition.id_column].astype(str).to_numpy(),
        feature_names=feature_names,
        inner_train_index=probe_train_rel,
        inner_val_index=probe_val_rel,
        cache_path=cache_path,
        build_seconds=time.perf_counter() - started,
    )

    if settings.feature_cache:
        atomic_save_npz(
            cache_path,
            x_train=x_train,
            y_train=y_train,
            x_probe_train=bundle.x_probe_train,
            y_probe_train=bundle.y_probe_train,
            x_probe_val=bundle.x_probe_val,
            y_probe_val=bundle.y_probe_val,
            x_val=x_val,
            y_val=y_val,
            x_test=x_test,
            test_ids=bundle.test_ids.astype(str),
            feature_names=np.asarray(feature_names, dtype=str),
            inner_train_index=probe_train_rel,
            inner_val_index=probe_val_rel,
        )
        atomic_write_json(
            cache_path.with_suffix(".json"),
            {
                "created_at": utc_now(),
                "fold": fold_index,
                "train_rows": int(len(x_train)),
                "val_rows": int(len(x_val)),
                "test_rows": int(len(x_test)),
                "feature_count": len(feature_names),
                "probe_train_rows": int(len(bundle.x_probe_train)),
                "probe_val_rows": int(len(bundle.x_probe_val)),
                "categorical_levels": {
                    column: len(levels) for column, levels in extractor.category_levels.items()
                },
                "elapsed_seconds": round(time.perf_counter() - started, 2),
            },
        )

    LOGGER.info(
        "Fold %d features ready in %s | train=%s val=%s test=%s | %d columns | probe=%d/%d",
        fold_index,
        format_seconds(time.perf_counter() - started),
        x_train.shape,
        x_val.shape,
        x_test.shape,
        len(feature_names),
        len(bundle.x_probe_train),
        len(bundle.x_probe_val),
    )
    return bundle


def load_or_build_fold_features(
    fold_index: int,
    train_index: np.ndarray,
    val_index: np.ndarray,
    y: np.ndarray,
    train_meta: pd.DataFrame,
    test_meta: pd.DataFrame,
    train_signals: np.ndarray,
    test_signals: np.ndarray,
    bearings: pd.DataFrame,
    settings: TrainSettings,
    competition: CompetitionConfig,
    dataset_fingerprint: str,
    train_source_indices: np.ndarray,
) -> FoldFeatureBundle:
    key = _feature_cache_key(
        dataset_fingerprint, settings, competition.seed, fold_index, train_source_indices
    )
    cache_path = settings.run_dir / "cache" / f"fold_{fold_index}_{key}.npz"
    if settings.feature_cache and cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as payload:
                bundle = FoldFeatureBundle(
                    fold_index=fold_index,
                    x_train=payload["x_train"],
                    y_train=payload["y_train"],
                    x_probe_train=payload["x_probe_train"],
                    y_probe_train=payload["y_probe_train"],
                    x_probe_val=payload["x_probe_val"],
                    y_probe_val=payload["y_probe_val"],
                    x_val=payload["x_val"],
                    y_val=payload["y_val"],
                    x_test=payload["x_test"],
                    test_ids=payload["test_ids"].astype(str),
                    feature_names=tuple(str(name) for name in payload["feature_names"].tolist()),
                    inner_train_index=payload["inner_train_index"],
                    inner_val_index=payload["inner_val_index"],
                    cache_path=cache_path,
                    build_seconds=0.0,
                )
            LOGGER.info(
                "Fold %d features loaded from cache | train=%s val=%s test=%s | %d columns",
                fold_index,
                bundle.x_train.shape,
                bundle.x_val.shape,
                bundle.x_test.shape,
                len(bundle.feature_names),
            )
            return bundle
        except Exception as error:
            LOGGER.warning("Feature cache for fold %d is unreadable (%s); rebuilding", fold_index, error)
            cache_path.unlink(missing_ok=True)
            cache_path.with_suffix(".json").unlink(missing_ok=True)

    return _build_fold_features(
        fold_index=fold_index,
        train_index=train_index,
        val_index=val_index,
        y=y,
        train_meta=train_meta,
        test_meta=test_meta,
        train_signals=train_signals,
        test_signals=test_signals,
        bearings=bearings,
        settings=settings,
        competition=competition,
        cache_path=cache_path,
    )


# ---------------------------------------------------------------------------
# Metrics, false-negative reporting and OOF class-bias tuning
# ---------------------------------------------------------------------------
def _normalise_probabilities(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    values = np.clip(values, 1e-12, None)
    row_sums = values.sum(axis=1, keepdims=True)
    return values / np.maximum(row_sums, 1e-12)


def _classification_metrics(
    y_true: np.ndarray,
    predictions: np.ndarray,
    class_labels: Sequence[str],
    include_confusion: bool = True,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    class_count = len(class_labels)
    labels = np.arange(class_count)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=labels,
        zero_division=0,
    )
    confusion = confusion_matrix(y_true, predictions, labels=labels)
    per_class: dict[str, Any] = {}
    for index, label in enumerate(class_labels):
        true_positive = int(confusion[index, index])
        false_negative = int(support[index] - true_positive)
        per_class[str(label)] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "true_positive": true_positive,
            "false_negative": false_negative,
            "false_negative_rate": (
                float(false_negative / support[index]) if int(support[index]) else 0.0
            ),
        }
    metrics: dict[str, Any] = {
        "macro_f1": float(f1_score(y_true, predictions, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, predictions, labels=labels, average="weighted", zero_division=0)
        ),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(np.mean(recall)),
        "min_class_recall": float(np.min(recall)),
        "total_false_negatives": int(sum(item["false_negative"] for item in per_class.values())),
        "per_class": per_class,
        "prediction_distribution": {
            str(label): int((predictions == index).sum()) for index, label in enumerate(class_labels)
        },
    }
    if include_confusion:
        metrics["confusion_matrix"] = confusion.tolist()
    return metrics


def compute_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_labels: Sequence[str],
    include_confusion: bool = True,
) -> dict[str, Any]:
    probabilities = _normalise_probabilities(probabilities)
    predictions = probabilities.argmax(axis=1)
    metrics = _classification_metrics(
        y_true, predictions, class_labels, include_confusion=include_confusion
    )
    metrics["log_loss"] = float(
        log_loss(
            np.asarray(y_true, dtype=np.int64),
            probabilities,
            labels=np.arange(len(class_labels)),
        )
    )
    return metrics


def compute_metrics_from_predictions(
    y_true: np.ndarray,
    predictions: np.ndarray,
    class_labels: Sequence[str],
    log_loss_value: float = 0.0,
) -> dict[str, Any]:
    metrics = _classification_metrics(y_true, predictions, class_labels)
    metrics["log_loss"] = float(log_loss_value)
    return metrics


def bootstrap_macro_f1_ci(
    y_true: np.ndarray,
    predictions: np.ndarray,
    seed: int,
    iterations: int = 1000,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sample_count = len(y_true)
    scores = np.empty(iterations, dtype=np.float64)
    labels = np.arange(int(max(y_true.max(), predictions.max())) + 1)
    for index in range(iterations):
        rows = rng.integers(0, sample_count, size=sample_count)
        scores[index] = f1_score(
            y_true[rows], predictions[rows], labels=labels, average="macro", zero_division=0
        )
    return {
        "mean": float(scores.mean()),
        "lower_95": float(np.quantile(scores, 0.025)),
        "upper_95": float(np.quantile(scores, 0.975)),
        "iterations": iterations,
    }


def apply_class_bias(probabilities: np.ndarray, bias: np.ndarray) -> np.ndarray:
    logits = np.log(_normalise_probabilities(probabilities))
    return (logits + np.asarray(bias, dtype=np.float64)).argmax(axis=1)


def _bias_objective(
    log_probabilities: np.ndarray,
    y_true: np.ndarray,
    bias: np.ndarray,
    labels: np.ndarray,
    recall_floor: float,
) -> tuple[float, float, float]:
    predictions = (log_probabilities + bias).argmax(axis=1)
    macro_f1 = float(
        f1_score(y_true, predictions, labels=labels, average="macro", zero_division=0)
    )
    recalls = recall_score(y_true, predictions, labels=labels, average=None, zero_division=0)
    min_recall = float(np.min(recalls))
    if recall_floor <= 0:
        return macro_f1, macro_f1, min_recall
    deficit = float(np.maximum(0.0, recall_floor - recalls).mean())
    return macro_f1 - 3.0 * deficit, macro_f1, min_recall


def tune_class_bias(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    class_count: int,
    recall_floor: float = 0.0,
    passes: int = 3,
) -> dict[str, Any]:
    """Coordinate-ascent on per-class log-probability offsets for macro-F1."""
    probabilities = _normalise_probabilities(probabilities)
    log_probabilities = np.log(probabilities)
    y_true = np.asarray(y_true, dtype=np.int64)
    labels = np.arange(class_count)
    bias = np.zeros(class_count, dtype=np.float64)
    objective, macro_f1, min_recall = _bias_objective(
        log_probabilities, y_true, bias, labels, recall_floor
    )
    best_objective = objective
    best_macro = macro_f1
    best_min_recall = min_recall
    history: list[dict[str, Any]] = []
    grid = np.linspace(-2.0, 2.0, 17)

    for pass_index in range(passes):
        improved = False
        for class_index in range(class_count):
            class_best = best_objective
            class_delta = 0.0
            for delta in grid:
                candidate = bias.copy()
                candidate[class_index] += float(delta)
                candidate -= candidate.mean()
                objective, macro_f1, min_recall = _bias_objective(
                    log_probabilities, y_true, candidate, labels, recall_floor
                )
                if objective > class_best + 1e-12:
                    class_best = objective
                    class_delta = float(delta)
            if class_delta != 0.0:
                bias[class_index] += class_delta
                bias -= bias.mean()
                best_objective = class_best
                history.append(
                    {
                        "pass": pass_index,
                        "class": class_index,
                        "delta": class_delta,
                        "bias": bias.tolist(),
                        "objective": best_objective,
                    }
                )
                improved = True
        _, best_macro, best_min_recall = _bias_objective(
            log_probabilities, y_true, bias, labels, recall_floor
        )
        if not improved:
            break

    predictions = apply_class_bias(probabilities, bias)
    final_metrics = compute_metrics_from_predictions(y_true, predictions, [str(i) for i in range(class_count)])
    return {
        "bias": bias.tolist(),
        "insample_macro_f1": float(final_metrics["macro_f1"]),
        "insample_min_recall": float(best_min_recall),
        "objective": float(best_objective),
        "history": history,
        "predictions": predictions,
    }


def nested_bias_evaluation(
    probabilities: np.ndarray,
    y_true: np.ndarray,
    assignment: np.ndarray,
    class_labels: Sequence[str],
    recall_floor: float,
) -> dict[str, Any]:
    """Learn biases on other folds and score the held-out fold (honest estimate)."""
    probabilities = _normalise_probabilities(probabilities)
    y_true = np.asarray(y_true, dtype=np.int64)
    class_count = len(class_labels)
    unique_folds = sorted(int(value) for value in np.unique(assignment) if value >= 0)
    tuned_predictions = np.empty(len(y_true), dtype=np.int64)
    fold_biases: list[dict[str, Any]] = []
    honest = len(unique_folds) >= 2
    for fold_index in unique_folds:
        held_out = assignment == fold_index
        fit_rows = ~held_out
        if not fit_rows.any():
            raise RuntimeError("Nested bias tuning has no fitting rows")
        result = tune_class_bias(
            probabilities[fit_rows],
            y_true[fit_rows],
            class_count,
            recall_floor=recall_floor,
        )
        tuned_predictions[held_out] = apply_class_bias(
            probabilities[held_out], np.asarray(result["bias"])
        )
        fold_biases.append({"held_out_fold": fold_index, "bias": result["bias"]})
    if not honest:
        result = tune_class_bias(
            probabilities, y_true, class_count, recall_floor=recall_floor
        )
        tuned_predictions = np.asarray(result["predictions"], dtype=np.int64)
    untuned_log_loss = compute_metrics(y_true, probabilities, class_labels)["log_loss"]
    tuned_metrics = compute_metrics_from_predictions(
        y_true, tuned_predictions, class_labels, log_loss_value=untuned_log_loss
    )
    return {
        "honest_nested": honest,
        "predictions": tuned_predictions,
        "metrics": tuned_metrics,
        "fold_biases": fold_biases,
    }


def dummy_oof_baseline(
    y_true: np.ndarray,
    folds: Sequence[tuple[np.ndarray, np.ndarray]],
    class_count: int,
    class_labels: Sequence[str],
) -> dict[str, Any]:
    probabilities = np.zeros((len(y_true), class_count), dtype=np.float64)
    for train_index, val_index in folds:
        counts = np.bincount(y_true[train_index], minlength=class_count).astype(np.float64)
        prior = counts / counts.sum()
        probabilities[val_index] = prior
    metrics = compute_metrics(y_true, probabilities, class_labels)
    metrics["strategy"] = "fold-prior"
    return metrics


def class_weight_vector(y_train: np.ndarray, class_count: int, power: float) -> np.ndarray | None:
    if power <= 0:
        return None
    counts = np.bincount(y_train, minlength=class_count).astype(np.float64)
    if (counts == 0).any():
        raise RuntimeError("Cannot balance classes when a class has zero training rows")
    weights = (len(y_train) / (class_count * counts)) ** float(power)
    weights /= weights.mean()
    return weights[y_train]


def print_metrics_block(title: str, metrics: dict[str, Any], class_labels: Sequence[str]) -> None:
    LOGGER.info(
        "%s | macro_f1=%.5f | acc=%.5f | balanced_acc=%.5f | logloss=%.5f | FN=%d",
        title,
        metrics["macro_f1"],
        metrics["accuracy"],
        metrics["balanced_accuracy"],
        metrics["log_loss"],
        metrics["total_false_negatives"],
    )
    for label in class_labels:
        row = metrics["per_class"][str(label)]
        LOGGER.info(
            "    %-14s recall=%.4f precision=%.4f f1=%.4f support=%5d FN=%4d FNR=%.3f",
            label,
            row["recall"],
            row["precision"],
            row["f1"],
            row["support"],
            row["false_negative"],
            row["false_negative_rate"],
        )


# ---------------------------------------------------------------------------
# Resumable state, device selection and CatBoost fitting
# ---------------------------------------------------------------------------
class StateStore:
    """Atomic JSON checkpoints. Model files remain the source of truth."""

    def __init__(self, path: Path, fingerprint: str, public_config: dict[str, Any]) -> None:
        self.path = path
        self.fingerprint = fingerprint
        if path.exists():
            with path.open("r", encoding="utf-8") as handle:
                self.data = json.load(handle)
            if int(self.data.get("state_version", -1)) != STATE_VERSION:
                raise RuntimeError(
                    f"State version mismatch in {path}; use --fresh to start a new run"
                )
            if self.data.get("fingerprint") != fingerprint:
                raise RuntimeError(
                    "Run configuration differs from the existing run directory. "
                    "Re-run with the original settings, choose another --run-dir, or use --fresh."
                )
            self.data["status"] = "running"
        else:
            self.data = {
                "state_version": STATE_VERSION,
                "fingerprint": fingerprint,
                "created_at": utc_now(),
                "updated_at": utc_now(),
                "status": "running",
                "public_config": public_config,
                "fold_seeds": {},
                "folds": {},
                "sanity": {},
                "biases": {},
                "submission": {},
            }
            self.save()

    def save(self) -> None:
        self.data["updated_at"] = utc_now()
        atomic_write_json(self.path, self.data)

    def fold_seed(self, fold: int, seed: int) -> dict[str, Any]:
        return self.data.setdefault("fold_seeds", {}).setdefault(str(fold), {}).setdefault(str(seed), {})

    def update_fold_seed(self, fold: int, seed: int, payload: dict[str, Any]) -> None:
        entry = self.fold_seed(fold, seed)
        entry.update(to_jsonable(payload))
        self.save()

    def mark_status(self, status: str) -> None:
        self.data["status"] = status
        self.save()


def prepare_run_dir(settings: TrainSettings) -> None:
    run_dir = settings.run_dir
    if settings.fresh and run_dir.exists():
        resolved = run_dir.resolve()
        if resolved in {Path(resolved.anchor), REPO_ROOT.resolve()}:
            raise RuntimeError(f"Refusing to delete unsafe run directory: {resolved}")
        LOGGER.warning("--fresh supplied: deleting existing run directory %s", resolved)
        shutil.rmtree(resolved)
    for subdirectory in ("models", "predictions", "snapshots", "cache", "audits", "logs", "catboost_info"):
        (run_dir / subdirectory).mkdir(parents=True, exist_ok=True)


def _import_catboost() -> tuple[Any, Any]:
    try:
        from catboost import CatBoostClassifier
        from catboost.utils import get_gpu_device_count
    except ImportError as error:  # pragma: no cover - environment guard
        raise RuntimeError(
            "catboost is not installed in this environment. Run: "
            "python -m pip install catboost"
        ) from error
    return CatBoostClassifier, get_gpu_device_count


def resolve_device(requested: str, state: StateStore) -> str:
    _, get_gpu_device_count = _import_catboost()
    if requested == "cpu":
        return "CPU"
    if requested == "auto" and state.data.get("force_cpu"):
        LOGGER.warning("Previous run recorded a GPU failure; continuing on CPU (state.force_cpu=true)")
        return "CPU"
    try:
        gpu_count = int(get_gpu_device_count())
    except Exception as error:
        gpu_count = 0
        LOGGER.warning("Could not query CUDA devices: %s", error)
    state.data["gpu_count"] = gpu_count
    if gpu_count > 0:
        return "GPU"
    if requested == "gpu":
        raise RuntimeError("--device gpu was requested, but CatBoost reports no CUDA GPU")
    LOGGER.warning("No CUDA GPU detected; falling back to CPU")
    return "CPU"


def model_paths(run_dir: Path, fold: int, seed: int) -> dict[str, Path]:
    stem = f"f{fold}_s{seed}"
    return {
        "probe_model": run_dir / "models" / f"{stem}_probe.cbm",
        "probe_meta": run_dir / "models" / f"{stem}_probe.json",
        "final_model": run_dir / "models" / f"{stem}_final.cbm",
        "final_meta": run_dir / "models" / f"{stem}_final.json",
        "val_probs": run_dir / "predictions" / f"{stem}_val_probs.npy",
        "test_probs": run_dir / "predictions" / f"{stem}_test_probs.npy",
        "probe_snapshot_gpu": run_dir / "snapshots" / f"{stem}_probe_gpu.cbsnapshot",
        "probe_snapshot_cpu": run_dir / "snapshots" / f"{stem}_probe_cpu.cbsnapshot",
        "final_snapshot_gpu": run_dir / "snapshots" / f"{stem}_final_gpu.cbsnapshot",
        "final_snapshot_cpu": run_dir / "snapshots" / f"{stem}_final_cpu.cbsnapshot",
    }


def _snapshot_for(paths: dict[str, Path], stage: str, device: str) -> Path:
    key = f"{stage}_snapshot_{device.lower()}"
    return paths[key]


def _safe_model_save(model: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.cbm")
    model.save_model(str(temporary), format="cbm")
    os.replace(temporary, path)


def fit_catboost_with_fallback(
    *,
    settings: TrainSettings,
    seed: int,
    train_x: np.ndarray,
    train_y: np.ndarray,
    eval_x: np.ndarray | None,
    eval_y: np.ndarray | None,
    sample_weight: np.ndarray | None,
    iterations: int,
    early_stopping: bool,
    snapshot_paths: dict[str, Path],
    stage: str,
    fold: int,
    actual_device: str,
    train_dir: Path,
) -> tuple[Any, str, float, dict[str, Any]]:
    """Fit CatBoost, falling back to CPU only if the GPU attempt fails."""
    CatBoostClassifier, _ = _import_catboost()
    devices = [actual_device]
    if actual_device == "GPU":
        devices.append("CPU")

    last_error: Exception | None = None
    for device in devices:
        snapshot_path = _snapshot_for(snapshot_paths, stage, device)
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        params: dict[str, Any] = {
            "iterations": int(iterations),
            "depth": int(settings.depth),
            "learning_rate": float(settings.learning_rate),
            "l2_leaf_reg": float(settings.l2_leaf_reg),
            "loss_function": "MultiClass",
            "eval_metric": "TotalF1:average=Macro",
            "custom_metric": ["Accuracy"],
            "boosting_type": "Plain",
            "random_seed": int(seed),
            "thread_count": int(settings.thread_count),
            "verbose": 0,
            "allow_writing_files": True,
            "train_dir": str(train_dir),
            "border_count": 128,
            "task_type": device,
            "random_strength": 1.0,
        }
        if device == "GPU":
            params["devices"] = "0"
            params["gpu_ram_part"] = 0.80
        if snapshot_path.exists():
            LOGGER.info(
                "Resuming %s from snapshot %s (%.1f KB)",
                stage,
                snapshot_path.name,
                snapshot_path.stat().st_size / 1024.0,
            )
        fit_kwargs: dict[str, Any] = {
            "eval_set": (eval_x, eval_y) if eval_x is not None and eval_y is not None else None,
            "use_best_model": bool(early_stopping),
            "save_snapshot": True,
            "snapshot_file": str(snapshot_path),
            "snapshot_interval": int(settings.snapshot_interval),
        }
        if early_stopping:
            fit_kwargs["early_stopping_rounds"] = int(settings.early_stopping_rounds)
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight

        LOGGER.info(
            "[fold %d][seed %d] %s on %s | iterations=%d | lr=%.4f (constant) | depth=%d | "
            "eval=TotalF1(macro) | wait=%s",
            fold,
            seed,
            stage,
            device,
            iterations,
            settings.learning_rate,
            settings.depth,
            settings.early_stopping_rounds if early_stopping else "n/a",
        )
        reset_catboost_tsv_files(train_dir)
        started = time.perf_counter()
        monitor = TrainingProgressMonitor(
            train_dir,
            settings.log_every,
            stage_label=f"fold {fold}/seed {seed}/{stage}",
            device=device,
            total_iterations=int(iterations),
            learning_rate=float(settings.learning_rate),
            started_at=started,
        )
        monitor.start()
        try:
            try:
                model = CatBoostClassifier(**params)
                model.fit(train_x, train_y, **fit_kwargs)
            finally:
                monitor.stop()
            elapsed = time.perf_counter() - started
            if not monitor.saw_rows:
                LOGGER.warning(
                    "CatBoost wrote no per-iteration TSV rows under %s; "
                    "progress lines were unavailable for this fit.",
                    train_dir,
                )
            info = {
                "device": device,
                "elapsed_seconds": round(elapsed, 2),
                "tree_count": int(model.tree_count_),
                "best_iteration": int(model.get_best_iteration()),
                "best_score": to_jsonable(model.get_best_score()),
                "train_rows": int(len(train_x)),
                "eval_rows": int(len(eval_x)) if eval_x is not None else 0,
                "iterations_requested": int(iterations),
            }
            if device == "GPU" and actual_device == "GPU":
                state_note = None
            elif device == "CPU" and actual_device == "GPU":
                state_note = "GPU fit failed; CPU fallback used"
                LOGGER.warning("%s for fold %d seed %d %s", state_note, fold, seed, stage)
            else:
                state_note = None
            if state_note:
                info["fallback_note"] = state_note
            snapshot_path.unlink(missing_ok=True)
            return model, device, elapsed, info
        except Exception as error:  # noqa: BLE001 - controlled fallback, CPU failure re-raises
            last_error = error
            if device == "GPU":
                LOGGER.warning(
                    "GPU fit failed for fold %d seed %d %s: %s: %s. Retrying on CPU...",
                    fold,
                    seed,
                    stage,
                    type(error).__name__,
                    str(error)[:500],
                )
                gc.collect()
                continue
            raise RuntimeError(
                f"CatBoost fit failed on {device} for fold {fold} seed {seed} {stage}: {error}"
            ) from error
    raise RuntimeError(f"CatBoost fit failed: {last_error}")


def _load_catboost_model(path: Path) -> Any:
    CatBoostClassifier, _ = _import_catboost()
    model = CatBoostClassifier()
    model.load_model(str(path))
    return model


@dataclass
class TrainingContext:
    settings: TrainSettings
    competition: CompetitionConfig
    y: np.ndarray
    folds: list[tuple[np.ndarray, np.ndarray]]
    assignment: np.ndarray
    train_meta: pd.DataFrame
    test_meta: pd.DataFrame
    train_signals: np.ndarray
    test_signals: np.ndarray
    bearings: pd.DataFrame
    dataset_fingerprint: str
    train_source_indices: np.ndarray
    state: StateStore
    actual_device: str
    started_at: float


def check_time_budget(context: TrainingContext, stage: str) -> None:
    budget = context.settings.time_budget_minutes
    if budget is None:
        return
    elapsed_minutes = (time.perf_counter() - context.started_at) / 60.0
    if elapsed_minutes >= budget:
        raise InterruptedTraining(
            f"Time budget of {budget:g} minutes reached before {stage}. "
            "Progress is saved; rerun the same command to resume."
        )


def predict_probabilities(model: Any, features: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(features), dtype=np.float64)
    expected_classes = len(model.classes_) if hasattr(model, "classes_") else probabilities.shape[1]
    if probabilities.ndim != 2 or probabilities.shape[1] != expected_classes:
        raise RuntimeError(f"Unexpected predict_proba shape: {probabilities.shape}")
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Model produced non-finite probabilities")
    return _normalise_probabilities(probabilities)


def _majority_macro_f1(y_train: np.ndarray, y_eval: np.ndarray, class_count: int) -> float:
    majority = int(np.bincount(y_train, minlength=class_count).argmax())
    predictions = np.full(len(y_eval), majority, dtype=np.int64)
    return float(
        f1_score(y_eval, predictions, labels=np.arange(class_count), average="macro", zero_division=0)
    )


def run_permutation_check(context: TrainingContext, features: FoldFeatureBundle) -> dict[str, Any]:
    settings = context.settings
    competition = context.competition
    cached = context.state.data.get("sanity", {}).get("permutation")
    if cached:
        LOGGER.info(
            "Permutation sanity check already recorded: macro_f1=%.5f threshold=%.5f pass=%s",
            cached.get("macro_f1", float("nan")),
            cached.get("threshold", float("nan")),
            cached.get("passed"),
        )
        if not cached.get("passed") and not context.settings.allow_sanity_failure:
            raise RuntimeError(
                "A previous shuffled-target gate failed. Re-run with --allow-sanity-failure "
                "only after investigating the audit files."
            )
        return cached

    CatBoostClassifier, _ = _import_catboost()
    class_count = len(competition.class_labels)
    rng = np.random.default_rng(competition.seed + 991)
    shuffled_y = rng.permutation(features.y_probe_train)
    iterations = max(10, int(settings.permutation_iterations))
    LOGGER.info("")
    LOGGER.info(
        "SHUFFLED-TARGET GATE | train=%d eval=%d | %d iterations | CPU | expected ~chance (%.3f)",
        len(features.x_probe_train),
        len(features.x_probe_val),
        iterations,
        _majority_macro_f1(shuffled_y, features.y_probe_val, class_count),
    )
    params = {
        "iterations": iterations,
        "depth": min(settings.depth, 5),
        "learning_rate": settings.learning_rate,
        "l2_leaf_reg": settings.l2_leaf_reg,
        "loss_function": "MultiClass",
        "eval_metric": "TotalF1:average=Macro",
        "boosting_type": "Plain",
        "random_seed": int(competition.seed + 991),
        "thread_count": int(settings.thread_count),
        "verbose": int(settings.log_every),
        "allow_writing_files": False,
        "task_type": "CPU",
        "random_strength": 1.0,
    }
    model = CatBoostClassifier(**params)
    started = time.perf_counter()
    model.fit(features.x_probe_train, shuffled_y)
    elapsed = time.perf_counter() - started
    probabilities = predict_probabilities(model, features.x_probe_val)
    predictions = probabilities.argmax(axis=1)
    score = float(
        f1_score(
            features.y_probe_val,
            predictions,
            labels=np.arange(class_count),
            average="macro",
            zero_division=0,
        )
    )
    dummy = _majority_macro_f1(shuffled_y, features.y_probe_val, class_count)
    threshold = max(0.45 if settings.smoke else 0.35, dummy + (0.15 if settings.smoke else 0.10))
    passed = bool(score <= threshold)
    result = {
        "macro_f1": score,
        "dummy_macro_f1": dummy,
        "threshold": threshold,
        "passed": passed,
        "iterations": iterations,
        "train_rows": int(len(features.x_probe_train)),
        "eval_rows": int(len(features.x_probe_val)),
        "elapsed_seconds": round(elapsed, 2),
        "checked_at": utc_now(),
        "overridden": bool(not passed and settings.allow_sanity_failure),
    }
    context.state.data.setdefault("sanity", {})["permutation"] = result
    context.state.save()
    if passed:
        LOGGER.info(
            "PERMUTATION PASS | shuffled-target macro_f1=%.5f <= threshold=%.5f (dummy=%.5f) in %s",
            score,
            threshold,
            dummy,
            format_seconds(elapsed),
        )
    else:
        message = (
            f"Permutation check FAILED: shuffled-target macro-F1={score:.5f} exceeds "
            f"threshold={threshold:.5f}. The model may be exploiting leakage or duplicate rows."
        )
        if settings.allow_sanity_failure:
            LOGGER.error("%s Continuing only because --allow-sanity-failure was supplied.", message)
        else:
            raise RuntimeError(message)
    return result


def _probe_meta_from_model(model: Any) -> dict[str, Any]:
    return {
        "tree_count": int(model.tree_count_),
        "best_iteration": int(model.get_best_iteration()),
        "best_score": to_jsonable(model.get_best_score()),
    }


def train_fold_seeds(context: TrainingContext, fold_index: int, features: FoldFeatureBundle) -> None:
    settings = context.settings
    competition = context.competition
    state = context.state
    class_count = len(competition.class_labels)
    fold = context.folds[fold_index]
    val_index = fold[1]

    for seed in settings.seeds:
        check_time_budget(context, f"fold {fold_index} seed {seed}")
        paths = model_paths(settings.run_dir, fold_index, seed)
        entry = state.fold_seed(fold_index, seed)

        probs_ready = paths["val_probs"].exists() and paths["test_probs"].exists()
        model_ready = paths["final_model"].exists() or (
            not settings.refit_full and paths["probe_model"].exists()
        )
        if probs_ready and model_ready:
            cached_metrics = entry.get("val_metrics")
            if cached_metrics:
                LOGGER.info(
                    "[fold %d][seed %d] already complete | val macro_f1=%.5f | skipping",
                    fold_index,
                    seed,
                    cached_metrics["macro_f1"],
                )
            else:
                LOGGER.info("[fold %d][seed %d] artifacts already complete | skipping", fold_index, seed)
            for key in ("probe_snapshot_gpu", "probe_snapshot_cpu", "final_snapshot_gpu", "final_snapshot_cpu"):
                paths[key].unlink(missing_ok=True)
            continue

        # ---- Probe model: inner holdout controls early stopping -------------
        probe_model: Any | None = None
        if paths["probe_model"].exists():
            try:
                probe_model = _load_catboost_model(paths["probe_model"])
                probe_meta = (
                    json.loads(paths["probe_meta"].read_text(encoding="utf-8"))
                    if paths["probe_meta"].exists()
                    else _probe_meta_from_model(probe_model)
                )
                LOGGER.info(
                    "[fold %d][seed %d] probe model found | trees=%d | skipping probe fit",
                    fold_index,
                    seed,
                    int(probe_meta["tree_count"]),
                )
            except Exception as error:
                LOGGER.warning(
                    "Probe model for fold %d seed %d is unreadable (%s); retraining",
                    fold_index,
                    seed,
                    error,
                )
                probe_model = None
                paths["probe_model"].unlink(missing_ok=True)
                paths["probe_meta"].unlink(missing_ok=True)

        if probe_model is None:
            weights = class_weight_vector(features.y_probe_train, class_count, settings.class_weight_power)
            probe_model, used_device, elapsed, info = fit_catboost_with_fallback(
                settings=settings,
                seed=seed,
                train_x=features.x_probe_train,
                train_y=features.y_probe_train,
                eval_x=features.x_probe_val,
                eval_y=features.y_probe_val,
                sample_weight=weights,
                iterations=settings.iterations,
                early_stopping=True,
                snapshot_paths=paths,
                stage="probe",
                fold=fold_index,
                actual_device=context.actual_device,
                train_dir=settings.run_dir / "catboost_info" / f"f{fold_index}_s{seed}_probe",
            )
            if used_device != context.actual_device:
                LOGGER.warning("Switching remaining fits to CPU after GPU failure")
                context.actual_device = used_device
                state.data["device"] = used_device
                state.data["force_cpu"] = used_device == "CPU"
            _safe_model_save(probe_model, paths["probe_model"])
            probe_meta = {
                **_probe_meta_from_model(probe_model),
                **info,
                "stage": "probe",
                "fold": fold_index,
                "seed": seed,
                "trained_at": utc_now(),
            }
            atomic_write_json(paths["probe_meta"], probe_meta)
            validation_scores = (probe_meta.get("best_score") or {}).get("validation") or {}
            inner_best = validation_scores.get("TotalF1:average=Macro")
            LOGGER.info(
                "[fold %d][seed %d] probe done in %s | trees=%d | inner best TotalF1=%s",
                fold_index,
                seed,
                format_seconds(elapsed),
                int(probe_meta["tree_count"]),
                f"{float(inner_best):.5f}" if inner_best is not None else "n/a",
            )
            state.update_fold_seed(
                fold_index,
                seed,
                {
                    "probe_device": used_device,
                    "probe_seconds": round(elapsed, 2),
                    "best_tree_count": int(probe_meta["tree_count"]),
                },
            )
        else:
            probe_meta = (
                json.loads(paths["probe_meta"].read_text(encoding="utf-8"))
                if paths["probe_meta"].exists()
                else _probe_meta_from_model(probe_model)
            )
            for key in ("probe_snapshot_gpu", "probe_snapshot_cpu"):
                paths[key].unlink(missing_ok=True)

        # ---- Final model: refit on the complete outer training fold ---------
        if settings.refit_full:
            if paths["final_model"].exists():
                final_model = _load_catboost_model(paths["final_model"])
                final_meta = (
                    json.loads(paths["final_meta"].read_text(encoding="utf-8"))
                    if paths["final_meta"].exists()
                    else _probe_meta_from_model(final_model)
                )
                LOGGER.info(
                    "[fold %d][seed %d] final model found | trees=%d | skipping refit",
                    fold_index,
                    seed,
                    int(final_meta["tree_count"]),
                )
            else:
                check_time_budget(context, f"fold {fold_index} seed {seed} final refit")
                refit_iterations = max(1, int(probe_meta["tree_count"]))
                weights = class_weight_vector(features.y_train, class_count, settings.class_weight_power)
                final_model, used_device, elapsed, info = fit_catboost_with_fallback(
                    settings=settings,
                    seed=seed,
                    train_x=features.x_train,
                    train_y=features.y_train,
                    eval_x=features.x_probe_val,
                    eval_y=features.y_probe_val,
                    sample_weight=weights,
                    iterations=refit_iterations,
                    early_stopping=False,
                    snapshot_paths=paths,
                    stage="final",
                    fold=fold_index,
                    actual_device=context.actual_device,
                    train_dir=settings.run_dir / "catboost_info" / f"f{fold_index}_s{seed}_final",
                )
                if used_device != context.actual_device:
                    LOGGER.warning("Switching remaining fits to CPU after GPU failure")
                    context.actual_device = used_device
                    state.data["device"] = used_device
                    state.data["force_cpu"] = used_device == "CPU"
                _safe_model_save(final_model, paths["final_model"])
                final_meta = {
                    **_probe_meta_from_model(final_model),
                    **info,
                    "stage": "final",
                    "fold": fold_index,
                    "seed": seed,
                    "refit_iterations": refit_iterations,
                    "trained_at": utc_now(),
                }
                atomic_write_json(paths["final_meta"], final_meta)
                LOGGER.info(
                    "[fold %d][seed %d] final refit done in %s on %d rows | trees=%d",
                    fold_index,
                    seed,
                    format_seconds(elapsed),
                    len(features.x_train),
                    int(final_meta["tree_count"]),
                )
                state.update_fold_seed(
                    fold_index,
                    seed,
                    {
                        "final_device": used_device,
                        "final_seconds": round(elapsed, 2),
                        "final_tree_count": int(final_meta["tree_count"]),
                    },
                )
        else:
            final_model = probe_model
            final_meta = probe_meta

        # ---- Predictions -----------------------------------------------------
        if not paths["val_probs"].exists():
            val_probabilities = predict_probabilities(final_model, features.x_val)
            atomic_save_npy(paths["val_probs"], val_probabilities.astype(np.float32))
        else:
            val_probabilities = np.load(paths["val_probs"]).astype(np.float64)
        if not paths["test_probs"].exists():
            test_probabilities = predict_probabilities(final_model, features.x_test)
            atomic_save_npy(paths["test_probs"], test_probabilities.astype(np.float32))
        else:
            test_probabilities = np.load(paths["test_probs"]).astype(np.float64)
        if val_probabilities.shape != (len(features.x_val), class_count):
            raise RuntimeError(f"Validation probabilities have unexpected shape: {val_probabilities.shape}")
        if test_probabilities.shape != (len(features.x_test), class_count):
            raise RuntimeError(f"Test probabilities have unexpected shape: {test_probabilities.shape}")

        if val_probabilities.shape[0] != len(val_index):
            raise RuntimeError("Validation probability rows do not match the fold")
        metrics = compute_metrics(features.y_val, val_probabilities, competition.class_labels)
        LOGGER.info("")
        print_metrics_block(f"[fold {fold_index}][seed {seed}] out-of-fold", metrics, competition.class_labels)
        atomic_write_json(
            settings.run_dir / "predictions" / f"f{fold_index}_s{seed}_metrics.json",
            {
                "fold": fold_index,
                "seed": seed,
                "metrics": metrics,
                "probe": probe_meta,
                "final": final_meta,
            },
        )
        state.update_fold_seed(
            fold_index,
            seed,
            {
                "val_macro_f1": metrics["macro_f1"],
                "val_accuracy": metrics["accuracy"],
                "val_min_class_recall": metrics["min_class_recall"],
                "val_false_negatives": metrics["total_false_negatives"],
                "val_metrics": metrics,
                "completed_at": utc_now(),
            },
        )
        del final_model
        if not settings.refit_full:
            del probe_model
        gc.collect()


def train_all_folds(context: TrainingContext) -> None:
    settings = context.settings
    total_units = len(context.folds) * len(settings.seeds)
    for fold_index, (train_index, val_index) in enumerate(context.folds):
        check_time_budget(context, f"fold {fold_index} feature engineering")
        features = load_or_build_fold_features(
            fold_index=fold_index,
            train_index=train_index,
            val_index=val_index,
            y=context.y,
            train_meta=context.train_meta,
            test_meta=context.test_meta,
            train_signals=context.train_signals,
            test_signals=context.test_signals,
            bearings=context.bearings,
            settings=settings,
            competition=context.competition,
            dataset_fingerprint=context.dataset_fingerprint,
            train_source_indices=context.train_source_indices,
        )

        if fold_index == 0:
            audit_path = settings.run_dir / "audits" / "feature_association_fold_0.json"
            if audit_path.exists():
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
            else:
                audit = _feature_association_audit(
                    features.x_train,
                    features.y_train,
                    features.feature_names,
                    context.competition.seed,
                )
                atomic_write_json(audit_path, audit)
            LOGGER.info("Top fold-0 feature/target associations (diagnostic only, nothing dropped):")
            for item in audit["top_features"][:10]:
                LOGGER.info(
                    "    %-28s MI=%.4f normalised=%.4f",
                    item["feature"],
                    item["mutual_information"],
                    item["normalised_mi"],
                )
            if audit.get("warning"):
                LOGGER.warning("FEATURE AUDIT | %s", audit["warning"])
            if settings.run_permutation:
                run_permutation_check(context, features)

        existing_fold = context.state.data.setdefault("folds", {}).get(str(fold_index), {})
        context.state.data.setdefault("folds", {})[str(fold_index)] = {
            "train_rows": int(len(train_index)),
            "val_rows": int(len(val_index)),
            "feature_count": len(features.feature_names),
            "probe_train_rows": features.probe_train_rows,
            "probe_val_rows": int(len(features.x_probe_val)),
            "feature_cache": str(features.cache_path) if features.cache_path else None,
            "feature_build_seconds": round(
                float(existing_fold.get("feature_build_seconds", 0.0)) + features.build_seconds, 2
            ),
        }
        context.state.save()
        train_fold_seeds(context, fold_index, features)

        completed_units = sum(
            1
            for seed in settings.seeds
            if model_paths(settings.run_dir, fold_index, seed)["val_probs"].exists()
        )
        LOGGER.info(
            "Fold %d/%d complete for %d/%d seeds | overall %d/%d units | elapsed %s",
            fold_index + 1,
            len(context.folds),
            completed_units,
            len(settings.seeds),
            min(completed_units + fold_index * len(settings.seeds), total_units),
            total_units,
            format_seconds(time.perf_counter() - context.started_at),
        )
        del features
        gc.collect()

    context.state.data["actual_device"] = context.actual_device
    context.state.save()


# ---------------------------------------------------------------------------
# OOF aggregation, honest tuning, submission and reporting
# ---------------------------------------------------------------------------
def collect_predictions(context: TrainingContext) -> dict[str, Any]:
    settings = context.settings
    class_count = len(context.competition.class_labels)
    oof = np.zeros((len(context.y), class_count), dtype=np.float64)
    oof_seed = {
        seed: np.zeros((len(context.y), class_count), dtype=np.float64) for seed in settings.seeds
    }
    test_probabilities: list[np.ndarray] = []
    fold_metrics: dict[str, Any] = {}

    for fold_index, (_, val_index) in enumerate(context.folds):
        fold_seed_probabilities: list[np.ndarray] = []
        for seed in settings.seeds:
            paths = model_paths(settings.run_dir, fold_index, seed)
            if not paths["val_probs"].exists() or not paths["test_probs"].exists():
                raise InterruptedTraining(
                    f"Missing prediction artifacts for fold {fold_index} seed {seed}. "
                    "Rerun the same command to finish training."
                )
            val_probability = np.load(paths["val_probs"]).astype(np.float64)
            test_probability = np.load(paths["test_probs"]).astype(np.float64)
            if val_probability.shape != (len(val_index), class_count):
                raise RuntimeError(
                    f"Fold {fold_index} seed {seed} validation probabilities have shape "
                    f"{val_probability.shape}, expected {(len(val_index), class_count)}"
                )
            if test_probability.shape != (len(context.test_meta), class_count):
                raise RuntimeError(
                    f"Fold {fold_index} seed {seed} test probabilities have shape "
                    f"{test_probability.shape}"
                )
            fold_seed_probabilities.append(val_probability)
            oof_seed[seed][val_index] = val_probability
            test_probabilities.append(test_probability)
        fold_average = np.mean(np.stack(fold_seed_probabilities, axis=0), axis=0)
        oof[val_index] = fold_average
        metrics = compute_metrics(context.y[val_index], fold_average, context.competition.class_labels)
        fold_metrics[str(fold_index)] = {
            "macro_f1": metrics["macro_f1"],
            "accuracy": metrics["accuracy"],
            "min_class_recall": metrics["min_class_recall"],
            "total_false_negatives": metrics["total_false_negatives"],
            "per_class": metrics["per_class"],
        }

    if len(test_probabilities) != len(context.folds) * len(settings.seeds):
        raise RuntimeError("Internal error: incomplete test prediction stack")
    if np.any(oof.sum(axis=1) <= 0):
        raise RuntimeError("Some OOF rows have no predictions")
    test_average = np.mean(np.stack(test_probabilities, axis=0), axis=0)
    if not np.isfinite(test_average).all():
        raise RuntimeError("Averaged test probabilities contain non-finite values")

    per_seed = {
        str(seed): float(
            f1_score(
                context.y,
                probabilities.argmax(axis=1),
                labels=np.arange(class_count),
                average="macro",
                zero_division=0,
            )
        )
        for seed, probabilities in oof_seed.items()
    }
    return {
        "oof": oof,
        "test": test_average,
        "fold_metrics": fold_metrics,
        "per_seed_oof_macro_f1": per_seed,
    }


def evaluate_and_tune(
    context: TrainingContext,
    oof_probabilities: np.ndarray,
    test_probabilities: np.ndarray,
) -> dict[str, Any]:
    settings = context.settings
    competition = context.competition
    class_count = len(competition.class_labels)
    labels = np.arange(class_count)
    untuned_metrics = compute_metrics(context.y, oof_probabilities, competition.class_labels)
    LOGGER.info("")
    print_metrics_block("OOF UNTUNED", untuned_metrics, competition.class_labels)

    nested: dict[str, Any] | None = None
    final_tuning: dict[str, Any] | None = None
    selected = "untuned"
    selected_bias = np.zeros(class_count, dtype=np.float64)
    selected_oof_predictions = oof_probabilities.argmax(axis=1)
    tuned_nested_metrics: dict[str, Any] | None = None

    if settings.tune_biases:
        LOGGER.info("Tuning per-class probability biases on OOF predictions...")
        nested = nested_bias_evaluation(
            oof_probabilities,
            context.y,
            context.assignment,
            competition.class_labels,
            recall_floor=settings.recall_floor,
        )
        tuned_nested_metrics = nested["metrics"]
        print_metrics_block("OOF BIAS-TUNED (honest nested)", tuned_nested_metrics, competition.class_labels)
        final_tuning = tune_class_bias(
            oof_probabilities,
            context.y,
            class_count,
            recall_floor=settings.recall_floor,
        )
        improvement = float(tuned_nested_metrics["macro_f1"] - untuned_metrics["macro_f1"])
        LOGGER.info(
            "Nested bias tuning delta: %+.5f macro-F1 | final bias=%s",
            improvement,
            [round(float(value), 4) for value in final_tuning["bias"]],
        )
        if improvement > 1e-5 or settings.recall_floor > 0:
            selected = "tuned"
            selected_bias = np.asarray(final_tuning["bias"], dtype=np.float64)
            selected_oof_predictions = np.asarray(nested["predictions"], dtype=np.int64)
        else:
            LOGGER.warning(
                "Nested bias tuning did not improve macro-F1; keeping unbiased predictions"
            )
        if settings.recall_floor > 0 and tuned_nested_metrics["min_class_recall"] < settings.recall_floor:
            LOGGER.warning(
                "Requested recall floor %.3f was not reached (nested min class recall %.3f)",
                settings.recall_floor,
                tuned_nested_metrics["min_class_recall"],
            )

    selected_metrics = (
        tuned_nested_metrics
        if selected == "tuned" and tuned_nested_metrics is not None
        else untuned_metrics
    )
    bootstrap = bootstrap_macro_f1_ci(
        context.y,
        selected_oof_predictions,
        seed=competition.seed + 17,
        iterations=1000,
    )
    selected_metrics = dict(selected_metrics)
    selected_metrics["bootstrap_macro_f1"] = bootstrap
    per_fold_selected: dict[str, Any] = {}
    for fold_index in range(len(context.folds)):
        mask = context.assignment == fold_index
        per_fold_selected[str(fold_index)] = {
            "macro_f1": float(
                f1_score(
                    context.y[mask],
                    selected_oof_predictions[mask],
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            ),
            "rows": int(mask.sum()),
        }

    test_probabilities = _normalise_probabilities(test_probabilities)
    if selected == "tuned":
        test_predictions = apply_class_bias(test_probabilities, selected_bias)
    else:
        test_predictions = test_probabilities.argmax(axis=1)
    test_unbiased_predictions = test_probabilities.argmax(axis=1)

    oof_frame = pd.DataFrame(
        {
            "id": context.train_meta[competition.id_column].astype(str),
            "fold": context.assignment,
            "true_label": [competition.class_labels[index] for index in context.y],
            "pred_untuned": [competition.class_labels[index] for index in oof_probabilities.argmax(axis=1)],
            "pred_selected": [competition.class_labels[index] for index in selected_oof_predictions],
        }
    )
    for index, label in enumerate(competition.class_labels):
        oof_frame[f"prob_{label}"] = oof_probabilities[:, index]
    oof_frame.to_parquet(settings.run_dir / "oof_predictions.parquet", index=False)

    test_frame = pd.DataFrame(
        {
            "id": context.test_meta[competition.id_column].astype(str),
            "pred_untuned": [competition.class_labels[index] for index in test_unbiased_predictions],
            "pred_selected": [competition.class_labels[index] for index in test_predictions],
        }
    )
    for index, label in enumerate(competition.class_labels):
        test_frame[f"prob_{label}"] = test_probabilities[:, index]
    test_frame.to_parquet(settings.run_dir / "test_predictions.parquet", index=False)

    bias_payload = {
        "selected_strategy": selected,
        "selected_bias": selected_bias.tolist(),
        "recall_floor": settings.recall_floor,
        "nested_honest": bool(nested and nested["honest_nested"]),
        "nested_fold_biases": nested["fold_biases"] if nested else [],
        "final_insample_tuning": (
            {
                "bias": final_tuning["bias"],
                "insample_macro_f1": final_tuning["insample_macro_f1"],
                "insample_min_recall": final_tuning["insample_min_recall"],
            }
            if final_tuning
            else None
        ),
        "untuned_oof_macro_f1": untuned_metrics["macro_f1"],
        "nested_tuned_oof_macro_f1": (
            tuned_nested_metrics["macro_f1"] if tuned_nested_metrics else None
        ),
        "selected_oof_macro_f1": selected_metrics["macro_f1"],
        "bootstrap": bootstrap,
        "per_fold_selected": per_fold_selected,
    }
    atomic_write_json(settings.run_dir / "class_bias.json", bias_payload)
    return {
        "untuned_metrics": untuned_metrics,
        "tuned_nested_metrics": tuned_nested_metrics,
        "selected": selected,
        "selected_bias": selected_bias.tolist(),
        "selected_metrics": selected_metrics,
        "selected_oof_predictions": selected_oof_predictions,
        "test_predictions": test_predictions,
        "test_unbiased_predictions": test_unbiased_predictions,
        "bias_payload": bias_payload,
    }


def _submission_quote(argument: str) -> str:
    return f'"{argument}"' if " " in argument else argument


def resume_command() -> str:
    arguments = [argument for argument in sys.argv[1:] if argument != "--fresh"]
    script = Path(__file__).resolve()
    return " ".join(
        [_submission_quote(sys.executable), _submission_quote(str(script)), *map(_submission_quote, arguments)]
    )


def write_submission(
    context: TrainingContext,
    predictions: np.ndarray,
    filename: str,
    sample_submission: pd.DataFrame,
    suffix: str = "",
) -> dict[str, Any]:
    competition = context.competition
    labels = np.asarray(competition.class_labels, dtype=object)[predictions]
    test_ids = context.test_meta[competition.id_column].astype(str).tolist()
    if len(set(test_ids)) != len(test_ids):
        raise RuntimeError("Test IDs are not unique")
    mapping = pd.Series(labels, index=test_ids)
    submission = sample_submission.copy()
    sample_ids = submission[competition.submission_id_column].astype(str)
    submission[competition.submission_target_column] = sample_ids.map(mapping)
    if submission[competition.submission_target_column].isna().any():
        missing = int(submission[competition.submission_target_column].isna().sum())
        raise RuntimeError(f"{missing} sample-submission IDs could not be mapped to predictions")
    if len(submission) != len(test_ids):
        raise RuntimeError(
            f"Submission rows ({len(submission)}) do not match test rows ({len(test_ids)})"
        )
    if set(submission[competition.submission_id_column].astype(str)) != set(test_ids):
        raise RuntimeError("Submission IDs do not match the test IDs")
    invalid_labels = sorted(
        set(submission[competition.submission_target_column].astype(str)) - set(competition.class_labels)
    )
    if invalid_labels:
        raise RuntimeError(f"Submission contains invalid labels: {invalid_labels}")

    output_path = context.settings.run_dir / filename
    if suffix:
        output_path = output_path.with_name(f"{output_path.stem}_{suffix}{output_path.suffix}")
    temporary = output_path.with_name(output_path.name + ".tmp")
    submission.to_csv(temporary, index=False)
    os.replace(temporary, output_path)

    check = pd.read_csv(output_path)
    if list(check.columns) != [competition.submission_id_column, competition.submission_target_column]:
        raise RuntimeError(f"Submission columns are wrong: {list(check.columns)}")
    if len(check) != len(sample_submission):
        raise RuntimeError("Written submission has the wrong number of rows")
    if check[competition.submission_id_column].astype(str).tolist() != sample_ids.tolist():
        raise RuntimeError("Written submission does not preserve sample-submission ID order")
    if check[competition.submission_target_column].isna().any():
        raise RuntimeError("Written submission contains missing labels")
    return {
        "path": str(output_path),
        "rows": int(len(check)),
        "label_distribution": {
            str(label): int(count)
            for label, count in check[competition.submission_target_column]
            .astype(str)
            .value_counts()
            .reindex(competition.class_labels, fill_value=0)
            .items()
        },
        "id_order_matches_sample": True,
        "sha256": sha256_file(output_path),
    }


def print_final_report(
    context: TrainingContext,
    evaluation: dict[str, Any],
    dummy: dict[str, Any],
    permutation: dict[str, Any] | None,
    submission: dict[str, Any],
    total_seconds: float,
) -> None:
    competition = context.competition
    selected = evaluation["selected_metrics"]
    log_section("FINAL HONEST REPORT")
    LOGGER.info("Device: %s | total wall time: %s", context.actual_device, format_seconds(total_seconds))
    LOGGER.info(
        "OOF macro-F1 | untuned=%.5f | tuned nested=%.5f | selected=%s (%.5f) | dummy=%.5f",
        evaluation["untuned_metrics"]["macro_f1"],
        (
            evaluation["tuned_nested_metrics"]["macro_f1"]
            if evaluation["tuned_nested_metrics"]
            else float("nan")
        ),
        evaluation["selected"],
        selected["macro_f1"],
        dummy["macro_f1"],
    )
    LOGGER.info(
        "Selected OOF 95%% bootstrap CI: [%.5f, %.5f] | rows=%d | bias=%s",
        selected["bootstrap_macro_f1"]["lower_95"],
        selected["bootstrap_macro_f1"]["upper_95"],
        len(context.y),
        [round(float(value), 4) for value in evaluation["selected_bias"]],
    )
    if permutation:
        LOGGER.info(
            "Shuffled-target gate: macro-F1=%.5f | threshold=%.5f | %s",
            permutation["macro_f1"],
            permutation["threshold"],
            "PASS" if permutation["passed"] else "OVERRIDDEN",
        )
    print_metrics_block("SELECTED OOF", selected, competition.class_labels)
    LOGGER.info("Per-fold macro-F1: %s", evaluation["bias_payload"]["per_fold_selected"])
    LOGGER.info("OOF macro-F1 by seed: %s", evaluation["bias_payload"].get("per_seed_oof_macro_f1"))
    LOGGER.info("Test label distribution: %s", submission["label_distribution"])
    LOGGER.info("Submission: %s", submission["path"])
    LOGGER.info("Submission SHA-256: %s", submission["sha256"])
    LOGGER.info("Artifacts: %s", context.settings.run_dir)
    if selected["macro_f1"] > 0.999:
        LOGGER.warning(
            "OOF macro-F1 is extremely high (%.5f). Physics signatures can justify this, but "
            "re-check the audit files before trusting the leaderboard result.",
            selected["macro_f1"],
        )
    LOGGER.info("Resume/report command: %s", resume_command())


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        competition = load_competition_config(resolve_path(str(args.config)))
        settings = build_settings(args, competition)
    except Exception as error:
        sys.stderr.write(f"Configuration error: {error}\n")
        return 2

    prepare_run_dir(settings)
    original_stdout, original_stderr = configure_logging(settings.run_dir / "logs" / "train.log")
    started_at = time.perf_counter()
    state: StateStore | None = None
    try:
        set_global_seeds(competition.seed)
        log_section("FACTORY DOCTOR PRODUCTION TRAINER")
        LOGGER.info("Script version: %s", SCRIPT_VERSION)
        LOGGER.info("Repository: %s", REPO_ROOT)
        LOGGER.info("Competition config: %s", competition.path)
        LOGGER.info("Run directory: %s", settings.run_dir)
        LOGGER.info("Settings: %s", json.dumps(settings.to_public_dict(), sort_keys=True))
        LOGGER.info(
            "Leakage protocol: split-first stratified CV | fold-local imputer + feature extractor | "
            "inner-holdout early stopping | test never fitted"
        )

        LOGGER.info("Fingerprinting dataset files...")
        dataset_fingerprint = compute_dataset_fingerprint(competition)
        LOGGER.info("Dataset fingerprint: %s", dataset_fingerprint)
        train_meta_full, test_meta, bearings, sample_submission = load_tables(competition)
        train_meta_full = train_meta_full.reset_index(drop=True)
        test_meta = test_meta.reset_index(drop=True)

        audit = audit_metadata(train_meta_full, test_meta, sample_submission, competition, bearings)
        for warning in audit["warnings"]:
            LOGGER.warning("AUDIT | %s", warning)
        atomic_write_json(settings.run_dir / "audits" / "metadata_audit.json", audit)
        LOGGER.info(
            "Metadata audit passed | train=%d test=%d | class counts=%s",
            len(train_meta_full),
            len(test_meta),
            audit["class_counts"],
        )

        class_to_index = {label: index for index, label in enumerate(competition.class_labels)}
        y_mapped = (
            train_meta_full[competition.target_column]
            .astype(str)
            .map(class_to_index)
        )
        if y_mapped.isna().any():
            raise RuntimeError("Target encoding produced missing labels")
        y_full = y_mapped.to_numpy(dtype=np.int64)

        if settings.max_train_rows is not None and settings.max_train_rows < len(y_full):
            subset_indices = stratified_subset_indices(y_full, settings.max_train_rows, competition.seed)
            LOGGER.warning(
                "SMOKE/DEBUG SUBSET: using %d of %d training rows (stratified)",
                len(subset_indices),
                len(y_full),
            )
        else:
            subset_indices = np.arange(len(y_full), dtype=np.int64)
        train_meta = train_meta_full.iloc[subset_indices].reset_index(drop=True)
        y = y_full[subset_indices]

        log_section("SPLIT-FIRST PROTOCOL")
        LOGGER.info("Creating %d stratified folds BEFORE loading or engineering signal features", settings.n_splits)
        folds, assignment = build_splits(y, settings.n_splits, competition.seed)
        save_splits(
            settings.run_dir,
            folds,
            y,
            competition.class_labels,
            subset_indices,
            subset_applied=len(subset_indices) != len(y_full),
        )
        dummy = dummy_oof_baseline(y, folds, len(competition.class_labels), competition.class_labels)
        print_metrics_block("DUMMY OOF (fold prior)", dummy, competition.class_labels)

        state = StateStore(
            settings.run_dir / "state.json",
            settings.fingerprint,
            settings.to_public_dict(),
        )
        saved_fingerprint = state.data.get("dataset_fingerprint")
        if saved_fingerprint and saved_fingerprint != dataset_fingerprint:
            raise RuntimeError(
                "Dataset files changed since this run directory was created. Use --fresh or a new --run-dir."
            )
        state.data["dataset_fingerprint"] = dataset_fingerprint
        state.data["competition_config"] = str(competition.path)
        state.data["class_labels"] = list(competition.class_labels)
        state.data["class_counts"] = audit["class_counts"]
        state.data["sanity"]["dummy"] = dummy
        state.save()

        LOGGER.info("Loading signal arrays...")
        train_signals, test_signals = load_signals(
            competition,
            train_rows_full=len(train_meta_full),
            test_rows_full=len(test_meta),
            subset_indices=subset_indices,
        )
        LOGGER.info(
            "Signals loaded | train=%s test=%s | dtype=%s",
            train_signals.shape,
            test_signals.shape,
            train_signals.dtype,
        )
        signal_audit = audit_signals(train_signals, test_signals, y, competition.class_labels)
        for warning in signal_audit["warnings"]:
            LOGGER.warning("SIGNAL AUDIT | %s", warning)
        audit["signals"] = signal_audit
        atomic_write_json(settings.run_dir / "audits" / "audit.json", audit)

        actual_device = resolve_device(settings.device, state)
        state.data["device"] = actual_device
        state.save()
        LOGGER.info("CatBoost device: %s", actual_device)

        context = TrainingContext(
            settings=settings,
            competition=competition,
            y=y,
            folds=folds,
            assignment=assignment,
            train_meta=train_meta,
            test_meta=test_meta,
            train_signals=train_signals,
            test_signals=test_signals,
            bearings=bearings,
            dataset_fingerprint=dataset_fingerprint,
            train_source_indices=subset_indices,
            state=state,
            actual_device=actual_device,
            started_at=started_at,
        )

        log_section("TRAINING")
        train_all_folds(context)
        log_section("OUT-OF-FOLD EVALUATION")
        collected = collect_predictions(context)
        for seed, score in collected["per_seed_oof_macro_f1"].items():
            LOGGER.info("Seed %s OOF macro-F1: %.5f", seed, score)

        model_delta = float(collected["oof"].argmax(axis=1).__eq__(y).mean() - dummy["accuracy"])
        if collected["oof"].argmax(axis=1).astype(np.int64).tolist() == y.tolist():
            LOGGER.info("OOF predictions are perfect; inspect the audit and permutation gate before trusting this.")
        if float(
            f1_score(
                y,
                collected["oof"].argmax(axis=1),
                labels=np.arange(len(competition.class_labels)),
                average="macro",
                zero_division=0,
            )
        ) <= float(dummy["macro_f1"]) + 0.05:
            raise RuntimeError(
                "Hard gate failed: the trained model does not beat the dummy baseline by 0.05 macro-F1"
            )
        LOGGER.info("Dummy-vs-model accuracy delta: %+.5f", model_delta)

        evaluation = evaluate_and_tune(context, collected["oof"], collected["test"])
        evaluation["bias_payload"]["per_seed_oof_macro_f1"] = collected["per_seed_oof_macro_f1"]
        evaluation["bias_payload"]["fold_seed_metrics"] = collected["fold_metrics"]
        atomic_write_json(settings.run_dir / "class_bias.json", evaluation["bias_payload"])
        atomic_write_json(
            settings.run_dir / "oof_metrics.json",
            {
                "untuned": evaluation["untuned_metrics"],
                "tuned_nested": evaluation["tuned_nested_metrics"],
                "selected": evaluation["selected"],
                "selected_bias": evaluation["selected_bias"],
                "per_seed_oof_macro_f1": collected["per_seed_oof_macro_f1"],
                "fold_metrics": collected["fold_metrics"],
            },
        )

        log_section("SUBMISSION")
        submission = write_submission(
            context,
            evaluation["test_predictions"],
            settings.submission_name,
            sample_submission,
        )
        unbiased_submission = write_submission(
            context,
            evaluation["test_unbiased_predictions"],
            settings.submission_name,
            sample_submission,
            suffix="unbiased",
        )
        LOGGER.info("Submission validated: %s", submission)
        LOGGER.info("Unbiased audit submission: %s", unbiased_submission["path"])
        total_train_rows = max(1, sum(int(value) for value in audit["class_counts"].values()))
        total_test_rows = max(1, len(test_meta))
        for label in competition.class_labels:
            expected_fraction = float(audit["class_counts"][str(label)]) / total_train_rows
            predicted_fraction = float(submission["label_distribution"][str(label)]) / total_test_rows
            if abs(predicted_fraction - expected_fraction) > 0.10:
                LOGGER.warning(
                    "TEST DISTRIBUTION | %s predicted %.3f vs train prior %.3f",
                    label,
                    predicted_fraction,
                    expected_fraction,
                )

        total_seconds = time.perf_counter() - started_at
        probe_seconds = sum(
            float(entry.get("probe_seconds", 0.0))
            for fold_entry in state.data.get("fold_seeds", {}).values()
            for entry in fold_entry.values()
        )
        final_seconds = sum(
            float(entry.get("final_seconds", 0.0))
            for fold_entry in state.data.get("fold_seeds", {}).values()
            for entry in fold_entry.values()
        )
        feature_seconds = sum(
            float(fold_entry.get("feature_build_seconds", 0.0))
            for fold_entry in state.data.get("folds", {}).values()
        )
        summary = {
            "status": "complete",
            "script_version": SCRIPT_VERSION,
            "completed_at": utc_now(),
            "dataset_fingerprint": dataset_fingerprint,
            "device": context.actual_device,
            "settings": settings.to_public_dict(),
            "class_labels": list(competition.class_labels),
            "class_counts": audit["class_counts"],
            "folds": state.data.get("folds"),
            "hard_gates": {
                "split_first": True,
                "dummy_oof_macro_f1": dummy["macro_f1"],
                "permutation": state.data.get("sanity", {}).get("permutation"),
                "beats_dummy": True,
            },
            "oof": {
                "untuned": evaluation["untuned_metrics"],
                "tuned_nested": evaluation["tuned_nested_metrics"],
                "selected_strategy": evaluation["selected"],
                "selected_metrics": evaluation["selected_metrics"],
                "selected_bias": evaluation["selected_bias"],
                "per_seed_macro_f1": collected["per_seed_oof_macro_f1"],
                "fold_metrics": collected["fold_metrics"],
                "bootstrap": evaluation["selected_metrics"]["bootstrap_macro_f1"],
            },
            "dummy": dummy,
            "submission": submission,
            "submission_unbiased": unbiased_submission,
            "timings": {
                "total_seconds": round(total_seconds, 2),
                "feature_seconds": round(feature_seconds, 2),
                "probe_fit_seconds": round(probe_seconds, 2),
                "final_fit_seconds": round(final_seconds, 2),
            },
            "audit_files": [
                str(settings.run_dir / "audits" / "metadata_audit.json"),
                str(settings.run_dir / "audits" / "audit.json"),
                str(settings.run_dir / "audits" / "feature_association_fold_0.json"),
            ],
        }
        atomic_write_json(settings.run_dir / "summary.json", summary)
        state.data["submission"] = submission
        state.data["submission_unbiased"] = unbiased_submission
        state.data["summary_path"] = str(settings.run_dir / "summary.json")
        state.mark_status("complete")

        print_final_report(
            context,
            evaluation,
            dummy,
            state.data.get("sanity", {}).get("permutation"),
            submission,
            total_seconds,
        )
        return 0

    except (KeyboardInterrupt, InterruptedTraining) as error:
        LOGGER.warning("")
        LOGGER.warning("TRAINING INTERRUPTED: %s", error or "user pressed Ctrl+C")
        if state is not None:
            state.mark_status("interrupted")
        LOGGER.warning("Progress and snapshots are saved. Resume with the exact command below:")
        LOGGER.warning("%s", resume_command())
        return 130
    except Exception:
        LOGGER.exception("TRAINING FAILED")
        if state is not None:
            state.mark_status("failed")
        LOGGER.error("Artifacts and snapshots were preserved in %s", settings.run_dir)
        LOGGER.error("After fixing the cause, resume with: %s", resume_command())
        return 1
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr
            logging.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())








