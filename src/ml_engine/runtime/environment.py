from __future__ import annotations

import importlib.metadata
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from ml_engine import __version__
from ml_engine.core.contracts import sha256_file, utc_now_iso
from ml_engine.runtime.hardware import detect_hardware

TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "pyarrow",
    "scipy",
    "scikit-learn",
    "joblib",
    "optuna",
    "pydantic",
    "pyyaml",
    "xgboost",
    "lightgbm",
    "catboost",
    "torch",
    "torchvision",
)


def is_kaggle_environment() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle/working").exists()


def detect_installed_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def detect_code_version(root_dir: Path | None = None) -> str:
    cwd = root_dir or Path.cwd()
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return f"git:{proc.stdout.strip()}"
    except Exception:
        pass
    return f"pkg:{__version__}"


def detect_lockfile_hash(root_dir: Path | None = None) -> str:
    search_root = (root_dir or Path.cwd()).resolve()
    for candidate in (
        search_root / "uv.lock",
        search_root / "pyproject.toml",
        search_root / "kaggle_requirements.txt",
    ):
        if candidate.exists():
            return sha256_file(candidate)
    return "unlocked"


def capture_environment(root_dir: Path | None = None) -> dict[str, Any]:
    hardware = detect_hardware()
    return {
        "captured_at": utc_now_iso(),
        "engine_version": __version__,
        "code_version": detect_code_version(root_dir),
        "dependency_lock_hash": detect_lockfile_hash(root_dir),
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "os_system": platform.system(),
        "os_release": platform.release(),
        "platform": platform.platform(),
        "is_kaggle": is_kaggle_environment(),
        "packages": detect_installed_versions(),
        "hardware": hardware.to_dict(),
    }
