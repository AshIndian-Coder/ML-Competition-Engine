from __future__ import annotations

import zipfile
from pathlib import Path, PurePosixPath

from ml_engine.core.contracts import InputSpec, sha256_file
from ml_engine.core.exceptions import (
    ChecksumMismatchError,
    SecurityViolationError,
    WorkerPackageError,
)
from ml_engine.runtime.paths import ensure_within_directory
from ml_engine.tracking.artifact_store import atomic_write_text

OUTGOING_REQUIRED_PATHS = (
    "package_manifest.json",
    "experiment_config.json",
    "dataset_manifest.json",
    "split_manifest.json",
    "fold_assignments.parquet",
    "input_spec.json",
    "bootstrap/kaggle_requirements.txt",
    "checksums.sha256",
    "README.txt",
)

INCOMING_REQUIRED_PATHS = (
    "worker_manifest.json",
    "experiment_config.json",
    "environment.json",
    "metrics.json",
    "predictions/oof_predictions.parquet",
    "predictions/test_predictions.parquet",
    "checksums.sha256",
)


def validate_relative_posix_path(rel_path: str) -> str:
    if not rel_path or rel_path.startswith("/") or rel_path.startswith("\\") or ":" in rel_path:
        raise SecurityViolationError(f"Absolute or drive-prefixed path rejected: {rel_path!r}")
    posix = PurePosixPath(rel_path.replace("\\", "/"))
    if ".." in posix.parts:
        raise SecurityViolationError(f"Path traversal rejected in relative path: {rel_path!r}")
    return posix.as_posix()


def verify_input_spec_portability(input_spec: InputSpec) -> None:
    for role, rel in input_spec.logical_files.items():
        if not rel or rel.startswith("/") or rel.startswith("\\") or (len(rel) > 1 and rel[1] == ":"):
            raise WorkerPackageError(
                f"InputSpec logical file for {role!r} contains machine-specific absolute path: {rel!r}"
            )
        if ".." in PurePosixPath(rel.replace("\\", "/")).parts:
            raise SecurityViolationError(f"InputSpec path traversal in {role!r}: {rel!r}")


def write_checksums_file(package_dir: Path) -> Path:
    lines: list[str] = []
    for fpath in sorted(p for p in package_dir.rglob("*") if p.is_file()):
        if fpath.name == "checksums.sha256" and fpath.parent == package_dir:
            continue
        if fpath.name.startswith("."):
            continue
        rel = fpath.relative_to(package_dir).as_posix()
        digest = sha256_file(fpath)
        lines.append(f"{digest}  {rel}")
    checksum_path = package_dir / "checksums.sha256"
    atomic_write_text(checksum_path, "\n".join(lines) + ("\n" if lines else ""))
    return checksum_path


def verify_checksums_file(package_dir: Path) -> tuple[bool, list[str]]:
    checksum_path = package_dir / "checksums.sha256"
    if not checksum_path.exists():
        raise ChecksumMismatchError(f"Missing checksums.sha256 in {package_dir}")
    bad_files: list[str] = []
    recorded_rels: set[str] = set()
    for raw_line in checksum_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("  ", maxsplit=1)
        if len(parts) != 2:
            raise ChecksumMismatchError(f"Malformed checksum line: {line!r}")
        expected_hash, rel_raw = parts
        safe_rel = validate_relative_posix_path(rel_raw)
        target = ensure_within_directory(package_dir, package_dir / safe_rel)
        recorded_rels.add(safe_rel)
        if not target.exists():
            bad_files.append(safe_rel)
            continue
        if sha256_file(target) != expected_hash:
            bad_files.append(safe_rel)

    for existing in sorted(p for p in package_dir.rglob("*") if p.is_file()):
        if existing.name == "checksums.sha256" and existing.parent == package_dir:
            continue
        if existing.name.startswith("."):
            continue
        rel_existing = existing.relative_to(package_dir).as_posix()
        if rel_existing not in recorded_rels:
            bad_files.append(rel_existing)

    if bad_files:
        raise ChecksumMismatchError(
            f"Package checksum verification failed for: {bad_files}",
            details={"corrupted_or_unlisted_files": bad_files},
        )
    return True, []


def create_package_zip(source_dir: Path, zip_path: Path) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(p for p in source_dir.rglob("*") if p.is_file()):
            rel = file_path.relative_to(source_dir).as_posix()
            zf.write(file_path, arcname=rel)
    return zip_path


def safe_extract_zip(zip_path: Path, destination_dir: Path) -> Path:
    if not zipfile.is_zipfile(zip_path):
        raise WorkerPackageError(f"Corrupted or invalid zip archive: {zip_path}")
    destination_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            safe_rel = validate_relative_posix_path(member.filename)
            is_symlink = (member.external_attr >> 16) & 0o170000 == 0o120000
            if is_symlink:
                raise SecurityViolationError(f"Symlink entry rejected in archive: {member.filename}")
            out_target = ensure_within_directory(destination_dir, destination_dir / safe_rel)
            if member.is_dir():
                out_target.mkdir(parents=True, exist_ok=True)
            else:
                out_target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, out_target.open("wb") as dst:
                    dst.write(src.read())
    return destination_dir
