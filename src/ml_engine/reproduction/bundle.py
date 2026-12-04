from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import ml_engine
from ml_engine.core.contracts import (
    BlendConfig,
    ReproductionManifest,
    SubmissionManifest,
    generate_id,
    sha256_bytes,
    sha256_file,
)
from ml_engine.core.enums import ChampionSourceType
from ml_engine.core.exceptions import SecurityViolationError
from ml_engine.reproduction.manifest import build_reproduction_manifest
from ml_engine.tracking.artifact_store import ArtifactStore

FORBIDDEN_SECRET_PATTERNS = (".env", "credentials", "kaggle.json", "secret", "id_rsa")


def _assert_not_secret(arcname: str) -> None:
    lowered = arcname.lower()
    for pat in FORBIDDEN_SECRET_PATTERNS:
        if pat in lowered:
            raise SecurityViolationError(f"Refusing to package sensitive file {arcname!r}")


def _collect_directory_files(base_run_dir: Path, target_dir: Path) -> list[tuple[str, Path]]:
    pairs: list[tuple[str, Path]] = []
    if not target_dir.exists():
        return pairs
    for fpath in sorted(p for p in target_dir.rglob("*") if p.is_file()):
        if fpath.name.startswith("."):
            continue
        arc = f"run/{fpath.relative_to(base_run_dir).as_posix()}"
        _assert_not_secret(arc)
        pairs.append((arc, fpath))
    return pairs


def create_reproduction_bundle(
    artifact_store: ArtifactStore,
    run_id: str,
    submission_id: str | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    root_dir: Path | None = None,
    bundle_id: str | None = None,
) -> tuple[str, Path, ReproductionManifest]:
    run_dir = artifact_store.run_dir(run_id)
    run_manifest = artifact_store.load_run_manifest(run_id)
    champion = artifact_store.load_champion(run_id)
    resolved_bundle_id = bundle_id or generate_id("REPRO")

    files_to_pack: list[tuple[str, Path]] = [
        ("run/run_manifest.json", artifact_store.run_manifest_path(run_id)),
        ("run/data/dataset_manifest.json", artifact_store.dataset_manifest_path(run_id)),
        ("run/splits/split_manifest.json", artifact_store.split_manifest_path(run_id)),
        ("run/splits/fold_assignments.parquet", artifact_store.fold_assignments_path(run_id)),
        ("run/champion/champion_manifest.json", artifact_store.champion_manifest_path(run_id)),
    ]
    files_to_pack.extend(_collect_directory_files(run_dir, artifact_store.custom_splits_dir(run_id)))

    if champion.source_type == ChampionSourceType.EXPERIMENT:
        exp_dir = artifact_store.experiment_dir(run_id, champion.source_id)
        files_to_pack.extend(_collect_directory_files(run_dir, exp_dir))
    else:
        ens_dir = artifact_store.ensemble_dir(run_id, champion.source_id)
        files_to_pack.extend(_collect_directory_files(run_dir, ens_dir))
        blend_cfg = BlendConfig.model_validate(
            json.loads((ens_dir / "blend_config.json").read_text(encoding="utf-8"))
        )
        for exp_id in blend_cfg.included_models:
            exp_dir = artifact_store.experiment_dir(run_id, exp_id)
            files_to_pack.extend(_collect_directory_files(run_dir, exp_dir))

    expected_sub_sha: str | None = None
    if submission_id is not None:
        sdir = artifact_store.submission_dir(run_id, submission_id)
        sub_m = SubmissionManifest.model_validate(
            json.loads((sdir / "submission_manifest.json").read_text(encoding="utf-8"))
        )
        expected_sub_sha = sub_m.file_sha256
        files_to_pack.extend(_collect_directory_files(run_dir, sdir))

    if root_dir is not None:
        for lock_candidate in ("pyproject.toml", "uv.lock"):
            lpath = root_dir / lock_candidate
            if lpath.exists():
                files_to_pack.append((f"environment/{lock_candidate}", lpath))

    included_hashes: dict[str, str] = {}
    seen_arcs: set[str] = set()
    deduped_files: list[tuple[str, Path]] = []
    for arc, fpath in files_to_pack:
        if arc in seen_arcs or not fpath.exists():
            continue
        seen_arcs.add(arc)
        _assert_not_secret(arc)
        included_hashes[arc] = sha256_file(fpath)
        deduped_files.append((arc, fpath))

    pkg_root = Path(ml_engine.__file__).resolve().parent
    src_buf = io.BytesIO()
    with zipfile.ZipFile(src_buf, "w", compression=zipfile.ZIP_DEFLATED) as src_zf:
        for py_file in sorted(pkg_root.rglob("*.py")):
            rel = (Path("ml_engine") / py_file.relative_to(pkg_root)).as_posix()
            src_zf.write(py_file, arcname=rel)
    src_bytes = src_buf.getvalue()
    included_hashes["source/ml_engine_src.zip"] = sha256_bytes(src_bytes)

    manifest = build_reproduction_manifest(
        run_manifest=run_manifest,
        champion=champion,
        included_files=included_hashes,
        submission_id=submission_id,
        expected_submission_sha256=expected_sub_sha,
        rtol=rtol,
        atol=atol,
        bundle_id=resolved_bundle_id,
    )

    bundle_buf = io.BytesIO()
    with zipfile.ZipFile(bundle_buf, "w", compression=zipfile.ZIP_DEFLATED) as bzf:
        for arc, fpath in deduped_files:
            bzf.write(fpath, arcname=arc)
        bzf.writestr("source/ml_engine_src.zip", src_bytes)
        bzf.writestr(
            "reproduction_manifest.json",
            json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        )

    bdir = artifact_store.save_reproduction_record(
        run_id=run_id,
        bundle_id=resolved_bundle_id,
        manifest=manifest,
        bundle_bytes=bundle_buf.getvalue(),
    )
    return resolved_bundle_id, bdir, manifest
