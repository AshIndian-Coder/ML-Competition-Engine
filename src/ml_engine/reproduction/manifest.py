from __future__ import annotations

from ml_engine.core.contracts import (
    ChampionManifest,
    ReproductionManifest,
    RunManifest,
    generate_id,
)


def build_reproduction_manifest(
    run_manifest: RunManifest,
    champion: ChampionManifest,
    included_files: dict[str, str],
    submission_id: str | None = None,
    expected_submission_sha256: str | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-5,
    bundle_id: str | None = None,
) -> ReproductionManifest:
    return ReproductionManifest(
        bundle_id=bundle_id or generate_id("REPRO"),
        run_id=run_manifest.run_id,
        source_type=champion.source_type,
        source_id=champion.source_id,
        submission_id=submission_id,
        competition_id=run_manifest.competition_id,
        code_version=run_manifest.code_version,
        dependency_lock_hash=run_manifest.dependency_lock_hash,
        dataset_hash=run_manifest.dataset_hash or "",
        split_hash=run_manifest.split_hash or "",
        expected_metric=champion.selected_metric,
        expected_score=champion.selected_score,
        expected_submission_sha256=expected_submission_sha256,
        included_files=included_files,
        rtol=rtol,
        atol=atol,
    )
