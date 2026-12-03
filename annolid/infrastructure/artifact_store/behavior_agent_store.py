"""Infrastructure adapter for behavior-agent artifact persistence."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from annolid.domain.behavior_agent import (
    AnalysisRun,
    BehaviorSegment,
    Episode,
    MemoryRecord,
    SCHEMA_VERSION,
    TaskPlan,
    TrackArtifact,
)
from annolid.utils.atomic_io import atomic_write_json, atomic_write_text


class BehaviorAgentArtifactStore:
    """Writes replayable run outputs as manifest + NDJSON/Parquet artifacts."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root_dir = Path(root_dir).expanduser().resolve()

    def _resolve_run_dir(self, run_id: str) -> Path:
        raw_id = str(run_id or "")
        if (
            not raw_id
            or raw_id.strip() != raw_id
            or raw_id in {".", ".."}
            or "/" in raw_id
            or "\\" in raw_id
            or "\x00" in raw_id
            or Path(raw_id).is_absolute()
            or Path(raw_id).name != raw_id
        ):
            raise ValueError(f"Invalid analysis run_id: {run_id!r}")
        runs_root = (self._root_dir / "analysis_runs").resolve()
        run_dir = (runs_root / raw_id).resolve()
        try:
            rel = run_dir.relative_to(runs_root)
        except ValueError as exc:
            raise ValueError(f"Invalid analysis run_id: {run_id!r}") from exc
        if len(rel.parts) != 1 or rel.parts[0] != raw_id:
            raise ValueError(f"Invalid analysis run_id: {run_id!r}")
        return run_dir

    def write_run(
        self,
        *,
        analysis_run: AnalysisRun,
        episode: Episode,
        task_plan: TaskPlan,
        track_artifacts: Iterable[TrackArtifact],
        behavior_segments: Iterable[BehaviorSegment],
        memory_records: Iterable[MemoryRecord],
        metrics_rows: Iterable[dict[str, Any]] | None = None,
        analysis_code: str | None = None,
        report_text: str | None = None,
        report_html: str | None = None,
        evidence_rows: Iterable[dict[str, Any]] | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> Path:
        run_dir = self._resolve_run_dir(analysis_run.run_id)
        if run_dir.exists():
            raise FileExistsError(
                f"analysis run directory already exists (immutable): {run_dir}"
            )
        artifacts_dir = run_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=False)

        track_path = artifacts_dir / "tracks.ndjson"
        segment_path = artifacts_dir / "behaviors.ndjson"
        memory_path = artifacts_dir / "memory.ndjson"

        self._write_ndjson(track_path, (record.to_dict() for record in track_artifacts))
        self._write_ndjson(
            segment_path, (record.to_dict() for record in behavior_segments)
        )
        self._write_ndjson(memory_path, (record.to_dict() for record in memory_records))

        metrics_paths: dict[str, str | None] = {"ndjson": None, "parquet": None}
        if metrics_rows is not None:
            metrics_paths = self._write_metrics_artifact(
                artifacts_dir / "metrics", list(metrics_rows)
            )

        analysis_code_rel: str | None = None
        if analysis_code:
            code_path = artifacts_dir / "analysis.py"
            atomic_write_text(code_path, str(analysis_code), encoding="utf-8")
            analysis_code_rel = str(code_path.relative_to(run_dir))

        report_rel: str | None = None
        if report_text:
            report_path = artifacts_dir / "report.md"
            atomic_write_text(report_path, str(report_text), encoding="utf-8")
            report_rel = str(report_path.relative_to(run_dir))

        report_html_rel: str | None = None
        if report_html:
            report_html_path = artifacts_dir / "report.html"
            atomic_write_text(report_html_path, str(report_html), encoding="utf-8")
            report_html_rel = str(report_html_path.relative_to(run_dir))

        evidence_rel: str | None = None
        if evidence_rows is not None:
            evidence_path = artifacts_dir / "evidence.ndjson"
            self._write_ndjson(evidence_path, evidence_rows)
            evidence_rel = str(evidence_path.relative_to(run_dir))

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "analysis_run": asdict(analysis_run),
            "episode": asdict(episode),
            "task_plan": asdict(task_plan),
            "artifacts": {
                "tracks": str(track_path.relative_to(run_dir)),
                "segments": str(segment_path.relative_to(run_dir)),
                "memory": str(memory_path.relative_to(run_dir)),
                "metrics": dict(metrics_paths),
                "analysis_code": analysis_code_rel,
                "report": report_rel,
                "report_html": report_html_rel,
                "evidence": evidence_rel,
            },
            "provenance": dict(provenance or {}),
        }

        manifest_path = run_dir / "manifest.json"
        atomic_write_json(manifest_path, manifest, indent=2, ensure_ascii=False)
        return manifest_path

    @staticmethod
    def _write_ndjson(path: Path, records: Iterable[dict[str, Any]]) -> None:
        lines = [json.dumps(row, ensure_ascii=False) for row in records]
        content = ("\n".join(lines) + "\n") if lines else ""
        atomic_write_text(path, content, encoding="utf-8")

    @classmethod
    def _write_metrics_artifact(
        cls, base_path: Path, rows: list[dict[str, Any]]
    ) -> dict[str, str | None]:
        ndjson_path = base_path.with_suffix(".ndjson")
        cls._write_ndjson(ndjson_path, rows)

        # Parquet is optional. NDJSON remains the stable baseline contract.
        parquet_path = base_path.with_suffix(".parquet")
        try:
            import pandas as pd

            frame = pd.DataFrame(rows)
            frame.to_parquet(parquet_path, index=False)
            parquet_rel: str | None = str(parquet_path.name)
        except Exception:
            parquet_rel = None
        return {"ndjson": str(ndjson_path.name), "parquet": parquet_rel}


class BehaviorAgentStoreAdapter(BehaviorAgentArtifactStore):
    def __init__(self, root_dir: str | Path) -> None:
        super().__init__(root_dir)


__all__ = ["BehaviorAgentArtifactStore", "BehaviorAgentStoreAdapter"]
