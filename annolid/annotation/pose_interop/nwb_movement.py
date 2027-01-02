"""``movement`` (xarray/NetCDF/NPZ) and NWB (``ndx-pose`` + ``TimeIntervals``) exporters.

Bridges Annolid's canonical ``PoseDataset`` (from LabelMe, AnnotationStore, Tracking CSV,
DeepLabCut, SLEAP, or COCO) plus optional Behavior Event CSVs and hardware timestamps into:

1. Neuroinformatics Unit ``movement`` tensor layout:
   - ``position``: shape ``(time, space=2, keypoints, individuals)``
   - ``confidence``: shape ``(time, keypoints, individuals)``
   - Preserves physical units (``cm`` via planar homography or ``px_per_cm``) and exact
     per-frame timestamps (``FrameTimestamps``).
   - Writes native NetCDF (``.nc``) when ``xarray`` is installed, or a self-describing
     ``.npz`` + ``.json`` bundle in lean installations.

2. Neurodata Without Borders (NWB) + ``ndx-pose`` DANDI-ready container:
   - Builds ``Skeleton``, ``PoseEstimationSeries``, ``PoseEstimation``, and optional
     ``TimeIntervals`` ethogram tables via lazy ``pynwb`` / ``ndx_pose`` imports.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from annolid.annotation.pose_interop.model import (
    PoseDataset,
    PoseFrame,
    PoseInstance,
    PosePoint,
)
from annolid.core.media.timing import FrameTimestamps, load_frame_timestamps_csv
from annolid.postprocessing.spatial_calibration import (
    PlanarCalibration,
    resolve_planar_calibration,
)
from annolid.utils.atomic_io import atomic_write_json
from annolid.version import get_version

__all__ = [
    "MovementNWBExportError",
    "build_movement_arrays",
    "export_pose_to_movement",
    "build_nwb_pose_spec",
    "nwb_pose_spec_to_dataset",
    "export_pose_to_nwb",
    "import_pose_and_intervals_from_nwb",
]


class MovementNWBExportError(ValueError):
    """Raised when pose data cannot be exported to movement or NWB format."""


def _make_unique_hdf5_name(raw: Any, fallback: str, used: set[str]) -> str:
    base = str(raw or "").replace("/", "_").replace("\\", "_").strip() or fallback
    cand = base
    idx = 2
    while cand in used:
        cand = f"{base}_{idx}"
        idx += 1
    used.add(cand)
    return cand


def _resolve_canonical_axes(
    dataset: PoseDataset,
) -> Tuple[List[int], List[str], List[str]]:
    if not dataset.frames:
        raise MovementNWBExportError("PoseDataset contains no frames to export.")

    used_vids = sorted({int(f.video_index) for f in dataset.frames})
    if len(used_vids) > 1:
        raise MovementNWBExportError(
            "Cannot export a multi-video PoseDataset to a single movement/NWB time axis "
            f"(found video indices {used_vids}). Filter to a single video_index first."
        )

    frame_indices = sorted({int(f.frame_index) for f in dataset.frames})
    keypoints = dataset.resolved_keypoints()
    individuals = dataset.resolved_instances()
    if not keypoints or not individuals:
        raise MovementNWBExportError(
            "PoseDataset must contain at least one keypoint and one individual."
        )
    return frame_indices, keypoints, individuals


def build_movement_arrays(
    dataset: PoseDataset,
    *,
    fps: float = 30.0,
    px_per_cm: Optional[float] = None,
    calibration: PlanarCalibration | Path | str | Mapping[str, Any] | None = None,
    timestamps: FrameTimestamps | Path | str | None = None,
    fill_missing_frames: bool = False,
) -> Dict[str, Any]:
    """Convert a ``PoseDataset`` into the canonical ``movement`` tensor dictionary."""
    frame_indices, keypoints, individuals = _resolve_canonical_axes(dataset)
    if fill_missing_frames and frame_indices:
        frame_indices = list(range(frame_indices[0], frame_indices[-1] + 1))

    ts_obj: Optional[FrameTimestamps] = None
    if isinstance(timestamps, FrameTimestamps):
        ts_obj = timestamps
    elif timestamps is not None and str(timestamps).strip() != "":
        ts_obj = load_frame_timestamps_csv(timestamps)

    eff_fps = (
        float(fps)
        if (fps and float(fps) > 0)
        else (ts_obj.effective_fps() if ts_obj is not None else 30.0)
    )
    frame_arr = np.asarray(frame_indices, dtype=np.int64)
    if ts_obj is not None:
        time_s = ts_obj.time_for_frames(frame_arr, fallback_fps=eff_fps)
        time_unit = "seconds"
    else:
        time_s = frame_arr.astype(np.float64) / eff_fps
        time_unit = "seconds"

    plan_cal = resolve_planar_calibration(calibration=calibration, px_per_cm=px_per_cm)
    unit = plan_cal.unit if plan_cal is not None else "px"

    n_t = len(frame_indices)
    n_k = len(keypoints)
    n_i = len(individuals)
    f_to_pos = {f: idx for idx, f in enumerate(frame_indices)}
    k_to_pos = {k: idx for idx, k in enumerate(keypoints)}
    i_to_pos = {ind: idx for idx, ind in enumerate(individuals)}

    pos = np.full((n_t, 2, n_k, n_i), np.nan, dtype=np.float64)
    conf = np.full((n_t, n_k, n_i), np.nan, dtype=np.float64)
    _, slot_map = dataset.resolve_instance_slots()

    for pf in dataset.frames:
        t_idx = f_to_pos.get(int(pf.frame_index))
        if t_idx is None:
            continue
        for inst in pf.instances:
            slot_name = slot_map.get(id(inst), inst.instance_name)
            i_idx = i_to_pos.get(slot_name)
            if i_idx is None:
                continue
            for kp_name, pt in inst.keypoints.items():
                k_idx = k_to_pos.get(kp_name)
                if k_idx is None or not pt.is_valid:
                    continue
                pos[t_idx, 0, k_idx, i_idx] = float(pt.x)
                pos[t_idx, 1, k_idx, i_idx] = float(pt.y)
                sc = (
                    float(pt.score)
                    if pt.score is not None and math.isfinite(float(pt.score))
                    else 1.0
                )
                conf[t_idx, k_idx, i_idx] = sc

    if plan_cal is not None:
        xs_view = pos[:, 0, :, :]
        ys_view = pos[:, 1, :, :]
        finite_xy = np.isfinite(xs_view) & np.isfinite(ys_view)
        if np.any(finite_xy):
            wx, wy = plan_cal.project_points(xs_view[finite_xy], ys_view[finite_xy])
            xs_view[finite_xy] = np.asarray(wx, dtype=np.float64)
            ys_view[finite_xy] = np.asarray(wy, dtype=np.float64)

    return {
        "position": pos,
        "confidence": conf,
        "coords": {
            "time": time_s,
            "frame_index": frame_arr,
            "space": ["x", "y"],
            "keypoints": keypoints,
            "individuals": individuals,
        },
        "edges": [[str(a), str(b)] for a, b in dataset.edges],
        "attrs": {
            "source_software": "Annolid",
            "annolid_version": str(get_version() or "0.0.0"),
            "ds_type": "poses",
            "fps": round(float(eff_fps), 6),
            "time_unit": time_unit,
            "space_unit": unit,
            "calibrated": plan_cal is not None,
        },
    }


def export_pose_to_movement(
    dataset: PoseDataset,
    output_path: Path | str,
    *,
    fps: float = 30.0,
    px_per_cm: Optional[float] = None,
    calibration: PlanarCalibration | Path | str | Mapping[str, Any] | None = None,
    timestamps: FrameTimestamps | Path | str | None = None,
    fill_missing_frames: bool = False,
) -> Dict[str, Any]:
    """Export pose dataset to ``movement`` NetCDF (``.nc`` via xarray) or lean ``.npz`` + ``.json``."""
    dst = Path(output_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    bundle = build_movement_arrays(
        dataset,
        fps=fps,
        px_per_cm=px_per_cm,
        calibration=calibration,
        timestamps=timestamps,
        fill_missing_frames=fill_missing_frames,
    )

    if dst.suffix.lower() == ".nc":
        try:
            import xarray as xr
        except ImportError as exc:
            raise ImportError(
                "Writing NetCDF (.nc) requires 'xarray' (and 'netCDF4' or 'scipy'/'h5netcdf'). "
                "Install with `pip install xarray h5netcdf`, or export with a '.npz' suffix for zero-extra lean output."
            ) from exc
        ds = xr.Dataset(
            data_vars={
                "position": (
                    ("time", "space", "keypoints", "individuals"),
                    bundle["position"],
                ),
                "confidence": (
                    ("time", "keypoints", "individuals"),
                    bundle["confidence"],
                ),
            },
            coords={
                "time": bundle["coords"]["time"],
                "space": bundle["coords"]["space"],
                "keypoints": bundle["coords"]["keypoints"],
                "individuals": bundle["coords"]["individuals"],
            },
            attrs=bundle["attrs"],
        )
        fd, tmp_raw = tempfile.mkstemp(
            prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent)
        )
        os.close(fd)
        tmp_path = Path(tmp_raw)
        try:
            ds.to_netcdf(str(tmp_path))
            os.replace(tmp_path, dst)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return {
            "format": "movement_netcdf",
            "output_path": str(dst),
            "shape": list(bundle["position"].shape),
            "attrs": bundle["attrs"],
        }

    # Lean zero-extra .npz + .json sidecar schema
    npz_path = dst if dst.suffix.lower() == ".npz" else dst.with_suffix(".npz")
    meta_path = npz_path.with_suffix(".json")
    fd, tmp_raw = tempfile.mkstemp(
        prefix=f".{npz_path.name}.", suffix=".tmp", dir=str(npz_path.parent)
    )
    tmp_path = Path(tmp_raw)
    try:
        with os.fdopen(fd, "wb") as fh:
            np.savez_compressed(
                fh,
                position=bundle["position"],
                confidence=bundle["confidence"],
                time=bundle["coords"]["time"],
                frame_index=bundle["coords"]["frame_index"],
            )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, npz_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    meta_payload = {
        "schema": "annolid_movement_bundle/v1",
        "npz_path": str(npz_path.name),
        "dims": {
            "position": ["time", "space", "keypoints", "individuals"],
            "confidence": ["time", "keypoints", "individuals"],
        },
        "coords": {
            "space": bundle["coords"]["space"],
            "keypoints": bundle["coords"]["keypoints"],
            "individuals": bundle["coords"]["individuals"],
        },
        "edges": bundle["edges"],
        "attrs": bundle["attrs"],
    }
    atomic_write_json(meta_path, meta_payload)
    return {
        "format": "movement_npz",
        "output_path": str(npz_path),
        "metadata_path": str(meta_path),
        "shape": list(bundle["position"].shape),
        "attrs": bundle["attrs"],
    }


def build_nwb_pose_spec(
    dataset: PoseDataset,
    *,
    session_description: str = "Annolid behavioral tracking session",
    identifier: Optional[str] = None,
    fps: float = 30.0,
    px_per_cm: Optional[float] = None,
    calibration: PlanarCalibration | Path | str | Mapping[str, Any] | None = None,
    timestamps: FrameTimestamps | Path | str | None = None,
    behavior_events_csv: Optional[Path | str] = None,
    external_streams: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Build a pure-Python/NumPy NWB + ``ndx-pose`` specification ready for PyNWB serialization."""
    bundle = build_movement_arrays(
        dataset,
        fps=fps,
        px_per_cm=px_per_cm,
        calibration=calibration,
        timestamps=timestamps,
    )
    keypoints: List[str] = bundle["coords"]["keypoints"]
    individuals: List[str] = bundle["coords"]["individuals"]
    kp_to_idx = {k: idx for idx, k in enumerate(keypoints)}
    edge_indices = [
        [kp_to_idx[a], kp_to_idx[b]]
        for a, b in dataset.edges
        if a in kp_to_idx and b in kp_to_idx
    ]

    behavior_intervals: List[Dict[str, Any]] = []
    if behavior_events_csv is not None and str(behavior_events_csv).strip() != "":
        from annolid.behavior.time_budget import (
            _read_event_rows,
            extract_behavior_intervals,
        )

        rows = _read_event_rows(Path(behavior_events_csv).expanduser().resolve())
        intervals, _ = extract_behavior_intervals(rows)
        for iv in intervals:
            behavior_intervals.append(
                {
                    "start_time": float(iv.start),
                    "stop_time": float(iv.end),
                    "subject": str(iv.subject),
                    "behavior": str(iv.behavior),
                }
            )

    ext_series_specs: List[Dict[str, Any]] = []
    for idx, st in enumerate(external_streams or ()):
        if hasattr(st, "times_raw") and hasattr(st, "values") and hasattr(st, "spec"):
            eff_t = np.asarray(st.times_raw, dtype=np.float64) + float(
                getattr(st.spec, "time_offset_s", 0.0) or 0.0
            )
            ext_series_specs.append(
                {
                    "name": str(
                        getattr(st.spec, "title", "") or f"external_stream_{idx + 1}"
                    ),
                    "unit": str(getattr(st.spec, "unit", "") or "a.u."),
                    "timestamps_s": eff_t.tolist(),
                    "values": np.asarray(st.values, dtype=np.float64).tolist(),
                }
            )
        elif isinstance(st, Mapping):
            t_arr = np.asarray(st.get("timestamps_s", ()), dtype=np.float64)
            v_arr = np.asarray(st.get("values", ()), dtype=np.float64)
            if t_arr.size > 0 and t_arr.size == v_arr.size:
                ext_series_specs.append(
                    {
                        "name": str(st.get("name") or f"external_stream_{idx + 1}"),
                        "unit": str(st.get("unit") or "a.u."),
                        "timestamps_s": t_arr.tolist(),
                        "values": v_arr.tolist(),
                    }
                )

    return {
        "schema": "annolid_nwb_ndx_pose_spec/v1",
        "session_description": str(session_description),
        "identifier": str(
            identifier
            or f"annolid_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
        ),
        "skeleton": {
            "name": "annolid_skeleton",
            "nodes": keypoints,
            "edges": edge_indices,
        },
        "individuals": individuals,
        "frames": [int(f) for f in bundle["coords"]["frame_index"].tolist()],
        "time_s": bundle["coords"]["time"],
        "position": bundle["position"],
        "confidence": bundle["confidence"],
        "space_unit": bundle["attrs"]["space_unit"],
        "fps": bundle["attrs"]["fps"],
        "source_software": "Annolid",
        "source_software_version": bundle["attrs"]["annolid_version"],
        "behavior_intervals": behavior_intervals,
        "external_timeseries": ext_series_specs,
    }


def export_pose_to_nwb(
    dataset: PoseDataset,
    output_path: Path | str,
    *,
    session_description: str = "Annolid behavioral tracking session",
    identifier: Optional[str] = None,
    fps: float = 30.0,
    px_per_cm: Optional[float] = None,
    calibration: PlanarCalibration | Path | str | Mapping[str, Any] | None = None,
    timestamps: FrameTimestamps | Path | str | None = None,
    behavior_events_csv: Optional[Path | str] = None,
    external_streams: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """Write a DANDI-compatible NWB file containing ``ndx-pose`` and optional ``TimeIntervals`` / ``TimeSeries``."""
    spec = build_nwb_pose_spec(
        dataset,
        session_description=session_description,
        identifier=identifier,
        fps=fps,
        px_per_cm=px_per_cm,
        calibration=calibration,
        timestamps=timestamps,
        behavior_events_csv=behavior_events_csv,
        external_streams=external_streams,
    )
    try:
        import ndx_pose
        from pynwb import NWBFile, NWBHDF5IO, TimeSeries
        from pynwb.epoch import TimeIntervals

        PoseEstimation = ndx_pose.PoseEstimation
        PoseEstimationSeries = ndx_pose.PoseEstimationSeries
        Skeleton = ndx_pose.Skeleton
        Skeletons = getattr(ndx_pose, "Skeletons", None)
    except ImportError as exc:
        raise ImportError(
            "Writing .nwb files requires optional packages 'pynwb' and 'ndx-pose'. "
            "Install them with: pip install pynwb ndx-pose"
        ) from exc

    dst = Path(output_path).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    nwbfile = NWBFile(
        session_description=spec["session_description"],
        identifier=spec["identifier"],
        session_start_time=datetime.now(timezone.utc),
    )
    beh_mod = nwbfile.create_processing_module(
        name="behavior",
        description="Behavioral pose estimation and ethogram exported from Annolid",
    )

    nodes: List[str] = spec["skeleton"]["nodes"]
    edge_dtype = np.uint16 if len(nodes) > 255 else np.uint8
    edges_arr = (
        np.asarray(spec["skeleton"]["edges"], dtype=edge_dtype)
        if spec["skeleton"]["edges"]
        else np.zeros((0, 2), dtype=edge_dtype)
    )
    time_s = np.asarray(spec["time_s"], dtype=np.float64)
    pos = np.asarray(spec["position"], dtype=np.float64)
    conf = np.asarray(spec["confidence"], dtype=np.float64)

    used_mod_names: set[str] = set()
    used_ind_names: set[str] = set()
    created_skeletons: List[Any] = []
    for ind_idx, ind_name in enumerate(spec["individuals"]):
        safe_ind_name = _make_unique_hdf5_name(
            ind_name, f"ind_{ind_idx}", used_ind_names
        )
        used_node_names: set[str] = set()
        safe_nodes = [
            _make_unique_hdf5_name(n, f"kp_{i}", used_node_names)
            for i, n in enumerate(nodes)
        ]
        skel = Skeleton(
            name=f"{safe_ind_name}_skeleton",
            nodes=safe_nodes,
            edges=edges_arr,
        )
        created_skeletons.append(skel)
        series_list = []
        for kp_idx, kp_name in enumerate(safe_nodes):
            xy = np.column_stack(
                [pos[:, 0, kp_idx, ind_idx], pos[:, 1, kp_idx, ind_idx]]
            )
            sc = conf[:, kp_idx, ind_idx]
            series_list.append(
                PoseEstimationSeries(
                    name=kp_name,
                    description=f"2D coordinates of {kp_name} for {safe_ind_name}",
                    data=xy,
                    unit=spec["space_unit"],
                    reference_frame="arena_plane",
                    timestamps=time_s,
                    confidence=sc,
                    confidence_definition="Annolid tracker/detector confidence",
                )
            )
        pe_name = _make_unique_hdf5_name(
            f"PoseEstimation_{safe_ind_name}",
            f"PoseEstimation_ind_{ind_idx}",
            used_mod_names,
        )
        pe = PoseEstimation(
            name=pe_name,
            pose_estimation_series=series_list,
            skeleton=skel,
            description=f"Annolid pose tracks for {safe_ind_name}",
            source_software="Annolid",
            source_software_version=spec["source_software_version"],
        )
        beh_mod.add(pe)

    if Skeletons is not None and created_skeletons:
        skel_container_name = _make_unique_hdf5_name(
            "Skeletons", "Skeletons", used_mod_names
        )
        beh_mod.add(Skeletons(name=skel_container_name, skeletons=created_skeletons))

    if spec["behavior_intervals"]:
        ethogram_name = _make_unique_hdf5_name(
            "behavior_ethogram", "behavior_ethogram", used_mod_names
        )
        ti = TimeIntervals(
            name=ethogram_name,
            description="Behavior bouts exported from Annolid",
        )
        ti.add_column(name="subject", description="Tracked animal subject")
        ti.add_column(name="behavior", description="Scored behavior label")
        for row in spec["behavior_intervals"]:
            ti.add_row(
                start_time=float(row["start_time"]),
                stop_time=float(row["stop_time"]),
                subject=str(row["subject"]),
                behavior=str(row["behavior"]),
            )
        beh_mod.add(ti)

    for ts_idx, ts_spec in enumerate(spec.get("external_timeseries") or ()):
        ts_name = _make_unique_hdf5_name(
            ts_spec.get("name"), f"external_stream_{ts_idx + 1}", used_mod_names
        )
        beh_mod.add(
            TimeSeries(
                name=ts_name,
                data=np.asarray(ts_spec["values"], dtype=np.float64),
                unit=str(ts_spec.get("unit") or "a.u."),
                timestamps=np.asarray(ts_spec["timestamps_s"], dtype=np.float64),
                description="Aligned external physiological/hardware stream exported from Annolid",
            )
        )

    fd, tmp_raw = tempfile.mkstemp(
        prefix=f".{dst.name}.", suffix=".tmp.nwb", dir=str(dst.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_raw)
    try:
        with NWBHDF5IO(str(tmp_path), "w") as io_fh:
            io_fh.write(nwbfile)
        os.replace(tmp_path, dst)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "format": "nwb_ndx_pose",
        "output_path": str(dst),
        "individuals": spec["individuals"],
        "keypoints": nodes,
        "behavior_interval_count": len(spec["behavior_intervals"]),
        "external_timeseries_count": len(spec.get("external_timeseries") or ()),
    }


def nwb_pose_spec_to_dataset(
    spec: Mapping[str, Any],
) -> Tuple[PoseDataset, List[Dict[str, Any]]]:
    """Reconstruct a canonical ``PoseDataset`` and behavior interval list from an NWB pose spec."""
    skel = spec.get("skeleton") or {}
    raw_nodes = skel.get("nodes")
    nodes = [str(n) for n in (raw_nodes if raw_nodes is not None else ())]
    raw_edges = skel.get("edges")
    edges: List[Tuple[str, str]] = []
    if raw_edges is not None:
        for pair in raw_edges:
            if len(pair) >= 2:
                i, j = int(pair[0]), int(pair[1])
                if 0 <= i < len(nodes) and 0 <= j < len(nodes):
                    edges.append((nodes[i], nodes[j]))

    raw_inds = spec.get("individuals")
    individuals = [str(ind) for ind in (raw_inds if raw_inds is not None else ())]
    pos = np.asarray(spec.get("position"), dtype=np.float64)
    conf = np.asarray(spec.get("confidence"), dtype=np.float64)
    raw_frames = spec.get("frames")
    n_t = int(pos.shape[0]) if pos.ndim == 4 else 0
    frame_indices = (
        [int(f) for f in np.asarray(raw_frames).ravel().tolist()]
        if raw_frames is not None and len(raw_frames) == n_t
        else list(range(n_t))
    )

    frames_out: List[PoseFrame] = []
    for t_idx in range(n_t):
        insts: List[PoseInstance] = []
        for ind_idx, ind_name in enumerate(individuals):
            kps: Dict[str, PosePoint] = {}
            for kp_idx, kp_name in enumerate(nodes):
                x = float(pos[t_idx, 0, kp_idx, ind_idx])
                y = float(pos[t_idx, 1, kp_idx, ind_idx])
                if not (math.isfinite(x) and math.isfinite(y)):
                    continue
                sc_val = (
                    float(conf[t_idx, kp_idx, ind_idx])
                    if conf.ndim == 3
                    and math.isfinite(float(conf[t_idx, kp_idx, ind_idx]))
                    else None
                )
                kps[kp_name] = PosePoint(x=x, y=y, score=sc_val)
            if kps:
                insts.append(
                    PoseInstance(
                        instance_name=ind_name,
                        keypoints=kps,
                        track_id=ind_idx,
                    )
                )
        frames_out.append(PoseFrame(frame_index=frame_indices[t_idx], instances=insts))

    raw_time_s = spec.get("time_s")
    time_s_list = (
        [float(t) for t in np.asarray(raw_time_s, dtype=np.float64).ravel().tolist()]
        if raw_time_s is not None
        else []
    )
    ds = PoseDataset(
        frames=frames_out,
        keypoints=nodes,
        edges=edges,
        instances=individuals,
        scorer=str(spec.get("source_software") or "nwb"),
        multi_animal=len(individuals) > 1,
        source_format="nwb_ndx_pose",
        metadata={
            "identifier": spec.get("identifier"),
            "session_description": spec.get("session_description"),
            "space_unit": spec.get("space_unit"),
            "time_s": time_s_list,
        },
    )
    intervals = [dict(row) for row in (spec.get("behavior_intervals") or ())]
    return ds, intervals


def import_pose_and_intervals_from_nwb(
    nwb_path: Path | str,
    *,
    processing_module: str = "behavior",
) -> Tuple[PoseDataset, List[Dict[str, Any]]]:
    """Import ``ndx-pose`` ``PoseEstimation`` and ``TimeIntervals`` from a ``.nwb`` file."""
    src = Path(nwb_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"NWB file not found: {src}")
    try:
        from pynwb import NWBHDF5IO
    except ImportError as exc:
        raise ImportError(
            "Reading .nwb files requires optional package 'pynwb' (and 'ndx-pose' for pose schemas). "
            "Install them with: pip install pynwb ndx-pose"
        ) from exc

    with NWBHDF5IO(str(src), "r", load_namespaces=True) as io_fh:
        nwbfile = io_fh.read()
        mod = (
            nwbfile.processing.get(processing_module)
            if hasattr(nwbfile, "processing")
            else None
        )
        if mod is None:
            raise MovementNWBExportError(
                f"Processing module '{processing_module}' not found in {src}."
            )

        def _decode_name(raw: Any) -> str:
            if isinstance(raw, (bytes, bytearray, np.bytes_)):
                return bytes(raw).decode("utf-8", errors="replace")
            return str(raw)

        def _clean_text_cell(val: Any, default: str) -> str:
            if val is None:
                return default
            if isinstance(val, (float, np.floating)) and not math.isfinite(float(val)):
                return default
            text = _decode_name(val).strip()
            if not text or text.lower() in {"nan", "none", "<na>"}:
                return default
            return text

        individuals: List[str] = []
        nodes: List[str] = []
        edges_list: List[List[int]] = []
        per_ind_series: List[
            Dict[str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]
        ] = []
        space_unit = "pixels"
        intervals_out: List[Dict[str, Any]] = []

        for obj_name, obj in mod.data_interfaces.items():
            cls_name = type(obj).__name__
            if cls_name == "PoseEstimation":
                decoded_obj_name = _decode_name(obj_name)
                ind_name = (
                    decoded_obj_name.removeprefix("PoseEstimation_") or decoded_obj_name
                )
                individuals.append(ind_name)
                series_map: Dict[
                    str, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]
                ] = {}
                if hasattr(obj, "skeleton") and obj.skeleton is not None:
                    skel_nodes = [_decode_name(n) for n in obj.skeleton.nodes[:]]
                    if not nodes:
                        nodes = skel_nodes
                        if getattr(obj.skeleton, "edges", None) is not None:
                            edges_list = [
                                [int(e[0]), int(e[1])] for e in obj.skeleton.edges[:]
                            ]
                for s_name, series in obj.pose_estimation_series.items():
                    kp_key = _decode_name(s_name)
                    data = np.asarray(series.data[:], dtype=np.float64)
                    if data.ndim != 2 or data.shape[1] < 2:
                        continue
                    conf_raw = (
                        np.asarray(series.confidence[:], dtype=np.float64).ravel()
                        if getattr(series, "confidence", None) is not None
                        else np.full(data.shape[0], np.nan, dtype=np.float64)
                    )
                    series_ts: Optional[np.ndarray] = None
                    if getattr(series, "timestamps", None) is not None:
                        series_ts = np.asarray(
                            series.timestamps[:], dtype=np.float64
                        ).ravel()
                    elif (
                        getattr(series, "rate", None) is not None
                        and float(series.rate) > 0.0
                    ):
                        t0 = float(getattr(series, "starting_time", 0.0) or 0.0)
                        rate = float(series.rate)
                        series_ts = (
                            t0 + np.arange(data.shape[0], dtype=np.float64) / rate
                        )
                    if getattr(series, "unit", None):
                        space_unit = _decode_name(series.unit)
                    if kp_key not in nodes:
                        nodes.append(kp_key)
                    series_map[kp_key] = (data, conf_raw, series_ts)
                per_ind_series.append(series_map)
            elif cls_name == "TimeIntervals":
                df_ti = obj.to_dataframe()
                if df_ti is None or df_ti.empty:
                    continue
                for _, row in df_ti.iterrows():
                    raw_start = row.get("start_time", 0.0)
                    raw_stop = row.get("stop_time", 0.0)
                    try:
                        start_f = float(raw_start)
                        stop_f = float(raw_stop)
                    except (TypeError, ValueError):
                        continue
                    if not (math.isfinite(start_f) and math.isfinite(stop_f)):
                        continue
                    raw_beh = row.get("behavior")
                    if raw_beh is None or (
                        isinstance(raw_beh, (float, np.floating))
                        and not math.isfinite(float(raw_beh))
                    ):
                        raw_beh = row.get("label")
                    intervals_out.append(
                        {
                            "start_time": start_f,
                            "stop_time": stop_f,
                            "subject": _clean_text_cell(
                                row.get("subject"), "Subject 1"
                            ),
                            "behavior": _clean_text_cell(raw_beh, "event"),
                        }
                    )

        # Build a unified time axis across all individuals/series using tolerance
        # clustering (1e-6 s) so starting_time+rate and explicit timestamps align
        # without float rounding-boundary splits.
        ts_merge_tol = 1e-6
        all_ts_arrays: List[np.ndarray] = []
        max_len = 0
        for smap in per_ind_series:
            for xy, _sc, s_ts in smap.values():
                max_len = max(max_len, int(xy.shape[0]))
                if s_ts is not None and s_ts.size > 0:
                    all_ts_arrays.append(s_ts)

        unified_ts: Optional[np.ndarray] = None
        same_ts = False
        if all_ts_arrays:
            first_ts = all_ts_arrays[0]
            same_ts = all(
                arr.shape == first_ts.shape
                and np.allclose(
                    arr, first_ts, rtol=0.0, atol=ts_merge_tol, equal_nan=True
                )
                for arr in all_ts_arrays[1:]
            )
            if same_ts:
                unified_ts = first_ts
            else:
                finite_ts = [arr[np.isfinite(arr)] for arr in all_ts_arrays]
                concat = (
                    np.concatenate(finite_ts)
                    if finite_ts
                    else np.array([], dtype=np.float64)
                )
                if concat.size > 0:
                    sorted_ts = np.sort(concat)
                    keep = np.ones(sorted_ts.size, dtype=bool)
                    if sorted_ts.size > 1:
                        keep[1:] = np.diff(sorted_ts) > ts_merge_tol
                    unified_ts = sorted_ts[keep]

        n_t = int(unified_ts.size) if unified_ts is not None else max_len
        pos = np.full((n_t, 2, len(nodes), len(individuals)), np.nan, dtype=np.float64)
        conf = np.full((n_t, len(nodes), len(individuals)), np.nan, dtype=np.float64)
        for ind_i, smap in enumerate(per_ind_series):
            for kp_i, kp_name in enumerate(nodes):
                if kp_name not in smap:
                    continue
                xy, sc, s_ts = smap[kp_name]
                if (
                    not same_ts
                    and unified_ts is not None
                    and unified_ts.size > 0
                    and s_ts is not None
                ):
                    m = min(int(xy.shape[0]), int(s_ts.size))
                    if m > 0:
                        sub_ts = s_ts[:m]
                        src_indices = np.nonzero(np.isfinite(sub_ts))[0]
                        if src_indices.size > 0:
                            vals = sub_ts[src_indices]
                            right_idx = np.searchsorted(unified_ts, vals, side="left")
                            right_clipped = np.minimum(right_idx, unified_ts.size - 1)
                            left_clipped = np.maximum(right_idx - 1, 0)
                            d_right = np.abs(unified_ts[right_clipped] - vals)
                            d_left = np.abs(unified_ts[left_clipped] - vals)
                            use_left = d_left < d_right
                            dst_indices = np.where(
                                use_left, left_clipped, right_clipped
                            )
                            best_dist = np.where(use_left, d_left, d_right)
                            ok = best_dist <= ts_merge_tol
                            if np.any(ok):
                                s_ok = src_indices[ok]
                                d_ok = dst_indices[ok]
                                pos[d_ok, 0, kp_i, ind_i] = xy[s_ok, 0]
                                pos[d_ok, 1, kp_i, ind_i] = xy[s_ok, 1]
                                if sc.shape[0] > 0:
                                    sc_ok = s_ok < sc.shape[0]
                                    if np.any(sc_ok):
                                        conf[d_ok[sc_ok], kp_i, ind_i] = sc[s_ok[sc_ok]]
                else:
                    m = min(n_t, int(xy.shape[0]))
                    pos[:m, 0, kp_i, ind_i] = xy[:m, 0]
                    pos[:m, 1, kp_i, ind_i] = xy[:m, 1]
                    mc = min(m, int(sc.shape[0]))
                    conf[:mc, kp_i, ind_i] = sc[:mc]

        spec = {
            "identifier": getattr(nwbfile, "identifier", src.stem),
            "session_description": getattr(nwbfile, "session_description", ""),
            "source_software": "nwb",
            "space_unit": space_unit,
            "skeleton": {"nodes": nodes, "edges": edges_list},
            "individuals": individuals,
            "frames": list(range(n_t)),
            "time_s": unified_ts.tolist()
            if unified_ts is not None
            else list(range(n_t)),
            "position": pos,
            "confidence": conf,
            "behavior_intervals": intervals_out,
        }
        return nwb_pose_spec_to_dataset(spec)
