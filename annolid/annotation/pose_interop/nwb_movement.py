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
from pathlib import Path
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


def _resolve_canonical_axes(
    dataset: PoseDataset,
) -> Tuple[List[int], List[str], List[str]]:
    if not dataset.frames:
        raise MovementNWBExportError("PoseDataset contains no frames to export.")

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
                px, py = float(pt.x), float(pt.y)
                if plan_cal is not None:
                    wx, wy = plan_cal.project_points([px], [py])
                    px, py = float(wx[0]), float(wy[0])
                pos[t_idx, 0, k_idx, i_idx] = px
                pos[t_idx, 1, k_idx, i_idx] = py
                sc = (
                    float(pt.score)
                    if pt.score is not None and math.isfinite(float(pt.score))
                    else 1.0
                )
                conf[t_idx, k_idx, i_idx] = sc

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
        ds.to_netcdf(str(dst))
        return {
            "format": "movement_netcdf",
            "output_path": str(dst),
            "shape": list(bundle["position"].shape),
            "attrs": bundle["attrs"],
        }

    # Lean zero-extra .npz + .json sidecar schema
    npz_path = dst if dst.suffix.lower() == ".npz" else dst.with_suffix(".npz")
    meta_path = npz_path.with_suffix(".json")
    np.savez_compressed(
        npz_path,
        position=bundle["position"],
        confidence=bundle["confidence"],
        time=bundle["coords"]["time"],
        frame_index=bundle["coords"]["frame_index"],
    )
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
        from ndx_pose import PoseEstimation, PoseEstimationSeries, Skeleton
        from pynwb import NWBFile, NWBHDF5IO, TimeSeries
        from pynwb.epoch import TimeIntervals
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

    for ind_idx, ind_name in enumerate(spec["individuals"]):
        safe_ind_name = (
            str(ind_name).replace("/", "_").replace("\\", "_").strip()
            or f"ind_{ind_idx}"
        )
        safe_nodes = [
            str(n).replace("/", "_").replace("\\", "_").strip() or f"kp_{i}"
            for i, n in enumerate(nodes)
        ]
        skel = Skeleton(
            name=f"{safe_ind_name}_skeleton",
            nodes=safe_nodes,
            edges=edges_arr,
        )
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
        pe = PoseEstimation(
            name=f"PoseEstimation_{safe_ind_name}",
            pose_estimation_series=series_list,
            skeleton=skel,
            description=f"Annolid pose tracks for {safe_ind_name}",
            source_software="Annolid",
            source_software_version=spec["source_software_version"],
        )
        beh_mod.add(pe)

    if spec["behavior_intervals"]:
        ti = TimeIntervals(
            name="behavior_ethogram",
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

    for ts_spec in spec.get("external_timeseries") or ():
        beh_mod.add(
            TimeSeries(
                name=str(ts_spec["name"]),
                data=np.asarray(ts_spec["values"], dtype=np.float64),
                unit=str(ts_spec.get("unit") or "a.u."),
                timestamps=np.asarray(ts_spec["timestamps_s"], dtype=np.float64),
                description="Aligned external physiological/hardware stream exported from Annolid",
            )
        )

    with NWBHDF5IO(str(dst), "w") as io_fh:
        io_fh.write(nwbfile)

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

        individuals: List[str] = []
        nodes: List[str] = []
        edges_list: List[List[int]] = []
        time_s: Optional[np.ndarray] = None
        per_ind_series: List[Dict[str, Tuple[np.ndarray, np.ndarray]]] = []
        space_unit = "pixels"
        intervals_out: List[Dict[str, Any]] = []

        for obj_name, obj in mod.data_interfaces.items():
            cls_name = type(obj).__name__
            if cls_name == "PoseEstimation":
                ind_name = str(obj_name).replace("PoseEstimation_", "") or obj_name
                individuals.append(ind_name)
                series_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
                if hasattr(obj, "skeleton") and obj.skeleton is not None:
                    skel_nodes = [str(n) for n in obj.skeleton.nodes[:]]
                    if not nodes:
                        nodes = skel_nodes
                        if getattr(obj.skeleton, "edges", None) is not None:
                            edges_list = [
                                [int(e[0]), int(e[1])] for e in obj.skeleton.edges[:]
                            ]
                for s_name, series in obj.pose_estimation_series.items():
                    data = np.asarray(series.data[:], dtype=np.float64)
                    conf_raw = (
                        np.asarray(series.confidence[:], dtype=np.float64)
                        if getattr(series, "confidence", None) is not None
                        else np.full(data.shape[0], np.nan, dtype=np.float64)
                    )
                    if time_s is None:
                        if getattr(series, "timestamps", None) is not None:
                            time_s = np.asarray(series.timestamps[:], dtype=np.float64)
                        elif (
                            getattr(series, "rate", None) is not None
                            and float(series.rate) > 0.0
                        ):
                            t0 = float(getattr(series, "starting_time", 0.0) or 0.0)
                            rate = float(series.rate)
                            time_s = (
                                t0 + np.arange(data.shape[0], dtype=np.float64) / rate
                            )
                    if getattr(series, "unit", None):
                        space_unit = str(series.unit)
                    if s_name not in nodes:
                        nodes.append(str(s_name))
                    series_map[str(s_name)] = (data, conf_raw)
                per_ind_series.append(series_map)
            elif cls_name == "TimeIntervals":
                df_ti = obj.to_dataframe()
                for _, row in df_ti.iterrows():
                    intervals_out.append(
                        {
                            "start_time": float(row.get("start_time", 0.0)),
                            "stop_time": float(row.get("stop_time", 0.0)),
                            "subject": str(row.get("subject", "Subject 1")),
                            "behavior": str(
                                row.get("behavior", row.get("label", "event"))
                            ),
                        }
                    )

        n_t = int(time_s.size) if time_s is not None else 0
        if n_t == 0 and per_ind_series:
            for smap in per_ind_series:
                for arr, _c in smap.values():
                    n_t = max(n_t, int(arr.shape[0]))
        pos = np.full((n_t, 2, len(nodes), len(individuals)), np.nan, dtype=np.float64)
        conf = np.full((n_t, len(nodes), len(individuals)), np.nan, dtype=np.float64)
        for ind_i, smap in enumerate(per_ind_series):
            for kp_i, kp_name in enumerate(nodes):
                if kp_name in smap:
                    xy, sc = smap[kp_name]
                    m = min(n_t, xy.shape[0])
                    pos[:m, 0, kp_i, ind_i] = xy[:m, 0]
                    pos[:m, 1, kp_i, ind_i] = xy[:m, 1]
                    conf[:m, kp_i, ind_i] = sc[:m]

        spec = {
            "identifier": getattr(nwbfile, "identifier", src.stem),
            "session_description": getattr(nwbfile, "session_description", ""),
            "source_software": "nwb",
            "space_unit": space_unit,
            "skeleton": {"nodes": nodes, "edges": edges_list},
            "individuals": individuals,
            "frames": list(range(n_t)),
            "time_s": time_s.tolist() if time_s is not None else list(range(n_t)),
            "position": pos,
            "confidence": conf,
            "behavior_intervals": intervals_out,
        }
        return nwb_pose_spec_to_dataset(spec)
