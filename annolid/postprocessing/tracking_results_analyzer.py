import cv2
import numpy as np
import pandas as pd
import json
import itertools
from pathlib import Path
from datetime import datetime

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - optional dependency
    plt = None  # type: ignore[assignment]
from annolid.data.videos import CV2Video
from annolid.utils.atomic_io import atomic_write_dataframe_csv, atomic_write_text
from annolid.utils.logger import logger
from annolid.postprocessing.zone_analysis_engine import (
    GenericZoneEngine,
    _is_neutral_transit_zone,
)
from annolid.postprocessing.social_zone_metrics import (
    build_anchor_dataframe,
    compute_pairwise_centroid_summary,
    load_pose_keypoint_observations,
)
from annolid.postprocessing.zone_assay_profiles import (
    ZoneAssayProfile,
    filter_zone_specs_by_assay_profile,
    resolve_assay_profile,
)
from annolid.postprocessing.zone_schema import (
    ZoneShapeSpec,
    load_zone_shapes,
    zone_shape_bounds,
    zone_shape_distances_to_points_xy,
)
from annolid.postprocessing.zone_occupancy_policy import (
    apply_zone_occupancy_policy_file,
)
from annolid.utils.body_part_shapes import (
    is_anatomical_body_part_label,
    split_body_part_csv_instance_name,
)


class TrackingResultsAnalyzer:
    """
    A class to analyze tracking results
      and visualize time spent in zones for instances.

    Attributes:
        video_path (str): The path of the video file.
        zone_file (str): The path to the JSON file containing zone information.
        tracking_csv (str): The path to the tracking CSV file.
        tracked_csv (str): The path to the tracked CSV file.
        tracking_df (DataFrame): DataFrame containing tracking data.
        tracked_df (DataFrame): DataFrame containing tracked data.
        merged_df (DataFrame): DataFrame containing merged tracking and tracked data.
        distances_df (DataFrame): DataFrame containing distances between instances.
        zone_data (dict): Dictionary containing zone information loaded from the zone JSON file.
    """

    def __init__(
        self,
        video_path,
        zone_file=None,
        fps=None,
        assay_profile=None,
        zone_policy_file=None,
        anchor_part=None,
        min_body_overlap_fraction=None,
    ):
        """
        Initialize the TrackingResultsAnalyzer.

        Args:
            video_name (str): The name of the video.
            zone_file (str): The path to the JSON file containing zone information.
        """
        self.video_path = Path(video_path)
        self.tracking_csv = (
            self.video_path.parent / f"{self.video_path.stem}_tracking.csv"
        )
        self.tracked_csv = (
            self.video_path.parent / f"{self.video_path.stem}_tracked.csv"
        )
        self.zone_file = Path(zone_file) if zone_file else None
        self.zone_policy_file = Path(zone_policy_file) if zone_policy_file else None
        self.anchor_part = str(anchor_part).strip() if anchor_part else None
        self.min_body_overlap_fraction = (
            float(min_body_overlap_fraction)
            if min_body_overlap_fraction is not None
            else None
        )
        self.fps = fps
        self.assay_profile: ZoneAssayProfile = resolve_assay_profile(assay_profile)
        if fps is None:
            _vid = CV2Video(self.video_path)
            try:
                self.fps = _vid.get_fps()
            finally:
                cap_obj = getattr(_vid, "cap", None) or getattr(_vid, "video", None)
                if cap_obj is not None and hasattr(cap_obj, "release"):
                    try:
                        cap_obj.release()
                    except (cv2.error, OSError, RuntimeError, AttributeError):
                        logger.debug(
                            "Failed to release video capture after FPS probe for %s",
                            self.video_path,
                            exc_info=True,
                        )
        self.zone_specs: list[ZoneShapeSpec] = []
        self.zone_shapes = None
        self.zone_time_dict = None
        self.zone_engine: GenericZoneEngine | None = None
        self.load_zone_json()

    def read_csv_files(self):
        """Read tracking and/or tracked CSV files into DataFrames."""
        has_tracking = self.tracking_csv.is_file()
        has_tracked = self.tracked_csv.is_file()
        if not has_tracking and not has_tracked:
            raise FileNotFoundError(
                f"Neither '{self.tracking_csv}' nor '{self.tracked_csv}' was found."
            )
        if has_tracking and has_tracked:
            self.tracking_df = pd.read_csv(self.tracking_csv)
            self.tracked_df = pd.read_csv(self.tracked_csv)
        elif has_tracked:
            self.tracked_df = pd.read_csv(self.tracked_csv)
            self.tracking_df = self.tracked_df.copy()
        else:
            self.tracking_df = pd.read_csv(self.tracking_csv)
            self.tracked_df = self.tracking_df.copy()
        self._apply_zone_policy_to_tracked_dataframe()

    def _apply_zone_policy_to_tracked_dataframe(self) -> None:
        if self.zone_policy_file is None:
            self.zone_policy_audit_df = pd.DataFrame()
            return
        if not hasattr(self, "tracked_df") or self.tracked_df is None:
            self.zone_policy_audit_df = pd.DataFrame()
            return
        result = apply_zone_occupancy_policy_file(
            self.tracked_df,
            self.zone_specs,
            self.zone_policy_file,
        )
        self.tracked_df = result.dataframe
        self.zone_policy_audit_df = result.audit

    def merge_and_calculate_distance(self):
        """Merge tracking and tracked dataframes based on
        frame number and instance name, and calculate distances."""
        self.read_csv_files()

        # Merge DataFrames based on frame number and instance name
        self.merged_df = pd.merge(
            self.tracking_df,
            self.tracked_df,
            on=["frame_number", "instance_name"],
            suffixes=("_tracking", "_tracked"),
        )

        empty_distances = pd.DataFrame(
            columns=["frame_number", "instance_name_1", "instance_name_2", "distance"]
        )
        if self.merged_df.empty:
            self.distances_df = empty_distances
            return

        # Calculate distance between different subject instances in the same frame
        all_names = [
            str(n)
            for n in self.merged_df["instance_name"].dropna().astype(str).unique()
        ]
        base_parents = {n for n in all_names if ":" not in n}
        known_parents = base_parents if base_parents else None
        whole_names: set[str] = set()
        part_to_parent: dict[str, str] = {}
        for inst in all_names:
            parent, part = split_body_part_csv_instance_name(
                inst, known_parents=known_parents
            )
            if not part:
                if ":" not in inst and is_anatomical_body_part_label(inst):
                    continue
                whole_names.add(inst)
            elif parent:
                part_to_parent[inst] = parent

        subject_names = whole_names | set(part_to_parent.values())
        if len(subject_names) < 2:
            self.distances_df = empty_distances
            return

        x_col, y_col = self._resolve_xy_columns(self.merged_df)
        xy_cols = list(dict.fromkeys([x_col, y_col]))

        valid_mask = (
            self.merged_df["frame_number"].notna()
            & self.merged_df["instance_name"].notna()
        )
        valid_df = self.merged_df.loc[valid_mask].copy()
        valid_df["_inst_str"] = valid_df["instance_name"].astype(str)
        whole_df = (
            valid_df[valid_df["_inst_str"].isin(whole_names)][
                ["frame_number", "_inst_str", *xy_cols]
            ].copy()
            if whole_names
            else valid_df.iloc[0:0][["frame_number", "_inst_str", *xy_cols]].copy()
        )
        if part_to_parent:
            parts_df = valid_df[valid_df["_inst_str"].isin(part_to_parent)][
                ["frame_number", "_inst_str", *xy_cols]
            ].copy()
            parts_df["_inst_str"] = parts_df["_inst_str"].map(part_to_parent)
            for col in xy_cols:
                parts_df[col] = pd.to_numeric(parts_df[col], errors="coerce")
            agg_parts = parts_df.groupby(
                ["frame_number", "_inst_str"], as_index=False, sort=False
            )[xy_cols].mean()
            if not whole_df.empty:
                covered = pd.MultiIndex.from_frame(
                    whole_df[["frame_number", "_inst_str"]]
                )
                part_keys = pd.MultiIndex.from_frame(
                    agg_parts[["frame_number", "_inst_str"]]
                )
                agg_parts = agg_parts[~part_keys.isin(covered)]
            if not agg_parts.empty:
                whole_df = pd.concat([whole_df, agg_parts], ignore_index=True)

        if whole_df.empty:
            self.distances_df = empty_distances
            return
        whole_df["_row_order"] = np.arange(len(whole_df), dtype=np.int64)
        whole_df["_inst_rank"] = whole_df.groupby(
            ["frame_number", "_inst_str"], sort=False
        )["_row_order"].transform("min")

        frame_counts = whole_df.groupby("frame_number", sort=False).size()
        est_join_rows = int((frame_counts.to_numpy(dtype=np.int64) ** 2).sum())

        if est_join_rows <= 2_000_000:
            left_df = whole_df[
                [
                    "frame_number",
                    "_inst_str",
                    x_col,
                    y_col,
                    "_inst_rank",
                    "_row_order",
                ]
            ].rename(
                columns={
                    "_inst_str": "instance_name_1",
                    x_col: "_x1",
                    y_col: "_y1",
                    "_inst_rank": "_rank_1",
                    "_row_order": "_ord_1",
                }
            )
            right_df = whole_df[
                [
                    "frame_number",
                    "_inst_str",
                    x_col,
                    y_col,
                    "_inst_rank",
                    "_row_order",
                ]
            ].rename(
                columns={
                    "_inst_str": "instance_name_2",
                    x_col: "_x2",
                    y_col: "_y2",
                    "_inst_rank": "_rank_2",
                    "_row_order": "_ord_2",
                }
            )
            paired = pd.merge(left_df, right_df, on="frame_number", sort=False)
            paired = paired[paired["_rank_1"] < paired["_rank_2"]]
            if paired.empty:
                self.distances_df = empty_distances
                return
            paired = paired.sort_values(
                ["frame_number", "_rank_1", "_rank_2", "_ord_1", "_ord_2"],
                kind="mergesort",
            )
            dx = pd.to_numeric(paired["_x2"], errors="coerce").to_numpy(
                dtype=np.float64
            ) - pd.to_numeric(paired["_x1"], errors="coerce").to_numpy(dtype=np.float64)
            dy = pd.to_numeric(paired["_y2"], errors="coerce").to_numpy(
                dtype=np.float64
            ) - pd.to_numeric(paired["_y1"], errors="coerce").to_numpy(dtype=np.float64)
            self.distances_df = pd.DataFrame(
                {
                    "frame_number": paired["frame_number"].to_numpy(),
                    "instance_name_1": paired["instance_name_1"].to_numpy(),
                    "instance_name_2": paired["instance_name_2"].to_numpy(),
                    "distance": np.hypot(dx, dy),
                }
            )
            return

        # Fallback for frames with hundreds of instances: per-frame NumPy array blocks
        distances: list[dict[str, object]] = []
        for frame_number, frame_group in whole_df.groupby("frame_number", sort=True):
            instances_in_frame = frame_group["_inst_str"].unique().tolist()
            for instance1, instance2 in itertools.combinations(instances_in_frame, 2):
                g1 = frame_group[frame_group["_inst_str"] == instance1]
                g2 = frame_group[frame_group["_inst_str"] == instance2]
                x1_arr = pd.to_numeric(g1[x_col], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                y1_arr = pd.to_numeric(g1[y_col], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                x2_arr = pd.to_numeric(g2[x_col], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                y2_arr = pd.to_numeric(g2[y_col], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                d_mat = np.hypot(
                    x2_arr[None, :] - x1_arr[:, None],
                    y2_arr[None, :] - y1_arr[:, None],
                )
                for dist_val in d_mat.ravel().tolist():
                    distances.append(
                        {
                            "frame_number": frame_number,
                            "instance_name_1": instance1,
                            "instance_name_2": instance2,
                            "distance": float(dist_val),
                        }
                    )
        self.distances_df = pd.DataFrame(distances) if distances else empty_distances

    def calculate_distance(self, x1, y1, x2, y2):
        """
        Calculate the Euclidean distance between two points.

        Args:
            x1 (float): X-coordinate of the first point.
            y1 (float): Y-coordinate of the first point.
            x2 (float): X-coordinate of the second point.
            y2 (float): Y-coordinate of the second point.

        Returns:
            float: The Euclidean distance between the two points.
        """
        return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5

    def load_zone_json(self):
        """Load zone information from the JSON file."""
        zone_path = None

        potential_roots = [
            self.video_path.parent,
            self.video_path.parent / self.video_path.stem,
        ]

        if self.zone_file:
            zone_candidates = [self.zone_file]
            if not self.zone_file.is_absolute():
                for root in potential_roots:
                    zone_candidates.append(root / self.zone_file)
                    zone_candidates.append(root / self.zone_file.name)
            for candidate in zone_candidates:
                if candidate.is_file():
                    zone_path = candidate
                    break

        if zone_path is None:
            search_roots: list[Path] = []
            seen_roots: set[Path] = set()
            for root in (
                *potential_roots,
                self.video_path.parent / self.video_path.stem,
            ):
                if not root.is_dir():
                    continue
                try:
                    resolved_root = root.resolve()
                except OSError:
                    resolved_root = root
                if resolved_root in seen_roots:
                    continue
                seen_roots.add(resolved_root)
                search_roots.append(root)

            exact_zone_name = f"{self.video_path.stem}_zones.json".lower()
            for root in search_roots:
                all_jsons = sorted(root.glob("*.json"))
                exact = [
                    candidate
                    for candidate in all_jsons
                    if candidate.name.lower() == exact_zone_name
                ]
                preferred = [
                    candidate
                    for candidate in all_jsons
                    if candidate.name.lower() != exact_zone_name
                    and candidate.name.lower().endswith("_zones.json")
                ]
                others = [
                    candidate
                    for candidate in all_jsons
                    if not candidate.name.lower().endswith("_zones.json")
                ]
                for candidate in (*exact, *preferred, *others):
                    try:
                        data = json.loads(candidate.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if load_zone_shapes(data):
                        zone_path = candidate
                        break
                if zone_path is not None:
                    break

        if zone_path is None:
            logger.warning(
                "No zone JSON found for video '%s'. Zone-based analysis will be skipped.",
                self.video_path,
            )
            self.zone_data = {}
            self.zone_shapes = []
            self.zone_specs = []
            self.zone_time_dict = {}
            return

        self.zone_file = zone_path
        with open(zone_path, "r", encoding="utf-8") as f:
            self.zone_data = json.load(f)
        logger.info(f"Loading zones from {zone_path}")

        self.zone_specs = load_zone_shapes(self.zone_data)
        self.zone_shapes = [spec.to_shape_dict() for spec in self.zone_specs]
        self.zone_engine = GenericZoneEngine(
            self.zone_specs,
            fps=self.fps,
            anchor_part=self.anchor_part,
            min_body_overlap_fraction=self.min_body_overlap_fraction,
        )
        self.zone_time_dict = {spec.display_label: 0 for spec in self.zone_specs}

    def _resolve_xy_columns(self, dataframe):
        candidates = [
            ("cx_tracked", "cy_tracked"),
            ("cx_tracking", "cy_tracking"),
            ("cx", "cy"),
            ("x", "y"),
        ]
        for x_col, y_col in candidates:
            if x_col in dataframe.columns and y_col in dataframe.columns:
                return x_col, y_col
        raise KeyError(
            "Could not resolve centroid columns. Expected one of "
            "cx_tracked/cy_tracked, cx_tracking/cy_tracking, cx/cy, or x/y."
        )

    def _analysis_dataframe(self):
        if hasattr(self, "merged_df") and self.merged_df is not None:
            return self.merged_df
        if hasattr(self, "tracked_df") and self.tracked_df is not None:
            return self.tracked_df
        if hasattr(self, "tracking_df") and self.tracking_df is not None:
            return self.tracking_df
        self.read_csv_files()
        if hasattr(self, "tracked_df") and self.tracked_df is not None:
            return self.tracked_df
        return self.tracking_df

    def _tracking_observation_dataframe(self) -> pd.DataFrame:
        if hasattr(self, "merged_df") and self.merged_df is not None:
            return self.merged_df
        if hasattr(self, "tracking_df") and self.tracking_df is not None:
            return self.tracking_df
        if hasattr(self, "tracked_df") and self.tracked_df is not None:
            return self.tracked_df
        self.read_csv_files()
        if hasattr(self, "tracking_df") and self.tracking_df is not None:
            return self.tracking_df
        if hasattr(self, "tracked_df") and self.tracked_df is not None:
            return self.tracked_df
        return pd.DataFrame()

    def determine_time_in_zone(self, instance_label):
        """
        Determine the time spent by an instance in each zone.

        Args:
            instance_label (str): The label of the instance.

        Returns:
            dict: A dictionary containing the time spent by the instance in each zone.
        """
        # Filter merged DataFrame for given instance
        dataframe = self._analysis_dataframe()
        if self.zone_engine is None:
            return {}
        profiled_engine = self._engine_for_profile(self.assay_profile)
        return profiled_engine.occupancy_frames_for_instance(dataframe, instance_label)

    def _engine_for_profile(
        self, profile: str | ZoneAssayProfile | None = None
    ) -> GenericZoneEngine:
        resolved = resolve_assay_profile(profile or self.assay_profile)
        filtered_specs = filter_zone_specs_by_assay_profile(self.zone_specs, resolved)
        return GenericZoneEngine(
            filtered_specs,
            fps=self.fps,
            anchor_part=self.anchor_part,
            assay_profile=resolved.name,
            min_body_overlap_fraction=self.min_body_overlap_fraction,
        )

    def _zone_metrics_dataframe(
        self, profile: str | ZoneAssayProfile | None = None
    ) -> tuple[ZoneAssayProfile, pd.DataFrame]:
        resolved = resolve_assay_profile(profile or self.assay_profile)
        if self.zone_engine is None:
            return resolved, pd.DataFrame()
        analysis_df = self._analysis_dataframe()
        profiled_engine = self._engine_for_profile(resolved)
        summary_df = profiled_engine.summary_dataframe(analysis_df)
        if not summary_df.empty:
            summary_df["assay_profile"] = resolved.name
        return resolved, summary_df

    @staticmethod
    def _computed_metric_names() -> list[str]:
        return [
            "occupancy_frames",
            "occupancy_seconds",
            "dwell_frames",
            "dwell_seconds",
            "entry_counts",
            "transition_counts",
            "barrier_adjacent_frames",
            "barrier_adjacent_seconds",
            "outside_frames",
            "outside_seconds",
            "total_transitions",
        ]

    def _zone_summary_items(
        self, profile: str | ZoneAssayProfile | None = None
    ) -> dict[str, object]:
        resolved = resolve_assay_profile(profile or self.assay_profile)
        included_specs = filter_zone_specs_by_assay_profile(self.zone_specs, resolved)
        included_labels = [spec.display_label for spec in included_specs]
        included_label_set = {label for label in included_labels}
        accessible_specs = [
            spec
            for spec in self.zone_specs
            if str(spec.access_state or "").strip().lower() != "blocked"
        ]
        blocked_specs = [
            spec
            for spec in self.zone_specs
            if str(spec.access_state or "").strip().lower() == "blocked"
        ]
        return {
            "profile": resolved,
            "profile_title": resolved.title,
            "profile_description": resolved.description,
            "total_zones": len(self.zone_specs),
            "profile_included_count": len(included_specs),
            "profile_excluded_count": max(
                0, len(self.zone_specs) - len(included_specs)
            ),
            "accessible_count": len(accessible_specs),
            "blocked_count": len(blocked_specs),
            "included_labels": included_labels,
            "excluded_labels": [
                spec.display_label
                for spec in self.zone_specs
                if spec.display_label not in included_label_set
            ],
            "accessible_labels": [spec.display_label for spec in accessible_specs],
            "blocked_labels": [spec.display_label for spec in blocked_specs],
            "included_specs": included_specs,
            "metric_names": self._computed_metric_names(),
        }

    def _decorate_summary_dataframe(
        self,
        summary_df: pd.DataFrame,
        profile: ZoneAssayProfile,
    ) -> pd.DataFrame:
        if summary_df.empty:
            return summary_df
        zone_stats = self._zone_summary_items(profile)
        summary_df = summary_df.copy()
        summary_df["assay_profile"] = profile.name
        summary_df["profile_title"] = zone_stats["profile_title"]
        summary_df["profile_description"] = zone_stats["profile_description"]
        summary_df["metrics_computed"] = ", ".join(zone_stats["metric_names"])
        summary_df["included_zone_labels"] = ", ".join(zone_stats["included_labels"])
        summary_df["excluded_zone_labels"] = ", ".join(zone_stats["excluded_labels"])
        summary_df["accessible_zone_labels"] = ", ".join(
            zone_stats["accessible_labels"]
        )
        summary_df["blocked_zone_labels"] = ", ".join(zone_stats["blocked_labels"])
        return summary_df

    def _social_zone_specs(
        self, profile: str | ZoneAssayProfile | None = None
    ) -> list[ZoneShapeSpec]:
        resolved = resolve_assay_profile(profile or self.assay_profile)
        profiled_specs = filter_zone_specs_by_assay_profile(self.zone_specs, resolved)
        social_specs: list[ZoneShapeSpec] = []
        for spec in profiled_specs:
            flags = dict(spec.flags or {})
            tag_text = self._zone_tag_tokens(spec)
            label = str(spec.display_label or spec.label or "").strip().lower()
            description = str(spec.description or "").strip().lower()
            zone_kind = str(spec.zone_kind or "").strip().lower()
            include_in_social = str(
                flags.get("include_in_social") or ""
            ).strip().lower() in {"1", "true", "yes", "on"}
            if self._is_neutral_zone_spec(spec) and not include_in_social:
                if not ({"social_zone", "social", "door_social"} & tag_text):
                    continue
            if zone_kind in {"interaction_zone"}:
                social_specs.append(spec)
            elif zone_kind in {"doorway", "passage", "connector_tube"}:
                if (
                    not self._is_neutral_zone_spec(spec)
                    or include_in_social
                    or ({"social_zone", "social"} & tag_text)
                ):
                    social_specs.append(spec)
            elif {"social_zone", "social", "door_social"} & set(tag_text):
                social_specs.append(spec)
            elif "social" in label or "social" in description:
                social_specs.append(spec)
        return social_specs

    @staticmethod
    def _zone_tag_tokens(spec: ZoneShapeSpec) -> set[str]:
        flags = dict(spec.flags or {})
        tags = flags.get("tags")
        if isinstance(tags, str):
            return {part.strip().lower() for part in tags.split(",") if part.strip()}
        if isinstance(tags, (list, tuple, set)):
            return {
                str(item or "").strip().lower()
                for item in tags
                if str(item or "").strip()
            }
        return set()

    @staticmethod
    def _is_neutral_zone_spec(spec: ZoneShapeSpec) -> bool:
        return _is_neutral_transit_zone(spec)

    def _load_pose_keypoint_dataframe(self) -> pd.DataFrame:
        try:
            return load_pose_keypoint_observations(self.video_path)
        except Exception:
            logger.debug("Failed to load pose keypoint observations.", exc_info=True)
            return pd.DataFrame()

    def _social_analysis_dataframe(self) -> pd.DataFrame:
        analysis_df = self._tracking_observation_dataframe()
        if analysis_df.empty:
            return analysis_df
        pose_df = self._load_pose_keypoint_dataframe()
        return build_anchor_dataframe(analysis_df, pose_df)

    def _social_summary_items(
        self,
        profile: str | ZoneAssayProfile | None = None,
        *,
        latency_reference_frame: int | None = None,
    ) -> dict[str, object]:
        resolved = resolve_assay_profile(profile or self.assay_profile)
        zone_specs = self._social_zone_specs(resolved)
        return {
            "profile": resolved,
            "profile_title": resolved.title,
            "profile_description": resolved.description,
            "zone_specs": zone_specs,
            "zone_labels": [spec.display_label for spec in zone_specs],
            "latency_reference_frame": latency_reference_frame,
            "latency_reference_text": (
                "first analyzed frame"
                if latency_reference_frame is None
                else f"frame {int(latency_reference_frame)}"
            ),
        }

    def _social_metrics_dataframe(
        self,
        profile: str | ZoneAssayProfile | None = None,
        *,
        latency_reference_frame: int | None = None,
    ) -> tuple[ZoneAssayProfile, pd.DataFrame, pd.DataFrame]:
        resolved = resolve_assay_profile(profile or self.assay_profile)
        social_specs = self._social_zone_specs(resolved)
        if not social_specs:
            return resolved, pd.DataFrame(), pd.DataFrame()

        social_df = self._social_analysis_dataframe()
        if social_df.empty:
            return resolved, pd.DataFrame(), pd.DataFrame()
        if latency_reference_frame is not None:
            try:
                reference_frame = int(latency_reference_frame)
            except Exception:
                reference_frame = 0
            social_df = social_df[social_df["frame_number"] >= reference_frame].copy()
        else:
            valid_frames = pd.to_numeric(
                social_df["frame_number"], errors="coerce"
            ).dropna()
            reference_frame = int(valid_frames.min()) if not valid_frames.empty else 0

        engine = GenericZoneEngine(
            social_specs,
            fps=self.fps,
            point_columns=("anchor_x", "anchor_y"),
            anchor_part=self.anchor_part,
        )
        all_social_names = [
            str(n) for n in social_df["instance_name"].dropna().astype(str).unique()
        ]
        base_parents = {n for n in all_social_names if ":" not in n}
        known_parents = base_parents if base_parents else None
        target_names: list[str] = []
        seen_social: set[str] = set()
        for name in all_social_names:
            parent, part = split_body_part_csv_instance_name(
                name, known_parents=known_parents
            )
            subject = parent if part else name
            if subject and subject not in seen_social:
                seen_social.add(subject)
                target_names.append(subject)
        if not target_names:
            target_names = all_social_names

        rows: list[dict[str, object]] = []
        prepared_dfs: dict[str, pd.DataFrame] = {}
        for instance_label in target_names:
            result = engine.analyze_instance(social_df, instance_label)
            row = result.to_summary_row(fps=self.fps, include_transition_columns=False)
            instance_df = engine._prepare_instance_dataframe(social_df, instance_label)
            prepared_dfs[instance_label] = instance_df
            row["anchor_source"] = (
                instance_df["anchor_source"].mode().iat[0]
                if not instance_df.empty
                and "anchor_source" in instance_df.columns
                and not instance_df["anchor_source"].dropna().empty
                else "centroid"
            )
            row["latency_reference_frame"] = reference_frame
            row["latency_reference_mode"] = (
                "frame"
                if latency_reference_frame is not None
                else "first_analyzed_frame"
            )
            for spec in social_specs:
                zone_label = spec.display_label
                row[f"zone_distance_min__{zone_label}"] = None
                row[f"zone_distance_mean__{zone_label}"] = None
                row[f"zone_distance_median__{zone_label}"] = None
                row[f"zone_proximity_mean__{zone_label}"] = None
                row[f"zone_proximity_max__{zone_label}"] = None
            rows.append(row)

        summary_df = pd.DataFrame(rows)
        if summary_df.empty:
            return resolved, pd.DataFrame(), pd.DataFrame()

        # Compute zone distance/proximity metrics vectorially per instance/zone.
        for spec in social_specs:
            zone_label = spec.display_label
            zone_bounds = zone_shape_bounds(spec)
            if zone_bounds is not None:
                min_x, min_y, max_x, max_y = zone_bounds
                zone_scale = max(max_x - min_x, max_y - min_y, 1.0)
            else:
                zone_scale = 1.0

            for instance_name in summary_df["instance_name"].tolist():
                inst_df = prepared_dfs.get(instance_name)
                if inst_df is None or inst_df.empty:
                    continue
                xs = pd.to_numeric(inst_df["anchor_x"], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                ys = pd.to_numeric(inst_df["anchor_y"], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                raw_dists = zone_shape_distances_to_points_xy(spec, xs, ys)
                valid_dists = raw_dists[np.isfinite(raw_dists)]
                if len(valid_dists) == 0:
                    continue
                row_mask = summary_df["instance_name"] == instance_name
                mean_distance = float(np.mean(valid_dists))
                min_distance = float(np.min(valid_dists))
                median_distance = float(np.median(valid_dists))
                prox_arr = np.maximum(0.0, 1.0 - (valid_dists / zone_scale))
                summary_df.loc[row_mask, f"zone_distance_min__{zone_label}"] = (
                    min_distance
                )
                summary_df.loc[row_mask, f"zone_distance_mean__{zone_label}"] = (
                    mean_distance
                )
                summary_df.loc[row_mask, f"zone_distance_median__{zone_label}"] = (
                    median_distance
                )
                summary_df.loc[row_mask, f"zone_proximity_mean__{zone_label}"] = float(
                    np.mean(prox_arr)
                )
                summary_df.loc[row_mask, f"zone_proximity_max__{zone_label}"] = float(
                    np.max(prox_arr)
                )

                first_entry_column = f"first_entry_frame__{zone_label}"
                first_entry_frame = None
                if first_entry_column in summary_df.columns:
                    first_entry_series = summary_df.loc[row_mask, first_entry_column]
                    if not first_entry_series.empty:
                        first_entry_frame = first_entry_series.iloc[0]
                if pd.notna(first_entry_frame):
                    latency_frame = float(first_entry_frame) - float(reference_frame)
                    summary_df.loc[row_mask, f"latency_frame__{zone_label}"] = (
                        latency_frame
                    )
                    summary_df.loc[row_mask, f"latency_seconds__{zone_label}"] = (
                        latency_frame / float(self.fps) if self.fps else latency_frame
                    )
                else:
                    summary_df.loc[row_mask, f"latency_frame__{zone_label}"] = None
                    summary_df.loc[row_mask, f"latency_seconds__{zone_label}"] = None

        summary_df = summary_df.set_index("instance_name")
        pairwise_summary_df, pairwise_detail_df = compute_pairwise_centroid_summary(
            social_df
        )
        if not pairwise_summary_df.empty:
            summary_df = summary_df.join(pairwise_summary_df, how="left")
        summary_df["assay_profile"] = resolved.name
        summary_df["profile_title"] = resolved.title
        summary_df["profile_description"] = resolved.description
        summary_df["latency_reference_text"] = (
            "first analyzed frame"
            if latency_reference_frame is None
            else f"frame {int(latency_reference_frame)}"
        )
        summary_df["metrics_computed"] = ", ".join(
            [
                "occupancy_frames",
                "occupancy_seconds",
                "dwell_frames",
                "dwell_seconds",
                "entry_counts",
                "first_entry_frames",
                "first_entry_seconds",
                "latency_frame",
                "latency_seconds",
                "zone_distance_min",
                "zone_distance_mean",
                "zone_distance_median",
                "zone_proximity_mean",
                "zone_proximity_max",
                "nearest_neighbor_distance",
                "nearest_neighbor_proximity_score",
                "pairwise_distance",
                "pairwise_proximity_score",
            ]
        )
        summary_df["social_zone_labels"] = ", ".join(
            f"`{label}`" for label in [spec.display_label for spec in social_specs]
        )
        summary_df["latency_reference_frame"] = reference_frame
        return resolved, summary_df, pairwise_detail_df

    @staticmethod
    def _markdown_table(headers: list[str], rows: list[list[object]]) -> str:
        if not rows:
            return ""
        header_line = "| " + " | ".join(headers) + " |"
        separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
        body_lines = []
        for row in rows:
            body_lines.append("| " + " | ".join(str(item) for item in row) + " |")
        return "\n".join([header_line, separator_line, *body_lines])

    def save_assay_summary_report(
        self,
        output_dir=None,
        assay_profile=None,
    ) -> str | None:
        if not self.zone_specs:
            logger.warning(
                "No zone shapes available for '%s'; skipping assay summary export.",
                self.video_path,
            )
            return None

        resolved_profile, summary_df = self._zone_metrics_dataframe(assay_profile)
        if summary_df.empty:
            logger.warning(
                "No analyzable instance rows found for '%s'; skipping assay summary export.",
                self.video_path,
            )
            return None
        summary_df = self._decorate_summary_dataframe(summary_df, resolved_profile)

        output_root = (
            Path(output_dir) if output_dir is not None else self.video_path.parent
        )
        output_root.mkdir(parents=True, exist_ok=True)
        stem = f"{self.video_path.stem}_{resolved_profile.name}_assay_summary"
        csv_path = output_root / f"{stem}.csv"
        md_path = output_root / f"{stem}.md"

        atomic_write_dataframe_csv(csv_path, summary_df, index=True)
        zone_stats = self._zone_summary_items(resolved_profile)
        included_specs = zone_stats["included_specs"]

        md_chunks: list[str] = [
            f"# {resolved_profile.title} Assay Summary\n\n",
            f"- **Video:** `{self.video_path}`\n",
            f"- **Zone file:** `{self.zone_file or ''}`\n",
            f"- **Profile:** `{resolved_profile.name}`\n",
            f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
            f"- **CSV output:** `{csv_path.name}`\n\n",
            f"{resolved_profile.description}\n\n",
            "## Phase Rules\n\n",
        ]
        phase_rules = [
            ["Profile", resolved_profile.title],
            [
                "Allowed access states",
                ", ".join(sorted(resolved_profile.allowed_access_states))
                if resolved_profile.allowed_access_states
                else "All (no access-state filter)",
            ],
            [
                "Included zone kinds",
                ", ".join(sorted(resolved_profile.included_zone_kinds))
                if resolved_profile.included_zone_kinds
                else "All zone kinds",
            ],
            [
                "Always include zone kinds",
                ", ".join(sorted(resolved_profile.always_include_zone_kinds)),
            ],
            [
                "Respect zone phase",
                "Yes" if resolved_profile.respect_zone_phase else "No",
            ],
        ]
        md_chunks.append(self._markdown_table(["Rule", "Value"], phase_rules))
        md_chunks.append("\n\n## Zone Coverage\n\n")
        metrics_rows = [
            ["Total zones", zone_stats["total_zones"]],
            ["Profile-included zones", zone_stats["profile_included_count"]],
            ["Profile-excluded zones", zone_stats["profile_excluded_count"]],
            ["Accessible zones", zone_stats["accessible_count"]],
            ["Blocked zones", zone_stats["blocked_count"]],
        ]
        md_chunks.append(self._markdown_table(["Metric", "Value"], metrics_rows))
        md_chunks.append("\n\n## Accessible Zones\n\n")
        accessible_labels = zone_stats["accessible_labels"]
        if accessible_labels:
            md_chunks.append(
                ", ".join(f"`{label}`" for label in accessible_labels) + "\n\n"
            )
        else:
            md_chunks.append("None\n\n")

        md_chunks.append("## Blocked Zones\n\n")
        blocked_labels = zone_stats["blocked_labels"]
        if blocked_labels:
            md_chunks.append(
                ", ".join(f"`{label}`" for label in blocked_labels) + "\n\n"
            )
        else:
            md_chunks.append("None\n\n")

        md_chunks.append("## Profile-Included Zones\n\n")
        included_rows = [
            [
                spec.display_label,
                spec.zone_kind,
                spec.access_state,
                spec.phase,
            ]
            for spec in included_specs
        ]
        md_chunks.append(
            self._markdown_table(
                ["Label", "Kind", "Access", "Phase"],
                included_rows,
            )
            or "No zones included by the selected profile.\n"
        )
        md_chunks.append("\n\n## Metrics Computed\n\n")
        md_chunks.append(
            ", ".join(f"`{name}`" for name in zone_stats["metric_names"]) + "\n\n"
        )
        assay_cols = [c for c in summary_df.columns if str(c).startswith("assay__")]
        if assay_cols:
            md_chunks.append("## Assay-Specific Behavioral Indices\n\n")
            headers = ["Instance"] + [c[len("assay__") :] for c in assay_cols]
            idx_rows: list[list[object]] = []
            for inst_name, row_s in summary_df.iterrows():
                vals = []
                for c in assay_cols:
                    v = row_s.get(c)
                    if pd.isna(v):
                        vals.append("—")
                    elif isinstance(v, float):
                        vals.append(f"{v:.4g}")
                    else:
                        vals.append(str(v))
                idx_rows.append([str(inst_name), *vals])
            md_chunks.append(self._markdown_table(headers, idx_rows) + "\n\n")
        md_chunks.append("## Per-Instance Metrics\n\n")
        md_chunks.append(
            "The CSV companion contains one row per instance with the metrics listed above, plus profile metadata and the included/excluded zone lists.\n"
        )
        atomic_write_text(md_path, "".join(md_chunks), encoding="utf-8")

        logger.info(
            "Saving assay summary report to %s and %s using profile %s",
            csv_path,
            md_path,
            resolved_profile.name,
        )
        return str(md_path)

    def _derived_output_csv(self, suffix: str) -> Path:
        tracking_path = Path(self.tracking_csv)
        stem = tracking_path.stem
        if stem.endswith("_tracking"):
            new_stem = f"{stem[: -len('_tracking')]}{suffix}"
        else:
            new_stem = f"{stem}{suffix}"
        return tracking_path.with_name(f"{new_stem}{tracking_path.suffix or '.csv'}")

    def plot_time_in_zones(self, instance_label):
        """
        Plot the time spent by an instance in each zone.

        Args:
            instance_label (str): The label of the instance.
        """
        if plt is None:
            raise RuntimeError("matplotlib is required to plot time spent in zones.")
        zone_time_dict = self.determine_time_in_zone(instance_label)

        if self.fps:
            plt.bar(
                zone_time_dict.keys(),
                [frames / self.fps for frames in zone_time_dict.values()],
            )
            plt.ylabel("Time (seconds)")
        else:
            plt.bar(zone_time_dict.keys(), zone_time_dict.values())
            plt.ylabel("Time (frames)")
        plt.xlabel("Zone")
        plt.title(f"Time Spent in Each Zone for {instance_label}")
        plt.show()

    def save_all_instances_zone_time_to_csv(self, output_csv=None, assay_profile=None):
        """
        Calculate and save the time spent by each instance in each zone to a CSV file.

        Args:
            output_csv (str): The path to the output CSV file.
        """
        if output_csv is None:
            if self.tracked_csv is None:
                self.tracked_csv = (
                    self.video_path.parent / f"{self.video_path.stem}_tracking.csv"
                )
            output_csv = str(self._derived_output_csv("_place_preference"))
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        profile = resolve_assay_profile(assay_profile or self.assay_profile)
        if not self.zone_specs:
            logger.warning(
                "No zone shapes available for '%s'; skipping zone export.",
                self.video_path,
            )
            return output_csv

        analysis_df = self._analysis_dataframe()
        if self.zone_engine is None:
            return output_csv
        profiled_engine = self._engine_for_profile(profile)
        all_instances_zone_time: dict[str, dict[str, float]] = {}
        for instance_label, result in profiled_engine.analyze_dataframe(
            analysis_df
        ).items():
            result.assay_profile = profile.name
            all_instances_zone_time[instance_label] = result.occupancy_seconds(self.fps)

        instances_zone_time_df = pd.DataFrame(all_instances_zone_time).T
        if instances_zone_time_df.empty:
            logger.warning(
                "No analyzable instance rows found for '%s'; skipping zone export.",
                self.video_path,
            )
            return output_csv

        atomic_write_dataframe_csv(output_path, instances_zone_time_df, index=True)
        logger.info(
            "Saving place preference data to %s using profile %s",
            output_path,
            profile.name,
        )
        return str(output_path)

    def save_zone_metrics_to_csv(self, output_csv=None, assay_profile=None):
        if output_csv is None:
            output_csv = str(self._derived_output_csv("_zone_metrics"))
        profile, summary_df = self._zone_metrics_dataframe(assay_profile)
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.zone_engine is None:
            logger.warning(
                "No zone engine available for '%s'; skipping zone metrics export.",
                self.video_path,
            )
            return output_csv
        if summary_df.empty:
            logger.warning(
                "No analyzable instance rows found for '%s'; skipping zone metrics export.",
                self.video_path,
            )
            return output_csv
        summary_df = self._decorate_summary_dataframe(summary_df, profile)
        atomic_write_dataframe_csv(output_path, summary_df, index=True)
        logger.info(
            "Saving zone metrics data to %s using profile %s",
            output_path,
            profile.name,
        )
        return str(output_path)

    def save_zone_corrected_tracked_csv(
        self,
        output_csv=None,
        audit_csv=None,
    ) -> str:
        if output_csv is None:
            output_csv = self.video_path.parent / (
                f"{self.video_path.stem}_tracked_zone_corrected.csv"
            )
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self.read_csv_files()
        atomic_write_dataframe_csv(output_path, self.tracked_df, index=False)

        audit_df = getattr(self, "zone_policy_audit_df", pd.DataFrame())
        if audit_csv is None:
            audit_csv = output_path.with_name(
                f"{output_path.stem}_audit{output_path.suffix}"
            )
        audit_path = Path(audit_csv)
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_dataframe_csv(audit_path, audit_df, index=False)
        logger.info(
            "Saving zone-corrected tracked CSV to %s and audit to %s",
            output_path,
            audit_path,
        )
        return str(output_path)

    def save_social_metrics_to_csv(
        self,
        output_csv=None,
        assay_profile=None,
        latency_reference_frame: int | None = None,
    ) -> str | None:
        if output_csv is None:
            output_csv = str(self._derived_output_csv("_social_metrics"))
        profile, summary_df, _ = self._social_metrics_dataframe(
            assay_profile, latency_reference_frame=latency_reference_frame
        )
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if summary_df.empty:
            logger.warning(
                "No analyzable social metrics found for '%s'; skipping export.",
                self.video_path,
            )
            return output_csv
        atomic_write_dataframe_csv(output_path, summary_df, index=True)
        logger.info(
            "Saving social metrics data to %s using profile %s",
            output_path,
            profile.name,
        )
        return str(output_path)

    def save_social_summary_report(
        self,
        output_dir=None,
        assay_profile=None,
        latency_reference_frame: int | None = None,
    ) -> str | None:
        if not self.zone_specs:
            logger.warning(
                "No zone shapes available for '%s'; skipping social summary export.",
                self.video_path,
            )
            return None

        profile, summary_df, pairwise_df = self._social_metrics_dataframe(
            assay_profile, latency_reference_frame=latency_reference_frame
        )
        if summary_df.empty:
            logger.warning(
                "No analyzable social metrics found for '%s'; skipping social summary export.",
                self.video_path,
            )
            return None

        output_root = (
            Path(output_dir) if output_dir is not None else self.video_path.parent
        )
        output_root.mkdir(parents=True, exist_ok=True)
        stem = f"{self.video_path.stem}_{profile.name}_social_summary"
        csv_path = output_root / f"{stem}.csv"
        md_path = output_root / f"{stem}.md"
        pairwise_csv_path = output_root / f"{stem}_pairwise.csv"

        atomic_write_dataframe_csv(csv_path, summary_df, index=True)
        social_stats = self._social_summary_items(
            profile, latency_reference_frame=latency_reference_frame
        )
        if not pairwise_df.empty:
            atomic_write_dataframe_csv(pairwise_csv_path, pairwise_df, index=False)

        social_md: list[str] = [
            f"# {profile.title} Social Summary\n\n",
            f"- **Video:** `{self.video_path}`\n",
            f"- **Zone file:** `{self.zone_file or ''}`\n",
            f"- **Profile:** `{profile.name}`\n",
            f"- **Latency reference:** `{social_stats['latency_reference_text']}`\n",
            f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
            f"- **CSV output:** `{csv_path.name}`\n\n",
            "Latency is measured from the first analyzed frame unless a reference frame is supplied.\n\n",
            "## Social Zones\n\n",
        ]
        social_rows = [
            [
                spec.display_label,
                spec.zone_kind,
                spec.access_state,
                spec.phase,
                spec.description or "",
            ]
            for spec in social_stats["zone_specs"]
        ]
        social_md.append(
            self._markdown_table(
                ["Label", "Kind", "Access", "Phase", "Description"],
                social_rows,
            )
            or "No social zones were detected for this profile.\n"
        )
        social_md.append("\n\n## Metrics Computed\n\n")
        social_md.append(
            ", ".join(
                f"`{name}`"
                for name in [
                    "occupancy_frames",
                    "first_entry_frames",
                    "zone_distance_min",
                    "zone_distance_mean",
                    "zone_distance_median",
                    "zone_proximity_mean",
                    "nearest_neighbor_distance",
                    "nearest_neighbor_proximity_score",
                ]
            )
            + "\n\n"
        )
        social_md.append("## Per-Instance Summary\n\n")
        compact_rows = []
        for _, row in summary_df.reset_index().iterrows():
            compact_rows.append(
                [
                    row.get("instance_name", ""),
                    row.get("anchor_source", ""),
                    row.get("mean_nearest_neighbor_distance_px", ""),
                    row.get("min_nearest_neighbor_distance_px", ""),
                    row.get("mean_nearest_neighbor_proximity_score", ""),
                    row.get("latency_reference_text", ""),
                ]
            )
        social_md.append(
            self._markdown_table(
                [
                    "Instance",
                    "Anchor source",
                    "Mean NN distance (px)",
                    "Min NN distance (px)",
                    "Mean NN proximity score",
                    "Latency reference",
                ],
                compact_rows,
            )
        )
        social_md.append(
            "\n\nThe companion CSV contains the full per-zone latency, dwell, occupancy, and distance columns.\n\n"
        )
        if not pairwise_df.empty:
            social_md.append("## Pairwise Centroid Distances\n\n")
            pairwise_rows = []
            for _, row in pairwise_df.head(50).iterrows():
                pairwise_rows.append(
                    [
                        row.get("frame_number", ""),
                        row.get("instance_name_1", ""),
                        row.get("instance_name_2", ""),
                        row.get("distance_px", ""),
                        row.get("proximity_score", ""),
                    ]
                )
            social_md.append(
                self._markdown_table(
                    [
                        "Frame",
                        "Instance A",
                        "Instance B",
                        "Distance (px)",
                        "Proximity score",
                    ],
                    pairwise_rows,
                )
            )
            social_md.append(
                "\n\nThe companion pairwise CSV contains the full table: "
                f"`{pairwise_csv_path.name}`.\n\n"
            )
        atomic_write_text(md_path, "".join(social_md), encoding="utf-8")

        logger.info(
            "Saving social summary report to %s and %s using profile %s",
            csv_path,
            md_path,
            profile.name,
        )
        return str(md_path)


if __name__ == "__main__":
    import argparse

    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Track results analyzer")
    parser.add_argument("video_path", type=str, help="Name of the video")
    parser.add_argument(
        "zone_file", type=str, default=None, help="Path to the zone JSON file"
    )
    parser.add_argument("fps", type=float, default=30, help="FPS for the video")
    args = parser.parse_args()

    # Create and run the analyzer
    analyzer = TrackingResultsAnalyzer(
        args.video_path, zone_file=args.zone_file, fps=args.fps
    )
    analyzer.merge_and_calculate_distance()
    time_in_zone_mouse = analyzer.determine_time_in_zone("mouse")
    print("Time in zone for mouse:", time_in_zone_mouse)
    analyzer.plot_time_in_zones("mouse")
    analyzer.save_all_instances_zone_time_to_csv()
