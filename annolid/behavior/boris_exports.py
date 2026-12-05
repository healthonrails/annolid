"""BORIS ecosystem format exporters and round-trip readers.

Provides Binary Behavior Tables, Behatrix Behavioral Sequences, Praat TextGrid
(export + round-trip import), SubRip (``.srt``) captions, SDIS (GSEQ ``.sds``),
and wide BORIS Synthetic Time Budget matrices. Re-exported from
``annolid.behavior.boris_io`` for backwards compatibility.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import io
from pathlib import Path
import re
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from annolid.behavior.event_utils import (
    DEFAULT_SUBJECT_LABEL,
    ParsedEventRow,
    parse_event_mapping_rows,
    parse_recording_seconds,
)
from annolid.behavior.project_schema import ProjectSchema
from annolid.utils.atomic_io import atomic_write_text

if TYPE_CHECKING:
    from annolid.behavior.boris_io import BorisObservation

__all__ = [
    "build_boris_binary_table",
    "write_boris_binary_table_csv",
    "export_behavioral_sequences",
    "write_behavioral_sequences",
    "export_praat_textgrid",
    "write_praat_textgrid",
    "read_praat_textgrid",
    "export_events_srt",
    "write_events_srt",
    "export_sdis",
    "write_sdis",
    "build_synthetic_time_budget",
    "write_synthetic_time_budget_csv",
]


def _normalize_event_stream(
    events: Iterable[ParsedEventRow | Mapping[str, object]],
    *,
    default_subject: str = DEFAULT_SUBJECT_LABEL,
) -> List[ParsedEventRow]:
    items = list(events)
    if not items:
        return []
    if all(isinstance(x, ParsedEventRow) for x in items):
        return list(items)  # type: ignore[return-value]
    mappings = [x if isinstance(x, Mapping) else {} for x in items]
    return parse_event_mapping_rows(mappings, default_subject=default_subject)


# ---------------------------------------------------------------------------
# BORIS & Ecosystem Exports: Binary Table, Behavioral Sequences (Behatrix),
# Praat TextGrid (round-trip), SubRip SRT Subtitles, SDIS (GSEQ), and
# Wide Synthetic Time Budget
# ---------------------------------------------------------------------------


def _behavior_token(
    behavior: str,
    modifiers: Sequence[str],
    *,
    include_modifiers: bool = False,
    modifier_sep: str = "|",
) -> str:
    if include_modifiers and modifiers:
        mod_str = modifier_sep.join(str(m).strip() for m in modifiers if str(m).strip())
        if mod_str:
            return f"{behavior} ({mod_str})"
    return behavior


def build_boris_binary_table(
    rows: Iterable[ParsedEventRow | Mapping[str, object]],
    *,
    time_bin_s: float = 1.0,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    include_modifiers: bool = False,
    behaviors: Optional[Sequence[str]] = None,
    subject: Optional[str] = None,
    default_subject: str = DEFAULT_SUBJECT_LABEL,
) -> Tuple[List[str], List[List[Any]]]:
    """Build a BORIS-style Behaviors Binary Table (0/1 presence across fixed time bins).

    Each row represents one ``(Subject, Time (s))`` bin ``[t, t + time_bin_s)`` with
    ``1`` if a state interval overlaps the bin or a point event falls inside the bin,
    and ``0`` otherwise.
    """
    import math
    from annolid.behavior.time_budget import (
        clip_intervals_to_window,
        extract_behavior_intervals,
    )

    bin_w = float(time_bin_s)
    if not math.isfinite(bin_w) or bin_w <= 0.0:
        raise ValueError("time_bin_s must be a positive finite number.")

    parsed = _normalize_event_stream(rows, default_subject=default_subject)
    intervals, _ = extract_behavior_intervals(parsed)
    if subject is not None and str(subject).strip():
        subj_filter = str(subject).strip()
        intervals = [iv for iv in intervals if iv.subject == subj_filter]

    if start_time is not None or end_time is not None:
        intervals = clip_intervals_to_window(
            intervals, start_time=start_time, end_time=end_time
        )

    if not intervals and not behaviors:
        return ["Subject", "Time (s)"], []

    t0 = (
        float(start_time)
        if start_time is not None
        else (min(iv.start for iv in intervals) if intervals else 0.0)
    )
    t1 = (
        float(end_time)
        if end_time is not None
        else (max(iv.end for iv in intervals) if intervals else t0 + bin_w)
    )
    if t1 < t0 - 1e-9:
        raise ValueError(f"end_time ({t1}) must not precede start_time ({t0}).")

    eps = 1e-9
    span = max(0.0, t1 - t0)
    n_bins = 1 if span <= eps else max(1, int(math.ceil((span - eps) / bin_w)))

    beh_cols_set: set[str] = set()
    if behaviors:
        for b in behaviors:
            if str(b).strip():
                beh_cols_set.add(str(b).strip())
    for iv in intervals:
        beh_cols_set.add(
            _behavior_token(
                iv.behavior, iv.modifiers, include_modifiers=include_modifiers
            )
        )
    beh_cols = sorted(beh_cols_set)
    col_index = {b: idx for idx, b in enumerate(beh_cols)}

    subjects_ordered = sorted({iv.subject for iv in intervals})
    if not subjects_ordered:
        subjects_ordered = [
            str(subject).strip()
            if subject and str(subject).strip()
            else default_subject
        ]

    headers = ["Subject", "Time (s)", *beh_cols]
    out_rows: List[List[Any]] = []
    n_beh = len(beh_cols)

    for subj in subjects_ordered:
        grid = [[0] * n_beh for _ in range(n_bins)]
        for iv in intervals:
            if iv.subject != subj:
                continue
            tok = _behavior_token(
                iv.behavior, iv.modifiers, include_modifiers=include_modifiers
            )
            c_idx = col_index.get(tok)
            if c_idx is None:
                continue
            if abs(iv.end - iv.start) <= eps:
                if t0 - eps <= iv.start <= t1 + eps:
                    b_idx = min(
                        n_bins - 1, max(0, int(math.floor((iv.start - t0) / bin_w)))
                    )
                    grid[b_idx][c_idx] = 1
            else:
                s_idx = min(
                    n_bins - 1, max(0, int(math.floor((iv.start - t0) / bin_w)))
                )
                e_idx = min(
                    n_bins - 1,
                    max(0, int(math.floor((iv.end - t0 - eps) / bin_w))),
                )
                for b_idx in range(s_idx, e_idx + 1):
                    b_start = t0 + b_idx * bin_w
                    b_end = min(b_start + bin_w, max(t1, t0 + bin_w))
                    if min(iv.end, b_end) - max(iv.start, b_start) > eps:
                        grid[b_idx][c_idx] = 1

        for b_idx in range(n_bins):
            t_bin = t0 + b_idx * bin_w
            out_rows.append([subj, round(t_bin, 6), *grid[b_idx]])

    return headers, out_rows


def write_boris_binary_table_csv(
    rows: Iterable[ParsedEventRow | Mapping[str, object]],
    path: Path | str,
    *,
    time_bin_s: float = 1.0,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    include_modifiers: bool = False,
    behaviors: Optional[Sequence[str]] = None,
    subject: Optional[str] = None,
    delimiter: Optional[str] = None,
) -> Path:
    """Atomically write a BORIS Behaviors Binary Table to CSV/TSV."""
    out = Path(path)
    delim = delimiter or ("\t" if out.suffix.lower() == ".tsv" else ",")
    headers, data_rows = build_boris_binary_table(
        rows,
        time_bin_s=time_bin_s,
        start_time=start_time,
        end_time=end_time,
        include_modifiers=include_modifiers,
        behaviors=behaviors,
        subject=subject,
    )
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=delim)
    writer.writerow(headers)
    for rec in data_rows:
        writer.writerow(
            [f"{rec[1]:.6f}" if idx == 1 else rec[idx] for idx in range(len(rec))]
        )
    atomic_write_text(out, buf.getvalue(), encoding="utf-8")
    return out


def export_behavioral_sequences(
    rows: Iterable[ParsedEventRow | Mapping[str, object]],
    *,
    separator: str = "|",
    include_modifiers: bool = False,
    collapse_consecutive: bool = False,
    time_interval_s: Optional[float] = None,
    default_subject: str = DEFAULT_SUBJECT_LABEL,
) -> Dict[str, List[str]]:
    """Export chronological behavioral sequences per subject (BORIS / Behatrix format).

    Returns a mapping ``subject -> list_of_sequence_strings`` (one sequence for the
    whole observation, or one per ``time_interval_s`` window when specified).
    """
    import math
    from annolid.behavior.time_budget import extract_behavior_intervals

    if time_interval_s is not None and (
        not math.isfinite(float(time_interval_s)) or float(time_interval_s) <= 0.0
    ):
        raise ValueError("time_interval_s must be a positive finite number.")

    parsed = _normalize_event_stream(rows, default_subject=default_subject)
    intervals, _ = extract_behavior_intervals(parsed)
    by_subj: Dict[str, List[Any]] = defaultdict(list)
    for iv in intervals:
        by_subj[iv.subject].append(iv)

    sequences: Dict[str, List[str]] = {}
    for subj, subj_ivs in sorted(by_subj.items()):
        ordered = sorted(subj_ivs, key=lambda iv: (iv.start, iv.end, iv.behavior))
        if time_interval_s is None:
            tokens: List[str] = []
            for iv in ordered:
                tok = _behavior_token(
                    iv.behavior, iv.modifiers, include_modifiers=include_modifiers
                )
                if collapse_consecutive and tokens and tokens[-1] == tok:
                    continue
                tokens.append(tok)
            sequences[subj] = [separator.join(tokens)] if tokens else []
        else:
            win = float(time_interval_s)
            t0 = ordered[0].start if ordered else 0.0
            buckets: Dict[int, List[str]] = defaultdict(list)
            for iv in ordered:
                b_idx = max(0, int(math.floor((iv.start - t0) / win)))
                tok = _behavior_token(
                    iv.behavior, iv.modifiers, include_modifiers=include_modifiers
                )
                if (
                    collapse_consecutive
                    and buckets[b_idx]
                    and buckets[b_idx][-1] == tok
                ):
                    continue
                buckets[b_idx].append(tok)
            sequences[subj] = [
                separator.join(buckets[idx])
                for idx in sorted(buckets.keys())
                if buckets[idx]
            ]
    return sequences


def write_behavioral_sequences(
    rows: Iterable[ParsedEventRow | Mapping[str, object]],
    path: Path | str,
    *,
    observation_id: str = "Observation_1",
    separator: str = "|",
    include_modifiers: bool = False,
    collapse_consecutive: bool = False,
    time_interval_s: Optional[float] = None,
) -> Path:
    """Write Behatrix-compatible behavioral sequences to ``.txt`` or ``.csv``."""
    out = Path(path)
    seq_map = export_behavioral_sequences(
        rows,
        separator=separator,
        include_modifiers=include_modifiers,
        collapse_consecutive=collapse_consecutive,
        time_interval_s=time_interval_s,
    )
    if out.suffix.lower() == ".csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["Observation", "Subject", "SegmentIndex", "Sequence"])
        for subj, seqs in seq_map.items():
            for seg_idx, seq_str in enumerate(seqs, start=1):
                writer.writerow([observation_id, subj, seg_idx, seq_str])
        atomic_write_text(out, buf.getvalue(), encoding="utf-8")
    else:
        lines: List[str] = [f"# Observation: {observation_id}"]
        for subj, seqs in seq_map.items():
            lines.append(f"# Subject: {subj}")
            for seq_str in seqs:
                lines.append(seq_str)
            lines.append("")
        atomic_write_text(out, "\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out


def _praat_escape(text: str) -> str:
    return str(text or "").replace('"', '""')


def export_praat_textgrid(
    rows: Iterable[ParsedEventRow | Mapping[str, object]],
    *,
    xmin: Optional[float] = None,
    xmax: Optional[float] = None,
    include_modifiers: bool = True,
    default_subject: str = DEFAULT_SUBJECT_LABEL,
) -> str:
    """Serialize behavior events into a standard Praat ``ooTextFile`` TextGrid.

    State behaviors are exported as contiguous, gap-filled ``IntervalTier``s and
    point events are exported as ``TextTier``s (point tiers), keyed by
    ``"<subject> | <behavior>"``.
    """
    from annolid.behavior.time_budget import extract_behavior_intervals

    parsed = _normalize_event_stream(rows, default_subject=default_subject)
    intervals, _ = extract_behavior_intervals(parsed)

    eps = 1e-9
    all_times = [t for iv in intervals for t in (iv.start, iv.end)]
    t_min = float(xmin) if xmin is not None else min(0.0, min(all_times, default=0.0))
    t_max = (
        float(xmax)
        if xmax is not None
        else max(t_min + 1.0, max(all_times, default=t_min + 1.0))
    )
    if t_max <= t_min + eps:
        t_max = t_min + 1.0

    state_tiers: Dict[Tuple[str, str], List[Any]] = defaultdict(list)
    point_tiers: Dict[Tuple[str, str], List[Any]] = defaultdict(list)
    for iv in intervals:
        key = (iv.subject, iv.behavior)
        if abs(iv.end - iv.start) <= eps:
            point_tiers[key].append(iv)
        else:
            state_tiers[key].append(iv)

    tier_blocks: List[str] = []
    tier_idx = 0

    for (subj, beh), ivs in sorted(state_tiers.items()):
        tier_idx += 1
        ordered = sorted(ivs, key=lambda x: (x.start, x.end))
        segs: List[Tuple[float, float, str]] = []
        cursor = t_min
        for iv in ordered:
            s = max(cursor, min(t_max, iv.start))
            e = max(s, min(t_max, iv.end))
            if e <= s + eps:
                continue
            if s > cursor + eps:
                segs.append((cursor, s, ""))
            lbl = _behavior_token(
                beh, iv.modifiers, include_modifiers=include_modifiers
            )
            segs.append((s, e, lbl))
            cursor = e
        if cursor < t_max - eps or not segs:
            segs.append((cursor, t_max, ""))

        tier_name = f"{subj} | {beh}"
        lines = [
            f"    item [{tier_idx}]:",
            '        class = "IntervalTier"',
            f'        name = "{_praat_escape(tier_name)}"',
            f"        xmin = {t_min:.6f}",
            f"        xmax = {t_max:.6f}",
            f"        intervals: size = {len(segs)}",
        ]
        for s_i, (s_val, e_val, txt) in enumerate(segs, start=1):
            lines.extend(
                [
                    f"        intervals [{s_i}]:",
                    f"            xmin = {s_val:.6f}",
                    f"            xmax = {e_val:.6f}",
                    f'            text = "{_praat_escape(txt)}"',
                ]
            )
        tier_blocks.append("\n".join(lines))

    for (subj, beh), pts in sorted(point_tiers.items()):
        tier_idx += 1
        ordered = sorted(pts, key=lambda x: x.start)
        tier_name = f"{subj} | {beh}"
        lines = [
            f"    item [{tier_idx}]:",
            '        class = "TextTier"',
            f'        name = "{_praat_escape(tier_name)}"',
            f"        xmin = {t_min:.6f}",
            f"        xmax = {t_max:.6f}",
            f"        points: size = {len(ordered)}",
        ]
        for p_i, pt in enumerate(ordered, start=1):
            lbl = _behavior_token(
                beh, pt.modifiers, include_modifiers=include_modifiers
            )
            lines.extend(
                [
                    f"        points [{p_i}]:",
                    f"            number = {pt.start:.6f}",
                    f'            mark = "{_praat_escape(lbl)}"',
                ]
            )
        tier_blocks.append("\n".join(lines))

    header = [
        'File type = "ooTextFile"',
        'Object class = "TextGrid"',
        "",
        f"xmin = {t_min:.6f}",
        f"xmax = {t_max:.6f}",
        f"tiers? {'<exists>' if tier_blocks else '<absent>'}",
        f"size = {len(tier_blocks)}",
        "item []:",
    ]
    return "\n".join(header + tier_blocks) + "\n"


def write_praat_textgrid(
    rows: Iterable[ParsedEventRow | Mapping[str, object]],
    path: Path | str,
    *,
    xmin: Optional[float] = None,
    xmax: Optional[float] = None,
    include_modifiers: bool = True,
) -> Path:
    """Atomically write behavior events as a Praat ``.TextGrid`` file."""
    dst = Path(path)
    text = export_praat_textgrid(
        rows,
        xmin=xmin,
        xmax=xmax,
        include_modifiers=include_modifiers,
    )
    atomic_write_text(dst, text, encoding="utf-8")
    return dst


_PRAAT_MOD_RE = re.compile(r"^(.*?)\s*\(([^()]+)\)\s*$")


def _parse_praat_label(
    raw_text: str, tier_name: str, default_subject: str
) -> Tuple[str, str, Tuple[str, ...]]:
    text = raw_text.replace('""', '"').strip()
    tname = tier_name.replace('""', '"').strip()
    mods: Tuple[str, ...] = ()
    m = _PRAAT_MOD_RE.match(text)
    if m:
        beh_part = m.group(1).strip()
        mod_part = m.group(2).strip()
        mods = tuple(p.strip() for p in re.split(r"[|,;]", mod_part) if p.strip())
    else:
        beh_part = text

    if " | " in tname:
        subj_part, tier_beh = [p.strip() for p in tname.split(" | ", 1)]
        subj = subj_part or default_subject
        beh = beh_part or tier_beh
    else:
        subj = tname or default_subject
        beh = beh_part
    return subj, beh, mods


def read_praat_textgrid(
    source: Path | str,
    *,
    default_subject: str = DEFAULT_SUBJECT_LABEL,
) -> List[ParsedEventRow]:
    """Parse a standard Praat ``ooTextFile`` TextGrid into :class:`ParsedEventRow` records."""
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Praat TextGrid file not found: {path}")
    content = path.read_text(encoding="utf-8-sig")
    if "TextGrid" not in content:
        from annolid.behavior.boris_io import BorisIOError

        raise BorisIOError(f"File '{path}' does not appear to be a Praat TextGrid.")

    rows: List[ParsedEventRow] = []
    # Split on top-level tier items: `item [N]:`
    item_splits = re.split(r"(?m)^\s*item\s*\[\d+\]\s*:\s*$", content)
    line_counter = 1
    for block in item_splits[1:]:
        cls_m = re.search(r'class\s*=\s*"((?:[^"]|"")*)"', block)
        name_m = re.search(r'name\s*=\s*"((?:[^"]|"")*)"', block)
        if not cls_m:
            continue
        tier_cls = cls_m.group(1).strip()
        tier_name = name_m.group(1).strip() if name_m else default_subject

        if tier_cls == "IntervalTier":
            iv_pattern = re.compile(
                r"intervals\s*\[\d+\]\s*:\s*"
                r"xmin\s*=\s*([-+0-9.eE]+)\s*"
                r"xmax\s*=\s*([-+0-9.eE]+)\s*"
                r'text\s*=\s*"((?:[^"]|"")*)"',
                re.DOTALL,
            )
            for match in iv_pattern.finditer(block):
                s_val = parse_recording_seconds(match.group(1))
                e_val = parse_recording_seconds(match.group(2))
                raw_txt = match.group(3).strip()
                if not raw_txt or s_val is None or e_val is None:
                    continue
                subj, beh, mods = _parse_praat_label(
                    raw_txt, tier_name, default_subject
                )
                if not beh:
                    continue
                rows.append(
                    ParsedEventRow(
                        line_number=line_counter,
                        recording_time=s_val,
                        raw_recording_time=f"{s_val:.6f}",
                        trial_time=s_val,
                        subject=subj,
                        has_explicit_subject=bool(subj),
                        behavior=beh,
                        raw_event="START",
                        event_kind="start",
                        modifiers=mods,
                    )
                )
                line_counter += 1
                rows.append(
                    ParsedEventRow(
                        line_number=line_counter,
                        recording_time=e_val,
                        raw_recording_time=f"{e_val:.6f}",
                        trial_time=e_val,
                        subject=subj,
                        has_explicit_subject=bool(subj),
                        behavior=beh,
                        raw_event="STOP",
                        event_kind="end",
                        modifiers=mods,
                    )
                )
                line_counter += 1
        elif tier_cls == "TextTier":
            pt_pattern = re.compile(
                r"points\s*\[\d+\]\s*:\s*"
                r"(?:number|time)\s*=\s*([-+0-9.eE]+)\s*"
                r'mark\s*=\s*"((?:[^"]|"")*)"',
                re.DOTALL,
            )
            for match in pt_pattern.finditer(block):
                t_val = parse_recording_seconds(match.group(1))
                raw_mark = match.group(2).strip()
                if not raw_mark or t_val is None:
                    continue
                subj, beh, mods = _parse_praat_label(
                    raw_mark, tier_name, default_subject
                )
                if not beh:
                    continue
                rows.append(
                    ParsedEventRow(
                        line_number=line_counter,
                        recording_time=t_val,
                        raw_recording_time=f"{t_val:.6f}",
                        trial_time=t_val,
                        subject=subj,
                        has_explicit_subject=bool(subj),
                        behavior=beh,
                        raw_event="POINT",
                        event_kind="point",
                        modifiers=mods,
                    )
                )
                line_counter += 1

    rows.sort(
        key=lambda r: (
            float(r.recording_time or 0.0),
            0 if r.event_kind == "end" else 1,
            r.line_number,
        )
    )
    return rows


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(float(seconds) * 1000.0)))
    ms = ms_total % 1000
    s_total = ms_total // 1000
    sec = s_total % 60
    m_total = s_total // 60
    minutes = m_total % 60
    hours = m_total // 60
    return f"{hours:02d}:{minutes:02d}:{sec:02d},{ms:03d}"


def export_events_srt(
    rows: Iterable[ParsedEventRow | Mapping[str, object]],
    *,
    point_duration_s: float = 1.0,
    include_subject: bool = True,
    include_modifiers: bool = True,
    include_comment: bool = True,
    default_subject: str = DEFAULT_SUBJECT_LABEL,
) -> str:
    """Export coded behavior events as SubRip (``.srt``) video subtitles (BORIS parity)."""
    from annolid.behavior.time_budget import extract_behavior_intervals

    pt_dur = max(0.05, float(point_duration_s))
    parsed = _normalize_event_stream(rows, default_subject=default_subject)
    intervals, _ = extract_behavior_intervals(parsed)
    ordered = sorted(
        intervals, key=lambda iv: (iv.start, iv.end, iv.subject, iv.behavior)
    )

    blocks: List[str] = []
    eps = 1e-9
    for idx, iv in enumerate(ordered, start=1):
        is_point = abs(iv.end - iv.start) <= eps
        s_t = max(0.0, iv.start)
        e_t = s_t + pt_dur if is_point else max(s_t + 0.05, iv.end)

        head_parts: List[str] = []
        if include_subject and iv.subject:
            head_parts.append(f"[{iv.subject}]")
        beh_text = _behavior_token(
            iv.behavior, iv.modifiers, include_modifiers=include_modifiers
        )
        if is_point:
            beh_text = f"{beh_text} (POINT)"
        head_parts.append(beh_text)
        caption_lines = [" ".join(head_parts)]
        if include_comment and iv.comment:
            caption_lines.append(iv.comment)

        blocks.append(
            "\n".join(
                [
                    str(idx),
                    f"{_format_srt_timestamp(s_t)} --> {_format_srt_timestamp(e_t)}",
                    *caption_lines,
                ]
            )
        )
    return ("\n\n".join(blocks) + "\n") if blocks else ""


def write_events_srt(
    rows: Iterable[ParsedEventRow | Mapping[str, object]],
    path: Path | str,
    *,
    point_duration_s: float = 1.0,
    include_subject: bool = True,
    include_modifiers: bool = True,
    include_comment: bool = True,
) -> Path:
    """Atomically write behavior events as a SubRip (``.srt``) subtitle file."""
    dst = Path(path)
    srt_text = export_events_srt(
        rows,
        point_duration_s=point_duration_s,
        include_subject=include_subject,
        include_modifiers=include_modifiers,
        include_comment=include_comment,
    )
    atomic_write_text(dst, srt_text, encoding="utf-8")
    return dst


def _sdis_code(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw or "").strip()).strip("_")
    return cleaned or "event"


def export_sdis(
    rows: Iterable[ParsedEventRow | Mapping[str, object]],
    *,
    observation_id: str = "Observation_1",
    include_modifiers: bool = False,
    default_subject: str = DEFAULT_SUBJECT_LABEL,
) -> str:
    """Export behavior events in SDIS (Sequential Data Interchange Standard) Timed format for GSEQ."""
    from annolid.behavior.time_budget import extract_behavior_intervals

    parsed = _normalize_event_stream(rows, default_subject=default_subject)
    intervals, _ = extract_behavior_intervals(parsed)

    eps = 1e-9
    by_subj: Dict[str, List[Any]] = defaultdict(list)
    codes_seen: set[str] = set()
    for iv in intervals:
        by_subj[iv.subject].append(iv)
        tok = _behavior_token(
            iv.behavior, iv.modifiers, include_modifiers=include_modifiers
        )
        codes_seen.add(_sdis_code(tok))

    lines: List[str] = [
        "Timed",
        f"% Annolid SDIS export for observation: {observation_id}",
    ]
    if codes_seen:
        lines.append(f"({' '.join(sorted(codes_seen))});")

    for subj, subj_ivs in sorted(by_subj.items()):
        ordered = sorted(subj_ivs, key=lambda iv: (iv.start, iv.end, iv.behavior))
        lines.append(f"% Subject: {subj}")
        entries: List[str] = []
        for iv in ordered:
            tok = _behavior_token(
                iv.behavior, iv.modifiers, include_modifiers=include_modifiers
            )
            code = _sdis_code(tok)
            if abs(iv.end - iv.start) <= eps:
                entries.append(f"{code},{iv.start:.3f}")
            else:
                entries.append(f"{code},{iv.start:.3f}-{iv.end:.3f}")
        lines.append(" ".join(entries) + " /")

    return "\n".join(lines) + "\n"


def write_sdis(
    rows: Iterable[ParsedEventRow | Mapping[str, object]],
    path: Path | str,
    *,
    observation_id: str = "Observation_1",
    include_modifiers: bool = False,
) -> Path:
    """Atomically write behavior events as an SDIS (``.sds``) file for GSEQ."""
    dst = Path(path)
    atomic_write_text(
        dst,
        export_sdis(
            rows, observation_id=observation_id, include_modifiers=include_modifiers
        ),
        encoding="utf-8",
    )
    return dst


def build_synthetic_time_budget(
    observations: Sequence[BorisObservation],
    *,
    schema: Optional[ProjectSchema] = None,
    session_duration: Optional[float] = None,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    exclude_behaviors: Optional[Sequence[str]] = None,
    include_modifiers: bool = False,
    time_bin_s: Optional[float] = None,
) -> Tuple[List[str], List[List[Any]]]:
    """Build a BORIS Synthetic Time Budget wide table across observations.

    Produces one row per ``(Observation id, Subject[, Time bin])`` with independent
    variable columns followed by side-by-side per-behavior metrics
    (occurrences, total duration in seconds, and % of session/bin), ready for direct
    spreadsheet / Prism / R / SPSS analysis without pivoting.
    """
    from annolid.behavior.time_budget import (
        compute_binned_time_budget,
        extract_behavior_intervals,
        summarize_intervals,
    )

    iv_keys_set: List[str] = []
    if schema is not None:
        for iv in schema.independent_variables:
            key = iv.name or iv.id
            if key and key not in iv_keys_set:
                iv_keys_set.append(key)
    for obs in observations:
        for k in obs.independent_variables.keys():
            if k not in iv_keys_set:
                iv_keys_set.append(k)

    beh_keys_set: set[str] = set()
    if schema is not None and not include_modifiers:
        for b in schema.behaviors:
            if b.code:
                beh_keys_set.add(b.code)
    excl_set = {str(b).strip() for b in (exclude_behaviors or ()) if str(b).strip()}

    if time_bin_s is not None and float(time_bin_s) > 0.0:
        bin_w = float(time_bin_s)
        per_row_binned: List[
            Tuple[BorisObservation, str, float, float, Dict[str, Tuple[int, float]]]
        ] = []
        for obs in observations:
            intervals, _ = extract_behavior_intervals(obs.events)
            binned = compute_binned_time_budget(
                intervals,
                bin_w,
                start_time=start_time,
                end_time=end_time,
                include_modifiers=include_modifiers,
            )
            grouped: Dict[Tuple[str, float, float], Dict[str, Tuple[int, float]]] = (
                defaultdict(dict)
            )
            for b_row in binned:
                if b_row.behavior in excl_set:
                    continue
                b_key = _behavior_token(
                    b_row.behavior,
                    b_row.modifiers,
                    include_modifiers=include_modifiers,
                )
                beh_keys_set.add(b_key)
                grouped[(b_row.subject, b_row.bin_start, b_row.bin_end)][b_key] = (
                    int(b_row.occurrences),
                    float(b_row.duration),
                )
            for (subj, bs, be), metrics_map in sorted(grouped.items()):
                per_row_binned.append((obs, subj, bs, be, metrics_map))

        behaviors_ordered = sorted(beh_keys_set - excl_set)
        headers = [
            "Observation id",
            "Subject",
            "Bin start (s)",
            "Bin end (s)",
            *iv_keys_set,
        ]
        for b in behaviors_ordered:
            headers.extend(
                [f"{b}: occurrences", f"{b}: duration (s)", f"{b}: % of bin"]
            )
        rows_out: List[List[Any]] = []
        for obs, subj, bs, be, metrics_map in per_row_binned:
            bin_span = max(1e-9, be - bs)
            rec: List[Any] = [
                obs.observation_id,
                subj,
                round(bs, 6),
                round(be, 6),
                *[obs.independent_variables.get(k, "") for k in iv_keys_set],
            ]
            for b in behaviors_ordered:
                occ, dur = metrics_map.get(b, (0, 0.0))
                pct = min(100.0, 100.0 * dur / bin_span)
                rec.extend([occ, round(dur, 6), round(pct, 4)])
            rows_out.append(rec)
        return headers, rows_out

    per_obs_rows: List[
        Tuple[BorisObservation, str, Dict[str, Tuple[int, float, float]]]
    ] = []
    for obs in observations:
        intervals, _ = extract_behavior_intervals(obs.events)
        summary = summarize_intervals(
            intervals,
            session_duration=session_duration,
            start_time=start_time,
            end_time=end_time,
            exclude_behaviors=exclude_behaviors,
            omit_excluded_rows=True,
            include_modifiers=include_modifiers,
        )
        by_subj: Dict[str, Dict[str, Tuple[int, float, float]]] = defaultdict(dict)
        for row in summary:
            b_key = _behavior_token(
                row.behavior, row.modifiers, include_modifiers=include_modifiers
            )
            beh_keys_set.add(b_key)
            by_subj[row.subject][b_key] = (
                int(row.occurrences),
                float(row.total_duration),
                float(row.percent_of_session),
            )
        if not by_subj:
            by_subj[DEFAULT_SUBJECT_LABEL] = {}
        for subj, metrics_map in sorted(by_subj.items()):
            per_obs_rows.append((obs, subj, metrics_map))

    behaviors_ordered = sorted(beh_keys_set - excl_set)
    headers = ["Observation id", "Subject", *iv_keys_set]
    for b in behaviors_ordered:
        headers.extend(
            [f"{b}: occurrences", f"{b}: total duration (s)", f"{b}: % of session"]
        )

    rows_out = []
    for obs, subj, metrics_map in per_obs_rows:
        rec = [
            obs.observation_id,
            subj,
            *[obs.independent_variables.get(k, "") for k in iv_keys_set],
        ]
        for b in behaviors_ordered:
            occ, dur, pct = metrics_map.get(b, (0, 0.0, 0.0))
            rec.extend([occ, round(dur, 6), round(pct, 4)])
        rows_out.append(rec)
    return headers, rows_out


def write_synthetic_time_budget_csv(
    observations: Sequence[BorisObservation],
    path: Path | str,
    *,
    schema: Optional[ProjectSchema] = None,
    session_duration: Optional[float] = None,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    exclude_behaviors: Optional[Sequence[str]] = None,
    include_modifiers: bool = False,
    time_bin_s: Optional[float] = None,
    delimiter: Optional[str] = None,
) -> Path:
    """Atomically write a BORIS Synthetic Time Budget wide CSV/TSV."""
    out = Path(path)
    delim = delimiter or ("\t" if out.suffix.lower() == ".tsv" else ",")
    headers, data_rows = build_synthetic_time_budget(
        observations,
        schema=schema,
        session_duration=session_duration,
        start_time=start_time,
        end_time=end_time,
        exclude_behaviors=exclude_behaviors,
        include_modifiers=include_modifiers,
        time_bin_s=time_bin_s,
    )
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=delim)
    writer.writerow(headers)
    for rec in data_rows:
        writer.writerow(rec)
    atomic_write_text(out, buf.getvalue(), encoding="utf-8")
    return out
