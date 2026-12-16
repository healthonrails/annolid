#!/usr/bin/env python3
"""Generate a Shields.io endpoint JSON badge and Markdown summary from coverage output.

Uses Python's standard library only so it can run directly in CI jobs without
extra packaging dependencies. Supports Cobertura XML (``coverage xml``) and
coverage.py JSON (``coverage json``) inputs.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
from typing import Dict, List, Sequence, Tuple
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class PackageCoverage:
    """Aggregated line coverage for a top-level package group."""

    name: str
    lines_covered: int
    lines_valid: int

    @property
    def percent(self) -> float:
        if self.lines_valid <= 0:
            return 0.0
        return (self.lines_covered / self.lines_valid) * 100.0


@dataclass(frozen=True)
class CoverageSummary:
    """Overall coverage metrics plus per-subpackage breakdown."""

    percent: float
    lines_covered: int
    lines_valid: int
    packages: Tuple[PackageCoverage, ...] = ()


def coverage_color(percent: float) -> str:
    """Map a coverage percentage [0, 100] to a standard Shields.io badge color."""
    if percent >= 90.0:
        return "brightgreen"
    if percent >= 80.0:
        return "green"
    if percent >= 70.0:
        return "yellowgreen"
    if percent >= 60.0:
        return "yellow"
    if percent >= 50.0:
        return "orange"
    return "red"


def _clamp_percent(value: float) -> float:
    return max(0.0, min(100.0, float(value)))


def _top_level_group(filename: str) -> str:
    """Collapse a source file path into a top-level package bucket (e.g. ``annolid.gui``)."""
    normalized = filename.replace("\\", "/").lstrip("./")
    marker = "annolid/"
    if marker in normalized:
        normalized = normalized[normalized.rindex(marker) + len(marker) :]
    parts = [part for part in normalized.split("/") if part]
    if not parts or (len(parts) == 1 and parts[0].endswith(".py")):
        return "annolid (root)"
    return f"annolid.{parts[0]}"


def parse_cobertura_xml(xml_path: Path) -> CoverageSummary:
    """Parse a Cobertura XML report produced by ``coverage xml`` / ``pytest-cov``."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    if root.tag != "coverage":
        raise ValueError(
            f"Expected <coverage> root element in {xml_path}, got <{root.tag}>."
        )

    lines_covered_attr = root.attrib.get("lines-covered")
    lines_valid_attr = root.attrib.get("lines-valid")
    line_rate_attr = root.attrib.get("line-rate")

    lines_covered = int(lines_covered_attr) if lines_covered_attr is not None else 0
    lines_valid = int(lines_valid_attr) if lines_valid_attr is not None else 0

    if lines_valid > 0:
        percent = _clamp_percent((lines_covered / lines_valid) * 100.0)
    elif line_rate_attr is not None:
        percent = _clamp_percent(float(line_rate_attr) * 100.0)
    else:
        raise ValueError(
            f"Cobertura XML {xml_path} is missing both 'lines-valid' and 'line-rate' attributes."
        )

    grouped: Dict[str, List[int]] = {}
    for cls_elem in root.findall(".//class"):
        filename = cls_elem.attrib.get("filename", "")
        if not filename:
            continue
        group = _top_level_group(filename)
        bucket = grouped.setdefault(group, [0, 0])
        for line_elem in cls_elem.findall("./lines/line"):
            hits = int(line_elem.attrib.get("hits", "0"))
            bucket[1] += 1
            if hits > 0:
                bucket[0] += 1

    packages = tuple(
        PackageCoverage(name=name, lines_covered=counts[0], lines_valid=counts[1])
        for name, counts in sorted(grouped.items())
        if counts[1] > 0
    )
    return CoverageSummary(
        percent=percent,
        lines_covered=lines_covered,
        lines_valid=lines_valid,
        packages=packages,
    )


def parse_coverage_json(json_path: Path) -> CoverageSummary:
    """Parse a JSON report produced by ``coverage json``."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    totals = data.get("totals")
    if not isinstance(totals, dict):
        raise ValueError(f"Coverage JSON {json_path} is missing a 'totals' object.")

    lines_covered = int(totals.get("covered_lines", 0))
    lines_valid = int(totals.get("num_statements", 0))
    if "percent_covered" in totals:
        percent = _clamp_percent(float(totals["percent_covered"]))
    elif lines_valid > 0:
        percent = _clamp_percent((lines_covered / lines_valid) * 100.0)
    else:
        percent = 0.0

    grouped: Dict[str, List[int]] = {}
    files = data.get("files")
    if isinstance(files, dict):
        for filename, file_info in files.items():
            if not isinstance(file_info, dict):
                continue
            summary = file_info.get("summary")
            if not isinstance(summary, dict):
                continue
            covered = int(summary.get("covered_lines", 0))
            valid = int(summary.get("num_statements", 0))
            if valid <= 0:
                continue
            group = _top_level_group(str(filename))
            bucket = grouped.setdefault(group, [0, 0])
            bucket[0] += covered
            bucket[1] += valid

    packages = tuple(
        PackageCoverage(name=name, lines_covered=counts[0], lines_valid=counts[1])
        for name, counts in sorted(grouped.items())
        if counts[1] > 0
    )
    return CoverageSummary(
        percent=percent,
        lines_covered=lines_covered,
        lines_valid=lines_valid,
        packages=packages,
    )


def build_badge_payload(
    summary: CoverageSummary,
    *,
    label: str = "coverage",
    decimals: int = 1,
) -> Dict[str, object]:
    """Build a Shields.io endpoint badge payload."""
    pct = _clamp_percent(summary.percent)
    return {
        "schemaVersion": 1,
        "label": label,
        "message": f"{pct:.{decimals}f}%",
        "color": coverage_color(pct),
    }


def render_markdown_summary(summary: CoverageSummary, *, decimals: int = 1) -> str:
    """Render a concise Markdown report suitable for ``$GITHUB_STEP_SUMMARY``."""
    lines = [
        "## Code Coverage Summary",
        "",
        f"- **Line coverage:** `{summary.percent:.{decimals}f}%` "
        f"({summary.lines_covered:,} / {summary.lines_valid:,} statements)",
        "- **Scope:** `annolid/` (vendored third-party trees excluded per `pyproject.toml`)",
    ]
    if summary.packages:
        lines.extend(
            [
                "",
                "| Package | Covered | Statements | Coverage |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for pkg in sorted(
            summary.packages,
            key=lambda item: (-item.lines_valid, item.name),
        ):
            lines.append(
                f"| `{pkg.name}` | {pkg.lines_covered:,} | {pkg.lines_valid:,} | "
                f"{pkg.percent:.{decimals}f}% |"
            )
    lines.append("")
    return "\n".join(lines)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a Shields.io endpoint JSON badge from coverage XML or JSON."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--xml",
        type=Path,
        help="Path to Cobertura coverage.xml generated by coverage/pytest-cov.",
    )
    source_group.add_argument(
        "--json",
        type=Path,
        dest="json_in",
        help="Path to coverage.json generated by `coverage json`.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination path for the Shields.io endpoint JSON file.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional destination path for a Markdown coverage summary.",
    )
    parser.add_argument(
        "--label",
        default="coverage",
        help="Badge left-hand label (default: coverage).",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=1,
        help="Decimal places in the rendered percentage (default: 1).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.decimals < 0 or args.decimals > 3:
        parser.error("--decimals must be between 0 and 3.")

    summary = (
        parse_cobertura_xml(args.xml)
        if args.xml is not None
        else parse_coverage_json(args.json_in)
    )
    payload = build_badge_payload(summary, label=args.label, decimals=args.decimals)
    _atomic_write_text(args.out, json.dumps(payload, indent=2) + "\n")

    if args.summary_out is not None:
        _atomic_write_text(
            args.summary_out,
            render_markdown_summary(summary, decimals=args.decimals),
        )

    print(
        f"Coverage badge written to {args.out}: "
        f"{payload['label']}={payload['message']} ({payload['color']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
