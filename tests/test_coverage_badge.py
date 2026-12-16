"""Tests for coverage badge generation, CI coverage wiring, and README integrity."""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import generate_coverage_badge as badge  # noqa: E402


SAMPLE_COBERTURA_XML = """<?xml version="1.0" ?>
<coverage version="7.6.0" lines-valid="100" lines-covered="76" line-rate="0.76">
  <packages>
    <package name="gui" line-rate="0.75">
      <classes>
        <class name="app.py" filename="gui/app.py">
          <lines>
            <line number="1" hits="1"/>
            <line number="2" hits="1"/>
            <line number="3" hits="1"/>
            <line number="4" hits="0"/>
          </lines>
        </class>
      </classes>
    </package>
    <package name="services" line-rate="1.0">
      <classes>
        <class name="tracking.py" filename="/home/runner/work/annolid/annolid/annolid/services/tracking.py">
          <lines>
            <line number="10" hits="2"/>
            <line number="11" hits="1"/>
          </lines>
        </class>
      </classes>
    </package>
    <package name="root" line-rate="1.0">
      <classes>
        <class name="version.py" filename="version.py">
          <lines>
            <line number="1" hits="1"/>
          </lines>
        </class>
      </classes>
    </package>
    <package name="domain" line-rate="0.5">
      <classes>
        <class name="models.py" filename="annolid\\domain\\models.py">
          <lines>
            <line number="1" hits="1"/>
            <line number="2" hits="0"/>
          </lines>
        </class>
      </classes>
    </package>
  </packages>
</coverage>
"""


@pytest.mark.parametrize(
    ("percent", "expected_color"),
    [
        (0.0, "red"),
        (49.9, "red"),
        (50.0, "orange"),
        (59.9, "orange"),
        (60.0, "yellow"),
        (69.9, "yellow"),
        (70.0, "yellowgreen"),
        (79.9, "yellowgreen"),
        (80.0, "green"),
        (89.9, "green"),
        (90.0, "brightgreen"),
        (100.0, "brightgreen"),
    ],
)
def test_coverage_color_thresholds(percent: float, expected_color: str) -> None:
    assert badge.coverage_color(percent) == expected_color


def test_parse_cobertura_xml_groups_packages_and_handles_ci_paths(
    tmp_path: Path,
) -> None:
    xml_path = tmp_path / "coverage.xml"
    xml_path.write_text(SAMPLE_COBERTURA_XML, encoding="utf-8")

    summary = badge.parse_cobertura_xml(xml_path)
    assert summary.percent == pytest.approx(76.0)
    assert summary.lines_covered == 76
    assert summary.lines_valid == 100

    by_name = {pkg.name: pkg for pkg in summary.packages}
    assert set(by_name) == {
        "annolid (root)",
        "annolid.domain",
        "annolid.gui",
        "annolid.services",
    }
    assert by_name["annolid.gui"].lines_covered == 3
    assert by_name["annolid.gui"].lines_valid == 4
    assert by_name["annolid.services"].percent == pytest.approx(100.0)
    assert by_name["annolid.domain"].percent == pytest.approx(50.0)
    assert by_name["annolid (root)"].lines_valid == 1


def test_parse_cobertura_xml_line_rate_fallback_and_validation(tmp_path: Path) -> None:
    rate_only = tmp_path / "rate_only.xml"
    rate_only.write_text('<coverage line-rate="0.8245" />', encoding="utf-8")
    summary = badge.parse_cobertura_xml(rate_only)
    assert summary.percent == pytest.approx(82.45)

    bad_root = tmp_path / "bad.xml"
    bad_root.write_text("<report />", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected <coverage>"):
        badge.parse_cobertura_xml(bad_root)

    missing_attrs = tmp_path / "empty.xml"
    missing_attrs.write_text("<coverage />", encoding="utf-8")
    with pytest.raises(ValueError, match="missing both"):
        badge.parse_cobertura_xml(missing_attrs)


def test_parse_coverage_json_and_cli_end_to_end(tmp_path: Path) -> None:
    cov_json = tmp_path / "coverage.json"
    cov_json.write_text(
        json.dumps(
            {
                "totals": {
                    "covered_lines": 815,
                    "num_statements": 1000,
                    "percent_covered": 81.5,
                },
                "files": {
                    "annolid/gui/app.py": {
                        "summary": {"covered_lines": 400, "num_statements": 500}
                    },
                    "annolid/version.py": {
                        "summary": {"covered_lines": 15, "num_statements": 15}
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    badge_out = tmp_path / "badges" / "coverage.json"
    summary_out = tmp_path / "badges" / "summary.md"

    rc = badge.main(
        [
            "--json",
            str(cov_json),
            "--out",
            str(badge_out),
            "--summary-out",
            str(summary_out),
        ]
    )
    assert rc == 0

    payload = json.loads(badge_out.read_text(encoding="utf-8"))
    assert payload == {
        "schemaVersion": 1,
        "label": "coverage",
        "message": "81.5%",
        "color": "green",
    }
    markdown = summary_out.read_text(encoding="utf-8")
    assert "## Code Coverage Summary" in markdown
    assert "`81.5%`" in markdown
    assert "`annolid.gui`" in markdown
    assert "`annolid (root)`" in markdown


def test_build_badge_payload_clamps_bounds() -> None:
    low = badge.build_badge_payload(
        badge.CoverageSummary(percent=-5.0, lines_covered=0, lines_valid=10)
    )
    high = badge.build_badge_payload(
        badge.CoverageSummary(percent=105.0, lines_covered=10, lines_valid=10)
    )
    assert low["message"] == "0.0%"
    assert low["color"] == "red"
    assert high["message"] == "100.0%"
    assert high["color"] == "brightgreen"


def test_pyproject_and_ci_coverage_wiring() -> None:
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    cov_run = pyproject["tool"]["coverage"]["run"]
    assert cov_run["source"] == ["annolid"]
    omits = set(cov_run["omit"])
    for expected_vendored in (
        "*/annolid/detector/countgd/*",
        "*/annolid/detector/yolov5/*",
        "*/annolid/segmentation/SAM/*",
        "*/annolid/segmentation/cutie_vos/*",
        "*/annolid/segmentation/yolact/*",
        "*/annolid/segmentation/MEDIAR/*",
        "*/annolid/depth/video_depth_anything/*",
        "*/annolid/tracker/cowtracker/cowtracker/thirdparty/*",
    ):
        assert expected_vendored in omits

    ci = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "CI.yml").read_text(encoding="utf-8")
    )
    assert ci["permissions"] == {"contents": "read"}
    badge_job = ci["jobs"]["coverage-badge"]
    assert badge_job["permissions"] == {"contents": "write"}
    assert "refs/heads/main" in badge_job["if"]
    assert "build" in badge_job["needs"]


def _github_heading_slug(heading: str) -> str:
    text = heading.strip().lower()
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"\s+", "-", text)
    return text


def test_readme_links_anchors_badge_and_bibtex() -> None:
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    # Live self-hosted coverage badge points to the CI-published badges branch JSON.
    assert (
        "https://img.shields.io/endpoint?"
        "url=https://raw.githubusercontent.com/healthonrails/annolid/badges/coverage.json"
    ) in readme_text

    # Preserve BibTeX author records parsed by scripts/paper_kit.py.
    bibtex_blocks = re.findall(r"```bibtex(.*?)```", readme_text, flags=re.S)
    assert bibtex_blocks, "Expected BibTeX citation block in README.md"
    joined_bib = "\n".join(bibtex_blocks)
    for surname in ("Yang", "Cleland", "Forest", "Einhorn"):
        assert surname in joined_bib
    assert "2612.20160" in joined_bib
    assert "2403.18690" in joined_bib

    # Collect headings in README.md for internal anchor verification.
    readme_no_code = re.sub(r"```.*?```", "", readme_text, flags=re.S)
    readme_slugs = {
        _github_heading_slug(match.group(1))
        for match in re.finditer(r"^#{1,6}\s+(.+)$", readme_no_code, flags=re.M)
    }

    # Verify all local Markdown links and image paths resolve to real files/anchors.
    for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", readme_no_code):
        url = target.strip()
        if url.startswith(("http://", "https://", "mailto:")):
            continue
        if url.startswith("#"):
            assert url[1:] in readme_slugs, f"Broken internal README anchor: {url}"
            continue
        rel_path, _, anchor = url.partition("#")
        resolved = REPO_ROOT / rel_path
        assert resolved.exists(), f"Broken local README link: {url}"
        if anchor and resolved.is_file() and resolved.suffix == ".md":
            target_text = re.sub(
                r"```.*?```", "", resolved.read_text(encoding="utf-8"), flags=re.S
            )
            target_slugs = {
                _github_heading_slug(match.group(1))
                for match in re.finditer(r"^#{1,6}\s+(.+)$", target_text, flags=re.M)
            }
            assert anchor in target_slugs, f"Broken anchor {url} in {rel_path}"
