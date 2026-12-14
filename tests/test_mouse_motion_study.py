"""Opt-in integration checks against Blender's actual exports and offline viewer."""

import csv
import json
import math
import os
from pathlib import Path
import struct
import sys

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.environ.get("ANNOLID_MOUSE_STUDY_DIR"),
        reason="Generate the three animated GLBs and set ANNOLID_MOUSE_STUDY_DIR",
    ),
]
COATS = ("agouti", "c57bl6", "balbc")


@pytest.fixture
def study():
    return Path(os.environ["ANNOLID_MOUSE_STUDY_DIR"]).resolve()


@pytest.mark.parametrize("coat", COATS)
def test_groom_and_cyclic_bone_tracks(study, coat):
    path = study / f"{coat}.glb"
    with path.open("rb") as src:
        magic, version, size, length, chunk = struct.unpack("<4sIII4s", src.read(20))
        assert (magic, version, size, chunk) == (
            b"glTF",
            2,
            path.stat().st_size,
            b"JSON",
        )
        doc = json.loads(src.read(length))
        offset = src.tell() + 8

        def samples(index, width):
            accessor = doc["accessors"][index]
            view = doc["bufferViews"][accessor["bufferView"]]
            assert accessor["componentType"] == 5126
            src.seek(offset + view.get("byteOffset", 0) + accessor.get("byteOffset", 0))
            return list(
                struct.iter_unpack(
                    f"<{width}f", src.read(4 * width * accessor["count"])
                )
            )

        nodes = {node["name"]: node for node in doc["nodes"]}
        assert len(doc["skins"][0]["joints"]) == 32
        assert sum(k.startswith("kp_") for k in nodes) == 14
        for name in ("Field_coat", "Whiskers"):
            mesh = doc["meshes"][nodes[name]["mesh"]]
            assert {"COLOR_0", "JOINTS_0", "WEIGHTS_0", "NORMAL"} <= mesh["primitives"][
                0
            ]["attributes"].keys()
        (clip,) = doc["animations"]
        moved = set()
        for channel in clip["channels"]:
            if channel["target"]["path"] != "rotation":
                continue
            name = doc["nodes"][channel["target"]["node"]]["name"]
            sampler = clip["samplers"][channel["sampler"]]
            rotations = samples(sampler["output"], 4)
            assert rotations[0] == pytest.approx(rotations[-1], abs=1e-6)
            if any(math.dist(q, rotations[0]) > 0.01 for q in rotations):
                moved.add(name)
                times = samples(sampler["input"], 1)
                assert [t[0] for t in times] == pytest.approx(
                    [i / 30 for i in range(121)]
                )
        assert {
            "neck",
            "head",
            "sweep.L",
            "sweep.R",
            "ear.L",
            "ear.R",
            "tail_10",
        } <= moved


def test_offline_study_controls_and_landmarks(study, tmp_path):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="chromium",
            args=["--use-angle=metal", "--enable-gpu"]
            if sys.platform == "darwin"
            else [],
        )
        page = browser.new_page(offline=True, viewport={"width": 1100, "height": 700})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((study / "Mouse Study.html").as_uri())
        page.wait_for_selector("canvas[data-model=agouti]")
        page.wait_for_function("document.querySelector('#time').valueAsNumber > 0")
        page.click("#play")
        assert page.inner_text("#play") == "Play"
        page.locator("#time").fill("1.25")
        assert page.inner_text("#clock") == "1.25 s"
        page.click("#macro")
        for key in ("coat", "markers", "orbit"):
            el = page.locator("#" + key)
            before = el.get_attribute("aria-pressed")
            el.click()
            assert el.get_attribute("aria-pressed") != before
            el.click()
        page.click("#whole")
        for coat in COATS:
            page.select_option("#strain", coat)
            page.wait_for_selector(f"canvas[data-model={coat}]")
            assert page.inner_text("#clock") == "1.25 s"
            with page.expect_download() as pending:
                page.click("#download")
            path = tmp_path / f"{coat}.csv"
            pending.value.save_as(path)
            with path.open(encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            assert len(rows) == 120
            assert len(rows[0]) == 44
            for i, row in enumerate(rows):
                assert int(row["frame"]) == i
                assert float(row["time_s"]) == pytest.approx(i / 30, abs=1e-8)
                assert all(math.isfinite(float(value)) for value in row.values())
            for field in rows[0]:
                values = [float(row[field]) for row in rows]
                if "paw_" in field:
                    assert max(values) - min(values) < 1e-6
                if field in {"kp_nose_x_m", "kp_tail_tip_x_m"}:
                    assert max(values) - min(values) > 0.005
        page.click("#play")
        page.wait_for_function("document.querySelector('#time').valueAsNumber !== 1.25")
        assert not errors
        browser.close()
