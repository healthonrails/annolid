#!/usr/bin/env python3
"""Compile the verified bundled Allen Mouse Mesoscale Connectome JSON asset
from Oh et al. (2014) Nature MOESM71, Harris et al. (2019) Nature hierarchy,
Allen CCFv3 structure ontology, and Steinmetz et al. (2019) CCFv3 centroids.

Outputs ``annolid/simulation/assets/mouse_brain/allen_mouse_connectome_v1.json``
with:
- ``core_38``: 38 strictly disjoint, zero-duplicate Steinmetz-aligned regions
  (merging laminar aliases ``SCig -> SCm`` and ``SCsg -> SCs``, excluding
  already-represented sibling leaves from ``TH`` and ``MB``, and zeroing Oh 2014
  injection-site diagonals BEFORE aggregation).
- ``whole_213``: complete 213-region Allen Oh (2014) connectome with curated
  Allen Brain Atlas ISH predominant neurotransmitter polarity (glutamate vs.
  GABA) and explicit flags for mixed/neuromodulatory nuclei.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from typing import Dict, List, Set, Tuple
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from annolid.utils.atomic_io import atomic_write_text  # noqa: E402
from scripts.fetch_mouse_neuroscience_datasets import (  # noqa: E402
    verify_pinned_sha256,
)

DEFAULT_DATA_ROOT = REPO_ROOT / "output" / "open_datasets" / "mouse_neuroscience"
DEFAULT_OUT_ASSET = (
    REPO_ROOT
    / "annolid"
    / "simulation"
    / "assets"
    / "mouse_brain"
    / "allen_mouse_connectome_v1.json"
)
MAX_ZIP_MEMBER_BYTES = 50 * 1024 * 1024

# Predominantly GABAergic projection nuclei curated against Allen CCFv3 lineage
# and Allen Brain Atlas Slc32a1/Gad1/Gad2 vs Slc17a6/Slc17a7 ISH expression.
# Note: TRS (triangular nucleus of septum) is predominantly glutamatergic to MHb
# and is explicitly excluded from GABA_EXACT.
GABA_EXACT: Set[str] = {
    # Basal ganglia, striatum, pallidum, septum, extended amygdala
    "SNr",
    "ZI",
    "RT",
    "GPe",
    "GPi",
    "CP",
    "ACB",
    "FS",
    "OT",
    "LS",
    "LSr",
    "LSc",
    "LSv",
    "SF",
    "SH",
    "CEA",
    "MEA",
    "IA",
    "SI",
    "MA",
    "NDB",
    "MS",
    "BST",
    "BAC",
    "PAL",
    "STR",
    "STRd",
    "STRv",
    "LSX",
    "sAMY",
    # Prethalamic, pretectal, midbrain & hindbrain GABAergic/glycinergic nuclei
    "LGv",
    "APN",
    "NOT",
    "IPN",
    "NI",
    "NLL",
    "SOC",
    # Predominantly GABAergic preoptic and hypothalamic projection nuclei
    "LPO",
    "MPO",
    "MPN",
    "MEPO",
    "AHN",
    "ARH",
    "SBPV",
    "DMH",
    "LHA",
}

# Explicitly non-GABAergic exceptions inside GABA-lineage parent paths
GLU_OVERRIDE: Set[str] = {"TRS"}

# Nuclei with prominent neuromodulatory (DA/5-HT/ACh) or mixed E/I projection pools.
# Kept with predominant net polarity for Dale-signed connectome modeling and tagged
# transparently in region metadata.
MIXED_OR_MODULATORY: Dict[str, str] = {
    "SNc": "dopaminergic_mixed",
    "VTA": "dopaminergic_gaba_glu_mixed",
    "DR": "serotonergic_mixed",
    "CLI": "serotonergic_mixed",
    "CS": "serotonergic_mixed",
    "RM": "serotonergic_mixed",
    "PPN": "cholinergic_gaba_glu_mixed",
    "MS": "cholinergic_gaba_glu_mixed",
    "NDB": "cholinergic_gaba_glu_mixed",
    "SI": "cholinergic_gaba_mixed",
    "MA": "cholinergic_gaba_mixed",
    "AMB": "cholinergic_motor_cranial",
    "V": "cholinergic_motor_cranial",
    "VII": "cholinergic_motor_cranial",
    "XII": "cholinergic_motor_cranial",
    "SCs": "mixed_glu_gaba_projection",
    "SCm": "mixed_glu_gaba_projection",
    "MRN": "mixed_glu_gaba_projection",
    "PAG": "mixed_glu_gaba_projection",
}

# Laminar Steinmetz sublabels merged into their exact Oh 2014 leaf region
# to eliminate duplicate nodes in core_38.
STEINMETZ_LAMINAR_MERGES: Dict[str, str] = {
    "SCig": "SCm",
    "SCsg": "SCs",
}

MAJOR_DIVISION_IDS: Dict[int, str] = {
    315: "Isocortex",
    698: "OLF",
    1089: "HPF",
    703: "CTXsp",
    477: "STR",
    803: "PAL",
    549: "TH",
    1097: "HY",
    313: "MB",
    771: "P",
    354: "MY",
    512: "CB",
}


def _safe_read_xml(zf: zipfile.ZipFile, member: str) -> ET.Element:
    info = zf.getinfo(member)
    if info.file_size > MAX_ZIP_MEMBER_BYTES:
        raise RuntimeError(
            f"ZIP member {member!r} exceeds size cap ({info.file_size} bytes)"
        )
    raw = zf.read(info)
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:
        raise RuntimeError(f"Unsafe XML DTD/ENTITY blocked in {member!r}")
    return ET.fromstring(raw)


def _resolve_sheet_targets(zf: zipfile.ZipFile) -> Dict[str, str]:
    ns_main = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    ns_rel = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    wb = _safe_read_xml(zf, "xl/workbook.xml")
    rels = _safe_read_xml(zf, "xl/_rels/workbook.xml.rels")
    rid_to_target: Dict[str, str] = {}
    for rel in rels:
        rid = rel.attrib.get("Id", "")
        tgt = rel.attrib.get("Target", "").lstrip("/")
        if rid and tgt:
            rid_to_target[rid] = tgt if tgt.startswith("xl/") else f"xl/{tgt}"
    name_to_path: Dict[str, str] = {}
    for sheet in wb.findall(".//s:sheet", ns_main):
        sname = sheet.attrib.get("name", "")
        rid = sheet.attrib.get(ns_rel, "")
        if sname and rid in rid_to_target:
            name_to_path[sname] = rid_to_target[rid]
    return name_to_path


def _parse_ooxml_row(
    row: ET.Element, sst: List[str], ns: Dict[str, str]
) -> Dict[int, str]:
    out: Dict[int, str] = {}
    for c in row.findall("s:c", ns):
        ref = c.attrib.get("r", "")
        col_str = "".join(ch for ch in ref if ch.isalpha())
        if not col_str:
            continue
        ci = 0
        for ch in col_str:
            ci = ci * 26 + (ord(ch.upper()) - ord("A") + 1)
        ci -= 1
        v = c.find("s:v", ns)
        if v is None or v.text is None:
            out[ci] = ""
        elif c.attrib.get("t") == "s":
            out[ci] = sst[int(v.text)]
        else:
            out[ci] = v.text
    return out


def parse_oh2014_xlsx(
    xlsx_path: Path,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zf:
        targets = _resolve_sheet_targets(zf)
        sst_root = _safe_read_xml(zf, "xl/sharedStrings.xml")
        sst = [
            "".join(t.text or "" for t in si.findall(".//s:t", ns))
            for si in sst_root.findall("s:si", ns)
        ]

        def read_sheet(sheet_name: str) -> Tuple[List[str], np.ndarray]:
            if sheet_name not in targets:
                raise KeyError(
                    f"Sheet {sheet_name!r} missing from {xlsx_path.name}: {sorted(targets)}"
                )
            sh = _safe_read_xml(zf, targets[sheet_name])
            rows = sh.findall(".//s:sheetData/s:row", ns)
            hdr = _parse_ooxml_row(rows[0], sst, ns)
            names = [hdr[j].strip() for j in range(1, max(hdr.keys()) + 1)]
            n = len(names)
            mat = np.zeros((n, n), dtype=np.float64)
            for ri, row in enumerate(rows[1 : n + 1]):
                d = _parse_ooxml_row(row, sst, ns)
                for cj in range(n):
                    raw = d.get(cj + 1, "")
                    try:
                        mat[ri, cj] = float(raw) if raw != "" else np.nan
                    except ValueError:
                        mat[ri, cj] = np.nan
            return names, mat

        names, W_ipsi = read_sheet("W_ipsi")
        _, P_ipsi = read_sheet("PValue_ipsi")
        _, W_contra = read_sheet("W_contra")
        _, P_contra = read_sheet("PValue_contra")
    return names, W_ipsi, P_ipsi, W_contra, P_contra


def parse_harris_hierarchy(xlsx_path: Path) -> Dict[str, float]:
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(xlsx_path) as zf:
        targets = _resolve_sheet_targets(zf)
        if "hierarchy_all_regions" not in targets:
            raise KeyError(
                f"Sheet 'hierarchy_all_regions' missing from {xlsx_path.name}"
            )
        sst_root = _safe_read_xml(zf, "xl/sharedStrings.xml")
        sst = [
            "".join(t.text or "" for t in si.findall(".//s:t", ns))
            for si in sst_root.findall("s:si", ns)
        ]
        sh = _safe_read_xml(zf, targets["hierarchy_all_regions"])
        rows = sh.findall(".//s:sheetData/s:row", ns)
        scores: Dict[str, float] = {}
        for row in rows[1:]:
            d = _parse_ooxml_row(row, sst, ns)
            region_name = d.get(0, "").strip()
            score_raw = d.get(7, "").strip()
            if region_name and score_raw:
                try:
                    scores[region_name] = float(score_raw)
                except ValueError:
                    continue
    agg = dict(scores)
    for parent, prefix in (
        ("ACA", "ACA"),
        ("ORB", "ORB"),
        ("SSp", "SSp"),
        ("RSP", "RSP"),
    ):
        kids = [v for k, v in scores.items() if k.startswith(prefix)]
        if kids:
            agg[parent] = float(np.mean(kids))
    return agg


def classify_region(acr: str, by_acr: dict) -> Tuple[float, str, str, str]:
    info = by_acr.get(acr, {})
    path = str(info.get("structure_id_path", ""))
    full_name = str(info.get("name", acr))
    division = "Other"
    for did, dname in MAJOR_DIVISION_IDS.items():
        if f"/{did}/" in path:
            division = dname
            break
    if acr in GLU_OVERRIDE:
        is_gaba = False
    else:
        is_gaba = (acr in GABA_EXACT) or any(
            gid in path
            for gid in ("/477/", "/803/", "/262/", "/381/", "/797/", "/528/")
        )
    nt = "gaba" if is_gaba else "glutamate"
    sign = -1.0 if is_gaba else 1.0
    return sign, nt, division, full_name


def build_asset(data_root: Path, out_asset: Path) -> None:
    # Verify pinned SHA-256 hashes BEFORE parsing spreadsheets or pickled NPZs
    oh_xlsx = data_root / "allen_connectome" / "oh2014_nature13186_moesm71.xlsx"
    hier_xlsx = data_root / "allen_hierarchy" / "hierarchy_summary_CreConf.xlsx"
    ccf_json = data_root / "allen_connectome" / "ccf_structures.json"
    verify_pinned_sha256(oh_xlsx, "allen_connectome/oh2014_nature13186_moesm71.xlsx")
    verify_pinned_sha256(hier_xlsx, "allen_hierarchy/hierarchy_summary_CreConf.xlsx")
    verify_pinned_sha256(ccf_json, "allen_connectome/ccf_structures.json")

    oh_names, W_ipsi, P_ipsi, W_contra, P_contra = parse_oh2014_xlsx(oh_xlsx)
    harris = parse_harris_hierarchy(hier_xlsx)
    ccf = json.loads(ccf_json.read_text(encoding="utf-8"))["msg"]
    by_acr = {s["acronym"]: s for s in ccf}
    by_id = {int(s["id"]): s for s in ccf}

    # Zero Oh (2014) injection-site diagonals BEFORE any regional aggregation
    Wi = np.nan_to_num(W_ipsi, nan=0.0).copy()
    Wc = np.nan_to_num(W_contra, nan=0.0).copy()
    Pi = np.nan_to_num(P_ipsi, nan=1.0).copy()
    Pc = np.nan_to_num(P_contra, nan=1.0).copy()
    np.fill_diagonal(Wi, 0.0)
    np.fill_diagonal(Wc, 0.0)
    np.fill_diagonal(Pi, 1.0)
    np.fill_diagonal(Pc, 1.0)

    # Load verified Steinmetz (2019) sessions to obtain CCFv3 3D centroids (mm)
    alldat = []
    for i in range(3):
        rel = f"steinmetz2019/steinmetz_part{i}.npz"
        p = data_root / rel
        verify_pinned_sha256(p, rel)
        with np.load(p, allow_pickle=True) as zf:
            alldat.extend(list(zf["dat"]))

    area_sess_cnt: Dict[str, int] = defaultdict(int)
    area_ccf: Dict[str, List[np.ndarray]] = defaultdict(list)
    for s in alldat:
        ba_raw = np.asarray(s["brain_area"])
        ba = np.array(
            [STEINMETZ_LAMINAR_MERGES.get(str(a), str(a)) for a in ba_raw], dtype=object
        )
        pts = np.asarray(s["ccf"], dtype=float)
        for a_str in set(ba):
            if a_str != "root" and int(np.sum(ba == a_str)) >= 5:
                area_sess_cnt[a_str] += 1
                area_ccf[a_str].append(pts[ba == a_str])

    oh_idx = {n: i for i, n in enumerate(oh_names)}
    oh_paths = {n: by_acr[n]["structure_id_path"] for n in oh_names if n in by_acr}
    oh_signs = {n: classify_region(n, by_acr)[0] for n in oh_names}

    # First pass: map all specific/leaf Steinmetz areas (>=3 sessions) excluding
    # coarse parent containers TH and MB.
    candidate_areas = [
        a for a, cnt in sorted(area_sess_cnt.items(), key=lambda kv: -kv[1]) if cnt >= 3
    ]
    mapped: Dict[str, List[int]] = {}
    used_oh_indices: Set[int] = set()

    for a in candidate_areas:
        if a in ("TH", "MB"):
            continue
        if a in oh_idx:
            mapped[a] = [oh_idx[a]]
            used_oh_indices.add(oh_idx[a])
            continue
        info = by_acr.get(a)
        desc: List[int] = []
        if info is not None:
            token = f"/{info['id']}/"
            for name, pth in oh_paths.items():
                if token in pth:
                    desc.append(oh_idx[name])
            if not desc:
                for anc_id in [
                    int(x) for x in info["structure_id_path"].strip("/").split("/")
                ][::-1]:
                    anc_acr = by_id.get(anc_id, {}).get("acronym", "")
                    if anc_acr in oh_idx:
                        desc.append(oh_idx[anc_acr])
                        break
        if desc:
            mapped[a] = desc
            used_oh_indices.update(desc)

    # Second pass: assign TH and MB strictly to REMAINING disjoint excitatory
    # Oh-2014 leaves (e.g. VM, VAL, PF, CM in TH; non-sibling glutamatergic MB),
    # excluding all sibling nodes already represented AND GABAergic/modulatory nuclei.
    for container in ("TH", "MB"):
        if container not in candidate_areas:
            continue
        info = by_acr.get(container)
        if info is None:
            continue
        token = f"/{info['id']}/"
        rem_leaves = [
            oh_idx[name]
            for name, pth in oh_paths.items()
            if token in pth
            and oh_idx[name] not in used_oh_indices
            and oh_signs[name] > 0.0
            and name not in MIXED_OR_MODULATORY
        ]
        if rem_leaves:
            mapped[container] = sorted(rem_leaves)
            used_oh_indices.update(rem_leaves)

    # Enforce strict disjointness across all mapped Steinmetz regions!
    seen_members: Dict[int, str] = {}
    for area, members in mapped.items():
        for m_idx in members:
            if m_idx in seen_members:
                raise RuntimeError(
                    f"Overlapping Oh-2014 leaf {oh_names[m_idx]!r} assigned to "
                    f"both {seen_members[m_idx]!r} and {area!r}"
                )
            seen_members[m_idx] = area

    core_areas = sorted(mapped.keys())
    nC = len(core_areas)

    # Build core_38 matrices (Oh convention: rows=source, cols=target; diagonals already 0)
    W38_ipsi = np.zeros((nC, nC), dtype=np.float64)
    W38_contra = np.zeros((nC, nC), dtype=np.float64)
    for i, ai in enumerate(core_areas):
        di = mapped[ai]
        for j, aj in enumerate(core_areas):
            if i == j:
                continue
            dj = mapped[aj]
            W38_ipsi[i, j] = float(np.mean(Wi[np.ix_(di, dj)]))
            W38_contra[i, j] = float(np.mean(Wc[np.ix_(di, dj)]))

    core_regions = []
    for a in core_areas:
        sign, nt, div, fname = classify_region(a, by_acr)
        c_um = np.nanmedian(np.vstack(area_ccf[a]), axis=0)
        c_mm = [round(float(v) / 1000.0, 4) for v in c_um]
        h_score = harris.get(a)
        if h_score is None:
            ch_h = [harris[oh_names[k]] for k in mapped[a] if oh_names[k] in harris]
            h_score = float(np.mean(ch_h)) if ch_h else None
        entry = {
            "acronym": a,
            "name": fname,
            "division": div,
            "neurotransmitter": nt,
            "dale_sign": sign,
            "hierarchy_score": round(float(h_score), 5)
            if h_score is not None
            else None,
            "ccf_centroid_mm": c_mm,
            "oh2014_members": [oh_names[k] for k in mapped[a]],
            "steinmetz_sessions": int(area_sess_cnt[a]),
            "mixed_or_modulatory": MIXED_OR_MODULATORY.get(a),
        }
        core_regions.append(entry)

    # Complete 213-region Oh (2014) connectome with curated ISH neurotransmitter signs
    regions_213 = []
    for name in oh_names:
        sign, nt, div, fname = classify_region(name, by_acr)
        h_s = harris.get(name)
        regions_213.append(
            {
                "acronym": name,
                "name": fname,
                "division": div,
                "neurotransmitter": nt,
                "dale_sign": sign,
                "hierarchy_score": round(float(h_s), 5) if h_s is not None else None,
                "mixed_or_modulatory": MIXED_OR_MODULATORY.get(name),
            }
        )

    # Retain all significant or non-negligible ipsi/contra edges (Wi>=1e-3 or Wc>=1e-3 or P<0.05)
    edges_213 = []
    for src in range(len(oh_names)):
        for dst in range(len(oh_names)):
            if src == dst:
                continue
            wi = float(Wi[src, dst])
            wc = float(Wc[src, dst])
            pv = float(Pi[src, dst])
            pc = float(Pc[src, dst])
            if wi >= 1e-3 or wc >= 1e-3 or pv < 0.05 or pc < 0.05:
                edges_213.append(
                    [src, dst, round(wi, 6), round(wc, 6), round(pv, 6), round(pc, 6)]
                )

    n_gaba_213 = sum(1 for r in regions_213 if r["dale_sign"] < 0)
    n_gaba_core = sum(1 for r in core_regions if r["dale_sign"] < 0)

    payload = {
        "schema": "annolid-allen-mouse-connectome-v2",
        "sources": {
            "connectome": {
                "citation": "Oh et al. (2014) A mesoscale connectome of the mouse brain, Nature 508, 207-214",
                "doi": "10.1038/nature13186",
                "matrix_convention": "rows=source (presynaptic), cols=target (postsynaptic)",
                "diagonal_policy": "Oh 2014 injection-site diagonals zeroed prior to aggregation",
            },
            "hierarchy": {
                "citation": "Harris et al. (2019) Hierarchical organization of cortical and thalamic connectivity, Nature 575, 195-202",
                "doi": "10.1038/s41586-019-1716-z",
            },
            "recordings": {
                "citation": "Steinmetz et al. (2019) Distributed coding of choice, action and engagement across the mouse brain, Nature 576, 266-273",
                "doi": "10.1038/s41586-019-1787-x",
                "parcellation_notes": (
                    "Laminar aliases merged (SCig->SCm, SCsg->SCs); VISa mapped to Oh-2014 PTLp; "
                    "TH and MB restricted strictly to disjoint non-sibling excitatory leaves; "
                    "ZI omitted from connectome parcellation (absent from Oh 2014 213-region atlas)."
                ),
            },
        },
        "core_38": {
            "regions": core_regions,
            "n_glu": nC - n_gaba_core,
            "n_gaba": n_gaba_core,
            "W_ipsi": [[round(float(x), 6) for x in row] for row in W38_ipsi],
            "W_contra": [[round(float(x), 6) for x in row] for row in W38_contra],
        },
        "whole_213": {
            "regions": regions_213,
            "n_glu": len(regions_213) - n_gaba_213,
            "n_gaba": n_gaba_213,
            "edge_columns": ["src", "dst", "w_ipsi", "w_contra", "p_ipsi", "p_contra"],
            "edges": edges_213,
        },
    }

    atomic_write_text(out_asset, json.dumps(payload, separators=(",", ":")) + "\n")
    print(
        f"Wrote {out_asset} ({out_asset.stat().st_size / 1024:.1f} KB): "
        f"core_38={nC} regions ({nC - n_gaba_core} GLU / {n_gaba_core} GABA, 0 overlaps), "
        f"whole_213={len(regions_213)} regions ({len(regions_213) - n_gaba_213} GLU / {n_gaba_213} GABA, "
        f"{len(edges_213)} edges)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-asset", type=Path, default=DEFAULT_OUT_ASSET)
    args = parser.parse_args()
    build_asset(args.data_root, args.out_asset)


if __name__ == "__main__":
    main()
