"""End-to-end execution and contract tests for runnable Annolid Book notebooks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
BOOK_DIR = REPO_ROOT / "book"
BOOK_TUTORIALS_DIR = BOOK_DIR / "tutorials"
DOCS_TUTORIALS_DIR = REPO_ROOT / "docs" / "tutorials"


def _collect_toc_entries(node: object, out: list[str]) -> None:
    if isinstance(node, dict):
        for key in ("root", "file"):
            val = node.get(key)
            if isinstance(val, str) and val.strip():
                out.append(val.strip())
        for key in ("parts", "chapters", "sections"):
            if key in node:
                _collect_toc_entries(node[key], out)
    elif isinstance(node, list):
        for item in node:
            _collect_toc_entries(item, out)


def _book_notebooks() -> list[Path]:
    return sorted(BOOK_TUTORIALS_DIR.glob("*.ipynb"))


def test_all_book_notebooks_are_listed_in_toc_and_have_no_colab_lockin():
    """Ensure every .ipynb under book/tutorials/ is published in _toc.yml and runs locally."""
    toc_data = yaml.safe_load((BOOK_DIR / "_toc.yml").read_text(encoding="utf-8"))
    toc_entries: list[str] = []
    _collect_toc_entries(toc_data, toc_entries)
    toc_set = set(toc_entries)

    notebooks = _book_notebooks()
    assert len(notebooks) >= 5
    for nb_path in notebooks:
        docname = f"tutorials/{nb_path.stem}"
        assert docname in toc_set, (
            f"Orphaned notebook {nb_path.relative_to(REPO_ROOT)} is missing from book/_toc.yml"
        )
        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb_data.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            assert "google.colab" not in src, (
                f"{nb_path.name} cell {idx} should not hard-import google.colab"
            )
            assert "df.append(" not in src, (
                f"{nb_path.name} cell {idx} uses deprecated DataFrame.append()"
            )


def test_every_docs_tutorial_notebook_is_accounted_for_in_migration_guide():
    """Verify every legacy docs/tutorials/*.ipynb is mapped in book/content/example_code_recipes.md."""
    recipes_text = (BOOK_DIR / "content" / "example_code_recipes.md").read_text(
        encoding="utf-8"
    )
    docs_notebooks = sorted(DOCS_TUTORIALS_DIR.glob("*.ipynb"))
    assert len(docs_notebooks) >= 20
    missing = [nb.name for nb in docs_notebooks if nb.name not in recipes_text]
    assert not missing, (
        "These docs/tutorials notebooks are missing from book/content/example_code_recipes.md: "
        + ", ".join(missing)
    )


@pytest.fixture(scope="module")
def shared_mpl_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Share one isolated Matplotlib font cache across notebook subprocess tests."""
    return tmp_path_factory.mktemp("annolid_book_mpl_cache")


@pytest.mark.parametrize(
    "notebook_path",
    _book_notebooks(),
    ids=lambda p: p.name,
)
def test_book_notebook_executes_cleanly_in_isolated_subprocess(
    notebook_path: Path, tmp_path: Path, shared_mpl_cache: Path
):
    """Execute every code cell of each runnable Jupyter Book notebook in a fresh Python process."""
    nb_data = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_blocks: list[str] = []
    for idx, cell in enumerate(nb_data.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", [])).strip()
        if src:
            code_blocks.append(f"# --- Cell {idx} ---\n{src}\n")

    assert code_blocks, f"{notebook_path.name} has no executable code cells"

    runner_script = tmp_path / f"run_{notebook_path.stem}.py"
    header = (
        "import os\n"
        "os.environ['MPLBACKEND'] = 'Agg'\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "plt.show = lambda *args, **kwargs: plt.close('all')\n\n"
    )
    runner_script.write_text(header + "\n".join(code_blocks), encoding="utf-8")

    run_dir = tmp_path / "work"
    run_dir.mkdir()

    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env["MPLCONFIGDIR"] = str(shared_mpl_cache)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    env["HOME"] = str(tmp_path)

    proc = subprocess.run(
        [sys.executable, str(runner_script)],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Notebook {notebook_path.name} failed (exit {proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert proc.stdout.strip(), f"Notebook {notebook_path.name} produced no stdout"


@pytest.mark.parametrize(
    "notebook_name",
    [
        "Annolid_post_processing_masks_ious_and_areas.ipynb",
        "Digging_Analysis_tutorial.ipynb",
    ],
)
def test_mask_and_digging_notebooks_run_without_pycocotools(
    notebook_name: str, tmp_path: Path, shared_mpl_cache: Path
):
    """Ensure optional pycocotools fallback branches execute cleanly on lean installs."""
    notebook_path = BOOK_TUTORIALS_DIR / notebook_name
    nb_data = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_blocks = [
        "".join(cell.get("source", [])).strip()
        for cell in nb_data.get("cells", [])
        if cell.get("cell_type") == "code" and "".join(cell.get("source", [])).strip()
    ]
    runner_script = tmp_path / f"run_nopycoco_{notebook_path.stem}.py"
    header = (
        "import os, sys\n"
        "sys.modules['pycocotools'] = None\n"
        "sys.modules['pycocotools.mask'] = None\n"
        "os.environ['MPLBACKEND'] = 'Agg'\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "plt.show = lambda *args, **kwargs: plt.close('all')\n\n"
    )
    runner_script.write_text(header + "\n\n".join(code_blocks), encoding="utf-8")

    run_dir = tmp_path / "work"
    run_dir.mkdir()
    env = dict(os.environ)
    env["MPLBACKEND"] = "Agg"
    env["MPLCONFIGDIR"] = str(shared_mpl_cache)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ANNOLID_DISABLE_BOT_AUTOSTART"] = "1"
    env["HOME"] = str(tmp_path)

    proc = subprocess.run(
        [sys.executable, str(runner_script)],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Fallback run for {notebook_name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
