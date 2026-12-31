# Annolid

[![Annolid CI](https://github.com/healthonrails/annolid/actions/workflows/CI.yml/badge.svg)](https://github.com/healthonrails/annolid/actions/workflows/CI.yml)
[![Coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/healthonrails/annolid/badges/coverage.json)](https://github.com/healthonrails/annolid/actions/workflows/CI.yml)
[![Release](https://img.shields.io/github/v/release/healthonrails/annolid?display_name=tag)](https://github.com/healthonrails/annolid/releases/latest)
[![PyPI](https://img.shields.io/pypi/v/annolid)](https://pypi.org/project/annolid/)
[![Python](https://img.shields.io/pypi/pyversions/annolid)](https://pypi.org/project/annolid/)
[![DOI](https://zenodo.org/badge/290017987.svg)](https://zenodo.org/badge/latestdoi/290017987)
[![Downloads](https://pepy.tech/badge/annolid)](https://pepy.tech/project/annolid)
[![arXiv](https://img.shields.io/badge/arXiv-2403.18690-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2403.18690)
[![arXiv:2612.20160](https://img.shields.io/badge/arXiv-2612.20160-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.20160)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey.svg)](LICENSE)

> Annotate, segment, track, simulate, and quantify animal behavior in one reproducible workspace.

Annolid combines a fast desktop annotation GUI (`annolid`), a composable CLI (`annolid-run`), multi-animal segmentation and pose tracking, quantitative behavior and ethogram reporting, offline 3D animal digital twins, and an optional multimodal assistant (**Annolid Bot**). Start from a single representative labeled frame, propagate masks and anatomical landmarks across videos, audit and repair tracking anomalies, and export publication-ready statistics and self-contained HTML5/SVG reports.

[Documentation Portal](https://annolid.com) · [Getting Started](docs/getting_started.md) · [Live Example Report](https://annolid.com/portal/assets/reports/mouse083_report.html) · [Model Zoo](docs/model_zoo.md) · [Tutorials](docs/tutorials.md) · [Report an Issue](https://github.com/healthonrails/annolid/issues) · [YouTube](https://www.youtube.com/@annolid)

![Annolid desktop interface for video annotation and instance segmentation](docs/imgs/annolid_ui.png)

**See it in action:** [Resident-Intruder Walkthrough (`mouse083_task1_annotator1`)](docs/tutorials/mouse083_resident_intruder_showcase.md) · [Multi-Species 3D Digital Twins](docs/multi_species_digital_twins.md) · [Live HTML5/SVG Report](https://annolid.com/portal/assets/reports/mouse083_report.html) · [Tracking four interacting mice with one labeled frame (10-min video)](https://youtu.be/PNbPA649r78)

## Table of Contents

- [Visual Tour](#visual-tour)
- [What You Can Do](#what-you-can-do)
- [Quick Start](#quick-start)
- [Your First Tracking Session](#your-first-tracking-session)
- [Installation Options](#installation-options)
- [Command-Line Workflows](#command-line-workflows)
- [Annotation and Data](#annotation-and-data)
- [Tutorials and Specialized Workflows](#tutorials-and-specialized-workflows)
- [Troubleshooting and Support](#troubleshooting-and-support)
- [Development, Testing, and Coverage](#development-testing-and-coverage)
- [Citing Annolid](#citing-annolid)
- [Publications](#publications)
- [Additional Resources](#additional-resources)
- [Acknowledgements](#acknowledgements)
- [Contributing](#contributing)
- [License](#license)

## Visual Tour

| Multi-Animal Masks & 14 Keypoints | Ethograms, Kinematics & Track QC |
| --- | --- |
| ![Animated multi-animal polygon, 14-keypoint skeleton, and behavior tracking demo on mouse083_task1_annotator1](docs/imgs/showcase/mouse083_tracking_demo.gif) | ![Ethogram timeline raster, inter-animal centroid proximity curve, thigmotaxis arena trajectories, and behavior time budget](docs/imgs/showcase/mouse083_ethogram_kinematics.png) |
| Track instance masks and named landmarks across real home-cage recordings ([walkthrough](docs/tutorials/mouse083_resident_intruder_showcase.md)). | Quantify time budgets, proximity, zone trajectories, and Track QC gaps in one command ([reporting guide](docs/reporting_and_statistics.md)). |

![Annolid three-species 3D animal digital twins showing Mouse 3D, 41-bone Long-Evans Rat v2, and Drosophila FlyBody](docs/imgs/digital_twins/01_three_species_digital_twins.png)
*Offline 3D animal digital twins (Mouse, 41-bone Long-Evans Rat v2, and Drosophila FlyBody) in Three.js WebGL and optional MuJoCo physics ([digital twins guide](docs/multi_species_digital_twins.md)).*

## What You Can Do

| Capability | Annolid workflow |
| --- | --- |
| **Annotate images & videos** | Draw polygons, boxes, oriented rectangles, 3-point circles, keypoints, and zones directly on video; seed shapes with text prompts (GroundingDINO/SAM, CountGD, Florence-2) and save LabelMe-compatible JSON + NDJSON dual storage. |
| **Track multiple animals & audit IDs** | Propagate seed frames with **Cutie**, **SAM3**, or **YOLO/YOLOE**; isolate swaps with **Bidirectional Cutie** verification, **Track QC**, **Identity Governor**, and Cutie mask-guided **Pose ID Audit**. |
| **Estimate pose & interoperate** | Train and deploy **FastPose** (PyTorch, ONNX, INT8), track sparse keypoints with **DINOv3**, **TAPNext ONNX**, or **CoWTracker**, and import/export **DeepLabCut**, **SLEAP**, **Lightning Pose**, **SimBA**, **B-SOiD**, **VAME**, **Keypoint-MoSeq**, `movement`, and DANDI-ready **NWB (`ndx-pose`)**. |
| **Segment & register body parts** | Partition tracked whole-animal masks into anatomical body parts using **Cutie Body-Part Segmentation**, **3D Mouse Atlas ANTs SyN**, or **MousePartMorphNet**, decode keypoints from parts, and score contact ethograms. |
| **Score behavior & publish reports** | Code BORIS-compatible ethograms with **Timeline** and **Flags**, discover unsupervised syllables in **Keypoint-MoSeq Studio**, compute calibrated kinematics, freezing, spatial zones, inter-rater reliability (IRR), and social hierarchy, and export self-contained **HTML5/SVG/Excel** reports. |
| **Simulate 3D twins & Sim-to-Real** | Run offline Three.js + MuJoCo **Mouse**, **Rat v2 (NCAP)**, and ***Drosophila* FlyBody** digital twins, synthesize labeled datasets in **Sim-to-Real Studio**, and launch remote GPU training on **Google Colab**. |
| **Audit, diff, merge & back up projects** | Run **Project Health Doctor**, compare runs with canvas ghost overlays, sync or merge dual-storage annotations, create leakage-free group splits, and back up with SHA-256 checksummed snapshots. |
| **Create & edit images in canvas** | Generate new images directly onto an empty canvas or non-destructively edit/inpaint video frames with **ByteDance/DreamLite2** (auto-cached zero-PyTorch INT8 ONNX, distraction-free studio dock, brush masks, Before/After split wipe, and audio-preserving MP4 export). |
| **Large images, depth & local OCR** | Navigate tiled TIFF / OME-TIFF slides with brain atlas overlays, estimate video depth (**Video Depth Anything**), and run local CPU OCR (**OCRia-nano-1**) on video overlays, PDFs, and images. |
| **Assist workflows with Annolid Bot** | Open the in-app **Annolid Bot** dock for multimodal chat, typed `annolid-run` execution, sandboxed shell analysis, and optional **MCP** / cloud integrations. |

Optional model backends and viewers have distinct hardware and package requirements. The lean GUI installs fast and fetches optional runtimes on demand; check the [Workflow Guides](docs/workflows.md) and [Packaging Guide](docs/packaging.md) for details.

## Quick Start

The one-line installer sets up a source checkout and an isolated virtual environment. Its default `gui` profile installs a lightweight desktop annotation shell (`PySide6-Essentials`) and installs heavier optional runtimes (PyTorch, ONNX Runtime, Cutie, SAM3, YOLO, MuJoCo, embedded WebEngine viewers) on demand when first used.

### macOS / Linux

```bash
curl -sSL https://raw.githubusercontent.com/healthonrails/annolid/main/install.sh | bash
```

### Windows PowerShell

```powershell
irm https://raw.githubusercontent.com/healthonrails/annolid/main/install.ps1 | iex
```

### Launch and Update

After a default venv installation, open the install folder printed by the installer:

| Platform | Launch Annolid | Update Annolid |
| --- | --- | --- |
| macOS | `Launch Annolid.command` | `Update Annolid.command` |
| Windows | `Launch Annolid.cmd` | `Update Annolid.cmd` |
| Linux | `Launch Annolid.desktop` | `Update Annolid.desktop` |

These shortcuts activate the environment automatically. On Linux, you may need to mark `.desktop` files as trusted (the adjacent `.sh` launcher also works from a terminal). For a manual launch, activate the environment printed by the installer and run `annolid`.

Save your annotations and close Annolid before updating. Update shortcuts reuse your install profile and follow the checkout's branch. See [launch and update details](docs/installation.md#launch-and-update-without-activating-an-environment) for recovery guidance.

## Your First Tracking Session

1. **Open a short video** in Annolid (`annolid video.mp4`). Direct video annotation is supported without pre-extracting frames.
2. **Choose a clear seed frame** and draw a polygon around each animal using stable instance labels such as `mouse_1` and `mouse_2` (add named keypoints or arena zones if needed).
3. **Save the annotations**, then run tracking or propagation from that frame using your chosen backend (e.g., Cutie, SAM3, or DINOv3 keypoints).
4. **Review a short segment**, focusing on close contact, occlusion, and fast movement. Use **Track QC** or **Bidirectional Cutie** to pinpoint and fix early drift or identity swaps before processing long recordings.
5. **Save and export** annotations, pose tracks, ethograms, zone metrics, or a unified HTML5/SVG report.

See the [Getting Started guide](docs/getting_started.md) for a 20-minute walkthrough and [Core Workflows](docs/workflows.md) for tracking, proofreading, and export details.

## Installation Options

Annolid requires **Python 3.10 or newer** (Python 3.10–3.15 is supported for the core/GUI workflow; **Python 3.14** is the recommended default for new environments).

### 1. Installer Profiles & On-Demand Runtime Management

| Profile | Included extras beyond the lean GUI (`PySide6-Essentials`) |
| --- | --- |
| `gui` (default) / `minimal` | Lean desktop GUI & annotation shell; heavy ML/tracking/viewer runtimes install on demand |
| `tracking` | `ml,tracking,cutie` (PyTorch, ONNX Runtime, DINOv3, YOLO, and Cutie pre-installed) |
| `workstation` | `ml,tracking,cutie,sam3,training,webengine,pdf` |
| `full` | `all` |

Pre-warm a workstation setup upfront on macOS or Linux:

```bash
curl -sSL https://raw.githubusercontent.com/healthonrails/annolid/main/install.sh | bash -s -- --profile workstation
```

Inspect, install, verify, or package air-gapped offline wheelhouse bundles anytime from the GUI (**Settings → Runtime & Optional Packages…**) or the CLI:

```bash
annolid-run runtime status
annolid-run runtime check
annolid-run runtime install tracking sam3
annolid-run runtime bundle tracking sam3 --out ./annolid-wheelhouse
annolid-run runtime verify-bundle ./annolid-wheelhouse
annolid-run runtime install tracking sam3 --wheelhouse ./annolid-wheelhouse --offline
```

See [One-Line Installer Choices](docs/one_line_install_choices.md) for Windows flags, CPU/GPU options, custom install paths, and non-interactive mode.

### 2. Install into an Existing Python Environment (`pip`)

```bash
# Lean desktop GUI (fast install; optional runtimes install on demand)
python -m pip install "annolid[gui]"
annolid

# Common tracking workstation extras upfront
python -m pip install "annolid[gui,ml,tracking,cutie]"

# Desktop GUI + embedded 3D WebGL viewer + MuJoCo digital twins
python -m pip install "annolid[gui,webengine,simulation]"
```

For manual ONNX Runtime GPU setup, Conda environment manifests, and the full extras matrix, see the [Installation guide](docs/installation.md) and [Packaging guide](docs/packaging.md).

### 3. Prebuilt Desktop Archives & Docker

- **Prebuilt desktop archives (macOS / Linux):** Download the lean standalone archives (`Annolid-macOS.zip` or `Annolid-Linux.tar.gz`) with SHA-256 checksums from [GitHub Releases](https://github.com/healthonrails/annolid/releases/latest). See [Desktop Release Status](docs/packaging.md#desktop-release-status) for macOS quarantine and isolated user-runtime notes.
- **Docker Compose (`cli`, `gui`, `gpu` profiles):** Run headless CLI jobs, Linux X11 GUI sessions, or NVIDIA CUDA containers directly from [docker/compose.yaml](docker/compose.yaml):

```bash
# Headless CLI container
docker compose -f docker/compose.yaml --profile cli run --rm annolid-cli list-models

# NVIDIA CUDA GPU workstation container
ANNOLID_DATA_DIR=/path/to/videos docker compose -f docker/compose.yaml --profile gpu run --rm annolid-gpu annolid-run list-models
```

### 4. Develop from Source (`uv`)

```bash
git clone --recurse-submodules https://github.com/healthonrails/annolid.git
cd annolid
uv venv .venv --python 3.14
uv pip install --python .venv -e ".[gui]"
```

Activate the environment before launching Annolid or running checks:

```bash
# macOS / Linux
source .venv/bin/activate
annolid
```

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
annolid
```

Install additional extras as needed (for example, `.[gui,ml,tracking,cutie]` or `.[gui,test]`). See [uv Setup](docs/install_with_uv.md) and [Contributing](CONTRIBUTING.md).

## Command-Line Workflows

Run `annolid-run` inside your active Annolid environment to automate training, tracking QC, pose conversion, ethogram analysis, and project maintenance:

```bash
# Discover commands, model plugins, and pretrained Model Zoo entries
annolid --help
annolid-run --help
annolid-run list-models
annolid-run model-zoo list
annolid-run help train
annolid-run help predict

# Audit multi-animal tracks and generate an active-learning review queue
annolid-run track-qc session_tracked.csv --expected-instances 2 --fps 30

# Generate a self-contained HTML5/SVG + Markdown + JSON + Excel report
annolid-run report session.mp4 \
    --events-csv session_events.csv \
    --zone-file session_zones.json \
    --fps 30 \
    --px-per-cm 12.5 \
    --xlsx \
    --output-dir ./session_report

# Summarize behavior events in 60-second bins with a project schema
annolid-run time-budget session_events.csv \
    --schema project.annolid.json \
    --bin-size 60 \
    -o time_budget.csv

# Export Annolid pose/tracking annotations to DeepLabCut, SLEAP, SimBA, or Keypoint-MoSeq
annolid-run export-pose ./labeled_frames --format deeplabcut-csv -o tracks_dlc.csv

# Audit project dual-storage health and create a SHA-256 verified snapshot
annolid-run doctor ./project_dir --training-ready
annolid-run annotations snapshot ./project_dir -o project_backup.zip

# Manage SHA-256 verified 3D digital twin asset packs
annolid-run digital-twins list
```

For model-specific flags, run `annolid-run help train <model>` or `annolid-run help predict <model>`. Training plugins accept [YAML run-config templates](annolid/configs/runs) with explicit CLI flag overrides. See [CLI Model Workflows](docs/workflows.md#3-cli-model-workflow) and [Agent CLI (`annolid-run`)](docs/agent_annolid_run.md).

## Annotation and Data

- **Keep names consistent.** Use stable animal identities (e.g., `mouse_1`, `mouse_2`) and body-part names (`nose`, `tail_base`). Define behavior codes and modifiers before scoring across annotators.
- **Review tracking separately from training.** One clear seed frame can initialize propagation; training a reusable detector or pose model across recordings requires diverse, representative frames (`annolid-run extract-frames --algo kmeans`).
- **Keep video-frame JSON and PNG sidecars together.** Video frames default to sidecar PNGs (or compact `*_annotations.ndjson` stores) rather than embedding base64 images in every JSON. Set `store_video_frame_data: true` when self-contained frame JSONs are needed.
- **Customize labels and flags on launch.** Use `annolid --labels /path/to/labels.txt` or `annolid --flags "digging,rearing,grooming"`.
- **Customize review colors non-destructively.** Right-click a label in **Labels** or a shape in **Label Instances** → **Change color** to update app display settings without rewriting LabelMe JSON files.
- **Configure defaults.** Annolid reads `~/.labelmerc` (`C:\Users\<username>\.labelmerc` on Windows); override per session with `annolid --config /path/to/config.yaml`.

See the [Labeling Guide](docs/labeling_guide.md), [Legacy LabelMe Reference](annolid/annotation/labelme.md), [Behavior Labeling Tutorial](docs/tutorials/behavior_timeline_flags_bot.md), and [Zone Analysis Guide](docs/zone_analysis.md).

## Tutorials and Specialized Workflows

| Workflow | Guide |
| --- | --- |
| Complete real-data walkthrough (`mouse083`) | [Resident-Intruder Showcase](docs/tutorials/mouse083_resident_intruder_showcase.md) |
| Pretrained models by paradigm & few-shot fine-tuning | [Pretrained Model Zoo](docs/model_zoo.md) |
| End-to-end pose estimation & FastPose Studio | [Pose Estimation Workflow](docs/pose_estimation_workflow.md), [FastPose Studio Tutorial](docs/tutorials/fastpose_studio_tutorial.md) |
| DeepLabCut, SLEAP, Lightning Pose, SimBA & NWB interop | [Pose Interoperability](docs/pose_interoperability.md) |
| Sparse body-part tracking (zero-shot) | [DINOv3](docs/dinov3_keypoint_tracking.md), [TAPNext ONNX](docs/tapnext.md), [CoWTracker](docs/cowtracker.md) |
| Intra-instance body-part segmentation & 3D registration | [Body-Part Segmentation](docs/body_part_segmentation.md), [3D Mouse Registration Tutorial](docs/tutorials/mouse_body_part_registration_tutorial.md) |
| SAM3 & YOLO / YOLOE tracking and fine-tuning | [SAM3](docs/sam3.md), [YOLO & YOLOE Workflow](docs/yolo_workflow.md) |
| Bidirectional Cutie, Identity Governor & Pose ID Audit | [Bidirectional Cutie](docs/bidirectional_cutie.md), [Identity Governor](docs/identity_governor.md), [Cutie Pose ID Audit](docs/cutie_pose_id_audit.md) |
| Behavior events, BORIS ethograms & HTML5/SVG reports | [Behavior Labeling](docs/tutorials/behavior_timeline_flags_bot.md), [Reporting & Analysis Studio](docs/reporting_and_statistics.md) |
| Unsupervised behavioral syllables (Keypoint-MoSeq) | [Keypoint-MoSeq Studio](docs/keypoint_moseq.md), [Step-by-Step Tutorial](docs/tutorials/keypoint_moseq_studio_tutorial.md) |
| Zones, place preference & assay summaries | [Zone Analysis](docs/zone_analysis.md) |
| Multi-species 3D digital twins, neurocontrol & Sim-to-Real | [Multi-Species Digital Twins](docs/multi_species_digital_twins.md), [Mouse Simulator](docs/two_mice_simulation.md), [Sim-to-Real & Colab](docs/sim2real_colab_workflow.md) |
| Project health doctor, run diff, merge & checksummed backups | [Project Health & Annotation Ops](docs/project_health_and_annotation_ops.md) |
| Large TIFFs, atlas overlays & 3D brain reconstruction | [Large Image Guide](docs/large_image_guide.md), [Atlas Overlay Workflow](docs/atlas_overlay_workflow.md), [Brain 3D Reconstruction](docs/brain_3d_reconstruction.md) |
| Canvas image creation & non-destructive video-frame editing | [Canvas Image Creation & Video Frame Editing (DreamLite2)](docs/tutorials/canvas_video_frame_editing_tutorial.md) |
| Video depth, frame search, local OCR & voice studio | [Video Depth Anything](docs/video_depth_anything.md), [Behavior Embedding Search](docs/behavior_embedding_search.md), [Local OCR (`OCRia-nano-1`)](docs/ocr_ocria_nano.md), [Voice & Narration](docs/voice_and_narration.md) |
| Google Colab remote GPU training & inference | [Google Colab Guide](docs/google_colab.md) |
| Annolid Bot, skills, security & MCP integrations | [Agent and Automation](docs/agent_and_automation.md), [MCP](docs/mcp.md) |

Browse the full [Tutorial Index](docs/tutorials.md) for local Jupyter Book notebooks and Colab recipes, or watch the [Annolid Video Playlist](https://www.youtube.com/playlist?list=PLYp4D9Y-8_dRXPOtfGu48W5ENtfKn-Owc).

## Troubleshooting and Support

| Symptom | First step |
| --- | --- |
| `annolid` command is not found | Use the launch shortcut or activate the environment printed by the installer. |
| `qtpy.QtBindingsNotFoundError` | In the active environment, run `python -m pip install "annolid[gui]"` (or `python -m pip install -e ".[gui]"` from source). |
| Video import/export or codec errors | Check FFmpeg availability and test a short sample clip; see [post-install notes](docs/installation.md#common-post-install-notes). |
| A model or viewer extra is unavailable | Run `annolid-run runtime status` or open **Settings → Runtime & Optional Packages…** to inspect and install missing extras. |
| ONNX Runtime GPU validation fails | Activate the installer-created environment and run the repair command printed by the installer. |
| macOS Gatekeeper blocks downloaded `Annolid.app` | Run `xattr -dr com.apple.quarantine Annolid.app` or allow it under **System Settings → Privacy & Security → Open Anyway**. |
| An update stops on local edits or Git history | Follow the [update recovery guidance](docs/installation.md#launch-and-update-without-activating-an-environment), then rerun the update shortcut. |

For community Q&A, join the [Annolid Google Group](https://groups.google.com/g/annolid). For bugs or feature requests, [open an issue](https://github.com/healthonrails/annolid/issues) with your OS, Python and Annolid versions, installation method, reproduction steps, and the full error traceback.

## Development, Testing, and Coverage

Run linting, architectural checks, and headless tests from the repository `.venv`:

```bash
export QT_QPA_PLATFORM=offscreen
export ANNOLID_DISABLE_BOT_AUTOSTART=1

# Formatting, lint, environment manifests, and architecture ratchets
.venv/bin/ruff format --check --config pyproject.toml annolid tests scripts
.venv/bin/ruff check --config pyproject.toml annolid tests scripts
.venv/bin/python scripts/check_environment.py --mode repo
.venv/bin/python scripts/check_quality_ratchet.py

# Fast lean-install and module-export contract checks
.venv/bin/pytest -q tests/test_lean_install_imports.py tests/test_module_exports_contracts.py

# Headless test suite with parallel workers & local line coverage (requires pytest-xdist / pytest-cov)
.venv/bin/pytest -n auto --cov=annolid --cov-config=pyproject.toml --cov-report=term-missing \
    --ignore=tests/test_sam3_prompt_transaction_contract.py
```

**How the Coverage badge works:** On every push and pull request, [Annolid CI](.github/workflows/CI.yml) runs both the base and SAM3 test suites under `pytest-cov` using `[tool.coverage.*]` in [pyproject.toml](pyproject.toml) (excluding vendored third-party trees under `annolid/`), posts a subpackage breakdown to the workflow summary, uploads `coverage.xml` as a build artifact, and updates the live Shields.io endpoint JSON (`badges` branch `coverage.json`) on `main` builds.

## Citing Annolid

If you use Annolid in your research, please cite:

- **Perception Routing & Conformal Distillation (2026):** [Pose Is Not All You Need: Task-Adaptive Perception Routing and Conformal Distillation for Animal Behavior](https://arxiv.org/abs/2612.20160) ([manuscript & benchmarks](paper/beyond_point_clicking/README.md))
- **Annolid Toolkit (2024):** [Annolid: Annotate, Segment, and Track Anything You Need](https://arxiv.org/abs/2403.18690)
- **Zenodo:** Find the latest release DOI via the Zenodo badge at the top of this README.

```bibtex
@misc{yang2026pose,
      title={Pose Is Not All You Need: Task-Adaptive Perception Routing and Conformal Distillation for Animal Behavior},
      author={Chen Yang},
      year={2026},
      eprint={2612.20160},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.20160}
}

@misc{yang2024annolid,
      title={Annolid: Annotate, Segment, and Track Anything You Need},
      author={Chen Yang and Thomas A. Cleland},
      year={2024},
      eprint={2403.18690},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}

@article{yang2023automated,
  title={Automated Behavioral Analysis Using Instance Segmentation},
  author={Yang, Chen and Forest, Jeremy and Einhorn, Matthew and Cleland, Thomas A},
  journal={arXiv preprint arXiv:2312.07723},
  year={2023}
}

@misc{yang2020annolid,
  author = {Chen Yang and Jeremy Forest and Matthew Einhorn and Thomas Cleland},
  title = {Annolid: an instance segmentation-based multiple animal tracking and behavior analysis package},
  howpublished = {\url{https://github.com/healthonrails/annolid}},
  year = {2020}
}
```

## Publications

- **2022 – Ultrasonic vocalization study.** Pranic *et al.* relate mouse pup vocalizations to non-vocal behaviors ([bioRxiv](https://doi.org/10.1101/2022.10.14.512301)).
- **2022 – Digging and pain behavior.** Pattison *et al.* link digging behaviors to wellbeing in mice (*Pain*, 2022).
- **SfN Posters:**
  - [2021: Annolid — instance segmentation-based multiple-animal tracking](https://youtu.be/tVIE6vG9Gao)
  - 2023: PSTR512.01 *Scoring rodent digging behavior with Annolid*
  - 2023: PSTR512.02 *Annolid: Annotate, Segment, and Track Anything You Need*
- For more applications and datasets, visit [https://cplab.science/annolid](https://cplab.science/annolid).

## Additional Resources

- **Example dataset (COCO format):** [Download from Google Drive](https://drive.google.com/file/d/1fUXCLnoJ5SwXg54mj0NBKGzidsV8ALVR/view?usp=sharing).
- **Pretrained Model Zoo & shared weights:** Browse by behavioral paradigm in the [Pretrained Model Zoo guide](docs/model_zoo.md), manage local checkpoints in `~/.annolid/models/` via `annolid-run model-zoo list` or **AI & Models → Pretrained Model Zoo…**, or open the [shared Google Drive folder](https://drive.google.com/drive/folders/1t1eXxoSN2irKRBJ8I7i3LHkjdGev7whF?usp=sharing).
- **Feature requests & bug reports:** Open an issue at [github.com/healthonrails/annolid/issues](https://github.com/healthonrails/annolid/issues).
- **Additional videos:** Visit the [Annolid YouTube channel](https://www.youtube.com/@annolid) for demonstrations and talks.

## Acknowledgements

- **Cutie:** Annolid's video object segmentation tracking integrates **Cutie** (*Putting the Object Back into Video Object Segmentation*, Cheng *et al.*, 2023; [Cutie repository](https://github.com/hkchengrex/Cutie)).
- **CountGD:** The counting workflow integrates **CountGD**; please cite the original CountGD publication and repository when relying on this module.
- **LabelMe, SAM, DINOv3, MuJoCo & FlyBody:** Annolid builds on open-source annotation, vision, and biomechanics ecosystems—please cite upstream models and datasets used in your pipeline.

## Contributing

Contributions are welcome! Review the [contribution guidelines](CONTRIBUTING.md) and [engineering standard](AGENTS.md), open an issue to discuss major changes, and run the checks in [Development, Testing, and Coverage](#development-testing-and-coverage) before opening a pull request.

## License

Annolid is distributed under the [Creative Commons Attribution-NonCommercial 4.0 International License](LICENSE).
