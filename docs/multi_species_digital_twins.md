# Multi-Species 3D Digital Twins & High-Detail Anatomy

Annolid's 3D digital-twin stack applies the same anatomical, biomechanical, neural-control, and physically based look-dev standard across **multiple model organisms** — **Mouse (*Mus musculus*)**, **Long-Evans Rat (*Rattus norvegicus*, Rat v2)**, and **Fruit Fly (*Drosophila melanogaster*, FlyBody)** — and provides a reusable shader, Gaussian-splat pelage, and pose-schema pipeline to bring additional species (zebrafish, quadrupeds, birds, primates, and custom lab organisms) to the same visual and scientific fidelity.

![Annolid three-species 3D animal digital twins showing Mouse 3D, 41-bone Long-Evans Rat v2, and Drosophila FlyBody](imgs/digital_twins/01_three_species_digital_twins.png)
*Annolid's three built-in high-detail 3D digital twin families running offline in Three.js WebGL and optional MuJoCo physics.*

> **One-command install with bundled digital twin assets**: Install the desktop GUI, embedded 3D WebGL viewer, and MuJoCo physics runtime with `pip install "annolid[gui,webengine,simulation]"` (or `pip install "annolid[simulation]"` for headless Python/CLI rollouts). The Three.js 3DGS mouse/rat scenes, `rat_v2_skin.glb`, and the Blender-sculpted MuJoCo mouse deformable skin, 3 laboratory-strain fur textures (`agouti`, `c57bl6`, `balbc`), and 9 macro anatomical organ meshes ship directly inside the `annolid` package and are discovered automatically by **Simulation Studio**.
>
> **On-demand SHA-256 Verified GitHub Release Asset Packs**: High-resolution Blender `.blend` source twins, portable PBR `.glb` models, 3D anatomical keypoint JSONs, macro Cycles studio plates (`mouse_blender_studio`, 160.2 MB), and a standalone MuJoCo runtime pack (`mouse_mujoco_runtime`, 1.8 MB) are also hosted on GitHub Releases and can be downloaded smoothly in the background and cached locally (`~/.cache/annolid/digital_twins`, override via `ANNOLID_DIGITAL_TWIN_CACHE_DIR`):
>
> ```bash
> annolid-run digital-twins list
> annolid-run digital-twins download mouse_blender_studio
> annolid-run digital-twins verify
> ```
>
> Every download enforces HTTPS-only GitHub Release hosts, anti-SSRF IP pinning, streaming size caps, constant-time SHA-256 verification prior to extraction, safe zip-slip/symlink/extension filtering, and atomic cache promotion. Set `ANNOLID_OFFLINE=1` to disable network access in air-gapped environments.

---

## Cross-Species High-Detail Fidelity Matrix

Every built-in species combines **species-accurate external anatomy**, **physically bounded skeletal articulation**, **mechanistic neural/behavioral control**, and **Sim-to-Real / Real-to-Sim export contracts**:

| Dimension | Mouse (*Mus musculus*) | Long-Evans Rat (*Rattus norvegicus*, Rat v2) | Fruit Fly (*Drosophila melanogaster*, FlyBody) | Extensible Species Blueprint |
| --- | --- | --- | --- | --- |
| **3D Representation** | Procedural Blender Cycles + live Three.js WebGL 3DGS pelage + MuJoCo MJCF | GPU-skinned glTF 2.0 (`rat_v2_skin.glb`: 14,754 vertices, 19,608 faces, 41 bones, 55 hinge joints, 8 tendons) | Articulated multi-part exoskeleton from `fruitfly.xml` (`flybody_parts` per-body OBJ + MTL materials) | Custom Blender → glTF/GLB + MuJoCo MJCF + shared `annolid_shaders.js` & `annolid_gaussian_splats.js` |
| **Surface & Look-Dev** | Offline 3-softbox PMREM HDRI, alpha-blended 3DGS pelage, linear-HDR SSS, wet cornea catchlights, 1,104 inter-scale tail bristles | `MeshPhysicalMaterial` + procedural `createFurMicroNormalMap` sheen, `RoomEnvironment` IBL, skinning-aware ground Contact AO (`vRatSkinnedWorldY`) | Per-part chitin PBR roughness/shininess, crimson compound eyes, `ocelli`, `bristle-brown` macrochaetae, translucent `DoubleSide` wing membranes | Marschner anisotropic fur/plumage, linear-HDR SSS, micro-detail normals, spinal flexure, ground Contact AO |
| **External Macro Anatomy** | Cobblestone rhinarium, 3-order ear vasculature + tragus/antitragus, 4-digit manus (flat-nailed pollex + carpal vibrissae) vs. 5-digit pes, female 10 mammary papillae vs. male scrotal bulges + AGD | 3 Long-Evans coat skins (`black_hooded`, `cinnamon`, `gray`), sculpted pinnae, glossy eyes, articulated digits, flexible lumbar spine & segmented caudal chain | Compound eyes, dorsal ocelli, antennae, rostrum/haustellum/labrum mouthparts, translucent veined wings, gyroscopic halteres, 6 legs (`coxa → femur → tibia → tarsus → claw`) | Species-specific landmarks & hierarchical part IDs (`userData.annolidBodyPart` / `aPartId`) |
| **Behavioral & Neural Control** | 8 closed-loop MuJoCo assays + 12 Three.js arenas; spinal CPG + optional *Drosophila* LIF connectome bridge | NCAP spinal cord CPG (4 neuromechanical muscle interfaces, `stand → walk → trot → bound` transitions, `V0`/`V3` ablations, live Hildebrand oscilloscope) | MuJoCo FlyBody walking/flight/grooming + 1,470-neuron LIF spiking connectome, Chrimson optogenetics & PAM/PPL1 Mushroom Body plasticity | Pure-NumPy `annolid.simulation` adapter + 16 built-in multi-species pose schemas (`annolid/annotation/pose_schema.py`) |
| **Keypoints & Segmentation** | 13 / 14 / 7 / 6 keypoints (`mouse13`, `calms7`, `topdown6`, MuJoCo 14-kp); 5- & 11-part masks; BORIS ethograms | 16 bone-attached anatomical keypoints; 31-DOF Real-to-Sim IK + exact KKT muscle ID; GPU-skinned segmentation masks | 11–12 anatomical sites (head, antennae, thorax, abdomen tip, 6 tarsi/claws); 8 interactive anatomical visibility layers | Built-in schemas for Zebrafish Spine (5-kp), Quadruped AP-10K (17-kp), Human COCO (17-kp), or custom `pose_schema.json` |

---

## 1. Mouse (*Mus musculus*) — Blender Cycles Parity in Live Three.js & MuJoCo

Annolid's mouse digital twin matches offline **Blender Cycles** macro look-dev inside real-time **Three.js WebGL** and drives 1- or 2-mouse physical rollouts directly from **MuJoCo** (`annolid/simulation/mouse_mujoco_tasks.py`) or procedural 12-arena behavior (`two_mice.html`).

![Side-by-side comparison of offline Blender Cycles renders and live Annolid Three.js WebGL mouse digital twin across Hero, Snout, Ear, Paws, and Tail macro views](imgs/digital_twins/05_mouse_blender_vs_threejs_macro.jpg)
*Side-by-side look-dev verification: offline Blender Cycles raytracing (left) vs. live 60+ FPS Annolid Three.js WebGL rendering (right) across Hero portrait, Snout & Eye catchlight, Ear vasculature, Creamy forearm socks & Paws, and Annular Tail & Micro-Bristles.*

### Highlighted Macro Details
- **Photographic Studio Lighting & Eye Life**: An offline procedural 3-softbox studio HDR environment (`PMREMGenerator`) paired with ACES Filmic tone mapping throws crisp white softbox catchlights onto the wet tear-film cornea (`ior: 1.42`, `clearcoat: 1.0`) and gleams off the wet cobblestone rhinarium and pearly claws.
- **Smooth Alpha-Blended 3DGS Pelage**: Volumetric anisotropic 3D Gaussian Splat fur coats the torso, cervical mantle, head, ear rims, and sacral tail-root plume with olive-umber dorsal ticking, creamy-buff chin/throat/belly countershading, and seamless creamy Agouti forearm "socks".
- **Macro External Anatomy & Live Ventral Sexing**: Switch live between `Agouti`, `C57BL/6J`, and `BALB/c`, toggle `♀` (5 pairs = 10 mammary papillae, vaginal cleft, short AGD) vs. `♂` (0 nipples, bilateral scrotal bulges, ~1.7× longer AGD), and inspect `Hero`, `Snout`, `Ear`, `Paws`, `Tail`, and `Ventral` glass-rig cameras in real time.
- **8 Live MuJoCo Neuroscience Assays**: Run and replay `open_field`, `novel_object`, `foraging` (with disappearing pellets), `elevated_plus_maze` (with open-arm edge head-dipping), `t_maze` (with choice-point VTE head-scanning), `social_dyad` (two-mouse nose-to-nose, following, and anogenital investigation), `fpct_competition` (Food Pellet Competition Test with a 1-DOF sliding transparent barrier block), and `tube_test` (head-to-head narrow corridor dominance test) from **Simulation Studio**.

![Six live MuJoCo mouse behavioral assays rendered with articulated Three.js digital twins inside Annolid](imgs/digital_twins/06_mouse_mujoco_six_assays.png)
*All six MuJoCo mouse assays and live strain switching rendered directly inside Annolid's Three.js simulation viewer with synchronized 3D arenas, disappearing sucrose pellets, and live ethogram telemetry.*

- **Launch in GUI**:
  - **View → 3D & Reconstruction → Simulation → Simulation Studio…** (run any of the 8 MuJoCo assays and click **Open Live 3D Twin in Viewer** or **Watch 3D Example**).
  - **View → 3D & Reconstruction → 3D Examples → MuJoCo Mouse 3D Behavior** (instant live rollout).
  - **View → 3D & Reconstruction → Simulation → Mouse Behavior Simulator** (`two_mice.html` with 12 arenas, `External Sex` toggle, and `Macro Snout / Ear / Paws / Tail` cameras).
- **Deep dive**: [Mouse Behavior Simulator](two_mice_simulation.md)

### Animated Blender mice in an offline Three.js viewer

**Mouse Study** is a standalone viewer for the Agouti, C57BL/6 and BALB/c
models. Open `Mouse Study.html` in a WebGL 2 browser with gzip
`DecompressionStream` support. Drag to orbit, scroll to zoom, or choose
**Portrait** to inspect the moving whisker fans. Scrubbing pauses playback.
Switching coats preserves the camera and time. **Fur** reveals the underlying
skin. **Landmarks** shows the nose path and highlights the four paws in gold.

**Save CSV** samples all 14 bone-attached landmarks at 30 Hz, including
occluded points. Each row has a zero-based frame index, time in seconds and
world coordinates in meters. The glTF axes are +X toward the mouse's left
in its rest pose, +Y up and +Z toward its nose. For a Blender point
`(x, y, z)`, the CSV contains `(x, z, -y)`. The 120 samples omit the repeated
endpoint at four seconds.

The investigation cycle is a procedural animation with two sniffing bouts,
independent ear flicks and a delayed tail sweep. It keeps the paws planted.
The motion parameters are illustrative. Use the separate MuJoCo assays above
for simulated locomotion and interactions.

#### Rebuild the models and viewer

From the repository root, put Blender on your PATH and use a fresh output
folder. The commands below use Blender's bundled Python for the Blender steps.
They were tested with Blender 5.3.1 and Node 20.20.1.

```bash
out=output/mouse_study
mkdir -p "$out"
for strain in agouti c57bl6 balbc; do
  pose=neutral
  if [ "$strain" = agouti ]; then pose=alert; fi
  blender -b --factory-startup --python-exit-code 1 \
    -P scripts/create_blender_mouse_digital_twin.py -- \
    --strain "$strain" --pose "$pose" --output-blend "$out/base_$strain.blend" || exit 1
  blender -b --factory-startup "$out/base_$strain.blend" --python-exit-code 1 \
    -P scripts/create_mouse_motion_study.py -- \
    --strain "$strain" --output-dir "$out" || exit 1
done
npm install --prefix "$out" --no-audit --no-fund three@0.186.1 esbuild@0.25.3
node scripts/mouse_study/build.mjs "$out"
```

Keep the strain argument consistent with the base scene. The motion script
saves a new animated `.blend` with native Cycles hair, then exports a
`.glb` with 32 bones, a tapered mesh coat, whisker tubes and baked ear and
tail colors. The web skin weights are optimized for this stationary clip.
Use the Blender source for further rigging and full-resolution hair.
The HTML embeds the three GLBs and the Three.js runtime and works without
a server. No generated assets are required for the desktop app.

With Playwright Chromium installed, check the exported files and viewer using
`ANNOLID_MOUSE_STUDY_DIR="$out" .venv/bin/pytest -q tests/test_mouse_motion_study.py`.

---

## 2. Long-Evans Rat (*Rattus norvegicus*, Rat v2) — 41-Bone GPU-Skinned Biomechanics

Annolid bundles a high-resolution, fully articulated **Rat v2** skinned model (`annolid/gui/assets/threejs/rat_v2_skin.glb`, MIT-licensed from `rat-ncap`) driven by exact MuJoCo-faithful forward kinematics and the **Rat NCAP** spinal cord locomotion circuit — zero external dependencies required.

![Three Long-Evans Rat v2 coats rendered in Annolid Three.js: black_hooded, cinnamon, and gray](imgs/digital_twins/04_rat_three_coats_digital_twins.png)
*All three bundled Long-Evans Rat v2 coat skins (`black_hooded`, `cinnamon`, and `gray`) rendered with GPU skinning and micro-normal fur shading.*

![Live Long-Evans Rat v2 high-detail showcase across bumpy terrain, open field, and live Spinal NCAP oscilloscope](imgs/digital_twins/07_rat_v2_macro_details.png)
*Live Three.js Rat v2 digital twin across bumpy heightfield locomotion (left), close-up Cinnamon coat micro-normals and grounded paws (center), and real-time Spinal NCAP Oscilloscope & Hildebrand footfall diagram (right).*

### Highlighted Anatomical & Biomechanical Details
- **Full 41-Bone / 55-Joint GPU-Skinned Mesh**: 14,754 vertices and 19,608 triangles skinned across 41 skeletal bones, 55 hinge joints, and 8 tendons with `DetachedBindMode` world-space precision and zero double-transform artifacts.
- **Micro-Normal Fur PBR & Skinning-Aware Ground AO**: Procedural `createFurMicroNormalMap` normal relief, velvety PBR sheen (`sheen`, `sheenRoughness`), `RoomEnvironment` IBL reflections, and a custom vertex/fragment ground Contact AO shader (`vRatSkinnedWorldY`) that darkens the belly and soles naturally as limbs approach the floor.
- **3 Coats, 4 Lighting Modes & 5 Arenas**: Switch live among `black_hooded`, `cinnamon`, and `gray`; test `lab_daylight`, `infrared`, `dim_red`, and `calms_gray` lighting; and evaluate locomotion on `treadmill`, `bumpy_terrain` (`0–4 cm` procedural heightfield), `open_field`, `circular_open_field`, and `elevated_plus_maze`.
- **Spinal Circuit & Muscle Physiology**: Compare 4 neuromechanical interfaces (`flexor_extensor` spring muscles, `position_stiffness`, `position`, `torque`), run `V0v + V0d` commissural or `V3f + V3a` synchrony ablations, watch the live **Spinal Oscilloscope & Hildebrand Footfall Diagram**, or fit real 3D rat tracks with **31-DOF IK + exact KKT muscle inverse dynamics** and blind spinal phenotype inference.
- **GPU-Skinned Sim-to-Real Masks**: Built-in `aPartId` GPU-skinned segmentation shader renders pixel-exact anatomical masks and 16 bone-attached keypoints for automated YOLO/DINOv3 training.

- **Launch in GUI**:
  - **View → 3D & Reconstruction → 3D Examples → Rat NCAP 3D Simulation** (live spinal controls & oscilloscope).
  - **View → 3D & Reconstruction → 3D Examples → Rat NCAP Simulation Example** (gait-transition rollout in the Three.js viewer).
- **Deep dive**: [Rat NCAP 3D Simulation](simulation_rat_ncap.md) and [Digital Animal 3D Twins & Neural Control](digital_animal_neurocontrol.md)

---

## 3. Fruit Fly (*Drosophila melanogaster*, FlyBody) — Multi-Part Exoskeleton & LIF Connectome

Annolid's **FlyBody** integration brings invertebrate neurobiomechanics to the same multi-part anatomical and neural-circuit standard, combining articulated exoskeleton sub-meshes from `fruitfly.xml` with Annolid's **1,470-neuron LIF spiking connectome**.

![Drosophila FlyBody exoskeleton macro details, articulated Three.js viewer, and live 1,470-neuron LIF spiking connectome](imgs/digital_twins/08_flybody_anatomical_details.png)
*Left: High-detail FlyBody exoskeleton showing compound eyes, thoracic bristles, mouthparts, translucent wing membranes, and six segmented legs. Center: Articulated Three.js FlyBody viewer with timeline scrubbing and per-category body-part controls. Right: Live 1,470-neuron LIF spiking connectome with Chrimson optogenetics and PAM/PPL1 dopaminergic plasticity.*

### Highlighted Anatomical & Neural Details
- **Per-Body-Part Articulated Exoskeleton (`flybody_parts`)**: Parses `fruitfly.xml` into individually posed rigid body-part meshes with authentic XML material colors and shininess:
  - **Head & Sensory Organs**: Compound crimson eyes (`red`), dorsal `ocelli`, segmented `antenna`, and `rostrum` / `haustellum` / `labrum` mouthparts.
  - **Thorax, Wings & Halteres**: Sculpted `thorax`, mechanosensory `bristle-brown` bristles, semi-transparent `DoubleSide` `membrane` wings, and gyroscopic `haltere` organs.
  - **Abdomen & Hexapod Limbs**: Segmented `abdomen` plus 6 articulated legs (`coxa`, `femur`, `tibia`, `tarsus`, `claw` / `tarsal_claw`) across prothoracic (`T1`), mesothoracic (`T2`), and metathoracic (`T3`) pairs.
- **Interactive Anatomical Layer Inspector**: Annolid's Three.js viewer groups FlyBody meshes into 8 toggleable categories (`head`, `antenna`, `mouth`, `thorax`, `wing`, `haltere`, `abdomen`, `leg`) alongside 3D site trajectories and skeleton edges.
- **1,470-Neuron LIF Spiking Connectome & Plasticity**: Drive locomotion, grooming (`aDN1`), escape (`LC4 → DNp01`), moonwalking (`MDN`), and freeze (`Pair1`) with Chrimson optogenetic stimulation, Kir2.1 silencing, Dale's-law synaptic noise, and online three-factor `PAM`/`PPL1` Mushroom Body dopaminergic conditioning.

- **Launch in GUI**:
  - **View → 3D & Reconstruction → 3D Examples → FlyBody 3D Example**
  - **View → 3D & Reconstruction → 3D Examples → Fly-Brain Mouse**
  - **View → 3D & Reconstruction → Simulation → Simulation Studio…** (Tab 2 FlyBody card & Tab 3 Pose-to-Sim Replay).
- **Deep dive**: [Simulation and FlyBody](simulation_flybody.md)

---

## 4. Extending the Same High-Detail Standard to Additional Species

Annolid's rendering, pose-schema, and simulation layers are **species-agnostic by design**. Researchers studying **zebrafish, voles, songbirds, primates, dogs, horses, insects, or custom organisms** can reuse every high-detail building block already shipped in the repository:

### Built-In Multi-Species Pose Schemas (`annolid/annotation/pose_schema.py`)
Out of the box, Annolid includes 14 validated anatomical pose presets with automatic left/right symmetry pairing (`flip_idx`) and skeleton edge inference:
- **Rodents**: `Mouse (5 / 9 / 11 keypoints)`, `Mouse CalMS21 / MARS (7 keypoints)`, `Mouse MaBE2022 (12 keypoints)`, `Mouse MARS Frontal (11 keypoints)`, `Mouse Mirror-Mouse Dual-View (14 keypoints)`, `Rat (8 keypoints)` (plus Rat v2 16-keypoint 3D rig).
- **Invertebrates**: `Fly (5 keypoints)`, `Fly Full-Body (12 keypoints)`.
- **Aquatic & Other Vertebrates**: `Fish (5 keypoints)`, `Zebrafish Spine (5 keypoints)`, `Quadruped AP-10K (17 keypoints)`, `Human COCO (17 keypoints)`.

### Shared Reusable High-Detail 3D Stack
To add a new high-detail 3D species digital twin with the same Blender-to-Three.js fidelity:

1. **Author Macro Geometry & PBR Textures (Blender → glTF/GLB + optional MuJoCo MJCF)**:
   - Follow [scripts/create_blender_mouse_digital_twin.py](https://github.com/healthonrails/annolid/blob/main/scripts/create_blender_mouse_digital_twin.py) or `rat_v2_skin.glb` to export UV-unwrapped body meshes, micro-normal/roughness maps, and bone/joint rigs.
   - Tag fine anatomical regions (`userData.annolidBodyPart` or `aPartId`) for automatic Sim-to-Real part segmentation masks.
2. **Attach Annolid's Shared Real-Time Shaders (`annolid/gui/assets/threejs/`)**:
   - `annolid_shaders.js`: `applyFurShader` (Marschner anisotropic R + TRT hair/plumage lobes), `applySSSShader` (linear-HDR wrap diffuse + backlit vascular translucency for fins, ears, combs, wings, or skin), `applyMicroDetailShader`, `applyContactAOShader`, and `applySpinalFlexShader` (ideal for swimming fish/zebrafish undulation and quadruped flexion).
   - `annolid_gaussian_splats.js`: `AnnolidGaussianSplatManager` for volumetric alpha-blended fur, feathers, fin rays, or substrate textures.
   - `PMREMGenerator` 3-softbox studio HDRI (as in `mouse_mujoco_viewer_bridge.js`) for living specular eye catchlights and wet mucosal surfaces.
3. **Connect to `annolid.simulation` & the Embedded Three.js Viewer**:
   - Export frames as standard `annolid-simulation-ndjson-v1` (`otherData.simulation`) or `annolid-simulation-v1` JSON (`annolid/simulation/viewer.py`), and register a lightweight Three.js loader branch in `annolid_threejs_viewer.js` to get automatic timeline scrubbing, follow/macro cameras, keypoint/skeleton/trail overlays, and Simulation Studio integration.

---

## Related Documentation

- [Step-by-Step Tutorial: Creating 3D Animal Digital Twins](tutorials/create_3d_animal_digital_twins.md)
- [Mouse Behavior Simulator](two_mice_simulation.md)
- [Rat NCAP 3D Simulation](simulation_rat_ncap.md)
- [Simulation and FlyBody](simulation_flybody.md)
- [Digital Animal 3D Twins & Neural Control](digital_animal_neurocontrol.md)
- [Sim-to-Real Studio (3D Simulation → Colab)](sim2real_colab_workflow.md)
