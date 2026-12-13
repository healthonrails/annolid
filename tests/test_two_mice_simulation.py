"""Run the dependency-free simulation core in Node; no browser or CDN needed."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SIMULATION = REPO_ROOT / "annolid/gui/assets/threejs/two_mice_simulation.js"


def _find_node_binary() -> str | None:
    node = shutil.which("node")
    if node is not None:
        return node
    try:
        from playwright._impl._driver import compute_driver_executable

        driver = compute_driver_executable()
        candidate = Path(driver[0] if isinstance(driver, tuple) else driver)
        if candidate.is_file():
            return str(candidate)
    except Exception:
        return None
    return None


def run_javascript(body: str, include_simulation: bool = True):
    node = _find_node_binary()
    if node is None:
        pytest.skip("Node.js is required to validate the JavaScript simulation")
    prefix = SIMULATION.read_text(encoding="utf-8") + "\n" if include_simulation else ""
    result = subprocess.run(
        [node, "--input-type=module", "-e", prefix + body],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize("fps", [30, 60, 144])
def test_fixed_physics_matches_across_display_rates(fps):
    result = run_javascript(
        f"""
        const clock = new FixedStepClock();
        const random = createSeededRandom(123);
        let position = 0, velocity = 1;
        for (let i = 0; i < {fps} * 10; i++) {{
          clock.advance(1 / {fps}, (time, dt) => {{
            velocity += (random() - 0.5 - velocity * 0.3) * dt;
            position += velocity * dt;
          }});
        }}
        console.log(JSON.stringify({{steps: clock.steps, position, velocity}}));
        """
    )
    assert result["steps"] == 300
    reference = run_javascript(
        """
        const random = createSeededRandom(123);
        let position = 0, velocity = 1;
        for (let i = 0; i < 300; i++) {
          velocity += (random() - 0.5 - velocity * 0.3) / 30;
          position += velocity / 30;
        }
        console.log(JSON.stringify({position, velocity}));
        """
    )
    assert result["position"] == pytest.approx(reference["position"], abs=1e-12)
    assert result["velocity"] == pytest.approx(reference["velocity"], abs=1e-12)


def test_pause_invalid_deltas_and_long_resume_are_bounded():
    result = run_javascript(
        """
        const clock = new FixedStepClock();
        let calls = 0;
        const step = () => calls++;
        clock.advance(1 / 60, step);
        clock.advance(90, step, true);
        const paused = [clock.steps, calls, clock.remainder];
        for (const dt of [NaN, Infinity, -1, 0]) clock.advance(dt, step);
        clock.advance(1 / 60, step);
        const beforeResume = calls;
        clock.advance(90, step);
        console.log(JSON.stringify({paused, beforeResume, calls, remainder: clock.remainder}));
        """
    )
    assert result["paused"] == [0, 0, 0]
    assert result["beforeResume"] == 0
    assert result["calls"] == 6
    assert 0 <= result["remainder"] < 1 / 30


def test_wall_normals_repel_and_attract_on_all_four_sides():
    result = run_javascript(
        """
        const normals = [[-1, 0], [1, 0], [0, -1], [0, 1]];
        const forces = normals.map(([x, z]) => {
          const near = wallNormalForce(0.4, 5.8, 1.8);
          const far = wallNormalForce(5, 5.8, 1.8);
          return {nearDot: x*x*near + z*z*near, farDot: x*x*far + z*z*far};
        });
        console.log(JSON.stringify({forces,
          boundary: wallNormalForce(2, 5.8, 1.8),
          otherWall: wallNormalForce(5, 5.8, 1.8, false),
          disabled: wallNormalForce(5, 5.8, 0)}));
        """
    )
    assert all(force["nearDot"] > 0 for force in result["forces"])
    assert all(force["farDot"] < 0 for force in result["forces"])
    assert result["boundary"] == result["otherWall"] == result["disabled"] == 0


def test_spine_flex_arc_kinematics_and_oriented_wall_margin():
    result = run_javascript(
        """
        const rest = evaluateSpinePoint(0.45, 0.25, 2.1, null, 2.68);
        const bent = evaluateSpinePoint(0.0, 0.20, 2.4, { bend: 0.55, sCurve: 0.0, arch: 0.08, stretch: 0.0 }, 2.68);
        const stretched = evaluateSpinePoint(0.50, 0.30, 2.4, { bend: 0.0, sCurve: 0.0, arch: 0.0, stretch: 0.20 }, 2.68);
        const bunched = evaluateSpinePoint(0.50, 0.30, 2.4, { bend: 0.0, sCurve: 0.0, arch: 0.0, stretch: -0.18 }, 2.68);

        // Parallel to North wall (normal = [0, 1], heading = [1, 0]) vs nose-first / rump-first into wall
        const parallelMargin = computeOrientedWallMargin(1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0);
        const headOnMargin = computeOrientedWallMargin(0.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0);
        const rumpFirstMargin = computeOrientedWallMargin(0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0);
        const stretchedHeadOn = computeOrientedWallMargin(0.0, -1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.20);

        console.log(JSON.stringify({
          restExact:
            Math.abs(rest.x - 0.45) < 1e-9
            && Math.abs(rest.y - 0.25) < 1e-9
            && Math.abs(rest.z - 2.1) < 1e-9
            && Math.abs(rest.yaw) < 1e-9,
          bentLateralPositive: bent.x > 0.35,
          bentForeshortenedZ: bent.z < 2.4,
          bentYawPositive: bent.yaw > 0.35,
          stretchedLongerZ: stretched.z > 2.65,
          stretchedSlimmerX: stretched.x < 0.50,
          bunchedShorterZ: bunched.z < 2.15,
          bunchedWiderX: bunched.x > 0.50,
          parallelCloserThanHeadOn: parallelMargin < headOnMargin - 0.75,
          parallelCloseThigmotaxis: parallelMargin < 1.75 && parallelMargin > 1.25,
          rumpKeepsSacralRootInsideWall: rumpFirstMargin >= 2.75,
          stretchedIncreasesHeadOn: stretchedHeadOn > headOnMargin,
        }));
        """
    )
    assert all(result.values()), f"Failed spinal/wall kinematic checks: {result}"


def test_seeded_streams_repeat_without_modifying_global_random():
    result = run_javascript(
        """
        const original = Math.random;
        const a = createSeededRandom(123), b = createSeededRandom(123);
        const appearance = createSeededRandom(999);
        let equal = true, bounded = true;
        for (let i = 0; i < 10000; i++) {
          for (let j = 0; j < i % 11; j++) appearance();
          const value = a();
          equal &&= value === b();
          bounded &&= value >= 0 && value < 1;
        }
        console.log(JSON.stringify({equal, bounded, unchanged: original === Math.random}));
        """
    )
    assert result == {"equal": True, "bounded": True, "unchanged": True}


def test_annolid_shaders_program_keys_zero_options_and_live_uniforms():
    result = run_javascript(
        """
        import { AnnolidShaders } from './annolid/gui/assets/threejs/annolid_shaders.js';

        class Color {
          constructor(r = 0, g = 0, b = 0) {
            this.isColor = true;
            this.r = r; this.g = g; this.b = b;
          }
          setRGB(r, g, b) { this.r = r; this.g = g; this.b = b; return this; }
        }
        class Vector3 {
          constructor(x = 0, y = 0, z = 0) {
            this.isVector3 = true;
            this.x = x; this.y = y; this.z = z;
          }
          set(x, y, z) { this.x = x; this.y = y; this.z = z; return this; }
          lengthSq() { return this.x * this.x + this.y * this.y + this.z * this.z; }
          normalize() {
            const len = Math.sqrt(this.lengthSq()) || 1;
            this.x /= len; this.y /= len; this.z /= len;
            return this;
          }
        }
        const shaders = new AnnolidShaders({ Color, Vector3 });

        const makeMat = () => ({
          needsUpdate: false,
          onBeforeCompile: () => {},
          customProgramCacheKey() { return 'base'; },
        });
        const makeShaderSource = () => ({
          uniforms: {},
          vertexShader: 'void main() {\\n#include <worldpos_vertex>\\n}',
          fragmentShader: 'void main() {\\n#include <normal_fragment_maps>\\n#include <dithering_fragment>\\n}',
        });

        const furAndAo = makeMat();
        shaders.applyFurShader(furAndAo, {
          anisotropy: 0,
          specIntensity: 0,
          flowDir: [0, -0.6, -0.8],
        });
        shaders.applyContactAO(furAndAo, { radius: 0, intensity: 0 });

        const sssOnly = makeMat();
        shaders.applySSSShader(sssOnly, { thickness: 0, wrap: 0, backlight: 0 });

        const bodySpine = makeMat();
        shaders.applyFurShader(bodySpine, { anisotropy: 0.4, specIntensity: 0.12 });
        shaders.applySpinalFlexShader(bodySpine, { halfLen: 2.68 });

        const compiledFur = makeShaderSource();
        furAndAo.onBeforeCompile(compiledFur, null);
        shaders.updateUniforms(furAndAo, { uAOIntensity: 0.25, uFurSpecIntensity: 0.08 });

        const compiledSpine = {
          uniforms: {},
          vertexShader: 'void main() {\\n#include <beginnormal_vertex>\\n#include <project_vertex>\\n#include <worldpos_vertex>\\n}',
          fragmentShader: 'void main() {\\n#include <normal_fragment_maps>\\n#include <dithering_fragment>\\n}',
        };
        bodySpine.onBeforeCompile(compiledSpine, null);
        shaders.updateUniforms(bodySpine, { uSpineBend: 0.42, uAxialStretch: 0.14 });

        const compiledSss = makeShaderSource();
        sssOnly.onBeforeCompile(compiledSss, null);

        const keyFurAo = furAndAo.customProgramCacheKey();
        const keySss = sssOnly.customProgramCacheKey();
        const keyBodySpine = bodySpine.customProgramCacheKey();

        shaders.removeAllShaders(sssOnly);
        const restoredKey = sssOnly.customProgramCacheKey();

        console.log(JSON.stringify({
          keyFurAo,
          keySss,
          keyBodySpine,
          restoredKey,
          distinctKeys: keyFurAo !== keySss && keyBodySpine !== keyFurAo,
          zeroAnisotropyPreserved: compiledFur.uniforms.uFurAnisotropy.value === 0,
          zeroRadiusPreserved: compiledFur.uniforms.uAORadius.value === 0,
          zeroSssPreserved:
            compiledSss.uniforms.uSSSThickness.value === 0
            && compiledSss.uniforms.uSSSWrap.value === 0
            && compiledSss.uniforms.uSSSBacklight.value === 0,
          flowDirAliasY: Number(compiledFur.uniforms.uFurFlowDir.value.y.toFixed(4)),
          flowDirAliasZ: Number(compiledFur.uniforms.uFurFlowDir.value.z.toFixed(4)),
          liveAoUpdated: compiledFur.uniforms.uAOIntensity.value === 0.25,
          liveFurUpdated: compiledFur.uniforms.uFurSpecIntensity.value === 0.08,
          worldFlowInjected: compiledFur.vertexShader.includes('vFurWorldFlow'),
          spineShaderInjected: compiledSpine.vertexShader.includes('annolidDeformSpinePos'),
          liveSpineBendUpdated: compiledSpine.uniforms.uSpineBend.value === 0.42,
          liveSpineStretchUpdated: compiledSpine.uniforms.uAxialStretch.value === 0.14,
        }));
        """,
        include_simulation=False,
    )
    assert result["distinctKeys"] is True
    assert result["keyFurAo"] == "base|annolid:fur+ao"
    assert result["keySss"] == "base|annolid:sss"
    assert result["keyBodySpine"] == "base|annolid:fur+spine"
    assert result["restoredKey"] == "base"
    assert result["zeroAnisotropyPreserved"] is True
    assert result["zeroRadiusPreserved"] is True
    assert result["zeroSssPreserved"] is True
    assert result["flowDirAliasY"] == pytest.approx(-0.6, abs=1e-4)
    assert result["flowDirAliasZ"] == pytest.approx(-0.8, abs=1e-4)
    assert result["liveAoUpdated"] is True
    assert result["liveFurUpdated"] is True
    assert result["worldFlowInjected"] is True
    assert result["spineShaderInjected"] is True
    assert result["liveSpineBendUpdated"] is True
    assert result["liveSpineStretchUpdated"] is True


def test_annolid_shaders_linear_hdr_injection_instancing_and_dynamic_lights():
    result = run_javascript(
        """
        import { AnnolidShaders } from './annolid/gui/assets/threejs/annolid_shaders.js';
        import { THREE } from './annolid/gui/assets/threejs/annolid_threejs_runtime.js';

        const shaders = new AnnolidShaders(THREE);
        const makeMat = () => ({
          needsUpdate: false,
          onBeforeCompile: () => {},
          customProgramCacheKey() { return 'std'; },
        });
        const makeFullShader = () => ({
          uniforms: {},
          vertexShader: [
            'void main() {',
            '#include <beginnormal_vertex>',
            '#include <project_vertex>',
            '#include <worldpos_vertex>',
            '}',
          ].join('\\n'),
          fragmentShader: [
            'void main() {',
            '#include <normal_fragment_maps>',
            '#include <tonemapping_fragment>',
            '#include <dithering_fragment>',
            '}',
          ].join('\\n'),
        });

        const coat = makeMat();
        shaders.applyFurShader(coat, { anisotropy: 32.0, specIntensity: 0.06 });
        shaders.applyContactAO(coat, { radius: 0.72, intensity: 0.16 });
        shaders.applyMicroDetail(coat, { scale: 48.0, strength: 0.012 });
        shaders.applySpinalFlexShader(coat, { halfLen: 2.68 });

        const compiledCoat = makeFullShader();
        coat.onBeforeCompile(compiledCoat, null);

        const sssMat = makeMat();
        shaders.applySSSShader(sssMat, { thickness: 0.5, backlight: 0.8 });
        const compiledSss = makeFullShader();
        sssMat.onBeforeCompile(compiledSss, null);

        const customKeyDir = new THREE.Vector3(0.0, 0.8, 0.6);
        shaders.updateUniforms(coat, {
          uFurKeyDir: customKeyDir,
          uFurRimDir: [0.0, 0.6, -0.8],
        });
        shaders.updateUniforms(sssMat, {
          uSSSKeyDir: customKeyDir,
          uSSSRimDir: [0.0, 0.6, -0.8],
        });

        const frag = compiledCoat.fragmentShader;
        const tonemapIdx = frag.indexOf('#include <tonemapping_fragment>');
        const furIdx = frag.indexOf('uFurSpecIntensity');
        const aoIdx = frag.indexOf('uAOIntensity');
        const sssFrag = compiledSss.fragmentShader;
        const sssTonemapIdx = sssFrag.indexOf('#include <tonemapping_fragment>');
        const sssIdx = sssFrag.indexOf('uSSSBacklight');

        console.log(JSON.stringify({
          furBeforeTonemap: furIdx > 0 && furIdx < tonemapIdx,
          aoBeforeTonemap: aoIdx > 0 && aoIdx < tonemapIdx,
          sssBeforeTonemap: sssIdx > 0 && sssIdx < sssTonemapIdx,
          hasInstancingSupport: compiledCoat.vertexShader.includes('#ifdef USE_INSTANCING'),
          hasSpineNormalTransform: compiledCoat.vertexShader.includes('annolidTransformSpineNormal'),
          hasSmoothMicroNoise:
            frag.includes('annolidValueNoise3D')
            && frag.includes('fwidth(lp)')
            && !frag.includes('43758.5453'),
          keyDirSynced:
            Math.abs(compiledCoat.uniforms.uFurKeyDir.value.y - 0.8) < 1e-5
            && Math.abs(compiledCoat.uniforms.uFurKeyDir.value.z - 0.6) < 1e-5
            && Math.abs(compiledSss.uniforms.uSSSKeyDir.value.z - 0.6) < 1e-5,
          rimDirSynced:
            Math.abs(compiledCoat.uniforms.uFurRimDir.value.z + 0.8) < 1e-5
            && Math.abs(compiledSss.uniforms.uSSSRimDir.value.z + 0.8) < 1e-5,
        }));
        """,
        include_simulation=False,
    )
    assert all(result.values()), f"Shader upgrade contract failed: {result}"


def test_mouse_model_optimization_and_single_pass_material_contracts():
    result = run_javascript(
        """
        import { THREE } from './annolid/gui/assets/threejs/annolid_threejs_runtime.js';
        import { AnnolidShaders } from './annolid/gui/assets/threejs/annolid_shaders.js';
        import { createMouseModel } from './annolid/gui/assets/threejs/two_mice_model.js';
        import { createSeededRandom } from './annolid/gui/assets/threejs/two_mice_simulation.js';
        """
        + _CANVAS_DOCUMENT_STUB_JS
        + """
        let canvasCreateCount = 0;
        const origCreate = globalThis.document.createElement;
        globalThis.document.createElement = (...args) => {
          canvasCreateCount++;
          return origCreate(...args);
        };

        const model = createMouseModel(THREE, new AnnolidShaders(THREE), createSeededRandom(91));
        const canvasesAfterInit = canvasCreateCount;
        const beddingA = model.getHomeCageBeddingMaps();
        const canvasesAfterFirstBedding = canvasCreateCount;
        const beddingB = model.homeCageBeddingMaps;
        const canvasesAfterSecondBedding = canvasCreateCount;

        const firstCoatMat = model.createCoatMaterial('#151416', '#4c3e40', 0.96, {});
        const secondCoatMat = model.createCoatMaterial(
          '#151416', '#4c3e40', 0.96, {}, { reuseMap: firstCoatMat.map }
        );
        const sharedCoatMaps =
          firstCoatMat.map === secondCoatMat.map
          && firstCoatMat.normalMap === secondCoatMat.normalMap
          && firstCoatMat.roughnessMap === secondCoatMat.roughnessMap;

        const whiskers = model.createAnatomicalWhiskers(0x3a3533, true, 0.72);
        const supra = model.createSupraorbitalWhiskers(0x3a3533, true, 0.62);
        const fur = model.generateMultiLayerFur(model.deformBody, 0.05, '#151416', false);
        const guardMesh = fur.children[1];
        const nrmAttr = guardMesh.geometry.attributes.normal;
        let minOutwardNormalY = Infinity;
        for (let i = 0; i < nrmAttr.count; i++) {
          minOutwardNormalY = Math.min(minOutwardNormalY, nrmAttr.getY(i));
        }

        const foreChain = model.createForelimbChain(secondCoatMat, model.fleshMatBase, {}, 0.1, '#151416', 'L');
        let anyTransmissive = (model.fleshMatBase.transmission || 0) > 0;
        foreChain.traverse(node => {
          if (!node.material) return;
          const mats = Array.isArray(node.material) ? node.material : [node.material];
          for (const m of mats) {
            if ((m?.transmission || 0) > 0) anyTransmissive = true;
          }
        });

        model.disposeSubject(whiskers);
        model.disposeSubject(supra);
        model.disposeSubject(fur);
        model.disposeSubject(foreChain);
        firstCoatMat.map?.dispose?.();
        firstCoatMat.dispose();
        secondCoatMat.dispose();
        model.disposeSharedResources();

        console.log(JSON.stringify({
          lazyBeddingGeneratedOnDemand: canvasesAfterFirstBedding === canvasesAfterInit + 3,
          lazyBeddingCached: beddingA === beddingB && canvasesAfterSecondBedding === canvasesAfterFirstBedding,
          sharedCoatMaps,
          whiskersMergedSingleDraw:
            whiskers.children.length === 1
            && whiskers.children[0].isMesh
            && whiskers.children[0].name.includes('vibrissa'),
          supraMergedSingleDraw:
            supra.children.length === 1
            && supra.children[0].isMesh
            && supra.children[0].name.includes('vibrissa'),
          smoothOutwardFurNormals: minOutwardNormalY > 0.75,
          furSkipsSelfShadowAcne: fur.children.every(c => c.receiveShadow === false),
          zeroTransmissionPassMaterials: !anyTransmissive,
        }));
        """,
        include_simulation=False,
    )
    assert all(result.values()), f"Model optimization contract failed: {result}"


def test_threejs_runtime_and_two_mice_assets_have_no_external_cdn_imports():
    assets = REPO_ROOT / "annolid/gui/assets/threejs"
    offline_files = (
        "annolid_threejs_runtime.js",
        "annolid_threejs_css2d.js",
        "annolid_shaders.js",
        "annolid_gaussian_splats.js",
        "two_mice.html",
        "fly_brain_mouse.html",
        "two_mice_scene.js",
        "two_mice_model.js",
        "two_mice_arenas.js",
        "two_mice_simulation.js",
        "two_mice_control.js",
        "two_mice_fly_brain.js",
        "swarm_visualizer.html",
    )
    for name in offline_files:
        text = (assets / name).read_text(encoding="utf-8")
        assert "esm.sh" not in text, f"{name} still references esm.sh"
        assert "https://" not in text, f"{name} still references external https URL"

    result = run_javascript(
        """
        import {
          THREE,
          OrbitControls,
          RoomEnvironment,
          GUI,
        } from './annolid/gui/assets/threejs/annolid_threejs_runtime.js';
        import {
          CSS2DRenderer,
          CSS2DObject,
        } from './annolid/gui/assets/threejs/annolid_threejs_css2d.js';

        console.log(JSON.stringify({
          revision: THREE.REVISION,
          hasOrbitControls: typeof OrbitControls === 'function',
          hasRoomEnvironment: typeof RoomEnvironment === 'function',
          hasGui: typeof GUI === 'function',
          hasCss2d: typeof CSS2DRenderer === 'function' && typeof CSS2DObject === 'function',
        }));
        """,
        include_simulation=False,
    )
    assert result == {
        "revision": "182",
        "hasOrbitControls": True,
        "hasRoomEnvironment": True,
        "hasGui": True,
        "hasCss2d": True,
    }


_CANVAS_DOCUMENT_STUB_JS = """
globalThis.document = {
  createElement() {
    return {
      width: 0,
      height: 0,
      getContext() {
        return new Proxy({}, {
          get(_t, key) {
            if (key === 'createRadialGradient' || key === 'createLinearGradient') {
              return () => ({ addColorStop() {} });
            }
            if (key === 'getImageData') {
              return (_x, _y, w, h) => ({ data: new Uint8ClampedArray(w * h * 4) });
            }
            return () => {};
          },
        });
      },
    };
  },
};
"""


def test_mouse_model_fur_options_and_in_place_anatomy_rebuild():
    result = run_javascript(
        """
        import { THREE } from './annolid/gui/assets/threejs/annolid_threejs_runtime.js';
        import { AnnolidShaders } from './annolid/gui/assets/threejs/annolid_shaders.js';
        import { createMouseModel } from './annolid/gui/assets/threejs/two_mice_model.js';
        import { createSeededRandom } from './annolid/gui/assets/threejs/two_mice_simulation.js';
        """
        + _CANVAS_DOCUMENT_STUB_JS
        + """
        const model = createMouseModel(THREE, new AnnolidShaders(THREE), createSeededRandom(77));
        const posAttrRef = model.bodyGeo.attributes.position;
        model.bodyGeo.computeBoundingBox();
        const initialSpanZ = model.bodyGeo.boundingBox.max.z - model.bodyGeo.boundingBox.min.z;
        model.PROP.bodyLength = 3.4;
        model.rebuildSharedAnatomyGeometries();
        const rebuiltSpanZ = model.bodyGeo.boundingBox.max.z - model.bodyGeo.boundingBox.min.z;
        const sameBufferRef = model.bodyGeo.attributes.position === posAttrRef;

        const defaultCoat = model.generateMultiLayerFur(model.deformBody, 0.1, '#ffffff', false);
        const explicitDefaultCoat = model.generateMultiLayerFur(
          model.deformBody,
          0.1,
          '#ffffff',
          false,
          { furGuardRatio: 0.5, furLength: 1.0, furClumpiness: 0.3 }
        );
        const underOnly = model.generateMultiLayerFur(
          model.deformBody,
          0.1,
          '#ffffff',
          false,
          { furGuardRatio: 0.0, furLength: 1.5, furClumpiness: 0.8 }
        );
        const defaultCounts = defaultCoat.children.map(layer => layer.count);
        const explicitCounts = explicitDefaultCoat.children.map(layer => layer.count);
        const underOnlyCounts = underOnly.children.map(layer => layer.count);
        const hairlessCoat = model.generateMultiLayerFur(
          model.deformBody,
          0.0,
          '#f0c4bc',
          false
        );
        const hairlessMat = model.createCoatMaterial('#f0c4bc', '#efc0b8', 0.0, {});
        const hasAlbinoEyeMap = Boolean(model.albinoEyeIrisMap?.isTexture);

        model.disposeSubject(defaultCoat);
        model.disposeSubject(explicitDefaultCoat);
        model.disposeSubject(underOnly);
        model.disposeSubject(hairlessCoat);
        hairlessMat.dispose();
        model.disposeSharedResources();

        console.log(JSON.stringify({
          initialSpanZ: Number(initialSpanZ.toFixed(3)),
          rebuiltSpanZ: Number(rebuiltSpanZ.toFixed(3)),
          sameBufferRef,
          defaultCounts,
          explicitCounts,
          underOnlyCounts,
          hairlessLayerCount: hairlessCoat.children.length,
          hairlessHasRoughnessMap: Boolean(hairlessMat.roughnessMap),
          hasAlbinoEyeMap,
        }));
        """,
        include_simulation=False,
    )
    assert result["initialSpanZ"] == pytest.approx(5.36, abs=0.02)
    assert result["rebuiltSpanZ"] == pytest.approx(6.80, abs=0.02)
    assert result["sameBufferRef"] is True
    assert result["defaultCounts"] == result["explicitCounts"] == [3800, 2200]
    assert result["underOnlyCounts"] == [7600]
    assert result["hairlessLayerCount"] == 0
    assert result["hairlessHasRoughnessMap"] is False
    assert result["hasAlbinoEyeMap"] is True

    scene_js = (
        REPO_ROOT / "annolid" / "gui" / "assets" / "threejs" / "two_mice_scene.js"
    ).read_text(encoding="utf-8")
    assert "params.furDensity ?? 0.85" in scene_js
    assert "params.furDensity || 0.85" not in scene_js


def test_mouse_model_dorsal_skull_and_anterior_neck_geometry():
    result = run_javascript(
        """
        import { THREE } from './annolid/gui/assets/threejs/annolid_threejs_runtime.js';
        import { AnnolidShaders } from './annolid/gui/assets/threejs/annolid_shaders.js';
        import { createMouseModel } from './annolid/gui/assets/threejs/two_mice_model.js';
        import { createSeededRandom } from './annolid/gui/assets/threejs/two_mice_simulation.js';
        """
        + _CANVAS_DOCUMENT_STUB_JS
        + """
        const model = createMouseModel(THREE, new AnnolidShaders(THREE), createSeededRandom(77));

        const isFiniteVec = (v) =>
          Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z);
        const symmetricDeform = (fn, x, y, z) => {
          const left = new THREE.Vector3(x, y, z);
          const right = new THREE.Vector3(-x, y, z);
          fn(left);
          fn(right);
          return (
            isFiniteVec(left)
            && isFiniteVec(right)
            && Math.abs(left.x + right.x) < 1e-9
            && Math.abs(left.y - right.y) < 1e-9
            && Math.abs(left.z - right.z) < 1e-9
          );
        };

        const limb = model.createForelimbChain(
          model.fleshMatBase, model.fleshMatBase, {}, 0, '#151416', 'L'
        );
        const radius = limb._forearm.children.find(c => c.geometry?.type === 'CapsuleGeometry');
        const shaft = radius.geometry.attributes.position;
        const half = radius.geometry.parameters.height / 2;
        const levels = new Set();
        for (let i = 0; i < shaft.count; i++) {
          const y = shaft.getY(i);
          if (Math.abs(y) < half * 0.99) levels.add(y);
        }
        // A threshold on flank x used to introduce a step in the shoulder.
        let maxShoulderStep = 0;
        const prev = new THREE.Vector3();
        for (let i = 0; i <= 600; i++) {
          const x = i * 0.0005;
          const pt = new THREE.Vector3(x, Math.sqrt(1 - x*x - 0.48**2), 0.48);
          model.deformBody(pt);
          if (i) maxShoulderStep = Math.max(maxShoulderStep, prev.distanceTo(pt));
          prev.copy(pt);
        }
        // Coincident vertices in the ear cup must share a shading normal.
        const ear = model.buildMouseEar({
          sideSign: 1, eSize: 0.68, strain: {}, skinColor: '#4c3e40',
          furColor: '#151416', density: 0, asymmetryTilt: 0, asymmetryYaw: 0,
          heightOffset: 0, outerMat: model.fleshMatBase, innerMat: model.fleshMatBase
        });
        const shell = ear.getObjectByName('pinna-shell').geometry;
        const {position, normal} = shell.attributes;
        const seen = new Map();
        let normalGap = 0;
        for (let i = 0; i < position.count; i++) {
          const key = new THREE.Vector3().fromBufferAttribute(position, i)
            .toArray().map(v => Math.round(v * 1e6)).join(',');
          const n = new THREE.Vector3().fromBufferAttribute(normal, i);
          if (seen.has(key)) normalGap = Math.max(normalGap, seen.get(key).distanceTo(n));
          seen.set(key, n);
        }

        // Dorsal skull midline contour from occiput (zNorm=0.05) to muzzle tip (zNorm=0.98).
        const dorsal = [];
        for (let i = 0; i <= 40; i++) {
          const zNorm = 0.05 + (0.98 - 0.05) * (i / 40);
          const z = zNorm * 2 - 1;
          const y = Math.sqrt(Math.max(0, 1 - z * z));
          const v = new THREE.Vector3(0, y, z);
          model.deformHead(v);
          dorsal.push({ zNorm, x: v.x, y: v.y, z: v.z, finite: isFiniteVec(v) });
        }
        let dorsalMaxSecondDiff = 0;
        let dorsalZMonotonic = true;
        for (let i = 1; i < dorsal.length; i++) {
          if (dorsal[i].z <= dorsal[i - 1].z) dorsalZMonotonic = false;
        }
        for (let i = 1; i < dorsal.length - 1; i++) {
          const d2 = Math.abs(dorsal[i + 1].y - 2 * dorsal[i].y + dorsal[i - 1].y);
          dorsalMaxSecondDiff = Math.max(dorsalMaxSecondDiff, d2);
        }
        const dorsalPeak = dorsal.reduce((a, b) => (b.y > a.y ? b : a));
        const dorsalEnd = dorsal[dorsal.length - 1];

        // Lateral head taper along equator (cranio-rostral wedge).
        const headWidths = [0.30, 0.50, 0.70, 0.90, 0.96].map((zNorm) => {
          const z = zNorm * 2 - 1;
          const x = Math.sqrt(Math.max(0, 1 - z * z));
          const v = new THREE.Vector3(x, 0, z);
          model.deformHead(v);
          return v.x;
        });

        // Anterior torso-to-neck transition across dense zNorm samples (0.50..0.96).
        const anterior = [];
        for (let i = 0; i <= 30; i++) {
          const zNorm = 0.50 + (0.96 - 0.50) * (i / 30);
          const z = zNorm * 2 - 1;
          const r = Math.sqrt(Math.max(0, 1 - z * z));
          const lat = new THREE.Vector3(r, 0, z);
          const dor = new THREE.Vector3(0, r, z);
          const ven = new THREE.Vector3(0, -r, z);
          model.deformBody(lat);
          model.deformBody(dor);
          model.deformBody(ven);
          anterior.push({
            zNorm,
            x: lat.x,
            dorY: dor.y,
            venY: ven.y,
            height: dor.y - ven.y,
            z: lat.z,
            finite: isFiniteVec(lat) && isFiniteVec(dor) && isFiniteVec(ven),
          });
        }
        let bodyZMonotonic = true;
        let maxD2X = 0;
        let maxD2Dor = 0;
        let maxD2Ven = 0;
        for (let i = 1; i < anterior.length; i++) {
          if (anterior[i].z <= anterior[i - 1].z) bodyZMonotonic = false;
        }
        for (let i = 1; i < anterior.length - 1; i++) {
          maxD2X = Math.max(maxD2X, Math.abs(anterior[i + 1].x - 2 * anterior[i].x + anterior[i - 1].x));
          maxD2Dor = Math.max(maxD2Dor, Math.abs(anterior[i + 1].dorY - 2 * anterior[i].dorY + anterior[i - 1].dorY));
          maxD2Ven = Math.max(maxD2Ven, Math.abs(anterior[i + 1].venY - 2 * anterior[i].venY + anterior[i - 1].venY));
        }
        const sampleBodySection = (zNorm) => {
          const z = zNorm * 2 - 1;
          const r = Math.sqrt(Math.max(0, 1 - z * z));
          const lat = new THREE.Vector3(r, 0, z);
          const dor = new THREE.Vector3(0, r, z);
          const ven = new THREE.Vector3(0, -r, z);
          model.deformBody(lat);
          model.deformBody(dor);
          model.deformBody(ven);
          return { halfWidth: lat.x, height: dor.y - ven.y };
        };
        const bodySections = [0.50, 0.65, 0.75, 0.85, 0.92, 0.96].map(sampleBodySection);

        // Cervical mantle and core inset continuity.
        const neckProfiles = [0, 0.25, 0.5, 0.75, 1.0].map((t) => model.getCervicalMantleProfile(t));
        const coreInsetRatios = [-0.9, -0.5, 0.0, 0.5, 0.9].map((z) => {
          const rawT = (z + 1) * 0.5;
          const mantle = model.getCervicalMantleProfile(rawT * 0.96);
          const r = Math.sqrt(Math.max(0, 1 - z * z));
          const v = new THREE.Vector3(r, 0, z);
          model.deformCervicalCore(v);
          return v.x / mantle.radiusX;
        });

        const headSymmetric = [0.25, 0.60, 0.85].every((zNorm) => {
          const z = zNorm * 2 - 1;
          const r = Math.sqrt(Math.max(0, 1 - z * z));
          return symmetricDeform(model.deformHead, r * 0.7, r * 0.7, z);
        });
        const bodySymmetric = [0.30, 0.65, 0.88].every((zNorm) => {
          const z = zNorm * 2 - 1;
          const r = Math.sqrt(Math.max(0, 1 - z * z));
          return symmetricDeform(model.deformBody, r * 0.7, r * 0.7, z);
        });

        model.disposeSharedResources();

        console.log(JSON.stringify({
          dorsalFiniteAndMidline: dorsal.every((p) => p.finite && Math.abs(p.x) < 1e-9),
          shaftLevels: levels.size, maxShoulderStep, normalGap,
          headSymmetric,
          bodySymmetric,
          dorsalZMonotonic,
          dorsalMaxSecondDiff,
          dorsalPeakZNorm: dorsalPeak.zNorm,
          dorsalCrownToTipDrop: dorsalPeak.y - dorsalEnd.y,
          headWidths,
          anteriorFinite: anterior.every((p) => p.finite),
          bodyZMonotonic,
          maxD2X,
          maxD2Dor,
          maxD2Ven,
          bodySections,
          neckProfiles,
          coreInsetRatios,
        }));
        """,
        include_simulation=False,
    )

    assert result["shaftLevels"] >= 4
    assert (result["maxShoulderStep"], result["normalGap"]) == pytest.approx(
        (0, 0), abs=0.001
    )
    assert result["dorsalFiniteAndMidline"] is True
    assert result["headSymmetric"] is True
    assert result["bodySymmetric"] is True
    assert result["dorsalZMonotonic"] is True
    assert result["dorsalMaxSecondDiff"] < 0.08
    assert 0.18 <= result["dorsalPeakZNorm"] <= 0.55
    assert result["dorsalCrownToTipDrop"] > 0.35

    head_widths = result["headWidths"]
    assert head_widths[1] > head_widths[2] > head_widths[3] > head_widths[4] > 0
    assert head_widths[3] < head_widths[0] * 0.5

    assert result["anteriorFinite"] is True
    assert result["bodyZMonotonic"] is True
    assert result["maxD2X"] < 0.05
    assert result["maxD2Dor"] < 0.05
    assert result["maxD2Ven"] < 0.05

    sections = result["bodySections"]
    half_widths = [s["halfWidth"] for s in sections]
    heights = [s["height"] for s in sections]
    assert all(a > b > 0 for a, b in zip(half_widths, half_widths[1:]))
    assert all(a > b > 0 for a, b in zip(heights, heights[1:]))
    assert half_widths[4] < half_widths[1] * 0.65
    assert heights[4] < heights[1] * 0.75

    neck_profiles = result["neckProfiles"]
    assert all(
        a["z"] < b["z"]
        and a["centerY"] < b["centerY"]
        and a["radiusX"] > b["radiusX"] > 0
        and a["radiusY"] > b["radiusY"] > 0
        for a, b in zip(neck_profiles, neck_profiles[1:])
    )

    core_ratios = result["coreInsetRatios"]
    assert all(0.0 < ratio < 1.0 for ratio in core_ratios)
    assert core_ratios[-1] < core_ratios[2]


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "frame_count": 1,
            "train_frames": 1,
            "fps": 5,
            "seed": 1,
            "width": 640,
            "height": 480,
        },
        {
            "frame_count": 6,
            "train_frames": 0,
            "fps": 5,
            "seed": 1,
            "width": 640,
            "height": 480,
        },
        {
            "frame_count": 6,
            "train_frames": 6,
            "fps": 5,
            "seed": 1,
            "width": 640,
            "height": 480,
        },
        {
            "frame_count": 6,
            "train_frames": 4,
            "fps": 0,
            "seed": 1,
            "width": 640,
            "height": 480,
        },
        {
            "frame_count": 6,
            "train_frames": 4,
            "fps": 5,
            "seed": 1,
            "width": 64,
            "height": 480,
        },
    ],
)
def test_generate_dataset_rejects_invalid_options_before_browser_launch(
    tmp_path: Path, kwargs: dict[str, int]
):
    from scripts.generate_two_mice_pose_dataset import generate_dataset

    with pytest.raises(ValueError):
        generate_dataset(tmp_path / "invalid_out", **kwargs)
    assert not (tmp_path / "invalid_out").exists()


def test_gaussian_splat_engine_sorting_lod_ply_parser_and_mouse_pelage():
    result = run_javascript(
        """
        import { THREE } from './annolid/gui/assets/threejs/annolid_threejs_runtime.js';
        import { AnnolidShaders } from './annolid/gui/assets/threejs/annolid_shaders.js';
        import {
          radicalInverseBase2,
          GaussianSplatDepthSorter,
          createGaussianSplatMesh,
          AnnolidGaussianSplatManager,
          detectGaussianSplatPLY,
          parseGaussianSplatPLY,
        } from './annolid/gui/assets/threejs/annolid_gaussian_splats.js';
        import { createMouseModel } from './annolid/gui/assets/threejs/two_mice_model.js';
        import { createSeededRandom } from './annolid/gui/assets/threejs/two_mice_simulation.js';
        """
        + _CANVAS_DOCUMENT_STUB_JS
        + """
        // 1. Van der Corput stratified sampling
        const vdc = [1, 2, 3, 4].map(radicalInverseBase2);

        // 2. Zero-GC 16-bit counting/radix depth sorter (back-to-front & static-camera cache)
        const sorter = new GaussianSplatDepthSorter(4);
        const testPositions = new Float32Array([
          0, 0, -2,   // idx 0: near
          0, 0, -10,  // idx 1: far
          0, 0, -5,   // idx 2: mid
          0, 0, -1,   // idx 3: closest
        ]);
        const needsBefore = sorter.needsSort(0, 0, 0, 0, 0, -1, 4);
        const backToFront = Array.from(sorter.sort(testPositions, 4, 0, 0, 0, 0, 0, -1, false));
        const needsStatic = sorter.needsSort(0, 0, 0, 0, 0, -1, 4);
        const frontToBack = Array.from(sorter.sort(testPositions, 4, 0, 0, 0, 0, 0, -1, true));

        // 3. Real binary little-endian 3DGS PLY detection & anisotropic parsing
        const header = [
          'ply',
          'format binary_little_endian 1.0',
          'element vertex 3',
          'property float x',
          'property float y',
          'property float z',
          'property float f_dc_0',
          'property float f_dc_1',
          'property float f_dc_2',
          'property float opacity',
          'property float scale_0',
          'property float scale_1',
          'property float scale_2',
          'property float rot_0',
          'property float rot_1',
          'property float rot_2',
          'property float rot_3',
          'end_header\\n',
        ].join('\\n');
        const headerBytes = new TextEncoder().encode(header);
        const stride = 14 * 4;
        const buf = new ArrayBuffer(headerBytes.length + 3 * stride);
        new Uint8Array(buf, 0, headerBytes.length).set(headerBytes);
        const dv = new DataView(buf, headerBytes.length);
        for (let i = 0; i < 3; i++) {
          const b = i * stride;
          dv.setFloat32(b + 0, i * 1.5, true);
          dv.setFloat32(b + 4, 0.5, true);
          dv.setFloat32(b + 8, -2.0 - i, true);
          dv.setFloat32(b + 12, 0.8, true);
          dv.setFloat32(b + 16, 0.2, true);
          dv.setFloat32(b + 20, -0.4, true);
          dv.setFloat32(b + 24, 2.2, true); // sigmoid(2.2) ~ 0.90
          dv.setFloat32(b + 28, -2.0, true); // exp(-2) ~ 0.135
          dv.setFloat32(b + 32, -3.0, true);
          dv.setFloat32(b + 36, -3.5, true);
          dv.setFloat32(b + 40, 1.0, true); // identity quat
          dv.setFloat32(b + 44, 0.0, true);
          dv.setFloat32(b + 48, 0.0, true);
          dv.setFloat32(b + 52, 0.0, true);
        }
        const detectedPly = detectGaussianSplatPLY(buf);
        const parsedPly = parseGaussianSplatPLY(buf);
        const plyMesh = createGaussianSplatMesh(THREE, parsedPly, {
          modifier: 'raw3dgs',
          stochastic: false,
          sortable: true,
        });

        // 4. Mouse volumetric Gaussian pelage + manager LOD budget + denoiser postFX
        const shaders = new AnnolidShaders(THREE);
        const model = createMouseModel(THREE, shaders, createSeededRandom(55));
        const bodySplatGroup = model.generateGaussianSplatPelage(
          model.deformBody,
          0.5,
          '#7d6245',
          false,
          { enableSpineFlex: true, isAgouti: true, stochastic: true }
        );
        const headSplatGroup = model.generateGaussianSplatPelage(
          model.deformHead,
          0.5,
          '#eae3d7',
          true,
          { stochastic: true }
        );
        const tailPlume = model.createGaussianTailRootPlume('#151416', 0.5);
        const earHalo = model.createGaussianEarRimHalo('#eae3d7', '#e7aea8', 0.5, 1);

        const bodySplatMesh = bodySplatGroup.children[0];
        const headSplatMesh = headSplatGroup.children[0];
        const bodyMeta = bodySplatMesh.geometry.attributes.aSplatMeta.array;
        let lodMonotonic = true;
        for (let i = 1; i < bodySplatMesh.userData.gaussianSplat.totalCount; i++) {
          if (bodyMeta[i * 4] < bodyMeta[(i - 1) * 4] - 1e-6) {
            lodMonotonic = false;
            break;
          }
        }

        // Verify head pelage respects periorbital eye clearance
        const anchors = model.getHeadFeatureAnchors();
        const headPosArr = headSplatMesh.geometry.attributes.aSplatPos.array;
        let minEyeDist = Infinity;
        for (let i = 0; i < headSplatMesh.userData.gaussianSplat.totalCount; i++) {
          const x = headPosArr[i * 3], y = headPosArr[i * 3 + 1], z = headPosArr[i * 3 + 2];
          const dL = Math.hypot(x - anchors.eyeL.position.x, y - anchors.eyeL.position.y, z - anchors.eyeL.position.z);
          const dR = Math.hypot(x - anchors.eyeR.position.x, y - anchors.eyeR.position.y, z - anchors.eyeR.position.z);
          minEyeDist = Math.min(minEyeDist, dL, dR);
        }

        // Manager budget governor & camera-distance continuous LOD
        const mgr = new AnnolidGaussianSplatManager(THREE, { splatBudget: 6000, autoLod: true });
        mgr.registerTree(bodySplatGroup);
        mgr.registerTree(headSplatGroup);
        const fakeCam = new THREE.PerspectiveCamera(35, 1.5, 0.1, 200);
        fakeCam.position.set(0, 12, 48);
        fakeCam.updateMatrixWorld(true);
        const fakeRenderer = {
          getPixelRatio: () => 2,
          getSize: v => v.set(1200, 800),
        };
        mgr.update(fakeRenderer, fakeCam, 1.25, { deterministic: true });
        const statsFar = mgr.getStats();

        // Toggle stochastic vs alpha soft
        mgr.setStochasticMode(false);
        const alphaModeTransparent = bodySplatMesh.material.transparent === true
          && bodySplatMesh.material.depthWrite === false;
        mgr.setStochasticMode(true);
        const stochModeDepthWrite = bodySplatMesh.material.transparent === false
          && bodySplatMesh.material.depthWrite === true;

        // Verify bilateral denoiser + specular glint in AnnolidShaders postFX
        const post = shaders.createPostProcessing(
          { getSize: v => v.set(640, 480), getPixelRatio: () => 1, outputColorSpace: THREE.SRGBColorSpace },
          { denoiseStrength: 0.65, denoiseEdgeSharpness: 18.0, specGlint: 0.15 }
        );
        const hasDenoiseUniforms =
          post.uniforms.uDenoiseStrength.value === 0.65
          && post.uniforms.uDenoiseEdgeSharpness.value === 18.0
          && post.uniforms.uSpecGlint.value === 0.15;

        post.dispose();
        plyMesh.geometry.dispose();
        plyMesh.material.dispose();
        model.disposeSubject(bodySplatGroup);
        model.disposeSubject(headSplatGroup);
        model.disposeSubject(tailPlume);
        model.disposeSubject(earHalo);
        model.disposeSharedResources();

        console.log(JSON.stringify({
          vdc,
          needsBefore,
          needsStatic,
          backToFront,
          frontToBack,
          detectedPly,
          parsedPlyCount: parsedPly.count,
          parsedPlyOpacity: Number(parsedPly.colors[3].toFixed(3)),
          parsedPlyScale0: Number(parsedPly.scales[0].toFixed(3)),
          plyHasFogUniform: Boolean(plyMesh.material.uniforms.fogColor),
          bodySingleDrawCall: bodySplatGroup.children.length === 1 && bodySplatMesh.userData.isGaussianSplat,
          bodyHasSpineFlex: Boolean(bodySplatMesh.material.uniforms.uSpineBend),
          lodMonotonic,
          minEyeDist: Number(minEyeDist.toFixed(4)),
          statsFarWithinBudget: statsFar.activeSplats > 0 && statsFar.activeSplats <= 6100,
          statsFarLodReduced: statsFar.lodPercent < 100,
          alphaModeTransparent,
          stochModeDepthWrite,
          hasDenoiseUniforms,
          tailPlumeIsSplat: Boolean(tailPlume.userData?.isGaussianSplat),
          earHaloIsSplat: Boolean(earHalo.userData?.isGaussianSplat),
        }));
        """,
        include_simulation=False,
    )
    assert result["vdc"] == [0.5, 0.25, 0.75, 0.125]
    assert result["needsBefore"] is True
    assert result["needsStatic"] is False
    assert result["backToFront"] == [1, 2, 0, 3]
    assert result["frontToBack"] == [3, 0, 2, 1]
    assert result["detectedPly"] is True
    assert result["parsedPlyCount"] == 3
    assert result["parsedPlyOpacity"] == pytest.approx(0.900, abs=0.01)
    assert result["parsedPlyScale0"] == pytest.approx(0.135, abs=0.005)
    assert result["plyHasFogUniform"] is True
    assert result["bodySingleDrawCall"] is True
    assert result["bodyHasSpineFlex"] is True
    assert result["lodMonotonic"] is True
    assert result["minEyeDist"] > 0.14
    assert result["statsFarWithinBudget"] is True
    assert result["statsFarLodReduced"] is True
    assert result["alphaModeTransparent"] is True
    assert result["stochModeDepthWrite"] is True
    assert result["hasDenoiseUniforms"] is True
    assert result["tailPlumeIsSplat"] is True
    assert result["earHaloIsSplat"] is True


def test_gaussian_splat_bounds_active_lod_sorting_ply_hardening_and_manager_sync():
    """Verify residual edge cases: custom computeBoundingBox/Sphere, local-space active-LOD sorting,
    stochastic restoration of monotonic LOD order, NaN-scale / misordered-element PLY safety,
    and immediate manager totalSplats sync on register/unregister."""
    result = run_javascript(
        """
        const { THREE } = await import('./annolid/gui/assets/threejs/annolid_threejs_runtime.js');
        const {
          createGaussianSplatMesh,
          AnnolidGaussianSplatManager,
          detectGaussianSplatPLY,
          parseGaussianSplatPLY,
        } = await import('./annolid/gui/assets/threejs/annolid_gaussian_splats.js');

        // 1. Custom computeBoundingBox/Sphere must reflect aSplatPos, not the unit quad [-1..1]
        const count = 4;
        const positions = new Float32Array([
          10, 0, -2,   // idx 0 (LOD 0.00): near when cam looks along -Z from z=5
          10, 0, -10,  // idx 1 (LOD 0.33): far
          10, 0, -6,   // idx 2 (LOD 0.67): mid
          10, 0, -14,  // idx 3 (LOD 1.00): farthest (dropped at 50% LOD)
        ]);
        const axisU = new Float32Array([1,0,0, 1,0,0, 1,0,0, 1,0,0]);
        const axisV = new Float32Array([0,1,0, 0,1,0, 0,1,0, 0,1,0]);
        const scales = new Float32Array([0.1,0.1,0.1, 0.1,0.1,0.1, 0.1,0.1,0.1, 0.1,0.1,0.1]);
        const colors = new Float32Array([1,0,0,0.9, 0,1,0,0.9, 0,0,1,0.9, 1,1,0,0.9]);
        const meta = new Float32Array([0.0,0.5,0.1,0.5, 0.333,0.5,0.2,0.5, 0.667,0.5,0.3,0.5, 1.0,0.5,0.4,0.5]);

        const mesh = createGaussianSplatMesh(
          THREE,
          { count, positions, axisU, axisV, scales, colors, meta },
          { modifier: 'raw3dgs', stochastic: false, sortable: true }
        );
        mesh.geometry.computeBoundingBox();
        mesh.geometry.computeBoundingSphere();
        const bboxMinX = mesh.geometry.boundingBox.min.x;
        const bboxMaxX = mesh.geometry.boundingBox.max.x;
        const sphereCenterX = mesh.geometry.boundingSphere.center.x;

        // 2. Local-space active-LOD sorting: move & rotate mesh 180 deg around Y, cut LOD to 50% (2 splats)
        // Only source indices [0, 1] are active; after 180 deg Y rotation, local z=-2 -> world z=+2, local z=-10 -> world z=+10.
        // Camera at (0, 0, 20) looking along -Z sees local z=-10 (world z=+10) CLOSER than local z=-2 (world z=+2).
        // So back-to-front order of active prefix [0, 1] must place idx 0 (local z=-2) FIRST, idx 1 (local z=-10) SECOND!
        mesh.position.set(5, 0, 0);
        mesh.rotation.y = Math.PI;
        mesh.updateMatrixWorld(true);
        const gs = mesh.userData.gaussianSplat;
        gs.setLodFraction(0.5); // activeCount = 2 (indices 0 & 1)
        const cam = new THREE.PerspectiveCamera(45, 1, 0.1, 100);
        cam.position.set(0, 0, 20);
        cam.lookAt(0, 0, 0);
        cam.updateMatrixWorld(true);
        const sortedFirst = gs.sortForCamera(cam);
        const sortedZ0 = mesh.geometry.attributes.aSplatPos.array[2];
        const sortedZ1 = mesh.geometry.attributes.aSplatPos.array[5];

        // Now look from opposite side (z=-20 toward +Z): local z=-2 is now CLOSER, so back-to-front flips to [-10, -2]
        cam.position.set(0, 0, -20);
        cam.lookAt(0, 0, 0);
        cam.updateMatrixWorld(true);
        const sortedFlipped = gs.sortForCamera(cam);
        const flippedZ0 = mesh.geometry.attributes.aSplatPos.array[2];
        const flippedZ1 = mesh.geometry.attributes.aSplatPos.array[5];

        // 3. Switching back to stochastic mode must restore original monotonic LOD order
        gs.setStochasticMode(true);
        const restoredZ0 = mesh.geometry.attributes.aSplatPos.array[2];
        const restoredZ1 = mesh.geometry.attributes.aSplatPos.array[5];
        const restoredMeta0 = mesh.geometry.attributes.aSplatMeta.array[0];
        const restoredMeta1 = mesh.geometry.attributes.aSplatMeta.array[4];

        // 4. Manager immediately reflects register/unregister totals without needing update()
        const mgr = new AnnolidGaussianSplatManager(THREE, { splatBudget: 10000 });
        mgr.register(mesh);
        const totalAfterRegister = mgr.getStats().totalSplats;
        mgr.unregister(mesh);
        const totalAfterUnregister = mgr.getStats().totalSplats;

        // 5. PLY hardening: NaN scale_0..2 produces finite scales; preceding non-empty element rejected
        const goodHeader = [
          'ply',
          'format binary_little_endian 1.0',
          'element vertex 1',
          'property float x',
          'property float y',
          'property float z',
          'property float f_dc_0',
          'property float f_dc_1',
          'property float f_dc_2',
          'property float opacity',
          'property float scale_0',
          'property float scale_1',
          'property float scale_2',
          'property float rot_0',
          'property float rot_1',
          'property float rot_2',
          'property float rot_3',
          'end_header',
          '',
        ].join('\\n');
        const goodHdrBytes = new TextEncoder().encode(goodHeader);
        const goodBuf = new ArrayBuffer(goodHdrBytes.byteLength + 14 * 4);
        new Uint8Array(goodBuf, 0, goodHdrBytes.byteLength).set(goodHdrBytes);
        const dv = new DataView(goodBuf, goodHdrBytes.byteLength);
        const vals = [1, 2, 3, 0, 0, 0, 2.0, NaN, Infinity, -Infinity, 1, 0, 0, 0];
        vals.forEach((v, i) => dv.setFloat32(i * 4, v, true));
        const parsedNaN = parseGaussianSplatPLY(goodBuf);
        const nanScalesFinite = Array.from(parsedNaN.scales).every(Number.isFinite);

        const badHeader = [
          'ply',
          'format binary_little_endian 1.0',
          'element chunk 4',
          'property float min_x',
          'element vertex 1',
          'property float x',
          'property float y',
          'property float z',
          'property float f_dc_0',
          'property float opacity',
          'property float scale_0',
          'end_header',
          '',
        ].join('\\n');
        const badBuf = new TextEncoder().encode(badHeader).buffer;
        const badElementRejected = detectGaussianSplatPLY(badBuf) === false;

        mesh.geometry.dispose();
        mesh.material.dispose();

        console.log(JSON.stringify({
          bboxMinX,
          bboxMaxX,
          sphereCenterX,
          sortedFirst,
          sortedPair: [sortedZ0, sortedZ1],
          sortedFlipped,
          flippedPair: [flippedZ0, flippedZ1],
          restoredPair: [restoredZ0, restoredZ1],
          restoredMetaMonotonic: restoredMeta0 < restoredMeta1,
          totalAfterRegister,
          totalAfterUnregister,
          nanScalesFinite,
          badElementRejected,
        }));
        """,
        include_simulation=False,
    )
    assert result["bboxMinX"] > 9.0
    assert result["bboxMaxX"] < 11.0
    assert result["sphereCenterX"] == pytest.approx(10.0, abs=0.01)
    assert result["sortedFirst"] is True
    assert result["sortedPair"] == [-2, -10]
    assert result["sortedFlipped"] is True
    assert result["flippedPair"] == [-10, -2]
    assert result["restoredPair"] == [-2, -10]
    assert result["restoredMetaMonotonic"] is True
    assert result["totalAfterRegister"] == 4
    assert result["totalAfterUnregister"] == 0
    assert result["nanScalesFinite"] is True
    assert result["badElementRejected"] is True


def test_planar_motion_brakes_before_reversing_and_tracks_a_curve_without_sliding():
    result = run_javascript(
        """
        let state = {vx: 0, vz: 0, yaw: 0, yawRate: 0};
        let peakAcceleration = 0, peakSideways = 0, peakYawAccel = 0;
        const dt = 1/30;
        function step(targetSpeed, targetYaw, turnRate = 0) {
          const old = state;
          state = stepPlanarMotion({...state, dt, targetSpeed, targetYaw, turnRate, mass: 0.03});
          const {vx, vz, yaw, yawRate} = state;
          peakAcceleration = Math.max(peakAcceleration, Math.hypot(vx-old.vx, vz-old.vz)/dt);
          peakYawAccel = Math.max(peakYawAccel, Math.abs(yawRate-old.yawRate)/dt);
          peakSideways = Math.max(peakSideways, Math.abs(vx*Math.cos(yaw)-vz*Math.sin(yaw)));
          return vx*Math.sin(yaw) + vz*Math.cos(yaw);
        }
        let speed;
        for (let i=0; i<120; i++) speed = step(5, 2*i*dt, 2);
        const yaw = state.yaw;
        const rate = state.yawRate;
        const braking = step(-2, yaw);
        let reverse;
        for (let i=0; i<30; i++) reverse = step(-2, yaw);
        for (let i=0; i<30; i++) step(0, yaw);
        const zeroDt = stepPlanarMotion({vx: 1, vz: 2, yaw: 0.3, yawRate: 0.5, targetYaw: 1, targetSpeed: 3, mass: 0, dt: 0});
        const badInputs = stepPlanarMotion({vx: NaN, vz: Infinity, yaw: 0, yawRate: 0, targetYaw: NaN, targetSpeed: NaN, mass: NaN, dt: 1/30});
        const finiteGuard = Object.values(zeroDt).every(Number.isFinite) && Object.values(badInputs).every(Number.isFinite);
        console.log(JSON.stringify({speed, rate, braking, reverse, peakSideways,
          peakAcceleration, peakYawAccel, stopped: Math.hypot(state.vx, state.vz), finiteGuard}));
        """
    )
    assert result["speed"] == pytest.approx(5, abs=0.05)
    assert result["rate"] == pytest.approx(2, abs=0.05)
    assert 0 < result["braking"] < result["speed"]
    assert result["reverse"] == pytest.approx(-2, abs=0.05)
    assert result["stopped"] < 1e-6
    assert result["peakSideways"] < 0.05
    assert result["peakAcceleration"] <= 32.001
    assert result["peakYawAccel"] <= 30.001
    assert result["finiteGuard"] is True


def test_body_contact_conserves_momentum_and_leaves_separating_bodies_alone():
    result = run_javascript(
        """
        const a = {mass: 0.025, velocity: {x: -4, y: 1}};
        const b = {mass: 0.035, velocity: {x: 2, y: -1}};
        const hit = {nx: 1, nz: 0, clearance: -0.30};
        const {moveA, moveB, dvA, dvB} = computeBodyContactResponse(a, b, hit);
        const separating = computeBodyContactResponse(b, a, hit);
        console.log(JSON.stringify({moveA, moveB, dvA, dvB, separating}));
        """
    )
    assert result["moveA"] + result["moveB"] == pytest.approx(0.30)
    assert 25 * result["moveA"] == pytest.approx(35 * result["moveB"])
    assert 25 * result["dvA"] == pytest.approx(35 * result["dvB"])
    assert -4 + result["dvA"] == pytest.approx(2 - result["dvB"])
    assert result["separating"]["dvA"] == result["separating"]["dvB"] == 0


def test_syntactic_grooming_chain_progresses_with_3d_elliptical_loops_and_facial_coupling():
    result = run_javascript(
        """
        const duration = 2.6;
        const stages = [];
        let maxJump = 0;
        let prevL = null;
        const overheadLoop = [];
        let maxCheekLead = 0;
        let cheekCoupledYawSign = 0;
        let cheekCoupledRollSign = 0;
        let maxOverheadPitch = 0;
        let maxLickPitch = 0;
        let maxEarFold = 0;
        let maxEyeSquint = 0;
        let minWhiskerSweep = Infinity;
        let maxWhiskerSweep = -Infinity;

        for (let i = 0; i <= 260; i++) {
          const t = i * 0.01;
          const m = evaluateGroomingKinematics('face-wash', t, { side: 1, duration });
          if (stages[stages.length - 1] !== m.stage) stages.push(m.stage);
          if (prevL) {
            const jump = Math.hypot(
              m.leftTarget.x - prevL.x,
              m.leftTarget.y - prevL.y,
              m.leftTarget.z - prevL.z
            );
            maxJump = Math.max(maxJump, jump);
          }
          prevL = m.leftTarget;
          if (m.stage === 'elliptical-lick') {
            maxLickPitch = Math.max(maxLickPitch, m.headPitch);
          }
          if (m.stage === 'unilateral-cheek') {
            if (Math.abs(m.pawLead) > maxCheekLead) {
              maxCheekLead = Math.abs(m.pawLead);
              // Head counter-yaws and rolls cheek gently into the higher wiping paw.
              cheekCoupledYawSign = Math.sign(m.pawLead * m.headYaw);
              cheekCoupledRollSign = Math.sign(m.pawLead * m.headRoll);
            }
          }
          if (m.stage === 'bilateral-overhead') {
            maxOverheadPitch = Math.max(maxOverheadPitch, m.headPitch);
            maxEarFold = Math.max(maxEarFold, m.earFoldL, m.earFoldR);
            maxEyeSquint = Math.max(maxEyeSquint, m.eyeSquintL, m.eyeSquintR);
            overheadLoop.push(m.leftTarget);
          }
          minWhiskerSweep = Math.min(minWhiskerSweep, m.whiskerSweepL);
          maxWhiskerSweep = Math.max(maxWhiskerSweep, m.whiskerSweepL);
        }

        // Measure 2D signed shoelace area in (x, y) over one overhead sweep cycle
        // to prove genuine elliptical D-loop trajectories instead of a 1D straight line.
        let loopArea = 0;
        const cycleSamples = Math.min(overheadLoop.length - 1, 45);
        for (let i = 0; i < cycleSamples; i++) {
          const a = overheadLoop[i], b = overheadLoop[i + 1];
          loopArea += (a.x * b.y - b.x * a.y) * 0.5;
        }

        // Multi-cycle wrap continuity across t = duration (2.59s -> 2.61s)
        const beforeWrap = evaluateGroomingKinematics('face-wash', duration - 0.005, { side: 1, duration });
        const afterWrap = evaluateGroomingKinematics('face-wash', duration + 0.005, { side: 1, duration });
        const wrapJump = Math.hypot(
          afterWrap.leftTarget.x - beforeWrap.leftTarget.x,
          afterWrap.leftTarget.y - beforeWrap.leftTarget.y,
          afterWrap.leftTarget.z - beforeWrap.leftTarget.z
        );

        // Flank grooming: rapid nibbling + cephalocaudal sweep + inner whisker fold + non-saturating yaw
        let minSweep = Infinity, maxSweep = -Infinity;
        let minJaw = Infinity, maxJaw = -Infinity;
        let maxFlankHeadYaw = 0;
        let innerWhiskerFolded = true;
        for (let i = 0; i <= 240; i++) {
          const f = evaluateGroomingKinematics('flank-groom', i * 0.01, { side: 1 });
          minSweep = Math.min(minSweep, f.flankSweep);
          maxSweep = Math.max(maxSweep, f.flankSweep);
          minJaw = Math.min(minJaw, f.jawLick);
          maxJaw = Math.max(maxJaw, f.jawLick);
          maxFlankHeadYaw = Math.max(maxFlankHeadYaw, Math.abs(f.headYaw));
          if (!(f.whiskerSweepL < -0.10 && f.whiskerSweepR > 0)) innerWhiskerFolded = false;
        }

        console.log(JSON.stringify({
          stages,
          maxJump,
          wrapJump,
          overheadLoopArea: Math.abs(loopArea),
          maxCheekLead,
          cheekCoupledYawSign,
          cheekCoupledRollSign,
          overheadDucksDeeperThanLick: maxOverheadPitch > maxLickPitch + 0.08,
          maxEarFold,
          maxEyeSquint,
          whiskerSpan: maxWhiskerSweep - minWhiskerSweep,
          flankSweepSpan: maxSweep - minSweep,
          flankJawSpan: maxJaw - minJaw,
          maxFlankHeadYaw,
          innerWhiskerFolded,
        }));
        """
    )
    assert result["stages"][:4] == [
        "elliptical-lick",
        "unilateral-cheek",
        "bilateral-overhead",
        "muzzle-finish",
    ]
    assert result["maxJump"] < 0.14
    assert result["wrapJump"] < 0.08
    assert result["overheadLoopArea"] > 0.015
    assert result["maxCheekLead"] > 0.30
    assert result["cheekCoupledYawSign"] == -1
    assert result["cheekCoupledRollSign"] == -1
    assert result["overheadDucksDeeperThanLick"] is True
    assert result["maxEarFold"] > 0.45
    assert result["maxEyeSquint"] > 0.65
    assert result["whiskerSpan"] > 0.14
    assert result["flankSweepSpan"] > 0.90
    assert result["flankJawSpan"] > 0.70
    assert result["maxFlankHeadYaw"] < 1.12
    assert result["innerWhiskerFolded"] is True


def test_head_orientation_integrator_and_saccadic_scanner_are_smooth_bounded_and_deterministic():
    result = run_javascript(
        """
        const originalRandom = Math.random;
        let state = { pitch: 0, yaw: 0, roll: 0, pitchV: 0, yawV: 0, rollV: 0 };
        let maxYawStep = 0;
        let maxPitchStep = 0;
        const dt = 1 / 30;
        for (let i = 0; i < 45; i++) {
          const prev = state;
          state = stepHeadOrientation(state, { pitch: 0.75, yaw: 1.15, roll: -0.25 }, dt);
          maxYawStep = Math.max(maxYawStep, Math.abs(state.yaw - prev.yaw) / dt);
          maxPitchStep = Math.max(maxPitchStep, Math.abs(state.pitch - prev.pitch) / dt);
        }
        const clamped = stepHeadOrientation(state, { pitch: 9.0, yaw: -9.0, roll: 9.0 }, 0);

        const scanA = createHeadScanState(42.5);
        const scanB = createHeadScanState(42.5);
        const yawsA = [];
        const yawsB = [];
        for (let i = 0; i < 120; i++) {
          stepHeadScanState(scanA, dt, { mode: 'pause-sniff' });
          stepHeadScanState(scanB, dt, { mode: 'pause-sniff' });
          yawsA.push(+scanA.targetYaw.toFixed(6));
          yawsB.push(+scanB.targetYaw.toFixed(6));
        }
        const uniqueGlances = new Set(yawsA).size;
        const stretchScan = createHeadScanState(7.3);
        for (let i = 0; i < 40; i++) {
          stepHeadScanState(stretchScan, dt, { mode: 'stretch-attend' });
        }

        console.log(JSON.stringify({
          convergedPitch: state.pitch,
          convergedYaw: state.yaw,
          convergedRoll: state.roll,
          maxYawStep,
          maxPitchStep,
          clamped: [clamped.pitch, clamped.yaw, clamped.roll],
          repeatable: JSON.stringify(yawsA) === JSON.stringify(yawsB),
          uniqueGlances,
          stretchPitchLow: stretchScan.targetPitch < 0.05,
          globalRandomUntouched: originalRandom === Math.random,
        }));
        """
    )
    assert result["convergedPitch"] == pytest.approx(0.75, abs=0.015)
    assert result["convergedYaw"] == pytest.approx(1.15, abs=0.015)
    assert result["convergedRoll"] == pytest.approx(-0.25, abs=0.015)
    assert result["maxYawStep"] <= 8.51
    assert result["maxPitchStep"] <= 7.21
    assert result["clamped"] == [1.15, -1.55, 0.45]
    assert result["repeatable"] is True
    assert result["uniqueGlances"] >= 4
    assert result["stretchPitchLow"] is True
    assert result["globalRandomUntouched"] is True


def test_mouth_and_digit_articulation_keeps_rigid_attachments():
    result = run_javascript(
        """
        import { THREE } from './annolid/gui/assets/threejs/annolid_threejs_runtime.js';
        import { createMouseModel } from './annolid/gui/assets/threejs/two_mice_model.js';
        import { createSeededRandom } from './annolid/gui/assets/threejs/two_mice_simulation.js';
        """
        + _CANVAS_DOCUMENT_STUB_JS
        + """
        const model = createMouseModel(THREE, null, createSeededRandom(15));
        const { group, setOralPose } = model.createMouth(model.fleshMatBase, new THREE.Color('#95615c'));
        const at = n => n.getWorldPosition(new THREE.Vector3());
        const upper = group.getObjectByName('left-upper-incisor');
        const lower = group.getObjectByName('left-lower-incisor');
        const lip = group.getObjectByName('mucosal-lower-lip');
        const tongue = group.getObjectByName('tongue');
        const start = at(lower), fixed = at(upper), gap = start.distanceTo(at(lip));
        const tucked = !tongue.visible;
        setOralPose(1);
        const drop = start.y - at(lower).y;
        const lipError = Math.abs(at(lower).distanceTo(at(lip)) - gap);
        const extended = tongue.visible && at(tongue).z > at(upper).z;
        setOralPose(0);
        const returnError = at(lower).distanceTo(start) + at(upper).distanceTo(fixed);
        const checks = [];
        for (const side of ['L','R']) {
          for (const make of [model.createForelimbChain, model.createHindlimbChain]) {
            const leg = make(model.fleshMatBase, model.fleshMatBase, {}, 0, '#151416', side);
            const paw = leg._paw;
            const anchor = at(paw._groundContact);
            for (const toe of paw._toes) {
              const claw = toe.group.getObjectByName('claw');
              const pad = toe.group.getObjectByName('digital-pad');
              const base = at(claw), span = base.distanceTo(at(pad));
              toe.setCurl(1);
              const bend = base.y - at(claw).y;
              const stretch = Math.abs(span - at(claw).distanceTo(at(pad)));
              toe.setCurl(0);
              checks.push(bend > 0.008 && stretch < 1e-6 && at(claw).distanceTo(base) < 1e-6
                && anchor.distanceTo(at(paw._groundContact)) < 1e-6);
            }
            model.disposeSubject(leg);
          }
        }
        console.log(JSON.stringify({drop, lipError, tucked, extended, returnError, checks}));
        """,
        include_simulation=False,
    )
    assert result["drop"] > 0.02
    assert result["lipError"] < 1e-6
    assert result["tucked"] and result["extended"]
    assert result["returnError"] < 1e-6
    assert result["checks"] == [True] * 18


def test_tail_carry_rises_and_settles_in_simulation_time():
    result = run_javascript(
        """
        function sequence(hz) {
          let carry = 0;
          for (let i = 0; i < hz / 2; i++) carry = stepTailCarry(carry, 1, 1 / hz);
          const high = carry;
          const paused = stepTailCarry(carry, 0, 0);
          const braking = stepTailCarry(carry, 0, 0.1);
          for (let i = 0; i < hz; i++) carry = stepTailCarry(carry, 0, 1 / hz);
          return [high, paused, braking, carry];
        }
        console.log(JSON.stringify([sequence(30), sequence(120)]));
        """
    )
    assert result[0] == pytest.approx(result[1])
    high, paused, braking, rest = result[0]
    assert 0.99 < high == paused < 1
    assert 0.4 < braking < 0.6
    assert 0 <= rest < 0.001


def test_face_wash_palms_turn_inward_and_follow_the_muzzle():
    result = run_javascript(
        """
        import { THREE } from './annolid/gui/assets/threejs/annolid_threejs_runtime.js';
        import { createMouseModel } from './annolid/gui/assets/threejs/two_mice_model.js';
        import { createSeededRandom } from './annolid/gui/assets/threejs/two_mice_simulation.js';
        """
        + _CANVAS_DOCUMENT_STUB_JS
        + """
        const model = createMouseModel(THREE, null, createSeededRandom(15));
        const mouth = model.getHeadFeatureAnchors().mouth.position;
        const checks = [1, -1].map(side => {
          const limb = model.createForelimbChain(model.fleshMatBase, model.fleshMatBase,
            {}, 0, '#151416', side === 1 ? 'L' : 'R');
          const paw = limb._paw;
          const target = new THREE.Vector3();
          const lick = {x: side * 0.145, y: -0.255, z: 0.62};
          paw.poseFaceWash(lick, 1, target);
          const nearLip = target.distanceTo(mouth) < 0.18;
          const lickRoll = side * paw.rotation.z;
          paw.poseFaceWash({x: side * 0.405, y: 0.485, z: -0.02}, 1, target);
          const wipeRoll = side * paw.rotation.z;
          const raised = target.y > 0.35 && target.x * side > 0.32;
          paw.poseFaceWash(lick, 0, target);
          return nearLip && raised && lickRoll < wipeRoll && wipeRoll < -1.5
            && paw.rotation.z === 0;
        });
        console.log(JSON.stringify(checks));
        """,
        include_simulation=False,
    )
    assert result == [True, True]


def test_blink_closes_over_stationary_eyes_and_reopens_at_30hz():
    result = run_javascript(
        """
        import { THREE } from './annolid/gui/assets/threejs/annolid_threejs_runtime.js';
        import { createMouseModel } from './annolid/gui/assets/threejs/two_mice_model.js';
        import { createSeededRandom, blinkClosure } from './annolid/gui/assets/threejs/two_mice_simulation.js';
        """
        + _CANVAS_DOCUMENT_STUB_JS
        + """
        const model = createMouseModel(THREE, null, createSeededRandom(16));
        const left = model.createEye(1, 0, {}, '#201515', '#876060');
        const right = model.createEye(-1, 0, {}, '#201515', '#876060');
        const point = (lid,i) => new THREE.Vector3().fromBufferAttribute(lid.geometry.attributes.position, i);
        const cols = left.upperLid.geometry.parameters.widthSegments;
        const gap = set => point(set.upperLid, cols/2).y - point(set.lowerLid, cols/2).y;
        const initial = gap(left), fixed = left.cornea.scale.clone();
        const samples = Array.from({length: 6}, (_,i) => blinkClosure(i * 6.5 / 30));
        let worstSeam = 0, minRadius = Infinity;
        for (const c of samples) {
          left.setClosure(c);
          for (let i=0; i<=cols; i++) {
            const upper = point(left.upperLid, i);
            const lower = point(left.lowerLid, i);
            if (c===1) worstSeam = Math.max(worstSeam, upper.distanceTo(lower));
            for (const p of [upper,lower]) {
              minRadius = Math.min(minRadius, p.divide(fixed).length() / left.cornea.geometry.parameters.radius);
            }
          }
          if (!left.cornea.scale.equals(fixed) || gap(right)!==initial) throw Error("coupled lids or compressed eye");
        }
        console.log(JSON.stringify({samples, initial, worstSeam, minRadius, reopened:gap(left)}));
        """,
        include_simulation=False,
    )
    assert result["samples"][0] == result["samples"][-1] == 0
    assert result["samples"][2] == 1
    assert result["worstSeam"] < 1e-6
    assert result["minRadius"] >= 1
    assert result["reopened"] == result["initial"] > 0


def test_sniff_moves_both_nostril_rims_without_stretching_the_nose():
    result = run_javascript(
        """
        import { THREE } from './annolid/gui/assets/threejs/annolid_threejs_runtime.js';
        import { createMouseModel } from './annolid/gui/assets/threejs/two_mice_model.js';
        import { createSeededRandom } from './annolid/gui/assets/threejs/two_mice_simulation.js';
        """
        + _CANVAS_DOCUMENT_STUB_JS
        + """
        const model = createMouseModel(THREE, null, createSeededRandom(17));
        const nose = model.createRhinarium(model.fleshMatBase.clone());
        const geo = nose.geometry;
        const flare = geo.morphAttributes.position[0], base = geo.attributes.position;
        let left=0, right=0, drift=0;
        for (let i=0;i<base.count;i++) {
          const p = new THREE.Vector3().fromBufferAttribute(base,i);
          const step = new THREE.Vector3().fromBufferAttribute(flare,i).sub(p);
          if (p.z<=0 || Math.abs(p.x)<0.01) drift=Math.max(drift,step.length());
          if (p.x<0) left=Math.max(left,-step.x);
          else right=Math.max(right,step.x);
        }
        const furred = model.createRhinarium(model.fleshMatBase.clone(), '#151416');
        const hasFringe = pad => Boolean(pad.getObjectByName('nasal-bridge-down'));
        const centers = [model.getHeadFeatureAnchors().nose.position.x];
        for (const length of [0.8, 2]) {
          model.PROP.snoutLength = length;
          model.rebuildSharedAnatomyGeometries();
          centers.push(model.getHeadFeatureAnchors().nose.position.x);
        }
        console.log(JSON.stringify({
          left, right, centers, drift, normalCount: geo.morphAttributes.normal[0].count,
          count: base.count, fringes: [hasFringe(nose), hasFringe(furred)],
        }));
        """,
        include_simulation=False,
    )
    assert result["normalCount"] == result["count"]
    assert max(map(abs, result["centers"])) < 1e-6
    assert result["fringes"] == [False, True]
    assert result["left"] == pytest.approx(result["right"], abs=1e-6)
    assert result["left"] > 0.002
    assert result["drift"] < 1e-6


def test_whisker_fans_sweep_from_attached_roots_ahead_of_nose_and_past_cheeks():
    fans = run_javascript(
        """
        import { THREE } from './annolid/gui/assets/threejs/annolid_threejs_runtime.js';
        import { createMouseModel } from './annolid/gui/assets/threejs/two_mice_model.js';
        import { createSeededRandom } from './annolid/gui/assets/threejs/two_mice_simulation.js';
        """
        + _CANVAS_DOCUMENT_STUB_JS
        + """
        const model = createMouseModel(THREE, null, createSeededRandom(18));
        const {padL, padR, nose, eyeL} = model.getHeadFeatureAnchors();
        const skull = new THREE.Mesh(model.headGeo, new THREE.MeshBasicMaterial({side: THREE.BackSide}));
        const fans = [padL, padR].map(pad => {
          const fan = model.createAnatomicalWhiskers('#eee', pad === padL);
          const {position, uv} = fan.children[0].geometry.attributes;
          const sign = pad === padL ? 1 : -1;
          const pivot = pad.position.clone().addScaledVector(pad.normal, -0.012);
          const outward = new THREE.Vector3(sign, 0, 0);
          const up = new THREE.Vector3(0, 1, 0);
          const tips = [];
          let detached = 0;
          for (let i = 0; i < position.count; i++) {
            if (uv.getY(i) !== 0) continue;
            const point = new THREE.Vector3().fromBufferAttribute(position, i);
            if (uv.getX(i) === 1) tips.push(point.add(pivot));
            if (uv.getX(i) === 0) {
              for (const yaw of [-0.28, 0, 0.26]) {
                const root = point.clone().applyAxisAngle(up, sign * yaw).add(pivot);
                if (!new THREE.Raycaster(root, outward).intersectObject(skull).length) detached++;
              }
            }
          }
          return {
            detached,
            forward: tips.filter(t => t.z > nose.position.z + 0.05).length,
            back: tips.filter(t => t.z < eyeL.position.z).length,
            upper: tips.some(t => t.y > eyeL.position.y),
            lower: tips.some(t => t.y < -eyeL.position.y),
          };
        });
        console.log(JSON.stringify(fans));
        """,
        include_simulation=False,
    )
    for fan in fans:
        assert fan["detached"] == 0
        assert fan["forward"] >= 3 and fan["back"] >= 3
        assert fan["upper"] and fan["lower"]
