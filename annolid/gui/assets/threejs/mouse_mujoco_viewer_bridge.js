/**
 * Live articulated hyper-realistic Mus musculus digital twin & 8-assay arena
 * bridge for Annolid's Three.js simulation viewer (`annolid_threejs_viewer.js`).
 *
 * Reuses Annolid's procedural macro anatomy (`two_mice_model.js`) and linear-HDR
 * shaders (`annolid_shaders.js`) to animate 1 or 2 mice directly from MuJoCo
 * physics rollouts (open_field, novel_object, foraging, elevated_plus_maze,
 * t_maze, social_dyad, fpct_competition, tube_test) with live strain/sex
 * switching, macro inspection cameras, ventral glass-rig mode, and dynamic task
 * props (disappearing pellets, maze walls, 1-DOF sliding FPCT transparent block).
 */

import { AnnolidShaders } from './annolid_shaders.js';
import { createMouseModel } from './two_mice_model.js';
import {
  createSeededRandom,
  blinkClosure,
  evaluateGroomingKinematics,
} from './two_mice_simulation.js';

export const MOUSE_TWIN_STRAINS = Object.freeze({
  agouti: Object.freeze({
    id: 'agouti',
    label: 'Agouti (Wild-Type)',
    furColor: '#5c4733',
    skinColor: '#c99c92',
    isAgouti: true,
    isAlbinoEye: false,
    eyeColor: '#090605',
    eyeRimColor: '#251712',
    earOuterColor: '#8d6b65',
    earInnerColor: '#bc8f86',
    earSkinBlend: 0.22,
    earInnerSkinBlend: 0.18,
    earOuterTransmission: 0.24,
    earInnerTransmission: 0.36,
    earOuterRoughness: 0.52,
    earSheenColor: 0xd8b8ae,
    earYaw: 0.56,
    earScaleMul: 0.98,
    pawColor: '#e4bab4',
    pawPadColor: '#cf9590',
    padDarken: 0.92,
    clawColor: 0xf4eee6,
    noseColor: '#e4969a',
    tailColor: '#845d56',
    tailBristleColor: 0x5c3e26,
    whiskerColor: 0xede6dd,
    whiskerOpacity: 0.86,
    tailShading: { isDark: false, isMid: true },
  }),
  c57bl6: Object.freeze({
    id: 'c57bl6',
    label: 'C57BL/6J (Black)',
    furColor: '#161518',
    skinColor: '#564748',
    isAgouti: false,
    isAlbinoEye: false,
    eyeColor: '#060505',
    eyeRimColor: '#221819',
    earOuterColor: '#7a5e52',
    earInnerColor: '#c49d8a',
    earSkinBlend: 0.20,
    earInnerSkinBlend: 0.16,
    earOuterTransmission: 0.16,
    earInnerTransmission: 0.28,
    earOuterRoughness: 0.62,
    earSheenColor: 0xa69088,
    earYaw: 0.70,
    earScaleMul: 0.96,
    pawColor: '#9c7d7b',
    pawPadColor: '#7a5d5b',
    padDarken: 0.92,
    clawColor: 0xe8e0d8,
    noseColor: '#b58478',
    tailColor: '#584848',
    tailBristleColor: 0x26201e,
    whiskerColor: 0xb6aca4,
    whiskerOpacity: 0.66,
    tailShading: { isDark: true, isMid: false },
  }),
  balbc: Object.freeze({
    id: 'balbc',
    label: 'BALB/c (Albino)',
    furColor: '#f2ece3',
    skinColor: '#eeb7b1',
    isAgouti: false,
    isAlbinoEye: true,
    eyeColor: '#ba3044',
    eyeRimColor: '#a65d5a',
    earOuterColor: '#e4d6d2',
    earInnerColor: '#f8e3d9',
    earSkinBlend: 0.24,
    earInnerSkinBlend: 0.20,
    earOuterTransmission: 0.38,
    earInnerTransmission: 0.50,
    earOuterRoughness: 0.48,
    earSheenColor: 0xfae4e4,
    earYaw: 0.52,
    earScaleMul: 0.96,
    pawColor: '#f0b8b2',
    pawPadColor: '#e0aba8',
    padDarken: 0.94,
    clawColor: 0xf4eee8,
    noseColor: '#f7b9b4',
    tailColor: '#e8bab4',
    tailBristleColor: 0xdfd5cb,
    whiskerColor: 0xfcfaf6,
    whiskerOpacity: 0.68,
    tailShading: { isDark: false, isMid: false },
  }),
});

export function normalizeStrainKey(raw) {
  const s = String(raw || 'agouti').trim().toLowerCase().replace(/[\s/-]+/g, '');
  if (s.includes('c57') || s.includes('black')) return 'c57bl6';
  if (s.includes('balb') || s.includes('albino') || s.includes('white')) return 'balbc';
  return 'agouti';
}

export function normalizeSexKey(raw) {
  return String(raw || 'female').trim().toLowerCase().startsWith('m') ? 'male' : 'female';
}

function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

function wrapAngle(a) {
  let x = a;
  while (x > Math.PI) x -= Math.PI * 2;
  while (x < -Math.PI) x += Math.PI * 2;
  return x;
}

/** Convert MuJoCo meters (X fwd, Y left, Z up) to Three.js Y-up decimeters. */
function mjToThree(pt, worldScale = 10.0) {
  if (!Array.isArray(pt) || pt.length < 3) return [0, 0, 0];
  return [
    Number(pt[0] || 0) * worldScale,
    Number(pt[2] || 0) * worldScale,
    -Number(pt[1] || 0) * worldScale,
  ];
}

function tailRadiusAt(frac, thickness = 1.0) {
  const f = clamp(frac, 0, 1);
  const shaft = Math.max(0.20, 1.0 - Math.pow(f, 0.84) * 0.74);
  const rootBlend = 1.0 - Math.min(1.0, f / 0.26);
  const tipRound = 1.0 - Math.max(0.0, (f - 0.92) / 0.08) * 0.30;
  return Math.max(0.017, 0.106 * shaft * (1.0 + rootBlend * 0.52) * tipRound * thickness);
}

function createScaledTailTube(THREE, segmentCount = 24, radialSegments = 14) {
  const ringCount = segmentCount + 1;
  const stride = radialSegments + 1;
  const vertexCount = ringCount * stride;
  const positions = new Float32Array(vertexCount * 3);
  const normals = new Float32Array(vertexCount * 3);
  const uvs = new Float32Array(vertexCount * 2);
  const indices = [];

  for (let r = 0; r < ringCount; r++) {
    const v = r / segmentCount;
    for (let s = 0; s <= radialSegments; s++) {
      const idx = r * stride + s;
      uvs[idx * 2] = s / radialSegments;
      uvs[idx * 2 + 1] = v;
    }
  }
  for (let r = 0; r < segmentCount; r++) {
    const r0 = r * stride;
    const r1 = (r + 1) * stride;
    for (let s = 0; s < radialSegments; s++) {
      indices.push(r0 + s, r0 + s + 1, r1 + s, r0 + s + 1, r1 + s + 1, r1 + s);
    }
  }

  const geo = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(positions, 3);
  const nrmAttr = new THREE.BufferAttribute(normals, 3);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  nrmAttr.setUsage(THREE.DynamicDrawUsage);
  geo.setAttribute('position', posAttr);
  geo.setAttribute('normal', nrmAttr);
  geo.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.userData.tailTube = { segmentCount, radialSegments, ringCount, stride };
  return geo;
}

function updateScaledTailTube(THREE, geo, points, scaleMul = 0.15) {
  const cfg = geo.userData.tailTube;
  if (!cfg || points.length < cfg.ringCount) return;
  const pos = geo.attributes.position.array;
  const nrm = geo.attributes.normal.array;
  const { ringCount, radialSegments, stride } = cfg;
  const tang = new THREE.Vector3();
  const up = new THREE.Vector3(0, 1, 0);
  const right = new THREE.Vector3();
  const orthoUp = new THREE.Vector3();

  for (let r = 0; r < ringCount; r++) {
    const pPrev = points[Math.max(0, r - 1)];
    const pNext = points[Math.min(ringCount - 1, r + 1)];
    tang.subVectors(pNext, pPrev);
    if (tang.lengthSq() < 1e-10) tang.set(-1, 0, 0);
    tang.normalize();
    if (Math.abs(tang.y) > 0.92) up.set(1, 0, 0);
    else up.set(0, 1, 0);
    right.crossVectors(tang, up).normalize();
    orthoUp.crossVectors(right, tang).normalize();

    const frac = r / (ringCount - 1);
    const rad = tailRadiusAt(frac, 1.0) * scaleMul;
    const center = points[r];
    for (let s = 0; s <= radialSegments; s++) {
      const ang = (s / radialSegments) * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const nx = orthoUp.x * ca + right.x * sa;
      const ny = orthoUp.y * ca + right.y * sa;
      const nz = orthoUp.z * ca + right.z * sa;
      const off = (r * stride + s) * 3;
      pos[off] = center.x + nx * rad;
      pos[off + 1] = center.y + ny * rad;
      pos[off + 2] = center.z + nz * rad;
      nrm[off] = nx;
      nrm[off + 1] = ny;
      nrm[off + 2] = nz;
    }
  }
  geo.attributes.position.needsUpdate = true;
  geo.attributes.normal.needsUpdate = true;
  geo.computeBoundingSphere();
}

/**
 * Build an offline Cycles-matched 3-softbox photographic studio HDR environment
 * via PMREMGenerator so glossy wet eye corneas get crisp studio catchlights,
 * the wet rhinarium gleams naturally, and pearly claws & fur catch warm speculars.
 */
function createBlenderStudioEnvironment(THREE, renderer) {
  if (!renderer || typeof THREE.PMREMGenerator !== 'function') {
    return null;
  }
  const studio = new THREE.Scene();
  studio.background = new THREE.Color(0x9e988e);

  // Soft warm cyclorama enclosure
  const dome = new THREE.Mesh(
    new THREE.SphereGeometry(18, 24, 16),
    new THREE.MeshBasicMaterial({ color: 0xb5afa6, side: THREE.BackSide })
  );
  studio.add(dome);

  // Warm stone floor bounce below horizon
  const floor = new THREE.Mesh(
    new THREE.CircleGeometry(16, 24),
    new THREE.MeshBasicMaterial({ color: 0x8a847b })
  );
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -3.0;
  studio.add(floor);

  const addSoftbox = (pos, target, size, hex, mul) => {
    const col = new THREE.Color(hex).multiplyScalar(mul);
    const panel = new THREE.Mesh(
      new THREE.PlaneGeometry(size[0], size[1]),
      new THREE.MeshBasicMaterial({ color: col, side: THREE.DoubleSide })
    );
    panel.position.set(pos[0], pos[1], pos[2]);
    panel.lookAt(target[0], target[1], target[2]);
    studio.add(panel);
  };

  // Overhead broad studio cyclorama softbox
  addSoftbox([0, 9.5, 0], [0, 0, 0], [10.0, 10.0], 0xfffbf4, 2.4);
  // Crisp front-right hero key softbox -> throws iconic white circular catchlight onto eye corneas!
  addSoftbox([4.8, 5.2, 5.8], [0, 0, 0], [3.4, 2.8], 0xffffff, 7.8);
  // Secondary front-left eye catchlight kicker
  addSoftbox([-4.6, 4.4, 5.4], [0, 0, 0], [2.2, 2.0], 0xfff8ee, 5.4);
  // Warm golden backlight rim strip -> ignites translucent ears & feathery fur silhouette
  addSoftbox([-2.0, 4.6, -7.5], [0, 0, 0], [9.5, 3.2], 0xffe6c2, 4.6);
  // Warm side bounce fill
  addSoftbox([7.2, 1.8, -1.5], [0, 0, 0], [5.5, 4.0], 0xf5efe6, 2.1);

  const pmrem = new THREE.PMREMGenerator(renderer);
  const rt = pmrem.fromScene(studio, 0.025);
  studio.traverse((n) => {
    if (n.geometry) n.geometry.dispose();
    if (n.material) n.material.dispose();
  });
  pmrem.dispose();
  return {
    texture: rt.texture,
    dispose() {
      rt.dispose();
    },
  };
}

/** Soft dual-zone radial belly contact-AO shadow disc matching Cycles studio floor contact. */
function createBellyContactShadow(THREE, worldScale = 10.0) {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(64, 66, 6, 64, 64, 58);
  g.addColorStop(0.0, 'rgba(14, 11, 9, 0.70)');
  g.addColorStop(0.42, 'rgba(18, 15, 12, 0.44)');
  g.addColorStop(0.75, 'rgba(22, 18, 15, 0.14)');
  g.addColorStop(1.0, 'rgba(22, 18, 15, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  const mat = new THREE.MeshBasicMaterial({
    map: tex,
    transparent: true,
    depthWrite: false,
    opacity: 0.88,
  });
  const s = worldScale / 10.0;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(0.68 * s, 1.18 * s), mat);
  mesh.rotation.x = -Math.PI / 2;
  mesh.position.set(0, 0.003 * s, 0.22 * s);
  mesh.name = 'belly-contact-ao-shadow';
  return mesh;
}

/** GPU-instanced hair-thin inter-scale tail micro-bristles (matching Blender macro tail). */
function createTailBristleInstancedMesh(THREE, bristleColorHex, ringCount = 92, perRing = 12) {
  const count = ringCount * perRing;
  // Hair-thin 0.9 mm micro-bristle (~0.09 mm base diameter) emerging rearward from scale pockets
  const geo = new THREE.ConeGeometry(0.00046, 0.0095, 3, 1, true);
  geo.translate(0, 0.00475, 0);
  const mat = new THREE.MeshStandardMaterial({
    color: bristleColorHex,
    roughness: 0.56,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });
  const inst = new THREE.InstancedMesh(geo, mat, count);
  inst.name = 'tail-interscale-bristles';
  inst.castShadow = false;
  inst.receiveShadow = false;
  inst.frustumCulled = false;
  inst.userData.bristleConfig = { ringCount, perRing };
  return inst;
}

const _bristleDummy = {
  pos: null,
  quat: null,
  scale: null,
  mat: null,
  dir: null,
  upAxis: null,
};

function updateTailBristles(THREE, inst, points, scaleMul = 0.15) {
  if (!inst || !inst.userData?.bristleConfig || points.length < 4) return;
  const { ringCount, perRing } = inst.userData.bristleConfig;
  if (!_bristleDummy.pos) {
    _bristleDummy.pos = new THREE.Vector3();
    _bristleDummy.quat = new THREE.Quaternion();
    _bristleDummy.scale = new THREE.Vector3();
    _bristleDummy.mat = new THREE.Matrix4();
    _bristleDummy.dir = new THREE.Vector3();
    _bristleDummy.upAxis = new THREE.Vector3(0, 1, 0);
  }
  const tang = new THREE.Vector3();
  const up = new THREE.Vector3(0, 1, 0);
  const right = new THREE.Vector3();
  const orthoUp = new THREE.Vector3();
  const center = new THREE.Vector3();
  const nPts = points.length;

  let idx = 0;
  for (let r = 0; r < ringCount; r++) {
    const frac = 0.04 + (r / Math.max(1, ringCount - 1)) * 0.93;
    const fIdx = frac * (nPts - 1);
    const i0 = Math.min(nPts - 2, Math.floor(fIdx));
    const t = fIdx - i0;
    center.lerpVectors(points[i0], points[i0 + 1], t);
    tang.subVectors(points[Math.min(nPts - 1, i0 + 1)], points[Math.max(0, i0)]).normalize();
    if (Math.abs(tang.y) > 0.92) up.set(1, 0, 0);
    else up.set(0, 1, 0);
    right.crossVectors(tang, up).normalize();
    orthoUp.crossVectors(right, tang).normalize();

    const rad = tailRadiusAt(frac, 1.0) * scaleMul;
    const lenMul = (1.15 - frac * 0.58) * (scaleMul / 0.15);
    const ringPhase = (r % 2) * (Math.PI / perRing);
    for (let s = 0; s < perRing; s++) {
      const ang = (s / perRing) * Math.PI * 2 + ringPhase;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const nx = orthoUp.x * ca + right.x * sa;
      const ny = orthoUp.y * ca + right.y * sa;
      const nz = orthoUp.z * ca + right.z * sa;
      _bristleDummy.pos.set(
        center.x + nx * rad * 0.96,
        center.y + ny * rad * 0.96,
        center.z + nz * rad * 0.96
      );
      // Lie sleekly rearward along tail shaft (~14 deg off surface, like real Mus musculus caudal hairs)
      _bristleDummy.dir.set(
        tang.x * 0.96 + nx * 0.25,
        tang.y * 0.96 + ny * 0.25,
        tang.z * 0.96 + nz * 0.25
      ).normalize();
      _bristleDummy.quat.setFromUnitVectors(_bristleDummy.upAxis, _bristleDummy.dir);
      _bristleDummy.scale.set(lenMul, lenMul, lenMul);
      _bristleDummy.mat.compose(_bristleDummy.pos, _bristleDummy.quat, _bristleDummy.scale);
      inst.setMatrixAt(idx++, _bristleDummy.mat);
    }
  }
  inst.instanceMatrix.needsUpdate = true;
}

/**
 * Single hyper-realistic articulated Mus musculus digital twin actor built
 * directly on Annolid's `two_mice_model.js` anatomical geometry & 3DGS pelage.
 */
class LiveMouseActor {
  constructor(THREE, modelLib, annolidShaders, {
    agentName = 'mouse',
    strainKey = 'agouti',
    sex = 'female',
    worldScale = 10.0,
    furDensity = 0.72,
  } = {}) {
    this.THREE = THREE;
    this.modelLib = modelLib;
    this.annolidShaders = annolidShaders;
    this.agentName = agentName;
    this.worldScale = worldScale;
    this.furDensity = furDensity;
    this.sex = normalizeSexKey(sex);
    this.strainKey = normalizeStrainKey(strainKey);
    // 6.25 model units (nose-to-rump) * 0.150 = 0.938 decimeters (~9.4 cm adult mouse)
    this.modelScale = 0.150 * (worldScale / 10.0);

    this.sceneGroup = new THREE.Group();
    this.sceneGroup.name = `mouse_twin_${agentName}`;
    this.root = new THREE.Group();
    this.root.name = `mouse_root_${agentName}`;
    this.sceneGroup.add(this.root);

    this.tailGroup = new THREE.Group();
    this.tailGroup.name = `mouse_tail_world_${agentName}`;
    this.sceneGroup.add(this.tailGroup);

    this.gaitPhase = 0;
    this.lastTimeSec = 0;
    this.lastYaw = 0;
    this.rearSmooth = 0;
    this.groomSmooth = 0;
    this.groomElapsed = 0;
    this.spineBendSmooth = 0;
    this.behavior = 'explore';
    this.speedMps = 0;
    this._tailCurvePts = Array.from({ length: 25 }, () => new THREE.Vector3());

    this._buildSubject();
  }

  _buildSubject() {
    const THREE = this.THREE;
    const lib = this.modelLib;
    const strain = MOUSE_TWIN_STRAINS[this.strainKey] || MOUSE_TWIN_STRAINS.agouti;
    const density = this.furDensity;
    const furColor = strain.furColor;
    const skinColor = strain.skinColor;
    const PROP = lib.PROP;

    if (this.rig) {
      lib.disposeSubject(this.rig);
      this.root.remove(this.rig);
    }
    if (this.tailMesh) {
      this.tailMesh.geometry?.dispose?.();
      this.tailMesh.material?.dispose?.();
      this.tailGroup.remove(this.tailMesh);
    }
    if (this.tailBristles) {
      this.tailBristles.geometry?.dispose?.();
      this.tailBristles.material?.dispose?.();
      this.tailBristles.dispose?.();
      this.tailGroup.remove(this.tailBristles);
    }
    if (this.contactShadow) {
      this.contactShadow.geometry?.dispose?.();
      this.contactShadow.material?.map?.dispose?.();
      this.contactShadow.material?.dispose?.();
      this.root.remove(this.contactShadow);
    }

    this.contactShadow = createBellyContactShadow(THREE, this.worldScale);
    this.root.add(this.contactShadow);

    const rig = new THREE.Group();
    rig.name = `mouse_rig_${this.agentName}`;
    rig.scale.setScalar(this.modelScale);
    // Seat rig origin so paws rest flush on Y=0 and nose/tail_base align sub-mm with MuJoCo
    rig.position.set(0, 1.15 * this.modelScale, 0.20 * (this.worldScale / 10.0));
    this.root.add(rig);
    this.rig = rig;
    this.rigBaseY = rig.position.y;
    this.rigBaseZ = rig.position.z;

    const params = {
      furColor,
      skinColor,
      furDensity: density,
      furGuardRatio: 0.56,
      furLength: 1.24,
      furClumpiness: 0.36,
      enableSSS: true,
      enableContactAO: true,
      enableMicroDetail: true,
      isAgouti: Boolean(strain.isAgouti),
    };

    const bodyMat = lib.createCoatMaterial(furColor, skinColor, density, params);
    const surfaceMat = lib.createCoatMaterial(furColor, skinColor, density, params, {
      coatAlbedoMap: bodyMat.map,
    });
    const headMat = lib.createCoatMaterial(furColor, skinColor, density, params, {
      coatAlbedoMap: bodyMat.map,
      noseColor: strain.noseColor,
    });
    const fleshMat = lib.fleshMatBase.clone();
    fleshMat.color.set(skinColor);
    fleshMat.transmission = 0.0;
    fleshMat.roughness = 0.52;

    this.spinalMaterials = [];
    this.annolidShaders.applySpinalFlexShader(bodyMat, { halfLen: PROP.bodyLength });
    this.spinalMaterials.push(bodyMat);

    // 1. Torso + Hybrid Ultra 3D Gaussian Splat Volumetric Pelage + Ventral Sexing Anatomy
    const bodyMesh = new THREE.Mesh(lib.bodyGeo, bodyMat);
    bodyMesh.name = 'torso';
    bodyMesh.userData.annolidBodyPart = 'torso';
    bodyMesh.castShadow = true;
    bodyMesh.receiveShadow = true;
    rig.add(bodyMesh);
    this.bodyMesh = bodyMesh;

    const bodyFur = lib.generateGaussianSplatPelage(lib.deformBody, density, furColor, false, {
      ...params,
      enableSpineFlex: true,
      stochastic: false,
      isAgouti: Boolean(strain.isAgouti),
      splatCountScale: 1.0,
    });
    for (const layer of bodyFur.children) {
      if (layer?.userData?.isGaussianSplat && layer.material) {
        this.spinalMaterials.push(layer.material);
      } else if (layer?.material) {
        this.annolidShaders.applySpinalFlexShader(layer.material, { halfLen: PROP.bodyLength });
        this.spinalMaterials.push(layer.material);
      }
    }
    bodyMesh.add(bodyFur);

    this.ventralAnatomy = lib.createVentralAnatomy({
      sex: this.sex,
      strain,
      fleshMat,
    });
    bodyMesh.add(this.ventralAnatomy.group);

    // 2. Cervical Mantle with Volumetric 3DGS Pelage Bridge
    const neckMesh = new THREE.Mesh(lib.cervicalCoreGeo, surfaceMat);
    neckMesh.name = 'neck';
    neckMesh.userData.annolidBodyPart = 'neck';
    neckMesh.position.set(0, 0.14, PROP.bodyLength * 0.78);
    neckMesh.castShadow = true;
    neckMesh.receiveShadow = false;
    rig.add(neckMesh);
    this.neckMesh = neckMesh;
    const neckFur = lib.generateGaussianSplatPelage(lib.deformCervicalCore, density * 0.56, furColor, false, {
      ...params,
      enableSpineFlex: false,
      stochastic: false,
      isAgouti: Boolean(strain.isAgouti),
    });
    neckMesh.add(neckFur);

    // 3. Articulated Head + Silky Alpha-Blended 3DGS Facial Pelage + Wet Rose Rhinarium + Glossy Eyes + Ears + Vibrissae
    const headGroup = new THREE.Group();
    headGroup.name = 'head_pivot';
    headGroup.position.set(0, 0.18, PROP.bodyLength * 0.73);
    rig.add(headGroup);
    this.headGroup = headGroup;
    this.headRestPos = headGroup.position.clone();

    const head = new THREE.Mesh(lib.headGeo, headMat);
    head.name = 'head';
    head.userData.annolidBodyPart = 'head';
    head.position.set(0, 0.14, PROP.bodyLength * 0.20);
    head.scale.set(PROP.headSize * 0.92, PROP.headSize * 0.94, PROP.headSize * 1.03);
    head.castShadow = true;
    head.receiveShadow = false;
    headGroup.add(head);
    this.head = head;

    const headFur = lib.generateGaussianSplatPelage(lib.deformHead, density, furColor, true, {
      ...params,
      enableSpineFlex: false,
      stochastic: false,
      isAgouti: Boolean(strain.isAgouti),
      splatCountScale: 1.05,
    });
    head.add(headFur);
    if (density > 0) headFur.add(lib.createFacialDown(headMat));

    const anchors = lib.getHeadFeatureAnchors();
    const noseMat = fleshMat.clone();
    noseMat.color.set(strain.noseColor);
    this.annolidShaders.applySSSShader(noseMat, {
      scatterColor: [0.98, 0.42, 0.44],
      thickness: 0.46,
      distortion: 0.25,
      wrap: 0.55,
      backlight: 0.48,
    });
    const snoutTip = lib.createRhinarium(noseMat, density > 0 ? furColor : null);
    // Boost wet mucosal clearcoat after createRhinarium so the rhinarium shines like Blender Cycles
    noseMat.roughness = 0.26;
    noseMat.clearcoat = 0.88;
    noseMat.clearcoatRoughness = 0.14;
    noseMat.envMapIntensity = 1.45;
    snoutTip.userData.annolidBodyPart = 'snout';
    snoutTip.position.copy(anchors.nose.position).addScaledVector(anchors.nose.normal, -0.020);
    snoutTip.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), anchors.nose.normal);
    snoutTip.scale.set(0.64, 0.64, 0.63);
    head.add(snoutTip);
    this.snoutTip = snoutTip;

    const oralRig = lib.createMouth(headMat, noseMat.color);
    oralRig.group.userData.annolidBodyPart = 'snout';
    oralRig.group.position.copy(anchors.mouth.position);
    oralRig.group.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), anchors.mouth.normal);
    oralRig.group.scale.x = 0.76;
    head.add(oralRig.group);
    this.setOralPose = oralRig.setOralPose;

    this.padL = new THREE.Group();
    this.padR = new THREE.Group();
    this.padL.position.copy(anchors.padL.position);
    this.padR.position.copy(anchors.padR.position);
    this.padL.add(lib.createAnatomicalWhiskers(strain.whiskerColor, true, strain.whiskerOpacity));
    this.padR.add(lib.createAnatomicalWhiskers(strain.whiskerColor, false, strain.whiskerOpacity));
    head.add(this.padL, this.padR);
    head.add(lib.createSupraorbitalWhiskers(strain.whiskerColor, true, strain.whiskerOpacity * 0.90));
    head.add(lib.createSupraorbitalWhiskers(strain.whiskerColor, false, strain.whiskerOpacity * 0.90));

    // Translucent rose-mauve ears with delicate capillary trees, tragus, antitragus & Gaussian rim fuzz
    const isPaleEar = strain.earInnerTransmission > 0.34;
    const earOuterMat = fleshMat.clone();
    earOuterMat.color.set(strain.earOuterColor).lerp(new THREE.Color(skinColor), strain.earSkinBlend);
    earOuterMat.map = lib.earAlbedoMap;
    earOuterMat.roughnessMap = lib.earRoughnessMap;
    earOuterMat.normalMap = lib.earNormalMap;
    earOuterMat.normalScale = new THREE.Vector2(0.16, 0.15);
    earOuterMat.roughness = Math.min(0.78, strain.earOuterRoughness + 0.06);
    earOuterMat.side = THREE.DoubleSide;
    this.annolidShaders.applySSSShader(earOuterMat, {
      scatterColor: isPaleEar ? [1.0, 0.46, 0.42] : [0.88, 0.38, 0.34],
      thickness: isPaleEar ? 0.56 : 0.44,
      distortion: 0.28,
      wrap: 0.56,
      backlight: isPaleEar ? 0.84 : 0.68,
    });
    const earInnerMat = fleshMat.clone();
    earInnerMat.color.set(strain.earInnerColor).lerp(new THREE.Color(skinColor), strain.earInnerSkinBlend);
    earInnerMat.map = lib.earAlbedoMap;
    earInnerMat.roughnessMap = lib.earRoughnessMap;
    earInnerMat.normalMap = lib.earNormalMap;
    earInnerMat.normalScale = new THREE.Vector2(0.18, 0.16);
    earInnerMat.roughness = 0.72;
    earInnerMat.side = THREE.DoubleSide;
    this.annolidShaders.applySSSShader(earInnerMat, {
      scatterColor: isPaleEar ? [1.0, 0.44, 0.40] : [0.94, 0.40, 0.36],
      thickness: isPaleEar ? 0.60 : 0.48,
      distortion: 0.30,
      wrap: 0.58,
      backlight: isPaleEar ? 0.90 : 0.74,
    });

    this.earL = lib.buildMouseEar({
      sideSign: 1,
      eSize: 0.78,
      strain,
      skinColor,
      furColor,
      density: density * 0.78,
      outerMat: earOuterMat,
      innerMat: earInnerMat,
      asymmetryTilt: 0.02,
      asymmetryYaw: 0.02,
      heightOffset: 0.0,
      useGaussianPelage: true,
    });
    this.earL.userData.annolidBodyPart = 'left_ear';
    this.earR = lib.buildMouseEar({
      sideSign: -1,
      eSize: 0.78,
      strain,
      skinColor,
      furColor,
      density: density * 0.78,
      outerMat: earOuterMat,
      innerMat: earInnerMat,
      asymmetryTilt: -0.02,
      asymmetryYaw: -0.02,
      heightOffset: 0.0,
      useGaussianPelage: true,
    });
    this.earR.userData.annolidBodyPart = 'right_ear';
    this.earBaseRotL = this.earL.rotation.clone();
    this.earBaseRotR = this.earR.rotation.clone();
    head.add(this.earL, this.earR);

    this.leftEye = lib.createEye(1, 0, strain, furColor, skinColor, density * 0.78);
    this.rightEye = lib.createEye(-1, 0, strain, furColor, skinColor, density * 0.78);
    head.add(this.leftEye.group, this.rightEye.group);

    // 4. Articulated Forelimbs (creamy Agouti forearm socks + rosy manus + pearly claws + carpal vibrissae)
    //    & Hindlimbs (5-digit pes + 6 plantar pads + Calcaneus)
    this.armL = lib.createForelimbChain(surfaceMat, fleshMat, strain, density * 0.68, furColor, 'L', 1.04, 1.05);
    this.armR = lib.createForelimbChain(surfaceMat, fleshMat, strain, density * 0.68, furColor, 'R', 1.04, 1.05);
    this.hindL = lib.createHindlimbChain(surfaceMat, fleshMat, strain, density * 0.68, furColor, 'L', 1.04, 1.05);
    this.hindR = lib.createHindlimbChain(surfaceMat, fleshMat, strain, density * 0.68, furColor, 'R', 1.04, 1.05);
    this.armL.userData.annolidBodyPart = 'left_forelimb';
    this.armR.userData.annolidBodyPart = 'right_forelimb';
    this.hindL.userData.annolidBodyPart = 'left_hindlimb';
    this.hindR.userData.annolidBodyPart = 'right_hindlimb';
    rig.add(this.armL, this.armR, this.hindL, this.hindR);

    // 5. Seamless Annular Scaled Tail + Inter-Scale Micro-Bristles + Lateral Caudal Veins
    const tailGeo = createScaledTailTube(THREE, 24, 14);
    const tailMat = fleshMat.clone();
    tailMat.color.set(strain.tailColor);
    tailMat.map = lib.tailAlbedoMap;
    tailMat.roughnessMap = lib.tailRoughnessMap;
    tailMat.normalMap = lib.tailNormalMap;
    tailMat.normalScale = new THREE.Vector2(0.68, 0.68);
    tailMat.roughness = 0.60;
    tailMat.clearcoat = 0.22;
    tailMat.clearcoatRoughness = 0.30;
    this.annolidShaders.applySSSShader(tailMat, {
      scatterColor: strain.isAlbinoEye ? [0.98, 0.40, 0.38] : [0.82, 0.34, 0.30],
      thickness: strain.isAlbinoEye ? 0.58 : 0.42,
      distortion: 0.26,
      wrap: 0.50,
      backlight: strain.isAlbinoEye ? 0.72 : 0.46,
    });
    this.tailMesh = new THREE.Mesh(tailGeo, tailMat);
    this.tailMesh.name = 'tail';
    this.tailMesh.userData.annolidBodyPart = 'tail';
    this.tailMesh.castShadow = true;
    this.tailMesh.receiveShadow = true;
    this.tailGroup.add(this.tailMesh);

    this.tailBristles = createTailBristleInstancedMesh(
      THREE,
      strain.tailBristleColor ?? 0x6f4a2d,
      92,
      12
    );
    this.tailGroup.add(this.tailBristles);

    // Volumetric sacral tail-root fur plume blending rump cleanly into annular tail shaft
    const tailBaseFur = typeof lib.createGaussianTailRootPlume === 'function'
      ? lib.createGaussianTailRootPlume(furColor, density * 0.85, {
          isAgouti: Boolean(strain.isAgouti),
          stochastic: false,
        })
      : lib.createTailBaseFur(furColor, density * 0.75);
    tailBaseFur.position.set(0, -0.06, -PROP.bodyLength * 0.94);
    tailBaseFur.rotation.y = Math.PI;
    rig.add(tailBaseFur);
  }

  setStrain(strainKey) {
    const next = normalizeStrainKey(strainKey);
    if (next === this.strainKey) return;
    this.strainKey = next;
    this._buildSubject();
  }

  setSex(sex) {
    this.sex = normalizeSexKey(sex);
    if (this.ventralAnatomy) this.ventralAnatomy.setSex(this.sex);
  }

  applyState(agentState, { timeSec = 0, deckY = 0 } = {}) {
    const THREE = this.THREE;
    const s = this.worldScale;
    const rawPos = agentState.root_pos || [0, 0, 0.0242];
    const euler = agentState.root_euler || [0, 0, 0];
    const behavior = String(agentState.behavior || 'explore').toLowerCase();
    const speed = Math.max(0, Number(agentState.speed_mps) || 0);
    const contacts = agentState.contacts || {};
    const kps = agentState.keypoints_3d || {};
    const bPoses = agentState.body_poses || {};

    this.behavior = behavior;
    this.speedMps = speed;

    // Position & orient root in Three.js Y-up decimeters.
    // Align mesh center to anatomical spine_mid (rather than rear pelvis) so nose,
    // paws, objects, and caudal tail_1..tail_8 line up 1:1 with MuJoCo geometry.
    const mjRoll = Number(euler[0] || 0);
    const mjPitch = Number(euler[1] || 0);
    const mjYaw = Number(euler[2] || 0);
    const centerPosMj = Array.isArray(kps.spine_mid) && kps.spine_mid.length >= 3
      ? [
          Number(kps.spine_mid[0]),
          Number(kps.spine_mid[1]),
          Number(rawPos[2] || 0.0242),
        ]
      : [
          Number(rawPos[0] || 0) + Math.cos(mjYaw) * 0.0135,
          Number(rawPos[1] || 0) + Math.sin(mjYaw) * 0.0135,
          Number(rawPos[2] || 0.0242),
        ];
    const [wxRaw, wyRaw, wzRaw] = mjToThree(centerPosMj, s);

    const rawDt = timeSec - this.lastTimeSec;
    const isSeek = !this._hasPoseInit || rawDt <= 1e-5 || rawDt > 0.18;
    const dt = isSeek ? 0.0 : clamp(rawDt, 0, 0.12);
    const posBlend = isSeek ? 1.0 : (1 - Math.exp(-22.0 * dt));
    const rotBlend = isSeek ? 1.0 : (1 - Math.exp(-16.0 * dt));

    if (isSeek) {
      this._smoothX = wxRaw;
      this._smoothY = wyRaw;
      this._smoothZ = wzRaw;
      this._smoothYaw = mjYaw;
      this._smoothPitch = mjPitch;
      this._smoothRoll = mjRoll;
      this._smoothHeadYaw = 0;
      this._smoothHeadPitch = 0.04;
      this._hasPoseInit = true;
    } else {
      this._smoothX += (wxRaw - this._smoothX) * posBlend;
      this._smoothY += (wyRaw - this._smoothY) * posBlend;
      this._smoothZ += (wzRaw - this._smoothZ) * posBlend;
      this._smoothYaw = wrapAngle(this._smoothYaw + wrapAngle(mjYaw - this._smoothYaw) * rotBlend);
      this._smoothPitch += (mjPitch - this._smoothPitch) * rotBlend;
      this._smoothRoll += (mjRoll - this._smoothRoll) * rotBlend;
    }

    const yawDelta = dt > 1e-4 ? wrapAngle(this._smoothYaw - this.lastYaw) : 0;
    const yawRate = dt > 1e-4 ? clamp(yawDelta / dt, -4.2, 4.2) : 0;
    this.lastTimeSec = timeSec;
    this.lastYaw = this._smoothYaw;

    // Seat root cleanly at floor/deck plane (prevents vertical hover or floor sink)
    const nominalPelvisY = deckY + 0.242 * (s / 10.0);
    const extraLift = clamp(this._smoothY - nominalPelvisY, -0.02, 0.35);
    this.root.position.set(this._smoothX, deckY + Math.max(0, extraLift * 0.45), this._smoothZ);
    this.root.rotation.set(0, this._smoothYaw + Math.PI * 0.5, 0);

    // Behavioral state envelopes (rearing, grooming, sniffing, VTE scanning, eating)
    const isRear = behavior === 'rear';
    const isGroom = behavior === 'groom';
    const isEat = behavior === 'eat' || Boolean(agentState._recentlyAtePellet);
    const isVte = behavior === 'vte_scan';
    const isHeadDip = behavior === 'head_dip';
    const isSniff = behavior.includes('sniff') || isVte || isHeadDip || isEat;

    const blend = dt > 0 ? (1 - Math.exp(-9.0 * dt)) : 1.0;
    this.rearSmooth += ((isRear ? 1.0 : 0.0) - this.rearSmooth) * blend;
    this.groomSmooth += ((isGroom ? 1.0 : 0.0) - this.groomSmooth) * blend;
    if (isGroom) {
      if (!isSeek) this.groomElapsed += dt;
    } else {
      this.groomElapsed = 0;
    }

    // Gait phase advances monotonically with real MuJoCo horizontal speed (frozen during seek)
    const strideHz = speed > 0.015 ? clamp(1.9 + speed * 14.0, 1.8, 5.8) : 0.0;
    if (!isSeek) this.gaitPhase += dt * strideHz * Math.PI * 2.0;
    const gaitAmp = clamp(speed / 0.16, 0.0, 1.0) * (1.0 - Math.max(this.rearSmooth, this.groomSmooth));

    // Breathing + locomotion vertical bounce + rearing/grooming torso pitch
    const breathFreq = speed > 0.04 ? 19.0 : 12.0;
    const breath = Math.sin(timeSec * breathFreq) * (speed > 0.04 ? 0.016 : 0.012);
    this.bodyMesh.scale.set(1.0 + breath * 1.15, 1.0 + breath * 0.7, 1.0);

    const gaitBounce = Math.abs(Math.sin(this.gaitPhase)) * 0.026 * gaitAmp;
    const rearPitch = -0.74 * this.rearSmooth - 0.56 * this.groomSmooth;
    const basePitch = clamp(this._smoothPitch * 0.48, -0.28, 0.28) * (1.0 - Math.max(this.rearSmooth, this.groomSmooth));
    this.rig.rotation.x = basePitch + rearPitch;
    this.rig.rotation.z = clamp(this._smoothRoll * 0.28, -0.18, 0.18);
    this.rig.position.y = this.rigBaseY
      + (gaitBounce + this.rearSmooth * 0.72 + this.groomSmooth * 0.44) * this.modelScale;
    this.rig.position.z = this.rigBaseZ - (this.rearSmooth * 0.42 + this.groomSmooth * 0.34) * this.modelScale;

    // Spinal lateral flexion from yaw velocity + slight rhythmic stride wave
    const targetBend = clamp(yawRate * 0.16 + Math.sin(this.gaitPhase) * 0.06 * gaitAmp, -0.52, 0.52);
    this.spineBendSmooth += (targetBend - this.spineBendSmooth) * blend;
    const spineArch = this.groomSmooth * 0.14 - this.rearSmooth * 0.04 + Math.sin(this.gaitPhase * 2.0) * 0.022 * gaitAmp;
    const stretchVal = 0.06 * gaitAmp * Math.cos(this.gaitPhase * 2.0) - this.groomSmooth * 0.12;
    for (const mat of this.spinalMaterials) {
      if (mat?.uniforms?.uSpineBend) {
        mat.uniforms.uSpineBend.value = this.spineBendSmooth;
        if (mat.uniforms.uSpineArch) mat.uniforms.uSpineArch.value = spineArch;
        if (mat.uniforms.uAxialStretch) mat.uniforms.uAxialStretch.value = stretchVal;
      } else {
        this.annolidShaders.updateUniforms(mat, {
          uSpineBend: this.spineBendSmooth,
          uSpineArch: spineArch,
          uAxialStretch: stretchVal,
        });
      }
    }

    // Head orientation (tracks MuJoCo nose/neck vector + VTE scan + head-dip + grooming duck)
    let headYaw = clamp(yawRate * 0.14, -0.45, 0.45);
    let headPitch = 0.04;
    let headRoll = -headYaw * 0.16;

    if (kps.nose && kps.neck) {
      const [nx, ny, nz] = mjToThree(kps.nose, s);
      const [kx, ky, kz] = mjToThree(kps.neck, s);
      const dx = nx - kx;
      const dy = ny - ky;
      const dz = nz - kz;
      const horiz = Math.hypot(dx, dz);
      if (horiz > 1e-4) {
        const noseYawThree = Math.atan2(dx, dz);
        const relYaw = wrapAngle(noseYawThree - (this._smoothYaw + Math.PI * 0.5));
        headYaw = clamp(relYaw * 0.85, -0.72, 0.72);
        const relPitch = -Math.atan2(dy, horiz);
        headPitch = clamp(relPitch * 0.70, -0.42, 0.58);
      }
    }
    if (isVte) {
      headYaw += Math.sin(timeSec * 3.8) * 0.42;
      headPitch = 0.06 + Math.sin(timeSec * 7.6) * 0.06;
    } else if (isHeadDip) {
      headPitch = 0.52 + Math.sin(timeSec * 6.0) * 0.08;
      headYaw += Math.sin(timeSec * 2.6) * 0.24;
    } else if (isRear) {
      headPitch = 0.58 + Math.sin(timeSec * 4.5) * 0.09;
      headYaw += Math.sin(timeSec * 2.8) * 0.28;
    } else if (isSniff) {
      headPitch += 0.10 + Math.sin(timeSec * 14.0) * 0.045;
    }

    // Grooming syntactic kinematics (elliptical paw-lick -> cheek wipe -> overhead sweep)
    let groomKin = null;
    if (this.groomSmooth > 0.05) {
      groomKin = evaluateGroomingKinematics('face-wash', this.groomElapsed, {
        side: 1,
        duration: 2.5,
      });
      headPitch = headPitch * (1 - this.groomSmooth) + groomKin.headPitch * this.groomSmooth;
      headYaw = headYaw * (1 - this.groomSmooth) + groomKin.headYaw * this.groomSmooth;
      headRoll = headRoll * (1 - this.groomSmooth) + groomKin.headRoll * this.groomSmooth;
    }

    // Smooth head gaze transitions to eliminate frame-to-frame micro-jitter
    const headBlend = isSeek ? 1.0 : (1 - Math.exp(-15.0 * dt));
    this._smoothHeadYaw += (headYaw - this._smoothHeadYaw) * headBlend;
    this._smoothHeadPitch += (headPitch - this._smoothHeadPitch) * headBlend;
    const smoothHeadRoll = -this._smoothHeadYaw * 0.14;
    this.headGroup.rotation.set(this._smoothHeadPitch, this._smoothHeadYaw, smoothHeadRoll);
    this.headGroup.position.copy(this.headRestPos);
    if (groomKin && this.groomSmooth > 0.05) {
      this.headGroup.position.x += groomKin.headOffsetX * this.groomSmooth;
      this.headGroup.position.y += groomKin.headOffsetY * this.groomSmooth;
      this.headGroup.position.z += groomKin.headOffsetZ * this.groomSmooth;
    }

    // Rhinarium alar nostril flare, high-frequency whisking, oral jaw/tongue, ear flicks & blinks
    const sniffRate = isSniff ? 13.0 : (speed > 0.04 ? 9.5 : 5.5);
    const sniffWave = 0.5 + 0.5 * Math.sin(timeSec * sniffRate * Math.PI * 0.5);
    if (this.snoutTip?.morphTargetInfluences?.length) {
      this.snoutTip.morphTargetInfluences[0] = (isSniff ? 0.78 : 0.28) * sniffWave;
    }
    const whiskerSweep = Math.sin(timeSec * (isSniff ? 26.0 : 12.0)) * (isSniff ? 0.22 : 0.08);
    if (this.padL && this.padR) {
      const gSweepL = groomKin ? groomKin.whiskerSweepL * this.groomSmooth : 0;
      const gSweepR = groomKin ? groomKin.whiskerSweepR * this.groomSmooth : 0;
      this.padL.rotation.y = whiskerSweep + gSweepL;
      this.padR.rotation.y = -whiskerSweep - gSweepR;
    }

    // Oral jaw/tongue licking during grooming & pellet eating
    const eatLick = isEat ? (0.45 + 0.55 * Math.abs(Math.sin(timeSec * 14.0))) : 0;
    const groomLick = groomKin ? groomKin.jawLick * this.groomSmooth : 0;
    this.setOralPose(Math.max(eatLick, groomLick), isSniff ? sniffWave : 0);

    // Ear pinna micro-twitches & protective grooming fold
    const earAlert = isSniff || isRear || isVte ? 0.10 : 0.0;
    const earFoldL = groomKin ? groomKin.earFoldL * 0.42 * this.groomSmooth : 0;
    const earFoldR = groomKin ? groomKin.earFoldR * 0.42 * this.groomSmooth : 0;
    const earTwitchL = Math.sin(timeSec * 3.7 + 0.4) * 0.04;
    const earTwitchR = Math.sin(timeSec * 4.1 + 1.9) * 0.04;
    this.earL.rotation.set(
      this.earBaseRotL.x - earFoldL + earTwitchL,
      this.earBaseRotL.y + earAlert - earFoldL * 0.5,
      this.earBaseRotL.z - earFoldL * 0.35
    );
    this.earR.rotation.set(
      this.earBaseRotR.x - earFoldR + earTwitchR,
      this.earBaseRotR.y - earAlert + earFoldR * 0.5,
      this.earBaseRotR.z + earFoldR * 0.35
    );

    // Spontaneous blinking + grooming protective eyelid squint
    const blinkCycle = (timeSec % 3.8) / 0.22;
    const blinkAmt = blinkCycle <= 1.0 ? blinkClosure(blinkCycle) : 0.0;
    const squintL = groomKin ? groomKin.eyeSquintL * this.groomSmooth : 0;
    const squintR = groomKin ? groomKin.eyeSquintR * this.groomSmooth : 0;
    this.leftEye.setClosure(Math.max(blinkAmt, squintL));
    this.rightEye.setClosure(Math.max(blinkAmt, squintR));

    // Articulated 4-limb gait + rearing tuck + grooming elliptical face-wash
    const flSin = Math.sin(this.gaitPhase);
    const frSin = Math.sin(this.gaitPhase + Math.PI);
    const hlSin = Math.sin(this.gaitPhase + Math.PI);
    const hrSin = Math.sin(this.gaitPhase);
    const flAir = contacts.fl != null ? (Number(contacts.fl) < 0.01 ? 1.0 : 0.0) : Math.max(0, flSin);
    const frAir = contacts.fr != null ? (Number(contacts.fr) < 0.01 ? 1.0 : 0.0) : Math.max(0, frSin);

    const fNeutral = this.modelLib.FORELIMB_NEUTRAL;
    const applyForelimb = (arm, sideSign, swingSin, airWeight, washStroke) => {
      const sh = arm._upperArm;
      const fa = arm._forearm;
      const wr = arm._wrist;
      const pw = arm._paw;
      const walkSh = fNeutral.shoulderX + swingSin * 0.52 * gaitAmp;
      const walkEl = fNeutral.elbowX - Math.max(0, swingSin) * 0.36 * gaitAmp - airWeight * 0.08 * gaitAmp;
      const walkWr = fNeutral.wristX + swingSin * 0.22 * gaitAmp;

      // Rearing: forepaws tucked politely near chest with gentle exploratory bob
      const rearBob = Math.sin(timeSec * 5.2 + sideSign) * 0.14;
      const rearSh = -0.36 + rearBob;
      const rearEl = -1.28 - rearBob * 0.4;
      const rearWr = 0.52;

      // Grooming: elliptical rapid strokes across snout, cheeks & ears
      const groomSh = -0.68 - washStroke * 0.62;
      const groomEl = -0.72 - (1.0 - washStroke) * 0.78;
      const groomWr = 0.42 + washStroke * 0.34;
      const groomShZ = -sideSign * (0.28 + (1.0 - washStroke) * 0.18);

      const postBlend = clamp(this.rearSmooth + this.groomSmooth, 0, 1);
      const postSh = this.groomSmooth > this.rearSmooth ? groomSh : rearSh;
      const postEl = this.groomSmooth > this.rearSmooth ? groomEl : rearEl;
      const postWr = this.groomSmooth > this.rearSmooth ? groomWr : rearWr;

      sh.rotation.x = walkSh * (1 - postBlend) + postSh * postBlend;
      sh.rotation.z = groomShZ * this.groomSmooth;
      fa.rotation.x = walkEl * (1 - postBlend) + postEl * postBlend;
      wr.rotation.x = walkWr * (1 - postBlend) + postWr * postBlend;
      pw.rotation.x = fNeutral.pawX + (this.rearSmooth * 0.38 + this.groomSmooth * 0.25);
      pw.rotation.z = -sideSign * 0.65 * this.groomSmooth;
      if (pw._toes) {
        const curl = clamp(0.12 + this.rearSmooth * 0.45 + this.groomSmooth * 0.52 + Math.max(0, swingSin) * 0.30 * gaitAmp, 0, 1);
        for (const t of pw._toes) t.setCurl(curl);
      }
    };

    applyForelimb(this.armL, 1, flSin, flAir, groomKin ? groomKin.leftWashStroke : 0);
    applyForelimb(this.armR, -1, frSin, frAir, groomKin ? groomKin.rightWashStroke : 0);

    const applyHindlimb = (hind, swingSin) => {
      const th = hind._thigh;
      const sk = hind._shank;
      const an = hind._ankle;
      const pw = hind._paw;
      const upright = Math.max(this.rearSmooth, this.groomSmooth);
      hind.rotation.x = -0.24 + swingSin * 0.44 * gaitAmp + upright * 0.56;
      th.rotation.x = -upright * 0.18;
      sk.rotation.x = 0.56 - Math.max(0, swingSin) * 0.38 * gaitAmp - upright * 0.22;
      an.rotation.x = -0.34 + swingSin * 0.22 * gaitAmp + upright * 0.24;
      if (pw?._toes) {
        const curl = clamp(0.08 + Math.max(0, swingSin) * 0.26 * gaitAmp, 0, 1);
        for (const t of pw._toes) t.setCurl(curl);
      }
    };
    applyHindlimb(this.hindL, hlSin);
    applyHindlimb(this.hindR, hrSin);

    // 5. Dynamic World-Space Scaled Tail matching exact MuJoCo caudal kinematics!
    this.root.updateWorldMatrix(true, true);
    const tailControls = [];
    const worldTailBase = new THREE.Vector3(0, -0.06, -this.modelLib.PROP.bodyLength * 0.94);
    this.rig.localToWorld(worldTailBase);
    tailControls.push(worldTailBase);

    // Prefer full 8-link MuJoCo tail body_poses when exported, filtering out any
    // caudal link that lies ahead of the sacral tail root so the spline never kinks.
    const backDir = new THREE.Vector3(
      -Math.sin(this._smoothYaw + Math.PI * 0.5),
      0,
      -Math.cos(this._smoothYaw + Math.PI * 0.5)
    );
    let usedTailLinks = false;
    let lastRearProj = 0.0;
    for (let ti = 1; ti <= 8; ti++) {
      const key = `tail_${ti}`;
      const bp = bPoses[key];
      const rawTailPos = bp && (Array.isArray(bp.pos) ? bp.pos : bp.position);
      if (Array.isArray(rawTailPos)) {
        const [tx, ty, tz] = mjToThree(rawTailPos, s);
        const pt = new THREE.Vector3(tx, Math.max(deckY + 0.024, ty), tz);
        const relProj = (pt.x - worldTailBase.x) * backDir.x + (pt.z - worldTailBase.z) * backDir.z;
        if (relProj > lastRearProj + 0.025) {
          tailControls.push(pt);
          lastRearProj = relProj;
          usedTailLinks = true;
        }
      }
    }
    if (!usedTailLinks) {
      if (kps.tail_mid) {
        const [tx, ty, tz] = mjToThree(kps.tail_mid, s);
        tailControls.push(new THREE.Vector3(tx, Math.max(deckY + 0.025, ty), tz));
      }
      if (kps.tail_tip) {
        const [tx, ty, tz] = mjToThree(kps.tail_tip, s);
        tailControls.push(new THREE.Vector3(tx, Math.max(deckY + 0.020, ty), tz));
      }
    }
    if (tailControls.length < 3) {
      const backX = -Math.sin(mjYaw + Math.PI * 0.5);
      const backZ = -Math.cos(mjYaw + Math.PI * 0.5);
      const sway = Math.sin(timeSec * 4.0) * 0.08;
      const sideX = -backZ;
      const sideZ = backX;
      tailControls.push(
        worldTailBase.clone().add(new THREE.Vector3(backX * 0.42 + sideX * sway, -0.06, backZ * 0.42 + sideZ * sway)),
        worldTailBase.clone().add(new THREE.Vector3(backX * 0.85 - sideX * sway * 1.4, -0.09, backZ * 0.85 - sideZ * sway * 1.4))
      );
    }
    for (let k = 1; k < tailControls.length; k++) {
      const frac = k / Math.max(1, tailControls.length - 1);
      // Natural resting gravity drape: tail curves fluidly down to glide along the arena floor
      const restY = deckY + 0.020 + (1.0 - Math.pow(frac, 0.55)) * Math.max(0.02, worldTailBase.y - deckY - 0.020);
      const blendedY = tailControls[k].y * 0.22 + restY * 0.78;
      tailControls[k].y = Math.max(deckY + 0.018, blendedY);
    }
    const curve = new THREE.CatmullRomCurve3(tailControls, false, 'centripetal', 0.5);
    for (let i = 0; i < this._tailCurvePts.length; i++) {
      curve.getPoint(i / (this._tailCurvePts.length - 1), this._tailCurvePts[i]);
      this._tailCurvePts[i].y = Math.max(deckY + 0.016, this._tailCurvePts[i].y);
    }
    updateScaledTailTube(THREE, this.tailMesh.geometry, this._tailCurvePts, this.modelScale);
    if (this.tailBristles) {
      updateTailBristles(THREE, this.tailBristles, this._tailCurvePts, this.modelScale);
    }
  }

  getMacroTarget(partName, outTarget, outOffset) {
    const THREE = this.THREE;
    this.root.updateWorldMatrix(true, true);
    const yaw = this.root.rotation.y;
    const fx = Math.sin(yaw);
    const fz = Math.cos(yaw);
    const lx = fz;
    const lz = -fx;
    const s = this.worldScale / 10.0;

    if (partName === 'hero' && this.bodyMesh) {
      // Iconic Blender Cycles low 3/4 wildlife portrait framing (agouti_hero.png)
      this.bodyMesh.getWorldPosition(outTarget);
      outTarget.x += fx * 0.10 * s;
      outTarget.z += fz * 0.10 * s;
      outOffset.set((fx * 0.88 - lx * 1.18) * s, 0.44 * s, (fz * 0.88 - lz * 1.18) * s);
      return true;
    }
    if (partName === 'snout' && this.snoutTip) {
      this.snoutTip.getWorldPosition(outTarget);
      outOffset.set((fx * 0.34 - lx * 0.18) * s, 0.04 * s, (fz * 0.34 - lz * 0.18) * s);
      return true;
    }
    if (partName === 'ear' && this.earR) {
      this.earR.getWorldPosition(outTarget);
      outOffset.set((fx * 0.20 - lx * 0.34) * s, 0.09 * s, (fz * 0.20 - lz * 0.34) * s);
      return true;
    }
    if (partName === 'paws' && this.armR?._paw) {
      this.armR._paw.getWorldPosition(outTarget);
      outOffset.set((fx * 0.26 - lx * 0.36) * s, 0.14 * s, (fz * 0.26 - lz * 0.36) * s);
      return true;
    }
    if (partName === 'tail') {
      outTarget.copy(this._tailCurvePts[Math.floor(this._tailCurvePts.length * 0.42)]);
      outOffset.set((-lx * 0.24 + fx * 0.06) * s, 0.13 * s, (-lz * 0.24 + fz * 0.06) * s);
      return true;
    }
    if (partName === 'ventral') {
      this.bodyMesh.getWorldPosition(outTarget);
      outOffset.set(0.001 * s, -1.55 * s, 0.01 * s);
      return true;
    }
    return false;
  }

  dispose() {
    if (this.rig) this.modelLib.disposeSubject(this.rig);
    if (this.tailMesh) {
      this.tailMesh.geometry?.dispose?.();
      this.tailMesh.material?.dispose?.();
    }
    if (this.tailBristles) {
      this.tailBristles.geometry?.dispose?.();
      this.tailBristles.material?.dispose?.();
      this.tailBristles.dispose();
    }
    if (this.contactShadow) {
      this.contactShadow.geometry?.dispose?.();
      this.contactShadow.material?.map?.dispose?.();
      this.contactShadow.material?.dispose?.();
    }
  }
}

/**
 * Build the physically matched 3D behavioral arena apparatus for any of the 8
 * MuJoCo rodent tasks (dimensions synced 1:1 with `mouse_mujoco_tasks.py` &
 * `mouse_mujoco_dominance.py`).
 */
export function buildMouseTaskArena(THREE, modelLib, arenaSpec = {}, worldScale = 10.0) {
  const s = worldScale;
  const task = String(arenaSpec.task || 'open_field').toLowerCase();
  const group = new THREE.Group();
  group.name = `mouse_mujoco_arena_${task}`;

  const floorGroup = new THREE.Group();
  floorGroup.name = 'arena_floor_group';
  group.add(floorGroup);

  const propsGroup = new THREE.Group();
  propsGroup.name = 'arena_props_group';
  group.add(propsGroup);

  // Warm-stone Cycles photographic studio floor (subtle PVC grain)
  const floorSize = task === 'elevated_plus_maze' ? 10.0 * (s / 10.0) : 7.4 * (s / 10.0);
  const floorMat = new THREE.MeshStandardMaterial({
    color: 0xc8c3bb,
    map: modelLib.labFloorAlbedoMap,
    roughnessMap: modelLib.labFloorRoughnessMap,
    normalMap: modelLib.labFloorNormalMap,
    normalScale: new THREE.Vector2(0.10, 0.10),
    roughness: 0.90,
    metalness: 0.0,
  });
  const floorMesh = new THREE.Mesh(new THREE.PlaneGeometry(floorSize, floorSize), floorMat);
  floorMesh.rotation.x = -Math.PI / 2;
  floorMesh.position.y = 0;
  floorMesh.receiveShadow = true;
  floorGroup.add(floorMesh);

  // Warm acrylic / matte-slate wall materials matching MuJoCo apparatus styling
  const wallOpaqueMat = new THREE.MeshStandardMaterial({
    color: 0xcbd5e1,
    roughness: 0.68,
    metalness: 0.04,
  });
  const wallClearMat = new THREE.MeshPhysicalMaterial({
    color: 0xdbeafe,
    roughness: 0.16,
    metalness: 0.0,
    transparent: true,
    opacity: 0.24,
    depthWrite: false,
  });
  const addWallBox = (parent, wx, wy, wz, sx, sy, sz, mat) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat);
    m.position.set(wx, wy, wz);
    m.castShadow = mat === wallOpaqueMat;
    m.receiveShadow = true;
    parent.add(m);
    return m;
  };
  const addSquareWalls = (halfM = 0.22, heightM = 0.10, thickM = 0.008) => {
    const half = halfM * s;
    const h = heightM * s;
    const t = thickM * s;
    const span = half + t * 0.5;
    const full = span * 2;
    // MuJoCo +Y = North (-Z in Three.js), -Y = South (+Z in Three.js)
    addWallBox(propsGroup, 0, h * 0.5, -span, full, h, t, wallOpaqueMat);
    addWallBox(propsGroup, 0, h * 0.5, span, full, h, t, wallClearMat);
    addWallBox(propsGroup, span, h * 0.5, 0, t, h, full, wallOpaqueMat);
    addWallBox(propsGroup, -span, h * 0.5, 0, t, h, full, wallClearMat);
  };

  const dynamicPellets = [];
  let movableBlockGroup = null;
  let movableBlockRangeM = Number(arenaSpec.block_range || 0.095);
  let deckY = 0.0;

  if (task === 'open_field') {
    const half = Number(arenaSpec.half || 0.22);
    const centerHalf = Number(arenaSpec.center_half || 0.10) * s;
    addSquareWalls(half, 0.10);
    const zoneMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(centerHalf * 2, centerHalf * 2),
      new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.14,
        depthWrite: false,
      })
    );
    zoneMesh.rotation.x = -Math.PI / 2;
    zoneMesh.position.y = 0.004;
    floorGroup.add(zoneMesh);
  } else if (task === 'novel_object') {
    const half = Number(arenaSpec.half || 0.22);
    addSquareWalls(half, 0.10);
    const famXY = arenaSpec.familiar_xy || [-0.090, 0.075];
    const novXY = arenaSpec.novel_xy || [0.090, 0.075];
    const invR = Number(arenaSpec.investigate_radius || 0.072) * s;

    // Familiar object: royal-blue smooth cylindrical lab flask
    const [fx, , fz] = mjToThree([famXY[0], famXY[1], 0], s);
    const famMat = new THREE.MeshPhysicalMaterial({
      color: 0x2563eb,
      roughness: 0.28,
      metalness: 0.06,
      clearcoat: 0.45,
    });
    const famCyl = new THREE.Mesh(new THREE.CylinderGeometry(0.020 * s, 0.020 * s, 0.048 * s, 28), famMat);
    famCyl.position.set(fx, 0.024 * s, fz);
    famCyl.castShadow = true;
    famCyl.receiveShadow = true;
    propsGroup.add(famCyl);

    // Novel object: sculptural warm terracotta-orange stepped hourglass beacon
    const [nx, , nz] = mjToThree([novXY[0], novXY[1], 0], s);
    const novMat = new THREE.MeshPhysicalMaterial({
      color: 0xea580c,
      roughness: 0.30,
      metalness: 0.08,
      clearcoat: 0.40,
    });
    const novBase = new THREE.Mesh(new THREE.BoxGeometry(0.036 * s, 0.024 * s, 0.036 * s), novMat);
    novBase.position.set(nx, 0.012 * s, nz);
    novBase.rotation.y = Math.PI * 0.25;
    novBase.castShadow = true;
    propsGroup.add(novBase);
    const novTop = new THREE.Mesh(new THREE.SphereGeometry(0.016 * s, 24, 18), novMat);
    novTop.position.set(nx, 0.036 * s, nz);
    novTop.castShadow = true;
    propsGroup.add(novTop);

    // Subtle investigation-zone floor rings
    for (const [rx, rz, col] of [[fx, fz, 0x3b82f6], [nx, nz, 0xf97316]]) {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(invR * 0.94, invR, 40),
        new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: 0.34, side: THREE.DoubleSide })
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(rx, 0.005, rz);
      floorGroup.add(ring);
    }
  } else if (task === 'foraging') {
    const half = Number(arenaSpec.half || 0.22);
    addSquareWalls(half, 0.10);
    const pellets = Array.isArray(arenaSpec.pellets) && arenaSpec.pellets.length
      ? arenaSpec.pellets
      : [[0.085, -0.075], [0.095, 0.095], [-0.095, 0.080]];
    const collTimes = Array.isArray(arenaSpec.pellet_collected_times_sec)
      ? arenaSpec.pellet_collected_times_sec
      : (Array.isArray(arenaSpec.collection_times_sec) ? arenaSpec.collection_times_sec : []);
    const pelletMat = new THREE.MeshStandardMaterial({
      color: 0xd99b26,
      roughness: 0.45,
      metalness: 0.05,
      emissive: 0x5c3a04,
      emissiveIntensity: 0.25,
    });
    pellets.forEach((xy, idx) => {
      const [px, , pz] = mjToThree([xy[0], xy[1], 0], s);
      const pGroup = new THREE.Group();
      const sphere = new THREE.Mesh(new THREE.SphereGeometry(0.0072 * s, 18, 14), pelletMat);
      sphere.position.set(px, 0.0072 * s, pz);
      sphere.castShadow = true;
      pGroup.add(sphere);
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.011 * s, 0.016 * s, 28),
        new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.48, side: THREE.DoubleSide })
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(px, 0.004, pz);
      pGroup.add(ring);
      propsGroup.add(pGroup);
      dynamicPellets.push({
        group: pGroup,
        sphere,
        ring,
        collectedAtSec: collTimes[idx] != null ? Number(collTimes[idx]) : Infinity,
      });
    });
  } else if (task === 'elevated_plus_maze') {
    const elev = Number(arenaSpec.elev || 0.14) * s;
    const armLen = Number(arenaSpec.arm_len || 0.19) * s;
    const armW = Number(arenaSpec.arm_w || 0.036) * s;
    const deckT = 0.008 * s;
    const wallH = 0.085 * s;
    const wallT = 0.005 * s;
    deckY = elev;

    // Anodized lab pedestal column
    const pillar = new THREE.Mesh(
      new THREE.CylinderGeometry(0.024 * s, 0.030 * s, elev - deckT, 24),
      new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.45, metalness: 0.35 })
    );
    pillar.position.set(0, (elev - deckT) * 0.5, 0);
    pillar.castShadow = true;
    propsGroup.add(pillar);

    // Closed-arm runway along X (dark slate) & Open-arm runway along Z (light lab stone)
    const closedDeckMat = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.78 });
    const openDeckMat = new THREE.MeshStandardMaterial({ color: 0xd6d3d1, roughness: 0.80 });
    addWallBox(propsGroup, 0, elev - deckT * 0.5, 0, (armLen + armW) * 2, deckT, armW * 2, closedDeckMat);
    addWallBox(propsGroup, 0, elev - deckT * 0.5 + 0.002, 0, armW * 2, deckT, (armLen + armW) * 2, openDeckMat);

    // Closed arm walls (±X)
    const midX = armW + armLen * 0.5;
    for (const sx of [1, -1]) {
      addWallBox(propsGroup, sx * midX, elev + wallH * 0.5, -(armW + wallT * 0.5), armLen, wallH, wallT, wallOpaqueMat);
      addWallBox(propsGroup, sx * midX, elev + wallH * 0.5, (armW + wallT * 0.5), armLen, wallH, wallT, wallClearMat);
      addWallBox(propsGroup, sx * (armW + armLen + wallT * 0.5), elev + wallH * 0.5, 0, wallT, wallH, armW * 2 + wallT * 2, wallOpaqueMat);
    }
    // 4 mm safety Plexiglas lips along exposed open arms (±Z)
    const lipMat = new THREE.MeshPhysicalMaterial({ color: 0xbae6fd, transparent: true, opacity: 0.55, roughness: 0.2 });
    const midZ = armW + armLen * 0.5;
    for (const sz of [1, -1]) {
      addWallBox(propsGroup, -armW, elev + 0.002 * s, sz * midZ, 0.004 * s, 0.004 * s, armLen, lipMat);
      addWallBox(propsGroup, armW, elev + 0.002 * s, sz * midZ, 0.004 * s, 0.004 * s, armLen, lipMat);
    }
  } else if (task === 't_maze') {
    const armW = Number(arenaSpec.arm_w || 0.046) * s;
    const stemLen = Number(arenaSpec.stem_len || 0.28) * s;
    const goalLen = Number(arenaSpec.goal_len || 0.19) * s;
    const wallH = 0.095 * s;
    const wt = 0.006 * s;

    // T-Maze walls (note MuJoCo +Y -> Three.js -Z, so stem -Y runs along +Z!)
    addWallBox(propsGroup, 0, wallH * 0.5, -(armW + wt * 0.5), (goalLen + wt) * 2, wallH, wt, wallOpaqueMat);
    addWallBox(propsGroup, -(goalLen + wt * 0.5), wallH * 0.5, 0, wt, wallH, (armW + wt) * 2, wallOpaqueMat);
    addWallBox(propsGroup, (goalLen + wt * 0.5), wallH * 0.5, 0, wt, wallH, (armW + wt) * 2, wallOpaqueMat);
    const armSpan = goalLen - armW + wt;
    addWallBox(propsGroup, -(armW + goalLen) * 0.5, wallH * 0.5, armW + wt * 0.5, armSpan, wallH, wt, wallClearMat);
    addWallBox(propsGroup, (armW + goalLen) * 0.5, wallH * 0.5, armW + wt * 0.5, armSpan, wallH, wt, wallClearMat);
    addWallBox(propsGroup, -(armW + wt * 0.5), wallH * 0.5, armW + stemLen * 0.5, wt, wallH, stemLen, wallClearMat);
    addWallBox(propsGroup, (armW + wt * 0.5), wallH * 0.5, armW + stemLen * 0.5, wt, wallH, stemLen, wallOpaqueMat);
    addWallBox(propsGroup, 0, wallH * 0.5, armW + stemLen + wt * 0.5, (armW + wt) * 2, wallH, wt, wallClearMat);

    // Baited reward pellet in goal arm
    const rXY = arenaSpec.reward_xy || [-(goalLen / s - 0.040), 0.0];
    const [rx, , rz] = mjToThree([rXY[0], rXY[1], 0], s);
    const rGroup = new THREE.Group();
    const rSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.0078 * s, 18, 14),
      new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.4, emissive: 0x713f12, emissiveIntensity: 0.3 })
    );
    rSphere.position.set(rx, 0.0078 * s, rz);
    rSphere.castShadow = true;
    rGroup.add(rSphere);
    const rRing = new THREE.Mesh(
      new THREE.RingGeometry(0.013 * s, 0.019 * s, 28),
      new THREE.MeshBasicMaterial({ color: 0xfacc15, transparent: true, opacity: 0.52, side: THREE.DoubleSide })
    );
    rRing.rotation.x = -Math.PI / 2;
    rRing.position.set(rx, 0.004, rz);
    rGroup.add(rRing);
    propsGroup.add(rGroup);
    dynamicPellets.push({
      group: rGroup,
      sphere: rSphere,
      ring: rRing,
      collectedAtSec: arenaSpec.reward_collected_time_sec != null
        ? Number(arenaSpec.reward_collected_time_sec)
        : Infinity,
    });
  } else if (task === 'fpct_competition') {
    const corrHalf = Number(arenaSpec.corridor_half || 0.24) * s;
    const corrW = Number(arenaSpec.corridor_w || 0.044) * s;
    const wallH = 0.088 * s;
    const wt = 0.005 * s;
    movableBlockRangeM = Number(arenaSpec.block_range || 0.095);

    // Translucent front (+Z) and opaque rear/end acrylic corridor walls
    addWallBox(propsGroup, 0, wallH * 0.5, -(corrW + wt * 0.5), (corrHalf + wt) * 2, wallH, wt, wallOpaqueMat);
    addWallBox(propsGroup, 0, wallH * 0.5, (corrW + wt * 0.5), (corrHalf + wt) * 2, wallH, wt, wallClearMat);
    addWallBox(propsGroup, -(corrHalf + wt * 0.5), wallH * 0.5, 0, wt, wallH, (corrW + wt) * 2, wallOpaqueMat);
    addWallBox(propsGroup, (corrHalf + wt * 0.5), wallH * 0.5, 0, wt, wallH, (corrW + wt) * 2, wallOpaqueMat);

    // Subtle overhead slide track rail spanning the movable block travel zone
    const railMat = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.42, metalness: 0.35 });
    addWallBox(propsGroup, 0, 0.052 * s, -(corrW - 0.002 * s), (movableBlockRangeM * 2 + 0.036) * s, 0.003 * s, 0.004 * s, railMat);
    addWallBox(propsGroup, 0, 0.052 * s, (corrW - 0.002 * s), (movableBlockRangeM * 2 + 0.036) * s, 0.003 * s, 0.004 * s, railMat);

    // Recessed central food trough marker & contested sucrose pellet
    const troughPad = new THREE.Mesh(
      new THREE.PlaneGeometry(0.044 * s, 0.044 * s),
      new THREE.MeshBasicMaterial({ color: 0xeab308, transparent: true, opacity: 0.30, depthWrite: false })
    );
    troughPad.rotation.x = -Math.PI / 2;
    troughPad.position.set(0, 0.004, 0);
    floorGroup.add(troughPad);

    const pXY = arenaSpec.pellet_xy || [0.0, 0.0];
    const [px, , pz] = mjToThree([pXY[0], pXY[1], 0], s);
    const pelletGroup = new THREE.Group();
    const pelletSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.0062 * s, 18, 14),
      new THREE.MeshStandardMaterial({ color: 0xeab308, roughness: 0.40, emissive: 0x713f12, emissiveIntensity: 0.30 })
    );
    pelletSphere.position.set(px, 0.0062 * s, pz);
    pelletSphere.castShadow = true;
    pelletGroup.add(pelletSphere);
    const pelletRing = new THREE.Mesh(
      new THREE.RingGeometry(0.011 * s, 0.016 * s, 28),
      new THREE.MeshBasicMaterial({ color: 0xfacc15, transparent: true, opacity: 0.50, side: THREE.DoubleSide })
    );
    pelletRing.rotation.x = -Math.PI / 2;
    pelletRing.position.set(px, 0.005, pz);
    pelletGroup.add(pelletRing);
    propsGroup.add(pelletGroup);
    dynamicPellets.push({
      group: pelletGroup,
      sphere: pelletSphere,
      ring: pelletRing,
      collectedAtSec: arenaSpec.pellet_harvest_latency_sec != null
        ? Number(arenaSpec.pellet_harvest_latency_sec)
        : Infinity,
    });

    // 1-DOF prismatic sliding transparent acrylic barrier block
    movableBlockGroup = new THREE.Group();
    movableBlockGroup.name = 'fpct_movable_block';
    const blockGlassMat = new THREE.MeshPhysicalMaterial({
      color: 0x93c5fd,
      roughness: 0.14,
      metalness: 0.05,
      transparent: true,
      opacity: 0.42,
      clearcoat: 0.60,
      depthWrite: false,
    });
    const blockBody = new THREE.Mesh(
      new THREE.BoxGeometry(0.028 * s, 0.044 * s, 0.072 * s),
      blockGlassMat
    );
    blockBody.position.set(0, 0.028 * s, 0);
    movableBlockGroup.add(blockBody);
    const blockCap = new THREE.Mesh(
      new THREE.BoxGeometry(0.029 * s, 0.004 * s, 0.073 * s),
      new THREE.MeshStandardMaterial({ color: 0x2563eb, roughness: 0.35, metalness: 0.25 })
    );
    blockCap.position.set(0, 0.049 * s, 0);
    blockCap.castShadow = true;
    movableBlockGroup.add(blockCap);
    propsGroup.add(movableBlockGroup);
  } else if (task === 'tube_test') {
    const corrHalf = Number(arenaSpec.corridor_half || 0.24) * s;
    const corrW = Number(arenaSpec.corridor_w || 0.025) * s;
    const wallH = 0.072 * s;
    const wt = 0.005 * s;

    // Narrow dominance tube corridor walls
    addWallBox(propsGroup, 0, wallH * 0.5, -(corrW + wt * 0.5), (corrHalf + wt) * 2, wallH, wt, wallOpaqueMat);
    addWallBox(propsGroup, 0, wallH * 0.5, (corrW + wt * 0.5), (corrHalf + wt) * 2, wallH, wt, wallClearMat);
    addWallBox(propsGroup, -(corrHalf + wt * 0.5), wallH * 0.5, 0, wt, wallH, (corrW + wt) * 2, wallOpaqueMat);
    addWallBox(propsGroup, (corrHalf + wt * 0.5), wallH * 0.5, 0, wt, wallH, (corrW + wt) * 2, wallOpaqueMat);

    // Subtle left/right territory floor tint & crimson midline threshold
    for (const [cx, hex] of [[-corrHalf * 0.5, 0x3b82f6], [corrHalf * 0.5, 0xf97316]]) {
      const halfPad = new THREE.Mesh(
        new THREE.PlaneGeometry(corrHalf * 0.96, corrW * 1.92),
        new THREE.MeshBasicMaterial({ color: hex, transparent: true, opacity: 0.08, depthWrite: false })
      );
      halfPad.rotation.x = -Math.PI / 2;
      halfPad.position.set(cx, 0.003, 0);
      floorGroup.add(halfPad);
    }
    const midStripe = new THREE.Mesh(
      new THREE.PlaneGeometry(0.006 * s, corrW * 2.0),
      new THREE.MeshBasicMaterial({ color: 0xdc2626, transparent: true, opacity: 0.65, depthWrite: false })
    );
    midStripe.rotation.x = -Math.PI / 2;
    midStripe.position.set(0, 0.005, 0);
    floorGroup.add(midStripe);
  } else {
    // social_dyad or generic arena
    const half = Number(arenaSpec.half || 0.21);
    addSquareWalls(half, 0.10);
  }

  return {
    group,
    floorGroup,
    propsGroup,
    deckY,
    dynamicPellets,
    movableBlockGroup,
    updateForTime(timeSec) {
      for (const p of dynamicPellets) {
        const eaten = Number.isFinite(p.collectedAtSec) && timeSec >= p.collectedAtSec;
        p.sphere.visible = !eaten;
        if (p.ring?.material) {
          p.ring.material.opacity = eaten ? 0.14 : 0.48;
        }
      }
    },
    updateForFrame(frame) {
      if (!movableBlockGroup || !frame || typeof frame !== 'object') return;
      const diag = frame.diagnostics && typeof frame.diagnostics === 'object' ? frame.diagnostics : {};
      const rawX = frame.movable_block_x_m ?? diag.movable_block_x_m;
      if (rawX != null && Number.isFinite(Number(rawX))) {
        movableBlockGroup.position.x = clamp(Number(rawX), -movableBlockRangeM, movableBlockRangeM) * s;
      }
    },
    setVentralGlassMode(enabled) {
      floorGroup.visible = !enabled;
      propsGroup.visible = !enabled;
    },
    dispose() {
      group.traverse(node => {
        if (node.geometry) node.geometry.dispose();
        if (node.material) {
          const mats = Array.isArray(node.material) ? node.material : [node.material];
          for (const m of mats) m?.dispose?.();
        }
      });
    },
  };
}

/**
 * Top-level MuJoCo Mouse Digital Twin Controller for `annolid_threejs_viewer.js`.
 * Manages 1 or 2 live acting mice, the matching 3D task arena, studio/ventral lighting,
 * macro inspection cameras, and world keypoint readback for skeleton/trail overlays.
 */
export class MouseMujocoDigitalTwinScene {
  constructor(THREE, {
    strain = 'agouti',
    partnerStrain = 'balbc',
    sex = 'female',
    task = 'open_field',
    arena = null,
    worldScale = 10.0,
    isDyad = false,
    renderer = null,
    splatManager = null,
  } = {}) {
    this.THREE = THREE;
    this.worldScale = Number(worldScale) || 10.0;
    this.task = String(task || (arena && arena.task) || 'open_field').toLowerCase();
    this.strain = normalizeStrainKey(strain);
    this.partnerStrain = normalizeStrainKey(partnerStrain);
    this.sex = normalizeSexKey(sex);
    this.splatManager = splatManager || null;

    this.sceneGroup = new THREE.Group();
    this.sceneGroup.name = 'mouse_mujoco_digital_twin_scene';

    const rng = createSeededRandom(20261214);
    this.annolidShaders = new AnnolidShaders(THREE);
    this.modelLib = createMouseModel(THREE, this.annolidShaders, rng);
    this._studioEnv = createBlenderStudioEnvironment(THREE, renderer);
    this.studioEnvMap = this._studioEnv ? this._studioEnv.texture : null;

    // Warm-neutral 3-point Blender Cycles studio rig + upward ventral glass-rig light
    this.ambientLight = new THREE.AmbientLight(0xf6f2ec, 0.18);
    this.sceneGroup.add(this.ambientLight);
    this.hemiLight = new THREE.HemisphereLight(0xfefbf6, 0x8e867c, 0.62);
    this.sceneGroup.add(this.hemiLight);
    this.studioKeyLight = new THREE.DirectionalLight(0xfffaf2, 1.48);
    this.studioKeyLight.position.set(2.4, 5.2, 2.8);
    this.studioKeyLight.castShadow = true;
    this.studioKeyLight.shadow.mapSize.set(2048, 2048);
    this.studioKeyLight.shadow.radius = 3.0;
    this.studioKeyLight.shadow.camera.near = 0.5;
    this.studioKeyLight.shadow.camera.far = 16;
    const sc = 2.65 * (this.worldScale / 10.0);
    this.studioKeyLight.shadow.camera.left = -sc;
    this.studioKeyLight.shadow.camera.right = sc;
    this.studioKeyLight.shadow.camera.top = sc;
    this.studioKeyLight.shadow.camera.bottom = -sc;
    this.studioKeyLight.shadow.bias = -0.0003;
    this.studioKeyLight.shadow.normalBias = 0.012;
    this.sceneGroup.add(this.studioKeyLight);
    this.fillLight = new THREE.DirectionalLight(0xf4f0ea, 0.62);
    this.fillLight.position.set(-3.4, 2.8, 2.2);
    this.sceneGroup.add(this.fillLight);
    this.rimLight = new THREE.DirectionalLight(0xffe6c4, 1.05);
    this.rimLight.position.set(-1.8, 3.4, -4.4);
    this.sceneGroup.add(this.rimLight);
    this.ventralLight = new THREE.DirectionalLight(0xfffaf2, 1.65);
    this.ventralLight.position.set(0.2, -5.0, 0.2);
    this.ventralLight.visible = false;
    this.sceneGroup.add(this.ventralLight);

    const arenaSpec = Object.assign({ task: this.task }, arena || {});
    this.arena = buildMouseTaskArena(THREE, this.modelLib, arenaSpec, this.worldScale);
    this.sceneGroup.add(this.arena.group);

    const isCorridorDominance = this.task === 'fpct_competition' || this.task === 'tube_test';
    const isMultiAgent = Boolean(isDyad || this.task === 'social_dyad' || isCorridorDominance);
    const primaryName = isCorridorDominance ? 'contender_left' : (isMultiAgent ? 'resident' : 'mouse');
    const partnerName = isCorridorDominance ? 'contender_right' : 'intruder';
    this.actors = new Map();
    this.actorList = [];
    const primary = new LiveMouseActor(THREE, this.modelLib, this.annolidShaders, {
      agentName: primaryName,
      strainKey: this.strain,
      sex: this.sex,
      worldScale: this.worldScale,
      furDensity: isMultiAgent ? 0.72 : 1.0,
    });
    this.actors.set(primary.agentName, primary);
    this.actorList.push(primary);
    this.primaryActor = primary;
    this.root = primary.root;
    this.sceneGroup.add(primary.sceneGroup);

    if (isMultiAgent) {
      const partner = new LiveMouseActor(THREE, this.modelLib, this.annolidShaders, {
        agentName: partnerName,
        strainKey: this.partnerStrain,
        sex: this.sex,
        worldScale: this.worldScale,
        furDensity: 0.72,
      });
      this.actors.set(partnerName, partner);
      this.actorList.push(partner);
      this.sceneGroup.add(partner.sceneGroup);
    }

    this.ventralMode = false;
    this.cameraPreset = 'follow';
    this.syncSplats();
  }

  syncSplats() {
    if (!this.splatManager) return;
    this.splatManager.registerTree(this.sceneGroup);
    if (typeof this.splatManager.setStochasticMode === 'function') {
      // Smooth sorted alpha-blended Gaussian splats (zero binary stipple noise at macro zoom)
      this.splatManager.setStochasticMode(false);
    }
    this.splatManager.syncLighting({
      keyLight: this.ventralMode ? this.ventralLight : this.studioKeyLight,
      fillLight: this.fillLight,
      rimLight: this.rimLight,
      hemiLight: this.hemiLight,
      ambientLight: this.ambientLight,
    });
  }

  _getActorForSlot(idx, name, strainKey) {
    if (idx < this.actorList.length) {
      const existing = this.actorList[idx];
      if (existing.agentName !== name) {
        this.actors.delete(existing.agentName);
        existing.agentName = name;
        this.actors.set(name, existing);
      }
      if (idx > 0 && strainKey) {
        const prev = existing.strainKey;
        const normalized = normalizeStrainKey(strainKey);
        if (normalized !== prev) {
          if (this.splatManager) {
            this.splatManager.unregisterTree(existing.sceneGroup);
          }
          existing.setStrain(normalized);
          this.syncSplats();
        }
      }
      return existing;
    }
    const actor = new LiveMouseActor(this.THREE, this.modelLib, this.annolidShaders, {
      agentName: name,
      strainKey: strainKey || this.partnerStrain,
      sex: this.sex,
      worldScale: this.worldScale,
      furDensity: 0.72,
    });
    this.actors.set(name, actor);
    this.actorList.push(actor);
    this.sceneGroup.add(actor.sceneGroup);
    this.syncSplats();
    return actor;
  }

  setStrain(strainKey) {
    this.strain = normalizeStrainKey(strainKey);
    if (this.splatManager) {
      this.splatManager.unregisterTree(this.primaryActor.sceneGroup);
    }
    this.primaryActor.setStrain(this.strain);
    this.syncSplats();
  }

  setSex(sex) {
    this.sex = normalizeSexKey(sex);
    for (const actor of this.actors.values()) {
      actor.setSex(this.sex);
    }
  }

  setVentralGlassMode(enabled) {
    const next = Boolean(enabled);
    if (next === this.ventralMode) return;
    this.ventralMode = next;
    this.arena.setVentralGlassMode(this.ventralMode);
    this.ventralLight.visible = this.ventralMode;
    for (const actor of this.actors.values()) {
      if (actor.contactShadow) actor.contactShadow.visible = !this.ventralMode;
    }
    this.syncSplats();
  }

  applyRolloutFrame(frame) {
    if (!frame || typeof frame !== 'object') return;
    const timeSec = Number(frame.timestamp_sec ?? frame.time_sec ?? 0);
    const deckY = this.arena.deckY || 0;
    this.arena.updateForTime(timeSec);
    if (typeof this.arena.updateForFrame === 'function') {
      this.arena.updateForFrame(frame);
    }

    const recentlyAte = this.arena.dynamicPellets.some(
      (p) => Number.isFinite(p.collectedAtSec) && timeSec >= p.collectedAtSec && timeSec <= p.collectedAtSec + 0.95
    );

    const agentsMap = frame.agents && typeof frame.agents === 'object' ? frame.agents : null;
    if (agentsMap && Object.keys(agentsMap).length > 0) {
      let slotIdx = 0;
      for (const [name, aData] of Object.entries(agentsMap)) {
        if (!aData || typeof aData !== 'object') continue;
        const actor = this._getActorForSlot(slotIdx, name, aData.strain);
        slotIdx += 1;
        actor.applyState(aData, { timeSec, deckY });
      }
      return;
    }

    // Single-mouse MuJoCo frame
    const diag = frame.diagnostics && typeof frame.diagnostics === 'object' ? frame.diagnostics : {};
    const kps = {};
    if (Array.isArray(frame.points)) {
      // Frame points were normalized to Three.js Y-up decimeters by viewer.py; recover MuJoCo meters
      const invS = 1.0 / this.worldScale;
      for (const pt of frame.points) {
        if (!pt || !pt.label) continue;
        kps[String(pt.label)] = [
          Number(pt.x || 0) * invS,
          -Number(pt.z || 0) * invS,
          Number(pt.y || 0) * invS,
        ];
      }
    }
    this.primaryActor.applyState(
      {
        root_pos: frame.root_pos || (kps.spine_mid ? [kps.spine_mid[0] - 0.015, kps.spine_mid[1], kps.spine_mid[2]] : [0, 0, deckY / this.worldScale + 0.0242]),
        root_euler: frame.root_euler || [0, 0, 0],
        behavior: frame.behavior || diag.behavior || 'explore',
        speed_mps: diag.speed_mps ?? frame.speed_mps ?? 0,
        contacts: diag.contacts || {},
        keypoints_3d: kps,
        body_poses: frame.body_poses || {},
        _recentlyAtePellet: recentlyAte,
      },
      { timeSec, deckY }
    );
  }

  getWorldKeypoints() {
    const THREE = this.THREE;
    const actor = this.primaryActor;
    actor.root.updateWorldMatrix(true, true);
    const out = {};
    const wp = (obj) => {
      const v = new THREE.Vector3();
      if (obj && typeof obj.getWorldPosition === 'function') {
        obj.getWorldPosition(v);
      }
      return v;
    };
    if (actor.snoutTip) out.nose = wp(actor.snoutTip);
    if (actor.earL) out.left_ear = wp(actor.earL);
    if (actor.earR) out.right_ear = wp(actor.earR);
    if (actor.neckMesh) out.neck = wp(actor.neckMesh);
    if (actor.bodyMesh) out.spine_mid = wp(actor.bodyMesh);
    if (actor.armL?._paw) out.left_forepaw = wp(actor.armL._paw);
    if (actor.armR?._paw) out.right_forepaw = wp(actor.armR._paw);
    if (actor.hindL?._paw) out.left_hindpaw = wp(actor.hindL._paw);
    if (actor.hindR?._paw) out.right_hindpaw = wp(actor.hindR._paw);
    if (actor._tailCurvePts.length >= 25) {
      out.tail_base = actor._tailCurvePts[0].clone();
      out.tail_mid = actor._tailCurvePts[12].clone();
      out.tail_tip = actor._tailCurvePts[24].clone();
    }
    return out;
  }

  getSummaryTelemetry() {
    const parts = [];
    for (const [name, actor] of this.actors.entries()) {
      const prefix = this.actors.size > 1 ? `${name}: ` : '';
      parts.push(`${prefix}${actor.behavior.replace(/_/g, ' ').toUpperCase()} (${(actor.speedMps * 100).toFixed(1)} cm/s)`);
    }
    return parts.join(' · ');
  }

  frameCamera(preset, camera, controls) {
    const THREE = this.THREE;
    this.cameraPreset = String(preset || 'follow').toLowerCase();
    const isVentral = this.cameraPreset === 'ventral';
    this.setVentralGlassMode(isVentral);

    const pos = this.primaryActor.root.position;
    const deckY = this.arena.deckY || 0;
    const target = new THREE.Vector3();
    const offset = new THREE.Vector3();

    if (['hero', 'snout', 'ear', 'paws', 'tail', 'ventral'].includes(this.cameraPreset)) {
      if (this.primaryActor.getMacroTarget(this.cameraPreset, target, offset)) {
        controls.target.copy(target);
        camera.position.copy(target).add(offset);
        camera.fov = this.cameraPreset === 'hero' ? 38 : (this.cameraPreset === 'ventral' ? 46 : 42);
        camera.near = 0.005;
        camera.far = 160;
        camera.updateProjectionMatrix();
        controls.update();
        return;
      }
    }
    camera.fov = 50;

    if (this.cameraPreset === 'top') {
      const h = this.task === 'elevated_plus_maze' ? 6.6 : ((this.task === 'fpct_competition' || this.task === 'tube_test') ? 5.2 : 5.8);
      controls.target.set(0, deckY, 0);
      camera.position.set(0, deckY + h, 0.02);
    } else if (this.cameraPreset === 'arena') {
      if (this.task === 'elevated_plus_maze') {
        // High 3/4 view from the clear (+Z) side over open arm & central pedestal
        controls.target.set(0, deckY + 0.15, 0.15);
        camera.position.set(-2.75, deckY + 3.35, 3.15);
      } else if (this.task === 't_maze') {
        // View from the clear-acrylic (-X, +Z) side so stem, VTE junction & baited arm are unobstructed
        controls.target.set(-0.15, 0.22, 0.65);
        camera.position.set(-2.85, 3.25, 3.35);
      } else if (this.task === 'fpct_competition' || this.task === 'tube_test') {
        // Unobstructed side-3/4 view through translucent south (+Z) acrylic corridor wall
        controls.target.set(0, 0.26, 0);
        camera.position.set(0.0, 1.85, 3.85);
      } else {
        // View from the clear-acrylic (-X, +Z) corner so opaque North (-Z) & East (+X) walls stay behind
        controls.target.set(0, deckY + 0.25, 0);
        camera.position.set(-3.2, deckY + 2.8, 3.6);
      }
    } else {
      // 'follow' — intimate 3/4 tracking shot from the clear-acrylic (-X, +Z) quadrant
      controls.target.set(pos.x, pos.y + 0.22, pos.z);
      camera.position.set(pos.x - 1.35, pos.y + 1.02, pos.z + 1.45);
    }
    camera.near = 0.01;
    camera.far = 180;
    camera.updateProjectionMatrix();
    controls.update();
  }

  dispose() {
    if (this.splatManager) {
      this.splatManager.unregisterTree(this.sceneGroup);
    }
    if (this._studioEnv) {
      this._studioEnv.dispose();
      this._studioEnv = null;
      this.studioEnvMap = null;
    }
    for (const actor of this.actors.values()) {
      actor.dispose();
    }
    this.actors.clear();
    this.arena.dispose();
    this.modelLib.disposeSharedResources();
  }
}

export function createMouseMujocoDigitalTwin(THREE, options = {}) {
  return new MouseMujocoDigitalTwinScene(THREE, options);
}
