/**
 * Live articulated hyper-realistic Mus musculus digital twin & 6-assay arena
 * bridge for Annolid's Three.js simulation viewer (`annolid_threejs_viewer.js`).
 *
 * Reuses Annolid's procedural macro anatomy (`two_mice_model.js`) and linear-HDR
 * shaders (`annolid_shaders.js`) to animate 1 or 2 mice directly from MuJoCo
 * physics rollouts (open_field, novel_object, foraging, elevated_plus_maze,
 * t_maze, social_dyad) with live strain/sex switching, macro inspection cameras,
 * ventral glass-rig mode, and dynamic task props (disappearing pellets, maze walls).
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
    furColor: '#7d6245',
    skinColor: '#c99b8c',
    isAgouti: true,
    isAlbinoEye: false,
    eyeColor: '#0c0806',
    eyeRimColor: '#2d1c15',
    earOuterColor: '#6d5747',
    earInnerColor: '#b58476',
    earSkinBlend: 0.22,
    earInnerSkinBlend: 0.18,
    earOuterTransmission: 0.20,
    earInnerTransmission: 0.32,
    earOuterRoughness: 0.58,
    earSheenColor: 0xc9a588,
    earYaw: 0.56,
    earScaleMul: 0.98,
    pawColor: '#bf9386',
    pawPadColor: '#9c7168',
    padDarken: 0.92,
    clawColor: 0xd8cabd,
    noseColor: '#b8857c',
    tailColor: '#6c5346',
    whiskerColor: 0xc4b7a8,
    whiskerOpacity: 0.66,
    tailShading: { isDark: false, isMid: true },
  }),
  c57bl6: Object.freeze({
    id: 'c57bl6',
    label: 'C57BL/6J (Black)',
    furColor: '#171619',
    skinColor: '#4c3e40',
    isAgouti: false,
    isAlbinoEye: false,
    eyeColor: '#060505',
    eyeRimColor: '#221819',
    earOuterColor: '#6c5246',
    earInnerColor: '#ba9580',
    earSkinBlend: 0.20,
    earInnerSkinBlend: 0.16,
    earOuterTransmission: 0.14,
    earInnerTransmission: 0.24,
    earOuterRoughness: 0.68,
    earSheenColor: 0x9c8680,
    earYaw: 0.70,
    earScaleMul: 0.96,
    pawColor: '#8c6d6b',
    pawPadColor: '#6e5250',
    padDarken: 0.92,
    clawColor: 0xd0c6be,
    noseColor: '#a47565',
    tailColor: '#4c3e3e',
    whiskerColor: 0x8c807a,
    whiskerOpacity: 0.50,
    tailShading: { isDark: true, isMid: false },
  }),
  balbc: Object.freeze({
    id: 'balbc',
    label: 'BALB/c (Albino)',
    furColor: '#ece5da',
    skinColor: '#e7aea8',
    isAgouti: false,
    isAlbinoEye: true,
    eyeColor: '#ba3044',
    eyeRimColor: '#a65d5a',
    earOuterColor: '#dcd0cd',
    earInnerColor: '#f4dfd2',
    earSkinBlend: 0.24,
    earInnerSkinBlend: 0.20,
    earOuterTransmission: 0.36,
    earInnerTransmission: 0.48,
    earOuterRoughness: 0.54,
    earSheenColor: 0xf4dada,
    earYaw: 0.52,
    earScaleMul: 0.96,
    pawColor: '#e8a39d',
    pawPadColor: '#d6a6a4',
    padDarken: 0.94,
    clawColor: 0xe6dcd5,
    noseColor: '#f4b5ae',
    tailColor: '#dfb0ab',
    whiskerColor: 0xf9f6ef,
    whiskerOpacity: 0.52,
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
 * Single hyper-realistic articulated Mus musculus digital twin actor built
 * directly on Annolid's `two_mice_model.js` anatomical geometry & shaders.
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
      furGuardRatio: 0.52,
      furLength: 1.0,
      furClumpiness: 0.30,
      enableSSS: true,
      enableContactAO: true,
      enableMicroDetail: true,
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
    fleshMat.roughness = 0.60;

    this.spinalMaterials = [];
    this.annolidShaders.applySpinalFlexShader(bodyMat, { halfLen: PROP.bodyLength });
    this.spinalMaterials.push(bodyMat);

    // 1. Torso + Multi-Layer Fur + Ventral Sexing Anatomy (Mammary Papillae / AGD)
    const bodyMesh = new THREE.Mesh(lib.bodyGeo, bodyMat);
    bodyMesh.name = 'torso';
    bodyMesh.userData.annolidBodyPart = 'torso';
    bodyMesh.castShadow = true;
    bodyMesh.receiveShadow = true;
    rig.add(bodyMesh);
    this.bodyMesh = bodyMesh;

    const bodyFur = lib.generateMultiLayerFur(lib.deformBody, density * 0.72, furColor, false, params);
    for (const layer of bodyFur.children) {
      if (layer?.material) {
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

    // 2. Cervical Mantle
    const neckMesh = new THREE.Mesh(lib.cervicalCoreGeo, surfaceMat);
    neckMesh.name = 'neck';
    neckMesh.userData.annolidBodyPart = 'neck';
    neckMesh.position.set(0, 0.14, PROP.bodyLength * 0.78);
    neckMesh.castShadow = true;
    rig.add(neckMesh);
    this.neckMesh = neckMesh;
    const neckFur = lib.generateMultiLayerFur(lib.deformCervicalCore, density * 0.36, furColor, false, params);
    neckMesh.add(neckFur);

    // 3. Articulated Head + Cobblestone Rhinarium + Mouth/Incisors + Eyes + Ears + Vibrissae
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
    headGroup.add(head);
    this.head = head;

    const headFur = lib.generateMultiLayerFur(lib.deformHead, density * 0.65, furColor, true, params);
    head.add(headFur);
    if (density > 0) headFur.add(lib.createFacialDown(headMat));

    const anchors = lib.getHeadFeatureAnchors();
    const noseMat = fleshMat.clone();
    noseMat.color.set(strain.noseColor);
    const snoutTip = lib.createRhinarium(noseMat, density > 0 ? furColor : null);
    snoutTip.userData.annolidBodyPart = 'snout';
    snoutTip.position.copy(anchors.nose.position).addScaledVector(anchors.nose.normal, -0.025);
    snoutTip.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), anchors.nose.normal);
    snoutTip.scale.set(0.54, 0.56, 0.55);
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
    head.add(lib.createSupraorbitalWhiskers(strain.whiskerColor, true, strain.whiskerOpacity * 0.86));
    head.add(lib.createSupraorbitalWhiskers(strain.whiskerColor, false, strain.whiskerOpacity * 0.86));

    // Ears with branching auricular vasculature, tragus, antitragus & external auditory meatus
    const isPaleEar = strain.earInnerTransmission > 0.34;
    const earOuterMat = fleshMat.clone();
    earOuterMat.color.set(strain.earOuterColor).lerp(new THREE.Color(skinColor), strain.earSkinBlend);
    earOuterMat.map = lib.earAlbedoMap;
    earOuterMat.roughnessMap = lib.earRoughnessMap;
    earOuterMat.normalMap = lib.earNormalMap;
    earOuterMat.normalScale = new THREE.Vector2(0.18, 0.16);
    earOuterMat.roughness = Math.min(0.88, strain.earOuterRoughness + 0.08);
    earOuterMat.side = THREE.DoubleSide;
    this.annolidShaders.applySSSShader(earOuterMat, {
      scatterColor: isPaleEar ? [0.98, 0.44, 0.40] : [0.68, 0.30, 0.28],
      thickness: isPaleEar ? 0.52 : 0.30,
      distortion: 0.28,
      wrap: 0.50,
      backlight: isPaleEar ? 0.75 : 0.44,
    });
    const earInnerMat = fleshMat.clone();
    earInnerMat.color.set(strain.earInnerColor).lerp(new THREE.Color(skinColor), strain.earInnerSkinBlend);
    earInnerMat.map = lib.earAlbedoMap;
    earInnerMat.roughnessMap = lib.earRoughnessMap;
    earInnerMat.normalMap = lib.earNormalMap;
    earInnerMat.normalScale = new THREE.Vector2(0.20, 0.18);
    earInnerMat.roughness = 0.84;
    earInnerMat.side = THREE.DoubleSide;
    this.annolidShaders.applySSSShader(earInnerMat, {
      scatterColor: isPaleEar ? [1.0, 0.42, 0.38] : [0.74, 0.32, 0.30],
      thickness: isPaleEar ? 0.56 : 0.36,
      distortion: 0.30,
      wrap: 0.52,
      backlight: isPaleEar ? 0.84 : 0.52,
    });

    this.earL = lib.buildMouseEar({
      sideSign: 1,
      eSize: 0.76,
      strain,
      skinColor,
      furColor,
      density: density * 0.65,
      outerMat: earOuterMat,
      innerMat: earInnerMat,
      asymmetryTilt: 0.02,
      asymmetryYaw: 0.02,
      heightOffset: 0.0,
      useGaussianPelage: false,
    });
    this.earL.userData.annolidBodyPart = 'left_ear';
    this.earR = lib.buildMouseEar({
      sideSign: -1,
      eSize: 0.76,
      strain,
      skinColor,
      furColor,
      density: density * 0.65,
      outerMat: earOuterMat,
      innerMat: earInnerMat,
      asymmetryTilt: -0.02,
      asymmetryYaw: -0.02,
      heightOffset: 0.0,
      useGaussianPelage: false,
    });
    this.earR.userData.annolidBodyPart = 'right_ear';
    this.earBaseRotL = this.earL.rotation.clone();
    this.earBaseRotR = this.earR.rotation.clone();
    head.add(this.earL, this.earR);

    this.leftEye = lib.createEye(1, 0, strain, furColor, skinColor, density * 0.65);
    this.rightEye = lib.createEye(-1, 0, strain, furColor, skinColor, density * 0.65);
    head.add(this.leftEye.group, this.rightEye.group);

    // 4. Articulated Forelimbs (Manus: 4 digits + flat Pollex nail + 5 palmar pads + carpal vibrissae)
    //    & Hindlimbs (Pes: 5 digits + 6 plantar pads + Calcaneus)
    this.armL = lib.createForelimbChain(surfaceMat, fleshMat, strain, density * 0.55, furColor, 'L', 1.04, 1.05);
    this.armR = lib.createForelimbChain(surfaceMat, fleshMat, strain, density * 0.55, furColor, 'R', 1.04, 1.05);
    this.hindL = lib.createHindlimbChain(surfaceMat, fleshMat, strain, density * 0.55, furColor, 'L', 1.04, 1.05);
    this.hindR = lib.createHindlimbChain(surfaceMat, fleshMat, strain, density * 0.55, furColor, 'R', 1.04, 1.05);
    this.armL.userData.annolidBodyPart = 'left_forelimb';
    this.armR.userData.annolidBodyPart = 'right_forelimb';
    this.hindL.userData.annolidBodyPart = 'left_hindlimb';
    this.hindR.userData.annolidBodyPart = 'right_hindlimb';
    rig.add(this.armL, this.armR, this.hindL, this.hindR);

    // 5. Seamless Annular Scaled Tail with Subdermal Lateral Caudal Veins & Ventral Artery
    const tailGeo = createScaledTailTube(THREE, 24, 14);
    const tailMat = fleshMat.clone();
    tailMat.color.set(strain.tailColor);
    tailMat.map = lib.tailAlbedoMap;
    tailMat.roughnessMap = lib.tailRoughnessMap;
    tailMat.normalMap = lib.tailNormalMap;
    tailMat.normalScale = new THREE.Vector2(0.42, 0.42);
    tailMat.roughness = 0.68;
    tailMat.clearcoat = 0.14;
    tailMat.clearcoatRoughness = 0.36;
    this.annolidShaders.applySSSShader(tailMat, {
      scatterColor: strain.isAlbinoEye ? [0.96, 0.38, 0.36] : [0.68, 0.28, 0.24],
      thickness: strain.isAlbinoEye ? 0.56 : 0.30,
      distortion: 0.25,
      wrap: 0.46,
      backlight: strain.isAlbinoEye ? 0.68 : 0.35,
    });
    this.tailMesh = new THREE.Mesh(tailGeo, tailMat);
    this.tailMesh.name = 'tail';
    this.tailMesh.userData.annolidBodyPart = 'tail';
    this.tailMesh.castShadow = true;
    this.tailMesh.receiveShadow = true;
    this.tailGroup.add(this.tailMesh);

    // Sacral tail-root fur collar blending rump cleanly into tail shaft
    const tailBaseFur = lib.createTailBaseFur(furColor, density * 0.65);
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

    // Position & orient root in Three.js Y-up decimeters
    const [wx, wy, wz] = mjToThree(rawPos, s);
    const mjRoll = Number(euler[0] || 0);
    const mjPitch = Number(euler[1] || 0);
    const mjYaw = Number(euler[2] || 0);

    const dt = clamp(timeSec - this.lastTimeSec, 0, 0.12);
    const yawDelta = dt > 1e-4 ? wrapAngle(mjYaw - this.lastYaw) : 0;
    const yawRate = dt > 1e-4 ? clamp(yawDelta / dt, -5.0, 5.0) : 0;
    this.lastTimeSec = timeSec;
    this.lastYaw = mjYaw;

    // Seat root at floor/deck plane; preserve vertical lift above nominal pelvis height (0.242 dm)
    const nominalPelvisY = deckY + 0.242 * (s / 10.0);
    const extraLift = clamp(wy - nominalPelvisY, -0.04, 0.45);
    this.root.position.set(wx, deckY + Math.max(0, extraLift * 0.55), wz);
    this.root.rotation.set(0, mjYaw + Math.PI * 0.5, 0);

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
    if (isGroom) this.groomElapsed += Math.max(dt, 0.02);
    else this.groomElapsed = 0;

    // Gait phase advances monotonically with real MuJoCo horizontal speed
    const strideHz = speed > 0.015 ? clamp(1.9 + speed * 14.0, 1.8, 5.8) : 0.0;
    this.gaitPhase += Math.max(dt, 0.02) * strideHz * Math.PI * 2.0;
    const gaitAmp = clamp(speed / 0.16, 0.0, 1.0) * (1.0 - Math.max(this.rearSmooth, this.groomSmooth));

    // Breathing + locomotion vertical bounce + rearing/grooming torso pitch
    const breathFreq = speed > 0.04 ? 19.0 : 12.0;
    const breath = Math.sin(timeSec * breathFreq) * (speed > 0.04 ? 0.016 : 0.012);
    this.bodyMesh.scale.set(1.0 + breath * 1.15, 1.0 + breath * 0.7, 1.0);

    const gaitBounce = Math.abs(Math.sin(this.gaitPhase)) * 0.032 * gaitAmp;
    const rearPitch = -0.74 * this.rearSmooth - 0.56 * this.groomSmooth;
    const basePitch = clamp(mjPitch * 0.55, -0.35, 0.35) * (1.0 - Math.max(this.rearSmooth, this.groomSmooth));
    this.rig.rotation.x = basePitch + rearPitch;
    this.rig.rotation.z = clamp(mjRoll * 0.35, -0.22, 0.22);
    this.rig.position.y = this.rigBaseY
      + (gaitBounce + this.rearSmooth * 0.72 + this.groomSmooth * 0.44) * this.modelScale;
    this.rig.position.z = this.rigBaseZ - (this.rearSmooth * 0.42 + this.groomSmooth * 0.34) * this.modelScale;

    // Spinal lateral flexion from yaw velocity + slight rhythmic stride wave
    const targetBend = clamp(yawRate * 0.16 + Math.sin(this.gaitPhase) * 0.06 * gaitAmp, -0.52, 0.52);
    this.spineBendSmooth += (targetBend - this.spineBendSmooth) * blend;
    const spineArch = this.groomSmooth * 0.14 - this.rearSmooth * 0.04 + Math.sin(this.gaitPhase * 2.0) * 0.022 * gaitAmp;
    const stretchVal = 0.06 * gaitAmp * Math.cos(this.gaitPhase * 2.0) - this.groomSmooth * 0.12;
    for (const mat of this.spinalMaterials) {
      this.annolidShaders.updateUniforms(mat, {
        uSpineBend: this.spineBendSmooth,
        uSpineArch: spineArch,
        uAxialStretch: stretchVal,
      });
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
        const relYaw = wrapAngle(noseYawThree - (mjYaw + Math.PI * 0.5));
        headYaw = clamp(relYaw * 0.85, -0.78, 0.78);
        const relPitch = -Math.atan2(dy, horiz);
        headPitch = clamp(relPitch * 0.75, -0.45, 0.65);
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

    this.headGroup.rotation.set(headPitch, headYaw, headRoll);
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

    // Prefer full 8-link MuJoCo tail body_poses when exported, else tail_mid + tail_tip keypoints
    let usedTailLinks = false;
    for (let ti = 1; ti <= 8; ti++) {
      const key = `tail_${ti}`;
      const bp = bPoses[key];
      if (bp && Array.isArray(bp.position)) {
        const [tx, ty, tz] = mjToThree(bp.position, s);
        tailControls.push(new THREE.Vector3(tx, Math.max(deckY + 0.025, ty), tz));
        usedTailLinks = true;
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

    if (partName === 'snout' && this.snoutTip) {
      this.snoutTip.getWorldPosition(outTarget);
      outOffset.set((fx * 0.42 - lx * 0.22) * s, 0.06 * s, (fz * 0.42 - lz * 0.22) * s);
      return true;
    }
    if (partName === 'ear' && this.earR) {
      this.earR.getWorldPosition(outTarget);
      outOffset.set((fx * 0.24 - lx * 0.42) * s, 0.12 * s, (fz * 0.24 - lz * 0.42) * s);
      return true;
    }
    if (partName === 'paws' && this.armR?._paw) {
      this.armR._paw.getWorldPosition(outTarget);
      outOffset.set((fx * 0.32 - lx * 0.46) * s, 0.18 * s, (fz * 0.32 - lz * 0.46) * s);
      return true;
    }
    if (partName === 'tail') {
      outTarget.copy(this._tailCurvePts[Math.floor(this._tailCurvePts.length * 0.45)]);
      outOffset.set((-lx * 0.42 + fx * 0.08) * s, 0.22 * s, (-lz * 0.42 + fz * 0.08) * s);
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
  }
}

/**
 * Build the physically matched 3D behavioral arena apparatus for any of the 6
 * MuJoCo rodent tasks (dimensions synced 1:1 with `mouse_mujoco_tasks.py`).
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

  // Studio matte anti-glare lab floor (reuses procedural PVC textures from two_mice_model.js)
  const floorSize = task === 'elevated_plus_maze' ? 10.0 * (s / 10.0) : 7.4 * (s / 10.0);
  const floorMat = new THREE.MeshStandardMaterial({
    map: modelLib.labFloorAlbedoMap,
    roughnessMap: modelLib.labFloorRoughnessMap,
    normalMap: modelLib.labFloorNormalMap,
    normalScale: new THREE.Vector2(0.14, 0.14),
    roughness: 0.88,
    metalness: 0.02,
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
    updateForTime(timeSec) {
      for (const p of dynamicPellets) {
        const eaten = Number.isFinite(p.collectedAtSec) && timeSec >= p.collectedAtSec;
        p.sphere.visible = !eaten;
        if (p.ring?.material) {
          p.ring.material.opacity = eaten ? 0.14 : 0.48;
        }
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
  } = {}) {
    this.THREE = THREE;
    this.worldScale = Number(worldScale) || 10.0;
    this.task = String(task || (arena && arena.task) || 'open_field').toLowerCase();
    this.strain = normalizeStrainKey(strain);
    this.partnerStrain = normalizeStrainKey(partnerStrain);
    this.sex = normalizeSexKey(sex);

    this.sceneGroup = new THREE.Group();
    this.sceneGroup.name = 'mouse_mujoco_digital_twin_scene';

    const rng = createSeededRandom(20261214);
    this.annolidShaders = new AnnolidShaders(THREE);
    this.modelLib = createMouseModel(THREE, this.annolidShaders, rng);

    // Balanced daylight wildlife studio lighting + soft shadow key + upward ventral glass-rig light
    this.hemiLight = new THREE.HemisphereLight(0xfff8ee, 0x767c84, 0.68);
    this.sceneGroup.add(this.hemiLight);
    this.studioKeyLight = new THREE.DirectionalLight(0xfffaf0, 0.92);
    this.studioKeyLight.position.set(2.2, 5.4, 2.6);
    this.studioKeyLight.castShadow = true;
    this.studioKeyLight.shadow.mapSize.set(2048, 2048);
    this.studioKeyLight.shadow.radius = 2.5;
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
    this.ventralLight = new THREE.DirectionalLight(0xfffaf2, 1.55);
    this.ventralLight.position.set(0.2, -5.0, 0.2);
    this.ventralLight.visible = false;
    this.sceneGroup.add(this.ventralLight);

    const arenaSpec = Object.assign({ task: this.task }, arena || {});
    this.arena = buildMouseTaskArena(THREE, this.modelLib, arenaSpec, this.worldScale);
    this.sceneGroup.add(this.arena.group);

    this.actors = new Map();
    this.actorList = [];
    const primary = new LiveMouseActor(THREE, this.modelLib, this.annolidShaders, {
      agentName: isDyad ? 'resident' : 'mouse',
      strainKey: this.strain,
      sex: this.sex,
      worldScale: this.worldScale,
      furDensity: isDyad ? 0.56 : 0.72,
    });
    this.actors.set(primary.agentName, primary);
    this.actorList.push(primary);
    this.primaryActor = primary;
    this.root = primary.root;
    this.sceneGroup.add(primary.sceneGroup);

    if (isDyad || this.task === 'social_dyad') {
      const partner = new LiveMouseActor(THREE, this.modelLib, this.annolidShaders, {
        agentName: 'intruder',
        strainKey: this.partnerStrain,
        sex: this.sex,
        worldScale: this.worldScale,
        furDensity: 0.56,
      });
      this.actors.set('intruder', partner);
      this.actorList.push(partner);
      this.sceneGroup.add(partner.sceneGroup);
    }

    this.ventralMode = false;
    this.cameraPreset = 'follow';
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
        existing.setStrain(strainKey);
      }
      return existing;
    }
    const actor = new LiveMouseActor(this.THREE, this.modelLib, this.annolidShaders, {
      agentName: name,
      strainKey: strainKey || this.partnerStrain,
      sex: this.sex,
      worldScale: this.worldScale,
      furDensity: 0.56,
    });
    this.actors.set(name, actor);
    this.actorList.push(actor);
    this.sceneGroup.add(actor.sceneGroup);
    return actor;
  }

  setStrain(strainKey) {
    this.strain = normalizeStrainKey(strainKey);
    this.primaryActor.setStrain(this.strain);
  }

  setSex(sex) {
    this.sex = normalizeSexKey(sex);
    for (const actor of this.actors.values()) {
      actor.setSex(this.sex);
    }
  }

  setVentralGlassMode(enabled) {
    this.ventralMode = Boolean(enabled);
    this.arena.setVentralGlassMode(this.ventralMode);
    this.ventralLight.visible = this.ventralMode;
  }

  applyRolloutFrame(frame) {
    if (!frame || typeof frame !== 'object') return;
    const timeSec = Number(frame.timestamp_sec ?? frame.time_sec ?? 0);
    const deckY = this.arena.deckY || 0;
    this.arena.updateForTime(timeSec);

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

    if (['snout', 'ear', 'paws', 'tail', 'ventral'].includes(this.cameraPreset)) {
      if (this.primaryActor.getMacroTarget(this.cameraPreset, target, offset)) {
        controls.target.copy(target);
        camera.position.copy(target).add(offset);
        camera.near = 0.005;
        camera.far = 160;
        camera.updateProjectionMatrix();
        controls.update();
        return;
      }
    }

    if (this.cameraPreset === 'top') {
      const h = this.task === 'elevated_plus_maze' ? 6.6 : 5.8;
      controls.target.set(0, deckY, 0);
      camera.position.set(0, deckY + h, 0.02);
    } else if (this.cameraPreset === 'arena') {
      if (this.task === 'elevated_plus_maze') {
        // High 3/4 view over open arm & central pedestal with clear sightlines across all 4 arms
        controls.target.set(0, deckY + 0.15, -0.25);
        camera.position.set(-2.75, deckY + 3.35, -3.15);
      } else if (this.task === 't_maze') {
        // View from the clear-acrylic (-X, +Z) side so stem, VTE junction & baited arm are unobstructed
        controls.target.set(-0.15, 0.22, 0.65);
        camera.position.set(-2.85, 3.25, 3.35);
      } else {
        controls.target.set(0, deckY + 0.25, 0);
        camera.position.set(3.2, deckY + 2.8, 3.6);
      }
    } else {
      // 'follow' — intimate 3/4 tracking shot of the acting mouse digital twin
      controls.target.set(pos.x, pos.y + 0.22, pos.z);
      camera.position.set(pos.x + 1.35, pos.y + 0.92, pos.z + 1.45);
    }
    camera.near = 0.01;
    camera.far = 180;
    camera.updateProjectionMatrix();
    controls.update();
  }

  dispose() {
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
