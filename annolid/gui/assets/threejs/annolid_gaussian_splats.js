/**
 * AnnolidGaussianSplats — Lightweight, Offline-First 3D Gaussian Splatting Engine for Three.js
 *
 * Inspired by Gaussian-Splat-Lite (WebGL2/WebGPU 3DGS renderer for Three.js):
 *   1. Exact EWA 3D->2D anisotropic covariance projection in the vertex shader
 *      (Sigma_view = M * diag(s^2) * M^T -> Sigma_2D = J * Sigma_view * J^T + 0.25*I)
 *      with GPU frustum & sub-pixel culling and zero per-fragment matrix inversions.
 *   2. Stochastic Depth Rendering mode (`stochastic: true`, sort-free):
 *      spatio-temporal Interleaved Gradient Noise coverage with hardware depthTest +
 *      depthWrite enabled for zero-CPU-sort animation and exact depth interoperability
 *      with standard Three.js PBR meshes, shadows, and acrylic walls.
 *   3. Sorted Alpha-Blended mode (`stochastic: false`) backed by a zero-GC 16-bit
 *      counting/radix depth sorter for static or captured 3DGS `.ply` scenes.
 *   4. Camera-Driven Continuous LOD & Global Splat Budget Manager
 *      (`AnnolidGaussianSplatManager`) with deterministic stratified splat ordering
 *      and smooth per-splat opacity crossfading (zero LOD popping).
 *   5. Procedural GPU Shader Modifiers:
 *      - `pelage`: GPU spinal flexure (SPINE_DEFORM_GLSL), Marschner-inspired R+TRT
 *        anisotropic fur sheen, velvet Fresnel backlight, breathing & velocity ripple,
 *        piloerection, and contact AO.
 *      - `arena_bedding`: 6-subject live mouse-wake displacement for volumetric
 *        shredded cotton nestlets, sawdust tufts, and foam droplets.
 *      - `atmosphere`: gentle studio softbox light-cone dust convection.
 *      - `raw3dgs`: authentic 3DGS `.ply` ellipsoid rendering (SH DC + exp scale + quat).
 *
 * 100% offline-first (zero external CDN imports), works in WebGL2 & Node tests.
 *
 * @version 1.0.0
 * @license MIT
 */

import { SPINE_DEFORM_GLSL } from './annolid_shaders.js';

const SH_C0 = 0.28209479177387814;

/**
 * Van der Corput radical inverse (base 2) for deterministic stratified LOD ordering.
 * Any prefix [0 .. activeCount) of a Van-der-Corput-ordered splat array covers the
 * entire 3D surface uniformly, enabling smooth pop-free continuous LOD scaling.
 */
export function radicalInverseBase2(index) {
  let n = index >>> 0;
  let result = 0;
  let factor = 0.5;
  while (n > 0) {
    if (n & 1) result += factor;
    n >>>= 1;
    factor *= 0.5;
  }
  return result;
}

/**
 * Deterministic stratified rank in [0, 1) for index i out of total count.
 * Guarantees uniform spatial coverage for arbitrary prefix cuts.
 */
export function computeStratifiedLodOrder(index, totalCount) {
  if (totalCount <= 1) return 0;
  // Combine Van der Corput bit-reversal with golden-ratio Weyl sequence modulo 1
  const vdc = radicalInverseBase2(index + 1);
  const weyl = ((index + 1) * 0.6180339887498949) % 1.0;
  return (vdc * 0.75 + weyl * 0.25) % 1.0;
}

/**
 * Zero-GC 16-bit counting/radix depth sorter for alpha-blended 3D Gaussian Splats.
 * Re-sorts only when camera direction or position changes beyond thresholds.
 */
export class GaussianSplatDepthSorter {
  constructor(capacity = 0) {
    this.capacity = 0;
    this.depths = new Float32Array(0);
    this.keys = new Uint16Array(0);
    this.counts = new Uint32Array(65536);
    this.sortedIndices = new Uint32Array(0);
    this._lastCamPos = [Infinity, Infinity, Infinity];
    this._lastCamFwd = [0, 0, 0];
    this._lastCount = -1;
    if (capacity > 0) this.ensureCapacity(capacity);
  }

  ensureCapacity(count) {
    if (count <= this.capacity) return;
    this.capacity = count;
    this.depths = new Float32Array(count);
    this.keys = new Uint16Array(count);
    this.sortedIndices = new Uint32Array(count);
    for (let i = 0; i < count; i++) {
      this.sortedIndices[i] = i;
    }
  }

  invalidate() {
    this._lastCamPos[0] = Infinity;
    this._lastCamPos[1] = Infinity;
    this._lastCamPos[2] = Infinity;
    this._lastCamFwd[0] = 0;
    this._lastCamFwd[1] = 0;
    this._lastCamFwd[2] = 0;
    this._lastCount = -1;
  }

  needsSort(camX, camY, camZ, fwdX, fwdY, fwdZ, count, posEps = 0.04, dotThresh = 0.9992) {
    if (count !== this._lastCount) return true;
    const dx = camX - this._lastCamPos[0];
    const dy = camY - this._lastCamPos[1];
    const dz = camZ - this._lastCamPos[2];
    if (dx * dx + dy * dy + dz * dz > posEps * posEps) return true;
    const dot = fwdX * this._lastCamFwd[0] + fwdY * this._lastCamFwd[1] + fwdZ * this._lastCamFwd[2];
    return dot < dotThresh;
  }

  /**
   * Sort splat indices back-to-front (farther along camera forward first) or
   * front-to-back (`frontToBack: true`). Returns the reusable `sortedIndices` view.
   */
  sort(positions, count, camX, camY, camZ, fwdX, fwdY, fwdZ, frontToBack = false) {
    if (count <= 0) return this.sortedIndices.subarray(0, 0);
    this.ensureCapacity(count);

    const depths = this.depths;
    const keys = this.keys;
    const counts = this.counts;
    const out = this.sortedIndices;

    let minD = Infinity;
    let maxD = -Infinity;
    for (let i = 0; i < count; i++) {
      const o = i * 3;
      const d = (positions[o] - camX) * fwdX
        + (positions[o + 1] - camY) * fwdY
        + (positions[o + 2] - camZ) * fwdZ;
      depths[i] = d;
      if (d < minD) minD = d;
      if (d > maxD) maxD = d;
    }

    const span = maxD - minD;
    if (!(span > 1e-7)) {
      for (let i = 0; i < count; i++) out[i] = i;
    } else {
      const invSpan = 65535.0 / span;
      counts.fill(0);
      for (let i = 0; i < count; i++) {
        let bucket = Math.floor((depths[i] - minD) * invSpan);
        if (bucket < 0) bucket = 0;
        else if (bucket > 65535) bucket = 65535;
        if (!frontToBack) bucket = 65535 - bucket;
        keys[i] = bucket;
        counts[bucket]++;
      }
      let accum = 0;
      for (let b = 0; b < 65536; b++) {
        const c = counts[b];
        counts[b] = accum;
        accum += c;
      }
      for (let i = 0; i < count; i++) {
        const b = keys[i];
        out[counts[b]++] = i;
      }
    }

    this._lastCamPos[0] = camX;
    this._lastCamPos[1] = camY;
    this._lastCamPos[2] = camZ;
    this._lastCamFwd[0] = fwdX;
    this._lastCamFwd[1] = fwdY;
    this._lastCamFwd[2] = fwdZ;
    this._lastCount = count;
    return out.subarray(0, count);
  }
}

// ─────────────────────────────────────────────────────────────
// GLSL SHADER BUILDERS (EWA 3DGS + Stochastic Depth + Modifiers)
// ─────────────────────────────────────────────────────────────

function buildGaussianSplatVertexShader({
  modifier = 'pelage',
  enableSpineFlex = false,
  sigmaRadius = 2.6,
} = {}) {
  const sigmaStr = Number(sigmaRadius).toFixed(2);
  const usePelage = modifier === 'pelage';
  const useBedding = modifier === 'arena_bedding';
  const useAtmo = modifier === 'atmosphere';

  return /* glsl */ `
    precision highp float;

    attribute vec3 aSplatPos;
    attribute vec3 aSplatAxisU;
    attribute vec3 aSplatAxisV;
    attribute vec3 aSplatScale;
    attribute vec4 aSplatColor;
    attribute vec4 aSplatMeta;

    uniform vec2  uViewport;
    uniform float uScaleMul;
    uniform float uMaxSplatPx;
    uniform float uMinSplatPx;
    uniform float uTime;
    uniform float uLodFadeStart;
    uniform float uLodFadeEnd;
    uniform float uOpacityScale;
    uniform float uDebugMode;

    ${usePelage ? /* glsl */ `
    uniform float uBreathPulse;
    uniform float uVelRipple;
    uniform float uPiloerection;
    uniform float uFurLengthScale;
    ` : ''}

    ${useBedding ? /* glsl */ `
    uniform vec4  uMousePositions[6];
    uniform vec3  uMouseVelocities[6];
    uniform int   uMouseCount;
    uniform float uWakeStrength;
    uniform float uWakeAlphaMask;
    ` : ''}

    ${useAtmo ? /* glsl */ `
    uniform vec3  uAtmoBounds;
    uniform float uAtmoDriftSpeed;
    ` : ''}

    ${enableSpineFlex ? SPINE_DEFORM_GLSL : ''}

    varying vec2  vSplatCoord;
    varying vec4  vColor;
    varying vec4  vMeta;
    varying float vLodAlpha;
    varying float vAnisotropy;
    varying vec3  vWorldNormal;
    varying vec3  vWorldFlow;
    varying vec3  vWorldPos;
    varying float vViewDepth;
    #ifdef USE_FOG
      varying float vFogDepth;
    #endif

    void main() {
      // Smooth continuous LOD crossfade (Gaussian-Splat-Lite inspired zero-pop LOD)
      float lodRank = aSplatMeta.x;
      float lodSpan = max(1e-4, uLodFadeEnd - uLodFadeStart);
      float lodAlpha = 1.0 - smoothstep(uLodFadeStart, uLodFadeStart + lodSpan, lodRank);
      if (lodAlpha <= 0.015 || aSplatColor.a * uOpacityScale <= 0.01) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }

      vec3 localPos = aSplatPos;
      vec3 axisU = aSplatAxisU;
      vec3 axisV = aSplatAxisV;
      vec3 scl = aSplatScale * uScaleMul;

      ${usePelage ? /* glsl */ `
      {
        float phase = aSplatMeta.z * 6.2831853;
        float layerW = aSplatMeta.w;
        // Scale major fiber axis cleanly with furLength control
        scl.x *= max(0.35, uFurLengthScale);
        // Piloerection tilts pelage tufts gently outward and fluffs cross-section
        float pilo = clamp(uPiloerection, 0.0, 1.0);
        if (pilo > 0.001) {
          axisU = normalize(axisU + axisV * (pilo * (0.28 + 0.24 * layerW)));
          axisV = normalize(axisV - axisU * dot(axisV, axisU));
          scl.y *= 1.0 + pilo * 0.42;
          scl.z *= 1.0 + pilo * 0.34;
          localPos += axisV * (pilo * 0.018 * (0.4 + layerW));
        }
        // Subtle thorax breathing expansion + velocity-reactive pelage micro-ripple
        float breathLift = uBreathPulse * 0.010 * (0.35 + 0.65 * layerW);
        float rippleWave = sin(uTime * 11.5 - localPos.z * 4.2 + phase) * uVelRipple;
        localPos += axisV * (breathLift + rippleWave * 0.007 * layerW);
        if (abs(uVelRipple) > 1e-4) {
          axisU = normalize(axisU + axisV * (rippleWave * 0.08 * layerW));
          axisV = normalize(axisV - axisU * dot(axisV, axisU));
        }
      }
      ` : ''}

      ${enableSpineFlex ? /* glsl */ `
      {
        vec3 baseLocalPos = localPos;
        float spinePsi = 0.0;
        localPos = annolidDeformSpinePos(baseLocalPos, spinePsi);
        axisV = annolidTransformSpineNormal(axisV, baseLocalPos, spinePsi);
        float cPsi = cos(spinePsi);
        float sPsi = sin(spinePsi);
        axisU = vec3(
          axisU.x * cPsi + axisU.z * sPsi,
          axisU.y,
          -axisU.x * sPsi + axisU.z * cPsi
        );
        axisU = axisU * inversesqrt(max(dot(axisU, axisU), 1e-8));
        // Re-orthogonalize V against U after non-uniform spinal stretch
        vec3 vOrtho = axisV - axisU * dot(axisV, axisU);
        float vLenSq = dot(vOrtho, vOrtho);
        axisV = vLenSq > 1e-6 ? vOrtho * inversesqrt(vLenSq) : axisV;
      }
      ` : ''}

      ${useBedding ? /* glsl */ `
      {
        // Live 6-subject mouse wake displacement for cotton nestlet, bedding & water foam splats
        vec3 worldBase = (modelMatrix * vec4(localPos, 1.0)).xyz;
        vec3 disp = vec3(0.0);
        float maxWakeProximity = 0.0;
        float wakeMul = clamp(uWakeStrength, 0.0, 2.0);
        if (wakeMul > 0.001 || uWakeAlphaMask > 0.5) {
          for (int i = 0; i < 6; i++) {
            if (i >= uMouseCount) break;
            vec4 mp = uMousePositions[i];
            vec2 delta = worldBase.xz - mp.xz;
            float distSq = dot(delta, delta);
            float influenceR = max(0.8, mp.w + (uWakeAlphaMask > 0.5 ? 2.6 : 1.15));
            if (distSq < influenceR * influenceR) {
              float dist = sqrt(max(distSq, 1e-5));
              float t = 1.0 - dist / influenceR;
              maxWakeProximity = max(maxWakeProximity, smoothstep(0.0, 0.85, t));
              if (wakeMul > 0.001) {
                float push = t * t * wakeMul;
                vec2 dir = delta / dist;
                vec3 mv = uMouseVelocities[i];
                float speedBoost = 1.0 + clamp(mv.y * 0.16, 0.0, 1.25);
                disp.xz += dir * (push * 0.42 * speedBoost) + mv.xz * (push * 0.035);
                disp.y += uWakeAlphaMask > 0.5
                  ? (push * 0.06 * speedBoost)
                  : (-push * 0.045);
                float flutter = sin(uTime * 14.0 + aSplatMeta.z * 25.0) * push * 0.035 * clamp(mv.y * 0.25, 0.0, 1.0);
                disp.y += abs(flutter);
              }
            }
          }
          localPos += disp;
        }
        if (uWakeAlphaMask > 0.5) {
          lodAlpha *= maxWakeProximity;
          if (lodAlpha <= 0.02) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
          }
        }
      }
      ` : ''}

      ${useAtmo ? /* glsl */ `
      {
        float ph = aSplatMeta.z * 6.2831853;
        float t = uTime * max(0.05, uAtmoDriftSpeed);
        localPos.x += sin(t * 0.65 + ph) * 0.55 + cos(t * 0.28 + ph * 1.7) * 0.28;
        localPos.y += sin(t * 0.42 + ph * 2.1) * 0.24;
        localPos.z += cos(t * 0.58 + ph * 1.3) * 0.55;
      }
      ` : ''}

      // Orthonormal local basis (axisW reconstructed via cross product)
      vec3 axisW = cross(axisU, axisV);
      float wLenSq = dot(axisW, axisW);
      if (wLenSq < 1e-6) {
        vec3 fb = abs(axisU.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
        axisW = normalize(cross(axisU, fb));
      } else {
        axisW *= inversesqrt(wLenSq);
      }

      // World position & world lighting basis
      vec4 worldPos4 = modelMatrix * vec4(localPos, 1.0);
      vWorldPos = worldPos4.xyz;
      mat3 m3 = mat3(modelMatrix);
      vec3 mScaleSq = max(vec3(
        dot(m3[0], m3[0]),
        dot(m3[1], m3[1]),
        dot(m3[2], m3[2])
      ), vec3(1e-6));
      vWorldNormal = m3 * (axisV / mScaleSq);
      vWorldFlow   = m3 * axisU;

      // View-space center & early near-plane cull
      vec4 viewPos = viewMatrix * worldPos4;
      if (viewPos.z > -0.025) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }
      vViewDepth = -viewPos.z;
      #ifdef USE_FOG
        vFogDepth = vViewDepth;
      #endif

      vec4 clipPos = projectionMatrix * viewPos;
      vec3 ndc = clipPos.xyz / max(clipPos.w, 1e-6);
      // Generous frustum guard band so wide grazing splats never pop at viewport edges
      if (abs(ndc.x) > 1.32 || abs(ndc.y) > 1.32 || ndc.z < -1.05 || ndc.z > 1.05) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }

      // Transform scaled 3D Gaussian basis directly into view space (handles non-uniform scale!)
      mat3 mv3 = mat3(modelViewMatrix);
      vec3 mu = mv3 * (axisU * scl.x);
      vec3 mv = mv3 * (axisV * scl.y);
      vec3 mw = mv3 * (axisW * scl.z);

      // Symmetric 3x3 view-space covariance: Sigma = mu*mu^T + mv*mv^T + mw*mw^T
      float c00 = mu.x * mu.x + mv.x * mv.x + mw.x * mw.x;
      float c01 = mu.x * mu.y + mv.x * mv.y + mw.x * mw.y;
      float c02 = mu.x * mu.z + mv.x * mv.z + mw.x * mw.z;
      float c11 = mu.y * mu.y + mv.y * mv.y + mw.y * mw.y;
      float c12 = mu.y * mu.z + mv.y * mv.z + mw.y * mw.z;
      float c22 = mu.z * mu.z + mv.z * mv.z + mw.z * mw.z;

      // Perspective projection Jacobian J (in screen pixel units) with frustum clamp
      vec2 safeViewport = max(uViewport, vec2(1.0));
      float fx = projectionMatrix[0][0] * 0.5 * safeViewport.x;
      float fy = projectionMatrix[1][1] * 0.5 * safeViewport.y;
      float invZ = 1.0 / max(-viewPos.z, 0.025);
      float tanX = 1.35 / max(abs(projectionMatrix[0][0]), 1e-4);
      float tanY = 1.35 / max(abs(projectionMatrix[1][1]), 1e-4);
      float tx = clamp(viewPos.x * invZ, -tanX, tanX);
      float ty = clamp(viewPos.y * invZ, -tanY, tanY);

      vec3 j0 = vec3(fx * invZ, 0.0, fx * tx * invZ);
      vec3 j1 = vec3(0.0, fy * invZ, fy * ty * invZ);

      // Multiply Sigma_2D = J * Sigma_view * J^T + 0.25 * I (EWA anti-aliasing kernel)
      vec3 sj0 = vec3(
        c00 * j0.x + c01 * j0.y + c02 * j0.z,
        c01 * j0.x + c11 * j0.y + c12 * j0.z,
        c02 * j0.x + c12 * j0.y + c22 * j0.z
      );
      vec3 sj1 = vec3(
        c00 * j1.x + c01 * j1.y + c02 * j1.z,
        c01 * j1.x + c11 * j1.y + c12 * j1.z,
        c02 * j1.x + c12 * j1.y + c22 * j1.z
      );

      float a = dot(j0, sj0) + 0.26;
      float b = dot(j0, sj1);
      float c = dot(j1, sj1) + 0.26;

      // Exact 2x2 symmetric eigendecomposition -> screen-aligned ellipse axes
      float mid = 0.5 * (a + c);
      float halfDiff = 0.5 * (a - c);
      float disc = sqrt(max(0.0, halfDiff * halfDiff + b * b));
      float lambda1 = max(0.12, mid + disc);
      float lambda2 = max(0.12, mid - disc);

      vec2 eig1 = abs(b) > 1e-6
        ? normalize(vec2(lambda1 - c, b))
        : (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
      vec2 eig2 = vec2(-eig1.y, eig1.x);

      float r1 = min(uMaxSplatPx, ${sigmaStr} * sqrt(lambda1));
      float r2 = min(uMaxSplatPx, ${sigmaStr} * sqrt(lambda2));

      // Sub-pixel GPU cull to save fragment fillrate at distance
      if (r1 < uMinSplatPx) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }

      // Preserve projected major-axis sign alignment with hair flow for root->tip shading
      vec2 flowScreen = vec2(dot(j0, mu), dot(j1, mu));
      if (dot(flowScreen, eig1) < 0.0) {
        eig1 = -eig1;
        eig2 = -eig2;
      }

      vec2 pxOffset = position.x * eig1 * r1 + position.y * eig2 * r2;
      vec2 ndcOffset = pxOffset * (2.0 / safeViewport);
      gl_Position = vec4(clipPos.xy + ndcOffset * clipPos.w, clipPos.z, clipPos.w);

      vSplatCoord = position.xy * ${sigmaStr};
      vColor = aSplatColor;
      vMeta = aSplatMeta;
      vLodAlpha = lodAlpha;
      vAnisotropy = clamp(sqrt(lambda1 / max(lambda2, 0.05)) * 0.25, 0.0, 1.0);
    }
  `;
}

function buildGaussianSplatFragmentShader({
  modifier = 'pelage',
  sigmaRadius = 2.6,
} = {}) {
  const sigmaSqStr = (sigmaRadius * sigmaRadius).toFixed(3);
  const invSigmaStr = (1.0 / Math.max(0.5, sigmaRadius)).toFixed(4);
  const usePelage = modifier === 'pelage';
  const useBedding = modifier === 'arena_bedding';
  const useRaw3DGS = modifier === 'raw3dgs';
  const useAtmo = modifier === 'atmosphere';

  return /* glsl */ `
    precision highp float;

    uniform float uStochastic;
    uniform float uOpacityScale;
    uniform float uNoiseFrame;
    uniform float uDebugMode;

    uniform vec3  uKeyDir;
    uniform vec3  uKeyColor;
    uniform float uKeyIntensity;
    uniform vec3  uFillDir;
    uniform vec3  uFillColor;
    uniform float uFillIntensity;
    uniform vec3  uRimDir;
    uniform vec3  uRimColor;
    uniform float uRimIntensity;
    uniform vec3  uHemiSky;
    uniform vec3  uHemiGround;
    uniform float uHemiIntensity;
    uniform vec3  uAmbientColor;
    uniform float uAmbientIntensity;

    ${usePelage ? /* glsl */ `
    uniform vec3  uRootTint;
    uniform vec3  uTipTint;
    uniform float uSheenStrength;
    uniform float uAnisotropyExp;
    uniform float uAOGroundY;
    uniform float uAORadius;
    uniform float uAOIntensity;
    uniform float uBacklightSSS;
    ` : ''}

    varying vec2  vSplatCoord;
    varying vec4  vColor;
    varying vec4  vMeta;
    varying float vLodAlpha;
    varying float vAnisotropy;
    varying vec3  vWorldNormal;
    varying vec3  vWorldFlow;
    varying vec3  vWorldPos;
    varying float vViewDepth;

    #include <common>
    #include <fog_pars_fragment>

    float annolidSplatIGN(vec2 p) {
      return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
    }

    vec3 annolidHeatmap(float t) {
      vec3 c0 = vec3(0.06, 0.34, 0.86);
      vec3 c1 = vec3(0.10, 0.82, 0.68);
      vec3 c2 = vec3(0.96, 0.78, 0.18);
      vec3 c3 = vec3(0.94, 0.22, 0.44);
      if (t < 0.33) return mix(c0, c1, t * 3.0);
      if (t < 0.66) return mix(c1, c2, (t - 0.33) * 3.0);
      return mix(c2, c3, (t - 0.66) * 3.0);
    }

    void main() {
      ${usePelage ? /* glsl */ `
      // Fade fine strand contrast once the tuft spans only a few pixels.
      // Evaluate derivatives before any coverage discard.
      float resolved = 1.0 - smoothstep(0.065, 0.24, fwidth(vSplatCoord.y));
      ` : ''}
      float r2 = dot(vSplatCoord, vSplatCoord);
      if (r2 > ${sigmaSqStr}) discard;

      // Exact 2D Gaussian radial kernel with crisp core falloff (eliminates sparse tail stipple)
      float gauss = exp(-0.5 * r2);
      float shapedGauss = smoothstep(0.08, 0.88, gauss);
      float alpha = clamp(vColor.a * mix(gauss, shapedGauss, uStochastic * 0.78) * uOpacityScale * vLodAlpha, 0.0, 0.995);

      // Debug mode 1: Ellipsoid contour inspector (sharpened 1.5-sigma ellipsoid shells)
      if (uDebugMode > 0.5 && uDebugMode < 1.5) {
        if (r2 > 2.25) discard;
        float rim = smoothstep(1.35, 2.15, r2);
        vec3 n = normalize(vWorldNormal);
        float ndl = max(0.15, dot(n, normalize(uKeyDir)) * 0.5 + 0.5);
        vec3 ellipCol = mix(vColor.rgb * (0.45 + 0.85 * ndl), vec3(0.98, 0.95, 0.86), rim * 0.42);
        gl_FragColor = vec4(ellipCol, 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
        return;
      }

      // Debug mode 2: Continuous LOD & Anisotropy profiler heatmap
      if (uDebugMode >= 1.5) {
        if (r2 > 2.6) discard;
        vec3 heat = annolidHeatmap(clamp(vMeta.x * 0.55 + vAnisotropy * 0.45, 0.0, 1.0));
        gl_FragColor = vec4(heat * (0.55 + 0.45 * gauss), 1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
        return;
      }

      // Stochastic Depth Coverage (Gaussian-Splat-Lite sort-free depth-write path)
      if (uStochastic > 0.5) {
        vec2 noiseCoord = gl_FragCoord.xy + vec2(uNoiseFrame * 13.37, uNoiseFrame * 29.71);
        // A shared threshold leaves identical holes through every layer.
        // Rotate coverage by each tuft's stable seed, including during LOD changes.
        float threshold = ${usePelage || useBedding
          ? 'fract(annolidSplatIGN(noiseCoord) + vMeta.z)'
          : 'annolidSplatIGN(noiseCoord)'};
        if (alpha < threshold) discard;
      } else if (alpha < 0.012) {
        discard;
      }

      vec3 finalLinear = vColor.rgb;

      ${useRaw3DGS ? /* glsl */ `
      // Authentic 3D Gaussian Splatting radiance (already linear/pre-lit from capture)
      finalLinear = vColor.rgb;
      ` : ''}

      ${useAtmo ? /* glsl */ `
      // Soft studio softbox dust mote illuminated by key + rim backlight
      finalLinear = vColor.rgb * (uKeyColor * uKeyIntensity * 0.55 + uRimColor * uRimIntensity * 0.75 + uAmbientColor * 0.4);
      ` : ''}

      ${useBedding ? /* glsl */ `
      {
        // Physically calibrated PBR energy (1/PI Lambertian match to Three.js MeshStandardMaterial)
        vec3 n = vWorldNormal * inversesqrt(max(dot(vWorldNormal, vWorldNormal), 1e-8));
        vec3 keyD = normalize(uKeyDir);
        vec3 fillDir = normalize(uFillDir);
        vec3 rimD = normalize(uRimDir);
        vec3 viewD = normalize(cameraPosition - vWorldPos);

        float wrapKey  = clamp((dot(n, keyD) + 0.36) / 1.36, 0.0, 1.0);
        float wrapFill = clamp((dot(n, fillDir) + 0.35) / 1.35, 0.0, 1.0);
        float wrapRim  = clamp((dot(n, rimD) + 0.28) / 1.28, 0.0, 1.0);
        float hemiMix  = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);

        float coreDepth = mix(0.84, 1.04, gauss);
        float rimFuzz = pow(1.0 - abs(dot(viewD, n)), 2.4) * (0.20 + 0.80 * wrapRim);
        vec3 diffuse = uAmbientColor * uAmbientIntensity * 0.55
          + mix(uHemiGround, uHemiSky, hemiMix) * uHemiIntensity * 0.44
          + uKeyColor * uKeyIntensity * wrapKey * 0.42
          + uFillColor * uFillIntensity * wrapFill * 0.26
          + uRimColor * uRimIntensity * (wrapRim * 0.16 + rimFuzz * 0.18);

        finalLinear = vColor.rgb * diffuse * coreDepth;
      }
      ` : ''}

      ${usePelage ? /* glsl */ `
      {
        vec3 n = vWorldNormal * inversesqrt(max(dot(vWorldNormal, vWorldNormal), 1e-8));
        vec3 flow = vWorldFlow * inversesqrt(max(dot(vWorldFlow, vWorldFlow), 1e-8));
        vec3 rawT = flow - n * dot(flow, n);
        float tLenSq = dot(rawT, rawT);
        vec3 tangent = tLenSq > 1e-6 ? rawT * inversesqrt(tLenSq) : flow;

        vec3 keyD = normalize(uKeyDir);
        vec3 fillDir = normalize(uFillDir);
        vec3 rimD = normalize(uRimDir);
        vec3 viewD = normalize(cameraPosition - vWorldPos);

        // Root-to-tip melanin gradient along the projected splat fiber axis
        float tipFrac = clamp(vSplatCoord.x * ${invSigmaStr} * 0.55 + 0.5, 0.0, 1.0);
        vec3 strandAlbedo = vColor.rgb * mix(uRootTint, uTipTint, tipFrac);
        float coatLuma = dot(strandAlbedo, vec3(0.2126, 0.7152, 0.0722));
        float paleMask = smoothstep(0.16, 0.58, coatLuma);

        // Physically calibrated PBR Lambertian energy (matches MeshPhysicalMaterial 1/PI diffuse
        // so snow-white BALB/c shows rich 3D sculptural shading instead of blowing out flat!)
        float keyNdotL = dot(n, keyD);
        float wrapKey  = clamp((keyNdotL + 0.30) / 1.30, 0.0, 1.0);
        float shadowForm = mix(0.88, 1.04, smoothstep(-0.32, 0.72, keyNdotL));
        float wrapFill = clamp((dot(n, fillDir) + 0.36) / 1.36, 0.0, 1.0);
        float rimNdotL = dot(n, rimD);
        float wrapRim  = clamp((rimNdotL + 0.25) / 1.25, 0.0, 1.0);
        float hemiMix  = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);

        float rootOcclusion = mix(0.76 + 0.10 * paleMask, 1.03, tipFrac);
        vec3 lighting = (
          uAmbientColor * uAmbientIntensity * 0.84
          + mix(uHemiGround, uHemiSky, hemiMix) * uHemiIntensity * 0.76
          + uKeyColor * uKeyIntensity * wrapKey * 0.44
          + uFillColor * uFillIntensity * wrapFill * 0.44
          + uRimColor * uRimIntensity * wrapRim * 0.18
        ) * shadowForm;

        // Approximate the diffuse studio bounce received by the solid coat.
        lighting += paleMask * (uHemiSky * uHemiIntensity * 0.48
          + uAmbientColor * uAmbientIntensity * 0.55);
        // Sample irregular, slightly splayed strands across the tuft. A
        // repeating sine across each ellipse reads as bands in close-ups.
        float crossHair = vSplatCoord.y * (7.0 + 4.0 * vMeta.z - tipFrac)
          + (vMeta.z - 0.5) * vSplatCoord.x * vSplatCoord.x;
        float strand = fract((floor(crossHair) + vMeta.z) * 0.618034);
        strand = fract(strand * (strand + 7.13));
        float edge = smoothstep(0.26, 0.50, abs(fract(crossHair) - 0.5));
        float fiberTone = resolved * ((strand - 0.5) * 0.52 - 0.18 * (edge - 0.24));

        // Marschner-inspired R (cuticle) + TRT (cortex) anisotropic fur sheen
        vec3 halfKey = normalize(viewD + keyD);
        vec3 halfRim = normalize(viewD + rimD);
        vec3 t1 = normalize(tangent - n * 0.09);
        vec3 t2 = normalize(tangent + n * 0.15);
        // pow(negative, 2.0) is undefined in GLSL. Use sin² and halve
        // the lobe exponents to avoid three square roots per fragment.
        float h1 = dot(t1, halfKey);
        float h2 = dot(t2, halfKey);
        float hr = dot(t1, halfRim);

        float keyFacing = smoothstep(-0.22, 0.65, keyNdotL);
        float rimFacing = smoothstep(-0.18, 0.72, rimNdotL);
        float specExp = max(14.0, uAnisotropyExp);
        float sheenScale = uSheenStrength * (0.55 + 0.45 * vMeta.w);

        float specR   = pow(max(0.0, 1.0 - h1*h1), specExp * 0.5) * sheenScale * keyFacing;
        float specTRT = pow(max(0.0, 1.0 - h2*h2), max(4.0, specExp * 0.225)) * sheenScale * 0.50 * keyFacing;
        float specRim = pow(max(0.0, 1.0 - hr*hr), max(6.0, specExp * 0.275)) * sheenScale * 0.52 * rimFacing;

        vec3 darkCuticle = strandAlbedo * 1.9 + vec3(0.064, 0.061, 0.060);
        vec3 paleCuticle = mix(strandAlbedo, vec3(0.98, 0.96, 0.92), 0.36);
        vec3 cuticleCol  = mix(darkCuticle, paleCuticle, paleMask);

        // Velvety backlit grazing rim glow (real murine pelage halo!)
        float viewFacing = clamp(abs(dot(viewD, n)), 0.0, 1.0);
        float graze = pow(1.0 - viewFacing, 2.65);
        float litHemi = smoothstep(-0.35, 0.70, keyNdotL * 0.62 + rimNdotL * 0.38);
        vec3 velvetHalo = mix(
          strandAlbedo * 1.50 + vec3(0.012, 0.011, 0.012),
          strandAlbedo * 0.85 + vec3(0.045, 0.042, 0.038),
          paleMask
        ) * graze * (0.20 + 0.80 * litHemi) * (0.032 + uBacklightSSS * 0.10) * (0.65 + 0.55 * vMeta.w);

        // Broad cuticle reflection survives even on strongly pigmented fur.
        // Keep it tied to the incident lights so shaded flanks stay dark.
        float darkFiber = 1.0 - smoothstep(0.012, 0.09, coatLuma);
        vec3 softSheen = darkFiber * (0.019 + 0.044 * graze)
          * (uKeyColor * uKeyIntensity * wrapKey + uRimColor * uRimIntensity * wrapRim
            + uHemiIntensity * mix(uHemiGround, uHemiSky, hemiMix));

        finalLinear = strandAlbedo * lighting * rootOcclusion + softSheen
          + cuticleCol * (specR * uKeyIntensity + specRim * uRimIntensity)
          + strandAlbedo * specTRT * uKeyIntensity
          + velvetHalo * (0.65 + 0.35 * uRimIntensity);
        finalLinear *= 1.0 + fiberTone;

        // Ground-proximity contact AO matching skin meshes
        float groundDist = max(0.0, vWorldPos.y - uAOGroundY);
        float distFactor = smoothstep(0.0, max(1e-4, uAORadius), groundDist);
        float underWeight = mix(0.45, 1.0, clamp(-n.y * 0.5 + 0.5, 0.0, 1.0));
        float ao = mix(1.0 - clamp(uAOIntensity * 1.35, 0.0, 0.85) * underWeight, 1.0, pow(distFactor, 0.65));
        finalLinear *= ao;
      }
      ` : ''}

      float outAlpha = uStochastic > 0.5 ? 1.0 : alpha;
      gl_FragColor = vec4(max(finalLinear, vec3(0.0)), outAlpha);

      #include <tonemapping_fragment>
      #include <colorspace_fragment>
      #include <fog_fragment>
    }
  `;
}

/**
 * Create a lightweight reusable instanced quad geometry backed by packed 3D Gaussian
 * Splat attributes. Every splat is exactly 2 triangles (4 vertices).
 */
export function createGaussianSplatMesh(THREE, data, options = {}) {
  const count = Math.max(0, Number(data?.count) || 0);
  const modifier = options.modifier || 'pelage';
  const stochastic = options.stochastic !== false;
  const enableSpineFlex = Boolean(options.enableSpineFlex);
  const sigmaRadius = Number(options.sigmaRadius) || (modifier === 'raw3dgs' ? 2.9 : 2.55);

  const geometry = new THREE.InstancedBufferGeometry();
  // Unit billboard quad in [-1, 1]^2 (2 triangles, 4 vertices)
  const quadPositions = new Float32Array([
    -1, -1, 0,
     1, -1, 0,
     1,  1, 0,
    -1,  1, 0,
  ]);
  geometry.setAttribute('position', new THREE.BufferAttribute(quadPositions, 3));
  geometry.setIndex([0, 1, 2, 0, 2, 3]);

  const positions = data?.positions instanceof Float32Array
    ? data.positions
    : new Float32Array(count * 3);
  const axisU = data?.axisU instanceof Float32Array
    ? data.axisU
    : new Float32Array(count * 3);
  const axisV = data?.axisV instanceof Float32Array
    ? data.axisV
    : new Float32Array(count * 3);
  const scales = data?.scales instanceof Float32Array
    ? data.scales
    : new Float32Array(count * 3);
  const colors = data?.colors instanceof Float32Array
    ? data.colors
    : new Float32Array(count * 4);
  const meta = data?.meta instanceof Float32Array
    ? data.meta
    : new Float32Array(count * 4);

  geometry.setAttribute('aSplatPos', new THREE.InstancedBufferAttribute(positions, 3));
  geometry.setAttribute('aSplatAxisU', new THREE.InstancedBufferAttribute(axisU, 3));
  geometry.setAttribute('aSplatAxisV', new THREE.InstancedBufferAttribute(axisV, 3));
  geometry.setAttribute('aSplatScale', new THREE.InstancedBufferAttribute(scales, 3));
  geometry.setAttribute('aSplatColor', new THREE.InstancedBufferAttribute(colors, 4));
  geometry.setAttribute('aSplatMeta', new THREE.InstancedBufferAttribute(meta, 4));
  geometry.instanceCount = count;

  // Compute accurate bounding box/sphere from splat centers (not the 4-vertex unit quad)
  // so Three.js helpers like Box3.setFromObject or viewer camera framing stay accurate.
  geometry.computeBoundingBox = function computeGaussianSplatBoundingBox() {
    const posAttr = this.attributes.aSplatPos;
    const arr = posAttr?.array;
    const n = posAttr?.count || 0;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    if (arr && n > 0) {
      for (let i = 0; i < n; i++) {
        const o = i * 3;
        const x = arr[o], y = arr[o + 1], z = arr[o + 2];
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      }
    }
    if (!this.boundingBox) this.boundingBox = new THREE.Box3();
    if (Number.isFinite(minX)) {
      const pad = 0.6;
      this.boundingBox.min.set(minX - pad, minY - pad, minZ - pad);
      this.boundingBox.max.set(maxX + pad, maxY + pad, maxZ + pad);
    } else {
      this.boundingBox.min.set(-1, -1, -1);
      this.boundingBox.max.set(1, 1, 1);
    }
  };
  geometry.computeBoundingSphere = function computeGaussianSplatBoundingSphere() {
    if (!this.boundingBox) this.computeBoundingBox();
    if (!this.boundingSphere) this.boundingSphere = new THREE.Sphere();
    this.boundingBox.getBoundingSphere(this.boundingSphere);
  };
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  const mousePositions = Array.from({ length: 6 }, () => new THREE.Vector4(0, -100, 0, 0));
  const mouseVelocities = Array.from({ length: 6 }, () => new THREE.Vector3(0, 0, 0));

  const fogUniforms = options.fog !== false && THREE.UniformsLib?.fog
    ? THREE.UniformsUtils.clone(THREE.UniformsLib.fog)
    : {};

  const uniforms = {
    ...fogUniforms,
    uViewport: { value: new THREE.Vector2(1280, 800) },
    uScaleMul: { value: options.scaleMul ?? 1.0 },
    uMaxSplatPx: { value: options.maxSplatPx ?? 64.0 },
    uMinSplatPx: { value: options.minSplatPx ?? 0.45 },
    uTime: { value: 0.0 },
    uLodFadeStart: { value: 1.05 },
    uLodFadeEnd: { value: 1.15 },
    uOpacityScale: { value: options.opacityScale ?? 1.0 },
    uStochastic: { value: stochastic ? 1.0 : 0.0 },
    uNoiseFrame: { value: 0.0 },
    uDebugMode: { value: 0.0 },

    // Studio lighting uniforms (synced dynamically from scene lights)
    uKeyDir: { value: new THREE.Vector3(-0.26, 0.92, 0.28).normalize() },
    uKeyColor: { value: new THREE.Color(0xfff4e6) },
    uKeyIntensity: { value: 1.18 },
    uFillDir: { value: new THREE.Vector3(0.64, 0.50, 0.58).normalize() },
    uFillColor: { value: new THREE.Color(0xdceaff) },
    uFillIntensity: { value: 0.24 },
    uRimDir: { value: new THREE.Vector3(0.42, 0.62, -0.66).normalize() },
    uRimColor: { value: new THREE.Color(0xf8fbff) },
    uRimIntensity: { value: 0.52 },
    uHemiSky: { value: new THREE.Color(0xf4f7fc) },
    uHemiGround: { value: new THREE.Color(0x9c9284) },
    uHemiIntensity: { value: 0.36 },
    uAmbientColor: { value: new THREE.Color(0xf7f2ea) },
    uAmbientIntensity: { value: 0.14 },
  };

  if (modifier === 'pelage') {
    const rt = options.rootTint || [0.90, 0.88, 0.86];
    const tt = options.tipTint || [1.06, 1.05, 1.04];
    uniforms.uRootTint = { value: new THREE.Color(rt[0], rt[1], rt[2]) };
    uniforms.uTipTint = { value: new THREE.Color(tt[0], tt[1], tt[2]) };
    uniforms.uSheenStrength = { value: options.sheenStrength ?? 0.075 };
    uniforms.uAnisotropyExp = { value: options.anisotropyExp ?? 32.0 };
    uniforms.uAOGroundY = { value: options.aoGroundY ?? 0.0 };
    uniforms.uAORadius = { value: options.aoRadius ?? 0.72 };
    uniforms.uAOIntensity = { value: options.aoIntensity ?? 0.18 };
    uniforms.uBacklightSSS = { value: options.backlightSSS ?? 0.55 };
    uniforms.uBreathPulse = { value: 0.0 };
    uniforms.uVelRipple = { value: 0.0 };
    uniforms.uPiloerection = { value: options.piloerection ?? 0.0 };
    uniforms.uFurLengthScale = { value: options.furLengthScale ?? 1.0 };
  }

  if (enableSpineFlex) {
    uniforms.uSpineBend = { value: 0.0 };
    uniforms.uSpineSCurve = { value: 0.0 };
    uniforms.uSpineArch = { value: 0.0 };
    uniforms.uAxialStretch = { value: 0.0 };
    uniforms.uSpineHalfLen = { value: options.spineHalfLen ?? 2.68 };
  }

  if (modifier === 'arena_bedding') {
    uniforms.uMousePositions = { value: mousePositions };
    uniforms.uMouseVelocities = { value: mouseVelocities };
    uniforms.uMouseCount = { value: 0 };
    uniforms.uWakeStrength = { value: options.wakeStrength ?? 1.0 };
    uniforms.uWakeAlphaMask = { value: options.wakeAlphaMask ? 1.0 : 0.0 };
  }

  if (modifier === 'atmosphere') {
    const b = options.atmoBounds || [18, 9, 13];
    uniforms.uAtmoBounds = { value: new THREE.Vector3(b[0], b[1], b[2]) };
    uniforms.uAtmoDriftSpeed = { value: options.driftSpeed ?? 0.45 };
  }

  const material = new THREE.ShaderMaterial({
    uniforms,
    vertexShader: buildGaussianSplatVertexShader({ modifier, enableSpineFlex, sigmaRadius }),
    fragmentShader: buildGaussianSplatFragmentShader({ modifier, sigmaRadius }),
    transparent: !stochastic,
    depthTest: true,
    depthWrite: stochastic,
    side: THREE.DoubleSide,
    toneMapped: true,
    fog: Boolean(options.fog !== false && THREE.UniformsLib?.fog),
    blending: options.blending ?? THREE.NormalBlending,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = options.name || `gaussian-splat-${modifier}`;
  mesh.castShadow = false;
  mesh.receiveShadow = false;
  // Disable bounding-sphere frustum culling when spinal flexure or wakes shift splats
  mesh.frustumCulled = !enableSpineFlex && modifier === 'raw3dgs';
  if (!stochastic && options.renderOrder != null) {
    mesh.renderOrder = options.renderOrder;
  }

  // Keep raw source arrays when sortable (for sorted alpha-blended 3DGS PLY scenes)
  const sorter = options.sortable ? new GaussianSplatDepthSorter(count) : null;
  const sourceBuffers = options.sortable ? {
    positions: new Float32Array(positions),
    axisU: new Float32Array(axisU),
    axisV: new Float32Array(axisV),
    scales: new Float32Array(scales),
    colors: new Float32Array(colors),
    meta: new Float32Array(meta),
  } : null;
  const sortInvWorld = options.sortable ? new THREE.Matrix4() : null;
  const sortLocalCamPos = options.sortable ? new THREE.Vector3() : null;
  const sortLocalCamTarget = options.sortable ? new THREE.Vector3() : null;
  const sortLocalCamFwd = options.sortable ? new THREE.Vector3() : null;
  const sortWorldFwd = options.sortable ? new THREE.Vector3() : null;

  const restoreSourceOrder = () => {
    if (!sourceBuffers) return;
    const pAttr = geometry.attributes.aSplatPos;
    const uAttr = geometry.attributes.aSplatAxisU;
    const vAttr = geometry.attributes.aSplatAxisV;
    const sAttr = geometry.attributes.aSplatScale;
    const cAttr = geometry.attributes.aSplatColor;
    const mAttr = geometry.attributes.aSplatMeta;
    pAttr.array.set(sourceBuffers.positions);
    uAttr.array.set(sourceBuffers.axisU);
    vAttr.array.set(sourceBuffers.axisV);
    sAttr.array.set(sourceBuffers.scales);
    cAttr.array.set(sourceBuffers.colors);
    mAttr.array.set(sourceBuffers.meta);
    pAttr.needsUpdate = true;
    uAttr.needsUpdate = true;
    vAttr.needsUpdate = true;
    sAttr.needsUpdate = true;
    cAttr.needsUpdate = true;
    mAttr.needsUpdate = true;
  };

  mesh.userData.isGaussianSplat = true;
  mesh.userData.gaussianSplat = {
    modifier,
    totalCount: count,
    activeCount: count,
    stochastic,
    enableSpineFlex,
    priority: options.lodPriority ?? 1.0,
    minLodFraction: options.minLodFraction ?? 0.22,
    sorter,
    sourceBuffers,
    _isDepthSorted: false,
    setStochasticMode(nextStochastic) {
      const flag = Boolean(nextStochastic);
      this.stochastic = flag;
      material.uniforms.uStochastic.value = flag ? 1.0 : 0.0;
      material.transparent = !flag;
      material.depthWrite = flag;
      material.needsUpdate = true;
      if (flag && this._isDepthSorted) {
        restoreSourceOrder();
        this._isDepthSorted = false;
      }
      if (this.sorter) this.sorter.invalidate();
    },
    setLodFraction(fraction) {
      const clamped = THREE.MathUtils.clamp(Number(fraction) || 0, 0, 1);
      const active = count > 0 ? Math.max(1, Math.round(count * clamped)) : 0;
      const changed = active !== this.activeCount;
      this.activeCount = active;
      geometry.instanceCount = active;
      if (changed && !this.stochastic && this.sorter) {
        this.sorter.invalidate();
      }
      // Smooth crossfade band right below the active instanceCount cutoff so
      // monotonic lodRank = i / (count - 1) fades to 0 before instanceCount drops it.
      const fadeWidth = Math.max(0.05, clamped * 0.14);
      material.uniforms.uLodFadeStart.value = Math.max(0.0, clamped - fadeWidth);
      material.uniforms.uLodFadeEnd.value = Math.max(clamped, 0.001);
    },
    sortForCamera(camera) {
      const active = Math.min(count, Math.max(0, this.activeCount));
      if (!this.sorter || !this.sourceBuffers || this.stochastic || active <= 1) return false;
      mesh.updateWorldMatrix(true, false);
      sortInvWorld.copy(mesh.matrixWorld).invert();
      sortWorldFwd.set(0, 0, -1).applyQuaternion(camera.quaternion).normalize();
      sortLocalCamPos.copy(camera.position).applyMatrix4(sortInvWorld);
      sortLocalCamTarget.copy(camera.position).add(sortWorldFwd).applyMatrix4(sortInvWorld);
      sortLocalCamFwd.subVectors(sortLocalCamTarget, sortLocalCamPos);
      if (sortLocalCamFwd.lengthSq() < 1e-10) {
        sortLocalCamFwd.set(0, 0, -1);
      } else {
        sortLocalCamFwd.normalize();
      }
      if (!this.sorter.needsSort(
        sortLocalCamPos.x,
        sortLocalCamPos.y,
        sortLocalCamPos.z,
        sortLocalCamFwd.x,
        sortLocalCamFwd.y,
        sortLocalCamFwd.z,
        active
      )) {
        return false;
      }
      // Sort only the uniform active LOD prefix [0 .. active) so lower LOD never
      // slices off the front half of the scene in depth-sorted alpha mode.
      const order = this.sorter.sort(
        this.sourceBuffers.positions,
        active,
        sortLocalCamPos.x,
        sortLocalCamPos.y,
        sortLocalCamPos.z,
        sortLocalCamFwd.x,
        sortLocalCamFwd.y,
        sortLocalCamFwd.z,
        false
      );
      const pAttr = geometry.attributes.aSplatPos;
      const uAttr = geometry.attributes.aSplatAxisU;
      const vAttr = geometry.attributes.aSplatAxisV;
      const sAttr = geometry.attributes.aSplatScale;
      const cAttr = geometry.attributes.aSplatColor;
      const mAttr = geometry.attributes.aSplatMeta;
      const src = this.sourceBuffers;
      for (let i = 0; i < active; i++) {
        const si = order[i];
        const d3 = i * 3;
        const s3 = si * 3;
        const d4 = i * 4;
        const s4 = si * 4;
        pAttr.array[d3] = src.positions[s3];
        pAttr.array[d3 + 1] = src.positions[s3 + 1];
        pAttr.array[d3 + 2] = src.positions[s3 + 2];
        uAttr.array[d3] = src.axisU[s3];
        uAttr.array[d3 + 1] = src.axisU[s3 + 1];
        uAttr.array[d3 + 2] = src.axisU[s3 + 2];
        vAttr.array[d3] = src.axisV[s3];
        vAttr.array[d3 + 1] = src.axisV[s3 + 1];
        vAttr.array[d3 + 2] = src.axisV[s3 + 2];
        sAttr.array[d3] = src.scales[s3];
        sAttr.array[d3 + 1] = src.scales[s3 + 1];
        sAttr.array[d3 + 2] = src.scales[s3 + 2];
        cAttr.array[d4] = src.colors[s4];
        cAttr.array[d4 + 1] = src.colors[s4 + 1];
        cAttr.array[d4 + 2] = src.colors[s4 + 2];
        cAttr.array[d4 + 3] = src.colors[s4 + 3];
        mAttr.array[d4] = src.meta[s4];
        mAttr.array[d4 + 1] = src.meta[s4 + 1];
        mAttr.array[d4 + 2] = src.meta[s4 + 2];
        mAttr.array[d4 + 3] = src.meta[s4 + 3];
      }
      pAttr.needsUpdate = true;
      uAttr.needsUpdate = true;
      vAttr.needsUpdate = true;
      sAttr.needsUpdate = true;
      cAttr.needsUpdate = true;
      mAttr.needsUpdate = true;
      this._isDepthSorted = true;
      return true;
    },
  };

  return mesh;
}

/**
 * Global Gaussian Splat Budget, Camera-Driven Continuous LOD, Lighting Sync &
 * Performance Telemetry Manager (inspired by Gaussian-Splat-Lite's GaussianSplatRenderer).
 */
export class AnnolidGaussianSplatManager {
  constructor(THREE, options = {}) {
    this.THREE = THREE;
    this.meshes = new Set();
    this.splatBudget = Math.max(2000, Number(options.splatBudget) || 95000);
    this.autoLod = options.autoLod !== false;
    this.stochastic = options.stochastic !== false;
    this.debugMode = 0;
    this.frameIndex = 0;
    this.isSoftwareWebGL = Boolean(options.isSoftwareWebGL);
    this.emaFrameMs = 16.6;
    this.lodScale = 1.0;
    this.totalSplats = 0;
    this.activeSplats = 0;
    this._scratchViewport = new THREE.Vector2(1280, 800);
    this._scratchWorldPos = new THREE.Vector3();
    this._scratchKeyDir = new THREE.Vector3();
    this._scratchFillDir = new THREE.Vector3();
    this._scratchRimDir = new THREE.Vector3();
  }

  _recomputeRegisteredTotals() {
    let total = 0;
    let active = 0;
    for (const mesh of this.meshes) {
      const gs = mesh.userData?.gaussianSplat;
      if (!gs) continue;
      total += gs.totalCount;
      let visible = mesh.visible;
      let parent = mesh.parent;
      while (visible && parent) {
        visible = parent.visible;
        parent = parent.parent;
      }
      if (visible) active += gs.activeCount;
    }
    this.totalSplats = total;
    this.activeSplats = active;
  }

  register(mesh) {
    if (!mesh?.userData?.isGaussianSplat) return mesh;
    this.meshes.add(mesh);
    mesh.userData.gaussianSplat.setStochasticMode(this.stochastic);
    if (mesh.material?.uniforms?.uDebugMode) {
      mesh.material.uniforms.uDebugMode.value = this.debugMode;
    }
    this._recomputeRegisteredTotals();
    return mesh;
  }

  registerTree(root) {
    if (!root?.traverse) return;
    root.traverse(node => {
      if (node.userData?.isGaussianSplat) {
        this.register(node);
      }
    });
  }

  unregister(mesh) {
    this.meshes.delete(mesh);
    this._recomputeRegisteredTotals();
  }

  unregisterTree(root) {
    if (!root?.traverse) return;
    root.traverse(node => {
      if (node.userData?.isGaussianSplat) {
        this.meshes.delete(node);
      }
    });
    this._recomputeRegisteredTotals();
  }

  setStochasticMode(enabled) {
    this.stochastic = Boolean(enabled);
    for (const mesh of this.meshes) {
      const gs = mesh.userData?.gaussianSplat;
      // Atmosphere motes stay alpha-blended even when pelage/bedding are stochastic
      if (gs && gs.modifier !== 'atmosphere') {
        gs.setStochasticMode(this.stochastic);
      }
    }
  }

  setDebugMode(modeIndex) {
    this.debugMode = Number(modeIndex) || 0;
    for (const mesh of this.meshes) {
      if (mesh.material?.uniforms?.uDebugMode) {
        mesh.material.uniforms.uDebugMode.value = this.debugMode;
      }
    }
  }

  setSplatBudget(budget) {
    this.splatBudget = Math.max(2000, Math.round(Number(budget) || 95000));
  }

  syncLighting(lights = {}) {
    if (lights.keyLight) {
      this._scratchKeyDir.copy(lights.keyLight.position).normalize();
    }
    if (lights.fillLight) {
      this._scratchFillDir.copy(lights.fillLight.position).normalize();
    }
    if (lights.rimLight) {
      this._scratchRimDir.copy(lights.rimLight.position).normalize();
    }

    for (const mesh of this.meshes) {
      const u = mesh.material?.uniforms;
      if (!u) continue;
      if (lights.keyLight) {
        u.uKeyDir.value.copy(this._scratchKeyDir);
        u.uKeyColor.value.copy(lights.keyLight.color);
        u.uKeyIntensity.value = lights.keyLight.intensity;
      }
      if (lights.fillLight) {
        u.uFillDir.value.copy(this._scratchFillDir);
        u.uFillColor.value.copy(lights.fillLight.color);
        u.uFillIntensity.value = lights.fillLight.intensity;
      }
      if (lights.rimLight) {
        u.uRimDir.value.copy(this._scratchRimDir);
        u.uRimColor.value.copy(lights.rimLight.color);
        u.uRimIntensity.value = lights.rimLight.intensity;
      }
      if (lights.hemiLight) {
        u.uHemiSky.value.copy(lights.hemiLight.color);
        u.uHemiGround.value.copy(lights.hemiLight.groundColor);
        u.uHemiIntensity.value = lights.hemiLight.intensity;
      }
      if (lights.ambientLight) {
        u.uAmbientColor.value.copy(lights.ambientLight.color);
        u.uAmbientIntensity.value = lights.ambientLight.intensity;
      }
    }
  }

  /**
   * Update viewport, temporal IGN phase, continuous camera-distance LOD crossfade,
   * adaptive GPU budget scaling, and optional mouse-wake uniforms for arena splats.
   */
  update(renderer, camera, timeSec, options = {}) {
    const pixelRatio = renderer?.getPixelRatio ? renderer.getPixelRatio() : 1;
    if (renderer?.getSize) {
      renderer.getSize(this._scratchViewport);
      this._scratchViewport.multiplyScalar(pixelRatio);
    }
    const vw = Math.max(1, this._scratchViewport.x);
    const vh = Math.max(1, this._scratchViewport.y);

    // Track rolling frame-time EMA to keep interactive FPS buttery smooth
    const frameMs = Number(options.lastRenderMs);
    if (Number.isFinite(frameMs) && frameMs > 0 && !options.deterministic) {
      this.emaFrameMs = this.emaFrameMs * 0.90 + Math.min(frameMs, 120) * 0.10;
    }

    // Smooth temporal noise step (frozen to deterministic value in dataset capture mode)
    const noiseFrame = options.deterministic ? 0.0 : ((this.frameIndex++) % 64);

    // Compute visible splat demand and camera-distance LOD weights
    let totalRegistered = 0;
    let weightedDemand = 0;
    const entries = [];

    for (const mesh of this.meshes) {
      const gs = mesh.userData?.gaussianSplat;
      if (!gs) continue;
      totalRegistered += gs.totalCount;

      // Skip hidden hierarchies
      let visible = mesh.visible;
      let parent = mesh.parent;
      while (visible && parent) {
        visible = parent.visible;
        parent = parent.parent;
      }
      if (!visible) {
        gs.activeCount = 0;
        continue;
      }

      // Compute camera distance LOD factor
      let distFactor = 1.0;
      if (this.autoLod && camera?.position) {
        mesh.getWorldPosition(this._scratchWorldPos);
        const dist = camera.position.distanceTo(this._scratchWorldPos);
        // Full 100% density inside 15 units, smoothly tapering to minLodFraction by 58 units
        const t = this.THREE.MathUtils.clamp((dist - 15.0) / 43.0, 0.0, 1.0);
        distFactor = this.THREE.MathUtils.lerp(1.0, gs.minLodFraction, t * t * (3.0 - 2.0 * t));
      }

      const desiredCount = gs.totalCount * distFactor;
      weightedDemand += desiredCount;
      entries.push({ mesh, gs, distFactor });
    }

    // Apply global splatBudget + adaptive frame-time governor (non-deterministic live mode)
    let budgetScale = 1.0;
    const effectiveBudget = this.isSoftwareWebGL && !options.deterministic
      ? Math.min(this.splatBudget, 36000)
      : this.splatBudget;
    if (weightedDemand > effectiveBudget && weightedDemand > 1) {
      budgetScale = effectiveBudget / weightedDemand;
    }
    if (this.autoLod && !options.deterministic && !this.isSoftwareWebGL) {
      // Gently trim density if GPU render exceeds 24 ms; restore smoothly below 14 ms
      const targetPerfScale = this.emaFrameMs > 24.0
        ? this.THREE.MathUtils.clamp(22.0 / this.emaFrameMs, 0.45, 1.0)
        : 1.0;
      this.lodScale += (targetPerfScale - this.lodScale) * 0.08;
    } else {
      this.lodScale = 1.0;
    }

    const globalMul = budgetScale * this.lodScale;
    const wakeMice = Array.isArray(options.mice) ? options.mice : null;
    let totalActive = 0;

    for (const { mesh, gs, distFactor } of entries) {
      const u = mesh.material?.uniforms;
      if (!u) continue;
      u.uViewport.value.set(vw, vh);
      u.uTime.value = timeSec;
      u.uNoiseFrame.value = noiseFrame;

      const frac = this.THREE.MathUtils.clamp(
        distFactor * globalMul,
        gs.minLodFraction * 0.65,
        1.0
      );
      gs.setLodFraction(frac);
      totalActive += gs.activeCount;

      if (!gs.stochastic && gs.sorter && camera) {
        gs.sortForCamera(camera);
      }

      // Sync mouse-wake shader modifier uniforms for arena bedding/cotton splats
      if (gs.modifier === 'arena_bedding' && wakeMice && u.uMousePositions) {
        const count = Math.min(6, wakeMice.length);
        u.uMouseCount.value = count;
        for (let i = 0; i < count; i++) {
          const m = wakeMice[i];
          const px = m.mesh?.position?.x ?? 0;
          const py = m.mesh?.position?.y ?? 0;
          const pz = m.mesh?.position?.z ?? 0;
          const chonk = m.guiParams?.chonkiness ?? 1.0;
          u.uMousePositions.value[i].set(px, py, pz, 1.55 * chonk);
          const vx = m.velocity?.x ?? 0;
          const vz = m.velocity?.y ?? 0;
          u.uMouseVelocities.value[i].set(vx, Math.hypot(vx, vz), vz);
        }
      }
    }

    this.totalSplats = totalRegistered;
    this.activeSplats = totalActive;
  }

  getStats() {
    const lodRatio = this.totalSplats > 0 ? this.activeSplats / this.totalSplats : 1.0;
    return {
      meshCount: this.meshes.size,
      totalSplats: this.totalSplats,
      activeSplats: this.activeSplats,
      splatBudget: this.splatBudget,
      lodPercent: Math.round(lodRatio * 100),
      stochastic: this.stochastic,
      autoLod: this.autoLod,
      debugMode: this.debugMode,
      emaFrameMs: Number(this.emaFrameMs.toFixed(2)),
    };
  }
}

// ─────────────────────────────────────────────────────────────
// REAL 3D GAUSSIAN SPLAT (.PLY) PARSER (Anisotropic EWA 3DGS)
// ─────────────────────────────────────────────────────────────

const PLY_READERS = Object.freeze({
  char: { size: 1, read: (dv, o) => dv.getInt8(o) },
  int8: { size: 1, read: (dv, o) => dv.getInt8(o) },
  uchar: { size: 1, read: (dv, o) => dv.getUint8(o) },
  uint8: { size: 1, read: (dv, o) => dv.getUint8(o) },
  short: { size: 2, read: (dv, o, le) => dv.getInt16(o, le) },
  int16: { size: 2, read: (dv, o, le) => dv.getInt16(o, le) },
  ushort: { size: 2, read: (dv, o, le) => dv.getUint16(o, le) },
  uint16: { size: 2, read: (dv, o, le) => dv.getUint16(o, le) },
  int: { size: 4, read: (dv, o, le) => dv.getInt32(o, le) },
  int32: { size: 4, read: (dv, o, le) => dv.getInt32(o, le) },
  uint: { size: 4, read: (dv, o, le) => dv.getUint32(o, le) },
  uint32: { size: 4, read: (dv, o, le) => dv.getUint32(o, le) },
  float: { size: 4, read: (dv, o, le) => dv.getFloat32(o, le) },
  float32: { size: 4, read: (dv, o, le) => dv.getFloat32(o, le) },
  double: { size: 8, read: (dv, o, le) => dv.getFloat64(o, le) },
  float64: { size: 8, read: (dv, o, le) => dv.getFloat64(o, le) },
});

function parsePlyHeader(arrayBuffer) {
  const bytes = arrayBuffer instanceof Uint8Array
    ? arrayBuffer
    : (ArrayBuffer.isView(arrayBuffer)
      ? new Uint8Array(arrayBuffer.buffer, arrayBuffer.byteOffset, arrayBuffer.byteLength)
      : new Uint8Array(arrayBuffer));
  const scanLimit = Math.min(bytes.byteLength, 65536);
  let headerEnd = -1;
  for (let i = 0; i < scanLimit - 10; i++) {
    // Look for "end_header" followed by LF or CRLF
    if (
      bytes[i] === 101 && bytes[i + 1] === 110 && bytes[i + 2] === 100 && bytes[i + 3] === 95
      && bytes[i + 4] === 104 && bytes[i + 5] === 101 && bytes[i + 6] === 97 && bytes[i + 7] === 100
      && bytes[i + 8] === 101 && bytes[i + 9] === 114
    ) {
      let j = i + 10;
      if (j < scanLimit && bytes[j] === 13) j++;
      if (j < scanLimit && bytes[j] === 10) {
        headerEnd = j + 1;
        break;
      }
    }
  }
  if (headerEnd < 0) return null;

  let headerText = '';
  for (let i = 0; i < headerEnd; i++) headerText += String.fromCharCode(bytes[i]);
  const lines = headerText.split(/\r?\n/).map(l => l.trim()).filter(Boolean);
  if (!lines.length || lines[0].toLowerCase() !== 'ply') return null;

  let format = '';
  let vertexCount = 0;
  let inVertex = false;
  let seenVertex = false;
  let stride = 0;
  const props = {};

  for (let i = 1; i < lines.length; i++) {
    const parts = lines[i].split(/\s+/);
    const kw = parts[0].toLowerCase();
    if (kw === 'end_header') break;
    if (kw === 'format' && parts.length >= 2) {
      format = parts[1].toLowerCase();
    } else if (kw === 'element' && parts.length >= 3) {
      const elemName = parts[1].toLowerCase();
      const elemCount = parseInt(parts[2], 10) || 0;
      if (elemName === 'vertex') {
        inVertex = true;
        seenVertex = true;
        vertexCount = elemCount;
      } else {
        // Non-empty elements preceding 'vertex' would shift the binary vertex start offset.
        if (!seenVertex && elemCount > 0) return null;
        inVertex = false;
      }
    } else if (kw === 'property' && inVertex && parts.length >= 3 && parts[1].toLowerCase() !== 'list') {
      const type = parts[1].toLowerCase();
      const name = parts[2].toLowerCase();
      const spec = PLY_READERS[type];
      if (!spec) return null;
      props[name] = { offset: stride, type, read: spec.read };
      stride += spec.size;
    }
  }

  return { bytes, format, vertexCount, stride, bodyOffset: headerEnd, props };
}

/**
 * Return true if an ArrayBuffer holds a binary 3D Gaussian Splatting `.ply` file.
 */
export function detectGaussianSplatPLY(arrayBuffer) {
  const header = parsePlyHeader(arrayBuffer);
  if (!header) return false;
  const isBinary = header.format === 'binary_little_endian' || header.format === 'binary_big_endian';
  if (!isBinary || header.stride <= 0 || header.vertexCount <= 0) return false;
  const p = header.props;
  return Boolean(p.x && p.y && p.z && p.f_dc_0 && p.opacity && p.scale_0);
}

/**
 * Parse a binary 3D Gaussian Splatting `.ply` payload into compact packed typed arrays
 * ready for `createGaussianSplatMesh(..., { modifier: 'raw3dgs', sortable: true })`.
 * Decodes SH DC color, sigmoid(opacity), exp(scale_0..2), and quaternion (rot_0..3)
 * into orthonormal local covariance axes (axisU, axisV).
 */
export function parseGaussianSplatPLY(arrayBuffer, options = {}) {
  const header = parsePlyHeader(arrayBuffer);
  if (!header || header.stride <= 0 || header.vertexCount <= 0) {
    throw new Error('Invalid 3D Gaussian Splat PLY header.');
  }
  const le = header.format === 'binary_little_endian';
  if (!le && header.format !== 'binary_big_endian') {
    throw new Error(`Unsupported 3DGS PLY format: ${header.format}`);
  }
  const p = header.props;
  if (!p.x || !p.y || !p.z) {
    throw new Error('3DGS PLY is missing x/y/z vertex properties.');
  }

  const maxSplats = Math.max(1, Number(options.maxSplats) || 500000);
  const availBytes = Math.max(0, header.bytes.byteLength - header.bodyOffset);
  const availableCount = Math.min(header.vertexCount, Math.floor(availBytes / header.stride));
  if (availableCount <= 0) {
    throw new Error('3DGS PLY contains no readable Gaussian vertices.');
  }

  const step = availableCount > maxSplats ? Math.ceil(availableCount / maxSplats) : 1;
  const targetCount = Math.ceil(availableCount / step);

  const positions = new Float32Array(targetCount * 3);
  const axisU = new Float32Array(targetCount * 3);
  const axisV = new Float32Array(targetCount * 3);
  const scales = new Float32Array(targetCount * 3);
  const colors = new Float32Array(targetCount * 4);
  const meta = new Float32Array(targetCount * 4);

  const dv = new DataView(
    header.bytes.buffer,
    header.bytes.byteOffset + header.bodyOffset,
    availBytes
  );
  const read = (base, prop, fallback) => (prop ? prop.read(dv, base + prop.offset, le) : fallback);

  // Deterministic coprime permutation so any prefix [0 .. activeCount) covers the
  // entire 3DGS capture uniformly for pop-free continuous LOD scaling.
  const gcd = (a, b) => {
    let x = a, y = b;
    while (y !== 0) { const t = x % y; x = y; y = t; }
    return x;
  };
  let coprime = Math.max(1, Math.floor(targetCount * 0.61803398875));
  while (targetCount > 1 && gcd(coprime, targetCount) !== 1) coprime++;

  let kept = 0;
  for (let orderIdx = 0; orderIdx < targetCount; orderIdx++) {
    const sampleSlot = targetCount > 1 ? ((orderIdx * coprime) % targetCount) : 0;
    const srcIdx = sampleSlot * step;
    if (srcIdx >= availableCount) continue;
    const base = srcIdx * header.stride;
    const x = read(base, p.x, NaN);
    const y = read(base, p.y, NaN);
    const z = read(base, p.z, NaN);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;

    // Opacity via sigmoid
    const rawOp = read(base, p.opacity, 2.0);
    const opacity = Number.isFinite(rawOp)
      ? 1.0 / (1.0 + Math.exp(-Math.max(-20, Math.min(20, rawOp))))
      : 0.9;
    if (opacity < 0.01) continue;

    // SH DC -> sRGB [0,1] -> linear RGB for tone-mapped shader pipeline
    const dc0 = read(base, p.f_dc_0, 0);
    const dc1 = read(base, p.f_dc_1, 0);
    const dc2 = read(base, p.f_dc_2, 0);
    const sr = Math.max(0, Math.min(1, 0.5 + SH_C0 * (Number.isFinite(dc0) ? dc0 : 0)));
    const sg = Math.max(0, Math.min(1, 0.5 + SH_C0 * (Number.isFinite(dc1) ? dc1 : 0)));
    const sb = Math.max(0, Math.min(1, 0.5 + SH_C0 * (Number.isFinite(dc2) ? dc2 : 0)));
    // Convert sRGB to linear so shader tonemapping + sRGB output matches exact color
    const toLin = v => (v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4));

    // Scales via exp(log_scale) clamped to physically sensible bounds (guard against NaN/Inf)
    const finiteOr = (val, fb) => (Number.isFinite(val) ? val : fb);
    const s0 = Math.exp(Math.max(-10, Math.min(4, finiteOr(read(base, p.scale_0, -4.5), -4.5))));
    const s1 = Math.exp(Math.max(-10, Math.min(4, finiteOr(read(base, p.scale_1, -4.5), -4.5))));
    const s2 = Math.exp(Math.max(-10, Math.min(4, finiteOr(read(base, p.scale_2, -4.5), -4.5))));

    // Quaternion (rot_0=w, rot_1=x, rot_2=y, rot_3=z) -> rotation matrix columns 0 & 1
    let qw = read(base, p.rot_0, 1);
    let qx = read(base, p.rot_1, 0);
    let qy = read(base, p.rot_2, 0);
    let qz = read(base, p.rot_3, 0);
    const qLen = Math.hypot(qw, qx, qy, qz);
    if (Number.isFinite(qLen) && qLen > 1e-6) {
      qw /= qLen; qx /= qLen; qy /= qLen; qz /= qLen;
    } else {
      qw = 1; qx = 0; qy = 0; qz = 0;
    }

    // Column 0 (local X axis rotated by q) and Column 1 (local Y axis rotated by q)
    const ux = 1 - 2 * (qy * qy + qz * qz);
    const uy = 2 * (qx * qy + qw * qz);
    const uz = 2 * (qx * qz - qw * qy);
    const vx = 2 * (qx * qy - qw * qz);
    const vy = 1 - 2 * (qx * qx + qz * qz);
    const vz = 2 * (qy * qz + qw * qx);

    const o3 = kept * 3;
    const o4 = kept * 4;
    positions[o3] = x; positions[o3 + 1] = y; positions[o3 + 2] = z;
    axisU[o3] = ux; axisU[o3 + 1] = uy; axisU[o3 + 2] = uz;
    axisV[o3] = vx; axisV[o3 + 1] = vy; axisV[o3 + 2] = vz;
    scales[o3] = s0; scales[o3 + 1] = s1; scales[o3 + 2] = s2;
    colors[o4] = toLin(sr);
    colors[o4 + 1] = toLin(sg);
    colors[o4 + 2] = toLin(sb);
    colors[o4 + 3] = opacity;
    meta[o4] = targetCount > 1 ? kept / (targetCount - 1) : 0.0;
    meta[o4 + 1] = 0.5;
    meta[o4 + 2] = ((kept * 0.6180339) % 1.0);
    meta[o4 + 3] = 0.5;
    kept++;
  }

  if (kept <= 0) {
    throw new Error('No finite, visible 3D Gaussian splats found in PLY.');
  }
  if (kept > 1 && kept < targetCount) {
    for (let i = 0; i < kept; i++) {
      meta[i * 4] = i / (kept - 1);
    }
  }

  const slice3 = arr => (kept === targetCount ? arr : arr.subarray(0, kept * 3));
  const slice4 = arr => (kept === targetCount ? arr : arr.subarray(0, kept * 4));
  return {
    count: kept,
    originalCount: availableCount,
    strideStep: step,
    positions: slice3(positions),
    axisU: slice3(axisU),
    axisV: slice3(axisV),
    scales: slice3(scales),
    colors: slice4(colors),
    meta: slice4(meta),
  };
}
