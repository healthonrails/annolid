/**
 * AnnolidShaders — Reusable GLSL shader enhancements for Three.js
 *
 * A standalone ES module that adds photorealistic shader effects to any
 * Three.js MeshStandardMaterial / MeshPhysicalMaterial via onBeforeCompile:
 *   1. Fur/Hair Anisotropic  — Marschner-inspired R + TRT lobes + velvety Fresnel fuzz
 *   2. Subsurface Scatter     — Linear-HDR wrap-diffuse + vascular backlit transmission
 *   3. Micro-Detail Normal    — Object-space smooth 3D gradient noise with fwidth AA
 *   4. Contact AO             — Ground-proximity + underside ambient occlusion
 *   4b. Spinal Flexure        — Inextensible vertebral arc + concertina squash-and-stretch
 *   5. Post-Processing Quad   — ACES + sRGB + Vogel-disk DoF + vignette + clean grain
 *
 * All lighting-coupled effects (Fur, SSS, Contact AO) execute in linear HDR space
 * before tone mapping, sRGB conversion, and fog so direct rendering and HDR
 * post-processing match identically.
 *
 * @version 2.0.0
 * @license MIT
 */

// ─────────────────────────────────────────────────────────────
// GLSL CHUNKS (string constants)
// ─────────────────────────────────────────────────────────────

// ── 1. Fur / Hair Anisotropic ────────────────────────────────
const FUR_UNIFORMS_GLSL = /* glsl */ `
  uniform vec3  uFurRootColor;
  uniform vec3  uFurTipColor;
  uniform float uFurAnisotropy;
  uniform float uFurSpecIntensity;
  uniform vec3  uFurFlowDir;
  uniform vec3  uFurKeyDir;
  uniform vec3  uFurRimDir;
`;

const FUR_VERTEX_GLSL = /* glsl */ `
  varying vec3 vFurWorldNormal;
  varying vec3 vFurWorldFlow;
  varying vec3 vFurWorldPos;
`;

const FUR_VERTEX_MAIN_GLSL = /* glsl */ `
  {
    vec4 furLocalPos = vec4(position, 1.0);
    vec3 furLocalNrm = objectNormal;
    vec3 furLocalFlow = uFurFlowDir;
    #ifdef USE_INSTANCING
      furLocalPos = instanceMatrix * furLocalPos;
      mat3 furIm = mat3(instanceMatrix);
      vec3 furImScaleSq = max(vec3(
        dot(furIm[0], furIm[0]),
        dot(furIm[1], furIm[1]),
        dot(furIm[2], furIm[2])
      ), vec3(1e-6));
      furLocalNrm = furIm * (furLocalNrm / furImScaleSq);
      furLocalFlow = furIm * furLocalFlow;
    #endif
    mat3 furM3 = mat3(modelMatrix);
    vec3 furMScaleSq = max(vec3(
      dot(furM3[0], furM3[0]),
      dot(furM3[1], furM3[1]),
      dot(furM3[2], furM3[2])
    ), vec3(1e-6));
    vFurWorldNormal = furM3 * (furLocalNrm / furMScaleSq);
    vFurWorldFlow   = furM3 * furLocalFlow;
    vFurWorldPos    = (modelMatrix * furLocalPos).xyz;
  }
`;

const FUR_FRAGMENT_GLSL = /* glsl */ `
  varying vec3 vFurWorldNormal;
  varying vec3 vFurWorldFlow;
  varying vec3 vFurWorldPos;
`;

const FUR_FRAGMENT_MAIN_GLSL = /* glsl */ `
  {
    // Linear-HDR Marschner-inspired double anisotropic highlight + velvety Fresnel fuzz (NaN-safe)
    vec3 nrm = vFurWorldNormal * inversesqrt(max(dot(vFurWorldNormal, vFurWorldNormal), 1e-8));
    vec3 worldFlow = vFurWorldFlow * inversesqrt(max(dot(vFurWorldFlow, vFurWorldFlow), 1e-8));
    vec3 rawTangent = worldFlow - nrm * dot(worldFlow, nrm);
    float rawLenSq = dot(rawTangent, rawTangent);
    vec3 fallbackAxis = abs(nrm.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 fallbackCross = cross(nrm, fallbackAxis);
    vec3 tangent = rawLenSq > 1e-6
      ? rawTangent * inversesqrt(rawLenSq)
      : fallbackCross * inversesqrt(max(dot(fallbackCross, fallbackCross), 1e-8));

    vec3 toCam    = cameraPosition - vFurWorldPos;
    vec3 viewDir  = toCam * inversesqrt(max(dot(toCam, toCam), 1e-8));
    vec3 keyDir   = uFurKeyDir * inversesqrt(max(dot(uFurKeyDir, uFurKeyDir), 1e-8));
    vec3 rimDir   = uFurRimDir * inversesqrt(max(dot(uFurRimDir, uFurRimDir), 1e-8));
    vec3 sumKey   = viewDir + keyDir;
    vec3 sumRim   = viewDir + rimDir;
    vec3 halfKey  = sumKey * inversesqrt(max(dot(sumKey, sumKey), 1e-8));
    vec3 halfRim  = sumRim * inversesqrt(max(dot(sumRim, sumRim), 1e-8));

    // Primary R cuticle lobe (shifted toward root) and secondary TRT cortex lobe (shifted toward tip)
    vec3 rawT1 = tangent - nrm * 0.09;
    vec3 rawT2 = tangent + nrm * 0.15;
    vec3 t1 = rawT1 * inversesqrt(max(dot(rawT1, rawT1), 1e-8));
    vec3 t2 = rawT2 * inversesqrt(max(dot(rawT2, rawT2), 1e-8));

    float TdotH1 = clamp(dot(t1, halfKey), -1.0, 1.0);
    float TdotH2 = clamp(dot(t2, halfKey), -1.0, 1.0);
    float TdotHR = clamp(dot(t1, halfRim), -1.0, 1.0);

    float sinTH1 = sqrt(max(0.0, 1.0 - TdotH1 * TdotH1));
    float sinTH2 = sqrt(max(0.0, 1.0 - TdotH2 * TdotH2));
    float sinTHR = sqrt(max(0.0, 1.0 - TdotHR * TdotHR));

    float keyNdotL = dot(nrm, keyDir);
    float rimNdotL = dot(nrm, rimDir);
    float keyFacing = smoothstep(-0.22, 0.62, keyNdotL);
    float rimFacing = smoothstep(-0.18, 0.72, rimNdotL);
    float viewFacing = clamp(abs(dot(viewDir, nrm)), 0.0, 1.0);
    float graze = pow(1.0 - viewFacing, 2.75);

    float specExp = max(18.0, uFurAnisotropy);
    float specScale = clamp(uFurSpecIntensity, 0.0, 0.20);
    float anisoPrimary   = pow(sinTH1, specExp) * specScale * keyFacing;
    float anisoSecondary = pow(sinTH2, max(10.0, specExp * 0.45)) * specScale * 0.52 * keyFacing;
    float anisoRim       = pow(sinTHR, max(14.0, specExp * 0.58)) * specScale * 0.48 * rimFacing;

    // Dorsal-to-ventral coat richness + cylindrical velvet flank roll-off in linear HDR space
    float dorsalFactor = clamp(nrm.y * 0.5 + 0.5, 0.0, 1.0);
    vec3 fiberTint = mix(uFurRootColor, uFurTipColor, dorsalFactor);
    float coatLuma = dot(fiberTint, vec3(0.2126, 0.7152, 0.0722));
    float paleMask = smoothstep(0.18, 0.58, coatLuma);
    float cylRollOff = mix(0.74, 1.05, pow(viewFacing, 0.58));

    // Keep dark-coat cuticle sheen sleek warm-sable rather than chalky grey glare,
    // while giving pale coats creamy ivory silkiness and soft backlit silhouette fuzz.
    vec3 darkCuticle = fiberTint * 1.85 + vec3(0.016, 0.014, 0.014);
    vec3 paleCuticle = mix(fiberTint, vec3(0.95, 0.93, 0.89), 0.42);
    vec3 cuticleColor = mix(darkCuticle, paleCuticle, paleMask);

    float litHemisphere = smoothstep(-0.35, 0.65, keyNdotL * 0.7 + rimNdotL * 0.3);
    vec3 velvetFuzz = mix(
      fiberTint * 1.45 + vec3(0.012, 0.011, 0.012),
      fiberTint * 0.88 + vec3(0.08, 0.075, 0.070),
      paleMask
    ) * graze * (0.20 + 0.80 * litHemisphere) * (specScale * 1.45 + 0.018);

    vec3 sheenCuticle = cuticleColor * (anisoPrimary * 0.95 + anisoRim * 0.65);
    vec3 sheenCortex  = fiberTint * anisoSecondary;

    gl_FragColor.rgb = gl_FragColor.rgb
      * mix(vec3(1.0), fiberTint * (1.0 / max(coatLuma, 0.08)) * clamp(coatLuma, 0.08, 1.0), 0.08)
      * mix(1.0, cylRollOff, 0.50 + 0.38 * paleMask)
      + sheenCuticle + sheenCortex + velvetFuzz;
  }
`;

// ── 2. Subsurface Scatter ────────────────────────────────────
const SSS_UNIFORMS_GLSL = /* glsl */ `
  uniform vec3  uSSSColor;
  uniform float uSSSThickness;
  uniform float uSSSDistortion;
  uniform float uSSSWrap;
  uniform float uSSSBacklight;
  uniform vec3  uSSSKeyDir;
  uniform vec3  uSSSRimDir;
`;

const SSS_VERTEX_GLSL = /* glsl */ `
  varying vec3 vSSSWorldNormal;
  varying vec3 vSSSWorldPos;
`;

const SSS_VERTEX_MAIN_GLSL = /* glsl */ `
  {
    vec4 sssLocalPos = vec4(position, 1.0);
    vec3 sssLocalNrm = objectNormal;
    #ifdef USE_INSTANCING
      sssLocalPos = instanceMatrix * sssLocalPos;
      mat3 sssIm = mat3(instanceMatrix);
      vec3 sssImScaleSq = max(vec3(
        dot(sssIm[0], sssIm[0]),
        dot(sssIm[1], sssIm[1]),
        dot(sssIm[2], sssIm[2])
      ), vec3(1e-6));
      sssLocalNrm = sssIm * (sssLocalNrm / sssImScaleSq);
    #endif
    mat3 sssM3 = mat3(modelMatrix);
    vec3 sssMScaleSq = max(vec3(
      dot(sssM3[0], sssM3[0]),
      dot(sssM3[1], sssM3[1]),
      dot(sssM3[2], sssM3[2])
    ), vec3(1e-6));
    vSSSWorldNormal = sssM3 * (sssLocalNrm / sssMScaleSq);
    vSSSWorldPos    = (modelMatrix * sssLocalPos).xyz;
  }
`;

const SSS_FRAGMENT_GLSL = /* glsl */ `
  varying vec3 vSSSWorldNormal;
  varying vec3 vSSSWorldPos;
`;

const SSS_FRAGMENT_MAIN_GLSL = /* glsl */ `
  {
    vec3 toCam    = cameraPosition - vSSSWorldPos;
    vec3 viewDir  = toCam * inversesqrt(max(dot(toCam, toCam), 1e-8));
    vec3 lightDir = uSSSKeyDir * inversesqrt(max(dot(uSSSKeyDir, uSSSKeyDir), 1e-8));
    vec3 rimDir   = uSSSRimDir * inversesqrt(max(dot(uSSSRimDir, uSSSRimDir), 1e-8));
    vec3 nrm      = vSSSWorldNormal * inversesqrt(max(dot(vSSSWorldNormal, vSSSWorldNormal), 1e-8));

    // Dual-sided safe normal for thin cartilage pinnae viewed from front or back
    vec3 faceNrm = gl_FrontFacing ? nrm : -nrm;

    // Terminator-focused wrap scatter (warms shadow transitions in linear HDR space)
    float NdotL = dot(faceNrm, lightDir);
    float wrapDenom = max(0.001, 1.0 + uSSSWrap);
    float wrapDiffuse = max(0.0, (NdotL + uSSSWrap) / wrapDenom);
    float terminatorBand = max(0.0, wrapDiffuse - max(0.0, NdotL)) * 1.25;

    // Thin silhouettes transmit more light than thick centers
    float viewDotNrm = abs(dot(viewDir, faceNrm));
    float thinness = 1.0 - smoothstep(0.06, 0.86, viewDotNrm);

    float skinLuma = clamp(dot(uSSSColor, vec3(0.2126, 0.7152, 0.0722)), 0.03, 1.0);
    vec3 vascularTone = mix(
      uSSSColor,
      vec3(0.72, 0.14, 0.10) * (0.28 + 0.72 * sqrt(skinLuma)),
      0.44
    );

    vec3 scatter = mix(uSSSColor, vascularTone, 0.35) * terminatorBand * uSSSThickness * 0.42;

    // Key + Rim back-light transmission through thin vascularized tissue (ears, paws, tail)
    vec3 rawKeyScatter = lightDir + faceNrm * uSSSDistortion;
    vec3 keyScatterDir = rawKeyScatter * inversesqrt(max(dot(rawKeyScatter, rawKeyScatter), 1e-8));
    float backKey = pow(max(0.0, dot(viewDir, -keyScatterDir)), 3.2);

    vec3 rawRimScatter = rimDir + faceNrm * uSSSDistortion;
    vec3 rimScatterDir = rawRimScatter * inversesqrt(max(dot(rawRimScatter, rawRimScatter), 1e-8));
    float backRim = pow(max(0.0, dot(viewDir, -rimScatterDir)), 3.4) * 0.58;

    float transmitTerm = (backKey + backRim) * (0.36 + 0.64 * thinness) * uSSSThickness;
    scatter += vascularTone * transmitTerm * uSSSBacklight * 0.56;

    gl_FragColor.rgb += scatter;
  }
`;

// ── 3. Micro-Detail Normal (Object-Space Smooth 3D Gradient Noise + fwidth AA) ─
const MICRO_UNIFORMS_GLSL = /* glsl */ `
  uniform float uMicroScale;
  uniform float uMicroStrength;
`;

const MICRO_VERTEX_GLSL = /* glsl */ `
  varying vec3 vMicroWorldPos;
`;

const MICRO_VERTEX_MAIN_GLSL = /* glsl */ `
  {
    // Evaluate micro-detail in object/local space so pores and fine pelage
    // grain stay anchored to moving subjects without world-space swimming.
    vec4 microLocalPos = vec4(position, 1.0);
    #ifdef USE_INSTANCING
      microLocalPos = instanceMatrix * microLocalPos;
    #endif
    vMicroWorldPos = microLocalPos.xyz;
  }
`;

const MICRO_FRAGMENT_GLSL = /* glsl */ `
  varying vec3 vMicroWorldPos;

  float annolidHash31(vec3 p) {
    p = fract(p * vec3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.x + p.y) * p.z);
  }

  float annolidValueNoise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = annolidHash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = annolidHash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = annolidHash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = annolidHash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = annolidHash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = annolidHash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = annolidHash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = annolidHash31(i + vec3(1.0, 1.0, 1.0));
    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    float nxy0 = mix(nx00, nx10, u.y);
    float nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
  }
`;

// Injected BEFORE lighting so smooth filtered noise perturbs the shading normal cleanly
const MICRO_FRAGMENT_PRENORMAL_GLSL = /* glsl */ `
  {
    vec3 lp = vMicroWorldPos * (uMicroScale * 0.32);
    // Automatic screen-space derivative fade prevents sub-pixel salt-and-pepper shimmer
    vec3 fw = fwidth(lp);
    float filterAA = 1.0 / (1.0 + dot(fw, fw) * 2.2);
    float effStrength = uMicroStrength * filterAA;
    if (effStrength > 1e-4) {
      float eps = 0.25;
      float c0 = annolidValueNoise3D(lp);
      float gx = annolidValueNoise3D(lp + vec3(eps, 0.0, 0.0)) - c0;
      float gy = annolidValueNoise3D(lp + vec3(0.0, eps, 0.0)) - c0;
      float gz = annolidValueNoise3D(lp + vec3(0.0, 0.0, eps)) - c0;
      vec3 grad = vec3(gx, gy, gz) * (1.6 * effStrength);
      // Tangential perturbation preserves surface silhouette curvature
      vec3 microPerturb = grad - normal * dot(grad, normal);
      vec3 perturbedNormal = normal + microPerturb;
      normal = perturbedNormal * inversesqrt(max(dot(perturbedNormal, perturbedNormal), 1e-8));
    }
  }
`;

// ── 4. Contact AO ────────────────────────────────────────────
const AO_UNIFORMS_GLSL = /* glsl */ `
  uniform float uAOGroundY;
  uniform float uAORadius;
  uniform float uAOIntensity;
  uniform vec3  uAOColor;
`;

const AO_VERTEX_GLSL = /* glsl */ `
  varying float vAOWorldY;
  varying float vAOWorldNormalY;
`;

const AO_VERTEX_MAIN_GLSL = /* glsl */ `
  {
    vec4 aoLocalPos = vec4(position, 1.0);
    vec3 aoLocalNrm = objectNormal;
    #ifdef USE_INSTANCING
      aoLocalPos = instanceMatrix * aoLocalPos;
      mat3 aoIm = mat3(instanceMatrix);
      aoLocalNrm = aoIm * aoLocalNrm;
    #endif
    vAOWorldY = (modelMatrix * aoLocalPos).y;
    vec3 aoWorldNrm = mat3(modelMatrix) * aoLocalNrm;
    vAOWorldNormalY = aoWorldNrm.y * inversesqrt(max(dot(aoWorldNrm, aoWorldNrm), 1e-8));
  }
`;

const AO_FRAGMENT_GLSL = /* glsl */ `
  varying float vAOWorldY;
  varying float vAOWorldNormalY;
`;

const AO_FRAGMENT_MAIN_GLSL = /* glsl */ `
  {
    // Height + underside-weighted ambient occlusion near arena floor in linear HDR space
    float groundDist = max(0.0, vAOWorldY - uAOGroundY);
    float distFactor = smoothstep(0.0, max(1e-4, uAORadius), groundDist);
    float undersideWeight = mix(0.55, 1.0, clamp(-vAOWorldNormalY * 0.5 + 0.5, 0.0, 1.0));
    float occStrength = clamp(uAOIntensity, 0.0, 1.0) * undersideWeight;
    float ao = mix(1.0 - occStrength, 1.0, pow(distFactor, 0.65));
    gl_FragColor.rgb *= mix(uAOColor, vec3(1.0), ao);
  }
`;

// ── 4b. Spinal Flexure & Concertina Squash-and-Stretch ───────
export const SPINE_DEFORM_GLSL = /* glsl */ `
  uniform float uSpineBend;
  uniform float uSpineSCurve;
  uniform float uSpineArch;
  uniform float uAxialStretch;
  uniform float uSpineHalfLen;

  vec3 annolidDeformSpinePos(vec3 p, out float outPsi) {
    float L = max(0.5, uSpineHalfLen);
    float stretch = clamp(uAxialStretch, -0.22, 0.26);
    float bend = clamp(uSpineBend, -0.68, 0.68);
    float sCurve = clamp(uSpineSCurve, -0.28, 0.28);
    float arch = clamp(uSpineArch, -0.12, 0.20);
    float s = clamp(p.z / L, -1.25, 1.25);

    float waistBell = exp(-pow((s - 0.10) / 0.65, 2.0));
    float girthScale = inversesqrt(max(0.55, 1.0 + stretch * (0.55 + 0.45 * waistBell)));

    float zStretched = p.z * (1.0 + stretch);
    float z0 = -0.15 * L * (1.0 + stretch);
    float dz = zStretched - z0;
    float xi = s + 0.15;
    float xiClamped = clamp(xi, -1.0, 1.0);
    float phi = bend * xi * (0.62 + 0.38 * min(1.2, abs(xi)))
      + sCurve * sin(3.14159265 * xiClamped);

    float absPhi = abs(phi);
    float sinc = absPhi > 1e-4 ? (sin(phi) / phi) : (1.0 - (phi * phi) / 6.0);
    float oneMinusCosOverPhi = absPhi > 1e-4 ? ((1.0 - cos(phi)) / phi) : (0.5 * phi);

    float xc = dz * oneMinusCosOverPhi;
    float zc = z0 + dz * sinc;
    float psi = phi * 0.88;
    outPsi = psi;
    float cosPsi = cos(psi);
    float sinPsi = sin(psi);
    float xScaled = p.x * girthScale;

    float archBell = exp(-pow((s + 0.05) / 0.55, 2.0));
    return vec3(
      xc + xScaled * cosPsi,
      p.y * (1.0 - 0.24 * stretch) + arch * archBell,
      zc - xScaled * sinPsi
    );
  }

  vec3 annolidTransformSpineNormal(vec3 n, vec3 baseLocalPos, float psi) {
    float L = max(0.5, uSpineHalfLen);
    float stretch = clamp(uAxialStretch, -0.22, 0.26);
    float arch = clamp(uSpineArch, -0.12, 0.20);
    float s = clamp(baseLocalPos.z / L, -1.25, 1.25);
    float archBell = exp(-pow((s + 0.05) / 0.55, 2.0));
    float dArchDz = arch * archBell * (-2.0 * (s + 0.05) / (0.3025 * L * (1.0 + stretch)));
    // Account for dorsal kyphotic arch slope before XZ yaw rotation
    vec3 pitched = vec3(n.x, n.y, n.z - n.y * dArchDz);
    float cN = cos(psi);
    float sN = sin(psi);
    vec3 rotated = vec3(
      pitched.x * cN + pitched.z * sN,
      pitched.y,
      -pitched.x * sN + pitched.z * cN
    );
    return rotated * inversesqrt(max(dot(rotated, rotated), 1e-8));
  }
`;

const SPINE_DEFAULTNORMAL_REPLACE_GLSL = /* glsl */ `
  vec3 transformedNormal = objectNormal;
  #ifdef USE_TANGENT
    vec3 transformedTangent = objectTangent;
  #endif
  #ifdef USE_BATCHING
    mat3 bm = mat3( batchingMatrix );
    transformedNormal /= vec3( dot( bm[ 0 ], bm[ 0 ] ), dot( bm[ 1 ], bm[ 1 ] ), dot( bm[ 2 ], bm[ 2 ] ) );
    transformedNormal = bm * transformedNormal;
    #ifdef USE_TANGENT
      transformedTangent = bm * transformedTangent;
    #endif
  #endif
  #ifdef USE_INSTANCING
    mat3 im = mat3( instanceMatrix );
    transformedNormal /= max(vec3( dot( im[ 0 ], im[ 0 ] ), dot( im[ 1 ], im[ 1 ] ), dot( im[ 2 ], im[ 2 ] ) ), vec3(1e-6));
    transformedNormal = im * transformedNormal;
    #ifdef USE_TANGENT
      transformedTangent = im * transformedTangent;
    #endif
  #endif
  vec3 annolidBaseLocalPos = transformed;
  #ifdef USE_INSTANCING
    annolidBaseLocalPos = ( instanceMatrix * vec4( transformed, 1.0 ) ).xyz;
  #endif
  float annolidNormPsi = 0.0;
  annolidDeformSpinePos( annolidBaseLocalPos, annolidNormPsi );
  vec3 annolidSpineLocalNormal = annolidTransformSpineNormal( transformedNormal, annolidBaseLocalPos, annolidNormPsi );
  transformedNormal = normalMatrix * annolidSpineLocalNormal;
  #ifdef FLIP_SIDED
    transformedNormal = - transformedNormal;
  #endif
  #ifdef USE_TANGENT
    transformedTangent = ( modelViewMatrix * vec4( transformedTangent, 0.0 ) ).xyz;
    #ifdef FLIP_SIDED
      transformedTangent = - transformedTangent;
    #endif
  #endif
`;

const SPINE_PROJECT_REPLACE_GLSL = /* glsl */ `
  vec4 mvPosition = vec4( transformed, 1.0 );
  #ifdef USE_BATCHING
    mvPosition = batchingMatrix * mvPosition;
  #endif
  #ifdef USE_INSTANCING
    mvPosition = instanceMatrix * mvPosition;
  #endif
  vec3 annolidPreDeformLocalPos = mvPosition.xyz;
  float annolidSpinePsi = 0.0;
  mvPosition.xyz = annolidDeformSpinePos( mvPosition.xyz, annolidSpinePsi );
  vec3 annolidDeformedLocalPos = mvPosition.xyz;
  mvPosition = modelViewMatrix * mvPosition;
  gl_Position = projectionMatrix * mvPosition;
`;

const SPINE_WORLDPOS_POST_GLSL = /* glsl */ `
  #if defined( USE_ENVMAP ) || defined( DISTANCE ) || defined ( USE_SHADOWMAP ) || defined ( USE_TRANSMISSION ) || NUM_SPOT_LIGHT_COORDS > 0
    worldPosition = modelMatrix * vec4( annolidDeformedLocalPos, 1.0 );
  #endif
`;

// ── 5. Post-Processing Quad (Vogel-Disk DoF + ACES + sRGB + Clean Grain) ─
const POST_VERTEX_GLSL = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position, 1.0);
  }
`;

const POST_FRAGMENT_GLSL = /* glsl */ `
  uniform sampler2D tDiffuse;
  uniform sampler2D tDepth;
  uniform float uTime;
  uniform float uVigIntensity;
  uniform float uVigSoftness;
  uniform float uGrainStrength;
  uniform float uSaturation;
  uniform float uBrightness;

  uniform float uCameraNear;
  uniform float uCameraFar;
  uniform float uFocusDistance;
  uniform float uAperture;
  uniform float uOutputSRGB;
  uniform vec2 uResolution;
  uniform float uDenoiseStrength;
  uniform float uDenoiseEdgeSharpness;
  uniform float uSpecGlint;

  varying vec2 vUv;

  #include <packing>

  vec3 annolidLinearToSRGB(vec3 value) {
    vec3 clamped = max(value, vec3(0.0));
    return mix(
      pow(clamped, vec3(0.41666)) * 1.055 - vec3(0.055),
      clamped * 12.92,
      vec3(lessThanEqual(clamped, vec3(0.0031308)))
    );
  }

  float getLinearDepth(vec2 uv) {
    float fragCoordZ = texture2D(tDepth, uv).x;
    float viewZ = perspectiveDepthToViewZ(fragCoordZ, uCameraNear, uCameraFar);
    return viewZToOrthographicDepth(viewZ, uCameraNear, uCameraFar);
  }

  float annolidInterleavedGradientNoise(vec2 pixelCoord) {
    return fract(52.9829189 * fract(dot(pixelCoord, vec2(0.06711056, 0.00583715))));
  }

  void main() {
    float d = getLinearDepth(vUv);

    // CoC (Circle of Confusion) around the active focus plane
    float coc = clamp(abs(d - uFocusDistance) * uAperture, 0.0, 1.0);

    vec2 dir = vUv - 0.5;
    float dist = length(dir);
    vec2 caOffset = dir * (dist * 0.0014); // Subtle edge-weighted lateral chromatic dispersion

    // Center sample in linear HDR space
    vec3 centerRGB = vec3(
      texture2D(tDiffuse, clamp(vUv - caOffset, 0.0, 1.0)).r,
      texture2D(tDiffuse, vUv).g,
      texture2D(tDiffuse, clamp(vUv + caOffset, 0.0, 1.0)).b
    );

    // Depth- and luma-guided cross-bilateral stochastic denoiser
    // (inspired by Gaussian-Splat-Lite's real-time stochastic denoise pass).
    // Strictly energy-preserving: melts stochastic splat dither into velvety fur
    // while keeping silhouettes, whiskers, and eye catchlights razor-sharp.
    vec2 safeResAll = max(uResolution, vec2(1.0));
    vec2 texelAll = 1.0 / safeResAll;
    if (uDenoiseStrength > 0.005 || uSpecGlint > 0.005) {
      float cLuma = dot(centerRGB, vec3(0.2126, 0.7152, 0.0722));
      vec3 denSum = centerRGB;
      float denW = 1.0;
      vec3 glintSum = vec3(0.0);
      float denAngle = annolidInterleavedGradientNoise(gl_FragCoord.xy) * 1.5707963;
      float ca = cos(denAngle);
      float sa = sin(denAngle);
      mat2 rot2 = mat2(ca, -sa, sa, ca);
      float edgeSharp = max(4.0, uDenoiseEdgeSharpness);

      for (int k = 0; k < 8; k++) {
        float fk = float(k);
        float ring = k < 4 ? 1.05 : 1.95;
        float baseAng = (mod(fk, 4.0) * 1.5707963) + (k < 4 ? 0.0 : 0.7853981);
        vec2 dir2 = rot2 * vec2(cos(baseAng), sin(baseAng)) * ring;
        vec2 suv = clamp(vUv + dir2 * texelAll, 0.0, 1.0);
        vec3 sRGB = texture2D(tDiffuse, suv).rgb;
        float sLuma = dot(sRGB, vec3(0.2126, 0.7152, 0.0722));

        if (uDenoiseStrength > 0.005) {
          float sd = getLinearDepth(suv);
          float depthDiff = abs(sd - d);
          float lumaDiff = abs(sLuma - cLuma);
          float spatialW = exp(-ring * ring * 0.28);
          float depthW = exp(-depthDiff * 420.0);
          float rangeW = exp(-lumaDiff * edgeSharp);
          float w = spatialW * depthW * rangeW;
          denSum += sRGB * w;
          denW += w;
        }
        if (uSpecGlint > 0.005) {
          float hi = max(0.0, sLuma - 1.08);
          glintSum += sRGB * (hi / max(sLuma, 1e-4)) * (k < 4 ? 0.16 : 0.08);
        }
      }
      if (uDenoiseStrength > 0.005) {
        centerRGB = mix(
          centerRGB,
          denSum / max(denW, 1e-5),
          clamp(uDenoiseStrength, 0.0, 1.0)
        );
      }
      if (uSpecGlint > 0.005) {
        centerRGB += glintSum * clamp(uSpecGlint, 0.0, 0.5);
      }
    }

    vec3 colorSum = centerRGB;
    float weightSum = 1.0;

    // 12-tap Vogel-disk golden-angle spiral DoF (smooth bokeh, 1 RGB read per tap)
    if (coc > 0.015) {
      vec2 safeRes = max(uResolution, vec2(1.0));
      vec2 texel = 1.0 / safeRes;
      float radius = coc * max(5.0, min(safeRes.x, safeRes.y) * 0.011);
      vec2 tRad = texel * radius;
      float rotSeed = annolidInterleavedGradientNoise(gl_FragCoord.xy) * 6.2831853;
      const float GOLDEN_ANGLE = 2.39996323;

      for (int i = 0; i < 12; i++) {
        float fi = float(i) + 0.5;
        float rNorm = sqrt(fi / 12.0);
        float theta = fi * GOLDEN_ANGLE + rotSeed;
        vec2 suv = clamp(vUv + vec2(cos(theta), sin(theta)) * (tRad * rNorm), 0.0, 1.0);

        float sd = getLinearDepth(suv);
        float w = 1.0;
        if (sd < d) {
          float sampleCoc = abs(sd - uFocusDistance) * uAperture;
          w = clamp(sampleCoc * 10.0, 0.0, 1.0);
        }

        colorSum += texture2D(tDiffuse, suv).rgb * w;
        weightSum += w;
      }
    }

    // Apply renderer tone mapping (e.g. ACESFilmic) + IEC 61966-2-1 sRGB OETF
    gl_FragColor = vec4(max(colorSum / max(weightSum, 1e-5), vec3(0.0)), 1.0);
    #include <tonemapping_fragment>
    if (uOutputSRGB > 0.5) {
      gl_FragColor.rgb = annolidLinearToSRGB(gl_FragColor.rgb);
    }

    // ── Vignette (in display space) ──
    float vig = 1.0 - smoothstep(0.34, 0.34 + max(1e-4, uVigSoftness), dist) * uVigIntensity;
    gl_FragColor.rgb *= vig;

    // ── Saturation & Brightness adjustment ──
    float luma = dot(gl_FragColor.rgb, vec3(0.2126, 0.7152, 0.0722));
    gl_FragColor.rgb = mix(vec3(luma), gl_FragColor.rgb, uSaturation) * uBrightness;

    // ── Resolution-independent Film Grain (no UV diagonal banding) ──
    float timeJitter = fract(uTime * 1.6180339) * 17.0;
    float grain = annolidInterleavedGradientNoise(gl_FragCoord.xy + vec2(timeJitter * 13.0, timeJitter * 29.0));
    gl_FragColor.rgb = clamp(gl_FragColor.rgb + (grain - 0.5) * uGrainStrength, 0.0, 1.0);
  }
`;


// ─────────────────────────────────────────────────────────────
// AnnolidShaders class
// ─────────────────────────────────────────────────────────────

export class AnnolidShaders {
    /**
     * @param {object} THREE — The Three.js module (import * as THREE from ...)
     */
    constructor(THREE) {
        this.THREE = THREE;
        this._applied = new WeakMap(); // Track per-material shader keys & live uniform refs
    }

    _ensureRecord(material) {
        if (!this._applied.has(material)) {
            this._applied.set(material, {
                keys: [],
                applied: Object.create(null),
                uniforms: Object.create(null),
                baseOnBeforeCompile: material.onBeforeCompile,
                baseCacheKey: material.customProgramCacheKey,
            });
        }
        return this._applied.get(material);
    }

    // ─── Internal: chain onBeforeCompile with unique program cache key ───
    _chainCompile(material, key, compileFn) {
        const record = this._ensureRecord(material);
        if (record.applied[key]) return; // Already applied

        record.applied[key] = true;
        record.keys.push(key);

        const prevCompile = material.onBeforeCompile;
        material.onBeforeCompile = (shader, renderer) => {
            if (prevCompile) prevCompile(shader, renderer);
            compileFn(shader, record.uniforms);
        };

        const baseCacheKey = record.baseCacheKey;
        const signature = record.keys.join('+');
        material.customProgramCacheKey = function () {
            const prefix = typeof baseCacheKey === 'function' ? baseCacheKey.call(this) : '';
            return `${prefix}|annolid:${signature}`;
        };

        // Force recompilation
        material.needsUpdate = true;
    }

    /**
     * Return tracked uniform objects for a material, or null if none applied.
     */
    getUniforms(material) {
        return this._applied.get(material)?.uniforms ?? null;
    }

    /**
     * Update live uniform values on an already-configured material without recompiling.
     */
    updateUniforms(material, values = {}) {
        const uniforms = this.getUniforms(material);
        if (!uniforms || !values) return false;
        let updated = false;
        for (const [name, nextVal] of Object.entries(values)) {
            const target = uniforms[name];
            if (!target || nextVal === undefined) continue;
            if (target.value?.isColor && Array.isArray(nextVal)) {
                target.value.setRGB(nextVal[0], nextVal[1], nextVal[2]);
                updated = true;
            } else if (target.value?.isVector3 && Array.isArray(nextVal)) {
                target.value.set(nextVal[0], nextVal[1], nextVal[2]);
                updated = true;
            } else if (target.value?.isVector3 && nextVal?.isVector3) {
                target.value.copy(nextVal);
                updated = true;
            } else {
                target.value = nextVal;
                updated = true;
            }
        }
        return updated;
    }

    // ─── Internal: inject GLSL into shader source ─────────────
    static _inject(source, anchor, chunk, position = 'after') {
        if (!source.includes(anchor)) {
            console.warn(`[AnnolidShaders] anchor not found: "${anchor}"`);
            return source;
        }
        if (position === 'before') {
            return source.replace(anchor, chunk + '\n' + anchor);
        }
        return source.replace(anchor, anchor + '\n' + chunk);
    }

    /**
     * Inject a linear-HDR post-lighting fragment chunk BEFORE tone mapping & sRGB
     * encoding (and before fog). Falls back to `#include <dithering_fragment>` for
     * lightweight mock shaders in unit tests.
     */
    static _injectLinearPostLight(source, chunk) {
        if (source.includes('#include <tonemapping_fragment>')) {
            return AnnolidShaders._inject(
                source,
                '#include <tonemapping_fragment>',
                chunk,
                'before'
            );
        }
        return AnnolidShaders._inject(source, '#include <dithering_fragment>', chunk, 'after');
    }

    _makeUnitVec3(arr, fallback) {
        const src = Array.isArray(arr) ? arr : fallback;
        const vec = new this.THREE.Vector3(src[0] ?? fallback[0], src[1] ?? fallback[1], src[2] ?? fallback[2]);
        if (vec.lengthSq() < 1e-8) vec.set(fallback[0], fallback[1], fallback[2]);
        return vec.normalize();
    }

    // ═══════════════════════════════════════════════════════════
    // 1. FUR / HAIR ANISOTROPIC SHADER
    // ═══════════════════════════════════════════════════════════
    /**
     * @param {MeshStandardMaterial|MeshPhysicalMaterial} material
     * @param {object} opts
     * @param {number[]} opts.rootColor  — RGB [0-1] for strand root
     * @param {number[]} opts.tipColor   — RGB [0-1] for strand tip
     * @param {number}   opts.anisotropy — Specular exponent (20-200)
     * @param {number}   opts.specIntensity — Highlight brightness (0-0.2)
     * @param {number[]} [opts.flowDirection] — Tangent flow direction [x,y,z] (alias: opts.flowDir)
     * @param {number[]} [opts.keyDir] — World key-light direction [x,y,z]
     * @param {number[]} [opts.rimDir] — World rim-light direction [x,y,z]
     */
    applyFurShader(material, opts = {}) {
        const rootColor = opts.rootColor ?? [0.15, 0.12, 0.10];
        const tipColor = opts.tipColor ?? [0.35, 0.30, 0.28];
        const aniso = opts.anisotropy ?? 80.0;
        const specI = opts.specIntensity ?? 0.4;
        const flowVec = this._makeUnitVec3(opts.flowDirection ?? opts.flowDir, [0.0, 0.0, -1.0]);
        const keyVec = this._makeUnitVec3(opts.keyDir, [-0.26, 0.92, 0.28]);
        const rimVec = this._makeUnitVec3(opts.rimDir, [0.42, 0.62, -0.66]);

        const record = this._ensureRecord(material);
        if (!record.applied.fur) {
            record.uniforms.uFurRootColor = { value: new this.THREE.Color(...rootColor) };
            record.uniforms.uFurTipColor = { value: new this.THREE.Color(...tipColor) };
            record.uniforms.uFurAnisotropy = { value: aniso };
            record.uniforms.uFurSpecIntensity = { value: specI };
            record.uniforms.uFurFlowDir = { value: flowVec };
            record.uniforms.uFurKeyDir = { value: keyVec };
            record.uniforms.uFurRimDir = { value: rimVec };
        }

        this._chainCompile(material, 'fur', (shader, uniforms) => {
            shader.uniforms.uFurRootColor = uniforms.uFurRootColor;
            shader.uniforms.uFurTipColor = uniforms.uFurTipColor;
            shader.uniforms.uFurAnisotropy = uniforms.uFurAnisotropy;
            shader.uniforms.uFurSpecIntensity = uniforms.uFurSpecIntensity;
            shader.uniforms.uFurFlowDir = uniforms.uFurFlowDir;
            shader.uniforms.uFurKeyDir = uniforms.uFurKeyDir;
            shader.uniforms.uFurRimDir = uniforms.uFurRimDir;

            shader.vertexShader = AnnolidShaders._inject(
                shader.vertexShader,
                'void main() {',
                FUR_UNIFORMS_GLSL + FUR_VERTEX_GLSL,
                'before'
            );
            shader.vertexShader = AnnolidShaders._inject(
                shader.vertexShader,
                '#include <worldpos_vertex>',
                FUR_VERTEX_MAIN_GLSL
            );

            shader.fragmentShader = AnnolidShaders._inject(
                shader.fragmentShader,
                'void main() {',
                FUR_UNIFORMS_GLSL + FUR_FRAGMENT_GLSL,
                'before'
            );
            shader.fragmentShader = AnnolidShaders._injectLinearPostLight(
                shader.fragmentShader,
                FUR_FRAGMENT_MAIN_GLSL
            );
        });

        return material;
    }

    // ═══════════════════════════════════════════════════════════
    // 2. SUBSURFACE SCATTER SHADER
    // ═══════════════════════════════════════════════════════════
    /**
     * @param {MeshStandardMaterial|MeshPhysicalMaterial} material
     * @param {object} opts
     * @param {number[]} opts.scatterColor — RGB scatter color [0-1]
     * @param {number}   opts.thickness    — Material thickness factor
     * @param {number}   opts.distortion   — Normal distortion for backlight
     * @param {number}   opts.wrap         — Wrap-diffuse amount (0-1)
     * @param {number}   opts.backlight    — Back-light transmission strength
     * @param {number[]} [opts.keyDir]     — World key-light direction [x,y,z]
     * @param {number[]} [opts.rimDir]     — World rim-light direction [x,y,z]
     */
    applySSSShader(material, opts = {}) {
        const scatterColor = opts.scatterColor ?? [0.8, 0.3, 0.25];
        const thickness = opts.thickness ?? 0.5;
        const distortion = opts.distortion ?? 0.2;
        const wrap = opts.wrap ?? 0.5;
        const backlight = opts.backlight ?? 0.6;
        const keyVec = this._makeUnitVec3(opts.keyDir, [-0.26, 0.92, 0.28]);
        const rimVec = this._makeUnitVec3(opts.rimDir, [0.42, 0.62, -0.66]);

        const record = this._ensureRecord(material);
        if (!record.applied.sss) {
            record.uniforms.uSSSColor = { value: new this.THREE.Color(...scatterColor) };
            record.uniforms.uSSSThickness = { value: thickness };
            record.uniforms.uSSSDistortion = { value: distortion };
            record.uniforms.uSSSWrap = { value: wrap };
            record.uniforms.uSSSBacklight = { value: backlight };
            record.uniforms.uSSSKeyDir = { value: keyVec };
            record.uniforms.uSSSRimDir = { value: rimVec };
        }

        this._chainCompile(material, 'sss', (shader, uniforms) => {
            shader.uniforms.uSSSColor = uniforms.uSSSColor;
            shader.uniforms.uSSSThickness = uniforms.uSSSThickness;
            shader.uniforms.uSSSDistortion = uniforms.uSSSDistortion;
            shader.uniforms.uSSSWrap = uniforms.uSSSWrap;
            shader.uniforms.uSSSBacklight = uniforms.uSSSBacklight;
            shader.uniforms.uSSSKeyDir = uniforms.uSSSKeyDir;
            shader.uniforms.uSSSRimDir = uniforms.uSSSRimDir;

            shader.vertexShader = AnnolidShaders._inject(
                shader.vertexShader, 'void main() {',
                SSS_UNIFORMS_GLSL + SSS_VERTEX_GLSL, 'before'
            );
            shader.vertexShader = AnnolidShaders._inject(
                shader.vertexShader, '#include <worldpos_vertex>',
                SSS_VERTEX_MAIN_GLSL
            );

            shader.fragmentShader = AnnolidShaders._inject(
                shader.fragmentShader, 'void main() {',
                SSS_UNIFORMS_GLSL + SSS_FRAGMENT_GLSL, 'before'
            );
            shader.fragmentShader = AnnolidShaders._injectLinearPostLight(
                shader.fragmentShader,
                SSS_FRAGMENT_MAIN_GLSL
            );
        });

        return material;
    }

    // ═══════════════════════════════════════════════════════════
    // 3. MICRO-DETAIL NORMAL SHADER
    // ═══════════════════════════════════════════════════════════
    /**
     * @param {MeshStandardMaterial|MeshPhysicalMaterial} material
     * @param {object} opts
     * @param {number} opts.scale    — Object-space frequency of detail (5-200)
     * @param {number} opts.strength — Perturbation magnitude (0-0.5)
     */
    applyMicroDetail(material, opts = {}) {
        const scale = opts.scale ?? 40.0;
        const strength = opts.strength ?? 0.08;

        const record = this._ensureRecord(material);
        if (!record.applied.micro) {
            record.uniforms.uMicroScale = { value: scale };
            record.uniforms.uMicroStrength = { value: strength };
        }

        this._chainCompile(material, 'micro', (shader, uniforms) => {
            shader.uniforms.uMicroScale = uniforms.uMicroScale;
            shader.uniforms.uMicroStrength = uniforms.uMicroStrength;

            shader.vertexShader = AnnolidShaders._inject(
                shader.vertexShader, 'void main() {',
                MICRO_UNIFORMS_GLSL + MICRO_VERTEX_GLSL, 'before'
            );
            shader.vertexShader = AnnolidShaders._inject(
                shader.vertexShader, '#include <worldpos_vertex>',
                MICRO_VERTEX_MAIN_GLSL
            );

            shader.fragmentShader = AnnolidShaders._inject(
                shader.fragmentShader, 'void main() {',
                MICRO_UNIFORMS_GLSL + MICRO_FRAGMENT_GLSL, 'before'
            );
            shader.fragmentShader = AnnolidShaders._inject(
                shader.fragmentShader, '#include <normal_fragment_maps>',
                MICRO_FRAGMENT_PRENORMAL_GLSL
            );
        });

        return material;
    }

    // ═══════════════════════════════════════════════════════════
    // 4. CONTACT AO SHADER
    // ═══════════════════════════════════════════════════════════
    /**
     * @param {MeshStandardMaterial|MeshPhysicalMaterial} material
     * @param {object} opts
     * @param {number} opts.groundY   — World Y of ground plane (default 0)
     * @param {number} opts.radius    — AO falloff radius (default 1.5)
     * @param {number} opts.intensity — Darkening strength (0-1)
     * @param {number[]} opts.color   — AO tint color RGB [0-1]
     */
    applyContactAO(material, opts = {}) {
        const groundY = opts.groundY ?? 0.0;
        const radius = opts.radius ?? 1.5;
        const intensity = opts.intensity ?? 0.4;
        const color = opts.color ?? [0.02, 0.01, 0.0];

        const record = this._ensureRecord(material);
        if (!record.applied.ao) {
            record.uniforms.uAOGroundY = { value: groundY };
            record.uniforms.uAORadius = { value: radius };
            record.uniforms.uAOIntensity = { value: intensity };
            record.uniforms.uAOColor = { value: new this.THREE.Color(...color) };
        }

        this._chainCompile(material, 'ao', (shader, uniforms) => {
            shader.uniforms.uAOGroundY = uniforms.uAOGroundY;
            shader.uniforms.uAORadius = uniforms.uAORadius;
            shader.uniforms.uAOIntensity = uniforms.uAOIntensity;
            shader.uniforms.uAOColor = uniforms.uAOColor;

            shader.vertexShader = AnnolidShaders._inject(
                shader.vertexShader, 'void main() {',
                AO_UNIFORMS_GLSL + AO_VERTEX_GLSL, 'before'
            );
            shader.vertexShader = AnnolidShaders._inject(
                shader.vertexShader, '#include <worldpos_vertex>',
                AO_VERTEX_MAIN_GLSL
            );

            shader.fragmentShader = AnnolidShaders._inject(
                shader.fragmentShader, 'void main() {',
                AO_UNIFORMS_GLSL + AO_FRAGMENT_GLSL, 'before'
            );
            shader.fragmentShader = AnnolidShaders._injectLinearPostLight(
                shader.fragmentShader,
                AO_FRAGMENT_MAIN_GLSL
            );
        });

        return material;
    }

    // ═══════════════════════════════════════════════════════════
    // 4b. SPINAL FLEXURE & CONCERTINA SQUASH-AND-STRETCH SHADER
    // ═══════════════════════════════════════════════════════════
    applySpinalFlexShader(material, opts = {}) {
        const bend = opts.bend ?? 0.0;
        const sCurve = opts.sCurve ?? 0.0;
        const arch = opts.arch ?? 0.0;
        const stretch = opts.stretch ?? 0.0;
        const halfLen = opts.halfLen ?? 2.68;

        const record = this._ensureRecord(material);
        if (!record.applied.spine) {
            record.uniforms.uSpineBend = { value: bend };
            record.uniforms.uSpineSCurve = { value: sCurve };
            record.uniforms.uSpineArch = { value: arch };
            record.uniforms.uAxialStretch = { value: stretch };
            record.uniforms.uSpineHalfLen = { value: halfLen };
        }

        this._chainCompile(material, 'spine', (shader, uniforms) => {
            shader.uniforms.uSpineBend = uniforms.uSpineBend;
            shader.uniforms.uSpineSCurve = uniforms.uSpineSCurve;
            shader.uniforms.uSpineArch = uniforms.uSpineArch;
            shader.uniforms.uAxialStretch = uniforms.uAxialStretch;
            shader.uniforms.uSpineHalfLen = uniforms.uSpineHalfLen;

            shader.vertexShader = AnnolidShaders._inject(
                shader.vertexShader,
                'void main() {',
                SPINE_DEFORM_GLSL,
                'before'
            );
            if (
                shader.vertexShader.includes('#include <defaultnormal_vertex>')
                && shader.vertexShader.includes('#include <begin_vertex>')
            ) {
                const normalChunk = SPINE_DEFAULTNORMAL_REPLACE_GLSL.replace(
                    /transformed(\s*;|\s*,)/g,
                    'position$1'
                );
                shader.vertexShader = shader.vertexShader.replace(
                    '#include <defaultnormal_vertex>',
                    normalChunk
                );
            }
            if (shader.vertexShader.includes('#include <project_vertex>')) {
                shader.vertexShader = shader.vertexShader.replace(
                    '#include <project_vertex>',
                    SPINE_PROJECT_REPLACE_GLSL
                );
                if (shader.vertexShader.includes('#include <worldpos_vertex>')) {
                    shader.vertexShader = AnnolidShaders._inject(
                        shader.vertexShader,
                        '#include <worldpos_vertex>',
                        SPINE_WORLDPOS_POST_GLSL
                    );
                }
                const epilogue = [];
                const needsNormal = shader.vertexShader.includes('vFurWorldPos')
                    || shader.vertexShader.includes('vSSSWorldPos')
                    || shader.vertexShader.includes('vAOWorldNormalY');
                if (needsNormal) {
                    epilogue.push(`
                      {
                        vec3 spInstN = objectNormal;
                        #ifdef USE_INSTANCING
                          mat3 spIm = mat3(instanceMatrix);
                          vec3 spImScaleSq = max(vec3(
                            dot(spIm[0], spIm[0]),
                            dot(spIm[1], spIm[1]),
                            dot(spIm[2], spIm[2])
                          ), vec3(1e-6));
                          spInstN = spIm * (spInstN / spImScaleSq);
                        #endif
                        vec3 spRotN = annolidTransformSpineNormal(spInstN, annolidPreDeformLocalPos, annolidSpinePsi);
                        mat3 spM3 = mat3(modelMatrix);
                        vec3 spMScaleSq = max(vec3(
                          dot(spM3[0], spM3[0]),
                          dot(spM3[1], spM3[1]),
                          dot(spM3[2], spM3[2])
                        ), vec3(1e-6));
                        vec3 spWorldN = spM3 * (spRotN / spMScaleSq);
                        vec3 spWorldP = (modelMatrix * vec4(annolidDeformedLocalPos, 1.0)).xyz;
                        ${shader.vertexShader.includes('vFurWorldPos') ? `
                        vec3 spFlow = uFurFlowDir;
                        #ifdef USE_INSTANCING
                          spFlow = mat3(instanceMatrix) * spFlow;
                        #endif
                        float spCF = cos(annolidSpinePsi);
                        float spSF = sin(annolidSpinePsi);
                        vec3 spRotFlow = vec3(
                          spFlow.x * spCF + spFlow.z * spSF,
                          spFlow.y,
                          -spFlow.x * spSF + spFlow.z * spCF
                        );
                        vFurWorldNormal = spWorldN;
                        vFurWorldFlow   = spM3 * spRotFlow;
                        vFurWorldPos    = spWorldP;
                        ` : ''}
                        ${shader.vertexShader.includes('vSSSWorldPos') ? `
                        vSSSWorldNormal = spWorldN;
                        vSSSWorldPos    = spWorldP;
                        ` : ''}
                        ${shader.vertexShader.includes('vAOWorldY') ? `
                        vAOWorldY = spWorldP.y;
                        vAOWorldNormalY = spWorldN.y * inversesqrt(max(dot(spWorldN, spWorldN), 1e-8));
                        ` : ''}
                      }
                    `);
                } else if (shader.vertexShader.includes('vAOWorldY')) {
                    epilogue.push('vAOWorldY = (modelMatrix * vec4(annolidDeformedLocalPos, 1.0)).y;');
                }
                if (shader.vertexShader.includes('vMicroWorldPos')) {
                    epilogue.push('vMicroWorldPos = annolidDeformedLocalPos;');
                }
                if (epilogue.length > 0) {
                    shader.vertexShader = shader.vertexShader.replace(
                        /\}\s*$/,
                        `${epilogue.join('\n')}\n}`
                    );
                }
            }
        });

        return material;
    }

    // ═══════════════════════════════════════════════════════════
    // 5. POST-PROCESSING FULLSCREEN QUAD
    // ═══════════════════════════════════════════════════════════
    /**
     * Creates a post-processing setup: renders scene to a half-float HDR target,
     * applies renderer tone mapping + sRGB encoding, and adds subtle DoF, vignette & grain.
     *
     * @param {WebGLRenderer} renderer
     * @param {object} opts
     * @param {number} opts.vigIntensity  — Vignette darkness (0-1)
     * @param {number} opts.vigSoftness   — Vignette edge softness (0-1)
     * @param {number} opts.grainStrength — Film grain amount (0-0.1)
     * @param {number} opts.saturation    — Color saturation (0.5-1.5)
     * @param {number} opts.brightness    — Overall brightness multiplier
     * @returns {{ render, resize, uniforms, enabled, dispose }}
     */
    createPostProcessing(renderer, opts = {}) {
        const THREE = this.THREE;
        const vigI = opts.vigIntensity ?? 0.16;
        const vigS = opts.vigSoftness ?? 0.54;
        const grainS = opts.grainStrength ?? 0.004;
        const sat = opts.saturation ?? 1.0;
        const bright = opts.brightness ?? 1.0;
        const aperture = opts.aperture ?? 1.4;
        const denoiseStrength = opts.denoiseStrength ?? 0.0;
        const denoiseEdgeSharpness = opts.denoiseEdgeSharpness ?? 18.0;
        const specGlint = opts.specGlint ?? 0.0;
        const sizeScratch = new THREE.Vector2();

        const getPixelSize = () => {
            renderer.getSize(sizeScratch);
            const pr = renderer.getPixelRatio();
            return {
                width: Math.max(1, Math.round(sizeScratch.x * pr)),
                height: Math.max(1, Math.round(sizeScratch.y * pr)),
            };
        };

        const initial = getPixelSize();
        const renderTarget = new THREE.WebGLRenderTarget(
            initial.width,
            initial.height,
            { format: THREE.RGBAFormat, type: THREE.HalfFloatType }
        );
        renderTarget.depthTexture = new THREE.DepthTexture(initial.width, initial.height);
        renderTarget.depthTexture.type = THREE.UnsignedIntType;

        const postUniforms = {
            tDiffuse: { value: renderTarget.texture },
            tDepth: { value: renderTarget.depthTexture },
            uTime: { value: 0.0 },
            uVigIntensity: { value: vigI },
            uVigSoftness: { value: vigS },
            uGrainStrength: { value: grainS },
            uSaturation: { value: sat },
            uBrightness: { value: bright },
            uCameraNear: { value: 0.1 },
            uCameraFar: { value: 50.0 },
            uFocusDistance: { value: 0.05 },
            uAperture: { value: aperture },
            uOutputSRGB: { value: renderer.outputColorSpace === THREE.SRGBColorSpace ? 1.0 : 0.0 },
            uResolution: { value: new THREE.Vector2(initial.width, initial.height) },
            uDenoiseStrength: { value: denoiseStrength },
            uDenoiseEdgeSharpness: { value: denoiseEdgeSharpness },
            uSpecGlint: { value: specGlint }
        };

        const postMaterial = new THREE.ShaderMaterial({
            vertexShader: POST_VERTEX_GLSL,
            fragmentShader: POST_FRAGMENT_GLSL,
            uniforms: postUniforms,
            toneMapped: true,
            depthTest: false,
            depthWrite: false,
        });

        const postGeometry = new THREE.PlaneGeometry(2, 2);
        const postMesh = new THREE.Mesh(postGeometry, postMaterial);
        const postScene = new THREE.Scene();
        postScene.add(postMesh);

        const postCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

        let enabled = false;
        let lastSceneCalls = 0;
        let lastSceneTriangles = 0;

        return {
            /** Toggle post-processing on/off */
            get enabled() { return enabled; },
            set enabled(val) { enabled = Boolean(val); },

            /** Draw-call and triangle counts from the scene render pass (preserved across post quad pass) */
            get lastSceneCalls() { return lastSceneCalls; },
            get lastSceneTriangles() { return lastSceneTriangles; },

            /** Uniforms for live GUI tweaking */
            uniforms: postUniforms,

            /** Call this instead of renderer.render(scene, camera) */
            render(scene, camera, time = 0, focusTarget = null) {
                if (!enabled) {
                    renderer.render(scene, camera);
                    lastSceneCalls = renderer.info?.render?.calls ?? 0;
                    lastSceneTriangles = renderer.info?.render?.triangles ?? 0;
                    return;
                }
                postUniforms.uTime.value = time;
                postUniforms.uCameraNear.value = camera.near;
                postUniforms.uCameraFar.value = camera.far;
                postUniforms.uOutputSRGB.value = renderer.outputColorSpace === THREE.SRGBColorSpace ? 1.0 : 0.0;
                if (focusTarget && camera?.position) {
                    const span = Math.max(1e-4, camera.far - camera.near);
                    const focusWorldDist = camera.position.distanceTo(focusTarget);
                    postUniforms.uFocusDistance.value = THREE.MathUtils.clamp(
                        (focusWorldDist - camera.near) / span,
                        0.0,
                        1.0
                    );
                }

                // Render scene to offscreen linear HDR target
                renderer.setRenderTarget(renderTarget);
                renderer.render(scene, camera);
                lastSceneCalls = (renderer.info?.render?.calls ?? 0) + 1;
                lastSceneTriangles = (renderer.info?.render?.triangles ?? 0) + 2;
                renderer.setRenderTarget(null);
                // Render tone-mapped + sRGB-encoded post quad to screen
                renderer.render(postScene, postCamera);
            },

            /** Call on window or pixel-ratio resize */
            resize() {
                const next = getPixelSize();
                renderTarget.setSize(next.width, next.height);
                postUniforms.uResolution.value.set(next.width, next.height);
            },

            /** Cleanup */
            dispose() {
                renderTarget.dispose();
                postMaterial.dispose();
                postGeometry.dispose();
            }
        };
    }

    // ═══════════════════════════════════════════════════════════
    // UTILITY: Remove all shader effects from a material
    // ═══════════════════════════════════════════════════════════
    removeAllShaders(material) {
        const record = this._applied.get(material);
        if (record) {
            material.onBeforeCompile = record.baseOnBeforeCompile || (() => { });
            material.customProgramCacheKey = typeof record.baseCacheKey === 'function'
                ? record.baseCacheKey
                : function () { return ''; };
            this._applied.delete(material);
        } else {
            material.onBeforeCompile = () => { };
        }
        material.needsUpdate = true;
    }
}
