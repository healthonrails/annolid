/** Deterministic simulation primitives, independent of Three.js and the DOM. */
export const STANCE_CONTACT_LIMITS = Object.freeze({ slip: 0.07, height: 0.095 });

export function createSeededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6D2B79F5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

/** Bounded fixed steps avoid display-dependent forces and tab-resume jumps. */
export class FixedStepClock {
  constructor(hz = 30, maxSubsteps = 6) {
    if (!(Number.isFinite(hz) && hz > 0 && Number.isInteger(maxSubsteps) && maxSubsteps > 0)) {
      throw new RangeError('A positive frequency and substep count are required.');
    }
    this.dt = 1 / hz;
    this.maxSubsteps = maxSubsteps;
    this.remainder = 0;
    this.steps = 0;
  }

  advance(elapsed, step, paused = false) {
    if (paused) {
      this.remainder = 0;
      return 0;
    }
    if (!Number.isFinite(elapsed) || elapsed <= 0) return 0;
    this.remainder += Math.min(elapsed, this.dt * this.maxSubsteps);
    const count = Math.min(this.maxSubsteps, Math.floor((this.remainder + 1e-10) / this.dt));
    for (let i = 0; i < count; i++) {
      this.steps++;
      step(this.steps * this.dt, this.dt);
    }
    this.remainder = Math.max(0, this.remainder - count * this.dt);
    return count;
  }
}

/** Signed force along an INWARD wall normal: repel nearby, approach farther away. */
export function wallNormalForce(distance, driveStrength, attraction, nearest = true) {
  if (distance < 2) {
    const penetration = Math.min(2, (2 - distance) / 2);
    return penetration * penetration * 50;
  }
  if (nearest && distance < 12) return -(distance - 2) / 12 * attraction * driveStrength;
  return 0;
}

export const SPINE_PIVOT_S = -0.15;

function clampScalar(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

/**
 * Analytical inextensible vertebral arc + concertina squash-and-stretch + dorsal arch.
 * Matches the GLSL vertex deformation in AnnolidShaders.applySpinalFlexShader.
 */
export function evaluateSpinePoint(x, y, z, flex = {}, halfLen = 2.68) {
  const stretch = clampScalar(Number(flex?.stretch) || 0, -0.22, 0.26);
  const bend = clampScalar(Number(flex?.bend) || 0, -0.68, 0.68);
  const sCurve = clampScalar(Number(flex?.sCurve) || 0, -0.28, 0.28);
  const arch = clampScalar(Number(flex?.arch) || 0, -0.12, 0.20);
  const L = Math.max(0.5, Number(halfLen) || 2.68);
  const s = clampScalar(z / L, -1.25, 1.25);

  const waistBell = Math.exp(-Math.pow((s - 0.10) / 0.65, 2.0));
  const girthScale = 1.0 / Math.sqrt(
    Math.max(0.55, 1.0 + stretch * (0.55 + 0.45 * waistBell))
  );

  const zStretched = z * (1.0 + stretch);
  const z0 = SPINE_PIVOT_S * L * (1.0 + stretch);
  const dz = zStretched - z0;
  const xi = s - SPINE_PIVOT_S;
  const xiClamped = clampScalar(xi, -1.1, 1.1);
  const phi = bend * xi * (0.62 + 0.38 * Math.min(1.2, Math.abs(xi)))
    + sCurve * Math.sin(Math.PI * clampScalar(xiClamped, -1.0, 1.0));

  let sinc;
  let oneMinusCosOverPhi;
  if (Math.abs(phi) > 1e-4) {
    sinc = Math.sin(phi) / phi;
    oneMinusCosOverPhi = (1.0 - Math.cos(phi)) / phi;
  } else {
    sinc = 1.0 - (phi * phi) / 6.0;
    oneMinusCosOverPhi = 0.5 * phi;
  }

  const xc = dz * oneMinusCosOverPhi;
  const zc = z0 + dz * sinc;
  const psi = phi * 0.88;
  const cosPsi = Math.cos(psi);
  const sinPsi = Math.sin(psi);
  const xScaled = x * girthScale;

  const archBell = Math.exp(-Math.pow((s + 0.05) / 0.55, 2.0));
  return {
    x: xc + xScaled * cosPsi,
    y: y * (1.0 - 0.24 * stretch) + arch * archBell,
    z: zc - xScaled * sinPsi,
    yaw: psi,
    girthScale,
  };
}

/**
 * Orientation-aware wall clearance so mice can run flush alongside enclosure walls
 * (thigmotaxis) and enter corners while still keeping snout and rump inside bounds.
 */
export function computeOrientedWallMargin(
  headingX,
  headingZ,
  inwardNormalX,
  inwardNormalZ,
  bodyLengthScale = 1.0,
  snoutLengthScale = 1.0,
  widthScale = 1.0,
  axialStretch = 0.0
) {
  const hLen = Math.hypot(headingX, headingZ) || 1.0;
  const hx = headingX / hLen;
  const hz = headingZ / hLen;
  // Positive when facing outward into this wall (opposite to inward normal).
  const towardWall = -(hx * inwardNormalX + hz * inwardNormalZ);
  const stretchMul = 1.0 + clampScalar(axialStretch, -0.22, 0.26) * 0.85;
  const snoutReach = (2.85 * bodyLengthScale + 0.82 * snoutLengthScale) * stretchMul;
  // Cover full posterior rump + sacral tail emergence (bodyLength 2.68) so backing
  // rump-first into a wall never pushes the tail root outside the enclosure.
  const rumpReach = 2.68 * bodyLengthScale * stretchMul;
  const flankRadius = 1.42 * widthScale;

  const axialReach = towardWall >= 0
    ? towardWall * snoutReach
    : (-towardWall) * rumpReach;
  const lateralComponent = Math.sqrt(Math.max(0, 1.0 - towardWall * towardWall));
  return Math.max(
    flankRadius,
    Math.hypot(axialReach, lateralComponent * flankRadius) + 0.14
  );
}

/**
 * Fixed-step planar locomotion. Speeds are in scene units/s, angles in radians.
 * The animal pushes along its body axis and uses the same finite ground traction
 * for propulsion, braking and centripetal acceleration. These are animation
 * parameters for a 30 g reference mouse, not measured force-plate data.
 */
export function stepPlanarMotion({
  vx, vz, yaw, yawRate, targetYaw, targetSpeed, turnRate = 0, mass, dt,
  drag = 2.35, effort = 1,
}) {
  const safeVx = Number.isFinite(vx) ? vx : 0;
  const safeVz = Number.isFinite(vz) ? vz : 0;
  const safeYaw = Number.isFinite(yaw) ? yaw : 0;
  const safeYawRate = Number.isFinite(yawRate) ? yawRate : 0;
  const safeTargetYaw = Number.isFinite(targetYaw) ? targetYaw : safeYaw;
  const safeTargetSpeed = Number.isFinite(targetSpeed) ? targetSpeed : 0;
  const safeTurnRate = Number.isFinite(turnRate) ? turnRate : 0;
  const safeMass = Math.max(0.005, Number.isFinite(mass) ? mass : 0.03);
  const safeDrag = Math.max(0, Number.isFinite(drag) ? drag : 2.35);
  const safeEffort = Math.max(0, Number.isFinite(effort) ? effort : 1);
  const error = Math.atan2(Math.sin(safeTargetYaw - safeYaw), Math.cos(safeTargetYaw - safeYaw));
  const safeDt = Number.isFinite(dt) ? clampScalar(dt, 0, 0.05) : 0;
  if (safeDt <= 0) {
    return { vx: safeVx, vz: safeVz, yaw: safeYaw, yawRate: safeYawRate, error };
  }
  const traction = 32 * 0.03 / safeMass;
  const speed = Math.hypot(safeVx, safeVz);
  // Reserve some traction for braking when entering a turn at a sprint.
  const rateLimit = Math.min(4.2, 0.8 * traction / Math.max(1, speed));
  const desiredRate = clampScalar(safeTurnRate + 6 * error, -rateLimit, rateLimit);
  const rateDelta = (desiredRate - safeYawRate) * (1 - Math.exp(-14 * safeDt));
  const nextRate = safeYawRate + clampScalar(rateDelta, -30 * safeDt, 30 * safeDt);
  const angle = safeYaw + nextRate * safeDt;
  const hx = Math.sin(angle), hz = Math.cos(angle);

  // Carry residual slip after an impact, dissipating it through ground friction.
  const forward = safeVx * Math.sin(safeYaw) + safeVz * Math.cos(safeYaw);
  const sideways = (safeVx * Math.cos(safeYaw) - safeVz * Math.sin(safeYaw)) * Math.exp(-(12 + safeDrag) * safeDt);
  const goal = safeTargetSpeed * Math.max(0, Math.cos(error));
  const braking = forward * (goal - forward) < 0;
  const push = braking ? 0.90 : 0.68 * safeEffort;
  const maxChange = traction * push * safeDt;
  const nextForward = forward + clampScalar(goal - forward, -maxChange, maxChange);
  const dx = hx * nextForward + hz * sideways - safeVx;
  const dz = hz * nextForward - hx * sideways - safeVz;
  const fraction = Math.min(1, traction * safeDt / Math.max(1e-10, Math.hypot(dx, dz)));
  return {
    vx: safeVx + dx * fraction,
    vz: safeVz + dz * fraction,
    yaw: Math.atan2(hx, hz),
    yawRate: nextRate,
    error,
  };
}

/** Inelastic contact along the normal from B to A. Leave tangential motion free. */
export function computeBodyContactResponse(a, b, { nx, nz, clearance }) {
  const massA = Math.max(1e-4, Number.isFinite(a?.mass) ? a.mass : 0.03);
  const massB = Math.max(1e-4, Number.isFinite(b?.mass) ? b.mass : 0.03);
  const fractionA = massB / (massA + massB);
  const fractionB = 1 - fractionA;
  const closing = Math.max(0,
    (b.velocity.x - a.velocity.x) * nx + (b.velocity.y - a.velocity.y) * nz
  );
  // Limit the positional step for deep initial overlaps. Never turn it into velocity.
  const overlap = clampScalar(-clearance, 0, 0.84);
  return {
    moveA: fractionA * overlap,
    moveB: fractionB * overlap,
    dvA: fractionA * closing,
    dvB: fractionB * closing,
  };
}

function smoothstepScalar(edge0, edge1, x) {
  if (edge0 > edge1) {
    return 1 - smoothstepScalar(edge1, edge0, x);
  }
  const t = clampScalar((x - edge0) / Math.max(1e-6, edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

// Smooth speed changes in simulation time. A tail that has just been
// carried high should settle more gradually than it lifts into a run.
export function stepTailCarry(carry, speedFraction, dt) {
  const target = smoothstepScalar(0.45, 0.92, speedFraction);
  const rate = target > carry ? 12 : 7;
  return carry + (target - carry) * -Math.expm1(-rate * Math.max(0, dt));
}

// The downstroke is faster than reopening. Include a complete seal even
// at the fixed 30 Hz simulation step (the second sample is at phase 0.433).
export function blinkClosure(phase) {
  return smoothstepScalar(0, 0.37, phase) * (1 - smoothstepScalar(0.47, 1, phase));
}

function lerpScalar(a, b, t) {
  return a + (b - a) * t;
}

/**
 * Evaluate one paw's 3D elliptical D-loop target in head-local space.
 * Phase angle `theta` in radians:
 *   sin(theta) in [-1, 1] -> bottom (mouth/lick) to top (cheek/brow/crown),
 *   cos(theta) > 0 -> upstroke recovery (lifts slightly outward clear of whiskers/skin),
 *   cos(theta) < 0 -> downstroke wipe (presses smoothly inward along the coat).
 */
function sampleFaceWashArc(theta, side, arc) {
  const s = Math.sin(theta);
  const c = Math.cos(theta);
  // Warp vertical progress slightly so the bottom mouth-lick dwells briefly
  // and the wiping downstroke has crisp biological velocity.
  const rawStroke = 0.5 + 0.5 * s;
  const stroke = Math.pow(rawStroke, 1.15);
  const liftOut = Math.max(0, c);
  const inwardPress = Math.max(0, -c);
  const midArc = Math.sin(Math.PI * stroke);

  const xMag = lerpScalar(arc.lowX, arc.highX, stroke)
    + midArc * arc.midBulgeX
    + liftOut * arc.outwardX
    - inwardPress * arc.inwardX;
  const y = lerpScalar(arc.lowY, arc.highY, stroke) + midArc * arc.midLiftY;
  const z = lerpScalar(arc.lowZ, arc.highZ, stroke)
    + liftOut * arc.outwardZ
    - inwardPress * arc.inwardZ;

  return {
    stroke,
    x: side * xMag,
    y,
    z,
    downstroke: inwardPress,
    upstroke: liftOut,
  };
}

const FACE_WASH_ARCS = Object.freeze({
  // Stage I: Rapid elliptical paw-lick & anterior muzzle/vibrissa wipes.
  lick: Object.freeze({
    lowX: 0.145, highX: 0.305, midBulgeX: 0.045, outwardX: 0.058, inwardX: 0.008,
    lowY: -0.255, highY: 0.045, midLiftY: 0.020,
    lowZ: 0.62, highZ: 0.56, outwardZ: 0.036, inwardZ: 0.006,
  }),
  // Stage II active paw: Asymmetric cheek & periorbital wipe (cleanly hugs fur surface).
  cheekActive: Object.freeze({
    lowX: 0.160, highX: 0.395, midBulgeX: 0.085, outwardX: 0.080, inwardX: 0.010,
    lowY: -0.255, highY: 0.335, midLiftY: 0.045,
    lowZ: 0.56, highZ: 0.28, outwardZ: 0.048, inwardZ: 0.010,
  }),
  // Stage II off-side paw: Low stabilizing muzzle/chin stroke.
  cheekRest: Object.freeze({
    lowX: 0.150, highX: 0.250, midBulgeX: 0.030, outwardX: 0.034, inwardX: 0.006,
    lowY: -0.265, highY: -0.095, midLiftY: 0.012,
    lowZ: 0.58, highZ: 0.54, outwardZ: 0.024, inwardZ: 0.006,
  }),
  // Stage III: Deep bilateral over-the-head / brow / anterior ear-rim sweeps.
  overhead: Object.freeze({
    lowX: 0.150, highX: 0.405, midBulgeX: 0.105, outwardX: 0.088, inwardX: 0.010,
    lowY: -0.250, highY: 0.485, midLiftY: 0.055,
    lowZ: 0.56, highZ: -0.02, outwardZ: 0.056, inwardZ: 0.010,
  }),
  // Stage IV: Brisk settling nose/vibrissa wipes.
  finish: Object.freeze({
    lowX: 0.150, highX: 0.305, midBulgeX: 0.042, outwardX: 0.052, inwardX: 0.008,
    lowY: -0.255, highY: 0.095, midLiftY: 0.020,
    lowZ: 0.59, highZ: 0.50, outwardZ: 0.034, inwardZ: 0.006,
  }),
});

/**
 * Syntactic cephalocaudal rodent grooming kinematics (Berridge & Fentress / Kalueff):
 *   face-wash: Stage I elliptical paw-lick -> Stage II asymmetric unilateral cheek wipes
 *              -> Stage III bilateral over-the-head/ear sweeps -> Stage IV muzzle finish.
 *   flank-groom: Rapid fur-nibbling/licking bursts coupled with slow cephalocaudal
 *                sweep along the flank and thoracic C-curl modulation.
 *
 * Pure and deterministic so it can be validated directly in Node and used identically
 * by the Three.js scene rig, IK solver, head/neck/ear/eyelid/whisker drivers, and telemetry.
 */
export function evaluateGroomingKinematics(mode, elapsed, {
  side = 1,
  duration = 2.6,
  phaseOffset = 0,
} = {}) {
  const t = Math.max(0, Number(elapsed) || 0);
  const sideSign = side >= 0 ? 1 : -1;
  const offset = Number(phaseOffset) || 0;

  // Flank grooming: rapid ~5.2 Hz nibbling/licking bursts riding a slower sweep
  // along the flank (shoulder -> mid-flank -> posterior haunch -> mid-flank).
  const burstCycle = t * 1.15 * Math.PI * 2 + offset * 0.3;
  const burstGate = 0.28 + 0.72 * smoothstepScalar(-0.45, 0.35, Math.sin(burstCycle));
  const fastLickRaw = 0.5 + 0.5 * Math.sin(t * 5.2 * Math.PI * 2 + offset);
  const flankLick = 0.20 + 0.80 * fastLickRaw * burstGate;
  const flankPulse = flankLick * 2.0 - 1.0;
  // Cephalocaudal sweep across flank coat [0 = anterior shoulder, 1 = posterior haunch].
  const flankSweep = 0.5 - 0.5 * Math.cos(t * 0.42 * Math.PI * 2 + offset * 0.2);

  if (mode === 'flank-groom') {
    const jawLick = Math.pow(fastLickRaw, 1.35) * burstGate;
    const headPitch = 0.16 + flankSweep * 0.14 + flankLick * 0.095;
    // Keep cervical yaw comfortably below the 1.55 rad ROM clamp even atop a 0.55 rad spinal C-curl
    // so rapid fur-nibbling modulation never saturates at the deepest posterior haunch reach.
    const headYawRel = sideSign * (0.80 + flankSweep * 0.18 + flankLick * 0.10);
    const headRoll = -sideSign * (0.19 + flankSweep * 0.08 + flankLick * 0.045);
    return {
      stage: 'flank-lick',
      stageWeights: { lick: 0, cheek: 0, overhead: 0, finish: 0, flank: 1 },
      leftWashStroke: 0,
      rightWashStroke: 0,
      washStroke: 0,
      pawLead: 0,
      pawLick: 0,
      jawLick,
      flankLick,
      flankPulse,
      flankSweep,
      spineBendDelta: sideSign * (0.04 + flankSweep * 0.09 + flankPulse * 0.018),
      headPitch,
      headYaw: headYawRel,
      headRoll,
      headOffsetX: sideSign * (0.06 + flankSweep * 0.05 + flankLick * 0.022),
      headOffsetY: -(0.025 + flankSweep * 0.03 + flankLick * 0.032),
      headOffsetZ: -(0.10 + flankSweep * 0.07 + flankLick * 0.035),
      earFoldL: sideSign > 0 ? 0.22 + flankLick * 0.08 : 0.06,
      earFoldR: sideSign < 0 ? 0.22 + flankLick * 0.08 : 0.06,
      eyeSquintL: sideSign > 0 ? 0.34 + flankLick * 0.16 : 0.16,
      eyeSquintR: sideSign < 0 ? 0.34 + flankLick * 0.16 : 0.16,
      whiskerSweepL: sideSign > 0 ? -0.18 - flankLick * 0.05 : 0.04 + flankLick * 0.03,
      whiskerSweepR: sideSign < 0 ? -0.18 - flankLick * 0.05 : 0.04 + flankLick * 0.03,
      leftTarget: { x: 0.18, y: -0.24, z: 0.50 },
      rightTarget: { x: -0.18, y: -0.24, z: 0.50 },
    };
  }

  // Face-wash syntactic grooming chain (loops naturally on ~2.6 s syntactic bouts
  // for long/optogenetic grooming, or tracks normal spontaneous bout duration).
  const cycleDuration = clampScalar(Number(duration) || 2.6, 1.9, 3.2);
  const u = ((t % cycleDuration) + cycleDuration) % cycleDuration / cycleDuration;

  // Smooth overlapping stage weights including a wrap-around ramp b4 at u in [0.93, 1.0]
  // so multi-cycle bouts (e.g., optogenetic aDN1 grooming) loop C1-continuously with zero snap.
  const b1 = smoothstepScalar(0.20, 0.28, u);
  const b2 = smoothstepScalar(0.54, 0.62, u);
  const b3 = smoothstepScalar(0.80, 0.86, u);
  const b4 = smoothstepScalar(0.93, 1.00, u);
  const wLick = (1.0 - b1) + b3 * b4;
  const wCheek = b1 * (1.0 - b2);
  const wOverhead = b2 * (1.0 - b3);
  const wFinish = b3 * (1.0 - b4);
  const wSum = Math.max(1e-6, wLick + wCheek + wOverhead + wFinish);
  const nwLick = wLick / wSum;
  const nwCheek = wCheek / wSum;
  const nwOverhead = wOverhead / wSum;
  const nwFinish = wFinish / wSum;

  let stage = 'elliptical-lick';
  if (nwOverhead >= nwCheek && nwOverhead >= nwLick && nwOverhead >= nwFinish) {
    stage = 'bilateral-overhead';
  } else if (nwCheek >= nwLick && nwCheek >= nwFinish) {
    stage = 'unilateral-cheek';
  } else if (nwFinish > nwLick) {
    stage = 'muzzle-finish';
  }

  // Stage I: ~5.6 Hz rapid bilateral paw-licking & anterior snout ellipses.
  const thetaLickL = t * 5.6 * Math.PI * 2 + offset;
  const thetaLickR = thetaLickL + 0.42;
  const lickL = sampleFaceWashArc(thetaLickL, 1, FACE_WASH_ARCS.lick);
  const lickR = sampleFaceWashArc(thetaLickR, -1, FACE_WASH_ARCS.lick);

  // Stage II: ~3.5 Hz asymmetric unilateral cheek/eye wipes, smoothly alternating
  // dominant paw halfway through Stage II so both cheeks get wiped.
  const cheekHalf = smoothstepScalar(0.38, 0.45, u);
  const dominantLeft = sideSign > 0 ? (1.0 - cheekHalf) : cheekHalf;
  const dominantRight = 1.0 - dominantLeft;
  const thetaCheekL = t * 3.5 * Math.PI * 2 + offset * 0.7;
  const thetaCheekR = thetaCheekL + 2.25;
  const cheekActL = sampleFaceWashArc(thetaCheekL, 1, FACE_WASH_ARCS.cheekActive);
  const cheekRestL = sampleFaceWashArc(thetaCheekL + 0.8, 1, FACE_WASH_ARCS.cheekRest);
  const cheekActR = sampleFaceWashArc(thetaCheekR, -1, FACE_WASH_ARCS.cheekActive);
  const cheekRestR = sampleFaceWashArc(thetaCheekR + 0.8, -1, FACE_WASH_ARCS.cheekRest);
  const cheekL = {
    stroke: lerpScalar(cheekRestL.stroke, cheekActL.stroke, dominantLeft),
    x: lerpScalar(cheekRestL.x, cheekActL.x, dominantLeft),
    y: lerpScalar(cheekRestL.y, cheekActL.y, dominantLeft),
    z: lerpScalar(cheekRestL.z, cheekActL.z, dominantLeft),
    downstroke: lerpScalar(cheekRestL.downstroke, cheekActL.downstroke, dominantLeft),
  };
  const cheekR = {
    stroke: lerpScalar(cheekRestR.stroke, cheekActR.stroke, dominantRight),
    x: lerpScalar(cheekRestR.x, cheekActR.x, dominantRight),
    y: lerpScalar(cheekRestR.y, cheekActR.y, dominantRight),
    z: lerpScalar(cheekRestR.z, cheekActR.z, dominantRight),
    downstroke: lerpScalar(cheekRestR.downstroke, cheekActR.downstroke, dominantRight),
  };

  // Stage III: ~2.25 Hz deep bilateral over-the-head / behind-the-ears sweeping arcs
  // with tiny biological inter-paw phase offset (0.14 rad) so it never looks robotic.
  const thetaOverL = t * 2.25 * Math.PI * 2 - Math.PI * 0.35 + offset * 0.5;
  const thetaOverR = thetaOverL + 0.14 * sideSign;
  const overL = sampleFaceWashArc(thetaOverL, 1, FACE_WASH_ARCS.overhead);
  const overR = sampleFaceWashArc(thetaOverR, -1, FACE_WASH_ARCS.overhead);

  // Stage IV: ~4.6 Hz stabilizing muzzle/vibrissa finish strokes.
  const thetaFinL = t * 4.6 * Math.PI * 2 + offset * 0.6;
  const thetaFinR = thetaFinL + 0.55;
  const finL = sampleFaceWashArc(thetaFinL, 1, FACE_WASH_ARCS.finish);
  const finR = sampleFaceWashArc(thetaFinR, -1, FACE_WASH_ARCS.finish);

  const blendVal = (a, b, c, d) => a * nwLick + b * nwCheek + c * nwOverhead + d * nwFinish;
  const leftTarget = {
    x: blendVal(lickL.x, cheekL.x, overL.x, finL.x),
    y: blendVal(lickL.y, cheekL.y, overL.y, finL.y),
    z: blendVal(lickL.z, cheekL.z, overL.z, finL.z),
  };
  const rightTarget = {
    x: blendVal(lickR.x, cheekR.x, overR.x, finR.x),
    y: blendVal(lickR.y, cheekR.y, overR.y, finR.y),
    z: blendVal(lickR.z, cheekR.z, overR.z, finR.z),
  };

  // Weighted stroke height [0..1] reflecting actual vertical sweep height (so
  // overhead sweeps read deeper than low muzzle licks).
  const leftWashStroke = clampScalar(
    blendVal(lickL.stroke * 0.42, cheekL.stroke * (0.38 + 0.52 * dominantLeft), overL.stroke, finL.stroke * 0.48),
    0,
    1
  );
  const rightWashStroke = clampScalar(
    blendVal(lickR.stroke * 0.42, cheekR.stroke * (0.38 + 0.52 * dominantRight), overR.stroke, finR.stroke * 0.48),
    0,
    1
  );
  const washStroke = (leftWashStroke + rightWashStroke) * 0.5;
  const pawLead = leftWashStroke - rightWashStroke;
  const downstrokeL = blendVal(lickL.downstroke, cheekL.downstroke, overL.downstroke, finL.downstroke);
  const downstrokeR = blendVal(lickR.downstroke, cheekR.downstroke, overR.downstroke, finR.downstroke);

  // Mouth-lick activity peaks whenever paws dip low near the mouth/muzzle.
  const lowProximity = Math.max(0, 1.0 - Math.max(leftWashStroke, rightWashStroke) * 1.15);
  const pawLick = clampScalar(
    Math.pow(lowProximity, 1.25) + nwLick * 0.35 * (0.5 + 0.5 * Math.sin(thetaLickL - 1.1)),
    0,
    1
  );
  // Crisp ~7.5 Hz rapid lapping jaw/lower-lip movement during paw-lick pauses.
  const jawLick = clampScalar(
    pawLick * (0.55 + 0.45 * Math.sin(t * 7.5 * Math.PI * 2 + offset)),
    0,
    1
  );

  // Coupled head kinematics (relative to upright seated torso pitch ~ -0.68 rad):
  // - Head bows visibly down below horizontal (cervical pitch up to ~1.06 rad!)
  //   as both paws sweep high over the crown/ears in Stage III, then lifts back
  //   as the paws descend to the mouth to lick.
  // - Head actively counter-yaws & rolls cheek INTO the higher wiping paw in Stage II.
  const overheadDuck = nwOverhead * Math.pow(washStroke, 1.15) * 0.36;
  const lickNod = nwLick * (0.05 + 0.05 * Math.sin(thetaLickL));
  const headPitch = clampScalar(
    0.75
      + washStroke * 0.16
      + overheadDuck
      + pawLick * 0.09
      + lickNod,
    0.58,
    1.10
  );
  // Present wiping cheek forward (-pawLead yaw) and press cheek firmly into paw (-pawLead roll).
  const headYaw = clampScalar(-pawLead * (0.20 + nwCheek * 0.22), -0.42, 0.42);
  const headRoll = clampScalar(-pawLead * (0.11 + nwCheek * 0.15), -0.28, 0.28);
  // Draw the muzzle back between the rising wrists so the forelimbs can
  // reach the lips without lengthening either segment of the arm.
  const headOffsetY = -(0.065 + washStroke * 0.028 + overheadDuck * 0.14 + pawLick * 0.026);
  const headOffsetZ = -(0.17 + overheadDuck * 0.10 + pawLick * 0.022);

  // Ear fold-back peaks right as each paw passes high and posterior near the ear rim.
  const earFoldL = clampScalar(
    smoothstepScalar(0.14, 0.40, leftTarget.y) * smoothstepScalar(0.42, 0.10, leftTarget.z),
    0,
    1
  );
  const earFoldR = clampScalar(
    smoothstepScalar(0.14, 0.40, rightTarget.y) * smoothstepScalar(0.42, 0.10, rightTarget.z),
    0,
    1
  );

  // Protective eyelid squint intensifies whenever the ipsilateral paw crosses the eye zone.
  const eyeZoneL = Math.exp(-Math.pow((leftTarget.y - 0.14) / 0.18, 2))
    * smoothstepScalar(0.62, 0.34, leftTarget.z);
  const eyeZoneR = Math.exp(-Math.pow((rightTarget.y - 0.14) / 0.18, 2))
    * smoothstepScalar(0.62, 0.34, rightTarget.z);
  const eyeSquintL = clampScalar(0.24 + eyeZoneL * 0.56 + earFoldL * 0.22, 0, 0.92);
  const eyeSquintR = clampScalar(0.24 + eyeZoneR * 0.56 + earFoldR * 0.22, 0, 0.92);

  // Whiskers fold backward during wiping downstroke over the mystacial pad and flare
  // forward briefly during mouth-lick dips.
  const whiskerSweepL = clampScalar(
    pawLick * 0.09 - downstrokeL * (0.14 + leftWashStroke * 0.08) - leftWashStroke * 0.05,
    -0.24,
    0.12
  );
  const whiskerSweepR = clampScalar(
    pawLick * 0.09 - downstrokeR * (0.14 + rightWashStroke * 0.08) - rightWashStroke * 0.05,
    -0.24,
    0.12
  );

  return {
    stage,
    stageWeights: {
      lick: nwLick,
      cheek: nwCheek,
      overhead: nwOverhead,
      finish: nwFinish,
      flank: 0,
    },
    leftWashStroke,
    rightWashStroke,
    washStroke,
    pawLead,
    pawLick,
    jawLick,
    flankLick,
    flankPulse,
    flankSweep: 0,
    spineBendDelta: -pawLead * 0.035,
    headPitch,
    headYaw,
    headRoll,
    headOffsetX: -pawLead * 0.025,
    headOffsetY,
    headOffsetZ,
    earFoldL,
    earFoldR,
    eyeSquintL,
    eyeSquintR,
    whiskerSweepL,
    whiskerSweepR,
    leftTarget,
    rightTarget,
  };
}

/**
 * Critically-damped, rate-limited 3-axis cervical head orientation integrator.
 * Eliminates discontinuous snaps between locomotion, turning, social sniffing,
 * rearing, and grooming while preserving crisp rodent saccadic responsiveness.
 */
export function stepHeadOrientation(state, target, dt, {
  stiffness = 140,
  damping = 22,
  maxPitchRate = 7.2,
  maxYawRate = 8.5,
  maxRollRate = 5.5,
  pitchRange = [-0.85, 1.15],
  yawRange = [-1.55, 1.55],
  rollRange = [-0.45, 0.45],
} = {}) {
  const cur = {
    pitch: Number.isFinite(state?.pitch) ? state.pitch : 0,
    yaw: Number.isFinite(state?.yaw) ? state.yaw : 0,
    roll: Number.isFinite(state?.roll) ? state.roll : 0,
    pitchV: Number.isFinite(state?.pitchV) ? state.pitchV : 0,
    yawV: Number.isFinite(state?.yawV) ? state.yawV : 0,
    rollV: Number.isFinite(state?.rollV) ? state.rollV : 0,
  };
  const goalPitch = clampScalar(Number.isFinite(target?.pitch) ? target.pitch : 0, pitchRange[0], pitchRange[1]);
  const goalYaw = clampScalar(Number.isFinite(target?.yaw) ? target.yaw : 0, yawRange[0], yawRange[1]);
  const goalRoll = clampScalar(Number.isFinite(target?.roll) ? target.roll : 0, rollRange[0], rollRange[1]);
  const stepDt = Number.isFinite(dt) ? clampScalar(dt, 0, 0.05) : 0;
  if (stepDt <= 0) {
    return {
      pitch: goalPitch,
      yaw: goalYaw,
      roll: goalRoll,
      pitchV: 0,
      yawV: 0,
      rollV: 0,
    };
  }

  // Substep at <= 1/120 s for unconditional stability even with crisp cervical stiffness.
  const substeps = Math.max(1, Math.ceil(stepDt * 120));
  const h = stepDt / substeps;
  const k = Math.max(1, Number.isFinite(stiffness) ? stiffness : 140);
  const d = Math.max(1, Number.isFinite(damping) ? damping : 22);
  const pitchCap = Math.max(0.1, Number.isFinite(maxPitchRate) ? maxPitchRate : 7.2);
  const yawCap = Math.max(0.1, Number.isFinite(maxYawRate) ? maxYawRate : 8.5);
  const rollCap = Math.max(0.1, Number.isFinite(maxRollRate) ? maxRollRate : 5.5);
  let { pitch, yaw, roll, pitchV, yawV, rollV } = cur;

  for (let i = 0; i < substeps; i++) {
    pitchV = clampScalar(pitchV + (k * (goalPitch - pitch) - d * pitchV) * h, -pitchCap, pitchCap);
    yawV = clampScalar(yawV + (k * (goalYaw - yaw) - d * yawV) * h, -yawCap, yawCap);
    rollV = clampScalar(rollV + (k * (goalRoll - roll) - d * rollV) * h, -rollCap, rollCap);

    pitch = clampScalar(pitch + pitchV * h, pitchRange[0], pitchRange[1]);
    yaw = clampScalar(yaw + yawV * h, yawRange[0], yawRange[1]);
    roll = clampScalar(roll + rollV * h, rollRange[0], rollRange[1]);
  }

  return { pitch, yaw, roll, pitchV, yawV, rollV };
}

/**
 * Deterministic rodent saccade-and-fixate exploratory head scanner.
 * Produces quick purposeful gaze shifts followed by brief 0.25–0.70 s sniff
 * fixations with subtle curious head roll, using its own internal LCG seed so it
 * never consumes or perturbs the main locomotion RNG stream.
 */
export function createHeadScanState(seed = 1) {
  return {
    rngState: ((Math.floor(Math.abs(Number(seed) || 1) * 1000) >>> 0) ^ 0x9E3779B9) >>> 0,
    targetYaw: 0,
    targetPitch: 0,
    targetRoll: 0,
    dwellTimer: 0.25,
    saccadeAge: 1.0,
    sniffBurst: 0.5,
  };
}

function nextScanUniform(scanState) {
  scanState.rngState = (Math.imul(scanState.rngState, 1664525) + 1013904223) >>> 0;
  return scanState.rngState / 4294967296;
}

export function stepHeadScanState(scanState, dt, {
  mode = 'pause-sniff',
  yawScale = 1.0,
  pitchScale = 1.0,
  biasYaw = 0,
} = {}) {
  const stepDt = Number.isFinite(dt) ? clampScalar(dt, 0, 0.05) : 0;
  if (stepDt <= 0) return scanState;

  scanState.dwellTimer -= stepDt;
  scanState.saccadeAge += stepDt;

  if (scanState.dwellTimer <= 0) {
    const r1 = nextScanUniform(scanState);
    const r2 = nextScanUniform(scanState);
    const r3 = nextScanUniform(scanState);
    const r4 = nextScanUniform(scanState);

    let yawSpan = 0.36;
    let pitchCenter = -0.02;
    let pitchSpan = 0.11;
    let rollSpan = 0.095;
    let minDwell = 0.28;
    let maxDwell = 0.68;

    if (mode === 'stretch-attend') {
      yawSpan = 0.22;
      pitchCenter = -0.09; // snout low & reaching forward
      pitchSpan = 0.06;
      rollSpan = 0.055;
      minDwell = 0.22;
      maxDwell = 0.48;
    } else if (mode === 'rear-scan') {
      yawSpan = 0.34;
      pitchCenter = -0.10; // scanning slightly up into air
      pitchSpan = 0.14;
      rollSpan = 0.11;
      minDwell = 0.26;
      maxDwell = 0.56;
    } else if (mode === 'calm-idle') {
      yawSpan = 0.12;
      pitchCenter = 0.03;
      pitchSpan = 0.04;
      rollSpan = 0.035;
      minDwell = 0.85;
      maxDwell = 1.80;
    }

    // Encourage alternating or crisp distinct glances rather than drifting near 0.
    const rawSide = r1 < 0.5 ? -1 : 1;
    const preferredSide = Math.abs(scanState.targetYaw) > 0.10
      ? (r1 < 0.72 ? -Math.sign(scanState.targetYaw) : rawSide)
      : rawSide;
    const safeYawScale = Number.isFinite(yawScale) ? clampScalar(yawScale, 0, 2.0) : 1.0;
    const safePitchScale = Number.isFinite(pitchScale) ? clampScalar(pitchScale, 0, 2.0) : 1.0;
    const safeBiasYaw = Number.isFinite(biasYaw) ? clampScalar(biasYaw, -1.0, 1.0) : 0;
    const mag = 0.32 + 0.68 * r2;
    const nextYaw = clampScalar(
      safeBiasYaw * 0.45 + preferredSide * yawSpan * mag * safeYawScale,
      -0.55,
      0.55
    );
    const nextPitch = clampScalar(
      (pitchCenter + (r3 - 0.5) * 2 * pitchSpan) * safePitchScale,
      -0.32,
      0.26
    );
    // Curious rodent head-cock couples subtly with glance direction + slight organic variation.
    const nextRoll = clampScalar(
      -Math.sign(nextYaw) * rollSpan * (0.45 + 0.55 * r4) + (r3 - 0.5) * 0.04,
      -0.16,
      0.16
    );

    scanState.targetYaw = nextYaw;
    scanState.targetPitch = nextPitch;
    scanState.targetRoll = nextRoll;
    scanState.dwellTimer = lerpScalar(minDwell, maxDwell, r4);
    scanState.saccadeAge = 0;
    scanState.sniffBurst = 0.55 + 0.45 * r2;
  }

  return scanState;
}
