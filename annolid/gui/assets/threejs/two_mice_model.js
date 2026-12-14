/** Procedural mouse anatomy, coat, and materials. No simulation or UI state. */

import {
  createGaussianSplatMesh,
  radicalInverseBase2,
} from './annolid_gaussian_splats.js';

/** Differentiate the actual deformed surface, including its nonuniform scale. */
export function createDeformedSurfaceSampler(THREE, deformFn) {
  const axis = new THREE.Vector3();
  const tangent = new THREE.Vector3();
  const bitangent = new THREE.Vector3();
  const a = new THREE.Vector3();
  const b = new THREE.Vector3();
  const epsilon = 0.0002;
  return (source, position, normal) => {
    axis.set(0, Math.abs(source.y) < 0.9 ? 1 : 0, Math.abs(source.y) < 0.9 ? 0 : 1);
    tangent.crossVectors(source, axis).normalize();
    bitangent.crossVectors(source, tangent).normalize();
    a.copy(source).addScaledVector(tangent, epsilon).normalize();
    b.copy(source).addScaledVector(bitangent, epsilon).normalize();
    position.copy(source);
    deformFn(position);
    deformFn(a);
    deformFn(b);
    normal.crossVectors(a.sub(position), b.sub(position)).normalize();
    if (normal.lengthSq() < 0.5) normal.copy(source);
  };
}

export function createMouseModel(THREE, annolidShaders, random) {
  function defaultProportions() {
    return {
      bodyLength: 2.68, bodyGirthX: 1.13, bodyGirthY: 1.14,
      ribcageDepth: 1.04, waistTaper: 0.88, haunchWidth: 1.02, shoulderWidth: 0.88,
      neckLength: 1.36, neckGirth: 0.70,
      headSize: 0.96, snoutLength: 1.04, snoutWidth: 0.90, cheekFullness: 0.38,
      earSize: 0.80, earSetBack: -0.38, earYaw: 0.68, earThickness: 0.08,
      eyeSize: 0.124, eyeSpacing: 0.415, eyeProtrusion: 0.88, eyeYaw: 0.44,
      foreLimbLength: 0.94, hindLimbLength: 0.80,
      forePawSize: 1.10, hindPawSize: 1.14,
      tailLength: 1.0, tailThickness: 1.0, tailTaper: 0.88, tailSag: 0.018,
    };
  }
  const PROP = defaultProportions();
  const FORELIMB_NEUTRAL = Object.freeze({
    shoulderX: 0.50,
    shoulderZ: 0.0,
    elbowX: -0.94,
    wristX: 0.30,
    pawX: 0.14,
  });

  // ═══════════════════════════════════════════════════════════════
  // 3. PROCEDURAL CANVAS TEXTURES (micro-normal + roughness)
  // ═══════════════════════════════════════════════════════════════
  function createPadNormalMap(size = 128) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#8080ff';
    ctx.fillRect(0, 0, size, size);
    // Micro bumps
    for (let i = 0; i < 800; i++) {
      const x = random() * size, y = random() * size;
      const r = 1 + random() * 2;
      const v = 120 + Math.floor(random() * 16);
      ctx.fillStyle = `rgb(${v},${v},255)`;
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    return tex;
  }
  function createLabFloorAlbedoMap(size = 1024) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    // Seamlessly tileable warm-putty anti-glare behavioral arena PVC so both
    // snow-white BALB/c and jet-black C57BL/6 coats separate cleanly with zero grid seams.
    ctx.fillStyle = '#bab7af';
    ctx.fillRect(0, 0, size, size);

    const drawWrapped = (x, y, margin, drawFn) => {
      const oxList = [0];
      const oyList = [0];
      if (x < margin) oxList.push(size);
      else if (x > size - margin) oxList.push(-size);
      if (y < margin) oyList.push(size);
      else if (y > size - margin) oyList.push(-size);
      for (const ox of oxList) {
        for (const oy of oyList) {
          drawFn(x + ox, y + oy);
        }
      }
    };

    // Soft large-scale mottled polymer tonal clouds (wrapped seamlessly).
    for (let i = 0; i < 36; i++) {
      const x = random() * size;
      const y = random() * size;
      const r = size * (0.06 + random() * 0.12);
      const warm = random() > 0.5;
      drawWrapped(x, y, r, (px, py) => {
        const g = ctx.createRadialGradient(px, py, 0, px, py, r);
        g.addColorStop(0.0, warm ? 'rgba(202,199,190,0.08)' : 'rgba(154,151,144,0.07)');
        g.addColorStop(1.0, 'rgba(0,0,0,0.0)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(px, py, r, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // Fine matte polymer micro-pebble variation.
    for (let i = 0; i < 16000; i++) {
      const x = random() * size;
      const y = random() * size;
      const v = 162 + Math.floor(random() * 54);
      const a = 0.016 + random() * 0.030;
      ctx.fillStyle = random() > 0.52
        ? `rgba(238,236,230,${a})`
        : `rgba(${v},${Math.max(0, v - 6)},${Math.max(0, v - 14)},${a})`;
      ctx.fillRect(x, y, 1 + random() * 2.0, 1 + random() * 0.8);
    }

    // Subtle lab wipe marks and faint organic arena wear (wrapped seamlessly).
    for (let i = 0; i < 40; i++) {
      const x = random() * size;
      const y = random() * size;
      const r = size * (0.018 + random() * 0.055);
      const rx = r * (0.7 + random() * 1.4);
      const ry = r * (0.24 + random() * 0.55);
      const ang = random() * Math.PI;
      const warm = random() > 0.48;
      drawWrapped(x, y, Math.max(rx, ry), (px, py) => {
        const g = ctx.createRadialGradient(px, py, 0, px, py, r);
        g.addColorStop(0.0, warm ? 'rgba(142,116,74,0.042)' : 'rgba(68,64,58,0.036)');
        g.addColorStop(0.68, warm ? 'rgba(142,116,74,0.014)' : 'rgba(68,64,58,0.012)');
        g.addColorStop(1.0, 'rgba(0,0,0,0.0)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.ellipse(px, py, rx, ry, ang, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    ctx.lineCap = 'round';
    for (let i = 0; i < 150; i++) {
      const x = random() * size;
      const y = random() * size;
      const len = 18 + random() * 88;
      const a = random() * Math.PI * 2;
      const dx = Math.cos(a) * len;
      const dy = Math.sin(a) * len;
      ctx.strokeStyle = random() > 0.5 ? 'rgba(236,234,228,0.042)' : 'rgba(84,76,64,0.038)';
      ctx.lineWidth = 0.45 + random() * 1.0;
      drawWrapped(x, y, len, (px, py) => {
        ctx.beginPath();
        ctx.moveTo(px, py);
        ctx.lineTo(px + dx, py + dy);
        ctx.stroke();
      });
    }

    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(3.0, 2.1);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    return tex;
  }

  function createLabFloorRoughnessMap(size = 512) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#d2d2d2';
    ctx.fillRect(0, 0, size, size);
    for (let i = 0; i < 9000; i++) {
      const x = random() * size;
      const y = random() * size;
      const v = 165 + Math.floor(random() * 78);
      ctx.fillStyle = `rgba(${v},${v},${v},${0.20 + random() * 0.25})`;
      ctx.fillRect(x, y, 1 + random() * 2.0, 1);
    }
    for (let i = 0; i < 28; i++) {
      const x = random() * size;
      const y = random() * size;
      const r = size * (0.02 + random() * 0.06);
      const ang = random() * Math.PI;
      const oxList = [0];
      const oyList = [0];
      if (x < r * 1.5) oxList.push(size);
      else if (x > size - r * 1.5) oxList.push(-size);
      if (y < r * 1.5) oyList.push(size);
      else if (y > size - r * 1.5) oyList.push(-size);
      for (const ox of oxList) {
        for (const oy of oyList) {
          const px = x + ox;
          const py = y + oy;
          const g = ctx.createRadialGradient(px, py, 0, px, py, r);
          g.addColorStop(0, 'rgba(128,128,128,0.20)');
          g.addColorStop(1, 'rgba(230,230,230,0.0)');
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.ellipse(px, py, r * 1.45, r * 0.45, ang, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(3.0, 2.1);
    return tex;
  }

  function createLabFloorNormalMap(size = 512) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#8080ff';
    ctx.fillRect(0, 0, size, size);
    for (let i = 0; i < 10000; i++) {
      const x = random() * size;
      const y = random() * size;
      const v = 118 + Math.floor(random() * 25);
      ctx.fillStyle = `rgba(${v},${v + 2},255,${0.12 + random() * 0.20})`;
      ctx.fillRect(x, y, 1 + random() * 1.5, 1);
    }
    ctx.strokeStyle = 'rgba(116,118,255,0.06)';
    for (let i = 0; i < 120; i++) {
      const x = random() * size;
      const y = random() * size;
      const len = 12 + random() * 48;
      const a = random() * Math.PI * 2;
      ctx.lineWidth = 0.7 + random() * 0.8;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + Math.cos(a) * len, y + Math.sin(a) * len);
      ctx.stroke();
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(3.0, 2.1);
    return tex;
  }

  function createSoftOvalTexture(size = 256, color = '0,0,0', alpha = 0.18) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    const g = ctx.createRadialGradient(size * 0.5, size * 0.5, size * 0.02, size * 0.5, size * 0.5, size * 0.50);
    g.addColorStop(0.0, `rgba(${color},${alpha})`);
    g.addColorStop(0.45, `rgba(${color},${alpha * 0.45})`);
    g.addColorStop(1.0, `rgba(${color},0.0)`);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
    return tex;
  }

  function createTailAlbedoMap(size = 512) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    const rng = makeIsolatedRng(0x5A17C4E1);
    // Warm neutral multiplicative dermal base so each strain's tailColor drives hue cleanly.
    ctx.fillStyle = '#efe9e5';
    ctx.fillRect(0, 0, size, size);

    const ringRows = 26;
    const cols = 20;
    const rowH = size / ringRows;
    const colW = size / cols;

    // 1. Subtle longitudinal dermal tonal variation (wrapped seamlessly in U).
    for (let i = 0; i < 42; i++) {
      const x = rng() * size;
      const w = size * (0.04 + rng() * 0.08);
      const warm = rng() > 0.45;
      const alpha = 0.025 + rng() * 0.028;
      const offsets = [0];
      if (x - w < 0) offsets.push(size);
      if (x + w > size) offsets.push(-size);
      for (const ox of offsets) {
        const g = ctx.createLinearGradient(x + ox - w, 0, x + ox + w, 0);
        g.addColorStop(0.0, 'rgba(0,0,0,0)');
        g.addColorStop(0.5, warm ? `rgba(218,176,168,${alpha})` : `rgba(156,144,138,${alpha})`);
        g.addColorStop(1.0, 'rgba(0,0,0,0)');
        ctx.fillStyle = g;
        ctx.fillRect(x + ox - w, 0, w * 2, size);
      }
    }

    // 2. Staggered imbricate annular epidermal scales (~182 delicate rings at repeat.y = 7).
    // Note: CanvasTexture flipY=true maps +V (root->tip) to -Y on canvas.
    for (let r = 0; r < ringRows; r++) {
      const y0 = r * rowH;
      const stagger = (r % 2) * colW * 0.5;

      // Delicate imbricate scale plate luminance ramp (luminous crown -> soft sulcus crease).
      const bandGrad = ctx.createLinearGradient(0, y0, 0, y0 + rowH);
      bandGrad.addColorStop(0.00, 'rgba(112,92,86,0.18)');
      bandGrad.addColorStop(0.15, 'rgba(134,114,106,0.08)');
      bandGrad.addColorStop(0.34, 'rgba(255,250,246,0.09)');
      bandGrad.addColorStop(0.76, 'rgba(248,242,238,0.04)');
      bandGrad.addColorStop(0.92, 'rgba(146,126,118,0.08)');
      bandGrad.addColorStop(1.00, 'rgba(108,88,82,0.16)');
      ctx.fillStyle = bandGrad;
      ctx.fillRect(0, y0, size, rowH);

      // Individual staggered epidermal scale tiles (wrapped cleanly at x=0/size).
      for (let col = 0; col < cols; col++) {
        const x0 = (col * colW + stagger) % size;
        const jitter = (rng() - 0.5) * 14;
        const fill = jitter >= 0
          ? `rgba(255,248,244,${(jitter / 255 * 0.52).toFixed(3)})`
          : `rgba(122,104,98,${(-jitter / 255 * 0.55).toFixed(3)})`;
        const xOffsets = x0 + colW > size ? [0, -size] : [0];
        for (const ox of xOffsets) {
          ctx.fillStyle = fill;
          ctx.fillRect(x0 + ox + 0.8, y0 + rowH * 0.16, colW - 1.6, rowH * 0.72);
          ctx.strokeStyle = 'rgba(122,102,96,0.11)';
          ctx.lineWidth = 0.7;
          ctx.beginPath();
          ctx.moveTo(x0 + ox, y0 + rowH * 0.12);
          ctx.lineTo(x0 + ox + (rng() - 0.5) * 1.0, y0 + rowH * 0.90);
          ctx.stroke();
        }
      }

      // Fine inter-ring epidermal sulcus groove.
      ctx.fillStyle = 'rgba(96,78,72,0.14)';
      ctx.fillRect(0, y0, size, Math.max(1.0, rowH * 0.07));
    }

    // 2b. Subdermal caudal vasculature: bilateral Lateral Caudal Veins (u=0.25, 0.75)
    //     and Ventral Caudal Artery (u=0.50) subtly visible through translucent dermis.
    const drawVesselBand = (uCenter, widthFrac, rgbaCenter) => {
      const cx = uCenter * size;
      const halfW = widthFrac * size;
      const g = ctx.createLinearGradient(cx - halfW, 0, cx + halfW, 0);
      g.addColorStop(0.0, 'rgba(0,0,0,0)');
      g.addColorStop(0.5, rgbaCenter);
      g.addColorStop(1.0, 'rgba(0,0,0,0)');
      ctx.fillStyle = g;
      ctx.fillRect(cx - halfW, 0, halfW * 2, size);
    };
    drawVesselBand(0.25, 0.036, 'rgba(92,68,116,0.16)');
    drawVesselBand(0.75, 0.036, 'rgba(92,68,116,0.16)');
    drawVesselBand(0.50, 0.028, 'rgba(176,56,64,0.15)');

    // 3. Murine scale-margin caudal hair triplets (3 short fine hairs emerging caudally per scale).
    ctx.lineCap = 'round';
    for (let r = 0; r < ringRows; r++) {
      const yBase = r * rowH + rowH * 0.14;
      const stagger = (r % 2) * colW * 0.5;
      for (let col = 0; col < cols; col++) {
        if (rng() > 0.58) continue;
        const xCenter = (col * colW + stagger + colW * (0.28 + rng() * 0.44)) % size;
        const hairCount = rng() > 0.35 ? 3 : 2;
        for (let h = 0; h < hairCount; h++) {
          const hx = (xCenter + (h - (hairCount - 1) * 0.5) * 2.0 + size) % size;
          const hLen = rowH * (0.45 + rng() * 0.44);
          const drift = (rng() - 0.5) * 1.6;
          const alpha = 0.11 + rng() * 0.10;
          ctx.strokeStyle = `rgba(98,84,78,${alpha.toFixed(3)})`;
          ctx.lineWidth = 0.5 + rng() * 0.3;
          const yOffsets = yBase - hLen < 0 ? [0, size] : [0];
          const xOffsets = hx < 4 ? [0, size] : (hx > size - 4 ? [0, -size] : [0]);
          for (const ox of xOffsets) {
            for (const oy of yOffsets) {
              ctx.beginPath();
              ctx.moveTo(hx + ox, yBase + oy);
              ctx.lineTo(hx + ox + drift, yBase + oy - hLen);
              ctx.stroke();
            }
          }
        }
      }
    }

    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(1.0, 7.0);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }

  function createTailRingRoughnessMap(size = 512) {
    const c = document.createElement('canvas'); c.width = size; c.height = size;
    const ctx = c.getContext('2d');
    const rng = makeIsolatedRng(0x3B72D19A);
    const ringRows = 26;
    const rowH = size / ringRows;
    for (let y = 0; y < size; y++) {
      const rowFrac = (y % rowH) / rowH;
      // Imbricate keratinized ring profile: satin scale plate crown, matte inter-ring sulcus.
      const sulcusTop = Math.exp(-Math.pow(rowFrac / 0.12, 2.0));
      const sulcusBot = Math.exp(-Math.pow((1.0 - rowFrac) / 0.10, 2.0));
      const sulcus = Math.max(sulcusTop, sulcusBot);
      const crown = Math.exp(-Math.pow((rowFrac - 0.46) / 0.26, 2.0));
      const grain = (rng() - 0.5) * 5.0;
      const v = Math.floor(THREE.MathUtils.clamp(166 + sulcus * 54 - crown * 16 + grain, 138, 232));
      ctx.fillStyle = `rgb(${v},${v},${v})`;
      ctx.fillRect(0, y, size, 1);
    }
    ctx.globalAlpha = 0.06;
    for (let i = 0; i < 120; i++) {
      const y0 = rng() * size;
      const x0 = rng() * size;
      const shade = 144 + Math.floor(rng() * 42);
      ctx.strokeStyle = `rgb(${shade},${shade},${shade})`;
      ctx.lineWidth = 0.6 + rng() * 0.7;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x0 + (rng() - 0.5) * 3.0, y0 - (8 + rng() * 13));
      ctx.stroke();
    }
    ctx.globalAlpha = 1.0;
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(1.0, 7.0);
    return tex;
  }

  function createTailNormalMap(size = 512) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    const rng = makeIsolatedRng(0x7E29B4C3);
    ctx.fillStyle = '#8080ff';
    ctx.fillRect(0, 0, size, size);
    const ringRows = 26;
    const cols = 20;
    const rowH = size / ringRows;
    const colW = size / cols;
    // Staggered annular epidermal scales aligned 1:1 with tailAlbedoMap & tailRoughnessMap.
    for (let r = 0; r < ringRows; r++) {
      const y0 = r * rowH;
      const stagger = (r % 2) * colW * 0.5;
      // Crisp yet delicate imbricate ring bevel along V across sulcus & crown.
      ctx.fillStyle = 'rgba(128,92,250,0.56)';
      ctx.fillRect(0, y0, size, Math.max(1.2, rowH * 0.13));
      ctx.fillStyle = 'rgba(128,154,252,0.36)';
      ctx.fillRect(0, y0 + rowH * 0.13, size, Math.max(1.2, rowH * 0.17));
      ctx.fillStyle = 'rgba(128,118,254,0.18)';
      ctx.fillRect(0, y0 + rowH * 0.78, size, Math.max(1.2, rowH * 0.22));
      for (let col = 0; col < cols; col++) {
        const x0 = (col * colW + stagger) % size;
        const xOffsets = x0 < 3 ? [0, size] : (x0 > size - 3 ? [0, -size] : [0]);
        for (const ox of xOffsets) {
          ctx.strokeStyle = 'rgba(108,128,248,0.28)';
          ctx.lineWidth = 0.9;
          ctx.beginPath();
          ctx.moveTo(x0 + ox, y0 + rowH * 0.12);
          ctx.lineTo(x0 + ox + (rng() - 0.5) * 0.9, y0 + rowH * 0.90);
          ctx.stroke();
          ctx.strokeStyle = 'rgba(146,128,250,0.20)';
          ctx.lineWidth = 0.7;
          ctx.beginPath();
          ctx.moveTo(x0 + ox + 1.1, y0 + rowH * 0.12);
          ctx.lineTo(x0 + ox + 1.1 + (rng() - 0.5) * 0.9, y0 + rowH * 0.90);
          ctx.stroke();
        }
      }
    }
    // Fine caudal bristle impressions emerging along +V (-Y on canvas).
    ctx.lineCap = 'round';
    for (let i = 0; i < 360; i++) {
      const x = rng() * size;
      const y = rng() * size;
      const len = rowH * (0.48 + rng() * 0.50);
      ctx.strokeStyle = 'rgba(140,146,255,0.24)';
      ctx.lineWidth = 0.7;
      const yOffsets = y - len < 0 ? [0, size] : [0];
      for (const oy of yOffsets) {
        ctx.beginPath();
        ctx.moveTo(x, y + oy);
        ctx.lineTo(x + (rng() - 0.5) * 1.6, y + oy - len);
        ctx.stroke();
      }
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(1.0, 7.0);
    return tex;
  }

  function createEyeIrisMap(size = 256) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    // Organic murine eye map: large deep dark pupil core surrounded by fine
    // radial iris stroma and a soft limbal border so both glossy jet-black
    // C57BL/6 beads and luminous ruby BALB/c eyes show living depth.
    ctx.fillStyle = '#c4b6b4';
    ctx.fillRect(0, 0, size, size);
    const cx = size * 0.5;
    const cy = size * 0.5;
    const g = ctx.createRadialGradient(cx, cy, size * 0.04, cx, cy, size * 0.48);
    g.addColorStop(0.0, '#180f11');
    g.addColorStop(0.32, '#2d1c1f');
    g.addColorStop(0.48, '#3e2422');
    g.addColorStop(0.51, '#997169');
    g.addColorStop(0.78, '#d4bcbd');
    g.addColorStop(0.92, '#785c5e');
    g.addColorStop(1.0, '#4a3638');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
    ctx.lineCap = 'round';
    for (let i = 0; i < 200; i++) {
      const a = (i / 200) * Math.PI * 2 + (random() - 0.5) * 0.04;
      const r0 = size * (0.24 + random() * 0.06);
      const r1 = size * (0.40 + random() * 0.07);
      const shade = 170 + Math.floor(random() * 68);
      ctx.strokeStyle = `rgba(${shade},${shade - 12},${shade - 14},0.16)`;
      ctx.lineWidth = 0.60 + random() * 0.60;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * r0, cy + Math.sin(a) * r0);
      ctx.lineTo(cx + Math.cos(a) * r1, cy + Math.sin(a) * r1);
      ctx.stroke();
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }
  function createAlbinoEyeIrisMap(size = 256) {
    const rng = makeIsolatedRng(0x7A1B0E42);
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    // Keep the pupil and iris close in value under diffuse arena light.
    ctx.fillStyle = '#34151b';
    ctx.fillRect(0, 0, size, size);
    const cx = size * 0.5;
    const cy = size * 0.5;
    ctx.save();
    ctx.translate(cx, cy);
    const g = ctx.createRadialGradient(0, 0, size * 0.02, 0, 0, size * 0.45);
    g.addColorStop(0.0, '#42141e');
    g.addColorStop(0.44, '#561d28');
    g.addColorStop(0.58, '#64212b');
    g.addColorStop(0.73, '#61202a');
    g.addColorStop(1.0, '#34151b');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(0, 0, size * 0.46, 0, Math.PI * 2);
    ctx.fill();
    ctx.lineCap = 'round';
    for (let i = 0; i < 256; i++) {
      const a = (i / 256) * Math.PI * 2 + (rng() - 0.5) * 0.05;
      const r0 = size * (0.215 + rng() * 0.066);
      const r1 = size * (0.36 + rng() * 0.05);
      ctx.strokeStyle = i % 2 ? 'rgba(52,8,14,0.14)' : 'rgba(234,136,154,0.07)';
      ctx.lineWidth = 0.65 + rng() * 0.50;
      ctx.beginPath();
      ctx.moveTo(Math.cos(a) * r0, Math.sin(a) * r0);
      ctx.lineTo(Math.cos(a) * r1, Math.sin(a) * r1);
      ctx.stroke();
    }
    ctx.restore();
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }
  function createEarNormalMap(size = 256) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#8080ff';
    ctx.fillRect(0, 0, size, size);
    const cx = size * 0.5;
    const cy = size * 0.58;
    const maxR = size * 0.48;
    // Fine cartilage grain
    for (let i = 0; i < 220; i++) {
      const a = random() * Math.PI * 2;
      const r = Math.pow(random(), 0.55) * maxR;
      const x = cx + Math.cos(a) * r;
      const y = cy + Math.sin(a) * r * 0.92;
      const d = Math.hypot(x - cx, y - cy);
      if (d > maxR) continue;
      const h = Math.floor(120 + random() * 25);
      ctx.fillStyle = `rgba(${h},${h},255,0.55)`;
      ctx.beginPath();
      ctx.ellipse(x, y, 1.0 + random() * 2.2, 0.7 + random() * 1.6, a, 0, Math.PI * 2);
      ctx.fill();
    }
    // Subtle radial striations (magnified ear look)
    ctx.lineCap = 'round';
    for (let i = 0; i < 120; i++) {
      const a = -Math.PI * 0.75 + random() * Math.PI * 1.5;
      const r0 = maxR * (0.08 + random() * 0.10);
      const r1 = maxR * (0.55 + random() * 0.40);
      const x0 = cx + Math.cos(a) * r0;
      const y0 = cy + Math.sin(a) * r0 * 0.90;
      const x1 = cx + Math.cos(a) * r1;
      const y1 = cy + Math.sin(a) * r1 * 0.92;
      const dx = Math.cos(a) * (8 + random() * 10);
      const dy = Math.sin(a) * (5 + random() * 9);
      const r = Math.max(98, Math.min(158, 128 + dx));
      const g = Math.max(98, Math.min(158, 128 + dy));
      ctx.strokeStyle = `rgba(${Math.floor(r)},${Math.floor(g)},255,${0.06 + random() * 0.07})`;
      ctx.lineWidth = 0.6 + random() * 1.2;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      const mx = (x0 + x1) * 0.5 + (random() - 0.5) * 6;
      const my = (y0 + y1) * 0.5 + (random() - 0.5) * 6;
      ctx.quadraticCurveTo(mx, my, x1, y1);
      ctx.stroke();
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    return tex;
  }
  function createEarRoughnessMap(size = 256) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    const g = ctx.createRadialGradient(size * 0.5, size * 0.55, size * 0.08, size * 0.5, size * 0.55, size * 0.52);
    g.addColorStop(0.0, '#9a9a9a');
    g.addColorStop(0.55, '#b8b8b8');
    g.addColorStop(1.0, '#d0d0d0');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
    for (let i = 0; i < 900; i++) {
      const x = random() * size;
      const y = random() * size;
      const v = 140 + Math.floor(random() * 80);
      ctx.fillStyle = `rgb(${v},${v},${v})`;
      ctx.fillRect(x, y, 1, 1);
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    return tex;
  }
  function createEarAlbedoMap(size = 512) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    const cx = size * 0.5;
    const cy = size * 0.6;
    const maxR = size * 0.48;
    // Neutral skin response lets each strain's material color remain visible.
    const base = ctx.createRadialGradient(cx, cy, size * 0.04, cx, cy, maxR);
    base.addColorStop(0.0, '#f3ece9');
    base.addColorStop(0.35, '#ece3df');
    base.addColorStop(0.65, '#e4d9d4');
    base.addColorStop(0.85, '#d8cbc5');
    base.addColorStop(1.0, '#cbbcb5');
    ctx.fillStyle = base;
    ctx.fillRect(0, 0, size, size);
    // Root warmth remains subtle so it does not tint the whole pinna peach.
    const root = ctx.createRadialGradient(cx, cy + maxR * 0.25, size * 0.04, cx, cy + maxR * 0.30, maxR * 0.60);
    root.addColorStop(0.0, 'rgba(188,112,108,0.12)');
    root.addColorStop(0.5, 'rgba(176,112,108,0.07)');
    root.addColorStop(1.0, 'rgba(170,118,98,0.0)');
    ctx.fillStyle = root;
    ctx.fillRect(0, 0, size, size);
    // Organic branching auricular microvasculature (curved, soft contrast so
    // the pinna reads as delicate translucent living tissue rather than spokes).
    const drawVein = (x0, y0, x1, y1, width, opacity, branches) => {
      ctx.strokeStyle = `rgba(164,58,62,${opacity})`;
      ctx.lineWidth = width;
      ctx.lineCap = 'round';
      ctx.beginPath();
      const dx = x1 - x0;
      const dy = y1 - y0;
      const nx = -dy * (0.12 + (random() - 0.5) * 0.22);
      const ny = dx * (0.12 + (random() - 0.5) * 0.22);
      const c1x = x0 + dx * 0.35 + nx;
      const c1y = y0 + dy * 0.35 + ny;
      const c2x = x0 + dx * 0.72 - nx * 0.55;
      const c2y = y0 + dy * 0.72 - ny * 0.55;
      ctx.moveTo(x0, y0);
      ctx.bezierCurveTo(c1x, c1y, c2x, c2y, x1, y1);
      ctx.stroke();
      if (branches > 0 && width > 0.36) {
        for (let b = 0; b < 2; b++) {
          const bt = 0.42 + random() * 0.40;
          const bx = x0 + dx * bt + (random() - 0.5) * 12;
          const by = y0 + dy * bt + (random() - 0.5) * 12;
          const bx2 = bx + dx * 0.30 + (random() - 0.5) * size * 0.15;
          const by2 = by + dy * 0.30 - random() * size * 0.10;
          drawVein(bx, by, bx2, by2, width * 0.58, opacity * 0.74, branches - 1);
        }
      }
    };
    // Delicate translucent auricular capillary trees curving from the basal concha
    // (3-order dichotomous branching arborization matching Blender Cycles macro ears).
    for (let i = 0; i < 12; i++) {
      const a = -Math.PI * 1.10 + (i / 11) * Math.PI * 1.20 + (random() - 0.5) * 0.09;
      const r0 = size * 0.055;
      const r1 = size * 0.36 + random() * size * 0.09;
      const x0 = cx + Math.cos(a) * r0;
      const y0 = cy + Math.sin(a) * r0;
      const x1 = cx + Math.cos(a) * r1;
      const y1 = cy + Math.sin(a) * r1;
      drawVein(x0, y0, x1, y1, 0.95 + random() * 0.55, 0.24 + random() * 0.09, 3);
    }
    // Deepened warm burgundy-crimson External Auditory Meatus entrance vignette inside conchal bowl
    const meatusGrad = ctx.createRadialGradient(cx, cy + maxR * 0.14, size * 0.01, cx, cy + maxR * 0.14, maxR * 0.25);
    meatusGrad.addColorStop(0.0, 'rgba(58,16,18,0.48)');
    meatusGrad.addColorStop(0.42, 'rgba(116,38,40,0.22)');
    meatusGrad.addColorStop(1.0, 'rgba(0,0,0,0.0)');
    ctx.fillStyle = meatusGrad;
    ctx.fillRect(0, 0, size, size);
    // Fine capillary arcade near the outer third of the pinna
    for (let i = 0; i < 26; i++) {
      const a = -Math.PI * 1.22 + random() * Math.PI * 1.44;
      const r0 = size * (0.14 + random() * 0.15);
      const r1 = size * (0.31 + random() * 0.15);
      const x0 = cx + Math.cos(a) * r0;
      const y0 = cy + Math.sin(a) * r0 * 0.94;
      const x1 = cx + Math.cos(a + (random() - 0.5) * 0.25) * r1;
      const y1 = cy + Math.sin(a + (random() - 0.5) * 0.25) * r1 * 0.96;
      ctx.strokeStyle = `rgba(182,98,98,${0.095 + random() * 0.06})`;
      ctx.lineWidth = 0.50 + random() * 0.55;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      const mx = (x0 + x1) * 0.5 + (random() - 0.5) * 16;
      const my = (y0 + y1) * 0.5 + (random() - 0.5) * 12;
      ctx.quadraticCurveTo(mx, my, x1, y1);
      ctx.stroke();
    }
    // Translucent rim glow (cooler at edges)
    const rim = ctx.createRadialGradient(cx, cy, maxR * 0.75, cx, cy, maxR * 1.05);
    rim.addColorStop(0.0, 'rgba(255,255,255,0.0)');
    rim.addColorStop(0.40, 'rgba(255,245,235,0.0)');
    rim.addColorStop(0.70, 'rgba(240,234,230,0.18)');
    rim.addColorStop(1.0, 'rgba(214,202,196,0.28)');
    ctx.fillStyle = rim;
    ctx.fillRect(0, 0, size, size);
    // Micro mottling for skin texture
    for (let i = 0; i < 1500; i++) {
      const x = random() * size;
      const y = random() * size;
      const v = 200 + Math.floor(random() * 40);
      ctx.fillStyle = `rgba(${v},${v - 5},${v - 8},0.04)`;
      ctx.fillRect(x, y, 1, 1);
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }
  function createNoseAlbedoMap(size = 256) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    const cx = size * 0.5;
    const cy = size * 0.55;
    // Soft pale rosy-ivory base so strain noseColor modulates cleanly from
    // delicate shell-pink (BALB/c) to muted dusky rose-taupe (C57BL/6).
    const g = ctx.createRadialGradient(cx, cy, size * 0.03, cx, cy, size * 0.50);
    g.addColorStop(0.0, '#f6dcd8');
    g.addColorStop(0.48, '#ebd0cc');
    g.addColorStop(1.0, '#cfb5b0');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
    // Gentle capillary warmth around nostril apertures without over-saturating.
    const ring = ctx.createRadialGradient(cx, cy, size * 0.05, cx, cy, size * 0.22);
    ring.addColorStop(0.0, 'rgba(155,72,74,0.06)');
    ring.addColorStop(0.55, 'rgba(170,84,86,0.10)');
    ring.addColorStop(1.0, 'rgba(120,40,40,0.0)');
    ctx.fillStyle = ring;
    ctx.fillRect(0, 0, size, size);
    // Fine pavimentous rhinarium papillae
    for (let i = 0; i < 650; i++) {
      const x = random() * size;
      const y = random() * size;
      const v = 188 + Math.floor(random() * 44);
      ctx.fillStyle = `rgba(${v},${v - 14},${v - 16},0.10)`;
      ctx.beginPath();
      ctx.arc(x, y, 0.7 + random() * 1.1, 0, Math.PI * 2);
      ctx.fill();
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }
  // A broken network of fine creases between raised skin cells. Use a
  // wrapped grid so the normal field also joins on the UV meridian.
  function createNoseNormalMap(size = 256) {
    const cols = 40, rows = 23;
    const cells = Array.from({ length: cols * rows }, () => ({
      x: 0.1 + random() * 0.8, y: 0.1 + random() * 0.8, height: 0.6 + random() * 0.4,
    }));
    const relief = new Float32Array(size * size);
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const u = x * cols / size, v = y * rows / size;
        let first = Infinity, second = Infinity, height = 0;
        for (let j = Math.floor(v) - 1; j <= Math.floor(v) + 1; j++) {
          for (let i = Math.floor(u) - 1; i <= Math.floor(u) + 1; i++) {
            const cell = cells[((j + rows) % rows) * cols + (i + cols) % cols];
            const d = (u - i - cell.x) ** 2 + (v - j - cell.y) ** 2;
            if (d < first) {
              second = first;
              first = d;
              height = cell.height;
            } else if (d < second) second = d;
          }
        }
        relief[y * size + x] = height * THREE.MathUtils.smoothstep(second - first, 0, 0.38);
      }
    }
    const pixels = new Uint8Array(size * size * 4);
    const at = (x, y) => relief[((y + size) % size) * size + (x + size) % size];
    const n = new THREE.Vector3();
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        n.set(at(x - 1, y) - at(x + 1, y), at(x, y - 1) - at(x, y + 1), 1.6).normalize();
        const offset = (y * size + x) * 4;
        pixels[offset] = 128 + 127 * n.x;
        pixels[offset + 1] = 128 + 127 * n.y;
        pixels[offset + 2] = 128 + 127 * n.z;
        pixels[offset + 3] = 255;
      }
    }
    const tex = new THREE.DataTexture(pixels, size, size);
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.generateMipmaps = true;
    tex.needsUpdate = true;
    return tex;
  }
  function createNoseRoughnessMap(size = 256) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    const g = ctx.createRadialGradient(size * 0.5, size * 0.54, size * 0.03, size * 0.5, size * 0.54, size * 0.52);
    g.addColorStop(0.0, '#585858');
    g.addColorStop(1.0, '#bebebe');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
    for (let i = 0; i < 900; i++) {
      const x = random() * size;
      const y = random() * size;
      const v = 112 + Math.floor(random() * 92);
      ctx.fillStyle = `rgb(${v},${v},${v})`;
      ctx.fillRect(x, y, 1, 1);
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
    return tex;
  }
  function createCoatAlbedoMap(colorHex, size = 512) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    const base = new THREE.Color(colorHex);
    const hsl = {}; base.getHSL(hsl);
    const isPaleCoat = hsl.l > 0.68;
    const isDarkCoat = hsl.l < 0.18;
    const isAgouti = hsl.s > 0.16 && hsl.l > 0.12 && hsl.l < 0.62;
    const root = isPaleCoat
      ? base.clone().offsetHSL(0.008, 0.035, -0.062)
      : (isDarkCoat
        ? base.clone().offsetHSL(0.012, 0.04, -0.026)
        : base.clone().offsetHSL(0.0, -0.02, -0.068));
    const subapical = isAgouti
      ? base.clone().offsetHSL(0.025, 0.15, 0.12)
      : (isDarkCoat
        ? base.clone().offsetHSL(0.015, 0.03, 0.030)
        : base.clone().offsetHSL(0.008, 0.01, isPaleCoat ? 0.014 : 0.042));
    const tip = isAgouti
      ? base.clone().offsetHSL(-0.01, -0.05, -0.10)
      : (isDarkCoat
        ? base.clone().offsetHSL(0.012, 0.01, 0.048)
        : base.clone().offsetHSL(0.006, 0.0, isPaleCoat ? 0.024 : 0.060));
    const toRgbTriplet = col => {
      const s = col.clone().convertLinearToSRGB();
      return `${Math.round(s.r * 255)},${Math.round(s.g * 255)},${Math.round(s.b * 255)}`;
    };
    const baseRgb = toRgbTriplet(base);
    const rootRgb = toRgbTriplet(root);
    const subapicalRgb = toRgbTriplet(subapical);
    const tipRgb = toRgbTriplet(tip);
    ctx.fillStyle = `rgb(${baseRgb})`;
    ctx.fillRect(0, 0, size, size);

    // Subtle wrapped undercoat shadow tufts give plush macro-depth without hard seams.
    const drawWrappedStroke = (x0, y0, dx, dy) => {
      const x1 = x0 + dx;
      const y1 = y0 + dy;
      const xOffsets = x1 < 0 ? [0, size] : (x1 > size ? [0, -size] : [0]);
      const yOffsets = y1 < 0 ? [0, size] : (y1 > size ? [0, -size] : [0]);
      for (const ox of xOffsets) {
        for (const oy of yOffsets) {
          ctx.beginPath();
          ctx.moveTo(x0 + ox, y0 + oy);
          ctx.lineTo(x1 + ox, y1 + oy);
          ctx.stroke();
        }
      }
    };

    ctx.lineCap = 'round';
    for (let i = 0; i < 520; i++) {
      const x = random() * size;
      const y = random() * size;
      const len = 14 + random() * 26;
      const alpha = isPaleCoat ? (0.040 + random() * 0.040) : (0.065 + random() * 0.055);
      ctx.strokeStyle = `rgba(${rootRgb},${alpha.toFixed(3)})`;
      ctx.lineWidth = 2.4 + random() * 3.0;
      drawWrappedStroke(x, y, (random() - 0.5) * 4.2, len);
    }

    // Dense combed multi-scale pelage fibers (precomputed sRGB strings avoid per-stroke Color allocs).
    for (let i = 0; i < 9500; i++) {
      const x = random() * size;
      const y = random() * size;
      const len = 7 + random() * 20;
      const roll = random();
      const rgb = roll < 0.36 ? rootRgb : (roll < 0.74 ? subapicalRgb : tipRgb);
      const alpha = isPaleCoat
        ? (0.085 + random() * 0.12)
        : (isDarkCoat ? (0.13 + random() * 0.16) : (0.12 + random() * 0.16));
      ctx.strokeStyle = `rgba(${rgb},${alpha.toFixed(3)})`;
      ctx.lineWidth = 0.48 + random() * 0.88;
      drawWrappedStroke(x, y, (random() - 0.5) * 2.0, len);
    }

    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    // Exact integer U repeat eliminates the sphere seam down the cheek and flank.
    tex.repeat.set(4.0, 2.0);
    tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = 8;
    return tex;
  }
  function createCoatNormalMap(size = 256) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#8080ff';
    ctx.fillRect(0, 0, size, size);
    ctx.lineCap = 'round';
    for (let i = 0; i < 4600; i++) {
      const x = random() * size, y = random() * size;
      const span = 5 + random() * 14;
      const bend = (random() - 0.5) * 1.2;
      const yOffsets = y + span > size ? [0, -size] : [0];
      for (const oy of yOffsets) {
        for (const [offset, red] of [[-0.50, 112], [0.50, 144]]) {
          ctx.strokeStyle = `rgba(${red},128,252,0.28)`;
          ctx.lineWidth = 0.78;
          ctx.beginPath();
          ctx.moveTo(x + offset, y + oy);
          ctx.quadraticCurveTo(x + offset + bend, y + oy + span * 0.5, x + offset + bend * 0.4, y + oy + span);
          ctx.stroke();
        }
      }
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(4.0, 2.0);
    return tex;
  }
  function createCoatRoughnessMap(size = 256) {
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#c8c8c8';
    ctx.fillRect(0, 0, size, size);
    ctx.lineCap = 'round';
    for (let i = 0; i < 2400; i++) {
      const x = random() * size;
      const y = random() * size;
      const len = 4 + random() * 11;
      const v = 160 + Math.floor(random() * 64);
      ctx.strokeStyle = `rgba(${v},${v},${v},0.30)`;
      ctx.lineWidth = 0.9 + random() * 1.2;
      const yOffsets = y + len > size ? [0, -size] : [0];
      for (const oy of yOffsets) {
        ctx.beginPath();
        ctx.moveTo(x, y + oy);
        ctx.lineTo(x + (random() - 0.5) * 1.3, y + oy + len);
        ctx.stroke();
      }
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(3.0, 2.0);
    return tex;
  }
  const padNormalMap = createPadNormalMap();
  const coatNormalMap = createCoatNormalMap();
  const coatRoughnessMap = createCoatRoughnessMap();
  const tailAlbedoMap = createTailAlbedoMap();
  const tailRoughnessMap = createTailRingRoughnessMap();
  const tailNormalMap = createTailNormalMap();
  const eyeIrisMap = createEyeIrisMap();
  const albinoEyeIrisMap = createAlbinoEyeIrisMap();
  const earNormalMap = createEarNormalMap();
  const earRoughnessMap = createEarRoughnessMap();
  const earAlbedoMap = createEarAlbedoMap();
  const noseAlbedoMap = createNoseAlbedoMap();
  const noseNormalMap = createNoseNormalMap();
  const noseRoughnessMap = createNoseRoughnessMap();
  const labFloorAlbedoMap = createLabFloorAlbedoMap();
  const labFloorRoughnessMap = createLabFloorRoughnessMap();
  const labFloorNormalMap = createLabFloorNormalMap();
  const urineSpotTexture = createSoftOvalTexture(256, '147,116,62', 0.085);
  const shadowSmudgeTexture = createSoftOvalTexture(256, '46,39,31', 0.13);

  function makeIsolatedRng(seed) {
    let st = seed >>> 0;
    return () => {
      st = (st + 0x6D2B79F5) >>> 0;
      let v = st;
      v = Math.imul(v ^ (v >>> 15), v | 1);
      v ^= v + Math.imul(v ^ (v >>> 7), v | 61);
      return ((v ^ (v >>> 14)) >>> 0) / 4294967296;
    };
  }

  function createHomeCageBeddingMaps(size = 512) {
    const rng = makeIsolatedRng(0x51C39E4D);
    const cAlb = document.createElement('canvas'); cAlb.width = cAlb.height = size;
    const cNrm = document.createElement('canvas'); cNrm.width = cNrm.height = size;
    const cRgh = document.createElement('canvas'); cRgh.width = cRgh.height = size;
    const ctxA = cAlb.getContext('2d');
    const ctxN = cNrm.getContext('2d');
    const ctxR = cRgh.getContext('2d');

    // Deep inter-granule shadow substrate
    ctxA.fillStyle = '#736858';
    ctxA.fillRect(0, 0, size, size);
    ctxN.fillStyle = '#8080ff';
    ctxN.fillRect(0, 0, size, size);
    ctxR.fillStyle = '#dcdcdc';
    ctxR.fillRect(0, 0, size, size);

    // Dense overlapping corncob & aspen wood-chip granules (tileable across seams)
    const granuleCount = 5400;
    for (let i = 0; i < granuleCount; i++) {
      const x = rng() * size;
      const y = rng() * size;
      const isShaving = rng() < 0.28;
      const w = isShaving ? (6 + rng() * 14) : (3.5 + rng() * 7.5);
      const h = isShaving ? (2.2 + rng() * 4.8) : (2.8 + rng() * 6.2);
      const ang = rng() * Math.PI;
      const toneRoll = rng();
      let rC;
      let gC;
      let bC;
      if (toneRoll < 0.16) {
        // Dark bark / toasted hull fleck
        const d = 76 + Math.floor(rng() * 38);
        rC = d + 10; gC = d + 4; bC = d - 6;
      } else if (toneRoll < 0.72) {
        // Natural oat / corncob medium granule
        const m = 148 + Math.floor(rng() * 46);
        rC = m + 12; gC = m + 6; bC = m - 10;
      } else {
        // Bright aspen / birch chip highlight
        const l = 198 + Math.floor(rng() * 42);
        rC = Math.min(246, l + 8); gC = Math.min(242, l + 4); bC = Math.max(170, l - 12);
      }

      const nx = Math.floor(128 + Math.cos(ang) * (16 + rng() * 18));
      const ny = Math.floor(128 + Math.sin(ang) * (16 + rng() * 18));
      const rv = 176 + Math.floor(rng() * 62);

      // Wrap tile draws near borders for seamless RepeatWrapping
      const oxList = [0];
      const oyList = [0];
      if (x < 16) oxList.push(size);
      else if (x > size - 16) oxList.push(-size);
      if (y < 16) oyList.push(size);
      else if (y > size - 16) oyList.push(-size);

      for (const ox of oxList) {
        for (const oy of oyList) {
          const px = x + ox;
          const py = y + oy;
          // Subtle crevice shadow under each granule
          ctxA.save();
          ctxA.translate(px + 0.9, py + 1.0);
          ctxA.rotate(ang);
          ctxA.fillStyle = 'rgba(38,33,27,0.34)';
          ctxA.fillRect(-w * 0.52, -h * 0.52, w * 1.04, h * 1.04);
          ctxA.restore();

          ctxA.save();
          ctxA.translate(px, py);
          ctxA.rotate(ang);
          ctxA.fillStyle = `rgb(${rC},${gC},${bC})`;
          ctxA.fillRect(-w * 0.5, -h * 0.5, w, h);
          ctxA.fillStyle = 'rgba(255,250,240,0.14)';
          ctxA.fillRect(-w * 0.45, -h * 0.45, w * 0.9, h * 0.32);
          ctxA.restore();

          ctxN.save();
          ctxN.translate(px, py);
          ctxN.rotate(ang);
          ctxN.fillStyle = `rgb(${nx},${ny},248)`;
          ctxN.fillRect(-w * 0.5, -h * 0.5, w, h);
          ctxN.restore();

          ctxR.save();
          ctxR.translate(px, py);
          ctxR.rotate(ang);
          ctxR.fillStyle = `rgb(${rv},${rv},${rv})`;
          ctxR.fillRect(-w * 0.5, -h * 0.5, w, h);
          ctxR.restore();
        }
      }
    }

    const albedo = new THREE.CanvasTexture(cAlb);
    albedo.wrapS = albedo.wrapT = THREE.RepeatWrapping;
    albedo.repeat.set(3.8, 2.7);
    albedo.colorSpace = THREE.SRGBColorSpace;
    albedo.anisotropy = 8;

    const normal = new THREE.CanvasTexture(cNrm);
    normal.wrapS = normal.wrapT = THREE.RepeatWrapping;
    normal.repeat.set(3.8, 2.7);

    const roughness = new THREE.CanvasTexture(cRgh);
    roughness.wrapS = roughness.wrapT = THREE.RepeatWrapping;
    roughness.repeat.set(3.8, 2.7);

    return { albedo, normal, roughness };
  }
  function createPawSkinMaps(size = 128) {
    const rng = makeIsolatedRng(0x4C81D92B);
    // 1. Digital skin normal map: fine transverse epidermal annular creases
    //    characteristic of murine phalanges plus subtle dermal micro-grain.
    const cDig = document.createElement('canvas'); cDig.width = cDig.height = size;
    const dCtx = cDig.getContext('2d');
    dCtx.fillStyle = '#8080ff';
    dCtx.fillRect(0, 0, size, size);
    const rings = 18;
    const bandH = size / rings;
    for (let r = 0; r < rings; r++) {
      const y0 = r * bandH;
      const g = dCtx.createLinearGradient(0, y0, 0, y0 + bandH);
      g.addColorStop(0.0, 'rgb(128,154,250)');
      g.addColorStop(0.28, 'rgb(128,128,255)');
      g.addColorStop(0.76, 'rgb(128,108,248)');
      g.addColorStop(1.0, 'rgb(128,150,250)');
      dCtx.fillStyle = g;
      dCtx.fillRect(0, y0, size, bandH + 0.5);
    }
    for (let i = 0; i < 420; i++) {
      const x = rng() * size;
      const y = rng() * size;
      const nx = 121 + Math.floor(rng() * 14);
      const ny = 121 + Math.floor(rng() * 14);
      dCtx.fillStyle = `rgba(${nx},${ny},255,0.32)`;
      dCtx.beginPath();
      dCtx.arc(x, y, 0.8 + rng() * 1.4, 0, Math.PI * 2);
      dCtx.fill();
    }
    const digitNormal = new THREE.CanvasTexture(cDig);
    digitNormal.wrapS = digitNormal.wrapT = THREE.RepeatWrapping;

    // 2. Dorsal paw albedo & normal maps: subtle longitudinal fine pelage
    //    streaks and soft metacarpal/metatarsal vascular tonal warmth.
    const cAlb = document.createElement('canvas'); cAlb.width = cAlb.height = size;
    const aCtx = cAlb.getContext('2d');
    const cNrm = document.createElement('canvas'); cNrm.width = cNrm.height = size;
    const nCtx = cNrm.getContext('2d');
    aCtx.fillStyle = '#f3ece9';
    aCtx.fillRect(0, 0, size, size);
    nCtx.fillStyle = '#8080ff';
    nCtx.fillRect(0, 0, size, size);
    // Soft vascular warmth distally, slightly brighter silky sheen dorsally.
    const grad = aCtx.createLinearGradient(0, 0, 0, size);
    grad.addColorStop(0.0, 'rgba(232,226,222,0.22)');
    grad.addColorStop(0.55, 'rgba(248,244,242,0.10)');
    grad.addColorStop(1.0, 'rgba(238,205,200,0.20)');
    aCtx.fillStyle = grad;
    aCtx.fillRect(0, 0, size, size);
    for (let i = 0; i < 520; i++) {
      const x = rng() * size;
      const y = rng() * size;
      const len = 5 + rng() * 12;
      const drift = (rng() - 0.5) * 2.2;
      const light = rng() > 0.35;
      aCtx.strokeStyle = light
        ? `rgba(255,252,248,${(0.10 + rng() * 0.14).toFixed(3)})`
        : `rgba(196,178,172,${(0.06 + rng() * 0.08).toFixed(3)})`;
      aCtx.lineWidth = 0.7 + rng() * 0.9;
      aCtx.beginPath();
      aCtx.moveTo(x, y);
      aCtx.lineTo(x + drift, y + len);
      aCtx.stroke();

      nCtx.strokeStyle = light ? 'rgba(140,132,255,0.38)' : 'rgba(116,124,255,0.34)';
      nCtx.lineWidth = 0.9;
      nCtx.beginPath();
      nCtx.moveTo(x, y);
      nCtx.lineTo(x + drift, y + len);
      nCtx.stroke();
    }
    const dorsalAlbedo = new THREE.CanvasTexture(cAlb);
    dorsalAlbedo.wrapS = dorsalAlbedo.wrapT = THREE.RepeatWrapping;
    dorsalAlbedo.colorSpace = THREE.SRGBColorSpace;
    const dorsalNormal = new THREE.CanvasTexture(cNrm);
    dorsalNormal.wrapS = dorsalNormal.wrapT = THREE.RepeatWrapping;
    return { digitNormal, dorsalAlbedo, dorsalNormal };
  }
  const pawSkinMaps = createPawSkinMaps();
  // Lazy-generated Home Cage bedding maps save 16,200+ rotated canvas fills when
  // booting Open Field or other non-bedding arenas.
  let _homeCageBeddingMaps = null;
  function getHomeCageBeddingMaps() {
    if (!_homeCageBeddingMaps) {
      _homeCageBeddingMaps = createHomeCageBeddingMaps();
      sharedResources.add(_homeCageBeddingMaps.albedo);
      sharedResources.add(_homeCageBeddingMaps.normal);
      sharedResources.add(_homeCageBeddingMaps.roughness);
    }
    return _homeCageBeddingMaps;
  }

  // ═══════════════════════════════════════════════════════════════
  // 4. PBR MATERIALS
  // ═══════════════════════════════════════════════════════════════
  // Biological dermal & keratin materials rely on single-pass linear-HDR SSS
  // (AnnolidShaders.applySSSShader) rather than glass `transmission > 0`,
  // avoiding a full second scene render pass and white refraction artifacts.
  const fleshMatBase = new THREE.MeshPhysicalMaterial({
    roughness: 0.58,
    clearcoat: 0.05, clearcoatRoughness: 0.42,
    sheen: 0.24, sheenColor: new THREE.Color(0xead2cc), sheenRoughness: 0.68,
  });
  const clawMat = new THREE.MeshPhysicalMaterial({
    color: 0xf4eee6, roughness: 0.16, metalness: 0.0,
    clearcoat: 0.90, clearcoatRoughness: 0.10, envMapIntensity: 1.45,
    sheen: 0.18, sheenColor: new THREE.Color(0xfff8f0), sheenRoughness: 0.38,
    ior: 1.54,
  });
  // Two-layer eye with subtle iris stroma depth + ultra-clear wet tear-film cornea catchlights
  const eyeMat = new THREE.MeshPhysicalMaterial({
    color: 0x050404, map: eyeIrisMap, roughness: 0.14, metalness: 0.0,
    clearcoat: 0.92, clearcoatRoughness: 0.04, envMapIntensity: 1.45,
    ior: 1.38,
  });
  const corneaMat = new THREE.MeshPhysicalMaterial({
    color: 0xe6f4ff, transparent: true, opacity: 0.06,
    depthWrite: false,
    roughness: 0.010, metalness: 0.0, ior: 1.42,
    clearcoat: 1.0, clearcoatRoughness: 0.018, envMapIntensity: 2.85,
  });

  function createHairlessSkinAlbedoMap(colorHex, size = 256) {
    const rng = makeIsolatedRng(0x6E8D3A11);
    const c = document.createElement('canvas'); c.width = c.height = size;
    const ctx = c.getContext('2d');
    const base = new THREE.Color(colorHex).convertLinearToSRGB();
    const r0 = Math.round(base.r * 255);
    const g0 = Math.round(base.g * 255);
    const b0 = Math.round(base.b * 255);
    ctx.fillStyle = `rgb(${r0},${g0},${b0})`;
    ctx.fillRect(0, 0, size, size);
    // Soft subdermal vascular mottling (wrapped seamlessly across tile edges)
    for (let i = 0; i < 42; i++) {
      const x = rng() * size;
      const y = rng() * size;
      const rad = size * (0.06 + rng() * 0.14);
      const warm = rng() > 0.45;
      const oxList = [0];
      const oyList = [0];
      if (x < rad) oxList.push(size);
      else if (x > size - rad) oxList.push(-size);
      if (y < rad) oyList.push(size);
      else if (y > size - rad) oyList.push(-size);
      for (const ox of oxList) {
        for (const oy of oyList) {
          const px = x + ox;
          const py = y + oy;
          const g = ctx.createRadialGradient(px, py, 0, px, py, rad);
          g.addColorStop(0.0, warm ? 'rgba(218,142,138,0.085)' : 'rgba(255,236,232,0.075)');
          g.addColorStop(1.0, 'rgba(0,0,0,0.0)');
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(px, py, rad, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    // Fine dermal pore grain & subtle transverse skin creases
    for (let i = 0; i < 2400; i++) {
      const x = rng() * size;
      const y = rng() * size;
      ctx.fillStyle = rng() > 0.5
        ? 'rgba(204,142,138,0.055)'
        : 'rgba(255,244,240,0.050)';
      ctx.fillRect(x, y, 1.4, 1.0);
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(3.0, 2.0);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }

  const muzzleCenter = new THREE.Vector3();
  function createCoatMaterial(furColor, skinColor, density, params, options = {}) {
    const fur = new THREE.Color(furColor);
    const skin = new THREE.Color(skinColor);
    const hsl = {}; fur.getHSL(hsl);
    const isPale = hsl.l > 0.65;
    const isDark = hsl.l < 0.18;
    const isHairless = density <= 0;
    const albedoMap = options.reuseMap ?? (
      isHairless
        ? createHairlessSkinAlbedoMap(skinColor)
        : createCoatAlbedoMap(furColor)
    );
    const material = new THREE.MeshPhysicalMaterial({
      // The albedo map already contains the strain pigment. Keeping the
      // material tint neutral avoids multiplying dark coats into black.
      color: 0xffffff,
      roughness: isHairless ? 0.60 : (isPale ? 0.88 : (isDark ? 0.86 : 0.84)),
      envMapIntensity: isHairless ? 0.34 : (isPale ? 0.32 : (isDark ? 0.28 : 0.34)),
      metalness: 0.0,
      clearcoat: isHairless ? 0.05 : 0.0,
      clearcoatRoughness: isHairless ? 0.52 : 0.68,
      sheen: isHairless ? 0.22 : (isPale ? 0.72 : (isDark ? 0.42 : 0.50)),
      sheenColor: isDark
        ? new THREE.Color(0x302b2f)
        : (isPale
          ? new THREE.Color(0xfcf8f2)
          : (isHairless ? skin : fur).clone().offsetHSL(0.005, -0.01, 0.09)),
      sheenRoughness: isHairless ? 0.62 : (isDark ? 0.62 : 0.58),
      map: albedoMap,
      normalMap: isHairless ? padNormalMap : coatNormalMap,
      normalScale: isHairless
        ? new THREE.Vector2(0.08, 0.08)
        : (isPale
          ? new THREE.Vector2(0.08 + density * 0.05, 0.09 + density * 0.05)
          : new THREE.Vector2(0.10 + density * 0.06, 0.11 + density * 0.07)),
      roughnessMap: isHairless ? null : coatRoughnessMap,
    });
    if (options.noseColor && !isHairless) {
      // Thinning fur reveals skin even in a dark strain. Blend the two
      // pigments in linear light before the coat lighting and vertex shade.
      const skinTint = new THREE.Color(options.noseColor);
      material.customProgramCacheKey = () => 'mouse-muzzle';
      material.onBeforeCompile = shader => {
        shader.uniforms.uMuzzleCenter = { value: muzzleCenter };
        shader.uniforms.uMuzzleSkin = { value: skinTint };
        shader.vertexShader = 'uniform vec3 uMuzzleCenter; varying float vBareSkin;\n' +
          shader.vertexShader.replace('#include <begin_vertex>', `
            #include <begin_vertex>
            float d = length((position - uMuzzleCenter) * vec3(0.93, 1.1, 1.0));
            vBareSkin = 0.57 * (1.0 - smoothstep(0.026, 0.177, d));
          `);
        shader.fragmentShader = 'uniform vec3 uMuzzleSkin; varying float vBareSkin;\n' +
          shader.fragmentShader.replace('#include <map_fragment>', `
            #include <map_fragment>
            diffuseColor.rgb = mix(diffuseColor.rgb, uMuzzleSkin, vBareSkin);
          `);
      };
    }
    if (!isHairless && annolidShaders?.applyFurShader && params?.enableFurShader !== false) {
      const rootCol = fur.clone().offsetHSL(0.005, 0.01, isPale ? -0.030 : -0.020);
      const tipCol = isDark
        ? fur.clone().offsetHSL(0.012, 0.01, 0.055)
        : fur.clone().offsetHSL(0.008, -0.01, isPale ? 0.024 : 0.068);
      annolidShaders.applyFurShader(material, {
        anisotropy: isPale ? 28.0 : (isDark ? 34.0 : 32.0),
        specIntensity: isPale ? 0.052 : (isDark ? 0.054 : 0.064),
        rootColor: [rootCol.r, rootCol.g, rootCol.b],
        tipColor: [tipCol.r, tipCol.g, tipCol.b],
        flowDir: [0.0, -0.08, -0.996],
      });
    } else if (isHairless && annolidShaders?.applySSSShader && params?.enableSSS !== false) {
      annolidShaders.applySSSShader(material, {
        scatterColor: [skin.r * 0.92, skin.g * 0.72, skin.b * 0.68],
        thickness: (params.sssThickness ?? 0.45) * 0.48,
        distortion: 0.24,
        wrap: params.sssWrap ?? 0.52,
        backlight: (params.sssBacklight ?? 0.6) * 0.52,
      });
    }
    if (params.enableMicroDetail !== false && annolidShaders?.applyMicroDetail) {
      annolidShaders.applyMicroDetail(material, {
        scale: Math.max(38.0, (params.microScale ?? 80.0) * 0.62),
        strength: Math.min(isPale ? 0.006 : 0.012, (params.microStrength ?? 0.06) * (isPale ? 0.10 : 0.20)),
      });
    }
    return material;
  }

  function enhanceFurMaterial(material, furColor, isUndercoat = false) {
    const base = new THREE.Color(furColor);
    const hsl = {}; base.getHSL(hsl);
    const isPale = hsl.l > 0.65;
    const isDark = hsl.l < 0.18;
    material.color.copy(base).offsetHSL(
      isDark ? 0.006 : 0.004,
      isPale ? 0.003 : 0.0,
      isUndercoat
        ? (isPale ? -0.006 : (isDark ? 0.006 : -0.010))
        : (isPale ? 0.010 : (isDark ? 0.022 : 0.016))
    );
    material.transparent = false;
    material.depthWrite = true;
    material.envMapIntensity = isUndercoat ? (isPale ? 0.24 : 0.22) : (isDark ? 0.34 : 0.34);
    if (material.isMeshPhysicalMaterial) {
      material.roughness = isDark ? 0.80 : (isPale ? 0.85 : 0.79);
      material.sheen = isUndercoat ? 0.28 : (isDark ? 0.52 : 0.72);
      material.sheenColor = isDark
        ? new THREE.Color(0x3a3438)
        : (isPale
          ? new THREE.Color(0xfdfaf5)
          : base.clone().offsetHSL(0.008, -0.02, 0.12));
      material.sheenRoughness = isUndercoat ? 0.82 : (isDark ? 0.58 : 0.60);
    }
    return material;
  }

  // ═══════════════════════════════════════════════════════════════
  // 5. DEFORMATION FUNCTIONS
  // ═══════════════════════════════════════════════════════════════
  function weldParametricSeamNormals(geometry, radialSegments, rings) {
    const nrm = geometry.attributes.normal;
    if (!nrm || !radialSegments || !rings) return;
    const row = radialSegments + 1;
    if (nrm.count < (rings + 1) * row) return;
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();
    for (let r = 0; r <= rings; r++) {
      const i0 = r * row;
      const i1 = i0 + radialSegments;
      a.fromBufferAttribute(nrm, i0);
      b.fromBufferAttribute(nrm, i1);
      a.add(b);
      if (a.lengthSq() > 1e-10) {
        a.normalize();
        nrm.setXYZ(i0, a.x, a.y, a.z);
        nrm.setXYZ(i1, a.x, a.y, a.z);
      }
    }
    nrm.needsUpdate = true;
  }

  function deform(geometry, deformFn) {
    const pos = geometry.attributes.position;
    const v = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i);
      deformFn(v);
      pos.setXYZ(i, v.x, v.y, v.z);
    }
    geometry.computeVertexNormals();
    const p = geometry.parameters;
    if (p && p.widthSegments && p.heightSegments) {
      weldParametricSeamNormals(geometry, p.widthSegments, p.heightSegments);
    }
    return geometry;
  }

  const deformBody = (v) => {
    const zNorm = (v.z + 1) / 2;
    // Authentic C2-continuous murine pear silhouette matching C57BL/6 & BALB/c dorsal
    // and lateral lab recordings: broad U-rounded hindquarters & muscular pelvic haunches
    // tapering cleanly through a trim supple waist into sleeker shoulders and continuous nape.
    const rumpRoundness = Math.exp(-Math.pow((zNorm - 0.11) / 0.13, 2.0));
    const rearMass = Math.exp(-Math.pow((zNorm - 0.26) / 0.26, 2.0));
    const shoulderSlope = THREE.MathUtils.smoothstep(zNorm, 0.48, 0.96);
    const waistNarrow = Math.exp(-Math.pow((zNorm - 0.57) / 0.18, 2.0));
    const lateral = (
      0.91
      + rumpRoundness * 0.20
      + rearMass * 0.22 * (PROP.haunchWidth / 1.02)
      - shoulderSlope * (0.13 - (PROP.shoulderWidth - 0.88) * 0.22)
      - waistNarrow * (1.0 - PROP.waistTaper) * 0.22
    );
    v.x *= lateral * PROP.bodyGirthX;
    // Athletic vertical profile with gentle lumbar fullness and clear ventral underline
    // so the crouched limbs read cleanly underneath rather than protruding from an egg.
    v.y *= (0.84 + rearMass * 0.12 + rumpRoundness * 0.055 - zNorm * 0.085) * PROP.bodyGirthY;
    v.z *= PROP.bodyLength;
    // Smooth elliptical flank curvature so top view shows zero hard shelf.
    const sideBlend = THREE.MathUtils.clamp((Math.abs(v.y) - 0.05) / 0.72, 0, 1);
    v.x *= 0.96 + sideBlend * 0.04;

    // Dorsal thoracolumbar arch: natural gentle murine kyphotic curve peaking over lumbar
    // spine, rounding softly toward the sacrum, and flowing smoothly over the withers into
    // the cervical nape (eliminating the sunken notch behind the skull).
    const hump = Math.exp(-Math.pow((zNorm - 0.34) / 0.26, 2.0));
    const rump = Math.exp(-Math.pow((zNorm - 0.10) / 0.13, 2.0));
    const withers = Math.exp(-Math.pow((zNorm - 0.76) / 0.18, 2.0));
    const napeBridge = THREE.MathUtils.smoothstep(zNorm, 0.74, 0.96) * Math.max(0, v.y);
    v.y += hump * 0.195 + rump * 0.048 + withers * 0.145 + napeBridge * 0.070 - shoulderSlope * 0.012;

    // Trimmed, supple ventrum: natural subtle abdominal fullness over the hindlimbs
    // without an overly low-hanging egg belly.
    const yRef = v.y;
    const bellyWidth = Math.exp(-Math.pow((zNorm - 0.39) / 0.29, 2.0));
    const bellyMask = 1 - THREE.MathUtils.smoothstep(yRef, -0.66, 0.16);
    const bellyInfluence = bellyWidth * bellyMask;
    v.x *= 1.0 + bellyInfluence * 0.065;
    const dropMask = 1 - THREE.MathUtils.smoothstep(yRef, -0.24, 0.20);
    const rearDrop = Math.exp(-Math.pow((zNorm - 0.25) / 0.22, 2.0));
    v.y -= (bellyWidth * 0.072 + rearDrop * 0.076) * dropMask;

    const lowerBlend = THREE.MathUtils.smoothstep(0.08 - yRef, 0.0, 0.48);
    // Keep caudal tuck gentle and localized right near the perineum/tail root.
    const groinTuck = Math.exp(-Math.pow((zNorm - 0.06) / 0.12, 2.0)) * 0.080;
    let chestDrop = THREE.MathUtils.clamp((zNorm - 0.68) / 0.32, 0, 1);
    chestDrop = chestDrop * chestDrop * (3.0 - 2.0 * chestDrop) * 0.056;
    const targetY = v.y * 0.85 + groinTuck - chestDrop;
    v.y = THREE.MathUtils.lerp(v.y, targetY, lowerBlend);

    // Blend shoulder blades and the lower, forward-swept haunch across
    // the flank. Hard x/y cutoffs produce discontinuities in coat normals.
    const flank = THREE.MathUtils.smoothstep(Math.abs(v.x), 0.06, 0.52);
    const scapula = Math.exp(-(((zNorm - 0.735 + v.y * 0.045) / 0.105) ** 2));
    const hip = Math.exp(-(((zNorm - 0.235 + v.y * 0.068) / 0.146) ** 2));
    const lower = 1 - THREE.MathUtils.smoothstep(v.y, -0.44, 0.16);
    const tuck = Math.exp(-(((zNorm - 0.49) / 0.145) ** 2));
    v.x *= 1 + flank * (scapula * 0.058 + hip * (0.045 + lower * 0.10) - tuck * 0.036);
    v.y += flank * (scapula * (0.036 - lower * 0.115) - hip * lower * 0.084)
      + lower * tuck * 0.062;

    // Keep rump broadly U-rounded and curve gently downward over the sacrum into
    // the low pelvic base (real crouched mouse rump rather than a floating cone).
    const sacralDrop = Math.pow(1.0 - THREE.MathUtils.smoothstep(zNorm, 0.0, 0.24), 1.55) * 0.072;
    v.y -= sacralDrop;
    // Round the back of the pelvis around the tail insertion.
    const pelvicCap = 1 - THREE.MathUtils.smoothstep(zNorm, 0.0, 0.18);
    v.y += pelvicCap * (v.y + sacralDrop) * 0.34;
    if (zNorm < 0.09) {
      const tailBlend = THREE.MathUtils.smoothstep(zNorm, 0.0, 0.09);
      v.x *= 0.96 + tailBlend * 0.04;
      v.y *= 0.94 + tailBlend * 0.06;
    }

    // Smooth C2 anterior taper merging tangentially into the broad cervical nape.
    if (zNorm > 0.60) {
      const neckT = THREE.MathUtils.smoothstep(zNorm, 0.60, 0.99);
      v.x *= 1.0 - neckT * 0.28;
      v.y *= 1.0 - neckT * (v.y >= 0 ? 0.14 : 0.12);
    }
  };

  const deformHead = (v) => {
    const zNorm = (v.z + 1) / 2;
    const smooth = THREE.MathUtils.smoothstep;
    // Blunt the rostral pole gently into a small rounded murine muzzle tip that
    // carries the rhinarium without creating a bulbous knob or needle spike.
    const tipZone = smooth(zNorm, 0.82, 1.0);
    const ringRadius = Math.sqrt(Math.max(0, 1 - v.z * v.z));
    const blunt = 1.0 + tipZone * 0.40 * (1.0 - ringRadius);
    v.x *= blunt;
    v.y *= blunt;
    v.z -= tipZone * tipZone * 0.048;

    // Sleek murine wedge (micro-CT proportions): gently domed cranium transitioning
    // into an elongated, delicate tapered rostrum with a noticeably lean, tucked mandible
    // so front & side profiles read like a real mouse rather than a round cheek ball.
    const rostral = smooth(zNorm, 0.22, 1.0);
    v.x *= (1.0 - 0.61 * rostral) * PROP.snoutWidth * 0.77;
    const dorsalMask = smooth(v.y, -0.14, 0.24);
    const vertBase = THREE.MathUtils.lerp(0.50, 0.82, dorsalMask);
    v.y *= (1.0 - 0.48 * rostral) * vertBase;
    v.z *= PROP.snoutLength * 1.08;
    // Slight natural forward-downward rostral slope characteristic of sniffing rodents.
    v.y -= zNorm * 0.115;

    // Seamless occipital sweep into the cervical mantle (no proud circular cheek step),
    // with restrained, slender zygomatic fullness below the orbits.
    const occipitalBlend = THREE.MathUtils.smoothstep(zNorm, 0.02, 0.56);
    v.x *= 0.88 + occipitalBlend * 0.12;
    v.y *= 0.90 + occipitalBlend * 0.10;
    const cheek = Math.exp(-Math.pow((zNorm - 0.46) / 0.18, 2.0));
    const lowerMask = 1.0 - smooth(v.y, -0.12, 0.20);
    v.x *= 1.0 + cheek * lowerMask * PROP.cheekFullness * 0.25;

    // Retrognathic tucked rodent lower jaw: sweeps cleanly upward from throat to a small
    // recessed chin tucked back underneath the overhanging upper muzzle.
    const ventral = 1.0 - smooth(v.y, -0.20, 0.04);
    const jawTuck = smooth(zNorm, 0.36, 0.96);
    v.x *= 1.0 - ventral * jawTuck * 0.33;
    v.y += ventral * smooth(zNorm, 0.46, 0.98) * 0.084;
    const chin = Math.exp(-Math.pow((zNorm - 0.82) / 0.08, 2.0));
    v.y -= ventral * chin * 0.010;
    const overhang = smooth(zNorm, 0.74, 1.0);
    v.z -= ventral * overhang * 0.068;

    // Sculpted orbital fossa + soft supraorbital brow ridge so eyes nestle organically
    // inside the cranium instead of sitting proud on a smooth egg surface.
    const orbitZ = Math.exp(-Math.pow((zNorm - 0.64) / 0.11, 2.0));
    const orbitY = Math.exp(-Math.pow((v.y - 0.12) / 0.14, 2.0));
    const latMask = smooth(Math.abs(v.x), 0.12, 0.32);
    v.x *= 1.0 - orbitZ * orbitY * latMask * 0.078;
    const browZ = Math.exp(-Math.pow((zNorm - 0.62) / 0.11, 2.0));
    const browY = Math.exp(-Math.pow((v.y - 0.27) / 0.09, 2.0));
    v.x *= 1.0 + browZ * browY * latMask * 0.048;
    v.y += browZ * browY * latMask * 0.024;

    // Mystacial whisker pads: soft plush bilateral cushions framing the sub-nasal philtrum.
    const padZ = Math.exp(-Math.pow((zNorm - 0.85) / 0.085, 2.0));
    const padY = Math.exp(-Math.pow((v.y + 0.095) / 0.082, 2.0));
    const padLat = smooth(Math.abs(v.x), 0.022, 0.11);
    v.x *= 1.0 + padZ * padY * padLat * 0.25;
    v.y -= padZ * padY * padLat * 0.008;
    // The short-haired upper lip rises to meet the nose on either side
    // of a fine vertical cleft. Keep the opening under the tip recessed.
    const philtrumCenter = Math.exp(-Math.pow(v.x / 0.014, 2.0));
    const philtrumZone = smooth(zNorm, 0.91, 0.99) * Math.exp(-Math.pow((v.y + 0.082) / 0.055, 2.0));
    v.z += (0.022 - 0.017 * philtrumCenter) * philtrumZone;
    // Recessed sub-terminal oral fossa tucked underneath the overhanging rhinarium.
    const oralX = Math.exp(-Math.pow(v.x / 0.054, 2.0));
    const oralY = Math.exp(-Math.pow((v.y + 0.175) / 0.052, 2.0));
    const oralZ = smooth(zNorm, 0.80, 0.95);
    v.z -= oralX * oralY * oralZ * 0.034;

    // Dorsal skull silhouette: smooth cranial vault -> subtle sleek nasofrontal stop
    // ahead of the eyes -> delicately arched elongated nasal bridge to the tip.
    const dorsal = smooth(v.y, -0.02, 0.22);
    const cranium = Math.exp(-Math.pow((zNorm - 0.32) / 0.25, 2.0));
    v.y += dorsal * cranium * 0.095;
    const nasalStop = Math.exp(-Math.pow((zNorm - 0.62) / 0.11, 2.0));
    v.y -= dorsal * nasalStop * 0.024;
    const nasal = Math.exp(-Math.pow((zNorm - 0.81) / 0.13, 2.0));
    v.y += dorsal * nasal * 0.046;

    // Temporal fullness supports the pinna roots cleanly.
    const temporal = Math.exp(-Math.pow((zNorm - 0.26) / 0.14, 2.0));
    const temporalHeight = smooth(v.y, -0.10, 0.44);
    v.x *= 1.0 + temporal * temporalHeight * 0.042;
    // Subtle zygomatic arch ridge below/behind the eye.
    const zygoZ = Math.exp(-Math.pow((zNorm - 0.48) / 0.10, 2.0));
    const zygoY = Math.exp(-Math.pow((v.y + 0.01) / 0.10, 2.0));
    v.x *= 1.0 + zygoZ * zygoY * 0.024;
  };

  // Precomputed source directions used to locate features (eyes, nose, mouth,
  // whisker pads, ears) on the deformed head surface. Rebuilt with the head.
  let headSurfaceGrid = null;
  function buildHeadSurfaceGrid() {
    const grid = [];
    const p = new THREE.Vector3();
    for (let i = 0; i <= 72; i++) {
      const theta = (i / 72) * Math.PI;
      for (let j = 0; j < 144; j++) {
        const phi = (j / 144) * Math.PI * 2;
        const source = new THREE.Vector3(
          Math.sin(theta) * Math.cos(phi),
          Math.sin(theta) * Math.sin(phi),
          Math.cos(theta)
        );
        p.copy(source);
        deformHead(p);
        grid.push({ source, x: p.x, y: p.y, z: p.z });
      }
    }
    return grid;
  }
  const headSurfaceSampler = createDeformedSurfaceSampler(THREE, deformHead);

  /**
   * Closest point on the deformed head surface to the given partial target
   * (any of x, y, z), returned with its outward normal in head-local space.
   */
  function findHeadSurfacePoint(target = {}) {
    if (!headSurfaceGrid) headSurfaceGrid = buildHeadSurfaceGrid();
    let best = null;
    let bestCost = Infinity;
    for (const sample of headSurfaceGrid) {
      let cost = 0;
      if (target.x !== undefined) cost += (sample.x - target.x) ** 2;
      if (target.y !== undefined) cost += (sample.y - target.y) ** 2;
      if (target.z !== undefined) cost += (sample.z - target.z) ** 2;
      if (cost < bestCost) {
        bestCost = cost;
        best = sample;
      }
    }
    const position = new THREE.Vector3();
    const normal = new THREE.Vector3();
    headSurfaceSampler(best.source.clone(), position, normal);
    return { position, normal };
  }

  /**
   * Facial landmarks on the current head surface (head-local, before the
   * per-subject head scale). Shared by the scene (eyes, nose, mouth, whisker
   * pads, keypoints) and by head-fur generation so fur never covers them.
   */
  let headFeatureAnchors = null;
  function getHeadFeatureAnchors() {
    if (headFeatureAnchors) return headFeatureAnchors;
    // Sample the midline directly. A closest-point search at the front
    // can pick either raised lip as the proportions change.
    const nose = { position: new THREE.Vector3(), normal: new THREE.Vector3() };
    headSurfaceSampler(new THREE.Vector3(0, 0.165, 1).normalize(), nose.position, nose.normal);
    const tipZ = nose.position.z;
    const eye = side => findHeadSurfacePoint({ x: side * 0.58, y: 0.185, z: 0.39 * PROP.snoutLength });
    const pad = side => findHeadSurfacePoint({ x: side * 0.24, y: nose.position.y - 0.035, z: tipZ - 0.15 });
    const mouth = findHeadSurfacePoint({ x: 0, y: nose.position.y - 0.140, z: tipZ - 0.11 });
    headFeatureAnchors = Object.freeze({
      nose,
      mouth,
      eyeL: eye(1),
      eyeR: eye(-1),
      padL: pad(1),
      padR: pad(-1),
    });
    return headFeatureAnchors;
  }

  function getCervicalMantleProfile(t) {
    const eased = t * t * (3.0 - 2.0 * t);
    const arch = Math.sin(t * Math.PI);
    return {
      z: (t - 0.5) * PROP.neckLength,
      centerY: THREE.MathUtils.lerp(0.05, 0.31, eased) + arch * 0.032,
      radiusX: THREE.MathUtils.lerp(
        PROP.neckGirth * 0.93,
        PROP.neckGirth * 0.78,
        t
      ),
      radiusY: THREE.MathUtils.lerp(
        PROP.neckGirth * 0.96,
        PROP.neckGirth * 0.82,
        t
      ),
    };
  }

  function createCervicalMantleGeometry() {
    const rings = 18;
    const radialSegments = 36;
    const row = radialSegments + 1;
    const positions = [];
    const uvs = [];
    const indices = [];
    for (let ring = 0; ring <= rings; ring++) {
      const t = ring / rings;
      const profile = getCervicalMantleProfile(t);
      for (let segment = 0; segment <= radialSegments; segment++) {
        const angle = segment / radialSegments * Math.PI * 2;
        positions.push(
          Math.cos(angle) * profile.radiusX,
          profile.centerY + Math.sin(angle) * profile.radiusY,
          profile.z
        );
        uvs.push(segment / radialSegments, t);
      }
    }
    for (let ring = 0; ring < rings; ring++) {
      for (let segment = 0; segment < radialSegments; segment++) {
        const a = ring * row + segment;
        const b = a + row;
        indices.push(a, a + 1, b, b, a + 1, b + 1);
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    return geometry;
  }

  // Radius fraction of the cervical mantle occupied by the solid core: matches the
  // anterior shoulder tangent (rawT -> 0) and tapers cleanly inside the occipital skull
  // (rawT -> 1) so no barrel step or vertical seam appears across furred or hairless coats.
  function cervicalCoreInset(rawT) {
    const backBlend = 1.0 - (1.0 - THREE.MathUtils.smoothstep(rawT, 0.0, 0.22)) * 0.14;
    const frontBlend = 1.0 - THREE.MathUtils.smoothstep(rawT, 0.58, 1.0) * 0.44;
    return THREE.MathUtils.lerp(0.94, 0.84, rawT) * backBlend * frontBlend;
  }

  /**
   * Unit-sphere -> cervical core surface map (sphere z runs along the neck).
   * Lets the body fur generator coat the neck with identical materials and
   * flow so no shading collar appears between head, neck, and body.
   */
  const deformCervicalCore = (v) => {
    const rawT = THREE.MathUtils.clamp((v.z + 1) * 0.5, 0, 1);
    const profile = getCervicalMantleProfile(rawT * 0.96);
    const angle = Math.atan2(v.y, v.x);
    const inset = cervicalCoreInset(rawT);
    v.set(
      Math.cos(angle) * profile.radiusX * inset,
      profile.centerY + Math.sin(angle) * profile.radiusY * inset,
      profile.z
    );
  };

  function createCervicalCoreGeometry() {
    const rings = 18;
    const radialSegments = 32;
    const row = radialSegments + 1;
    const positions = [];
    const uvs = [];
    const indices = [];
    for (let ring = 0; ring <= rings; ring++) {
      const rawT = ring / rings;
      const t = rawT * 0.96;
      const profile = getCervicalMantleProfile(t);
      const inset = cervicalCoreInset(rawT);
      for (let segment = 0; segment <= radialSegments; segment++) {
        const angle = segment / radialSegments * Math.PI * 2;
        positions.push(
          Math.cos(angle) * profile.radiusX * inset,
          profile.centerY + Math.sin(angle) * profile.radiusY * inset,
          profile.z
        );
        uvs.push(segment / radialSegments, rawT * 0.42);
      }
    }
    for (let ring = 0; ring < rings; ring++) {
      for (let segment = 0; segment < radialSegments; segment++) {
        const a = ring * row + segment;
        const b = a + row;
        indices.push(a, a + 1, b, b, a + 1, b + 1);
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    weldParametricSeamNormals(geometry, radialSegments, rings);
    return geometry;
  }

  const deformThigh = (v) => {
    const yN = (v.y + 1) / 2; // 0=bottom(knee), 1=top(hip)
    // Muscular quadriceps/biceps femoris haunch mass tapering cleanly into stifle (knee)
    const kneeTaper = 0.74 + yN * 0.36;
    v.x *= 0.64 * kneeTaper;
    v.y *= 1.24;
    v.z *= 1.24 * (0.82 + yN * 0.26);
    v.z -= v.y * 0.26;
    // Tuck caudal-distal hamstring so thigh flows smoothly into the flexed knee joint
    if (v.z < 0 && yN < 0.42) {
      v.z *= 0.80 + (yN / 0.42) * 0.20;
    }
    const gluteal = Math.exp(-Math.pow((yN - 0.82) / 0.18, 2.0));
    v.x *= 1.0 + gluteal * 0.16;
    if (v.z > 0) v.z += gluteal * 0.05;
  };

  function shapePinnaPoint(x, y, depthMul = 1.0, zLift = 0.0, sideSign = 1) {
    const radius = Math.min(1.0, Math.sqrt(x * x + y * y));
    // Anatomical lateral coordinate: xm < 0 is medial/anterior helix margin,
    // xm > 0 is lateral/posterior outer margin (mirrored cleanly per ear).
    const xm = x * sideSign;
    const lowerOpen = THREE.MathUtils.smoothstep(y, -0.98, 0.04);
    const funnelTaper = 0.16 + 0.84 * Math.pow(lowerOpen, 0.64);
    // Keep a rounded upper helix above the narrower ear base.
    const crownWidth = 1.0 + THREE.MathUtils.smoothstep(y, 0.24, 0.96) * 0.072;
    const midFullness = Math.exp(-Math.pow((y - 0.04) / 0.72, 2.0));
    const rim = THREE.MathUtils.smoothstep(radius, 0.76, 1.0);

    // Smooth C-infinity lateral/medial shaping without any corner kinks:
    // gentle posterolateral lobe fullness + subtle lower antitragal curve.
    const lateralMask = 0.5 * (1.0 + Math.tanh(xm * 2.4));
    const lateralFull = lateralMask * Math.abs(xm) * (
      midFullness * 0.056
      - Math.exp(-Math.pow((y + 0.46) / 0.26, 2.0)) * 0.046
    );
    const apexSweep = sideSign * THREE.MathUtils.smoothstep(y, -0.25, 0.96) * 0.036;
    const px = x * (0.89 + midFullness * 0.075) * funnelTaper * crownWidth
      + sideSign * lateralFull + apexSweep;

    const py = y * 0.96 - 0.040 * THREE.MathUtils.smoothstep(y, 0.32, 1.0);

    // Deeper acoustic conchal bowl + sculpted helical curl + prominent murine
    // antihelix/plica cartilaginous folds so pinnae read as living organic petals.
    const conchaBowl = Math.exp(-(
      Math.pow(xm + 0.03, 2.0) * 2.1 + Math.pow(y + 0.22, 2.0) * 1.85
    ));
    const upperScaphaCup = Math.max(0.0, 1.0 - radius * radius)
      * THREE.MathUtils.smoothstep(y, -0.35, 0.55);
    const upperCupMask = THREE.MathUtils.smoothstep(y, -0.45, 0.28);
    const sideCurl = (x * x) * (0.168 * upperCupMask + 0.055);
    // Mid-upper medial helix rolls gently forward; lower-anterior base tucks
    // smoothly backward into the temporal fur collar.
    const medialCurl = THREE.MathUtils.smoothstep(-xm, 0.22, 0.98)
      * THREE.MathUtils.smoothstep(y, -0.10, 0.48)
      * (1.0 - THREE.MathUtils.smoothstep(y, 0.58, 0.98) * 0.55)
      * 0.056;
    const anteriorBaseTuck = THREE.MathUtils.smoothstep(-xm, 0.04, 0.90)
      * THREE.MathUtils.smoothstep(-y, 0.06, 0.86)
      * 0.175;
    const crownBackFlex = THREE.MathUtils.smoothstep(y, 0.34, 1.0) * 0.048;
    const antihelixDist = Math.hypot((xm - 0.05) * 1.15, (y + 0.10) * 0.95) - 0.54;
    const antihelixArc = Math.exp(-(antihelixDist * antihelixDist) * 32.0)
      * THREE.MathUtils.smoothstep(y, -0.52, 0.38);
    const plicaRidge = Math.exp(-(
      Math.pow(xm + 0.04, 2.0) * 4.8
      + Math.pow(y + 0.26 - xm * 0.16, 2.0) * 36.0
    ));
    const basalWall = Math.exp(-(
      Math.pow(xm + 0.20, 2.0) * 10.0 + Math.pow(y + 0.54, 2.0) * 16.0
    ));
    const stemRecess = THREE.MathUtils.smoothstep(-y, 0.48, 1.0) * 0.125;

    const pz = (
      -conchaBowl * 0.34
      - upperScaphaCup * 0.20
      + sideCurl
      + medialCurl
      - anteriorBaseTuck
      - crownBackFlex
      + rim * 0.068
      + antihelixArc * 0.080
      + plicaRidge * 0.072
      + basalWall * 0.040
      - stemRecess
    ) * depthMul + zLift;
    return new THREE.Vector3(px, py, pz);
  }

  // Planar UVs need no split seam. A single center vertex gives the cup
  // one surface normal instead of a fan of coincident, differently lit poles.
  function pinnaDiscIndices(rings, segments) {
    const indices = [];
    for (let seg = 0; seg < segments; seg++) {
      const next = (seg + 1) % segments;
      indices.push(0, 1 + seg, 1 + next);
      for (let ring = 1; ring < rings; ring++) {
        const start = 1 + (ring - 1) * segments;
        const a = start + seg, b = start + next;
        indices.push(a, a + segments, b, a + segments, b + segments, b);
      }
    }
    return indices;
  }

  function createPinnaShellGeometry(sideSign = 1) {
    const rings = 20;
    const segments = 72;
    const surfaceVertexCount = 1 + rings * segments;
    const positions = [];
    const uvs = [];
    const thicknessAt = (x, y, normalizedRadius) => {
      const rootMass = Math.exp(-(x * x * 4.5 + Math.pow(y + 0.78, 2.0) * 10.0));
      return 0.011 + (1.0 - normalizedRadius) * 0.010 + rootMass * 0.018;
    };

    for (let side = 0; side < 2; side++) {
      for (let ring = 0; ring <= rings; ring++) {
        const normalizedRadius = ring / rings;
        for (let seg = 0; seg < (ring === 0 ? 1 : segments); seg++) {
          const angle = (seg / segments) * Math.PI * 2;
          const x = Math.cos(angle) * normalizedRadius;
          const y = Math.sin(angle) * normalizedRadius;
          const point = shapePinnaPoint(x, y, 1.0, 0.0, sideSign);
          if (side === 1) {
            point.z -= thicknessAt(x, y, normalizedRadius);
          }
          positions.push(point.x, point.y, point.z);
          uvs.push(
            0.5 + Math.cos(angle) * normalizedRadius * 0.5,
            0.5 + Math.sin(angle) * normalizedRadius * 0.5
          );
        }
      }
    }

    // Rounded mid-margin seam ring so the outer helix curls smoothly from the
    // inner cup onto the posterior back with no harsh paper-cut sidewall.
    const edgeMidStart = surfaceVertexCount * 2;
    for (let seg = 0; seg < segments; seg++) {
      const angle = (seg / segments) * Math.PI * 2;
      const x = Math.cos(angle);
      const y = Math.sin(angle);
      const basePt = shapePinnaPoint(x, y, 1.0, 0.0, sideSign);
      const outPt = shapePinnaPoint(x * 0.97, y * 0.97, 1.0, 0.0, sideSign);
      const outDirX = basePt.x - outPt.x;
      const outDirY = basePt.y - outPt.y;
      const outLen = Math.hypot(outDirX, outDirY) || 1.0;
      const thick = thicknessAt(x, y, 1.0);
      const roundOut = thick * 0.42;
      positions.push(
        basePt.x + (outDirX / outLen) * roundOut,
        basePt.y + (outDirY / outLen) * roundOut,
        basePt.z - thick * 0.50
      );
      uvs.push(0.5 + x * 0.5, 0.5 + y * 0.5);
    }

    // Group 0: concave inner (anterior) surface. Group 1: convex outer
    // (posterior) surface plus the rounded rolled margin.
    const innerIndices = pinnaDiscIndices(rings, segments);
    const outerIndices = innerIndices.map(i => surfaceVertexCount + i).reverse();
    const outerFront = surfaceVertexCount - segments;
    const outerBack = surfaceVertexCount + outerFront;
    for (let seg = 0; seg < segments; seg++) {
      const next = (seg + 1) % segments;
      const frontA = outerFront + seg, frontB = outerFront + next;
      const midA = edgeMidStart + seg, midB = edgeMidStart + next;
      const backA = outerBack + seg, backB = outerBack + next;
      outerIndices.push(frontA, midA, frontB, frontB, midA, midB);
      outerIndices.push(midA, backA, midB, midB, backA, backB);
    }
    const indices = innerIndices.concat(outerIndices);

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geometry.setIndex(indices);
    geometry.addGroup(0, innerIndices.length, 0);
    geometry.addGroup(innerIndices.length, outerIndices.length, 1);
    geometry.computeVertexNormals();
    return geometry;
  }

  function createPinnaSurfaceGeometry(radiusScale = 0.78, depthMul = 1.0, zLift = 0.002, sideSign = 1) {
    const rings = 16;
    const segments = 72;
    const positions = [];
    const uvs = [];
    const indices = pinnaDiscIndices(rings, segments);
    for (let ring = 0; ring <= rings; ring++) {
      const normalizedRadius = ring / rings;
      const radius = normalizedRadius * radiusScale;
      for (let seg = 0; seg < (ring === 0 ? 1 : segments); seg++) {
        const angle = (seg / segments) * Math.PI * 2;
        const point = shapePinnaPoint(
          Math.cos(angle) * radius,
          Math.sin(angle) * radius,
          depthMul,
          zLift,
          sideSign
        );
        positions.push(point.x, point.y, point.z);
        uvs.push(0.5 + Math.cos(angle) * normalizedRadius * 0.5, 0.5 + Math.sin(angle) * normalizedRadius * 0.5);
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    return geometry;
  }

  function createPinnaRimGeometry(sideSign = 1) {
    const segments = 76;
    const positions = [];
    const uvs = [];
    const indices = [];
    for (let band = 0; band < 2; band++) {
      for (let seg = 0; seg <= segments; seg++) {
        const t = seg / segments;
        // Delicate flush rolled helix lip fading cleanly into the basal funnel.
        const angle = -Math.PI * 0.22 + t * Math.PI * 1.44;
        const endFade = THREE.MathUtils.smoothstep(t, 0.0, 0.18)
          * THREE.MathUtils.smoothstep(1.0 - t, 0.0, 0.18);
        const radius = band === 0 ? 1.0 - 0.015 * endFade : 0.999;
        const point = shapePinnaPoint(
          Math.cos(angle) * radius,
          Math.sin(angle) * radius,
          1.0,
          0.0003 + endFade * 0.0011,
          sideSign
        );
        positions.push(point.x, point.y, point.z + (band === 0 ? 0.0004 * endFade : 0.0));
        uvs.push(seg / segments, band);
      }
    }
    const row = segments + 1;
    for (let seg = 0; seg < segments; seg++) {
      const a = seg;
      const b = row + seg;
      indices.push(a, b, a + 1, b, b + 1, a + 1);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    return geometry;
  }

  // Upper arm / forearm deform
  const deformUpperArm = (v) => {
    // Slight taper from shoulder to elbow
    const t = (v.y + 1) / 2;
    v.x *= 0.7 - t * 0.15;
    v.z *= 0.7 - t * 0.15;
    v.y *= 0.45;
  };

  const bodyGeo = deform(new THREE.SphereGeometry(1, 64, 64), deformBody);
  const buildHeadSurface = () => deform(new THREE.SphereGeometry(1, 96, 72), deformHead);
  const headGeo = buildHeadSurface();
  // Contact shade in the orbit and a warm transition to the bare muzzle.
  // Distances follow the same deformed anchors used for eye and nose placement.
  function shadeFacialContours() {
    const { eyeL, eyeR, nose } = getHeadFeatureAnchors();
    muzzleCenter.copy(nose.position);
    const positions = headGeo.attributes.position;
    const tint = headGeo.attributes.color || new THREE.BufferAttribute(
      new Float32Array(positions.count * 3), 3
    );
    const point = new THREE.Vector3();
    for (let i = 0; i < positions.count; i++) {
      point.fromBufferAttribute(positions, i);
      const orbit = Math.min(point.distanceTo(eyeL.position), point.distanceTo(eyeR.position));
      const lid = 1 - THREE.MathUtils.smoothstep(orbit / PROP.eyeSize, 0.67, 1.55);
      const muzzle = 1 - THREE.MathUtils.smoothstep(point.distanceTo(nose.position), 0.034, 0.20);
      const groove = Math.exp(-((point.x / 0.011) ** 2)) * muzzle
        * THREE.MathUtils.smoothstep(nose.position.y - point.y, 0.015, 0.052);
      const shade = 1 - lid * 0.44 - groove * 0.48;
      tint.setXYZ(i, shade, shade * (1 - muzzle * 0.12), shade * (1 - muzzle * 0.14));
    }
    headGeo.setAttribute('color', tint);
    tint.needsUpdate = true;
  }
  shadeFacialContours();
  const neckGeo = createCervicalMantleGeometry();
  const cervicalCoreGeo = createCervicalCoreGeometry();
  const thighGeo = deform(new THREE.SphereGeometry(1, 32, 32), deformThigh);
  const earGeo = createPinnaShellGeometry(1);
  const earGeoR = createPinnaShellGeometry(-1);
  const earInnerGeo = createPinnaSurfaceGeometry(0.44, 1.0, 0.002, 1);
  const earInnerGeoR = createPinnaSurfaceGeometry(0.44, 1.0, 0.002, -1);
  const earRimGeo = createPinnaRimGeometry(1);
  const earRimGeoR = createPinnaRimGeometry(-1);
  // Shared unit sphere primitives reused across paw pads, knuckles, joints, and ear pedicles
  // (eliminates ~270 duplicate SphereGeometry GPU buffers across a 2-mouse scene).
  const unitSphere10 = new THREE.SphereGeometry(1, 10, 10);
  const unitSphere12 = new THREE.SphereGeometry(1, 12, 12);
  const unitSphere16 = new THREE.SphereGeometry(1, 16, 14);

  function copyGeometryPositionsInPlace(targetGeo, freshGeo) {
    const dst = targetGeo.attributes.position;
    const src = freshGeo.attributes.position;
    let copiedInPlace = false;
    if (dst && src && dst.array.length === src.array.length) {
      dst.array.set(src.array);
      dst.needsUpdate = true;
      copiedInPlace = true;
    } else {
      targetGeo.setAttribute('position', src);
    }
    // Retain the fresh mesh's welded UV seam normals.
    if (copiedInPlace) {
      targetGeo.attributes.normal.copyArray(freshGeo.attributes.normal.array);
      targetGeo.attributes.normal.needsUpdate = true;
    } else {
      targetGeo.setAttribute('normal', freshGeo.attributes.normal);
    }
    targetGeo.computeBoundingBox();
    targetGeo.computeBoundingSphere();
    if (copiedInPlace) {
      freshGeo.dispose();
    }
  }

  function rebuildSharedAnatomyGeometries() {
    copyGeometryPositionsInPlace(
      bodyGeo,
      deform(new THREE.SphereGeometry(1, 64, 64), deformBody)
    );
    copyGeometryPositionsInPlace(headGeo, buildHeadSurface());
    headSurfaceGrid = null;
    headFeatureAnchors = null;
    shadeFacialContours();
    if (downProfile !== facialDownProfile()) {
      facialDownGeo.dispose();
      facialDownGeo.copy(buildFacialDown());
      downProfile = facialDownProfile();
    }
    copyGeometryPositionsInPlace(neckGeo, createCervicalMantleGeometry());
    copyGeometryPositionsInPlace(cervicalCoreGeo, createCervicalCoreGeometry());
  }

  /**
   * Soften sharp 3-sided fur cone facet normals toward a smooth outward pelage
   * direction so instanced strands shade like continuous combed velvet rather
   * than prickly 120-degree triangles.
   */
  function softenFurBladeNormals(geometry, ox, oy, oz, radialWeight = 0.22, tipBiasAxis = null, length = 1.0) {
    geometry.computeVertexNormals();
    const nrm = geometry.attributes.normal;
    const pos = geometry.attributes.position;
    if (!nrm || !pos) return;
    for (let i = 0; i < nrm.count; i++) {
      let nx = nrm.getX(i) * radialWeight + ox;
      let ny = nrm.getY(i) * radialWeight + oy;
      let nz = nrm.getZ(i) * radialWeight + oz;
      if (tipBiasAxis === 'z') {
        nz += THREE.MathUtils.clamp(pos.getZ(i) / Math.max(length, 1e-4), 0, 1) * 0.14;
      } else if (tipBiasAxis === 'y') {
        ny += THREE.MathUtils.clamp(pos.getY(i) / Math.max(length, 1e-4), 0, 1) * 0.14;
      }
      const invLen = 1.0 / (Math.hypot(nx, ny, nz) || 1.0);
      nrm.setXYZ(i, nx * invLen, ny * invLen, nz * invLen);
    }
    nrm.needsUpdate = true;
  }

  /**
   * Merge an array of indexed BufferGeometries with matching position/normal/color/uv
   * attributes into one draw call and dispose the source geometries immediately.
   */
  function mergeIndexedGeometries(geometries) {
    let totalVerts = 0;
    let totalIndices = 0;
    for (const g of geometries) {
      totalVerts += g.attributes.position.count;
      totalIndices += g.index ? g.index.count : g.attributes.position.count;
    }
    const positions = new Float32Array(totalVerts * 3);
    const normals = new Float32Array(totalVerts * 3);
    const colors = new Float32Array(totalVerts * 3);
    const uvs = new Float32Array(totalVerts * 2);
    const indices = totalVerts > 65535
      ? new Uint32Array(totalIndices)
      : new Uint16Array(totalIndices);
    let vertOffset = 0;
    let indexOffset = 0;
    for (const g of geometries) {
      const pos = g.attributes.position;
      const nrm = g.attributes.normal;
      const col = g.attributes.color;
      const uv = g.attributes.uv;
      const count = pos.count;
      positions.set(pos.array, vertOffset * 3);
      if (nrm) normals.set(nrm.array, vertOffset * 3);
      if (col) colors.set(col.array, vertOffset * 3);
      if (uv) uvs.set(uv.array, vertOffset * 2);
      if (g.index) {
        const srcIdx = g.index.array;
        for (let k = 0; k < srcIdx.length; k++) {
          indices[indexOffset + k] = srcIdx[k] + vertOffset;
        }
        indexOffset += srcIdx.length;
      } else {
        for (let k = 0; k < count; k++) {
          indices[indexOffset + k] = vertOffset + k;
        }
        indexOffset += count;
      }
      vertOffset += count;
      g.dispose();
    }
    const merged = new THREE.BufferGeometry();
    merged.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    merged.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
    merged.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    merged.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    merged.setIndex(new THREE.BufferAttribute(indices, 1));
    merged.computeBoundingSphere();
    return merged;
  }


  // ═══════════════════════════════════════════════════════════════
  // 6. PAW & LIMB PELAGE BUILDERS (handed murine manus & pes)
  // ═══════════════════════════════════════════════════════════════
  function computePawDorsalColor(strain, furColor) {
    const col = new THREE.Color(strain.pawColor ?? '#e6b0a7');
    if (furColor) {
      const coat = new THREE.Color(furColor);
      const coatHsl = {}; coat.getHSL(coatHsl);
      const silkyLift = coatHsl.l < 0.25 ? 0.034 : 0.10;
      const dorsalCoatBlend = coatHsl.l < 0.25 ? 0.12 : (coatHsl.l > 0.70 ? 0.22 : 0.15);
      col.lerp(new THREE.Color(0xf6efec), silkyLift);
      col.lerp(coat, dorsalCoatBlend);
    }
    return col;
  }

  function applyCuffVertexGradient(geometry, span, distalDirY, proxColor, distColor) {
    const pos = geometry.attributes.position;
    const colors = new Float32Array(pos.count * 3);
    const tmp = new THREE.Color();
    const halfSpan = Math.max(span * 0.5, 0.01);
    for (let i = 0; i < pos.count; i++) {
      const y = pos.getY(i);
      const yN = THREE.MathUtils.clamp((y + halfSpan) / (halfSpan * 2), 0, 1);
      const tDist = distalDirY < 0 ? (1.0 - yN) : yN;
      const blend = THREE.MathUtils.smoothstep(tDist, 0.12, 0.78);
      tmp.copy(proxColor).lerp(distColor, blend);
      colors[i * 3] = tmp.r;
      colors[i * 3 + 1] = tmp.g;
      colors[i * 3 + 2] = tmp.b;
    }
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  }

  function createLimbFurSleeve({
    profileFn,
    span = 0.0,
    count = 800,
    furColor = '#2a2a2e',
    pawSkinColor = '#e6b0a7',
    hairLength = 0.044,
    hairRadius = null,
    distalDirY = -1,
    featherDistal = false,
    coverCaps = false,
    seed = 0x51A01923,
    isUndercoat = false,
  }) {
    if (count <= 0) return new THREE.Group();
    const rng = makeIsolatedRng(seed);
    const furCol = new THREE.Color(furColor);
    const furHsl = {}; furCol.getHSL(furHsl);
    const isPaleCoat = furHsl.l > 0.65;
    // Match real murine limb-to-paw transition: pure silky ivory-white on pale coats,
    // soft silvery-warm transition on dark coats (zero harsh contrasting speckles).
    const distalTipCol = isPaleCoat
      ? furCol.clone().lerp(new THREE.Color(0xfbf7f4), 0.50)
      : new THREE.Color(pawSkinColor).lerp(new THREE.Color(0xdad2cc), 0.42);
    const geo = new THREE.ConeGeometry(
      hairRadius ?? (hairLength * (isUndercoat ? 0.062 : 0.049)),
      hairLength,
      3
    );
    geo.translate(0, hairLength * 0.5, 0);
    // Align softened normals with local +Z, which our orthonormal basis below maps
    // directly to the smooth outward limb surface normal.
    softenFurBladeNormals(geo, 0, 0, 0.96, 0.22, 'y', hairLength);
    const mat = enhanceFurMaterial(
      new THREE.MeshStandardMaterial({
        color: featherDistal ? 0xffffff : furCol,
        roughness: isUndercoat ? 0.90 : 0.84,
      }),
      furColor,
      isUndercoat
    );
    // Keep feathered cuffs neutral white so instanceColor alone drives the
    // smooth coat-to-paw gradient without double-multiplying dark/muddy bands.
    if (featherDistal) mat.color.setHex(0xffffff);
    const inst = new THREE.InstancedMesh(geo, mat, count);
    inst.castShadow = false;
    inst.receiveShadow = false;
    inst.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(count * 3), 3);
    const dummy = new THREE.Object3D();
    const nrm = new THREE.Vector3();
    const dir = new THREE.Vector3();
    const basisX = new THREE.Vector3();
    const basisZ = new THREE.Vector3();
    const basisMat = new THREE.Matrix4();
    const strandCol = new THREE.Color();
    for (let i = 0; i < count; i++) {
      // Sample distal progress tDist in [0, 1] (0 = proximal, 1 = distal).
      // When feathering onto a paw cuff, concentrate fur densely over the proximal
      // coat-colored cuff (0..0.42) and taper smoothly out by 0.72 so no isolated
      // dark speckles scatter onto the pale dorsal foot.
      const tDist = featherDistal ? Math.pow(rng(), 2.10) * 0.72 : rng();
      const yN = distalDirY < 0 ? (1.0 - tDist) : tDist;
      const ang = rng() * Math.PI * 2;
      const ca = Math.cos(ang);
      const sa = Math.sin(ang);
      const { rx, rz, offsetZ = 0 } = profileFn(yN);
      let px;
      let py;
      let pz;
      if (coverCaps && rng() < 0.34) {
        // Wrap the rounded hemispherical end-caps (e.g. calcaneal heel bulb)
        // so the rear of the hock has zero bare smooth sphere peeking out.
        const capSign = rng() < 0.72 ? -distalDirY : distalDirY;
        const elev = Math.asin(rng());
        const ringR = Math.cos(elev);
        px = ca * rx * ringR;
        pz = sa * rz * ringR + offsetZ;
        py = capSign * (span * 0.5 + Math.sin(elev) * Math.min(rx, rz));
        nrm.set(ca * ringR, capSign * Math.sin(elev), sa * ringR).normalize();
      } else {
        px = ca * rx;
        py = (yN - 0.5) * span;
        pz = sa * rz + offsetZ;
        nrm.set(ca / Math.max(rx, 1e-4), 0, sa / Math.max(rz, 1e-4)).normalize();
      }
      dummy.position.set(px + nrm.x * 0.0014, py + nrm.y * 0.0014, pz + nrm.z * 0.0014);
      // Sleek proximal-to-distal lay down the limb axis with subtle radial lift.
      const lift = featherDistal
        ? THREE.MathUtils.lerp(0.24, 0.09, tDist / 0.72)
        : (isUndercoat ? 0.26 : 0.18);
      dir.set(
        nrm.x * lift + (rng() - 0.5) * 0.06,
        distalDirY * 0.94 + nrm.y * 0.18,
        nrm.z * lift + (rng() - 0.5) * 0.06
      ).normalize();
      basisZ.copy(nrm).addScaledVector(dir, -nrm.dot(dir));
      if (basisZ.lengthSq() < 1e-8) basisZ.set(1, 0, 0).addScaledVector(dir, -dir.x);
      basisZ.normalize();
      basisX.crossVectors(dir, basisZ).normalize();
      basisMat.makeBasis(basisX, dir, basisZ);
      dummy.quaternion.setFromRotationMatrix(basisMat);
      const featherLen = featherDistal
        ? THREE.MathUtils.lerp(1.06, 0.24, Math.pow(tDist / 0.72, 0.85))
        : (0.82 + rng() * 0.34);
      const sLen = featherLen * (0.82 + rng() * 0.32);
      const sWid = (featherDistal ? THREE.MathUtils.lerp(1.0, 0.56, tDist / 0.72) : 1.0)
        * (0.82 + rng() * 0.28);
      dummy.scale.set(sWid, sLen, sWid);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);

      const shade = (isPaleCoat ? 0.96 : 0.90) + rng() * (isPaleCoat ? 0.04 : 0.10);
      if (featherDistal) {
        const blend = THREE.MathUtils.smoothstep(tDist, 0.20, 0.68);
        strandCol.copy(furCol).lerp(distalTipCol, blend).multiplyScalar(shade);
      } else {
        strandCol.setRGB(shade, shade, shade);
      }
      inst.instanceColor.setXYZ(i, strandCol.r, strandCol.g, strandCol.b);
    }
    return inst;
  }

  function shapeDorsalHand(hv, pawScale) {
    const zN = THREE.MathUtils.clamp((hv.z / 0.098 + 1) * 0.5, 0, 1);
    const xNorm = THREE.MathUtils.clamp(hv.x / 0.098, -1, 1);
    const isDorsal = hv.y > 0;
    // Subtle 4-ray metacarpal relief on the dorsum
    const rayRidge = isDorsal
      ? Math.pow(Math.max(0, Math.cos(xNorm * Math.PI * 3.5)), 2.0) * 0.0045 * zN
      : 0;
    hv.x *= (0.54 + zN * 0.42) * pawScale;
    hv.y *= (isDorsal ? 0.34 : 0.42) * (1.0 - zN * 0.16);
    hv.z *= 1.18 * pawScale;
    hv.y += rayRidge - zN * zN * 0.025;
  }

  function shapeDorsalFoot(fv, pawScale) {
    const zN = THREE.MathUtils.clamp((fv.z / 0.118 + 1) * 0.5, 0, 1);
    const xNorm = THREE.MathUtils.clamp(fv.x / 0.118, -1, 1);
    const isDorsal = fv.y > 0;
    const widthProfile = 0.52 + Math.pow(zN, 0.85) * 0.30;
    const rayRidge = isDorsal
      ? Math.pow(Math.max(0, Math.cos(xNorm * Math.PI * 4.5)), 2.0) * 0.0052
        * THREE.MathUtils.smoothstep(zN, 0.20, 0.90)
      : 0;
    fv.x *= widthProfile * pawScale;
    fv.y *= (isDorsal ? 0.30 : 0.42) + (1.0 - zN) * 0.07;
    fv.z *= 1.66 * pawScale;
    // Natural plantar arch + gentle downward taper toward the distal metatarsal heads
    fv.y += rayRidge + Math.sin(zN * Math.PI) * 0.008 - zN * 0.020;
  }

  function createPawDorsalMicroFur(isFore, pawScale, strain, furColor, density, sideSign) {
    if (density <= 0) return new THREE.Group();
    const count = Math.floor((isFore ? 150 : 230) * Math.max(0.45, density));
    if (count <= 0) return new THREE.Group();
    const rng = makeIsolatedRng(
      (isFore ? 0x6A31F100 : 0x6A31F200) + (sideSign > 0 ? 1 : 2)
    );
    const hairLen = (isFore ? 0.022 : 0.026) * pawScale;
    const geo = new THREE.ConeGeometry(hairLen * 0.047, hairLen, 3);
    geo.translate(0, hairLen * 0.5, 0);
    softenFurBladeNormals(geo, 0, 0.80, 0, 0.35);
    // Real murine dorsal paw micro-hairs are fine, pale silky-ivory to warm silver,
    // softly tinted toward the coat only at the very proximal carpus/tarsus.
    const coat = furColor ? new THREE.Color(furColor) : new THREE.Color('#c8c0b8');
    const coatHsl = {}; coat.getHSL(coatHsl);
    const paleSilk = new THREE.Color(strain.pawColor ?? '#e6b0a7').lerp(
      new THREE.Color(0xf9f5f2),
      coatHsl.l > 0.65 ? 0.47 : 0.20
    );
    const proxTint = coatHsl.l > 0.65
      ? paleSilk.clone().lerp(coat, 0.55)
      : paleSilk.clone().lerp(coat, coatHsl.l < 0.25 ? 0.24 : 0.18);
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.78,
      metalness: 0.0,
    });
    const inst = new THREE.InstancedMesh(geo, mat, count);
    inst.name = isFore ? 'forepaw-dorsal-microfur' : 'hindpaw-dorsal-microfur';
    inst.castShadow = false;
    inst.receiveShadow = false;
    inst.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(count * 3), 3);
    const dummy = new THREE.Object3D();
    const up = new THREE.Vector3(0, 1, 0);
    const dir = new THREE.Vector3();
    const col = new THREE.Color();
    for (let i = 0; i < count; i++) {
      const zFrac = Math.pow(rng(), 0.88); // 0 = proximal wrist/tarsus, 1 = knuckle line
      const u = (rng() - 0.5) * 2.0; // [-1, 1] across width
      // Sample the deformed skin so hair roots follow the arch.
      const radius = isFore ? 0.098 : 0.118;
      const z = zFrac * 1.38 - 0.84;
      const x = u * 0.86 * Math.sqrt(1 - z * z);
      dummy.position.set(x, Math.sqrt(1 - x * x - z * z), z).multiplyScalar(radius);
      if (isFore) shapeDorsalHand(dummy.position, pawScale);
      else shapeDorsalFoot(dummy.position, pawScale);
      dummy.position.y -= 0.024;
      dummy.position.z += isFore ? 0.048 : 0.064;
      dir.set(u * 0.14 + (rng() - 0.5) * 0.12, 0.16 - zFrac * 0.20, 0.96).normalize();
      dummy.quaternion.setFromUnitVectors(up, dir);
      const lenScale = THREE.MathUtils.lerp(1.12, 0.52, zFrac) * (0.76 + rng() * 0.42);
      dummy.scale.set(0.85, lenScale, 0.85);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
      col.copy(proxTint).lerp(paleSilk, THREE.MathUtils.smoothstep(zFrac, 0.08, 0.65));
      const shade = 0.92 + rng() * 0.12;
      inst.instanceColor.setXYZ(i, col.r * shade, col.g * shade, col.b * shade);
    }
    return inst;
  }

  // Sample the underlying triangles so the skull and the moving nasal
  // pad each carry their own fringe.
  function facialDownProfile() {
    return [PROP.snoutLength, PROP.snoutWidth, PROP.cheekFullness, PROP.eyeSize].join('/');
  }

  function buildFacialDown(surface = headGeo) {
    const nasal = surface !== headGeo;
    const rng = makeIsolatedRng(0x70c428f5);
    const { eyeL, eyeR, nose } = getHeadFeatureAnchors();
    const { position, uv, color } = surface.attributes;
    const indices = surface.index.array;
    const a = new THREE.Vector3(), b = a.clone(), c = a.clone();
    const normal = a.clone(), root = a.clone(), flow = a.clone(), across = a.clone();
    const p = a.clone();
    const sides = [-1, 1, 0];
    const positions = [], normals = [], colors = [], uvs = [];
    for (let k = 0; k < indices.length; k += 3) {
      a.fromBufferAttribute(position, indices[k]);
      if (a.z < 0) continue;
      b.fromBufferAttribute(position, indices[k + 1]).sub(a);
      c.fromBufferAttribute(position, indices[k + 2]).sub(a);
      normal.crossVectors(b, c);
      const eye = a.x > 0 ? eyeL : eyeR;
      // Sample by triangle area, tapering the density out across the
      // cheek so the fine coat merges with the larger fur tufts.
      const distance = Math.min(a.distanceTo(eye.position) - PROP.eyeSize, a.distanceTo(nose.position));
      const density = nasal ? 13500
        : THREE.MathUtils.lerp(17000, 2800, THREE.MathUtils.smoothstep(distance, 0.075, 0.28));
      const count = Math.floor(normal.length() * density + rng());
      normal.normalize();
      for (let j = 0; j < count; j++) {
        const u = Math.sqrt(rng()), v = rng();
        root.copy(a).addScaledVector(b, u * v).addScaledVector(c, u * (1 - v));
        let len;
        if (nasal) {
          // A sparse fringe high on the bridge, clear of the opening
          // and the deforming alar rims throughout the sniff cycle.
          const edge = 0.032 + 0.045 * THREE.MathUtils.smoothstep(root.y, 0.025, 0.064);
          if (root.z > edge || root.y < -0.054 || root.z > edge * (0.60 + 0.40 * rng())) continue;
          flow.set(root.x * 3, root.y * 6 + (rng() - 0.5) * 0.6, -1);
          len = 0.008 + 0.024 * rng();
        } else {
          const orbit = root.distanceTo(eye.position) / PROP.eyeSize;
          const muzzle = root.distanceTo(nose.position);
          if (orbit < 0.74 || muzzle < 0.042) continue;
          const nearEye = orbit <= 1.9;
          flow.subVectors(root, nearEye ? eye.position : nose.position).normalize();
          const cheek = THREE.MathUtils.smoothstep(Math.min(muzzle, (orbit - 1) * PROP.eyeSize), 0.07, 0.25);
          // Comb away from the eyelid before sweeping back over the cheek.
          const sweep = nearEye ? THREE.MathUtils.smoothstep(orbit, 0.82, 1.54) : 0.78;
          flow.z -= sweep + cheek * 1.18;
          flow.y += (rng() - 0.5) * 0.40 - cheek * 0.12;
          const clearance = nearEye ? orbit : muzzle * 10;
          len = (0.012 + 0.034 * rng()) * (1 + 0.64 * cheek)
            * THREE.MathUtils.smoothstep(clearance, 0.10, 1.21);
        }
        flow.addScaledVector(normal, -normal.dot(flow)).normalize();
        across.crossVectors(flow, normal).multiplyScalar(0.00051 + 0.00056 * rng());
        const blend = (attr, channel) => attr.getComponent(indices[k], channel) * (1 - u)
          + attr.getComponent(indices[k + 1], channel) * u * v
          + attr.getComponent(indices[k + 2], channel) * u * (1 - v);
        const tx = blend(uv, 0), ty = blend(uv, 1);
        const red = blend(color, 0), green = blend(color, 1), blue = blend(color, 2);
        const tone = 0.66 + 0.73 * rng();
        for (const side of sides) {
          const tip = side === 0;
          p.copy(root);
          if (tip) p.addScaledVector(flow, len).addScaledVector(normal, len * (0.22 + rng() * 0.33));
          else p.addScaledVector(across, side);
          positions.push(p.x, p.y, p.z);
          normals.push(normal.x, normal.y, normal.z);
          uvs.push(tx, ty);
          const shade = tone * (tip ? 1.43 : 0.89);
          colors.push(shade * red, shade * green, shade * blue);
        }
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    return geo;
  }

  let downProfile = facialDownProfile();
  const facialDownGeo = buildFacialDown();
  function createFacialDown(headMaterial) {
    const down = new THREE.Mesh(facialDownGeo, headMaterial);
    down.name = 'periorbital-and-muzzle-down';
    return down;
  }

  // Concentrate vertices around the front of the pad. Both nasal passages,
  // the septum and the surrounding skin share a single continuous surface.
  function buildRhinariumGeometry() {
    const surface = new THREE.SphereGeometry(1, 120, 72);
    const pos = surface.attributes.position;
    const tint = new THREE.BufferAttribute(new Float32Array(pos.count * 3), 3);
    const smooth = THREE.MathUtils.smoothstep;
    const flare = surface.clone();
    const flared = flare.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const u = surface.attributes.uv.getX(i) - 0.5;
      const v = surface.attributes.uv.getY(i) - 0.5;
      const lon = u * Math.PI * 2 - 0.60 * Math.sin(u * Math.PI * 2);
      const lat = v * Math.PI - 0.30 * Math.sin(v * Math.PI * 2);
      const h = Math.sin(lat);
      const x = Math.sin(lon) * Math.cos(lat) * (0.116 + 0.010 * h);
      const y = h * 0.084;
      const z = Math.cos(lon) * Math.cos(lat) * 0.096;
      const front = smooth(z, 0, 0.032);
      const midline = Math.exp(-((x / 0.012) ** 2));
      const cleft = midline * (1 - smooth(h, -0.30, 0.51));
      // The nostril curves up toward the wing. An overhanging upper edge
      // shades the recess while the shallower lower edge catches the light.
      const dx = (Math.abs(x) - 0.058) / 0.030;
      const dy = (y - 0.006 - 0.014 * dx + 0.002 * dx * dx) / 0.012;
      const r = Math.hypot(dx, dy / (1.0 - 0.13 * dx));
      const hollow = 1 - smooth(r, 0.44, 1.10);
      const rim = Math.exp(-(((r - 1.24) / 0.41) ** 2));
      const upper = smooth(dy, -0.65, 0.65);
      const wing = Math.exp(-(((Math.abs(x) - 0.074) / 0.041) ** 2) - ((y / 0.049) ** 2));
      const depth = z + front * (0.009 * wing + (0.004 + 0.005 * upper) * rim
        - 0.026 * hollow - 0.009 * cleft);
      const py = y - front * 0.003 * upper * rim + 0.009 * midline * Math.max(0, -h);
      pos.setXYZ(i, x, py, depth);
      const shade = 1 - front * (0.42 * cleft + 0.16 * (1 - smooth(h, -0.86, -0.18)));
      const light = shade * (1 - 0.72 * front * (1 - smooth(r, 0.51, 1.19)));
      tint.setXYZ(i, light, light * (1 - 0.16 * rim), light * (1 - 0.12 * rim));

      // Local alar dilation leaves the insertion and central groove still.
      const lift = front * (1 - smooth(r, 1.1, 2.35)) * smooth(Math.abs(x), 0.012, 0.036);
      flared.setXYZ(i, x + Math.sign(x) * lift * (0.004 + 0.003 * dx),
        py + lift * (0.002 + 0.005 * dy), depth + 0.003 * lift);
    }
    for (const geo of [surface, flare]) {
      geo.computeVertexNormals();
      weldParametricSeamNormals(geo, geo.parameters.widthSegments, geo.parameters.heightSegments);
    }
    surface.setAttribute('color', tint);
    surface.morphAttributes.position = [flared];
    surface.morphAttributes.normal = [flare.attributes.normal];
    return surface;
  }

  const rhinariumGeo = buildRhinariumGeometry();
  const noseFringeGeo = buildFacialDown(rhinariumGeo);

  function createRhinarium(material, furColor = null) {
    material.map = noseAlbedoMap;
    material.normalMap = noseNormalMap;
    material.normalScale = new THREE.Vector2(0.34, 0.34);
    material.roughnessMap = noseRoughnessMap;
    material.roughness = 0.92;
    material.envMapIntensity = 0.46;
    material.transmission = 0;
    material.clearcoat = 0.18;
    material.clearcoatRoughness = 0.34;
    material.vertexColors = true;
    // Specular and scattering light bypass albedo. Attenuate those too
    // inside the recessed nares using the same interpolated cavity shade.
    const compileSkin = material.onBeforeCompile;
    const skinKey = material.customProgramCacheKey();
    material.customProgramCacheKey = () => skinKey + '|rhinarium';
    material.onBeforeCompile = (shader, renderer) => {
      compileSkin.call(material, shader, renderer);
      shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', `
        outgoingLight *= 0.28 + 0.72 * smoothstep(0.0, 0.78, vColor.r);
        #include <opaque_fragment>
      `);
    };
    const pad = new THREE.Mesh(rhinariumGeo, material);
    pad.name = 'rhinarium';
    if (furColor !== null) {
      const fringe = new THREE.Mesh(noseFringeGeo, new THREE.MeshStandardMaterial({
        color: new THREE.Color(furColor).lerp(material.color, 0.58),
        vertexColors: true, roughness: 0.94,
      }));
      fringe.name = 'nasal-bridge-down';
      pad.add(fringe);
    }
    return pad;
  }

  // Material samples follow the lid rows, so the wet margin travels with
  // the lid and can't separate from the eye during a blink.
  const lidRows = [0, 0.015, 0.032, 0.064, 0.10, 0.14, 0.19, 0.25, 0.33, 0.41, 0.49, 0.58, 0.68, 0.78, 0.89, 1];
  const lidRoughnessMap = new THREE.DataTexture(new Uint8Array(
    lidRows.slice().reverse().flatMap(t => [0, t < 0.032 ? 42 : t < 0.064 ? 118 : 208, 0, 255])
  ), 1, lidRows.length);
  lidRoughnessMap.minFilter = lidRoughnessMap.magFilter = THREE.LinearFilter;
  lidRoughnessMap.needsUpdate = true;

  // Fine hairs run away from the moist margin. Attaching the grain to
  // the lid UVs keeps it on the fold as the aperture changes shape.
  function createLidDownMap() {
    const rng = makeIsolatedRng(0x4a11de);
    const canvas = document.createElement('canvas');
    canvas.width = 512;
    canvas.height = 256;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    for (let i = 0; i < 5200; i++) {
      const x = rng() * canvas.width, y = 48 + rng() * 208;
      const length = 5 + rng() * 28;
      ctx.strokeStyle = `rgba(96,77,66,${0.01 + rng() * 0.084})`;
      ctx.lineWidth = 0.55 + 1.25 * rng();
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + ((x - 256) / 160 + rng() - 0.5) * length, y + length);
      ctx.stroke();
    }
    const map = new THREE.CanvasTexture(canvas);
    map.colorSpace = THREE.SRGBColorSpace;
    return map;
  }
  const lidDownMap = createLidDownMap();

  function createEye(side, offset, strain, furColor, skinColor, density = 1) {
    const radius = PROP.eyeSize;
    const group = new THREE.Group();
    group.name = side > 0 ? 'left-eye' : 'right-eye';
    const iris = eyeMat.clone();
    iris.color.set(strain.eyeColor ?? '#060505');
    const albino = strain.isAlbinoEye || iris.color.getHSL({}).l > 0.14;
    if (albino) {
      iris.color.setHex(0xffffff);
      iris.map = albinoEyeIrisMap;
    } else {
      iris.color.lerp(new THREE.Color(0x513327), 0.50);
    }
    // Project the iris onto the outward hemisphere. A spherical UV unwrap
    // would stretch the pupil and leave the radial fibers around the back.
    const globe = new THREE.SphereGeometry(radius, 64, 44);
    const { position, uv } = globe.attributes;
    const shade = new THREE.BufferAttribute(new Float32Array(position.count * 3), 3);
    shade.setUsage(THREE.DynamicDrawUsage);
    for (let i = 0; i < position.count; i++) {
      uv.setXY(i, 0.5 + 0.52 * position.getX(i) / radius, 0.5 + 0.52 * position.getY(i) / radius);
    }
    globe.setAttribute('color', shade);
    iris.vertexColors = true;
    const eye = new THREE.Mesh(globe, iris);
    eye.scale.set(1.04, 0.92, PROP.eyeProtrusion * 0.93);
    const cornea = new THREE.Mesh(globe, corneaMat);
    cornea.scale.copy(eye.scale).multiplyScalar(1.012);
    group.add(eye, cornea);

    function place() {
      const anchors = getHeadFeatureAnchors();
      const anchor = side > 0 ? anchors.eyeL : anchors.eyeR;
      const forward = new THREE.Vector3(side * 0.78, 0.12, 0.63).normalize();
      const out = anchor.normal.clone().lerp(forward, 0.44).normalize();
      group.position.copy(anchor.position).addScaledVector(out, -radius * 0.43);
      group.position.x += offset;
      group.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), out);
      group.rotateZ(side * 0.055);
    }
    place();

    // Each row follows the ellipsoid. The first row forms the moist inner
    // margin, the last disappears under the coat. Only the aperture moves.
    const rows = lidRows;
    const cols = 48;
    const flesh = new THREE.Color(strain.eyeRimColor ?? 0x231717);
    const skin = new THREE.Color(skinColor);
    const coat = new THREE.Color(furColor);
    const lidMaterial = new THREE.MeshStandardMaterial({
      map: density > 0 ? lidDownMap : null,
      vertexColors: true, roughness: 1, roughnessMap: lidRoughnessMap, normalMap: noseNormalMap,
      normalScale: new THREE.Vector2(0.16, 0.16),
    });
    const rng = makeIsolatedRng(side > 0 ? 0x11da : 0x11db);
    function buildLid(upper) {
      const geometry = new THREE.PlaneGeometry(1, 1, cols, rows.length - 1);
      // The upper and lower surfaces run in opposite directions.
      if (upper) {
        const faces = geometry.index.array;
        for (let i = 0; i < faces.length; i += 3) {
          const a = faces[i];
          faces[i] = faces[i + 1];
          faces[i + 1] = a;
        }
      }
      const { position, normal } = geometry.attributes;
      position.setUsage(THREE.DynamicDrawUsage);
      normal.setUsage(THREE.DynamicDrawUsage);
      const tint = new THREE.BufferAttribute(new Float32Array(position.count * 3), 3);
      const color = new THREE.Color();
      for (let j = 0; j < rows.length; j++) {
        const t = rows[j];
        color.copy(flesh).lerp(skin, 0.24).lerp(coat, THREE.MathUtils.smoothstep(t, 0.025, 0.29));
        const crease = Math.exp(-(((t - 0.23) / 0.066) ** 2));
        color.multiplyScalar(j === 0 ? 0.18 : j === 1 ? 0.49 : 0.63 - 0.13 * crease + 0.20 * t);
        for (let i = 0; i <= cols; i++) {
          const tone = 0.89 + 0.22 * rng();
          tint.setXYZ(j * (cols + 1) + i, tone * color.r, tone * color.g, tone * color.b);
        }
      }
      geometry.setAttribute('color', tint);
      geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), radius * 1.5);
      const mesh = new THREE.Mesh(geometry, lidMaterial);
      mesh.name = upper ? 'upper-eyelid' : 'lower-eyelid';
      group.add(mesh);
      return mesh;
    }
    const upperLid = buildLid(true);
    const lowerLid = buildLid(false);
    let previous = -1;
    function setClosure(amount) {
      const closed = THREE.MathUtils.clamp(amount, 0, 1);
      if (closed === previous) return;
      previous = closed;
      // The upper lid shades more of the iris as it descends.
      const top = THREE.MathUtils.lerp(0.66, -0.094, closed);
      for (let i = 0; i < position.count; i++) {
        const clearance = top - position.getY(i) / radius;
        const light = 0.22 + 0.78 * THREE.MathUtils.smoothstep(clearance, 0, 0.54);
        shade.setXYZ(i, light, light, light);
      }
      shade.needsUpdate = true;
      for (const lid of [upperLid, lowerLid]) {
        const sign = lid === upperLid ? 1 : -1;
        const geometry = lid.geometry;
        const pos = geometry.attributes.position;
        for (let i = 0; i <= cols; i++) {
          const angle = Math.PI * (i / cols - 0.5);
          const u = Math.sin(angle), span = Math.cos(angle);
          // The nasal corner tapers slightly lower than the outer corner.
          const corner = 0.078 * side * u;
          const seam = corner - 0.094 * span * span;
          const open = corner + (sign > 0 ? 0.66 : -0.57)
            * Math.pow(span, 1.35) * (1 + 0.10 * side * u);
          const edge = THREE.MathUtils.lerp(open, seam, closed);
          const cornerWidth = 0.756 + 0.034 * side * u;
          for (let j = 0; j < rows.length; j++) {
            const t = rows[j];
            const x = THREE.MathUtils.lerp(cornerWidth, 1.24, t) * u;
            const y = THREE.MathUtils.lerp(edge, sign * 1.24 * span, t);
            const r = Math.hypot(x, y);
            // Extend along the tangent into the orbit beyond the limbus.
            const z = r < 0.76 ? Math.sqrt(1 - r * r) : (1 - 0.76 * r) / Math.sqrt(1 - 0.76 ** 2);
            const fold = Math.exp(-(((t - 0.104) / 0.090) ** 2));
            const depth = z + 0.009 + 0.022 * fold + 0.045 * t;
            pos.setXYZ(j * (cols + 1) + i, radius * cornea.scale.x * x,
              radius * cornea.scale.y * y, radius * cornea.scale.z * depth);
          }
        }
        pos.needsUpdate = true;
        geometry.computeVertexNormals();
        // Ease the fold into the surrounding skin normal in eye-local
        // space. A spherical normal right up to the join outlines a disc.
        const normal = geometry.attributes.normal;
        for (let i = 0; i < normal.count; i++) {
          const depth = pos.getZ(i) / (radius * cornea.scale.z);
          const weight = THREE.MathUtils.smoothstep(depth, 0.30, 0.88);
          normal.setXYZ(i, normal.getX(i) * weight, normal.getY(i) * weight,
            THREE.MathUtils.lerp(1, normal.getZ(i), weight));
        }
      }
    }
    setClosure(0);
    return { group, eye, cornea, upperLid, lowerLid, setClosure, place };
  }

  // Local +Z points out of the muzzle. Keep the maxilla fixed and hinge the
  // entire lower arcade about a point behind the chin.
  function createMouth(coat, noseColor) {
    const group = new THREE.Group();
    group.name = 'murine-mouth-assembly';
    const labial = new THREE.MeshStandardMaterial({
      color: noseColor.clone().multiplyScalar(0.46),
      roughness: 0.58,
    });
    const shadow = new THREE.MeshStandardMaterial({ color: 0x32141c, roughness: 0.94 });
    const enamel = new THREE.MeshStandardMaterial({
      color: 0xdeb375, roughness: 0.29, vertexColors: true,
    });
    const tissue = new THREE.MeshStandardMaterial({ color: 0xb75e67, roughness: 0.38 });
    const add = (parent, name, geometry, material, x, y, z) => {
      const mesh = new THREE.Mesh(geometry, material);
      mesh.name = name;
      mesh.position.set(x, y, z);
      parent.add(mesh);
      return mesh;
    };
    const ellipsoid = (x, y, z) => new THREE.SphereGeometry(1, 24, 16).scale(x, y, z);
    const cavity = deform(ellipsoid(0.068, 0.012, 0.021), v => {
      const side = v.x / 0.068;
      v.y *= 1 - 0.72 * side * side;
      v.z -= 0.022 * side * side;
    });
    const recess = add(group, 'oral-cleft-recess', cavity,
      shadow, 0, -0.004, -0.01);
    const jaw = new THREE.Group();
    jaw.name = 'mandible';
    jaw.position.set(0, 0.028, -0.27);
    group.add(jaw);
    const chin = new THREE.Group();
    chin.name = 'lower-lip-and-chin';
    chin.position.copy(jaw.position).negate();
    jaw.add(chin);
    // Taper the tint across the muzzle to meet the shaded facial mesh.
    function shadePad(surface, upper) {
      const pos = surface.attributes.position;
      const colors = new THREE.BufferAttribute(new Float32Array(pos.count * 3), 3);
      for (let i = 0; i < pos.count; i++) {
        const t = THREE.MathUtils.smoothstep(pos.getY(i), -0.01, 0.055);
        const tone = upper ? 0.96 - 0.21 * t : 1 - 0.10 * t;
        colors.setXYZ(i, tone, tone * (1 - 0.06 * t), tone * (1 - 0.08 * t));
      }
      surface.setAttribute('color', colors);
      return surface;
    }
    add(chin, 'furred-chin-cushion', shadePad(ellipsoid(0.094, 0.043, 0.084), false),
      coat, 0, -0.040, -0.063);
    const lowerLip = deform(ellipsoid(0.066, 0.006, 0.014), v => {
      const side = Math.abs(v.x) / 0.066;
      v.y -= 0.007 * side ** 2;
      v.z -= 0.029 * side ** 2;
    });
    add(chin, 'mucosal-lower-lip', lowerLip, labial, 0, -0.011, 0.014);

    // Rounded labial face with a paler worn edge and a bevel on the inside.
    function incisor(width, height, depth, direction) {
      const geo = new THREE.BoxGeometry(width, height, depth, 8, 10, 4);
      const tint = new THREE.BufferAttribute(new Float32Array(geo.attributes.position.count * 3), 3);
      let index = 0;
      deform(geo, v => {
        const s = 0.5 - direction * v.y / height;
        const x = v.x * 2 / width;
        const front = v.z / depth + 0.5;
        v.z += (0.26 * (1 - x * x) + 0.21 * Math.sin(s * Math.PI) - 0.14 * s * s) * depth;
        v.y += direction * height * s ** 4 * (0.26 * (1 - front) + 0.06 * x * x);
        v.x *= 0.91 + 0.09 * Math.sin(Math.PI * s);
        const edge = THREE.MathUtils.smoothstep(s, 0.78, 1);
        tint.setXYZ(index++, 1, 0.85 + 0.42 * edge, 0.68 + 1.45 * edge);
      });
      geo.setAttribute('color', tint);
      return geo;
    }
    const upper = incisor(0.022, 0.028, 0.014, 1);
    const lower = incisor(0.018, 0.029, 0.012, -1);
    // A shallow split at the midline and receding mouth corners. Continue
    // the upper pads back into the snout so no tooth roots show at rest.
    const lipEdge = t => -0.008 + 0.005 * Math.exp(-((t / 0.20) ** 2)) - 0.006 * t * t;
    const lipDepth = t => 0.021 - 0.075 * t * t;
    const cushion = deform(ellipsoid(0.072, 0.053, 0.052), v => {
      const x = v.x + 0.034;
      const t = Math.max(0, x / 0.090);
      v.x = x < 0 ? x * 0.035 : x;
      v.y += 0.047 + lipEdge(t);
      v.z += lipDepth(t) - 0.029 - Math.max(0, v.y - 0.014) * 1.10;
    });
    shadePad(cushion, true);
    const margin = deform(ellipsoid(0.046, 0.0025, 0.005), v => {
      const t = (v.x / 0.046 + 1) * 0.5;
      v.y += lipEdge(t);
      v.z += lipDepth(t);
    });
    const lips = [1, -1].map(side => {
      const label = side > 0 ? 'left' : 'right';
      add(group, label + '-upper-incisor', upper, enamel, side * 0.0113, 0.012, 0.004);
      add(chin, label + '-lower-incisor', lower, enamel, side * 0.0093, -0.018, -0.004);
      const lip = new THREE.Group();
      lip.scale.x = side;
      group.add(lip);
      add(lip, label + '-upper-lip-lobe', cushion, coat, 0, 0, 0);
      add(lip, label + '-upper-lip-margin', margin, labial, 0.045, 0, 0);
      return lip;
    });
    const tongueGeo = deform(ellipsoid(0.022, 0.0075, 0.049), v => {
      const t = v.z / 0.049;
      v.x *= 1 - t * 0.15;
      v.y += 0.006 * t * t - 0.0016 * Math.exp(-((v.x / 0.004) ** 2));
    });
    const tongue = add(group, 'tongue', tongueGeo, tissue, 0, 0, 0);
    function setOralPose(lick, sniff = 0) {
      const open = THREE.MathUtils.clamp(lick, 0, 1);
      jaw.rotation.x = 0.155 * open;
      recess.scale.y = 0.64 + 2.16 * open;
      recess.position.y = -0.004 - 0.018 * open;
      for (const lip of lips) {
        lip.position.y = 0.014 * open + 0.001 * sniff;
        lip.position.x = lip.scale.x * (0.0006 + 0.0005 * open);
      }
      // The tongue clears the incisor edges only after the jaw opens.
      const reach = THREE.MathUtils.smoothstep(open, 0.26, 1);
      tongue.visible = reach > 0;
      tongue.position.set(0, -0.012 - 0.012 * open, -0.047 + 0.094 * reach);
      tongue.rotation.x = 0.24 * reach;
      tongue.scale.y = 0.42 + 0.58 * reach;
    }
    setOralPose(0);
    return { group, setOralPose };
  }

  function createPaw(mat, isFore = false, strain = {}, furColor = null, side = 'L', density = 1.0) {
    const paw = new THREE.Group();
    const sideSign = side === 'R' ? -1 : 1; // +1 = Left (+X lateral, -X medial)
    paw.name = isFore ? 'connected-forepaw' : 'connected-hindpaw';
    const pawBaseColor = new THREE.Color(strain.pawColor ?? '#e6b0a7');
    const pawFleshMat = mat.clone();
    pawFleshMat.color.copy(pawBaseColor);
    pawFleshMat.transmission = 0.0;
    pawFleshMat.roughness = 0.62;
    pawFleshMat.clearcoat = 0.04;
    pawFleshMat.clearcoatRoughness = 0.48;
    pawFleshMat.sheen = 0.28;
    pawFleshMat.sheenColor = pawBaseColor.clone().offsetHSL(0, -0.04, 0.10);
    pawFleshMat.normalMap = pawSkinMaps.digitNormal;
    pawFleshMat.normalScale = new THREE.Vector2(0.22, 0.22);
    if (annolidShaders?.applySSSShader) {
      annolidShaders.applySSSShader(pawFleshMat, {
        scatterColor: [0.94, 0.42, 0.36],
        thickness: 0.26,
        distortion: 0.24,
        wrap: 0.48,
        backlight: 0.46,
      });
    }

    // Delicate silky dorsal pelage tint over the metacarpus/metatarsus:
    // uses computePawDorsalColor so wrist/tarsus cuffs match the exact dorsal tone.
    const pawDorsalMat = mat.clone();
    pawDorsalMat.map = pawSkinMaps.dorsalAlbedo;
    pawDorsalMat.normalMap = pawSkinMaps.dorsalNormal;
    pawDorsalMat.normalScale = new THREE.Vector2(0.18, 0.18);
    pawDorsalMat.color.copy(computePawDorsalColor(strain, furColor));
    pawDorsalMat.transmission = 0.0;
    pawDorsalMat.roughness = furColor ? 0.80 : 0.64;
    pawDorsalMat.clearcoat = 0.0;
    pawDorsalMat.sheen = furColor ? 0.56 : 0.26;
    if (furColor) {
      const coat = new THREE.Color(furColor);
      pawDorsalMat.sheenColor = coat.clone().lerp(new THREE.Color(0xffffff), 0.55);
    }
    const padMat = mat.clone();
    padMat.color.set(strain.pawPadColor ?? strain.pawColor ?? '#e9b8ae');
    padMat.color.multiplyScalar(strain.padDarken ?? 0.92);
    padMat.transmission = 0.0;
    padMat.roughness = 0.54; padMat.clearcoat = 0.06; padMat.clearcoatRoughness = 0.42;
    padMat.normalMap = padNormalMap;
    padMat.normalScale = new THREE.Vector2(0.22, 0.22);

    const pawScale = isFore ? (PROP.forePawSize) : (PROP.hindPawSize);
    // Sculpted carpus/tarsus root bridge seamlessly joining wrist/low-hock into the
    // dorsal paw without an abrupt step or protruding heel balloon.
    const rootLength = isFore ? 0.082 : 0.24;
    // Redistribute the same 21 longitudinal intervals from caps to shaft
    // so the muscle, knuckle and cuff profiles are sampled between joints.
    const rootBridgeGeo = new THREE.CapsuleGeometry(isFore ? 0.038 : 0.048, rootLength, 6, 14, 9);
    deform(rootBridgeGeo, (rv) => {
      const yN = THREE.MathUtils.clamp((rv.y + rootLength * 0.5) / Math.max(0.01, rootLength), 0, 1);
      // Taper gently into the wrist/calcaneus and flare smoothly toward the dorsal arch.
      const widthTaper = isFore ? (0.86 + yN * 0.26) : (0.76 + yN * 0.38);
      rv.x *= widthTaper;
      rv.z *= isFore ? (0.70 - yN * 0.08) : (0.66 - yN * 0.06);
    });
    const rootBridge = new THREE.Mesh(rootBridgeGeo, pawDorsalMat);
    rootBridge.name = isFore ? 'forepaw-root-bridge' : 'hindpaw-root-bridge';
    rootBridge.rotation.x = Math.PI / 2 - (isFore ? 0.06 : 0.03);
    rootBridge.position.set(0, isFore ? -0.014 : -0.022, isFore ? -0.026 : -0.118);
    rootBridge.castShadow = true;
    paw.add(rootBridge);

    if (isFore) {
      // Sculpted murine dorsal manus with integrated metacarpal ray contours
      // and soft interdigital slope down toward the knuckle web.
      const dorsalHandGeo = new THREE.SphereGeometry(0.098, 22, 20);
      deform(dorsalHandGeo, v => shapeDorsalHand(v, pawScale));
      const dorsalHand = new THREE.Mesh(dorsalHandGeo, pawDorsalMat);
      dorsalHand.name = 'forepaw-dorsal-hand';
      dorsalHand.position.set(0, -0.024, 0.048);
      dorsalHand.castShadow = true;
      paw.add(dorsalHand);

      // True medial vestigial pollex (D1 thumb nub) capped with a distinct flat keratin nail plate
      const pollex = new THREE.Mesh(unitSphere10, pawFleshMat);
      pollex.name = 'forepaw-medial-pollex';
      pollex.scale.set(0.0155 * 0.84, 0.0155 * 0.66, 0.0155 * 1.14);
      pollex.position.set(-sideSign * 0.062 * pawScale, -0.052, 0.028);
      paw.add(pollex);

      const pollexNailMat = clawMat.clone();
      pollexNailMat.color.set(strain.clawColor ?? 0xf0e7dc).lerp(pawBaseColor, 0.35);
      pollexNailMat.clearcoat = 0.72;
      pollexNailMat.roughness = 0.16;
      const pollexNail = new THREE.Mesh(unitSphere10, pollexNailMat);
      pollexNail.name = 'forepaw-pollex-nail';
      pollexNail.scale.set(0.0115 * pawScale, 0.0028 * pawScale, 0.0135 * pawScale);
      pollexNail.position.set(-sideSign * 0.064 * pawScale, -0.044, 0.036);
      pollexNail.rotation.z = sideSign * 0.32;
      paw.add(pollexNail);

      // Ventromedial Carpal Vibrissae (3 curved wrist tactile bristles per forelimb)
      const carpalGeos = [];
      for (let cv = 0; cv < 3; cv++) {
        const cvLen = (0.145 + cv * 0.038) * pawScale;
        const p0 = new THREE.Vector3(-sideSign * 0.038 * pawScale, -0.046 - cv * 0.006, -0.022 - cv * 0.012);
        const p1 = p0.clone().add(new THREE.Vector3(-sideSign * cvLen * 0.30, -cvLen * 0.18, -cvLen * 0.20));
        const p2 = p0.clone().add(new THREE.Vector3(-sideSign * cvLen * 0.72, -cvLen * 0.28, -cvLen * 0.44));
        const p3 = p0.clone().add(new THREE.Vector3(-sideSign * cvLen * 1.02, -cvLen * 0.24, -cvLen * 0.64));
        carpalGeos.push(createTaperedWhiskerGeometry(new THREE.CubicBezierCurve3(p0, p1, p2, p3), 8, 0.0014, 0.00024, 4));
      }
      const carpalMat = new THREE.MeshBasicMaterial({
        color: strain.whiskerColor ?? 0xd8cfc6,
        transparent: true,
        opacity: 0.54,
        depthWrite: false,
        vertexColors: true,
      });
      const carpalMesh = new THREE.Mesh(mergeIndexedGeometries(carpalGeos), carpalMat);
      carpalMesh.name = 'forepaw-carpal-vibrissae';
      carpalMesh.castShadow = false;
      paw.add(carpalMesh);

      // Central palmar cushion + 5 true murine palmar pads (thenar, hypothenar, 3 interdigital)
      const palm = new THREE.Mesh(unitSphere16, padMat);
      palm.scale.set(0.068 * 0.78 * pawScale, 0.068 * 0.26, 0.068 * 0.96 * pawScale);
      palm.position.set(0, -0.064, 0.054);
      paw.add(palm);

      const carpalPad = new THREE.Mesh(unitSphere12, padMat);
      carpalPad.scale.set(0.028 * 0.84, 0.028 * 0.36, 0.028 * 0.96);
      carpalPad.position.set(sideSign * 0.024 * pawScale, -0.062, -0.014);
      paw.add(carpalPad);

      const thenarPad = new THREE.Mesh(unitSphere12, padMat);
      thenarPad.scale.set(0.025 * 0.82, 0.025 * 0.36, 0.025 * 0.94);
      thenarPad.position.set(-sideSign * 0.026 * pawScale, -0.062, -0.008);
      paw.add(thenarPad);

      for (let p = 0; p < 3; p++) {
        const iPad = new THREE.Mesh(unitSphere10, padMat);
        iPad.scale.set(0.022 * 0.84 * pawScale, 0.022 * 0.40, 0.022 * 0.92 * pawScale);
        iPad.position.set((p - 1) * 0.032 * pawScale, -0.070, 0.102 * pawScale);
        paw.add(iPad);
      }
    } else {
      // Sleek elongated plantigrade murine pes: slender calcaneal heel tapering
      // smoothly across an arched metatarsus with integrated 5-ray dorsal relief.
      const dorsalFootGeo = new THREE.SphereGeometry(0.118, 24, 22);
      deform(dorsalFootGeo, v => shapeDorsalFoot(v, pawScale));
      const dorsalFoot = new THREE.Mesh(dorsalFootGeo, pawDorsalMat);
      dorsalFoot.name = 'hindpaw-dorsal-foot';
      dorsalFoot.position.set(0, -0.024, 0.064);
      dorsalFoot.castShadow = true;
      paw.add(dorsalFoot);

      // Elongated plantar sole + 6 true murine plantar pads (calcaneal heel,
      // 2 asymmetric metatarsal pads, and 4 interdigital cushions) kissing the floor.
      const sole = new THREE.Mesh(unitSphere16, padMat);
      sole.scale.set(0.098 * 0.66 * pawScale, 0.098 * 0.24, 0.098 * 1.76 * pawScale);
      sole.position.set(0, -0.066, 0.064);
      paw.add(sole);

      const heelPad = new THREE.Mesh(unitSphere12, padMat);
      heelPad.scale.set(0.042 * 0.76, 0.042 * 0.50, 0.042 * 1.52);
      heelPad.position.set(0, -0.056, -0.140 * pawScale);
      paw.add(heelPad);

      const midPad = new THREE.Mesh(unitSphere12, padMat);
      midPad.scale.set(0.036 * 0.74, 0.036 * 0.36, 0.036 * 1.05);
      midPad.position.set(-sideSign * 0.024 * pawScale, -0.070, 0.056 * pawScale);
      paw.add(midPad);

      const latMetPad = new THREE.Mesh(unitSphere12, padMat);
      latMetPad.scale.set(0.034 * 0.74, 0.034 * 0.36, 0.034 * 1.00);
      latMetPad.position.set(sideSign * 0.026 * pawScale, -0.070, 0.098 * pawScale);
      paw.add(latMetPad);

      for (let p = 0; p < 4; p++) {
        const u = p - 1.5;
        const iPad = new THREE.Mesh(unitSphere10, padMat);
        iPad.scale.set(0.022 * 0.80 * pawScale, 0.022 * 0.40, 0.022 * 0.92 * pawScale);
        iPad.position.set(
          sideSign * u * 0.028 * pawScale,
          -0.072,
          (0.168 - Math.abs(u) * 0.012) * pawScale
        );
        paw.add(iPad);
      }
    }

    // Only rigid cushions share the paw transform. Digital pads stay
    // attached to their independently flexing toes. Never bake into shared spheres.
    const cushions = paw.children.filter(child => child.material === padMat);
    const soleGeometry = mergeIndexedGeometries(cushions.map(cushion => {
      cushion.updateMatrix();
      return cushion.geometry.clone().applyMatrix4(cushion.matrix);
    }));
    paw.remove(...cushions);
    paw.add(new THREE.Mesh(soleGeometry, padMat));

    // Fine silky pale dorsal paw micro-hairs tapering cleanly before the knuckles.
    paw.add(createPawDorsalMicroFur(isFore, pawScale, strain, furColor, density, sideSign));

    const pawSpreadMul = strain.pawSpreadMul ?? 1.0;
    const baseSpread = isFore ? 0.034 : 0.031;
    const spread = baseSpread * pawSpreadMul * pawScale;

    const clawLocalMat = clawMat.clone();
    clawLocalMat.color.setHex(0xffffff);
    clawLocalMat.vertexColors = true;
    clawLocalMat.clearcoat = 0.76;
    clawLocalMat.clearcoatRoughness = 0.09;
    clawLocalMat.roughness = 0.14;
    const clawBaseQuickCol = pawBaseColor.clone().multiplyScalar(0.92);
    const clawTipHornCol = new THREE.Color(strain.clawColor ?? 0xf0e7dc).lerp(new THREE.Color(0xf6efe4), 0.32);

    // Anatomically handed murine digit formulas (indexed medial -> lateral):
    // Forepaw (manus): D2..D5 (D3 longest, D5 shortest & splayed) + medial pollex above.
    // Hindpaw (pes): D1 (proximal medial hallux), D2..D5 (D3 longest, D5 offset).
    const digitSpecs = isFore
      ? [
        { xMul: -1.42, zBack: 0.018, lenMul: 0.86, yaw: -0.22, radMul: 0.94 },
        { xMul: -0.45, zBack: 0.000, lenMul: 1.04, yaw: -0.05, radMul: 1.00 },
        { xMul: 0.52, zBack: 0.004, lenMul: 0.98, yaw: 0.08, radMul: 0.98 },
        { xMul: 1.44, zBack: 0.028, lenMul: 0.74, yaw: 0.26, radMul: 0.88 },
      ]
      : [
        { xMul: -1.88, zBack: 0.068, lenMul: 0.60, yaw: -0.34, radMul: 0.90 },
        { xMul: -0.94, zBack: 0.014, lenMul: 0.94, yaw: -0.11, radMul: 0.96 },
        { xMul: 0.00, zBack: 0.000, lenMul: 1.05, yaw: 0.00, radMul: 1.00 },
        { xMul: 0.94, zBack: 0.012, lenMul: 0.96, yaw: 0.11, radMul: 0.96 },
        { xMul: 1.84, zBack: 0.038, lenMul: 0.72, yaw: 0.28, radMul: 0.88 },
      ];

    const toes = [];
    for (let i = 0; i < digitSpecs.length; i++) {
      const spec = digitSpecs[i];
      const toe = new THREE.Group();
      toe.name = `${isFore ? 'fore' : 'hind'}-digit-${i + 1}`;
      const toeLen = (isFore ? 0.140 : 0.194)
        * (strain.toeLenMul ?? 1.0) * spec.lenMul * pawScale;
      // A single continuous surface from the web to the digital pulp. Slight
      // changes in girth describe the joints without beads at the fingertips.
      const toeRadius = (isFore ? 0.0148 : 0.0165) * spec.radMul;
      const shaft = new THREE.CapsuleGeometry(toeRadius, toeLen, 4, 12, 18);
      shaft.rotateX(Math.PI / 2);
      shaft.translate(0, 0, toeLen * 0.46);
      const arch = t => 0.010 * Math.sin(t * Math.PI) - 0.034 * t * t;
      deform(shaft, v => {
        const t = THREE.MathUtils.clamp(v.z / (toeLen * 0.92), 0, 1);
        const bump = (center, span) => Math.exp(-(((t - center) / span) ** 2));
        const taper = 1.16 - 0.48 * t + 0.19 * bump(0.41, 0.09)
          + 0.12 * bump(0.72, 0.08) + 0.23 * bump(0.98, 0.13);
        v.x *= taper;
        v.y = v.y * taper * 0.91 + arch(t);
      });

      // Bend the distal half around the knuckle. A precomputed morph blends
      // the crease, while a rigid pivot carries the pad and claw together.
      const joint = new THREE.Group();
      joint.name = 'distal-phalange';
      joint.position.set(0, arch(0.42), toeLen * 0.92 * 0.42);
      toe.add(joint);
      const curlAngle = 0.56;
      const curled = deform(shaft.clone(), v => {
        const weight = THREE.MathUtils.smoothstep(v.z / toeLen, 0.27, 0.51);
        const a = curlAngle * weight;
        const y = v.y - joint.position.y, z = v.z - joint.position.z;
        v.y = joint.position.y + Math.cos(a) * y - Math.sin(a) * z;
        v.z = joint.position.z + Math.sin(a) * y + Math.cos(a) * z;
      });
      shaft.morphAttributes.position = [curled.attributes.position];
      shaft.morphAttributes.normal = [curled.attributes.normal];
      const digit = new THREE.Mesh(shaft, pawFleshMat);
      digit.castShadow = true;
      toe.add(digit);

      const toePad = new THREE.Mesh(unitSphere10, padMat);
      toePad.name = 'digital-pad';
      toePad.scale.set(toeRadius * 0.98, toeRadius * 0.58, toeRadius * 1.42);
      toePad.position.set(0, -0.042, toeLen * 0.89).sub(joint.position);
      joint.add(toePad);

      // Embed the broad root in the nail bed, then sweep the tip down.
      const clawLength = (isFore ? 0.022 : 0.028) * (0.88 + spec.lenMul * 0.14);
      const clawRadius = toeRadius * 0.59;
      const clawGeo = new THREE.CapsuleGeometry(clawRadius, clawLength, 4, 10, 8);
      clawGeo.translate(0, clawLength * 0.5, 0);
      const clawTint = new THREE.BufferAttribute(
        new Float32Array(clawGeo.attributes.position.count * 3), 3
      );
      const clawColTmp = new THREE.Color();
      let clawVIdx = 0;
      deform(clawGeo, v => {
        const t = THREE.MathUtils.clamp((v.y + clawRadius) / (clawLength + clawRadius * 2), 0, 1);
        v.x *= 0.89 - t * 0.82;
        v.z = v.z * (1.12 - t) + t ** 2.25 * 0.020;
        clawColTmp.copy(clawBaseQuickCol).lerp(clawTipHornCol, THREE.MathUtils.smoothstep(t, 0.14, 0.76));
        clawTint.setXYZ(clawVIdx++, clawColTmp.r, clawColTmp.g, clawColTmp.b);
      });
      clawGeo.setAttribute('color', clawTint);
      const claw = new THREE.Mesh(clawGeo, clawLocalMat);
      claw.name = 'claw';
      claw.rotation.x = Math.PI / 2 + 0.08;
      claw.position.set(0, -0.028, toeLen * 0.92 + toeRadius * 0.78).sub(joint.position);
      claw.castShadow = true;
      joint.add(claw);

      const xPos = sideSign * spec.xMul * spread;
      const zPos = ((isFore ? 0.106 : 0.178) - spec.zBack) * pawScale;
      const yPos = (isFore ? -0.039 : -0.044) - spec.zBack * 0.06;
      const baseRotY = sideSign * spec.yaw;
      const baseRotX = isFore ? 0.085 : 0.075;
      toe.position.set(xPos, yPos, zPos);
      toe.rotation.y = baseRotY;
      toe.rotation.x = baseRotX;
      paw.add(toe);
      toes.push({
        group: toe,
        setCurl(amount) {
          const flex = THREE.MathUtils.clamp(amount, 0, 1);
          joint.rotation.x = flex * curlAngle;
          digit.morphTargetInfluences[0] = flex;
        },
        baseRotX,
        baseRotY,
        spreadSign: sideSign * Math.sign(spec.xMul || (i - (digitSpecs.length - 1) * 0.5)),
        isOuter: i === 0 || i === digitSpecs.length - 1,
      });
    }
    paw._toes = toes;

    // Invisible sole landmark used by the stance-phase IK solver. Keeping it
    // inside the paw hierarchy lets the solver preserve every visible joint.
    const groundContact = new THREE.Object3D();
    groundContact.name = isFore ? 'forepaw-ground-contact' : 'hindpaw-ground-contact';
    groundContact.position.set(0, isFore ? -0.064 : -0.068, isFore ? 0.24 : 0.36);
    paw.add(groundContact);
    paw._groundContact = groundContact;
    if (isFore) {
      const groomingContact = new THREE.Object3D();
      groomingContact.name = 'forepaw-palmar-contact';
      groomingContact.position.set(0, -0.056, 0.15);
      paw.add(groomingContact);
      paw._groomingContact = groomingContact;
      paw.poseFaceWash = (arc, amount, target) => {
        // Map each sweep onto the same surface as the skull. Leave room for
        // the cheek fur and bring the pads together under the lip at the low point.
        const muzzle = THREE.MathUtils.smoothstep(arc.z, 0.32, 0.62);
        // Touch the lips with the distal pads, then wipe with the palm.
        groomingContact.position.set(0, -0.056 - 0.042 * muzzle, 0.15 + 0.064 * muzzle);
        target.set(arc.x, arc.y + 0.05, arc.z * (0.64 + 0.36 * muzzle)).normalize();
        deformHead(target);
        target.x += sideSign * (0.075 - 0.05 * muzzle);
        target.y -= 0.035 * muzzle;
        target.z += 0.024 * muzzle;
        // Rotate around the long axis of the paw, keeping the pads against
        // the face as the digits travel from the muzzle up to the brow.
        paw.rotation.z = -sideSign * (1.77 + 0.54 * muzzle) * amount;
      };
    }
    return paw;
  }

  // ═══════════════════════════════════════════════════════════════
  // 7. LIMB CHAIN BUILDERS
  // ═══════════════════════════════════════════════════════════════
  function createForelimbChain(surfaceMat, skinMat, strain, density, furColor, side, legLengthScale = 1.0, legThicknessScale = 1.0) {
    const sign = side === 'L' ? 1 : -1;
    const chain = new THREE.Group();
    const fl = PROP.foreLimbLength * legLengthScale;
    const thickness = THREE.MathUtils.clamp(legThicknessScale, 0.65, 1.5);
    // Tucked shoulder anchor: proximal joints remain smoothly inside the chest coat.
    chain.position.set(sign * 0.38 * PROP.shoulderWidth / 0.90, -0.11, PROP.bodyLength * 0.70);

    // Plush scapular + pectoral-brachial soft-tissue mantle enveloping the proximal
    // humerus & elbow smoothly into the anterior chest coat (zero L-bracket notch).
    const shoulderMantle = new THREE.Mesh(unitSphere16, surfaceMat);
    shoulderMantle.position.set(-sign * 0.10, 0.02, -0.10);
    shoulderMantle.scale.set(0.168 * 1.08, 0.168 * 0.98, 0.168 * 1.28);
    shoulderMantle.castShadow = false;
    chain.add(shoulderMantle);
    const pectoralFold = new THREE.Mesh(unitSphere16, surfaceMat);
    pectoralFold.name = `${side}-pectoral-brachial-fold`;
    pectoralFold.position.set(-sign * 0.058, -0.11, -0.045);
    pectoralFold.scale.set(0.152 * thickness * 1.08, 0.152 * thickness * 1.32, 0.152 * thickness * 1.24);
    pectoralFold.castShadow = false;
    chain.add(pectoralFold);
    const scapularBridge = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.104 * thickness, 0.24, 10, 12),
      surfaceMat
    );
    scapularBridge.name = `${side}-scapular-soft-tissue-bridge`;
    scapularBridge.position.set(-sign * 0.068, 0.03, -0.11);
    scapularBridge.rotation.x = Math.PI / 2;
    scapularBridge.castShadow = false;
    chain.add(scapularBridge);

    // Adult murine radius/ulna is slightly longer than the humerus. The
    // remaining scale belongs to the carpus and paw, represented below.
    const upperArm = new THREE.Group();
    upperArm.name = `${side}-upper-arm`;
    const uaLen = 0.42 * fl;
    const upperArmProfile = yN => {
      const topTuck = 1.0 - THREE.MathUtils.smoothstep(yN, 0.76, 1.0) * 0.14;
      const triceps = Math.exp(-Math.pow((yN - 0.56) / 0.28, 2.0)) * 0.18;
      const t = (0.84 + yN * 0.28 + triceps) * topTuck;
      return {
        rx: 0.128 * thickness * t * 0.92,
        rz: 0.128 * thickness * t * 1.08,
        offsetZ: -triceps * 0.035,
      };
    };
    const upperArmGeo = new THREE.CapsuleGeometry(0.128 * thickness, uaLen, 6, 14, 9);
    deform(upperArmGeo, (uv) => {
      const yN = THREE.MathUtils.clamp((uv.y + uaLen * 0.5) / Math.max(0.01, uaLen), 0, 1);
      const prof = upperArmProfile(yN);
      uv.x *= prof.rx / (0.128 * thickness);
      uv.z *= prof.rz / (0.128 * thickness);
      uv.z += prof.offsetZ;
    });
    const upperArmMesh = new THREE.Mesh(upperArmGeo, surfaceMat);
    upperArmMesh.position.y = -uaLen * 0.5;
    upperArmMesh.castShadow = true;
    upperArm.add(upperArmMesh);
    upperArm.rotation.x = FORELIMB_NEUTRAL.shoulderX;
    const shoulderJoint = new THREE.Mesh(unitSphere12, surfaceMat);
    shoulderJoint.position.set(-sign * 0.016, 0.0, -0.014);
    shoulderJoint.scale.set(0.092 * thickness * 0.86, 0.092 * thickness * 0.84, 0.092 * thickness * 0.98);
    shoulderJoint.castShadow = false;
    upperArm.add(shoulderJoint);
    chain.add(upperArm);

    // Forearm (radius/ulna) — muscular proximal flexor/brachioradialis belly
    // tapering organically into a delicate slender carpus (never a straight peg).
    const forearm = new THREE.Group();
    forearm.name = `${side}-forearm`;
    const faLen = 0.45 * fl;
    forearm.position.set(0, -uaLen - 0.01, -0.01);
    forearm.rotation.x = FORELIMB_NEUTRAL.elbowX;
    const elbowBridge = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.088 * thickness, 0.11, 10, 12),
      surfaceMat
    );
    elbowBridge.position.set(-sign * 0.010, -uaLen * 0.90, 0.012);
    elbowBridge.rotation.x = 0.18;
    elbowBridge.castShadow = false;
    upperArm.add(elbowBridge);
    const elbowJoint = new THREE.Mesh(unitSphere12, surfaceMat);
    elbowJoint.scale.set(0.074 * thickness * 0.92, 0.074 * thickness * 0.96, 0.074 * thickness * 1.02);
    elbowJoint.castShadow = false;
    forearm.add(elbowJoint);

    const forearmProfile = yN => {
      const flexorBelly = Math.exp(-Math.pow((yN - 0.70) / 0.30, 2.0)) * 0.28;
      const t = 0.55 + Math.pow(yN, 0.85) * 0.41 + flexorBelly * 0.88;
      return {
        rx: 0.092 * thickness * t * 0.94,
        rz: 0.092 * thickness * t * 1.08,
        offsetZ: -flexorBelly * 0.024 + Math.sin(yN * Math.PI) * 0.010,
      };
    };
    const forearmGeo = new THREE.CapsuleGeometry(0.092 * thickness, faLen, 6, 14, 9);
    deform(forearmGeo, (fv) => {
      const yN = THREE.MathUtils.clamp((fv.y + faLen * 0.5) / Math.max(0.01, faLen), 0, 1);
      const prof = forearmProfile(yN);
      fv.x *= prof.rx / (0.092 * thickness);
      fv.z *= prof.rz / (0.092 * thickness);
      fv.z += prof.offsetZ;
    });
    const forearmBaseCol = new THREE.Color(furColor);
    const forearmDistalCol = strain.isAgouti
      ? forearmBaseCol.clone().lerp(new THREE.Color('#ded3c4'), 0.68)
      : forearmBaseCol.clone();
    let forearmMat = surfaceMat;
    if (strain.isAgouti && density > 0) {
      applyCuffVertexGradient(forearmGeo, faLen, -1, forearmBaseCol, forearmDistalCol);
      forearmMat = surfaceMat.clone();
      forearmMat.map = null;
      forearmMat.color.setHex(0xffffff);
      forearmMat.vertexColors = true;
      forearmMat.roughness = 0.88;
    }
    const forearmMesh = new THREE.Mesh(forearmGeo, forearmMat);
    forearmMesh.position.y = -faLen * 0.5;
    forearmMesh.castShadow = true;
    forearm.add(forearmMesh);
    upperArm.add(forearm);

    // Wrist joint — smoothly contoured, coat-to-skin feathered carpus cuff
    // aligned collinearly from the distal forearm right onto the dorsal manus.
    const wrist = new THREE.Group();
    wrist.name = `${side}-wrist`;
    wrist.position.set(0, -faLen - 0.018, 0.03);
    wrist.rotation.x = FORELIMB_NEUTRAL.wristX;
    const wristJointMat = strain.isAgouti && density > 0
      ? (() => {
        const m = surfaceMat.clone();
        m.map = null;
        m.color.copy(forearmDistalCol);
        m.roughness = 0.88;
        return m;
      })()
      : surfaceMat;
    const wristJoint = new THREE.Mesh(unitSphere10, wristJointMat);
    wristJoint.scale.set(0.044 * thickness * 0.94, 0.044 * thickness * 0.90, 0.044 * thickness * 0.96);
    wristJoint.castShadow = false;
    wrist.add(wristJoint);

    const wristCuffMat = skinMat.clone();
    const furColFore = strain.isAgouti ? forearmDistalCol.clone() : new THREE.Color(furColor);
    const dorsalColFore = computePawDorsalColor(strain, furColor);
    wristCuffMat.color.setHex(0xffffff);
    wristCuffMat.vertexColors = true;
    wristCuffMat.map = pawSkinMaps.dorsalAlbedo;
    wristCuffMat.roughness = 0.82;
    wristCuffMat.transmission = 0.0;
    wristCuffMat.clearcoat = 0.0;
    wristCuffMat.sheen = 0.54;
    wristCuffMat.sheenColor = furColFore.clone().lerp(new THREE.Color(0xffffff), 0.45);

    const wristCuffLen = 0.132;
    const wristCuffProfile = yN => {
      // Proximal (yN=1) hugs the slender distal forearm; distal (yN=0) flattens
      // smoothly right onto forepaw-root-bridge so there is zero ledge or step.
      const rx = (0.044 + (1.0 - yN) * 0.010) * thickness;
      const rz = (0.042 - (1.0 - yN) * 0.010) * thickness;
      return { rx, rz, offsetZ: 0 };
    };
    const wristCuffGeo = new THREE.CapsuleGeometry(0.044 * thickness, wristCuffLen, 6, 14, 9);
    deform(wristCuffGeo, (wv) => {
      const yN = THREE.MathUtils.clamp((wv.y + wristCuffLen * 0.5) / wristCuffLen, 0, 1);
      const prof = wristCuffProfile(yN);
      wv.x *= prof.rx / (0.044 * thickness);
      wv.z *= prof.rz / (0.044 * thickness);
    });
    applyCuffVertexGradient(wristCuffGeo, wristCuffLen, -1, furColFore, dorsalColFore);
    const wristCuff = new THREE.Mesh(wristCuffGeo, density <= 0 ? surfaceMat : wristCuffMat);
    wristCuff.position.set(sign * 0.019, -0.074, 0.028);
    wristCuff.rotation.x = -0.35;
    wristCuff.rotation.z = sign * 0.25;
    wristCuff.castShadow = false;
    wrist.add(wristCuff);
    forearm.add(wrist);

    // Handed forepaw — sits level at bottom of wrist with subtle natural toe-out yaw
    const paw = createPaw(skinMat, true, strain, furColor, side, density);
    paw.position.set(sign * 0.035, -0.13, 0.07);
    paw.scale.setScalar(0.96 * Math.sqrt(thickness));
    paw.rotation.x = FORELIMB_NEUTRAL.pawX;
    paw.rotation.y = sign * 0.14;
    wrist.add(paw);

    // Proximal-to-distal combed limb pelage sleeves hugging the exact muscle contours
    // from shoulder & pectoral fold down into a feathered carpal cuff.
    // Unit-sphere joint meshes carry `radius` in their scale, so compensating by
    // `1 / radius` on the child coat keeps exact world hair width, length, and taper.
    const coatUnitSphere = (mesh, radius, count, hairLength) => {
      const coat = generateFurLayer(v => {
        v.multiplyScalar(radius);
      }, Math.floor(count * density), furColor, hairLength, false, true);
      coat.scale.setScalar(1.0 / Math.max(radius, 1e-4));
      mesh.add(coat);
    };
    const coatCapsule = (mesh, radius, count, hairLength) => {
      const coat = generateFurLayer(v => {
        v.multiplyScalar(radius);
      }, Math.floor(count * density), furColor, hairLength, false, true);
      mesh.add(coat);
    };
    const seedOffset = sign > 0 ? 11 : 29;
    upperArmMesh.add(createLimbFurSleeve({
      profileFn: upperArmProfile,
      span: uaLen,
      count: Math.floor(2600 * density),
      furColor,
      pawSkinColor: strain.pawColor ?? '#e6b0a7',
      hairLength: 0.064,
      distalDirY: -1,
      coverCaps: true,
      seed: 0x31F00100 + seedOffset,
    }));
    // Agouti wild-type mice have distinctive creamy-ivory furry distal forearm "socks"
    // transitioning smoothly into translucent rosy pink manus digits.
    const forearmFurCol = strain.isAgouti
      ? `#${new THREE.Color(furColor).lerp(new THREE.Color('#dfd4c4'), 0.54).getHexString()}`
      : furColor;
    const wristFurCol = strain.isAgouti
      ? `#${new THREE.Color(furColor).lerp(new THREE.Color('#e8dfd3'), 0.72).getHexString()}`
      : furColor;
    forearmMesh.add(createLimbFurSleeve({
      profileFn: forearmProfile,
      span: faLen,
      count: Math.floor(3200 * density),
      furColor: forearmFurCol,
      pawSkinColor: strain.pawColor ?? '#e6b0a7',
      hairLength: 0.056,
      distalDirY: -1,
      seed: 0x31F00200 + seedOffset,
    }));
    wristCuff.add(createLimbFurSleeve({
      profileFn: wristCuffProfile,
      span: wristCuffLen,
      count: Math.floor(1100 * density),
      furColor: wristFurCol,
      pawSkinColor: strain.pawColor ?? '#e6b0a7',
      hairLength: 0.036,
      distalDirY: -1,
      featherDistal: true,
      seed: 0x31F00300 + seedOffset,
      isUndercoat: true,
    }));
    coatUnitSphere(shoulderJoint, 0.092 * thickness, 360, 0.064);
    coatCapsule(elbowBridge, 0.088 * thickness, 520, 0.056);
    coatUnitSphere(elbowJoint, 0.074 * thickness, 340, 0.050);
    coatUnitSphere(wristJoint, 0.044 * thickness, 240, 0.034);
    coatUnitSphere(shoulderMantle, 0.168, 1500, 0.068);
    coatUnitSphere(pectoralFold, 0.152 * thickness, 1600, 0.068);

    chain._upperArm = upperArm;
    chain._forearm = forearm;
    chain._wrist = wrist;
    chain._paw = paw;
    const shoulderToElbow = forearm.position.length();
    const elbowToWrist = wrist.position.length();
    const wristToPaw = paw.position.length();
    const pawToContact = paw._groundContact.position.length() * paw.scale.x;
    chain._segmentLengths = Object.freeze({
      humerus: shoulderToElbow,
      radiusUlna: elbowToWrist,
      carpus: wristToPaw,
      manus: pawToContact,
    });
    chain._maximumReach = shoulderToElbow + elbowToWrist
      + wristToPaw + pawToContact;
    return chain;
  }

  function createHindlimbChain(surfaceMat, skinMat, strain, density, furColor, side, legLengthScale = 1.0, legThicknessScale = 1.0) {
    const sign = side === 'L' ? 1 : -1;
    const chain = new THREE.Group();
    const hl = PROP.hindLimbLength * legLengthScale;
    const thickness = THREE.MathUtils.clamp(legThicknessScale, 0.65, 1.5);
    const seedOffset = sign > 0 ? 17 : 37;
    // Hip anchor — at widest haunch point
    chain.position.set(sign * 0.62 * PROP.haunchWidth / 1.04, -0.04, -PROP.bodyLength * 0.36);

    // Hip joint (internal blend mass)
    const hipJoint = new THREE.Mesh(unitSphere12, surfaceMat);
    hipJoint.scale.set(0.18 * 1.08, 0.18 * 0.88, 0.18 * 1.18);
    hipJoint.castShadow = false;
    chain.add(hipJoint);
    // Soft blend into lower back (wider for smoother pelvis-hip transition)
    const hipBlend = new THREE.Mesh(new THREE.CapsuleGeometry(0.13, 0.26, 10, 10), surfaceMat);
    hipBlend.position.set(0, 0.07, -0.03);
    hipBlend.rotation.x = 0.34;
    hipBlend.scale.set(1.14, 0.92, 1.28);
    hipBlend.castShadow = false;
    chain.add(hipBlend);
    // Inboard pelvis bridge to blend hip into torso and avoid detached look.
    const pelvisBridge = new THREE.Mesh(new THREE.CapsuleGeometry(0.11, 0.30, 10, 10), surfaceMat);
    pelvisBridge.position.set(-sign * 0.14, 0.08, -0.02);
    pelvisBridge.rotation.z = Math.PI / 2;
    pelvisBridge.rotation.x = 0.16;
    pelvisBridge.scale.set(1.0, 0.88, 1.15);
    pelvisBridge.castShadow = false;
    chain.add(pelvisBridge);
    const hipSkirt = new THREE.Mesh(unitSphere12, surfaceMat);
    hipSkirt.position.set(-sign * 0.10, -0.01, 0.02);
    hipSkirt.scale.set(0.13 * 1.20, 0.13 * 0.82, 0.13 * 1.08);
    hipSkirt.castShadow = false;
    chain.add(hipSkirt);
    // Extra local fur on hip blend to hide seam against back.
    const hipFurCount = Math.floor(5200 * density);
    if (hipFurCount > 0) {
      const hfGeo = new THREE.ConeGeometry(0.006, 0.09, 3);
      hfGeo.translate(0, 0.045, 0);
      softenFurBladeNormals(hfGeo, 0, 0.82, 0, 0.32);
      const hfMat = enhanceFurMaterial(
        new THREE.MeshStandardMaterial({ color: new THREE.Color(furColor), roughness: 0.86 }),
        furColor,
        true
      );
      const hfInst = new THREE.InstancedMesh(hfGeo, hfMat, hipFurCount);
      const hDummy = new THREE.Object3D();
      const hUp = new THREE.Vector3(0, 1, 0);
      const hNrm = new THREE.Vector3();
      for (let i = 0; i < hipFurCount; i++) {
        const theta = random() * Math.PI * 2;
        const y = (random() - 0.5) * 1.6;
        hNrm.set(Math.cos(theta) * 0.95, y * 0.48 - 0.12, Math.sin(theta) * 1.1).normalize();
        hDummy.position.set(hNrm.x * 0.16, hNrm.y * 0.18, hNrm.z * 0.17);
        hDummy.quaternion.setFromUnitVectors(hUp, hNrm);
        const s = 0.72 + random() * 0.55;
        hDummy.scale.set(s, s, s);
        hDummy.updateMatrix();
        hfInst.setMatrixAt(i, hDummy.matrix);
      }
      hipBlend.add(hfInst);
    }

    // Thigh (femur) — sculpted muscular haunch tucked smoothly into the lower flank
    const thigh = new THREE.Group();
    thigh.name = `${side}-thigh`;
    thigh.position.set(-sign * 0.035, -0.10, 0.02);
    chain.add(thigh);
    const thighMuscle = new THREE.Mesh(thighGeo, surfaceMat);
    thighMuscle.scale.set(0.76 * thickness, 0.68 * hl, 0.88 * thickness);
    thighMuscle.castShadow = false;
    thigh.add(thighMuscle);
    thighMuscle.add(generateFurLayer(deformThigh, Math.floor(8800 * density), furColor, 0.115, false));

    // Shank (crus / tibia-fibula) — muscular gastrocnemius calf belly tapering
    // smoothly down into a sleek furred Achilles/tarsal hock.
    const shank = new THREE.Group();
    shank.name = `${side}-shank`;
    shank.position.set(0.02 * sign, -0.32 * hl, 0.18);
    thigh.add(shank);

    const kneeJoint = new THREE.Mesh(unitSphere12, surfaceMat);
    kneeJoint.position.set(0, 0.045, 0.005);
    kneeJoint.scale.set(0.112 * thickness * 0.96, 0.112 * thickness * 1.04, 0.112 * thickness * 1.12);
    kneeJoint.castShadow = false;
    shank.add(kneeJoint);
    const kneeCoat = generateFurLayer(v => {
      v.multiplyScalar(0.110 * thickness);
    }, Math.floor(520 * density), furColor, 0.068, false, true);
    kneeCoat.scale.setScalar(1.0 / (0.112 * thickness));
    kneeJoint.add(kneeCoat);

    const shankLen = 0.46 * hl;
    const shankProfile = yN => {
      // Prominent proximal gastrocnemius calf belly tapering into sturdy furred Achilles
      const gastroc = Math.exp(-Math.pow((yN - 0.66) / 0.28, 2.0)) * 0.38;
      const t = 0.68 + yN * 0.44 + gastroc;
      return {
        rx: 0.092 * thickness * t * 0.90,
        rz: 0.092 * thickness * t * 1.12,
        offsetZ: -gastroc * 0.038,
      };
    };
    const shankGeo = new THREE.CapsuleGeometry(0.092 * thickness, shankLen, 6, 14, 9);
    deform(shankGeo, (sv) => {
      const yN = THREE.MathUtils.clamp((sv.y + shankLen * 0.5) / Math.max(0.01, shankLen), 0, 1);
      const prof = shankProfile(yN);
      sv.x *= prof.rx / (0.092 * thickness);
      sv.z *= prof.rz / (0.092 * thickness);
      sv.z += prof.offsetZ;
    });
    const shankMesh = new THREE.Mesh(shankGeo, surfaceMat);
    shankMesh.rotation.x = -0.16;
    shankMesh.position.set(0, -shankLen * 0.5, 0.09);
    shankMesh.castShadow = true;
    shank.add(shankMesh);
    shankMesh.add(createLimbFurSleeve({
      profileFn: shankProfile,
      span: shankLen,
      count: Math.floor(2400 * density),
      furColor,
      pawSkinColor: strain.pawColor ?? '#e6b0a7',
      hairLength: 0.054,
      distalDirY: -1,
      seed: 0x31B00100 + seedOffset,
    }));

    // Ankle / low furred calcaneal hock (tarsocrural joint descending smoothly
    // to a grounded heel right behind the horizontal semi-plantigrade pes).
    const ankle = new THREE.Group();
    ankle.name = `${side}-ankle`;
    ankle.position.set(0, -shankLen - 0.04, 0.18);
    shank.add(ankle);

    const ankleJoint = new THREE.Mesh(unitSphere10, surfaceMat);
    ankleJoint.scale.setScalar(0.056 * thickness);
    ankleJoint.castShadow = false;
    ankle.add(ankleJoint);
    const ankleCoat = generateFurLayer(v => {
      v.multiplyScalar(0.056 * thickness);
    }, Math.floor(480 * density), furColor, 0.044, false, true);
    ankleCoat.scale.setScalar(1.0 / (0.056 * thickness));
    ankleJoint.add(ankleCoat);

    // Furred distal crus / Achilles bridge descending from the lower shank down
    // to the low grounded calcaneal hock (replaces the exposed 45-deg bare stick).
    const crusLen = 0.168;
    const crusProfile = yN => {
      const t = 0.94 + yN * 0.28 + 0.12 * Math.sin(yN * Math.PI);
      return {
        rx: 0.054 * thickness * t * 0.92,
        rz: 0.054 * thickness * t * 1.06,
        offsetZ: -(1.0 - yN) * 0.008,
      };
    };
    const distalCrusGeo = new THREE.CapsuleGeometry(0.054 * thickness, crusLen, 6, 12, 9);
    deform(distalCrusGeo, (cv) => {
      const yN = THREE.MathUtils.clamp((cv.y + crusLen * 0.5) / crusLen, 0, 1);
      const prof = crusProfile(yN);
      cv.x *= prof.rx / (0.054 * thickness);
      cv.z *= prof.rz / (0.054 * thickness);
      cv.z += prof.offsetZ;
    });
    const distalCrus = new THREE.Mesh(distalCrusGeo, surfaceMat);
    distalCrus.name = `${side}-distal-crus-achilles`;
    distalCrus.position.set(sign * 0.018, -0.094, 0.028);
    distalCrus.rotation.x = -0.29;
    distalCrus.rotation.z = sign * 0.19;
    distalCrus.castShadow = true;
    ankle.add(distalCrus);
    distalCrus.add(createLimbFurSleeve({
      profileFn: crusProfile,
      span: crusLen,
      count: Math.floor(1250 * density),
      furColor,
      pawSkinColor: strain.pawColor ?? '#e6b0a7',
      hairLength: 0.040,
      distalDirY: -1,
      coverCaps: true,
      seed: 0x31B00200 + seedOffset,
    }));

    // Low, tucked, fully furred calcaneus (hock/heel) right behind the horizontal hindfoot
    const heel = new THREE.Mesh(new THREE.CapsuleGeometry(0.050 * thickness, 0.078, 8, 10), surfaceMat);
    heel.rotation.x = Math.PI / 2 - 0.18;
    heel.position.set(sign * 0.036, -0.192, 0.038);
    heel.scale.set(0.92, 1.0, 0.84);
    heel.castShadow = false;
    ankle.add(heel);
    heel.add(createLimbFurSleeve({
      profileFn: () => ({ rx: 0.048 * thickness, rz: 0.044 * thickness, offsetZ: 0 }),
      span: 0.072,
      count: Math.floor(880 * density),
      furColor,
      pawSkinColor: strain.pawColor ?? '#e6b0a7',
      hairLength: 0.036,
      distalDirY: 1,
      coverCaps: true,
      seed: 0x31B00300 + seedOffset,
      isUndercoat: true,
    }));

    // Sleek, nearly horizontal tarsometatarsal bridge running cleanly from the low
    // calcaneal hock forward onto the dorsal pes with seamless vertex-color & fur feathering.
    const metaMat = skinMat.clone();
    const furColObj = new THREE.Color(furColor);
    const dorsalColHind = computePawDorsalColor(strain, furColor);
    metaMat.color.setHex(0xffffff);
    metaMat.vertexColors = true;
    metaMat.map = pawSkinMaps.dorsalAlbedo;
    metaMat.normalMap = pawSkinMaps.dorsalNormal;
    metaMat.normalScale = new THREE.Vector2(0.18, 0.18);
    metaMat.roughness = 0.80;
    metaMat.transmission = 0.0;
    metaMat.clearcoat = 0.0;
    metaMat.sheen = 0.56;
    metaMat.sheenColor = furColObj.clone().lerp(new THREE.Color(0xffffff), 0.45);
    const metaLen = 0.21 * PROP.hindPawSize;
    const metaProfile = yN => {
      // Proximal heel (yN=0) -> distal metatarsus (yN=1): low dorsoventrally compressed arch
      return {
        rx: (0.046 + yN * 0.015) * thickness,
        rz: (0.038 - yN * 0.007) * thickness,
        offsetZ: 0,
      };
    };
    const metaGeo = new THREE.CapsuleGeometry(0.048 * thickness, metaLen, 6, 14, 9);
    deform(metaGeo, (mv) => {
      const yN = THREE.MathUtils.clamp((mv.y + metaLen * 0.5) / Math.max(0.01, metaLen), 0, 1);
      const prof = metaProfile(yN);
      mv.x *= prof.rx / (0.048 * thickness);
      mv.z *= prof.rz / (0.048 * thickness);
    });
    applyCuffVertexGradient(metaGeo, metaLen, 1, furColObj, dorsalColHind);
    const metaMesh = new THREE.Mesh(metaGeo, density <= 0 ? surfaceMat : metaMat);
    metaMesh.rotation.order = 'YXZ';
    metaMesh.rotation.x = Math.PI / 2 + 0.085;
    metaMesh.rotation.y = sign * 0.05;
    metaMesh.position.set(sign * 0.041, -0.206, 0.158);
    metaMesh.castShadow = true;
    ankle.add(metaMesh);
    // Feathered proximal-to-distal tarsal fur combed sleekly forward from the
    // calcaneal hock onto the dorsal foot (zero harsh speckles or bare stick seam).
    metaMesh.add(createLimbFurSleeve({
      profileFn: metaProfile,
      span: metaLen,
      count: Math.floor(1150 * density),
      furColor,
      pawSkinColor: strain.pawColor ?? '#e6b0a7',
      hairLength: 0.032,
      distalDirY: 1,
      featherDistal: true,
      seed: 0x31B00400 + seedOffset,
      isUndercoat: true,
    }));

    // Handed hindpaw — planted level on ground with subtle natural outward splay
    const paw = createPaw(skinMat, false, strain, furColor, side, density);
    paw.position.set(sign * 0.045, -0.20, 0.31);
    paw.rotation.x = 0.02;
    paw.rotation.y = sign * 0.18;
    paw.scale.setScalar(0.92 * Math.sqrt(thickness));
    ankle.add(paw);

    // Baseline crouched posture so underside and side views read organic.
    chain.rotation.x = -0.24;
    shank.rotation.x = 0.56;
    ankle.rotation.x = -0.34;

    chain._thigh = thigh;
    chain._shank = shank;
    chain._ankle = ankle;
    chain._paw = paw;
    return chain;
  }

  // ═══════════════════════════════════════════════════════════════
  // 8. ANATOMICAL VIBRISSAE + FUR
  // ═══════════════════════════════════════════════════════════════
  function createTaperedWhiskerGeometry(
    curve,
    tubularSegments = 14,
    rootRadius = 0.004,
    tipRadius = 0.0003,
    radialSegments = 5
  ) {
    const frames = curve.computeFrenetFrames(tubularSegments, false);
    const positions = [];
    const colors = [];
    const uvs = [];
    const indices = [];
    const point = new THREE.Vector3();
    const offset = new THREE.Vector3();

    for (let segment = 0; segment <= tubularSegments; segment++) {
      const t = segment / tubularSegments;
      curve.getPointAt(t, point);
      const radius = THREE.MathUtils.lerp(rootRadius, tipRadius, Math.pow(t, 0.72));
      const shade = THREE.MathUtils.lerp(0.68, 1.0, Math.pow(t, 0.55));
      for (let radial = 0; radial < radialSegments; radial++) {
        const angle = (radial / radialSegments) * Math.PI * 2;
        offset.copy(frames.normals[segment]).multiplyScalar(Math.cos(angle));
        offset.addScaledVector(frames.binormals[segment], Math.sin(angle));
        offset.multiplyScalar(radius);
        positions.push(point.x + offset.x, point.y + offset.y, point.z + offset.z);
        colors.push(shade, shade, shade);
        uvs.push(t, radial / radialSegments);
      }
    }

    for (let segment = 0; segment < tubularSegments; segment++) {
      for (let radial = 0; radial < radialSegments; radial++) {
        const nextRadial = (radial + 1) % radialSegments;
        const a = segment * radialSegments + radial;
        const b = segment * radialSegments + nextRadial;
        const c = (segment + 1) * radialSegments + radial;
        const d = (segment + 1) * radialSegments + nextRadial;
        indices.push(a, c, b, b, c, d);
      }
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geometry.setIndex(indices);
    geometry.computeVertexNormals();
    return geometry;
  }

  function createAnatomicalWhiskers(colorHex, isLeft, opacity = 0.52) {
    const group = new THREE.Group();
    const sign = isLeft ? 1 : -1;
    const { padL, padR } = getHeadFeatureAnchors();
    const pad = isLeft ? padL : padR;
    function follicle(x, y, z) {
      const target = new THREE.Vector3(sign * x, y, z).add(pad.position);
      const socket = findHeadSurfacePoint(target);
      // Bury each root along its own normal, allowing for the arc it
      // traces as the whole pad protracts and retracts about its pivot.
      const local = socket.position.sub(pad.position);
      const radius = Math.hypot(local.x, local.z);
      return local.addScaledVector(socket.normal, -(0.012 + 0.30 * radius));
    }
    const material = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity,
      depthWrite: false,
      side: THREE.DoubleSide,
      vertexColors: true,
    });
    // Five mystacial macrovibrissae rows (A-E) + subtle short rostral microvibrissae.
    // All tapered strands on a side merge into ONE BufferGeometry draw call.
    const rows = [
      { y: 0.086, z: -0.032, count: 4, minLength: 0.60, maxLength: 0.96, forward: 0.13, lift: 0.135, droop: -0.062 },
      { y: 0.046, z: -0.016, count: 5, minLength: 0.74, maxLength: 1.18, forward: 0.20, lift: 0.068, droop: -0.074 },
      { y: 0.004, z: 0.000, count: 5, minLength: 0.84, maxLength: 1.34, forward: 0.27, lift: -0.004, droop: -0.090 },
      { y: -0.042, z: 0.015, count: 5, minLength: 0.70, maxLength: 1.12, forward: 0.25, lift: -0.092, droop: -0.105 },
      { y: -0.086, z: 0.028, count: 4, minLength: 0.52, maxLength: 0.86, forward: 0.20, lift: -0.168, droop: -0.120 },
    ];
    const geometries = [];
    rows.forEach(row => {
      for (let i = 0; i < row.count; i++) {
        // i=0 is rostral (shorter, more forward), higher i is caudal (longer, wider sweep)
        const caudalFrac = i / (row.count - 1);
        const rostralFrac = 1.0 - caudalFrac;
        const length = THREE.MathUtils.lerp(row.minLength, row.maxLength, caudalFrac)
          * (0.90 + random() * 0.20);
        const rootJitter = random() - 0.5;
        const liftJitter = (random() - 0.5) * 0.29;
        const rootY = row.y + (rostralFrac - 0.5) * 0.018 + rootJitter * 0.026;
        const rootZ = row.z + (rostralFrac - 0.5) * 0.14 + (random() - 0.5) * 0.020;
        const forward = row.forward + 0.31 * rostralFrac + (random() - 0.5) * 0.14;
        const droop = row.droop * (0.75 + caudalFrac * 0.42)
          + (random() - 0.5) * 0.022;
        const start = follicle(-0.70 * rootZ - 0.32 * Math.abs(rootY), rootY, rootZ);
        // Short anterior strands probe ahead. Longer posterior strands
        // bow across the cheek, with a wider vertical fan at the extremes.
        const backSweep = length * (0.10 + caudalFrac * 0.78 + rootJitter * 0.18);
        const rise = row.lift * 2.35 + liftJitter;
        const spread = length * (0.98 - 0.32 * rostralFrac * rostralFrac);
        const curve = new THREE.CubicBezierCurve3(
          start,
          new THREE.Vector3(
            sign * spread * 0.30,
            rootY + rise * 0.21 - droop * 0.30,
            rootZ + forward * 0.44 - backSweep * 0.13
          ),
          new THREE.Vector3(
            sign * spread * 0.84,
            rootY + rise * 0.72 + droop * 0.18 + rootJitter * 0.055,
            rootZ + forward * 0.84 - backSweep * 0.53
          ),
          new THREE.Vector3(
            sign * spread,
            rootY + rise + droop,
            rootZ + forward - backSweep
          )
        );
        const rootRadius = 0.00115 + caudalFrac * 0.00062;
        geometries.push(createTaperedWhiskerGeometry(curve, 12, rootRadius, 0.00028, 5));
      }
    });
    // Short delicate rostral microvibrissae framing upper lip for tactile floor sensing
    for (let m = 0; m < 5; m++) {
      const mf = m / 4;
      const mLen = 0.095 + mf * 0.075 + random() * 0.025;
      const start = follicle(-0.10 + mf * 0.060, -0.040 - mf * 0.025, 0.090 - mf * 0.075);
      const curve = new THREE.CubicBezierCurve3(
        start,
        new THREE.Vector3(start.x + sign * mLen * 0.42, start.y - mLen * 0.18, start.z + mLen * 0.38),
        new THREE.Vector3(start.x + sign * mLen * 0.82, start.y - mLen * 0.38, start.z + mLen * 0.50),
        new THREE.Vector3(start.x + sign * mLen * 1.04, start.y - mLen * 0.56, start.z + mLen * 0.48)
      );
      geometries.push(createTaperedWhiskerGeometry(curve, 7, 0.0014, 0.00022, 4));
    }
    const mergedMesh = new THREE.Mesh(mergeIndexedGeometries(geometries), material);
    mergedMesh.name = 'mystacial-vibrissae-array';
    mergedMesh.castShadow = false;
    mergedMesh.frustumCulled = false;
    group.add(mergedMesh);
    return group;
  }

  function createSupraorbitalWhiskers(colorHex, isLeft, opacity = 0.44) {
    const group = new THREE.Group();
    const sign = isLeft ? 1 : -1;
    const material = new THREE.MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity,
      depthWrite: false,
      side: THREE.DoubleSide,
      vertexColors: true,
    });
    // Supraorbital brow (3), genal cheek (3), and submental chin (4) tactile vibrissae
    // merged into 1 single draw call per side.
    const specs = [
      // Supraorbital brow
      { root: [sign * 0.37, 0.31, 0.46], tip: [sign * 0.68, 0.59, 0.34], r: 0.0022 },
      { root: [sign * 0.39, 0.30, 0.40], tip: [sign * 0.75, 0.52, 0.20], r: 0.0020 },
      { root: [sign * 0.41, 0.27, 0.34], tip: [sign * 0.72, 0.42, 0.08], r: 0.0018 },
      // Genal cheek vibrissae
      { root: [sign * 0.46, 0.04, 0.26], tip: [sign * 0.86, 0.05, 0.02], r: 0.0021 },
      { root: [sign * 0.48, -0.03, 0.20], tip: [sign * 0.84, -0.06, -0.06], r: 0.0019 },
      { root: [sign * 0.47, -0.09, 0.14], tip: [sign * 0.78, -0.15, -0.10], r: 0.0017 },
      // Submental chin tactile whiskers
      { root: [sign * 0.06, -0.22, 0.72], tip: [sign * 0.20, -0.34, 0.80], r: 0.0013 },
      { root: [sign * 0.10, -0.24, 0.64], tip: [sign * 0.26, -0.37, 0.72], r: 0.0013 },
      { root: [sign * 0.14, -0.25, 0.55], tip: [sign * 0.32, -0.38, 0.60], r: 0.0012 },
      { root: [sign * 0.17, -0.26, 0.46], tip: [sign * 0.35, -0.39, 0.48], r: 0.0012 },
    ];
    const geometries = specs.map(s => {
      const p0 = new THREE.Vector3(...s.root);
      const p3 = new THREE.Vector3(...s.tip);
      const p1 = p0.clone().lerp(p3, 0.34).add(new THREE.Vector3(sign * 0.04, 0.04, 0.02));
      const p2 = p0.clone().lerp(p3, 0.72).add(new THREE.Vector3(sign * 0.03, 0.02, -0.01));
      return createTaperedWhiskerGeometry(new THREE.CubicBezierCurve3(p0, p1, p2, p3), 9, s.r, 0.00028, 4);
    });
    const mesh = new THREE.Mesh(mergeIndexedGeometries(geometries), material);
    mesh.name = 'supraorbital-vibrissae-array';
    mesh.castShadow = false;
    mesh.frustumCulled = false;
    group.add(mesh);
    return group;
  }

  function generateFurLayer(deformFn, count, colorHex, length, isHead, isUndercoat = false, clumpiness = 0.3) {
    if (count <= 0) return new THREE.Group();
    const baseFurColor = new THREE.Color(colorHex);
    const furHsl = {};
    baseFurColor.getHSL(furHsl);
    const isPaleCoat = furHsl.l > 0.65;
    const isDarkCoat = furHsl.l < 0.18;
    const clumpScale = THREE.MathUtils.clamp((clumpiness ?? 0.3) / 0.3, 0.0, 3.5);
    // Fuller, softly tapered pelage blades with smooth outward-aligned normals
    // eliminate sub-pixel triangular facets and give a plush velvety murine coat.
    const radius = isUndercoat
      ? (isPaleCoat ? 0.0042 : 0.0038)
      : (isPaleCoat ? 0.0031 : 0.0028);
    // Only the visible guard layer needs the extra bend segment. Undercoat
    // remains a single tapered segment with lightweight matte shading.
    const geo = new THREE.ConeGeometry(radius, length, 3, isUndercoat ? 1 : 2, true);
    geo.translate(0, length / 2, 0);
    geo.rotateX(Math.PI / 2);
    const vertices = geo.attributes.position;
    const colors = new Float32Array(vertices.count * 3);
    for (let i = 0; i < vertices.count; i++) {
      const progress = THREE.MathUtils.clamp(vertices.getZ(i) / length, 0, 1);
      // Softly ribbon-flatten blade and curve tip smoothly down toward skin (-Y in basis).
      vertices.setX(i, vertices.getX(i) * 1.18 + length * 0.04 * progress * progress);
      vertices.setY(i, vertices.getY(i) * 0.72 - length * (isUndercoat ? 0.045 : 0.085) * progress * progress);
      const shade = isPaleCoat
        ? (0.93 + progress * 0.09)
        : (isDarkCoat ? (0.90 + progress * 0.14) : (0.84 + progress * 0.20));
      colors.set([shade, shade, shade], i * 3);
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    // Soften 3-sided blade normals toward local +Y (= outward skin normal in basisMat)
    // so every strand shades seamlessly with the underlying sculpted body contour.
    softenFurBladeNormals(geo, 0, 0.96, 0, 0.20, 'z', length);
    const mat = isUndercoat
      ? new THREE.MeshStandardMaterial({
        vertexColors: true,
        color: 0xffffff,
        roughness: isPaleCoat ? 0.92 : 0.90,
      })
      : new THREE.MeshPhysicalMaterial({
        vertexColors: true,
        color: 0xffffff, roughness: isPaleCoat ? 0.84 : 0.80,
        clearcoat: 0.0,
        sheen: isPaleCoat ? 0.72 : 0.52,
        sheenColor: isDarkCoat
          ? new THREE.Color(0x3a3438)
          : (isPaleCoat ? new THREE.Color(0xfdfaf5) : new THREE.Color(colorHex)),
        sheenRoughness: isPaleCoat ? 0.66 : 0.58,
      });
    enhanceFurMaterial(mat, colorHex, isUndercoat);
    const inst = new THREE.InstancedMesh(geo, mat, count);
    inst.castShadow = false;
    // Skip shadow-map self-shadowing on micro hair blades across ALL coats;
    // the underlying sculpted body/head skin mesh carries clean macro shadows
    // without shadow-bias pinpoint speckles on dark or pale pelage.
    inst.receiveShadow = false;
    inst.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(count * 3), 3);
    const strandColor = new THREE.Color();
    const dummy = new THREE.Object3D();
    const pos = new THREE.Vector3(), normal = new THREE.Vector3();
    const source = new THREE.Vector3(), flowDir = new THREE.Vector3();
    const basisX = new THREE.Vector3(), basisY = new THREE.Vector3();
    const basisMat = new THREE.Matrix4();
    const backAxis = new THREE.Vector3(0, 0, -1);
    const sampleSurface = createDeformedSurfaceSampler(THREE, deformFn);
    const anchors = isHead ? getHeadFeatureAnchors() : null;
    const eyeRadius = PROP.eyeSize * 1.65;
    for (let i = 0; i < count; i++) {
      const u = random(), vv = random();
      const theta = u * 2 * Math.PI, phi = Math.acos(2 * vv - 1);
      source.set(Math.sin(phi) * Math.cos(theta), Math.sin(phi) * Math.sin(theta), Math.cos(phi));
      const preZ = source.z;
      const preY = source.y;
      sampleSurface(source, pos, normal);
      pos.addScaledVector(normal, isUndercoat ? 0.0018 : 0.0032);
      if (isHead) {
        // Face: continuous smooth caudal sweep from nasal bridge over forehead
        // and cheeks (smoothstep avoids any vertical combing seam down the cheek).
        const snoutFlow = THREE.MathUtils.smoothstep(preZ, 0.02, 0.58);
        flowDir.set(
          normal.x * THREE.MathUtils.lerp(0.28, 0.22, snoutFlow),
          THREE.MathUtils.lerp(normal.y * 0.16, -0.06, snoutFlow),
          THREE.MathUtils.lerp(-1.0, -0.82, snoutFlow)
        ).normalize();
      } else {
        // Body & neck: smooth region-blended caudal fur flow with subtle clumping.
        const clump = Math.sin(source.x * 19.0 + preZ * 15.0) * (0.08 * clumpScale);
        const tailW = 1.0 - THREE.MathUtils.smoothstep(preZ, -0.82, -0.55);
        const haunchW = (1.0 - THREE.MathUtils.smoothstep(preZ, -0.45, -0.10)) * (1.0 - tailW);
        const shoulderW = THREE.MathUtils.smoothstep(preZ, 0.25, 0.72);
        const dorsalW = THREE.MathUtils.smoothstep(preY, 0.08, 0.52);
        const ventralW = 1.0 - THREE.MathUtils.smoothstep(preY, -0.52, -0.08);
        const midX = THREE.MathUtils.lerp(0.45, 0.18, dorsalW) * (1.0 - ventralW) + 0.62 * ventralW;
        const midY = THREE.MathUtils.lerp(normal.y * 0.24 - 0.12, 0.04, dorsalW) * (1.0 - ventralW)
          + (normal.y * 0.40 - 0.16) * ventralW;
        const fx = normal.x * (
          midX * (1.0 - tailW - haunchW - shoulderW)
          + 0.15 * tailW + 0.52 * haunchW + 0.30 * shoulderW
        ) + clump * (1.0 - tailW - shoulderW * 0.7) * (1.0 - dorsalW * 0.5);
        const fy = midY * (1.0 - tailW - haunchW - shoulderW)
          + (-0.08) * tailW + (normal.y * 0.18 - 0.12) * haunchW + (normal.y * 0.14 - 0.10) * shoulderW;
        const fz = -0.94 * (1.0 - ventralW * 0.22);
        flowDir.set(fx, fy, fz).normalize();
      }
      if (isUndercoat) { flowDir.lerp(backAxis, 0.3).normalize(); }
      // Project combing onto the skin before adding lift. A radial sphere
      // normal buries strands at the shoulder and points them into the rump.
      flowDir.addScaledVector(normal, -flowDir.dot(normal));
      if (flowDir.lengthSq() < 1e-8) flowDir.set(1, 0, 0).addScaledVector(normal, -normal.x);
      flowDir.normalize().addScaledVector(normal, isUndercoat ? 0.20 : 0.09).normalize();
      // Right-handed orthonormal surface basis: +Z = hair flow, +Y = outward skin normal.
      basisY.copy(normal).addScaledVector(flowDir, -normal.dot(flowDir));
      if (basisY.lengthSq() < 1e-8) basisY.set(0, 1, 0).addScaledVector(flowDir, -flowDir.y);
      basisY.normalize();
      basisX.crossVectors(basisY, flowDir).normalize();
      basisMat.makeBasis(basisX, basisY, flowDir);
      dummy.position.copy(pos);
      dummy.quaternion.setFromRotationMatrix(basisMat);
      let scale = 0.70 + random() * 0.40;
      if (isHead) {
        // Continuous rostral fur-length gradient across cheek and muzzle (zero hard seam)
        scale *= 1.0 - THREE.MathUtils.smoothstep(preZ, -0.05, 0.88) * 0.56;
        // Periorbital & perinasal vellus zone: prevent fur cones from poking
        // through the glossy eyeballs or moist rhinarium pad.
        const eyeDist = Math.min(
          pos.distanceTo(anchors.eyeL.position),
          pos.distanceTo(anchors.eyeR.position)
        ) / eyeRadius;
        if (eyeDist < 1.18) {
          scale *= THREE.MathUtils.smoothstep(eyeDist, 0.80, 1.18);
        }
        const noseDist = pos.distanceTo(anchors.nose.position) / 0.13;
        if (noseDist < 1.15) {
          scale *= THREE.MathUtils.smoothstep(noseDist, 0.78, 1.15);
        }
        // Perioral bare cleft zone so fur cones never poke through the mouth or incisors.
        const mouthDist = pos.distanceTo(anchors.mouth.position) / 0.088;
        if (mouthDist < 1.15) {
          scale *= THREE.MathUtils.smoothstep(mouthDist, 0.62, 1.15);
        }
      } else if (preZ < -0.6) {
        scale *= 1.06;
      }
      if (isUndercoat) scale = Math.min(scale, 0.74 + random() * 0.20);
      else random(); // preserve identical RNG consumption cadence across layers
      const jitter = isUndercoat ? 0.055 : 0.032;
      dummy.rotateX((random() - 0.5) * jitter);
      dummy.rotateY((random() - 0.5) * jitter);
      dummy.scale.set(scale, scale, scale); dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
      // Subtle murine countershading: slightly softer/brighter ventral pelage
      const ventralLift = !isHead && preY < -0.25 ? (-preY - 0.25) * 0.08 : 0.0;
      const baseShade = isPaleCoat
        ? (isUndercoat ? 0.97 : 0.98)
        : (isDarkCoat ? (isUndercoat ? 0.96 : 0.98) : (isUndercoat ? 0.92 : 0.95));
      const shadeSpread = isPaleCoat ? 0.03 : (isDarkCoat ? 0.04 : (isUndercoat ? 0.06 : 0.07));
      const shade = baseShade + ventralLift + random() * shadeSpread;
      strandColor.setRGB(shade, shade, shade);
      inst.instanceColor.setXYZ(i, strandColor.r, strandColor.g, strandColor.b);
    }
    return inst;
  }

  // Fur detail-level multipliers
  const FUR_DETAIL = { High: 1.0, Med: 0.5, Low: 0.15, Off: 0.0 };

  function generateMultiLayerFur(deformFn, density, furColor, isHead, furOptions = {}) {
    const group = new THREE.Group();
    if (density <= 0) return group;
    const guardRatio = THREE.MathUtils.clamp(furOptions.furGuardRatio ?? 0.5, 0.0, 1.0);
    const lengthScale = THREE.MathUtils.clamp(furOptions.furLength ?? 1.0, 0.3, 2.5);
    const clumpiness = THREE.MathUtils.clamp(furOptions.furClumpiness ?? 0.3, 0.0, 1.0);
    const underCount = Math.floor((isHead ? 16000 : 38000) * density * (1.0 - guardRatio) * 2.0);
    const guardCount = Math.floor((isHead ? 9500 : 22000) * density * guardRatio * 2.0);
    if (underCount > 0) {
      group.add(
        generateFurLayer(
          deformFn,
          underCount,
          furColor,
          (isHead ? 0.033 : 0.052) * lengthScale,
          isHead,
          true,
          clumpiness
        )
      );
    }
    if (guardCount > 0) {
      group.add(
        generateFurLayer(
          deformFn,
          guardCount,
          furColor,
          (isHead ? 0.058 : 0.112) * lengthScale,
          isHead,
          false,
          clumpiness
        )
      );
    }
    return group;
  }

  /**
   * Generate volumetric anisotropic 3D Gaussian Splat pelage (inspired by Gaussian-Splat-Lite).
   * Packs undercoat cushion, sleek anisotropic guard hairs, and backlit silhouette vellus
   * wisps into ONE GPU-instanced draw call with Halton/Van-der-Corput blue-noise sampling
   * so continuous camera-distance LOD cuts stay spatially uniform with zero popping.
   */
  function generateGaussianSplatPelage(deformFn, density, furColor, isHead, furOptions = {}) {
    const group = new THREE.Group();
    group.name = isHead ? 'head-gaussian-pelage' : 'body-gaussian-pelage';
    if (density <= 0) return group;

    const guardRatio = THREE.MathUtils.clamp(furOptions.furGuardRatio ?? 0.5, 0.0, 1.0);
    const lengthScale = THREE.MathUtils.clamp(furOptions.furLength ?? 1.0, 0.3, 2.5);
    const clumpiness = THREE.MathUtils.clamp(furOptions.furClumpiness ?? 0.3, 0.0, 1.0);
    const clumpScale = THREE.MathUtils.clamp(clumpiness / 0.3, 0.0, 3.5);
    const enableSpineFlex = Boolean(furOptions.enableSpineFlex && !isHead);
    const stochastic = furOptions.stochastic !== false;
    const isAgoutiStrain = Boolean(furOptions.isAgouti);
    const countScale = Number(furOptions.splatCountScale) || 1.0;

    // 13x fewer triangles than bent cones while delivering far softer volumetric pelage
    const baseBudget = isHead ? 8200 : 18500;
    const effectiveDensity = Math.max(0.22, density * countScale);
    const coverageComp = THREE.MathUtils.clamp(1.0 / Math.sqrt(effectiveDensity), 1.0, 1.52);
    const targetCount = Math.max(120, Math.round(baseBudget * density * countScale));
    const rngSeed = ((isHead ? 0x6D81A3B5 : 0x4E29C71F) ^ Math.round(density * 997)) >>> 0;
    const rng = makeIsolatedRng(rngSeed);

    const baseCol = new THREE.Color(furColor);
    const hsl = {};
    baseCol.getHSL(hsl);
    const isPale = hsl.l > 0.65;
    const isDark = hsl.l < 0.18;
    const isAgouti = isAgoutiStrain || (hsl.s > 0.16 && hsl.l > 0.12 && hsl.l < 0.62);

    // HSL lightness here is linear. Relative pigment changes keep black
    // roots from clipping to zero and avoid silver flecks on dark guard hairs.
    const rootCol = isPale
      ? baseCol.clone().offsetHSL(0.008, 0.025, -0.055)
      : (isDark
        ? baseCol.clone().multiplyScalar(0.80)
        : baseCol.clone().offsetHSL(0.0, -0.015, -0.065));
    const tipCol = isAgouti
      ? baseCol.clone().offsetHSL(0.022, 0.10, 0.095)
      : (isDark
        ? baseCol.clone().multiplyScalar(1.48)
        : baseCol.clone().offsetHSL(0.006, -0.01, isPale ? 0.022 : 0.064));
    const agoutiDarkTip = isAgouti
      ? baseCol.clone().offsetHSL(-0.008, -0.02, -0.095)
      : tipCol;
    const ventralCol = isAgouti
      ? new THREE.Color(0xe0d4c2)
      : (isDark
        ? baseCol.clone().multiplyScalar(1.65)
        : baseCol.clone().offsetHSL(0.008, -0.04, isPale ? 0.015 : 0.11));

    const positions = new Float32Array(targetCount * 3);
    const axisU = new Float32Array(targetCount * 3);
    const axisV = new Float32Array(targetCount * 3);
    const scales = new Float32Array(targetCount * 3);
    const colors = new Float32Array(targetCount * 4);
    const meta = new Float32Array(targetCount * 4);

    const sampleSurface = createDeformedSurfaceSampler(THREE, deformFn);
    const anchors = isHead ? getHeadFeatureAnchors() : null;
    const eyeRadius = PROP.eyeSize * 1.35;
    const pos = new THREE.Vector3();
    const normal = new THREE.Vector3();
    const source = new THREE.Vector3();
    const flowDir = new THREE.Vector3();
    const orthoNormal = new THREE.Vector3();
    const backAxis = new THREE.Vector3(0, 0, -1);
    const colTmp = new THREE.Color();

    let kept = 0;
    const maxAttempts = Math.ceil(targetCount * 1.45);
    // Jitter the R2 sequence in proportion to sample spacing to soften visible rows.
    const jitter = 0.86 / Math.sqrt(targetCount);
    const R2_A1 = 0.7548776662466927;
    const R2_A2 = 0.5698402909980532;
    for (let attempt = 0; attempt < maxAttempts && kept < targetCount; attempt++) {
      const idx = attempt + 1;
      const u = (0.5 + idx * R2_A1 + (rng() - 0.5) * jitter) % 1.0;
      const vv = (0.5 + idx * R2_A2 + (rng() - 0.5) * jitter) % 1.0;
      const uSafe = u < 0 ? u + 1.0 : u;
      const vSafe = vv < 0 ? vv + 1.0 : vv;
      const theta = uSafe * Math.PI * 2;
      const phi = Math.acos(2 * vSafe - 1);
      source.set(
        Math.sin(phi) * Math.cos(theta),
        Math.sin(phi) * Math.sin(theta),
        Math.cos(phi)
      );
      const preZ = source.z;
      const preY = source.y;
      sampleSurface(source, pos, normal);

      // Head anatomical clearances: never obscure glossy eyes, wet rhinarium, or oral cleft
      let regionalLenMul = 1.0;
      if (isHead) {
        regionalLenMul = 1.0 - THREE.MathUtils.smoothstep(preZ, -0.05, 0.88) * 0.54;
        const eyeDist = Math.min(
          pos.distanceTo(anchors.eyeL.position),
          pos.distanceTo(anchors.eyeR.position)
        ) / eyeRadius;
        if (eyeDist < 0.92) continue;
        if (eyeDist < 1.24) {
          regionalLenMul *= THREE.MathUtils.smoothstep(eyeDist, 0.90, 1.24);
        }
        const noseDist = pos.distanceTo(anchors.nose.position) / 0.135;
        if (noseDist < 0.90) continue;
        if (noseDist < 1.22) {
          regionalLenMul *= THREE.MathUtils.smoothstep(noseDist, 0.88, 1.22);
        }
        const mouthDist = pos.distanceTo(anchors.mouth.position) / 0.095;
        if (mouthDist < 0.86) continue;
        if (mouthDist < 1.20) {
          regionalLenMul *= THREE.MathUtils.smoothstep(mouthDist, 0.82, 1.20);
        }
      } else if (preZ < -0.6) {
        regionalLenMul = 1.08;
      }
      if (regionalLenMul < 0.14) continue;

      // Classify splat layer: undercoat cushion vs directional guard hair vs backlit halo wisp
      const layerRoll = rng();
      const guardThresh = 0.50 - (guardRatio - 0.5) * 0.34;
      const isUndercoat = layerRoll < guardThresh;
      const isHaloWisp = !isUndercoat && layerRoll > 0.84;

      if (isHead) {
        const snoutFlow = THREE.MathUtils.smoothstep(preZ, 0.02, 0.58);
        flowDir.set(
          normal.x * THREE.MathUtils.lerp(0.28, 0.22, snoutFlow) + (rng() - 0.5) * 0.18,
          THREE.MathUtils.lerp(normal.y * 0.16, -0.06, snoutFlow) + (rng() - 0.5) * 0.18,
          THREE.MathUtils.lerp(-1.0, -0.82, snoutFlow)
        ).normalize();
      } else {
        const clump = Math.sin(source.x * 19.0 + preZ * 15.0) * (0.08 * clumpScale);
        const tailW = 1.0 - THREE.MathUtils.smoothstep(preZ, -0.82, -0.55);
        const haunchW = (1.0 - THREE.MathUtils.smoothstep(preZ, -0.45, -0.10)) * (1.0 - tailW);
        const shoulderW = THREE.MathUtils.smoothstep(preZ, 0.25, 0.72);
        const dorsalW = THREE.MathUtils.smoothstep(preY, 0.08, 0.52);
        const ventralW = 1.0 - THREE.MathUtils.smoothstep(preY, -0.52, -0.08);
        const midX = THREE.MathUtils.lerp(0.45, 0.18, dorsalW) * (1.0 - ventralW) + 0.62 * ventralW;
        const midY = THREE.MathUtils.lerp(normal.y * 0.24 - 0.12, 0.04, dorsalW) * (1.0 - ventralW)
          + (normal.y * 0.40 - 0.16) * ventralW;
        const fx = normal.x * (
          midX * (1.0 - tailW - haunchW - shoulderW)
          + 0.15 * tailW + 0.52 * haunchW + 0.30 * shoulderW
        ) + clump * (1.0 - tailW - shoulderW * 0.7) * (1.0 - dorsalW * 0.5);
        const fy = midY * (1.0 - tailW - haunchW - shoulderW)
          + (-0.08) * tailW + (normal.y * 0.18 - 0.12) * haunchW + (normal.y * 0.14 - 0.10) * shoulderW;
        const fz = -0.94 * (1.0 - ventralW * 0.22);
        flowDir.set(fx, fy, fz).normalize();
      }
      if (isUndercoat) flowDir.lerp(backAxis, 0.25).normalize();

      // Tangential combing projection + gentle natural lift from skin
      flowDir.addScaledVector(normal, -flowDir.dot(normal));
      if (flowDir.lengthSq() < 1e-8) {
        flowDir.set(1, 0, 0).addScaledVector(normal, -normal.x);
      }
      const lift = isUndercoat ? 0.18 : (isHaloWisp ? 0.24 : 0.11);
      flowDir.normalize().addScaledVector(normal, lift).normalize();

      orthoNormal.copy(normal).addScaledVector(flowDir, -normal.dot(flowDir));
      if (orthoNormal.lengthSq() < 1e-8) {
        orthoNormal.set(0, 1, 0).addScaledVector(flowDir, -flowDir.y);
      }
      orthoNormal.normalize();

      // Offset splat center closely along the dermal mesh so pelage hugs silhouette cleanly
      const headMul = isHead ? 0.58 : 1.0;
      const skinOffset = (isUndercoat ? 0.006 : (isHaloWisp ? 0.018 : 0.012))
        * headMul * regionalLenMul * (0.85 + rng() * 0.28);
      const lenJitter = (0.76 + rng() * 0.42) * regionalLenMul * headMul;

      let su, sv, sw, opacity, layerWeight;
      const lenComp = 1.0 + (coverageComp - 1.0) * 0.55;
      if (isUndercoat) {
        su = 0.052 * lenJitter * lenComp;
        sv = 0.017 * headMul * coverageComp * (0.82 + rng() * 0.30);
        sw = 0.026 * headMul * coverageComp * (0.84 + rng() * 0.30);
        opacity = isPale ? (0.86 + rng() * 0.12) : (0.82 + rng() * 0.14);
        layerWeight = 0.18;
      } else if (isHaloWisp) {
        su = 0.078 * lenJitter * lenComp;
        sv = 0.011 * headMul * coverageComp * (0.82 + rng() * 0.30);
        sw = 0.015 * headMul * coverageComp * (0.80 + rng() * 0.30);
        opacity = isPale ? (0.64 + rng() * 0.22) : (0.58 + rng() * 0.22);
        layerWeight = 1.0;
      } else {
        su = 0.074 * lenJitter * lenComp;
        sv = 0.010 * headMul * coverageComp * (0.82 + rng() * 0.30);
        sw = 0.015 * headMul * coverageComp * (0.82 + rng() * 0.30);
        opacity = isPale ? (0.80 + rng() * 0.16) : (0.76 + rng() * 0.18);
        layerWeight = 0.65;
      }

      // Finer tapered guard hairs break up the cushion of short underfur.
      if (!isUndercoat) {
        sw *= 0.54;
        sv *= 0.68;
      }
      if (isHead) {
        // Short, narrow facial guard hairs above a softer undercoat.
        const width = isUndercoat ? 0.70 : 0.48;
        sw *= width;
        sv *= width;
        opacity *= isUndercoat ? 0.55 : 0.78;
      }
      // Position center halfway along the emerging tuft
      pos.addScaledVector(normal, skinOffset);
      pos.addScaledVector(flowDir, su * 0.38);

      // Murine dorsal-to-ventral countershading (including creamy Agouti chin/throat) + wild-type agouti ticking
      const ventralFactor = isHead
        ? (isAgouti ? THREE.MathUtils.smoothstep(-preY, 0.12, 0.62) * (1.0 - THREE.MathUtils.smoothstep(preZ, 0.68, 0.92)) : 0.0)
        : THREE.MathUtils.smoothstep(-preY, 0.14, 0.68);
      const dorsalFactor = THREE.MathUtils.smoothstep(preY, 0.12, 0.75);
      colTmp.copy(baseCol);
      if (isAgouti) {
        // Soft natural espresso-umber dorsal saddle + fine multi-tonal agouti ticking
        if (dorsalFactor > 0.18) {
          colTmp.lerp(agoutiDarkTip, dorsalFactor * (isHead ? 0.12 : 0.18));
        }
        const tick = rng();
        if (tick < 0.22) colTmp.lerp(agoutiDarkTip, 0.22 + dorsalFactor * 0.14);
        else if (tick > 0.64) colTmp.lerp(tipCol, 0.30);
      } else if (isUndercoat) {
        colTmp.lerp(rootCol, 0.36);
      } else if (isHaloWisp) {
        colTmp.lerp(tipCol, 0.48);
      }
      if (ventralFactor > 0.01) {
        colTmp.lerp(ventralCol, ventralFactor * (isAgouti ? 0.68 : 0.35));
      }
      // Micro per-tuft organic melanin variance
      const shadeJitter = isPale
        ? (0.96 + rng() * 0.07)
        : (isDark ? (0.92 + rng() * 0.16) : (0.93 + rng() * 0.14));
      colTmp.multiplyScalar(shadeJitter);

      const o3 = kept * 3;
      const o4 = kept * 4;
      positions[o3] = pos.x;
      positions[o3 + 1] = pos.y;
      positions[o3 + 2] = pos.z;
      axisU[o3] = flowDir.x;
      axisU[o3 + 1] = flowDir.y;
      axisU[o3 + 2] = flowDir.z;
      axisV[o3] = orthoNormal.x;
      axisV[o3 + 1] = orthoNormal.y;
      axisV[o3 + 2] = orthoNormal.z;
      scales[o3] = su;
      scales[o3 + 1] = sv;
      scales[o3 + 2] = sw;
      colors[o4] = colTmp.r;
      colors[o4 + 1] = colTmp.g;
      colors[o4 + 2] = colTmp.b;
      colors[o4 + 3] = opacity;
      meta[o4] = 0.0; // finalized monotonically below
      meta[o4 + 1] = isUndercoat ? 0.88 : 0.62;
      meta[o4 + 2] = rng();
      meta[o4 + 3] = layerWeight;
      kept++;
    }

    if (kept <= 0) return group;
    const denom = Math.max(1, kept - 1);
    for (let i = 0; i < kept; i++) {
      meta[i * 4] = i / denom;
    }

    const slice3 = a => (kept === targetCount ? a : a.subarray(0, kept * 3));
    const slice4 = a => (kept === targetCount ? a : a.subarray(0, kept * 4));
    const splatMesh = createGaussianSplatMesh(
      THREE,
      {
        count: kept,
        positions: slice3(positions),
        axisU: slice3(axisU),
        axisV: slice3(axisV),
        scales: slice3(scales),
        colors: slice4(colors),
        meta: slice4(meta),
      },
      {
        name: isHead ? 'head-gaussian-pelage-splats' : 'body-gaussian-pelage-splats',
        modifier: 'pelage',
        stochastic,
        enableSpineFlex,
        spineHalfLen: PROP.bodyLength,
        sigmaRadius: 2.15,
        maxSplatPx: 46.0,
        minSplatPx: 0.45,
        furLengthScale: lengthScale,
        rootTint: isPale ? [0.95, 0.93, 0.91] : (isDark ? [0.84, 0.82, 0.84] : [0.86, 0.83, 0.80]),
        tipTint: isPale ? [1.04, 1.03, 1.01] : (isDark ? [1.14, 1.11, 1.12] : [1.12, 1.08, 1.03]),
        sheenStrength: isPale ? 0.064 : (isDark ? 0.072 : 0.082),
        anisotropyExp: isPale ? 26.0 : (isDark ? 36.0 : 32.0),
        aoRadius: 0.72,
        aoIntensity: 0.18,
        backlightSSS: isPale ? 0.78 : (isDark ? 0.36 : 0.56),
        minLodFraction: isHead ? 0.30 : 0.24,
      }
    );
    group.add(splatMesh);
    return group;
  }

  /**
   * Soft volumetric Gaussian vellus rim fuzz along the translucent murine ear helix.
   */
  function createGaussianEarRimHalo(furColor, skinColor, density, sideSign = 1) {
    if (density <= 0) return new THREE.Group();
    const count = Math.max(40, Math.round(240 * Math.max(0.4, density)));
    const rng = makeIsolatedRng(sideSign > 0 ? 0x92A4C115 : 0x92A4C116);
    const furHsl = {};
    new THREE.Color(furColor).getHSL(furHsl);
    const tint = furHsl.l < 0.2
      ? new THREE.Color(furColor).lerp(new THREE.Color(skinColor), 0.28)
      : new THREE.Color(skinColor).lerp(new THREE.Color(furColor), 0.48).offsetHSL(0, -0.02, 0.08);

    const positions = new Float32Array(count * 3);
    const axisU = new Float32Array(count * 3);
    const axisV = new Float32Array(count * 3);
    const scales = new Float32Array(count * 3);
    const colors = new Float32Array(count * 4);
    const meta = new Float32Array(count * 4);
    const dir = new THREE.Vector3();
    const nrm = new THREE.Vector3();

    for (let i = 0; i < count; i++) {
      const t = radicalInverseBase2(i + 1);
      const angle = -Math.PI * 0.18 + t * Math.PI * 1.36;
      const pt = shapePinnaPoint(Math.cos(angle) * 0.985, Math.sin(angle) * 0.985, 1.0, -0.004, sideSign);
      dir.set(Math.cos(angle) * 0.86, Math.sin(angle) * 0.86, -0.16 + (rng() - 0.5) * 0.16).normalize();
      nrm.set(0, 0, 1).addScaledVector(dir, -dir.z).normalize();
      const o3 = i * 3;
      const o4 = i * 4;
      positions[o3] = pt.x + dir.x * 0.012;
      positions[o3 + 1] = pt.y + dir.y * 0.012;
      positions[o3 + 2] = pt.z + dir.z * 0.012;
      axisU[o3] = dir.x; axisU[o3 + 1] = dir.y; axisU[o3 + 2] = dir.z;
      axisV[o3] = nrm.x; axisV[o3 + 1] = nrm.y; axisV[o3 + 2] = nrm.z;
      const s = 0.72 + rng() * 0.50;
      scales[o3] = 0.024 * s;
      scales[o3 + 1] = 0.009 * s;
      scales[o3 + 2] = 0.010 * s;
      colors[o4] = tint.r; colors[o4 + 1] = tint.g; colors[o4 + 2] = tint.b;
      colors[o4 + 3] = 0.58;
      meta[o4] = count > 1 ? i / (count - 1) : 0;
      meta[o4 + 1] = 0.8;
      meta[o4 + 2] = rng();
      meta[o4 + 3] = 1.0;
    }

    return createGaussianSplatMesh(
      THREE,
      { count, positions, axisU, axisV, scales, colors, meta },
      {
        name: 'auricular-gaussian-rim-vellus',
        modifier: 'pelage',
        stochastic: true,
        sigmaRadius: 2.4,
        maxSplatPx: 26.0,
        backlightSSS: 0.95,
        sheenStrength: 0.06,
        minLodFraction: 0.35,
      }
    );
  }

  /**
   * Volumetric Gaussian sacral fur collar feathering organically onto the emerging tail root.
   */
  function createGaussianTailRootPlume(furColor, density) {
    if (density <= 0) return new THREE.Group();
    const count = Math.max(60, Math.round(460 * density));
    const rng = makeIsolatedRng(0x8E31F44A);
    const col = new THREE.Color(furColor);
    const positions = new Float32Array(count * 3);
    const axisU = new Float32Array(count * 3);
    const axisV = new Float32Array(count * 3);
    const scales = new Float32Array(count * 3);
    const colors = new Float32Array(count * 4);
    const meta = new Float32Array(count * 4);
    const dir = new THREE.Vector3();
    const nrm = new THREE.Vector3();

    for (let i = 0; i < count; i++) {
      const frac = Math.pow(radicalInverseBase2(i + 1), 1.32);
      const ang = ((i * 0.6180339887498949) % 1.0) * Math.PI * 2;
      const baseRad = THREE.MathUtils.lerp(0.146, 0.100, frac) * (0.98 + rng() * 0.06);
      const x = Math.cos(ang) * baseRad * THREE.MathUtils.lerp(1.05, 1.0, frac);
      const y = Math.sin(ang) * baseRad * THREE.MathUtils.lerp(0.95, 1.0, frac);
      const z = -0.10 + frac * 0.82;
      const flare = THREE.MathUtils.lerp(0.24, 0.10, frac);
      dir.set(Math.cos(ang) * flare, Math.sin(ang) * flare, 0.96).normalize();
      nrm.set(Math.cos(ang), Math.sin(ang), 0).addScaledVector(dir, -dir.x * Math.cos(ang) - dir.y * Math.sin(ang)).normalize();
      const o3 = i * 3;
      const o4 = i * 4;
      positions[o3] = x; positions[o3 + 1] = y; positions[o3 + 2] = z;
      axisU[o3] = dir.x; axisU[o3 + 1] = dir.y; axisU[o3 + 2] = dir.z;
      axisV[o3] = nrm.x; axisV[o3 + 1] = nrm.y; axisV[o3 + 2] = nrm.z;
      const taper = THREE.MathUtils.lerp(1.15, 0.42, frac);
      scales[o3] = 0.056 * taper * (0.85 + rng() * 0.30);
      scales[o3 + 1] = 0.015 * taper;
      scales[o3 + 2] = 0.020 * taper;
      const shade = 0.92 + rng() * 0.14;
      colors[o4] = col.r * shade; colors[o4 + 1] = col.g * shade; colors[o4 + 2] = col.b * shade;
      colors[o4 + 3] = THREE.MathUtils.lerp(0.84, 0.36, frac);
      meta[o4] = count > 1 ? i / (count - 1) : 0;
      meta[o4 + 1] = 0.72;
      meta[o4 + 2] = rng();
      meta[o4 + 3] = 0.55;
    }

    return createGaussianSplatMesh(
      THREE,
      { count, positions, axisU, axisV, scales, colors, meta },
      {
        name: 'sacral-tail-root-gaussian-plume',
        modifier: 'pelage',
        stochastic: true,
        sigmaRadius: 2.45,
        maxSplatPx: 34.0,
        minLodFraction: 0.32,
      }
    );
  }

  function createEarBaseFur(furColor, density, sideSign) {
    const count = Math.floor(840 * density);
    if (count <= 0) return new THREE.Group();
    const rng = makeIsolatedRng(sideSign > 0 ? 0x3B9E17A5 : 0x3B9E17A6);
    const geo = new THREE.ConeGeometry(0.0048, 0.086, 3);
    geo.translate(0, 0.043, 0);
    softenFurBladeNormals(geo, 0, 0.84, 0, 0.30);
    const mat = enhanceFurMaterial(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(furColor),
        roughness: 0.88,
      }),
      furColor,
      true
    );
    const inst = new THREE.InstancedMesh(geo, mat, count);
    const dummy = new THREE.Object3D();
    const up = new THREE.Vector3(0, 1, 0);
    const nrm = new THREE.Vector3();
    for (let i = 0; i < count; i++) {
      // Wrap smoothly around the entire narrow conchal stem (medial, anterior,
      // posterior, and lateral) so cranial pelage flows seamlessly onto the pinna base.
      const ang = rng() * Math.PI * 2;
      const frac = Math.pow(rng(), 0.78);
      const isBack = Math.sin(ang) < 0.25;
      const rad = THREE.MathUtils.lerp(0.25, 0.14, frac) * (0.86 + rng() * 0.26);
      const x = Math.cos(ang) * rad * 1.18;
      const z = Math.sin(ang) * rad * 0.80 - (isBack ? 0.052 : 0.010);
      const y = -0.10 + frac * (isBack ? 0.36 : 0.26) + (rng() - 0.5) * 0.04;
      dummy.position.set(x, y, z);
      nrm.set(
        Math.cos(ang) * 0.42 + sideSign * 0.06,
        0.56 + frac * 0.32,
        Math.sin(ang) * 0.38 - (isBack ? 0.18 : -0.12)
      ).normalize();
      dummy.quaternion.setFromUnitVectors(up, nrm);
      const s = (0.64 + rng() * 0.48) * (1.0 - frac * 0.26);
      dummy.scale.set(s, s, s);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    }
    return inst;
  }

  function createEarRimFuzz(furColor, skinColor, density, sideSign = 1) {
    if (density <= 0) return new THREE.Group();
    const count = Math.floor(280 * Math.max(0.35, density));
    if (count <= 0) return new THREE.Group();
    const rng = makeIsolatedRng(sideSign > 0 ? 0x61D42C11 : 0x61D42C12);
    const geo = new THREE.ConeGeometry(0.0022, 0.028, 3);
    geo.translate(0, 0.014, 0);
    const furHslRim = {};
    new THREE.Color(furColor).getHSL(furHslRim);
    const fuzzColor = furHslRim.l < 0.2
      ? new THREE.Color(furColor).lerp(new THREE.Color(skinColor), 0.24)
      : new THREE.Color(skinColor).lerp(new THREE.Color(furColor), 0.42).offsetHSL(0, -0.04, 0.10);
    const mat = new THREE.MeshBasicMaterial({
      color: fuzzColor,
      transparent: true,
      opacity: furHslRim.l < 0.2 ? 0.24 : 0.30,
      depthWrite: false,
    });
    const inst = new THREE.InstancedMesh(geo, mat, count);
    const dummy = new THREE.Object3D();
    const up = new THREE.Vector3(0, 1, 0);
    const dir = new THREE.Vector3();
    for (let i = 0; i < count; i++) {
      const t = i / count + (rng() - 0.5) * 0.008;
      const angle = -Math.PI * 0.16 + THREE.MathUtils.clamp(t, 0, 1) * Math.PI * 1.32;
      const pt = shapePinnaPoint(Math.cos(angle) * 0.99, Math.sin(angle) * 0.99, 1.0, -0.002, sideSign);
      dummy.position.copy(pt);
      dir.set(Math.cos(angle) * 0.85, Math.sin(angle) * 0.85, -0.18 + (rng() - 0.5) * 0.18).normalize();
      dummy.quaternion.setFromUnitVectors(up, dir);
      const s = 0.60 + rng() * 0.50;
      dummy.scale.set(s, s, s);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    }
    return inst;
  }

  function createEarBackFuzz(furColor, density, sideSign = 1) {
    const count = Math.floor(400 * Math.max(0.0, density));
    if (count <= 0) return new THREE.Group();
    const rng = makeIsolatedRng(sideSign > 0 ? 0x51A7C23D : 0x51A7C23E);
    const geo = new THREE.ConeGeometry(0.0031, 0.042, 3);
    geo.translate(0, 0.021, 0);
    softenFurBladeNormals(geo, 0, 0.84, 0, 0.30);
    const mat = enhanceFurMaterial(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(furColor),
        roughness: 0.90,
      }),
      furColor,
      true
    );
    const inst = new THREE.InstancedMesh(geo, mat, count);
    inst.name = 'posterior-pinna-vellus';
    const dummy = new THREE.Object3D();
    const up = new THREE.Vector3(0, 1, 0);
    const dir = new THREE.Vector3();
    for (let i = 0; i < count; i++) {
      // Bias short velvety posterior pelage more densely toward the lower/mid pinna.
      const r = Math.sqrt(rng()) * 0.90;
      const a = rng() * Math.PI * 2;
      const x = Math.cos(a) * r;
      const y = Math.sin(a) * r * 0.92 - 0.08 * (1.0 - r);
      const pt = shapePinnaPoint(x, y, 1.0, -0.018, sideSign);
      dummy.position.copy(pt);
      dir.set(x * 0.34, 0.74 + y * 0.22, -0.46).normalize();
      dummy.quaternion.setFromUnitVectors(up, dir);
      const upperThin = 1.0 - THREE.MathUtils.smoothstep(y, 0.10, 0.92) * 0.42;
      const s = (0.50 + rng() * 0.46) * upperThin;
      dummy.scale.set(s, s, s);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    }
    return inst;
  }

  function buildMouseEar({
    sideSign,
    eSize,
    strain,
    skinColor,
    furColor,
    density,
    outerMat,
    innerMat,
    asymmetryTilt,
    asymmetryYaw,
    heightOffset,
    useGaussianPelage = false,
  }) {
    const ear = new THREE.Group();
    ear.name = sideSign > 0 ? 'left-ear-root-pivot' : 'right-ear-root-pivot';
    const pinna = new THREE.Group();
    pinna.name = sideSign > 0 ? 'left-pinna' : 'right-pinna';
    pinna.position.set(sideSign * 0.012, 0.76, 0.0);
    ear.add(pinna);

    const outerHsl = {};
    new THREE.Color(furColor).getHSL(outerHsl);
    // Posterior pinna: velvety short pelage over thin translucent cartilage.
    // Rely on linear-HDR applySSSShader rather than glass transmission > 0 so ears
    // glow naturally in backlight without triggering a second full-scene render pass.
    const backMat = outerMat.clone();
    backMat.color = new THREE.Color(furColor).lerp(
      outerMat.color,
      outerHsl.l < 0.2 ? 0.14 : 0.74
    );
    if (outerHsl.l >= 0.2) {
      backMat.color.lerp(innerMat.color, 0.22);
    }
    backMat.map = null;
    backMat.normalMap = null;
    backMat.transmission = 0.0;
    backMat.roughness = outerHsl.l < 0.2 ? 0.95 : 0.80;
    backMat.envMapIntensity = outerHsl.l < 0.2 ? 0.12 : 0.32;
    backMat.clearcoat = 0.0;
    backMat.sheen = outerHsl.l < 0.2 ? 0.14 : 0.56;
    backMat.sheenColor = outerHsl.l < 0.2
      ? new THREE.Color(0x312a2d)
      : new THREE.Color(furColor).lerp(new THREE.Color(0xffffff), 0.18);
    backMat.sheenRoughness = outerHsl.l < 0.2 ? 0.86 : 0.62;
    if (annolidShaders?.applySSSShader) {
      annolidShaders.applySSSShader(backMat, {
        scatterColor: outerHsl.l < 0.2 ? [0.52, 0.24, 0.22] : [0.96, 0.44, 0.40],
        thickness: outerHsl.l < 0.2 ? 0.20 : 0.52,
        distortion: 0.28,
        wrap: 0.48,
        backlight: outerHsl.l < 0.2 ? 0.30 : 0.76,
      });
    }

    const pinnaShellGeo = sideSign > 0 ? earGeo : earGeoR;
    const pinnaInnerGeo = sideSign > 0 ? earInnerGeo : earInnerGeoR;
    const pinnaRimGeo = sideSign > 0 ? earRimGeo : earRimGeoR;

    // Group 0 (concave inner surface) carries innerMat directly; Group 1
    // (convex back + rounded rolled margin) carries backMat with zero gap.
    const outer = new THREE.Mesh(pinnaShellGeo, [innerMat, backMat]);
    outer.name = 'pinna-shell';
    outer.castShadow = true;
    outer.receiveShadow = true;
    pinna.add(outer);

    const rimMat = backMat.clone();
    rimMat.color = rimMat.color.clone().lerp(innerMat.color, outerHsl.l < 0.2 ? 0.28 : 0.48);
    rimMat.transmission = 0.0;
    rimMat.envMapIntensity = outerHsl.l < 0.2 ? 0.12 : 0.34;
    rimMat.roughness = Math.min(0.90, (outerMat.roughness ?? 0.56) + 0.18);
    rimMat.polygonOffset = true;
    rimMat.polygonOffsetFactor = -1;
    rimMat.polygonOffsetUnits = -1;
    const rim = new THREE.Mesh(pinnaRimGeo, rimMat);
    rim.name = 'open-auricular-rim';
    rim.castShadow = false;
    pinna.add(rim);

    const rimFuzz = useGaussianPelage
      ? createGaussianEarRimHalo(furColor, skinColor, density, sideSign)
      : createEarRimFuzz(furColor, skinColor, density, sideSign);
    rimFuzz.name = 'auricular-marginal-vellus';
    pinna.add(rimFuzz);

    const backFuzz = createEarBackFuzz(furColor, density, sideSign);
    pinna.add(backFuzz);

    // Subtle non-transmissive basal conchal blush over the unified pinna shell.
    const conchalBlushMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(innerMat.color).offsetHSL(0.0, 0.04, -0.05),
      roughness: 0.78,
      transparent: true,
      opacity: 0.16,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
    const inner = new THREE.Mesh(pinnaInnerGeo, conchalBlushMat);
    inner.name = 'concave-pinna-surface';
    inner.position.set(0, -0.10, 0.001);
    inner.castShadow = false;
    pinna.add(inner);

    // Compact buried pedicle seated entirely inside the temporal skull & base fur collar.
    const pedicle = new THREE.Mesh(unitSphere12, backMat);
    pedicle.name = 'buried-pinna-pedicle';
    pedicle.position.set(sideSign * 0.008, -0.03, -0.045);
    pedicle.scale.set(0.15 * 0.68, 0.15 * 0.44, 0.15 * 0.46);
    pedicle.castShadow = false;
    ear.add(pedicle);

    // Matte recessed cartilage fold — eliminates glossy clay bump inside the conchal bowl.
    const foldMat = innerMat.clone();
    foldMat.color = foldMat.color.clone().offsetHSL(0.0, 0.010, -0.065);
    foldMat.transmission = 0.0;
    foldMat.roughness = 0.88;
    foldMat.clearcoat = 0.0;
    foldMat.envMapIntensity = 0.16;
    // Concha, tragus, and auditory meatus shadow sit deeply inside the mirrored
    // basal funnel so they read as organic cartilage contours.
    const cupDepthAt = (px, py) => shapePinnaPoint(px, py - 0.76, 1.0, 0.002, sideSign).z;
    const concha = new THREE.Mesh(unitSphere12, foldMat);
    concha.name = 'basal-conchal-fold';
    concha.position.set(sideSign * 0.015, 0.26, cupDepthAt(sideSign * 0.015, 0.26) - 0.010);
    concha.scale.set(0.12 * 0.44, 0.12 * 0.28, 0.12 * 0.045);
    concha.rotation.z = sideSign * 0.08;
    concha.castShadow = false;
    ear.add(concha);

    const tragus = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.016, 0.060, 8, 10),
      foldMat
    );
    tragus.name = 'auricular-tragus-fold';
    tragus.position.set(-sideSign * 0.056, 0.23, cupDepthAt(-sideSign * 0.056, 0.23) + 0.005);
    tragus.rotation.z = sideSign * 0.38;
    tragus.scale.set(0.86, 0.84, 0.34);
    tragus.castShadow = false;
    ear.add(tragus);

    const antitragus = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.015, 0.054, 8, 10),
      foldMat
    );
    antitragus.name = 'auricular-antitragus-fold';
    antitragus.position.set(sideSign * 0.058, 0.21, cupDepthAt(sideSign * 0.058, 0.21) + 0.004);
    antitragus.rotation.z = -sideSign * 0.32;
    antitragus.scale.set(0.84, 0.80, 0.32);
    antitragus.castShadow = false;
    ear.add(antitragus);

    const canalMat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(innerMat.color).multiplyScalar(0.14),
      roughness: 0.96,
      transparent: true,
      opacity: 0.78,
      depthWrite: false,
    });
    const canal = new THREE.Mesh(unitSphere12, canalMat);
    canal.name = 'ear-canal-shadow';
    canal.position.set(-sideSign * 0.008, 0.22, cupDepthAt(-sideSign * 0.008, 0.22) + 0.003);
    canal.scale.set(0.056 * 0.82, 0.056 * 0.56, 0.056 * 0.14);
    ear.add(canal);

    const baseFur = createEarBaseFur(furColor, density, sideSign);
    baseFur.name = 'pinna-root-fur-collar';
    baseFur.position.set(0, -0.02, -0.012);
    ear.add(baseFur);

    const strainScale = strain.earScaleMul ?? 1.0;
    const s = eSize * 0.76 * strainScale;
    // Pinnae seat on the posterolateral temporal skull behind the eyes, cupping
    // gently anterolaterally while sweeping organically back along the head contour.
    const openingYaw = 0.38 + (strain.earYaw ?? PROP.earYaw) * 0.29;
    const root = findHeadSurfacePoint({
      x: sideSign * 0.46,
      y: 0.35,
      z: PROP.earSetBack + 0.02,
    });
    ear.position.copy(root.position).addScaledVector(root.normal, -0.095);
    ear.position.y += heightOffset;
    ear.rotation.set(
      -0.14 + asymmetryTilt,
      sideSign * openingYaw + asymmetryYaw,
      sideSign * -0.40
    );
    ear.scale.set(s * 0.90, s * 1.00, s * 1.06);
    ear._pinna = pinna;
    ear._pedicle = pedicle;
    ear._canal = canal;
    return ear;
  }

  function createTailBaseFur(furColor, density) {
    const count = Math.floor(640 * Math.max(0.0, density));
    if (count <= 0) return new THREE.Group();
    const rng = makeIsolatedRng(0x2F84A91B);
    const geo = new THREE.ConeGeometry(0.0042, 0.095, 3);
    geo.translate(0, 0.0475, 0);
    softenFurBladeNormals(geo, 0, 0.84, 0, 0.30);
    const mat = enhanceFurMaterial(
      new THREE.MeshStandardMaterial({
        color: new THREE.Color(furColor),
        roughness: 0.86,
      }),
      furColor,
      false
    );
    const inst = new THREE.InstancedMesh(geo, mat, count);
    inst.name = 'sacral-tail-root-fur';
    const dummy = new THREE.Object3D();
    const up = new THREE.Vector3(0, 1, 0);
    const dir = new THREE.Vector3();
    for (let i = 0; i < count; i++) {
      // Exponential caudal falloff: plush sacral collar emerging right at the rump
      // feathering organically into sparse sleek hairs down the visible proximal shaft.
      const frac = Math.pow(rng(), 1.35);
      const ang = rng() * Math.PI * 2;
      const ovalX = THREE.MathUtils.lerp(1.05, 1.0, frac);
      const ovalY = THREE.MathUtils.lerp(0.95, 1.0, frac);
      // Match fuller emerging tailSurfaceRadiusAt(0.04..0.14) so sacral fur collar
      // blends seamlessly from rump pelage down the muscular proximal tail root.
      const baseRad = THREE.MathUtils.lerp(0.148, 0.102, frac) * (0.98 + rng() * 0.05);
      const x = Math.cos(ang) * baseRad * ovalX;
      const y = Math.sin(ang) * baseRad * ovalY;
      const z = -0.10 + frac * 0.84;
      dummy.position.set(x, y, z);
      // Sleek caudal lay hugging the emerging shaft (less flare distally).
      const flare = THREE.MathUtils.lerp(0.28, 0.12, frac);
      dir.set(Math.cos(ang) * flare, Math.sin(ang) * flare, 0.95 + rng() * 0.12).normalize();
      dummy.quaternion.setFromUnitVectors(up, dir);
      const scLen = (0.76 + rng() * 0.44) * THREE.MathUtils.lerp(1.18, 0.36, frac);
      const scWid = (0.80 + rng() * 0.32) * THREE.MathUtils.lerp(1.05, 0.56, frac);
      dummy.scale.set(scWid, scLen, scWid);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    }
    return inst;
  }


  /**
   * Ventral external anatomy & biological sexing landmarks seated flush on `deformBody`:
   *   - Female: 5 symmetric pairs (10) Mammary Papillae (3 thoracic + 2 inguinal),
   *             Anal Opening, Vaginal Opening cleft, compact Genital Papilla (short AGD).
   *   - Male:   0 mammary papillae, Anal Opening, bilateral Scrotal Bulges,
   *             prominent Genital Papilla / Prepuce (~1.7x longer AGD).
   */
  function createVentralAnatomy({ sex = 'female', strain = {}, fleshMat = null } = {}) {
    const group = new THREE.Group();
    group.name = 'ventral-external-anatomy';
    group.userData.annolidBodyPart = 'torso';
    const femaleGroup = new THREE.Group();
    femaleGroup.name = 'female-mammary-and-vulva';
    const maleGroup = new THREE.Group();
    maleGroup.name = 'male-prepuce-and-scrotum';
    group.add(femaleGroup, maleGroup);

    const baseSkin = new THREE.Color(strain.pawColor ?? strain.noseColor ?? '#dfb0a8');
    const mucosalMat = (fleshMat ? fleshMat.clone() : new THREE.MeshStandardMaterial()).setValues
      ? (() => {
        const m = fleshMat ? fleshMat.clone() : new THREE.MeshStandardMaterial();
        m.color.copy(baseSkin).lerp(new THREE.Color(0xd98c92), 0.36);
        m.roughness = 0.46;
        m.clearcoat = 0.24;
        m.clearcoatRoughness = 0.32;
        m.transmission = 0;
        return m;
      })()
      : new THREE.MeshStandardMaterial({ color: 0xd9969a, roughness: 0.46 });
    const areolaMat = mucosalMat.clone();
    areolaMat.color.copy(baseSkin).lerp(new THREE.Color(0xe6b5b2), 0.42);
    areolaMat.roughness = 0.58;
    areolaMat.clearcoat = 0.08;
    const scrotalMat = mucosalMat.clone();
    scrotalMat.color.copy(baseSkin).lerp(new THREE.Color(0xdfb8b0), 0.50);
    scrotalMat.roughness = 0.70;
    scrotalMat.clearcoat = 0.04;
    const apertureMat = new THREE.MeshStandardMaterial({ color: 0x3b181f, roughness: 0.88 });

    const sampleBelly = (sx, sz) => {
      const sy = -Math.sqrt(Math.max(0.04, 1.0 - sx * sx - sz * sz));
      const p = new THREE.Vector3(sx, sy, sz).normalize();
      deformBody(p);
      return p;
    };
    const addEllipsoid = (parent, name, pos, scaleVec, mat) => {
      const m = new THREE.Mesh(unitSphere12, mat);
      m.name = name;
      m.position.copy(pos);
      m.scale.copy(scaleVec);
      m.castShadow = false;
      m.userData.annolidBodyPart = 'torso';
      parent.add(m);
      return m;
    };

    // 1. Shared Anal Opening ventral to tail base
    const anusPos = sampleBelly(0.0, -0.74);
    anusPos.y += 0.006;
    addEllipsoid(group, 'ventral-anus-rim', anusPos, new THREE.Vector3(0.062, 0.024, 0.056), mucosalMat);
    addEllipsoid(
      group,
      'ventral-anus-aperture',
      anusPos.clone().add(new THREE.Vector3(0, -0.012, 0)),
      new THREE.Vector3(0.026, 0.016, 0.024),
      apertureMat
    );

    // 2. Female: 5 pairs (10) Mammary Papillae + Vaginal Opening cleft + short-AGD Genital Papilla
    const nippleRows = [
      { label: 'thoracic-1', sz: 0.42, sx: 0.34 },
      { label: 'thoracic-2', sz: 0.22, sx: 0.38 },
      { label: 'thoracic-3', sz: 0.02, sx: 0.37 },
      { label: 'inguinal-1', sz: -0.22, sx: 0.34 },
      { label: 'inguinal-2', sz: -0.42, sx: 0.27 },
    ];
    for (const row of nippleRows) {
      for (const sideSign of [1, -1]) {
        const stag = sideSign > 0 ? 'L' : 'R';
        const p = sampleBelly(sideSign * row.sx, row.sz);
        p.y += 0.014;
        addEllipsoid(
          femaleGroup,
          `mammary-areola-${row.label}-${stag}`,
          p,
          new THREE.Vector3(0.044, 0.014, 0.046),
          areolaMat
        );
        addEllipsoid(
          femaleGroup,
          `mammary-papilla-${row.label}-${stag}`,
          p.clone().add(new THREE.Vector3(0, -0.014, 0)),
          new THREE.Vector3(0.018, 0.020, 0.018),
          mucosalMat
        );
      }
    }
    const vagPos = sampleBelly(0.0, -0.64);
    vagPos.y += 0.006;
    addEllipsoid(femaleGroup, 'female-vaginal-opening', vagPos, new THREE.Vector3(0.054, 0.022, 0.068), mucosalMat);
    addEllipsoid(
      femaleGroup,
      'female-vaginal-cleft',
      vagPos.clone().add(new THREE.Vector3(0, -0.012, 0)),
      new THREE.Vector3(0.018, 0.015, 0.040),
      apertureMat
    );
    const fGpPos = sampleBelly(0.0, -0.54);
    fGpPos.y += 0.004;
    addEllipsoid(femaleGroup, 'female-genital-papilla', fGpPos, new THREE.Vector3(0.048, 0.040, 0.050), mucosalMat);

    // 3. Male: Prominent elongated-AGD Genital Papilla / Prepuce + bilateral Scrotal Bulges
    const mGpPos = sampleBelly(0.0, -0.42);
    mGpPos.y += 0.002;
    addEllipsoid(maleGroup, 'male-genital-papilla-prepuce', mGpPos, new THREE.Vector3(0.080, 0.068, 0.092), mucosalMat);
    addEllipsoid(
      maleGroup,
      'male-prepuce-tip',
      mGpPos.clone().add(new THREE.Vector3(0, -0.046, 0.014)),
      new THREE.Vector3(0.026, 0.018, 0.026),
      apertureMat
    );
    for (const sideSign of [1, -1]) {
      const stag = sideSign > 0 ? 'L' : 'R';
      const scPos = sampleBelly(sideSign * 0.18, -0.60);
      scPos.y += 0.010;
      addEllipsoid(
        maleGroup,
        `male-scrotal-bulge-${stag}`,
        scPos,
        new THREE.Vector3(0.155, 0.080, 0.195),
        scrotalMat
      );
    }

    let currentSex = 'female';
    const setSex = nextSex => {
      currentSex = String(nextSex || 'female').toLowerCase().startsWith('m') ? 'male' : 'female';
      femaleGroup.visible = currentSex === 'female';
      maleGroup.visible = currentSex === 'male';
      group.userData.sex = currentSex;
    };
    setSex(sex);

    return {
      group,
      femaleGroup,
      maleGroup,
      setSex,
      getSex: () => currentSex,
    };
  }

  // ═══════════════════════════════════════════════════════════════
  // Shared assets survive subject disposal and can be used by later spawns.
  // ═══════════════════════════════════════════════════════════════
  const sharedResources = new Set([
    bodyGeo, headGeo, neckGeo, cervicalCoreGeo, thighGeo, rhinariumGeo, facialDownGeo, noseFringeGeo,
    earGeo, earGeoR, earInnerGeo, earInnerGeoR, earRimGeo, earRimGeoR,
    unitSphere10, unitSphere12, unitSphere16,
    fleshMatBase, clawMat, eyeMat, corneaMat, padNormalMap,
    coatNormalMap, coatRoughnessMap,
    tailAlbedoMap, tailRoughnessMap, tailNormalMap,
    eyeIrisMap, albinoEyeIrisMap, lidRoughnessMap, lidDownMap, earNormalMap, earRoughnessMap, earAlbedoMap, noseAlbedoMap, noseNormalMap,
    noseRoughnessMap, labFloorAlbedoMap, labFloorRoughnessMap, labFloorNormalMap,
    pawSkinMaps.digitNormal, pawSkinMaps.dorsalAlbedo, pawSkinMaps.dorsalNormal,
    urineSpotTexture, shadowSmudgeTexture,
  ]);

  function disposeSubject(root) {
    const resources = new Set();
    const registerMaterial = material => {
      if (!material) return;
      resources.add(material);
      for (const value of Object.values(material)) {
        if (value?.isTexture) resources.add(value);
      }
    };
    const ownedMaterials = root?.userData?.ownedMaterials;
    if (Array.isArray(ownedMaterials)) {
      for (const material of ownedMaterials) registerMaterial(material);
    }
    root.traverse(node => {
      if (node.isInstancedMesh) node.dispose();
      if (node.geometry) resources.add(node.geometry);
      const materials = Array.isArray(node.material) ? node.material : [node.material];
      for (const material of materials) {
        registerMaterial(material);
      }
    });
    for (const resource of resources) {
      if (!sharedResources.has(resource)) resource.dispose();
    }
  }

  function disposeSharedResources() {
    for (const resource of sharedResources) {
      resource?.dispose?.();
    }
  }

  return {
    PROP,
    FORELIMB_NEUTRAL,
    tailAlbedoMap,
    tailRoughnessMap,
    tailNormalMap,
    eyeIrisMap,
    albinoEyeIrisMap,
    earNormalMap,
    earRoughnessMap,
    earAlbedoMap,
    noseAlbedoMap,
    noseNormalMap,
    noseRoughnessMap,
    labFloorAlbedoMap,
    labFloorRoughnessMap,
    labFloorNormalMap,
    getHomeCageBeddingMaps,
    get homeCageBeddingMaps() {
      return getHomeCageBeddingMaps();
    },
    urineSpotTexture,
    shadowSmudgeTexture,
    fleshMatBase,
    eyeMat,
    corneaMat,
    createCoatMaterial,
    enhanceFurMaterial,
    deform,
    deformBody,
    deformHead,
    findHeadSurfacePoint,
    getHeadFeatureAnchors,
    getCervicalMantleProfile,
    deformCervicalCore,
    bodyGeo,
    headGeo,
    neckGeo,
    cervicalCoreGeo,
    rebuildSharedAnatomyGeometries,
    createFacialDown,
    createEye,
    createRhinarium,
    createMouth,
    createForelimbChain,
    createHindlimbChain,
    createAnatomicalWhiskers,
    createSupraorbitalWhiskers,
    createTaperedWhiskerGeometry,
    createVentralAnatomy,
    FUR_DETAIL,
    generateMultiLayerFur,
    generateGaussianSplatPelage,
    createGaussianEarRimHalo,
    createGaussianTailRootPlume,
    buildMouseEar,
    createTailBaseFur,
    disposeSubject,
    disposeSharedResources,
  };
}
