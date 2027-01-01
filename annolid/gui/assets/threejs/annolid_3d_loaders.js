/**
 * Self-contained offline-first 3D geometry parsers and Three.js loaders for Annolid.
 *
 * Supports:
 * - Binary and ASCII STL (including Materialise/VisCAM per-facet RGB colors)
 * - Binary (little/big-endian) and ASCII PLY (point clouds & meshes, RGB, normals)
 * - Wavefront OBJ + MTL (named objects/groups, diffuse/opacity materials)
 * - Binary glTF 2.0 (.glb) static mesh fallback when CDN GLTFLoader is unavailable
 *
 * Works identically in browser ES modules and headless JavaScriptCore/Node tests.
 */

const PLY_TYPE_INFO = Object.freeze({
  char: { size: 1, read: (dv, off) => dv.getInt8(off) },
  int8: { size: 1, read: (dv, off) => dv.getInt8(off) },
  uchar: { size: 1, read: (dv, off) => dv.getUint8(off) },
  uint8: { size: 1, read: (dv, off) => dv.getUint8(off) },
  short: { size: 2, read: (dv, off, le) => dv.getInt16(off, le) },
  int16: { size: 2, read: (dv, off, le) => dv.getInt16(off, le) },
  ushort: { size: 2, read: (dv, off, le) => dv.getUint16(off, le) },
  uint16: { size: 2, read: (dv, off, le) => dv.getUint16(off, le) },
  int: { size: 4, read: (dv, off, le) => dv.getInt32(off, le) },
  int32: { size: 4, read: (dv, off, le) => dv.getInt32(off, le) },
  uint: { size: 4, read: (dv, off, le) => dv.getUint32(off, le) },
  uint32: { size: 4, read: (dv, off, le) => dv.getUint32(off, le) },
  float: { size: 4, read: (dv, off, le) => dv.getFloat32(off, le) },
  float32: { size: 4, read: (dv, off, le) => dv.getFloat32(off, le) },
  double: { size: 8, read: (dv, off, le) => dv.getFloat64(off, le) },
  float64: { size: 8, read: (dv, off, le) => dv.getFloat64(off, le) },
});

function toUint8Array(buffer) {
  if (buffer instanceof Uint8Array) return buffer;
  if (ArrayBuffer.isView(buffer)) {
    return new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  }
  return new Uint8Array(buffer);
}

function decodeAscii(bytes) {
  if (typeof TextDecoder === "function") {
    return new TextDecoder("utf-8").decode(bytes);
  }
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += String.fromCharCode(bytes[i]);
  }
  return out;
}

function computeFacetNormal(ax, ay, az, bx, by, bz, cx, cy, cz) {
  const ux = bx - ax;
  const uy = by - ay;
  const uz = bz - az;
  const vx = cx - ax;
  const vy = cy - ay;
  const vz = cz - az;
  const nx = uy * vz - uz * vy;
  const ny = uz * vx - ux * vz;
  const nz = ux * vy - uy * vx;
  const len = Math.hypot(nx, ny, nz);
  if (len > 1e-12) {
    return [nx / len, ny / len, nz / len];
  }
  return [0, 0, 1];
}

// ---------------------------------------------------------------------------
// STL parser (Binary + ASCII)
// ---------------------------------------------------------------------------

export function parseSTLBuffer(arrayBuffer) {
  const bytes = toUint8Array(arrayBuffer);
  if (bytes.byteLength === 0) {
    throw new Error("STL file is empty.");
  }

  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let isBinary = false;
  let declaredFaces = 0;
  if (bytes.byteLength >= 84) {
    declaredFaces = dv.getUint32(80, true);
    if (84 + declaredFaces * 50 === bytes.byteLength) {
      isBinary = true;
    }
  }

  if (isBinary) {
    const positions = new Float32Array(declaredFaces * 9);
    const normals = new Float32Array(declaredFaces * 9);

    // Check binary STL header for Materialise/VisCAM global COLOR=RGBA marker.
    let hasColors = false;
    let defaultR = 1;
    let defaultG = 1;
    let defaultB = 1;
    for (let i = 0; i <= 70; i++) {
      if (
        bytes[i] === 0x43 && // C
        bytes[i + 1] === 0x4f && // O
        bytes[i + 2] === 0x4c && // L
        bytes[i + 3] === 0x4f && // O
        bytes[i + 4] === 0x52 && // R
        bytes[i + 5] === 0x3d // =
      ) {
        hasColors = true;
        defaultR = bytes[i + 6] / 255;
        defaultG = bytes[i + 7] / 255;
        defaultB = bytes[i + 8] / 255;
        break;
      }
    }

    // Also inspect whether any facet carries a non-zero VisCAM/Materialise color bit.
    if (!hasColors) {
      for (let f = 0; f < declaredFaces; f++) {
        const attr = dv.getUint16(84 + f * 50 + 48, true);
        if ((attr & 0x8000) !== 0) {
          hasColors = true;
          break;
        }
      }
    }

    const colors = hasColors ? new Float32Array(declaredFaces * 9) : null;
    let outVerts = 0;

    for (let f = 0; f < declaredFaces; f++) {
      const base = 84 + f * 50;
      let nx = dv.getFloat32(base + 0, true);
      let ny = dv.getFloat32(base + 4, true);
      let nz = dv.getFloat32(base + 8, true);
      const ax = dv.getFloat32(base + 12, true);
      const ay = dv.getFloat32(base + 16, true);
      const az = dv.getFloat32(base + 20, true);
      const bx = dv.getFloat32(base + 24, true);
      const by = dv.getFloat32(base + 28, true);
      const bz = dv.getFloat32(base + 32, true);
      const cx = dv.getFloat32(base + 36, true);
      const cy = dv.getFloat32(base + 40, true);
      const cz = dv.getFloat32(base + 44, true);
      const attr = dv.getUint16(base + 48, true);

      if (
        !Number.isFinite(ax) || !Number.isFinite(ay) || !Number.isFinite(az) ||
        !Number.isFinite(bx) || !Number.isFinite(by) || !Number.isFinite(bz) ||
        !Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(cz)
      ) {
        continue;
      }

      const nLen = Math.hypot(nx, ny, nz);
      if (!Number.isFinite(nLen) || nLen < 1e-8) {
        [nx, ny, nz] = computeFacetNormal(ax, ay, az, bx, by, bz, cx, cy, cz);
      } else {
        nx /= nLen;
        ny /= nLen;
        nz /= nLen;
      }

      const dst = outVerts * 3;
      positions[dst + 0] = ax; positions[dst + 1] = ay; positions[dst + 2] = az;
      positions[dst + 3] = bx; positions[dst + 4] = by; positions[dst + 5] = bz;
      positions[dst + 6] = cx; positions[dst + 7] = cy; positions[dst + 8] = cz;

      normals[dst + 0] = nx; normals[dst + 1] = ny; normals[dst + 2] = nz;
      normals[dst + 3] = nx; normals[dst + 4] = ny; normals[dst + 5] = nz;
      normals[dst + 6] = nx; normals[dst + 7] = ny; normals[dst + 8] = nz;

      if (colors) {
        let r = defaultR;
        let g = defaultG;
        let b = defaultB;
        if ((attr & 0x8000) !== 0) {
          r = ((attr >> 10) & 0x1f) / 31;
          g = ((attr >> 5) & 0x1f) / 31;
          b = (attr & 0x1f) / 31;
        }
        colors[dst + 0] = r; colors[dst + 1] = g; colors[dst + 2] = b;
        colors[dst + 3] = r; colors[dst + 4] = g; colors[dst + 5] = b;
        colors[dst + 6] = r; colors[dst + 7] = g; colors[dst + 8] = b;
      }
      outVerts += 3;
    }

    return {
      positions: outVerts === declaredFaces * 3 ? positions : positions.subarray(0, outVerts * 3),
      normals: outVerts === declaredFaces * 3 ? normals : normals.subarray(0, outVerts * 3),
      colors: colors
        ? (outVerts === declaredFaces * 3 ? colors : colors.subarray(0, outVerts * 3))
        : null,
      hasColors: Boolean(colors),
    };
  }

  // Detect corrupt/truncated binary STL before attempting ASCII parse.
  let hasNul = false;
  const probeLen = Math.min(bytes.byteLength, 512);
  for (let i = 0; i < probeLen; i++) {
    if (bytes[i] === 0) {
      hasNul = true;
      break;
    }
  }
  const text = decodeAscii(bytes);
  if (hasNul || !/\bfacet\b/i.test(text)) {
    if (bytes.byteLength >= 84) {
      throw new Error(
        `Truncated or malformed binary STL (expected ${84 + declaredFaces * 50} bytes, got ${bytes.byteLength}).`
      );
    }
    throw new Error("Invalid STL payload: missing ASCII facets and too short for binary STL.");
  }

  const posList = [];
  const normList = [];
  const lines = text.split(/\r?\n/);
  let curNormal = [0, 0, 0];
  let facetVerts = [];

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line) continue;
    const lower = line.toLowerCase();
    if (lower.startsWith("facet normal")) {
      const parts = line.split(/\s+/);
      if (parts.length >= 5) {
        const nx = Number(parts[2]);
        const ny = Number(parts[3]);
        const nz = Number(parts[4]);
        curNormal =
          Number.isFinite(nx) && Number.isFinite(ny) && Number.isFinite(nz)
            ? [nx, ny, nz]
            : [0, 0, 0];
      } else {
        curNormal = [0, 0, 0];
      }
      facetVerts = [];
    } else if (lower.startsWith("vertex")) {
      const parts = line.split(/\s+/);
      if (parts.length >= 4) {
        const vx = Number(parts[1]);
        const vy = Number(parts[2]);
        const vz = Number(parts[3]);
        if (Number.isFinite(vx) && Number.isFinite(vy) && Number.isFinite(vz)) {
          facetVerts.push([vx, vy, vz]);
        }
      }
    } else if (lower.startsWith("endfacet")) {
      if (facetVerts.length >= 3) {
        const v0 = facetVerts[0];
        for (let k = 1; k < facetVerts.length - 1; k++) {
          const v1 = facetVerts[k];
          const v2 = facetVerts[k + 1];
          let [nx, ny, nz] = curNormal;
          const nLen = Math.hypot(nx, ny, nz);
          if (nLen < 1e-8) {
            [nx, ny, nz] = computeFacetNormal(
              v0[0], v0[1], v0[2],
              v1[0], v1[1], v1[2],
              v2[0], v2[1], v2[2]
            );
          } else {
            nx /= nLen;
            ny /= nLen;
            nz /= nLen;
          }
          posList.push(v0[0], v0[1], v0[2], v1[0], v1[1], v1[2], v2[0], v2[1], v2[2]);
          normList.push(nx, ny, nz, nx, ny, nz, nx, ny, nz);
        }
      }
      facetVerts = [];
    }
  }

  return {
    positions: new Float32Array(posList),
    normals: new Float32Array(normList),
    colors: null,
    hasColors: false,
  };
}

// ---------------------------------------------------------------------------
// PLY parser (ASCII + binary_little_endian + binary_big_endian)
// ---------------------------------------------------------------------------

export function parsePLYBuffer(arrayBuffer) {
  const bytes = toUint8Array(arrayBuffer);
  const scanLimit = Math.min(bytes.byteLength, 65536);
  let lineStart = 0;
  let bodyOffset = -1;
  const headerLines = [];

  for (let i = 0; i < scanLimit; i++) {
    if (bytes[i] === 0x0a) {
      let lineEnd = i;
      if (lineEnd > lineStart && bytes[lineEnd - 1] === 0x0d) {
        lineEnd -= 1;
      }
      const line = decodeAscii(bytes.subarray(lineStart, lineEnd)).trim();
      if (line === "end_header") {
        bodyOffset = i + 1;
        break;
      }
      if (line) headerLines.push(line);
      lineStart = i + 1;
    }
  }
  if (bodyOffset === -1 || !headerLines.length || headerLines[0].toLowerCase() !== "ply") {
    throw new Error("Invalid PLY header.");
  }

  let format = "";
  const elements = [];
  let currentElem = null;

  for (let i = 1; i < headerLines.length; i++) {
    const parts = headerLines[i].split(/\s+/);
    const kw = (parts[0] || "").toLowerCase();
    if (kw === "comment" || kw === "obj_info") continue;
    if (kw === "format" && parts.length >= 2) {
      format = parts[1].toLowerCase();
    } else if (kw === "element" && parts.length >= 3) {
      const elemCount = parseInt(parts[2], 10);
      if (!Number.isInteger(elemCount) || elemCount < 0) {
        throw new Error(`Invalid PLY element count: ${parts[2]}`);
      }
      currentElem = {
        name: parts[1].toLowerCase(),
        count: elemCount,
        properties: [],
      };
      elements.push(currentElem);
    } else if (kw === "property" && currentElem) {
      if (parts[1].toLowerCase() === "list" && parts.length >= 5) {
        currentElem.properties.push({
          isList: true,
          countType: parts[2].toLowerCase(),
          itemType: parts[3].toLowerCase(),
          name: parts[4].toLowerCase(),
        });
      } else if (parts.length >= 3) {
        currentElem.properties.push({
          isList: false,
          type: parts[1].toLowerCase(),
          name: parts[2].toLowerCase(),
        });
      }
    }
  }

  if (format !== "ascii" && format !== "binary_little_endian" && format !== "binary_big_endian") {
    throw new Error(`Unsupported PLY format: ${format}`);
  }

  let positions = new Float32Array(0);
  let normals = null;
  let colors = null;
  let indices = null;

  if (format === "ascii") {
    const bodyLines = decodeAscii(bytes.subarray(bodyOffset))
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter(Boolean);
    let cursor = 0;

    for (const elem of elements) {
      if (elem.name === "vertex") {
        const idxMap = {};
        elem.properties.forEach((p, idx) => {
          if (!p.isList) idxMap[p.name] = idx;
        });
        const ix = idxMap.x;
        const iy = idxMap.y;
        const iz = idxMap.z;
        const inx = idxMap.nx;
        const iny = idxMap.ny;
        const inz = idxMap.nz;
        const ir = idxMap.red !== undefined ? idxMap.red : idxMap.r;
        const ig = idxMap.green !== undefined ? idxMap.green : idxMap.g;
        const ib = idxMap.blue !== undefined ? idxMap.blue : idxMap.b;

        const hasNormals = inx !== undefined && iny !== undefined && inz !== undefined;
        const hasRgb = ir !== undefined && ig !== undefined && ib !== undefined;
        const avail = Math.min(elem.count, Math.max(0, bodyLines.length - cursor));
        positions = new Float32Array(avail * 3);
        if (hasNormals) normals = new Float32Array(avail * 3);
        if (hasRgb) colors = new Float32Array(avail * 3);

        let maxRgb = 0;
        for (let r = 0; r < avail; r++) {
          const toks = bodyLines[cursor + r].split(/\s+/);
          const dst = r * 3;
          positions[dst + 0] = ix !== undefined ? Number(toks[ix]) : 0;
          positions[dst + 1] = iy !== undefined ? Number(toks[iy]) : 0;
          positions[dst + 2] = iz !== undefined ? Number(toks[iz]) : 0;
          if (normals) {
            normals[dst + 0] = Number(toks[inx]) || 0;
            normals[dst + 1] = Number(toks[iny]) || 0;
            normals[dst + 2] = Number(toks[inz]) || 0;
          }
          if (colors) {
            const cr = Number(toks[ir]) || 0;
            const cg = Number(toks[ig]) || 0;
            const cb = Number(toks[ib]) || 0;
            colors[dst + 0] = cr;
            colors[dst + 1] = cg;
            colors[dst + 2] = cb;
            if (cr > maxRgb) maxRgb = cr;
            if (cg > maxRgb) maxRgb = cg;
            if (cb > maxRgb) maxRgb = cb;
          }
        }
        if (colors && maxRgb > 1.001) {
          for (let k = 0; k < colors.length; k++) {
            colors[k] = Math.max(0, Math.min(1, colors[k] / 255));
          }
        }
        cursor += avail;
      } else if (elem.name === "face") {
        const avail = Math.min(elem.count, Math.max(0, bodyLines.length - cursor));
        const vertexCount = positions ? Math.floor(positions.length / 3) : 0;
        const triIndices = [];
        for (let r = 0; r < avail; r++) {
          const toks = bodyLines[cursor + r].split(/\s+/);
          const nVert = parseInt(toks[0], 10) || 0;
          if (nVert >= 3 && toks.length >= 1 + nVert) {
            const i0 = parseInt(toks[1], 10);
            for (let k = 1; k < nVert - 1; k++) {
              const i1 = parseInt(toks[1 + k], 10);
              const i2 = parseInt(toks[2 + k], 10);
              if (
                Number.isInteger(i0) && Number.isInteger(i1) && Number.isInteger(i2) &&
                i0 >= 0 && i1 >= 0 && i2 >= 0 &&
                i0 < vertexCount && i1 < vertexCount && i2 < vertexCount
              ) {
                triIndices.push(i0, i1, i2);
              }
            }
          }
        }
        if (triIndices.length > 0) {
          indices = positions.length / 3 > 65535
            ? new Uint32Array(triIndices)
            : new Uint16Array(triIndices);
        }
        cursor += avail;
      } else {
        cursor += elem.count;
      }
    }
  } else {
    const le = format === "binary_little_endian";
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    let pos = bodyOffset;
    const total = bytes.byteLength;

    for (const elem of elements) {
      const hasList = elem.properties.some((p) => p.isList);
      if (!hasList) {
        let stride = 0;
        const propSpecs = {};
        for (const p of elem.properties) {
          const spec = PLY_TYPE_INFO[p.type];
          if (!spec) throw new Error(`Unsupported PLY property type: ${p.type}`);
          propSpecs[p.name] = { offset: stride, read: spec.read, type: p.type };
          stride += spec.size;
        }
        const needed = elem.count * stride;
        if (pos + needed > total) {
          throw new Error(`Truncated binary PLY element '${elem.name}'.`);
        }

        if (elem.name === "vertex" && elem.count > 0) {
          const px = propSpecs.x;
          const py = propSpecs.y;
          const pz = propSpecs.z;
          const pnx = propSpecs.nx;
          const pny = propSpecs.ny;
          const pnz = propSpecs.nz;
          const pr = propSpecs.red || propSpecs.r;
          const pg = propSpecs.green || propSpecs.g;
          const pb = propSpecs.blue || propSpecs.b;

          positions = new Float32Array(elem.count * 3);
          if (pnx && pny && pnz) normals = new Float32Array(elem.count * 3);
          if (pr && pg && pb) colors = new Float32Array(elem.count * 3);

          let maxRgb = 0;
          for (let i = 0; i < elem.count; i++) {
            const base = pos + i * stride;
            const dst = i * 3;
            positions[dst + 0] = px ? px.read(dv, base + px.offset, le) : 0;
            positions[dst + 1] = py ? py.read(dv, base + py.offset, le) : 0;
            positions[dst + 2] = pz ? pz.read(dv, base + pz.offset, le) : 0;
            if (normals) {
              normals[dst + 0] = pnx.read(dv, base + pnx.offset, le);
              normals[dst + 1] = pny.read(dv, base + pny.offset, le);
              normals[dst + 2] = pnz.read(dv, base + pnz.offset, le);
            }
            if (colors) {
              const cr = pr.read(dv, base + pr.offset, le);
              const cg = pg.read(dv, base + pg.offset, le);
              const cb = pb.read(dv, base + pb.offset, le);
              colors[dst + 0] = cr;
              colors[dst + 1] = cg;
              colors[dst + 2] = cb;
              if (cr > maxRgb) maxRgb = cr;
              if (cg > maxRgb) maxRgb = cg;
              if (cb > maxRgb) maxRgb = cb;
            }
          }
          if (colors && maxRgb > 1.001) {
            for (let k = 0; k < colors.length; k++) {
              colors[k] = Math.max(0, Math.min(1, colors[k] / 255));
            }
          }
        }
        pos += needed;
      } else {
        const triIndices = [];
        for (let i = 0; i < elem.count; i++) {
          for (const p of elem.properties) {
            if (p.isList) {
              const cSpec = PLY_TYPE_INFO[p.countType];
              const iSpec = PLY_TYPE_INFO[p.itemType];
              if (!cSpec || !iSpec) {
                throw new Error(`Unsupported PLY list type: ${p.countType}/${p.itemType}`);
              }
              if (pos + cSpec.size > total) {
                throw new Error(`Truncated binary PLY list length in '${elem.name}'.`);
              }
              const listLen = cSpec.read(dv, pos, le);
              pos += cSpec.size;
              if (!Number.isInteger(listLen) || listLen < 0) {
                throw new Error(`Invalid negative binary PLY list length (${listLen}) in '${elem.name}'.`);
              }
              if (pos + listLen * iSpec.size > total) {
                throw new Error(`Truncated binary PLY list payload in '${elem.name}'.`);
              }
              const isFaceIdx =
                elem.name === "face" &&
                (p.name === "vertex_indices" || p.name === "vertex_index");
              const vertexCount = positions ? Math.floor(positions.length / 3) : 0;
              if (isFaceIdx && listLen >= 3) {
                const i0 = iSpec.read(dv, pos, le);
                for (let k = 1; k < listLen - 1; k++) {
                  const i1 = iSpec.read(dv, pos + k * iSpec.size, le);
                  const i2 = iSpec.read(dv, pos + (k + 1) * iSpec.size, le);
                  if (
                    Number.isInteger(i0) && Number.isInteger(i1) && Number.isInteger(i2) &&
                    i0 >= 0 && i1 >= 0 && i2 >= 0 &&
                    i0 < vertexCount && i1 < vertexCount && i2 < vertexCount
                  ) {
                    triIndices.push(i0, i1, i2);
                  }
                }
              }
              pos += listLen * iSpec.size;
            } else {
              const sSpec = PLY_TYPE_INFO[p.type];
              if (!sSpec || pos + sSpec.size > total) {
                throw new Error(`Truncated binary PLY scalar in '${elem.name}'.`);
              }
              pos += sSpec.size;
            }
          }
        }
        if (elem.name === "face" && triIndices.length > 0) {
          indices = positions.length / 3 > 65535
            ? new Uint32Array(triIndices)
            : new Uint16Array(triIndices);
        }
      }
    }
  }

  return { positions, normals, colors, indices };
}

// ---------------------------------------------------------------------------
// Wavefront MTL & OBJ parsers
// ---------------------------------------------------------------------------

export function parseMTLText(text) {
  const materials = {};
  let current = null;
  const lines = String(text || "").split(/\r?\n/);

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const parts = line.split(/\s+/);
    const kw = parts[0].toLowerCase();
    if (kw === "newmtl" && parts.length >= 2) {
      const name = line.slice(parts[0].length).trim();
      current = {
        name,
        diffuse: [0.78, 0.8, 0.86],
        opacity: 1.0,
        roughness: 0.55,
      };
      materials[name] = current;
    } else if (current && kw === "kd" && parts.length >= 4) {
      const r = Number(parts[1]);
      const g = Number(parts[2]);
      const b = Number(parts[3]);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
        current.diffuse = [
          Math.max(0, Math.min(1, r)),
          Math.max(0, Math.min(1, g)),
          Math.max(0, Math.min(1, b)),
        ];
      }
    } else if (current && kw === "d" && parts.length >= 2) {
      const val = Number(parts[1]);
      if (Number.isFinite(val)) current.opacity = Math.max(0, Math.min(1, val));
    } else if (current && kw === "tr" && parts.length >= 2) {
      const val = Number(parts[1]);
      if (Number.isFinite(val)) current.opacity = Math.max(0, Math.min(1, 1.0 - val));
    } else if (current && kw === "ns" && parts.length >= 2) {
      const ns = Number(parts[1]);
      if (Number.isFinite(ns)) {
        current.roughness = Math.max(0.15, Math.min(0.95, 1.0 - Math.min(1, ns / 200) * 0.7));
      }
    }
  }
  return materials;
}

export function parseOBJText(text) {
  const verts = [];
  const norms = [];
  const uvs = [];
  const groups = [];
  let currentGroup = null;
  let currentObjectName = "";
  let currentMaterialName = "";

  const ensureGroup = (name, materialName) => {
    const keyName = name || currentObjectName || "mesh";
    if (
      currentGroup &&
      currentGroup.name === keyName &&
      currentGroup.materialName === materialName
    ) {
      return currentGroup;
    }
    currentGroup = {
      name: keyName,
      materialName,
      positions: [],
      normals: [],
      uvs: [],
    };
    groups.push(currentGroup);
    return currentGroup;
  };

  const resolveIndex = (raw, count) => {
    const idx = parseInt(raw, 10);
    if (!Number.isFinite(idx) || idx === 0) return -1;
    return idx > 0 ? idx - 1 : count + idx;
  };

  const lines = String(text || "").split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line.startsWith("#")) continue;
    const parts = line.split(/\s+/);
    const kw = parts[0];

    if (kw === "v" && parts.length >= 4) {
      verts.push(Number(parts[1]) || 0, Number(parts[2]) || 0, Number(parts[3]) || 0);
    } else if (kw === "vn" && parts.length >= 4) {
      norms.push(Number(parts[1]) || 0, Number(parts[2]) || 0, Number(parts[3]) || 0);
    } else if (kw === "vt" && parts.length >= 3) {
      uvs.push(Number(parts[1]) || 0, Number(parts[2]) || 0);
    } else if (kw === "o" || kw === "g") {
      const label = line.slice(kw.length).trim();
      if (label) currentObjectName = label;
      currentGroup = null;
    } else if (kw === "usemtl") {
      currentMaterialName = line.slice(kw.length).trim();
      currentGroup = null;
    } else if (kw === "f" && parts.length >= 4) {
      const grp = ensureGroup(currentObjectName, currentMaterialName);
      const vCount = verts.length / 3;
      const nCount = norms.length / 3;
      const tCount = uvs.length / 2;
      const faceCorners = [];
      for (let k = 1; k < parts.length; k++) {
        const segs = parts[k].split("/");
        const vi = resolveIndex(segs[0], vCount);
        if (vi < 0 || vi >= vCount) continue;
        const ti = segs.length > 1 && segs[1] ? resolveIndex(segs[1], tCount) : -1;
        const ni = segs.length > 2 && segs[2] ? resolveIndex(segs[2], nCount) : -1;
        faceCorners.push([vi, ti, ni]);
      }
      if (faceCorners.length < 3) continue;
      for (let k = 1; k < faceCorners.length - 1; k++) {
        const tri = [faceCorners[0], faceCorners[k], faceCorners[k + 1]];
        for (const [vi, ti, ni] of tri) {
          grp.positions.push(verts[vi * 3], verts[vi * 3 + 1], verts[vi * 3 + 2]);
          if (ni >= 0 && ni < nCount) {
            grp.normals.push(norms[ni * 3], norms[ni * 3 + 1], norms[ni * 3 + 2]);
          }
          if (ti >= 0 && ti < tCount) {
            grp.uvs.push(uvs[ti * 2], uvs[ti * 2 + 1]);
          }
        }
      }
    }
  }

  return groups
    .filter((g) => g.positions.length >= 9)
    .map((g) => ({
      name: g.name,
      materialName: g.materialName,
      positions: new Float32Array(g.positions),
      normals: g.normals.length === g.positions.length ? new Float32Array(g.normals) : null,
      uvs: g.uvs.length === (g.positions.length / 3) * 2 ? new Float32Array(g.uvs) : null,
    }));
}

// ---------------------------------------------------------------------------
// Offline Binary glTF 2.0 (.glb) static mesh fallback parser
// ---------------------------------------------------------------------------

const GLTF_COMP_SIZES = Object.freeze({
  5120: 1,
  5121: 1,
  5122: 2,
  5123: 2,
  5125: 4,
  5126: 4,
});

const GLTF_TYPE_COUNTS = Object.freeze({
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
  MAT4: 16,
});

function readGltfAccessor(gltf, binBytes, accessorIndex) {
  const acc = gltf.accessors && gltf.accessors[accessorIndex];
  if (!acc || acc.bufferView === undefined) return null;
  const view = gltf.bufferViews && gltf.bufferViews[acc.bufferView];
  if (!view) return null;
  const compSize = GLTF_COMP_SIZES[acc.componentType];
  const numComp = GLTF_TYPE_COUNTS[acc.type];
  if (!compSize || !numComp) return null;

  const count = Number(acc.count) || 0;
  const baseOffset = (Number(view.byteOffset) || 0) + (Number(acc.byteOffset) || 0);
  const stride = Number(view.byteStride) || compSize * numComp;
  const requiredEnd = count > 0 ? baseOffset + (count - 1) * stride + compSize * numComp : baseOffset;
  if (requiredEnd > binBytes.byteLength) {
    throw new Error("Truncated GLB accessor buffer.");
  }

  const dv = new DataView(binBytes.buffer, binBytes.byteOffset, binBytes.byteLength);
  const readVal = (off) => {
    switch (acc.componentType) {
      case 5120: return dv.getInt8(off);
      case 5121: return dv.getUint8(off);
      case 5122: return dv.getInt16(off, true);
      case 5123: return dv.getUint16(off, true);
      case 5125: return dv.getUint32(off, true);
      case 5126: return dv.getFloat32(off, true);
      default: return 0;
    }
  };

  if (acc.type === "SCALAR" && (acc.componentType === 5123 || acc.componentType === 5125 || acc.componentType === 5121)) {
    const out = acc.componentType === 5125 ? new Uint32Array(count) : new Uint16Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = readVal(baseOffset + i * stride);
    }
    return out;
  }

  const out = new Float32Array(count * numComp);
  const normScale =
    acc.normalized && acc.componentType === 5121
      ? 1 / 255
      : acc.normalized && acc.componentType === 5123
        ? 1 / 65535
        : 1;
  for (let i = 0; i < count; i++) {
    const rowOff = baseOffset + i * stride;
    const dst = i * numComp;
    for (let c = 0; c < numComp; c++) {
      out[dst + c] = readVal(rowOff + c * compSize) * normScale;
    }
  }
  return out;
}

export function parseGLBBuffer(arrayBuffer, THREE) {
  const bytes = toUint8Array(arrayBuffer);
  if (bytes.byteLength < 20) {
    throw new Error("GLB buffer is too short.");
  }
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== 0x46546c67) {
    throw new Error("Invalid GLB magic header.");
  }
  const version = dv.getUint32(4, true);
  if (version !== 2) {
    throw new Error(`Unsupported glTF version: ${version}`);
  }

  let offset = 12;
  let gltf = null;
  let binBytes = null;
  while (offset + 8 <= bytes.byteLength) {
    const chunkLen = dv.getUint32(offset, true);
    const chunkType = dv.getUint32(offset + 4, true);
    offset += 8;
    const chunkEnd = offset + chunkLen;
    if (chunkEnd > bytes.byteLength) {
      throw new Error("Truncated GLB chunk.");
    }
    if (chunkType === 0x4e4f534a) {
      gltf = JSON.parse(decodeAscii(bytes.subarray(offset, chunkEnd)));
    } else if (chunkType === 0x004e4942) {
      binBytes = bytes.subarray(offset, chunkEnd);
    }
    offset = chunkEnd;
  }
  if (!gltf || !binBytes) {
    throw new Error("GLB missing JSON or binary buffer chunk.");
  }

  const rootGroup = new THREE.Group();
  const buildNode = (nodeIdx, ancestors = new Set()) => {
    if (ancestors.has(nodeIdx)) return null;
    const nodeDef = gltf.nodes && gltf.nodes[nodeIdx];
    if (!nodeDef) return null;
    const nextAncestors = new Set(ancestors);
    nextAncestors.add(nodeIdx);
    const group = new THREE.Group();
    if (nodeDef.name) group.name = String(nodeDef.name);
    if (Array.isArray(nodeDef.matrix) && nodeDef.matrix.length === 16) {
      const m = new THREE.Matrix4().fromArray(nodeDef.matrix);
      m.decompose(group.position, group.quaternion, group.scale);
    } else {
      if (Array.isArray(nodeDef.translation) && nodeDef.translation.length === 3) {
        group.position.set(nodeDef.translation[0], nodeDef.translation[1], nodeDef.translation[2]);
      }
      if (Array.isArray(nodeDef.rotation) && nodeDef.rotation.length === 4) {
        group.quaternion.set(
          nodeDef.rotation[0],
          nodeDef.rotation[1],
          nodeDef.rotation[2],
          nodeDef.rotation[3]
        );
      }
      if (Array.isArray(nodeDef.scale) && nodeDef.scale.length === 3) {
        group.scale.set(nodeDef.scale[0], nodeDef.scale[1], nodeDef.scale[2]);
      }
    }

    if (nodeDef.mesh !== undefined && gltf.meshes && gltf.meshes[nodeDef.mesh]) {
      const meshDef = gltf.meshes[nodeDef.mesh];
      for (const prim of meshDef.primitives || []) {
        const attrs = prim.attributes || {};
        if (attrs.POSITION === undefined) continue;
        const pos = readGltfAccessor(gltf, binBytes, attrs.POSITION);
        if (!pos || pos.length < 3) continue;

        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
        if (attrs.NORMAL !== undefined) {
          const norm = readGltfAccessor(gltf, binBytes, attrs.NORMAL);
          if (norm) geo.setAttribute("normal", new THREE.BufferAttribute(norm, 3));
        }
        let hasColor = false;
        if (attrs.COLOR_0 !== undefined) {
          const colAcc = gltf.accessors[attrs.COLOR_0];
          const col = readGltfAccessor(gltf, binBytes, attrs.COLOR_0);
          if (col && colAcc) {
            const stride = GLTF_TYPE_COUNTS[colAcc.type] || 3;
            geo.setAttribute("color", new THREE.BufferAttribute(col, stride));
            hasColor = true;
          }
        }
        if (prim.indices !== undefined) {
          const idx = readGltfAccessor(gltf, binBytes, prim.indices);
          if (idx) geo.setIndex(new THREE.BufferAttribute(idx, 1));
        }

        const mode = prim.mode === undefined ? 4 : prim.mode;
        if (mode === 0) {
          const mat = new THREE.PointsMaterial({
            color: hasColor ? 0xffffff : 0x84d6bf,
            vertexColors: hasColor,
            size: 0.02,
            sizeAttenuation: true,
          });
          group.add(new THREE.Points(geo, mat));
        } else {
          if (!geo.getAttribute("normal")) geo.computeVertexNormals();
          const matDef = prim.material !== undefined && gltf.materials ? gltf.materials[prim.material] : null;
          const pbr = (matDef && matDef.pbrMetallicRoughness) || {};
          const bc = Array.isArray(pbr.baseColorFactor) ? pbr.baseColorFactor : [0.8, 0.84, 0.92, 1];
          const color = hasColor
            ? new THREE.Color(1, 1, 1)
            : new THREE.Color(bc[0], bc[1], bc[2]);
          const opacity = Number.isFinite(bc[3]) ? bc[3] : 1;
          const mat = new THREE.MeshStandardMaterial({
            color,
            vertexColors: hasColor,
            roughness: Number.isFinite(pbr.roughnessFactor) ? pbr.roughnessFactor : 0.6,
            metalness: Number.isFinite(pbr.metallicFactor) ? pbr.metallicFactor : 0.1,
            transparent: opacity < 0.999 || (matDef && matDef.alphaMode === "BLEND"),
            opacity,
            side: THREE.DoubleSide,
          });
          const mesh = new THREE.Mesh(geo, mat);
          if (meshDef.name) mesh.name = String(meshDef.name);
          group.add(mesh);
        }
      }
    }

    for (const childIdx of nodeDef.children || []) {
      const child = buildNode(childIdx, nextAncestors);
      if (child) group.add(child);
    }
    return group;
  };

  const sceneIdx = Number.isInteger(gltf.scene) ? gltf.scene : 0;
  const sceneDef = gltf.scenes && gltf.scenes[sceneIdx];
  const rootNodes = (sceneDef && sceneDef.nodes) || [];
  if (rootNodes.length > 0) {
    for (const idx of rootNodes) {
      const node = buildNode(idx);
      if (node) rootGroup.add(node);
    }
  } else if (Array.isArray(gltf.nodes)) {
    for (let i = 0; i < gltf.nodes.length; i++) {
      const node = buildNode(i);
      if (node) rootGroup.add(node);
    }
  }
  return rootGroup;
}

// ---------------------------------------------------------------------------
// Three.js-compatible Loader wrappers
// ---------------------------------------------------------------------------

export function createSTLLoaderClass(THREE) {
  return class LocalSTLLoader {
    parse(buffer) {
      const parsed = parseSTLBuffer(buffer);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(parsed.positions, 3));
      geo.setAttribute("normal", new THREE.BufferAttribute(parsed.normals, 3));
      if (parsed.colors) {
        geo.setAttribute("color", new THREE.BufferAttribute(parsed.colors, 3));
        geo.hasColors = true;
      }
      return geo;
    }

    load(url, onLoad, _onProgress, onError) {
      fetch(url, { cache: "no-store" })
        .then((resp) => {
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          return resp.arrayBuffer();
        })
        .then((buf) => onLoad(this.parse(buf)))
        .catch((err) => {
          if (typeof onError === "function") onError(err);
        });
    }
  };
}

export function createPLYLoaderClass(THREE) {
  return class LocalPLYLoader {
    parse(buffer) {
      const parsed = parsePLYBuffer(buffer);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(parsed.positions, 3));
      if (parsed.normals) {
        geo.setAttribute("normal", new THREE.BufferAttribute(parsed.normals, 3));
      }
      if (parsed.colors) {
        geo.setAttribute("color", new THREE.BufferAttribute(parsed.colors, 3));
      }
      if (parsed.indices) {
        geo.setIndex(new THREE.BufferAttribute(parsed.indices, 1));
      }
      return geo;
    }

    load(url, onLoad, _onProgress, onError) {
      fetch(url, { cache: "no-store" })
        .then((resp) => {
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          return resp.arrayBuffer();
        })
        .then((buf) => onLoad(this.parse(buf)))
        .catch((err) => {
          if (typeof onError === "function") onError(err);
        });
    }
  };
}

export function createMTLLoaderClass(THREE) {
  return class LocalMTLLoader {
    constructor() {
      this._path = "";
      this._resourcePath = "";
    }

    setPath(path) {
      this._path = String(path || "");
      return this;
    }

    setResourcePath(path) {
      this._resourcePath = String(path || "");
      return this;
    }

    parse(text) {
      const defs = parseMTLText(text);
      const built = {};
      return {
        materials: built,
        preload() {
          for (const [name, def] of Object.entries(defs)) {
            const mat = new THREE.MeshStandardMaterial({
              name,
              color: new THREE.Color(def.diffuse[0], def.diffuse[1], def.diffuse[2]),
              roughness: def.roughness,
              metalness: 0.08,
              transparent: def.opacity < 0.999,
              opacity: def.opacity,
              side: THREE.DoubleSide,
            });
            built[name] = mat;
          }
        },
      };
    }

    load(url, onLoad, _onProgress, onError) {
      const resolvedUrl = this._path && !/^https?:\/\//i.test(url) ? `${this._path}${url}` : url;
      fetch(resolvedUrl, { cache: "no-store" })
        .then((resp) => {
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          return resp.text();
        })
        .then((text) => onLoad(this.parse(text)))
        .catch((err) => {
          if (typeof onError === "function") onError(err);
        });
    }
  };
}

export function createOBJLoaderClass(THREE) {
  return class LocalOBJLoader {
    constructor() {
      this._materials = null;
    }

    setMaterials(materials) {
      this._materials = materials;
      return this;
    }

    parse(text) {
      const parsedGroups = parseOBJText(text);
      const root = new THREE.Group();
      const matMap = (this._materials && this._materials.materials) || {};

      for (const grp of parsedGroups) {
        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.BufferAttribute(grp.positions, 3));
        if (grp.normals) {
          geo.setAttribute("normal", new THREE.BufferAttribute(grp.normals, 3));
        } else {
          geo.computeVertexNormals();
        }
        if (grp.uvs) {
          geo.setAttribute("uv", new THREE.BufferAttribute(grp.uvs, 2));
        }

        const matchedMat = grp.materialName && matMap[grp.materialName]
          ? matMap[grp.materialName].clone()
          : new THREE.MeshStandardMaterial({
              name: grp.materialName || grp.name,
              color: 0xb7b9ff,
              roughness: 0.58,
              metalness: 0.1,
              side: THREE.DoubleSide,
            });
        const mesh = new THREE.Mesh(geo, matchedMat);
        mesh.name = grp.name;
        root.add(mesh);
      }
      return root;
    }

    load(url, onLoad, _onProgress, onError) {
      fetch(url, { cache: "no-store" })
        .then((resp) => {
          if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
          return resp.text();
        })
        .then((text) => onLoad(this.parse(text)))
        .catch((err) => {
          if (typeof onError === "function") onError(err);
        });
    }
  };
}
