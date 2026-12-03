import { buildSpatialOctree, type PointCloudData } from './octree';
import { type SurveyOrigin } from './math';
import { getWasmCoreSync } from './wasmCore';

export interface LoadedPointCloud {
  cloud: PointCloudData;
  origin: SurveyOrigin;
}

/**
 * Browser-side parser for real geospatial & 3D point cloud formats:
 * - LAS 1.2–1.4 binary (.las) supporting Point Data Record Formats 0, 1, 2, 3, 6, 7, 8
 * - PLY (.ply) ASCII & Binary Little-Endian
 * - XYZ / PTS / CSV ASCII point lists
 *
 * Automatically computes a Float64 Relative-to-Center (RTC) anchor so large-coordinate
 * State Plane / UTM LAS files render with sub-millimeter precision and zero Float32 jitter.
 */
export async function loadPointCloudFile(file: File): Promise<LoadedPointCloud> {
  const lower = file.name.toLowerCase();
  const buffer = await file.arrayBuffer();

  if (lower.endsWith('.las')) {
    return parseLAS(buffer, file.name);
  }
  if (lower.endsWith('.ply')) {
    return parsePLY(buffer, file.name);
  }
  return parseASCII(new TextDecoder().decode(buffer), file.name);
}

function parseLAS(buffer: ArrayBuffer, fileName: string): LoadedPointCloud {
  const wasm = getWasmCoreSync();
  if (wasm) {
    const parsed = wasm.parseLasToLocalF32(new Uint8Array(buffer), 2_000_000);
    if (parsed && parsed.count > 0) {
      const origin: SurveyOrigin = {
        crsName: 'LAS Float64 RTC (Rust WASM)',
        epsg: 'LOCAL-RTC',
        easting: parsed.origin[0],
        northing: parsed.origin[1],
        elevation: parsed.origin[2],
        siteLabel: `${fileName} (${parsed.count.toLocaleString()} pts · Rust WASM)`,
      };
      const cloud = buildSpatialOctree(parsed.positions, parsed.rgba, parsed.intensity, fileName);
      return { cloud, origin };
    }
  }
  const dv = new DataView(buffer);
  const sig = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (sig !== 'LASF') {
    throw new Error('Not a valid LAS file (missing LASF header signature). Note: compressed .laz files must be decompressed to .las first.');
  }

  const versionMajor = dv.getUint8(24);
  const versionMinor = dv.getUint8(25);
  const offsetToPoints = dv.getUint32(96, true);
  const pointFormat = dv.getUint8(104) & 0x3f;
  const recordLength = dv.getUint16(105, true);

  let pointCount = dv.getUint32(107, true);
  if (versionMajor >= 1 && versionMinor >= 4 && pointCount === 0 && buffer.byteLength >= 255) {
    pointCount = Number(dv.getBigUint64(247, true));
  }

  const scaleX = dv.getFloat64(131, true);
  const scaleY = dv.getFloat64(139, true);
  const scaleZ = dv.getFloat64(147, true);
  const offsetX = dv.getFloat64(155, true);
  const offsetY = dv.getFloat64(163, true);
  const offsetZ = dv.getFloat64(171, true);
  const maxX = dv.getFloat64(179, true);
  const minX = dv.getFloat64(187, true);
  const maxY = dv.getFloat64(195, true);
  const minY = dv.getFloat64(203, true);
  const minZ = dv.getFloat64(219, true);

  // Establish Float64 RTC anchor at bounding-box center
  const anchorX = isFinite(minX) && isFinite(maxX) ? (minX + maxX) * 0.5 : offsetX;
  const anchorY = isFinite(minY) && isFinite(maxY) ? (minY + maxY) * 0.5 : offsetY;
  const anchorZ = isFinite(minZ) ? minZ : offsetZ;

  // Cap at 8M points in-browser for safe RAM budget
  const maxPoints = 8_000_000;
  const maxPossible = Math.floor((buffer.byteLength - offsetToPoints) / Math.max(1, recordLength));
  const totalAvailable = Math.min(pointCount || maxPossible, maxPossible);
  const stride = totalAvailable > maxPoints ? Math.ceil(totalAvailable / maxPoints) : 1;
  const outCount = Math.ceil(totalAvailable / stride);

  const positions = new Float32Array(outCount * 3);
  const rgba = new Uint8Array(outCount * 4);
  const intensity = new Uint8Array(outCount);

  // RGB byte offsets per LAS Point Data Record Format
  const rgbOffset =
    pointFormat === 2 ? 20 :
    pointFormat === 3 ? 28 :
    pointFormat === 7 ? 30 :
    pointFormat === 8 ? 30 : -1;
  const classOffset = pointFormat >= 6 ? 16 : 15;

  let outIdx = 0;
  for (let i = 0; i < totalAvailable && outIdx < outCount; i += stride) {
    const off = offsetToPoints + i * recordLength;
    if (off + recordLength > buffer.byteLength) break;

    const xi = dv.getInt32(off, true);
    const yi = dv.getInt32(off + 4, true);
    const zi = dv.getInt32(off + 8, true);

    const wx = xi * scaleX + offsetX;
    const wy = yi * scaleY + offsetY;
    const wz = zi * scaleZ + offsetZ;

    positions[outIdx * 3] = wx - anchorX;
    positions[outIdx * 3 + 1] = wy - anchorY;
    positions[outIdx * 3 + 2] = wz - anchorZ;

    const rawInten = dv.getUint16(off + 12, true);
    const inten8 = rawInten > 255 ? (rawInten >>> 8) : rawInten;
    intensity[outIdx] = inten8;

    const cls = off + classOffset < buffer.byteLength ? (dv.getUint8(off + classOffset) & 0x1f) : 1;

    if (rgbOffset >= 0 && off + rgbOffset + 6 <= buffer.byteLength) {
      const r16 = dv.getUint16(off + rgbOffset, true);
      const g16 = dv.getUint16(off + rgbOffset + 2, true);
      const b16 = dv.getUint16(off + rgbOffset + 4, true);
      rgba[outIdx * 4] = r16 > 255 ? (r16 >>> 8) : r16;
      rgba[outIdx * 4 + 1] = g16 > 255 ? (g16 >>> 8) : g16;
      rgba[outIdx * 4 + 2] = b16 > 255 ? (b16 >>> 8) : b16;
    } else {
      const shade = Math.max(60, inten8);
      rgba[outIdx * 4] = shade;
      rgba[outIdx * 4 + 1] = shade;
      rgba[outIdx * 4 + 2] = Math.min(255, shade + 12);
    }
    rgba[outIdx * 4 + 3] = cls || 1;
    outIdx++;
  }

  const cloud = buildSpatialOctree(
    positions.subarray(0, outIdx * 3),
    rgba.subarray(0, outIdx * 4),
    intensity.subarray(0, outIdx),
    fileName,
  );

  return {
    cloud,
    origin: {
      crsName: `LAS v${versionMajor}.${versionMinor} (RTC Anchored)`,
      epsg: 'LAS-LOCAL',
      easting: anchorX,
      northing: anchorY,
      elevation: anchorZ,
      siteLabel: fileName,
    },
  };
}

function parsePLY(buffer: ArrayBuffer, fileName: string): LoadedPointCloud {
  const headerSlice = new TextDecoder().decode(new Uint8Array(buffer, 0, Math.min(8192, buffer.byteLength)));
  const endMarker = 'end_header';
  const endIdx = headerSlice.indexOf(endMarker);
  if (endIdx < 0) throw new Error('Invalid PLY file (missing end_header).');
  const headerEndOffset = endIdx + endMarker.length + (headerSlice[endIdx + endMarker.length] === '\r' ? 2 : 1);
  const headerLines = headerSlice.slice(0, endIdx).split(/\r?\n/);

  let isBinaryLE = false;
  let vertexCount = 0;
  let inVertex = false;
  const props: Array<{ name: string; type: string; bytes: number }> = [];
  const typeSize: Record<string, number> = {
    char: 1, uchar: 1, int8: 1, uint8: 1,
    short: 2, ushort: 2, int16: 2, uint16: 2,
    int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4,
    double: 8, float64: 8,
  };

  for (const line of headerLines) {
    const t = line.trim().split(/\s+/);
    if (t[0] === 'format') isBinaryLE = t[1] === 'binary_little_endian';
    else if (t[0] === 'element') {
      inVertex = t[1] === 'vertex';
      if (inVertex) vertexCount = parseInt(t[2], 10) || 0;
    } else if (inVertex && t[0] === 'property' && t[1] !== 'list') {
      props.push({ name: t[2], type: t[1], bytes: typeSize[t[1]] ?? 4 });
    }
  }

  if (vertexCount <= 0) throw new Error('PLY contains zero vertices.');
  const rawX = new Float64Array(vertexCount);
  const rawY = new Float64Array(vertexCount);
  const rawZ = new Float64Array(vertexCount);
  const rgba = new Uint8Array(vertexCount * 4);
  const intensity = new Uint8Array(vertexCount);

  if (isBinaryLE) {
    const dv = new DataView(buffer);
    let stride = 0;
    const offsets: Record<string, { off: number; type: string }> = {};
    for (const p of props) {
      offsets[p.name] = { off: stride, type: p.type };
      stride += p.bytes;
    }
    const readNum = (base: number, spec?: { off: number; type: string }): number => {
      if (!spec) return 0;
      const o = base + spec.off;
      switch (spec.type) {
        case 'float': case 'float32': return dv.getFloat32(o, true);
        case 'double': case 'float64': return dv.getFloat64(o, true);
        case 'uchar': case 'uint8': return dv.getUint8(o);
        case 'ushort': case 'uint16': return dv.getUint16(o, true);
        case 'int': case 'int32': return dv.getInt32(o, true);
        default: return dv.getFloat32(o, true);
      }
    };
    const rSpec = offsets.red ?? offsets.r;
    const gSpec = offsets.green ?? offsets.g;
    const bSpec = offsets.blue ?? offsets.b;

    for (let i = 0; i < vertexCount; i++) {
      const base = headerEndOffset + i * stride;
      if (base + stride > buffer.byteLength) { vertexCount = i; break; }
      rawX[i] = readNum(base, offsets.x);
      rawY[i] = readNum(base, offsets.y);
      rawZ[i] = readNum(base, offsets.z);
      rgba[i * 4] = rSpec ? readNum(base, rSpec) : 168;
      rgba[i * 4 + 1] = gSpec ? readNum(base, gSpec) : 178;
      rgba[i * 4 + 2] = bSpec ? readNum(base, bSpec) : 190;
      rgba[i * 4 + 3] = 1;
      intensity[i] = Math.round((rgba[i * 4] + rgba[i * 4 + 1] + rgba[i * 4 + 2]) / 3);
    }
  } else {
    const body = new TextDecoder().decode(new Uint8Array(buffer, headerEndOffset));
    const lines = body.split(/\r?\n/);
    const ix = props.findIndex((p) => p.name === 'x');
    const iy = props.findIndex((p) => p.name === 'y');
    const iz = props.findIndex((p) => p.name === 'z');
    const ir = props.findIndex((p) => p.name === 'red' || p.name === 'r');
    const ig = props.findIndex((p) => p.name === 'green' || p.name === 'g');
    const ib = props.findIndex((p) => p.name === 'blue' || p.name === 'b');
    let count = 0;
    for (let i = 0; i < lines.length && count < vertexCount; i++) {
      const cols = lines[i].trim().split(/\s+/);
      if (cols.length < 3) continue;
      rawX[count] = parseFloat(cols[ix >= 0 ? ix : 0]) || 0;
      rawY[count] = parseFloat(cols[iy >= 0 ? iy : 1]) || 0;
      rawZ[count] = parseFloat(cols[iz >= 0 ? iz : 2]) || 0;
      rgba[count * 4] = ir >= 0 ? parseInt(cols[ir], 10) : 170;
      rgba[count * 4 + 1] = ig >= 0 ? parseInt(cols[ig], 10) : 180;
      rgba[count * 4 + 2] = ib >= 0 ? parseInt(cols[ib], 10) : 192;
      rgba[count * 4 + 3] = 1;
      intensity[count] = 140;
      count++;
    }
    vertexCount = count;
  }

  return finalizeLoadedArrays(rawX, rawY, rawZ, rgba, intensity, vertexCount, fileName, 'PLY (RTC Anchored)');
}

function parseASCII(text: string, fileName: string): LoadedPointCloud {
  const lines = text.split(/\r?\n/);
  const xs: number[] = [];
  const ys: number[] = [];
  const zs: number[] = [];
  const rs: number[] = [];
  const gs: number[] = [];
  const bs: number[] = [];

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();
    if (!trimmed || trimmed.startsWith('#') || trimmed.startsWith('//')) continue;
    const cols = trimmed.split(/[\s,;]+/);
    if (cols.length < 3) continue;
    const x = parseFloat(cols[0]);
    const y = parseFloat(cols[1]);
    const z = parseFloat(cols[2]);
    if (!isFinite(x) || !isFinite(y) || !isFinite(z)) continue;
    xs.push(x); ys.push(y); zs.push(z);
    if (cols.length >= 6) {
      let r = parseFloat(cols[3]), g = parseFloat(cols[4]), b = parseFloat(cols[5]);
      if (r <= 1 && g <= 1 && b <= 1) { r *= 255; g *= 255; b *= 255; }
      rs.push(r); gs.push(g); bs.push(b);
    } else {
      rs.push(172); gs.push(185); bs.push(198);
    }
  }

  if (xs.length === 0) throw new Error('No valid XYZ points found in file.');
  const n = xs.length;
  const rawX = Float64Array.from(xs);
  const rawY = Float64Array.from(ys);
  const rawZ = Float64Array.from(zs);
  const rgba = new Uint8Array(n * 4);
  const intensity = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    rgba[i * 4] = rs[i] | 0;
    rgba[i * 4 + 1] = gs[i] | 0;
    rgba[i * 4 + 2] = bs[i] | 0;
    rgba[i * 4 + 3] = 1;
    intensity[i] = Math.round((rs[i] + gs[i] + bs[i]) / 3);
  }
  return finalizeLoadedArrays(rawX, rawY, rawZ, rgba, intensity, n, fileName, 'ASCII XYZ (RTC Anchored)');
}

function finalizeLoadedArrays(
  rawX: Float64Array,
  rawY: Float64Array,
  rawZ: Float64Array,
  rgba: Uint8Array,
  intensity: Uint8Array,
  count: number,
  fileName: string,
  crsName: string,
): LoadedPointCloud {
  let sumX = 0, sumY = 0, minZ = Infinity;
  for (let i = 0; i < count; i++) {
    sumX += rawX[i];
    sumY += rawY[i];
    if (rawZ[i] < minZ) minZ = rawZ[i];
  }
  const anchorX = sumX / count;
  const anchorY = sumY / count;
  const anchorZ = isFinite(minZ) ? minZ : 0;

  const positions = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    positions[i * 3] = rawX[i] - anchorX;
    positions[i * 3 + 1] = rawY[i] - anchorY;
    positions[i * 3 + 2] = rawZ[i] - anchorZ;
  }

  const cloud = buildSpatialOctree(
    positions,
    rgba.subarray(0, count * 4),
    intensity.subarray(0, count),
    fileName,
  );

  return {
    cloud,
    origin: {
      crsName,
      epsg: 'LOCAL-RTC',
      easting: anchorX,
      northing: anchorY,
      elevation: anchorZ,
      siteLabel: fileName,
    },
  };
}
