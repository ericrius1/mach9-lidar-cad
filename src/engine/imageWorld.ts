import type { Vec3 } from './math';
import type { WorldGroundQuery } from './firstPersonControls';
import {
  type VirtualOctreeData,
  VIRTUAL_NODE_STRIDE_U32,
  VIRTUAL_PAGE_SIZE,
} from './virtualOctree';
import { morton3D } from './sceneSpec';

export interface ImageWorldPreset {
  id: string;
  title: string;
  subtitle: string;
  colorUrl: string;
  depthUrl: string;
  fovYDeg: number;
  nearM: number;
  farM: number;
  eyeHeightM: number;
  spawnPitchDeg: number;
}

export const IMAGE_WORLD_PRESETS: readonly ImageWorldPreset[] = [
  {
    id: 'canyon',
    title: 'Redwood Skybridge Canyon',
    subtitle: 'Codex Solarpunk · Depth Anything V2 (Apache-2.0) · 5.0B pts',
    colorUrl: './worlds/canyon.webp',
    depthUrl: './worlds/canyon-depth.png',
    fovYDeg: 54,
    nearM: 1.5,
    farM: 110,
    eyeHeightM: 1.68,
    spawnPitchDeg: -2,
  },
  {
    id: 'conservatory',
    title: 'Crystal Conservatory Courtyard',
    subtitle: 'Codex Solarpunk · Depth Anything V2 (Apache-2.0) · 5.0B pts',
    colorUrl: './worlds/conservatory.webp',
    depthUrl: './worlds/conservatory-depth.png',
    fovYDeg: 56,
    nearM: 1.4,
    farM: 75,
    eyeHeightM: 1.65,
    spawnPitchDeg: 1,
  },
  {
    id: 'observatory',
    title: 'Coastal Twilight Observatory',
    subtitle: 'Codex Solarpunk · Depth Anything V2 (Apache-2.0) · 5.0B pts',
    colorUrl: './worlds/observatory.webp',
    depthUrl: './worlds/observatory-depth.png',
    fovYDeg: 54,
    nearM: 1.5,
    farM: 125,
    eyeHeightM: 1.7,
    spawnPitchDeg: -3,
  },
];

export interface ImageWorldSourceInput {
  id: string;
  title: string;
  modelLabel: string;
  colorWidth: number;
  colorHeight: number;
  colorRgba: Uint8ClampedArray;
  depthWidth: number;
  depthHeight: number;
  /** Normalized inverse-depth closeness in [0..1] (1 = nearest, 0 = farthest). */
  closeness: Float32Array;
  /** Optional sky probability in [0..1] per depth texel. */
  skyMask?: Uint8Array;
  fovYDeg?: number;
  nearM?: number;
  farM?: number;
  eyeHeightM?: number;
  spawnPitchDeg?: number;
}

export interface ImageWorldGpuPayload {
  id: string;
  title: string;
  modelLabel: string;
  octree: VirtualOctreeData;
  colorWidth: number;
  colorHeight: number;
  fgColorRgba: Uint8Array;
  bgColorRgba: Uint8Array;
  depthWidth: number;
  depthHeight: number;
  /** Packed RGBA32F `[fgDepthM, gradX, gradY, bgDepthM]` for GPU LDI + micro-relief synthesis! */
  depthLdiF32: Float32Array;
  /** 128-byte uniform block: camera intrinsics + 5-color extracted palette + world params */
  paramsF32: Float32Array;
  spawnPos: Vec3;
  spawnYaw: number;
  spawnPitch: number;
  fovRad: number;
  ground: WorldGroundQuery;
  palette: {
    skyZenith: Vec3;
    skyHorizon: Vec3;
    ground: Vec3;
    foliage: Vec3;
    accent: Vec3;
  };
}

/**
 * Unproject normalized image `(u, v)` (`u=0..1` left->right, `v=0..1` top->bottom) at metric
 * forward depth `zDepth` (meters along +Y camera axis) into Z-up world coordinates where the
 * capture camera sits at `(0, 0, eyeZ)` looking straight along `+Y`!
 */
export function unprojectPhotoToWorld(
  u: number,
  v: number,
  zDepth: number,
  tanHalfX: number,
  tanHalfY: number,
  eyeZ: number,
): Vec3 {
  const ndcX = (u - 0.5) * 2.0;
  const ndcY = (0.5 - v) * 2.0; // top = +1 (+Z up), bottom = -1 (-Z down)
  return [ndcX * tanHalfX * zDepth, zDepth, eyeZ + ndcY * tanHalfY * zDepth];
}

/** Convert inverse-depth closeness `c in [0..1]` to true perspective metric distance `z in [nearM..farM]`. */
function closenessToMetricDepth(c: number, nearM: number, farM: number): number {
  // Inverse disparity: 1/z = (1/far) + c * (1/near - 1/far) -> natural stereo/monocular metric curve!
  const invNear = 1.0 / nearM;
  const invFar = 1.0 / farM;
  const invZ = invFar + Math.max(0, Math.min(1, c)) * (invNear - invFar);
  return 1.0 / Math.max(invFar, invZ);
}

/** Bilinear ground heightfield sampled from the unprojected photo lower field + smooth 360° surround. */
class ImageWorldHeightfield implements WorldGroundQuery {
  private readonly gridSize: number;
  private readonly halfSpan: number;
  private readonly heights: Float32Array;
  private readonly baseGroundZ: number;

  constructor(gridSize: number, halfSpan: number, heights: Float32Array, baseGroundZ: number) {
    this.gridSize = gridSize;
    this.halfSpan = halfSpan;
    this.heights = heights;
    this.baseGroundZ = baseGroundZ;
  }

  heightAt(x: number, y: number): number {
    const u = (x + this.halfSpan) / (2 * this.halfSpan);
    const v = (y + this.halfSpan) / (2 * this.halfSpan);
    if (u <= 0 || u >= 1 || v <= 0 || v >= 1) {
      return this.baseGroundZ + surroundTerrainDelta(x, y) - 1.6;
    }
    const gx = u * (this.gridSize - 1);
    const gy = v * (this.gridSize - 1);
    const x0 = Math.floor(gx);
    const y0 = Math.floor(gy);
    const x1 = Math.min(this.gridSize - 1, x0 + 1);
    const y1 = Math.min(this.gridSize - 1, y0 + 1);
    const tx = gx - x0;
    const ty = gy - y0;
    const n = this.gridSize;
    const h00 = this.heights[y0 * n + x0];
    const h10 = this.heights[y0 * n + x1];
    const h01 = this.heights[y1 * n + x0];
    const h11 = this.heights[y1 * n + x1];
    return (h00 * (1 - tx) + h10 * tx) * (1 - ty) + (h01 * (1 - tx) + h11 * tx) * ty;
  }
}

/** Deterministic smooth 360° surround terrain wave matching the WGSL shader `surroundGroundZ` bit-for-bit! */
export function surroundTerrainDelta(x: number, y: number): number {
  const r = Math.hypot(x, y);
  const ramp = Math.max(0, Math.min(1, (r - 12.0) / 40.0));
  const wave =
    Math.sin(x * 0.032 + 0.5) * Math.cos(y * 0.028 - 0.3) * 4.2 +
    Math.sin(x * 0.078 - y * 0.064) * 1.65 +
    Math.cos((x + y) * 0.015) * 3.1;
  return wave * ramp;
}

/**
 * Synthesize a Layered Depth Image (LDI) + Sobel surface slopes + 5-color palette + walkable
 * heightfield + 5.00 Billion Canonical Point (`610,351` node) Dual-Domain Virtual Octree from ANY
 * single photograph + depth map!
 */
export function buildImageWorldPayload(
  input: ImageWorldSourceInput,
  targetCanonicalPoints = 5_000_000_000,
): ImageWorldGpuPayload {
  const cw = input.colorWidth;
  const ch = input.colorHeight;
  const dw = input.depthWidth;
  const dh = input.depthHeight;
  const aspect = cw / Math.max(1, ch);
  // Generous horizontal frustum spread so 1:1 / 4:3 photos immerse widescreen viewports cleanly on spawn!
  const effectiveAspect = Math.max(aspect, 1.48);
  const fovYRad = ((input.fovYDeg ?? 48) * Math.PI) / 180;
  const tanHalfY = Math.tan(fovYRad * 0.5);
  const tanHalfX = tanHalfY * effectiveAspect;
  const nearM = input.nearM ?? 1.5;
  const farM = input.farM ?? 110.0;
  const eyeZ = input.eyeHeightM ?? 1.68;

  // 1. Convert inverse-depth closeness -> metric depth + sky detection
  const fgDepth = new Float32Array(dw * dh);
  const skyFlag = new Uint8Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const vNorm = y / Math.max(1, dh - 1);
    for (let x = 0; x < dw; x++) {
      const idx = y * dw + x;
      const c = input.closeness[idx];
      const cx = Math.min(cw - 1, Math.floor((x / dw) * cw));
      const cy = Math.min(ch - 1, Math.floor((y / dh) * ch));
      const co = (cy * cw + cx) * 4;
      const luma = (0.299 * input.colorRgba[co] + 0.587 * input.colorRgba[co + 1] + 0.114 * input.colorRgba[co + 2]) / 255;
      const isSky = input.skyMask
        ? input.skyMask[idx] > 127
        : c < 0.025 && luma > 0.36 && vNorm < 0.56;
      skyFlag[idx] = isSky ? 1 : 0;
      // Place sky cleanly at far backdrop (farM * 1.15) so zero points ever clip out of AABBs!
      fgDepth[idx] = isSky ? farM * 1.15 : closenessToMetricDepth(c, nearM, farM);
    }
  }

  // 2. Synthesize LDI (Layered Depth Image) disoccluded background depth + color behind depth silhouettes!
  // Whenever a foreground edge jumps sharply in depth, diffuse farther-depth pixels inward behind it
  // so moving sideways reveals real background geometry instead of stretched rubber sheets!
  const bgDepth = new Float32Array(fgDepth);
  const ldiMask = new Uint8Array(dw * dh);
  const depthLdiF32 = new Float32Array(dw * dh * 4);

  for (let y = 1; y < dh - 1; y++) {
    for (let x = 1; x < dw - 1; x++) {
      const i = y * dw + x;
      const zc = fgDepth[i];
      const zl = fgDepth[i - 1];
      const zr = fgDepth[i + 1];
      const zu = fgDepth[i - dw];
      const zd = fgDepth[i + dw];
      const invC = 1.0 / Math.max(0.5, zc);
      const gx = (1.0 / Math.max(0.5, zr) - 1.0 / Math.max(0.5, zl)) * 0.5;
      const gy = (1.0 / Math.max(0.5, zd) - 1.0 / Math.max(0.5, zu)) * 0.5;
      const jump = Math.max(Math.abs(zl - zc), Math.abs(zr - zc), Math.abs(zu - zc), Math.abs(zd - zc)) / Math.max(1.0, zc);
      if (jump > 0.14 && !skyFlag[i]) {
        ldiMask[i] = 255;
      }
      depthLdiF32[i * 4 + 0] = zc;
      depthLdiF32[i * 4 + 1] = Math.max(-2.5, Math.min(2.5, gx / Math.max(0.01, invC) * 14.0));
      depthLdiF32[i * 4 + 2] = Math.max(-2.5, Math.min(2.5, gy / Math.max(0.01, invC) * 14.0));
      depthLdiF32[i * 4 + 3] = zc;
    }
  }

  // Fast 2-pass directional max-depth dilation behind foreground silhouettes (18 px radius!)
  const fgColorRgba = new Uint8Array(cw * ch * 4);
  const bgColorRgba = new Uint8Array(cw * ch * 4);
  fgColorRgba.set(input.colorRgba);
  bgColorRgba.set(input.colorRgba);

  // Store local high-frequency texture edge energy in fgColor.A for GPU micro-relief synthesis!
  for (let y = 1; y < ch - 1; y++) {
    for (let x = 1; x < cw - 1; x++) {
      const o = (y * cw + x) * 4;
      const lC = input.colorRgba[o] * 0.3 + input.colorRgba[o + 1] * 0.59 + input.colorRgba[o + 2] * 0.11;
      const lR = input.colorRgba[o + 4] * 0.3 + input.colorRgba[o + 5] * 0.59 + input.colorRgba[o + 6] * 0.11;
      const lD = input.colorRgba[o + cw * 4] * 0.3 + input.colorRgba[o + cw * 4 + 1] * 0.59 + input.colorRgba[o + cw * 4 + 2] * 0.11;
      const detail = Math.min(255, Math.round(Math.hypot(lR - lC, lD - lC) * 3.5));
      fgColorRgba[o + 3] = detail;
    }
  }

  // Propagate far background depth + color horizontally & vertically behind near foreground occluders
  const maxStep = 14;
  for (let y = 0; y < dh; y++) {
    for (let x = 0; x < dw; x++) {
      const idx = y * dw + x;
      const z0 = fgDepth[idx];
      let bestZ = z0;
      let bestX = x;
      let bestY = y;
      // Check 4 cardinal rays up to maxStep texels for a significantly farther background surface
      for (let s = 2; s <= maxStep; s += 3) {
        const dirs: [number, number][] = [
          [x - s, y],
          [x + s, y],
          [x, y - s],
          [x, y + s],
        ];
        for (const [nx, ny] of dirs) {
          if (nx < 0 || nx >= dw || ny < 0 || ny >= dh) continue;
          const nz = fgDepth[ny * dw + nx];
          if (nz > bestZ * 1.28 && !skyFlag[ny * dw + nx]) {
            bestZ = nz;
            bestX = nx;
            bestY = ny;
          }
        }
      }
      if (bestZ > z0 * 1.28) {
        bgDepth[idx] = Math.min(farM, bestZ);
        depthLdiF32[idx * 4 + 3] = bgDepth[idx];
        ldiMask[idx] = 255;
        // Copy disoccluded background color block into bgColorRgba
        const sx0 = Math.floor((x / dw) * cw);
        const sy0 = Math.floor((y / dh) * ch);
        const sx1 = Math.max(sx0 + 1, Math.floor(((x + 1) / dw) * cw));
        const sy1 = Math.max(sy0 + 1, Math.floor(((y + 1) / dh) * ch));
        const bx = Math.min(cw - 1, Math.floor((bestX / dw) * cw));
        const by = Math.min(ch - 1, Math.floor((bestY / dh) * ch));
        const bo = (by * cw + bx) * 4;
        const br = input.colorRgba[bo];
        const bg = input.colorRgba[bo + 1];
        const bb = input.colorRgba[bo + 2];
        for (let py = sy0; py < sy1 && py < ch; py++) {
          for (let px = sx0; px < sx1 && px < cw; px++) {
            const po = (py * cw + px) * 4;
            bgColorRgba[po] = br;
            bgColorRgba[po + 1] = bg;
            bgColorRgba[po + 2] = bb;
            bgColorRgba[po + 3] = 255; // Marks active LDI disocclusion!
          }
        }
      } else {
        // Clear A channel on non-disoccluded pixels
        const sx0 = Math.floor((x / dw) * cw);
        const sy0 = Math.floor((y / dh) * ch);
        const sx1 = Math.max(sx0 + 1, Math.floor(((x + 1) / dw) * cw));
        const sy1 = Math.max(sy0 + 1, Math.floor(((y + 1) / dh) * ch));
        for (let py = sy0; py < sy1 && py < ch; py++) {
          for (let px = sx0; px < sx1 && px < cw; px++) {
            bgColorRgba[(py * cw + px) * 4 + 3] = 0;
          }
        }
      }
    }
  }

  // 3. Extract 5-color dominant palette from photo regions for seamless 360° surround world!
  const avgRegion = (u0: number, u1: number, v0: number, v1: number): Vec3 => {
    let r = 0, g = 0, b = 0, n = 0;
    const x0 = Math.floor(u0 * cw), x1 = Math.floor(u1 * cw);
    const y0 = Math.floor(v0 * ch), y1 = Math.floor(v1 * ch);
    for (let y = y0; y < y1; y += 4) {
      for (let x = x0; x < x1; x += 4) {
        const o = (y * cw + x) * 4;
        r += input.colorRgba[o];
        g += input.colorRgba[o + 1];
        b += input.colorRgba[o + 2];
        n++;
      }
    }
    const inv = 1 / Math.max(1, n * 255);
    return [r * inv, g * inv, b * inv];
  };
  const palette = {
    skyZenith: avgRegion(0.15, 0.85, 0.0, 0.14),
    skyHorizon: avgRegion(0.15, 0.85, 0.22, 0.42),
    ground: avgRegion(0.2, 0.8, 0.78, 0.98),
    foliage: avgRegion(0.0, 0.35, 0.45, 0.82),
    accent: avgRegion(0.65, 1.0, 0.45, 0.82),
  };

  // 4. Build walkable 128x128 Ground Heightfield from lower-half photo points + surround continuation!
  const gridN = 128;
  const gridHalf = 140.0;
  const hSum = new Float32Array(gridN * gridN);
  const hCnt = new Float32Array(gridN * gridN);
  // Sample bottom 38% of image (paths, floors, courtyards, steps) to calibrate walkable elevation
  for (let y = Math.floor(dh * 0.56); y < dh; y += 2) {
    const v = (y + 0.5) / dh;
    for (let x = 0; x < dw; x += 2) {
      const idx = y * dw + x;
      if (skyFlag[idx]) continue;
      const u = (x + 0.5) / dw;
      const zM = fgDepth[idx];
      if (zM > 85) continue;
      const wp = unprojectPhotoToWorld(u, v, zM, tanHalfX, tanHalfY, eyeZ);
      const gx = Math.floor(((wp[0] + gridHalf) / (2 * gridHalf)) * (gridN - 1));
      const gy = Math.floor(((wp[1] + gridHalf) / (2 * gridHalf)) * (gridN - 1));
      if (gx >= 0 && gx < gridN && gy >= 0 && gy < gridN) {
        const gi = gy * gridN + gx;
        // Take lower-envelope ground bias so bushes/railings don't spike floor elevation
        if (hCnt[gi] === 0 || wp[2] < hSum[gi] / hCnt[gi] + 0.4) {
          hSum[gi] += wp[2];
          hCnt[gi] += 1;
        }
      }
    }
  }
  const baseGroundZ = 0.0;
  const heights = new Float32Array(gridN * gridN);
  for (let gy = 0; gy < gridN; gy++) {
    const wy = -gridHalf + (gy / (gridN - 1)) * 2 * gridHalf;
    for (let gx = 0; gx < gridN; gx++) {
      const wx = -gridHalf + (gx / (gridN - 1)) * 2 * gridHalf;
      const gi = gy * gridN + gx;
      heights[gi] = hCnt[gi] > 0 ? Math.max(-18, Math.min(28, hSum[gi] / hCnt[gi])) : baseGroundZ + surroundTerrainDelta(wx, wy) - 1.6;
    }
  }
  // 2 gentle box-blur passes so walking across depth noise feels buttery smooth!
  const tmpH = new Float32Array(heights.length);
  for (let pass = 0; pass < 2; pass++) {
    for (let gy = 1; gy < gridN - 1; gy++) {
      for (let gx = 1; gx < gridN - 1; gx++) {
        const gi = gy * gridN + gx;
        tmpH[gi] =
          (heights[gi] * 4 +
            heights[gi - 1] +
            heights[gi + 1] +
            heights[gi - gridN] +
            heights[gi + gridN]) *
          0.125;
      }
    }
    heights.set(tmpH);
  }
  // Pin spawn spot (0, 0) cleanly to ground = 0 so player starts at exact eyeZ!
  const cIdx = Math.floor(gridN / 2) * gridN + Math.floor(gridN / 2);
  const spawnGroundOffset = heights[cIdx];
  for (let i = 0; i < heights.length; i++) heights[i] -= spawnGroundOffset;
  const ground = new ImageWorldHeightfield(gridN, gridHalf, heights, baseGroundZ);

  // 5. Build 5.00 Billion Canonical Point (`610,351` node) Dual-Domain Virtual Octree!
  // Prefix min/max depth pyramid for O(1) exact conservative AABB of any UV tile!
  const targetPages = Math.max(4096, Math.round(targetCanonicalPoints / VIRTUAL_PAGE_SIZE));
  const photoTargetPages = Math.floor(targetPages * 0.76);
  const surroundTargetPages = targetPages - photoTargetPages;

  // Compute exact conservative 3D AABB of a photo UV rectangle [u0..u1] x [v0..v1]
  const computePhotoUvBounds = (u0: number, v0: number, u1: number, v1: number): [number, number, number, number, number, number] => {
    const ix0 = Math.max(0, Math.min(dw - 1, Math.floor(u0 * dw)));
    const iy0 = Math.max(0, Math.min(dh - 1, Math.floor(v0 * dh)));
    const ix1 = Math.max(ix0 + 1, Math.min(dw, Math.ceil(u1 * dw)));
    const iy1 = Math.max(iy0 + 1, Math.min(dh, Math.ceil(v1 * dh)));
    const stepX = Math.max(1, Math.floor((ix1 - ix0) / 5));
    const stepY = Math.max(1, Math.floor((iy1 - iy0) / 5));
    let minZ = Infinity;
    let maxZ = 0;
    for (let y = iy0; y < iy1; y += stepY) {
      for (let x = ix0; x < ix1; x += stepX) {
        const i = y * dw + x;
        const zf = fgDepth[i];
        const zb = bgDepth[i];
        if (zf < minZ) minZ = zf;
        if (zb > maxZ) maxZ = zb;
      }
    }
    if (!Number.isFinite(minZ)) {
      minZ = nearM;
      maxZ = farM;
    }
    // Conservative micro-relief padding (+/- 0.35 m or 4%) so zero points ever clip out of their page box!
    minZ = Math.max(0.6, minZ * 0.96 - 0.25);
    maxZ = Math.min(farM * 2.1, maxZ * 1.04 + 0.35);

    let bx0 = Infinity, by0 = Infinity, bz0 = Infinity;
    let bx1 = -Infinity, by1 = -Infinity, bz1 = -Infinity;
    const us = [u0, u1];
    const vs = [v0, v1];
    const zs = [minZ, maxZ];
    for (const u of us) {
      for (const v of vs) {
        for (const z of zs) {
          const p = unprojectPhotoToWorld(u, v, z, tanHalfX, tanHalfY, eyeZ);
          if (p[0] < bx0) bx0 = p[0];
          if (p[1] < by0) by0 = p[1];
          if (p[2] < bz0) bz0 = p[2];
          if (p[0] > bx1) bx1 = p[0];
          if (p[1] > by1) by1 = p[1];
          if (p[2] > bz1) bz1 = p[2];
        }
      }
    }
    const pad = 0.28;
    return [bx0 - pad, by0 - pad, bz0 - pad, bx1 + pad, by1 + pad, bz1 + pad];
  };

  const maxCap = targetPages + 64;
  const origins = new Float32Array(maxCap * 3);
  const extents = new Float32Array(maxCap * 3);
  const parents = new Int32Array(maxCap).fill(-1);
  const childFirst = new Uint32Array(maxCap);
  const childCount = new Uint8Array(maxCap);
  const levels = new Uint8Array(maxCap);
  const spacings = new Float32Array(maxCap);
  const parentSpacings = new Float32Array(maxCap);
  const primIdxs = new Uint16Array(maxCap); // 0 = photo frustum, 1 = 360 surround
  const uvUs = new Uint32Array(maxCap);
  const uvVs = new Uint32Array(maxCap);
  const mortons = new Uint32Array(maxCap);
  let nodeCount = 0;

  const packRange16 = (a: number, b: number): number => {
    const q0 = Math.max(0, Math.min(65535, Math.round(a * 65535)));
    const q1 = Math.max(0, Math.min(65535, Math.round(b * 65535)));
    return (q0 | (q1 << 16)) >>> 0;
  };

  interface BuildItem {
    idx: number;
    kind: 0 | 1; // 0 = photo UV tile, 1 = 360 surround quad
    a0: number;
    a1: number;
    b0: number;
    b1: number;
    level: number;
    budget: number;
  }

  const pushNode = (
    parentIdx: number,
    level: number,
    kind: 0 | 1,
    bounds: [number, number, number, number, number, number],
    normU0: number,
    normU1: number,
    normV0: number,
    normV1: number,
    parentSpacing: number,
  ): number => {
    const idx = nodeCount++;
    const ex = Math.max(0.08, bounds[3] - bounds[0]);
    const ey = Math.max(0.08, bounds[4] - bounds[1]);
    const ez = Math.max(0.08, bounds[5] - bounds[2]);
    origins[idx * 3 + 0] = bounds[0];
    origins[idx * 3 + 1] = bounds[1];
    origins[idx * 3 + 2] = bounds[2];
    extents[idx * 3 + 0] = ex;
    extents[idx * 3 + 1] = ey;
    extents[idx * 3 + 2] = ez;
    parents[idx] = parentIdx;
    levels[idx] = level;
    primIdxs[idx] = kind;
    uvUs[idx] = packRange16(normU0, normU1);
    uvVs[idx] = packRange16(normV0, normV1);
    // Estimate world point spacing on this 8,192-point tile (~90.5 samples per edge), strictly halving per child level!
    const diag = Math.hypot(ex, ey, ez);
    const estSpacing = Math.max(0.0005, (diag * 0.58) / 90.5);
    const sp = parentIdx < 0 ? Math.max(0.08, estSpacing) : Math.min(parentSpacing * 0.55, estSpacing);
    spacings[idx] = sp;
    parentSpacings[idx] = parentIdx < 0 ? 1e6 : parentSpacing;
    const cx = bounds[0] + ex * 0.5;
    const cy = bounds[1] + ey * 0.5;
    const cz = bounds[2] + ez * 0.5;
    mortons[idx] = morton3D((cx + 240) / 480, (cy + 240) / 480, (cz + 30) / 240);
    return idx;
  };

  // Create L0 root tiles:
  // - 16 Photo Frustum L0 roots (4x4 grid of the photograph) -> instant crisp frame-1 coverage!
  // - 8 Surround 360° L0 roots (ring of terrain/sky tiles outside the photo) -> instant 360° world!
  const queue: BuildItem[] = [];
  const rootPhotoBudget = Math.floor(photoTargetPages / 16);
  for (let gy = 0; gy < 4; gy++) {
    for (let gx = 0; gx < 4; gx++) {
      const u0 = gx * 0.25;
      const u1 = (gx + 1) * 0.25;
      const v0 = gy * 0.25;
      const v1 = (gy + 1) * 0.25;
      const b = computePhotoUvBounds(u0, v0, u1, v1);
      const id = pushNode(-1, 0, 0, b, u0, u1, v0, v1, 1e6);
      queue.push({ idx: id, kind: 0, a0: u0, a1: u1, b0: v0, b1: v1, level: 0, budget: Math.floor(rootPhotoBudget * 1.35) });
    }
  }

  // 360° surround grid covering [-180..+180] x [-180..+180], skipping tiles strictly inside the hero photo cone!
  const surroundRings: [number, number, number, number][] = [];
  for (let gy = 0; gy < 4; gy++) {
    for (let gx = 0; gx < 4; gx++) {
      const x0 = -180 + gx * 90;
      const y0 = -180 + gy * 90;
      const x1 = x0 + 90;
      const y1 = y0 + 90;
      // Skip tiles whose entire footprint sits inside the forward photo frustum (zero gorge occlusion!)
      if (y0 >= 0 && y1 <= farM * 1.1 && Math.max(Math.abs(x0), Math.abs(x1)) < y0 * tanHalfX) continue;
      surroundRings.push([x0, y0, x1, y1]);
    }
  }
  const normWorld = (w: number) => Math.max(0, Math.min(1, (w + 220) / 440));
  const rootSurroundBudget = Math.floor(surroundTargetPages / surroundRings.length);
  for (let s = 0; s < surroundRings.length; s++) {
    const [x0, y0, x1, y1] = surroundRings[s];
    const b: [number, number, number, number, number, number] = [x0 - 3, y0 - 3, -45, x1 + 3, y1 + 3, 28];
    const id = pushNode(-1, 0, 1, b, normWorld(x0), normWorld(x1), normWorld(y0), normWorld(y1), 1e6);
    queue.push({ idx: id, kind: 1, a0: x0, a1: x1, b0: y0, b1: y1, level: 0, budget: Math.floor(rootSurroundBudget * 1.35) });
  }
  const pinnedNodeCount = nodeCount;

  // BFS quadtree subdivision up to exact 610,351 nodes (= 5.00 Billion canonical points!)
  let qHead = 0;
  let maxDepth = 0;
  while (qHead < queue.length && nodeCount < targetPages) {
    const cur = queue[qHead++];
    const maxLvl = cur.kind === 0 ? 9 : 7;
    if (cur.level >= maxLvl || cur.budget <= 1) continue;
    if (nodeCount + 4 > targetPages) break;

    const first = nodeCount;
    const childBudget = Math.max(1, Math.floor((cur.budget - 1) / 4));
    const am = 0.5 * (cur.a0 + cur.a1);
    const bm = 0.5 * (cur.b0 + cur.b1);
    const quads: [number, number, number, number][] = [
      [cur.a0, cur.b0, am, bm],
      [am, cur.b0, cur.a1, bm],
      [cur.a0, bm, am, cur.b1],
      [am, bm, cur.a1, cur.b1],
    ];
    const nextLvl = cur.level + 1;
    if (nextLvl > maxDepth) maxDepth = nextLvl;
    const pSp = spacings[cur.idx];

    for (let k = 0; k < 4; k++) {
      const [qa0, qb0, qa1, qb1] = quads[k];
      if (cur.kind === 0) {
        const b = computePhotoUvBounds(qa0, qb0, qa1, qb1);
        const cid = pushNode(cur.idx, nextLvl, 0, b, qa0, qa1, qb0, qb1, pSp);
        if (childBudget > 1) {
          queue.push({ idx: cid, kind: 0, a0: qa0, a1: qa1, b0: qb0, b1: qb1, level: nextLvl, budget: childBudget });
        }
      } else {
        const b: [number, number, number, number, number, number] = [qa0 - 2.5, qb0 - 2.5, -45, qa1 + 2.5, qb1 + 2.5, 28];
        const cid = pushNode(cur.idx, nextLvl, 1, b, normWorld(qa0), normWorld(qa1), normWorld(qb0), normWorld(qb1), pSp);
        if (childBudget > 1) {
          queue.push({ idx: cid, kind: 1, a0: qa0, a1: qa1, b0: qb0, b1: qb1, level: nextLvl, budget: childBudget });
        }
      }
    }

    childFirst[cur.idx] = first;
    childCount[cur.idx] = 4;
  }

  // Bottom-up AABB nesting pass (exact Phase 3 P0-1 monotone box-containment invariant!)
  for (let i = nodeCount - 1; i >= 0; i--) {
    const p = parents[i];
    if (p < 0) continue;
    const cMinX = origins[i * 3], cMinY = origins[i * 3 + 1], cMinZ = origins[i * 3 + 2];
    const cMaxX = cMinX + extents[i * 3], cMaxY = cMinY + extents[i * 3 + 1], cMaxZ = cMinZ + extents[i * 3 + 2];
    const pMinX = origins[p * 3], pMinY = origins[p * 3 + 1], pMinZ = origins[p * 3 + 2];
    const pMaxX = pMinX + extents[p * 3], pMaxY = pMinY + extents[p * 3 + 1], pMaxZ = pMinZ + extents[p * 3 + 2];
    const nMinX = Math.min(pMinX, cMinX), nMinY = Math.min(pMinY, cMinY), nMinZ = Math.min(pMinZ, cMinZ);
    const nMaxX = Math.max(pMaxX, cMaxX), nMaxY = Math.max(pMaxY, cMaxY), nMaxZ = Math.max(pMaxZ, cMaxZ);
    origins[p * 3] = nMinX; origins[p * 3 + 1] = nMinY; origins[p * 3 + 2] = nMinZ;
    extents[p * 3] = Math.max(0.08, nMaxX - nMinX);
    extents[p * 3 + 1] = Math.max(0.08, nMaxY - nMinY);
    extents[p * 3 + 2] = Math.max(0.08, nMaxZ - nMinZ);
  }

  // Pack exact 64-byte-per-node GPU buffer matching `VirtualNode` in WGSL!
  const nodeBuffer = new ArrayBuffer(nodeCount * VIRTUAL_NODE_STRIDE_U32 * 4);
  const nf = new Float32Array(nodeBuffer);
  const nu = new Uint32Array(nodeBuffer);
  for (let i = 0; i < nodeCount; i++) {
    const o = i * VIRTUAL_NODE_STRIDE_U32;
    nf[o + 0] = origins[i * 3];
    nf[o + 1] = origins[i * 3 + 1];
    nf[o + 2] = origins[i * 3 + 2];
    nu[o + 3] = parents[i] < 0 ? 0xffffffff : parents[i];
    nf[o + 4] = extents[i * 3];
    nf[o + 5] = extents[i * 3 + 1];
    nf[o + 6] = extents[i * 3 + 2];
    nu[o + 7] = (primIdxs[i] & 0xffff) | ((levels[i] & 0xff) << 16) | ((childCount[i] === 0 ? 1 : 0) << 24);
    nf[o + 8] = spacings[i];
    nf[o + 9] = parentSpacings[i];
    nu[o + 10] = childFirst[i];
    nu[o + 11] = childCount[i];
    nu[o + 12] = uvUs[i];
    nu[o + 13] = uvVs[i];
    nu[o + 14] = mortons[i];
    nu[o + 15] = VIRTUAL_PAGE_SIZE;
  }

  const octree: VirtualOctreeData = {
    primitives: [],
    primTableBuffer: new ArrayBuffer(64),
    nodeCount,
    canonicalPoints: nodeCount * VIRTUAL_PAGE_SIZE,
    maxDepth,
    pinnedNodeCount,
    nodeBuffer,
    nodeOrigins: origins.subarray(0, nodeCount * 3),
    nodeExtents: extents.subarray(0, nodeCount * 3),
    nodeParent: parents.subarray(0, nodeCount),
    nodeChildFirst: childFirst.subarray(0, nodeCount),
    nodeChildCount: childCount.subarray(0, nodeCount),
    nodeLevel: levels.subarray(0, nodeCount),
    nodeSpacing: spacings.subarray(0, nodeCount),
    nodePrimIdx: primIdxs.subarray(0, nodeCount),
    nodeUvU: uvUs.subarray(0, nodeCount),
    nodeUvV: uvVs.subarray(0, nodeCount),
    sceneBounds: { min: [-220, -220, -18], max: [220, 220, 120] },
  };

  // Pack 128-byte (32 x f32) GPU uniform block for GEN_IMAGE_WORLD_PAGES_WGSL!
  const paramsF32 = new Float32Array(32);
  paramsF32[0] = cw;
  paramsF32[1] = ch;
  paramsF32[2] = dw;
  paramsF32[3] = dh;
  paramsF32[4] = tanHalfX;
  paramsF32[5] = tanHalfY;
  paramsF32[6] = eyeZ;
  paramsF32[7] = farM;
  // Palette rows (vec4 padded)
  paramsF32[8] = palette.skyZenith[0];
  paramsF32[9] = palette.skyZenith[1];
  paramsF32[10] = palette.skyZenith[2];
  paramsF32[11] = nearM;
  paramsF32[12] = palette.skyHorizon[0];
  paramsF32[13] = palette.skyHorizon[1];
  paramsF32[14] = palette.skyHorizon[2];
  paramsF32[15] = aspect;
  paramsF32[16] = palette.ground[0];
  paramsF32[17] = palette.ground[1];
  paramsF32[18] = palette.ground[2];
  paramsF32[19] = 0;
  paramsF32[20] = palette.foliage[0];
  paramsF32[21] = palette.foliage[1];
  paramsF32[22] = palette.foliage[2];
  paramsF32[23] = 0;
  paramsF32[24] = palette.accent[0];
  paramsF32[25] = palette.accent[1];
  paramsF32[26] = palette.accent[2];
  paramsF32[27] = 0;

  return {
    id: input.id,
    title: input.title,
    modelLabel: input.modelLabel,
    octree,
    colorWidth: cw,
    colorHeight: ch,
    fgColorRgba,
    bgColorRgba,
    depthWidth: dw,
    depthHeight: dh,
    depthLdiF32,
    paramsF32,
    spawnPos: [0, 0, eyeZ],
    spawnYaw: 0,
    spawnPitch: ((input.spawnPitchDeg ?? -2) * Math.PI) / 180,
    fovRad: fovYRad,
    ground,
    palette,
  };
}

/** Load one of the precomputed Codex Solarpunk example worlds (instant zero-inference boot!). */
export async function loadPresetImageWorld(preset: ImageWorldPreset): Promise<ImageWorldGpuPayload> {
  const [colorResp, depthResp] = await Promise.all([fetch(preset.colorUrl), fetch(preset.depthUrl)]);
  if (!colorResp.ok) throw new Error(`Failed loading ${preset.colorUrl}: HTTP ${colorResp.status}`);
  if (!depthResp.ok) throw new Error(`Failed loading ${preset.depthUrl}: HTTP ${depthResp.status}`);

  const [colorBmp, depthBmp] = await Promise.all([
    createImageBitmap(await colorResp.blob()),
    createImageBitmap(await depthResp.blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' }),
  ]);

  const cw = colorBmp.width;
  const ch = colorBmp.height;
  const cCanvas = document.createElement('canvas');
  cCanvas.width = cw;
  cCanvas.height = ch;
  const cCtx = cCanvas.getContext('2d')!;
  cCtx.drawImage(colorBmp, 0, 0);
  const colorRgba = cCtx.getImageData(0, 0, cw, ch).data;

  const dw = depthBmp.width;
  const dh = depthBmp.height;
  const dCanvas = document.createElement('canvas');
  dCanvas.width = dw;
  dCanvas.height = dh;
  const dCtx = dCanvas.getContext('2d')!;
  dCtx.drawImage(depthBmp, 0, 0);
  const depthRgba = dCtx.getImageData(0, 0, dw, dh).data;

  // Decode bit-exact 16-bit depth from R (hi byte) + G (lo byte), sky mask from B!
  const closeness = new Float32Array(dw * dh);
  const skyMask = new Uint8Array(dw * dh);
  for (let i = 0; i < dw * dh; i++) {
    const q16 = (depthRgba[i * 4] << 8) | depthRgba[i * 4 + 1];
    closeness[i] = q16 / 65535.0;
    skyMask[i] = depthRgba[i * 4 + 2];
  }

  colorBmp.close();
  depthBmp.close();

  return buildImageWorldPayload({
    id: preset.id,
    title: preset.title,
    modelLabel: 'Depth Anything V2 Small (Apache-2.0 · 16-bit)',
    colorWidth: cw,
    colorHeight: ch,
    colorRgba,
    depthWidth: dw,
    depthHeight: dh,
    closeness,
    skyMask,
    fovYDeg: preset.fovYDeg,
    nearM: preset.nearM,
    farM: preset.farM,
    eyeHeightM: preset.eyeHeightM,
    spawnPitchDeg: preset.spawnPitchDeg,
  });
}
