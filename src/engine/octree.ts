import {
  type AABB,
  type Vec3,
  type Vec4,
  aabbIntersectsAABB,
  aabbIntersectsFrustum,
  clamp,
} from './math';

export interface OctreeNode {
  id: number;
  bounds: AABB;
  center: Vec3;
  radius: number;
  offset: number; // starting point index in reordered typed arrays
  count: number;  // number of points in this leaf cell
  depth: number;
}

export interface PointCloudData {
  count: number;
  positions: Float32Array; // 3 * count (local RTC meters: X=East, Y=North, Z=Up)
  rgba: Uint8Array;        // 4 * count (R, G, B, ASPRS class)
  intensity: Uint8Array;   // count (0..255)
  bounds: AABB;
  nodes: OctreeNode[];
  gridDims: [number, number, number];
  sourceName: string;
}

export interface DrawChunk {
  node: OctreeNode;
  drawCount: number;
  screenRadiusPx: number;
}

/**
 * Spatial Octree / Adaptive Grid-Hierarchy Builder.
 * Reorders point buffers in O(N) via counting sort into spatially coherent chunks,
 * then applies a deterministic prime-stride permutation inside each chunk so drawing
 * any prefix `0..drawCount` yields a uniform continuous LOD subsample with zero popping.
 */
export function buildSpatialOctree(
  positionsIn: Float32Array,
  rgbaIn: Uint8Array,
  intensityIn: Uint8Array,
  sourceName: string,
): PointCloudData {
  const count = Math.floor(positionsIn.length / 3);
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let i = 0; i < count; i++) {
    const x = positionsIn[i * 3];
    const y = positionsIn[i * 3 + 1];
    const z = positionsIn[i * 3 + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }

  const eps = 1e-3;
  const spanX = Math.max(eps, maxX - minX);
  const spanY = Math.max(eps, maxY - minY);
  const spanZ = Math.max(eps, maxZ - minZ);

  // Adaptive spatial octree-equivalent partitioning: 8 x 6 x 3 = 144 spatial cells
  // (dense horizontally along the street corridor, 3 vertical strata: ground/curb, street/facade, wires/roof)
  const gx = 8, gy = 6, gz = 3;
  const totalCells = gx * gy * gz;
  const cellCounts = new Uint32Array(totalCells);
  const pointCell = new Uint16Array(count);

  const invX = gx / spanX;
  const invY = gy / spanY;
  const invZ = gz / spanZ;

  for (let i = 0; i < count; i++) {
    const cx = Math.min(gx - 1, Math.max(0, Math.floor((positionsIn[i * 3] - minX) * invX)));
    const cy = Math.min(gy - 1, Math.max(0, Math.floor((positionsIn[i * 3 + 1] - minY) * invY)));
    const cz = Math.min(gz - 1, Math.max(0, Math.floor((positionsIn[i * 3 + 2] - minZ) * invZ)));
    const cid = (cz * gy + cy) * gx + cx;
    pointCell[i] = cid;
    cellCounts[cid]++;
  }

  const cellOffsets = new Uint32Array(totalCells);
  let running = 0;
  for (let c = 0; c < totalCells; c++) {
    cellOffsets[c] = running;
    running += cellCounts[c];
  }

  // Track tight per-cell bounds and permute into contiguous cell slices using prime-stride LOD ordering
  const positions = new Float32Array(count * 3);
  const rgba = new Uint8Array(count * 4);
  const intensity = new Uint8Array(count);

  const cellCursor = new Uint32Array(totalCells);
  const cellMinX = new Float32Array(totalCells).fill(Infinity);
  const cellMinY = new Float32Array(totalCells).fill(Infinity);
  const cellMinZ = new Float32Array(totalCells).fill(Infinity);
  const cellMaxX = new Float32Array(totalCells).fill(-Infinity);
  const cellMaxY = new Float32Array(totalCells).fill(-Infinity);
  const cellMaxZ = new Float32Array(totalCells).fill(-Infinity);

  // Pick a coprime step per cell for progressive uniform spatial subsampling
  const cellSteps = new Uint32Array(totalCells);
  for (let c = 0; c < totalCells; c++) {
    const n = cellCounts[c];
    if (n <= 2) {
      cellSteps[c] = 1;
    } else {
      // Golden-ratio coprime step for maximal spatial uniformity in any prefix 0..k
      let step = Math.max(1, Math.floor(n * 0.61803398875)) | 1;
      while (gcd(step, n) !== 1) step += 2;
      cellSteps[c] = step;
    }
  }

  for (let i = 0; i < count; i++) {
    const cid = pointCell[i];
    const n = cellCounts[cid];
    const k = cellCursor[cid]++;
    // Place k-th point at (k * step) % n inside the cell slice
    const localSlot = (k * cellSteps[cid]) % n;
    const dst = cellOffsets[cid] + localSlot;

    const x = positionsIn[i * 3];
    const y = positionsIn[i * 3 + 1];
    const z = positionsIn[i * 3 + 2];

    positions[dst * 3] = x;
    positions[dst * 3 + 1] = y;
    positions[dst * 3 + 2] = z;

    rgba[dst * 4] = rgbaIn[i * 4];
    rgba[dst * 4 + 1] = rgbaIn[i * 4 + 1];
    rgba[dst * 4 + 2] = rgbaIn[i * 4 + 2];
    rgba[dst * 4 + 3] = rgbaIn[i * 4 + 3];
    intensity[dst] = intensityIn[i];

    if (x < cellMinX[cid]) cellMinX[cid] = x; if (x > cellMaxX[cid]) cellMaxX[cid] = x;
    if (y < cellMinY[cid]) cellMinY[cid] = y; if (y > cellMaxY[cid]) cellMaxY[cid] = y;
    if (z < cellMinZ[cid]) cellMinZ[cid] = z; if (z > cellMaxZ[cid]) cellMaxZ[cid] = z;
  }

  const nodes: OctreeNode[] = [];
  for (let c = 0; c < totalCells; c++) {
    const n = cellCounts[c];
    if (n === 0) continue;
    const cx = (cellMinX[c] + cellMaxX[c]) * 0.5;
    const cy = (cellMinY[c] + cellMaxY[c]) * 0.5;
    const cz = (cellMinZ[c] + cellMaxZ[c]) * 0.5;
    const rad = Math.hypot(cellMaxX[c] - cx, cellMaxY[c] - cy, cellMaxZ[c] - cz);
    nodes.push({
      id: c,
      bounds: {
        min: [cellMinX[c], cellMinY[c], cellMinZ[c]],
        max: [cellMaxX[c], cellMaxY[c], cellMaxZ[c]],
      },
      center: [cx, cy, cz],
      radius: Math.max(0.05, rad),
      offset: cellOffsets[c],
      count: n,
      depth: 3,
    });
  }

  return {
    count,
    positions,
    rgba,
    intensity,
    bounds: { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
    nodes,
    gridDims: [gx, gy, gz],
    sourceName,
  };
}

function gcd(a: number, b: number): number {
  while (b !== 0) {
    const t = b;
    b = a % b;
    a = t;
  }
  return a;
}

/**
 * Frustum-cull octree nodes, intersect with optional clip box, and distribute
 * the frame's point budget according to each node's projected screen-space radius.
 */
export function selectVisibleLODChunks(
  cloud: PointCloudData,
  frustumPlanes: Vec4[],
  eyePos: Vec3,
  viewportHeightPx: number,
  fovRad: number,
  pointBudget: number,
  clipBox: AABB | null,
): { chunks: DrawChunk[]; visibleNodes: number; culledNodes: number; totalDrawn: number } {
  const projScale = viewportHeightPx / (2 * Math.tan(fovRad * 0.5));
  const candidates: Array<{ node: OctreeNode; weight: number; screenRad: number }> = [];
  let culledNodes = 0;

  for (let i = 0; i < cloud.nodes.length; i++) {
    const node = cloud.nodes[i];
    if (clipBox && !aabbIntersectsAABB(node.bounds, clipBox)) {
      culledNodes++;
      continue;
    }
    if (!aabbIntersectsFrustum(node.bounds, frustumPlanes)) {
      culledNodes++;
      continue;
    }
    const dist = Math.max(0.5, Math.hypot(
      node.center[0] - eyePos[0],
      node.center[1] - eyePos[1],
      node.center[2] - eyePos[2],
    ) - node.radius * 0.65);
    const screenRad = (node.radius / dist) * projScale;
    // Screen-area weighted importance so close hero geometry keeps 100% density
    const weight = Math.pow(clamp(screenRad / 24, 0.25, 32), 1.35) * node.count;
    candidates.push({ node, weight, screenRad });
  }

  // Sort nearest / largest projected nodes first
  candidates.sort((a, b) => b.screenRad - a.screenRad);

  let totalAvailable = 0;
  let totalWeight = 0;
  for (const c of candidates) {
    totalAvailable += c.node.count;
    totalWeight += c.weight;
  }

  const chunks: DrawChunk[] = [];
  let totalDrawn = 0;

  if (totalAvailable <= pointBudget) {
    for (const c of candidates) {
      chunks.push({ node: c.node, drawCount: c.node.count, screenRadiusPx: c.screenRad });
      totalDrawn += c.node.count;
    }
  } else {
    let remainingBudget = pointBudget;
    let remainingWeight = totalWeight;
    for (const c of candidates) {
      if (remainingBudget <= 0) break;
      const share = Math.round((c.weight / Math.max(1e-6, remainingWeight)) * remainingBudget);
      const drawCount = Math.min(c.node.count, Math.max(64, share), remainingBudget);
      chunks.push({ node: c.node, drawCount, screenRadiusPx: c.screenRad });
      totalDrawn += drawCount;
      remainingBudget -= drawCount;
      remainingWeight -= c.weight;
    }
  }

  return {
    chunks,
    visibleNodes: candidates.length,
    culledNodes,
    totalDrawn,
  };
}

/**
 * Fast spatial radius query against the octree for CAD snapping, RANSAC plane fitting,
 * PCA curb-edge extraction, and overhead wire clearance checks.
 * Returns flat XYZ triples [x0,y0,z0, ...] and optional point indices.
 */
export function queryPointsInRadius(
  cloud: PointCloudData,
  center: Vec3,
  radius: number,
  maxPoints = 600,
  classFilter?: Set<number>,
): { xyz: number[]; indices: number[] } {
  const qBox: AABB = {
    min: [center[0] - radius, center[1] - radius, center[2] - radius],
    max: [center[0] + radius, center[1] + radius, center[2] + radius],
  };
  const r2 = radius * radius;
  const xyz: number[] = [];
  const indices: number[] = [];
  const pos = cloud.positions;
  const rgba = cloud.rgba;

  for (let n = 0; n < cloud.nodes.length; n++) {
    const node = cloud.nodes[n];
    if (!aabbIntersectsAABB(node.bounds, qBox)) continue;

    // Because points inside each cell are prime-stride shuffled, striding gives an unbiased spatial sample!
    const stride = node.count > 12000 ? Math.floor(node.count / 12000) : 1;
    const end = node.offset + node.count;
    for (let i = node.offset; i < end; i += stride) {
      if (classFilter && !classFilter.has(rgba[i * 4 + 3])) continue;
      const x = pos[i * 3];
      const y = pos[i * 3 + 1];
      const z = pos[i * 3 + 2];
      const dx = x - center[0];
      const dy = y - center[1];
      const dz = z - center[2];
      if (dx * dx + dy * dy + dz * dz <= r2) {
        xyz.push(x, y, z);
        indices.push(i);
        if (indices.length >= maxPoints) return { xyz, indices };
      }
    }
  }
  return { xyz, indices };
}

/**
 * Query points within a corridor cross-section slice for live 2D engineering profile rendering.
 * Slice plane passes through `sliceOrigin` with unit normal `sliceNormal` and half-thickness `halfThick`.
 */
export function extractCrossSectionSlice(
  cloud: PointCloudData,
  slicePos: number,
  axis: 'x' | 'y',
  halfThickness: number,
  maxSamples = 18000,
): { lateral: Float32Array; elevation: Float32Array; classes: Uint8Array; count: number; minLat: number; maxLat: number; minZ: number; maxZ: number } {
  const latArr: number[] = [];
  const zArr: number[] = [];
  const clsArr: number[] = [];
  let minLat = Infinity, maxLat = -Infinity, minZ = Infinity, maxZ = -Infinity;

  const lo = slicePos - halfThickness;
  const hi = slicePos + halfThickness;
  const pos = cloud.positions;
  const rgba = cloud.rgba;

  for (let n = 0; n < cloud.nodes.length; n++) {
    const node = cloud.nodes[n];
    const nLo = axis === 'x' ? node.bounds.min[0] : node.bounds.min[1];
    const nHi = axis === 'x' ? node.bounds.max[0] : node.bounds.max[1];
    if (nHi < lo || nLo > hi) continue;

    const end = node.offset + node.count;
    for (let i = node.offset; i < end; i++) {
      const coord = axis === 'x' ? pos[i * 3] : pos[i * 3 + 1];
      if (coord >= lo && coord <= hi) {
        const lat = axis === 'x' ? pos[i * 3 + 1] : pos[i * 3];
        const z = pos[i * 3 + 2];
        latArr.push(lat);
        zArr.push(z);
        clsArr.push(rgba[i * 4 + 3]);
        if (lat < minLat) minLat = lat;
        if (lat > maxLat) maxLat = lat;
        if (z < minZ) minZ = z;
        if (z > maxZ) maxZ = z;
        if (latArr.length >= maxSamples) break;
      }
    }
    if (latArr.length >= maxSamples) break;
  }

  return {
    lateral: new Float32Array(latArr),
    elevation: new Float32Array(zArr),
    classes: new Uint8Array(clsArr),
    count: latArr.length,
    minLat: isFinite(minLat) ? minLat : -20,
    maxLat: isFinite(maxLat) ? maxLat : 20,
    minZ: isFinite(minZ) ? minZ : -1,
    maxZ: isFinite(maxZ) ? maxZ : 10,
  };
}
