/**
 * Core 3D mathematics, geospatial coordinate frames (NAD83 / UTM Zone 10N RTC),
 * symmetric 3x3 eigendecomposition (Jacobi PCA), RANSAC plane fitting, and ray/frustum geometry.
 */

export type Vec3 = [number, number, number];
export type Vec4 = [number, number, number, number];

export interface AABB {
  min: Vec3;
  max: Vec3;
}

export interface Ray {
  origin: Vec3;
  dir: Vec3; // unit length
}

export interface ConstructionPlane {
  id: string;
  name: string;
  origin: Vec3;
  normal: Vec3; // unit length, oriented +Z when near-horizontal
  u: Vec3;      // orthonormal tangent 1
  v: Vec3;      // orthonormal tangent 2
  rmsErrorMm: number;
  inlierCount: number;
  slopeDeg: number;
  slopePct: number;
  extent: number;
}

export interface SurveyOrigin {
  crsName: string;
  epsg: string;
  easting: number;   // meters (Float64)
  northing: number;  // meters (Float64)
  elevation: number; // meters NAVD88 (Float64)
  siteLabel: string;
}

/** Real SoMa San Francisco survey anchor near Mach9's neighborhood (Howard St & 2nd St) */
export const SOMA_SURVEY_ORIGIN: SurveyOrigin = {
  crsName: 'NAD83 / UTM Zone 10N',
  epsg: 'EPSG:26910',
  easting: 552418.342,
  northing: 4181624.815,
  elevation: 12.48,
  siteLabel: 'SoMa Corridor · Howard & 2nd St, San Francisco, CA',
};

export function vec3(x = 0, y = 0, z = 0): Vec3 {
  return [x, y, z];
}

export function add3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function sub3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function scale3(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function len3(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function dist3(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export function norm3(a: Vec3): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]);
  if (l < 1e-12) return [0, 0, 1];
  return [a[0] / l, a[1] / l, a[2] / l];
}

export function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

/**
 * Emulated Double-Single (DF64) split for large-coordinate GPU shaders:
 * decomposes a JS Float64 into exact high + low Float32 parts.
 */
export function splitFloat64(value: number): [number, number] {
  const hi = Math.fround(value);
  const lo = Math.fround(value - hi);
  return [hi, lo];
}

/** Convert local RTC meters (X=East, Y=North, Z=Up) to full Float64 NAD83 UTM coordinates */
export function localToUtm(p: Vec3, origin: SurveyOrigin): Vec3 {
  return [origin.easting + p[0], origin.northing + p[1], origin.elevation + p[2]];
}

/** Column-major 4x4 matrix operations (WebGL convention, Z-up CAD world space) */
export function mat4Identity(): Float32Array {
  const m = new Float32Array(16);
  m[0] = 1; m[5] = 1; m[10] = 1; m[15] = 1;
  return m;
}

export function mat4Multiply(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4 + 0];
    const b1 = b[c * 4 + 1];
    const b2 = b[c * 4 + 2];
    const b3 = b[c * 4 + 3];
    out[c * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

export function mat4Perspective(fovRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / Math.max(aspect, 1e-4);
  m[5] = f;
  m[10] = (far + near) * nf;
  m[11] = -1;
  m[14] = 2 * far * near * nf;
  return m;
}

/** WebGPU [0, 1] clip-space perspective projection (near -> 0.0, far -> 1.0) */
export function mat4PerspectiveWebGPU(fovRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1 / (near - far);
  const m = new Float32Array(16);
  m[0] = f / Math.max(aspect, 1e-4);
  m[5] = f;
  m[10] = far * nf;
  m[11] = -1;
  m[14] = far * near * nf;
  return m;
}

/** WebGPU [0, 1] clip-space orthographic projection (near -> 0.0, far -> 1.0) */
export function mat4OrthoWebGPU(
  left: number,
  right: number,
  bottom: number,
  top: number,
  near: number,
  far: number,
): Float32Array {
  const m = new Float32Array(16);
  const lr = 1 / (left - right);
  const bt = 1 / (bottom - top);
  const nf = 1 / (near - far);
  m[0] = -2 * lr;
  m[5] = -2 * bt;
  m[10] = nf;
  m[12] = (left + right) * lr;
  m[13] = (top + bottom) * bt;
  m[14] = near * nf;
  m[15] = 1;
  return m;
}

/**
 * Gribb–Hartmann 6-plane frustum extraction for WebGPU [0, 1] clip-Z matrix (column-major).
 * Planes are normalized so `dot(plane.xyz, p) + plane.w >= 0` is inside the frustum.
 */
export function extractFrustumPlanesWebGPU(vp: Float32Array): Vec4[] {
  const r0: Vec4 = [vp[0], vp[4], vp[8], vp[12]];
  const r1: Vec4 = [vp[1], vp[5], vp[9], vp[13]];
  const r2: Vec4 = [vp[2], vp[6], vp[10], vp[14]];
  const r3: Vec4 = [vp[3], vp[7], vp[11], vp[15]];

  const normPlane = (p: Vec4): Vec4 => {
    const l = Math.hypot(p[0], p[1], p[2]) || 1;
    return [p[0] / l, p[1] / l, p[2] / l, p[3] / l];
  };

  return [
    normPlane([r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]]), // Left
    normPlane([r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]]), // Right
    normPlane([r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]]), // Bottom
    normPlane([r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]]), // Top
    normPlane([r2[0], r2[1], r2[2], r2[3]]),                                 // Near (z >= 0)
    normPlane([r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]]), // Far (z <= w)
  ];
}

export function mat4Ortho(
  left: number,
  right: number,
  bottom: number,
  top: number,
  near: number,
  far: number,
): Float32Array {
  const m = new Float32Array(16);
  const lr = 1 / (left - right);
  const bt = 1 / (bottom - top);
  const nf = 1 / (near - far);
  m[0] = -2 * lr;
  m[5] = -2 * bt;
  m[10] = 2 * nf;
  m[12] = (left + right) * lr;
  m[13] = (top + bottom) * bt;
  m[14] = (far + near) * nf;
  m[15] = 1;
  return m;
}

export function mat4LookAt(eye: Vec3, target: Vec3, up: Vec3): Float32Array {
  const z = norm3(sub3(eye, target));
  let x = cross3(up, z);
  if (len3(x) < 1e-6) {
    // Handle straight-down plan view cleanly
    x = cross3([0, 1, 0], z);
    if (len3(x) < 1e-6) x = [1, 0, 0];
  }
  x = norm3(x);
  const y = cross3(z, x);

  const m = new Float32Array(16);
  m[0] = x[0]; m[4] = x[1]; m[8]  = x[2]; m[12] = -dot3(x, eye);
  m[1] = y[0]; m[5] = y[1]; m[9]  = y[2]; m[13] = -dot3(y, eye);
  m[2] = z[0]; m[6] = z[1]; m[10] = z[2]; m[14] = -dot3(z, eye);
  m[3] = 0;    m[7] = 0;    m[11] = 0;    m[15] = 1;
  return m;
}

export function mat4Invert(m: Float32Array): Float32Array | null {
  const inv = new Float32Array(16);
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) return null;
  det = 1.0 / det;

  inv[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  inv[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  inv[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  inv[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  inv[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  inv[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  inv[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  inv[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  inv[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  inv[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  inv[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  inv[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  inv[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  inv[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  inv[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  inv[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return inv;
}

export function transformPoint4(m: Float32Array, p: Vec3): Vec4 {
  const x = p[0], y = p[1], z = p[2];
  return [
    m[0] * x + m[4] * y + m[8] * z + m[12],
    m[1] * x + m[5] * y + m[9] * z + m[13],
    m[2] * x + m[6] * y + m[10] * z + m[14],
    m[3] * x + m[7] * y + m[11] * z + m[15],
  ];
}

export function unprojectPoint(invVP: Float32Array, ndcX: number, ndcY: number, ndcZ: number): Vec3 {
  const c = transformPoint4(invVP, [ndcX, ndcY, ndcZ]);
  const w = Math.abs(c[3]) < 1e-12 ? 1 : c[3];
  return [c[0] / w, c[1] / w, c[2] / w];
}

/** Extract 6 normalized frustum planes (ax + by + cz + d >= 0 inside) from column-major VP matrix */
export function extractFrustumPlanes(vp: Float32Array): Vec4[] {
  const row = (r: number): Vec4 => [vp[r], vp[4 + r], vp[8 + r], vp[12 + r]];
  const r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
  const raw: Vec4[] = [
    [r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]], // left
    [r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]], // right
    [r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]], // bottom
    [r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]], // top
    [r3[0] + r2[0], r3[1] + r2[1], r3[2] + r2[2], r3[3] + r2[3]], // near
    [r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]], // far
  ];
  return raw.map((pl) => {
    const l = Math.hypot(pl[0], pl[1], pl[2]) || 1;
    return [pl[0] / l, pl[1] / l, pl[2] / l, pl[3] / l];
  });
}

export function aabbIntersectsFrustum(box: AABB, planes: Vec4[]): boolean {
  for (let i = 0; i < 6; i++) {
    const pl = planes[i];
    const px = pl[0] >= 0 ? box.max[0] : box.min[0];
    const py = pl[1] >= 0 ? box.max[1] : box.min[1];
    const pz = pl[2] >= 0 ? box.max[2] : box.min[2];
    if (pl[0] * px + pl[1] * py + pl[2] * pz + pl[3] < 0) return false;
  }
  return true;
}

export function aabbIntersectsAABB(a: AABB, b: AABB): boolean {
  return (
    a.min[0] <= b.max[0] && a.max[0] >= b.min[0] &&
    a.min[1] <= b.max[1] && a.max[1] >= b.min[1] &&
    a.min[2] <= b.max[2] && a.max[2] >= b.min[2]
  );
}

/** Build a deterministic orthonormal basis (u, v) for any unit normal */
export function buildOrthonormalBasis(normal: Vec3): { u: Vec3; v: Vec3 } {
  const n = norm3(normal);
  const ref: Vec3 = Math.abs(n[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  const u = norm3(cross3(ref, n));
  const v = cross3(n, u);
  return { u, v };
}

/** Construct a ConstructionPlane from 3 non-collinear points */
export function buildPlaneFrom3Points(p0: Vec3, p1: Vec3, p2: Vec3, name = '3-Point Plane'): ConstructionPlane | null {
  const e1 = sub3(p1, p0);
  const e2 = sub3(p2, p0);
  const cr = cross3(e1, e2);
  if (len3(cr) < 1e-6) return null;
  let normal = norm3(cr);
  if (normal[2] < 0) normal = scale3(normal, -1);
  const origin: Vec3 = [
    (p0[0] + p1[0] + p2[0]) / 3,
    (p0[1] + p1[1] + p2[1]) / 3,
    (p0[2] + p1[2] + p2[2]) / 3,
  ];
  const { u, v } = buildOrthonormalBasis(normal);
  const cosSlope = clamp(Math.abs(normal[2]), 0, 1);
  const slopeDeg = (Math.acos(cosSlope) * 180) / Math.PI;
  const slopePct = cosSlope > 1e-4 ? Math.tan((slopeDeg * Math.PI) / 180) * 100 : 999;
  const extent = Math.max(4, Math.min(24, Math.max(dist3(p0, p1), dist3(p1, p2), dist3(p0, p2)) * 1.4));
  return {
    id: `plane-${Date.now()}`,
    name,
    origin,
    normal,
    u,
    v,
    rmsErrorMm: 0,
    inlierCount: 3,
    slopeDeg,
    slopePct,
    extent,
  };
}

/**
 * Exact Jacobi eigendecomposition for a 3x3 real symmetric matrix.
 * Returns eigenvalues sorted descending (lambda0 >= lambda1 >= lambda2) with matching unit eigenvectors.
 */
export function eigenSymmetric3x3(
  m00: number, m01: number, m02: number,
  m11: number, m12: number, m22: number,
): { values: [number, number, number]; vectors: [Vec3, Vec3, Vec3] } {
  const a = [
    [m00, m01, m02],
    [m01, m11, m12],
    [m02, m12, m22],
  ];
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];

  for (let iter = 0; iter < 24; iter++) {
    // Find largest off-diagonal element
    let p = 0, q = 1;
    let maxOff = Math.abs(a[0][1]);
    if (Math.abs(a[0][2]) > maxOff) { maxOff = Math.abs(a[0][2]); p = 0; q = 2; }
    if (Math.abs(a[1][2]) > maxOff) { maxOff = Math.abs(a[1][2]); p = 1; q = 2; }
    if (maxOff < 1e-12) break;

    const app = a[p][p];
    const aqq = a[q][q];
    const apq = a[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;

    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = 0;
    a[q][p] = 0;

    const r = 3 - p - q;
    const arp = a[r][p];
    const arq = a[r][q];
    a[r][p] = a[p][r] = c * arp - s * arq;
    a[r][q] = a[q][r] = s * arp + c * arq;

    for (let i = 0; i < 3; i++) {
      const vip = v[i][p];
      const viq = v[i][q];
      v[i][p] = c * vip - s * viq;
      v[i][q] = s * vip + c * viq;
    }
  }

  const pairs: Array<{ val: number; vec: Vec3 }> = [0, 1, 2].map((i) => ({
    val: a[i][i],
    vec: norm3([v[0][i], v[1][i], v[2][i]]),
  }));
  pairs.sort((x, y) => y.val - x.val);
  return {
    values: [pairs[0].val, pairs[1].val, pairs[2].val],
    vectors: [pairs[0].vec, pairs[1].vec, pairs[2].vec],
  };
}

/**
 * Compute PCA of a flat XYZ point list [x0,y0,z0, x1,y1,z1, ...].
 * vectors[0] = primary direction (edge/line tangent), vectors[2] = surface normal.
 */
export function computePCA(pts: number[]): {
  centroid: Vec3;
  values: [number, number, number];
  vectors: [Vec3, Vec3, Vec3];
} {
  const n = Math.floor(pts.length / 3);
  if (n === 0) {
    return {
      centroid: [0, 0, 0],
      values: [0, 0, 0],
      vectors: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    };
  }
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < n; i++) {
    cx += pts[i * 3];
    cy += pts[i * 3 + 1];
    cz += pts[i * 3 + 2];
  }
  cx /= n; cy /= n; cz /= n;

  let c00 = 0, c01 = 0, c02 = 0, c11 = 0, c12 = 0, c22 = 0;
  for (let i = 0; i < n; i++) {
    const dx = pts[i * 3] - cx;
    const dy = pts[i * 3 + 1] - cy;
    const dz = pts[i * 3 + 2] - cz;
    c00 += dx * dx; c01 += dx * dy; c02 += dx * dz;
    c11 += dy * dy; c12 += dy * dz; c22 += dz * dz;
  }
  const invN = 1 / n;
  const eig = eigenSymmetric3x3(c00 * invN, c01 * invN, c02 * invN, c11 * invN, c12 * invN, c22 * invN);
  return { centroid: [cx, cy, cz], ...eig };
}

/**
 * RANSAC best-fit plane on noisy LiDAR points + final least-squares PCA refinement on inliers.
 */
export function fitPlaneRansac(
  pts: number[],
  inlierThresholdM = 0.035,
  iterations = 120,
  name = 'RANSAC Fitted Plane',
): ConstructionPlane | null {
  const n = Math.floor(pts.length / 3);
  if (n < 6) return null;

  // Deterministic PRNG for reproducible engineering results
  let seed = 0x5f3759df ^ n;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0x100000000;
  };

  let bestNormal: Vec3 = [0, 0, 1];
  let bestOrigin: Vec3 = [0, 0, 0];
  let bestCount = -1;

  for (let it = 0; it < iterations; it++) {
    const i0 = Math.floor(rand() * n);
    const i1 = Math.floor(rand() * n);
    const i2 = Math.floor(rand() * n);
    if (i0 === i1 || i1 === i2 || i0 === i2) continue;

    const p0: Vec3 = [pts[i0 * 3], pts[i0 * 3 + 1], pts[i0 * 3 + 2]];
    const p1: Vec3 = [pts[i1 * 3], pts[i1 * 3 + 1], pts[i1 * 3 + 2]];
    const p2: Vec3 = [pts[i2 * 3], pts[i2 * 3 + 1], pts[i2 * 3 + 2]];
    const cr = cross3(sub3(p1, p0), sub3(p2, p0));
    const l = len3(cr);
    if (l < 1e-5) continue;
    const nx = cr[0] / l, ny = cr[1] / l, nz = cr[2] / l;
    const d = -(nx * p0[0] + ny * p0[1] + nz * p0[2]);

    let count = 0;
    for (let i = 0; i < n; i++) {
      const dist = Math.abs(nx * pts[i * 3] + ny * pts[i * 3 + 1] + nz * pts[i * 3 + 2] + d);
      if (dist <= inlierThresholdM) count++;
    }
    if (count > bestCount) {
      bestCount = count;
      bestNormal = [nx, ny, nz];
      bestOrigin = p0;
    }
  }

  if (bestCount < 4) return null;

  // Gather inliers and refine with exact PCA least-squares plane
  const dBest = -dot3(bestNormal, bestOrigin);
  const inliers: number[] = [];
  for (let i = 0; i < n; i++) {
    const x = pts[i * 3], y = pts[i * 3 + 1], z = pts[i * 3 + 2];
    if (Math.abs(bestNormal[0] * x + bestNormal[1] * y + bestNormal[2] * z + dBest) <= inlierThresholdM) {
      inliers.push(x, y, z);
    }
  }

  const pca = computePCA(inliers);
  let normal = pca.vectors[2]; // smallest eigenvalue = normal
  if (normal[2] < 0) normal = scale3(normal, -1);
  const origin = pca.centroid;

  // Compute exact RMS residual in millimeters
  const m = Math.floor(inliers.length / 3);
  let sqSum = 0;
  for (let i = 0; i < m; i++) {
    const dx = inliers[i * 3] - origin[0];
    const dy = inliers[i * 3 + 1] - origin[1];
    const dz = inliers[i * 3 + 2] - origin[2];
    const err = dx * normal[0] + dy * normal[1] + dz * normal[2];
    sqSum += err * err;
  }
  const rmsErrorMm = Math.sqrt(sqSum / Math.max(1, m)) * 1000;
  const { u, v } = buildOrthonormalBasis(normal);
  const cosSlope = clamp(Math.abs(normal[2]), 0, 1);
  const slopeDeg = (Math.acos(cosSlope) * 180) / Math.PI;
  const slopePct = cosSlope > 1e-4 ? Math.tan((slopeDeg * Math.PI) / 180) * 100 : 999;

  return {
    id: `ransac-${Date.now()}`,
    name,
    origin,
    normal,
    u,
    v,
    rmsErrorMm,
    inlierCount: m,
    slopeDeg,
    slopePct,
    extent: 8.5,
  };
}

/** Intersect ray with plane, returning null if parallel or behind ray origin */
export function intersectRayPlane(ray: Ray, origin: Vec3, normal: Vec3): Vec3 | null {
  const denom = dot3(ray.dir, normal);
  if (Math.abs(denom) < 1e-6) return null;
  const t = dot3(sub3(origin, ray.origin), normal) / denom;
  if (t < 0) return null;
  return add3(ray.origin, scale3(ray.dir, t));
}

/** Project point onto a construction plane */
export function projectPointToPlane(p: Vec3, plane: ConstructionPlane): Vec3 {
  const d = dot3(sub3(p, plane.origin), plane.normal);
  return sub3(p, scale3(plane.normal, d));
}

/** Compute area of a 3D polygon by projecting onto its Newell average normal */
export function computePolygonArea3D(vertices: Vec3[]): number {
  const n = vertices.length;
  if (n < 3) return 0;
  let nx = 0, ny = 0, nz = 0;
  for (let i = 0; i < n; i++) {
    const cur = vertices[i];
    const nxt = vertices[(i + 1) % n];
    nx += (cur[1] - nxt[1]) * (cur[2] + nxt[2]);
    ny += (cur[2] - nxt[2]) * (cur[0] + nxt[0]);
    nz += (cur[0] - nxt[0]) * (cur[1] + nxt[1]);
  }
  const nLen = Math.hypot(nx, ny, nz);
  if (nLen < 1e-8) return 0;
  const unitN: Vec3 = [nx / nLen, ny / nLen, nz / nLen];
  const { u, v } = buildOrthonormalBasis(unitN);
  const o = vertices[0];
  let area2 = 0;
  for (let i = 0; i < n; i++) {
    const a = sub3(vertices[i], o);
    const b = sub3(vertices[(i + 1) % n], o);
    const ax = dot3(a, u), ay = dot3(a, v);
    const bx = dot3(b, u), by = dot3(b, v);
    area2 += ax * by - bx * ay;
  }
  return Math.abs(area2) * 0.5;
}

/** Compute azimuth bearing in degrees clockwise from +Y (North) */
export function computeAzimuthDeg(a: Vec3, b: Vec3): number {
  const dx = b[0] - a[0]; // East
  const dy = b[1] - a[1]; // North
  const deg = (Math.atan2(dx, dy) * 180) / Math.PI;
  return (deg + 360) % 360;
}
