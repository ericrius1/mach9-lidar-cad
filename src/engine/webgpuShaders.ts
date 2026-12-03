/**
 * Pure WebGPU WGSL Compute & Render Shaders (Phase 1: 8B/12B SoA + Subgroups + 2-Level Hi-Z)
 *
 * Implements:
 *   1. GENERATE_WGSL       — One-time GPU compute materialization of up to 2.0 BILLION resident points
 *                            into 8 B/pt (Phi + AN) or 12 B/pt (Phi + Plo + AN) SoA buffers in R3 order.
 *   2. HIZ_WGSL            — 2-level conservative MIN Hi-Z depth pyramid (4x4 -> 16x16) from depthBuf (<0.08 ms).
 *   3. CULL_WGSL           — 6-plane Gribb-Hartmann frustum + slice + Hi-Z occlusion culling + R3 prefix LOD.
 *   4. makeRasterDepthWgsl — Indirect compute depth rasterizer with optional `enable subgroups;` warp
 *                            coalescing (32->1 + pairwise 2->1 dedup) & early-Z atomicLoad rejection.
 *   5. RASTER_ID_WGSL      — Portable 7-binding visibility ID + PixelHit G-buffer writer (winners only!).
 *   6. RESOLVE_WGSL        — Fullscreen resolve: bounded EDL, live Solarpunk show, mirror lagoon, ±60mm heatmap.
 *   7. SPLAT_*_WGSL        — Unified 2D Gaussian Surfel (order-independent EWA) from the same GPU store.
 *   8. QUERY_WGSL          — GPU radius & cross-section slab point query (7 bindings, exact 10/20-bit positions).
 *   9. CAD_OVERLAY_WGSL    — Depth-tested 3D CAD polylines, distance/clearance leaders, plane grid.
 */

export const COMMON_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

// Zero-denormal 48-byte BatchHeader (16-byte aligned: origin(12)+u32(4), extent(12)+u32(4), 4x4B)
struct BatchHeader {
  origin: vec3f,
  startInShard: u32,
  extent: vec3f,
  count: u32,
  spacing: f32,
  subMeta: u32,    // low 16 = subIdx (0..65535), high 16 = subCnt (1..65535)
  typeFlags: u32,  // 0..7 = shard/arena, 8..15 = primType, bit 16 = tiledX, 17..23 = level
  primIndex: u32,
};

// 64-byte sparse HLOD VirtualNode for 5.0B-point city-scale octree (16-byte aligned, zero denormals!)
struct VirtualNode {
  origin: vec3f,
  parentIdx: u32,
  extent: vec3f,
  primAndLevel: u32, // 0..15 = primIdx, 16..23 = level, 24 = isLeaf
  spacing: f32,
  parentSpacing: f32,
  childFirst: u32,
  childCount: u32,
  uvU: u32,          // low 16 = u0, high 16 = u1
  uvV: u32,          // low 16 = v0, high 16 = v1
  morton: u32,
  count: u32,
};

struct PrimRecord {
  info: vec4u, // x = primType, y = matId, z = asprsClass, w = pad
  p0: vec4f,
  p1: vec4f,
  p2: vec4f,
};

struct VisBatch {
  batchIdx: u32,  // resident batchIdx OR virtual slotIdx
  drawCount: u32,
  flags: u32,     // bit 0 = usePlo (20-bit), bit 1 = near2x2Splat
  wonDepth: u32,  // written by rasterDepth (1 if any point passed early-Z); rasterId skips if 0!
};

struct PixelHit {
  id: u32,      // 1-indexed point/slot id ((batchOrSlot << 13 | localIdx) + 1), 0 = sky
  an: u32,      // packed 32-bit AN: R5|G5<<5|B5<<10|octNx5<<15|octNy5<<20|mat4<<25|clsIdx3<<29
  uplight: u32, // bits 0..1 = uplight2, bits 16..31 = frameTag (eliminates 41 MB clearBuffer(winGbuf)!)
  depthU: u32,  // inverted zKey
  wx: f32,
  wy: f32,
  wz: f32,
  linDepth: f32,
};

// Exact 480 bytes = 30 x vec4 (16-byte WGSL aligned!)
struct FrameUniforms {
  viewProj: mat4x4f,         // 0..15:   camera-relative VP (eye at origin)
  invViewProj: mat4x4f,      // 16..31:  inverse camera-relative VP
  prevViewProj: mat4x4f,     // 32..47:  previous frame camera-relative VP for Hi-Z reprojection
  frustum: array<vec4f, 6>,  // 48..71:  6 Gribb-Hartmann planes in local CAD coords
  camPosAndTime: vec4f,      // 72..75:  xyz = camPos, w = time
  prevCamAndHiz: vec4f,      // 76..79:  xyz = prevCamPos, w = hizActive (1.0 when valid & enabled)
  utmOriginAndJitter: vec4f, // 80..83:  xyz = utmOrigin, w = simulateFloat32Jitter
  screenAndLod: vec4f,       // 84..87:  x = width, y = height, z = projScaleY, w = lodDensity
  flags0: vec4u,             // 88..91:  x = colorMode | (frameTag<<16), y = edlEnabled, z = lodEnabled, w = holeFillEnabled
  flags1: vec4u,             // 92..95:  x = sliceEnabled, y = sliceAxis, z = totalBatches, w = hasActivePlane
  sliceAndEdl: vec4f,        // 96..99:  x = slicePos, y = sliceHalfThick, z = edlStrength, w = hasPlo (1.0 or 0.0)
  planeOriginAndTol: vec4f,  // 100..103: xyz = plane.origin, w = toleranceM (0.06)
  planeNormalAndPad: vec4f,  // 104..107: xyz = plane.normal, w = pad
  clipMin: vec4f,            // 108..111: xyz = clipMin, w = clipEnabled
  clipMax: vec4f,            // 112..115: xyz = clipMax, w = pad
  hizDims: vec4u,            // 116..119: x = h1W, y = h1H, z = h2W, w = h2H
};

fn hashU(x0: u32) -> u32 {
  var x = x0;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

fn hashF(x: u32) -> f32 {
  return f32(hashU(x)) * 2.3283064365e-10;
}

fn hash12(p: vec2f) -> f32 {
  var p3 = fract(vec3f(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn noise2(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash12(i);
  let b = hash12(i + vec2f(1.0, 0.0));
  let c = hash12(i + vec2f(0.0, 1.0));
  let d = hash12(i + vec2f(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2(p0: vec2f) -> f32 {
  var p = p0;
  var v = 0.0;
  var a = 0.5;
  for (var i = 0; i < 3; i++) {
    v += a * noise2(p);
    p = p * 2.03 + vec2f(17.1, 31.7);
    a *= 0.5;
  }
  return v;
}

// Compact 3-bit ASPRS class mapping (fits inside 32-bit packed AN word!)
fn asprsToCls3(cls: u32) -> u32 {
  if (cls == 2u)  { return 1u; }
  if (cls == 5u)  { return 2u; }
  if (cls == 6u)  { return 3u; }
  if (cls == 11u) { return 4u; }
  if (cls == 14u) { return 5u; }
  if (cls == 17u) { return 6u; }
  return 0u;
}

fn cls3ToAsprs(idx: u32) -> u32 {
  var lut = array<u32, 8>(1u, 2u, 5u, 6u, 11u, 14u, 17u, 1u);
  return lut[idx & 7u];
}

// 10-bit octahedral normal encode/decode (5+5 bits inside 32-bit AN word -> ~2.2 deg precision!)
fn encodeOctNormal10(nIn: vec3f) -> u32 {
  var n = nIn / max(abs(nIn.x) + abs(nIn.y) + abs(nIn.z), 1e-6);
  if (n.z < 0.0) {
    let sx = select(-1.0, 1.0, n.x >= 0.0);
    let sy = select(-1.0, 1.0, n.y >= 0.0);
    let ox = (1.0 - abs(n.y)) * sx;
    let oy = (1.0 - abs(n.x)) * sy;
    n.x = ox;
    n.y = oy;
  }
  let qx = u32(clamp(round((n.x * 0.5 + 0.5) * 31.0), 0.0, 31.0));
  let qy = u32(clamp(round((n.y * 0.5 + 0.5) * 31.0), 0.0, 31.0));
  return qx | (qy << 5u);
}

fn decodeOctNormal10(packed10: u32) -> vec3f {
  let ox = f32(packed10 & 31u) * (2.0 / 31.0) - 1.0;
  let oy = f32((packed10 >> 5u) & 31u) * (2.0 / 31.0) - 1.0;
  var n = vec3f(ox, oy, 1.0 - abs(ox) - abs(oy));
  if (n.z < 0.0) {
    let sx = select(-1.0, 1.0, n.x >= 0.0);
    let sy = select(-1.0, 1.0, n.y >= 0.0);
    let nx = (1.0 - abs(n.y)) * sx;
    let ny = (1.0 - abs(n.x)) * sy;
    n.x = nx;
    n.y = ny;
  }
  return normalize(n);
}

fn packAN(rgb: vec3f, n: vec3f, matId: u32, asprsCls: u32) -> u32 {
  let r5 = u32(clamp(round(rgb.x * 31.0), 0.0, 31.0));
  let g5 = u32(clamp(round(rgb.y * 31.0), 0.0, 31.0));
  let b5 = u32(clamp(round(rgb.z * 31.0), 0.0, 31.0));
  let oct10 = encodeOctNormal10(n);
  let cls3 = asprsToCls3(asprsCls);
  return r5 | (g5 << 5u) | (b5 << 10u) | (oct10 << 15u) | ((matId & 15u) << 25u) | ((cls3 & 7u) << 29u);
}

fn unpackRgb(an: u32) -> vec3f {
  return vec3f(
    f32(an & 31u) * (1.0 / 31.0),
    f32((an >> 5u) & 31u) * (1.0 / 31.0),
    f32((an >> 10u) & 31u) * (1.0 / 31.0),
  );
}

fn unpackNormal(an: u32) -> vec3f {
  return decodeOctNormal10((an >> 15u) & 1023u);
}

fn unpackMatId(an: u32) -> u32 {
  return (an >> 25u) & 15u;
}

fn unpackAsprs(an: u32) -> u32 {
  return cls3ToAsprs((an >> 29u) & 7u);
}

// Unbiased 10-bit coarse decode: cell-center (q10 + 0.5)/1024 matches >>10 truncation with half-cell max error!
fn decodePosCoarse(origin: vec3f, extent: vec3f, phi: u32) -> vec3f {
  let qx = (f32(phi & 1023u) + 0.5) * (1.0 / 1024.0);
  let qy = (f32((phi >> 10u) & 1023u) + 0.5) * (1.0 / 1024.0);
  let qz = (f32((phi >> 20u) & 1023u) + 0.5) * (1.0 / 1024.0);
  return origin + vec3f(qx, qy, qz) * extent;
}

fn decodePosFine(origin: vec3f, extent: vec3f, phi: u32, plo: u32) -> vec3f {
  let qx = ((phi & 1023u) << 10u) | (plo & 1023u);
  let qy = (((phi >> 10u) & 1023u) << 10u) | ((plo >> 10u) & 1023u);
  let qz = (((phi >> 20u) & 1023u) << 10u) | ((plo >> 20u) & 1023u);
  const INV20: f32 = 1.0 / 1048575.0;
  return origin + vec3f(f32(qx) * INV20, f32(qy) * INV20, f32(qz) * INV20) * extent;
}

fn applyJitterIfEnabled(pos: vec3f, utmAndFlag: vec4f) -> vec3f {
  if (utmAndFlag.w < 0.5) {
    return pos;
  }
  let ulp = exp2(floor(log2(max(abs(utmAndFlag.xyz), vec3f(1.0)))) - 23.0);
  return floor(pos / ulp + 0.5) * ulp;
}

fn lineAt(d: f32, r: f32, w: f32) -> f32 {
  let x = (d - r) / w;
  return exp(-x * x);
}

fn flowerOfLife(q: vec2f, a: f32, w: f32) -> f32 {
  let c = floor(vec2f(q.x - q.y * 0.57735, q.y * 1.1547) / a + 0.5);
  var f = 0.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let n = c + vec2f(f32(i), f32(j));
      let center = vec2f(n.x + n.y * 0.5, n.y * 0.866025) * a;
      f = max(f, lineAt(length(q - center), a, w));
    }
  }
  return f;
}

fn showColourAt(p: vec3f, t: f32) -> vec3f {
  let dRot = p.xy - vec2f(0.0, 56.0);
  let Rrot = length(dRot);
  let angRot = atan2(dRot.y, dRot.x);
  let h = clamp(p.z / 46.0, 0.0, 1.0);

  let flow = fbm2(vec2f(angRot * 1.8 + t * 0.08, p.z * 0.07 - t * 0.14));
  let band = fract(dot(p.xy, vec2f(0.012, 0.009)) + p.z * 0.014 - t * 0.045 + 0.35 * (flow - 0.5));

  let c0 = vec3f(1.0, 0.18, 0.44);
  let c1 = vec3f(0.42, 0.20, 1.0);
  let c2 = vec3f(0.06, 0.78, 0.88);
  let c3 = vec3f(1.0, 0.64, 0.16);
  var col = mix(c0, c1, smoothstep(0.0, 0.33, band));
  col = mix(col, c2, smoothstep(0.33, 0.66, band));
  col = mix(col, c3, smoothstep(0.66, 0.92, band));
  col = mix(col, c0, smoothstep(0.92, 1.0, band));

  let q = vec2f(angRot * max(Rrot, 13.5) + t * 0.42, p.z);
  let a = 3.2 * (1.0 + 0.02 * sin(t * 0.35));
  var pat = flowerOfLife(q, a, 0.085);
  pat += 0.45 * lineAt(fract(p.z / 8.0 - t * 0.09), 0.5, 0.045);

  let petals = lineAt(Rrot, 7.5 + 5.2 * abs(cos(angRot * 6.0 + t * 0.25)), 0.32)
             + 0.65 * lineAt(fract(Rrot / 3.0 - t * 0.18), 0.5, 0.08)
             + 0.45 * pow(abs(cos(angRot * 6.0 - t * 0.14)), 28.0);
  let onDome = smoothstep(22.0, 26.0, p.z) * (1.0 - smoothstep(18.0, 26.0, Rrot));
  pat = mix(pat, petals, onDome);

  let wash = col * (0.22 + 0.45 * flow) * (0.35 + 0.65 * h);
  let lineCol = mix(vec3f(0.82, 0.90, 1.0), vec3f(1.0, 0.82, 0.42), 0.55 + 0.45 * onDome);
  return wash + lineCol * pat * (0.55 + 0.65 * onDome);
}

fn colorRampTurbo(tIn: f32) -> vec3f {
  let t = clamp(tIn, 0.0, 1.0);
  let r = clamp(0.1357 + t * (4.6153 + t * (-42.6603 + t * (132.1310 + t * (-152.9423 + t * 59.2863)))), 0.0, 1.0);
  let g = clamp(0.0914 + t * (2.1941 + t * (4.8429 + t * (-14.1850 + t * (4.2772 + t * 2.8295)))), 0.0, 1.0);
  let b = clamp(0.1066 + t * (12.6419 + t * (-60.5820 + t * (110.3627 + t * (-89.9031 + t * 27.3482)))), 0.0, 1.0);
  return vec3f(r, g, b);
}

fn classColor(cls: u32) -> vec3f {
  if (cls == 2u)  { return vec3f(0.76, 0.66, 0.48); }
  if (cls == 5u)  { return vec3f(0.24, 0.78, 0.44); }
  if (cls == 6u)  { return vec3f(0.95, 0.54, 0.30); }
  if (cls == 11u) { return vec3f(0.38, 0.44, 0.54); }
  if (cls == 14u) { return vec3f(0.84, 0.44, 0.98); }
  if (cls == 17u) { return vec3f(0.18, 0.86, 0.96); }
  return vec3f(0.96, 0.82, 0.32);
}

fn shadePointColor(
  p: vec3f,
  n: vec3f,
  an: u32,
  uplightBits: u32,
  u: FrameUniforms,
) -> vec3f {
  let baseRgb = unpackRgb(an);
  let cls = unpackAsprs(an);
  let matId = unpackMatId(an);
  let uplight = f32(uplightBits & 3u) / 3.0;
  let intensity = clamp(dot(baseRgb, vec3f(0.299, 0.587, 0.114)) * 1.15 + uplight * 0.18, 0.08, 1.0);
  let mode = u.flags0.x & 15u;

  // Mode 2: RANSAC Plane Deviation Heatmap (±60 mm vivid band, muted architectural context beyond ±0.55 m)
  if (mode == 2u) {
    if (u.flags1.w == 0u) {
      return mix(baseRgb * 0.45, vec3f(0.14, 0.20, 0.30), 0.35);
    }
    let sd = dot(p - u.planeOriginAndTol.xyz, u.planeNormalAndPad.xyz);
    let tol = max(u.planeOriginAndTol.w, 0.01);
    let ad = abs(sd);
    if (ad > 0.55) {
      let sun = 0.55 + 0.45 * max(dot(n, normalize(vec3f(0.45, -0.35, 0.82))), 0.0);
      let luma = dot(baseRgb, vec3f(0.299, 0.587, 0.114));
      return mix(vec3f(0.12, 0.16, 0.26), vec3f(0.28, 0.34, 0.46), luma) * sun;
    }
    if (ad < tol * 0.25) { return vec3f(0.10, 0.96, 0.58); }
    if (ad < tol) { return mix(vec3f(0.10, 0.96, 0.58), vec3f(0.98, 0.84, 0.18), (ad - tol * 0.25) / (tol * 0.75)); }
    if (sd > 0.0) { return mix(vec3f(0.98, 0.52, 0.12), vec3f(0.96, 0.16, 0.28), clamp((ad - tol) / 0.28, 0.0, 1.0)); }
    return mix(vec3f(0.14, 0.70, 0.98), vec3f(0.24, 0.30, 0.96), clamp((ad - tol) / 0.28, 0.0, 1.0));
  }

  if (mode == 3u) { return colorRampTurbo(clamp(p.z / 44.0, 0.0, 1.0)); }
  if (mode == 4u) { return mix(vec3f(0.06, 0.11, 0.22), vec3f(0.96, 0.98, 1.0), pow(intensity, 0.82)); }
  if (mode == 5u) { return classColor(cls) * (0.62 + 0.38 * max(dot(n, normalize(vec3f(0.45, -0.35, 0.82))), 0.0)); }

  let isPhotoOrExt = (u.flags0.x & 256u) != 0u;
  if (isPhotoOrExt && (mode == 0u || mode == 1u)) {
    // True photographic sRGB -> linear lighting with subtle micro-relief normal accent (zero Bayfront relighting!)
    let linRgb = pow(clamp(baseRgb, vec3f(0.0), vec3f(1.0)), vec3f(2.05));
    let relief = 0.92 + 0.14 * max(dot(n, normalize(vec3f(0.35, -0.65, 0.68))), 0.0);
    return linRgb * relief * 1.18;
  }

  if (mode == 1u) {
    let sunDir = normalize(vec3f(0.55, -0.42, 0.72));
    let ndl = max(dot(n, sunDir), 0.0);
    let hemi = mix(vec3f(0.32, 0.34, 0.40), vec3f(0.68, 0.78, 0.94), n.z * 0.5 + 0.5);
    var col = baseRgb * (hemi * 0.58 + vec3f(1.08, 1.00, 0.88) * ndl * 0.88);
    if (matId == 7u || matId == 6u) {
      let V = normalize(u.camPosAndTime.xyz - p);
      let H = normalize(sunDir + V);
      col += vec3f(1.0, 0.88, 0.65) * pow(max(dot(n, H), 0.0), 36.0) * 0.45;
    }
    return col;
  }

  // Mode 0 (DEFAULT): Solarpunk Golden Twilight + Live Projection Mapping Show
  let t = u.camPosAndTime.w;
  let sunDir = normalize(vec3f(-0.76, 0.42, 0.28));
  let ndl = max(dot(n, sunDir), 0.0);
  let skyFill = mix(vec3f(0.05, 0.07, 0.14), vec3f(0.16, 0.21, 0.36), n.z * 0.5 + 0.5);
  var col = baseRgb * (skyFill * 0.85 + vec3f(1.12, 0.56, 0.26) * ndl * 0.62);

  let distRot = length(p.xy - vec2f(0.0, 56.0));
  let rotGlow = (1.0 - smoothstep(14.0, 46.0, distRot)) * (0.28 + 0.32 * (1.0 - clamp(p.z / 38.0, 0.0, 1.0)));
  let pylonGlow = (1.0 - smoothstep(5.0, 22.0, length(p.xy))) * smoothstep(2.0, 34.0, p.z) * 0.32;
  col += baseRgb * vec3f(0.95, 0.50, 0.18) * (uplight * 0.26 + rotGlow * 0.42 + pylonGlow);

  let showMask = max(
    (1.0 - smoothstep(17.0, 44.0, distRot)) * smoothstep(2.0, 9.0, p.z),
    (1.0 - smoothstep(3.5, 17.0, length(p.xy))) * smoothstep(7.0, 16.0, p.z) * 0.78,
  );
  if (showMask > 0.01 && matId != 9u) {
    let show = showColourAt(p, t);
    let surfaceTake = mix(baseRgb, vec3f(dot(baseRgb, vec3f(0.33))), 0.65);
    col += surfaceTake * show * showMask * 0.58;
  }

  if (matId == 10u && p.z > 1.5 && p.z < 2.8) { col += vec3f(0.18, 0.72, 0.85) * 0.36; }
  if (matId == 6u && p.z > 37.5) { col += vec3f(1.0, 0.72, 0.28) * 0.48; }
  if (matId == 5u && p.z > 45.5) { col += vec3f(1.0, 0.76, 0.32) * 0.45; }
  if (matId == 7u) {
    let V = normalize(u.camPosAndTime.xyz - p);
    let fres = pow(1.0 - max(dot(n, V), 0.0), 3.0);
    col += vec3f(0.10, 0.68, 0.84) * fres * 0.48;
  }

  let camDist = length(p - u.camPosAndTime.xyz);
  let fog = 1.0 - exp(-camDist * 0.0022);
  return mix(col, vec3f(0.055, 0.065, 0.145), fog * 0.42);
}
`;

// =============================================================================
// 1. SHARED ARCHITECTURAL PRIMITIVE SAMPLER + RESIDENT & VIRTUAL PAGE GENERATORS
// =============================================================================
const PRIMITIVE_SAMPLER_WGSL = /* wgsl */ `
fn r3Sequence(idx: u32, seed: u32) -> vec3f {
  let fi = f32(idx + 1u);
  let s0 = hashF(seed * 73856093u + 19349663u);
  let s1 = hashF(seed * 19349663u + 83492791u);
  let s2 = hashF(seed * 83492791u + 2654435761u);
  return fract(vec3f(
    s0 + fi * 0.8191725134,
    s1 + fi * 0.6710436067,
    s2 + fi * 0.5497004779,
  ));
}

struct GenPoint {
  pos: vec3f,
  norm: vec3f,
  rgb: vec3f,
  uplight: u32,
  cls: u32,
  mat: u32,
};

fn samplePrimitive(pr: PrimRecord, u: vec3f, jitter: vec3f) -> GenPoint {
  var g: GenPoint;
  g.cls = pr.info.z;
  g.mat = pr.info.y;
  g.uplight = 0u;
  g.norm = vec3f(0.0, 0.0, 1.0);
  g.rgb = vec3f(0.76, 0.66, 0.50);

  let pt = pr.info.x;

  if (pt == 0u) {
    let x = mix(pr.p0.x, pr.p0.z, u.x);
    let y = mix(pr.p0.y, pr.p0.w, u.y);
    let crown = max(0.0, pr.p1.x - abs(y) * pr.p1.y);
    let z = crown + (jitter.z - 0.5) * 0.008;
    g.pos = vec3f(x, y, z);
    g.norm = normalize(vec3f(0.0, select(-0.02, 0.02, y >= 0.0), 1.0));
    let grain = 0.88 + 0.22 * noise2(vec2f(x, y) * 1.4);
    var col = vec3f(0.16, 0.17, 0.20) * grain;
    if (abs(abs(y) - 0.14) < 0.075) { col = vec3f(0.92, 0.72, 0.22); g.uplight = 1u; }
    if (abs(abs(y) - 4.7) < 0.08 && fract(x * 0.11) < 0.45) { col = vec3f(0.88, 0.90, 0.94); g.uplight = 1u; }
    if (abs(abs(abs(y) - 2.4) - 0.72) < 0.065) { col = vec3f(0.62, 0.68, 0.76); g.uplight = 1u; }
    if (abs(abs(x) - 13.5) < 2.2 && fract((y + 10.0) * 0.85) < 0.52) { col = vec3f(0.92, 0.93, 0.95); g.uplight = 1u; }
    g.rgb = col;
    return g;
  }

  if (pt == 1u) {
    let x = mix(pr.p0.x, pr.p0.z, u.x);
    let cy = pr.p0.y;
    let zTop = pr.p0.w;
    let side = pr.p1.x;
    var y = cy;
    var z = 0.0;
    var n = vec3f(0.0, 0.0, 1.0);
    if (u.y < 0.25) {
      let t = u.y / 0.25; y = cy - side * (0.04 + t * 0.35); z = 0.015 + t * 0.015;
    } else if (u.y < 0.65) {
      let t = (u.y - 0.25) / 0.40; y = cy; z = t * zTop; n = vec3f(0.0, -side, 0.0);
    } else {
      let t = (u.y - 0.65) / 0.35; y = cy + side * (t * 0.32); z = zTop;
    }
    g.pos = vec3f(x, y, z) + (jitter - 0.5) * 0.005;
    g.norm = n;
    let joint = 1.0 - 0.18 * smoothstep(0.92, 0.99, abs(fract(x * 0.33) * 2.0 - 1.0));
    g.rgb = vec3f(0.76, 0.72, 0.65) * joint;
    return g;
  }

  if (pt == 2u) {
    let x = mix(pr.p0.x, pr.p0.z, u.x);
    let y = mix(pr.p0.y, pr.p0.w, u.y);
    let baseZ = pr.p1.x;
    let slabSz = max(pr.p1.y, 1.0);
    let isPark = pr.p1.z > 0.5;
    let nVal = fbm2(vec2f(x, y) * 0.08);
    if (isPark) {
      let pathDist = abs(sin(x * 0.055) * 7.5 + (y + 32.0));
      let onPath = pathDist < 2.6 || abs(x) < 3.4;
      g.pos = vec3f(x, y, baseZ + select(0.04 + nVal * 0.14, 0.02, onPath));
      if (onPath) {
        let q = abs(fract(vec2f(x, y) / 1.4) - 0.5);
        g.rgb = vec3f(0.76, 0.67, 0.53) * (1.0 - 0.25 * smoothstep(0.45, 0.49, max(q.x, q.y)));
      } else {
        g.rgb = mix(vec3f(0.14, 0.34, 0.16), vec3f(0.28, 0.46, 0.19), nVal);
        g.cls = 5u; g.mat = 9u;
      }
      return g;
    }
    let q = abs(fract(vec2f(x, y) / slabSz) - 0.5);
    let joint = smoothstep(0.46, 0.495, max(q.x, q.y));
    let slabTone = 0.90 + 0.18 * hash12(floor(vec2f(x, y) / slabSz));
    g.pos = vec3f(x, y, baseZ - joint * 0.012 + (jitter.z - 0.5) * 0.005);
    g.rgb = vec3f(0.78, 0.68, 0.54) * slabTone * (1.0 - 0.28 * joint);
    return g;
  }

  if (pt == 3u) {
    let c = pr.p0.xyz;
    let hx = pr.p0.w; let hy = pr.p1.x; let hz = pr.p1.y; let taper = pr.p1.z; let mode = pr.p1.w;
    let fi = u32(floor(u.z * 5.0));
    let su = u.x * 2.0 - 1.0; let sv = u.y * 2.0 - 1.0;
    var lp = vec3f(0.0); var n = vec3f(0.0, 0.0, 1.0);
    if (fi == 0u)      { lp = vec3f(hx, su * hy, sv * hz); n = vec3f(1.0, 0.0, 0.0); }
    else if (fi == 1u) { lp = vec3f(-hx, su * hy, sv * hz); n = vec3f(-1.0, 0.0, 0.0); }
    else if (fi == 2u) { lp = vec3f(su * hx, hy, sv * hz); n = vec3f(0.0, 1.0, 0.0); }
    else if (fi == 3u) { lp = vec3f(su * hx, -hy, sv * hz); n = vec3f(0.0, -1.0, 0.0); }
    else               { lp = vec3f(su * hx, sv * hy, hz); n = vec3f(0.0, 0.0, 1.0); }
    let hFrac = (lp.z + hz) / max(2.0 * hz, 0.1);
    let tScale = 1.0 - taper * hFrac;
    lp.x *= tScale; lp.y *= tScale;
    let pos = c + lp;
    g.pos = pos + (jitter - 0.5) * 0.008;
    g.norm = n;
    if (mode > 1.5 && mode < 2.5) {
      let flute = 0.5 + 0.5 * cos((lp.x + lp.y) * 9.0);
      g.pos += n * (flute * 0.06);
      let isStrip = abs(lp.x) < 0.35 || abs(lp.y) < 0.35;
      g.rgb = select(vec3f(0.74, 0.54, 0.34) * (0.85 + 0.25 * flute), vec3f(0.96, 0.78, 0.42), isStrip);
      g.uplight = select(2u, 3u, isStrip);
    } else if (mode > 2.5) {
      let floorBand = fract(pos.z * 0.28);
      let isLouver = floorBand < 0.22 || fi == 4u;
      let isMullion = abs(fract((pos.x + pos.y) * 0.25) - 0.5) > 0.44;
      if (isLouver || isMullion) {
        g.rgb = vec3f(0.80, 0.48, 0.34) * (0.9 + 0.15 * noise2(pos.xy * 0.4));
        g.mat = 11u; g.uplight = 1u;
      } else {
        let warmRoom = 0.5 + 0.5 * sin(floor(pos.x * 0.25) * 2.3 + floor(pos.z * 0.28) * 4.1);
        g.rgb = mix(vec3f(0.14, 0.42, 0.48), vec3f(0.98, 0.72, 0.38), warmRoom * 0.55);
        g.mat = 7u; g.uplight = select(1u, 3u, warmRoom > 0.55);
      }
    } else {
      let cornice = smoothstep(0.82, 0.95, hFrac);
      g.pos += n * (cornice * 0.14);
      g.rgb = vec3f(0.80, 0.68, 0.52) * (0.9 + 0.15 * noise2(pos.xy * 0.5 + pos.z));
      g.uplight = 1u;
    }
    return g;
  }

  if (pt == 4u) {
    let base = pr.p0.xyz; let R0 = pr.p0.w;
    let H = pr.p1.x; let taper = pr.p1.y; let nFlutes = pr.p1.z; let style = pr.p1.w;
    let ang = u.x * TAU; let hf = u.y; let z = base.z + hf * H;
    var r = R0 * mix(1.0, taper, hf);
    if (style > 2.5) {
      if (hf > 0.86) {
        let ptT = (hf - 0.86) / 0.14;
        r = R0 * (1.0 + ptT * 3.4 * (0.7 + 0.3 * abs(cos(ang * 3.0))));
        g.rgb = mix(vec3f(0.24, 0.86, 0.84), vec3f(1.0, 0.84, 0.44), ptT);
        g.uplight = 3u;
      } else { g.rgb = vec3f(0.56, 0.46, 0.34); g.uplight = 1u; }
    } else if (style > 1.5) {
      if (hf < 0.08) {
        r = R0 * (1.28 - 0.18 * (hf / 0.08)); g.rgb = vec3f(0.84, 0.72, 0.54); g.uplight = 2u;
      } else if (hf > 0.88) {
        let cf = (hf - 0.88) / 0.12;
        r = R0 * mix(taper, 1.38, cf * cf) * (1.0 + 0.12 * cos(ang * 8.0) * sin(cf * PI));
        g.rgb = vec3f(0.86, 0.74, 0.55); g.uplight = 3u;
      } else {
        let fl = 0.5 - 0.5 * cos(ang * nFlutes);
        r *= 1.0 - 0.052 * fl;
        let baseC = select(vec3f(0.76, 0.58, 0.38), vec3f(0.74, 0.32, 0.24), g.mat == 3u);
        g.rgb = baseC * (0.86 + 0.18 * (1.0 - fl)) * (0.94 + 0.12 * noise2(vec2f(ang * 3.0, z * 0.4)));
        g.uplight = 2u;
      }
    } else { r = R0 * (1.0 - hf * 0.92); g.rgb = vec3f(0.98, 0.78, 0.38); g.uplight = 3u; }
    let ca = cos(ang); let sa = sin(ang);
    g.pos = vec3f(base.x + ca * r, base.y + sa * r, z) + (jitter - 0.5) * 0.005;
    g.norm = normalize(vec3f(ca, sa, select(0.0, 0.18, hf > 0.88)));
    return g;
  }

  if (pt == 5u) {
    let center = pr.p0.xyz; let halfSpan = pr.p0.w;
    let axis = normalize(vec2f(pr.p1.x, pr.p1.y)); let perp = vec2f(-axis.y, axis.x);
    let rise = pr.p1.z; let thick = pr.p1.w; let mode = pr.p2.x;
    let s = u.x * 2.0 - 1.0; let w = (u.y * 2.0 - 1.0) * thick * 0.5; let along = s * halfSpan;
    if (mode > 1.5 && mode < 2.5) {
      let archZ = center.z + rise * (1.0 - s * s * 0.88);
      let leafWidth = thick * (0.45 + 0.75 * (1.0 - abs(s) * 0.45)) * (0.82 + 0.18 * cos(s * 18.0));
      let lw = (u.y * 2.0 - 1.0) * leafWidth;
      let ribBump = select(0.0, 0.14, abs(u.y - 0.5) < 0.08 || abs(fract(s * 6.0) - 0.5) < 0.07);
      let xy = center.xy + axis * along + perp * lw;
      g.pos = vec3f(xy.x, xy.y, archZ + ribBump + (u.z - 0.5) * 0.18);
      g.norm = normalize(vec3f(axis.x * s * 0.5, axis.y * s * 0.5, 1.0));
      g.rgb = select(vec3f(0.14, 0.58, 0.68), vec3f(0.94, 0.76, 0.36), ribBump > 0.05);
      g.uplight = select(2u, 3u, ribBump > 0.05);
      return g;
    }
    if (mode > 2.5) {
      let archCurve = rise * sqrt(max(0.0, 1.0 - s * s * 0.96)) * select(1.0, 0.0, abs(s) > 0.82);
      let topZ = rise + 2.4; let z = mix(archCurve, topZ, u.z);
      let xy = center.xy + axis * along + perp * w;
      let isCornice = z > topZ - 0.65 || z < 0.45;
      let outShift = select(0.0, 0.28, isCornice);
      g.pos = vec3f(xy.x + perp.x * outShift, xy.y + perp.y * outShift, center.z + z) + (jitter - 0.5) * 0.008;
      g.norm = normalize(vec3f(perp.x * select(-1.0, 1.0, w >= 0.0), perp.y * select(-1.0, 1.0, w >= 0.0), select(0.0, 0.45, isCornice)));
      let dentil = 0.88 + 0.16 * cos(along * 6.0);
      g.rgb = select(vec3f(0.76, 0.60, 0.42), vec3f(0.84, 0.70, 0.50), isCornice) * dentil;
      g.uplight = 2u;
      return g;
    }
    let archZ = center.z + rise * (1.0 - s * s);
    let chordZ = select(archZ, center.z + rise + 0.65, u.z > 0.55);
    let xy = center.xy + axis * along + perp * w;
    g.pos = vec3f(xy.x, xy.y, chordZ + (jitter.z - 0.5) * 0.24);
    g.norm = normalize(vec3f(perp.x, perp.y, 0.4));
    g.rgb = select(vec3f(0.76, 0.56, 0.34), vec3f(0.96, 0.78, 0.40), u.z > 0.55);
    g.uplight = 3u;
    return g;
  }

  if (pt == 6u) {
    let cx = pr.p0.x; let cy = pr.p0.y; let baseZ = pr.p0.z; let R = pr.p0.w;
    let H = pr.p1.x; let a0 = pr.p1.y; let a1 = pr.p1.z;
    let ang = mix(a0, a1, u.x);
    let sinEl = sqrt(clamp(u.y, 0.0001, 0.9999)); let cosEl = cos(asin(sinEl));
    var rRad = R * cosEl; var z = baseZ + H * sinEl;
    let isRib = abs(fract(ang * 12.0 / TAU) - 0.5) < 0.065;
    let isRing = abs(fract(sinEl * 9.0) - 0.5) < 0.08;
    let ribBump = select(select(0.0, -0.18, sinEl < 0.88), 0.22, isRib || isRing);
    if (sinEl > 0.92) {
      let lf = (sinEl - 0.92) / 0.08; rRad = mix(2.2, 0.35, lf * lf); z = baseZ + H + lf * 2.6;
      g.rgb = vec3f(1.0, 0.86, 0.48); g.uplight = 3u;
    } else if (isRib || isRing) {
      g.rgb = vec3f(0.90, 0.72, 0.40); g.uplight = 3u;
    } else {
      g.rgb = vec3f(0.80, 0.66, 0.42) * (0.92 + 0.14 * noise2(vec2f(ang * 8.0, sinEl * 12.0))); g.uplight = 2u;
    }
    let ca = cos(ang); let sa = sin(ang);
    let normal = normalize(vec3f(ca * cosEl, sa * cosEl, sinEl * (R / max(H, 1.0))));
    g.pos = vec3f(cx + ca * rRad, cy + sa * rRad, z) + normal * ribBump + (jitter - 0.5) * 0.008;
    g.norm = normal;
    return g;
  }

  if (pt == 7u) {
    let a = pr.p0.xyz; let b = pr.p1.xyz; let rad = pr.p0.w; let sag = pr.p1.w; let cType = pr.p2.w;
    var p = mix(a, b, u.x);
    if (cType > 0.5 && cType < 1.5) {
      let x = mix(a.x, b.x, u.x); let uSpan = abs(x) / max(abs(pr.p2.x), 1.0);
      p = vec3f(x, a.y, pr.p2.y + (1.0 - uSpan) * (1.0 - uSpan) * pr.p2.z);
    } else if (cType > 1.5) { p.z -= sag * 4.0 * u.x * (1.0 - u.x); }
    let ang = u.y * TAU;
    let dir = normalize(b - a + vec3f(1e-5, 0.0, 0.0));
    let upRef = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(dir.z) > 0.9);
    let t1 = normalize(cross(dir, upRef)); let t2 = cross(dir, t1);
    let n = cos(ang) * t1 + sin(ang) * t2;
    g.pos = p + n * rad; g.norm = n;
    g.rgb = select(vec3f(0.86, 0.74, 0.48), vec3f(0.76, 0.82, 0.92), cType > 1.5);
    g.uplight = select(2u, 1u, cType > 1.5);
    return g;
  }

  if (pt == 8u) {
    let base = pr.p0.xyz; let rad = pr.p0.w; let H = pr.p1.x; let isCypress = pr.p1.y > 1.5;
    if (u.z < 0.14) {
      let ang = u.x * TAU; let trH = H * select(0.42, 0.24, isCypress);
      let trR = rad * select(0.11, 0.14, isCypress) * (1.0 - u.y * 0.45);
      g.pos = vec3f(base.x + cos(ang) * trR, base.y + sin(ang) * trR, base.z + u.y * trH);
      g.norm = vec3f(cos(ang), sin(ang), 0.1); g.rgb = vec3f(0.32, 0.24, 0.18);
      return g;
    }
    let ang = u.x * TAU * 3.0; let hf = u.y;
    var rShell = 0.0; var z = 0.0;
    if (isCypress) {
      rShell = rad * 0.55 * sin(pow(hf, 0.65) * PI) * (1.0 - 0.35 * hf) * (0.76 + 0.24 * sin(ang * 5.0 + hf * 14.0)) * (0.65 + 0.35 * sqrt(u.z));
      z = base.z + H * (0.12 + 0.88 * hf);
    } else {
      rShell = rad * sin(hf * PI) * (0.72 + 0.28 * sin(ang * 4.0 + hf * 9.0) * cos(ang * 3.0 - hf * 7.0)) * (0.58 + 0.42 * sqrt(u.z));
      z = base.z + H * (0.34 + 0.66 * hf);
    }
    let ca = cos(ang); let sa = sin(ang);
    g.pos = vec3f(base.x + ca * rShell, base.y + sa * rShell, z) + (jitter - 0.5) * 0.16;
    g.norm = normalize(vec3f(ca, sa, (hf - 0.45) * 1.4));
    let sunLeaf = clamp(hf * 0.7 + 0.3 * jitter.x, 0.0, 1.0);
    g.rgb = select(mix(vec3f(0.11, 0.28, 0.14), vec3f(0.34, 0.52, 0.20), sunLeaf), mix(vec3f(0.08, 0.22, 0.14), vec3f(0.20, 0.38, 0.22), sunLeaf), isCypress);
    return g;
  }

  if (pt == 9u) {
    let c = pr.p0.xyz; let hx = pr.p0.w; let hy = pr.p1.x; let hz = pr.p1.y;
    let fi = u32(floor(u.z * 5.0)); let su = u.x * 2.0 - 1.0; let sv = u.y * 2.0 - 1.0;
    var lp = vec3f(0.0); var n = vec3f(0.0, 0.0, 1.0);
    if (fi == 0u)      { lp = vec3f(su * hx, hy, sv * hz); n = vec3f(0.0, 1.0, 0.0); }
    else if (fi == 1u) { lp = vec3f(su * hx, -hy, sv * hz); n = vec3f(0.0, -1.0, 0.0); }
    else if (fi == 2u) { lp = vec3f(hx, su * hy, sv * hz); n = vec3f(1.0, 0.0, 0.0); }
    else if (fi == 3u) { lp = vec3f(-hx, su * hy, sv * hz); n = vec3f(-1.0, 0.0, 0.0); }
    else               { lp = vec3f(su * hx, sv * hy, hz); n = vec3f(0.0, 0.0, 1.0); }
    lp.y *= 1.0 - 0.16 * pow(abs(lp.x / hx), 4.0);
    lp.z *= 1.0 - 0.12 * pow(abs(lp.y / hy), 3.0);
    g.pos = c + lp; g.norm = n;
    let isGlass = lp.z > -0.15 && lp.z < 0.95 && fi < 4u;
    g.rgb = select(vec3f(0.88, 0.90, 0.86), vec3f(0.24, 0.56, 0.64), isGlass);
    g.uplight = select(1u, 3u, isGlass);
    return g;
  }

  let isCircular = pr.p1.z > 0.5;
  if (isCircular) {
    let cx = pr.p0.x; let cy = pr.p0.y; let R = pr.p0.z; let topZ = pr.p0.w;
    let ang = mix(pr.p1.x, pr.p1.y, u.x); let r = R * sqrt(u.y); let steps = pr.p1.w;
    var z = topZ; var n = vec3f(0.0, 0.0, 1.0);
    if (r > R - 4.2) {
      let sf = clamp((R - r) / 4.2, 0.0, 1.0);
      z = (floor(sf * steps) + 0.5) / steps * topZ;
      if (fract(sf * steps) < 0.22) { n = vec3f(cos(ang), sin(ang), 0.15); }
    }
    g.pos = vec3f(cx + cos(ang) * r, cy + sin(ang) * r, z) + (jitter - 0.5) * 0.006;
    g.norm = normalize(n);
    g.rgb = vec3f(0.80, 0.69, 0.54) * (0.92 + 0.12 * cos(r * 2.4));
    g.uplight = 1u;
    return g;
  }
  let x = mix(pr.p0.x, pr.p0.z, u.x); let y = mix(pr.p0.y, pr.p0.w, u.y);
  let sf = 1.0 - clamp((y - pr.p0.y) / max(pr.p0.w - pr.p0.y, 0.1), 0.0, 1.0);
  g.pos = vec3f(x, y, floor(sf * 3.0 + 0.5) / 3.0 * pr.p1.x + 0.12) + (jitter - 0.5) * 0.005;
  g.rgb = vec3f(0.82, 0.72, 0.57); g.uplight = 1u;
  return g;
}
`;

export const GENERATE_WGSL = /* wgsl */ `
${COMMON_WGSL}
${PRIMITIVE_SAMPLER_WGSL}

struct GenParams {
  firstBatch: u32,
  batchCount: u32,
  hasPlo: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> gp: GenParams;
@group(0) @binding(1) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(2) var<storage, read> prims: array<PrimRecord>;
@group(0) @binding(3) var<storage, read_write> outPhi: array<u32>;
@group(0) @binding(4) var<storage, read_write> outPlo: array<u32>;
@group(0) @binding(5) var<storage, read_write> outAN: array<u32>;

@compute @workgroup_size(256)
fn generateBatches(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let localBatch = wg.x;
  if (localBatch >= gp.batchCount) { return; }

  let batchIdx = gp.firstBatch + localBatch;
  let bh = batches[batchIdx];
  let origin = bh.origin;
  let extent = bh.extent;
  let startInShard = bh.startInShard;
  let count = bh.count;
  let subIdx = bh.subMeta & 65535u;
  let subCnt = max(1u, bh.subMeta >> 16u);
  let tiledX = (bh.typeFlags & 0x10000u) != 0u;
  let primIdx = bh.primIndex;
  let pr = prims[primIdx];

  for (var i = lid.x; i < count; i += 256u) {
    var u = r3Sequence(i, batchIdx * 9973u + primIdx * 31u + 7u);
    if (tiledX) {
      u.x = (f32(subIdx) + u.x) / f32(subCnt);
    }
    let j = vec3f(
      hashF((batchIdx << 13u) ^ (i * 3u + 1u)),
      hashF((batchIdx << 13u) ^ (i * 3u + 2u)),
      hashF((batchIdx << 13u) ^ (i * 3u + 3u)),
    );
    let pt = samplePrimitive(pr, u, j);

    let rel = clamp((pt.pos - origin) / max(extent, vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
    let qx = u32(round(rel.x * 1048575.0));
    let qy = u32(round(rel.y * 1048575.0));
    let qz = u32(round(rel.z * 1048575.0));

    let phi = ((qx >> 10u) & 1023u) | (((qy >> 10u) & 1023u) << 10u) | (((qz >> 10u) & 1023u) << 20u) | ((pt.uplight & 3u) << 30u);
    let an = packAN(pt.rgb, pt.norm, pt.mat, pt.cls);

    let outIdx = startInShard + i;
    outPhi[outIdx] = phi;
    outAN[outIdx] = an;
    if (gp.hasPlo != 0u) {
      let plo = (qx & 1023u) | ((qy & 1023u) << 10u) | ((qz & 1023u) << 20u);
      outPlo[outIdx] = plo;
    }
  }
}
`;

// On-demand GPU materializer for 5.0B Virtual Octree LRU pages (0 PCIe upload traffic!)
export const GEN_VIRTUAL_PAGES_WGSL = /* wgsl */ `
${COMMON_WGSL}
${PRIMITIVE_SAMPLER_WGSL}

struct GenVirtParams {
  jobCount: u32,
  hasPlo: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> vp: GenVirtParams;
@group(0) @binding(1) var<storage, read> jobs: array<vec4u>; // x = nodeIdx, y = slotIdx, z = localSlot, w = 0
@group(0) @binding(2) var<storage, read> nodes: array<VirtualNode>;
@group(0) @binding(3) var<storage, read> prims: array<PrimRecord>;
@group(0) @binding(4) var<storage, read_write> outPhi: array<u32>;
@group(0) @binding(5) var<storage, read_write> outPlo: array<u32>;
@group(0) @binding(6) var<storage, read_write> outAN: array<u32>;

@compute @workgroup_size(256)
fn generateVirtualPages(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  if (wg.x >= vp.jobCount) { return; }
  let job = jobs[wg.x];
  let nodeIdx = job.x;
  let localSlot = job.z;
  let nd = nodes[nodeIdx];
  let origin = nd.origin;
  let extent = nd.extent;
  let count = nd.count;
  let primIdx = nd.primAndLevel & 65535u;
  let pr = prims[primIdx];

  let u0 = f32(nd.uvU & 65535u) * (1.0 / 65535.0);
  let u1 = f32(nd.uvU >> 16u) * (1.0 / 65535.0);
  let v0 = f32(nd.uvV & 65535u) * (1.0 / 65535.0);
  let v1 = f32(nd.uvV >> 16u) * (1.0 / 65535.0);
  let startInArena = localSlot * 8192u;
  let seed = nodeIdx * 9973u + primIdx * 31u + 13u;

  for (var i = lid.x; i < count; i += 256u) {
    var u = r3Sequence(i, seed);
    u.x = mix(u0, u1, u.x);
    u.y = mix(v0, v1, u.y);
    let j = vec3f(
      hashF((nodeIdx * 8191u) ^ (i * 3u + 1u)),
      hashF((nodeIdx * 8191u) ^ (i * 3u + 2u)),
      hashF((nodeIdx * 8191u) ^ (i * 3u + 3u)),
    );
    let pt = samplePrimitive(pr, u, j);

    let rel = clamp((pt.pos - origin) / max(extent, vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
    let qx = u32(round(rel.x * 1048575.0));
    let qy = u32(round(rel.y * 1048575.0));
    let qz = u32(round(rel.z * 1048575.0));

    let phi = ((qx >> 10u) & 1023u) | (((qy >> 10u) & 1023u) << 10u) | (((qz >> 10u) & 1023u) << 20u) | ((pt.uplight & 3u) << 30u);
    let an = packAN(pt.rgb, pt.norm, pt.mat, pt.cls);

    let outIdx = startInArena + i;
    outPhi[outIdx] = phi;
    outAN[outIdx] = an;
    if (vp.hasPlo != 0u) {
      let plo = (qx & 1023u) | ((qy & 1023u) << 10u) | ((qz & 1023u) << 20u);
      outPlo[outIdx] = plo;
    }
  }
}
`;

// =============================================================================
// 1D. IMAGE-TO-WORLD 5.0B ON-DEMAND VIRTUAL PAGE GENERATOR (LDI + Micro-Detail + 360° Surround!)
// =============================================================================
export const GEN_IMAGE_WORLD_PAGES_WGSL = /* wgsl */ `
${COMMON_WGSL}

struct GenVirtParams {
  jobCount: u32,
  hasPlo: u32,
  pad0: u32,
  pad1: u32,
};

struct ImageWorldParams {
  dims: vec4f,       // cw, ch, dw, dh
  cam: vec4f,        // tanHalfX, tanHalfY, eyeZ, farM
  skyZenith: vec4f,  // rgb, nearM
  skyHorizon: vec4f, // rgb, aspect
  groundCol: vec4f,  // rgb, 0
  foliageCol: vec4f, // rgb, 0
  accentCol: vec4f,  // rgb, 0
  extra: vec4f,      // 0, 0, 0, 0
};

@group(0) @binding(0) var<uniform> vp: GenVirtParams;
@group(0) @binding(1) var<storage, read> jobs: array<vec4u>;
@group(0) @binding(2) var<storage, read> nodes: array<VirtualNode>;
@group(0) @binding(3) var<uniform> iw: ImageWorldParams;
@group(0) @binding(4) var<storage, read_write> outPhi: array<u32>;
@group(0) @binding(5) var<storage, read_write> outPlo: array<u32>;
@group(0) @binding(6) var<storage, read_write> outAN: array<u32>;
@group(0) @binding(7) var fgColorTex: texture_2d<f32>;
@group(0) @binding(8) var bgColorTex: texture_2d<f32>;
@group(0) @binding(9) var depthLdiTex: texture_2d<f32>;

fn iwHash3(p: vec3f) -> f32 {
  var q = fract(p * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}

// Golden-ratio 3D R3 quasirandom sequence (identical Prefix-LOD uniformity to Bayfront generator!)
fn iwR3Sequence(i: u32, seed: u32) -> vec3f {
  let fi = f32(i) + 1.0;
  let s1 = fract(f32(seed & 16383u) * 0.61803399);
  let s2 = fract(f32((seed >> 7u) & 16383u) * 0.75487766);
  let s3 = fract(f32((seed >> 14u) & 16383u) * 0.56984029);
  return fract(vec3f(s1, s2, s3) + fi * vec3f(0.81917251, 0.67104361, 0.54970048));
}

fn iwNoise3(p: vec3f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let n000 = iwHash3(i + vec3f(0.0, 0.0, 0.0));
  let n100 = iwHash3(i + vec3f(1.0, 0.0, 0.0));
  let n010 = iwHash3(i + vec3f(0.0, 1.0, 0.0));
  let n110 = iwHash3(i + vec3f(1.0, 1.0, 0.0));
  let n001 = iwHash3(i + vec3f(0.0, 0.0, 1.0));
  let n101 = iwHash3(i + vec3f(1.0, 0.0, 1.0));
  let n011 = iwHash3(i + vec3f(0.0, 1.0, 1.0));
  let n111 = iwHash3(i + vec3f(1.0, 1.0, 1.0));
  let nx00 = mix(n000, n100, u.x);
  let nx10 = mix(n010, n110, u.x);
  let nx01 = mix(n001, n101, u.x);
  let nx11 = mix(n011, n111, u.x);
  return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

// Bilinear textureLoad works on 100% of WebGPU devices (zero float32-filterable extension needed!)
fn sampleTexBilinear(tex: texture_2d<f32>, uv: vec2f, dims: vec2f) -> vec4f {
  let maxC = vec2i(i32(dims.x) - 1, i32(dims.y) - 1);
  let fc = clamp(uv, vec2f(0.0), vec2f(0.9999)) * (dims - vec2f(1.0));
  let c0 = vec2i(fc);
  let c1 = min(c0 + vec2i(1, 1), maxC);
  let t = fc - vec2f(c0);
  let a = textureLoad(tex, c0, 0);
  let b = textureLoad(tex, vec2i(c1.x, c0.y), 0);
  let c = textureLoad(tex, vec2i(c0.x, c1.y), 0);
  let d = textureLoad(tex, c1, 0);
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

// Edge-aware nearest-safe depth lookup (prevents interpolating across foreground/background silhouettes!)
fn sampleDepthEdgeAware(uv: vec2f, dims: vec2f) -> vec4f {
  let maxC = vec2i(i32(dims.x) - 1, i32(dims.y) - 1);
  let fc = clamp(uv, vec2f(0.0), vec2f(0.9999)) * (dims - vec2f(1.0));
  let c0 = vec2i(fc);
  let c1 = min(c0 + vec2i(1, 1), maxC);
  let t = fc - vec2f(c0);
  let a = textureLoad(depthLdiTex, c0, 0);
  let b = textureLoad(depthLdiTex, vec2i(c1.x, c0.y), 0);
  let c = textureLoad(depthLdiTex, vec2i(c0.x, c1.y), 0);
  let d = textureLoad(depthLdiTex, c1, 0);
  let zMin = min(min(a.x, b.x), min(c.x, d.x));
  let zMax = max(max(a.x, b.x), max(c.x, d.x));
  // Across sharp depth jumps (>14%), snap to nearest texel so zero rubber-sheet streaks span foreground -> background!
  if ((zMax - zMin) > zMin * 0.14) {
    let cn = clamp(vec2i(round(fc)), vec2i(0), maxC);
    return textureLoad(depthLdiTex, cn, 0);
  }
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

fn surroundGroundZ(x: f32, y: f32) -> f32 {
  let r = length(vec2f(x, y));
  let ramp = clamp((r - 12.0) / 40.0, 0.0, 1.0);
  let wave = sin(x * 0.032 + 0.5) * cos(y * 0.028 - 0.3) * 4.2
           + sin(x * 0.078 - y * 0.064) * 1.65
           + cos((x + y) * 0.015) * 3.1;
  return wave * ramp;
}

@compute @workgroup_size(256)
fn generateImageWorldPages(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  if (wg.x >= vp.jobCount) { return; }
  let job = jobs[wg.x];
  let nodeIdx = job.x;
  let localSlot = job.z;
  let nd = nodes[nodeIdx];
  let origin = nd.origin;
  let extent = nd.extent;
  let count = nd.count;
  let kind = nd.primAndLevel & 65535u; // 0 = Photo Frustum Tile, 1 = 360° Surround World Tile

  let u0 = f32(nd.uvU & 65535u) * (1.0 / 65535.0);
  let u1 = f32(nd.uvU >> 16u) * (1.0 / 65535.0);
  let v0 = f32(nd.uvV & 65535u) * (1.0 / 65535.0);
  let v1 = f32(nd.uvV >> 16u) * (1.0 / 65535.0);
  let startInArena = localSlot * 8192u;
  let seed = nodeIdx * 9973u + kind * 31u + 17u;

  let cDims = iw.dims.xy;
  let dDims = iw.dims.zw;
  let tanX = iw.cam.x;
  let tanY = iw.cam.y;
  let eyeZ = iw.cam.z;
  let farM = iw.cam.w;

  for (var i = lid.x; i < count; i += 256u) {
    let r = iwR3Sequence(i, seed);
    let uu = mix(u0, u1, r.x);
    let vv = mix(v0, v1, r.y);

    var pos = vec3f(0.0);
    var rgb = vec3f(0.5);
    var norm = vec3f(0.0, 0.0, 1.0);
    var matId = 0u;
    var cls = 2u;
    var uplight = 1u;

    if (kind == 0u) {
      // ---- HERO PHOTO FRUSTUM (3.8B canonical points with LDI Disocclusion + 3D Micro-Relief!) ----
      let fgSample = sampleTexBilinear(fgColorTex, vec2f(uu, vv), cDims);
      let bgSample = sampleTexBilinear(bgColorTex, vec2f(uu, vv), cDims);
      let dLdi = sampleDepthEdgeAware(vec2f(uu, vv), dDims);

      // On depth-discontinuity silhouettes (bgSample.a > 0.5), route 24% of points to the LDI disoccluded background layer!
      let useBg = (bgSample.a > 0.5) && (r.z > 0.76) && (dLdi.w > dLdi.x * 1.18);
      var zDepth = select(dLdi.x, dLdi.w, useBg);
      rgb = select(fgSample.rgb, bgSample.rgb, useBg);
      let detailWeight = fgSample.a;

      // Unproject pinhole ray into Z-up world space (+Y = forward into photo, +X = right, +Z = up)
      let ndcX = (uu - 0.5) * 2.0;
      let ndcY = (0.5 - vv) * 2.0;
      let dirRaw = vec3f(ndcX * tanX, 1.0, ndcY * tanY);

      if (zDepth > farM * 1.08) {
        // Sky pixel -> sit cleanly on the photo's far backdrop within node AABB (zero clipping streaks!)
        let zSky = farM * 1.12;
        pos = vec3f(dirRaw.x * zSky, zSky, eyeZ + dirRaw.z * zSky);
        norm = normalize(-dirRaw);
        cls = 1u;
        uplight = 3u;
      } else {
        // Suppress stretched silhouette ramps when depth gradient is extreme (snap cleanly to solid fg/bg!)
        let gradMag = length(dLdi.yz);
        let microScale = select(1.0, 0.15, gradMag > 1.35);
        pos = vec3f(dirRaw.x * zDepth, zDepth, eyeZ + dirRaw.z * zDepth);
        let nRaw = normalize(vec3f(-dLdi.y, -1.0, dLdi.z));
        norm = nRaw;

        // Procedural 3D Micro-Detail Synthesis driven by photo texture & color harmonics!
        let micro1 = iwNoise3(pos * 18.0) - 0.5;
        let micro2 = iwNoise3(pos * 64.0 + vec3f(7.3, 2.1, 4.9)) - 0.5;
        let reliefAmp = clamp(0.01 + detailWeight * 0.065, 0.008, 0.085) * clamp(zDepth * 0.05, 0.25, 1.4) * microScale;
        pos += norm * (micro1 * reliefAmp + micro2 * reliefAmp * 0.35);

        let grain = (micro2 * 0.12 + micro1 * 0.06) * (0.35 + detailWeight * 0.65);
        rgb = clamp(rgb * (1.0 + grain), vec3f(0.0), vec3f(1.0));
        norm = normalize(norm + vec3f(micro2 * 0.18, 0.0, micro1 * 0.18));
        let isGreen = rgb.g > rgb.r * 1.08 && rgb.g > rgb.b * 1.08;
        cls = select(select(6u, 2u, vv > 0.68), 5u, isGreen);
        uplight = select(1u, 2u, dot(rgb, vec3f(0.3, 0.59, 0.11)) > 0.65);
      }
    } else {
      // ---- 360° PALETTE-MATCHED SURROUND WORLD (strictly OUTSIDE hero photo cone — never blocks canyon rivers or valleys!) ----
      var wx = mix(-220.0, 220.0, uu);
      var wy = mix(-220.0, 220.0, vv);
      let coneHalfW = max(0.0, wy) * tanX * 1.04;
      let inPhotoCone = wy > 0.4 && wy < farM * 1.16 && abs(wx) < coneHalfW;
      if (inPhotoCone) {
        // Place cleanly far below the deepest gorge (clamped to box bottom) so zero surround ground ever occludes photo valleys/rivers!
        pos = vec3f(wx, wy, origin.z - 0.5);
        rgb = iw.groundCol.rgb * 0.5;
        norm = vec3f(0.0, 0.0, 1.0);
        cls = 2u;
      } else {
        // Keep surround terrain gently sloped downward near photo edges so distant horizons look sweeping and natural
        let gz = surroundGroundZ(wx, wy) - 1.6;
        if (r.z < 0.80) {
          let micro = iwNoise3(vec3f(wx, wy, gz) * 0.28);
          let fine = iwNoise3(vec3f(wx, wy, gz) * 3.6) - 0.5;
          pos = vec3f(wx, wy, gz + fine * 0.16);
          let dx = surroundGroundZ(wx + 0.5, wy) - surroundGroundZ(wx, wy);
          let dy = surroundGroundZ(wx, wy + 0.5) - surroundGroundZ(wx, wy);
          norm = normalize(vec3f(-dx * 2.0, -dy * 2.0, 1.0));
          let baseCol = mix(iw.groundCol.rgb, iw.foliageCol.rgb, smoothstep(0.30, 0.72, micro));
          let accentMix = smoothstep(0.66, 0.92, iwNoise3(vec3f(wx * 0.08, wy * 0.08, 1.3)));
          rgb = clamp(mix(baseCol, iw.accentCol.rgb, accentMix * 0.42) * (0.90 + fine * 0.22), vec3f(0.0), vec3f(1.0));
          cls = 2u;
        } else {
          let cell = floor(vec2f(wx, wy) * 0.09);
          let ch = iwHash3(vec3f(cell, 4.7));
          let rad = 2.0 + ch * 3.8;
          let theta = r.x * 6.283185;
          let phiA = acos(clamp(1.0 - 2.0 * r.y, -1.0, 1.0));
          let sp = vec3f(sin(phiA) * cos(theta), sin(phiA) * sin(theta), abs(cos(phiA))) * rad;
          let tx = clamp(wx + sp.x * 0.45, origin.x + 0.1, origin.x + extent.x - 0.1);
          let ty = clamp(wy + sp.y * 0.45, origin.y + 0.1, origin.y + extent.y - 0.1);
          let baseZ = surroundGroundZ(tx, ty) - 1.5;
          pos = vec3f(tx, ty, baseZ + sp.z * 1.35 + 0.4);
          norm = normalize(sp + vec3f(0.0, 0.0, 0.35));
          let shade = 0.72 + 0.38 * clamp(norm.z, 0.0, 1.0);
          rgb = clamp(mix(iw.foliageCol.rgb, iw.accentCol.rgb, ch * 0.35) * shade, vec3f(0.0), vec3f(1.0));
          cls = 5u;
        }
      }
    }

    let rel = clamp((pos - origin) / max(extent, vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
    let qx = u32(round(rel.x * 1048575.0));
    let qy = u32(round(rel.y * 1048575.0));
    let qz = u32(round(rel.z * 1048575.0));

    let phi = ((qx >> 10u) & 1023u) | (((qy >> 10u) & 1023u) << 10u) | (((qz >> 10u) & 1023u) << 20u) | ((uplight & 3u) << 30u);
    let an = packAN(rgb, norm, matId, cls);

    let outIdx = startInArena + i;
    outPhi[outIdx] = phi;
    outAN[outIdx] = an;
    if (vp.hasPlo != 0u) {
      let plo = (qx & 1023u) | ((qy & 1023u) << 10u) | ((qz & 1023u) << 20u);
      outPlo[outIdx] = plo;
    }
  }
}
`;

// =============================================================================
// 2. MERGED SINGLE-BUFFER 2-LEVEL CONSERVATIVE MIN HI-Z PYRAMID (4x4 -> 16x16)
// =============================================================================
export const HIZ_DOWN0_WGSL = /* wgsl */ `
struct HizParams {
  srcW: u32,
  srcH: u32,
  dstW: u32,
  dstH: u32,
};

@group(0) @binding(0) var<uniform> hp: HizParams;
@group(0) @binding(1) var<storage, read> srcDepth: array<u32>;
@group(0) @binding(2) var<storage, read_write> hizBuf: array<u32>;

@compute @workgroup_size(8, 8)
fn hizDown0(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= hp.dstW || gid.y >= hp.dstH) { return; }
  let bx = gid.x * 4u;
  let by = gid.y * 4u;
  var minZ = 0xffffffffu;
  for (var dy = 0u; dy < 4u; dy++) {
    let sy = min(by + dy, hp.srcH - 1u);
    let row = sy * hp.srcW;
    for (var dx = 0u; dx < 4u; dx++) {
      let sx = min(bx + dx, hp.srcW - 1u);
      minZ = min(minZ, srcDepth[row + sx]);
    }
  }
  hizBuf[gid.y * hp.dstW + gid.x] = minZ;
}
`;

export const HIZ_DOWN1_WGSL = /* wgsl */ `
struct HizParams1 {
  srcW: u32,
  srcH: u32,
  dstW: u32,
  dstH: u32,
  dstOffset: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> hp: HizParams1;
@group(0) @binding(1) var<storage, read_write> hizBuf: array<u32>;

@compute @workgroup_size(8, 8)
fn hizDown1(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= hp.dstW || gid.y >= hp.dstH) { return; }
  let bx = gid.x * 4u;
  let by = gid.y * 4u;
  var minZ = 0xffffffffu;
  for (var dy = 0u; dy < 4u; dy++) {
    let sy = min(by + dy, hp.srcH - 1u);
    let row = sy * hp.srcW;
    for (var dx = 0u; dx < 4u; dx++) {
      let sx = min(bx + dx, hp.srcW - 1u);
      minZ = min(minZ, hizBuf[row + sx]);
    }
  }
  hizBuf[hp.dstOffset + gid.y * hp.dstW + gid.x] = minZ;
}
`;

const HIZ_TEST_FN_WGSL = /* wgsl */ `
fn isAabbHizOccluded(bMin: vec3f, bMax: vec3f, vpMat: mat4x4f, camEye: vec3f) -> bool {
  let W = u.screenAndLod.x;
  let H = u.screenAndLod.y;
  var minX = W;
  var maxX = 0.0;
  var minY = H;
  var maxY = 0.0;
  var closestZ = 0.0;
  var allInFront = true;

  for (var c = 0u; c < 8u; c++) {
    let corner = vec3f(
      select(bMin.x, bMax.x, (c & 1u) != 0u),
      select(bMin.y, bMax.y, (c & 2u) != 0u),
      select(bMin.z, bMax.z, (c & 4u) != 0u),
    );
    let clip = vpMat * vec4f(corner - camEye, 1.0);
    if (clip.w <= 0.25) {
      allInFront = false;
      break;
    }
    let invW = 1.0 / clip.w;
    let ndc = clip.xyz * invW;
    let sx = (ndc.x * 0.5 + 0.5) * W;
    let sy = (0.5 - ndc.y * 0.5) * H;
    minX = min(minX, sx);
    maxX = max(maxX, sx);
    minY = min(minY, sy);
    maxY = max(maxY, sy);
    closestZ = max(closestZ, 1.0 - clamp(ndc.z, 0.0, 1.0));
  }

  if (!allInFront || minX < 0.0 || maxX >= W || minY < 0.0 || maxY >= H) {
    return false;
  }
  let cx0 = u32(clamp(floor(minX), 0.0, W - 1.0));
  let cx1 = u32(clamp(floor(maxX), 0.0, W - 1.0));
  let cy0 = u32(clamp(floor(minY), 0.0, H - 1.0));
  let cy1 = u32(clamp(floor(maxY), 0.0, H - 1.0));
  let zKey = bitcast<u32>(closestZ);

  let span = max(cx1 - cx0, cy1 - cy0);
  var occluderZ = 0xffffffffu;
  if (span <= 16u) {
    let tx0 = min(cx0 >> 2u, u.hizDims.x - 1u);
    let tx1 = min(cx1 >> 2u, u.hizDims.x - 1u);
    let ty0 = min(cy0 >> 2u, u.hizDims.y - 1u);
    let ty1 = min(cy1 >> 2u, u.hizDims.y - 1u);
    for (var ty = ty0; ty <= ty1; ty++) {
      for (var tx = tx0; tx <= tx1; tx++) {
        occluderZ = min(occluderZ, hizBuf[ty * u.hizDims.x + tx]);
      }
    }
  } else if (span <= 80u) {
    let l2Off = u.hizDims.x * u.hizDims.y;
    let tx0 = min(cx0 >> 4u, u.hizDims.z - 1u);
    let tx1 = min(cx1 >> 4u, u.hizDims.z - 1u);
    let ty0 = min(cy0 >> 4u, u.hizDims.w - 1u);
    let ty1 = min(cy1 >> 4u, u.hizDims.w - 1u);
    for (var ty = ty0; ty <= ty1; ty++) {
      for (var tx = tx0; tx <= tx1; tx++) {
        occluderZ = min(occluderZ, hizBuf[l2Off + ty * u.hizDims.z + tx]);
      }
    }
  } else {
    return false;
  }

  return occluderZ > 64u && (zKey + 64u) < occluderZ;
}
`;

// =============================================================================
// 3. RESIDENT BATCH CULLING (Phase 1 of 2-Phase Hi-Z + Sub-Batch Untiled LOD!)
// =============================================================================
export const CULL_WGSL = /* wgsl */ `
${COMMON_WGSL}

struct ShardRange {
  firstBatch: u32,
  batchCount: u32,
  shardIdx: u32,
  pad: u32,
};

struct CullCounters {
  visibleBatches: atomic<u32>,
  drawnPointsDiv64: atomic<u32>, // scaled /64 -> handles up to 274 BILLION drawn points without u32 overflow!
  farBatches: atomic<u32>,
  nearBatches: atomic<u32>,
  hizCulledBatches: atomic<u32>,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> sr: ShardRange;
@group(0) @binding(2) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(3) var<storage, read> hizBuf: array<u32>;
@group(0) @binding(4) var<storage, read_write> visList: array<VisBatch>;
@group(0) @binding(5) var<storage, read_write> indirectArgs: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> occList: array<VisBatch>;
@group(0) @binding(7) var<storage, read_write> occIndirect: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> counters: CullCounters;

${HIZ_TEST_FN_WGSL}

@compute @workgroup_size(256)
fn cullBatches(@builtin(global_invocation_id) gid: vec3u) {
  let localB = gid.x;
  if (localB >= sr.batchCount) { return; }

  let batchIdx = sr.firstBatch + localB;
  let bh = batches[batchIdx];
  let bMin = bh.origin;
  let bExt = bh.extent;
  let bMax = bMin + bExt;
  let maxCount = bh.count;

  // 1. Cross-section slice AABB reject
  if (u.flags1.x != 0u) {
    let sMin = u.sliceAndEdl.x - u.sliceAndEdl.y;
    let sMax = u.sliceAndEdl.x + u.sliceAndEdl.y;
    if (u.flags1.y == 0u) {
      if (bMax.x < sMin || bMin.x > sMax) { return; }
    } else {
      if (bMax.y < sMin || bMin.y > sMax) { return; }
    }
  }

  // 2. Clip box reject
  if (u.clipMin.w > 0.5) {
    if (any(bMax < u.clipMin.xyz) || any(bMin > u.clipMax.xyz)) { return; }
  }

  // 3. 6-plane Gribb-Hartmann frustum culling
  for (var p = 0; p < 6; p++) {
    let pl = u.frustum[p];
    let px = select(bMin.x, bMax.x, pl.x >= 0.0);
    let py = select(bMin.y, bMax.y, pl.y >= 0.0);
    let pz = select(bMin.z, bMax.z, pl.z >= 0.0);
    if (pl.x * px + pl.y * py + pl.z * pz + pl.w < 0.0) {
      return;
    }
  }

  // 4. Adaptive R3 Prefix LOD + Untiled Sub-Batch Consolidation (eliminates sub-batch overdraw!)
  let center = bMin + bExt * 0.5;
  let radius = length(bExt) * 0.5;
  let dist = max(0.5, length(center - u.camPosAndTime.xyz) - radius * 0.65);
  let projScale = u.screenAndLod.z;
  let screenDiamPx = (radius * 2.0 / dist) * projScale;
  let pixelWorldSize = dist / max(projScale, 1.0);

  let tiledX = (bh.typeFlags & 0x10000u) != 0u;
  let subIdx = bh.subMeta & 65535u;
  let subCnt = max(1u, bh.subMeta >> 16u);

  var drawCount = maxCount;
  if (u.flags0.z != 0u) {
    if (!tiledX && subCnt > 1u) {
      // Untiled sub-batches share the full primitive box: allocate total budget once across subIdx 0..K-1 and cull the rest!
      let primMax = f32(maxCount) * f32(subCnt);
      let primTarget = u32(clamp(screenDiamPx * screenDiamPx * u.screenAndLod.w * 0.28 + 384.0, 384.0, primMax));
      let startPt = subIdx * maxCount;
      if (startPt >= primTarget) { return; }
      let rem = min(maxCount, primTarget - startPt);
      drawCount = min(maxCount, (rem + 63u) & ~63u);
    } else {
      let targetPts = u32(clamp(screenDiamPx * screenDiamPx * u.screenAndLod.w * 0.095 + 192.0, 192.0, f32(maxCount)));
      drawCount = min(maxCount, (targetPts + 63u) & ~63u);
    }
  }

  let coarseStep = max(bExt.x, max(bExt.y, bExt.z)) / 1024.0;
  let usePlo = (u.sliceAndEdl.w > 0.5) && (coarseStep > pixelWorldSize * 0.45);
  let effSpacing = bh.spacing * sqrt(f32(maxCount) / max(f32(drawCount), 1.0));
  let nearSplat = effSpacing > pixelWorldSize * 1.15;

  var flags = 0u;
  if (usePlo) { flags |= 1u; }
  if (nearSplat) { flags |= 2u; }

  // 5. Phase-1 Temporal Hi-Z test: tentatively rejected batches go to occList for Phase-2 current-frame re-test!
  if (u.prevCamAndHiz.w > 0.5 && isAabbHizOccluded(bMin, bMax, u.prevViewProj, u.prevCamAndHiz.xyz)) {
    let oSlot = atomicAdd(&occIndirect[3], 1u);
    occList[oSlot] = VisBatch(batchIdx, drawCount, flags, 0u);
    atomicMax(&occIndirect[0], (oSlot >> 8u) + 1u);
    return;
  }

  let slot = atomicAdd(&indirectArgs[0], 1u);
  visList[slot] = VisBatch(batchIdx, drawCount, flags, 0u);

  atomicAdd(&counters.visibleBatches, 1u);
  atomicAdd(&counters.drawnPointsDiv64, (drawCount + 63u) >> 6u);
  if (usePlo) { atomicAdd(&counters.nearBatches, 1u); }
  else { atomicAdd(&counters.farBatches, 1u); }
}
`;

// =============================================================================
// 3B. PHASE-2 CURRENT-FRAME HI-Z RETEST (100% Conservative, Zero Orbit Popping!)
// =============================================================================
export const RETEST_HIZ_WGSL = /* wgsl */ `
${COMMON_WGSL}

struct CullCounters {
  visibleBatches: atomic<u32>,
  drawnPointsDiv64: atomic<u32>,
  farBatches: atomic<u32>,
  nearBatches: atomic<u32>,
  hizCulledBatches: atomic<u32>,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(2) var<storage, read> occList: array<VisBatch>;
@group(0) @binding(3) var<storage, read> occIndirect: array<u32>;
@group(0) @binding(4) var<storage, read> hizBuf: array<u32>;
@group(0) @binding(5) var<storage, read_write> visListB: array<VisBatch>;
@group(0) @binding(6) var<storage, read_write> indirectArgsB: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> counters: CullCounters;

${HIZ_TEST_FN_WGSL}

@compute @workgroup_size(256)
fn retestHiZ(@builtin(global_invocation_id) gid: vec3u) {
  let occCount = occIndirect[3];
  if (gid.x >= occCount) { return; }

  let vb = occList[gid.x];
  let bh = batches[vb.batchIdx];
  let bMin = bh.origin;
  let bMax = bMin + bh.extent;

  // Test against CURRENT-FRAME viewProj + CURRENT-FRAME Hi-Z pyramid!
  if (isAabbHizOccluded(bMin, bMax, u.viewProj, u.camPosAndTime.xyz)) {
    atomicAdd(&counters.hizCulledBatches, 1u);
    return;
  }

  // Disoccluded this frame -> emit into Pass-B rasterization list!
  let slot = atomicAdd(&indirectArgsB[0], 1u);
  visListB[slot] = VisBatch(vb.batchIdx, vb.drawCount, vb.flags, 0u);
  atomicAdd(&counters.visibleBatches, 1u);
  atomicAdd(&counters.drawnPointsDiv64, (vb.drawCount + 63u) >> 6u);
  if ((vb.flags & 1u) != 0u) { atomicAdd(&counters.nearBatches, 1u); }
  else { atomicAdd(&counters.farBatches, 1u); }
}
`;

// =============================================================================
// 3C. 5.0B VIRTUAL OCTREE FLAT HLOD CULLER + GPU REQUEST RING + LRU TOUCH BITSET
// =============================================================================
export const CULL_VIRTUAL_WGSL = /* wgsl */ `
${COMMON_WGSL}

struct VirtCullParams {
  nodeCount: u32,
  maxReqs: u32,
  arenaVisStride: u32, // 16384 VisBatch entries per arena inside visListAll
  tauBits: u32,        // bitcast<u32>(tauPx), e.g. 1.55 px
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> vp: VirtCullParams;
@group(0) @binding(2) var<storage, read> nodes: array<VirtualNode>;
@group(0) @binding(3) var<storage, read> pageTable: array<u32>;
@group(0) @binding(4) var<storage, read> hizBuf: array<u32>;
@group(0) @binding(5) var<storage, read_write> visListAll: array<VisBatch>;
// Layout of allIndirectAndCounters:
//   [0..63]: 16 arenas x 4 u32 indirect args (x=atomicCount, y=1, z=1, w=0)
//   [64]: visibleBatches, [65]: drawnPointsDiv64, [66]: farBatches, [67]: nearBatches,
//   [68]: hizCulledBatches, [69]: reqCount
@group(0) @binding(6) var<storage, read_write> allIndirectAndCounters: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> reqRing: array<u32>; // pairs: [nodeIdx, prioU32]
@group(0) @binding(8) var<storage, read_write> touchBits: array<atomic<u32>>;

${HIZ_TEST_FN_WGSL}

fn nodeWantRefine(nd: VirtualNode, camPos: vec3f, projScale: f32, tau: f32) -> bool {
  if (nd.childCount == 0u) { return false; }
  // Exact point-to-AABB distance (Phase 3 P0-1 fix): mathematically monotone under nested box containment!
  let bMin = nd.origin;
  let bMax = nd.origin + nd.extent;
  let dVec = max(bMin - camPos, max(camPos - bMax, vec3f(0.0)));
  let dist = max(0.5, length(dVec));
  let pixelWorldSize = dist / max(projScale, 1.0);
  return nd.spacing > pixelWorldSize * tau;
}

@compute @workgroup_size(256)
fn cullVirtualNodes(@builtin(global_invocation_id) gid: vec3u) {
  let nodeIdx = gid.x;
  if (nodeIdx >= vp.nodeCount) { return; }

  let nd = nodes[nodeIdx];
  let bMin = nd.origin;
  let bExt = nd.extent;
  let bMax = bMin + bExt;

  // 1. Slice & Clip reject
  if (u.flags1.x != 0u) {
    let sMin = u.sliceAndEdl.x - u.sliceAndEdl.y;
    let sMax = u.sliceAndEdl.x + u.sliceAndEdl.y;
    if (u.flags1.y == 0u) {
      if (bMax.x < sMin || bMin.x > sMax) { return; }
    } else {
      if (bMax.y < sMin || bMin.y > sMax) { return; }
    }
  }
  if (u.clipMin.w > 0.5) {
    if (any(bMax < u.clipMin.xyz) || any(bMin > u.clipMax.xyz)) { return; }
  }

  // 2. 6-plane frustum reject
  for (var p = 0; p < 6; p++) {
    let pl = u.frustum[p];
    let px = select(bMin.x, bMax.x, pl.x >= 0.0);
    let py = select(bMin.y, bMax.y, pl.y >= 0.0);
    let pz = select(bMin.z, bMax.z, pl.z >= 0.0);
    if (pl.x * px + pl.y * py + pl.z * pz + pl.w < 0.0) { return; }
  }

  // 3. Bit-exact Flat HLOD Cut Selection with Full Ancestor Chain Walk (Phase 3 P0-1 fix!):
  //    Walks all ancestors (depth <= 12) so a node draws ONLY if EVERY ancestor wants to refine AND
  //    has PT_ALL_KIDS_BIT set -> mathematically guarantees EXACTLY ONE drawn node per root-to-leaf path!
  let camPos = u.camPosAndTime.xyz;
  let projScale = u.screenAndLod.z;
  let tau = select(bitcast<f32>(vp.tauBits), bitcast<f32>(vp.tauBits) * 0.50, u.flags0.z == 0u);

  var anc = nd.parentIdx;
  for (var depth = 0u; depth < 12u; depth++) {
    if (anc == 0xffffffffu) { break; }
    if ((pageTable[anc] & 0x80000000u) == 0u) { return; }
    if (!nodeWantRefine(nodes[anc], camPos, projScale, tau)) { return; }
    anc = nodes[anc].parentIdx;
  }

  let ptEntry = pageTable[nodeIdx];
  let isResident = (ptEntry & 0x40000000u) != 0u;
  if (!isResident) { return; }

  let slotIdx = ptEntry & 0x00ffffffu;
  let allKidsRes = (ptEntry & 0x80000000u) != 0u;

  // Touch slot in 16 KB LRU bitset (even if interior/occluded, keep active branch warm!)
  atomicOr(&touchBits[slotIdx >> 5u], 1u << (slotIdx & 31u));

  let radius = length(bExt) * 0.5;
  let dVec = max(bMin - camPos, max(camPos - bMax, vec3f(0.0)));
  let dist = max(0.5, length(dVec));
  let pixelWorldSize = dist / max(projScale, 1.0);

  let selfWantRefine = nodeWantRefine(nd, camPos, projScale, tau);
  if (selfWantRefine && allKidsRes) {
    return; // All children are resident and pass parentWantRefine + allKidsRes bit-identically!
  }

  // 4. Conservative Hi-Z occlusion check BEFORE emitting child requests (Claude P0-3!)
  if (u.prevCamAndHiz.w > 0.5 && isAabbHizOccluded(bMin, bMax, u.prevViewProj, u.prevCamAndHiz.xyz)) {
    atomicAdd(&allIndirectAndCounters[68], 1u);
    return;
  }

  if (selfWantRefine && !allKidsRes) {
    // Emit missing children into request ring with SSE priority (visible unoccluded nodes only!)
    let sse = nd.spacing / max(pixelWorldSize, 1e-5);
    let prioU = bitcast<u32>(max(sse, 0.0));
    for (var k = 0u; k < nd.childCount; k++) {
      let cId = nd.childFirst + k;
      if ((pageTable[cId] & 0x40000000u) == 0u) {
        let rSlot = atomicAdd(&allIndirectAndCounters[69], 1u);
        if (rSlot < vp.maxReqs) {
          reqRing[rSlot * 2u] = cId;
          reqRing[rSlot * 2u + 1u] = prioU;
        }
      }
    }
    // Fall through and draw OURSELVES cleanly until all siblings materialize!
  }

  // 5. Intra-page R3 prefix LOD + dynamic nearSplat
  let screenDiamPx = (radius * 2.0 / dist) * projScale;
  let maxCount = nd.count;
  var drawCount = maxCount;
  if (u.flags0.z != 0u) {
    let targetPts = u32(clamp(screenDiamPx * screenDiamPx * u.screenAndLod.w * 0.24 + 512.0, 512.0, f32(maxCount)));
    drawCount = min(maxCount, (targetPts + 63u) & ~63u);
  }
  let effSpacing = nd.spacing * sqrt(f32(maxCount) / max(f32(drawCount), 1.0));
  let nearSplat = effSpacing > pixelWorldSize * 1.05;
  var flags = 0u;
  if (nearSplat) { flags |= 2u; }

  let arenaIdx = slotIdx >> 14u; // slotIdx / 16384
  let localVis = atomicAdd(&allIndirectAndCounters[arenaIdx * 4u], 1u);
  if (localVis < vp.arenaVisStride) {
    visListAll[arenaIdx * vp.arenaVisStride + localVis] = VisBatch(slotIdx, drawCount, flags, 0u);
    atomicAdd(&allIndirectAndCounters[64], 1u);
    atomicAdd(&allIndirectAndCounters[65], (drawCount + 63u) >> 6u);
    atomicAdd(&allIndirectAndCounters[66], 1u);
  }
}
`;

// =============================================================================
// 4. INDIRECT COMPUTE DEPTH RASTERIZER (`subgroup_invocation_id` + `wgWon` flag!)
// =============================================================================
export function makeRasterDepthWgsl(enableSubgroups: boolean): string {
  const header = enableSubgroups ? 'enable subgroups;\n' : '';
  const sgParam = enableSubgroups ? '  @builtin(subgroup_invocation_id) sgLane: u32,\n' : '';
  const writeDepthBody = enableSubgroups
    ? /* wgsl */ `
    // 100% subgroup-uniform control flow with spec-correct @builtin(subgroup_invocation_id) tie-break!
    let firstPix = subgroupBroadcastFirst(pix);
    let allSame = subgroupAll(pix == firstPix) && (firstPix != 0xffffffffu) && !nearSplat;
    let sgMaxZ = subgroupMax(zKey);
    let isElected = subgroupElect();
    let peerPix = subgroupShuffleXor(pix, 1u);
    let peerZ = subgroupShuffleXor(zKey, 1u);

    if (allSame) {
      if (isElected) {
        let curZ = atomicLoad(&depthBuf[firstPix]);
        if (sgMaxZ > curZ) {
          atomicMax(&depthBuf[firstPix], sgMaxZ);
          atomicStore(&wgWon, 1u);
        } else if (sgMaxZ == curZ) {
          atomicStore(&wgWon, 1u);
        }
      }
    } else if (valid) {
      let pairSkip = (peerPix == pix) && ((peerZ > zKey) || (peerZ == zKey && (sgLane & 1u) != 0u));
      if (!pairSkip) {
        let curZ = atomicLoad(&depthBuf[pix]);
        if (zKey > curZ) {
          atomicMax(&depthBuf[pix], zKey);
          atomicStore(&wgWon, 1u);
        } else if (zKey == curZ) {
          atomicStore(&wgWon, 1u);
        }
      }
      if (nearSplat && px + 1u < W && py + 1u < H) {
        let p1 = pix + 1u;
        let c1 = atomicLoad(&depthBuf[p1]);
        if (zKey > c1) { atomicMax(&depthBuf[p1], zKey); atomicStore(&wgWon, 1u); } else if (zKey == c1) { atomicStore(&wgWon, 1u); }
        let p2 = pix + W;
        let c2 = atomicLoad(&depthBuf[p2]);
        if (zKey > c2) { atomicMax(&depthBuf[p2], zKey); atomicStore(&wgWon, 1u); } else if (zKey == c2) { atomicStore(&wgWon, 1u); }
        let p3 = pix + W + 1u;
        let c3 = atomicLoad(&depthBuf[p3]);
        if (zKey > c3) { atomicMax(&depthBuf[p3], zKey); atomicStore(&wgWon, 1u); } else if (zKey == c3) { atomicStore(&wgWon, 1u); }
      }
    }`
    : /* wgsl */ `
    if (valid) {
      let curZ = atomicLoad(&depthBuf[pix]);
      if (zKey > curZ) {
        atomicMax(&depthBuf[pix], zKey);
        atomicStore(&wgWon, 1u);
      } else if (zKey == curZ) {
        atomicStore(&wgWon, 1u);
      }
      if (nearSplat && px + 1u < W && py + 1u < H) {
        let p1 = pix + 1u;
        let c1 = atomicLoad(&depthBuf[p1]);
        if (zKey > c1) { atomicMax(&depthBuf[p1], zKey); atomicStore(&wgWon, 1u); } else if (zKey == c1) { atomicStore(&wgWon, 1u); }
        let p2 = pix + W;
        let c2 = atomicLoad(&depthBuf[p2]);
        if (zKey > c2) { atomicMax(&depthBuf[p2], zKey); atomicStore(&wgWon, 1u); } else if (zKey == c2) { atomicStore(&wgWon, 1u); }
        let p3 = pix + W + 1u;
        let c3 = atomicLoad(&depthBuf[p3]);
        if (zKey > c3) { atomicMax(&depthBuf[p3], zKey); atomicStore(&wgWon, 1u); } else if (zKey == c3) { atomicStore(&wgWon, 1u); }
      }
    }`;

  return /* wgsl */ `${header}
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(2) var<storage, read_write> visList: array<VisBatch>;
@group(0) @binding(3) var<storage, read> inPhi: array<u32>;
@group(0) @binding(4) var<storage, read> inPlo: array<u32>;
@group(0) @binding(5) var<storage, read_write> depthBuf: array<atomic<u32>>;

var<workgroup> wgWon: atomic<u32>;
var<workgroup> wgDrawCount: u32;
var<workgroup> wgFlags: u32;

@compute @workgroup_size(256)
fn rasterDepth(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
${sgParam}) {
  let vb = visList[wg.x];
  if (lid.x == 0u) {
    atomicStore(&wgWon, 0u);
    wgDrawCount = vb.drawCount;
    wgFlags = vb.flags;
  }
  let drawCount = workgroupUniformLoad(&wgDrawCount);
  let flagsUniform = workgroupUniformLoad(&wgFlags);

  let bh = batches[vb.batchIdx];
  let origin = bh.origin;
  let extent = bh.extent;
  let startInShard = bh.startInShard;
  let usePlo = (flagsUniform & 1u) != 0u;
  let nearSplat = (flagsUniform & 2u) != 0u;

  let W = u32(u.screenAndLod.x);
  let H = u32(u.screenAndLod.y);
  let camPos = u.camPosAndTime.xyz;
  let sliceOn = u.flags1.x != 0u;
  let sliceAxis = u.flags1.y;
  let slicePos = u.sliceAndEdl.x;
  let sliceHalf = u.sliceAndEdl.y;
  let clipOn = u.clipMin.w > 0.5;

  let loopEnd = (drawCount + 255u) & ~255u;
  for (var base = 0u; base < loopEnd; base += 256u) {
    let i = base + lid.x;
    var valid = i < drawCount;
    var px = 0u;
    var py = 0u;
    var pix = 0xffffffffu;
    var zKey = 0u;

    if (valid) {
      let idx = startInShard + i;
      let phi = inPhi[idx];
      var pos: vec3f;
      if (usePlo) {
        pos = decodePosFine(origin, extent, phi, inPlo[idx]);
      } else {
        pos = decodePosCoarse(origin, extent, phi);
      }

      if (sliceOn) {
        let cVal = select(pos.y, pos.x, sliceAxis == 0u);
        if (abs(cVal - slicePos) > sliceHalf) { valid = false; }
      }
      if (valid && clipOn) {
        if (any(pos < u.clipMin.xyz) || any(pos > u.clipMax.xyz)) { valid = false; }
      }
      if (valid) {
        let effPos = applyJitterIfEnabled(pos, u.utmOriginAndJitter);
        let clip = u.viewProj * vec4f(effPos - camPos, 1.0);
        if (clip.w > 0.1) {
          let ndc = clip.xyz / clip.w;
          if (ndc.x >= -1.0 && ndc.x <= 1.0 && ndc.y >= -1.0 && ndc.y <= 1.0 && ndc.z > 0.0 && ndc.z < 1.0) {
            px = u32((ndc.x * 0.5 + 0.5) * f32(W));
            py = u32((0.5 - ndc.y * 0.5) * f32(H));
            if (px < W && py < H) {
              pix = py * W + px;
              zKey = bitcast<u32>(1.0 - ndc.z);
            } else {
              valid = false;
            }
          } else {
            valid = false;
          }
        } else {
          valid = false;
        }
      }
    }
${writeDepthBody}
  }

  workgroupBarrier();
  if (lid.x == 0u && atomicLoad(&wgWon) != 0u) {
    visList[wg.x].wonDepth = 1u;
  }
}
`;
}

// =============================================================================
// 5. INDIRECT COMPUTE VISIBILITY ID (Skips non-winning batches + 1-ULP tol + frameTag!)
// =============================================================================
export const RASTER_ID_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(2) var<storage, read> visList: array<VisBatch>;
@group(0) @binding(3) var<storage, read> inPhi: array<u32>;
@group(0) @binding(4) var<storage, read> inPlo: array<u32>;
@group(0) @binding(5) var<storage, read> inAN: array<u32>;
@group(0) @binding(6) var<storage, read> depthBuf: array<u32>;
@group(0) @binding(7) var<storage, read_write> winGbuf: array<PixelHit>;

fn zMatch(dbZ: u32, zKey: u32) -> bool {
  return dbZ != 0u && (zKey + 1u >= dbZ) && (dbZ + 1u >= zKey);
}

@compute @workgroup_size(256)
fn rasterId(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let vb = visList[wg.x];
  // Zero-cost skip for every batch that never touched a winning pixel in rasterDepth!
  if (vb.wonDepth == 0u) { return; }

  let bh = batches[vb.batchIdx];
  let origin = bh.origin;
  let extent = bh.extent;
  let startInShard = bh.startInShard;
  let drawCount = vb.drawCount;
  let usePlo = (vb.flags & 1u) != 0u;
  let nearSplat = (vb.flags & 2u) != 0u;
  let hasPloGlobal = u.sliceAndEdl.w > 0.5;
  let frameTagShifted = u.flags0.x & 0xffff0000u;

  let W = u32(u.screenAndLod.x);
  let H = u32(u.screenAndLod.y);
  let camPos = u.camPosAndTime.xyz;
  let sliceOn = u.flags1.x != 0u;
  let sliceAxis = u.flags1.y;
  let slicePos = u.sliceAndEdl.x;
  let sliceHalf = u.sliceAndEdl.y;
  let clipOn = u.clipMin.w > 0.5;

  for (var i = lid.x; i < drawCount; i += 256u) {
    let idx = startInShard + i;
    let phi = inPhi[idx];
    var pos: vec3f;
    if (usePlo) {
      pos = decodePosFine(origin, extent, phi, inPlo[idx]);
    } else {
      pos = decodePosCoarse(origin, extent, phi);
    }

    if (sliceOn) {
      let cVal = select(pos.y, pos.x, sliceAxis == 0u);
      if (abs(cVal - slicePos) > sliceHalf) { continue; }
    }
    if (clipOn) {
      if (any(pos < u.clipMin.xyz) || any(pos > u.clipMax.xyz)) { continue; }
    }

    let effPos = applyJitterIfEnabled(pos, u.utmOriginAndJitter);
    let clip = u.viewProj * vec4f(effPos - camPos, 1.0);
    if (clip.w <= 0.1) { continue; }
    let ndc = clip.xyz / clip.w;
    if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) { continue; }

    let px = u32((ndc.x * 0.5 + 0.5) * f32(W));
    let py = u32((0.5 - ndc.y * 0.5) * f32(H));
    if (px >= W || py >= H) { continue; }

    let zKey = bitcast<u32>(1.0 - ndc.z);
    let pix = py * W + px;

    let hitMain = zMatch(depthBuf[pix], zKey);
    var hit1 = false; var hit2 = false; var hit3 = false;
    if (nearSplat && px + 1u < W && py + 1u < H) {
      hit1 = zMatch(depthBuf[pix + 1u], zKey);
      hit2 = zMatch(depthBuf[pix + W], zKey);
      hit3 = zMatch(depthBuf[pix + W + 1u], zKey);
    }
    if (!hitMain && !hit1 && !hit2 && !hit3) { continue; }

    var finePos = pos;
    if (hasPloGlobal && !usePlo) {
      finePos = decodePosFine(origin, extent, phi, inPlo[idx]);
    }
    let ptId = ((vb.batchIdx << 13u) | i) + 1u;
    let hit = PixelHit(
      ptId,
      inAN[idx],
      ((phi >> 30u) & 3u) | frameTagShifted,
      zKey,
      finePos.x,
      finePos.y,
      finePos.z,
      clip.w,
    );

    if (hitMain) { winGbuf[pix] = hit; }
    if (hit1) { winGbuf[pix + 1u] = hit; }
    if (hit2) { winGbuf[pix + W] = hit; }
    if (hit3) { winGbuf[pix + W + 1u] = hit; }
  }
}
`;

// =============================================================================
// 6. FULLSCREEN RESOLVE (Bounded EDL + Live Solarpunk Show + Mirror Lagoon)
// =============================================================================
export const RESOLVE_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> winGbuf: array<PixelHit>;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex fn vsMain(@builtin(vertex_index) vi: u32) -> VsOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: VsOut;
  o.pos = vec4f(p[vi], 0.0, 1.0);
  o.uv = vec2f(p[vi].x * 0.5 + 0.5, 0.5 - p[vi].y * 0.5);
  return o;
}

struct FsOut {
  @location(0) color: vec4f,
  @builtin(frag_depth) depth: f32,
};

fn skyColor(dir: vec3f, isDaylight: bool, t: f32) -> vec3f {
  let hz = clamp(dir.z, -1.0, 1.0);
  if (isDaylight) {
    if (hz < 0.0) { return mix(vec3f(0.42, 0.60, 0.76), vec3f(0.08, 0.22, 0.38), clamp(-hz * 3.5, 0.0, 1.0)); }
    return mix(vec3f(0.68, 0.80, 0.92), vec3f(0.18, 0.42, 0.76), pow(hz, 0.55));
  }
  if (hz < 0.0) {
    let shoreGlow = vec3f(0.32, 0.16, 0.22);
    let deepBay = vec3f(0.025, 0.048, 0.105);
    let wave = 0.5 + 0.5 * sin(dir.x * 90.0 + t * 1.4) * cos(dir.y * 75.0 - t * 1.1);
    var bay = mix(shoreGlow, deepBay, pow(clamp(-hz * 4.2, 0.0, 1.0), 0.55));
    let sunAz = normalize(vec2f(-0.78, 0.42));
    let align = max(dot(normalize(dir.xy + vec2f(1e-5)), sunAz), 0.0);
    bay += vec3f(0.75, 0.38, 0.18) * pow(align, 14.0) * (0.35 + 0.65 * wave) * exp(hz * 6.0) * 0.45;
    return bay;
  }
  let zenith = vec3f(0.022, 0.036, 0.105);
  let mid = vec3f(0.085, 0.078, 0.215);
  let horizon = vec3f(0.54, 0.22, 0.20);
  var col = mix(horizon, mid, smoothstep(0.0, 0.18, hz));
  col = mix(col, zenith, smoothstep(0.14, 0.62, hz));
  let sunDir = normalize(vec3f(-0.78, 0.42, 0.14));
  let sDot = max(dot(dir, sunDir), 0.0);
  col += vec3f(0.92, 0.42, 0.16) * pow(sDot, 8.0) * 0.48;
  col += vec3f(1.0, 0.78, 0.42) * pow(sDot, 72.0) * 0.55;
  if (hz > 0.12) {
    let h = hash12(floor(dir.xy / max(hz, 0.08) * 160.0));
    if (h > 0.996) {
      col += vec3f(0.85, 0.92, 1.0) * smoothstep(0.12, 0.38, hz) * (0.6 + 0.4 * sin(t * 2.5 + h * 120.0)) * 0.85;
    }
  }
  return col;
}

fn evalLagoon(rayOrigin: vec3f, rayDir: vec3f, maxDist: f32, isDaylight: bool, t: f32, outHitDepth: ptr<function, f32>) -> vec4f {
  if (rayDir.z >= -0.002) { return vec4f(0.0); }
  let dist = (0.08 - rayOrigin.z) / rayDir.z;
  if (dist <= 0.1 || dist >= maxDist) { return vec4f(0.0); }
  let wp = rayOrigin + rayDir * dist;
  if (wp.x < -46.0 || wp.x > 46.0 || wp.y < 18.2 || wp.y > 46.5) { return vec4f(0.0); }
  if (length(wp.xy - vec2f(0.0, 56.0)) < 22.4) { return vec4f(0.0); }

  let r1 = sin(wp.x * 1.9 + t * 1.4) * cos(wp.y * 2.3 - t * 1.1);
  let r2 = sin((wp.x * 0.8 - wp.y * 1.1) * 3.4 + t * 1.9);
  let rNorm = normalize(vec3f((r1 + r2 * 0.5) * 0.032, (r1 - r2 * 0.6) * 0.032, 1.0));
  let refl = reflect(rayDir, rNorm);
  let fres = clamp(0.18 + 0.82 * pow(1.0 - max(dot(-rayDir, rNorm), 0.0), 4.0), 0.0, 1.0);
  var reflCol = skyColor(refl, isDaylight, t);
  if (!isDaylight) {
    let rotAlign = max(dot(normalize(refl.xy + vec2f(1e-5)), normalize(vec2f(0.0, 56.0) - wp.xy)), 0.0);
    let rotRefl = pow(rotAlign, 6.0) * smoothstep(0.0, 0.55, refl.z) * (1.0 - smoothstep(0.45, 0.92, refl.z));
    let showTint = showColourAt(vec3f(wp.x * 0.4, 56.0, 20.0 + refl.z * 26.0), t);
    reflCol += (vec3f(0.98, 0.68, 0.34) * 0.72 + showTint * 0.58) * rotRefl * (0.75 + 0.35 * r1);
    let pyAlign = max(dot(normalize(refl.xy + vec2f(1e-5)), normalize(vec2f(0.0, 12.6) - wp.xy)), 0.0);
    reflCol += vec3f(0.95, 0.66, 0.32) * pow(pyAlign, 18.0) * 0.55;
  }
  let deepWater = select(vec3f(0.03, 0.08, 0.14), vec3f(0.08, 0.24, 0.32), isDaylight);
  var waterCol = mix(deepWater, reflCol, fres * 0.86);
  let edgeDist = min(min(wp.y - 18.2, 46.0 - abs(wp.x)), length(wp.xy - vec2f(0.0, 56.0)) - 22.4);
  waterCol += vec3f(0.45, 0.68, 0.72) * exp(-edgeDist * 1.2) * 0.18;
  let clipW = u.viewProj * vec4f(wp - rayOrigin, 1.0);
  *outHitDepth = clamp(clipW.z / max(clipW.w, 1e-4), 0.0, 1.0);
  return vec4f(waterCol, 1.0);
}

fn fetchBestHit(px: i32, py: i32, W: i32, H: i32, fillEnabled: bool, frameTag: u32) -> PixelHit {
  let center = winGbuf[u32(py * W + px)];
  let centerValid = center.id != 0u && ((center.uplight >> 16u) == frameTag);
  if (centerValid || !fillEnabled) {
    if (!centerValid) {
      return PixelHit(0u, 0u, 0u, 0u, 0.0, 0.0, 0.0, 0.0);
    }
    return center;
  }
  var best = PixelHit(0u, 0u, 0u, 0u, 0.0, 0.0, 0.0, 0.0);
  var bestDepthU = 0u;
  var neighborCount = 0u;
  let offs = array<vec2i, 8>(
    vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1),
    vec2i(-1, -1), vec2i(1, -1), vec2i(-1, 1), vec2i(1, 1),
  );
  for (var k = 0; k < 8; k++) {
    let nx = px + offs[k].x; let ny = py + offs[k].y;
    if (nx < 0 || nx >= W || ny < 0 || ny >= H) { continue; }
    let h = winGbuf[u32(ny * W + nx)];
    if (h.id != 0u && ((h.uplight >> 16u) == frameTag)) {
      neighborCount++;
      if (h.depthU > bestDepthU) { bestDepthU = h.depthU; best = h; }
    }
  }
  if (neighborCount >= 2u) { return best; }
  return PixelHit(0u, 0u, 0u, 0u, 0.0, 0.0, 0.0, 0.0);
}

@fragment fn fsMain(i: VsOut) -> FsOut {
  let W = i32(u.screenAndLod.x);
  let H = i32(u.screenAndLod.y);
  let px = clamp(i32(floor(i.pos.x)), 0, W - 1);
  let py = clamp(i32(floor(i.pos.y)), 0, H - 1);
  let frameTag = (u.flags0.x >> 16u) & 65535u;

  let ndc = vec2f(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
  let farP = u.invViewProj * vec4f(ndc, 1.0, 1.0);
  let rayDir = normalize(farP.xyz / max(farP.w, 1e-5));
  let isDaylight = (u.flags0.x & 15u) == 1u;

  let hit = fetchBestHit(px, py, W, H, u.flags0.w != 0u, frameTag);
  let pointDist = select(1e6, hit.linDepth, hit.id != 0u);

  var lagoonDepth = 1.0;
  let isPhotoOrExt = (u.flags0.x & 256u) != 0u;
  let lagoon = select(
    evalLagoon(u.camPosAndTime.xyz, rayDir, pointDist, isDaylight, u.camPosAndTime.w, &lagoonDepth),
    vec4f(0.0),
    isPhotoOrExt,
  );
  if (lagoon.w > 0.5) {
    let c = lagoon.rgb;
    var o: FsOut;
    o.color = vec4f(pow(clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
    o.depth = lagoonDepth;
    return o;
  }

  if (hit.id == 0u) {
    let c = skyColor(rayDir, isDaylight, u.camPosAndTime.w);
    var o: FsOut;
    o.color = vec4f(pow(clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
    o.depth = 1.0;
    return o;
  }

  let p = vec3f(hit.wx, hit.wy, hit.wz);
  let n = unpackNormal(hit.an);
  var col = shadePointColor(p, n, hit.an, hit.uplight, u);

  if (u.flags0.y != 0u) {
    let cLog = log2(max(hit.linDepth, 0.1));
    var response = 0.0;
    var samples = 0.0;
    let edlOffs = array<vec2i, 8>(
      vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1),
      vec2i(-1, -1), vec2i(1, -1), vec2i(-1, 1), vec2i(1, 1),
    );
    for (var k = 0; k < 8; k++) {
      let nx = px + edlOffs[k].x; let ny = py + edlOffs[k].y;
      if (nx < 0 || nx >= W || ny < 0 || ny >= H) { continue; }
      let nh = winGbuf[u32(ny * W + nx)];
      if (nh.id != 0u && ((nh.uplight >> 16u) == frameTag)) {
        response += clamp(cLog - log2(max(nh.linDepth, 0.1)), 0.0, 0.16);
        samples += 1.0;
      }
    }
    if (samples > 0.0) {
      col *= clamp(exp(-(response / samples) * u.sliceAndEdl.z * 9.5), 0.52, 1.0);
    }
  }

  if (u.flags1.x != 0u) {
    let cVal = select(p.y, p.x, u.flags1.y == 0u);
    let edge = 1.0 - smoothstep(u.sliceAndEdl.y * 0.78, u.sliceAndEdl.y, abs(cVal - u.sliceAndEdl.x));
    col += vec3f(0.15, 0.85, 0.95) * (1.0 - edge) * 0.35;
  }

  let mapped = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  var out: FsOut;
  out.color = vec4f(pow(clamp(mapped, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
  out.depth = clamp(1.0 - bitcast<f32>(hit.depthU), 0.0, 1.0);
  return out;
}
`;

// =============================================================================
// 7. UNIFIED 2D GAUSSIAN SURFEL PIPELINE (7 STORAGE BINDINGS!)
// =============================================================================
export const SPLAT_BUILD_WGSL = /* wgsl */ `
${COMMON_WGSL}

struct Surfel {
  posAndRad: vec4f,
  anAndMeta: vec4u, // x = packed AN, y = uplight2, z = ptId, w = pad
};

struct SplatParams {
  maxSurfels: u32,
  strideScale: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> sp: SplatParams;
@group(0) @binding(2) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(3) var<storage, read> visList: array<VisBatch>;
@group(0) @binding(4) var<storage, read> inPhi: array<u32>;
@group(0) @binding(5) var<storage, read> inPlo: array<u32>;
@group(0) @binding(6) var<storage, read> inAN: array<u32>;
@group(0) @binding(7) var<storage, read_write> surfels: array<Surfel>;
@group(0) @binding(8) var<storage, read_write> drawIndirect: array<atomic<u32>>;

@compute @workgroup_size(256)
fn buildSurfels(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let vb = visList[wg.x];
  let bh = batches[vb.batchIdx];
  let origin = bh.origin;
  let extent = bh.extent;
  let startInShard = bh.startInShard;
  let spacing = bh.spacing;
  let count = min(vb.drawCount, max(64u, vb.drawCount / max(sp.strideScale, 1u)));
  let hasPlo = u.sliceAndEdl.w > 0.5;

  let densityRatio = f32(bh.count) / max(f32(count), 1.0);
  let surfelRad = clamp(spacing * sqrt(densityRatio) * 1.45, 0.035, 0.85);

  let sliceOn = u.flags1.x != 0u;
  let sliceAxis = u.flags1.y;
  let slicePos = u.sliceAndEdl.x;
  let sliceHalf = u.sliceAndEdl.y;
  let clipOn = u.clipMin.w > 0.5;

  for (var i = lid.x; i < count; i += 256u) {
    let idx = startInShard + i;
    let phi = inPhi[idx];
    var pos: vec3f;
    if (hasPlo) {
      pos = decodePosFine(origin, extent, phi, inPlo[idx]);
    } else {
      pos = decodePosCoarse(origin, extent, phi);
    }
    if (sliceOn) {
      let cVal = select(pos.y, pos.x, sliceAxis == 0u);
      if (abs(cVal - slicePos) > sliceHalf) { continue; }
    }
    if (clipOn) {
      if (any(pos < u.clipMin.xyz) || any(pos > u.clipMax.xyz)) { continue; }
    }
    let slot = atomicAdd(&drawIndirect[1], 1u);
    if (slot >= sp.maxSurfels) {
      atomicMin(&drawIndirect[1], sp.maxSurfels);
      return;
    }
    let ptId = ((vb.batchIdx << 13u) | i) + 1u;
    surfels[slot] = Surfel(vec4f(pos, surfelRad), vec4u(inAN[idx], (phi >> 30u) & 3u, ptId, 0u));
  }
}
`;

export const SPLAT_RENDER_WGSL = /* wgsl */ `
${COMMON_WGSL}

struct Surfel {
  posAndRad: vec4f,
  anAndMeta: vec4u,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> surfels: array<Surfel>;

struct SplatVOut {
  @builtin(position) pos: vec4f,
  @location(0) localUV: vec2f,
  @location(1) color: vec3f,
};

fn buildTangentBasis(n: vec3f) -> mat2x3<f32> {
  let up = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(n.z) > 0.92);
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return mat2x3<f32>(t, b);
}

@vertex fn vsSplatDepth(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SplatVOut {
  let s = surfels[ii];
  let p = applyJitterIfEnabled(s.posAndRad.xyz, u.utmOriginAndJitter);
  let rad = s.posAndRad.w;
  let n = unpackNormal(s.anAndMeta.x);
  let tb = buildTangentBasis(n);
  var corners = array<vec2f, 6>(vec2f(-1.0,-1.0), vec2f(1.0,-1.0), vec2f(-1.0,1.0), vec2f(1.0,-1.0), vec2f(1.0,1.0), vec2f(-1.0,1.0));
  let uv = corners[vi];
  let viewDir = normalize(u.camPosAndTime.xyz - p);
  let wp = p + (tb[0] * uv.x + tb[1] * uv.y) * (rad * 1.18) - viewDir * (rad * 0.42);
  var o: SplatVOut;
  o.pos = u.viewProj * vec4f(wp - u.camPosAndTime.xyz, 1.0);
  o.localUV = uv;
  o.color = vec3f(0.0);
  return o;
}

@fragment fn fsSplatDepth(i: SplatVOut) {
  if (dot(i.localUV, i.localUV) > 1.0) { discard; }
}

@vertex fn vsSplatAccum(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SplatVOut {
  let s = surfels[ii];
  let p = applyJitterIfEnabled(s.posAndRad.xyz, u.utmOriginAndJitter);
  let rad = s.posAndRad.w;
  let n = unpackNormal(s.anAndMeta.x);
  let tb = buildTangentBasis(n);
  var corners = array<vec2f, 6>(vec2f(-1.0,-1.0), vec2f(1.0,-1.0), vec2f(-1.0,1.0), vec2f(1.0,-1.0), vec2f(1.0,1.0), vec2f(-1.0,1.0));
  let uv = corners[vi];
  let wp = p + (tb[0] * uv.x + tb[1] * uv.y) * (rad * 1.38);
  var o: SplatVOut;
  o.pos = u.viewProj * vec4f(wp - u.camPosAndTime.xyz, 1.0);
  o.localUV = uv;
  o.color = shadePointColor(p, n, s.anAndMeta.x, s.anAndMeta.y, u);
  return o;
}

@fragment fn fsSplatAccum(i: SplatVOut) -> @location(0) vec4f {
  let r2 = dot(i.localUV, i.localUV);
  if (r2 > 1.0) { discard; }
  let w = exp(-2.75 * r2);
  return vec4f(i.color * w, w);
}
`;

export const SPLAT_RESOLVE_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var accumTex: texture_2d<f32>;
@group(0) @binding(2) var depthTex: texture_depth_2d;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex fn vsMain(@builtin(vertex_index) vi: u32) -> VsOut {
  var p = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: VsOut;
  o.pos = vec4f(p[vi], 0.0, 1.0);
  o.uv = vec2f(p[vi].x * 0.5 + 0.5, 0.5 - p[vi].y * 0.5);
  return o;
}

fn skyColorSplat(dir: vec3f, isDaylight: bool, t: f32) -> vec3f {
  let hz = clamp(dir.z, -1.0, 1.0);
  if (isDaylight) {
    if (hz < 0.0) { return mix(vec3f(0.42, 0.60, 0.76), vec3f(0.08, 0.22, 0.38), clamp(-hz * 3.5, 0.0, 1.0)); }
    return mix(vec3f(0.68, 0.80, 0.92), vec3f(0.18, 0.42, 0.76), pow(hz, 0.55));
  }
  if (hz < 0.0) { return mix(vec3f(0.32, 0.16, 0.22), vec3f(0.025, 0.048, 0.105), pow(clamp(-hz * 4.2, 0.0, 1.0), 0.55)); }
  let zenith = vec3f(0.022, 0.036, 0.105);
  let mid = vec3f(0.085, 0.078, 0.215);
  let horizon = vec3f(0.54, 0.22, 0.20);
  var col = mix(horizon, mid, smoothstep(0.0, 0.18, hz));
  col = mix(col, zenith, smoothstep(0.14, 0.62, hz));
  let sunDir = normalize(vec3f(-0.78, 0.42, 0.14));
  let sDot = max(dot(dir, sunDir), 0.0);
  col += vec3f(0.92, 0.42, 0.16) * pow(sDot, 8.0) * 0.48 + vec3f(1.0, 0.78, 0.42) * pow(sDot, 72.0) * 0.55;
  if (hz > 0.12) {
    let h = hash12(floor(dir.xy / max(hz, 0.08) * 160.0));
    if (h > 0.996) { col += vec3f(0.85, 0.92, 1.0) * smoothstep(0.12, 0.38, hz) * (0.6 + 0.4 * sin(t * 2.5 + h * 120.0)) * 0.85; }
  }
  return col;
}

@fragment fn fsMain(i: VsOut) -> @location(0) vec4f {
  let dims = textureDimensions(accumTex);
  let coord = vec2i(clamp(i32(i.pos.x), 0, i32(dims.x) - 1), clamp(i32(i.pos.y), 0, i32(dims.y) - 1));
  let acc = textureLoad(accumTex, coord, 0);
  let z = textureLoad(depthTex, coord, 0);
  let isDaylight = (u.flags0.x & 15u) == 1u;
  let ndc = vec2f(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
  let farP = u.invViewProj * vec4f(ndc, 1.0, 1.0);
  let rayDir = normalize(farP.xyz / max(farP.w, 1e-5));

  var col = skyColorSplat(rayDir, isDaylight, u.camPosAndTime.w);
  if (acc.a > 0.002 && z < 0.9999) {
    col = acc.rgb / acc.a;
  } else if (rayDir.z < -0.002) {
    let dist = (0.08 - u.camPosAndTime.xyz.z) / rayDir.z;
    if (dist > 0.1) {
      let wp = u.camPosAndTime.xyz + rayDir * dist;
      if (wp.x >= -46.0 && wp.x <= 46.0 && wp.y >= 18.2 && wp.y <= 46.5 && length(wp.xy - vec2f(0.0, 56.0)) >= 22.4) {
        let t = u.camPosAndTime.w;
        let r1 = sin(wp.x * 1.9 + t * 1.4) * cos(wp.y * 2.3 - t * 1.1);
        let rNorm = normalize(vec3f(r1 * 0.03, -r1 * 0.03, 1.0));
        let refl = reflect(rayDir, rNorm);
        let fres = clamp(0.2 + 0.8 * pow(1.0 - max(dot(-rayDir, rNorm), 0.0), 4.0), 0.0, 1.0);
        var rc = skyColorSplat(refl, isDaylight, t);
        if (!isDaylight) {
          let showTint = showColourAt(vec3f(wp.x * 0.4, 56.0, 22.0 + refl.z * 24.0), t);
          rc += (vec3f(0.96, 0.66, 0.34) * 0.65 + showTint * 0.5) * smoothstep(0.0, 0.5, refl.z);
        }
        col = mix(vec3f(0.03, 0.08, 0.14), rc, fres * 0.85);
      }
    }
  }
  let mapped = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  return vec4f(pow(clamp(mapped, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
}
`;

// =============================================================================
// 8. GPU POINT QUERY (7 STORAGE BINDINGS! Exact 10/20-bit Radius & Slab Query)
// =============================================================================
export const QUERY_WGSL = /* wgsl */ `
${COMMON_WGSL}

struct QueryParams {
  centerAndRad: vec4f,
  modeAndCaps: vec4u, // x = mode (0=sphere, 1=X slab, 2=Y slab), y = candCount, z = maxOut, w = stepStride | (hasPlo<<16)
};

struct QueryPointOut {
  posAndInten: vec4f,
  anAndId: vec4u, // x = packed AN, y = uplight, z = ptId, w = pad
};

@group(0) @binding(0) var<uniform> qp: QueryParams;
@group(0) @binding(1) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(2) var<storage, read> candBatches: array<u32>;
@group(0) @binding(3) var<storage, read> inPhi: array<u32>;
@group(0) @binding(4) var<storage, read> inPlo: array<u32>;
@group(0) @binding(5) var<storage, read> inAN: array<u32>;
@group(0) @binding(6) var<storage, read_write> outPts: array<QueryPointOut>;
@group(0) @binding(7) var<storage, read_write> outCount: atomic<u32>;

@compute @workgroup_size(256)
fn queryPoints(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  if (wg.x >= qp.modeAndCaps.y) { return; }
  let batchIdx = candBatches[wg.x];
  let bh = batches[batchIdx];
  let origin = bh.origin;
  let extent = bh.extent;
  let startInShard = bh.startInShard;
  let count = bh.count;
  let step = max(1u, qp.modeAndCaps.w & 65535u);
  let hasPlo = (qp.modeAndCaps.w >> 16u) != 0u;
  let mode = qp.modeAndCaps.x;
  let r2Max = qp.centerAndRad.w * qp.centerAndRad.w;

  for (var i = lid.x * step; i < count; i += 256u * step) {
    let idx = startInShard + i;
    let phi = inPhi[idx];
    var pos: vec3f;
    if (hasPlo) {
      pos = decodePosFine(origin, extent, phi, inPlo[idx]);
    } else {
      pos = decodePosCoarse(origin, extent, phi);
    }
    var ok = false;
    if (mode == 0u) {
      let d = pos - qp.centerAndRad.xyz;
      ok = dot(d, d) <= r2Max;
    } else if (mode == 1u) {
      ok = abs(pos.x - qp.centerAndRad.x) <= qp.centerAndRad.w;
    } else {
      ok = abs(pos.y - qp.centerAndRad.y) <= qp.centerAndRad.w;
    }
    if (!ok) { continue; }
    let slot = atomicAdd(&outCount, 1u);
    if (slot >= qp.modeAndCaps.z) { return; }
    let an = inAN[idx];
    let rgb = unpackRgb(an);
    let inten = clamp(dot(rgb, vec3f(0.299, 0.587, 0.114)) * 255.0, 15.0, 255.0);
    let ptId = ((batchIdx << 13u) | i) + 1u;
    outPts[slot] = QueryPointOut(vec4f(pos, inten), vec4u(an, (phi >> 30u) & 3u, ptId, 0u));
  }
}
`;

// =============================================================================
// 9. 3D CAD OVERLAY
// =============================================================================
export const CAD_OVERLAY_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;

struct VIn {
  @location(0) pos: vec3f,
  @location(1) col: vec4f,
};

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) col: vec4f,
};

@vertex fn vsOverlay(v: VIn) -> VOut {
  var o: VOut;
  o.pos = u.viewProj * vec4f(v.pos - u.camPosAndTime.xyz, 1.0);
  o.pos.z = max(0.0, o.pos.z - 0.00025 * o.pos.w);
  o.col = v.col;
  return o;
}

@fragment fn fsOverlay(i: VOut) -> @location(0) vec4f {
  return i.col;
}
`;
