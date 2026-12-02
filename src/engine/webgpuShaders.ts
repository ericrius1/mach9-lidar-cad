/**
 * Pure WebGPU WGSL Compute & Render Shaders
 *
 * Implements:
 *   1. GENERATE_WGSL      — One-time GPU compute materialization of up to 500M stored points
 *                           into Schütz HPG 2022 16 B/pt SoA adaptive-precision format (Phi, Plo, A, N)
 *                           in R2 low-discrepancy order for free O(1) prefix LOD.
 *   2. CULL_WGSL          — 6-plane Gribb–Hartmann frustum + slice culling, adaptive prefix LOD
 *                           count selection, adaptive 4B/8B precision selection, indirect dispatch.
 *   3. RASTER_DEPTH_WGSL  — Indirect compute depth rasterizer (4B Phi far / 8B Phi+Plo near),
 *                           early-Z contention killer, camera-relative RTC + Float32 jitter toggle.
 *   4. RASTER_ID_WGSL     — Indirect compute visibility ID & G-buffer writer (7 storage bindings,
 *                           100% portable WebGPU baseline; reads A & N ONLY for winning pixels).
 *   5. RESOLVE_WGSL       — Fullscreen pixel resolve: optional bilateral close-up hole fill,
 *                           Eye-Dome Lighting (EDL), live Solarpunk Flower-of-Life & Rose Window
 *                           projection show, analytical mirror Reflecting Lagoon, RANSAC heatmap.
 *   6. SPLAT_*_WGSL       — Unified 2D Gaussian Surfel (Zwicker/Botsch order-independent EWA)
 *                           pipeline reading the exact same sharded point buffers.
 *   7. QUERY_WGSL         — GPU radius & cross-section slab point query returning exact 20-bit (~8µm)
 *                           points for PCA snapping, RANSAC plane fitting, and 2D profile extraction.
 *   8. CAD_OVERLAY_WGSL   — Depth-tested 3D CAD polylines, distance/clearance leaders, plane grid.
 */

export const COMMON_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

struct BatchHeader {
  originAndStart: vec4f, // xyz = origin, bitcast<u32>(w) = startInShard
  extentAndCount: vec4f, // xyz = extent, bitcast<u32>(w) = count (<= 8192)
  info: vec4u,           // x = bitcast<u32>(spacing), y = shard|subIdx<<8|subCnt<<20, z = cls|mat<<8|primType<<16, w = primIndex
};

struct PrimRecord {
  info: vec4u, // x = primType, y = matId, z = asprsClass, w = pad
  p0: vec4f,
  p1: vec4f,
  p2: vec4f,
};

struct VisBatch {
  batchIdx: u32,
  drawCount: u32,
  flags: u32, // bit 0 = usePlo (20-bit), bit 1 = near2x2Splat
  pad: u32,
};

struct PixelHit {
  id: u32,      // 1-indexed global point id ((batchIdx << 13 | localIdx) + 1), 0 = sky
  attr: u32,    // r8 | g8<<8 | b8<<16 | asprsClass8<<24
  norm: u32,    // octNx8 | octNy8<<8 | intensity8<<16 | (mat4 | uplight2<<4 | sky2<<6)<<24
  depthU: u32,  // inverted zKey
  wx: f32,
  wy: f32,
  wz: f32,
  linDepth: f32,
};

struct FrameUniforms {
  viewProj: mat4x4f,       // camera-relative VP (eye at origin!)
  invViewProj: mat4x4f,    // inverse camera-relative VP
  frustum: array<vec4f, 6>,// 6 Gribb-Hartmann planes in local CAD coords
  camPosAndTime: vec4f,    // xyz = camPos, w = time
  utmOriginAndJitter: vec4f,// xyz = utmOrigin, w = simulateFloat32Jitter
  screenAndLod: vec4f,     // x = width, y = height, z = projScaleY, w = lodDensity
  flags0: vec4u,           // x = colorMode, y = edlEnabled, z = lodEnabled, w = holeFillEnabled
  flags1: vec4u,           // x = sliceEnabled, y = sliceAxis (0=X,1=Y), z = totalBatches, w = hasActivePlane
  sliceAndEdl: vec4f,      // x = slicePos, y = sliceHalfThick, z = edlStrength, w = highQualityLagoon
  planeOriginAndTol: vec4f,// xyz = plane.origin, w = toleranceM (0.06)
  planeNormalAndPad: vec4f,// xyz = plane.normal, w = pad
  clipMin: vec4f,          // xyz = clipMin, w = clipEnabled
  clipMax: vec4f,          // xyz = clipMax, w = pad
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

// Octahedral normal encode/decode (16 bits total: 8 + 8)
fn encodeOctNormal16(nIn: vec3f) -> u32 {
  var n = nIn / max(abs(nIn.x) + abs(nIn.y) + abs(nIn.z), 1e-6);
  if (n.z < 0.0) {
    let sx = select(-1.0, 1.0, n.x >= 0.0);
    let sy = select(-1.0, 1.0, n.y >= 0.0);
    let ox = (1.0 - abs(n.y)) * sx;
    let oy = (1.0 - abs(n.x)) * sy;
    n.x = ox;
    n.y = oy;
  }
  let qx = u32(clamp(round((n.x * 0.5 + 0.5) * 255.0), 0.0, 255.0));
  let qy = u32(clamp(round((n.y * 0.5 + 0.5) * 255.0), 0.0, 255.0));
  return qx | (qy << 8u);
}

fn decodeOctNormal16(packed: u32) -> vec3f {
  let ox = f32(packed & 255u) / 255.0 * 2.0 - 1.0;
  let oy = f32((packed >> 8u) & 255u) / 255.0 * 2.0 - 1.0;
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

// Decode 10-bit coarse (Phi only -> 4 B/pt) or 20-bit fine (Phi + Plo -> 8 B/pt, ~8 µm precision)
fn decodePosCoarse(origin: vec3f, extent: vec3f, phi: u32) -> vec3f {
  let qx = f32(phi & 1023u) * (1.0 / 1023.0);
  let qy = f32((phi >> 10u) & 1023u) * (1.0 / 1023.0);
  let qz = f32((phi >> 20u) & 1023u) * (1.0 / 1023.0);
  return origin + vec3f(qx, qy, qz) * extent;
}

fn decodePosFine(origin: vec3f, extent: vec3f, phi: u32, plo: u32) -> vec3f {
  let qx = ((phi & 1023u) << 10u) | (plo & 1023u);
  let qy = (((phi >> 10u) & 1023u) << 10u) | ((plo >> 10u) & 1023u);
  let qz = (((phi >> 20u) & 1023u) << 10u) | ((plo >> 20u) & 1023u);
  const INV20: f32 = 1.0 / 1048575.0;
  return origin + vec3f(f32(qx) * INV20, f32(qy) * INV20, f32(qz) * INV20) * extent;
}

// Exact IEEE-754 ULP snapping demonstrating raw Float32 UTM precision collapse vs. Float64 RTC
fn applyJitterIfEnabled(pos: vec3f, utmAndFlag: vec4f) -> vec3f {
  if (utmAndFlag.w < 0.5) {
    return pos;
  }
  let ulp = exp2(floor(log2(max(abs(utmAndFlag.xyz), vec3f(1.0)))) - 23.0);
  return floor(pos / ulp + 0.5) * ulp;
}

// Shared live Solarpunk lighting + Flower-of-Life & 12-petal Rose Window projection show + CAD color modes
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
  // Rotunda center at (0, 56), bridge tower at (0, 0)
  let dRot = p.xy - vec2f(0.0, 56.0);
  let Rrot = length(dRot);
  let angRot = atan2(dRot.y, dRot.x);
  let h = clamp(p.z / 46.0, 0.0, 1.0);

  let flow = fbm2(vec2f(angRot * 1.8 + t * 0.08, p.z * 0.07 - t * 0.14));
  let band = fract(dot(p.xy, vec2f(0.012, 0.009)) + p.z * 0.014 - t * 0.045 + 0.35 * (flow - 0.5));

  // Luminous solarpunk dusk palette: rose, violet, sea-teal, amber gold
  let c0 = vec3f(1.0, 0.18, 0.44);
  let c1 = vec3f(0.42, 0.20, 1.0);
  let c2 = vec3f(0.06, 0.78, 0.88);
  let c3 = vec3f(1.0, 0.64, 0.16);
  var col = mix(c0, c1, smoothstep(0.0, 0.33, band));
  col = mix(col, c2, smoothstep(0.33, 0.66, band));
  col = mix(col, c3, smoothstep(0.66, 0.92, band));
  col = mix(col, c0, smoothstep(0.92, 1.0, band));

  // Unrolled coordinates for Flower of Life + 12-petal turning Rose Window on the dome
  let q = vec2f(angRot * max(Rrot, 13.5) + t * 0.42, p.z);
  let a = 3.2 * (1.0 + 0.02 * sin(t * 0.35));
  var pat = flowerOfLife(q, a, 0.085);
  pat += 0.45 * lineAt(fract(p.z / 8.0 - t * 0.09), 0.5, 0.045);

  // 12-petal turning Rose Window crowning the rotunda dome (Z > 23 m)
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
  if (cls == 2u)  { return vec3f(0.76, 0.66, 0.48); } // Ground / Promenade
  if (cls == 5u)  { return vec3f(0.24, 0.78, 0.44); } // Vegetation
  if (cls == 6u)  { return vec3f(0.95, 0.54, 0.30); } // Architecture / Rotunda
  if (cls == 11u) { return vec3f(0.38, 0.44, 0.54); } // Roadway
  if (cls == 14u) { return vec3f(0.84, 0.44, 0.98); } // Cables / Wires
  if (cls == 17u) { return vec3f(0.18, 0.86, 0.96); } // Curbs
  return vec3f(0.96, 0.82, 0.32);                     // Unclassified / Trams / Lamps
}

fn shadePointColor(
  p: vec3f,
  n: vec3f,
  attr: u32,
  normPacked: u32,
  u: FrameUniforms,
) -> vec3f {
  let baseRgb = vec3f(
    f32(attr & 255u) / 255.0,
    f32((attr >> 8u) & 255u) / 255.0,
    f32((attr >> 16u) & 255u) / 255.0,
  );
  let cls = (attr >> 24u) & 255u;
  let intensity = f32((normPacked >> 16u) & 255u) / 255.0;
  let matFlags = (normPacked >> 24u) & 255u;
  let matId = matFlags & 15u;
  let uplight = f32((matFlags >> 4u) & 3u) / 3.0;
  let mode = u.flags0.x;

  // Mode 2: RANSAC Plane Deviation Heatmap (±60 mm vivid inspection band, muted architectural context beyond ±0.55 m)
  if (mode == 2u) {
    if (u.flags1.w == 0u) {
      return mix(baseRgb * 0.45, vec3f(0.14, 0.20, 0.30), 0.35);
    }
    let sd = dot(p - u.planeOriginAndTol.xyz, u.planeNormalAndPad.xyz);
    let tol = max(u.planeOriginAndTol.w, 0.01);
    let ad = abs(sd);
    if (ad > 0.55) {
      // Dim far-away structures into clean slate-blue architectural context so the plane heatmap POPS!
      let sun = 0.55 + 0.45 * max(dot(n, normalize(vec3f(0.45, -0.35, 0.82))), 0.0);
      let luma = dot(baseRgb, vec3f(0.299, 0.587, 0.114));
      return mix(vec3f(0.12, 0.16, 0.26), vec3f(0.28, 0.34, 0.46), luma) * sun;
    }
    if (ad < tol * 0.25) {
      return vec3f(0.10, 0.96, 0.58); // Crisp <15 mm emerald inlier
    }
    if (ad < tol) {
      return mix(vec3f(0.10, 0.96, 0.58), vec3f(0.98, 0.84, 0.18), (ad - tol * 0.25) / (tol * 0.75));
    }
    if (sd > 0.0) {
      return mix(vec3f(0.98, 0.52, 0.12), vec3f(0.96, 0.16, 0.28), clamp((ad - tol) / 0.28, 0.0, 1.0));
    }
    return mix(vec3f(0.14, 0.70, 0.98), vec3f(0.24, 0.30, 0.96), clamp((ad - tol) / 0.28, 0.0, 1.0));
  }

  // Mode 3: Elevation Ramp
  if (mode == 3u) {
    return colorRampTurbo(clamp(p.z / 44.0, 0.0, 1.0));
  }
  // Mode 4: LiDAR Intensity
  if (mode == 4u) {
    let v = pow(clamp(intensity, 0.05, 1.0), 0.82);
    return mix(vec3f(0.06, 0.11, 0.22), vec3f(0.96, 0.98, 1.0), v);
  }
  // Mode 5: ASPRS Classification
  if (mode == 5u) {
    let cc = classColor(cls);
    let shade = 0.62 + 0.38 * max(dot(n, normalize(vec3f(0.45, -0.35, 0.82))), 0.0);
    return cc * shade;
  }

  // Mode 1: Crisp Daylight Architectural Survey RGB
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

  // Mode 0 (DEFAULT): Solarpunk Golden Twilight + Live Projection Mapping Show!
  let t = u.camPosAndTime.w;
  let sunDir = normalize(vec3f(-0.76, 0.42, 0.28)); // Warm low Golden Gate dusk sun
  let ndl = max(dot(n, sunDir), 0.0);
  // Deep twilight sky fill for crisp chiaroscuro sculptural contrast
  let skyFill = mix(vec3f(0.05, 0.07, 0.14), vec3f(0.16, 0.21, 0.36), n.z * 0.5 + 0.5);
  var col = baseRgb * (skyFill * 0.85 + vec3f(1.12, 0.56, 0.26) * ndl * 0.62);

  // Sculpted warm amber architectural uplights (stronger low on columns & pylon bases, fading softly upward)
  let distRot = length(p.xy - vec2f(0.0, 56.0));
  let rotGlow = (1.0 - smoothstep(14.0, 46.0, distRot)) * (0.28 + 0.32 * (1.0 - clamp(p.z / 38.0, 0.0, 1.0)));
  let pylonGlow = (1.0 - smoothstep(5.0, 22.0, length(p.xy))) * smoothstep(2.0, 34.0, p.z) * 0.32;
  let warmUp = vec3f(0.95, 0.50, 0.18) * (uplight * 0.26 + rotGlow * 0.42 + pylonGlow);
  col += baseRgb * warmUp;

  // Vivid jewel-toned Flower-of-Life & 12-petal Rose Window light projection on Rotunda + Colonnade + Bridge Pylons!
  let showMask = max(
    (1.0 - smoothstep(17.0, 44.0, distRot)) * smoothstep(2.0, 9.0, p.z),
    (1.0 - smoothstep(3.5, 17.0, length(p.xy))) * smoothstep(7.0, 16.0, p.z) * 0.78,
  );
  if (showMask > 0.01 && matId != 9u) {
    let show = showColourAt(p, t);
    let surfaceTake = mix(baseRgb, vec3f(dot(baseRgb, vec3f(0.33))), 0.65);
    col += surfaceTake * show * showMask * 0.58;
  }

  // Luminous accents on solar lotus lamps, tram cabins, and dome oculus lantern
  if (matId == 10u && p.z > 1.5 && p.z < 2.8) {
    col += vec3f(0.18, 0.72, 0.85) * 0.36;
  }
  if (matId == 6u && p.z > 37.5) {
    col += vec3f(1.0, 0.72, 0.28) * 0.48;
  }
  if (matId == 5u && p.z > 45.5) {
    col += vec3f(1.0, 0.76, 0.32) * 0.45;
  }
  if (matId == 7u) {
    // Solar photovoltaic glass iridescent cyan-gold Fresnel sheen
    let V = normalize(u.camPosAndTime.xyz - p);
    let fres = pow(1.0 - max(dot(n, V), 0.0), 3.0);
    col += vec3f(0.10, 0.68, 0.84) * fres * 0.48;
  }

  // Subtle twilight atmospheric depth haze
  let camDist = length(p - u.camPosAndTime.xyz);
  let fog = 1.0 - exp(-camDist * 0.0022);
  let fogCol = vec3f(0.055, 0.065, 0.145);
  return mix(col, fogCol, fog * 0.42);
}
`;

// =============================================================================
// 1. ONE-TIME GPU POINT CLOUD GENERATOR (Materializes up to 500M stored points!)
// =============================================================================
export const GENERATE_WGSL = /* wgsl */ `
${COMMON_WGSL}

struct GenParams {
  firstBatch: u32,
  batchCount: u32,
  totalBatches: u32,
  pad: u32,
};

@group(0) @binding(0) var<uniform> gp: GenParams;
@group(0) @binding(1) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(2) var<storage, read> prims: array<PrimRecord>;
@group(0) @binding(3) var<storage, read_write> outPhi: array<u32>;
@group(0) @binding(4) var<storage, read_write> outPlo: array<u32>;
@group(0) @binding(5) var<storage, read_write> outAttr: array<u32>;
@group(0) @binding(6) var<storage, read_write> outNorm: array<u32>;

// 3D Plastic-Constant R3 low-discrepancy sequence: EVERY prefix 0..k is an exact uniform subsample!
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
  intensity: f32,
  uplight: u32,
  cls: u32,
  mat: u32,
};

fn samplePrimitive(pr: PrimRecord, u: vec3f, jitter: vec3f) -> GenPoint {
  var g: GenPoint;
  g.cls = pr.info.z;
  g.mat = pr.info.y;
  g.intensity = 0.65;
  g.uplight = 0u;
  g.norm = vec3f(0.0, 0.0, 1.0);
  g.rgb = vec3f(0.76, 0.66, 0.50);

  let pt = pr.info.x;

  // 0: ROAD_CROWN — 2% crowned asphalt roadway with crosswalks, centerlines & light-rail rails
  if (pt == 0u) {
    let x = mix(pr.p0.x, pr.p0.z, u.x);
    let y = mix(pr.p0.y, pr.p0.w, u.y);
    let crown = max(0.0, pr.p1.x - abs(y) * pr.p1.y);
    let z = crown + (jitter.z - 0.5) * 0.008; // realistic 4mm mobile-LiDAR asphalt noise
    g.pos = vec3f(x, y, z);
    g.norm = normalize(vec3f(0.0, select(-0.02, 0.02, y >= 0.0), 1.0));

    let grain = 0.88 + 0.22 * noise2(vec2f(x, y) * 1.4);
    var col = vec3f(0.16, 0.17, 0.20) * grain;
    var inten = 0.32 + 0.14 * grain;

    // Double amber centerline at Y = 0
    if (abs(abs(y) - 0.14) < 0.075) {
      col = vec3f(0.92, 0.72, 0.22);
      inten = 0.88;
    }
    // Dashed lane dividers at Y = ±4.7 m
    if (abs(abs(y) - 4.7) < 0.08 && fract(x * 0.11) < 0.45) {
      col = vec3f(0.88, 0.90, 0.94);
      inten = 0.90;
    }
    // Gleaming light-rail tramway rails at Y = ±2.4 ± 0.72 m
    if (abs(abs(abs(y) - 2.4) - 0.72) < 0.065) {
      col = vec3f(0.62, 0.68, 0.76);
      inten = 0.92;
    }
    // Crisp zebra crosswalks near bridge portals (|x| in [11, 16])
    if (abs(abs(x) - 13.5) < 2.2 && fract((y + 10.0) * 0.85) < 0.52) {
      col = vec3f(0.92, 0.93, 0.95);
      inten = 0.95;
    }
    g.rgb = col;
    g.intensity = inten;
    return g;
  }

  // 1: CURB_SEGMENT — Crisp 15 cm vertical curb riser + gutter flowline + sidewalk bevel
  if (pt == 1u) {
    let x = mix(pr.p0.x, pr.p0.z, u.x);
    let cy = pr.p0.y;
    let zTop = pr.p0.w;
    let side = pr.p1.x; // -1 or +1
    var y = cy;
    var z = 0.0;
    var n = vec3f(0.0, 0.0, 1.0);
    if (u.y < 0.25) {
      // Gutter apron
      let t = u.y / 0.25;
      y = cy - side * (0.04 + t * 0.35);
      z = 0.015 + t * 0.015;
      n = vec3f(0.0, 0.0, 1.0);
    } else if (u.y < 0.65) {
      // Crisp vertical 15 cm curb face
      let t = (u.y - 0.25) / 0.40;
      y = cy;
      z = t * zTop;
      n = vec3f(0.0, -side, 0.0);
    } else {
      // Top-of-curb lip
      let t = (u.y - 0.65) / 0.35;
      y = cy + side * (t * 0.32);
      z = zTop;
      n = vec3f(0.0, 0.0, 1.0);
    }
    g.pos = vec3f(x, y, z) + (jitter - 0.5) * 0.005;
    g.norm = n;
    let joint = 1.0 - 0.18 * smoothstep(0.92, 0.99, abs(fract(x * 0.33) * 2.0 - 1.0));
    g.rgb = vec3f(0.76, 0.72, 0.65) * joint;
    g.intensity = 0.78;
    return g;
  }

  // 2: WALKWAY_SLAB — Sunlit travertine promenade or terraced coastal lawn garden
  if (pt == 2u) {
    let x = mix(pr.p0.x, pr.p0.z, u.x);
    let y = mix(pr.p0.y, pr.p0.w, u.y);
    let baseZ = pr.p1.x;
    let slabSz = max(pr.p1.y, 1.0);
    let isPark = pr.p1.z > 0.5;
    let nVal = fbm2(vec2f(x, y) * 0.08);
    if (isPark) {
      // Curving warm travertine footpath through lush coastal meadow
      let pathDist = abs(sin(x * 0.055) * 7.5 + (y + 32.0));
      let onPath = pathDist < 2.6 || abs(x) < 3.4;
      let z = baseZ + select(0.04 + nVal * 0.14, 0.02, onPath);
      g.pos = vec3f(x, y, z);
      g.norm = vec3f(0.0, 0.0, 1.0);
      if (onPath) {
        let q = abs(fract(vec2f(x, y) / 1.4) - 0.5);
        let j = smoothstep(0.45, 0.49, max(q.x, q.y));
        g.rgb = vec3f(0.76, 0.67, 0.53) * (1.0 - 0.25 * j);
        g.intensity = 0.76;
      } else {
        g.rgb = mix(vec3f(0.14, 0.34, 0.16), vec3f(0.28, 0.46, 0.19), nVal);
        g.cls = 5u;
        g.mat = 9u;
        g.intensity = 0.42;
      }
      return g;
    }
    let q = abs(fract(vec2f(x, y) / slabSz) - 0.5);
    let joint = smoothstep(0.46, 0.495, max(q.x, q.y));
    let slabTone = 0.90 + 0.18 * hash12(floor(vec2f(x, y) / slabSz));
    g.pos = vec3f(x, y, baseZ - joint * 0.012 + (jitter.z - 0.5) * 0.005);
    g.norm = vec3f(0.0, 0.0, 1.0);
    g.rgb = vec3f(0.78, 0.68, 0.54) * slabTone * (1.0 - 0.28 * joint);
    g.intensity = 0.74;
    return g;
  }

  // 3: BOX_STRUCT — Bridge pylons, pedestals, cantilevered terracotta & solar-glass pavilions
  if (pt == 3u) {
    let c = pr.p0.xyz;
    let hx = pr.p0.w;
    let hy = pr.p1.x;
    let hz = pr.p1.y;
    let taper = pr.p1.z;
    let mode = pr.p1.w;

    // Sample all 5 visible faces (4 sides + roof) weighted cleanly
    let faceSel = u.z * 5.0;
    let fi = u32(floor(faceSel));
    let su = u.x * 2.0 - 1.0;
    let sv = u.y * 2.0 - 1.0;
    var lp = vec3f(0.0);
    var n = vec3f(0.0, 0.0, 1.0);
    if (fi == 0u) {
      lp = vec3f(hx, su * hy, sv * hz); n = vec3f(1.0, 0.0, 0.0);
    } else if (fi == 1u) {
      lp = vec3f(-hx, su * hy, sv * hz); n = vec3f(-1.0, 0.0, 0.0);
    } else if (fi == 2u) {
      lp = vec3f(su * hx, hy, sv * hz); n = vec3f(0.0, 1.0, 0.0);
    } else if (fi == 3u) {
      lp = vec3f(su * hx, -hy, sv * hz); n = vec3f(0.0, -1.0, 0.0);
    } else {
      lp = vec3f(su * hx, sv * hy, hz); n = vec3f(0.0, 0.0, 1.0);
    }

    // Art-Deco taper & fluted ribs on bridge pylons (mode == 2)
    let hFrac = (lp.z + hz) / max(2.0 * hz, 0.1);
    let tScale = 1.0 - taper * hFrac;
    lp.x *= tScale;
    lp.y *= tScale;

    let pos = c + lp;
    g.pos = pos + (jitter - 0.5) * 0.008;
    g.norm = n;

    if (mode > 1.5 && mode < 2.5) {
      // Sculpted Art-Deco bronze & brushed-gold suspension pylon
      let flute = 0.5 + 0.5 * cos((lp.x + lp.y) * 9.0);
      g.pos += n * (flute * 0.06);
      let isStrip = abs(lp.x) < 0.35 || abs(lp.y) < 0.35;
      g.rgb = select(vec3f(0.74, 0.54, 0.34) * (0.85 + 0.25 * flute), vec3f(0.96, 0.78, 0.42), isStrip);
      g.uplight = select(2u, 3u, isStrip);
      g.intensity = 0.82;
    } else if (mode > 2.5) {
      // Cantilevered terracotta & photovoltaic glass Solarpunk pavilion
      let floorBand = fract(pos.z * 0.28);
      let isLouver = floorBand < 0.22 || fi == 4u;
      let isMullion = abs(fract((pos.x + pos.y) * 0.25) - 0.5) > 0.44;
      if (isLouver || isMullion) {
        g.rgb = vec3f(0.80, 0.48, 0.34) * (0.9 + 0.15 * noise2(pos.xy * 0.4));
        g.mat = 11u;
        g.uplight = 1u;
      } else {
        // Warm glowing interior behind teal solar glass
        let warmRoom = 0.5 + 0.5 * sin(floor(pos.x * 0.25) * 2.3 + floor(pos.z * 0.28) * 4.1);
        g.rgb = mix(vec3f(0.14, 0.42, 0.48), vec3f(0.98, 0.72, 0.38), warmRoom * 0.55);
        g.mat = 7u;
        g.uplight = select(1u, 3u, warmRoom > 0.55);
      }
      g.intensity = 0.72;
    } else {
      // Travertine monumental pedestal with carved cornice bands
      let cornice = smoothstep(0.82, 0.95, hFrac);
      g.pos += n * (cornice * 0.14);
      g.rgb = vec3f(0.80, 0.68, 0.52) * (0.9 + 0.15 * noise2(pos.xy * 0.5 + pos.z));
      g.uplight = 1u;
      g.intensity = 0.76;
    }
    return g;
  }

  // 4: FLUTED_COLUMN — 24-flute Corinthian shaft + plinth + capital (or solar lotus lamp!)
  if (pt == 4u) {
    let base = pr.p0.xyz;
    let R0 = pr.p0.w;
    let H = pr.p1.x;
    let taper = pr.p1.y;
    let nFlutes = pr.p1.z;
    let style = pr.p1.w;

    let ang = u.x * TAU;
    let hf = u.y;
    let z = base.z + hf * H;
    var r = R0 * mix(1.0, taper, hf);

    if (style > 2.5) {
      // Sculptural Solar Lotus Streetlamp & glowing petal crown
      if (hf > 0.86) {
        let ptT = (hf - 0.86) / 0.14;
        r = R0 * (1.0 + ptT * 3.4 * (0.7 + 0.3 * abs(cos(ang * 3.0))));
        g.rgb = mix(vec3f(0.24, 0.86, 0.84), vec3f(1.0, 0.84, 0.44), ptT);
        g.uplight = 3u;
      } else {
        g.rgb = vec3f(0.56, 0.46, 0.34);
        g.uplight = 1u;
      }
    } else if (style > 1.5) {
      // Authentic Bernard Maybeck Corinthian fluted shaft + plinth + flared acanthus capital!
      if (hf < 0.08) {
        r = R0 * (1.28 - 0.18 * (hf / 0.08));
        g.rgb = vec3f(0.84, 0.72, 0.54);
        g.uplight = 2u;
      } else if (hf > 0.88) {
        let cf = (hf - 0.88) / 0.12;
        let acanthus = 1.0 + 0.12 * cos(ang * 8.0) * sin(cf * PI);
        r = R0 * mix(taper, 1.38, cf * cf) * acanthus;
        g.rgb = vec3f(0.86, 0.74, 0.55);
        g.uplight = 3u;
      } else {
        // Real geometric 24-flute concave channels!
        let fl = 0.5 - 0.5 * cos(ang * nFlutes);
        r *= 1.0 - 0.052 * fl;
        let baseC = select(vec3f(0.76, 0.58, 0.38), vec3f(0.74, 0.32, 0.24), g.mat == 3u);
        g.rgb = baseC * (0.86 + 0.18 * (1.0 - fl)) * (0.94 + 0.12 * noise2(vec2f(ang * 3.0, z * 0.4)));
        g.uplight = 2u;
      }
    } else {
      // Golden finial spire
      r = R0 * (1.0 - hf * 0.92);
      g.rgb = vec3f(0.98, 0.78, 0.38);
      g.uplight = 3u;
    }

    let ca = cos(ang);
    let sa = sin(ang);
    g.pos = vec3f(base.x + ca * r, base.y + sa * r, z) + (jitter - 0.5) * 0.005;
    g.norm = normalize(vec3f(ca, sa, select(0.0, 0.18, hf > 0.88)));
    g.intensity = 0.82;
    return g;
  }

  // 5: ARCH_RIB — Portal arches, photovoltaic leaf canopies, rotunda drum arches & entablatures
  if (pt == 5u) {
    let center = pr.p0.xyz;
    let halfSpan = pr.p0.w;
    let axis = normalize(vec2f(pr.p1.x, pr.p1.y));
    let perp = vec2f(-axis.y, axis.x);
    let rise = pr.p1.z;
    let thick = pr.p1.w;
    let mode = pr.p2.x;

    let s = u.x * 2.0 - 1.0; // -1 .. +1 across span
    let w = (u.y * 2.0 - 1.0) * thick * 0.5;
    let along = s * halfSpan;

    if (mode > 1.5 && mode < 2.5) {
      // Biophilic photovoltaic leaf-ribbed canopy arch spanning the boulevard!
      let archZ = center.z + rise * (1.0 - s * s * 0.88);
      let leafWidth = thick * (0.45 + 0.75 * (1.0 - abs(s) * 0.45)) * (0.82 + 0.18 * cos(s * 18.0));
      let lw = (u.y * 2.0 - 1.0) * leafWidth;
      let ribBump = select(0.0, 0.14, abs(u.y - 0.5) < 0.08 || abs(fract(s * 6.0) - 0.5) < 0.07);
      let xy = center.xy + axis * along + perp * lw;
      g.pos = vec3f(xy.x, xy.y, archZ + ribBump + (u.z - 0.5) * 0.18);
      g.norm = normalize(vec3f(axis.x * s * 0.5, axis.y * s * 0.5, 1.0));
      g.rgb = select(vec3f(0.14, 0.58, 0.68), vec3f(0.94, 0.76, 0.36), ribBump > 0.05);
      g.uplight = select(2u, 3u, ribBump > 0.05);
      g.intensity = 0.84;
      return g;
    }

    if (mode > 2.5) {
      // Classical rotunda arch + entablature attic drum (rests solidly on column capitals with continuous architrave!)
      let archCurve = rise * sqrt(max(0.0, 1.0 - s * s * 0.96)) * select(1.0, 0.0, abs(s) > 0.82);
      let topZ = rise + 2.4;
      let z = mix(archCurve, topZ, u.z);
      let xy = center.xy + axis * along + perp * w;
      let isCornice = z > topZ - 0.65 || z < 0.45;
      let outShift = select(0.0, 0.28, isCornice);
      g.pos = vec3f(xy.x + perp.x * outShift, xy.y + perp.y * outShift, center.z + z) + (jitter - 0.5) * 0.008;
      g.norm = normalize(vec3f(perp.x * select(-1.0, 1.0, w >= 0.0), perp.y * select(-1.0, 1.0, w >= 0.0), select(0.0, 0.45, isCornice)));
      let dentil = 0.88 + 0.16 * cos(along * 6.0);
      g.rgb = select(vec3f(0.76, 0.60, 0.42), vec3f(0.84, 0.70, 0.50), isCornice) * dentil;
      g.uplight = 2u;
      g.intensity = 0.80;
      return g;
    }

    // Mode 1: Monumental Art-Deco Bridge Cross-Portal Arch
    let archZ = center.z + rise * (1.0 - s * s);
    let chordZ = select(archZ, center.z + rise + 0.65, u.z > 0.55);
    let xy = center.xy + axis * along + perp * w;
    g.pos = vec3f(xy.x, xy.y, chordZ + (jitter.z - 0.5) * 0.24);
    g.norm = normalize(vec3f(perp.x, perp.y, 0.4));
    g.rgb = select(vec3f(0.76, 0.56, 0.34), vec3f(0.96, 0.78, 0.40), u.z > 0.55);
    g.uplight = 3u;
    g.intensity = 0.86;
    return g;
  }

  // 6: DOME_SHELL — Coffered & 12-Ribbed Geodesic Rotunda Dome + Glowing Oculus Lantern!
  if (pt == 6u) {
    let cx = pr.p0.x;
    let cy = pr.p0.y;
    let baseZ = pr.p0.z;
    let R = pr.p0.w;
    let H = pr.p1.x;
    let a0 = pr.p1.y;
    let a1 = pr.p1.z;

    let ang = mix(a0, a1, u.x);
    // Area-balanced elevation angle (0 at drum base -> PI/2 at apex)
    let sinEl = sqrt(clamp(u.y, 0.0001, 0.9999));
    let el = asin(sinEl);
    let cosEl = cos(el);

    var rRad = R * cosEl;
    var z = baseZ + H * sinEl;

    // 12 raised golden structural meridian ribs + 9 stepped coffer rings
    let ribPhase = abs(fract(ang * 12.0 / TAU) - 0.5);
    let isRib = ribPhase < 0.065;
    let ringPhase = abs(fract(sinEl * 9.0) - 0.5);
    let isRing = ringPhase < 0.08;
    let cofferDepth = select(0.0, -0.18, !isRib && !isRing && sinEl < 0.88);
    let ribBump = select(cofferDepth, 0.22, isRib || isRing);

    // Crown lantern cupola at apex (sinEl > 0.92)
    if (sinEl > 0.92) {
      let lf = (sinEl - 0.92) / 0.08;
      rRad = mix(2.2, 0.35, lf * lf);
      z = baseZ + H + lf * 2.6;
      g.rgb = vec3f(1.0, 0.86, 0.48);
      g.uplight = 3u;
    } else if (isRib || isRing) {
      g.rgb = vec3f(0.90, 0.72, 0.40);
      g.uplight = 3u;
    } else {
      // Warm golden-ochre coffered dome shell with luminous bronze skylight tint
      let sunPatina = 0.92 + 0.14 * noise2(vec2f(ang * 8.0, sinEl * 12.0));
      g.rgb = vec3f(0.80, 0.66, 0.42) * sunPatina;
      g.uplight = 2u;
    }

    let ca = cos(ang);
    let sa = sin(ang);
    let normal = normalize(vec3f(ca * cosEl, sa * cosEl, sinEl * (R / max(H, 1.0))));
    g.pos = vec3f(cx + ca * rRad, cy + sa * rRad, z) + normal * ribBump + (jitter - 0.5) * 0.008;
    g.norm = normal;
    g.intensity = 0.85;
    return g;
  }

  // 7: CATENARY_CABLE — Suspension main cables, vertical hangers, and 6.1m overhead transit wires
  if (pt == 7u) {
    let a = pr.p0.xyz;
    let b = pr.p1.xyz;
    let rad = pr.p0.w;
    let sag = pr.p1.w;
    let cType = pr.p2.w;

    var p = mix(a, b, u.x);
    if (cType > 0.5 && cType < 1.5) {
      // True parabolic suspension bridge cable descending from X=0 pylon peak (44.5m) to anchorage (4.2m)
      let x = mix(a.x, b.x, u.x);
      let uSpan = abs(x) / max(abs(pr.p2.x), 1.0);
      p = vec3f(x, a.y, pr.p2.y + (1.0 - uSpan) * (1.0 - uSpan) * pr.p2.z);
    } else if (cType > 1.5) {
      // Overhead light-rail catenary wire with realistic parabolic sag (~0.42m)
      let s = 4.0 * u.x * (1.0 - u.x);
      p.z -= sag * s;
    }

    let ang = u.y * TAU;
    let dir = normalize(b - a + vec3f(1e-5, 0.0, 0.0));
    let upRef = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(dir.z) > 0.9);
    let t1 = normalize(cross(dir, upRef));
    let t2 = cross(dir, t1);
    let n = cos(ang) * t1 + sin(ang) * t2;

    g.pos = p + n * rad;
    g.norm = n;
    g.rgb = select(vec3f(0.86, 0.74, 0.48), vec3f(0.76, 0.82, 0.92), cType > 1.5);
    g.uplight = select(2u, 1u, cType > 1.5);
    g.intensity = 0.88;
    return g;
  }

  // 8: CANOPY_TREE — Sculpted Mediterranean cypress spires & California coastal live oaks
  if (pt == 8u) {
    let base = pr.p0.xyz;
    let rad = pr.p0.w;
    let H = pr.p1.x;
    let isCypress = pr.p1.y > 1.5;

    if (u.z < 0.14) {
      // Tapered tree trunk
      let ang = u.x * TAU;
      let trH = H * select(0.42, 0.24, isCypress);
      let z = base.z + u.y * trH;
      let trR = rad * select(0.11, 0.14, isCypress) * (1.0 - u.y * 0.45);
      g.pos = vec3f(base.x + cos(ang) * trR, base.y + sin(ang) * trR, z);
      g.norm = vec3f(cos(ang), sin(ang), 0.1);
      g.rgb = vec3f(0.32, 0.24, 0.18);
      g.intensity = 0.45;
      return g;
    }

    // Multi-lobe volumetric botanical leaf shell
    let ang = u.x * TAU * 3.0;
    let hf = u.y;
    var rShell = 0.0;
    var z = 0.0;
    if (isCypress) {
      // Iconic tapered Mediterranean cypress flame silhouette
      let profile = sin(pow(hf, 0.65) * PI) * (1.0 - 0.35 * hf);
      let lobe = 0.76 + 0.24 * sin(ang * 5.0 + hf * 14.0);
      rShell = rad * 0.55 * profile * lobe * (0.65 + 0.35 * sqrt(u.z));
      z = base.z + H * (0.12 + 0.88 * hf);
    } else {
      // Wide billowing California coastal oak crown
      let profile = sin(hf * PI);
      let lobe = 0.72 + 0.28 * sin(ang * 4.0 + hf * 9.0) * cos(ang * 3.0 - hf * 7.0);
      rShell = rad * profile * lobe * (0.58 + 0.42 * sqrt(u.z));
      z = base.z + H * (0.34 + 0.66 * hf);
    }
    let ca = cos(ang);
    let sa = sin(ang);
    g.pos = vec3f(base.x + ca * rShell, base.y + sa * rShell, z) + (jitter - 0.5) * 0.16;
    g.norm = normalize(vec3f(ca, sa, (hf - 0.45) * 1.4));
    let sunLeaf = clamp(hf * 0.7 + 0.3 * jitter.x, 0.0, 1.0);
    g.rgb = select(
      mix(vec3f(0.11, 0.28, 0.14), vec3f(0.34, 0.52, 0.20), sunLeaf),
      mix(vec3f(0.08, 0.22, 0.14), vec3f(0.20, 0.38, 0.22), sunLeaf),
      isCypress,
    );
    g.intensity = 0.44 + 0.18 * sunLeaf;
    return g;
  }

  // 9: TRANSIT_TRAM — Sleek aerodynamic Solarpunk autonomous light-rail pod
  if (pt == 9u) {
    let c = pr.p0.xyz;
    let hx = pr.p0.w;
    let hy = pr.p1.x;
    let hz = pr.p1.y;
    let faceSel = u32(floor(u.z * 5.0));
    let su = u.x * 2.0 - 1.0;
    let sv = u.y * 2.0 - 1.0;
    var lp = vec3f(0.0);
    var n = vec3f(0.0, 0.0, 1.0);
    if (faceSel == 0u)      { lp = vec3f(su * hx, hy, sv * hz); n = vec3f(0.0, 1.0, 0.0); }
    else if (faceSel == 1u) { lp = vec3f(su * hx, -hy, sv * hz); n = vec3f(0.0, -1.0, 0.0); }
    else if (faceSel == 2u) { lp = vec3f(hx, su * hy, sv * hz); n = vec3f(1.0, 0.0, 0.0); }
    else if (faceSel == 3u) { lp = vec3f(-hx, su * hy, sv * hz); n = vec3f(-1.0, 0.0, 0.0); }
    else                    { lp = vec3f(su * hx, sv * hy, hz); n = vec3f(0.0, 0.0, 1.0); }
    // Aerodynamic rounded nose & curved roof bevel
    let noseCurve = 1.0 - 0.16 * pow(abs(lp.x / hx), 4.0);
    lp.y *= noseCurve;
    lp.z *= 1.0 - 0.12 * pow(abs(lp.y / hy), 3.0);
    g.pos = c + lp;
    g.norm = n;
    let isGlass = lp.z > -0.15 && lp.z < 0.95 && faceSel < 4u;
    g.rgb = select(vec3f(0.88, 0.90, 0.86), vec3f(0.24, 0.56, 0.64), isGlass);
    g.uplight = select(1u, 3u, isGlass);
    g.intensity = 0.82;
    return g;
  }

  // 10: STEPPED_TERRACE — Circular stepped Rotunda podium & Lagoon coping rim
  let isCircular = pr.p1.z > 0.5;
  if (isCircular) {
    let cx = pr.p0.x;
    let cy = pr.p0.y;
    let R = pr.p0.z;
    let topZ = pr.p0.w;
    let ang = mix(pr.p1.x, pr.p1.y, u.x);
    let r = R * sqrt(u.y);
    let steps = pr.p1.w;
    var z = topZ;
    var n = vec3f(0.0, 0.0, 1.0);
    if (r > R - 4.2) {
      let sf = clamp((R - r) / 4.2, 0.0, 1.0);
      let stepIdx = floor(sf * steps);
      z = (stepIdx + 0.5) / steps * topZ;
      if (fract(sf * steps) < 0.22) {
        n = vec3f(cos(ang), sin(ang), 0.15);
      }
    }
    g.pos = vec3f(cx + cos(ang) * r, cy + sin(ang) * r, z) + (jitter - 0.5) * 0.006;
    g.norm = normalize(n);
    let ring = 0.92 + 0.12 * cos(r * 2.4);
    g.rgb = vec3f(0.80, 0.69, 0.54) * ring;
    g.uplight = 1u;
    g.intensity = 0.78;
    return g;
  } else {
    // Linear stepped lagoon coping terrace
    let x = mix(pr.p0.x, pr.p0.z, u.x);
    let y = mix(pr.p0.y, pr.p0.w, u.y);
    let topZ = pr.p1.x;
    let sf = 1.0 - clamp((y - pr.p0.y) / max(pr.p0.w - pr.p0.y, 0.1), 0.0, 1.0);
    let z = floor(sf * 3.0 + 0.5) / 3.0 * topZ + 0.12;
    g.pos = vec3f(x, y, z) + (jitter - 0.5) * 0.005;
    g.norm = vec3f(0.0, 0.0, 1.0);
    g.rgb = vec3f(0.82, 0.72, 0.57);
    g.uplight = 1u;
    g.intensity = 0.80;
    return g;
  }
}

@compute @workgroup_size(256)
fn generateBatches(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let localBatch = wg.x;
  if (localBatch >= gp.batchCount) { return; }

  let batchIdx = gp.firstBatch + localBatch;
  let bh = batches[batchIdx];
  let origin = bh.originAndStart.xyz;
  let extent = bh.extentAndCount.xyz;
  let startInShard = bitcast<u32>(bh.originAndStart.w);
  let count = bitcast<u32>(bh.extentAndCount.w);
  let primIdx = bh.info.w;
  let pr = prims[primIdx];

  for (var i = lid.x; i < count; i += 256u) {
    let u = r3Sequence(i, batchIdx * 9973u + primIdx * 31u + 7u);
    let j = vec3f(
      hashF((batchIdx << 13u) ^ (i * 3u + 1u)),
      hashF((batchIdx << 13u) ^ (i * 3u + 2u)),
      hashF((batchIdx << 13u) ^ (i * 3u + 3u)),
    );
    let pt = samplePrimitive(pr, u, j);

    // Quantize into 20-bit per axis within tight batch AABB (~4-8 µm full precision!)
    let rel = clamp((pt.pos - origin) / max(extent, vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
    let qx = u32(round(rel.x * 1048575.0));
    let qy = u32(round(rel.y * 1048575.0));
    let qz = u32(round(rel.z * 1048575.0));

    let phi = ((qx >> 10u) & 1023u) | (((qy >> 10u) & 1023u) << 10u) | (((qz >> 10u) & 1023u) << 20u);
    let plo = (qx & 1023u) | ((qy & 1023u) << 10u) | ((qz & 1023u) << 20u);

    let r8 = u32(clamp(round(pt.rgb.x * 255.0), 0.0, 255.0));
    let g8 = u32(clamp(round(pt.rgb.y * 255.0), 0.0, 255.0));
    let b8 = u32(clamp(round(pt.rgb.z * 255.0), 0.0, 255.0));
    let attr = r8 | (g8 << 8u) | (b8 << 16u) | ((pt.cls & 255u) << 24u);

    let octN = encodeOctNormal16(pt.norm);
    let inten8 = u32(clamp(round(pt.intensity * 255.0), 0.0, 255.0));
    let matFlags = (pt.mat & 15u) | ((pt.uplight & 3u) << 4u);
    let normWord = octN | (inten8 << 16u) | (matFlags << 24u);

    let outIdx = startInShard + i;
    outPhi[outIdx] = phi;
    outPlo[outIdx] = plo;
    outAttr[outIdx] = attr;
    outNorm[outIdx] = normWord;
  }
}
`;

// =============================================================================
// 2. GPU BATCH FRUSTUM + SLICE CULLING & ADAPTIVE PREFIX LOD (1 thread / batch)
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
  drawnPoints: atomic<u32>,
  farBatches: atomic<u32>,
  nearBatches: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> sr: ShardRange;
@group(0) @binding(2) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(3) var<storage, read_write> visList: array<VisBatch>;
@group(0) @binding(4) var<storage, read_write> indirectArgs: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> counters: CullCounters;

@compute @workgroup_size(256)
fn cullBatches(@builtin(global_invocation_id) gid: vec3u) {
  let localB = gid.x;
  if (localB >= sr.batchCount) { return; }

  let batchIdx = sr.firstBatch + localB;
  let bh = batches[batchIdx];
  let bMin = bh.originAndStart.xyz;
  let bExt = bh.extentAndCount.xyz;
  let bMax = bMin + bExt;
  let maxCount = bitcast<u32>(bh.extentAndCount.w);

  // 1. Cross-section slice AABB early-reject
  if (u.flags1.x != 0u) {
    let sMin = u.sliceAndEdl.x - u.sliceAndEdl.y;
    let sMax = u.sliceAndEdl.x + u.sliceAndEdl.y;
    if (u.flags1.y == 0u) {
      if (bMax.x < sMin || bMin.x > sMax) { return; }
    } else {
      if (bMax.y < sMin || bMin.y > sMax) { return; }
    }
  }

  // 2. 3D Clipping Box AABB early-reject
  if (u.clipMin.w > 0.5) {
    if (any(bMax < u.clipMin.xyz) || any(bMin > u.clipMax.xyz)) { return; }
  }

  // 3. Exact 6-plane Gribb-Hartmann frustum culling against batch AABB
  for (var p = 0; p < 6; p++) {
    let pl = u.frustum[p];
    let px = select(bMin.x, bMax.x, pl.x >= 0.0);
    let py = select(bMin.y, bMax.y, pl.y >= 0.0);
    let pz = select(bMin.z, bMax.z, pl.z >= 0.0);
    if (pl.x * px + pl.y * py + pl.z * pz + pl.w < 0.0) {
      return;
    }
  }

  // 4. Adaptive Prefix LOD + Adaptive Precision (4B Phi far vs 8B Phi+Plo near)
  let center = bMin + bExt * 0.5;
  let radius = length(bExt) * 0.5;
  let dist = max(0.5, length(center - u.camPosAndTime.xyz) - radius * 0.65);
  let projScale = u.screenAndLod.z;
  let screenDiamPx = (radius * 2.0 / dist) * projScale;
  let pixelWorldSize = dist / max(projScale, 1.0);

  var drawCount = maxCount;
  if (u.flags0.z != 0u) {
    // Prefix LOD ON: draw proportional to projected pixel footprint (~1.5-2.5 pts/px)
    // Because points are stored in R3 low-discrepancy order, prefix [0..drawCount) is uniform!
    let targetPts = u32(clamp(screenDiamPx * screenDiamPx * u.screenAndLod.w * 0.06 + 128.0, 128.0, f32(maxCount)));
    drawCount = min(maxCount, (targetPts + 63u) & ~63u);
  }

  // Adaptive precision: switch to 8B Phi+Plo ONLY when 10-bit coarse quantization step exceeds 0.45 px
  let coarseStep = max(bExt.x, max(bExt.y, bExt.z)) / 1023.0;
  let usePlo = coarseStep > pixelWorldSize * 0.45;
  let spacing = bitcast<f32>(bh.info.x);
  let nearSplat = (spacing > pixelWorldSize * 1.15) && (dist < 28.0);

  var flags = 0u;
  if (usePlo) { flags |= 1u; }
  if (nearSplat) { flags |= 2u; }

  let slot = atomicAdd(&indirectArgs[0], 1u);
  visList[slot] = VisBatch(batchIdx, drawCount, flags, 0u);

  atomicAdd(&counters.visibleBatches, 1u);
  atomicAdd(&counters.drawnPoints, drawCount);
  if (usePlo) {
    atomicAdd(&counters.nearBatches, 1u);
  } else {
    atomicAdd(&counters.farBatches, 1u);
  }
}
`;

// =============================================================================
// 3. INDIRECT COMPUTE DEPTH RASTERIZER (4 B/pt Far / 8 B/pt Near + Early-Z!)
// =============================================================================
export const RASTER_DEPTH_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(2) var<storage, read> visList: array<VisBatch>;
@group(0) @binding(3) var<storage, read> inPhi: array<u32>;
@group(0) @binding(4) var<storage, read> inPlo: array<u32>;
@group(0) @binding(5) var<storage, read_write> depthBuf: array<atomic<u32>>;

@compute @workgroup_size(256)
fn rasterDepth(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let vb = visList[wg.x];
  let bh = batches[vb.batchIdx];
  let origin = bh.originAndStart.xyz;
  let extent = bh.extentAndCount.xyz;
  let startInShard = bitcast<u32>(bh.originAndStart.w);
  let drawCount = vb.drawCount;
  let usePlo = (vb.flags & 1u) != 0u;
  let nearSplat = (vb.flags & 2u) != 0u;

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
    let rel = effPos - camPos;
    let clip = u.viewProj * vec4f(rel, 1.0);
    if (clip.w <= 0.1) { continue; }

    let invW = 1.0 / clip.w;
    let ndc = clip.xyz * invW;
    if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
      continue;
    }

    let px = u32((ndc.x * 0.5 + 0.5) * f32(W));
    let py = u32((0.5 - ndc.y * 0.5) * f32(H));
    if (px >= W || py >= H) { continue; }

    // Invert depth so larger = closer -> atomicMax works cleanly with clearBuffer(0)!
    let zKey = bitcast<u32>(1.0 - ndc.z);
    let pix = py * W + px;

    // Early-Z non-atomic pre-check eliminates >90% of atomic contention!
    if (zKey > atomicLoad(&depthBuf[pix])) {
      atomicMax(&depthBuf[pix], zKey);
    }

    if (nearSplat && px + 1u < W && py + 1u < H) {
      let p1 = pix + 1u;
      if (zKey > atomicLoad(&depthBuf[p1])) { atomicMax(&depthBuf[p1], zKey); }
      let p2 = pix + W;
      if (zKey > atomicLoad(&depthBuf[p2])) { atomicMax(&depthBuf[p2], zKey); }
      let p3 = pix + W + 1u;
      if (zKey > atomicLoad(&depthBuf[p3])) { atomicMax(&depthBuf[p3], zKey); }
    }
  }
}
`;

// =============================================================================
// 4. INDIRECT COMPUTE VISIBILITY ID + WINNER G-BUFFER WRITER (7 storage buffers!)
// =============================================================================
export const RASTER_ID_WGSL = /* wgsl */ `
${COMMON_WGSL}

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(2) var<storage, read> visList: array<VisBatch>;
@group(0) @binding(3) var<storage, read> inPhi: array<u32>;
@group(0) @binding(4) var<storage, read> inPlo: array<u32>;
@group(0) @binding(5) var<storage, read> inAttr: array<u32>;
@group(0) @binding(6) var<storage, read> inNorm: array<u32>;
@group(0) @binding(7) var<storage, read> depthBuf: array<u32>;
@group(0) @binding(8) var<storage, read_write> winGbuf: array<PixelHit>;

// Note: 8 storage buffers total (exact WebGPU baseline limit maxStorageBuffersPerShaderStage = 8!)

@compute @workgroup_size(256)
fn rasterId(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let vb = visList[wg.x];
  let bh = batches[vb.batchIdx];
  let origin = bh.originAndStart.xyz;
  let extent = bh.extentAndCount.xyz;
  let startInShard = bitcast<u32>(bh.originAndStart.w);
  let drawCount = vb.drawCount;
  let usePlo = (vb.flags & 1u) != 0u;
  let nearSplat = (vb.flags & 2u) != 0u;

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
    let rel = effPos - camPos;
    let clip = u.viewProj * vec4f(rel, 1.0);
    if (clip.w <= 0.1) { continue; }

    let invW = 1.0 / clip.w;
    let ndc = clip.xyz * invW;
    if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
      continue;
    }

    let px = u32((ndc.x * 0.5 + 0.5) * f32(W));
    let py = u32((0.5 - ndc.y * 0.5) * f32(H));
    if (px >= W || py >= H) { continue; }

    let zKey = bitcast<u32>(1.0 - ndc.z);
    let pix = py * W + px;

    var hitMain = depthBuf[pix] == zKey;
    var hit1 = false;
    var hit2 = false;
    var hit3 = false;
    if (nearSplat && px + 1u < W && py + 1u < H) {
      hit1 = depthBuf[pix + 1u] == zKey;
      hit2 = depthBuf[pix + W] == zKey;
      hit3 = depthBuf[pix + W + 1u] == zKey;
    }
    if (!hitMain && !hit1 && !hit2 && !hit3) {
      continue;
    }

    // ONLY the ~1M winning pixels ever read A, N, and fine Plo!
    let finePos = select(decodePosFine(origin, extent, phi, inPlo[idx]), pos, usePlo);
    let ptId = ((vb.batchIdx << 13u) | i) + 1u;
    let hit = PixelHit(
      ptId,
      inAttr[idx],
      inNorm[idx],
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
// 5. FULLSCREEN RESOLVE: EDL + LIVE SOLARPUNK PROJECTION + MIRROR LAGOON + SKY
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
    if (hz < 0.0) {
      // Crisp sunlit San Francisco Bay water below horizon
      let bay = mix(vec3f(0.42, 0.60, 0.76), vec3f(0.08, 0.22, 0.38), clamp(-hz * 3.5, 0.0, 1.0));
      return bay;
    }
    let low = vec3f(0.68, 0.80, 0.92);
    let high = vec3f(0.18, 0.42, 0.76);
    return mix(low, high, pow(hz, 0.55));
  }

  // Deep San Francisco Bay twilight below horizon (never flat pink!)
  if (hz < 0.0) {
    let shoreGlow = vec3f(0.32, 0.16, 0.22);
    let deepBay = vec3f(0.025, 0.048, 0.105);
    let wave = 0.5 + 0.5 * sin(dir.x * 90.0 + t * 1.4) * cos(dir.y * 75.0 - t * 1.1);
    var bay = mix(shoreGlow, deepBay, pow(clamp(-hz * 4.2, 0.0, 1.0), 0.55));
    // Soft golden sunset shimmer across the bay water
    let sunAz = normalize(vec2f(-0.78, 0.42));
    let align = max(dot(normalize(dir.xy + vec2f(1e-5)), sunAz), 0.0);
    bay += vec3f(0.75, 0.38, 0.18) * pow(align, 14.0) * (0.35 + 0.65 * wave) * exp(hz * 6.0) * 0.45;
    return bay;
  }

  // Rich Solarpunk California Twilight Sky: deep sapphire zenith -> indigo-violet -> luminous amber-rose horizon!
  let zenith = vec3f(0.022, 0.036, 0.105);
  let mid = vec3f(0.085, 0.078, 0.215);
  let horizon = vec3f(0.54, 0.22, 0.20);
  var col = mix(horizon, mid, smoothstep(0.0, 0.18, hz));
  col = mix(col, zenith, smoothstep(0.14, 0.62, hz));

  // Warm sunset glow toward the Golden Gate
  let sunDir = normalize(vec3f(-0.78, 0.42, 0.14));
  let sDot = max(dot(dir, sunDir), 0.0);
  col += vec3f(0.92, 0.42, 0.16) * pow(sDot, 8.0) * 0.48;
  col += vec3f(1.0, 0.78, 0.42) * pow(sDot, 72.0) * 0.55;

  // Delicate stars overhead
  if (hz > 0.12) {
    let st = floor(dir.xy / max(hz, 0.08) * 160.0);
    let h = hash12(st);
    if (h > 0.996) {
      let tw = 0.6 + 0.4 * sin(t * 2.5 + h * 120.0);
      col += vec3f(0.85, 0.92, 1.0) * smoothstep(0.12, 0.38, hz) * tw * 0.85;
    }
  }
  return col;
}

// Analytical mirror Reflecting Lagoon water surface (X in [-46, 46], Y in [18.5, 42.5], Z = 0.08m)
fn evalLagoon(
  rayOrigin: vec3f,
  rayDir: vec3f,
  maxDist: f32,
  isDaylight: bool,
  t: f32,
  outHitDepth: ptr<function, f32>,
) -> vec4f {
  if (rayDir.z >= -0.002) { return vec4f(0.0); }
  let waterZ = 0.08;
  let dist = (waterZ - rayOrigin.z) / rayDir.z;
  if (dist <= 0.1 || dist >= maxDist) { return vec4f(0.0); }

  let wp = rayOrigin + rayDir * dist;
  // Smooth rounded lagoon basin shape hugging the Rotunda podium (circle R=22.6 at (0,56))
  if (wp.x < -46.0 || wp.x > 46.0 || wp.y < 18.2 || wp.y > 46.5) { return vec4f(0.0); }
  if (length(wp.xy - vec2f(0.0, 56.0)) < 22.4) { return vec4f(0.0); }

  // Multi-octave gentle capillary ripples
  let r1 = sin(wp.x * 1.9 + t * 1.4) * cos(wp.y * 2.3 - t * 1.1);
  let r2 = sin((wp.x * 0.8 - wp.y * 1.1) * 3.4 + t * 1.9);
  let rNorm = normalize(vec3f((r1 + r2 * 0.5) * 0.032, (r1 - r2 * 0.6) * 0.032, 1.0));
  let refl = reflect(rayDir, rNorm);
  let fres = clamp(0.18 + 0.82 * pow(1.0 - max(dot(-rayDir, rNorm), 0.0), 4.0), 0.0, 1.0);

  var reflCol = skyColor(refl, isDaylight, t);

  // Shimmering reflected glow of the illuminated Rotunda dome, fluted columns, and twin bridge pylons!
  if (!isDaylight) {
    let toRot = vec2f(0.0, 56.0) - wp.xy;
    let rotAlign = max(dot(normalize(refl.xy + vec2f(1e-5)), normalize(toRot)), 0.0);
    let rotRefl = pow(rotAlign, 6.0) * smoothstep(0.0, 0.55, refl.z) * (1.0 - smoothstep(0.45, 0.92, refl.z));
    let showTint = showColourAt(vec3f(wp.x * 0.4, 56.0, 20.0 + refl.z * 26.0), t);
    reflCol += (vec3f(0.98, 0.68, 0.34) * 0.72 + showTint * 0.58) * rotRefl * (0.75 + 0.35 * r1);

    // Bridge pylon reflection streak
    let toPylon = vec2f(0.0, 12.6) - wp.xy;
    let pyAlign = max(dot(normalize(refl.xy + vec2f(1e-5)), normalize(toPylon)), 0.0);
    reflCol += vec3f(0.95, 0.66, 0.32) * pow(pyAlign, 18.0) * 0.55;
  }

  let deepWater = select(vec3f(0.03, 0.08, 0.14), vec3f(0.08, 0.24, 0.32), isDaylight);
  var waterCol = mix(deepWater, reflCol, fres * 0.86);

  // Soft golden caustic shimmer near the stepped coping edge
  let edgeDist = min(min(wp.y - 18.2, 46.0 - abs(wp.x)), length(wp.xy - vec2f(0.0, 56.0)) - 22.4);
  waterCol += vec3f(0.45, 0.68, 0.72) * exp(-edgeDist * 1.2) * 0.18;

  // Compute exact clip depth of water point so CAD overlays depth-test over the lagoon!
  let clipW = u.viewProj * vec4f(wp - rayOrigin, 1.0);
  *outHitDepth = clamp(clipW.z / max(clipW.w, 1e-4), 0.0, 1.0);
  return vec4f(waterCol, 1.0);
}

fn fetchBestHit(px: i32, py: i32, W: i32, H: i32, fillEnabled: bool) -> PixelHit {
  let idx = u32(py * W + px);
  let center = winGbuf[idx];
  if (center.id != 0u || !fillEnabled) {
    return center;
  }
  // Lightweight depth-aware 3x3 cross/neighbor fill ONLY for single-pixel close-up micro-gaps
  var best = center;
  var bestDepthU = 0u;
  var neighborCount = 0u;
  let offs = array<vec2i, 8>(
    vec2i(-1, 0), vec2i(1, 0), vec2i(0, -1), vec2i(0, 1),
    vec2i(-1, -1), vec2i(1, -1), vec2i(-1, 1), vec2i(1, 1),
  );
  for (var k = 0; k < 8; k++) {
    let nx = px + offs[k].x;
    let ny = py + offs[k].y;
    if (nx < 0 || nx >= W || ny < 0 || ny >= H) { continue; }
    let h = winGbuf[u32(ny * W + nx)];
    if (h.id != 0u) {
      neighborCount++;
      if (h.depthU > bestDepthU) {
        bestDepthU = h.depthU;
        best = h;
      }
    }
  }
  // Require at least 2 valid neighbors so silhouettes stay razor-crisp (never smears edges!)
  if (neighborCount >= 2u) {
    return best;
  }
  return center;
}

@fragment fn fsMain(i: VsOut) -> FsOut {
  let W = i32(u.screenAndLod.x);
  let H = i32(u.screenAndLod.y);
  let px = clamp(i32(floor(i.pos.x)), 0, W - 1);
  let py = clamp(i32(floor(i.pos.y)), 0, H - 1);

  // Reconstruct view ray for sky & mirror reflecting lagoon
  let ndc = vec2f(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
  let farP = u.invViewProj * vec4f(ndc, 1.0, 1.0);
  let rayDir = normalize(farP.xyz / max(farP.w, 1e-5));
  let isDaylight = u.flags0.x == 1u;

  let hit = fetchBestHit(px, py, W, H, u.flags0.w != 0u);

  var pointDist = 1e6;
  if (hit.id != 0u) {
    pointDist = hit.linDepth;
  }

  // Test analytical mirror Reflecting Lagoon (only visible where unobstructed by foreground points)
  var lagoonDepth = 1.0;
  let lagoon = evalLagoon(u.camPosAndTime.xyz, rayDir, pointDist, isDaylight, u.camPosAndTime.w, &lagoonDepth);
  if (lagoon.w > 0.5) {
    var o: FsOut;
    // ACES-inspired filmic tonemap
    let c = lagoon.rgb;
    o.color = vec4f(pow(clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
    o.depth = lagoonDepth;
    return o;
  }

  if (hit.id == 0u) {
    var o: FsOut;
    let c = skyColor(rayDir, isDaylight, u.camPosAndTime.w);
    o.color = vec4f(pow(clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
    o.depth = 1.0;
    return o;
  }

  let p = vec3f(hit.wx, hit.wy, hit.wz);
  let n = decodeOctNormal16(hit.norm & 65535u);
  var col = shadePointColor(p, n, hit.attr, hit.norm, u);

  // Bounded Eye-Dome Lighting (Boucheny 2009) — crisp architectural silhouettes with zero foliage halo speckles!
  if (u.flags0.y != 0u) {
    let cLog = log2(max(hit.linDepth, 0.1));
    var response = 0.0;
    var samples = 0.0;
    let rad = 1;
    let edlOffs = array<vec2i, 8>(
      vec2i(-rad, 0), vec2i(rad, 0), vec2i(0, -rad), vec2i(0, rad),
      vec2i(-rad, -rad), vec2i(rad, -rad), vec2i(-rad, rad), vec2i(rad, rad),
    );
    for (var k = 0; k < 8; k++) {
      let nx = px + edlOffs[k].x;
      let ny = py + edlOffs[k].y;
      if (nx < 0 || nx >= W || ny < 0 || ny >= H) { continue; }
      let nh = winGbuf[u32(ny * W + nx)];
      if (nh.id != 0u) {
        let nLog = log2(max(nh.linDepth, 0.1));
        response += clamp(cLog - nLog, 0.0, 0.16);
        samples += 1.0;
      }
    }
    if (samples > 0.0) {
      let edlShade = exp(-(response / samples) * u.sliceAndEdl.z * 9.5);
      col *= clamp(edlShade, 0.52, 1.0);
    }
  }

  // Highlight active cross-section slice boundary subtly
  if (u.flags1.x != 0u) {
    let cVal = select(p.y, p.x, u.flags1.y == 0u);
    let edge = 1.0 - smoothstep(u.sliceAndEdl.y * 0.78, u.sliceAndEdl.y, abs(cVal - u.sliceAndEdl.x));
    col += vec3f(0.15, 0.85, 0.95) * (1.0 - edge) * 0.35;
  }

  // Filmic tone-mapping + sRGB output
  let mapped = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
  var out: FsOut;
  out.color = vec4f(pow(clamp(mapped, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
  out.depth = clamp(1.0 - bitcast<f32>(hit.depthU), 0.0, 1.0);
  return out;
}
`;

// =============================================================================
// 6. UNIFIED 2D GAUSSIAN SURFEL PIPELINE (Zwicker/Botsch Order-Independent EWA)
// =============================================================================
export const SPLAT_BUILD_WGSL = /* wgsl */ `
${COMMON_WGSL}

struct Surfel {
  posAndRad: vec4f, // xyz = world pos, w = tangent disc radius (m)
  attrAndNorm: vec4u, // x = attr, y = normWord, z = ptId, w = pad
};

struct SplatParams {
  maxSurfels: u32,
  strideScale: u32, // subsample step when total visible pts > maxSurfels
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<uniform> sp: SplatParams;
@group(0) @binding(2) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(3) var<storage, read> visList: array<VisBatch>;
@group(0) @binding(4) var<storage, read> inPhi: array<u32>;
@group(0) @binding(5) var<storage, read> inPlo: array<u32>;
@group(0) @binding(6) var<storage, read> inAttr: array<u32>;
@group(0) @binding(7) var<storage, read> inNorm: array<u32>;
@group(0) @binding(8) var<storage, read_write> surfels: array<Surfel>;
@group(0) @binding(9) var<storage, read_write> drawIndirect: array<atomic<u32>>;

@compute @workgroup_size(256)
fn buildSurfels(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let vb = visList[wg.x];
  let bh = batches[vb.batchIdx];
  let origin = bh.originAndStart.xyz;
  let extent = bh.extentAndCount.xyz;
  let startInShard = bitcast<u32>(bh.originAndStart.w);
  let spacing = bitcast<f32>(bh.info.x);
  let count = min(vb.drawCount, max(64u, vb.drawCount / max(sp.strideScale, 1u)));

  // Scale surfel disc radius inversely with prefix density so surfels cover surfaces seamlessly!
  let densityRatio = f32(bitcast<u32>(bh.extentAndCount.w)) / max(f32(count), 1.0);
  let surfelRad = clamp(spacing * sqrt(densityRatio) * 1.45, 0.035, 0.85);

  let sliceOn = u.flags1.x != 0u;
  let sliceAxis = u.flags1.y;
  let slicePos = u.sliceAndEdl.x;
  let sliceHalf = u.sliceAndEdl.y;
  let clipOn = u.clipMin.w > 0.5;

  for (var i = lid.x; i < count; i += 256u) {
    let idx = startInShard + i;
    let pos = decodePosFine(origin, extent, inPhi[idx], inPlo[idx]);
    if (sliceOn) {
      let cVal = select(pos.y, pos.x, sliceAxis == 0u);
      if (abs(cVal - slicePos) > sliceHalf) { continue; }
    }
    if (clipOn) {
      if (any(pos < u.clipMin.xyz) || any(pos > u.clipMax.xyz)) { continue; }
    }

    let slot = atomicAdd(&drawIndirect[1], 1u); // instanceCount at index 1 of DrawIndirectArgs!
    if (slot >= sp.maxSurfels) {
      atomicMin(&drawIndirect[1], sp.maxSurfels);
      return;
    }
    let ptId = ((vb.batchIdx << 13u) | i) + 1u;
    surfels[slot] = Surfel(
      vec4f(pos, surfelRad),
      vec4u(inAttr[idx], inNorm[idx], ptId, 0u),
    );
  }
}
`;

export const SPLAT_RENDER_WGSL = /* wgsl */ `
${COMMON_WGSL}

struct Surfel {
  posAndRad: vec4f,
  attrAndNorm: vec4u,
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

@vertex fn vsSplatDepth(
  @builtin(vertex_index) vi: u32,
  @builtin(instance_index) ii: u32,
) -> SplatVOut {
  let s = surfels[ii];
  let p = applyJitterIfEnabled(s.posAndRad.xyz, u.utmOriginAndJitter);
  let rad = s.posAndRad.w;
  let n = decodeOctNormal16(s.attrAndNorm.y & 65535u);
  let tb = buildTangentBasis(n);

  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(1.0, -1.0),  vec2f(1.0, 1.0),  vec2f(-1.0, 1.0),
  );
  let uv = corners[vi];
  // Slight normal offset away from camera (EWA depth epsilon) so overlapping co-surface surfels blend smoothly!
  let viewDir = normalize(u.camPosAndTime.xyz - p);
  let wp = p + (tb[0] * uv.x + tb[1] * uv.y) * (rad * 1.18) - viewDir * (rad * 0.42);
  let clip = u.viewProj * vec4f(wp - u.camPosAndTime.xyz, 1.0);

  var o: SplatVOut;
  o.pos = clip;
  o.localUV = uv;
  o.color = vec3f(0.0);
  return o;
}

@fragment fn fsSplatDepth(i: SplatVOut) {
  if (dot(i.localUV, i.localUV) > 1.0) { discard; }
}

@vertex fn vsSplatAccum(
  @builtin(vertex_index) vi: u32,
  @builtin(instance_index) ii: u32,
) -> SplatVOut {
  let s = surfels[ii];
  let p = applyJitterIfEnabled(s.posAndRad.xyz, u.utmOriginAndJitter);
  let rad = s.posAndRad.w;
  let n = decodeOctNormal16(s.attrAndNorm.y & 65535u);
  let tb = buildTangentBasis(n);

  var corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0),
    vec2f(1.0, -1.0),  vec2f(1.0, 1.0),  vec2f(-1.0, 1.0),
  );
  let uv = corners[vi];
  let wp = p + (tb[0] * uv.x + tb[1] * uv.y) * (rad * 1.38);
  let clip = u.viewProj * vec4f(wp - u.camPosAndTime.xyz, 1.0);

  var o: SplatVOut;
  o.pos = clip;
  o.localUV = uv;
  o.color = shadePointColor(p, n, s.attrAndNorm.x, s.attrAndNorm.y, u);
  return o;
}

@fragment fn fsSplatAccum(i: SplatVOut) -> @location(0) vec4f {
  let r2 = dot(i.localUV, i.localUV);
  if (r2 > 1.0) { discard; }
  // True 2D Gaussian radial kernel (Zwicker et al. EWA Splatting / 2DGS)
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
  if (hz < 0.0) {
    let shoreGlow = vec3f(0.32, 0.16, 0.22);
    let deepBay = vec3f(0.025, 0.048, 0.105);
    return mix(shoreGlow, deepBay, pow(clamp(-hz * 4.2, 0.0, 1.0), 0.55));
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

@fragment fn fsMain(i: VsOut) -> @location(0) vec4f {
  let dims = textureDimensions(accumTex);
  let coord = vec2i(clamp(i32(i.pos.x), 0, i32(dims.x) - 1), clamp(i32(i.pos.y), 0, i32(dims.y) - 1));
  let acc = textureLoad(accumTex, coord, 0);
  let z = textureLoad(depthTex, coord, 0);
  let isDaylight = u.flags0.x == 1u;

  let ndc = vec2f(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
  let farP = u.invViewProj * vec4f(ndc, 1.0, 1.0);
  let rayDir = normalize(farP.xyz / max(farP.w, 1e-5));

  var col = skyColorSplat(rayDir, isDaylight, u.camPosAndTime.w);

  if (acc.a > 0.002 && z < 0.9999) {
    col = acc.rgb / acc.a;
  } else if (rayDir.z < -0.002) {
    // Shimmering lagoon water under Gaussian Surfel mode too!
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
// 7. GPU POINT QUERY (Radius & Cross-Section Slab -> Exact 20-bit ~8 µm Points!)
// =============================================================================
export const QUERY_WGSL = /* wgsl */ `
${COMMON_WGSL}

struct QueryParams {
  centerAndRad: vec4f, // xyz = query center, w = radius (for radius mode) or halfThick (for slab mode)
  modeAndCaps: vec4u,  // x = mode (0=sphere radius, 1=X slab, 2=Y slab), y = candidateCount, z = maxOut, w = stepStride
};

struct QueryPointOut {
  posAndInten: vec4f,  // xyz = exact 20-bit world pos, w = intensity
  normAndCls: vec4u,   // x = attr (RGB+cls), y = normWord, z = ptId, w = pad
};

@group(0) @binding(0) var<uniform> qp: QueryParams;
@group(0) @binding(1) var<storage, read> batches: array<BatchHeader>;
@group(0) @binding(2) var<storage, read> candBatches: array<u32>;
@group(0) @binding(3) var<storage, read> inPhi: array<u32>;
@group(0) @binding(4) var<storage, read> inPlo: array<u32>;
@group(0) @binding(5) var<storage, read> inAttr: array<u32>;
@group(0) @binding(6) var<storage, read> inNorm: array<u32>;
@group(0) @binding(7) var<storage, read_write> outPts: array<QueryPointOut>;
@group(0) @binding(8) var<storage, read_write> outCount: atomic<u32>;

@compute @workgroup_size(256)
fn queryPoints(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  if (wg.x >= qp.modeAndCaps.y) { return; }
  let batchIdx = candBatches[wg.x];
  let bh = batches[batchIdx];
  let origin = bh.originAndStart.xyz;
  let extent = bh.extentAndCount.xyz;
  let startInShard = bitcast<u32>(bh.originAndStart.w);
  let count = bitcast<u32>(bh.extentAndCount.w);
  let step = max(1u, qp.modeAndCaps.w);
  let mode = qp.modeAndCaps.x;
  let r2Max = qp.centerAndRad.w * qp.centerAndRad.w;

  for (var i = lid.x * step; i < count; i += 256u * step) {
    let idx = startInShard + i;
    let pos = decodePosFine(origin, extent, inPhi[idx], inPlo[idx]);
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
    if (slot >= qp.modeAndCaps.z) {
      return;
    }
    let normW = inNorm[idx];
    let inten = f32((normW >> 16u) & 255u);
    let ptId = ((batchIdx << 13u) | i) + 1u;
    outPts[slot] = QueryPointOut(
      vec4f(pos, inten),
      vec4u(inAttr[idx], normW, ptId, 0u),
    );
  }
}
`;

// =============================================================================
// 8. 3D CAD OVERLAY (Polylines, Distance/Clearance Leaders, Construction Plane Grid)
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
  let rel = v.pos - u.camPosAndTime.xyz;
  o.pos = u.viewProj * vec4f(rel, 1.0);
  // Subtle depth bias forward so CAD polylines never Z-fight on top of road/facade points
  o.pos.z = max(0.0, o.pos.z - 0.00025 * o.pos.w);
  o.col = v.col;
  return o;
}

@fragment fn fsOverlay(i: VOut) -> @location(0) vec4f {
  return i.col;
}
`;
