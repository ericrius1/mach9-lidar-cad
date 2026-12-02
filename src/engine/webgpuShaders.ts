/**
 * Pure WebGPU (WGSL) Compute & Render Shaders for Surveyor Engine:
 *
 * Implements Schütz et al. (2021/2022) Compute-Shader Software Point Rasterization:
 *  1. WGSL_GENERATE_SOMA    — GPU procedural SoMa Corridor LiDAR generator (10M–50M pts in <40 ms)
 *  2. WGSL_CLEAR_BUFFERS    — Fast storage framebuffer clear (depth=0xFFFFFFFF, color=0, pickId=0)
 *  3. WGSL_COMPUTE_DEPTH    — Pass 1: atomicMin(depthBuf[pix], bitcast<u32>(linearDepth))
 *  4. WGSL_COMPUTE_COLOR_ID — Pass 2: depth-tested colorization + zero-pass 32-bit pickId write
 *  5. WGSL_RESOLVE_EDL      — Fullscreen 8-tap log-depth Eye-Dome Lighting (EDL) resolve
 *  6. WGSL_OVERLAY          — 3D CAD vector overlay pass (polylines, planes, clip box, octree, dims)
 *
 * Compact 16-byte/point storage layout (single 128-bit coalesced vec4<u32> read):
 *   word0 = bitcast<u32>(pos.x)  (exact Float32 RTC local East)
 *   word1 = bitcast<u32>(pos.y)  (exact Float32 RTC local North)
 *   word2 = bitcast<u32>(pos.z)  (exact Float32 RTC local Up)
 *   word3 = r6 | (g6 << 6) | (b6 << 12) | (class5 << 18) | (intensity8 << 23)
 */

export const WGSL_UNIFORMS_STRUCT = /* wgsl */ `
struct FrameUniforms {
  view : mat4x4<f32>,
  proj : mat4x4<f32>,
  vp   : mat4x4<f32>,
  viewport : vec4<f32>,      // (width, height, pointSize, pixelRatio)
  elevAndFlags : vec4<f32>,  // (minZ, maxZ, edlStrength, edlRadius)
  utmOrigin : vec4<f32>,     // (E, N, Z, simulateFloat32Jitter)
  clipMin : vec4<f32>,       // (x, y, z, clipEnabled)
  clipMax : vec4<f32>,       // (x, y, z, clipInvert)
  sliceParams : vec4<f32>,   // (sliceEnabled, sliceAxis, slicePos, sliceHalfThick)
  planeOrigin : vec4<f32>,   // (x, y, z, hasPlane)
  planeNormal : vec4<f32>,   // (nx, ny, nz, isOrtho)
  counts : vec4<u32>,        // (drawCount, colorMode, classMask, edlEnabled)
};

struct BatchParams {
  baseIndex : u32,
  batchCount : u32,
  totalPoints : u32,
  pad : u32,
};
`;

export const WGSL_CLEAR_BUFFERS = /* wgsl */ `
${WGSL_UNIFORMS_STRUCT}

@group(0) @binding(0) var<uniform> u : FrameUniforms;
@group(0) @binding(1) var<storage, read_write> depthBuf : array<u32>;
@group(0) @binding(2) var<storage, read_write> colorBuf : array<u32>;
@group(0) @binding(3) var<storage, read_write> pickIdBuf : array<u32>;

@compute @workgroup_size(256)
fn cs_clear(@builtin(global_invocation_id) gid : vec3<u32>) {
  let totalPix = u32(u.viewport.x) * u32(u.viewport.y);
  let i = gid.x;
  if (i >= totalPix) { return; }
  depthBuf[i] = 0xFFFFFFFFu;
  colorBuf[i] = 0u;
  pickIdBuf[i] = 0u;
}
`;

export const WGSL_COMPUTE_DEPTH = /* wgsl */ `
${WGSL_UNIFORMS_STRUCT}

@group(0) @binding(0) var<uniform> u : FrameUniforms;
@group(0) @binding(1) var<storage, read> points : array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> depthBuf : array<atomic<u32>>;
@group(0) @binding(3) var<uniform> batch : BatchParams;

@compute @workgroup_size(256)
fn cs_depth(@builtin(global_invocation_id) gid : vec3<u32>) {
  let localIdx = gid.x;
  if (localIdx >= batch.batchCount) { return; }
  let ptIdx = batch.baseIndex + localIdx;
  if (ptIdx >= u.counts.x) { return; }

  let raw = points[ptIdx];
  let cls = (raw.w >> 18u) & 31u;
  let clsBit = 1u << min(cls, 15u);
  if ((u.counts.z & clsBit) == 0u) { return; }

  var pos = vec3<f32>(bitcast<f32>(raw.x), bitcast<f32>(raw.y), bitcast<f32>(raw.z));

  if (u.clipMin.w > 0.5) {
    let inside = all(pos >= u.clipMin.xyz) && all(pos <= u.clipMax.xyz);
    let culled = select(inside, !inside, u.clipMax.w < 0.5);
    if (culled) { return; }
  }
  if (u.sliceParams.x > 0.5) {
    let coord = select(pos.y, pos.x, u.sliceParams.y < 0.5);
    if (abs(coord - u.sliceParams.z) > u.sliceParams.w) { return; }
  }

  // Exact IEEE-754 Float32 ULP quantization demo at SoMa NAD83 UTM coordinates
  if (u.utmOrigin.w > 0.5) {
    let ulp = exp2(floor(log2(max(abs(u.utmOrigin.xyz), vec3<f32>(1.0)))) - 23.0);
    pos = floor(pos / ulp + 0.5) * ulp;
  }

  let viewPos = u.view * vec4<f32>(pos, 1.0);
  // Orthographic camera can have negative or positive z; perspective requires -viewPos.z > near
  let isOrtho = u.planeNormal.w > 0.5;
  if (!isOrtho && viewPos.z > -0.1) { return; }

  let clipPos = u.proj * viewPos;
  if (clipPos.w <= 0.0001) { return; }
  let ndc = clipPos.xyz / clipPos.w;
  if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z < -1.0 || ndc.z > 1.0) { return; }

  let w = u32(u.viewport.x);
  let h = u32(u.viewport.y);
  let px = u32(clamp((ndc.x * 0.5 + 0.5) * f32(w), 0.0, f32(w - 1u)));
  let py = u32(clamp((0.5 - ndc.y * 0.5) * f32(h), 0.0, f32(h - 1u)));

  // Positive monotonic linear depth -> bitcast<u32> preserves exact ordering for atomicMin!
  let linDepth = select(max(0.01, -viewPos.z), max(0.01, ndc.z * 0.5 + 0.5), isOrtho);
  let dBits = bitcast<u32>(linDepth);

  let pIdx = py * w + px;
  atomicMin(&depthBuf[pIdx], dBits);

  // Foreground 2x2 splat coverage for crisp close-up inspection without hardware quad overshading
  let splat2x2 = (u.viewport.z >= 2.0) && (isOrtho || linDepth < 26.0);
  if (splat2x2 && px + 1u < w && py + 1u < h) {
    atomicMin(&depthBuf[pIdx + 1u], dBits);
    atomicMin(&depthBuf[pIdx + w], dBits);
    atomicMin(&depthBuf[pIdx + w + 1u], dBits);
  }
}
`;

export const WGSL_COMPUTE_COLOR_ID = /* wgsl */ `
${WGSL_UNIFORMS_STRUCT}

@group(0) @binding(0) var<uniform> u : FrameUniforms;
@group(0) @binding(1) var<storage, read> points : array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> depthBuf : array<u32>;
@group(0) @binding(3) var<storage, read_write> colorBuf : array<u32>;
@group(0) @binding(4) var<storage, read_write> pickIdBuf : array<u32>;
@group(0) @binding(5) var<uniform> batch : BatchParams;

fn turboColormap(tIn : f32) -> vec3<f32> {
  let t = clamp(tIn, 0.0, 1.0);
  let r4 = vec4<f32>(0.13572138, 4.61539260, -42.66032258, 132.13108234);
  let g4 = vec4<f32>(0.09140261, 2.19418839, 4.84296658, -14.18503333);
  let b4 = vec4<f32>(0.10667330, 12.64194608, -60.58204836, 110.36276771);
  let r2 = vec2<f32>(-152.94239396, 59.28637943);
  let g2 = vec2<f32>(4.27729857, 2.82956604);
  let b2 = vec2<f32>(-89.90310912, 27.34824973);
  let v4 = vec4<f32>(1.0, t, t * t, t * t * t);
  let v2 = v4.zw * v4.z;
  return clamp(vec3<f32>(dot(v4, r4) + dot(v2, r2), dot(v4, g4) + dot(v2, g2), dot(v4, b4) + dot(v2, b2)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn classColor(cls : u32) -> vec3<f32> {
  if (cls == 2u)  { return vec3<f32>(0.45, 0.52, 0.62); }
  if (cls == 11u) { return vec3<f32>(0.22, 0.78, 0.96); }
  if (cls == 6u)  { return vec3<f32>(0.95, 0.54, 0.34); }
  if (cls == 5u)  { return vec3<f32>(0.32, 0.80, 0.48); }
  if (cls == 14u) { return vec3<f32>(0.98, 0.82, 0.24); }
  if (cls == 15u) { return vec3<f32>(0.76, 0.48, 0.98); }
  return vec3<f32>(0.86, 0.88, 0.92);
}

fn packRgba8(c : vec3<f32>) -> u32 {
  let r = u32(clamp(c.r, 0.0, 1.0) * 255.0 + 0.5);
  let g = u32(clamp(c.g, 0.0, 1.0) * 255.0 + 0.5);
  let b = u32(clamp(c.b, 0.0, 1.0) * 255.0 + 0.5);
  return r | (g << 8u) | (b << 16u) | (255u << 24u);
}

@compute @workgroup_size(256)
fn cs_color(@builtin(global_invocation_id) gid : vec3<u32>) {
  let localIdx = gid.x;
  if (localIdx >= batch.batchCount) { return; }
  let ptIdx = batch.baseIndex + localIdx;
  if (ptIdx >= u.counts.x) { return; }

  let raw = points[ptIdx];
  let cls = (raw.w >> 18u) & 31u;
  let clsBit = 1u << min(cls, 15u);
  if ((u.counts.z & clsBit) == 0u) { return; }

  let origPos = vec3<f32>(bitcast<f32>(raw.x), bitcast<f32>(raw.y), bitcast<f32>(raw.z));
  var pos = origPos;

  if (u.clipMin.w > 0.5) {
    let inside = all(pos >= u.clipMin.xyz) && all(pos <= u.clipMax.xyz);
    let culled = select(inside, !inside, u.clipMax.w < 0.5);
    if (culled) { return; }
  }
  if (u.sliceParams.x > 0.5) {
    let coord = select(pos.y, pos.x, u.sliceParams.y < 0.5);
    if (abs(coord - u.sliceParams.z) > u.sliceParams.w) { return; }
  }
  if (u.utmOrigin.w > 0.5) {
    let ulp = exp2(floor(log2(max(abs(u.utmOrigin.xyz), vec3<f32>(1.0)))) - 23.0);
    pos = floor(pos / ulp + 0.5) * ulp;
  }

  let viewPos = u.view * vec4<f32>(pos, 1.0);
  let isOrtho = u.planeNormal.w > 0.5;
  if (!isOrtho && viewPos.z > -0.1) { return; }

  let clipPos = u.proj * viewPos;
  if (clipPos.w <= 0.0001) { return; }
  let ndc = clipPos.xyz / clipPos.w;
  if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z < -1.0 || ndc.z > 1.0) { return; }

  let w = u32(u.viewport.x);
  let h = u32(u.viewport.y);
  let px = u32(clamp((ndc.x * 0.5 + 0.5) * f32(w), 0.0, f32(w - 1u)));
  let py = u32(clamp((0.5 - ndc.y * 0.5) * f32(h), 0.0, f32(h - 1u)));
  let pIdx = py * w + px;

  let linDepth = select(max(0.01, -viewPos.z), max(0.01, ndc.z * 0.5 + 0.5), isOrtho);
  let dBits = bitcast<u32>(linDepth);
  let winDepth = depthBuf[pIdx];

  let splat2x2 = (u.viewport.z >= 2.0) && (isOrtho || linDepth < 26.0);
  let hit0 = (dBits <= winDepth);
  var hitAny = hit0;
  if (!hitAny && splat2x2 && px + 1u < w && py + 1u < h) {
    hitAny = (dBits <= depthBuf[pIdx + 1u]) || (dBits <= depthBuf[pIdx + w]) || (dBits <= depthBuf[pIdx + w + 1u]);
  }
  if (!hitAny) { return; }

  // Unpack 6-bit RGB + 8-bit Intensity
  let baseRgb = vec3<f32>(
    f32(raw.w & 63u) / 63.0,
    f32((raw.w >> 6u) & 63u) / 63.0,
    f32((raw.w >> 12u) & 63u) / 63.0
  );
  let inten = f32((raw.w >> 23u) & 255u) / 255.0;
  let mode = u.counts.y;
  var col = baseRgb;

  if (mode == 1u) {
    let t = (origPos.z - u.elevAndFlags.x) / max(0.01, u.elevAndFlags.y - u.elevAndFlags.x);
    col = turboColormap(t);
  } else if (mode == 2u) {
    col = mix(vec3<f32>(0.08, 0.14, 0.24), vec3<f32>(0.95, 0.98, 1.0), pow(inten, 0.85));
  } else if (mode == 3u) {
    col = classColor(cls);
  } else if (mode == 4u && u.planeOrigin.w > 0.5) {
    let signedDist = dot(origPos - u.planeOrigin.xyz, u.planeNormal.xyz);
    let absDist = abs(signedDist);
    if (absDist < 0.015) {
      col = vec3<f32>(0.16, 0.92, 0.56);
    } else if (absDist < 0.06) {
      let t = (absDist - 0.015) / 0.045;
      col = select(
        mix(vec3<f32>(0.24, 0.78, 0.98), vec3<f32>(0.24, 0.36, 0.98), t),
        mix(vec3<f32>(0.96, 0.84, 0.20), vec3<f32>(0.98, 0.26, 0.22), t),
        signedDist > 0.0
      );
    } else {
      let lum = dot(baseRgb, vec3<f32>(0.299, 0.587, 0.114));
      col = vec3<f32>(lum * 0.42);
    }
  }

  let packed = packRgba8(col);
  let pid = ptIdx + 1u;

  if (hit0) {
    colorBuf[pIdx] = packed;
    pickIdBuf[pIdx] = pid;
  }
  if (splat2x2 && px + 1u < w && py + 1u < h) {
    if (dBits <= depthBuf[pIdx + 1u])     { colorBuf[pIdx + 1u] = packed;     pickIdBuf[pIdx + 1u] = pid; }
    if (dBits <= depthBuf[pIdx + w])      { colorBuf[pIdx + w] = packed;      pickIdBuf[pIdx + w] = pid; }
    if (dBits <= depthBuf[pIdx + w + 1u]) { colorBuf[pIdx + w + 1u] = packed; pickIdBuf[pIdx + w + 1u] = pid; }
  }
}
`;

export const WGSL_RESOLVE_EDL = /* wgsl */ `
${WGSL_UNIFORMS_STRUCT}

@group(0) @binding(0) var<uniform> u : FrameUniforms;
@group(0) @binding(1) var<storage, read> depthBuf : array<u32>;
@group(0) @binding(2) var<storage, read> colorBuf : array<u32>;

struct VsOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) uv : vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid : u32) -> VsOut {
  var out : VsOut;
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  out.uv = vec2<f32>(x, y);
  return out;
}

fn unpackRgb(p : u32) -> vec3<f32> {
  return vec3<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u)) / 255.0;
}

fn readLogDepth(px : i32, py : i32, w : i32, h : i32) -> f32 {
  let cx = clamp(px, 0, w - 1);
  let cy = clamp(py, 0, h - 1);
  let bits = depthBuf[u32(cy * w + cx)];
  if (bits == 0xFFFFFFFFu) { return 0.0; }
  return log2(bitcast<f32>(bits) + 1.0);
}

@fragment
fn fs_main(inp : VsOut) -> @location(0) vec4<f32> {
  let w = i32(u.viewport.x);
  let h = i32(u.viewport.y);
  let px = clamp(i32(inp.pos.x), 0, w - 1);
  let py = clamp(i32(inp.pos.y), 0, h - 1);
  let idx = u32(py * w + px);
  let dBits = depthBuf[idx];

  if (dBits == 0xFFFFFFFFu) {
    let topBg = vec3<f32>(0.043, 0.062, 0.102);
    let botBg = vec3<f32>(0.075, 0.102, 0.155);
    return vec4<f32>(mix(topBg, botBg, inp.uv.y), 1.0);
  }

  let base = unpackRgb(colorBuf[idx]);
  if (u.counts.w == 0u || u.elevAndFlags.z <= 0.001) {
    return vec4<f32>(base, 1.0);
  }

  let d = log2(bitcast<f32>(dBits) + 1.0);
  let rad = max(1, i32(round(u.elevAndFlags.w * u.viewport.w)));
  let dirs = array<vec2<i32>, 8>(
    vec2<i32>(rad, 0), vec2<i32>(-rad, 0),
    vec2<i32>(0, rad), vec2<i32>(0, -rad),
    vec2<i32>(rad, rad), vec2<i32>(-rad, rad),
    vec2<i32>(rad, -rad), vec2<i32>(-rad, -rad)
  );

  var sum = 0.0;
  for (var i = 0; i < 8; i = i + 1) {
    let nd = readLogDepth(px + dirs[i].x, py + dirs[i].y, w, h);
    if (nd > 0.0001) {
      sum = sum + max(0.0, d - nd);
    }
  }
  let shade = mix(0.24, 1.06, exp(-(sum / 8.0) * 210.0 * u.elevAndFlags.z));
  return vec4<f32>(clamp(base * shade, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

export const WGSL_OVERLAY = /* wgsl */ `
${WGSL_UNIFORMS_STRUCT}

@group(0) @binding(0) var<uniform> u : FrameUniforms;

struct VsOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) col : vec4<f32>,
};

@vertex
fn vs_overlay(@location(0) p : vec3<f32>, @location(1) c : vec4<f32>) -> VsOut {
  var out : VsOut;
  out.pos = u.vp * vec4<f32>(p, 1.0);
  out.col = c;
  return out;
}

@fragment
fn fs_overlay(inp : VsOut) -> @location(0) vec4<f32> {
  return inp.col;
}
`;

/**
 * GPU Procedural SoMa Corridor LiDAR Point-Cloud Generator (10M – 50M points directly in VRAM in <40 ms!)
 * Uses PCG32 deterministic hash per point index so any contiguous prefix 0..k is a uniform progressive LOD sample.
 */
export const WGSL_GENERATE_SOMA = /* wgsl */ `
struct GenParams {
  baseIndex : u32,
  batchCount : u32,
  totalPoints : u32,
  pad : u32,
};

@group(0) @binding(0) var<uniform> g : GenParams;
@group(0) @binding(1) var<storage, read_write> outPoints : array<vec4<u32>>;

fn pcg(vIn : u32) -> u32 {
  var state = vIn * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rand01(seed : ptr<function, u32>) -> f32 {
  *seed = pcg(*seed);
  return f32(*seed) * (1.0 / 4294967296.0);
}

fn gauss(seed : ptr<function, u32>) -> f32 {
  return (rand01(seed) + rand01(seed) + rand01(seed) - 1.5) * 1.414;
}

fn roadZ(x : f32, y : f32) -> f32 {
  let grade = 0.012 * x - 0.004 * y;
  let inMain = abs(y) <= 7.0;
  let inCross = abs(x) <= 6.4;
  if (inMain && inCross) {
    let r = length(vec2<f32>(x / 6.4, y / 7.0));
    return grade - 0.09 * min(1.0, r * r);
  }
  if (inMain) {
    let t = abs(y) / 7.0;
    return grade - 0.14 * t * t;
  }
  if (inCross) {
    let t = abs(x) / 6.4;
    return grade - 0.13 * t * t;
  }
  return grade - 0.14;
}

fn packPoint(pos : vec3<f32>, rgb : vec3<f32>, cls : u32, inten : f32) -> vec4<u32> {
  let r6 = u32(clamp(rgb.r, 0.0, 255.0) * (63.0 / 255.0) + 0.5);
  let g6 = u32(clamp(rgb.g, 0.0, 255.0) * (63.0 / 255.0) + 0.5);
  let b6 = u32(clamp(rgb.b, 0.0, 255.0) * (63.0 / 255.0) + 0.5);
  let i8 = u32(clamp(inten, 0.0, 255.0) + 0.5);
  let attr = r6 | (g6 << 6u) | (b6 << 12u) | ((cls & 31u) << 18u) | (i8 << 23u);
  return vec4<u32>(bitcast<u32>(pos.x), bitcast<u32>(pos.y), bitcast<u32>(pos.z), attr);
}

@compute @workgroup_size(256)
fn cs_generate(@builtin(global_invocation_id) gid : vec3<u32>) {
  let localIdx = gid.x;
  if (localIdx >= g.batchCount) { return; }
  let idx = g.baseIndex + localIdx;
  if (idx >= g.totalPoints) { return; }

  var seed = pcg(idx ^ 0x20261202u);
  let bucket = rand01(&seed);

  var pos = vec3<f32>(0.0);
  var col = vec3<f32>(160.0);
  var cls : u32 = 2u;
  var inten : f32 = 120.0;
  let CURB_H = 0.15;

  if (bucket < 0.34) {
    // 1. Crowned Asphalt Roadway + Lane Stripes + Crosswalks
    var x : f32;
    var y : f32;
    if (rand01(&seed) < 0.72) {
      x = (rand01(&seed) * 2.0 - 1.0) * 46.0;
      y = (rand01(&seed) * 2.0 - 1.0) * 7.0;
    } else {
      x = (rand01(&seed) * 2.0 - 1.0) * 6.4;
      y = (rand01(&seed) * 2.0 - 1.0) * 27.0;
    }
    let z = roadZ(x, y) + gauss(&seed) * 0.008;
    let grain = (rand01(&seed) - 0.5) * 18.0 + sin(x * 7.5 + y * 2.2) * 3.0;
    col = vec3<f32>(56.0 + grain, 60.0 + grain, 67.0 + grain);
    inten = 48.0 + grain * 0.8;
    cls = 2u;

    let ax = abs(x);
    let ay = abs(y);
    let inEW = ax > 8.6 && ax < 11.4 && ay < 6.2;
    let inNS = ay > 9.0 && ay < 11.8 && ax < 5.6;
    let stripeEW = inEW && (abs(((y + 10.0) % 1.05) - 0.525) < 0.24);
    let stripeNS = inNS && (abs(((x + 10.0) % 1.05) - 0.525) < 0.24);
    let dashLane = ax > 12.8 && abs(ay - 3.5) < 0.06 && ((ax % 5.5) < 2.2);
    let yellowC = (ax > 12.8 && abs(ay - 0.14) < 0.065) || (ay > 13.0 && abs(ax - 0.12) < 0.06);
    let bikeLane = ax > 12.8 && ay > 5.35 && ay < 6.55;

    if (stripeEW || stripeNS || dashLane) {
      col = vec3<f32>(230.0, 234.0, 238.0); inten = 235.0;
    } else if (yellowC) {
      col = vec3<f32>(235.0, 188.0, 52.0); inten = 215.0;
    } else if (bikeLane) {
      col = vec3<f32>(46.0 + grain * 0.6, 122.0 + grain * 0.7, 82.0 + grain * 0.6); inten = 118.0;
    }
    pos = vec3<f32>(x, y, z);
  } else if (bucket < 0.54) {
    // 2. Curbs, Gutters & Sidewalks
    cls = 11u;
    if (rand01(&seed) < 0.36) {
      let side = select(-1.0, 1.0, rand01(&seed) < 0.5);
      let halfS = select(-1.0, 1.0, rand01(&seed) < 0.5);
      let isVert = rand01(&seed) < 0.62;
      let hFrac = select(0.0, rand01(&seed), isVert);
      let gut = select(rand01(&seed) * 0.35, 0.0, isVert);
      var x : f32;
      var y : f32;
      if (rand01(&seed) < 0.65) {
        x = halfS * (10.0 + rand01(&seed) * 36.0);
        y = side * (7.0 - gut);
      } else {
        y = halfS * (10.6 + rand01(&seed) * 16.4);
        x = side * (6.4 - gut);
      }
      let z = roadZ(x, y) + hFrac * CURB_H + gauss(&seed) * 0.005;
      let sh = 152.0 + hFrac * 34.0 + gauss(&seed) * 8.0;
      if (abs(x) < 13.5 && abs(y) < 13.5 && isVert && hFrac > 0.35) {
        col = vec3<f32>(215.0, 165.0, 55.0); inten = 175.0;
      } else {
        col = vec3<f32>(sh, sh + 2.0, sh + 4.0); inten = 135.0;
      }
      pos = vec3<f32>(x, y, z);
    } else {
      let side = select(-1.0, 1.0, rand01(&seed) < 0.5);
      var x : f32;
      var y : f32;
      if (rand01(&seed) < 0.65) {
        x = (rand01(&seed) * 2.0 - 1.0) * 46.0;
        if (abs(x) < 6.4) { x = select(-1.0, 1.0, x >= 0.0) * (10.2 + rand01(&seed) * 35.0); }
        y = side * (7.0 + rand01(&seed) * 3.6);
      } else {
        y = (rand01(&seed) * 2.0 - 1.0) * 27.0;
        if (abs(y) < 7.0) { y = select(-1.0, 1.0, y >= 0.0) * (10.6 + rand01(&seed) * 16.0); }
        x = side * (6.4 + rand01(&seed) * 3.6);
      }
      let z = roadZ(x, y) + CURB_H + 0.025 + gauss(&seed) * 0.007;
      let n = gauss(&seed) * 10.0;
      col = vec3<f32>(166.0 + n, 168.0 + n, 165.0 + n);
      inten = 132.0;
      pos = vec3<f32>(x, y, z);
    }
  } else if (bucket < 0.80) {
    // 3. 4 SoMa Commercial Building Facades
    cls = 6u;
    let bIdx = idx & 3u;
    let isEast = (bIdx == 0u || bIdx == 2u);
    let isNorth = (bIdx == 0u || bIdx == 1u);
    let minX = select(-44.5, 10.4, isEast);
    let maxX = select(-10.4, 44.5, isEast);
    let minY = select(-25.5, 10.8, isNorth);
    let maxY = select(-10.8, 25.5, isNorth);
    let heights = array<f32, 4>(14.8, 16.5, 13.6, 15.2);
    let bH = heights[bIdx];
    let baseZ = roadZ(select(maxX, minX, isEast), select(maxY, minY, isNorth)) + CURB_H;

    let fp = rand01(&seed);
    var x : f32;
    var y : f32;
    var z : f32;
    var along : f32;
    var isRoof = false;
    if (fp < 0.56) {
      x = minX + rand01(&seed) * (maxX - minX);
      y = select(maxY, minY, isNorth);
      z = baseZ + rand01(&seed) * bH;
      along = x;
    } else if (fp < 0.88) {
      x = select(maxX, minX, isEast);
      y = minY + rand01(&seed) * (maxY - minY);
      z = baseZ + rand01(&seed) * bH;
      along = y;
    } else {
      isRoof = true;
      x = minX + rand01(&seed) * (maxX - minX);
      y = select(maxY - rand01(&seed) * 2.4, minY + rand01(&seed) * 2.4, isNorth);
      z = baseZ + bH + gauss(&seed) * 0.04;
      along = x;
    }
    let hAbove = z - baseZ;
    let bay = ((along % 3.4) + 3.4) % 3.4;
    let flr = ((hAbove % 3.6) + 3.6) % 3.6;
    let isWin = !isRoof && hAbove > 1.2 && hAbove < bH - 1.1 && bay > 0.65 && bay < 2.75 && flr > 0.7 && flr < 2.95;
    let n = gauss(&seed) * 10.0;
    if (isWin) {
      if (fp < 0.56) { y = y + select(-0.18, 0.18, isNorth); }
      else { x = x + select(-0.18, 0.18, isEast); }
      col = vec3<f32>(68.0 + n * 0.5, 104.0 + n * 0.5, 132.0 + n * 0.5); inten = 42.0;
    } else if (isRoof && bIdx == 2u) {
      col = vec3<f32>(86.0 + n, 148.0 + n, 92.0 + n); inten = 110.0;
    } else if (bIdx == 0u) {
      col = vec3<f32>(166.0 + n, 96.0 + n * 0.7, 74.0 + n * 0.6); inten = 122.0;
    } else if (bIdx == 1u) {
      col = vec3<f32>(115.0 + n, 138.0 + n, 158.0 + n); inten = 148.0;
    } else if (bIdx == 2u) {
      col = vec3<f32>(196.0 + n, 154.0 + n * 0.8, 116.0 + n * 0.7); inten = 145.0;
    } else {
      col = vec3<f32>(178.0 + n, 176.0 + n, 172.0 + n); inten = 152.0;
    }
    pos = vec3<f32>(x + gauss(&seed) * 0.011, y + gauss(&seed) * 0.011, z + gauss(&seed) * 0.011);
  } else if (bucket < 0.89) {
    // 4. Street Trees (Noisy Organic Canopy)
    cls = 5u;
    let trees = array<vec3<f32>, 12>(
      vec3<f32>(-31.0, 8.4, 2.3), vec3<f32>(-15.5, 8.4, 2.1), vec3<f32>(17.5, 8.4, 2.4), vec3<f32>(33.5, 8.4, 2.2),
      vec3<f32>(-31.0, -8.4, 2.2), vec3<f32>(-16.5, -8.4, 2.3), vec3<f32>(17.5, -8.4, 2.1), vec3<f32>(33.5, -8.4, 2.4),
      vec3<f32>(7.8, 17.5, 2.0), vec3<f32>(-7.8, 17.5, 2.1), vec3<f32>(7.8, -17.5, 2.2), vec3<f32>(-7.8, -17.5, 2.0)
    );
    let tr = trees[idx % 12u];
    let baseZ = roadZ(tr.x, tr.y) + CURB_H;
    if (rand01(&seed) < 0.18) {
      let h = rand01(&seed) * 2.8;
      let a = rand01(&seed) * 6.283185;
      let rT = 0.16 * (1.0 - h / 6.0);
      pos = vec3<f32>(tr.x + cos(a) * rT, tr.y + sin(a) * rT, baseZ + h);
      col = vec3<f32>(102.0, 78.0, 58.0); inten = 88.0;
    } else {
      let uA = rand01(&seed) * 6.283185;
      let cosP = rand01(&seed) * 2.0 - 1.0;
      let sinP = sqrt(max(0.0, 1.0 - cosP * cosP));
      let shell = pow(rand01(&seed), 0.38) * tr.z;
      pos = vec3<f32>(
        tr.x + shell * sinP * cos(uA) + gauss(&seed) * 0.12,
        tr.y + shell * sinP * sin(uA) + gauss(&seed) * 0.12,
        baseZ + 3.9 + shell * cosP * 0.82 + gauss(&seed) * 0.12
      );
      let sun = max(0.0, cosP * 0.5 + 0.5);
      col = vec3<f32>(54.0 + sun * 52.0, 118.0 + sun * 68.0, 62.0 + sun * 34.0);
      inten = 75.0 + sun * 65.0;
    }
  } else if (bucket < 0.94) {
    // 5. Overhead Catenary Utility & Trolley Wires
    cls = 14u;
    let spanIdx = idx % 7u;
    var a = vec3<f32>(-38.0, 7.6, 7.6);
    var b = vec3<f32>(40.0, 7.6, 7.6);
    var sag = 0.88;
    if (spanIdx == 0u) { a = vec3<f32>(-38.0, 7.6, 7.6); b = vec3<f32>(40.0, 7.6, 7.6); sag = 0.82; }
    else if (spanIdx == 1u) { a = vec3<f32>(-38.0, 7.1, 7.1); b = vec3<f32>(40.0, 7.1, 7.1); sag = 0.95; }
    else if (spanIdx == 2u) { a = vec3<f32>(-38.0, -7.6, 7.6); b = vec3<f32>(40.0, -7.6, 7.6); sag = 0.82; }
    else if (spanIdx == 3u) { a = vec3<f32>(-38.0, -7.1, 7.1); b = vec3<f32>(40.0, -7.1, 7.1); sag = 0.95; }
    else if (spanIdx == 4u) { a = vec3<f32>(-22.0, 7.6, 7.3); b = vec3<f32>(-22.0, -7.6, 7.3); sag = 0.88; }
    else if (spanIdx == 5u) { a = vec3<f32>(24.0, 7.6, 7.3); b = vec3<f32>(24.0, -7.6, 7.3); sag = 0.94; }
    else { a = vec3<f32>(9.8, 8.2, 6.9); b = vec3<f32>(-9.8, -8.2, 6.9); sag = 1.05; }
    let t = rand01(&seed);
    let xy = mix(a.xy, b.xy, t);
    let zBase = roadZ(xy.x, xy.y) + CURB_H + mix(a.z, b.z, t);
    let sagZ = 4.0 * sag * t * (1.0 - t);
    pos = vec3<f32>(xy.x + gauss(&seed) * 0.014, xy.y + gauss(&seed) * 0.014, zBase - sagZ + gauss(&seed) * 0.014);
    col = vec3<f32>(236.0, 145.0, 76.0);
    inten = 168.0;
  } else if (bucket < 0.97) {
    // 6. Utility Poles & Streetlights
    cls = 15u;
    let poles = array<vec2<f32>, 12>(
      vec2<f32>(9.8, 8.2), vec2<f32>(-9.8, -8.2), vec2<f32>(-8.0, 9.8), vec2<f32>(8.0, -9.8),
      vec2<f32>(-38.0, 7.6), vec2<f32>(-22.0, 7.6), vec2<f32>(24.0, 7.6), vec2<f32>(40.0, 7.6),
      vec2<f32>(-38.0, -7.6), vec2<f32>(-22.0, -7.6), vec2<f32>(24.0, -7.6), vec2<f32>(40.0, -7.6)
    );
    let pl = poles[idx % 12u];
    let baseZ = roadZ(pl.x, pl.y) + CURB_H;
    let t = rand01(&seed);
    let ang = rand01(&seed) * 6.283185;
    let rad = 0.14 * (1.0 - t * 0.42);
    pos = vec3<f32>(pl.x + cos(ang) * rad, pl.y + sin(ang) * rad, baseZ + t * 8.2);
    col = vec3<f32>(124.0, 134.0, 144.0);
    inten = 158.0;
  } else {
    // 7. Parked Vehicles along the Corridor
    cls = 1u;
    let cars = array<vec3<f32>, 5>(
      vec3<f32>(-28.5, -4.2, 0.0), vec3<f32>(29.0, 4.2, 3.14159),
      vec3<f32>(18.8, -4.2, 0.0), vec3<f32>(-16.8, 4.2, 3.14159),
      vec3<f32>(4.2, 18.2, 1.5708)
    );
    let cIdx = idx % 5u;
    let car = cars[cIdx];
    let baseZ = roadZ(car.x, car.y);
    let isCab = rand01(&seed) < 0.36;
    let hL = select(2.25, 1.15, isCab);
    let hW = select(0.92, 0.78, isCab);
    let z0 = select(0.24, 0.88, isCab);
    let z1 = select(0.88, 1.48, isCab);
    let lx = (rand01(&seed) * 2.0 - 1.0) * hL;
    let ly = (rand01(&seed) * 2.0 - 1.0) * hW;
    let lz = select(z0 + rand01(&seed) * (z1 - z0), z1, rand01(&seed) < 0.45);
    let cy = cos(car.z); let sy = sin(car.z);
    pos = vec3<f32>(car.x + lx * cy - ly * sy, car.y + lx * sy + ly * cy, baseZ + lz);
    let carCols = array<vec3<f32>, 5>(
      vec3<f32>(195.0, 202.0, 210.0), vec3<f32>(68.0, 108.0, 152.0),
      vec3<f32>(188.0, 86.0, 74.0), vec3<f32>(104.0, 114.0, 124.0),
      vec3<f32>(216.0, 208.0, 188.0)
    );
    col = carCols[cIdx] * select(1.0, 0.82, isCab);
    inten = 142.0;
  }

  outPoints[idx] = packPoint(pos, col, cls, inten);
}
`;
