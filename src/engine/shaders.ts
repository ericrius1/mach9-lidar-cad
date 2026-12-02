/**
 * GLSL ES 3.00 shaders for the Mach9 Browser LiDAR-to-CAD Engine:
 * 1. Point Cloud Pass (MRT: RGBA Color + Linear Log-Depth for EDL)
 *    - Supports Relative-to-Center (RTC) precision vs. simulated Naive Float32 UTM jitter
 *    - Supports 3D Clipping Box & Cross-Section Slicer directly on the GPU
 *    - Supports 5 color modes: True RGB, Elevation Turbo Ramp, Intensity, ASPRS Class, Plane Deviation Heatmap
 * 2. Eye-Dome Lighting (EDL) Fullscreen Pass (Potree-grade depth-discontinuity shading)
 * 3. Scissor-Clipped 32-Bit Unsigned Integer GPU Picking Pass (zero extra VRAM via gl_VertexID + uBaseId)
 * 4. CAD Vector Overlay Pass (Polylines, Construction Plane Grid, Clip Box, Octree Bounds, Dimensions)
 */

export const POINT_CLOUD_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec4 aColorClass; // rgb normalized 0..1, a = raw class / 255.0
layout(location = 2) in float aIntensity; // normalized 0..1

uniform mat4 uView;
uniform mat4 uProj;
uniform mat4 uVP;
uniform vec2 uViewport;
uniform float uPointSize;
uniform float uPixelRatio;
uniform int uIsOrtho;
uniform int uColorMode;       // 0=RGB, 1=Elevation, 2=Intensity, 3=Classification, 4=PlaneDeviation
uniform vec2 uElevRange;      // (minZ, maxZ)

// Large-coordinate precision demonstration (NAD83 UTM Zone 10N anchor)
uniform int uSimulateFloat32Jitter;
uniform vec3 uUtmOrigin;

// 3D Clip Box
uniform int uClipEnabled;
uniform int uClipInvert;
uniform vec3 uClipMin;
uniform vec3 uClipMax;

// Corridor Cross-Section Slice
uniform int uSliceEnabled;
uniform int uSliceAxis;       // 0=X, 1=Y
uniform float uSlicePos;
uniform float uSliceHalfThick;

// Active Construction Plane (for Plane Deviation Heatmap)
uniform int uHasPlane;
uniform vec3 uPlaneOrigin;
uniform vec3 uPlaneNormal;

// Class visibility bitmask (bits 0..15)
uniform int uClassMask;

out vec3 vColor;
out float vLinearDepth;
out float vDiscarded;

vec3 turboColormap(float t) {
  t = clamp(t, 0.0, 1.0);
  const vec4 r4 = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
  const vec4 g4 = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
  const vec4 b4 = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
  const vec2 r2 = vec2(-152.94239396, 59.28637943);
  const vec2 g2 = vec2(4.27729857, 2.82956604);
  const vec2 b2 = vec2(-89.90310912, 27.34824973);
  vec4 v4 = vec4(1.0, t, t * t, t * t * t);
  vec2 v2 = v4.zw * v4.z;
  return clamp(vec3(dot(v4, r4) + dot(v2, r2), dot(v4, g4) + dot(v2, g2), dot(v4, b4) + dot(v2, b2)), 0.0, 1.0);
}

vec3 classColor(int cls) {
  if (cls == 2)  return vec3(0.45, 0.52, 0.62); // Ground / Asphalt
  if (cls == 11) return vec3(0.22, 0.78, 0.96); // Curb & Sidewalk
  if (cls == 6)  return vec3(0.95, 0.54, 0.34); // Building Facade
  if (cls == 5)  return vec3(0.32, 0.80, 0.48); // High Vegetation
  if (cls == 14) return vec3(0.98, 0.82, 0.24); // Overhead Wire
  if (cls == 15) return vec3(0.76, 0.48, 0.98); // Utility Pole / Signal
  return vec3(0.86, 0.88, 0.92);                // Street Assets / Vehicles
}

void main() {
  int cls = int(floor(aColorClass.a * 255.0 + 0.5));
  int clsBit = 1 << clamp(cls, 0, 15);

  bool culled = ((uClassMask & clsBit) == 0);

  if (!culled && uClipEnabled == 1) {
    bool inside = all(greaterThanEqual(aPosition, uClipMin)) && all(lessThanEqual(aPosition, uClipMax));
    culled = (uClipInvert == 0) ? !inside : inside;
  }

  if (!culled && uSliceEnabled == 1) {
    float coord = (uSliceAxis == 0) ? aPosition.x : aPosition.y;
    if (abs(coord - uSlicePos) > uSliceHalfThick) culled = true;
  }

  if (culled) {
    vDiscarded = 1.0;
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    return;
  }

  vDiscarded = 0.0;

  // Large-coordinate precision demonstration:
  // Production RTC keeps positions in local Float32 meters around the Float64 UTM anchor.
  // Toggling uSimulateFloat32Jitter applies the exact IEEE-754 Float32 ULP quantization step
  // at SoMa NAD83 UTM coordinates (E=552,418 m -> ULP 0.0625 m, N=4,181,624 m -> ULP 0.25 m),
  // prevented from being algebraically folded away by GLSL drivers.
  vec3 pos = aPosition;
  if (uSimulateFloat32Jitter == 1) {
    vec3 ulp = exp2(floor(log2(max(abs(uUtmOrigin), vec3(1.0)))) - 23.0);
    pos = floor(pos / ulp + 0.5) * ulp;
  }

  vec4 viewPos = uView * vec4(pos, 1.0);
  gl_Position = uProj * viewPos;

  float depth = max(0.05, -viewPos.z);
  vLinearDepth = log2(depth + 1.0);

  // Adaptive screen-space point sizing (crisp up close, solid coverage at range)
  float atten = (uIsOrtho == 1) ? 1.0 : clamp(26.0 / depth, 0.55, 2.4);
  gl_PointSize = clamp(uPointSize * atten * uPixelRatio, 1.0, 16.0);

  if (uColorMode == 0) {
    vColor = aColorClass.rgb;
  } else if (uColorMode == 1) {
    float t = (aPosition.z - uElevRange.x) / max(0.01, uElevRange.y - uElevRange.x);
    vColor = turboColormap(t);
  } else if (uColorMode == 2) {
    float iv = pow(aIntensity, 0.85);
    vColor = mix(vec3(0.08, 0.14, 0.24), vec3(0.95, 0.98, 1.0), iv);
  } else if (uColorMode == 3) {
    vColor = classColor(cls);
  } else {
    // Mode 4: Construction Plane Signed Deviation Heatmap (+/- 60 mm engineering tolerance)
    if (uHasPlane == 1) {
      float signedDist = dot(aPosition - uPlaneOrigin, uPlaneNormal);
      float absDist = abs(signedDist);
      if (absDist < 0.015) {
        vColor = vec3(0.16, 0.92, 0.56); // Within +/-15 mm: green in-tolerance
      } else if (absDist < 0.06) {
        float t = (absDist - 0.015) / 0.045;
        vColor = signedDist > 0.0
          ? mix(vec3(0.96, 0.84, 0.20), vec3(0.98, 0.26, 0.22), t) // High (+)
          : mix(vec3(0.24, 0.78, 0.98), vec3(0.24, 0.36, 0.98), t); // Low (-)
      } else {
        // Beyond +/-60 mm: dim grayscale context so the plane band pops cleanly
        float lum = dot(aColorClass.rgb, vec3(0.299, 0.587, 0.114));
        vColor = vec3(lum * 0.42);
      }
    } else {
      vColor = aColorClass.rgb;
    }
  }
}
`;

export const POINT_CLOUD_FS = `#version 300 es
precision highp float;

in vec3 vColor;
in float vLinearDepth;
in float vDiscarded;

layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outDepth;

void main() {
  if (vDiscarded > 0.5) discard;
  // Crisp circular splat disc
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  // Subtle spherical shading on close splats
  float shade = 1.0 - 0.12 * r2;
  outColor = vec4(vColor * shade, 1.0);
  outDepth = vec4(vLinearDepth, 0.0, 0.0, 1.0);
}
`;

/** Fallback single-target fragment shader if float render targets are unavailable */
export const POINT_CLOUD_FS_SIMPLE = `#version 300 es
precision highp float;

in vec3 vColor;
in float vLinearDepth;
in float vDiscarded;

out vec4 outColor;

void main() {
  if (vDiscarded > 0.5) discard;
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  outColor = vec4(vColor * (1.0 - 0.12 * r2), 1.0);
}
`;

export const EDL_VS = `#version 300 es
precision highp float;

out vec2 vUv;
void main() {
  vec2 pos = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  vUv = pos;
  gl_Position = vec4(pos * 2.0 - 1.0, 0.0, 1.0);
}
`;

export const EDL_FS = `#version 300 es
precision highp float;

uniform sampler2D uColorTex;
uniform sampler2D uDepthTex;
uniform vec2 uTexelSize;
uniform float uEdlStrength;
uniform float uEdlRadius;
uniform int uEdlEnabled;

in vec2 vUv;
out vec4 outColor;

void main() {
  vec4 base = texture(uColorTex, vUv);
  float d = texture(uDepthTex, vUv).r;

  if (d <= 0.0001) {
    // Clean geospatial engineering dark gradient backdrop
    vec3 topBg = vec3(0.043, 0.062, 0.102);
    vec3 botBg = vec3(0.075, 0.102, 0.155);
    outColor = vec4(mix(botBg, topBg, vUv.y), 1.0);
    return;
  }

  if (uEdlEnabled == 0 || uEdlStrength <= 0.001) {
    outColor = vec4(base.rgb, 1.0);
    return;
  }

  // 8-tap Eye-Dome Lighting response in log-depth space
  float sum = 0.0;
  vec2 off = uTexelSize * uEdlRadius;
  const vec2 dirs[8] = vec2[8](
    vec2( 1.0,  0.0), vec2(-1.0,  0.0),
    vec2( 0.0,  1.0), vec2( 0.0, -1.0),
    vec2( 0.707,  0.707), vec2(-0.707,  0.707),
    vec2( 0.707, -0.707), vec2(-0.707, -0.707)
  );

  for (int i = 0; i < 8; i++) {
    float nd = texture(uDepthTex, vUv + dirs[i] * off).r;
    if (nd > 0.0001) {
      sum += max(0.0, d - nd);
    }
  }

  float response = sum / 8.0;
  float shade = exp(-response * 220.0 * uEdlStrength);
  // Keep shadowed crevices rich rather than crushed pure black
  shade = mix(0.24, 1.06, shade);
  outColor = vec4(clamp(base.rgb * shade, 0.0, 1.0), 1.0);
}
`;

/**
 * 32-Bit Unsigned Integer GPU Picking Pass:
 * Uses `uBasePointId + uint(gl_VertexID) + 1u` (0u = empty background), saving 40 MB VRAM on a 10M cloud!
 * Executes inside a tiny 17x17 scissor box around the cursor for sub-millisecond hover picking.
 */
export const PICK_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec4 aColorClass;

uniform mat4 uView;
uniform mat4 uProj;
uniform float uPointSize;
uniform float uPixelRatio;
uniform int uIsOrtho;
uniform uint uBasePointId;

uniform int uClipEnabled;
uniform int uClipInvert;
uniform vec3 uClipMin;
uniform vec3 uClipMax;

uniform int uSliceEnabled;
uniform int uSliceAxis;
uniform float uSlicePos;
uniform float uSliceHalfThick;

uniform int uClassMask;

flat out uint vPointId;

void main() {
  int cls = int(floor(aColorClass.a * 255.0 + 0.5));
  int clsBit = 1 << clamp(cls, 0, 15);
  bool culled = ((uClassMask & clsBit) == 0);

  if (!culled && uClipEnabled == 1) {
    bool inside = all(greaterThanEqual(aPosition, uClipMin)) && all(lessThanEqual(aPosition, uClipMax));
    culled = (uClipInvert == 0) ? !inside : inside;
  }
  if (!culled && uSliceEnabled == 1) {
    float coord = (uSliceAxis == 0) ? aPosition.x : aPosition.y;
    if (abs(coord - uSlicePos) > uSliceHalfThick) culled = true;
  }

  if (culled) {
    vPointId = 0u;
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    return;
  }

  vec4 viewPos = uView * vec4(aPosition, 1.0);
  gl_Position = uProj * viewPos;
  float depth = max(0.05, -viewPos.z);
  float atten = (uIsOrtho == 1) ? 1.0 : clamp(26.0 / depth, 0.7, 2.6);
  gl_PointSize = clamp((uPointSize + 1.5) * atten * uPixelRatio, 2.0, 18.0);
  vPointId = uBasePointId + uint(gl_VertexID) + 1u;
}
`;

export const PICK_FS = `#version 300 es
precision highp float;

flat in uint vPointId;
out uvec4 outPointId;

void main() {
  if (vPointId == 0u) discard;
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  if (dot(c, c) > 1.0) discard;
  outPointId = uvec4(vPointId, 0u, 0u, 1u);
}
`;

/** 3D CAD Vector Overlay Pass (lines + points for drafted polylines, dimensions, plane grid, clip box) */
export const OVERLAY_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec4 aColor;

uniform mat4 uVP;
uniform float uPointSize;

out vec4 vColor;

void main() {
  gl_Position = uVP * vec4(aPosition, 1.0);
  gl_PointSize = uPointSize;
  vColor = aColor;
}
`;

export const OVERLAY_FS = `#version 300 es
precision highp float;

in vec4 vColor;
out vec4 outColor;

void main() {
  outColor = vColor;
}
`;
