/**
 * Pure WebGPU 2.0B-Point Compute Rasterizer + Unified 2D Gaussian Surfel (EWA) + GPU CAD Query Engine
 *
 * Zero WebGL2 fallback, zero external engine dependencies — 100% raw WebGPU API + WGSL.
 * Phase 1 architecture:
 *   - Compact 12 B/pt (Phi + Plo + packed AN) & 8 B/pt (Phi + AN) SoA storage (25-50% less VRAM)
 *   - Hardware `enable subgroups;` warp coalescing (32->1 + pairwise 2->1 dedup before global atomics)
 *   - 2-level conservative MIN Hi-Z depth pyramid (4x4 -> 16x16) for occluded-batch rejection
 *   - 5 hardware-optimized profiles:
 *       Lite (10M · 115 MB) · Air M5 (50M · 572 MB) · M3 Max (150M · 1.68 GiB)
 *       PC Ultra (500M · 5.59 GiB) · PC Titan (2.0B · 14.9 GiB, 15 shards)
 */
import {
  type ConstructionPlane,
  type Vec3,
  extractFrustumPlanesWebGPU,
  mat4Invert,
  mat4LookAt,
  mat4Multiply,
  mat4OrthoWebGPU,
  mat4PerspectiveWebGPU,
  sub3,
  add3,
  scale3,
} from './math';
import type { CadCamera } from './camera';
import { type CadDocument, CAD_LAYER_COLORS } from './cadTools';
import {
  BATCH_SIZE,
  HARDWARE_PROFILES,
  type DetectedGpuInfo,
  type HardwareProfileId,
  detectHardwareProfile,
  probeVramAllocation,
} from './profiles';
import {
  CLASS_INDEX_TO_ASPRS,
  asprsToClassIndex,
  type ColorMode,
  type FrameTelemetry,
  type GpuPointSample,
  type PickHit,
  type RenderConfig,
} from './rendererTypes';
import {
  BATCH_HEADER_STRIDE_U32,
  type CompiledSceneBatches,
  compileSceneBatches,
} from './sceneSpec';
import {
  CAD_OVERLAY_WGSL,
  CULL_WGSL,
  GENERATE_WGSL,
  HIZ_WGSL,
  QUERY_WGSL,
  RASTER_ID_WGSL,
  RESOLVE_WGSL,
  SPLAT_BUILD_WGSL,
  SPLAT_RENDER_WGSL,
  SPLAT_RESOLVE_WGSL,
  makeRasterDepthWgsl,
} from './webgpuShaders';

const FRAME_UNIFORM_BYTES = 480; // 30 x vec4 (exact match to FrameUniforms WGSL struct)
const PIXEL_HIT_BYTES = 32;
const SURFEL_BYTES = 32;
const MAX_QUERY_OUT = 4096;
const QUERY_OUT_BYTES = 32;

const COLOR_MODE_MAP: Record<ColorMode, number> = {
  solarpunk: 0,
  rgb: 1,
  'plane-deviation': 2,
  elevation: 3,
  intensity: 4,
  classification: 5,
};

interface ShardGpuResources {
  shardIndex: number;
  firstBatch: number;
  batchCount: number;
  pointCount: number;
  phiBuf: GPUBuffer;
  ploBuf: GPUBuffer | null;
  anBuf: GPUBuffer;
  visListBuf: GPUBuffer;
  indirectArgsBuf: GPUBuffer;
  shardRangeUniform: GPUBuffer;
  cullBindGroup: GPUBindGroup | null;
  rasterDepthBindGroup: GPUBindGroup | null;
  rasterIdBindGroup: GPUBindGroup | null;
  splatBuildBindGroup: GPUBindGroup | null;
}

function hexToRgba(hex: string, a = 1): [number, number, number, number] {
  const clean = hex.replace('#', '');
  const n = parseInt(clean, 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, a];
}

function packAnCpu(
  r255: number,
  g255: number,
  b255: number,
  nx: number,
  ny: number,
  nz: number,
  matId: number,
  asprsCls: number,
): number {
  const r5 = Math.max(0, Math.min(31, Math.round((r255 / 255) * 31)));
  const g5 = Math.max(0, Math.min(31, Math.round((g255 / 255) * 31)));
  const b5 = Math.max(0, Math.min(31, Math.round((b255 / 255) * 31)));
  const l1 = Math.max(Math.abs(nx) + Math.abs(ny) + Math.abs(nz), 1e-6);
  let ox = nx / l1;
  let oy = ny / l1;
  if (nz / l1 < 0) {
    const tx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    const ty = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
    ox = tx;
    oy = ty;
  }
  const qx = Math.max(0, Math.min(31, Math.round((ox * 0.5 + 0.5) * 31)));
  const qy = Math.max(0, Math.min(31, Math.round((oy * 0.5 + 0.5) * 31)));
  const cls3 = asprsToClassIndex(asprsCls);
  return (
    (r5 |
      (g5 << 5) |
      (b5 << 10) |
      (qx << 15) |
      (qy << 20) |
      ((matId & 15) << 25) |
      ((cls3 & 7) << 29)) >>>
    0
  );
}

function decodeOctNormal10Cpu(an: number): Vec3 {
  const ox = (((an >>> 15) & 31) * (2 / 31)) - 1;
  const oy = (((an >>> 20) & 31) * (2 / 31)) - 1;
  let nx = ox;
  let ny = oy;
  const nz = 1 - Math.abs(ox) - Math.abs(oy);
  if (nz < 0) {
    nx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    ny = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
  }
  const nl = Math.hypot(nx, ny, nz) || 1;
  return [nx / nl, ny / nl, nz / nl];
}

function unpackAsprsCpu(an: number): number {
  return CLASS_INDEX_TO_ASPRS[(an >>> 29) & 7] ?? 1;
}

function unpackIntensityCpu(an: number, uplight: number): number {
  const r = (an & 31) / 31;
  const g = ((an >>> 5) & 31) / 31;
  const b = ((an >>> 10) & 31) / 31;
  const luma = 0.299 * r + 0.587 * g + 0.114 * b;
  return Math.round(Math.max(15, Math.min(255, (luma * 1.15 + ((uplight & 3) / 3) * 0.18) * 255)));
}

export class WebGpuUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'WebGpuUnavailableError';
  }
}

export class PureWebGpuRenderer {
  readonly canvas: HTMLCanvasElement;
  readonly adapter: GPUAdapter;
  readonly device: GPUDevice;
  readonly context: GPUCanvasContext;
  readonly format: GPUTextureFormat;
  readonly gpuInfo: DetectedGpuInfo;

  // Pipelines
  private genPipeline: GPUComputePipeline;
  private hizPipeline: GPUComputePipeline;
  private cullPipeline: GPUComputePipeline;
  private rasterDepthPipeline: GPUComputePipeline;
  private rasterIdPipeline: GPUComputePipeline;
  private resolvePipeline: GPURenderPipeline;
  private splatBuildPipeline: GPUComputePipeline;
  private splatRenderBgl: GPUBindGroupLayout;
  private splatDepthPipeline: GPURenderPipeline;
  private splatAccumPipeline: GPURenderPipeline;
  private splatResolvePipeline: GPURenderPipeline;
  private queryPipeline: GPUComputePipeline;
  private overlayPipeline: GPURenderPipeline;

  // Frame & shared GPU buffers
  private frameUniformBuf: GPUBuffer;
  private frameUniformCpu = new ArrayBuffer(FRAME_UNIFORM_BYTES);
  private frameF32 = new Float32Array(this.frameUniformCpu);
  private frameU32 = new Uint32Array(this.frameUniformCpu);

  private dummyPloBuf: GPUBuffer;
  private cullCountersBuf: GPUBuffer;
  private countersReadBuf: GPUBuffer;
  private countersPending = false;

  private hizParams0Buf: GPUBuffer;
  private hizParams1Buf: GPUBuffer;
  private hizL1Buf: GPUBuffer | null = null;
  private hizL2Buf: GPUBuffer | null = null;
  private hizL1W = 1;
  private hizL1H = 1;
  private hizL2W = 1;
  private hizL2H = 1;
  private hizDown0BG: GPUBindGroup | null = null;
  private hizDown1BG: GPUBindGroup | null = null;
  private prevVpRel = new Float32Array(16);
  private prevCamPos: Vec3 = [0, 0, 0];
  private hasPrevHiz = false;
  private prevSliceKey = '';

  private batchHeaderBuf: GPUBuffer | null = null;
  private primTableBuf: GPUBuffer | null = null;
  private shards: ShardGpuResources[] = [];
  private compiledScene: CompiledSceneBatches | null = null;

  // Screen-dependent buffers & textures
  private width = 1;
  private height = 1;
  private depthBuf: GPUBuffer | null = null;
  private winGbuf: GPUBuffer | null = null;
  private depthTex: GPUTexture | null = null;
  private splatAccumTex: GPUTexture | null = null;
  private resolveBindGroup: GPUBindGroup | null = null;
  private splatResolveBindGroup: GPUBindGroup | null = null;

  // 2D Gaussian Surfel buffers
  private surfelBuf: GPUBuffer | null = null;
  private surfelCapacity = 0;
  private splatIndirectBuf: GPUBuffer;
  private splatParamsBuf: GPUBuffer;
  private splatRenderBindGroup: GPUBindGroup | null = null;

  // GPU PointQuery buffers (Radius / Cross-Section Slab)
  private queryParamsBuf: GPUBuffer;
  private queryCandBuf: GPUBuffer;
  private queryOutBuf: GPUBuffer;
  private queryCountBuf: GPUBuffer;
  private queryReadBuf: GPUBuffer;
  private queryCountReadBuf: GPUBuffer;
  private queryBusy = false;

  // Picking staging buffer (9x9 pixel patch = 81 * 32B = 2,592 bytes)
  private pickReadBuf: GPUBuffer;
  private pickBusy = false;

  // CAD overlay dynamic vertex buffer
  private overlayVertBuf: GPUBuffer;
  private overlayCapFloats = 16384 * 7;
  private overlayBindGroup: GPUBindGroup;

  // Optional GPU hardware capabilities
  private hasTimestamps: boolean;
  private hasSubgroups: boolean;
  private tsQuerySet: GPUQuerySet | null = null;
  private tsResolveBuf: GPUBuffer | null = null;
  private tsReadBuf: GPUBuffer | null = null;
  private tsPending = false;

  // Live state & telemetry
  private activeProfileId: HardwareProfileId;
  private activeProfileLabel = '';
  private activeBytesPerPoint: 8 | 12 = 12;
  private totalPoints = 0;
  private totalBatches = 0;
  private vramMb = 0;
  private genMs = 0;
  private isGenerating = false;
  private genProgress = 0;
  private genEpoch = 0;
  private customCloudLabel: string | null = null;

  private lastFrameNow = performance.now();
  private smoothFps = 60;
  private smoothFrameMs = 16.6;
  private lastGpuPassMs = -1;
  private lastPickMs = 0;
  private lastVisibleBatches = 0;
  private lastHizCulledBatches = 0;
  private lastDrawnPoints = 0;
  private lastFarBatches = 0;
  private lastNearBatches = 0;
  private lastSurfelCount = 0;
  private frameCounter = 0;
  private startTime = performance.now();

  private constructor(
    canvas: HTMLCanvasElement,
    adapter: GPUAdapter,
    device: GPUDevice,
    gpuInfo: DetectedGpuInfo,
  ) {
    this.canvas = canvas;
    this.adapter = adapter;
    this.device = device;
    this.gpuInfo = gpuInfo;
    this.activeProfileId = gpuInfo.recommendedProfile;

    const ctx = canvas.getContext('webgpu');
    if (!ctx) throw new WebGpuUnavailableError('Failed to acquire WebGPU canvas context.');
    this.context = ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format: this.format, alphaMode: 'opaque' });

    this.hasTimestamps = device.features.has('timestamp-query');
    this.hasSubgroups = device.features.has('subgroups' as GPUFeatureName);
    if (this.hasTimestamps) {
      this.tsQuerySet = device.createQuerySet({ type: 'timestamp', count: 2 });
      this.tsResolveBuf = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.tsReadBuf = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    // Compile all WGSL modules & pipelines up front
    const genMod = device.createShaderModule({ label: 'generate', code: GENERATE_WGSL });
    const hizMod = device.createShaderModule({ label: 'hiz', code: HIZ_WGSL });
    const cullMod = device.createShaderModule({ label: 'cull', code: CULL_WGSL });
    const rdMod = device.createShaderModule({ label: 'rasterDepth', code: makeRasterDepthWgsl(this.hasSubgroups) });
    const riMod = device.createShaderModule({ label: 'rasterId', code: RASTER_ID_WGSL });
    const resMod = device.createShaderModule({ label: 'resolve', code: RESOLVE_WGSL });
    const sbMod = device.createShaderModule({ label: 'splatBuild', code: SPLAT_BUILD_WGSL });
    const srMod = device.createShaderModule({ label: 'splatRender', code: SPLAT_RENDER_WGSL });
    const sresMod = device.createShaderModule({ label: 'splatResolve', code: SPLAT_RESOLVE_WGSL });
    const qMod = device.createShaderModule({ label: 'query', code: QUERY_WGSL });
    const ovMod = device.createShaderModule({ label: 'overlay', code: CAD_OVERLAY_WGSL });

    this.genPipeline = device.createComputePipeline({
      label: 'gen.pipe',
      layout: 'auto',
      compute: { module: genMod, entryPoint: 'generateBatches' },
    });
    this.hizPipeline = device.createComputePipeline({
      label: 'hiz.pipe',
      layout: 'auto',
      compute: { module: hizMod, entryPoint: 'hizDownsample' },
    });
    this.cullPipeline = device.createComputePipeline({
      label: 'cull.pipe',
      layout: 'auto',
      compute: { module: cullMod, entryPoint: 'cullBatches' },
    });
    this.rasterDepthPipeline = device.createComputePipeline({
      label: 'rasterDepth.pipe',
      layout: 'auto',
      compute: { module: rdMod, entryPoint: 'rasterDepth' },
    });
    this.rasterIdPipeline = device.createComputePipeline({
      label: 'rasterId.pipe',
      layout: 'auto',
      compute: { module: riMod, entryPoint: 'rasterId' },
    });
    this.resolvePipeline = device.createRenderPipeline({
      label: 'resolve.pipe',
      layout: 'auto',
      vertex: { module: resMod, entryPoint: 'vsMain' },
      fragment: {
        module: resMod,
        entryPoint: 'fsMain',
        targets: [{ format: this.format }],
      },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'always',
      },
      primitive: { topology: 'triangle-list' },
    });

    this.splatBuildPipeline = device.createComputePipeline({
      label: 'splatBuild.pipe',
      layout: 'auto',
      compute: { module: sbMod, entryPoint: 'buildSurfels' },
    });
    this.splatRenderBgl = device.createBindGroupLayout({
      label: 'splatRender.bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });
    const splatRenderLayout = device.createPipelineLayout({
      label: 'splatRender.layout',
      bindGroupLayouts: [this.splatRenderBgl],
    });
    this.splatDepthPipeline = device.createRenderPipeline({
      label: 'splatDepth.pipe',
      layout: splatRenderLayout,
      vertex: { module: srMod, entryPoint: 'vsSplatDepth' },
      fragment: { module: srMod, entryPoint: 'fsSplatDepth', targets: [] },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    this.splatAccumPipeline = device.createRenderPipeline({
      label: 'splatAccum.pipe',
      layout: splatRenderLayout,
      vertex: { module: srMod, entryPoint: 'vsSplatAccum' },
      fragment: {
        module: srMod,
        entryPoint: 'fsSplatAccum',
        targets: [
          {
            format: 'rgba16float',
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
            },
          },
        ],
      },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: false,
        depthCompare: 'less-equal',
      },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    this.splatResolvePipeline = device.createRenderPipeline({
      label: 'splatResolve.pipe',
      layout: 'auto',
      vertex: { module: sresMod, entryPoint: 'vsMain' },
      fragment: {
        module: sresMod,
        entryPoint: 'fsMain',
        targets: [{ format: this.format }],
      },
      primitive: { topology: 'triangle-list' },
    });

    this.queryPipeline = device.createComputePipeline({
      label: 'query.pipe',
      layout: 'auto',
      compute: { module: qMod, entryPoint: 'queryPoints' },
    });

    this.overlayPipeline = device.createRenderPipeline({
      label: 'cadOverlay.pipe',
      layout: 'auto',
      vertex: {
        module: ovMod,
        entryPoint: 'vsOverlay',
        buffers: [
          {
            arrayStride: 7 * 4,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x4' },
            ],
          },
        ],
      },
      fragment: {
        module: ovMod,
        entryPoint: 'fsOverlay',
        targets: [
          {
            format: this.format,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: false,
        depthCompare: 'less-equal',
      },
      primitive: { topology: 'line-list' },
    });

    // Core shared buffers
    this.frameUniformBuf = device.createBuffer({
      label: 'frameUniforms',
      size: FRAME_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.dummyPloBuf = device.createBuffer({
      label: 'dummyPlo',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.cullCountersBuf = device.createBuffer({
      label: 'cullCounters',
      size: 32, // 5 atomic counters + 3 pad u32s
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.countersReadBuf = device.createBuffer({
      label: 'countersRead',
      size: 48, // 32B cull counters + 16B splat indirect
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.hizParams0Buf = device.createBuffer({
      label: 'hizParams0',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.hizParams1Buf = device.createBuffer({
      label: 'hizParams1',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.splatIndirectBuf = device.createBuffer({
      label: 'splatIndirect',
      size: 16, // DrawIndirectArgs: vertexCount(6), instanceCount(atomic), firstVertex(0), firstInstance(0)
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.splatParamsBuf = device.createBuffer({
      label: 'splatParams',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.queryParamsBuf = device.createBuffer({
      label: 'queryParams',
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.queryCandBuf = device.createBuffer({
      label: 'queryCand',
      size: 4096 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.queryOutBuf = device.createBuffer({
      label: 'queryOut',
      size: MAX_QUERY_OUT * QUERY_OUT_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.queryCountBuf = device.createBuffer({
      label: 'queryCount',
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.queryReadBuf = device.createBuffer({
      label: 'queryRead',
      size: MAX_QUERY_OUT * QUERY_OUT_BYTES,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    this.queryCountReadBuf = device.createBuffer({
      label: 'queryCountRead',
      size: 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    this.pickReadBuf = device.createBuffer({
      label: 'pickRead',
      size: 9 * 9 * PIXEL_HIT_BYTES,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    this.overlayVertBuf = device.createBuffer({
      label: 'cadOverlayVerts',
      size: this.overlayCapFloats * 4,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.overlayBindGroup = device.createBindGroup({
      layout: this.overlayPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.frameUniformBuf } }],
    });
  }

  static async create(canvas: HTMLCanvasElement): Promise<PureWebGpuRenderer> {
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      throw new WebGpuUnavailableError('WebGPU is not available in this browser. Open in Chrome 113+, Edge, or Safari 18+.');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new WebGpuUnavailableError('No high-performance WebGPU adapter found.');
    }
    const gpuInfo = detectHardwareProfile(adapter);
    const requiredFeatures: GPUFeatureName[] = [];
    if (adapter.features.has('timestamp-query')) {
      requiredFeatures.push('timestamp-query');
    }
    if (adapter.features.has('subgroups' as GPUFeatureName)) {
      requiredFeatures.push('subgroups' as GPUFeatureName);
    }
    const requiredLimits: Record<string, number> = {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxComputeWorkgroupsPerDimension: adapter.limits.maxComputeWorkgroupsPerDimension,
      maxStorageBuffersPerShaderStage: Math.max(8, adapter.limits.maxStorageBuffersPerShaderStage),
    };
    const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
    return new PureWebGpuRenderer(canvas, adapter, device, gpuInfo);
  }

  getProfileId(): HardwareProfileId {
    return this.activeProfileId;
  }

  getSceneBounds(): { min: Vec3; max: Vec3 } {
    return this.compiledScene?.sceneBounds ?? { min: [-96, -54, 0], max: [96, 86, 51] };
  }

  /**
   * Materializes the Solarpunk Marina Viaduct & Botanical Rotunda Plaza at the chosen hardware profile
   * (10M / 50M / 150M / 500M @ 12 B/pt, or 2.0B Titan @ 8 B/pt in sharded VRAM!).
   */
  async loadProfile(
    profileId: HardwareProfileId,
    onProgress?: (fraction: number, statusText: string) => void,
  ): Promise<{ totalPoints: number; genMs: number; vramMb: number; shardCount: number; actualProfileId: HardwareProfileId }> {
    const epoch = ++this.genEpoch;
    this.isGenerating = true;
    this.genProgress = 0.02;
    this.customCloudLabel = null;
    this.hasPrevHiz = false;

    const prof = HARDWARE_PROFILES[profileId];
    const bpp = prof.bytesPerPoint;
    const hasPlo = bpp === 12;
    const maxStreamBytes = Math.min(
      this.device.limits.maxStorageBufferBindingSize,
      this.device.limits.maxBufferSize,
      512 * 1024 * 1024, // 512 MiB per stream => 134.2M pts/shard (16,384 batches/shard < 65,535 dispatch limit!)
    );
    const maxPointsPerShard = Math.max(BATCH_SIZE, Math.floor(maxStreamBytes / 4 / BATCH_SIZE) * BATCH_SIZE);

    // Free existing shards BEFORE probing / allocating so we never double-count peak VRAM!
    this.destroyShards();
    await this.device.queue.onSubmittedWorkDone();

    // OOM-safe probe for large allocations (>= 1.5 GB) so lower GPUs gracefully step down
    let targetPts = prof.targetPoints;
    const neededBytes = targetPts * bpp;
    if (neededBytes > 1.5 * 1024 * 1024 * 1024) {
      onProgress?.(0.05, `Probing ${(neededBytes / (1024 ** 3)).toFixed(1)} GiB VRAM for ${prof.shortLabel}...`);
      const fits = await probeVramAllocation(this.device, neededBytes, Math.min(maxStreamBytes, 512 * 1024 * 1024));
      await this.device.queue.onSubmittedWorkDone();
      if (!fits) {
        targetPts = prof.fallbackPoints;
        const fitsFallback = await probeVramAllocation(
          this.device,
          targetPts * bpp,
          Math.min(maxStreamBytes, 256 * 1024 * 1024),
        );
        await this.device.queue.onSubmittedWorkDone();
        if (!fitsFallback) {
          targetPts = Math.min(targetPts, 50_000_000);
        }
      }
    }

    if (epoch !== this.genEpoch) {
      return { totalPoints: this.totalPoints, genMs: 0, vramMb: this.vramMb, shardCount: this.shards.length, actualProfileId: this.activeProfileId };
    }

    const t0 = performance.now();
    const compiled = compileSceneBatches(targetPts, maxPointsPerShard);
    this.compiledScene = compiled;
    this.activeProfileId = profileId;
    this.activeBytesPerPoint = bpp;
    this.activeProfileLabel = targetPts === prof.targetPoints
      ? prof.shortLabel
      : `${prof.shortLabel.split(' ')[0]} ${compiled.totalPoints >= 1e9 ? `${(compiled.totalPoints / 1e9).toFixed(1)}B` : `${(compiled.totalPoints / 1e6).toFixed(0)}M`}`;

    // Upload batch headers (48B/batch) & primitive catalog (64B/prim)
    this.batchHeaderBuf?.destroy();
    this.primTableBuf?.destroy();
    this.batchHeaderBuf = this.device.createBuffer({
      label: 'batchHeaders',
      size: compiled.batchHeaderBuffer.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.batchHeaderBuf, 0, compiled.batchHeaderBuffer);

    this.primTableBuf = this.device.createBuffer({
      label: 'primTable',
      size: compiled.primTableBuffer.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.primTableBuf, 0, compiled.primTableBuffer);

    // Ensure surfel buffer fits active profile's surfel budget
    this.ensureSurfelBuffer(prof.maxSurfels);

    // Allocate sharded 8 B/pt (Phi+AN) or 12 B/pt (Phi+Plo+AN) SoA buffers & run one-time GPU generator!
    const genParamsBuf = this.device.createBuffer({
      label: 'genParams',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const newShards: ShardGpuResources[] = [];
    let generatedBatches = 0;
    const CHUNK_BATCHES = targetPts >= 500_000_000 ? 8192 : 2048;

    for (const range of compiled.shardBatchRanges) {
      if (epoch !== this.genEpoch) break;

      const streamBytes = range.pointCount * 4;
      const phiBuf = this.device.createBuffer({
        label: `shard${range.shardIndex}.phi`,
        size: streamBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const ploBuf = hasPlo
        ? this.device.createBuffer({
            label: `shard${range.shardIndex}.plo`,
            size: streamBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          })
        : null;
      const anBuf = this.device.createBuffer({
        label: `shard${range.shardIndex}.an`,
        size: streamBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      const visListBuf = this.device.createBuffer({
        label: `shard${range.shardIndex}.visList`,
        size: Math.max(64, range.batchCount * 16),
        usage: GPUBufferUsage.STORAGE,
      });
      const indirectArgsBuf = this.device.createBuffer({
        label: `shard${range.shardIndex}.indirect`,
        size: 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
      });
      const shardRangeUniform = this.device.createBuffer({
        label: `shard${range.shardIndex}.range`,
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(
        shardRangeUniform,
        0,
        new Uint32Array([range.firstBatch, range.batchCount, range.shardIndex, 0]),
      );

      const genBindGroup = this.device.createBindGroup({
        layout: this.genPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: genParamsBuf } },
          { binding: 1, resource: { buffer: this.batchHeaderBuf } },
          { binding: 2, resource: { buffer: this.primTableBuf } },
          { binding: 3, resource: { buffer: phiBuf } },
          { binding: 4, resource: { buffer: ploBuf ?? this.dummyPloBuf } },
          { binding: 5, resource: { buffer: anBuf } },
        ],
      });

      // Materialize points in chunks so progress updates smoothly!
      for (let off = 0; off < range.batchCount; off += CHUNK_BATCHES) {
        if (epoch !== this.genEpoch) break;
        const chunkN = Math.min(CHUNK_BATCHES, range.batchCount - off);
        this.device.queue.writeBuffer(
          genParamsBuf,
          0,
          new Uint32Array([range.firstBatch + off, chunkN, hasPlo ? 1 : 0, 0]),
        );
        const enc = this.device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(this.genPipeline);
        pass.setBindGroup(0, genBindGroup);
        pass.dispatchWorkgroups(chunkN);
        pass.end();
        this.device.queue.submit([enc.finish()]);
        await this.device.queue.onSubmittedWorkDone();

        generatedBatches += chunkN;
        this.genProgress = Math.min(0.99, generatedBatches / compiled.batchCount);
        const genM = (generatedBatches * BATCH_SIZE) / 1e6;
        const totStr = compiled.totalPoints >= 1e9 ? `${(compiled.totalPoints / 1e9).toFixed(1)}B` : `${(compiled.totalPoints / 1e6).toFixed(0)}M`;
        onProgress?.(
          this.genProgress,
          `Materializing ${genM >= 1000 ? `${(genM / 1000).toFixed(2)}B` : `${genM.toFixed(0)}M`} / ${totStr} points (${bpp} B/pt)...`,
        );
      }

      newShards.push({
        shardIndex: range.shardIndex,
        firstBatch: range.firstBatch,
        batchCount: range.batchCount,
        pointCount: range.pointCount,
        phiBuf,
        ploBuf,
        anBuf,
        visListBuf,
        indirectArgsBuf,
        shardRangeUniform,
        cullBindGroup: null,
        rasterDepthBindGroup: null,
        rasterIdBindGroup: null,
        splatBuildBindGroup: null,
      });
    }

    genParamsBuf.destroy();

    if (epoch !== this.genEpoch) {
      for (const s of newShards) {
        s.phiBuf.destroy(); s.ploBuf?.destroy(); s.anBuf.destroy();
        s.visListBuf.destroy(); s.indirectArgsBuf.destroy(); s.shardRangeUniform.destroy();
      }
      return { totalPoints: this.totalPoints, genMs: 0, vramMb: this.vramMb, shardCount: this.shards.length, actualProfileId: this.activeProfileId };
    }

    this.shards = newShards;
    this.totalPoints = compiled.totalPoints;
    this.totalBatches = compiled.batchCount;
    this.vramMb = (compiled.totalPoints * bpp + compiled.batchHeaderBuffer.byteLength) / (1024 * 1024);
    this.genMs = performance.now() - t0;
    this.isGenerating = false;
    this.genProgress = 1;
    this.ensureScreenResources();
    this.rebuildScreenDependentBindGroups();
    const readyStr = this.totalPoints >= 1e9 ? `${(this.totalPoints / 1e9).toFixed(2)}B` : `${(this.totalPoints / 1e6).toFixed(1)}M`;
    onProgress?.(1, `${readyStr} points ready in ${this.genMs.toFixed(0)} ms`);

    return {
      totalPoints: this.totalPoints,
      genMs: this.genMs,
      vramMb: this.vramMb,
      shardCount: this.shards.length,
      actualProfileId: this.activeProfileId,
    };
  }

  /**
   * Imports a real user-dropped `.las` / `.ply` / `.xyz` point cloud directly into the exact same
   * sharded 12 B/pt SoA batch storage format so every Pure WebGPU shader, EDL, 2DGS Surfel mode,
   * and GPU CAD tool works seamlessly on external real LiDAR scans!
   */
  async uploadExternalPointCloud(
    positions: Float32Array,
    rgba: Uint8Array,
    intensity: Uint8Array,
    label: string,
  ): Promise<{ totalPoints: number; vramMb: number }> {
    const n = Math.floor(positions.length / 3);
    if (n <= 0) return { totalPoints: 0, vramMb: 0 };

    ++this.genEpoch;
    this.isGenerating = true;
    this.hasPrevHiz = false;
    this.destroyShards();
    await this.device.queue.onSubmittedWorkDone();

    const batchCount = Math.ceil(n / BATCH_SIZE);
    const batchHeaderBuffer = new ArrayBuffer(batchCount * BATCH_HEADER_STRIDE_U32 * 4);
    const bhF32 = new Float32Array(batchHeaderBuffer);
    const bhU32 = new Uint32Array(batchHeaderBuffer);

    const cpuOrigins = new Float64Array(batchCount * 3);
    const cpuExtents = new Float64Array(batchCount * 3);
    const cpuShardIdx = new Uint16Array(batchCount);
    const cpuStartInShard = new Uint32Array(batchCount);
    const cpuCounts = new Uint16Array(batchCount);

    const phiArr = new Uint32Array(n);
    const ploArr = new Uint32Array(n);
    const anArr = new Uint32Array(n);

    const sceneMin: Vec3 = [Infinity, Infinity, Infinity];
    const sceneMax: Vec3 = [-Infinity, -Infinity, -Infinity];

    for (let b = 0; b < batchCount; b++) {
      const start = b * BATCH_SIZE;
      const cnt = Math.min(BATCH_SIZE, n - start);
      let minX = Infinity, minY = Infinity, minZ = Infinity;
      let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
      for (let i = 0; i < cnt; i++) {
        const p = (start + i) * 3;
        const x = positions[p], y = positions[p + 1], z = positions[p + 2];
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
      }
      if (minX < sceneMin[0]) sceneMin[0] = minX; if (maxX > sceneMax[0]) sceneMax[0] = maxX;
      if (minY < sceneMin[1]) sceneMin[1] = minY; if (maxY > sceneMax[1]) sceneMax[1] = maxY;
      if (minZ < sceneMin[2]) sceneMin[2] = minZ; if (maxZ > sceneMax[2]) sceneMax[2] = maxZ;

      const ex = Math.max(0.05, maxX - minX);
      const ey = Math.max(0.05, maxY - minY);
      const ez = Math.max(0.05, maxZ - minZ);
      const spacing = Math.sqrt(Math.max(0.5, ex * ey + ey * ez + ez * ex) / Math.max(1, cnt));

      const off = b * BATCH_HEADER_STRIDE_U32;
      bhF32[off + 0] = minX; bhF32[off + 1] = minY; bhF32[off + 2] = minZ; bhU32[off + 3] = start;
      bhF32[off + 4] = ex;   bhF32[off + 5] = ey;   bhF32[off + 6] = ez;   bhU32[off + 7] = cnt;
      bhF32[off + 8] = spacing; bhU32[off + 9] = 0; bhU32[off + 10] = 0; bhU32[off + 11] = 0;

      cpuOrigins[b * 3] = minX; cpuOrigins[b * 3 + 1] = minY; cpuOrigins[b * 3 + 2] = minZ;
      cpuExtents[b * 3] = ex;   cpuExtents[b * 3 + 1] = ey;   cpuExtents[b * 3 + 2] = ez;
      cpuShardIdx[b] = 0; cpuStartInShard[b] = start; cpuCounts[b] = cnt;

      for (let i = 0; i < cnt; i++) {
        const idx = start + i;
        const p = idx * 3;
        const qx = Math.min(1048575, Math.max(0, Math.round(((positions[p] - minX) / ex) * 1048575)));
        const qy = Math.min(1048575, Math.max(0, Math.round(((positions[p + 1] - minY) / ey) * 1048575)));
        const qz = Math.min(1048575, Math.max(0, Math.round(((positions[p + 2] - minZ) / ez) * 1048575)));
        const uplight = Math.min(3, Math.floor(((intensity[idx] ?? 180) / 255) * 3.99));
        phiArr[idx] = (((qx >> 10) & 1023) | (((qy >> 10) & 1023) << 10) | (((qz >> 10) & 1023) << 20) | (uplight << 30)) >>> 0;
        ploArr[idx] = ((qx & 1023) | ((qy & 1023) << 10) | ((qz & 1023) << 20)) >>> 0;
        const c4 = idx * 4;
        anArr[idx] = packAnCpu(rgba[c4], rgba[c4 + 1], rgba[c4 + 2], 0, 0, 1, 2, rgba[c4 + 3] || 1);
      }
    }

    this.compiledScene = {
      primitives: [],
      batchCount,
      totalPoints: n,
      batchHeaderBuffer,
      primTableBuffer: new ArrayBuffer(64),
      cpuOrigins,
      cpuExtents,
      cpuShardIdx,
      cpuStartInShard,
      cpuCounts,
      shardBatchRanges: [{ shardIndex: 0, firstBatch: 0, batchCount, pointCount: n }],
      sceneBounds: { min: sceneMin, max: sceneMax },
    };

    this.batchHeaderBuf?.destroy();
    this.batchHeaderBuf = this.device.createBuffer({
      label: 'ext.batchHeaders',
      size: batchHeaderBuffer.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.batchHeaderBuf, 0, batchHeaderBuffer);

    const bytes = Math.max(16, n * 4);
    const phiBuf = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const ploBuf = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const anBuf = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(phiBuf, 0, phiArr);
    this.device.queue.writeBuffer(ploBuf, 0, ploArr);
    this.device.queue.writeBuffer(anBuf, 0, anArr);

    const visListBuf = this.device.createBuffer({ size: Math.max(64, batchCount * 16), usage: GPUBufferUsage.STORAGE });
    const indirectArgsBuf = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });
    const shardRangeUniform = this.device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(shardRangeUniform, 0, new Uint32Array([0, batchCount, 0, 0]));

    this.ensureSurfelBuffer(Math.min(n, HARDWARE_PROFILES[this.activeProfileId].maxSurfels));
    this.shards = [{
      shardIndex: 0,
      firstBatch: 0,
      batchCount,
      pointCount: n,
      phiBuf, ploBuf, anBuf,
      visListBuf, indirectArgsBuf, shardRangeUniform,
      cullBindGroup: null,
      rasterDepthBindGroup: null,
      rasterIdBindGroup: null,
      splatBuildBindGroup: null,
    }];
    this.activeBytesPerPoint = 12;
    this.totalPoints = n;
    this.totalBatches = batchCount;
    this.vramMb = (n * 12) / (1024 * 1024);
    this.customCloudLabel = label;
    this.isGenerating = false;
    this.genProgress = 1;
    this.ensureScreenResources();
    this.rebuildScreenDependentBindGroups();

    return { totalPoints: n, vramMb: this.vramMb };
  }

  private destroyShards(): void {
    for (const s of this.shards) {
      s.phiBuf.destroy();
      s.ploBuf?.destroy();
      s.anBuf.destroy();
      s.visListBuf.destroy();
      s.indirectArgsBuf.destroy();
      s.shardRangeUniform.destroy();
    }
    this.shards = [];
  }

  private ensureSurfelBuffer(capacity: number): void {
    if (this.surfelBuf && this.surfelCapacity >= capacity) return;
    this.surfelBuf?.destroy();
    this.surfelCapacity = capacity;
    this.surfelBuf = this.device.createBuffer({
      label: 'surfels',
      size: capacity * SURFEL_BYTES,
      usage: GPUBufferUsage.STORAGE,
    });
    this.splatRenderBindGroup = this.device.createBindGroup({
      layout: this.splatRenderBgl,
      entries: [
        { binding: 0, resource: { buffer: this.frameUniformBuf } },
        { binding: 1, resource: { buffer: this.surfelBuf } },
      ],
    });
  }

  private ensureScreenResources(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.floor((this.canvas.clientWidth || 1280) * dpr));
    const h = Math.max(2, Math.floor((this.canvas.clientHeight || 720) * dpr));
    if (w === this.width && h === this.height && this.depthBuf && this.winGbuf && this.depthTex && this.hizL1Buf && this.hizL2Buf) {
      return;
    }
    this.width = w;
    this.height = h;
    this.canvas.width = w;
    this.canvas.height = h;
    this.hasPrevHiz = false;

    this.depthBuf?.destroy();
    this.winGbuf?.destroy();
    this.depthTex?.destroy();
    this.splatAccumTex?.destroy();
    this.hizL1Buf?.destroy();
    this.hizL2Buf?.destroy();

    const pixCount = w * h;
    this.depthBuf = this.device.createBuffer({
      label: 'visDepthBuf',
      size: pixCount * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.winGbuf = this.device.createBuffer({
      label: 'winGbuf',
      size: pixCount * PIXEL_HIT_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.hizL1W = Math.max(1, Math.ceil(w / 4));
    this.hizL1H = Math.max(1, Math.ceil(h / 4));
    this.hizL2W = Math.max(1, Math.ceil(this.hizL1W / 4));
    this.hizL2H = Math.max(1, Math.ceil(this.hizL1H / 4));
    this.hizL1Buf = this.device.createBuffer({
      label: 'hizL1',
      size: Math.max(16, this.hizL1W * this.hizL1H * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.hizL2Buf = this.device.createBuffer({
      label: 'hizL2',
      size: Math.max(16, this.hizL2W * this.hizL2H * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.hizParams0Buf, 0, new Uint32Array([w, h, this.hizL1W, this.hizL1H]));
    this.device.queue.writeBuffer(this.hizParams1Buf, 0, new Uint32Array([this.hizL1W, this.hizL1H, this.hizL2W, this.hizL2H]));

    this.hizDown0BG = this.device.createBindGroup({
      layout: this.hizPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.hizParams0Buf } },
        { binding: 1, resource: { buffer: this.depthBuf } },
        { binding: 2, resource: { buffer: this.hizL1Buf } },
      ],
    });
    this.hizDown1BG = this.device.createBindGroup({
      layout: this.hizPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.hizParams1Buf } },
        { binding: 1, resource: { buffer: this.hizL1Buf } },
        { binding: 2, resource: { buffer: this.hizL2Buf } },
      ],
    });

    this.depthTex = this.device.createTexture({
      label: 'depthTex',
      size: [w, h],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.splatAccumTex = this.device.createTexture({
      label: 'splatAccumTex',
      size: [w, h],
      format: 'rgba16float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });

    this.resolveBindGroup = this.device.createBindGroup({
      layout: this.resolvePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.frameUniformBuf } },
        { binding: 1, resource: { buffer: this.winGbuf } },
      ],
    });

    this.splatResolveBindGroup = this.device.createBindGroup({
      layout: this.splatResolvePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.frameUniformBuf } },
        { binding: 1, resource: this.splatAccumTex.createView() },
        { binding: 2, resource: this.depthTex.createView() },
      ],
    });

    this.rebuildScreenDependentBindGroups();
  }

  private rebuildScreenDependentBindGroups(): void {
    if (!this.depthBuf || !this.winGbuf || !this.batchHeaderBuf || !this.surfelBuf || !this.hizL1Buf || !this.hizL2Buf) return;
    for (const s of this.shards) {
      const plo = s.ploBuf ?? this.dummyPloBuf;
      s.cullBindGroup = this.device.createBindGroup({
        layout: this.cullPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.frameUniformBuf } },
          { binding: 1, resource: { buffer: s.shardRangeUniform } },
          { binding: 2, resource: { buffer: this.batchHeaderBuf } },
          { binding: 3, resource: { buffer: this.hizL1Buf } },
          { binding: 4, resource: { buffer: this.hizL2Buf } },
          { binding: 5, resource: { buffer: s.visListBuf } },
          { binding: 6, resource: { buffer: s.indirectArgsBuf } },
          { binding: 7, resource: { buffer: this.cullCountersBuf } },
        ],
      });
      s.rasterDepthBindGroup = this.device.createBindGroup({
        layout: this.rasterDepthPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.frameUniformBuf } },
          { binding: 1, resource: { buffer: this.batchHeaderBuf } },
          { binding: 2, resource: { buffer: s.visListBuf } },
          { binding: 3, resource: { buffer: s.phiBuf } },
          { binding: 4, resource: { buffer: plo } },
          { binding: 5, resource: { buffer: this.depthBuf } },
        ],
      });
      s.rasterIdBindGroup = this.device.createBindGroup({
        layout: this.rasterIdPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.frameUniformBuf } },
          { binding: 1, resource: { buffer: this.batchHeaderBuf } },
          { binding: 2, resource: { buffer: s.visListBuf } },
          { binding: 3, resource: { buffer: s.phiBuf } },
          { binding: 4, resource: { buffer: plo } },
          { binding: 5, resource: { buffer: s.anBuf } },
          { binding: 6, resource: { buffer: this.depthBuf } },
          { binding: 7, resource: { buffer: this.winGbuf } },
        ],
      });
      s.splatBuildBindGroup = this.device.createBindGroup({
        layout: this.splatBuildPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.frameUniformBuf } },
          { binding: 1, resource: { buffer: this.splatParamsBuf } },
          { binding: 2, resource: { buffer: this.batchHeaderBuf } },
          { binding: 3, resource: { buffer: s.visListBuf } },
          { binding: 4, resource: { buffer: s.phiBuf } },
          { binding: 5, resource: { buffer: plo } },
          { binding: 6, resource: { buffer: s.anBuf } },
          { binding: 7, resource: { buffer: this.surfelBuf } },
          { binding: 8, resource: { buffer: this.splatIndirectBuf } },
        ],
      });
    }
  }

  private buildOverlayGeometry(
    doc: CadDocument,
    activeDraftPoints: Vec3[],
    hoverSnapPos: Vec3 | null,
    activePlane: ConstructionPlane | null,
    config: RenderConfig,
  ): number {
    const verts: number[] = [];
    const pushSeg = (a: Vec3, b: Vec3, col: [number, number, number, number]) => {
      verts.push(a[0], a[1], a[2], col[0], col[1], col[2], col[3]);
      verts.push(b[0], b[1], b[2], col[0], col[1], col[2], col[3]);
    };

    // Drafted 3D CAD polylines
    for (const poly of doc.polylines) {
      const col = hexToRgba(CAD_LAYER_COLORS[poly.layer] ?? '#38bdf8', 0.96);
      for (let i = 0; i + 1 < poly.points.length; i++) {
        pushSeg(poly.points[i], poly.points[i + 1], col);
      }
      if (poly.closed && poly.points.length > 2) {
        pushSeg(poly.points[poly.points.length - 1], poly.points[0], col);
      }
    }

    // In-progress draft rubberband
    if (activeDraftPoints.length > 0) {
      const col: [number, number, number, number] = [0.22, 0.96, 0.88, 1.0];
      for (let i = 0; i + 1 < activeDraftPoints.length; i++) {
        pushSeg(activeDraftPoints[i], activeDraftPoints[i + 1], col);
      }
      if (hoverSnapPos) {
        pushSeg(activeDraftPoints[activeDraftPoints.length - 1], hoverSnapPos, [0.98, 0.85, 0.35, 0.92]);
      }
    }

    // 3D Distance measurements
    for (const d of doc.distances) {
      pushSeg(d.a, d.b, [0.98, 0.84, 0.24, 1.0]);
      // Vertical + horizontal rise/run guide
      const elbow: Vec3 = [d.b[0], d.b[1], d.a[2]];
      pushSeg(d.a, elbow, [0.98, 0.84, 0.24, 0.38]);
      pushSeg(elbow, d.b, [0.25, 0.92, 0.98, 0.65]);
    }

    // Vertical Clearances (overhead wires / bridge portals)
    for (const c of doc.clearances) {
      const col: [number, number, number, number] = c.status === 'PASS'
        ? [0.22, 0.94, 0.58, 1.0]
        : [0.98, 0.32, 0.32, 1.0];
      pushSeg(c.groundPoint, c.topPoint, col);
      const r = 0.38;
      pushSeg([c.topPoint[0] - r, c.topPoint[1], c.topPoint[2]], [c.topPoint[0] + r, c.topPoint[1], c.topPoint[2]], col);
      pushSeg([c.groundPoint[0] - r, c.groundPoint[1], c.groundPoint[2]], [c.groundPoint[0] + r, c.groundPoint[1], c.groundPoint[2]], col);
    }

    // Active RANSAC Construction Plane translucent wireframe grid
    if (activePlane) {
      const ext = Math.min(18, Math.max(6, activePlane.extent));
      const steps = 8;
      const gridCol: [number, number, number, number] = [0.18, 0.92, 0.72, 0.58];
      for (let i = -steps; i <= steps; i++) {
        const s = (i / steps) * ext;
        const uOff = scale3(activePlane.u, s);
        const vMax = scale3(activePlane.v, ext);
        pushSeg(sub3(add3(activePlane.origin, uOff), vMax), add3(add3(activePlane.origin, uOff), vMax), gridCol);

        const vOff = scale3(activePlane.v, s);
        const uMax = scale3(activePlane.u, ext);
        pushSeg(sub3(add3(activePlane.origin, vOff), uMax), add3(add3(activePlane.origin, vOff), uMax), gridCol);
      }
      // Surface normal arrow
      pushSeg(activePlane.origin, add3(activePlane.origin, scale3(activePlane.normal, 2.5)), [0.98, 0.94, 0.45, 0.95]);
    }

    // Cross-section slice boundary frame
    if (config.sliceEnabled) {
      const b = this.getSceneBounds();
      const sCol: [number, number, number, number] = [0.22, 0.88, 0.98, 0.55];
      for (const sgn of [-1, 1]) {
        const coord = config.slicePos + sgn * config.sliceHalfThick;
        if (config.sliceAxis === 'x') {
          pushSeg([coord, b.min[1], 0], [coord, b.max[1], 0], sCol);
          pushSeg([coord, b.min[1], 46], [coord, b.max[1], 46], sCol);
          pushSeg([coord, b.min[1], 0], [coord, b.min[1], 46], sCol);
          pushSeg([coord, b.max[1], 0], [coord, b.max[1], 46], sCol);
        } else {
          pushSeg([b.min[0], coord, 0], [b.max[0], coord, 0], sCol);
          pushSeg([b.min[0], coord, 46], [b.max[0], coord, 46], sCol);
          pushSeg([b.min[0], coord, 0], [b.min[0], coord, 46], sCol);
          pushSeg([b.max[0], coord, 0], [b.max[0], coord, 46], sCol);
        }
      }
    }

    // Hover PCA Snap 3D Reticle
    if (hoverSnapPos) {
      const r = 0.45;
      const c: [number, number, number, number] = [0.24, 0.98, 0.92, 1.0];
      pushSeg([hoverSnapPos[0] - r, hoverSnapPos[1], hoverSnapPos[2]], [hoverSnapPos[0] + r, hoverSnapPos[1], hoverSnapPos[2]], c);
      pushSeg([hoverSnapPos[0], hoverSnapPos[1] - r, hoverSnapPos[2]], [hoverSnapPos[0], hoverSnapPos[1] + r, hoverSnapPos[2]], c);
      pushSeg([hoverSnapPos[0], hoverSnapPos[1], hoverSnapPos[2] - r], [hoverSnapPos[0], hoverSnapPos[1], hoverSnapPos[2] + r], c);
    }

    const numVerts = Math.floor(verts.length / 7);
    if (numVerts === 0) return 0;
    if (verts.length > this.overlayCapFloats) {
      this.overlayVertBuf.destroy();
      this.overlayCapFloats = Math.ceil(verts.length * 1.5);
      this.overlayVertBuf = this.device.createBuffer({
        size: this.overlayCapFloats * 4,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
    }
    this.device.queue.writeBuffer(this.overlayVertBuf, 0, new Float32Array(verts));
    return numVerts;
  }

  render(
    camera: CadCamera,
    config: RenderConfig,
    doc: CadDocument,
    activeDraftPoints: Vec3[],
    hoverSnapPos: Vec3 | null,
    activePlane: ConstructionPlane | null,
  ): FrameTelemetry {
    const now = performance.now();
    const dtMs = Math.max(1, Math.min(250, now - this.lastFrameNow));
    this.lastFrameNow = now;
    this.smoothFrameMs = this.smoothFrameMs * 0.9 + dtMs * 0.1;
    this.smoothFps = 1000 / Math.max(1, this.smoothFrameMs);

    this.ensureScreenResources();

    const eye = camera.getEyePosition();
    const aspect = this.width / Math.max(1, this.height);
    const worldUp: Vec3 = Math.abs(camera.pitch) > Math.PI * 0.485
      ? [-Math.cos(camera.yaw), -Math.sin(camera.yaw), 0]
      : [0, 0, 1];

    // Camera-relative Float64 -> Float32 view matrix (eye sits at origin!) for sub-mm RTC stability
    const relTarget = sub3(camera.target, eye);
    const viewRel = mat4LookAt([0, 0, 0], relTarget, worldUp);
    const proj = camera.projection === 'orthographic'
      ? mat4OrthoWebGPU(
          -Math.tan(camera.fovRad * 0.5) * camera.distance * aspect,
          Math.tan(camera.fovRad * 0.5) * camera.distance * aspect,
          -Math.tan(camera.fovRad * 0.5) * camera.distance,
          Math.tan(camera.fovRad * 0.5) * camera.distance,
          -camera.far * 0.5,
          camera.far,
        )
      : mat4PerspectiveWebGPU(camera.fovRad, aspect, camera.near, camera.far);
    const vpRel = mat4Multiply(proj, viewRel);
    const invVpRel = mat4Invert(vpRel) ?? new Float32Array(16);

    // Full local-world VP solely for 6-plane Gribb–Hartmann frustum extraction
    const viewWorld = mat4LookAt(eye, camera.target, worldUp);
    const vpWorld = mat4Multiply(proj, viewWorld);
    const planes = extractFrustumPlanesWebGPU(vpWorld);

    const prof = HARDWARE_PROFILES[this.activeProfileId];
    const projScaleY = (this.height * 0.5) / Math.tan(camera.fovRad * 0.5);
    const tSec = (now - this.startTime) * 0.001;

    // Temporal Hi-Z validity check: disable for 1 frame on teleports, fast camera whips, slice changes, or surfel mode
    const sliceKey = `${config.sliceEnabled ? 1 : 0}:${config.sliceAxis}:${config.slicePos.toFixed(2)}:${config.sliceHalfThick.toFixed(2)}:${config.clipEnabled ? 1 : 0}`;
    if (sliceKey !== this.prevSliceKey) {
      this.hasPrevHiz = false;
      this.prevSliceKey = sliceKey;
    }
    const camJump = Math.hypot(
      eye[0] - this.prevCamPos[0],
      eye[1] - this.prevCamPos[1],
      eye[2] - this.prevCamPos[2],
    );
    let vpDelta = 0;
    if (this.hasPrevHiz) {
      for (let i = 0; i < 16; i++) {
        const d = Math.abs(vpRel[i] - this.prevVpRel[i]);
        if (d > vpDelta) vpDelta = d;
      }
    }
    const hizActive =
      config.hizEnabled &&
      config.renderStyle === 'points' &&
      this.hasPrevHiz &&
      camJump < 1.5 &&
      vpDelta < 0.14;

    // Pack FrameUniforms (exact 480 bytes = 30 x vec4 = 120 floats/uints)
    this.frameF32.set(vpRel, 0);              // 0..15
    this.frameF32.set(invVpRel, 16);          // 16..31
    this.frameF32.set(this.prevVpRel, 32);    // 32..47
    for (let p = 0; p < 6; p++) {
      this.frameF32.set(planes[p], 48 + p * 4); // 48..71
    }
    this.frameF32[72] = eye[0];
    this.frameF32[73] = eye[1];
    this.frameF32[74] = eye[2];
    this.frameF32[75] = tSec;

    this.frameF32[76] = this.prevCamPos[0];
    this.frameF32[77] = this.prevCamPos[1];
    this.frameF32[78] = this.prevCamPos[2];
    this.frameF32[79] = hizActive ? 1.0 : 0.0;

    this.frameF32[80] = config.utmOrigin[0];
    this.frameF32[81] = config.utmOrigin[1];
    this.frameF32[82] = config.utmOrigin[2];
    this.frameF32[83] = config.simulateFloat32Jitter ? 1.0 : 0.0;

    this.frameF32[84] = this.width;
    this.frameF32[85] = this.height;
    this.frameF32[86] = projScaleY;
    this.frameF32[87] = prof.lodDensity;

    this.frameU32[88] = COLOR_MODE_MAP[config.colorMode] ?? 0;
    this.frameU32[89] = config.edlEnabled ? 1 : 0;
    this.frameU32[90] = config.lodEnabled ? 1 : 0;
    this.frameU32[91] = config.holeFillEnabled ? 1 : 0;

    this.frameU32[92] = config.sliceEnabled ? 1 : 0;
    this.frameU32[93] = config.sliceAxis === 'x' ? 0 : 1;
    this.frameU32[94] = this.totalBatches;
    this.frameU32[95] = activePlane ? 1 : 0;

    this.frameF32[96] = config.slicePos;
    this.frameF32[97] = config.sliceHalfThick;
    this.frameF32[98] = config.edlStrength;
    this.frameF32[99] = this.activeBytesPerPoint === 12 ? 1.0 : 0.0;

    this.frameF32[100] = activePlane ? activePlane.origin[0] : 0;
    this.frameF32[101] = activePlane ? activePlane.origin[1] : 0;
    this.frameF32[102] = activePlane ? activePlane.origin[2] : 0;
    this.frameF32[103] = 0.06; // ±60 mm tolerance

    this.frameF32[104] = activePlane ? activePlane.normal[0] : 0;
    this.frameF32[105] = activePlane ? activePlane.normal[1] : 0;
    this.frameF32[106] = activePlane ? activePlane.normal[2] : 1;
    this.frameF32[107] = 0;

    this.frameF32[108] = config.clipBox.min[0];
    this.frameF32[109] = config.clipBox.min[1];
    this.frameF32[110] = config.clipBox.min[2];
    this.frameF32[111] = config.clipEnabled ? 1.0 : 0.0;

    this.frameF32[112] = config.clipBox.max[0];
    this.frameF32[113] = config.clipBox.max[1];
    this.frameF32[114] = config.clipBox.max[2];
    this.frameF32[115] = 0;

    this.frameU32[116] = this.hizL1W;
    this.frameU32[117] = this.hizL1H;
    this.frameU32[118] = this.hizL2W;
    this.frameU32[119] = this.hizL2H;

    this.device.queue.writeBuffer(this.frameUniformBuf, 0, this.frameUniformCpu);

    const overlayVertCount = this.buildOverlayGeometry(doc, activeDraftPoints, hoverSnapPos, activePlane, config);
    const enc = this.device.createCommandEncoder({ label: 'frame' });
    const swapView = this.context.getCurrentTexture().createView();

    const recordTs = this.hasTimestamps && !this.tsPending && (this.frameCounter % 6 === 0) && this.shards.length > 0;
    this.frameCounter++;

    if (this.shards.length > 0 && this.depthBuf && this.winGbuf && this.depthTex && this.splatAccumTex) {
      // Clear visibility buffers & indirect dispatch counters with zero shader overhead
      enc.clearBuffer(this.depthBuf);
      enc.clearBuffer(this.winGbuf);
      enc.clearBuffer(this.cullCountersBuf);

      const initIndirect = new Uint32Array([0, 1, 1, 0]);
      for (const s of this.shards) {
        this.device.queue.writeBuffer(s.indirectArgsBuf, 0, initIndirect);
      }

      // PASS 1: Batch Frustum + Slice + 2-Level Hi-Z Occlusion Culling & Adaptive Prefix LOD
      const cullPass = enc.beginComputePass({
        label: 'cull',
        ...(recordTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, beginningOfPassWriteIndex: 0 } } : {}),
      });
      cullPass.setPipeline(this.cullPipeline);
      for (const s of this.shards) {
        if (!s.cullBindGroup) continue;
        cullPass.setBindGroup(0, s.cullBindGroup);
        cullPass.dispatchWorkgroups(Math.ceil(s.batchCount / 256));
      }
      cullPass.end();

      if (config.renderStyle === 'surfels' && this.surfelBuf && this.splatRenderBindGroup && this.splatResolveBindGroup) {
        this.hasPrevHiz = false;
        // UNIFIED 2D GAUSSIAN SURFEL (EWA) PIPELINE
        this.device.queue.writeBuffer(this.splatIndirectBuf, 0, new Uint32Array([6, 0, 0, 0]));
        const estVisible = Math.max(1, this.lastDrawnPoints || this.totalPoints);
        const strideScale = Math.max(1, Math.ceil(estVisible / Math.max(1, prof.maxSurfels)));
        this.device.queue.writeBuffer(this.splatParamsBuf, 0, new Uint32Array([prof.maxSurfels, strideScale, 0, 0]));

        const buildPass = enc.beginComputePass({ label: 'splatBuild' });
        buildPass.setPipeline(this.splatBuildPipeline);
        for (const s of this.shards) {
          if (!s.splatBuildBindGroup) continue;
          buildPass.setBindGroup(0, s.splatBuildBindGroup);
          buildPass.dispatchWorkgroupsIndirect(s.indirectArgsBuf, 0);
        }
        buildPass.end();

        // EWA Pass 1: Depth Pre-Pass with slight epsilon push-back
        const sdPass = enc.beginRenderPass({
          label: 'splatDepth',
          colorAttachments: [],
          depthStencilAttachment: {
            view: this.depthTex.createView(),
            depthClearValue: 1.0,
            depthLoadOp: 'clear',
            depthStoreOp: 'store',
          },
        });
        sdPass.setPipeline(this.splatDepthPipeline);
        sdPass.setBindGroup(0, this.splatRenderBindGroup);
        sdPass.drawIndirect(this.splatIndirectBuf, 0);
        sdPass.end();

        // EWA Pass 2: Additive 2D Gaussian accumulation into rgba16float
        const saPass = enc.beginRenderPass({
          label: 'splatAccum',
          colorAttachments: [
            {
              view: this.splatAccumTex.createView(),
              clearValue: { r: 0, g: 0, b: 0, a: 0 },
              loadOp: 'clear',
              storeOp: 'store',
            },
          ],
          depthStencilAttachment: {
            view: this.depthTex.createView(),
            depthLoadOp: 'load',
            depthStoreOp: 'store',
          },
        });
        saPass.setPipeline(this.splatAccumPipeline);
        saPass.setBindGroup(0, this.splatRenderBindGroup);
        saPass.drawIndirect(this.splatIndirectBuf, 0);
        saPass.end();

        // EWA Pass 3: Normalize & Composite over Twilight Sky + Lagoon (keeps depthTex intact for CAD overlay!)
        const sresPass = enc.beginRenderPass({
          label: 'splatResolve',
          colorAttachments: [{ view: swapView, clearValue: { r: 0.04, g: 0.06, b: 0.12, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
          ...(recordTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, endOfPassWriteIndex: 1 } } : {}),
        });
        sresPass.setPipeline(this.splatResolvePipeline);
        sresPass.setBindGroup(0, this.splatResolveBindGroup);
        sresPass.draw(3);
        sresPass.end();
      } else if (this.resolveBindGroup) {
        // SCHÜTZ HPG 2022 COMPUTE POINT CLOUD PIPELINE (Up to 2.0B points + Subgroups + Hi-Z!)
        const rdPass = enc.beginComputePass({ label: 'rasterDepth' });
        rdPass.setPipeline(this.rasterDepthPipeline);
        for (const s of this.shards) {
          if (!s.rasterDepthBindGroup) continue;
          rdPass.setBindGroup(0, s.rasterDepthBindGroup);
          rdPass.dispatchWorkgroupsIndirect(s.indirectArgsBuf, 0);
        }
        rdPass.end();

        // Build 2-level conservative MIN Hi-Z depth pyramid (4x4 -> 16x16) for next frame's cull pass
        if (config.hizEnabled && this.hizDown0BG && this.hizDown1BG) {
          const hiz0Pass = enc.beginComputePass({ label: 'hizDown0' });
          hiz0Pass.setPipeline(this.hizPipeline);
          hiz0Pass.setBindGroup(0, this.hizDown0BG);
          hiz0Pass.dispatchWorkgroups(Math.ceil(this.hizL1W / 8), Math.ceil(this.hizL1H / 8));
          hiz0Pass.end();

          const hiz1Pass = enc.beginComputePass({ label: 'hizDown1' });
          hiz1Pass.setPipeline(this.hizPipeline);
          hiz1Pass.setBindGroup(0, this.hizDown1BG);
          hiz1Pass.dispatchWorkgroups(Math.ceil(this.hizL2W / 8), Math.ceil(this.hizL2H / 8));
          hiz1Pass.end();

          this.prevVpRel.set(vpRel);
          this.prevCamPos = [eye[0], eye[1], eye[2]];
          this.hasPrevHiz = true;
        } else {
          this.hasPrevHiz = false;
        }

        const riPass = enc.beginComputePass({ label: 'rasterId' });
        riPass.setPipeline(this.rasterIdPipeline);
        for (const s of this.shards) {
          if (!s.rasterIdBindGroup) continue;
          riPass.setBindGroup(0, s.rasterIdBindGroup);
          riPass.dispatchWorkgroupsIndirect(s.indirectArgsBuf, 0);
        }
        riPass.end();

        const resPass = enc.beginRenderPass({
          label: 'resolve',
          colorAttachments: [{ view: swapView, clearValue: { r: 0.04, g: 0.06, b: 0.12, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
          depthStencilAttachment: {
            view: this.depthTex.createView(),
            depthClearValue: 1.0,
            depthLoadOp: 'clear',
            depthStoreOp: 'store',
          },
          ...(recordTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, endOfPassWriteIndex: 1 } } : {}),
        });
        resPass.setPipeline(this.resolvePipeline);
        resPass.setBindGroup(0, this.resolveBindGroup);
        resPass.draw(3);
        resPass.end();
      }

      // PASS 5: Depth-Tested 3D CAD Vector Overlay (Polylines, Planes, Leaders, Snap Reticle)
      if (overlayVertCount > 0) {
        const ovPass = enc.beginRenderPass({
          label: 'cadOverlay',
          colorAttachments: [{ view: swapView, loadOp: 'load', storeOp: 'store' }],
          depthStencilAttachment: {
            view: this.depthTex.createView(),
            depthLoadOp: 'load',
            depthStoreOp: 'store',
          },
        });
        ovPass.setPipeline(this.overlayPipeline);
        ovPass.setBindGroup(0, this.overlayBindGroup);
        ovPass.setVertexBuffer(0, this.overlayVertBuf, 0, overlayVertCount * 7 * 4);
        ovPass.draw(overlayVertCount);
        ovPass.end();
      }

      // Non-blocking telemetry readback every 6 frames
      if (!this.countersPending && (this.frameCounter % 6 === 1)) {
        enc.copyBufferToBuffer(this.cullCountersBuf, 0, this.countersReadBuf, 0, 32);
        enc.copyBufferToBuffer(this.splatIndirectBuf, 0, this.countersReadBuf, 32, 16);
        this.countersPending = true;
      }

      if (recordTs && this.tsQuerySet && this.tsResolveBuf && this.tsReadBuf) {
        enc.resolveQuerySet(this.tsQuerySet, 0, 2, this.tsResolveBuf, 0);
        enc.copyBufferToBuffer(this.tsResolveBuf, 0, this.tsReadBuf, 0, 16);
        this.tsPending = true;
      }
    } else {
      // Clean twilight backdrop while initial GPU materialization runs
      const clearPass = enc.beginRenderPass({
        colorAttachments: [{ view: swapView, clearValue: { r: 0.06, g: 0.08, b: 0.16, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      });
      clearPass.end();
    }

    this.device.queue.submit([enc.finish()]);

    if (this.countersPending && this.countersReadBuf.mapState === 'unmapped') {
      void this.countersReadBuf.mapAsync(GPUMapMode.READ).then(() => {
        const data = new Uint32Array(this.countersReadBuf.getMappedRange());
        this.lastVisibleBatches = data[0];
        this.lastDrawnPoints = data[1];
        this.lastFarBatches = data[2];
        this.lastNearBatches = data[3];
        this.lastHizCulledBatches = data[4];
        this.lastSurfelCount = data[9]; // offset 32B -> u32[8]=vertexCount, u32[9]=instanceCount
        this.countersReadBuf.unmap();
        this.countersPending = false;
      }).catch(() => { this.countersPending = false; });
    }

    if (this.tsPending && this.tsReadBuf && this.tsReadBuf.mapState === 'unmapped') {
      void this.tsReadBuf.mapAsync(GPUMapMode.READ).then(() => {
        const big = new BigUint64Array(this.tsReadBuf!.getMappedRange());
        const ns = Number(big[1] - big[0]);
        if (ns > 0 && ns < 500_000_000) {
          this.lastGpuPassMs = this.lastGpuPassMs < 0 ? ns * 1e-6 : this.lastGpuPassMs * 0.8 + (ns * 1e-6) * 0.2;
        }
        this.tsReadBuf!.unmap();
        this.tsPending = false;
      }).catch(() => { this.tsPending = false; });
    }

    return {
      profileId: this.activeProfileId,
      profileLabel: this.customCloudLabel ? `Imported · ${this.customCloudLabel}` : (this.activeProfileLabel || prof.shortLabel),
      gpuName: this.gpuInfo.displayLabel,
      renderStyle: config.renderStyle,
      bytesPerPoint: this.activeBytesPerPoint,
      hasSubgroups: this.hasSubgroups,
      hizEnabled: config.hizEnabled,
      fps: this.smoothFps,
      frameMs: this.smoothFrameMs,
      gpuPassMs: this.lastGpuPassMs,
      lastPickMs: this.lastPickMs,
      totalPoints: this.totalPoints,
      drawnPoints: this.lastDrawnPoints,
      visibleBatches: this.lastVisibleBatches,
      hizCulledBatches: config.hizEnabled ? this.lastHizCulledBatches : 0,
      totalBatches: this.totalBatches,
      farBatches: this.lastFarBatches,
      nearBatches: this.lastNearBatches,
      shardCount: this.shards.length,
      vramMb: this.vramMb,
      surfelCount: config.renderStyle === 'surfels' ? this.lastSurfelCount : 0,
      lodEnabled: config.lodEnabled,
      genMs: this.genMs,
      isGenerating: this.isGenerating,
      genProgress: this.genProgress,
    };
  }

  /**
   * Zero-Pass GPU Cursor Picking: reads a tiny 9x9 pixel patch (2.5 KB) directly from `winGbuf`
   * to return the exact 20-bit (~8 µm) world coordinate, normal, class, intensity, and pointId!
   */
  async pickAtAsync(clientOffsetX: number, clientOffsetY: number): Promise<PickHit | null> {
    if (this.pickBusy || !this.winGbuf || this.width < 4 || this.height < 4 || this.shards.length === 0) {
      return null;
    }
    const dpr = this.width / Math.max(1, this.canvas.clientWidth || this.width);
    const cx = Math.floor(clientOffsetX * dpr);
    const cy = Math.floor(clientOffsetY * dpr);
    if (cx < 0 || cx >= this.width || cy < 0 || cy >= this.height) return null;

    this.pickBusy = true;
    const t0 = performance.now();
    try {
      const half = 4;
      const x0 = Math.max(0, Math.min(this.width - 9, cx - half));
      const y0 = Math.max(0, Math.min(this.height - 9, cy - half));
      const enc = this.device.createCommandEncoder();
      for (let r = 0; r < 9; r++) {
        const srcOff = ((y0 + r) * this.width + x0) * PIXEL_HIT_BYTES;
        enc.copyBufferToBuffer(this.winGbuf, srcOff, this.pickReadBuf, r * 9 * PIXEL_HIT_BYTES, 9 * PIXEL_HIT_BYTES);
      }
      this.device.queue.submit([enc.finish()]);
      await this.pickReadBuf.mapAsync(GPUMapMode.READ);
      const raw = this.pickReadBuf.getMappedRange();
      const u32 = new Uint32Array(raw);
      const f32 = new Float32Array(raw);

      let bestDist2 = Infinity;
      let bestHit: PickHit | null = null;
      for (let r = 0; r < 9; r++) {
        for (let c = 0; c < 9; c++) {
          const i8 = (r * 9 + c) * 8;
          const id = u32[i8];
          if (id === 0) continue;
          const dx = (x0 + c) - cx;
          const dy = (y0 + r) - cy;
          const d2 = dx * dx + dy * dy;
          if (d2 < bestDist2) {
            bestDist2 = d2;
            const an = u32[i8 + 1];
            const uplight = u32[i8 + 2];
            bestHit = {
              pointIndex: id - 1,
              position: [f32[i8 + 4], f32[i8 + 5], f32[i8 + 6]],
              normal: decodeOctNormal10Cpu(an),
              pointClass: unpackAsprsCpu(an),
              pointIntensity: unpackIntensityCpu(an, uplight),
              materialId: (an >>> 25) & 15,
              pickMs: performance.now() - t0,
            };
          }
        }
      }
      this.pickReadBuf.unmap();
      this.lastPickMs = performance.now() - t0;
      if (bestHit) bestHit.pickMs = this.lastPickMs;
      return bestHit;
    } catch {
      return null;
    } finally {
      this.pickBusy = false;
    }
  }

  /**
   * GPU Point Query: filters the 48B CPU batch table to find intersecting batches, then runs `QUERY_WGSL`
   * on ONLY those batches to return up to `maxPoints` exact 20-bit (~8 µm) points for PCA snapping,
   * RANSAC construction plane extraction, and 2D cross-section profile plotting — even at 500M points!
   */
  async queryPointsAsync(
    mode: 'radius' | 'slice-x' | 'slice-y',
    center: Vec3,
    radiusOrHalfThick: number,
    maxPoints = 2400,
  ): Promise<GpuPointSample> {
    const empty: GpuPointSample = { xyz: [], normals: [], classes: [], intensities: [], count: 0, queryMs: 0 };
    if (this.queryBusy || !this.compiledScene || !this.batchHeaderBuf || this.shards.length === 0) return empty;

    this.queryBusy = true;
    const t0 = performance.now();
    try {
      const sc = this.compiledScene;
      const byShard: number[][] = this.shards.map(() => []);
      const r = radiusOrHalfThick;

      for (let b = 0; b < sc.batchCount; b++) {
        const ox = sc.cpuOrigins[b * 3];
        const oy = sc.cpuOrigins[b * 3 + 1];
        const oz = sc.cpuOrigins[b * 3 + 2];
        const mx = ox + sc.cpuExtents[b * 3];
        const my = oy + sc.cpuExtents[b * 3 + 1];
        const mz = oz + sc.cpuExtents[b * 3 + 2];

        let hit = false;
        if (mode === 'radius') {
          const cx = Math.max(ox, Math.min(center[0], mx));
          const cy = Math.max(oy, Math.min(center[1], my));
          const cz = Math.max(oz, Math.min(center[2], mz));
          const d2 = (cx - center[0]) ** 2 + (cy - center[1]) ** 2 + (cz - center[2]) ** 2;
          hit = d2 <= r * r;
        } else if (mode === 'slice-x') {
          hit = mx >= center[0] - r && ox <= center[0] + r;
        } else {
          hit = my >= center[1] - r && oy <= center[1] + r;
        }
        if (hit) {
          byShard[sc.cpuShardIdx[b]].push(b);
        }
      }

      const totalCand = byShard.reduce((a, arr) => a + arr.length, 0);
      if (totalCand === 0) return empty;

      const cap = Math.min(MAX_QUERY_OUT, maxPoints);
      // Choose deterministic stride so slab queries sample cleanly across the full monument!
      const estPts = totalCand * BATCH_SIZE;
      const stepStride = Math.max(1, Math.floor(estPts / (cap * 6)));

      const modeCode = mode === 'radius' ? 0 : mode === 'slice-x' ? 1 : 2;
      let submitted = false;

      // Clear output counter once before scanning intersecting shards
      const encClear = this.device.createCommandEncoder();
      encClear.clearBuffer(this.queryCountBuf);
      this.device.queue.submit([encClear.finish()]);

      for (let si = 0; si < this.shards.length; si++) {
        const cands = byShard[si];
        if (cands.length === 0) continue;
        const take = Math.min(cands.length, 1024);
        const candArr = new Uint32Array(take);
        const pickStep = cands.length / take;
        for (let k = 0; k < take; k++) {
          candArr[k] = cands[Math.floor(k * pickStep)];
        }
        this.device.queue.writeBuffer(this.queryCandBuf, 0, candArr);

        const qBuf = new ArrayBuffer(32);
        const qF = new Float32Array(qBuf);
        const qU = new Uint32Array(qBuf);
        qF[0] = center[0]; qF[1] = center[1]; qF[2] = center[2]; qF[3] = r;
        qU[4] = modeCode; qU[5] = take; qU[6] = cap;
        qU[7] = (stepStride & 65535) | ((this.activeBytesPerPoint === 12 ? 1 : 0) << 16);
        this.device.queue.writeBuffer(this.queryParamsBuf, 0, qBuf);

        const s = this.shards[si];
        const bg = this.device.createBindGroup({
          layout: this.queryPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.queryParamsBuf } },
            { binding: 1, resource: { buffer: this.batchHeaderBuf } },
            { binding: 2, resource: { buffer: this.queryCandBuf } },
            { binding: 3, resource: { buffer: s.phiBuf } },
            { binding: 4, resource: { buffer: s.ploBuf ?? this.dummyPloBuf } },
            { binding: 5, resource: { buffer: s.anBuf } },
            { binding: 6, resource: { buffer: this.queryOutBuf } },
            { binding: 7, resource: { buffer: this.queryCountBuf } },
          ],
        });

        const enc = this.device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(this.queryPipeline);
        pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(take);
        pass.end();
        this.device.queue.submit([enc.finish()]);
        submitted = true;
      }

      if (!submitted) return empty;

      const encCopy = this.device.createCommandEncoder();
      encCopy.copyBufferToBuffer(this.queryCountBuf, 0, this.queryCountReadBuf, 0, 16);
      encCopy.copyBufferToBuffer(this.queryOutBuf, 0, this.queryReadBuf, 0, cap * QUERY_OUT_BYTES);
      this.device.queue.submit([encCopy.finish()]);

      await Promise.all([
        this.queryCountReadBuf.mapAsync(GPUMapMode.READ),
        this.queryReadBuf.mapAsync(GPUMapMode.READ),
      ]);
      const rawCount = new Uint32Array(this.queryCountReadBuf.getMappedRange())[0];
      const count = Math.min(cap, rawCount);
      const outRaw = this.queryReadBuf.getMappedRange();
      const f32 = new Float32Array(outRaw);
      const u32 = new Uint32Array(outRaw);

      const xyz: number[] = [];
      const normals: number[] = [];
      const classes: number[] = [];
      const intensities: number[] = [];

      for (let i = 0; i < count; i++) {
        const i8 = i * 8;
        xyz.push(f32[i8], f32[i8 + 1], f32[i8 + 2]);
        intensities.push(f32[i8 + 3]);
        const an = u32[i8 + 4];
        classes.push(unpackAsprsCpu(an));
        const n = decodeOctNormal10Cpu(an);
        normals.push(n[0], n[1], n[2]);
      }

      this.queryCountReadBuf.unmap();
      this.queryReadBuf.unmap();
      return { xyz, normals, classes, intensities, count, queryMs: performance.now() - t0 };
    } catch {
      return empty;
    } finally {
      this.queryBusy = false;
    }
  }

  /**
   * Exports a standard 3D Gaussian Splatting `.ply` (surfel-initialized SH0, flat tangent discs,
   * quaternion rotation aligned to each point's octahedral surface normal) directly from the GPU store!
   */
  async export3dgsPlyAsync(maxSplats = 4000): Promise<Blob> {
    const sample = await this.queryPointsAsync('radius', [0, 12, 16], 160, Math.min(maxSplats, MAX_QUERY_OUT));
    const n = sample.count;
    const header = [
      'ply',
      'format ascii 1.0',
      'comment Surfel-initialized 3DGS PLY (SH0, untrained) exported from Pure WebGPU LiDAR Workbench by Eric Levin',
      `element vertex ${n}`,
      'property float x',
      'property float y',
      'property float z',
      'property float nx',
      'property float ny',
      'property float nz',
      'property float f_dc_0',
      'property float f_dc_1',
      'property float f_dc_2',
      'property float opacity',
      'property float scale_0',
      'property float scale_1',
      'property float scale_2',
      'property float rot_0',
      'property float rot_1',
      'property float rot_2',
      'property float rot_3',
      'end_header',
    ];

    const SH_C0 = 0.28209479177387814;
    const lines = [...header];
    const logDisk = Math.log(0.18).toFixed(4);
    const logThin = Math.log(0.004).toFixed(4);
    const logitOp = (2.2).toFixed(4); // sigmoid(2.2) ≈ 0.90

    for (let i = 0; i < n; i++) {
      const x = sample.xyz[i * 3];
      const y = sample.xyz[i * 3 + 1];
      const z = sample.xyz[i * 3 + 2];
      const nx = sample.normals[i * 3];
      const ny = sample.normals[i * 3 + 1];
      const nz = sample.normals[i * 3 + 2];
      // Quaternion rotating +Z (0,0,1) -> (nx,ny,nz)
      let qw = 1 + nz, qx = -ny, qy = nx, qz = 0;
      const ql = Math.hypot(qw, qx, qy, qz);
      if (ql < 1e-5) { qw = 0; qx = 1; qy = 0; qz = 0; }
      else { qw /= ql; qx /= ql; qy /= ql; qz /= ql; }

      // Warm SH0 DC color from intensity/elevation
      const inten = Math.max(0.15, Math.min(1.0, sample.intensities[i] / 255));
      const f0 = ((0.72 * inten - 0.5) / SH_C0).toFixed(4);
      const f1 = ((0.62 * inten - 0.5) / SH_C0).toFixed(4);
      const f2 = ((0.50 * inten - 0.5) / SH_C0).toFixed(4);

      lines.push(
        `${x.toFixed(4)} ${y.toFixed(4)} ${z.toFixed(4)} ${nx.toFixed(4)} ${ny.toFixed(4)} ${nz.toFixed(4)} ${f0} ${f1} ${f2} ${logitOp} ${logDisk} ${logDisk} ${logThin} ${qw.toFixed(4)} ${qx.toFixed(4)} ${qy.toFixed(4)} ${qz.toFixed(4)}`,
      );
    }

    return new Blob([lines.join('\n') + '\n'], { type: 'application/octet-stream' });
  }

  dispose(): void {
    this.destroyShards();
    this.batchHeaderBuf?.destroy();
    this.primTableBuf?.destroy();
    this.depthBuf?.destroy();
    this.winGbuf?.destroy();
    this.hizL1Buf?.destroy();
    this.hizL2Buf?.destroy();
    this.hizParams0Buf.destroy();
    this.hizParams1Buf.destroy();
    this.dummyPloBuf.destroy();
    this.depthTex?.destroy();
    this.splatAccumTex?.destroy();
    this.surfelBuf?.destroy();
    this.frameUniformBuf.destroy();
    this.cullCountersBuf.destroy();
    this.countersReadBuf.destroy();
    this.splatIndirectBuf.destroy();
    this.splatParamsBuf.destroy();
    this.queryParamsBuf.destroy();
    this.queryCandBuf.destroy();
    this.queryOutBuf.destroy();
    this.queryCountBuf.destroy();
    this.queryReadBuf.destroy();
    this.queryCountReadBuf.destroy();
    this.pickReadBuf.destroy();
    this.overlayVertBuf.destroy();
    this.tsResolveBuf?.destroy();
    this.tsReadBuf?.destroy();
    this.tsQuerySet?.destroy();
  }
}
