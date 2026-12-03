/**
 * Pure WebGPU 5.0B Virtual Octree + 2.0B Resident Compute Rasterizer + 2D Gaussian Surfel (EWA) + GPU CAD Engine
 *
 * Zero WebGL2 fallback, zero external engine dependencies — 100% raw WebGPU API + WGSL.
 * Phase 1 + Phase 2 architecture:
 *   - Compact 12 B/pt (Phi + Plo + packed AN) & 8 B/pt (Phi + AN) SoA storage, zero-denormal BatchHeaders
 *   - Hardware `enable subgroups;` warp coalescing with spec-correct `@builtin(subgroup_invocation_id)`
 *   - 2-Phase Conservative Current-Frame Hi-Z (prev-frame reject -> current-frame Hi-Z retest -> zero popping!)
 *   - Workgroup `wgWon` visibility mask (skips non-winning batches in `rasterId`) + `frameTag` (eliminates 41 MB winGbuf clear!)
 *   - Per-pass 12-slot GPU timestamp profiling (cull / depth / Hi-Z / retest / ID / resolve)
 *   - 5.0 BILLION Canonical Point 4-District HLOD Virtual Octree (610K nodes) + O(1) GPU LRU VRAM Page Cache!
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
  type GpuPassBreakdownMs,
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
  ARENA_SLOTS,
  VirtualPageCache,
  type VirtualPageFillJob,
  buildVirtualOctree,
} from './virtualOctree';
import { getWasmCoreSync, initWasmCore } from './wasmCore';
import type { ImageWorldGpuPayload } from './imageWorld';
import {
  CAD_OVERLAY_WGSL,
  CULL_VIRTUAL_WGSL,
  CULL_WGSL,
  GENERATE_WGSL,
  GEN_IMAGE_WORLD_PAGES_WGSL,
  GEN_VIRTUAL_PAGES_WGSL,
  HIZ_DOWN0_WGSL,
  HIZ_DOWN1_WGSL,
  QUERY_WGSL,
  RASTER_ID_WGSL,
  RESOLVE_WGSL,
  RETEST_HIZ_WGSL,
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
const MAX_VIRT_REQS = 1024;
const MAX_VIRT_JOBS_PER_DISPATCH = 512;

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
  occListBuf: GPUBuffer;
  occIndirectBuf: GPUBuffer;
  visListBBuf: GPUBuffer;
  indirectArgsBBuf: GPUBuffer;
  shardRangeUniform: GPUBuffer;
  cullBindGroup: GPUBindGroup | null;
  retestBindGroup: GPUBindGroup | null;
  rasterDepthBindGroup: GPUBindGroup | null;
  rasterDepthBindGroupB: GPUBindGroup | null;
  rasterIdBindGroup: GPUBindGroup | null;
  rasterIdBindGroupB: GPUBindGroup | null;
  splatBuildBindGroup: GPUBindGroup | null;
}

interface VirtualArenaGpu {
  arenaIndex: number;
  slotCapacity: number;
  phiBuf: GPUBuffer;
  anBuf: GPUBuffer;
  genBindGroup: GPUBindGroup | null;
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
  const ox = ((an >>> 15) & 31) * (2 / 31) - 1;
  const oy = ((an >>> 20) & 31) * (2 / 31) - 1;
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
  private genVirtualPipeline: GPUComputePipeline;
  private genImageWorldPipeline: GPUComputePipeline;
  private activeVirtGenPipeline: GPUComputePipeline;
  private hizDown0Pipeline: GPUComputePipeline;
  private hizDown1Pipeline: GPUComputePipeline;
  private cullPipeline: GPUComputePipeline;
  private retestHiZPipeline: GPUComputePipeline;
  private cullVirtualPipeline: GPUComputePipeline;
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

  // Merged single-buffer 2-level Hi-Z
  private hizParams0Buf: GPUBuffer;
  private hizParams1Buf: GPUBuffer;
  private hizBuf: GPUBuffer | null = null;
  private hizL1W = 1;
  private hizL1H = 1;
  private hizL2W = 1;
  private hizL2H = 1;
  private hizDown0BG: GPUBindGroup | null = null;
  private hizDown1BG: GPUBindGroup | null = null;
  private prevVpRel = new Float32Array(16);
  private prevCamPos: Vec3 = [0, 0, 0];
  private hasPrevHiz = false;
  private prevStateKey = '';

  // Resident scene state
  private batchHeaderBuf: GPUBuffer | null = null;
  private primTableBuf: GPUBuffer | null = null;
  private shards: ShardGpuResources[] = [];
  private compiledScene: CompiledSceneBatches | null = null;

  // Virtual 5.0B Octree + GPU LRU Cache state
  private virtualCache: VirtualPageCache | null = null;
  private virtualArenas: VirtualArenaGpu[] = [];
  private virtNodesBuf: GPUBuffer | null = null;
  private virtPageTableBuf: GPUBuffer | null = null;
  private virtVisListAllBuf: GPUBuffer | null = null;
  private virtIndirectAndCountersBuf: GPUBuffer | null = null;
  private virtReqRingBuf: GPUBuffer | null = null;
  private virtTouchBitsBuf: GPUBuffer | null = null;
  private virtCullParamsBuf: GPUBuffer;
  private virtGenParamsBuf: GPUBuffer;
  private virtGenJobsBuf: GPUBuffer;
  private virtCullBindGroup: GPUBindGroup | null = null;
  // Image-to-World 5.0B GPU textures + params
  private iwParamsBuf: GPUBuffer | null = null;
  private iwFgColorTex: GPUTexture | null = null;
  private iwBgColorTex: GPUTexture | null = null;
  private iwDepthLdiTex: GPUTexture | null = null;
  private needWinGbufClear = true;
  private virtCountersReadBuf: GPUBuffer;
  private virtReqReadBuf: GPUBuffer;
  private virtTouchReadBuf: GPUBuffer | null = null;
  private virtReadPending = false;
  private virtPagesInWindow = 0;
  private virtRateWindowStart = performance.now();
  private virtPagesInPerSec = 0;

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

  // GPU PointQuery buffers
  private queryParamsBuf: GPUBuffer;
  private queryCandBuf: GPUBuffer;
  private queryOutBuf: GPUBuffer;
  private queryCountBuf: GPUBuffer;
  private queryReadBuf: GPUBuffer;
  private queryCountReadBuf: GPUBuffer;
  private queryBusy = false;

  // Picking staging buffer (9x9 pixel patch = 2,592 bytes)
  private pickReadBuf: GPUBuffer;
  private pickBusy = false;

  // CAD overlay dynamic vertex buffer
  private overlayVertBuf: GPUBuffer;
  private overlayCapFloats = 16384 * 7;
  private overlayBindGroup: GPUBindGroup;

  // Optional GPU hardware capabilities & 12-slot per-pass timestamps
  private hasTimestamps: boolean;
  private hasSubgroups: boolean;
  private tsQuerySet: GPUQuerySet | null = null;
  private tsResolveBuf: GPUBuffer | null = null;
  private tsReadBuf: GPUBuffer | null = null;
  private tsPending = false;
  private deviceLostMessage: string | null = null;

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
  private rawGpuPassMs = -1;
  private passMs: GpuPassBreakdownMs = { cull: 0, depth: 0, hiz: 0, retestDepth: 0, id: 0, resolve: 0 };
  private lastPickMs = 0;
  private lastVisibleBatches = 0;
  private lastHizCulledBatches = 0;
  private lastDrawnPoints = 0;
  private lastFarBatches = 0;
  private lastNearBatches = 0;
  private lastSurfelCount = 0;
  private frameCounter = 0;
  private lastFrameTag = 1;
  private startTime = performance.now();

  private constructor(
    canvas: HTMLCanvasElement,
    adapter: GPUAdapter,
    device: GPUDevice,
    gpuInfo: DetectedGpuInfo,
    onDeviceLost?: (msg: string) => void,
  ) {
    this.canvas = canvas;
    this.adapter = adapter;
    this.device = device;
    this.gpuInfo = gpuInfo;
    this.activeProfileId = gpuInfo.recommendedProfile;

    void device.lost.then((info) => {
      if (info.reason !== 'destroyed') {
        this.deviceLostMessage = `WebGPU device lost (${info.reason}): ${info.message || 'GPU reset or memory pressure'}`;
        onDeviceLost?.(this.deviceLostMessage);
      }
    });
    device.addEventListener('uncapturederror', (ev) => {
      console.error('[WebGPU Validation]', ev.error?.message ?? String(ev.error));
    });

    const ctx = canvas.getContext('webgpu');
    if (!ctx) throw new WebGpuUnavailableError('Failed to acquire WebGPU canvas context.');
    this.context = ctx;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format: this.format, alphaMode: 'opaque' });

    this.hasTimestamps = device.features.has('timestamp-query');
    this.hasSubgroups = device.features.has('subgroups' as GPUFeatureName);
    if (this.hasTimestamps) {
      this.tsQuerySet = device.createQuerySet({ type: 'timestamp', count: 12 });
      this.tsResolveBuf = device.createBuffer({
        size: 12 * 8,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.tsReadBuf = device.createBuffer({
        size: 12 * 8,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    }

    // Compile all WGSL modules & pipelines up front
    const genMod = device.createShaderModule({ label: 'generate', code: GENERATE_WGSL });
    const genVirtMod = device.createShaderModule({ label: 'genVirtual', code: GEN_VIRTUAL_PAGES_WGSL });
    const genIwMod = device.createShaderModule({ label: 'genImageWorld', code: GEN_IMAGE_WORLD_PAGES_WGSL });
    const hiz0Mod = device.createShaderModule({ label: 'hizDown0', code: HIZ_DOWN0_WGSL });
    const hiz1Mod = device.createShaderModule({ label: 'hizDown1', code: HIZ_DOWN1_WGSL });
    const cullMod = device.createShaderModule({ label: 'cull', code: CULL_WGSL });
    const retestMod = device.createShaderModule({ label: 'retestHiZ', code: RETEST_HIZ_WGSL });
    const cullVirtMod = device.createShaderModule({ label: 'cullVirtual', code: CULL_VIRTUAL_WGSL });
    const rdMod = device.createShaderModule({ label: 'rasterDepth', code: makeRasterDepthWgsl(this.hasSubgroups) });
    const riMod = device.createShaderModule({ label: 'rasterId', code: RASTER_ID_WGSL });
    const resMod = device.createShaderModule({ label: 'resolve', code: RESOLVE_WGSL });
    const sbMod = device.createShaderModule({ label: 'splatBuild', code: SPLAT_BUILD_WGSL });
    const srMod = device.createShaderModule({ label: 'splatRender', code: SPLAT_RENDER_WGSL });
    const sresMod = device.createShaderModule({ label: 'splatResolve', code: SPLAT_RESOLVE_WGSL });
    const qMod = device.createShaderModule({ label: 'query', code: QUERY_WGSL });
    const ovMod = device.createShaderModule({ label: 'overlay', code: CAD_OVERLAY_WGSL });

    this.genPipeline = device.createComputePipeline({ label: 'gen.pipe', layout: 'auto', compute: { module: genMod, entryPoint: 'generateBatches' } });
    this.genVirtualPipeline = device.createComputePipeline({ label: 'genVirt.pipe', layout: 'auto', compute: { module: genVirtMod, entryPoint: 'generateVirtualPages' } });
    this.genImageWorldPipeline = device.createComputePipeline({ label: 'genImageWorld.pipe', layout: 'auto', compute: { module: genIwMod, entryPoint: 'generateImageWorldPages' } });
    this.activeVirtGenPipeline = this.genVirtualPipeline;
    this.hizDown0Pipeline = device.createComputePipeline({ label: 'hiz0.pipe', layout: 'auto', compute: { module: hiz0Mod, entryPoint: 'hizDown0' } });
    this.hizDown1Pipeline = device.createComputePipeline({ label: 'hiz1.pipe', layout: 'auto', compute: { module: hiz1Mod, entryPoint: 'hizDown1' } });
    this.cullPipeline = device.createComputePipeline({ label: 'cull.pipe', layout: 'auto', compute: { module: cullMod, entryPoint: 'cullBatches' } });
    this.retestHiZPipeline = device.createComputePipeline({ label: 'retestHiZ.pipe', layout: 'auto', compute: { module: retestMod, entryPoint: 'retestHiZ' } });
    this.cullVirtualPipeline = device.createComputePipeline({ label: 'cullVirt.pipe', layout: 'auto', compute: { module: cullVirtMod, entryPoint: 'cullVirtualNodes' } });
    this.rasterDepthPipeline = device.createComputePipeline({ label: 'rasterDepth.pipe', layout: 'auto', compute: { module: rdMod, entryPoint: 'rasterDepth' } });
    this.rasterIdPipeline = device.createComputePipeline({ label: 'rasterId.pipe', layout: 'auto', compute: { module: riMod, entryPoint: 'rasterId' } });

    this.resolvePipeline = device.createRenderPipeline({
      label: 'resolve.pipe',
      layout: 'auto',
      vertex: { module: resMod, entryPoint: 'vsMain' },
      fragment: { module: resMod, entryPoint: 'fsMain', targets: [{ format: this.format }] },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
      primitive: { topology: 'triangle-list' },
    });

    this.splatBuildPipeline = device.createComputePipeline({ label: 'splatBuild.pipe', layout: 'auto', compute: { module: sbMod, entryPoint: 'buildSurfels' } });
    this.splatRenderBgl = device.createBindGroupLayout({
      label: 'splatRender.bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });
    const splatRenderLayout = device.createPipelineLayout({ label: 'splatRender.layout', bindGroupLayouts: [this.splatRenderBgl] });
    this.splatDepthPipeline = device.createRenderPipeline({
      label: 'splatDepth.pipe',
      layout: splatRenderLayout,
      vertex: { module: srMod, entryPoint: 'vsSplatDepth' },
      fragment: { module: srMod, entryPoint: 'fsSplatDepth', targets: [] },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    this.splatAccumPipeline = device.createRenderPipeline({
      label: 'splatAccum.pipe',
      layout: splatRenderLayout,
      vertex: { module: srMod, entryPoint: 'vsSplatAccum' },
      fragment: {
        module: srMod,
        entryPoint: 'fsSplatAccum',
        targets: [{ format: 'rgba16float', blend: { color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one', operation: 'add' } } }],
      },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    this.splatResolvePipeline = device.createRenderPipeline({
      label: 'splatResolve.pipe',
      layout: 'auto',
      vertex: { module: sresMod, entryPoint: 'vsMain' },
      fragment: { module: sresMod, entryPoint: 'fsMain', targets: [{ format: this.format }] },
      primitive: { topology: 'triangle-list' },
    });

    this.queryPipeline = device.createComputePipeline({ label: 'query.pipe', layout: 'auto', compute: { module: qMod, entryPoint: 'queryPoints' } });

    this.overlayPipeline = device.createRenderPipeline({
      label: 'cadOverlay.pipe',
      layout: 'auto',
      vertex: {
        module: ovMod,
        entryPoint: 'vsOverlay',
        buffers: [{ arrayStride: 7 * 4, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x4' }] }],
      },
      fragment: {
        module: ovMod,
        entryPoint: 'fsOverlay',
        targets: [{ format: this.format, blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' } } }],
      },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' },
      primitive: { topology: 'line-list' },
    });

    // Core shared buffers
    this.frameUniformBuf = device.createBuffer({ label: 'frameUniforms', size: FRAME_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.dummyPloBuf = device.createBuffer({ label: 'dummyPlo', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.cullCountersBuf = device.createBuffer({ label: 'cullCounters', size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.countersReadBuf = device.createBuffer({ label: 'countersRead', size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.hizParams0Buf = device.createBuffer({ label: 'hizParams0', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.hizParams1Buf = device.createBuffer({ label: 'hizParams1', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    // Virtual octree fixed helper buffers
    this.virtCullParamsBuf = device.createBuffer({ label: 'virtCullParams', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.virtGenParamsBuf = device.createBuffer({ label: 'virtGenParams', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.virtGenJobsBuf = device.createBuffer({ label: 'virtGenJobs', size: MAX_VIRT_JOBS_PER_DISPATCH * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.virtCountersReadBuf = device.createBuffer({ label: 'virtCountersRead', size: 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.virtReqReadBuf = device.createBuffer({ label: 'virtReqRead', size: MAX_VIRT_REQS * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    this.splatIndirectBuf = device.createBuffer({ label: 'splatIndirect', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.splatParamsBuf = device.createBuffer({ label: 'splatParams', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    this.queryParamsBuf = device.createBuffer({ label: 'queryParams', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.queryCandBuf = device.createBuffer({ label: 'queryCand', size: 4096 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.queryOutBuf = device.createBuffer({ label: 'queryOut', size: MAX_QUERY_OUT * QUERY_OUT_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.queryCountBuf = device.createBuffer({ label: 'queryCount', size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.queryReadBuf = device.createBuffer({ label: 'queryRead', size: MAX_QUERY_OUT * QUERY_OUT_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.queryCountReadBuf = device.createBuffer({ label: 'queryCountRead', size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    this.pickReadBuf = device.createBuffer({ label: 'pickRead', size: 9 * 9 * PIXEL_HIT_BYTES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

    this.overlayVertBuf = device.createBuffer({ label: 'cadOverlayVerts', size: this.overlayCapFloats * 4, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.overlayBindGroup = device.createBindGroup({
      layout: this.overlayPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.frameUniformBuf } }],
    });
  }

  static async create(canvas: HTMLCanvasElement, onDeviceLost?: (msg: string) => void): Promise<PureWebGpuRenderer> {
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      throw new WebGpuUnavailableError('WebGPU is not available in this browser. Open in Chrome 113+, Edge, or Safari 18+.');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new WebGpuUnavailableError('No high-performance WebGPU adapter found.');
    }
    const gpuInfo = detectHardwareProfile(adapter);
    const requiredFeatures: GPUFeatureName[] = [];
    if (adapter.features.has('timestamp-query')) requiredFeatures.push('timestamp-query');
    if (adapter.features.has('subgroups' as GPUFeatureName)) requiredFeatures.push('subgroups' as GPUFeatureName);
    const requiredLimits: Record<string, number> = {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxComputeWorkgroupsPerDimension: adapter.limits.maxComputeWorkgroupsPerDimension,
      maxStorageBuffersPerShaderStage: Math.max(8, adapter.limits.maxStorageBuffersPerShaderStage),
    };
    const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
    // Load pure Rust WASM SIMD128 core in parallel (38 KB gzipped, ~4 ms)
    await initWasmCore('./wasm/').catch(() => null);
    return new PureWebGpuRenderer(canvas, adapter, device, gpuInfo, onDeviceLost);
  }

  /** Resets smoothed GPU pass EMA so A/B benchmarks read crisp immediate numbers */
  resetTimingEma(): void {
    this.lastGpuPassMs = -1;
    this.rawGpuPassMs = -1;
  }

  getProfileId(): HardwareProfileId {
    return this.activeProfileId;
  }

  getSceneBounds(): { min: Vec3; max: Vec3 } {
    if (this.virtualCache) return this.virtualCache.tree.sceneBounds;
    return this.compiledScene?.sceneBounds ?? { min: [-96, -54, 0], max: [96, 86, 51] };
  }

  /**
   * Loads either a Resident tier (`lite`..`pc-titan`: 10M..2.0B resident points) OR the
   * `virtual-5b` 5.0 Billion Canonical Point 4-District HLOD Virtual Octree + GPU LRU Cache!
   */
  async loadProfile(
    profileId: HardwareProfileId,
    onProgress?: (fraction: number, statusText: string) => void,
  ): Promise<{ totalPoints: number; genMs: number; vramMb: number; shardCount: number; actualProfileId: HardwareProfileId }> {
    const prof = HARDWARE_PROFILES[profileId];
    if (prof.isVirtual) {
      return this.loadVirtualProfile(profileId, onProgress);
    }
    return this.loadResidentProfile(profileId, onProgress);
  }

  private async loadResidentProfile(
    profileId: HardwareProfileId,
    onProgress?: (fraction: number, statusText: string) => void,
  ): Promise<{ totalPoints: number; genMs: number; vramMb: number; shardCount: number; actualProfileId: HardwareProfileId }> {
    const epoch = ++this.genEpoch;
    this.isGenerating = true;
    this.genProgress = 0.02;
    this.customCloudLabel = null;
    this.hasPrevHiz = false;
    this.resetTimingEma();

    const prof = HARDWARE_PROFILES[profileId];
    const bpp = prof.bytesPerPoint;
    const hasPlo = bpp === 12;
    const maxStreamBytes = Math.min(
      this.device.limits.maxStorageBufferBindingSize,
      this.device.limits.maxBufferSize,
      512 * 1024 * 1024,
    );
    const maxPointsPerShard = Math.max(BATCH_SIZE, Math.floor(maxStreamBytes / 4 / BATCH_SIZE) * BATCH_SIZE);

    // Free BOTH resident shards AND any virtual octree arenas BEFORE probing/allocating
    this.destroyShards();
    this.destroyVirtualResources();
    await this.device.queue.onSubmittedWorkDone();

    // Accurate VRAM estimate including surfel buffer + G-buffer + batch headers (Claude P1 #8)
    const overheadBytes = prof.maxSurfels * SURFEL_BYTES + 64 * 1024 * 1024;
    let targetPts = prof.targetPoints;
    const neededBytes = targetPts * bpp + overheadBytes;
    if (neededBytes > 1.5 * 1024 * 1024 * 1024) {
      onProgress?.(0.05, `Probing ${(neededBytes / 1024 ** 3).toFixed(1)} GiB VRAM for ${prof.shortLabel}...`);
      const fits = await probeVramAllocation(this.device, neededBytes, Math.min(maxStreamBytes, 512 * 1024 * 1024));
      await this.device.queue.onSubmittedWorkDone();
      if (!fits) {
        targetPts = prof.fallbackPoints;
        const fitsFallback = await probeVramAllocation(this.device, targetPts * bpp + overheadBytes, Math.min(maxStreamBytes, 256 * 1024 * 1024));
        await this.device.queue.onSubmittedWorkDone();
        if (!fitsFallback) targetPts = Math.min(targetPts, 50_000_000);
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
    this.activeProfileLabel =
      targetPts === prof.targetPoints
        ? prof.shortLabel
        : `${prof.shortLabel.split(' ')[0]} ${compiled.totalPoints >= 1e9 ? `${(compiled.totalPoints / 1e9).toFixed(1)}B` : `${(compiled.totalPoints / 1e6).toFixed(0)}M`}`;

    this.batchHeaderBuf?.destroy();
    this.primTableBuf?.destroy();
    this.batchHeaderBuf = this.device.createBuffer({ label: 'batchHeaders', size: compiled.batchHeaderBuffer.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.batchHeaderBuf, 0, compiled.batchHeaderBuffer);
    this.primTableBuf = this.device.createBuffer({ label: 'primTable', size: compiled.primTableBuffer.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.primTableBuf, 0, compiled.primTableBuffer);

    this.ensureSurfelBuffer(prof.maxSurfels);

    const genParamsBuf = this.device.createBuffer({ label: 'genParams', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const newShards: ShardGpuResources[] = [];
    let generatedBatches = 0;
    const CHUNK_BATCHES = targetPts >= 500_000_000 ? 8192 : 2048;

    // Guard real shard allocations with out-of-memory error scope (Claude P1 #8)
    this.device.pushErrorScope('out-of-memory');
    for (const range of compiled.shardBatchRanges) {
      if (epoch !== this.genEpoch) break;

      const streamBytes = range.pointCount * 4;
      const phiBuf = this.device.createBuffer({ label: `s${range.shardIndex}.phi`, size: streamBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const ploBuf = hasPlo ? this.device.createBuffer({ label: `s${range.shardIndex}.plo`, size: streamBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }) : null;
      const anBuf = this.device.createBuffer({ label: `s${range.shardIndex}.an`, size: streamBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const visBytes = Math.max(64, range.batchCount * 16);
      const visListBuf = this.device.createBuffer({ label: `s${range.shardIndex}.vis`, size: visBytes, usage: GPUBufferUsage.STORAGE });
      const indirectArgsBuf = this.device.createBuffer({ label: `s${range.shardIndex}.ind`, size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
      const occListBuf = this.device.createBuffer({ label: `s${range.shardIndex}.occ`, size: visBytes, usage: GPUBufferUsage.STORAGE });
      const occIndirectBuf = this.device.createBuffer({ label: `s${range.shardIndex}.occInd`, size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
      const visListBBuf = this.device.createBuffer({ label: `s${range.shardIndex}.visB`, size: visBytes, usage: GPUBufferUsage.STORAGE });
      const indirectArgsBBuf = this.device.createBuffer({ label: `s${range.shardIndex}.indB`, size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
      const shardRangeUniform = this.device.createBuffer({ label: `s${range.shardIndex}.rng`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(shardRangeUniform, 0, new Uint32Array([range.firstBatch, range.batchCount, range.shardIndex, 0]));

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

      for (let off = 0; off < range.batchCount; off += CHUNK_BATCHES) {
        if (epoch !== this.genEpoch) break;
        const chunkN = Math.min(CHUNK_BATCHES, range.batchCount - off);
        this.device.queue.writeBuffer(genParamsBuf, 0, new Uint32Array([range.firstBatch + off, chunkN, hasPlo ? 1 : 0, 0]));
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
        onProgress?.(this.genProgress, `Materializing ${genM >= 1000 ? `${(genM / 1000).toFixed(2)}B` : `${genM.toFixed(0)}M`} / ${totStr} points (${bpp} B/pt)...`);
      }

      newShards.push({
        shardIndex: range.shardIndex,
        firstBatch: range.firstBatch,
        batchCount: range.batchCount,
        pointCount: range.pointCount,
        phiBuf, ploBuf, anBuf,
        visListBuf, indirectArgsBuf,
        occListBuf, occIndirectBuf,
        visListBBuf, indirectArgsBBuf,
        shardRangeUniform,
        cullBindGroup: null,
        retestBindGroup: null,
        rasterDepthBindGroup: null,
        rasterDepthBindGroupB: null,
        rasterIdBindGroup: null,
        rasterIdBindGroupB: null,
        splatBuildBindGroup: null,
      });
    }
    const oomErr = await this.device.popErrorScope();
    genParamsBuf.destroy();

    if (oomErr || epoch !== this.genEpoch) {
      for (const s of newShards) {
        s.phiBuf.destroy(); s.ploBuf?.destroy(); s.anBuf.destroy();
        s.visListBuf.destroy(); s.indirectArgsBuf.destroy();
        s.occListBuf.destroy(); s.occIndirectBuf.destroy();
        s.visListBBuf.destroy(); s.indirectArgsBBuf.destroy();
        s.shardRangeUniform.destroy();
      }
      if (oomErr && profileId !== 'lite') {
        return this.loadResidentProfile(profileId === 'pc-titan' ? 'pc-ultra' : 'air-m5', onProgress);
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

    return { totalPoints: this.totalPoints, genMs: this.genMs, vramMb: this.vramMb, shardCount: this.shards.length, actualProfileId: this.activeProfileId };
  }

  /**
   * Phase 2: Loads the 5.0 Billion Canonical Point 4-District HLOD Virtual Octree + GPU LRU VRAM Page Cache!
   * Boots in <150 ms by pinning L0+L1 roots, then streams L2..L4 detail pages on GPU at 50-100M+ pts/sec.
   */
  private async loadVirtualProfile(
    profileId: HardwareProfileId,
    onProgress?: (fraction: number, statusText: string) => void,
  ): Promise<{ totalPoints: number; genMs: number; vramMb: number; shardCount: number; actualProfileId: HardwareProfileId }> {
    const epoch = ++this.genEpoch;
    this.isGenerating = true;
    this.genProgress = 0.05;
    this.customCloudLabel = null;
    this.hasPrevHiz = false;
    this.resetTimingEma();

    this.destroyShards();
    this.destroyVirtualResources();
    await this.device.queue.onSubmittedWorkDone();

    const t0 = performance.now();
    onProgress?.(0.12, 'Building 5.0B-point 4-district HLOD virtual octree (610K nodes)...');
    const tree = buildVirtualOctree(5_000_000_000);
    if (epoch !== this.genEpoch) {
      return { totalPoints: this.totalPoints, genMs: 0, vramMb: this.vramMb, shardCount: 0, actualProfileId: this.activeProfileId };
    }

    // Choose adaptive GPU LRU page cache capacity based on hardware & OOM probe!
    const prof = HARDWARE_PROFILES[profileId];
    const maxStreamBytes = Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize, 512 * 1024 * 1024);
    const candidates =
      this.gpuInfo.recommendedProfile === 'pc-ultra'
        ? [131_072, 65_536, 32_768, 16_384]
        : this.gpuInfo.recommendedProfile === 'm3-max'
          ? [32_768, 16_384, 8_192]
          : this.gpuInfo.recommendedProfile === 'air-m5'
            ? [8_192, 4_096]
            : [2_048];

    let chosenSlots = candidates[candidates.length - 1];
    for (const c of candidates) {
      const bytes = c * BATCH_SIZE * 8 + 160 * 1024 * 1024;
      if (bytes <= 1.2 * 1024 * 1024 * 1024) {
        chosenSlots = c;
        break;
      }
      onProgress?.(0.22, `Probing ${(bytes / 1024 ** 3).toFixed(1)} GiB LRU page pool (${((c * BATCH_SIZE) / 1e6).toFixed(0)}M cache)...`);
      const ok = await probeVramAllocation(this.device, bytes, Math.min(maxStreamBytes, 512 * 1024 * 1024));
      await this.device.queue.onSubmittedWorkDone();
      if (ok) {
        chosenSlots = c;
        break;
      }
    }

    if (epoch !== this.genEpoch) {
      return { totalPoints: this.totalPoints, genMs: 0, vramMb: this.vramMb, shardCount: 0, actualProfileId: this.activeProfileId };
    }

    const wasmCore = getWasmCoreSync();
    const cache = new VirtualPageCache(tree, chosenSlots, wasmCore);
    this.virtualCache = cache;
    this.compiledScene = null;
    this.activeProfileId = profileId;
    this.activeBytesPerPoint = 8;
    this.activeProfileLabel = `5.0B Octree (${((chosenSlots * BATCH_SIZE) / 1e6).toFixed(0)}M LRU)`;

    // Upload static node table (39 MB) & primitive table
    this.primTableBuf?.destroy();
    this.primTableBuf = this.device.createBuffer({ label: 'virt.primTable', size: tree.primTableBuffer.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.primTableBuf, 0, tree.primTableBuffer);

    this.virtNodesBuf = this.device.createBuffer({ label: 'virt.nodes', size: tree.nodeBuffer.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.virtNodesBuf, 0, tree.nodeBuffer);

    this.virtPageTableBuf = this.device.createBuffer({ label: 'virt.pageTable', size: cache.pageTableU32.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

    this.batchHeaderBuf?.destroy();
    this.batchHeaderBuf = this.device.createBuffer({ label: 'virt.slotHeaders', size: cache.slotHeadersBuf.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

    this.virtVisListAllBuf = this.device.createBuffer({
      label: 'virt.visListAll',
      size: cache.arenaCount * ARENA_SLOTS * 16,
      usage: GPUBufferUsage.STORAGE,
    });
    this.virtIndirectAndCountersBuf = this.device.createBuffer({
      label: 'virt.indirectCounters',
      size: 72 * 4, // 16 arenas * 16B + 32B counters
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.virtReqRingBuf = this.device.createBuffer({
      label: 'virt.reqRing',
      size: MAX_VIRT_REQS * 8,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const touchBytes = Math.max(16, Math.ceil(cache.maxSlots / 32) * 4);
    this.virtTouchBitsBuf = this.device.createBuffer({
      label: 'virt.touchBits',
      size: touchBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.virtTouchReadBuf?.destroy();
    this.virtTouchReadBuf = this.device.createBuffer({
      label: 'virt.touchRead',
      size: touchBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    this.ensureSurfelBuffer(prof.maxSurfels);

    // Allocate fixed page-local SoA arenas guarded by out-of-memory error scope (P2: build bind groups AFTER popErrorScope!)
    this.device.pushErrorScope('out-of-memory');
    const rawArenas: Array<{ arenaIndex: number; slotCapacity: number; phiBuf: GPUBuffer; anBuf: GPUBuffer }> = [];
    for (let a = 0; a < cache.arenaCount; a++) {
      const slotsHere = Math.min(ARENA_SLOTS, cache.maxSlots - a * ARENA_SLOTS);
      const streamBytes = slotsHere * BATCH_SIZE * 4;
      const phiBuf = this.device.createBuffer({ label: `vArena${a}.phi`, size: streamBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const anBuf = this.device.createBuffer({ label: `vArena${a}.an`, size: streamBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      rawArenas.push({ arenaIndex: a, slotCapacity: slotsHere, phiBuf, anBuf });
    }
    const arenaOom = await this.device.popErrorScope();
    if (arenaOom) {
      for (const a of rawArenas) { a.phiBuf.destroy(); a.anBuf.destroy(); }
      this.destroyVirtualResources();
      return this.loadResidentProfile('air-m5', onProgress);
    }
    this.activeVirtGenPipeline = this.genVirtualPipeline;
    this.virtualArenas = rawArenas.map((a) => ({
      ...a,
      genBindGroup: this.device.createBindGroup({
        layout: this.genVirtualPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.virtGenParamsBuf } },
          { binding: 1, resource: { buffer: this.virtGenJobsBuf } },
          { binding: 2, resource: { buffer: this.virtNodesBuf! } },
          { binding: 3, resource: { buffer: this.primTableBuf! } },
          { binding: 4, resource: { buffer: a.phiBuf } },
          { binding: 5, resource: { buffer: this.dummyPloBuf } },
          { binding: 6, resource: { buffer: a.anBuf } },
        ],
      }),
      rasterDepthBindGroup: null,
      rasterIdBindGroup: null,
      splatBuildBindGroup: null,
    }));

    // Reserve -> Fill -> Publish order (Claude Q1a!): materialize pinned L0+L1 BEFORE publishing pageTable!
    onProgress?.(0.55, 'Materializing pinned L0/L1 bayfront overview pages on GPU...');
    const init = cache.allocateInitialPinnedPages();
    this.device.queue.writeBuffer(this.batchHeaderBuf, 0, cache.slotHeadersBuf);
    await this.dispatchVirtualFillJobs(init.jobs, true);
    this.device.queue.writeBuffer(this.virtPageTableBuf, 0, cache.pageTableU32);

    const tauF32 = new Float32Array([0.65]);
    const tauU32 = new Uint32Array(tauF32.buffer)[0];
    this.device.queue.writeBuffer(
      this.virtCullParamsBuf,
      0,
      new Uint32Array([tree.nodeCount, MAX_VIRT_REQS, ARENA_SLOTS, tauU32]),
    );

    this.totalPoints = tree.canonicalPoints;
    this.totalBatches = tree.nodeCount;
    this.vramMb =
      (cache.maxSlots * BATCH_SIZE * 8 +
        tree.nodeBuffer.byteLength +
        cache.pageTableU32.byteLength +
        cache.slotHeadersBuf.byteLength) /
      (1024 * 1024);
    this.genMs = performance.now() - t0;
    this.isGenerating = false;
    this.genProgress = 1;
    this.virtPagesInWindow = init.jobs.length;
    this.virtRateWindowStart = performance.now();
    this.ensureScreenResources();
    this.rebuildScreenDependentBindGroups();
    onProgress?.(1, `5.00B Virtual Octree ready in ${this.genMs.toFixed(0)} ms (${init.jobs.length.toLocaleString()} pinned pages)`);

    return {
      totalPoints: this.totalPoints,
      genMs: this.genMs,
      vramMb: this.vramMb,
      shardCount: this.virtualArenas.length,
      actualProfileId: this.activeProfileId,
    };
  }

  /**
   * Loads ANY single photograph + depth map (`ImageWorldGpuPayload`) as a 5.00 Billion Canonical
   * Point Virtual Octree streamed on demand through the exact same GPU LRU VRAM Page Cache,
   * LDI disocclusion synthesis, 3D micro-detail generator, 2D Gaussian Surfels & EDL pipeline!
   */
  async loadImageWorld(
    payload: ImageWorldGpuPayload,
    onProgress?: (fraction: number, statusText: string) => void,
  ): Promise<{ totalPoints: number; genMs: number; vramMb: number; shardCount: number }> {
    const epoch = ++this.genEpoch;
    this.isGenerating = true;
    this.genProgress = 0.08;
    this.customCloudLabel = `${payload.title} · 5.0B Photo World`;
    this.hasPrevHiz = false;
    this.resetTimingEma();

    this.destroyShards();
    this.destroyVirtualResources();
    await this.device.queue.onSubmittedWorkDone();

    const t0 = performance.now();
    const tree = payload.octree;
    const prof = HARDWARE_PROFILES['virtual-5b'];
    const maxStreamBytes = Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize, 512 * 1024 * 1024);

    // Choose adaptive GPU LRU page cache slots (same safe scaling from RTX 5090 down to phones!)
    const candidates =
      this.gpuInfo.recommendedProfile === 'pc-ultra'
        ? [65_536, 32_768, 16_384]
        : this.gpuInfo.recommendedProfile === 'm3-max'
          ? [32_768, 16_384, 8_192]
          : this.gpuInfo.recommendedProfile === 'air-m5'
            ? [8_192, 4_096]
            : [2_048];
    let chosenSlots = candidates[candidates.length - 1];
    for (const c of candidates) {
      const bytes = c * BATCH_SIZE * 8 + 140 * 1024 * 1024;
      if (bytes <= 1.2 * 1024 * 1024 * 1024) {
        chosenSlots = c;
        break;
      }
      const ok = await probeVramAllocation(this.device, bytes, Math.min(maxStreamBytes, 512 * 1024 * 1024));
      await this.device.queue.onSubmittedWorkDone();
      if (ok) {
        chosenSlots = c;
        break;
      }
    }
    if (epoch !== this.genEpoch) {
      return { totalPoints: this.totalPoints, genMs: 0, vramMb: this.vramMb, shardCount: 0 };
    }

    onProgress?.(0.32, `Uploading LDI photo & 16-bit depth textures (${payload.colorWidth}×${payload.colorHeight})...`);
    const cache = new VirtualPageCache(tree, chosenSlots, getWasmCoreSync());
    this.virtualCache = cache;
    this.compiledScene = null;
    this.activeProfileId = 'virtual-5b';
    this.activeBytesPerPoint = 8;
    this.activeProfileLabel = `Photo 5.0B (${payload.title.slice(0, 18)})`;

    // Upload Photo World uniform params & 3 compact GPU textures (fgColor, bgColor LDI, depthLdi RGBA32F)
    this.iwParamsBuf = this.device.createBuffer({
      label: 'iw.params',
      size: payload.paramsF32.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.iwParamsBuf, 0, payload.paramsF32 as Float32Array<ArrayBuffer>);

    this.iwFgColorTex = this.device.createTexture({
      label: 'iw.fgColor',
      size: [payload.colorWidth, payload.colorHeight, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: this.iwFgColorTex },
      payload.fgColorRgba as Uint8Array<ArrayBuffer>,
      { bytesPerRow: payload.colorWidth * 4, rowsPerImage: payload.colorHeight },
      [payload.colorWidth, payload.colorHeight, 1],
    );

    this.iwBgColorTex = this.device.createTexture({
      label: 'iw.bgColor',
      size: [payload.colorWidth, payload.colorHeight, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: this.iwBgColorTex },
      payload.bgColorRgba as Uint8Array<ArrayBuffer>,
      { bytesPerRow: payload.colorWidth * 4, rowsPerImage: payload.colorHeight },
      [payload.colorWidth, payload.colorHeight, 1],
    );

    this.iwDepthLdiTex = this.device.createTexture({
      label: 'iw.depthLdi',
      size: [payload.depthWidth, payload.depthHeight, 1],
      format: 'rgba32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: this.iwDepthLdiTex },
      payload.depthLdiF32 as Float32Array<ArrayBuffer>,
      { bytesPerRow: payload.depthWidth * 16, rowsPerImage: payload.depthHeight },
      [payload.depthWidth, payload.depthHeight, 1],
    );

    // Upload 64-byte VirtualNode octree + pageTable + slotHeaders + indirect buffers
    this.batchHeaderBuf?.destroy();
    this.batchHeaderBuf = this.device.createBuffer({
      label: 'iw.slotHeaders',
      size: cache.slotHeadersBuf.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.virtNodesBuf = this.device.createBuffer({
      label: 'iw.nodes',
      size: tree.nodeBuffer.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.virtNodesBuf, 0, tree.nodeBuffer);

    this.virtPageTableBuf = this.device.createBuffer({
      label: 'iw.pageTable',
      size: cache.pageTableU32.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.virtVisListAllBuf = this.device.createBuffer({
      label: 'iw.visListAll',
      size: cache.arenaCount * ARENA_SLOTS * 16,
      usage: GPUBufferUsage.STORAGE,
    });
    this.virtIndirectAndCountersBuf = this.device.createBuffer({
      label: 'iw.indirectCounters',
      size: 72 * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.virtReqRingBuf = this.device.createBuffer({
      label: 'iw.reqRing',
      size: MAX_VIRT_REQS * 8,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const touchBytes = Math.max(16, Math.ceil(cache.maxSlots / 32) * 4);
    this.virtTouchBitsBuf = this.device.createBuffer({
      label: 'iw.touchBits',
      size: touchBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.virtTouchReadBuf?.destroy();
    this.virtTouchReadBuf = this.device.createBuffer({
      label: 'iw.touchRead',
      size: touchBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    this.ensureSurfelBuffer(prof.maxSurfels);

    this.device.pushErrorScope('out-of-memory');
    const rawArenas: Array<{ arenaIndex: number; slotCapacity: number; phiBuf: GPUBuffer; anBuf: GPUBuffer }> = [];
    for (let a = 0; a < cache.arenaCount; a++) {
      const slotsHere = Math.min(ARENA_SLOTS, cache.maxSlots - a * ARENA_SLOTS);
      const streamBytes = slotsHere * BATCH_SIZE * 4;
      const phiBuf = this.device.createBuffer({ label: `iwArena${a}.phi`, size: streamBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const anBuf = this.device.createBuffer({ label: `iwArena${a}.an`, size: streamBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      rawArenas.push({ arenaIndex: a, slotCapacity: slotsHere, phiBuf, anBuf });
    }
    const arenaOom = await this.device.popErrorScope();
    if (arenaOom || epoch !== this.genEpoch) {
      for (const a of rawArenas) { a.phiBuf.destroy(); a.anBuf.destroy(); }
      if (epoch === this.genEpoch) {
        this.destroyVirtualResources();
        this.isGenerating = false;
        throw new Error('Insufficient VRAM for Photo World GPU page pool');
      }
      return { totalPoints: this.totalPoints, genMs: 0, vramMb: this.vramMb, shardCount: 0 };
    }

    const fgView = this.iwFgColorTex.createView();
    const bgView = this.iwBgColorTex.createView();
    const dView = this.iwDepthLdiTex.createView();
    this.activeVirtGenPipeline = this.genImageWorldPipeline;
    this.virtualArenas = rawArenas.map((a) => ({
      ...a,
      genBindGroup: this.device.createBindGroup({
        layout: this.genImageWorldPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.virtGenParamsBuf } },
          { binding: 1, resource: { buffer: this.virtGenJobsBuf } },
          { binding: 2, resource: { buffer: this.virtNodesBuf! } },
          { binding: 3, resource: { buffer: this.iwParamsBuf! } },
          { binding: 4, resource: { buffer: a.phiBuf } },
          { binding: 5, resource: { buffer: this.dummyPloBuf } },
          { binding: 6, resource: { buffer: a.anBuf } },
          { binding: 7, resource: fgView },
          { binding: 8, resource: bgView },
          { binding: 9, resource: dView },
        ],
      }),
      rasterDepthBindGroup: null,
      rasterIdBindGroup: null,
      splatBuildBindGroup: null,
    }));

    // Reserve -> Fill -> Publish pinned L0+L1 pages on GPU BEFORE publishing pageTable!
    onProgress?.(0.65, `Materializing 5.00B photo world overview pages on GPU...`);
    const init = cache.allocateInitialPinnedPages();
    this.device.queue.writeBuffer(this.batchHeaderBuf, 0, cache.slotHeadersBuf);
    await this.dispatchVirtualFillJobs(init.jobs, true);
    this.device.queue.writeBuffer(this.virtPageTableBuf, 0, cache.pageTableU32);

    const tauF32 = new Float32Array([1.15]);
    const tauU32 = new Uint32Array(tauF32.buffer)[0];
    this.device.queue.writeBuffer(
      this.virtCullParamsBuf,
      0,
      new Uint32Array([tree.nodeCount, MAX_VIRT_REQS, ARENA_SLOTS, tauU32]),
    );

    this.totalPoints = tree.canonicalPoints;
    this.totalBatches = tree.nodeCount;
    this.vramMb =
      (cache.maxSlots * BATCH_SIZE * 8 +
        tree.nodeBuffer.byteLength +
        cache.pageTableU32.byteLength +
        cache.slotHeadersBuf.byteLength +
        payload.fgColorRgba.byteLength * 2 +
        payload.depthLdiF32.byteLength) /
      (1024 * 1024);
    this.genMs = performance.now() - t0;
    this.isGenerating = false;
    this.genProgress = 1;
    this.virtPagesInWindow = init.jobs.length;
    this.virtRateWindowStart = performance.now();
    this.ensureScreenResources();
    this.rebuildScreenDependentBindGroups();
    onProgress?.(1, `${payload.title} ready in ${this.genMs.toFixed(0)} ms (5.00B canonical pts)`);

    return {
      totalPoints: this.totalPoints,
      genMs: this.genMs,
      vramMb: this.vramMb,
      shardCount: this.virtualArenas.length,
    };
  }

  private async dispatchVirtualFillJobs(jobs: VirtualPageFillJob[], waitDone: boolean): Promise<void> {
    if (jobs.length === 0 || !this.virtualCache) return;
    // Group fill jobs by arena so each arena dispatches in clean chunks <= MAX_VIRT_JOBS_PER_DISPATCH
    const byArena = new Map<number, VirtualPageFillJob[]>();
    for (const j of jobs) {
      let arr = byArena.get(j.arenaIdx);
      if (!arr) {
        arr = [];
        byArena.set(j.arenaIdx, arr);
      }
      arr.push(j);
    }

    for (const [arenaIdx, list] of byArena) {
      const arena = this.virtualArenas[arenaIdx];
      if (!arena?.genBindGroup) continue;
      for (let off = 0; off < list.length; off += MAX_VIRT_JOBS_PER_DISPATCH) {
        const chunk = list.slice(off, off + MAX_VIRT_JOBS_PER_DISPATCH);
        const jobData = new Uint32Array(chunk.length * 4);
        for (let k = 0; k < chunk.length; k++) {
          jobData[k * 4 + 0] = chunk[k].nodeIdx;
          jobData[k * 4 + 1] = chunk[k].slotIdx;
          jobData[k * 4 + 2] = chunk[k].localSlot;
          jobData[k * 4 + 3] = 0;
        }
        this.device.queue.writeBuffer(this.virtGenJobsBuf, 0, jobData);
        this.device.queue.writeBuffer(this.virtGenParamsBuf, 0, new Uint32Array([chunk.length, 0, 0, 0]));

        const enc = this.device.createCommandEncoder({ label: 'virtFill' });
        const pass = enc.beginComputePass();
        pass.setPipeline(this.activeVirtGenPipeline);
        pass.setBindGroup(0, arena.genBindGroup);
        pass.dispatchWorkgroups(chunk.length);
        pass.end();
        this.device.queue.submit([enc.finish()]);
        if (waitDone) {
          await this.device.queue.onSubmittedWorkDone();
        }
      }
    }
  }

  /**
   * Imports a real user-dropped `.las` / `.ply` / `.xyz` point cloud directly into the exact same
   * sharded 12 B/pt SoA batch storage format — properly multi-sharded & permuted for uniform Prefix LOD (Claude P1 #9)!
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
    this.resetTimingEma();
    this.destroyShards();
    this.destroyVirtualResources();
    await this.device.queue.onSubmittedWorkDone();

    const maxStreamBytes = Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize, 512 * 1024 * 1024);
    const maxBatchesPerShard = Math.min(65535, Math.max(1, Math.floor(maxStreamBytes / 4 / BATCH_SIZE)));
    const batchCount = Math.ceil(n / BATCH_SIZE);

    const batchHeaderBuffer = new ArrayBuffer(batchCount * BATCH_HEADER_STRIDE_U32 * 4);
    const bhF32 = new Float32Array(batchHeaderBuffer);
    const bhU32 = new Uint32Array(batchHeaderBuffer);

    const cpuOrigins = new Float64Array(batchCount * 3);
    const cpuExtents = new Float64Array(batchCount * 3);
    const cpuShardIdx = new Uint16Array(batchCount);
    const cpuStartInShard = new Uint32Array(batchCount);
    const cpuCounts = new Uint16Array(batchCount);

    const sceneMin: Vec3 = [Infinity, Infinity, Infinity];
    const sceneMax: Vec3 = [-Infinity, -Infinity, -Infinity];

    const shardRanges: Array<{ shardIndex: number; firstBatch: number; batchCount: number; pointCount: number }> = [];
    const newShards: ShardGpuResources[] = [];

    let firstB = 0;
    let shardIdx = 0;
    while (firstB < batchCount) {
      const cntB = Math.min(maxBatchesPerShard, batchCount - firstB);
      const startPtGlobal = firstB * BATCH_SIZE;
      const ptsInShard = Math.min(n - startPtGlobal, cntB * BATCH_SIZE);
      const phiArr = new Uint32Array(ptsInShard);
      const ploArr = new Uint32Array(ptsInShard);
      const anArr = new Uint32Array(ptsInShard);

      const wasmPacker = getWasmCoreSync();
      for (let lb = 0; lb < cntB; lb++) {
        const b = firstB + lb;
        const startGlobal = b * BATCH_SIZE;
        const startInShard = lb * BATCH_SIZE;
        const cnt = Math.min(BATCH_SIZE, n - startGlobal);
        let minX = Infinity, minY = Infinity, minZ = Infinity;
        let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
        let ex = 0.05, ey = 0.05, ez = 0.05;

        if (wasmPacker && cnt >= 64) {
          // Rust WASM SIMD128 4-wide Morton + Van der Corput prefix-LOD stratification + 20-bit pack!
          const packed = wasmPacker.packPointsSimd(
            positions.subarray(startGlobal * 3, (startGlobal + cnt) * 3),
            rgba.subarray(startGlobal * 4, (startGlobal + cnt) * 4),
            intensity.subarray(startGlobal, startGlobal + cnt),
          );
          minX = packed.min[0]; minY = packed.min[1]; minZ = packed.min[2];
          ex = packed.extent[0]; ey = packed.extent[1]; ez = packed.extent[2];
          maxX = minX + ex; maxY = minY + ey; maxZ = minZ + ez;
          phiArr.set(packed.phi, startInShard);
          ploArr.set(packed.plo, startInShard);
          anArr.set(packed.an, startInShard);
        } else {
          for (let i = 0; i < cnt; i++) {
            const p = (startGlobal + i) * 3;
            const x = positions[p], y = positions[p + 1], z = positions[p + 2];
            if (x < minX) minX = x; if (x > maxX) maxX = x;
            if (y < minY) minY = y; if (y > maxY) maxY = y;
            if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
          }
          ex = Math.max(0.05, maxX - minX);
          ey = Math.max(0.05, maxY - minY);
          ez = Math.max(0.05, maxZ - minZ);

          const stride = cnt === BATCH_SIZE ? 2657 : 1;
          for (let i = 0; i < cnt; i++) {
            const srcLocal = (i * stride) % cnt;
            const gIdx = startGlobal + srcLocal;
            const p = gIdx * 3;
            const qx = Math.min(1048575, Math.max(0, Math.round(((positions[p] - minX) / ex) * 1048575)));
            const qy = Math.min(1048575, Math.max(0, Math.round(((positions[p + 1] - minY) / ey) * 1048575)));
            const qz = Math.min(1048575, Math.max(0, Math.round(((positions[p + 2] - minZ) / ez) * 1048575)));
            const uplight = Math.min(3, Math.floor(((intensity[gIdx] ?? 180) / 255) * 3.99));
            const dst = startInShard + i;
            phiArr[dst] = (((qx >> 10) & 1023) | (((qy >> 10) & 1023) << 10) | (((qz >> 10) & 1023) << 20) | (uplight << 30)) >>> 0;
            ploArr[dst] = ((qx & 1023) | ((qy & 1023) << 10) | ((qz & 1023) << 20)) >>> 0;
            const c4 = gIdx * 4;
            anArr[dst] = packAnCpu(rgba[c4], rgba[c4 + 1], rgba[c4 + 2], 0, 0, 1, 2, rgba[c4 + 3] || 1);
          }
        }
        if (minX < sceneMin[0]) sceneMin[0] = minX; if (maxX > sceneMax[0]) sceneMax[0] = maxX;
        if (minY < sceneMin[1]) sceneMin[1] = minY; if (maxY > sceneMax[1]) sceneMax[1] = maxY;
        if (minZ < sceneMin[2]) sceneMin[2] = minZ; if (maxZ > sceneMax[2]) sceneMax[2] = maxZ;
        const spacing = Math.sqrt(Math.max(0.5, ex * ey + ey * ez + ez * ex) / Math.max(1, cnt));

        const off = b * BATCH_HEADER_STRIDE_U32;
        bhF32[off + 0] = minX; bhF32[off + 1] = minY; bhF32[off + 2] = minZ; bhU32[off + 3] = startInShard;
        bhF32[off + 4] = ex;   bhF32[off + 5] = ey;   bhF32[off + 6] = ez;   bhU32[off + 7] = cnt;
        bhF32[off + 8] = spacing;
        bhU32[off + 9] = (0 | (1 << 16)) >>> 0;
        bhU32[off + 10] = ((shardIdx & 0xff) | 0x10000) >>> 0;
        bhU32[off + 11] = 0;

        cpuOrigins[b * 3] = minX; cpuOrigins[b * 3 + 1] = minY; cpuOrigins[b * 3 + 2] = minZ;
        cpuExtents[b * 3] = ex;   cpuExtents[b * 3 + 1] = ey;   cpuExtents[b * 3 + 2] = ez;
        cpuShardIdx[b] = shardIdx; cpuStartInShard[b] = startInShard; cpuCounts[b] = cnt;
      }

      const bytes = Math.max(16, ptsInShard * 4);
      const phiBuf = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const ploBuf = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      const anBuf = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(phiBuf, 0, phiArr);
      this.device.queue.writeBuffer(ploBuf, 0, ploArr);
      this.device.queue.writeBuffer(anBuf, 0, anArr);

      const visBytes = Math.max(64, cntB * 16);
      const visListBuf = this.device.createBuffer({ size: visBytes, usage: GPUBufferUsage.STORAGE });
      const indirectArgsBuf = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
      const occListBuf = this.device.createBuffer({ size: visBytes, usage: GPUBufferUsage.STORAGE });
      const occIndirectBuf = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
      const visListBBuf = this.device.createBuffer({ size: visBytes, usage: GPUBufferUsage.STORAGE });
      const indirectArgsBBuf = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST });
      const shardRangeUniform = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(shardRangeUniform, 0, new Uint32Array([firstB, cntB, shardIdx, 0]));

      shardRanges.push({ shardIndex: shardIdx, firstBatch: firstB, batchCount: cntB, pointCount: ptsInShard });
      newShards.push({
        shardIndex: shardIdx,
        firstBatch: firstB,
        batchCount: cntB,
        pointCount: ptsInShard,
        phiBuf, ploBuf, anBuf,
        visListBuf, indirectArgsBuf,
        occListBuf, occIndirectBuf,
        visListBBuf, indirectArgsBBuf,
        shardRangeUniform,
        cullBindGroup: null,
        retestBindGroup: null,
        rasterDepthBindGroup: null,
        rasterDepthBindGroupB: null,
        rasterIdBindGroup: null,
        rasterIdBindGroupB: null,
        splatBuildBindGroup: null,
      });

      firstB += cntB;
      shardIdx++;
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
      shardBatchRanges: shardRanges,
      sceneBounds: { min: sceneMin, max: sceneMax },
    };

    this.batchHeaderBuf?.destroy();
    this.batchHeaderBuf = this.device.createBuffer({ label: 'ext.batchHeaders', size: batchHeaderBuffer.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.batchHeaderBuf, 0, batchHeaderBuffer);

    this.ensureSurfelBuffer(Math.min(n, HARDWARE_PROFILES[this.activeProfileId].maxSurfels));
    this.shards = newShards;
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
      s.occListBuf.destroy();
      s.occIndirectBuf.destroy();
      s.visListBBuf.destroy();
      s.indirectArgsBBuf.destroy();
      s.shardRangeUniform.destroy();
    }
    this.shards = [];
  }

  private destroyVirtualResources(): void {
    for (const a of this.virtualArenas) {
      a.phiBuf.destroy();
      a.anBuf.destroy();
    }
    this.virtualArenas = [];
    this.virtNodesBuf?.destroy();
    this.virtPageTableBuf?.destroy();
    this.virtVisListAllBuf?.destroy();
    this.virtIndirectAndCountersBuf?.destroy();
    this.virtReqRingBuf?.destroy();
    this.virtTouchBitsBuf?.destroy();
    this.virtTouchReadBuf?.destroy();
    this.virtNodesBuf = null;
    this.virtPageTableBuf = null;
    this.virtVisListAllBuf = null;
    this.virtIndirectAndCountersBuf = null;
    this.virtReqRingBuf = null;
    this.virtTouchBitsBuf = null;
    this.virtTouchReadBuf = null;
    try { this.virtCountersReadBuf.unmap(); } catch {}
    try { this.virtReqReadBuf.unmap(); } catch {}
    this.virtCullBindGroup = null;
    this.virtualCache = null;
    this.virtReadPending = false;
    this.iwParamsBuf?.destroy();
    this.iwFgColorTex?.destroy();
    this.iwBgColorTex?.destroy();
    this.iwDepthLdiTex?.destroy();
    this.iwParamsBuf = null;
    this.iwFgColorTex = null;
    this.iwBgColorTex = null;
    this.iwDepthLdiTex = null;
  }

  private ensureSurfelBuffer(capacity: number): void {
    if (this.surfelBuf && this.surfelCapacity >= capacity) return;
    this.surfelBuf?.destroy();
    this.surfelCapacity = capacity;
    this.surfelBuf = this.device.createBuffer({ label: 'surfels', size: capacity * SURFEL_BYTES, usage: GPUBufferUsage.STORAGE });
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
    if (w === this.width && h === this.height && this.depthBuf && this.winGbuf && this.depthTex && this.hizBuf) {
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
    this.hizBuf?.destroy();

    const pixCount = w * h;
    this.depthBuf = this.device.createBuffer({ label: 'visDepthBuf', size: pixCount * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.winGbuf = this.device.createBuffer({ label: 'winGbuf', size: pixCount * PIXEL_HIT_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });

    this.hizL1W = Math.max(1, Math.ceil(w / 4));
    this.hizL1H = Math.max(1, Math.ceil(h / 4));
    this.hizL2W = Math.max(1, Math.ceil(this.hizL1W / 4));
    this.hizL2H = Math.max(1, Math.ceil(this.hizL1H / 4));
    const l1Count = this.hizL1W * this.hizL1H;
    const l2Count = this.hizL2W * this.hizL2H;
    this.hizBuf = this.device.createBuffer({
      label: 'hizMerged',
      size: Math.max(16, (l1Count + l2Count) * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.hizParams0Buf, 0, new Uint32Array([w, h, this.hizL1W, this.hizL1H]));
    this.device.queue.writeBuffer(this.hizParams1Buf, 0, new Uint32Array([this.hizL1W, this.hizL1H, this.hizL2W, this.hizL2H, l1Count, 0, 0, 0]));

    this.hizDown0BG = this.device.createBindGroup({
      layout: this.hizDown0Pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.hizParams0Buf } },
        { binding: 1, resource: { buffer: this.depthBuf } },
        { binding: 2, resource: { buffer: this.hizBuf } },
      ],
    });
    this.hizDown1BG = this.device.createBindGroup({
      layout: this.hizDown1Pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.hizParams1Buf } },
        { binding: 1, resource: { buffer: this.hizBuf } },
      ],
    });

    this.depthTex = this.device.createTexture({ label: 'depthTex', size: [w, h], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.splatAccumTex = this.device.createTexture({ label: 'splatAccumTex', size: [w, h], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });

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
    if (!this.depthBuf || !this.winGbuf || !this.batchHeaderBuf || !this.surfelBuf || !this.hizBuf) return;

    // Resident shards
    for (const s of this.shards) {
      const plo = s.ploBuf ?? this.dummyPloBuf;
      s.cullBindGroup = this.device.createBindGroup({
        layout: this.cullPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.frameUniformBuf } },
          { binding: 1, resource: { buffer: s.shardRangeUniform } },
          { binding: 2, resource: { buffer: this.batchHeaderBuf } },
          { binding: 3, resource: { buffer: this.hizBuf } },
          { binding: 4, resource: { buffer: s.visListBuf } },
          { binding: 5, resource: { buffer: s.indirectArgsBuf } },
          { binding: 6, resource: { buffer: s.occListBuf } },
          { binding: 7, resource: { buffer: s.occIndirectBuf } },
          { binding: 8, resource: { buffer: this.cullCountersBuf } },
        ],
      });
      s.retestBindGroup = this.device.createBindGroup({
        layout: this.retestHiZPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.frameUniformBuf } },
          { binding: 1, resource: { buffer: this.batchHeaderBuf } },
          { binding: 2, resource: { buffer: s.occListBuf } },
          { binding: 3, resource: { buffer: s.occIndirectBuf } },
          { binding: 4, resource: { buffer: this.hizBuf } },
          { binding: 5, resource: { buffer: s.visListBBuf } },
          { binding: 6, resource: { buffer: s.indirectArgsBBuf } },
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
      s.rasterDepthBindGroupB = this.device.createBindGroup({
        layout: this.rasterDepthPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.frameUniformBuf } },
          { binding: 1, resource: { buffer: this.batchHeaderBuf } },
          { binding: 2, resource: { buffer: s.visListBBuf } },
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
      s.rasterIdBindGroupB = this.device.createBindGroup({
        layout: this.rasterIdPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.frameUniformBuf } },
          { binding: 1, resource: { buffer: this.batchHeaderBuf } },
          { binding: 2, resource: { buffer: s.visListBBuf } },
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

    // Virtual 5.0B Octree cull + per-arena bind groups (reuses exact same rasterDepth / rasterId / splatBuild!)
    if (
      this.virtualCache &&
      this.virtNodesBuf &&
      this.virtPageTableBuf &&
      this.virtVisListAllBuf &&
      this.virtIndirectAndCountersBuf &&
      this.virtReqRingBuf &&
      this.virtTouchBitsBuf
    ) {
      this.virtCullBindGroup = this.device.createBindGroup({
        layout: this.cullVirtualPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.frameUniformBuf } },
          { binding: 1, resource: { buffer: this.virtCullParamsBuf } },
          { binding: 2, resource: { buffer: this.virtNodesBuf } },
          { binding: 3, resource: { buffer: this.virtPageTableBuf } },
          { binding: 4, resource: { buffer: this.hizBuf } },
          { binding: 5, resource: { buffer: this.virtVisListAllBuf } },
          { binding: 6, resource: { buffer: this.virtIndirectAndCountersBuf } },
          { binding: 7, resource: { buffer: this.virtReqRingBuf } },
          { binding: 8, resource: { buffer: this.virtTouchBitsBuf } },
        ],
      });

      const arenaVisBytes = ARENA_SLOTS * 16; // 262,144 B (256-byte aligned!)
      for (const a of this.virtualArenas) {
        const visSlice = { buffer: this.virtVisListAllBuf, offset: a.arenaIndex * arenaVisBytes, size: arenaVisBytes };
        a.rasterDepthBindGroup = this.device.createBindGroup({
          layout: this.rasterDepthPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.frameUniformBuf } },
            { binding: 1, resource: { buffer: this.batchHeaderBuf } },
            { binding: 2, resource: visSlice },
            { binding: 3, resource: { buffer: a.phiBuf } },
            { binding: 4, resource: { buffer: this.dummyPloBuf } },
            { binding: 5, resource: { buffer: this.depthBuf } },
          ],
        });
        a.rasterIdBindGroup = this.device.createBindGroup({
          layout: this.rasterIdPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.frameUniformBuf } },
            { binding: 1, resource: { buffer: this.batchHeaderBuf } },
            { binding: 2, resource: visSlice },
            { binding: 3, resource: { buffer: a.phiBuf } },
            { binding: 4, resource: { buffer: this.dummyPloBuf } },
            { binding: 5, resource: { buffer: a.anBuf } },
            { binding: 6, resource: { buffer: this.depthBuf } },
            { binding: 7, resource: { buffer: this.winGbuf } },
          ],
        });
        a.splatBuildBindGroup = this.device.createBindGroup({
          layout: this.splatBuildPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.frameUniformBuf } },
            { binding: 1, resource: { buffer: this.splatParamsBuf } },
            { binding: 2, resource: { buffer: this.batchHeaderBuf } },
            { binding: 3, resource: visSlice },
            { binding: 4, resource: { buffer: a.phiBuf } },
            { binding: 5, resource: { buffer: this.dummyPloBuf } },
            { binding: 6, resource: { buffer: a.anBuf } },
            { binding: 7, resource: { buffer: this.surfelBuf } },
            { binding: 8, resource: { buffer: this.splatIndirectBuf } },
          ],
        });
      }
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

    for (const poly of doc.polylines) {
      const col = hexToRgba(CAD_LAYER_COLORS[poly.layer] ?? '#38bdf8', 0.96);
      for (let i = 0; i + 1 < poly.points.length; i++) pushSeg(poly.points[i], poly.points[i + 1], col);
      if (poly.closed && poly.points.length > 2) pushSeg(poly.points[poly.points.length - 1], poly.points[0], col);
    }

    if (activeDraftPoints.length > 0) {
      const col: [number, number, number, number] = [0.22, 0.96, 0.88, 1.0];
      for (let i = 0; i + 1 < activeDraftPoints.length; i++) pushSeg(activeDraftPoints[i], activeDraftPoints[i + 1], col);
      if (hoverSnapPos) pushSeg(activeDraftPoints[activeDraftPoints.length - 1], hoverSnapPos, [0.98, 0.85, 0.35, 0.92]);
    }

    for (const d of doc.distances) {
      pushSeg(d.a, d.b, [0.98, 0.84, 0.24, 1.0]);
      const elbow: Vec3 = [d.b[0], d.b[1], d.a[2]];
      pushSeg(d.a, elbow, [0.98, 0.84, 0.24, 0.38]);
      pushSeg(elbow, d.b, [0.25, 0.92, 0.98, 0.65]);
    }

    for (const c of doc.clearances) {
      const col: [number, number, number, number] = c.status === 'PASS' ? [0.22, 0.94, 0.58, 1.0] : [0.98, 0.32, 0.32, 1.0];
      pushSeg(c.groundPoint, c.topPoint, col);
      const r = 0.38;
      pushSeg([c.topPoint[0] - r, c.topPoint[1], c.topPoint[2]], [c.topPoint[0] + r, c.topPoint[1], c.topPoint[2]], col);
      pushSeg([c.groundPoint[0] - r, c.groundPoint[1], c.groundPoint[2]], [c.groundPoint[0] + r, c.groundPoint[1], c.groundPoint[2]], col);
    }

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
      pushSeg(activePlane.origin, add3(activePlane.origin, scale3(activePlane.normal, 2.5)), [0.98, 0.94, 0.45, 0.95]);
    }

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
      this.overlayVertBuf = this.device.createBuffer({ size: this.overlayCapFloats * 4, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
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
    const worldUp: Vec3 = Math.abs(camera.pitch) > Math.PI * 0.485 ? [-Math.cos(camera.yaw), -Math.sin(camera.yaw), 0] : [0, 0, 1];

    const relTarget = sub3(camera.target, eye);
    const viewRel = mat4LookAt([0, 0, 0], relTarget, worldUp);
    const proj =
      camera.projection === 'orthographic'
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

    const viewWorld = mat4LookAt(eye, camera.target, worldUp);
    const vpWorld = mat4Multiply(proj, viewWorld);
    const planes = extractFrustumPlanesWebGPU(vpWorld);

    const prof = HARDWARE_PROFILES[this.activeProfileId];
    const projScaleY = (this.height * 0.5) / Math.tan(camera.fovRad * 0.5);
    const tSec = (now - this.startTime) * 0.001;

    // Complete Hi-Z invalidation key (slice + clipBox + lod + profile + style — Claude P0 #4!)
    const stateKey = [
      this.genEpoch,
      config.renderStyle,
      config.lodEnabled ? 1 : 0,
      config.sliceEnabled ? 1 : 0,
      config.sliceAxis,
      config.slicePos.toFixed(2),
      config.sliceHalfThick.toFixed(2),
      config.clipEnabled ? 1 : 0,
      config.clipBox.min.map((v) => v.toFixed(1)).join(','),
      config.clipBox.max.map((v) => v.toFixed(1)).join(','),
    ].join('|');
    if (stateKey !== this.prevStateKey) {
      this.hasPrevHiz = false;
      this.prevStateKey = stateKey;
      this.resetTimingEma();
    }

    const camJump = Math.hypot(eye[0] - this.prevCamPos[0], eye[1] - this.prevCamPos[1], eye[2] - this.prevCamPos[2]);
    const hizActive = config.hizEnabled && config.renderStyle === 'points' && this.hasPrevHiz && camJump < 4.0;

    // Rotating non-zero 16-bit frameTag stored in PixelHit.uplight[16..31] -> skips 41 MB clearBuffer(winGbuf)!
    this.frameCounter++;
    const frameTag = ((this.frameCounter % 65534) + 1) & 0xffff;
    this.lastFrameTag = frameTag;

    // Pack FrameUniforms (exact 480 bytes)
    this.frameF32.set(vpRel, 0);
    this.frameF32.set(invVpRel, 16);
    this.frameF32.set(this.prevVpRel, 32);
    for (let p = 0; p < 6; p++) this.frameF32.set(planes[p], 48 + p * 4);
    this.frameF32[72] = eye[0]; this.frameF32[73] = eye[1]; this.frameF32[74] = eye[2]; this.frameF32[75] = tSec;
    this.frameF32[76] = this.prevCamPos[0]; this.frameF32[77] = this.prevCamPos[1]; this.frameF32[78] = this.prevCamPos[2]; this.frameF32[79] = hizActive ? 1.0 : 0.0;
    this.frameF32[80] = config.utmOrigin[0]; this.frameF32[81] = config.utmOrigin[1]; this.frameF32[82] = config.utmOrigin[2]; this.frameF32[83] = config.simulateFloat32Jitter ? 1.0 : 0.0;
    this.frameF32[84] = this.width; this.frameF32[85] = this.height; this.frameF32[86] = projScaleY; this.frameF32[87] = prof.lodDensity;

    const photoExtFlag = this.iwFgColorTex !== null || this.customCloudLabel !== null ? 0x100 : 0;
    this.frameU32[88] = ((COLOR_MODE_MAP[config.colorMode] ?? 0) | photoExtFlag | (frameTag << 16)) >>> 0;
    this.frameU32[89] = config.edlEnabled ? 1 : 0;
    this.frameU32[90] = config.lodEnabled ? 1 : 0;
    this.frameU32[91] = config.holeFillEnabled ? 1 : 0;

    this.frameU32[92] = config.sliceEnabled ? 1 : 0;
    this.frameU32[93] = config.sliceAxis === 'x' ? 0 : 1;
    this.frameU32[94] = this.totalBatches;
    this.frameU32[95] = activePlane ? 1 : 0;

    this.frameF32[96] = config.slicePos; this.frameF32[97] = config.sliceHalfThick; this.frameF32[98] = config.edlStrength; this.frameF32[99] = this.activeBytesPerPoint === 12 ? 1.0 : 0.0;
    this.frameF32[100] = activePlane ? activePlane.origin[0] : 0; this.frameF32[101] = activePlane ? activePlane.origin[1] : 0; this.frameF32[102] = activePlane ? activePlane.origin[2] : 0; this.frameF32[103] = 0.06;
    this.frameF32[104] = activePlane ? activePlane.normal[0] : 0; this.frameF32[105] = activePlane ? activePlane.normal[1] : 0; this.frameF32[106] = activePlane ? activePlane.normal[2] : 1; this.frameF32[107] = 0;
    this.frameF32[108] = config.clipBox.min[0]; this.frameF32[109] = config.clipBox.min[1]; this.frameF32[110] = config.clipBox.min[2]; this.frameF32[111] = config.clipEnabled ? 1.0 : 0.0;
    this.frameF32[112] = config.clipBox.max[0]; this.frameF32[113] = config.clipBox.max[1]; this.frameF32[114] = config.clipBox.max[2]; this.frameF32[115] = 0;
    this.frameU32[116] = this.hizL1W; this.frameU32[117] = this.hizL1H; this.frameU32[118] = this.hizL2W; this.frameU32[119] = this.hizL2H;

    this.device.queue.writeBuffer(this.frameUniformBuf, 0, this.frameUniformCpu);

    const overlayVertCount = this.buildOverlayGeometry(doc, activeDraftPoints, hoverSnapPos, activePlane, config);
    const enc = this.device.createCommandEncoder({ label: 'frame' });
    const swapView = this.context.getCurrentTexture().createView();

    const isVirtual = this.virtualCache !== null && this.virtualArenas.length > 0;
    const hasScene = isVirtual || this.shards.length > 0;
    const recordTs = this.hasTimestamps && !this.tsPending && (this.frameCounter % 4 === 0) && hasScene && config.renderStyle === 'points';
    const recordSplatTs = this.hasTimestamps && !this.tsPending && (this.frameCounter % 4 === 0) && hasScene && config.renderStyle === 'surfels';
    let didRetest = false;

    const tsW = (b: number, e: number) =>
      recordTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, beginningOfPassWriteIndex: b, endOfPassWriteIndex: e } } : {};

    if (frameTag === 1) {
      this.needWinGbufClear = true;
    }
    if (hasScene && this.depthBuf && this.winGbuf && this.depthTex && this.splatAccumTex) {
      // ONLY clear depthBuf (5 MB); clear winGbuf on first rendered frame of each 65,534-frame cycle (Phase 3 P2!)
      enc.clearBuffer(this.depthBuf);
      if (this.needWinGbufClear) {
        enc.clearBuffer(this.winGbuf);
        this.needWinGbufClear = false;
      }

      if (isVirtual && this.virtualCache && this.virtCullBindGroup && this.virtIndirectAndCountersBuf && this.virtTouchBitsBuf) {
        // ============ 5.0B VIRTUAL OCTREE + GPU LRU CACHE PATH ============
        const initVirtInd = new Uint32Array(72);
        for (let a = 0; a < 16; a++) {
          initVirtInd[a * 4 + 1] = 1;
          initVirtInd[a * 4 + 2] = 1;
        }
        this.device.queue.writeBuffer(this.virtIndirectAndCountersBuf, 0, initVirtInd);
        enc.clearBuffer(this.virtTouchBitsBuf);

        const cPass = enc.beginComputePass({ label: 'cullVirtual', ...(recordSplatTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, beginningOfPassWriteIndex: 0 } } : tsW(0, 1)) });
        cPass.setPipeline(this.cullVirtualPipeline);
        cPass.setBindGroup(0, this.virtCullBindGroup);
        cPass.dispatchWorkgroups(Math.ceil(this.virtualCache.tree.nodeCount / 256));
        cPass.end();

        if (config.renderStyle === 'surfels' && this.surfelBuf && this.splatRenderBindGroup && this.splatResolveBindGroup) {
          this.hasPrevHiz = false;
          this.encodeSurfelPasses(enc, swapView, prof.maxSurfels, recordSplatTs, true);
        } else if (this.resolveBindGroup) {
          const rdPass = enc.beginComputePass({ label: 'vRasterDepth', ...tsW(2, 3) });
          rdPass.setPipeline(this.rasterDepthPipeline);
          for (const a of this.virtualArenas) {
            if (!a.rasterDepthBindGroup) continue;
            rdPass.setBindGroup(0, a.rasterDepthBindGroup);
            rdPass.dispatchWorkgroupsIndirect(this.virtIndirectAndCountersBuf, a.arenaIndex * 16);
          }
          rdPass.end();

          // Unconditional 2-level Hi-Z pyramid (< 0.08 ms)
          if (this.hizDown0BG && this.hizDown1BG) {
            const h0 = enc.beginComputePass({ label: 'hiz0', ...(recordTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, beginningOfPassWriteIndex: 4 } } : {}) });
            h0.setPipeline(this.hizDown0Pipeline);
            h0.setBindGroup(0, this.hizDown0BG);
            h0.dispatchWorkgroups(Math.ceil(this.hizL1W / 8), Math.ceil(this.hizL1H / 8));
            h0.end();

            const h1 = enc.beginComputePass({ label: 'hiz1', ...(recordTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, endOfPassWriteIndex: 5 } } : {}) });
            h1.setPipeline(this.hizDown1Pipeline);
            h1.setBindGroup(0, this.hizDown1BG);
            h1.dispatchWorkgroups(Math.ceil(this.hizL2W / 8), Math.ceil(this.hizL2H / 8));
            h1.end();

            this.prevVpRel.set(vpRel);
            this.prevCamPos = [eye[0], eye[1], eye[2]];
            this.hasPrevHiz = true;
          }

          const riPass = enc.beginComputePass({ label: 'vRasterId', ...tsW(8, 9) });
          riPass.setPipeline(this.rasterIdPipeline);
          for (const a of this.virtualArenas) {
            if (!a.rasterIdBindGroup) continue;
            riPass.setBindGroup(0, a.rasterIdBindGroup);
            riPass.dispatchWorkgroupsIndirect(this.virtIndirectAndCountersBuf, a.arenaIndex * 16);
          }
          riPass.end();

          const resPass = enc.beginRenderPass({
            label: 'resolve',
            colorAttachments: [{ view: swapView, clearValue: { r: 0.04, g: 0.06, b: 0.12, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: this.depthTex.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
            ...tsW(10, 11),
          });
          resPass.setPipeline(this.resolvePipeline);
          resPass.setBindGroup(0, this.resolveBindGroup);
          resPass.draw(3);
          resPass.end();
        }

        // Async non-blocking LRU request & touch readback every 2 frames
        if (
          !this.virtReadPending &&
          (this.frameCounter % 2 === 0) &&
          this.virtReqRingBuf &&
          this.virtTouchReadBuf &&
          this.virtCountersReadBuf.mapState === 'unmapped' &&
          this.virtReqReadBuf.mapState === 'unmapped' &&
          this.virtTouchReadBuf.mapState === 'unmapped'
        ) {
          enc.copyBufferToBuffer(this.virtIndirectAndCountersBuf, 64 * 4, this.virtCountersReadBuf, 0, 32);
          enc.copyBufferToBuffer(this.splatIndirectBuf, 0, this.virtCountersReadBuf, 32, 16);
          enc.copyBufferToBuffer(this.virtReqRingBuf, 0, this.virtReqReadBuf, 0, MAX_VIRT_REQS * 8);
          enc.copyBufferToBuffer(this.virtTouchBitsBuf, 0, this.virtTouchReadBuf, 0, this.virtTouchReadBuf.size);
          this.virtReadPending = true;
        }
      } else {
        // ============ RESIDENT TIERS (Lite 10M .. Titan 2.0B + 2-Phase Hi-Z!) ============
        enc.clearBuffer(this.cullCountersBuf);
        const initIndirect = new Uint32Array([0, 1, 1, 0]);
        for (const s of this.shards) {
          this.device.queue.writeBuffer(s.indirectArgsBuf, 0, initIndirect);
          this.device.queue.writeBuffer(s.occIndirectBuf, 0, initIndirect);
          this.device.queue.writeBuffer(s.indirectArgsBBuf, 0, initIndirect);
        }

        // PASS 1: Frustum + Slice + Untiled Sub-Batch LOD + Phase-1 Temporal Hi-Z
        const cullPass = enc.beginComputePass({
          label: 'cull',
          ...(recordSplatTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, beginningOfPassWriteIndex: 0 } } : tsW(0, 1)),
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
          this.encodeSurfelPasses(enc, swapView, prof.maxSurfels, recordSplatTs, false);
        } else if (this.resolveBindGroup) {
          // PASS 2: Depth Rasterization (Phase-A visible list)
          const rdPass = enc.beginComputePass({ label: 'rasterDepthA', ...tsW(2, 3) });
          rdPass.setPipeline(this.rasterDepthPipeline);
          for (const s of this.shards) {
            if (!s.rasterDepthBindGroup) continue;
            rdPass.setBindGroup(0, s.rasterDepthBindGroup);
            rdPass.dispatchWorkgroupsIndirect(s.indirectArgsBuf, 0);
          }
          rdPass.end();

          // PASS 3: Unconditional 2-Level Conservative MIN Hi-Z Pyramid of CURRENT depthBuf
          if (this.hizDown0BG && this.hizDown1BG) {
            const h0 = enc.beginComputePass({ label: 'hiz0', ...(recordTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, beginningOfPassWriteIndex: 4 } } : {}) });
            h0.setPipeline(this.hizDown0Pipeline);
            h0.setBindGroup(0, this.hizDown0BG);
            h0.dispatchWorkgroups(Math.ceil(this.hizL1W / 8), Math.ceil(this.hizL1H / 8));
            h0.end();

            const h1 = enc.beginComputePass({ label: 'hiz1', ...(recordTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, endOfPassWriteIndex: 5 } } : {}) });
            h1.setPipeline(this.hizDown1Pipeline);
            h1.setBindGroup(0, this.hizDown1BG);
            h1.dispatchWorkgroups(Math.ceil(this.hizL2W / 8), Math.ceil(this.hizL2H / 8));
            h1.end();
          }

          // PASS 4: Phase-2 Current-Frame Hi-Z Retest & Disoccluded Depth Fill (ZERO orbit popping!)
          if (hizActive) {
            didRetest = true;
            const rtPass = enc.beginComputePass({ label: 'retestHiZ', ...(recordTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, beginningOfPassWriteIndex: 6 } } : {}) });
            rtPass.setPipeline(this.retestHiZPipeline);
            for (const s of this.shards) {
              if (!s.retestBindGroup) continue;
              rtPass.setBindGroup(0, s.retestBindGroup);
              rtPass.dispatchWorkgroupsIndirect(s.occIndirectBuf, 0);
            }
            rtPass.end();

            const rdBPass = enc.beginComputePass({ label: 'rasterDepthB', ...(recordTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, endOfPassWriteIndex: 7 } } : {}) });
            rdBPass.setPipeline(this.rasterDepthPipeline);
            for (const s of this.shards) {
              if (!s.rasterDepthBindGroupB) continue;
              rdBPass.setBindGroup(0, s.rasterDepthBindGroupB);
              rdBPass.dispatchWorkgroupsIndirect(s.indirectArgsBBuf, 0);
            }
            rdBPass.end();
          }

          this.prevVpRel.set(vpRel);
          this.prevCamPos = [eye[0], eye[1], eye[2]];
          this.hasPrevHiz = true;

          // PASS 5: Visibility ID + Winner G-Buffer (skips every batch with wonDepth == 0!)
          const riPass = enc.beginComputePass({ label: 'rasterId', ...tsW(8, 9) });
          riPass.setPipeline(this.rasterIdPipeline);
          for (const s of this.shards) {
            if (!s.rasterIdBindGroup) continue;
            riPass.setBindGroup(0, s.rasterIdBindGroup);
            riPass.dispatchWorkgroupsIndirect(s.indirectArgsBuf, 0);
            if (hizActive && s.rasterIdBindGroupB) {
              riPass.setBindGroup(0, s.rasterIdBindGroupB);
              riPass.dispatchWorkgroupsIndirect(s.indirectArgsBBuf, 0);
            }
          }
          riPass.end();

          // PASS 6: Fullscreen Resolve (EDL + Solarpunk Twilight Show + Mirror Lagoon)
          const resPass = enc.beginRenderPass({
            label: 'resolve',
            colorAttachments: [{ view: swapView, clearValue: { r: 0.04, g: 0.06, b: 0.12, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: this.depthTex.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
            ...tsW(10, 11),
          });
          resPass.setPipeline(this.resolvePipeline);
          resPass.setBindGroup(0, this.resolveBindGroup);
          resPass.draw(3);
          resPass.end();
        }

        if (!this.countersPending && (this.frameCounter % 4 === 1)) {
          enc.copyBufferToBuffer(this.cullCountersBuf, 0, this.countersReadBuf, 0, 32);
          enc.copyBufferToBuffer(this.splatIndirectBuf, 0, this.countersReadBuf, 32, 16);
          this.countersPending = true;
        }
      }

      // CAD Vector Overlay
      if (overlayVertCount > 0) {
        const ovPass = enc.beginRenderPass({
          label: 'cadOverlay',
          colorAttachments: [{ view: swapView, loadOp: 'load', storeOp: 'store' }],
          depthStencilAttachment: { view: this.depthTex.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
        });
        ovPass.setPipeline(this.overlayPipeline);
        ovPass.setBindGroup(0, this.overlayBindGroup);
        ovPass.setVertexBuffer(0, this.overlayVertBuf, 0, overlayVertCount * 7 * 4);
        ovPass.draw(overlayVertCount);
        ovPass.end();
      }

      if ((recordTs || recordSplatTs) && this.tsQuerySet && this.tsResolveBuf && this.tsReadBuf) {
        enc.resolveQuerySet(this.tsQuerySet, 0, 12, this.tsResolveBuf, 0);
        enc.copyBufferToBuffer(this.tsResolveBuf, 0, this.tsReadBuf, 0, 12 * 8);
        this.tsPending = true;
      }
    } else {
      const clearPass = enc.beginRenderPass({
        colorAttachments: [{ view: swapView, clearValue: { r: 0.06, g: 0.08, b: 0.16, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      });
      clearPass.end();
    }

    this.device.queue.submit([enc.finish()]);

    // Async resident counter readback
    if (!isVirtual && this.countersPending && this.countersReadBuf.mapState === 'unmapped') {
      void this.countersReadBuf.mapAsync(GPUMapMode.READ).then(() => {
        const data = new Uint32Array(this.countersReadBuf.getMappedRange());
        this.lastVisibleBatches = data[0];
        this.lastDrawnPoints = data[1] * 64; // u32 scaled /64 -> handles up to 274B drawn points!
        this.lastFarBatches = data[2];
        this.lastNearBatches = data[3];
        this.lastHizCulledBatches = data[4];
        this.lastSurfelCount = data[9];
        this.countersReadBuf.unmap();
        this.countersPending = false;
      }).catch(() => { this.countersPending = false; });
    }

    // Async virtual LRU pager + counter readback
    if (
      isVirtual &&
      this.virtReadPending &&
      this.virtCountersReadBuf.mapState === 'unmapped' &&
      this.virtReqReadBuf.mapState === 'unmapped' &&
      this.virtTouchReadBuf &&
      this.virtTouchReadBuf.mapState === 'unmapped'
    ) {
      const cacheRef = this.virtualCache!;
      const curFrame = this.frameCounter;
      const touchReadRef = this.virtTouchReadBuf;
      const epochSnap = this.genEpoch;
      void Promise.all([
        this.virtCountersReadBuf.mapAsync(GPUMapMode.READ),
        this.virtReqReadBuf.mapAsync(GPUMapMode.READ),
        touchReadRef.mapAsync(GPUMapMode.READ),
      ]).then(() => {
        if (epochSnap !== this.genEpoch || this.virtualCache !== cacheRef) {
          try { this.virtCountersReadBuf.unmap(); } catch {}
          try { this.virtReqReadBuf.unmap(); } catch {}
          try { touchReadRef.unmap(); } catch {}
          this.virtReadPending = false;
          return;
        }
        const cData = new Uint32Array(this.virtCountersReadBuf.getMappedRange());
        this.lastVisibleBatches = cData[0];
        this.lastDrawnPoints = cData[1] * 64;
        this.lastFarBatches = cData[2];
        this.lastNearBatches = cData[3];
        this.lastHizCulledBatches = cData[4];
        const reqCount = Math.min(MAX_VIRT_REQS, cData[5]);
        this.lastSurfelCount = cData[9];

        const reqCopy = new Uint32Array(this.virtReqReadBuf.getMappedRange()).slice(0, reqCount * 2);
        const touchCopy = new Uint32Array(touchReadRef.getMappedRange()).slice();

        this.virtCountersReadBuf.unmap();
        this.virtReqReadBuf.unmap();
        touchReadRef.unmap();
        this.virtReadPending = false;

        // O(1) LRU touch + top-SSE sibling-group allocation/eviction (accelerated by Rust WASM when active!)
        const { jobs, dirtyNodes } = cacheRef.tickFromGpu(touchCopy, reqCopy, reqCount, 384, curFrame);
        if (jobs.length > 0 && this.batchHeaderBuf) {
          // Write updated slot headers (only newly allocated slots!)
          for (const j of jobs) {
            const byteOff = j.slotIdx * BATCH_HEADER_STRIDE_U32 * 4;
            this.device.queue.writeBuffer(this.batchHeaderBuf, byteOff, cacheRef.slotHeadersBuf, byteOff, BATCH_HEADER_STRIDE_U32 * 4);
          }
          // Materialize points into the newly allocated VRAM slots BEFORE flipping pageTable bits!
          void this.dispatchVirtualFillJobs(jobs, false);
          this.virtPagesInWindow += jobs.length;
        }
        // Phase 3 P0-2 fix: ALWAYS upload dirty pageTable entries whenever dirtyNodes.length > 0 (even when jobs.length === 0!)
        if (dirtyNodes.length > 0 && this.virtPageTableBuf) {
          if (dirtyNodes.length <= 128) {
            const tmp = new Uint32Array(1);
            for (const nId of dirtyNodes) {
              tmp[0] = cacheRef.pageTableU32[nId];
              this.device.queue.writeBuffer(this.virtPageTableBuf, nId * 4, tmp);
            }
          } else {
            let minN = dirtyNodes[0], maxN = dirtyNodes[0];
            for (const nId of dirtyNodes) {
              if (nId < minN) minN = nId;
              if (nId > maxN) maxN = nId;
            }
            if (maxN - minN < 32768) {
              this.device.queue.writeBuffer(
                this.virtPageTableBuf,
                minN * 4,
                cacheRef.pageTableU32.subarray(minN, maxN + 1),
              );
            } else {
              this.device.queue.writeBuffer(this.virtPageTableBuf, 0, cacheRef.pageTableU32);
            }
          }
        }
        const elapsed = performance.now() - this.virtRateWindowStart;
        if (elapsed >= 500) {
          this.virtPagesInPerSec = Math.round((this.virtPagesInWindow * 1000) / elapsed);
          this.virtPagesInWindow = 0;
          this.virtRateWindowStart = performance.now();
        }
      }).catch(() => {
        try { this.virtCountersReadBuf.unmap(); } catch {}
        try { this.virtReqReadBuf.unmap(); } catch {}
        try { touchReadRef.unmap(); } catch {}
        this.virtReadPending = false;
      });
    }

    // Async 12-slot per-pass GPU timestamp readback
    if (this.tsPending && this.tsReadBuf && this.tsReadBuf.mapState === 'unmapped') {
      const wasPoints = config.renderStyle === 'points';
      const retestFlag = didRetest;
      void this.tsReadBuf.mapAsync(GPUMapMode.READ).then(() => {
        const big = new BigUint64Array(this.tsReadBuf!.getMappedRange());
        const diffMs = (a: number, b: number) => {
          const ns = Number(big[b] - big[a]);
          return ns > 0 && ns < 500_000_000 ? ns * 1e-6 : 0;
        };
        let totalMs = 0;
        if (wasPoints) {
          const cull = diffMs(0, 1);
          const depth = diffMs(2, 3);
          const hiz = diffMs(4, 5);
          const retestDepth = retestFlag ? diffMs(6, 7) : 0;
          const id = diffMs(8, 9);
          const resolve = diffMs(10, 11);
          totalMs = diffMs(0, 11);
          if (totalMs <= 0) totalMs = cull + depth + hiz + retestDepth + id + resolve;
          this.passMs = { cull, depth, hiz, retestDepth, id, resolve };
        } else {
          totalMs = diffMs(0, 11);
        }
        if (totalMs > 0 && totalMs < 500) {
          this.rawGpuPassMs = totalMs;
          this.lastGpuPassMs = this.lastGpuPassMs < 0 ? totalMs : this.lastGpuPassMs * 0.75 + totalMs * 0.25;
        }
        this.tsReadBuf!.unmap();
        this.tsPending = false;
      }).catch(() => { this.tsPending = false; });
    }

    const wasm = getWasmCoreSync();
    return {
      profileId: this.activeProfileId,
      profileLabel: this.customCloudLabel ? `Imported · ${this.customCloudLabel}` : this.activeProfileLabel || prof.shortLabel,
      gpuName: this.gpuInfo.displayLabel,
      renderStyle: config.renderStyle,
      bytesPerPoint: this.activeBytesPerPoint,
      hasSubgroups: this.hasSubgroups,
      hasWasmSimd: wasm?.hasSimd128 ?? false,
      wasmActive: wasm !== null,
      hizEnabled: config.hizEnabled,
      isVirtual,
      canonicalPoints: isVirtual && this.virtualCache ? this.virtualCache.tree.canonicalPoints : this.totalPoints,
      cachedPages: isVirtual && this.virtualCache ? this.virtualCache.cachedPages : this.totalBatches,
      maxCachePages: isVirtual && this.virtualCache ? this.virtualCache.maxSlots : this.totalBatches,
      totalVirtualNodes: isVirtual && this.virtualCache ? this.virtualCache.tree.nodeCount : this.totalBatches,
      pagedInTotal: isVirtual && this.virtualCache ? this.virtualCache.pagedInTotal : 0,
      evictedTotal: isVirtual && this.virtualCache ? this.virtualCache.evictedTotal : 0,
      pagesInPerSec: isVirtual ? this.virtPagesInPerSec : 0,
      fps: this.smoothFps,
      frameMs: this.smoothFrameMs,
      gpuPassMs: this.lastGpuPassMs,
      rawGpuPassMs: this.rawGpuPassMs,
      passMs: { ...this.passMs },
      lastPickMs: this.lastPickMs,
      totalPoints: isVirtual && this.virtualCache ? this.virtualCache.cachedPages * BATCH_SIZE : this.totalPoints,
      drawnPoints: this.lastDrawnPoints,
      visibleBatches: this.lastVisibleBatches,
      hizCulledBatches: config.hizEnabled ? this.lastHizCulledBatches : 0,
      totalBatches: this.totalBatches,
      farBatches: this.lastFarBatches,
      nearBatches: this.lastNearBatches,
      shardCount: isVirtual ? this.virtualArenas.length : this.shards.length,
      vramMb: this.vramMb,
      surfelCount: config.renderStyle === 'surfels' ? this.lastSurfelCount : 0,
      lodEnabled: config.lodEnabled,
      genMs: this.genMs,
      isGenerating: this.isGenerating,
      genProgress: this.genProgress,
    };
  }

  private encodeSurfelPasses(
    enc: GPUCommandEncoder,
    swapView: GPUTextureView,
    maxSurfels: number,
    recordTs: boolean,
    isVirtual: boolean,
  ): void {
    this.device.queue.writeBuffer(this.splatIndirectBuf, 0, new Uint32Array([6, 0, 0, 0]));
    const estVisible = Math.max(1, this.lastDrawnPoints || this.totalPoints);
    const strideScale = Math.max(1, Math.ceil(estVisible / Math.max(1, maxSurfels)));
    this.device.queue.writeBuffer(this.splatParamsBuf, 0, new Uint32Array([maxSurfels, strideScale, 0, 0]));

    const buildPass = enc.beginComputePass({ label: 'splatBuild' });
    buildPass.setPipeline(this.splatBuildPipeline);
    if (isVirtual && this.virtIndirectAndCountersBuf) {
      for (const a of this.virtualArenas) {
        if (!a.splatBuildBindGroup) continue;
        buildPass.setBindGroup(0, a.splatBuildBindGroup);
        buildPass.dispatchWorkgroupsIndirect(this.virtIndirectAndCountersBuf, a.arenaIndex * 16);
      }
    } else {
      for (const s of this.shards) {
        if (!s.splatBuildBindGroup) continue;
        buildPass.setBindGroup(0, s.splatBuildBindGroup);
        buildPass.dispatchWorkgroupsIndirect(s.indirectArgsBuf, 0);
      }
    }
    buildPass.end();

    const sdPass = enc.beginRenderPass({
      label: 'splatDepth',
      colorAttachments: [],
      depthStencilAttachment: { view: this.depthTex!.createView(), depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    sdPass.setPipeline(this.splatDepthPipeline);
    sdPass.setBindGroup(0, this.splatRenderBindGroup!);
    sdPass.drawIndirect(this.splatIndirectBuf, 0);
    sdPass.end();

    const saPass = enc.beginRenderPass({
      label: 'splatAccum',
      colorAttachments: [{ view: this.splatAccumTex!.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: this.depthTex!.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
    });
    saPass.setPipeline(this.splatAccumPipeline);
    saPass.setBindGroup(0, this.splatRenderBindGroup!);
    saPass.drawIndirect(this.splatIndirectBuf, 0);
    saPass.end();

    const sresPass = enc.beginRenderPass({
      label: 'splatResolve',
      colorAttachments: [{ view: swapView, clearValue: { r: 0.04, g: 0.06, b: 0.12, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      ...(recordTs && this.tsQuerySet ? { timestampWrites: { querySet: this.tsQuerySet, endOfPassWriteIndex: 11 } } : {}),
    });
    sresPass.setPipeline(this.splatResolvePipeline);
    sresPass.setBindGroup(0, this.splatResolveBindGroup!);
    sresPass.draw(3);
    sresPass.end();
  }

  /**
   * Zero-Pass GPU Cursor Picking: reads a 9x9 patch (2.5 KB) directly from `winGbuf`,
   * filtering by `frameTag` (safe without winGbuf clear!) and reporting honest per-batch quantization precision!
   */
  async pickAtAsync(clientOffsetX: number, clientOffsetY: number): Promise<PickHit | null> {
    if (this.pickBusy || !this.winGbuf || this.width < 4 || this.height < 4 || (this.shards.length === 0 && this.virtualArenas.length === 0)) {
      return null;
    }
    const dpr = this.width / Math.max(1, this.canvas.clientWidth || this.width);
    const cx = Math.floor(clientOffsetX * dpr);
    const cy = Math.floor(clientOffsetY * dpr);
    if (cx < 0 || cx >= this.width || cy < 0 || cy >= this.height) return null;

    this.pickBusy = true;
    const expectedTag = this.lastFrameTag;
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
          const uplightW = u32[i8 + 2];
          if (id === 0 || ((uplightW >>> 16) & 0xffff) !== expectedTag) continue;
          const dx = x0 + c - cx;
          const dy = y0 + r - cy;
          const d2 = dx * dx + dy * dy;
          if (d2 < bestDist2) {
            bestDist2 = d2;
            const an = u32[i8 + 1];
            const batchOrSlot = (id - 1) >>> 13;
            let maxExt = 8.0;
            if (this.virtualCache && batchOrSlot < this.virtualCache.maxSlots) {
              const o = batchOrSlot * BATCH_HEADER_STRIDE_U32;
              maxExt = Math.max(
                this.virtualCache.slotHeadersF32[o + 4],
                this.virtualCache.slotHeadersF32[o + 5],
                this.virtualCache.slotHeadersF32[o + 6],
              );
            } else if (this.compiledScene && batchOrSlot < this.compiledScene.batchCount) {
              maxExt = Math.max(
                this.compiledScene.cpuExtents[batchOrSlot * 3],
                this.compiledScene.cpuExtents[batchOrSlot * 3 + 1],
                this.compiledScene.cpuExtents[batchOrSlot * 3 + 2],
              );
            }
            const denom = this.activeBytesPerPoint === 12 ? 1048575 : 1024;
            const precisionMm = (maxExt / denom) * 1000;
            bestHit = {
              pointIndex: id - 1,
              position: [f32[i8 + 4], f32[i8 + 5], f32[i8 + 6]],
              normal: decodeOctNormal10Cpu(an),
              pointClass: unpackAsprsCpu(an),
              pointIntensity: unpackIntensityCpu(an, uplightW & 3),
              materialId: (an >>> 25) & 15,
              precisionMm,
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
   * GPU Point Query across BOTH Resident shards (`Lite`..`Titan 2.0B`) AND Virtual 5.0B LRU Cache slots!
   */
  async queryPointsAsync(
    mode: 'radius' | 'slice-x' | 'slice-y',
    center: Vec3,
    radiusOrHalfThick: number,
    maxPoints = 2400,
  ): Promise<GpuPointSample> {
    const empty: GpuPointSample = { xyz: [], normals: [], classes: [], intensities: [], count: 0, queryMs: 0 };
    if (this.queryBusy || !this.batchHeaderBuf) return empty;
    const isVirtual = this.virtualCache !== null && this.virtualArenas.length > 0;
    if (!isVirtual && (!this.compiledScene || this.shards.length === 0)) return empty;

    this.queryBusy = true;
    const t0 = performance.now();
    try {
      const r = radiusOrHalfThick;
      const arenaOrShardCount = isVirtual ? this.virtualArenas.length : this.shards.length;
      const byBucket: number[][] = Array.from({ length: arenaOrShardCount }, () => []);

      if (isVirtual && this.virtualCache) {
        const vc = this.virtualCache;
        const sf = vc.slotHeadersF32;
        for (let s = 0; s < vc.maxSlots; s++) {
          // Cut-only queries (Claude P0-4): skip coarse parents whose children are all resident!
          if (!vc.isOnActiveCut(s)) continue;
          const o = s * BATCH_HEADER_STRIDE_U32;
          const ox = sf[o], oy = sf[o + 1], oz = sf[o + 2];
          const mx = ox + sf[o + 4], my = oy + sf[o + 5], mz = oz + sf[o + 6];
          let hit = false;
          if (mode === 'radius') {
            const cx = Math.max(ox, Math.min(center[0], mx));
            const cy = Math.max(oy, Math.min(center[1], my));
            const cz = Math.max(oz, Math.min(center[2], mz));
            hit = (cx - center[0]) ** 2 + (cy - center[1]) ** 2 + (cz - center[2]) ** 2 <= r * r;
          } else if (mode === 'slice-x') {
            hit = mx >= center[0] - r && ox <= center[0] + r;
          } else {
            hit = my >= center[1] - r && oy <= center[1] + r;
          }
          if (hit) byBucket[Math.floor(s / ARENA_SLOTS)].push(s);
        }
      } else if (this.compiledScene) {
        const sc = this.compiledScene;
        for (let b = 0; b < sc.batchCount; b++) {
          const ox = sc.cpuOrigins[b * 3], oy = sc.cpuOrigins[b * 3 + 1], oz = sc.cpuOrigins[b * 3 + 2];
          const mx = ox + sc.cpuExtents[b * 3], my = oy + sc.cpuExtents[b * 3 + 1], mz = oz + sc.cpuExtents[b * 3 + 2];
          let hit = false;
          if (mode === 'radius') {
            const cx = Math.max(ox, Math.min(center[0], mx));
            const cy = Math.max(oy, Math.min(center[1], my));
            const cz = Math.max(oz, Math.min(center[2], mz));
            hit = (cx - center[0]) ** 2 + (cy - center[1]) ** 2 + (cz - center[2]) ** 2 <= r * r;
          } else if (mode === 'slice-x') {
            hit = mx >= center[0] - r && ox <= center[0] + r;
          } else {
            hit = my >= center[1] - r && oy <= center[1] + r;
          }
          if (hit) byBucket[sc.cpuShardIdx[b]].push(b);
        }
      }

      const totalCand = byBucket.reduce((a, arr) => a + arr.length, 0);
      if (totalCand === 0) return empty;

      const cap = Math.min(MAX_QUERY_OUT, maxPoints);
      const estPts = totalCand * BATCH_SIZE;
      const stepStride = Math.max(1, Math.floor(estPts / (cap * 6)));
      const modeCode = mode === 'radius' ? 0 : mode === 'slice-x' ? 1 : 2;
      let submitted = false;

      const encClear = this.device.createCommandEncoder();
      encClear.clearBuffer(this.queryCountBuf);
      this.device.queue.submit([encClear.finish()]);

      for (let bi = 0; bi < arenaOrShardCount; bi++) {
        const cands = byBucket[bi];
        if (cands.length === 0) continue;
        const take = Math.min(cands.length, 1024);
        const candArr = new Uint32Array(take);
        const pickStep = cands.length / take;
        for (let k = 0; k < take; k++) candArr[k] = cands[Math.floor(k * pickStep)];
        this.device.queue.writeBuffer(this.queryCandBuf, 0, candArr);

        const qBuf = new ArrayBuffer(32);
        const qF = new Float32Array(qBuf);
        const qU = new Uint32Array(qBuf);
        qF[0] = center[0]; qF[1] = center[1]; qF[2] = center[2]; qF[3] = r;
        qU[4] = modeCode; qU[5] = take; qU[6] = cap;
        qU[7] = (stepStride & 65535) | ((this.activeBytesPerPoint === 12 ? 1 : 0) << 16);
        this.device.queue.writeBuffer(this.queryParamsBuf, 0, qBuf);

        const phiBuf = isVirtual ? this.virtualArenas[bi].phiBuf : this.shards[bi].phiBuf;
        const ploBuf = isVirtual ? this.dummyPloBuf : (this.shards[bi].ploBuf ?? this.dummyPloBuf);
        const anBuf = isVirtual ? this.virtualArenas[bi].anBuf : this.shards[bi].anBuf;

        const bg = this.device.createBindGroup({
          layout: this.queryPipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: this.queryParamsBuf } },
            { binding: 1, resource: { buffer: this.batchHeaderBuf } },
            { binding: 2, resource: { buffer: this.queryCandBuf } },
            { binding: 3, resource: { buffer: phiBuf } },
            { binding: 4, resource: { buffer: ploBuf } },
            { binding: 5, resource: { buffer: anBuf } },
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

      await Promise.all([this.queryCountReadBuf.mapAsync(GPUMapMode.READ), this.queryReadBuf.mapAsync(GPUMapMode.READ)]);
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

  async export3dgsPlyAsync(maxSplats = 4000, utmOrigin: Vec3 = [548542.184, 4183841.642, 2.9]): Promise<Blob> {
    const sample = await this.queryPointsAsync('radius', [0, 12, 16], 160, Math.min(maxSplats, MAX_QUERY_OUT));
    const n = sample.count;
    const wasm = getWasmCoreSync();
    if (wasm && n > 0) {
      const bin = wasm.build3dgsPlyBinary(sample.xyz, sample.normals, sample.intensities, utmOrigin);
      if (bin) return new Blob([bin as unknown as ArrayBuffer], { type: 'application/octet-stream' });
    }
    const header = [
      'ply',
      'format ascii 1.0',
      'comment Surfel-initialized 3DGS PLY (SH0, untrained) exported from Pure WebGPU LiDAR Workbench by Eric Levin',
      `element vertex ${n}`,
      'property float x', 'property float y', 'property float z',
      'property float nx', 'property float ny', 'property float nz',
      'property float f_dc_0', 'property float f_dc_1', 'property float f_dc_2',
      'property float opacity',
      'property float scale_0', 'property float scale_1', 'property float scale_2',
      'property float rot_0', 'property float rot_1', 'property float rot_2', 'property float rot_3',
      'end_header',
    ];
    const SH_C0 = 0.28209479177387814;
    const lines = [...header];
    const logDisk = Math.log(0.18).toFixed(4);
    const logThin = Math.log(0.004).toFixed(4);
    const logitOp = (2.2).toFixed(4);

    for (let i = 0; i < n; i++) {
      const x = sample.xyz[i * 3], y = sample.xyz[i * 3 + 1], z = sample.xyz[i * 3 + 2];
      const nx = sample.normals[i * 3], ny = sample.normals[i * 3 + 1], nz = sample.normals[i * 3 + 2];
      let qw = 1 + nz, qx = -ny, qy = nx, qz = 0;
      const ql = Math.hypot(qw, qx, qy, qz);
      if (ql < 1e-5) { qw = 0; qx = 1; qy = 0; qz = 0; }
      else { qw /= ql; qx /= ql; qy /= ql; qz /= ql; }
      const inten = Math.max(0.15, Math.min(1.0, sample.intensities[i] / 255));
      const f0 = ((0.72 * inten - 0.5) / SH_C0).toFixed(4);
      const f1 = ((0.62 * inten - 0.5) / SH_C0).toFixed(4);
      const f2 = ((0.50 * inten - 0.5) / SH_C0).toFixed(4);
      lines.push(`${x.toFixed(4)} ${y.toFixed(4)} ${z.toFixed(4)} ${nx.toFixed(4)} ${ny.toFixed(4)} ${nz.toFixed(4)} ${f0} ${f1} ${f2} ${logitOp} ${logDisk} ${logDisk} ${logThin} ${qw.toFixed(4)} ${qx.toFixed(4)} ${qy.toFixed(4)} ${qz.toFixed(4)}`);
    }
    return new Blob([lines.join('\n') + '\n'], { type: 'application/octet-stream' });
  }

  dispose(): void {
    this.destroyShards();
    this.destroyVirtualResources();
    this.batchHeaderBuf?.destroy();
    this.primTableBuf?.destroy();
    this.depthBuf?.destroy();
    this.winGbuf?.destroy();
    this.hizBuf?.destroy();
    this.hizParams0Buf.destroy();
    this.hizParams1Buf.destroy();
    this.dummyPloBuf.destroy();
    this.virtCullParamsBuf.destroy();
    this.virtGenParamsBuf.destroy();
    this.virtGenJobsBuf.destroy();
    this.virtCountersReadBuf.destroy();
    this.virtReqReadBuf.destroy();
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
