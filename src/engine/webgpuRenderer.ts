import {
  type AABB,
  type ConstructionPlane,
  type Vec3,
  add3,
  extractFrustumPlanes,
  scale3,
} from './math';
import { type PointCloudData, selectVisibleLODChunks } from './octree';
import { type CadCamera } from './camera';
import { type CadDocument, CAD_LAYER_COLORS } from './cadTools';
import {
  type ColorMode,
  type FrameTelemetry,
  type IPointCloudRenderer,
  type PickHit,
  type RenderConfig,
} from './rendererTypes';
import {
  WGSL_CLEAR_BUFFERS,
  WGSL_COMPUTE_COLOR_ID,
  WGSL_COMPUTE_DEPTH,
  WGSL_GENERATE_SOMA,
  WGSL_OVERLAY,
  WGSL_RESOLVE_EDL,
} from './webgpuShaders';

const COLOR_MODE_UINT: Record<ColorMode, number> = {
  rgb: 0,
  elevation: 1,
  intensity: 2,
  classification: 3,
  'plane-deviation': 4,
};

const MAX_WG_X = 65535;
const WG_SIZE = 256;
const MAX_BATCH_PTS = MAX_WG_X * WG_SIZE; // 16,776,960 points per dispatch
const MAX_BATCH_SLOTS = 256;
const BATCH_SLOT_STRIDE = 256; // WebGPU minUniformBufferOffsetAlignment

function hexToRgba(hex: string, alpha = 1): [number, number, number, number] {
  const h = hex.replace('#', '');
  const n = parseInt(h, 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, alpha];
}

export async function isWebGpuSupported(): Promise<{ supported: boolean; reason?: string }> {
  if (typeof navigator === 'undefined' || !navigator.gpu) {
    return { supported: false, reason: 'navigator.gpu is unavailable in this browser' };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return { supported: false, reason: 'No WebGPU hardware adapter found' };
    return { supported: true };
  } catch (err) {
    return { supported: false, reason: err instanceof Error ? err.message : String(err) };
  }
}

/**
 * Pure WebGPU Compute-Shader Software Point-Cloud Rasterizer (Schütz et al. 2021/2022):
 * - Eliminates hardware 2x2 quad overshading on 1-pixel LiDAR points
 * - Compact 16-byte/point coalesced vec4<u32> storage buffer (up to 50M points in VRAM)
 * - GPU procedural generator dispatches 10M–50M SoMa LiDAR points directly into VRAM in <40 ms
 * - Zero-pass 32-bit GPU picking via tiny 17x17 storage readback from the visibility buffer
 */
export class WebGpuPointCloudRenderer implements IPointCloudRenderer {
  readonly backend = 'webgpu' as const;
  readonly maxSupportedPoints: number;
  readonly adapterName: string;

  private device: GPUDevice;
  private context: GPUCanvasContext;

  private clearPipeline: GPUComputePipeline;
  private depthPipeline: GPUComputePipeline;
  private colorPipeline: GPUComputePipeline;
  private genPipeline: GPUComputePipeline;
  private resolvePipeline: GPURenderPipeline;
  private overlayLinePipeline: GPURenderPipeline;
  private overlayPointPipeline: GPURenderPipeline;

  private depthBgl: GPUBindGroupLayout;
  private colorBgl: GPUBindGroupLayout;
  private clearBgl: GPUBindGroupLayout;
  private resolveBgl: GPUBindGroupLayout;
  private genBgl: GPUBindGroupLayout;
  private overlayBgl: GPUBindGroupLayout;

  private uniformBuf: GPUBuffer;
  private batchBuf: GPUBuffer;
  private overlayBuf: GPUBuffer;
  private overlayBufCapacity = 0;

  private pointsBuf: GPUBuffer | null = null;
  private pointsCount = 0;
  private gpuGenerated = false;
  private gpuBounds: AABB = { min: [-46, -27, -1.0], max: [46, 27, 17.5] };

  private depthBuf: GPUBuffer | null = null;
  private colorBuf: GPUBuffer | null = null;
  private pickIdBuf: GPUBuffer | null = null;
  private fbWidth = 0;
  private fbHeight = 0;

  // Bind groups rebuilt when framebuffer or point buffer changes
  private clearBg: GPUBindGroup | null = null;
  private depthBg: GPUBindGroup | null = null;
  private colorBg: GPUBindGroup | null = null;
  private resolveBg: GPUBindGroup | null = null;
  private overlayBg: GPUBindGroup;

  // Reusable staging buffers for zero-pass 17x17 GPU picking
  private pickWindowStaging: GPUBuffer;
  private pickPointStaging: GPUBuffer;
  private pickInFlight = false;

  private cloud: PointCloudData | null = null;
  private lastChunks: ReturnType<typeof selectVisibleLODChunks>['chunks'] = [];
  private lastDrawStats = { visibleNodes: 0, culledNodes: 0, totalDrawn: 0 };

  private fpsFrames = 0;
  private fpsLastTime = performance.now();
  private currentFps = 60;
  private lastFrameMs = 1.5;
  private lastPickMs = 0.25;
  private disposed = false;

  private constructor(
    readonly canvas: HTMLCanvasElement,
    device: GPUDevice,
    context: GPUCanvasContext,
    format: GPUTextureFormat,
    maxSupportedPoints: number,
    adapterName: string,
  ) {
    this.device = device;
    this.context = context;
    this.maxSupportedPoints = maxSupportedPoints;
    this.adapterName = adapterName;

    // Uniform buffer: 3 mat4 (192B) + 8 vec4 (128B) + 1 vec4<u32> (16B) = 336B -> align to 384B
    this.uniformBuf = device.createBuffer({
      label: 'mach9.frameUniforms',
      size: 384,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.batchBuf = device.createBuffer({
      label: 'mach9.batchUniforms',
      size: MAX_BATCH_SLOTS * BATCH_SLOT_STRIDE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.overlayBufCapacity = 65536 * 28;
    this.overlayBuf = device.createBuffer({
      label: 'mach9.overlayVerts',
      size: this.overlayBufCapacity,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    // 17 rows x 17 cols x 4 bytes = 1,156 bytes (aligned to 17 rows x 256B or tight 17*68=1156B)
    this.pickWindowStaging = device.createBuffer({
      label: 'mach9.pickWindowStaging',
      size: 17 * 17 * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this.pickPointStaging = device.createBuffer({
      label: 'mach9.pickPointStaging',
      size: 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    // Bind group layouts
    this.clearBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    this.depthBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    });

    this.colorBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    });

    this.genBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });

    this.resolveBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.overlayBgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
      ],
    });

    this.overlayBg = device.createBindGroup({
      layout: this.overlayBgl,
      entries: [{ binding: 0, resource: { buffer: this.uniformBuf } }],
    });

    // Compile WGSL compute & render pipelines
    this.clearPipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.clearBgl] }),
      compute: { module: device.createShaderModule({ code: WGSL_CLEAR_BUFFERS }), entryPoint: 'cs_clear' },
    });

    this.depthPipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.depthBgl] }),
      compute: { module: device.createShaderModule({ code: WGSL_COMPUTE_DEPTH }), entryPoint: 'cs_depth' },
    });

    this.colorPipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.colorBgl] }),
      compute: { module: device.createShaderModule({ code: WGSL_COMPUTE_COLOR_ID }), entryPoint: 'cs_color' },
    });

    this.genPipeline = device.createComputePipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.genBgl] }),
      compute: { module: device.createShaderModule({ code: WGSL_GENERATE_SOMA }), entryPoint: 'cs_generate' },
    });

    const resolveMod = device.createShaderModule({ code: WGSL_RESOLVE_EDL });
    this.resolvePipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.resolveBgl] }),
      vertex: { module: resolveMod, entryPoint: 'vs_main' },
      fragment: { module: resolveMod, entryPoint: 'fs_main', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
    });

    const overlayMod = device.createShaderModule({ code: WGSL_OVERLAY });
    const overlayLayout = device.createPipelineLayout({ bindGroupLayouts: [this.overlayBgl] });
    const overlayBuffers: GPUVertexBufferLayout[] = [{
      arrayStride: 28,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x4' },
      ],
    }];
    const blendState: GPUBlendState = {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };

    this.overlayLinePipeline = device.createRenderPipeline({
      layout: overlayLayout,
      vertex: { module: overlayMod, entryPoint: 'vs_overlay', buffers: overlayBuffers },
      fragment: { module: overlayMod, entryPoint: 'fs_overlay', targets: [{ format, blend: blendState }] },
      primitive: { topology: 'line-list' },
    });

    this.overlayPointPipeline = device.createRenderPipeline({
      layout: overlayLayout,
      vertex: { module: overlayMod, entryPoint: 'vs_overlay', buffers: overlayBuffers },
      fragment: { module: overlayMod, entryPoint: 'fs_overlay', targets: [{ format, blend: blendState }] },
      primitive: { topology: 'point-list' },
    });
  }

  static async create(canvas: HTMLCanvasElement): Promise<WebGpuPointCloudRenderer> {
    if (!navigator.gpu) {
      throw new Error('WebGPU is not supported in this browser.');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('No WebGPU GPU adapter available.');
    }

    // Request up to 900 MB single storage buffer binding so we can run 50M points (800 MB) cleanly!
    const targetBytes = 900 * 1024 * 1024;
    const maxStorage = Math.min(adapter.limits.maxStorageBufferBindingSize, targetBytes);
    const maxBuffer = Math.min(adapter.limits.maxBufferSize, targetBytes);

    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: maxStorage,
        maxBufferSize: maxBuffer,
      },
    });

    const context = canvas.getContext('webgpu');
    if (!context) {
      device.destroy();
      throw new Error('Failed to acquire WebGPU canvas context.');
    }

    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'opaque' });

    const maxPtsByVram = Math.floor(Math.min(maxStorage, maxBuffer) / 16);
    const maxSupportedPoints = Math.min(50_000_000, Math.max(2_500_000, maxPtsByVram));

    const info = (adapter as any).info;
    const adapterName = info?.description || info?.architecture || info?.vendor || 'WebGPU Compute';

    return new WebGpuPointCloudRenderer(canvas, device, context, format, maxSupportedPoints, adapterName);
  }

  /** Upload a CPU spatial-octree point cloud into the compact 16-byte/pt vec4<u32> WebGPU buffer */
  uploadPointCloud(cloud: PointCloudData): void {
    this.cloud = cloud;
    this.gpuGenerated = false;
    const n = Math.min(cloud.count, this.maxSupportedPoints);
    this.pointsCount = n;

    if (this.pointsBuf) this.pointsBuf.destroy();
    const byteSize = Math.max(16, n * 16);
    this.pointsBuf = this.device.createBuffer({
      label: 'mach9.pointsStorage',
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });

    // Pack in 500k-point chunks to keep peak JS temporary RAM tiny (~8 MB)
    const CHUNK = 500_000;
    const tmpU32 = new Uint32Array(CHUNK * 4);
    const tmpF32 = new Float32Array(tmpU32.buffer);
    const pos = cloud.positions;
    const rgba = cloud.rgba;
    const inten = cloud.intensity;

    for (let start = 0; start < n; start += CHUNK) {
      const len = Math.min(CHUNK, n - start);
      for (let i = 0; i < len; i++) {
        const src = start + i;
        const p3 = src * 3;
        const c4 = src * 4;
        const o4 = i * 4;
        tmpF32[o4] = pos[p3];
        tmpF32[o4 + 1] = pos[p3 + 1];
        tmpF32[o4 + 2] = pos[p3 + 2];

        const r6 = (rgba[c4] * 63 + 127) / 255 | 0;
        const g6 = (rgba[c4 + 1] * 63 + 127) / 255 | 0;
        const b6 = (rgba[c4 + 2] * 63 + 127) / 255 | 0;
        const cls5 = rgba[c4 + 3] & 31;
        const i8 = inten[src] & 255;
        tmpU32[o4 + 3] = r6 | (g6 << 6) | (b6 << 12) | (cls5 << 18) | (i8 << 23);
      }
      this.device.queue.writeBuffer(this.pointsBuf, start * 16, tmpU32.buffer, 0, len * 16);
    }

    this.rebuildBindGroups();
  }

  /**
   * Generate 10M – 50M SoMa Corridor LiDAR points directly inside GPU VRAM via WGSL Compute!
   * Runs in ~15–45 ms with zero JS ArrayBuffer allocation!
   */
  async generateGpuPointCloud(targetPoints: number): Promise<{ count: number; genMs: number; vramMb: number }> {
    const t0 = performance.now();
    const n = Math.min(Math.max(1_000_000, Math.floor(targetPoints)), this.maxSupportedPoints);

    if (this.pointsBuf) this.pointsBuf.destroy();
    this.pointsCount = n;
    this.gpuGenerated = true;
    this.pointsBuf = this.device.createBuffer({
      label: `mach9.gpuPoints.${n}`,
      size: n * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    const genBg = this.device.createBindGroup({
      layout: this.genBgl,
      entries: [
        { binding: 0, resource: { buffer: this.batchBuf, size: 16 } },
        { binding: 1, resource: { buffer: this.pointsBuf } },
      ],
    });

    const batchCpu = new Uint32Array(MAX_BATCH_SLOTS * (BATCH_SLOT_STRIDE / 4));
    const batches: Array<{ slot: number; workgroups: number }> = [];
    let offset = 0;
    let slot = 0;
    while (offset < n && slot < MAX_BATCH_SLOTS) {
      const cnt = Math.min(MAX_BATCH_PTS, n - offset);
      const u32Base = slot * (BATCH_SLOT_STRIDE / 4);
      batchCpu[u32Base] = offset;
      batchCpu[u32Base + 1] = cnt;
      batchCpu[u32Base + 2] = n;
      batchCpu[u32Base + 3] = 0;
      batches.push({ slot, workgroups: Math.ceil(cnt / WG_SIZE) });
      offset += cnt;
      slot++;
    }
    this.device.queue.writeBuffer(this.batchBuf, 0, batchCpu.buffer, 0, slot * BATCH_SLOT_STRIDE);

    const enc = this.device.createCommandEncoder({ label: 'mach9.genSomaGpu' });
    const pass = enc.beginComputePass();
    pass.setPipeline(this.genPipeline);
    for (const b of batches) {
      pass.setBindGroup(0, genBg, [b.slot * BATCH_SLOT_STRIDE]);
      pass.dispatchWorkgroups(b.workgroups);
    }
    pass.end();
    this.device.queue.submit([enc.finish()]);
    await this.device.queue.onSubmittedWorkDone();

    this.rebuildBindGroups();
    const genMs = performance.now() - t0;
    return { count: n, genMs, vramMb: Number(((n * 16) / (1024 * 1024)).toFixed(1)) };
  }

  private ensureFramebuffers(width: number, height: number): void {
    if (this.fbWidth === width && this.fbHeight === height && this.depthBuf) return;
    this.fbWidth = width;
    this.fbHeight = height;

    if (this.depthBuf) this.depthBuf.destroy();
    if (this.colorBuf) this.colorBuf.destroy();
    if (this.pickIdBuf) this.pickIdBuf.destroy();

    const pixelBytes = Math.max(4, width * height * 4);
    this.depthBuf = this.device.createBuffer({
      label: 'mach9.swDepthBuf',
      size: pixelBytes,
      usage: GPUBufferUsage.STORAGE,
    });
    this.colorBuf = this.device.createBuffer({
      label: 'mach9.swColorBuf',
      size: pixelBytes,
      usage: GPUBufferUsage.STORAGE,
    });
    this.pickIdBuf = this.device.createBuffer({
      label: 'mach9.swPickIdBuf',
      size: pixelBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    this.rebuildBindGroups();
  }

  private rebuildBindGroups(): void {
    if (!this.depthBuf || !this.colorBuf || !this.pickIdBuf) return;

    this.clearBg = this.device.createBindGroup({
      layout: this.clearBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.depthBuf } },
        { binding: 2, resource: { buffer: this.colorBuf } },
        { binding: 3, resource: { buffer: this.pickIdBuf } },
      ],
    });

    this.resolveBg = this.device.createBindGroup({
      layout: this.resolveBgl,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.depthBuf } },
        { binding: 2, resource: { buffer: this.colorBuf } },
      ],
    });

    if (this.pointsBuf) {
      this.depthBg = this.device.createBindGroup({
        layout: this.depthBgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this.pointsBuf } },
          { binding: 2, resource: { buffer: this.depthBuf } },
          { binding: 3, resource: { buffer: this.batchBuf, size: 16 } },
        ],
      });

      this.colorBg = this.device.createBindGroup({
        layout: this.colorBgl,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuf } },
          { binding: 1, resource: { buffer: this.pointsBuf } },
          { binding: 2, resource: { buffer: this.depthBuf } },
          { binding: 3, resource: { buffer: this.colorBuf } },
          { binding: 4, resource: { buffer: this.pickIdBuf } },
          { binding: 5, resource: { buffer: this.batchBuf, size: 16 } },
        ],
      });
    }
  }

  render(
    camera: CadCamera,
    config: RenderConfig,
    doc: CadDocument,
    activeDraftPoints: Vec3[],
    hoverSnapPos: Vec3 | null,
    activePlane: ConstructionPlane | null,
  ): FrameTelemetry {
    const t0 = performance.now();
    if (this.disposed) {
      return this.buildTelemetry();
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const height = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));

    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    this.ensureFramebuffers(width, height);

    const aspect = width / height;
    const { view, proj, vp } = camera.getViewProjection(aspect);
    const eye = camera.getEyePosition();

    // Build compute dispatch batches:
    // - Uploaded CPU octree cloud: per-node frustum-culled LOD chunks
    // - GPU-generated 10M–50M cloud: full-speed contiguous progressive prefix up to pointBudget
    const batchCpu = new Uint32Array(MAX_BATCH_SLOTS * (BATCH_SLOT_STRIDE / 4));
    const batches: Array<{ slot: number; workgroups: number }> = [];
    let totalDrawn = 0;

    if (!this.gpuGenerated && this.cloud) {
      const frustumPlanes = extractFrustumPlanes(vp);
      const sel = selectVisibleLODChunks(
        this.cloud,
        frustumPlanes,
        eye,
        height,
        camera.fovRad,
        config.pointBudget,
        config.clipEnabled && !config.clipInvert ? config.clipBox : null,
      );
      this.lastChunks = sel.chunks;
      this.lastDrawStats = {
        visibleNodes: sel.visibleNodes,
        culledNodes: sel.culledNodes,
        totalDrawn: sel.totalDrawn,
      };
      let slot = 0;
      for (let i = 0; i < sel.chunks.length && slot < MAX_BATCH_SLOTS; i++) {
        const ch = sel.chunks[i];
        const u32Base = slot * (BATCH_SLOT_STRIDE / 4);
        batchCpu[u32Base] = ch.node.offset;
        batchCpu[u32Base + 1] = ch.drawCount;
        batchCpu[u32Base + 2] = this.pointsCount;
        batchCpu[u32Base + 3] = 0;
        batches.push({ slot, workgroups: Math.ceil(ch.drawCount / WG_SIZE) });
        totalDrawn += ch.drawCount;
        slot++;
      }
    } else if (this.pointsCount > 0) {
      const budget = Math.min(this.pointsCount, Math.max(250_000, config.pointBudget));
      let offset = 0;
      let slot = 0;
      while (offset < budget && slot < MAX_BATCH_SLOTS) {
        const cnt = Math.min(MAX_BATCH_PTS, budget - offset);
        const u32Base = slot * (BATCH_SLOT_STRIDE / 4);
        batchCpu[u32Base] = offset;
        batchCpu[u32Base + 1] = cnt;
        batchCpu[u32Base + 2] = this.pointsCount;
        batchCpu[u32Base + 3] = 0;
        batches.push({ slot, workgroups: Math.ceil(cnt / WG_SIZE) });
        offset += cnt;
        slot++;
      }
      totalDrawn = budget;
      this.lastChunks = [];
      this.lastDrawStats = {
        visibleNodes: batches.length,
        culledNodes: 0,
        totalDrawn: budget,
      };
    }

    // Write FrameUniforms (384 bytes)
    const uF32 = new Float32Array(96);
    const uU32 = new Uint32Array(uF32.buffer);
    uF32.set(view, 0);
    uF32.set(proj, 16);
    uF32.set(vp, 32);
    uF32.set([width, height, config.pointSize, dpr], 48);
    const bounds = this.gpuGenerated ? this.gpuBounds : (this.cloud?.bounds ?? this.gpuBounds);
    uF32.set([bounds.min[2], bounds.max[2], config.edlStrength, config.edlRadius], 52);
    uF32.set([config.utmOrigin[0], config.utmOrigin[1], config.utmOrigin[2], config.simulateFloat32Jitter ? 1 : 0], 56);
    uF32.set([config.clipBox.min[0], config.clipBox.min[1], config.clipBox.min[2], config.clipEnabled ? 1 : 0], 60);
    uF32.set([config.clipBox.max[0], config.clipBox.max[1], config.clipBox.max[2], config.clipInvert ? 1 : 0], 64);
    uF32.set([config.sliceEnabled ? 1 : 0, config.sliceAxis === 'x' ? 0 : 1, config.slicePos, config.sliceHalfThick], 68);
    if (activePlane) {
      uF32.set([activePlane.origin[0], activePlane.origin[1], activePlane.origin[2], 1], 72);
      uF32.set([activePlane.normal[0], activePlane.normal[1], activePlane.normal[2], camera.projection === 'orthographic' ? 1 : 0], 76);
    } else {
      uF32.set([0, 0, 0, 0], 72);
      uF32.set([0, 0, 1, camera.projection === 'orthographic' ? 1 : 0], 76);
    }
    uU32[80] = this.pointsCount;
    uU32[81] = COLOR_MODE_UINT[config.colorMode];
    uU32[82] = config.classMask >>> 0;
    uU32[83] = config.edlEnabled ? 1 : 0;

    this.device.queue.writeBuffer(this.uniformBuf, 0, uF32.buffer, 0, 384);
    if (batches.length > 0) {
      this.device.queue.writeBuffer(this.batchBuf, 0, batchCpu.buffer, 0, batches.length * BATCH_SLOT_STRIDE);
    }

    // Build CAD overlay vertex arrays
    const { lineVerts, pointVerts } = this.buildOverlayBatch(config, doc, activeDraftPoints, hoverSnapPos, activePlane, camera.activePivot);
    const totalFloats = lineVerts.length + pointVerts.length;
    if (totalFloats > 0) {
      const neededBytes = totalFloats * 4;
      if (neededBytes > this.overlayBufCapacity) {
        this.overlayBuf.destroy();
        this.overlayBufCapacity = Math.max(neededBytes * 2, 65536 * 28);
        this.overlayBuf = this.device.createBuffer({
          label: 'mach9.overlayVerts',
          size: this.overlayBufCapacity,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        });
      }
      const combined = new Float32Array(totalFloats);
      combined.set(lineVerts, 0);
      combined.set(pointVerts, lineVerts.length);
      this.device.queue.writeBuffer(this.overlayBuf, 0, combined.buffer);
    }

    const enc = this.device.createCommandEncoder({ label: 'mach9.frame' });

    // COMPUTE PASS 1: Clear software depth / color / pickId buffers
    if (this.clearBg) {
      const p = enc.beginComputePass({ label: 'clear' });
      p.setPipeline(this.clearPipeline);
      p.setBindGroup(0, this.clearBg);
      p.dispatchWorkgroups(Math.ceil((width * height) / WG_SIZE));
      p.end();
    }

    // COMPUTE PASS 2: Schütz Atomic Depth Visibility Pass
    if (this.depthBg && batches.length > 0) {
      const p = enc.beginComputePass({ label: 'sw_depth' });
      p.setPipeline(this.depthPipeline);
      for (const b of batches) {
        p.setBindGroup(0, this.depthBg, [b.slot * BATCH_SLOT_STRIDE]);
        p.dispatchWorkgroups(b.workgroups);
      }
      p.end();
    }

    // COMPUTE PASS 3: Depth-Tested Colorization + Zero-Pass 32-Bit Pick ID Write
    if (this.colorBg && batches.length > 0) {
      const p = enc.beginComputePass({ label: 'sw_color_id' });
      p.setPipeline(this.colorPipeline);
      for (const b of batches) {
        p.setBindGroup(0, this.colorBg, [b.slot * BATCH_SLOT_STRIDE]);
        p.dispatchWorkgroups(b.workgroups);
      }
      p.end();
    }

    // RENDER PASS 4: Fullscreen Eye-Dome Lighting (EDL) Resolve + 3D CAD Vector Overlays
    const viewTex = this.context.getCurrentTexture().createView();
    const rp = enc.beginRenderPass({
      label: 'resolve_edl_and_cad',
      colorAttachments: [{
        view: viewTex,
        loadOp: 'clear',
        storeOp: 'store',
        clearValue: { r: 0.043, g: 0.062, b: 0.102, a: 1.0 },
      }],
    });

    if (this.resolveBg) {
      rp.setPipeline(this.resolvePipeline);
      rp.setBindGroup(0, this.resolveBg);
      rp.draw(3);
    }

    if (lineVerts.length > 0) {
      rp.setPipeline(this.overlayLinePipeline);
      rp.setBindGroup(0, this.overlayBg);
      rp.setVertexBuffer(0, this.overlayBuf, 0, lineVerts.length * 4);
      rp.draw(lineVerts.length / 7);
    }
    if (pointVerts.length > 0) {
      rp.setPipeline(this.overlayPointPipeline);
      rp.setBindGroup(0, this.overlayBg);
      rp.setVertexBuffer(0, this.overlayBuf, lineVerts.length * 4, pointVerts.length * 4);
      rp.draw(pointVerts.length / 7);
    }
    rp.end();

    this.device.queue.submit([enc.finish()]);

    const now = performance.now();
    this.lastFrameMs = this.lastFrameMs * 0.85 + (now - t0) * 0.15;
    this.fpsFrames++;
    if (now - this.fpsLastTime >= 400) {
      this.currentFps = (this.fpsFrames * 1000) / (now - this.fpsLastTime);
      this.fpsFrames = 0;
      this.fpsLastTime = now;
    }
    void totalDrawn;

    return this.buildTelemetry();
  }

  private buildTelemetry(): FrameTelemetry {
    return {
      backend: 'webgpu',
      backendDetail: `WebGPU Compute · ${this.adapterName}`,
      fps: Math.round(this.currentFps),
      frameMs: Number(this.lastFrameMs.toFixed(2)),
      lastPickMs: Number(this.lastPickMs.toFixed(2)),
      drawnPoints: this.lastDrawStats.totalDrawn,
      totalPoints: this.pointsCount,
      visibleNodes: this.lastDrawStats.visibleNodes,
      culledNodes: this.lastDrawStats.culledNodes,
      vramMb: Number(((this.pointsCount * 16) / (1024 * 1024)).toFixed(1)),
      hasEdl: true,
      gpuGenerated: this.gpuGenerated,
      maxSupportedPoints: this.maxSupportedPoints,
    };
  }

  /** Sync stub (WebGPU readback is inherently async; workbench uses pickAtAsync when present) */
  pickAt(): PickHit | null {
    return null;
  }

  /**
   * Zero-Pass Async 32-Bit GPU Picking:
   * Copies ONLY a 17x17 pixel sub-window (1,156 bytes) from `pickIdBuf` (already written during
   * the software raster pass!) — zero extra geometry pass, works identically up to 50M points!
   */
  async pickAtAsync(clientOffsetX: number, clientOffsetY: number): Promise<PickHit | null> {
    if (this.disposed || this.pickInFlight || !this.pickIdBuf || !this.pointsBuf) return null;
    if (this.fbWidth <= 0 || this.fbHeight <= 0) return null;

    this.pickInFlight = true;
    const t0 = performance.now();
    try {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const px = Math.floor(clientOffsetX * dpr);
      const py = Math.floor(clientOffsetY * dpr);
      if (px < 0 || py < 0 || px >= this.fbWidth || py >= this.fbHeight) return null;

      const half = 8;
      const x0 = Math.max(0, px - half);
      const y0 = Math.max(0, py - half);
      const x1 = Math.min(this.fbWidth - 1, px + half);
      const y1 = Math.min(this.fbHeight - 1, py + half);
      const sw = x1 - x0 + 1;
      const sh = y1 - y0 + 1;

      const enc = this.device.createCommandEncoder({ label: 'mach9.pickCopy' });
      for (let r = 0; r < sh; r++) {
        const srcOffset = ((y0 + r) * this.fbWidth + x0) * 4;
        const dstOffset = r * sw * 4;
        enc.copyBufferToBuffer(this.pickIdBuf, srcOffset, this.pickWindowStaging, dstOffset, sw * 4);
      }
      this.device.queue.submit([enc.finish()]);

      await this.pickWindowStaging.mapAsync(GPUMapMode.READ, 0, sw * sh * 4);
      const copy = new Uint32Array(this.pickWindowStaging.getMappedRange(0, sw * sh * 4).slice(0));
      this.pickWindowStaging.unmap();

      const cx = px - x0;
      const cy = py - y0;
      let bestId = 0;
      let bestD2 = Infinity;
      for (let r = 0; r < sh; r++) {
        for (let c = 0; c < sw; c++) {
          const id = copy[r * sw + c];
          if (id === 0) continue;
          const d2 = (c - cx) * (c - cx) + (r - cy) * (r - cy);
          if (d2 < bestD2) {
            bestD2 = d2;
            bestId = id;
          }
        }
      }

      if (bestId === 0) {
        const ms = performance.now() - t0;
        this.lastPickMs = this.lastPickMs * 0.7 + ms * 0.3;
        return null;
      }

      const ptIdx = bestId - 1;
      let position: Vec3;
      let pointClass = 1;
      let pointIntensity = 128;

      if (!this.gpuGenerated && this.cloud && ptIdx < this.cloud.count) {
        const p3 = ptIdx * 3;
        position = [this.cloud.positions[p3], this.cloud.positions[p3 + 1], this.cloud.positions[p3 + 2]];
        pointClass = this.cloud.rgba[ptIdx * 4 + 3];
        pointIntensity = this.cloud.intensity[ptIdx];
      } else {
        // Read exact 16-byte GPU-generated point directly from VRAM!
        const enc2 = this.device.createCommandEncoder({ label: 'mach9.pickPointRead' });
        enc2.copyBufferToBuffer(this.pointsBuf, ptIdx * 16, this.pickPointStaging, 0, 16);
        this.device.queue.submit([enc2.finish()]);
        await this.pickPointStaging.mapAsync(GPUMapMode.READ, 0, 16);
        const ptBuf = this.pickPointStaging.getMappedRange(0, 16).slice(0);
        this.pickPointStaging.unmap();
        const f32 = new Float32Array(ptBuf);
        const u32 = new Uint32Array(ptBuf);
        position = [f32[0], f32[1], f32[2]];
        pointClass = (u32[3] >>> 18) & 31;
        pointIntensity = (u32[3] >>> 23) & 255;
      }

      const pickMs = performance.now() - t0;
      this.lastPickMs = this.lastPickMs * 0.7 + pickMs * 0.3;
      return { pointIndex: ptIdx, position, pointClass, pointIntensity, pickMs };
    } catch {
      return null;
    } finally {
      this.pickInFlight = false;
    }
  }

  private buildOverlayBatch(
    config: RenderConfig,
    doc: CadDocument,
    activeDraftPoints: Vec3[],
    hoverSnapPos: Vec3 | null,
    activePlane: ConstructionPlane | null,
    activePivot: Vec3 | null,
  ): { lineVerts: number[]; pointVerts: number[] } {
    const lineVerts: number[] = [];
    const pointVerts: number[] = [];

    const pushLine = (a: Vec3, b: Vec3, c: [number, number, number, number]) => {
      lineVerts.push(a[0], a[1], a[2], c[0], c[1], c[2], c[3]);
      lineVerts.push(b[0], b[1], b[2], c[0], c[1], c[2], c[3]);
    };
    const pushPoint = (p: Vec3, c: [number, number, number, number]) => {
      pointVerts.push(p[0], p[1], p[2], c[0], c[1], c[2], c[3]);
    };
    const pushBox = (box: AABB, c: [number, number, number, number]) => {
      const [x0, y0, z0] = box.min;
      const [x1, y1, z1] = box.max;
      const corners: Vec3[] = [
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
      ];
      const edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
      ];
      for (const [i, j] of edges) pushLine(corners[i], corners[j], c);
    };

    if (config.showOctreeBounds) {
      if (this.lastChunks.length > 0) {
        for (const ch of this.lastChunks) {
          const ratio = ch.drawCount / Math.max(1, ch.node.count);
          pushBox(ch.node.bounds, ratio > 0.85 ? [0.22, 0.82, 0.96, 0.42] : [0.95, 0.68, 0.22, 0.34]);
        }
      } else if (this.cloud) {
        for (const nd of this.cloud.nodes) pushBox(nd.bounds, [0.22, 0.92, 0.78, 0.28]);
      }
    }

    if (config.clipEnabled) pushBox(config.clipBox, [0.22, 0.74, 0.98, 0.92]);

    if (config.sliceEnabled) {
      const b = this.gpuGenerated ? this.gpuBounds : (this.cloud?.bounds ?? this.gpuBounds);
      const col: [number, number, number, number] = [0.98, 0.76, 0.22, 0.9];
      if (config.sliceAxis === 'x') {
        const x = config.slicePos;
        pushBox({ min: [x - config.sliceHalfThick, b.min[1], b.min[2]], max: [x + config.sliceHalfThick, b.max[1], b.max[2]] }, col);
      } else {
        const y = config.slicePos;
        pushBox({ min: [b.min[0], y - config.sliceHalfThick, b.min[2]], max: [b.max[0], y + config.sliceHalfThick, b.max[2]] }, col);
      }
    }

    if (activePlane) {
      const ext = activePlane.extent;
      const step = ext > 12 ? 2.0 : 1.0;
      const gridCol: [number, number, number, number] = [0.22, 0.92, 0.64, 0.55];
      const borderCol: [number, number, number, number] = [0.22, 0.98, 0.68, 0.95];
      const steps = Math.round(ext / step);
      for (let k = -steps; k <= steps; k++) {
        const off = k * step;
        const c = Math.abs(k) === steps ? borderCol : gridCol;
        pushLine(
          add3(activePlane.origin, add3(scale3(activePlane.u, -ext), scale3(activePlane.v, off))),
          add3(activePlane.origin, add3(scale3(activePlane.u, ext), scale3(activePlane.v, off))),
          c,
        );
        pushLine(
          add3(activePlane.origin, add3(scale3(activePlane.v, -ext), scale3(activePlane.u, off))),
          add3(activePlane.origin, add3(scale3(activePlane.v, ext), scale3(activePlane.u, off))),
          c,
        );
      }
      pushLine(activePlane.origin, add3(activePlane.origin, scale3(activePlane.normal, 2.2)), [0.98, 0.92, 0.25, 1.0]);
    }

    for (const poly of doc.polylines) {
      const c = hexToRgba(CAD_LAYER_COLORS[poly.layer] ?? '#38bdf8', 1.0);
      for (let i = 0; i < poly.points.length - 1; i++) pushLine(poly.points[i], poly.points[i + 1], c);
      if (poly.closed && poly.points.length > 2) pushLine(poly.points[poly.points.length - 1], poly.points[0], c);
      for (const pt of poly.points) pushPoint(pt, c);
    }

    for (const m of doc.distances) {
      pushLine(m.a, m.b, [0.98, 0.80, 0.22, 1.0]);
      const corner: Vec3 = [m.b[0], m.b[1], m.a[2]];
      pushLine(m.a, corner, [0.98, 0.80, 0.22, 0.42]);
      pushLine(corner, m.b, [0.35, 0.86, 0.98, 0.62]);
    }

    for (const c of doc.clearances) {
      const col: [number, number, number, number] = c.status === 'PASS' ? [0.24, 0.95, 0.58, 1.0] : [0.98, 0.32, 0.28, 1.0];
      pushLine(c.groundPoint, c.topPoint, col);
      pushLine(add3(c.topPoint, [-0.4, 0, 0]), add3(c.topPoint, [0.4, 0, 0]), col);
      pushLine(add3(c.groundPoint, [-0.4, 0, 0]), add3(c.groundPoint, [0.4, 0, 0]), col);
    }

    if (activeDraftPoints.length > 0) {
      const dc: [number, number, number, number] = [0.98, 0.46, 0.92, 1.0];
      for (let i = 0; i < activeDraftPoints.length - 1; i++) pushLine(activeDraftPoints[i], activeDraftPoints[i + 1], dc);
      if (hoverSnapPos) pushLine(activeDraftPoints[activeDraftPoints.length - 1], hoverSnapPos, [0.98, 0.46, 0.92, 0.7]);
    }

    if (hoverSnapPos) {
      const s = 0.22;
      const sc: [number, number, number, number] = [0.22, 0.98, 0.85, 1.0];
      pushLine(add3(hoverSnapPos, [-s, 0, 0]), add3(hoverSnapPos, [s, 0, 0]), sc);
      pushLine(add3(hoverSnapPos, [0, -s, 0]), add3(hoverSnapPos, [0, s, 0]), sc);
      pushLine(add3(hoverSnapPos, [0, 0, -s]), add3(hoverSnapPos, [0, 0, s]), sc);
    }
    if (activePivot) {
      const s = 0.35;
      const pc: [number, number, number, number] = [0.98, 0.78, 0.28, 0.95];
      pushLine(add3(activePivot, [-s, 0, 0]), add3(activePivot, [s, 0, 0]), pc);
      pushLine(add3(activePivot, [0, -s, 0]), add3(activePivot, [0, s, 0]), pc);
      pushLine(add3(activePivot, [0, 0, -s]), add3(activePivot, [0, 0, s]), pc);
    }

    return { lineVerts, pointVerts };
  }

  dispose(): void {
    this.disposed = true;
    this.pointsBuf?.destroy();
    this.depthBuf?.destroy();
    this.colorBuf?.destroy();
    this.pickIdBuf?.destroy();
    this.uniformBuf.destroy();
    this.batchBuf.destroy();
    this.overlayBuf.destroy();
    this.pickWindowStaging.destroy();
    this.pickPointStaging.destroy();
    this.device.destroy();
  }
}
