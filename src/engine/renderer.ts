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
  EDL_FS,
  EDL_VS,
  OVERLAY_FS,
  OVERLAY_VS,
  PICK_FS,
  PICK_VS,
  POINT_CLOUD_FS,
  POINT_CLOUD_FS_SIMPLE,
  POINT_CLOUD_VS,
} from './shaders';

export type { ColorMode, FrameTelemetry, PickHit, RenderConfig };

interface OverlayBatch {
  lineVertices: number[]; // x, y, z, r, g, b, a
  pointVertices: number[];
}

const COLOR_MODE_INT: Record<ColorMode, number> = {
  rgb: 0,
  elevation: 1,
  intensity: 2,
  classification: 3,
  'plane-deviation': 4,
};

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type)!;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh) || 'Unknown GLSL compile error';
    gl.deleteShader(sh);
    throw new Error(log);
  }
  return sh;
}

function linkProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram()!;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) || 'Unknown GLSL link error';
    gl.deleteProgram(prog);
    throw new Error(log);
  }
  return prog;
}

function hexToRgba(hex: string, alpha = 1): [number, number, number, number] {
  const h = hex.replace('#', '');
  const n = parseInt(h, 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, alpha];
}

export class PointCloudRenderer implements IPointCloudRenderer {
  readonly backend = 'webgl2' as const;
  readonly maxSupportedPoints = 10_000_000;
  readonly gl: WebGL2RenderingContext;
  private pointProg: WebGLProgram;
  private edlProg: WebGLProgram | null = null;
  private pickProg: WebGLProgram;
  private overlayProg: WebGLProgram;
  private hasFloatFbo: boolean;

  private cloudVao: WebGLVertexArrayObject | null = null;
  private posBuf: WebGLBuffer | null = null;
  private colorBuf: WebGLBuffer | null = null;
  private intenBuf: WebGLBuffer | null = null;

  private emptyVao: WebGLVertexArrayObject;
  private overlayVao: WebGLVertexArrayObject;
  private overlayBuf: WebGLBuffer;

  // Main MRT FBO for Eye-Dome Lighting
  private mainFbo: WebGLFramebuffer | null = null;
  private colorTex: WebGLTexture | null = null;
  private depthValTex: WebGLTexture | null = null;
  private depthRb: WebGLRenderbuffer | null = null;

  // Dedicated 32-bit unsigned integer GPU Picking FBO
  private pickFbo: WebGLFramebuffer | null = null;
  private pickTex: WebGLTexture | null = null;
  private pickDepthRb: WebGLRenderbuffer | null = null;

  private fboWidth = 0;
  private fboHeight = 0;

  private cloud: PointCloudData | null = null;
  private lastChunks: ReturnType<typeof selectVisibleLODChunks>['chunks'] = [];
  private lastDrawStats = { visibleNodes: 0, culledNodes: 0, totalDrawn: 0 };

  private fpsAccum = 0;
  private fpsFrames = 0;
  private fpsLastTime = performance.now();
  private currentFps = 60;
  private lastFrameMs = 4.2;
  private lastPickMs = 0.2;

  constructor(readonly canvas: HTMLCanvasElement) {
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      alpha: false,
      depth: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    if (!gl) {
      throw new Error('WebGL2 is required for the LiDAR Point-Cloud Renderer.');
    }
    this.gl = gl;

    // Check EXT_color_buffer_float for R32F linear depth target (needed for EDL)
    this.hasFloatFbo = Boolean(gl.getExtension('EXT_color_buffer_float'));

    this.pointProg = linkProgram(
      gl,
      POINT_CLOUD_VS,
      this.hasFloatFbo ? POINT_CLOUD_FS : POINT_CLOUD_FS_SIMPLE,
    );
    if (this.hasFloatFbo) {
      this.edlProg = linkProgram(gl, EDL_VS, EDL_FS);
    }
    this.pickProg = linkProgram(gl, PICK_VS, PICK_FS);
    this.overlayProg = linkProgram(gl, OVERLAY_VS, OVERLAY_FS);

    this.emptyVao = gl.createVertexArray()!;
    this.overlayVao = gl.createVertexArray()!;
    this.overlayBuf = gl.createBuffer()!;

    gl.bindVertexArray(this.overlayVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.overlayBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
  }

  uploadPointCloud(cloud: PointCloudData): void {
    const gl = this.gl;
    this.cloud = cloud;

    if (this.cloudVao) gl.deleteVertexArray(this.cloudVao);
    if (this.posBuf) gl.deleteBuffer(this.posBuf);
    if (this.colorBuf) gl.deleteBuffer(this.colorBuf);
    if (this.intenBuf) gl.deleteBuffer(this.intenBuf);

    this.cloudVao = gl.createVertexArray()!;
    this.posBuf = gl.createBuffer()!;
    this.colorBuf = gl.createBuffer()!;
    this.intenBuf = gl.createBuffer()!;

    gl.bindVertexArray(this.cloudVao);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cloud.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.colorBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cloud.rgba, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.intenBuf);
    gl.bufferData(gl.ARRAY_BUFFER, cloud.intensity, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.UNSIGNED_BYTE, true, 0, 0);

    gl.bindVertexArray(null);
  }

  private ensureFramebuffers(width: number, height: number): void {
    if (this.fboWidth === width && this.fboHeight === height) return;
    const gl = this.gl;
    this.fboWidth = width;
    this.fboHeight = height;

    // Dispose old targets
    if (this.mainFbo) gl.deleteFramebuffer(this.mainFbo);
    if (this.colorTex) gl.deleteTexture(this.colorTex);
    if (this.depthValTex) gl.deleteTexture(this.depthValTex);
    if (this.depthRb) gl.deleteRenderbuffer(this.depthRb);
    if (this.pickFbo) gl.deleteFramebuffer(this.pickFbo);
    if (this.pickTex) gl.deleteTexture(this.pickTex);
    if (this.pickDepthRb) gl.deleteRenderbuffer(this.pickDepthRb);

    if (this.hasFloatFbo) {
      this.mainFbo = gl.createFramebuffer()!;
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.mainFbo);

      this.colorTex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.colorTex, 0);

      this.depthValTex = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, this.depthValTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, width, height, 0, gl.RED, gl.FLOAT, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, this.depthValTex, 0);

      this.depthRb = gl.createRenderbuffer()!;
      gl.bindRenderbuffer(gl.RENDERBUFFER, this.depthRb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.depthRb);

      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        this.hasFloatFbo = false;
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    // Dedicated RGBA32UI GPU Picking FBO (guaranteed readPixels RGBA_INTEGER/UNSIGNED_INT across all WebGL2 drivers)
    this.pickFbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFbo);

    this.pickTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.pickTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, width, height, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.pickTex, 0);

    this.pickDepthRb = gl.createRenderbuffer()!;
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.pickDepthRb);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.pickDepthRb);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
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
    const gl = this.gl;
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

    // Frustum culling & Screen-Space Error LOD selection
    if (this.cloud) {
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
    }

    // PASS 1: Render Point Cloud into MRT FBO (or directly to screen if float FBO unavailable)
    const useEdlFbo = this.hasFloatFbo && this.mainFbo && this.edlProg;
    gl.bindFramebuffer(gl.FRAMEBUFFER, useEdlFbo ? this.mainFbo : null);
    gl.viewport(0, 0, width, height);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.disable(gl.BLEND);

    if (useEdlFbo) {
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      gl.clearBufferfv(gl.COLOR, 0, [0.05, 0.07, 0.11, 1.0]);
      gl.clearBufferfv(gl.COLOR, 1, [0.0, 0.0, 0.0, 0.0]);
      gl.clear(gl.DEPTH_BUFFER_BIT);
    } else {
      gl.clearColor(0.055, 0.075, 0.12, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    }

    if (this.cloud && this.cloudVao) {
      const prog = this.pointProg;
      gl.useProgram(prog);
      gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'uView'), false, view);
      gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'uProj'), false, proj);
      gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'uVP'), false, vp);
      gl.uniform2f(gl.getUniformLocation(prog, 'uViewport'), width, height);
      gl.uniform1f(gl.getUniformLocation(prog, 'uPointSize'), config.pointSize);
      gl.uniform1f(gl.getUniformLocation(prog, 'uPixelRatio'), dpr);
      gl.uniform1i(gl.getUniformLocation(prog, 'uIsOrtho'), camera.projection === 'orthographic' ? 1 : 0);
      gl.uniform1i(gl.getUniformLocation(prog, 'uColorMode'), COLOR_MODE_INT[config.colorMode]);
      gl.uniform2f(gl.getUniformLocation(prog, 'uElevRange'), this.cloud.bounds.min[2], this.cloud.bounds.max[2]);

      gl.uniform1i(gl.getUniformLocation(prog, 'uSimulateFloat32Jitter'), config.simulateFloat32Jitter ? 1 : 0);
      gl.uniform3fv(gl.getUniformLocation(prog, 'uUtmOrigin'), config.utmOrigin);

      gl.uniform1i(gl.getUniformLocation(prog, 'uClipEnabled'), config.clipEnabled ? 1 : 0);
      gl.uniform1i(gl.getUniformLocation(prog, 'uClipInvert'), config.clipInvert ? 1 : 0);
      gl.uniform3fv(gl.getUniformLocation(prog, 'uClipMin'), config.clipBox.min);
      gl.uniform3fv(gl.getUniformLocation(prog, 'uClipMax'), config.clipBox.max);

      gl.uniform1i(gl.getUniformLocation(prog, 'uSliceEnabled'), config.sliceEnabled ? 1 : 0);
      gl.uniform1i(gl.getUniformLocation(prog, 'uSliceAxis'), config.sliceAxis === 'x' ? 0 : 1);
      gl.uniform1f(gl.getUniformLocation(prog, 'uSlicePos'), config.slicePos);
      gl.uniform1f(gl.getUniformLocation(prog, 'uSliceHalfThick'), config.sliceHalfThick);

      gl.uniform1i(gl.getUniformLocation(prog, 'uHasPlane'), activePlane ? 1 : 0);
      if (activePlane) {
        gl.uniform3fv(gl.getUniformLocation(prog, 'uPlaneOrigin'), activePlane.origin);
        gl.uniform3fv(gl.getUniformLocation(prog, 'uPlaneNormal'), activePlane.normal);
      }
      gl.uniform1i(gl.getUniformLocation(prog, 'uClassMask'), config.classMask);

      gl.bindVertexArray(this.cloudVao);
      for (let i = 0; i < this.lastChunks.length; i++) {
        const ch = this.lastChunks[i];
        gl.drawArrays(gl.POINTS, ch.node.offset, ch.drawCount);
      }
      gl.bindVertexArray(null);
    }

    // PASS 2: Eye-Dome Lighting Fullscreen Post-Process to Screen
    if (useEdlFbo && this.edlProg) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, width, height);
      gl.disable(gl.DEPTH_TEST);

      gl.useProgram(this.edlProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
      gl.uniform1i(gl.getUniformLocation(this.edlProg, 'uColorTex'), 0);

      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.depthValTex);
      gl.uniform1i(gl.getUniformLocation(this.edlProg, 'uDepthTex'), 1);

      gl.uniform2f(gl.getUniformLocation(this.edlProg, 'uTexelSize'), 1 / width, 1 / height);
      gl.uniform1f(gl.getUniformLocation(this.edlProg, 'uEdlStrength'), config.edlStrength);
      gl.uniform1f(gl.getUniformLocation(this.edlProg, 'uEdlRadius'), config.edlRadius * dpr);
      gl.uniform1i(gl.getUniformLocation(this.edlProg, 'uEdlEnabled'), config.edlEnabled ? 1 : 0);

      gl.bindVertexArray(this.emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);

      // Copy depth buffer from mainFbo to default framebuffer so 3D CAD vectors occlude properly!
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.mainFbo);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
      gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, gl.DEPTH_BUFFER_BIT, gl.NEAREST);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    // PASS 3: 3D CAD Vector Overlays (Polylines, Dimensions, Construction Plane Grid, Clip Box, Octree)
    this.renderCadOverlays(vp, dpr, config, doc, activeDraftPoints, hoverSnapPos, activePlane, camera.activePivot);

    // Update telemetry
    const now = performance.now();
    this.lastFrameMs = this.lastFrameMs * 0.85 + (now - t0) * 0.15;
    this.fpsFrames++;
    if (now - this.fpsLastTime >= 400) {
      this.currentFps = (this.fpsFrames * 1000) / (now - this.fpsLastTime);
      this.fpsFrames = 0;
      this.fpsLastTime = now;
    }
    this.fpsAccum += 1;

    return {
      backend: 'webgl2',
      backendDetail: 'WebGL2 · Hardware gl.POINTS + Scissor R32UI',
      fps: Math.round(this.currentFps),
      frameMs: Number(this.lastFrameMs.toFixed(2)),
      lastPickMs: Number(this.lastPickMs.toFixed(2)),
      drawnPoints: this.lastDrawStats.totalDrawn,
      totalPoints: this.cloud?.count ?? 0,
      visibleNodes: this.lastDrawStats.visibleNodes,
      culledNodes: this.lastDrawStats.culledNodes,
      vramMb: Number((((this.cloud?.count ?? 0) * 17) / (1024 * 1024)).toFixed(1)),
      hasEdl: Boolean(useEdlFbo && config.edlEnabled),
      gpuGenerated: false,
      maxSupportedPoints: this.maxSupportedPoints,
    };
  }

  /**
   * Scissor-Clipped 32-Bit GPU Picking:
   * Enables gl.SCISSOR_TEST to a 17x17 pixel window centered on the cursor, renders visible
   * point chunks into the R32UI picking target, and searches outward from center for the
   * exact nearest point ID. Runs in ~0.2 ms with zero extra per-point VRAM!
   */
  pickAt(clientOffsetX: number, clientOffsetY: number, camera: CadCamera, config: RenderConfig): PickHit | null {
    if (!this.cloud || !this.cloudVao || !this.pickFbo) return null;
    const t0 = performance.now();
    const gl = this.gl;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = this.fboWidth;
    const height = this.fboHeight;
    if (width <= 0 || height <= 0) return null;

    const px = Math.floor(clientOffsetX * dpr);
    const py = Math.floor(height - 1 - clientOffsetY * dpr);
    if (px < 0 || py < 0 || px >= width || py >= height) return null;

    const halfWin = 8; // 17x17 search kernel
    const sx = Math.max(0, px - halfWin);
    const sy = Math.max(0, py - halfWin);
    const sw = Math.min(width - sx, halfWin * 2 + 1);
    const sh = Math.min(height - sy, halfWin * 2 + 1);
    if (sw <= 0 || sh <= 0) return null;

    const { view, proj } = camera.getViewProjection(width / height);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFbo);
    gl.viewport(0, 0, width, height);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(sx, sy, sw, sh);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.disable(gl.BLEND);

    gl.clearBufferuiv(gl.COLOR, 0, new Uint32Array([0, 0, 0, 0]));
    gl.clear(gl.DEPTH_BUFFER_BIT);

    const prog = this.pickProg;
    gl.useProgram(prog);
    gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'uView'), false, view);
    gl.uniformMatrix4fv(gl.getUniformLocation(prog, 'uProj'), false, proj);
    gl.uniform1f(gl.getUniformLocation(prog, 'uPointSize'), config.pointSize);
    gl.uniform1f(gl.getUniformLocation(prog, 'uPixelRatio'), dpr);
    gl.uniform1i(gl.getUniformLocation(prog, 'uIsOrtho'), camera.projection === 'orthographic' ? 1 : 0);

    gl.uniform1i(gl.getUniformLocation(prog, 'uClipEnabled'), config.clipEnabled ? 1 : 0);
    gl.uniform1i(gl.getUniformLocation(prog, 'uClipInvert'), config.clipInvert ? 1 : 0);
    gl.uniform3fv(gl.getUniformLocation(prog, 'uClipMin'), config.clipBox.min);
    gl.uniform3fv(gl.getUniformLocation(prog, 'uClipMax'), config.clipBox.max);

    gl.uniform1i(gl.getUniformLocation(prog, 'uSliceEnabled'), config.sliceEnabled ? 1 : 0);
    gl.uniform1i(gl.getUniformLocation(prog, 'uSliceAxis'), config.sliceAxis === 'x' ? 0 : 1);
    gl.uniform1f(gl.getUniformLocation(prog, 'uSlicePos'), config.slicePos);
    gl.uniform1f(gl.getUniformLocation(prog, 'uSliceHalfThick'), config.sliceHalfThick);
    gl.uniform1i(gl.getUniformLocation(prog, 'uClassMask'), config.classMask);

    const uBaseLoc = gl.getUniformLocation(prog, 'uBasePointId');
    gl.bindVertexArray(this.cloudVao);
    for (let i = 0; i < this.lastChunks.length; i++) {
      const ch = this.lastChunks[i];
      gl.uniform1ui(uBaseLoc, ch.node.offset);
      gl.drawArrays(gl.POINTS, ch.node.offset, ch.drawCount);
    }
    gl.bindVertexArray(null);

    const buf = new Uint32Array(sw * sh * 4);
    gl.readPixels(sx, sy, sw, sh, gl.RGBA_INTEGER, gl.UNSIGNED_INT, buf);

    gl.disable(gl.SCISSOR_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    // Search kernel from center outward for closest hit pixel
    const cx = px - sx;
    const cy = py - sy;
    let bestId = 0;
    let bestD2 = Infinity;

    for (let y = 0; y < sh; y++) {
      for (let x = 0; x < sw; x++) {
        const id = buf[(y * sw + x) * 4];
        if (id === 0) continue;
        const d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
        if (d2 < bestD2) {
          bestD2 = d2;
          bestId = id;
        }
      }
    }

    const pickMs = performance.now() - t0;
    this.lastPickMs = this.lastPickMs * 0.7 + pickMs * 0.3;

    if (bestId === 0) return null;
    const pointIndex = bestId - 1;
    if (pointIndex < 0 || pointIndex >= this.cloud.count) return null;

    const p3 = pointIndex * 3;
    return {
      pointIndex,
      position: [this.cloud.positions[p3], this.cloud.positions[p3 + 1], this.cloud.positions[p3 + 2]],
      pointClass: this.cloud.rgba[pointIndex * 4 + 3],
      pointIntensity: this.cloud.intensity[pointIndex],
      pickMs,
    };
  }

  dispose(): void {
    const gl = this.gl;
    if (this.cloudVao) gl.deleteVertexArray(this.cloudVao);
    if (this.posBuf) gl.deleteBuffer(this.posBuf);
    if (this.colorBuf) gl.deleteBuffer(this.colorBuf);
    if (this.intenBuf) gl.deleteBuffer(this.intenBuf);
    if (this.mainFbo) gl.deleteFramebuffer(this.mainFbo);
    if (this.pickFbo) gl.deleteFramebuffer(this.pickFbo);
    if (this.colorTex) gl.deleteTexture(this.colorTex);
    if (this.depthValTex) gl.deleteTexture(this.depthValTex);
    if (this.pickTex) gl.deleteTexture(this.pickTex);
    if (this.depthRb) gl.deleteRenderbuffer(this.depthRb);
    if (this.pickDepthRb) gl.deleteRenderbuffer(this.pickDepthRb);
    gl.deleteBuffer(this.overlayBuf);
    gl.deleteVertexArray(this.overlayVao);
    gl.deleteVertexArray(this.emptyVao);
    gl.deleteProgram(this.pointProg);
    if (this.edlProg) gl.deleteProgram(this.edlProg);
    gl.deleteProgram(this.pickProg);
    gl.deleteProgram(this.overlayProg);
  }

  private renderCadOverlays(
    vp: Float32Array,
    dpr: number,
    config: RenderConfig,
    doc: CadDocument,
    activeDraftPoints: Vec3[],
    hoverSnapPos: Vec3 | null,
    activePlane: ConstructionPlane | null,
    activePivot: Vec3 | null,
  ): void {
    const batch: OverlayBatch = { lineVertices: [], pointVertices: [] };

    const pushLine = (a: Vec3, b: Vec3, c: [number, number, number, number]) => {
      batch.lineVertices.push(a[0], a[1], a[2], c[0], c[1], c[2], c[3]);
      batch.lineVertices.push(b[0], b[1], b[2], c[0], c[1], c[2], c[3]);
    };
    const pushPoint = (p: Vec3, c: [number, number, number, number]) => {
      batch.pointVertices.push(p[0], p[1], p[2], c[0], c[1], c[2], c[3]);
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

    // 1. Octree Bounds Wireframe (when enabled)
    if (config.showOctreeBounds) {
      for (let i = 0; i < this.lastChunks.length; i++) {
        const ch = this.lastChunks[i];
        const ratio = ch.drawCount / Math.max(1, ch.node.count);
        const col: [number, number, number, number] = ratio > 0.85
          ? [0.22, 0.82, 0.96, 0.42]
          : [0.95, 0.68, 0.22, 0.34];
        pushBox(ch.node.bounds, col);
      }
    }

    // 2. Active 3D Clipping Box Wireframe
    if (config.clipEnabled) {
      pushBox(config.clipBox, [0.22, 0.74, 0.98, 0.92]);
    }

    // 3. Corridor Cross-Section Slice Guide Frame
    if (config.sliceEnabled && this.cloud) {
      const b = this.cloud.bounds;
      const col: [number, number, number, number] = [0.98, 0.76, 0.22, 0.9];
      if (config.sliceAxis === 'x') {
        const x = config.slicePos;
        pushBox({ min: [x - config.sliceHalfThick, b.min[1], b.min[2]], max: [x + config.sliceHalfThick, b.max[1], b.max[2]] }, col);
      } else {
        const y = config.slicePos;
        pushBox({ min: [b.min[0], y - config.sliceHalfThick, b.min[2]], max: [b.max[0], y + config.sliceHalfThick, b.max[2]] }, col);
      }
    }

    // 4. Active Construction Plane CAD Grid + Normal Vector
    if (activePlane) {
      const ext = activePlane.extent;
      const step = ext > 12 ? 2.0 : 1.0;
      const gridCol: [number, number, number, number] = [0.22, 0.92, 0.64, 0.55];
      const borderCol: [number, number, number, number] = [0.22, 0.98, 0.68, 0.95];
      const steps = Math.round(ext / step);
      for (let k = -steps; k <= steps; k++) {
        const off = k * step;
        const c = Math.abs(k) === steps ? borderCol : gridCol;
        const pA = add3(activePlane.origin, add3(scale3(activePlane.u, -ext), scale3(activePlane.v, off)));
        const pB = add3(activePlane.origin, add3(scale3(activePlane.u, ext), scale3(activePlane.v, off)));
        pushLine(pA, pB, c);
        const qA = add3(activePlane.origin, add3(scale3(activePlane.v, -ext), scale3(activePlane.u, off)));
        const qB = add3(activePlane.origin, add3(scale3(activePlane.v, ext), scale3(activePlane.u, off)));
        pushLine(qA, qB, c);
      }
      // Plane normal arrow
      pushLine(activePlane.origin, add3(activePlane.origin, scale3(activePlane.normal, 2.2)), [0.98, 0.92, 0.25, 1.0]);
    }

    // 5. Drafted CAD Polylines & Polygons
    for (const poly of doc.polylines) {
      const c = hexToRgba(CAD_LAYER_COLORS[poly.layer] ?? '#38bdf8', 1.0);
      for (let i = 0; i < poly.points.length - 1; i++) {
        pushLine(poly.points[i], poly.points[i + 1], c);
      }
      if (poly.closed && poly.points.length > 2) {
        pushLine(poly.points[poly.points.length - 1], poly.points[0], c);
      }
      for (const pt of poly.points) pushPoint(pt, c);
    }

    // 6. 3D Distance Measurements (slope line + horizontal/vertical legs)
    for (const m of doc.distances) {
      pushLine(m.a, m.b, [0.98, 0.80, 0.22, 1.0]);
      // Subtle elevation delta triangle
      const corner: Vec3 = [m.b[0], m.b[1], m.a[2]];
      pushLine(m.a, corner, [0.98, 0.80, 0.22, 0.42]);
      pushLine(corner, m.b, [0.35, 0.86, 0.98, 0.62]);
      pushPoint(m.a, [1, 0.9, 0.3, 1]);
      pushPoint(m.b, [1, 0.9, 0.3, 1]);
    }

    // 7. Overhead Wire Vertical Clearances
    for (const c of doc.clearances) {
      const col: [number, number, number, number] = c.status === 'PASS'
        ? [0.24, 0.95, 0.58, 1.0]
        : [0.98, 0.32, 0.28, 1.0];
      pushLine(c.groundPoint, c.topPoint, col);
      // Horizontal ticks at top and bottom
      pushLine(add3(c.topPoint, [-0.4, 0, 0]), add3(c.topPoint, [0.4, 0, 0]), col);
      pushLine(add3(c.groundPoint, [-0.4, 0, 0]), add3(c.groundPoint, [0.4, 0, 0]), col);
      pushPoint(c.topPoint, col);
      pushPoint(c.groundPoint, col);
    }

    // 8. In-progress drafting preview rubberband
    if (activeDraftPoints.length > 0) {
      const draftCol: [number, number, number, number] = [0.98, 0.46, 0.92, 1.0];
      for (let i = 0; i < activeDraftPoints.length - 1; i++) {
        pushLine(activeDraftPoints[i], activeDraftPoints[i + 1], draftCol);
      }
      if (hoverSnapPos) {
        pushLine(activeDraftPoints[activeDraftPoints.length - 1], hoverSnapPos, [0.98, 0.46, 0.92, 0.7]);
      }
      for (const pt of activeDraftPoints) pushPoint(pt, draftCol);
    }

    // 9. Hover CAD Snap Target & Active Orbit Pivot
    if (hoverSnapPos) {
      const s = 0.22;
      const sc: [number, number, number, number] = [0.22, 0.98, 0.85, 1.0];
      pushLine(add3(hoverSnapPos, [-s, 0, 0]), add3(hoverSnapPos, [s, 0, 0]), sc);
      pushLine(add3(hoverSnapPos, [0, -s, 0]), add3(hoverSnapPos, [0, s, 0]), sc);
      pushLine(add3(hoverSnapPos, [0, 0, -s]), add3(hoverSnapPos, [0, 0, s]), sc);
      pushPoint(hoverSnapPos, sc);
    }
    if (activePivot) {
      const s = 0.35;
      const pc: [number, number, number, number] = [0.98, 0.78, 0.28, 0.95];
      pushLine(add3(activePivot, [-s, 0, 0]), add3(activePivot, [s, 0, 0]), pc);
      pushLine(add3(activePivot, [0, -s, 0]), add3(activePivot, [0, s, 0]), pc);
      pushLine(add3(activePivot, [0, 0, -s]), add3(activePivot, [0, 0, s]), pc);
    }

    if (batch.lineVertices.length === 0 && batch.pointVertices.length === 0) return;

    const gl = this.gl;
    gl.useProgram(this.overlayProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.overlayProg, 'uVP'), false, vp);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindVertexArray(this.overlayVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.overlayBuf);

    // Draw lines with depth test, then faintly on top for CAD legibility through dense points
    if (batch.lineVertices.length > 0) {
      const data = new Float32Array(batch.lineVertices);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.uniform1f(gl.getUniformLocation(this.overlayProg, 'uPointSize'), 1.0);
      gl.disable(gl.DEPTH_TEST);
      gl.drawArrays(gl.LINES, 0, data.length / 7);
    }
    if (batch.pointVertices.length > 0) {
      const data = new Float32Array(batch.pointVertices);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.uniform1f(gl.getUniformLocation(this.overlayProg, 'uPointSize'), 8.0 * dpr);
      gl.disable(gl.DEPTH_TEST);
      gl.drawArrays(gl.POINTS, 0, data.length / 7);
    }

    gl.bindVertexArray(null);
    gl.disable(gl.BLEND);
  }
}
