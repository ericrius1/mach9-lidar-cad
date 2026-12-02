import {
  type ConstructionPlane,
  type SurveyOrigin,
  type Vec3,
  SOMA_SURVEY_ORIGIN,
  buildPlaneFrom3Points,
  fitPlaneRansac,
  intersectRayPlane,
  localToUtm,
  transformPoint4,
} from './math';
import {
  type PointCloudData,
  extractCrossSectionSlice,
  queryPointsInRadius,
} from './octree';
import {
  ASPRS_CLASS_NAMES,
  generateSomaCorridorLiDAR,
} from './lidarGenerator';
import { loadPointCloudFile } from './pointCloudLoader';
import { CadCamera, type ProjectionMode, type StandardView } from './camera';
import {
  type CadDocument,
  type CadLayerName,
  type CadTool,
  type SnapMode,
  type SnapResult,
  CAD_LAYER_COLORS,
  computeVerticalClearance,
  createDistanceMeasurement,
  createInitialSurveyDeliverables,
  createPolyline,
  exportDeliverablesToDXF,
  exportDeliverablesToGeoJSON,
  resolveCadSnap,
} from './cadTools';
import {
  type ColorMode,
  type FrameTelemetry,
  type GraphicsBackend,
  type IPointCloudRenderer,
  type PickHit,
  type RenderConfig,
} from './rendererTypes';
import { PointCloudRenderer } from './renderer';
import { WebGpuPointCloudRenderer, isWebGpuSupported } from './webgpuRenderer';

export type ShowcaseScenarioId =
  | 'overview'
  | 'large-coords'
  | 'gpu-picking-snap'
  | 'ransac-plane'
  | 'cross-section'
  | 'wire-clearance'
  | 'octree-lod';

export interface WorkbenchStateSnapshot {
  backend: GraphicsBackend;
  webgpuSupported: boolean;
  webgpuStatusNote: string;
  switchingBackend: boolean;
  gpuGeneratedPoints: number | null;
  maxSupportedPoints: number;
  tool: CadTool;
  snapMode: SnapMode;
  activeLayer: CadLayerName;
  projection: ProjectionMode;
  colorMode: ColorMode;
  edlEnabled: boolean;
  simulateFloat32Jitter: boolean;
  clipEnabled: boolean;
  clipInvert: boolean;
  sliceEnabled: boolean;
  sliceAxis: 'x' | 'y';
  slicePos: number;
  sliceHalfThick: number;
  showOctreeBounds: boolean;
  pointSize: number;
  pointBudget: number;
  classMask: number;
  origin: SurveyOrigin;
  sourceName: string;
  activePlane: ConstructionPlane | null;
  doc: CadDocument;
  hoverSnap: SnapResult | null;
  telemetry: FrameTelemetry;
  draftVertexCount: number;
  statusMessage: string;
}

export interface WorkbenchCallbacks {
  onStateChange?: (state: WorkbenchStateSnapshot) => void;
  onTelemetry?: (telemetry: FrameTelemetry, hover: SnapResult | null) => void;
}

export class LidarCadWorkbench {
  renderer: IPointCloudRenderer;
  glCanvas: HTMLCanvasElement;
  readonly camera: CadCamera;
  readonly overlay2d: HTMLCanvasElement;
  readonly profileCanvas: HTMLCanvasElement | null;

  cloud: PointCloudData;
  origin: SurveyOrigin = { ...SOMA_SURVEY_ORIGIN };
  doc: CadDocument;

  backend: GraphicsBackend = 'webgl2';
  webgpuSupported = false;
  webgpuStatusNote = 'Checking WebGPU adapter…';
  switchingBackend = false;
  gpuGeneratedPoints: number | null = null;

  tool: CadTool = 'inspect';
  snapMode: SnapMode = 'curb-edge';
  activeLayer: CadLayerName = 'CURB_FLOWLINE';
  config: RenderConfig;

  private draftPoints: Vec3[] = [];
  private hoverSnap: SnapResult | null = null;
  private statusMessage = 'Ready · Hover for 32-bit GPU picking · Toggle Pure WebGPU Compute for up to 50M points';
  private telemetry: FrameTelemetry;

  private dragging: 'none' | 'orbit' | 'pan' = 'none';
  private lastX = 0;
  private lastY = 0;
  private dragStartX = 0;
  private dragStartY = 0;
  private dragMoved = false;
  private dragPivot: Vec3 | null = null;
  private lastHoverPickTs = 0;
  private rafId = 0;
  private lastTelemetryEmitTs = 0;
  private disposed = false;
  private canvasAbort: AbortController | null = null;

  constructor(
    glCanvas: HTMLCanvasElement,
    overlay2d: HTMLCanvasElement,
    profileCanvas: HTMLCanvasElement | null,
    private callbacks: WorkbenchCallbacks = {},
    initialPointCount = 2_500_000,
    preferredBackend?: GraphicsBackend,
  ) {
    this.glCanvas = glCanvas;
    this.overlay2d = overlay2d;
    this.profileCanvas = profileCanvas;
    this.renderer = new PointCloudRenderer(glCanvas);
    this.camera = new CadCamera();

    this.cloud = generateSomaCorridorLiDAR(initialPointCount);
    this.renderer.uploadPointCloud(this.cloud);
    this.doc = createInitialSurveyDeliverables(this.cloud);

    this.config = {
      colorMode: 'rgb',
      pointSize: 2.3,
      pointBudget: 2_500_000,
      edlEnabled: true,
      edlStrength: 0.85,
      edlRadius: 1.4,
      simulateFloat32Jitter: false,
      utmOrigin: [this.origin.easting, this.origin.northing, this.origin.elevation],
      clipEnabled: false,
      clipInvert: false,
      clipBox: {
        min: [-24, -14, -1.5],
        max: [24, 14, 10.5],
      },
      sliceEnabled: false,
      sliceAxis: 'x',
      slicePos: -18.0,
      sliceHalfThick: 0.45,
      showOctreeBounds: false,
      classMask: 0xffff,
    };

    this.telemetry = {
      backend: 'webgl2',
      backendDetail: 'WebGL2 · Hardware gl.POINTS + Scissor R32UI',
      fps: 60, frameMs: 4, lastPickMs: 0.2,
      drawnPoints: this.cloud.count, totalPoints: this.cloud.count,
      visibleNodes: this.cloud.nodes.length, culledNodes: 0,
      vramMb: Number(((this.cloud.count * 17) / (1024 * 1024)).toFixed(1)),
      hasEdl: true,
      gpuGenerated: false,
      maxSupportedPoints: this.renderer.maxSupportedPoints,
    };

    this.camera.setStandardView('iso', this.cloud.bounds);
    this.bindCanvasEvents(this.glCanvas);
    window.addEventListener('keydown', this.onKeyDown);
    this.emitState();
    this.startLoop();

    // Probe WebGPU availability asynchronously and auto-switch if requested via ?backend=webgpu
    void isWebGpuSupported().then((res) => {
      if (this.disposed) return;
      this.webgpuSupported = res.supported;
      this.webgpuStatusNote = res.supported
        ? 'WebGPU Ready · Compute Software Rasterizer (up to 50M pts)'
        : `WebGPU unavailable (${res.reason ?? 'unsupported browser'})`;
      this.emitState();
      if (preferredBackend === 'webgpu' && res.supported) {
        void this.setBackend('webgpu');
      }
    });
  }

  /**
   * Seamlessly switch live between WebGL2 (GLSL hardware gl.POINTS) and Pure WebGPU (WGSL Compute Software Rasterizer).
   * Swaps a fresh canvas element because HTMLCanvasElement permanently locks to its first context API.
   */
  async setBackend(next: GraphicsBackend): Promise<boolean> {
    if (this.disposed || this.switchingBackend || next === this.backend) return next === this.backend;
    if (next === 'webgpu' && !this.webgpuSupported) {
      const probe = await isWebGpuSupported();
      this.webgpuSupported = probe.supported;
      if (!probe.supported) {
        this.statusMessage = `Pure WebGPU unavailable in this browser (${probe.reason ?? 'no adapter'}). Staying on WebGL2.`;
        this.emitState();
        return false;
      }
    }

    this.switchingBackend = true;
    this.statusMessage = next === 'webgpu'
      ? 'Initializing Pure WebGPU Compute Software Rasterizer (WGSL)…'
      : 'Switching back to WebGL2 (GLSL ES 3.00) renderer…';
    this.emitState();

    const parent = this.glCanvas.parentElement;
    if (!parent) {
      this.switchingBackend = false;
      return false;
    }

    // Create fresh sibling canvas before disposing old context
    const newCanvas = document.createElement('canvas');
    newCanvas.className = this.glCanvas.className;
    newCanvas.dataset.el = 'gl';

    try {
      let nextRenderer: IPointCloudRenderer;
      if (next === 'webgpu') {
        nextRenderer = await WebGpuPointCloudRenderer.create(newCanvas);
      } else {
        nextRenderer = new PointCloudRenderer(newCanvas);
      }

      // Swap canvas into DOM & dispose old renderer cleanly
      parent.insertBefore(newCanvas, this.glCanvas);
      const oldCanvas = this.glCanvas;
      const oldRenderer = this.renderer;
      this.glCanvas = newCanvas;
      this.renderer = nextRenderer;
      this.backend = next;
      this.bindCanvasEvents(newCanvas);
      oldRenderer.dispose?.();
      oldCanvas.remove();

      // Upload current CPU octree cloud (or re-generate GPU cloud if switching back to WebGL2 from >10M)
      this.gpuGeneratedPoints = null;
      this.renderer.uploadPointCloud(this.cloud);
      if (this.config.pointBudget > this.renderer.maxSupportedPoints) {
        this.config.pointBudget = this.cloud.count;
      }

      this.statusMessage = next === 'webgpu'
        ? `Pure WebGPU Compute Rasterizer active (up to ${(this.renderer.maxSupportedPoints / 1_000_000).toFixed(0)}M pts, zero-pass 32-bit pick). Try 10M / 25M / 50M!`
        : 'WebGL2 renderer active (Hardware gl.POINTS + MRT EDL + 17×17 Scissor RGBA32UI picking).';
      this.switchingBackend = false;
      this.emitState();
      return true;
    } catch (err) {
      newCanvas.remove();
      this.switchingBackend = false;
      this.statusMessage = `Backend switch failed: ${err instanceof Error ? err.message : String(err)}`;
      this.emitState();
      return false;
    }
  }

  /**
   * WebGPU-Exclusive GPU Procedural Point-Cloud Scaling (10M / 25M / 50M points directly in VRAM in <50 ms!).
   */
  async generateWebGpuScale(targetPoints: number): Promise<void> {
    if (this.backend !== 'webgpu') {
      const ok = await this.setBackend('webgpu');
      if (!ok) return;
    }
    if (!this.renderer.generateGpuPointCloud) return;

    const clamped = Math.min(targetPoints, this.renderer.maxSupportedPoints);
    this.statusMessage = `Dispatching WGSL compute generator for ${(clamped / 1_000_000).toFixed(0)}M SoMa LiDAR points directly into VRAM…`;
    this.emitState();

    const res = await this.renderer.generateGpuPointCloud(clamped);
    this.gpuGeneratedPoints = res.count;
    this.config.pointBudget = res.count;
    this.statusMessage = `GPU-generated ${(res.count / 1_000_000).toFixed(1)}M points in ${res.genMs.toFixed(1)} ms (${res.vramMb} MB VRAM) · Schütz Compute Rasterizer active!`;
    this.emitState();
  }

  getActivePlane(): ConstructionPlane | null {
    if (!this.doc.activePlaneId) return null;
    return this.doc.planes.find((p) => p.id === this.doc.activePlaneId) ?? null;
  }

  getSnapshot(): WorkbenchStateSnapshot {
    return {
      backend: this.backend,
      webgpuSupported: this.webgpuSupported,
      webgpuStatusNote: this.webgpuStatusNote,
      switchingBackend: this.switchingBackend,
      gpuGeneratedPoints: this.gpuGeneratedPoints,
      maxSupportedPoints: this.renderer.maxSupportedPoints,
      tool: this.tool,
      snapMode: this.snapMode,
      activeLayer: this.activeLayer,
      projection: this.camera.projection,
      colorMode: this.config.colorMode,
      edlEnabled: this.config.edlEnabled,
      simulateFloat32Jitter: this.config.simulateFloat32Jitter,
      clipEnabled: this.config.clipEnabled,
      clipInvert: this.config.clipInvert,
      sliceEnabled: this.config.sliceEnabled,
      sliceAxis: this.config.sliceAxis,
      slicePos: this.config.slicePos,
      sliceHalfThick: this.config.sliceHalfThick,
      showOctreeBounds: this.config.showOctreeBounds,
      pointSize: this.config.pointSize,
      pointBudget: this.config.pointBudget,
      classMask: this.config.classMask,
      origin: this.origin,
      sourceName: this.gpuGeneratedPoints
        ? `SoMa Corridor GPU Compute (${(this.gpuGeneratedPoints / 1_000_000).toFixed(1)}M pts)`
        : this.cloud.sourceName,
      activePlane: this.getActivePlane(),
      doc: this.doc,
      hoverSnap: this.hoverSnap,
      telemetry: this.telemetry,
      draftVertexCount: this.draftPoints.length,
      statusMessage: this.statusMessage,
    };
  }

  private emitState(): void {
    this.callbacks.onStateChange?.(this.getSnapshot());
    if (this.config.sliceEnabled) this.drawCrossSectionProfile();
  }

  setTool(tool: CadTool): void {
    this.tool = tool;
    this.draftPoints = [];
    const hints: Record<CadTool, string> = {
      inspect: 'Inspect · Hover for sub-ms 32-bit GPU pick & NAD83 UTM readout',
      'measure-dist': '3D Distance · Click start point, then end point (slope, dH, dZ, grade %, azimuth)',
      'measure-clearance': 'Overhead Clearance · Click any overhead wire or signal mast to measure clearance to ground',
      'draft-polyline': `Draft Polyline (${this.activeLayer}) · Click vertices, double-click or press Enter to commit`,
      'measure-area': 'Polygon Area · Click 3+ corners, double-click or press Enter to close & measure area',
      'plane-ransac': 'RANSAC Plane Fit · Click any roadway, sidewalk, or building facade to fit a CAD construction plane',
      'plane-3pt': '3-Point Plane · Click 3 non-collinear points to define a custom construction plane',
    };
    this.statusMessage = hints[tool];
    this.emitState();
  }

  setSnapMode(mode: SnapMode): void {
    this.snapMode = mode;
    this.statusMessage = `Snap mode → ${mode}`;
    this.emitState();
  }

  setActiveLayer(layer: CadLayerName): void {
    this.activeLayer = layer;
    this.emitState();
  }

  setColorMode(mode: ColorMode): void {
    this.config.colorMode = mode;
    this.emitState();
  }

  setProjection(mode: ProjectionMode): void {
    this.camera.projection = mode;
    this.emitState();
  }

  setStandardView(view: StandardView): void {
    this.camera.setStandardView(view, this.cloud.bounds);
    this.emitState();
  }

  toggleEdl(enabled: boolean): void {
    this.config.edlEnabled = enabled;
    this.emitState();
  }

  toggleFloat32Jitter(simulate: boolean): void {
    this.config.simulateFloat32Jitter = simulate;
    this.statusMessage = simulate
      ? 'Naive Float32 UTM active — notice exact 0.25 m IEEE-754 quantization steps at Northing 4,181,624 m!'
      : 'Production RTC (Float64 anchor + local Float32 offset) — sub-millimeter stability restored.';
    this.emitState();
  }

  toggleOctreeBounds(show: boolean): void {
    this.config.showOctreeBounds = show;
    this.emitState();
  }

  setPointSize(size: number): void {
    this.config.pointSize = size;
    this.emitState();
  }

  setPointBudget(budget: number): void {
    this.config.pointBudget = budget;
    this.emitState();
  }

  toggleClassBit(cls: number): void {
    this.config.classMask ^= (1 << cls);
    this.emitState();
  }

  setClipEnabled(enabled: boolean): void {
    this.config.clipEnabled = enabled;
    this.emitState();
  }

  setClipInvert(invert: boolean): void {
    this.config.clipInvert = invert;
    this.emitState();
  }

  setClipBounds(axis: 0 | 1 | 2, bound: 'min' | 'max', value: number): void {
    this.config.clipBox[bound][axis] = value;
    if (this.config.clipBox.min[axis] > this.config.clipBox.max[axis] - 0.5) {
      if (bound === 'min') this.config.clipBox.max[axis] = value + 0.5;
      else this.config.clipBox.min[axis] = value - 0.5;
    }
    this.emitState();
  }

  setSliceEnabled(enabled: boolean): void {
    this.config.sliceEnabled = enabled;
    if (enabled) this.drawCrossSectionProfile();
    this.emitState();
  }

  setSliceAxis(axis: 'x' | 'y'): void {
    this.config.sliceAxis = axis;
    if (this.config.sliceEnabled) this.drawCrossSectionProfile();
    this.emitState();
  }

  setSlicePos(pos: number): void {
    this.config.slicePos = pos;
    if (this.config.sliceEnabled) this.drawCrossSectionProfile();
    this.emitState();
  }

  setSliceHalfThick(thick: number): void {
    this.config.sliceHalfThick = thick;
    if (this.config.sliceEnabled) this.drawCrossSectionProfile();
    this.emitState();
  }

  alignCameraToPlane(): void {
    const pl = this.getActivePlane();
    if (!pl) return;
    this.camera.alignToPlane(pl);
    this.statusMessage = `Camera aligned perpendicular to ${pl.name}`;
    this.emitState();
  }

  clearActivePlane(): void {
    this.doc.activePlaneId = null;
    if (this.config.colorMode === 'plane-deviation') this.config.colorMode = 'rgb';
    this.emitState();
  }

  clearDeliverables(): void {
    this.doc.polylines = [];
    this.doc.distances = [];
    this.doc.clearances = [];
    this.doc.planes = [];
    this.doc.activePlaneId = null;
    this.draftPoints = [];
    this.statusMessage = 'Cleared all drafted CAD entities & measurements.';
    this.emitState();
  }

  restoreSampleDeliverables(): void {
    this.doc = createInitialSurveyDeliverables(this.cloud);
    this.draftPoints = [];
    this.statusMessage = 'Restored SoMa corridor sample deliverables.';
    this.emitState();
  }

  regenerateDensity(pointCount: number): void {
    // Above 10M (or when on WebGPU and choosing >=10M), use GPU Compute procedural generation!
    if (pointCount >= 10_000_000 && (this.backend === 'webgpu' || pointCount > 10_000_000)) {
      void this.generateWebGpuScale(pointCount);
      return;
    }

    const t0 = performance.now();
    this.gpuGeneratedPoints = null;
    this.statusMessage = `Generating ${(pointCount / 1_000_000).toFixed(1)}M-point SoMa LiDAR corridor + spatial octree…`;
    this.emitState();
    this.cloud = generateSomaCorridorLiDAR(pointCount);
    this.origin = { ...SOMA_SURVEY_ORIGIN };
    this.config.utmOrigin = [this.origin.easting, this.origin.northing, this.origin.elevation];
    this.config.pointBudget = Math.min(pointCount, Math.max(this.config.pointBudget, pointCount));
    this.renderer.uploadPointCloud(this.cloud);
    this.doc = createInitialSurveyDeliverables(this.cloud);
    const ms = Math.round(performance.now() - t0);
    this.statusMessage = `Built ${(this.cloud.count / 1_000_000).toFixed(2)}M points + ${this.cloud.nodes.length}-node spatial octree in ${ms} ms.`;
    this.emitState();
  }

  async loadLocalFile(file: File): Promise<void> {
    try {
      this.statusMessage = `Parsing ${file.name}…`;
      this.emitState();
      const loaded = await loadPointCloudFile(file);
      this.cloud = loaded.cloud;
      this.gpuGeneratedPoints = null;
      this.origin = loaded.origin;
      this.config.utmOrigin = [this.origin.easting, this.origin.northing, this.origin.elevation];
      this.config.clipEnabled = false;
      this.config.sliceEnabled = false;
      this.config.clipBox = {
        min: [...this.cloud.bounds.min],
        max: [...this.cloud.bounds.max],
      };
      this.config.pointBudget = this.cloud.count;
      this.doc = { polylines: [], distances: [], clearances: [], planes: [], activePlaneId: null };
      this.renderer.uploadPointCloud(this.cloud);
      this.camera.setStandardView('iso', this.cloud.bounds);
      this.statusMessage = `Loaded ${file.name}: ${this.cloud.count.toLocaleString()} pts (${this.origin.crsName})`;
      this.emitState();
    } catch (err) {
      this.statusMessage = `File load error: ${err instanceof Error ? err.message : String(err)}`;
      this.emitState();
    }
  }

  exportDXF(): void {
    const dxf = exportDeliverablesToDXF(this.doc, this.origin);
    downloadTextFile(dxf, 'mach9-soma-survey-deliverables.dxf', 'application/dxf');
    this.statusMessage = 'Exported AutoCAD .DXF in NAD83 / UTM Zone 10N coordinates.';
    this.emitState();
  }

  exportGeoJSON(): void {
    const gj = exportDeliverablesToGeoJSON(this.doc, this.origin);
    downloadTextFile(gj, 'mach9-soma-survey-deliverables.geojson', 'application/geo+json');
    this.statusMessage = 'Exported GeoJSON FeatureCollection with 3D engineering properties.';
    this.emitState();
  }

  runShowcaseScenario(id: ShowcaseScenarioId): void {
    this.config.simulateFloat32Jitter = false;
    this.config.clipEnabled = false;
    this.config.sliceEnabled = false;
    this.config.showOctreeBounds = false;
    this.config.colorMode = 'rgb';
    this.config.edlEnabled = true;

    switch (id) {
      case 'overview': {
        this.camera.setStandardView('iso', this.cloud.bounds);
        this.setTool('inspect');
        this.statusMessage = 'SoMa Corridor Overview · Toggle WebGL2 ↔ Pure WebGPU Compute in the top bar.';
        break;
      }
      case 'large-coords': {
        this.camera.projection = 'perspective';
        this.camera.target = [-16, 7.0, 0.2];
        this.camera.yaw = -0.82;
        this.camera.pitch = 0.28;
        this.camera.distance = 8.5;
        this.config.simulateFloat32Jitter = true;
        this.statusMessage = 'DEMO: Naive Float32 at Northing 4,181,624 m quantizes vertices into 0.25 m blocks — toggle RTC Precision to restore mm fidelity!';
        break;
      }
      case 'gpu-picking-snap': {
        this.camera.projection = 'perspective';
        this.camera.target = [15.5, -7.0, 0.2];
        this.camera.yaw = 0.72;
        this.camera.pitch = 0.34;
        this.camera.distance = 10.5;
        this.snapMode = 'curb-edge';
        this.activeLayer = 'CURB_FLOWLINE';
        this.setTool('draft-polyline');
        this.statusMessage = 'DEMO: Hover the curb — 32-bit GPU pick + PCA Curb Edge Snap locks onto the 15 cm gutter flowline!';
        break;
      }
      case 'ransac-plane': {
        this.camera.projection = 'perspective';
        this.camera.target = [-18, 0.5, 0.0];
        this.camera.yaw = -0.62;
        this.camera.pitch = 0.42;
        this.camera.distance = 17.0;
        const { xyz } = queryPointsInRadius(this.cloud, [-18, 2.5, -0.35], 3.2, 500);
        const plane = fitPlaneRansac(xyz, 0.03, 140, 'Roadway Crown Plane');
        if (plane) {
          this.doc.planes = [plane];
          this.doc.activePlaneId = plane.id;
          this.config.colorMode = 'plane-deviation';
          this.snapMode = 'plane-lock';
          this.statusMessage = `DEMO: RANSAC plane fit (${plane.inlierCount} inliers, RMS ${plane.rmsErrorMm.toFixed(1)} mm, slope ${plane.slopePct.toFixed(2)}%) + ±60 mm heatmap!`;
        }
        break;
      }
      case 'cross-section': {
        this.config.sliceEnabled = true;
        this.config.sliceAxis = 'x';
        this.config.slicePos = -18.0;
        this.config.sliceHalfThick = 0.45;
        this.config.colorMode = 'classification';
        this.camera.target = [-18.0, 0.0, 2.0];
        this.camera.yaw = 0.08;
        this.camera.pitch = 0.14;
        this.camera.distance = 24.0;
        this.camera.projection = 'orthographic';
        this.statusMessage = 'DEMO: Corridor Cross-Section Slicer (0.90 m slice at X=-18 m) with live 2D elevation profile strip below!';
        break;
      }
      case 'wire-clearance': {
        this.camera.projection = 'perspective';
        this.camera.target = [24.0, 0.0, 3.6];
        this.camera.yaw = -0.45;
        this.camera.pitch = 0.18;
        this.camera.distance = 22.0;
        this.config.colorMode = 'classification';
        this.setTool('measure-clearance');
        this.statusMessage = 'DEMO: Overhead Catenary Wire Clearance (6.39 m PASS) · Click any yellow wire span to measure clearance to ground!';
        break;
      }
      case 'octree-lod': {
        this.camera.setStandardView('iso', this.cloud.bounds);
        this.config.showOctreeBounds = true;
        this.config.colorMode = 'elevation';
        this.statusMessage = 'DEMO: Spatial Octree + Frustum Culling + Screen-Space Error LOD bounds (cyan = full density, amber = distance-budgeted).';
        break;
      }
    }
    this.emitState();
  }

  commitCurrentDraft(): void {
    if (this.tool === 'draft-polyline' && this.draftPoints.length >= 2) {
      const poly = createPolyline(this.draftPoints, this.activeLayer, false);
      this.doc.polylines.push(poly);
      this.statusMessage = `Committed ${poly.layer} polyline (${poly.points.length} vertices, ${poly.totalLengthM.toFixed(2)} m).`;
      this.draftPoints = [];
      this.emitState();
    } else if (this.tool === 'measure-area' && this.draftPoints.length >= 3) {
      const poly = createPolyline(this.draftPoints, 'BUILDING_FACE', true);
      this.doc.polylines.push(poly);
      this.statusMessage = `Closed area polygon: ${(poly.areaM2 ?? 0).toFixed(2)} m² (${((poly.areaM2 ?? 0) * 10.7639).toFixed(1)} ft²).`;
      this.draftPoints = [];
      this.emitState();
    }
  }

  private async pickUniversal(offsetX: number, offsetY: number): Promise<PickHit | null> {
    if (this.renderer.pickAtAsync) {
      return this.renderer.pickAtAsync(offsetX, offsetY, this.camera, this.config);
    }
    return this.renderer.pickAt(offsetX, offsetY, this.camera, this.config);
  }

  private snapFromPick(hit: PickHit): SnapResult {
    const res = resolveCadSnap(
      this.cloud,
      hit.position,
      hit.pointIndex < this.cloud.count ? hit.pointIndex : 0,
      this.snapMode,
      this.doc,
      this.getActivePlane(),
    );
    // Preserve true GPU-picked point index, class & intensity even for 50M GPU-generated points
    return {
      ...res,
      pointIndex: hit.pointIndex,
      pointClass: hit.pointClass,
      pointIntensity: hit.pointIntensity,
    };
  }

  private async handleCanvasClick(offsetX: number, offsetY: number): Promise<void> {
    const pick = await this.pickUniversal(offsetX, offsetY);
    const activePlane = this.getActivePlane();

    let resolvedPos: Vec3 | null = null;
    let snapRes: SnapResult | null = null;

    if (pick) {
      snapRes = this.snapFromPick(pick);
      resolvedPos = snapRes.position;
      this.hoverSnap = snapRes;
    } else if (activePlane) {
      const ray = this.camera.screenToRay(offsetX, offsetY, this.glCanvas.clientWidth, this.glCanvas.clientHeight);
      resolvedPos = intersectRayPlane(ray, activePlane.origin, activePlane.normal);
    }

    if (!resolvedPos) return;

    switch (this.tool) {
      case 'inspect': {
        const utm = localToUtm(resolvedPos, this.origin);
        const clsName = snapRes ? (ASPRS_CLASS_NAMES[snapRes.pointClass] ?? `Class ${snapRes.pointClass}`) : 'Plane';
        this.statusMessage = `Picked #${snapRes?.pointIndex.toLocaleString() ?? 'plane'} · E ${utm[0].toFixed(3)} m, N ${utm[1].toFixed(3)} m, Z ${utm[2].toFixed(3)} m · ${clsName}`;
        break;
      }
      case 'measure-dist': {
        this.draftPoints.push(resolvedPos);
        if (this.draftPoints.length === 2) {
          const m = createDistanceMeasurement(this.draftPoints[0], this.draftPoints[1]);
          this.doc.distances.push(m);
          this.statusMessage = `Measured ${m.slopeDistM.toFixed(3)} m (dH ${m.horizDistM.toFixed(2)} m, dZ ${m.deltaZM >= 0 ? '+' : ''}${m.deltaZM.toFixed(3)} m, grade ${m.gradePct.toFixed(2)}%, az ${m.azimuthDeg.toFixed(1)}°)`;
          this.draftPoints = [];
        } else {
          this.statusMessage = '3D Distance · Start point locked — click end point.';
        }
        break;
      }
      case 'measure-clearance': {
        const clr = computeVerticalClearance(this.cloud, resolvedPos);
        this.doc.clearances.push(clr);
        this.statusMessage = `Vertical Clearance: ${clr.clearanceM.toFixed(3)} m (${clr.clearanceFt.toFixed(2)} ft) · ${clr.status} (18 ft / 5.5 m threshold)`;
        break;
      }
      case 'draft-polyline':
      case 'measure-area': {
        this.draftPoints.push(resolvedPos);
        this.statusMessage = `${this.tool === 'draft-polyline' ? this.activeLayer : 'Polygon'} · ${this.draftPoints.length} vertices (Enter or double-click to finish)`;
        break;
      }
      case 'plane-ransac': {
        const { xyz } = queryPointsInRadius(this.cloud, resolvedPos, 2.4, 520);
        const plane = fitPlaneRansac(xyz, 0.032, 140, `RANSAC Plane #${this.doc.planes.length + 1}`);
        if (plane) {
          this.doc.planes.push(plane);
          this.doc.activePlaneId = plane.id;
          this.config.colorMode = 'plane-deviation';
          this.statusMessage = `Fitted ${plane.name}: ${plane.inlierCount} inliers, RMS ${plane.rmsErrorMm.toFixed(1)} mm, slope ${plane.slopeDeg.toFixed(2)}° (${plane.slopePct.toFixed(2)}%)`;
        } else {
          this.statusMessage = 'RANSAC needed more nearby coplanar points — try clicking roadway, sidewalk, or building wall.';
        }
        break;
      }
      case 'plane-3pt': {
        this.draftPoints.push(resolvedPos);
        if (this.draftPoints.length === 3) {
          const plane = buildPlaneFrom3Points(this.draftPoints[0], this.draftPoints[1], this.draftPoints[2], `3-Pt Plane #${this.doc.planes.length + 1}`);
          if (plane) {
            this.doc.planes.push(plane);
            this.doc.activePlaneId = plane.id;
            this.config.colorMode = 'plane-deviation';
            this.statusMessage = `Created ${plane.name} · Slope ${plane.slopeDeg.toFixed(2)}° (${plane.slopePct.toFixed(2)}%)`;
          }
          this.draftPoints = [];
        } else {
          this.statusMessage = `3-Point Plane · Point ${this.draftPoints.length}/3 set.`;
        }
        break;
      }
    }
    this.emitState();
  }

  private bindCanvasEvents(el: HTMLCanvasElement): void {
    this.canvasAbort?.abort();
    const ac = new AbortController();
    this.canvasAbort = ac;
    const sig = { signal: ac.signal };

    el.addEventListener('contextmenu', (e) => e.preventDefault(), sig);

    el.addEventListener('pointerdown', (e) => {
      el.setPointerCapture(e.pointerId);
      this.lastX = e.clientX;
      this.lastY = e.clientY;
      this.dragStartX = e.clientX;
      this.dragStartY = e.clientY;
      this.dragMoved = false;

      // Use last hovered 3D point immediately for crisp pivot-on-pick orbit (works identically on WebGL2 & async WebGPU!)
      this.dragPivot = this.hoverSnap?.position ?? this.camera.target;
      if (!this.hoverSnap) {
        const rect = el.getBoundingClientRect();
        const syncHit = this.renderer.pickAt(e.clientX - rect.left, e.clientY - rect.top, this.camera, this.config);
        if (syncHit) this.dragPivot = syncHit.position;
      }

      if (e.button === 2 || e.button === 1 || e.shiftKey) {
        this.dragging = 'pan';
      } else {
        this.dragging = 'orbit';
        this.camera.activePivot = this.dragPivot;
      }
    }, sig);

    el.addEventListener('pointermove', (e) => {
      const rect = el.getBoundingClientRect();
      const ox = e.clientX - rect.left;
      const oy = e.clientY - rect.top;

      if (this.dragging !== 'none') {
        const dx = e.clientX - this.lastX;
        const dy = e.clientY - this.lastY;
        if (Math.hypot(e.clientX - this.dragStartX, e.clientY - this.dragStartY) > 4) {
          this.dragMoved = true;
        }
        if (this.dragging === 'orbit') {
          this.camera.orbitAround(dx, dy, this.dragPivot);
        } else if (this.dragging === 'pan') {
          this.camera.pan(dx, dy, el.clientHeight, this.dragPivot);
        }
        this.lastX = e.clientX;
        this.lastY = e.clientY;
        return;
      }

      const now = performance.now();
      if (now - this.lastHoverPickTs > 36) {
        this.lastHoverPickTs = now;
        void this.pickUniversal(ox, oy).then((hit) => {
          if (this.disposed || this.dragging !== 'none') return;
          this.hoverSnap = hit ? this.snapFromPick(hit) : null;
        });
      }
    }, sig);

    el.addEventListener('pointerup', (e) => {
      if (el.hasPointerCapture(e.pointerId)) el.releasePointerCapture(e.pointerId);
      const wasClick = !this.dragMoved && e.button === 0;
      this.dragging = 'none';
      this.camera.activePivot = null;
      if (wasClick) {
        const rect = el.getBoundingClientRect();
        void this.handleCanvasClick(e.clientX - rect.left, e.clientY - rect.top);
      }
    }, sig);

    el.addEventListener('dblclick', () => {
      this.commitCurrentDraft();
    }, sig);

    el.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.camera.zoom(e.deltaY, this.hoverSnap?.position ?? null);
    }, { passive: false, signal: ac.signal });

    el.addEventListener('dragover', (e) => { e.preventDefault(); }, sig);
    el.addEventListener('drop', (e) => {
      e.preventDefault();
      const file = e.dataTransfer?.files?.[0];
      if (file) void this.loadLocalFile(file);
    }, sig);
  }

  private onKeyDown = (e: KeyboardEvent): void => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) {
      return;
    }
    if (e.key === 'Enter') {
      this.commitCurrentDraft();
    } else if (e.key === 'Escape') {
      this.draftPoints = [];
      this.setTool('inspect');
    } else if (e.key === '1') {
      this.setStandardView('iso');
    } else if (e.key === '2') {
      this.setStandardView('top');
    } else if (e.key === '3') {
      this.setStandardView('front');
    } else if (e.key === '4') {
      this.setStandardView('right');
    } else if (e.key.toLowerCase() === 'o') {
      this.setProjection(this.camera.projection === 'perspective' ? 'orthographic' : 'perspective');
    }
  };

  private startLoop(): void {
    const tick = () => {
      if (this.disposed) return;
      if (!this.switchingBackend) {
        const activePlane = this.getActivePlane();
        this.telemetry = this.renderer.render(
          this.camera,
          this.config,
          this.doc,
          this.draftPoints,
          this.hoverSnap?.position ?? null,
          activePlane,
        );
        this.draw2dHudLabels();

        const now = performance.now();
        if (now - this.lastTelemetryEmitTs > 120) {
          this.lastTelemetryEmitTs = now;
          this.callbacks.onTelemetry?.(this.telemetry, this.hoverSnap);
        }
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private draw2dHudLabels(): void {
    const c = this.overlay2d;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = this.glCanvas.clientWidth;
    const h = this.glCanvas.clientHeight;
    if (w <= 0 || h <= 0) return;

    const pw = Math.floor(w * dpr);
    const ph = Math.floor(h * dpr);
    if (c.width !== pw || c.height !== ph) {
      c.width = pw;
      c.height = ph;
    }
    const ctx = c.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const { vp } = this.camera.getViewProjection(w / h);
    const project = (p: Vec3): [number, number] | null => {
      const clip = transformPoint4(vp, p);
      if (clip[3] <= 0.05) return null;
      const nx = clip[0] / clip[3];
      const ny = clip[1] / clip[3];
      const nz = clip[2] / clip[3];
      if (nz < -1 || nz > 1 || nx < -1.1 || nx > 1.1 || ny < -1.1 || ny > 1.1) return null;
      return [(nx * 0.5 + 0.5) * w, (1 - (ny * 0.5 + 0.5)) * h];
    };

    const drawPill = (x: number, y: number, text: string, accent: string) => {
      ctx.font = '600 11px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
      const padX = 7;
      const tw = ctx.measureText(text).width;
      const bw = tw + padX * 2;
      const bh = 20;
      const bx = x - bw * 0.5;
      const by = y - bh - 6;

      ctx.fillStyle = 'rgba(10, 15, 28, 0.88)';
      ctx.strokeStyle = accent;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.roundRect(bx, by, bw, bh, 5);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = '#f1f5f9';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, bx + padX, by + bh * 0.5 + 0.5);
    };

    for (const m of this.doc.distances) {
      const mid: Vec3 = [(m.a[0] + m.b[0]) * 0.5, (m.a[1] + m.b[1]) * 0.5, (m.a[2] + m.b[2]) * 0.5];
      const sp = project(mid);
      if (sp) {
        drawPill(sp[0], sp[1], `${m.slopeDistM.toFixed(2)} m · ΔZ ${m.deltaZM >= 0 ? '+' : ''}${m.deltaZM.toFixed(2)} m · ${m.gradePct.toFixed(1)}%`, '#facc15');
      }
    }

    for (const cl of this.doc.clearances) {
      const mid: Vec3 = [cl.topPoint[0], cl.topPoint[1], (cl.topPoint[2] + cl.groundPoint[2]) * 0.5];
      const sp = project(mid);
      if (sp) {
        drawPill(sp[0], sp[1], `CLR ${cl.clearanceM.toFixed(2)} m (${cl.clearanceFt.toFixed(1)} ft) · ${cl.status}`, cl.status === 'PASS' ? '#34d399' : '#f87171');
      }
    }

    for (const poly of this.doc.polylines) {
      if (poly.points.length === 0) continue;
      const anchor = poly.points[Math.floor(poly.points.length / 2)];
      const sp = project(anchor);
      if (sp) {
        const lbl = poly.closed && poly.areaM2 !== undefined
          ? `${poly.layer} · ${poly.areaM2.toFixed(1)} m²`
          : `${poly.layer} · ${poly.totalLengthM.toFixed(1)} m`;
        drawPill(sp[0], sp[1], lbl, CAD_LAYER_COLORS[poly.layer] ?? '#38bdf8');
      }
    }

    const activePlane = this.getActivePlane();
    if (activePlane) {
      const sp = project(activePlane.origin);
      if (sp) {
        drawPill(sp[0], sp[1], `${activePlane.name} · RMS ${activePlane.rmsErrorMm.toFixed(1)} mm · ${activePlane.slopePct.toFixed(2)}%`, '#34d399');
      }
    }

    if (this.hoverSnap) {
      const sp = project(this.hoverSnap.position);
      if (sp) {
        ctx.strokeStyle = '#2dd4bf';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(sp[0], sp[1], 7, 0, Math.PI * 2);
        ctx.stroke();
        if (this.hoverSnap.modeUsed !== 'nearest') {
          drawPill(sp[0], sp[1] - 6, this.hoverSnap.detail, '#2dd4bf');
        }
      }
    }
  }

  drawCrossSectionProfile(): void {
    const canvas = this.profileCanvas;
    if (!canvas || !this.config.sliceEnabled) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = canvas.clientWidth || 640;
    const h = canvas.clientHeight || 132;
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = '#090f1d';
    ctx.fillRect(0, 0, w, h);

    const slice = extractCrossSectionSlice(
      this.cloud,
      this.config.slicePos,
      this.config.sliceAxis,
      this.config.sliceHalfThick,
      14000,
    );

    const padL = 42, padR = 16, padT = 18, padB = 22;
    const plotW = Math.max(10, w - padL - padR);
    const plotH = Math.max(10, h - padT - padB);

    const latSpan = Math.max(1, slice.maxLat - slice.minLat);
    const zSpan = Math.max(2, slice.maxZ - slice.minZ);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) {
      const y = padT + (plotH * k) / 4;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + plotW, y); ctx.stroke();
    }

    const clsHex: Record<number, string> = {
      2: '#94a3b8', 11: '#38bdf8', 6: '#fb923c', 5: '#4ade80', 14: '#facc15', 15: '#c084fc', 1: '#e2e8f0',
    };
    for (let i = 0; i < slice.count; i++) {
      const lx = padL + ((slice.lateral[i] - slice.minLat) / latSpan) * plotW;
      const ly = padT + plotH - ((slice.elevation[i] - slice.minZ) / zSpan) * plotH;
      ctx.fillStyle = clsHex[slice.classes[i]] ?? '#cbd5e1';
      ctx.fillRect(lx, ly, 1.8, 1.8);
    }

    ctx.fillStyle = '#94a3b8';
    ctx.font = '500 10px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillText(`2D CROSS-SECTION PROFILE · ${this.config.sliceAxis.toUpperCase()} = ${this.config.slicePos.toFixed(1)} m ± ${this.config.sliceHalfThick.toFixed(2)} m (${slice.count.toLocaleString()} pts)`, padL, 12);
    ctx.fillText(`${(this.origin.elevation + slice.maxZ).toFixed(1)}m`, 4, padT + 8);
    ctx.fillText(`${(this.origin.elevation + slice.minZ).toFixed(1)}m`, 4, padT + plotH);
    ctx.fillText(`${slice.minLat.toFixed(1)} m`, padL, h - 6);
    ctx.fillText(`${slice.maxLat.toFixed(1)} m`, padL + plotW - 42, h - 6);
  }

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    this.canvasAbort?.abort();
    window.removeEventListener('keydown', this.onKeyDown);
    this.renderer.dispose?.();
  }
}

function downloadTextFile(content: string, filename: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
