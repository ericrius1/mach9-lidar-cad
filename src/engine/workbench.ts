import {
  type ConstructionPlane,
  type SurveyOrigin,
  type Vec3,
  fitPlaneRansac,
  localToUtm,
} from './math';
import { CadCamera } from './camera';
import {
  type CadDocument,
  type SnapResult,
  createDistanceMeasurement,
  createPolyline,
  exportDeliverablesToDXF,
  exportDeliverablesToGeoJSON,
  resolveGpuCadSnap,
} from './cadTools';
import { loadPointCloudFile } from './pointCloudLoader';
import { type HardwareProfileId, HARDWARE_PROFILES } from './profiles';
import {
  type ColorMode,
  type FrameTelemetry,
  type RenderConfig,
  type RenderStyle,
} from './rendererTypes';
import { MARINA_SURVEY_ORIGIN } from './sceneSpec';
import { getWasmCoreSync } from './wasmCore';
import { PureWebGpuRenderer, WebGpuUnavailableError } from './webgpuRenderer';
import { FirstPersonController, type MovementMode } from './firstPersonControls';
import { IMAGE_WORLD_PRESETS, loadPresetImageWorld, type ImageWorldGpuPayload } from './imageWorld';
import { generateImageWorldFromFile, type DepthBackendChoice } from './depthPipeline';
import {
  FileCopcByteSource,
  HttpCopcByteSource,
  streamCopcCloud,
  type CopcByteSource,
} from './copcStreamer';

export type SimplifiedTool = 'inspect' | 'measure' | 'draft' | 'plane-ransac' | 'slice';
export type CameraPresetId = 'overview' | 'viaduct' | 'rotunda';
export type ShowcaseScenarioId =
  | 'overview'
  | 'viaduct'
  | 'ransac-plane'
  | 'cross-section'
  | 'large-coords'
  | 'gaussian-surfels'
  | 'rotunda-closeup';

export interface CrossSectionSample {
  u: number;
  z: number;
  cls: number;
}

export interface WorkbenchSnapshot {
  tool: SimplifiedTool;
  pcaSnapEnabled: boolean;
  config: RenderConfig;
  telemetry: FrameTelemetry;
  origin: SurveyOrigin;
  hoverSnap: SnapResult | null;
  activeDraftCount: number;
  doc: CadDocument;
  activePlane: ConstructionPlane | null;
  statusMessage: string;
  crossSectionSamples: CrossSectionSample[];
  loadingProgress: number;
  loadingLabel: string;
  webgpuError: string | null;
  movementMode: MovementMode;
  activeImageWorldId: string | null;
  activeImageWorldTitle: string | null;
}

export type WorkbenchListener = (snapshot: WorkbenchSnapshot) => void;

/**
 * Pure WebGPU LiDAR & 2D Gaussian Surfel CAD Workbench Controller.
 * Zero WebGL2 fallback; supports 10M (Lite) -> 50M (Air M5) -> 150M (M3 Max) -> 500M (PC Ultra) stored points!
 */
export class LidarCadWorkbench {
  readonly canvas: HTMLCanvasElement;
  readonly camera: CadCamera;
  readonly fp: FirstPersonController;
  private renderer: PureWebGpuRenderer | null = null;
  private lastLoopTs = performance.now();
  activeImageWorldId: string | null = null;
  activeImageWorldTitle: string | null = null;

  origin: SurveyOrigin = { ...MARINA_SURVEY_ORIGIN };
  tool: SimplifiedTool = 'inspect';
  pcaSnapEnabled = true;

  config: RenderConfig = {
    renderStyle: 'points',
    colorMode: 'solarpunk',
    edlEnabled: true,
    edlStrength: 0.72,
    lodEnabled: true,
    hizEnabled: true,
    holeFillEnabled: true,
    simulateFloat32Jitter: false,
    utmOrigin: [MARINA_SURVEY_ORIGIN.easting, MARINA_SURVEY_ORIGIN.northing, MARINA_SURVEY_ORIGIN.elevation],
    sliceEnabled: false,
    sliceAxis: 'x',
    slicePos: 0,
    sliceHalfThick: 2.8,
    clipEnabled: false,
    clipBox: { min: [-96, -54, 0], max: [96, 86, 52] },
  };

  doc: CadDocument = {
    polylines: [],
    distances: [],
    clearances: [],
    planes: [],
    activePlaneId: null,
  };

  activeDraftPoints: Vec3[] = [];
  hoverSnap: SnapResult | null = null;
  statusMessage = 'Initializing Pure WebGPU engine...';
  crossSectionSamples: CrossSectionSample[] = [];
  loadingProgress = 0;
  loadingLabel = 'Booting Pure WebGPU...';
  webgpuError: string | null = null;

  telemetry: FrameTelemetry = {
    profileId: 'air-m5',
    profileLabel: 'Booting...',
    gpuName: 'WebGPU',
    renderStyle: 'points',
    bytesPerPoint: 12,
    hasSubgroups: false,
    hasWasmSimd: false,
    wasmActive: false,
    hizEnabled: true,
    isVirtual: false,
    canonicalPoints: 0,
    cachedPages: 0,
    maxCachePages: 0,
    totalVirtualNodes: 0,
    pagedInTotal: 0,
    evictedTotal: 0,
    pagesInPerSec: 0,
    fps: 60,
    frameMs: 16.6,
    gpuPassMs: -1,
    rawGpuPassMs: -1,
    passMs: { cull: 0, depth: 0, hiz: 0, retestDepth: 0, id: 0, resolve: 0 },
    lastPickMs: 0,
    totalPoints: 0,
    drawnPoints: 0,
    visibleBatches: 0,
    hizCulledBatches: 0,
    totalBatches: 0,
    farBatches: 0,
    nearBatches: 0,
    shardCount: 0,
    vramMb: 0,
    surfelCount: 0,
    lodEnabled: true,
    genMs: 0,
    isGenerating: true,
    genProgress: 0,
  };

  private listeners = new Set<WorkbenchListener>();
  private rafId = 0;
  private disposed = false;

  // Multi-touch + Desktop OrbitControls state (THREE.OrbitControls parity:
  // Desktop: LMB orbit, RMB/MMB/Shift+LMB pan, wheel/pinch dolly;
  // Touch: atomic TouchEvent 1-finger ROTATE + 2-finger DOLLY_PAN!)
  private activePointers = new Map<number, { x: number; y: number; pointerType: string }>();
  private activeTouchCount = 0;
  private touchStartX = 0;
  private touchStartY = 0;
  private prevTouchX = 0;
  private prevTouchY = 0;
  private touchMoved = false;
  private dragButton = 0;
  private dragStartX = 0;
  private dragStartY = 0;
  private dragMoved = false;
  private dragPivot: Vec3 | null = null;
  private prevPinchDist = 0;
  private prevPinchMidX = 0;
  private prevPinchMidY = 0;
  private velYaw = 0;
  private velPitch = 0;
  private lastHoverPickAt = 0;
  private lastNotifyAt = 0;

  constructor(canvas: HTMLCanvasElement, initialProfileOverride?: HardwareProfileId) {
    this.canvas = canvas;
    this.camera = new CadCamera();
    this.camera.near = 0.2;
    this.camera.far = 600;
    this.fp = new FirstPersonController(canvas, this.camera, (m) => {
      if (m === 'walk') {
        this.statusMessage = 'Earth First-Person Walk — Click canvas to mouse-look · WASD move · Shift run · Space jump (2×Space Fly) · Esc release.';
      } else if (m === 'fly') {
        this.statusMessage = 'Earth First-Person Fly — WASD steer · Shift boost (up to 88 m/s) · Q up · E descend to land · F Walk · Esc release.';
      } else {
        this.statusMessage = 'CAD Orbit Controls — LMB Orbit · RMB/Shift Pan · Scroll Zoom · Drop .LAS/.PLY or any photo.';
      }
      this.notify(true);
    });
    this.setCameraPreset('overview');
    this.seedInitialDeliverables();
    this.attachPointerHandlers();
    this.attachKeyboardHandlers();
    this.startLoop();

    void this.initWebGpu(initialProfileOverride);
  }

  private async initWebGpu(profileOverride?: HardwareProfileId): Promise<void> {
    try {
      this.renderer = await PureWebGpuRenderer.create(this.canvas, (lostMsg) => {
        this.webgpuError = lostMsg;
        this.statusMessage = lostMsg;
        this.notify(true);
      });
      const qs = new URLSearchParams(window.location.search);
      const urlWorld = qs.get('world');
      const urlProfile = qs.get('profile') as HardwareProfileId | null;
      this.telemetry.gpuName = this.renderer.gpuInfo.displayLabel;

      if (urlWorld && IMAGE_WORLD_PRESETS.some((p) => p.id === urlWorld)) {
        await this.loadImageWorldPreset(urlWorld);
        return;
      }

      const chosen: HardwareProfileId =
        (urlProfile && urlProfile in HARDWARE_PROFILES ? urlProfile : null) ??
        profileOverride ??
        this.renderer.gpuInfo.recommendedProfile;

      await this.setProfile(chosen);
    } catch (err) {
      const msg = err instanceof WebGpuUnavailableError || err instanceof Error
        ? err.message
        : 'WebGPU initialization failed.';
      this.webgpuError = msg;
      this.statusMessage = msg;
      this.loadingLabel = 'WebGPU Required';
      this.telemetry.isGenerating = false;
      this.notify(true);
    }
  }

  /** Pre-seed 1 verified clearance + 1 curb flowline on the Solarpunk Marina Viaduct */
  private seedInitialDeliverables(): void {
    this.doc.clearances = [
      {
        id: 'clr-catenary-01',
        topPoint: [-14.0, -2.4, 5.93],
        groundPoint: [-14.0, -2.4, 0.13],
        clearanceM: 5.80,
        clearanceFt: 5.80 * 3.28084,
        status: 'PASS',
      },
    ];
    this.doc.polylines = [
      createPolyline(
        [
          [-44, -9.35, 0.16],
          [-20, -9.35, 0.16],
          [0, -9.35, 0.16],
          [24, -9.35, 0.16],
          [44, -9.35, 0.16],
        ],
        'CURB_TOP',
        false,
      ),
    ];
    this.doc.distances = [];
    this.doc.planes = [];
    this.doc.activePlaneId = null;
  }

  subscribe(fn: WorkbenchListener): () => void {
    this.listeners.add(fn);
    fn(this.getSnapshot());
    return () => this.listeners.delete(fn);
  }

  getActivePlane(): ConstructionPlane | null {
    if (!this.doc.activePlaneId) return null;
    return this.doc.planes.find((p) => p.id === this.doc.activePlaneId) ?? null;
  }

  getSnapshot(): WorkbenchSnapshot {
    return {
      tool: this.tool,
      pcaSnapEnabled: this.pcaSnapEnabled,
      config: { ...this.config, clipBox: { min: [...this.config.clipBox.min], max: [...this.config.clipBox.max] } },
      telemetry: { ...this.telemetry },
      origin: { ...this.origin },
      hoverSnap: this.hoverSnap,
      activeDraftCount: this.activeDraftPoints.length,
      doc: this.doc,
      activePlane: this.getActivePlane(),
      statusMessage: this.statusMessage,
      crossSectionSamples: this.crossSectionSamples,
      loadingProgress: this.loadingProgress,
      loadingLabel: this.loadingLabel,
      webgpuError: this.webgpuError,
      movementMode: this.fp.mode,
      activeImageWorldId: this.activeImageWorldId,
      activeImageWorldTitle: this.activeImageWorldTitle,
    };
  }

  private notify(force = false): void {
    const now = performance.now();
    if (!force && now - this.lastNotifyAt < 90) return;
    this.lastNotifyAt = now;
    const snap = this.getSnapshot();
    for (const fn of this.listeners) fn(snap);
  }

  private startLoop(): void {
    const frame = () => {
      if (this.disposed) return;
      const now = performance.now();
      const dt = (now - this.lastLoopTs) * 0.001;
      this.lastLoopTs = now;

      if (this.fp.isActive()) {
        this.fp.step(dt);
      } else if (
        this.activePointers.size === 0 &&
        this.activeTouchCount === 0 &&
        (Math.abs(this.velYaw) > 1e-4 || Math.abs(this.velPitch) > 1e-4)
      ) {
        // Frame-rate-independent THREE.OrbitControls-style damping (60Hz & 120Hz ProMotion)
        const decay = Math.pow(0.86, Math.min(Math.max(dt, 0.001), 0.05) * 60);
        this.camera.orbitAround(this.velYaw, this.velPitch, null);
        this.velYaw *= decay;
        this.velPitch *= decay;
      }
      if (this.renderer) {
        this.telemetry = this.renderer.render(
          this.camera,
          this.config,
          this.doc,
          this.activeDraftPoints,
          this.hoverSnap?.position ?? null,
          this.getActivePlane(),
        );
      }
      this.notify(false);
      this.rafId = requestAnimationFrame(frame);
    };
    this.rafId = requestAnimationFrame(frame);
  }

  // ---- Earth First-Person Walk/Fly & 5.0B Image-to-World Controls ----

  setMovementMode(mode: MovementMode): void {
    if (mode === 'orbit') {
      this.fp.exitToOrbit();
    } else if (this.fp.mode === 'orbit') {
      this.fp.enterFromOrbit(mode);
    } else {
      this.fp.setMode(mode);
    }
    this.notify(true);
  }

  async loadImageWorldPreset(presetId: string): Promise<void> {
    if (!this.renderer) return;
    const preset = IMAGE_WORLD_PRESETS.find((p) => p.id === presetId) ?? IMAGE_WORLD_PRESETS[0];
    try {
      this.loadingProgress = 0.08;
      this.loadingLabel = `Loading ${preset.title} (5.00B Photo World)...`;
      this.statusMessage = `Loading ${preset.title} color + 16-bit Depth Anything V2 map...`;
      this.notify(true);
      const payload = await loadPresetImageWorld(preset);
      await this.activateImageWorld(payload);
    } catch (err) {
      this.loadingLabel = '';
      this.loadingProgress = 1;
      this.statusMessage = `Failed to load Photo World: ${err instanceof Error ? err.message : String(err)}`;
      this.notify(true);
    }
  }

  async uploadPhotoToWorld(file: File, backend: DepthBackendChoice = 'auto'): Promise<void> {
    if (!this.renderer) return;
    try {
      this.loadingProgress = 0.06;
      this.loadingLabel = `Analyzing ${file.name}...`;
      this.statusMessage = `Generating 5.00B point world from ${file.name}...`;
      this.notify(true);
      const payload = await generateImageWorldFromFile(file, backend, (ev) => {
        this.loadingProgress = Math.min(0.88, ev.progress);
        this.loadingLabel = ev.label;
        this.statusMessage = ev.label;
        this.notify(true);
      });
      await this.activateImageWorld(payload);
    } catch (err) {
      this.loadingLabel = '';
      this.loadingProgress = 1;
      this.statusMessage = `Photo-to-World failed: ${err instanceof Error ? err.message : String(err)}`;
      this.notify(true);
    }
  }

  private async activateImageWorld(payload: ImageWorldGpuPayload): Promise<void> {
    if (!this.renderer) return;
    const res = await this.renderer.loadImageWorld(payload, (frac, text) => {
      this.loadingProgress = 0.88 + frac * 0.12;
      this.loadingLabel = text;
      this.notify(true);
    });
    this.activeImageWorldId = payload.id;
    this.activeImageWorldTitle = payload.title;
    this.config.colorMode = 'rgb';
    this.config.edlEnabled = true;
    this.config.edlStrength = 0.42;
    this.fp.setGround(payload.ground);
    this.fp.baseFovRad = payload.fovRad;
    this.velYaw = 0;
    this.velPitch = 0;

    // On phones/touch devices, spawn in THREE.OrbitControls-identical Orbit mode at the exact capture pose
    // so 1-finger orbit + 2-finger pinch dolly & pan feel identical to the Palace of Fine Arts scene!
    const isTouchPrimary =
      typeof window !== 'undefined' &&
      ((window.matchMedia?.('(pointer: coarse)').matches && !window.matchMedia?.('(pointer: fine)').matches) ||
        (navigator.maxTouchPoints > 0 && window.innerWidth <= 1024));

    if (isTouchPrimary) {
      this.fp.setMode('orbit');
      const eye = payload.spawnPos;
      const focusDist = 16.0;
      this.camera.projection = 'perspective';
      this.camera.fovRad = payload.fovRad;
      this.camera.target = [eye[0], eye[1] + focusDist, eye[2]];
      this.camera.yaw = -Math.PI * 0.5;
      this.camera.pitch = 0;
      this.camera.distance = focusDist;
      this.loadingProgress = 1;
      this.loadingLabel = '';
      this.statusMessage = `${payload.title} · 5.00B canonical pts (${payload.modelLabel}) in ${res.genMs.toFixed(0)} ms — 1-finger Orbit · 2-finger Pinch Dolly & Pan!`;
      this.notify(true);
      return;
    }

    // Desktop: drop the player right INSIDE the original photograph at exact capture pose in Walk mode!
    this.fp.spawnAt(payload.spawnPos, payload.spawnYaw, payload.spawnPitch, payload.fovRad, 'walk');
    this.loadingProgress = 1;
    this.loadingLabel = '';
    this.statusMessage = `${payload.title} · 5.00B canonical pts (${payload.modelLabel}) in ${res.genMs.toFixed(0)} ms — Click to look, WASD to walk into the photo, 2×Space to Fly!`;
    this.notify(true);
  }

  // ---- Profile, Render Mode & Scene Controls ----

  async setProfile(profileId: HardwareProfileId): Promise<void> {
    if (!this.renderer) return;
    this.activeImageWorldId = null;
    this.activeImageWorldTitle = null;
    this.fp.setGround({ heightAt: () => 0 });
    if (this.fp.isActive()) this.fp.exitToOrbit();
    this.config.edlStrength = 0.72;
    if (this.config.colorMode === 'rgb') this.config.colorMode = 'solarpunk';
    const prof = HARDWARE_PROFILES[profileId];
    this.loadingProgress = 0.02;
    this.loadingLabel = `Materializing ${prof.shortLabel}...`;
    this.statusMessage = `Allocating sharded ${prof.bytesPerPoint} B/pt SoA buffers for ${prof.label}...`;
    this.notify(true);

    const res = await this.renderer.loadProfile(profileId, (frac, text) => {
      this.loadingProgress = frac;
      this.loadingLabel = text;
      this.notify(true);
    });

    this.loadingProgress = 1;
    this.loadingLabel = '';
    const ptsText = res.totalPoints >= 1e9 ? `${(res.totalPoints / 1e9).toFixed(2)}B` : `${(res.totalPoints / 1e6).toFixed(1)}M`;
    if (prof.isVirtual) {
      this.camera.far = 1200;
      this.statusMessage = `${ptsText} canonical 4-district HLOD octree ready in ${res.genMs.toFixed(0)} ms — streaming live into ${(res.vramMb / 1024).toFixed(2)} GiB GPU LRU cache (${res.shardCount} arenas).`;
    } else {
      this.camera.far = 600;
      this.statusMessage = `${ptsText} stored points (${(res.vramMb / 1024).toFixed(2)} GiB VRAM, ${prof.bytesPerPoint} B/pt, ${res.shardCount} shard${res.shardCount > 1 ? 's' : ''}) materialized on GPU in ${res.genMs.toFixed(0)} ms.`;
    }
    if (this.config.sliceEnabled) {
      void this.refreshCrossSectionProfile();
    }
    this.notify(true);
  }

  setRenderStyle(style: RenderStyle): void {
    this.config.renderStyle = style;
    this.renderer?.resetTimingEma();
    this.statusMessage = style === 'surfels'
      ? '2D Gaussian Surfel mode (Zwicker/Botsch order-independent EWA splatting from the exact same GPU point store).'
      : 'Pure WebGPU Compute Point Cloud + Eye-Dome Lighting (Schütz HPG 2022 4B/8B adaptive precision).';
    this.notify(true);
  }

  setColorMode(mode: ColorMode): void {
    this.config.colorMode = mode;
    if (mode === 'plane-deviation' && !this.getActivePlane()) {
      void this.fitRoadwayPlaneDemo();
    }
    this.notify(true);
  }

  setTool(tool: SimplifiedTool): void {
    if (this.activeDraftPoints.length >= 2 && this.tool === 'draft') {
      this.finishActiveDraft();
    } else {
      this.activeDraftPoints = [];
    }
    this.tool = tool;
    if (tool === 'slice') {
      this.config.sliceEnabled = true;
      void this.refreshCrossSectionProfile();
      this.statusMessage = 'Cross-Section Slicer active: drag slider to inspect roadway crown, curbs, arches & dome profile.';
    } else {
      const tips: Record<SimplifiedTool, string> = {
        inspect: 'Inspect: hover any point for instant 20-bit (~8 µm) NAD83 UTM coordinates via zero-pass GPU pick.',
        measure: 'Measure: click 2 points for 3D slope distance, grade %, azimuth, and vertical clearance.',
        draft: 'Draft 3D CAD: click vertices to trace curbs/edges (PCA snap active). Press Enter or Esc to finish.',
        'plane-ransac': 'RANSAC Plane: click any surface (roadway, podium, facade) to fit a plane & live ±60 mm deviation heatmap.',
        slice: 'Cross-Section Slicer active.',
      };
      this.statusMessage = tips[tool];
    }
    this.notify(true);
  }

  setPcaSnap(enabled: boolean): void {
    this.pcaSnapEnabled = enabled;
    this.statusMessage = enabled
      ? 'PCA Edge & Surface Denoise Snap ON (GPU 20-bit radius query -> Float64 3x3 Jacobi eigensolver).'
      : 'Raw nearest 20-bit LiDAR return snapping.';
    this.notify(true);
  }

  setLodEnabled(enabled: boolean): void {
    this.config.lodEnabled = enabled;
    this.renderer?.resetTimingEma();
    this.statusMessage = enabled
      ? 'Adaptive R3 Prefix LOD ON (uniform prefix subsampling proportional to screen pixel footprint).'
      : 'Brute-Force Mode (LOD OFF): rasterizing 100% of every in-frustum batch!';
    this.notify(true);
  }

  setHizEnabled(enabled: boolean): void {
    this.config.hizEnabled = enabled;
    this.renderer?.resetTimingEma();
    this.statusMessage = enabled
      ? '2-Phase Conservative MIN Hi-Z Occlusion Culling ON (current-frame retest, zero popping).'
      : 'Hi-Z Occlusion Culling OFF (frustum + slice culling only).';
    this.notify(true);
  }

  setFloat32Jitter(enabled: boolean): void {
    this.config.simulateFloat32Jitter = enabled;
    this.statusMessage = enabled
      ? 'Simulating naive raw UTM Float32 precision collapse (0.25 m grid quantization at N 4,183,841 m)!'
      : 'Camera-Relative Float64->Float32 RTC active (< 8 µm local precision with zero jitter).';
    this.notify(true);
  }

  setSliceConfig(patch: Partial<Pick<RenderConfig, 'sliceEnabled' | 'sliceAxis' | 'slicePos' | 'sliceHalfThick'>>): void {
    Object.assign(this.config, patch);
    if (this.config.sliceEnabled) {
      void this.refreshCrossSectionProfile();
    } else {
      this.crossSectionSamples = [];
    }
    this.notify(true);
  }

  setCameraPreset(preset: CameraPresetId): void {
    this.camera.projection = 'perspective';
    // Pull back gracefully on portrait phones (aspect < 0.85) so the entire bridge & rotunda stay in frame!
    const w = this.canvas.clientWidth || window.innerWidth || 1280;
    const h = this.canvas.clientHeight || window.innerHeight || 720;
    const aspect = w / Math.max(1, h);
    const portraitScale = aspect < 0.85 ? Math.min(1.65, 1.0 / Math.max(0.55, aspect)) : 1.0;

    if (preset === 'overview') {
      // Hero postcard composition: full 50m suspension bridge tower + sweeping cables + glowing Rotunda & mirror lagoon!
      this.camera.target = [-2, 18, 16];
      this.camera.yaw = -2.14;
      this.camera.pitch = 0.19;
      this.camera.distance = 104 * portraitScale;
    } else if (preset === 'viaduct') {
      // Close unobstructed civil-survey view of twin bridge pylons, overhead catenary wires, 15cm curbs & crowned roadway
      this.camera.target = [-2, 0, 7.5];
      this.camera.yaw = -2.05;
      this.camera.pitch = 0.28;
      this.camera.distance = 36 * portraitScale;
    } else if (preset === 'rotunda') {
      // Unobstructed hero view from directly across the Mirror Reflecting Lagoon gazing up at the fluted columns & 39.5m dome!
      this.camera.target = [0, 56, 19];
      this.camera.yaw = -1.52;
      this.camera.pitch = 0.12;
      this.camera.distance = 39 * portraitScale;
    }
    this.velYaw = 0;
    this.velPitch = 0;
    this.notify(true);
  }

  /** Named showcase presets driven by the Interactive Explainer & verification scripts */
  async runShowcaseScenario(scenario: ShowcaseScenarioId): Promise<void> {
    this.config.sliceEnabled = false;
    this.config.simulateFloat32Jitter = false;
    this.config.renderStyle = 'points';
    this.config.colorMode = 'solarpunk';

    if (scenario === 'overview') {
      this.setCameraPreset('overview');
    } else if (scenario === 'viaduct') {
      this.setCameraPreset('viaduct');
      this.tool = 'measure';
    } else if (scenario === 'ransac-plane') {
      this.setCameraPreset('viaduct');
      this.tool = 'plane-ransac';
      await this.fitRoadwayPlaneDemo();
    } else if (scenario === 'cross-section') {
      this.camera.target = [0, 12, 12];
      this.camera.yaw = 0.04;
      this.camera.pitch = 0.12;
      this.camera.distance = 72;
      this.config.sliceEnabled = true;
      this.config.sliceAxis = 'x';
      this.config.slicePos = 0.0;
      this.config.sliceHalfThick = 3.2;
      this.tool = 'slice';
      await this.refreshCrossSectionProfile();
    } else if (scenario === 'large-coords') {
      this.camera.target = [-12, -9.35, 1.0];
      this.camera.yaw = -2.1;
      this.camera.pitch = 0.34;
      this.camera.distance = 13.5;
      this.config.simulateFloat32Jitter = true;
      this.config.colorMode = 'rgb';
    } else if (scenario === 'gaussian-surfels') {
      this.setCameraPreset('rotunda');
      this.config.renderStyle = 'surfels';
      this.config.colorMode = 'solarpunk';
    } else if (scenario === 'rotunda-closeup') {
      this.setCameraPreset('rotunda');
      this.camera.distance = 36;
      this.config.colorMode = 'solarpunk';
    }
    this.notify(true);
  }

  async fitRoadwayPlaneDemo(): Promise<void> {
    await this.fitRansacPlaneAt([-18, -4.2, 0.10], 'Boulevard Crown Plane');
  }

  private async fitRansacPlaneAt(seedPos: Vec3, label?: string): Promise<void> {
    if (!this.renderer) return;
    const sample = await this.renderer.queryPointsAsync('radius', seedPos, 5.5, 1800);
    if (sample.count < 24) {
      this.statusMessage = 'Too few points around pick for RANSAC plane extraction — click a broader surface.';
      this.notify(true);
      return;
    }
    const name = label ?? `Plane ${this.doc.planes.length + 1}`;
    const wasm = getWasmCoreSync();
    let plane: ConstructionPlane | null = null;
    let solverTag = 'JS';
    if (wasm) {
      const wr = wasm.fitPlaneRansacIrlsF64(sample.xyz, 0.04, 160, 0x51a7_c0de);
      if (wr && wr.inlierCount >= 12) {
        const horiz = Math.hypot(wr.normal[0], wr.normal[1]);
        const slopeDeg = Math.atan2(horiz, Math.abs(wr.normal[2])) * (180 / Math.PI);
        const slopePct = Math.abs(wr.normal[2]) > 1e-4 ? (horiz / Math.abs(wr.normal[2])) * 100 : 999;
        plane = {
          id: `plane-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          name,
          origin: wr.origin,
          normal: wr.normal,
          u: wr.u,
          v: wr.v,
          rmsErrorMm: wr.rms * 1000,
          inlierCount: wr.inlierCount,
          slopeDeg,
          slopePct,
          extent: 12.0,
        };
        solverTag = 'Rust WASM f64 IRLS';
      }
    }
    if (!plane) {
      plane = fitPlaneRansac(sample.xyz, 0.04, 160, name);
    }
    if (!plane) return;
    this.doc.planes.push(plane);
    this.doc.activePlaneId = plane.id;
    this.config.colorMode = 'plane-deviation';
    this.statusMessage = `RANSAC Plane fitted via ${solverTag} (${plane.inlierCount} GPU pts, RMS ${plane.rmsErrorMm.toFixed(1)} mm, slope ${plane.slopePct.toFixed(2)}%, query ${sample.queryMs.toFixed(1)} ms).`;
    this.notify(true);
  }

  async refreshCrossSectionProfile(): Promise<void> {
    if (!this.renderer || !this.config.sliceEnabled) return;
    const mode = this.config.sliceAxis === 'x' ? 'slice-x' : 'slice-y';
    const center: Vec3 = this.config.sliceAxis === 'x'
      ? [this.config.slicePos, 0, 0]
      : [0, this.config.slicePos, 0];
    const sample = await this.renderer.queryPointsAsync(mode, center, this.config.sliceHalfThick, 1800);
    const out: CrossSectionSample[] = [];
    for (let i = 0; i < sample.count; i++) {
      const u = this.config.sliceAxis === 'x' ? sample.xyz[i * 3 + 1] : sample.xyz[i * 3];
      const z = sample.xyz[i * 3 + 2];
      out.push({ u, z, cls: sample.classes[i] });
    }
    this.crossSectionSamples = out;
    this.notify(true);
  }

  finishActiveDraft(): void {
    if (this.activeDraftPoints.length >= 2) {
      const poly = createPolyline([...this.activeDraftPoints], 'CURB_TOP', false);
      this.doc.polylines.push(poly);
      this.statusMessage = `Drafted 3D CAD polyline (${poly.points.length} vertices, ${poly.totalLengthM.toFixed(2)} m).`;
    }
    this.activeDraftPoints = [];
    this.notify(true);
  }

  clearDeliverables(): void {
    this.doc.polylines = [];
    this.doc.distances = [];
    this.doc.clearances = [];
    this.doc.planes = [];
    this.doc.activePlaneId = null;
    this.activeDraftPoints = [];
    if (this.config.colorMode === 'plane-deviation') {
      this.config.colorMode = 'solarpunk';
    }
    this.statusMessage = 'Cleared CAD deliverables.';
    this.notify(true);
  }

  // ---- Import, Real HTTP Range COPC (.copc.laz) Streaming & Exports ----

  async streamCopcDemo(): Promise<void> {
    await this.streamCopcFromUrl('./samples/sf-marina-viaduct.copc.laz', 'SF Marina Viaduct (.copc.laz)');
  }

  async streamCopcFromUrl(url: string, label?: string): Promise<void> {
    await this.runCopcStream(new HttpCopcByteSource(url, label));
  }

  private async runCopcStream(source: CopcByteSource): Promise<void> {
    if (!this.renderer) return;
    try {
      this.activeImageWorldId = null;
      this.activeImageWorldTitle = null;
      if (this.fp.isActive()) this.fp.exitToOrbit();
      this.loadingProgress = 0.05;
      this.loadingLabel = `Opening COPC ${source.label} via ${source.isHttpRange ? 'HTTP Range' : 'File.slice'}...`;
      this.statusMessage = this.loadingLabel;
      this.notify(true);

      const res = await streamCopcCloud(source, {
        maxPoints: 1_500_000,
        concurrency: 6,
        onProgress: (p) => {
          const frac = p.nodesTotal > 0 ? 0.15 + 0.8 * (p.nodesLoaded / p.nodesTotal) : 0.1;
          this.loadingProgress = Math.min(0.95, frac);
          this.loadingLabel = p.label;
          this.statusMessage = p.label;
          this.notify(false);
        },
      });

      this.origin = res.origin;
      this.config.utmOrigin = [res.origin.easting, res.origin.northing, res.origin.elevation];
      const up = await this.renderer.uploadExternalPointCloud(
        res.positions,
        res.rgba,
        res.intensity,
        `${source.label} (COPC LAZ v1.4)`,
      );
      this.camera.target = [0, 6, 4];
      this.camera.yaw = -1.18;
      this.camera.pitch = 0.36;
      this.camera.distance = 62;
      this.config.colorMode = 'rgb';
      this.config.edlStrength = 0.65;
      this.loadingProgress = 1;
      this.loadingLabel = '';
      const rangeStr = res.partial206Count > 0 ? `${res.partial206Count} HTTP 206 Range fetches` : `${res.rangeRequests} range reads`;
      const mps = (res.pointCount / Math.max(0.5, res.totalDecodeMs)) / 1000;
      this.statusMessage = `COPC 1.0 streamed: ${res.pointCount.toLocaleString()} LAZ v1.4 pts across ${res.nodesLoaded} octree nodes (${(res.bytesFetched / 1024).toFixed(0)} KB via ${rangeStr}, Rust WASM LAZ decode ${res.totalDecodeMs.toFixed(1)} ms = ${mps.toFixed(2)}M pts/s, ${up.vramMb.toFixed(1)} MB VRAM).`;
      this.notify(true);
    } catch (err) {
      this.loadingLabel = '';
      this.loadingProgress = 1;
      this.statusMessage = `COPC stream failed: ${err instanceof Error ? err.message : String(err)}`;
      this.notify(true);
    }
  }

  async importPointCloudFile(file: File): Promise<void> {
    if (!this.renderer) return;
    if (/\.copc\.laz$/i.test(file.name) || /\.laz$/i.test(file.name)) {
      await this.runCopcStream(new FileCopcByteSource(file));
      return;
    }
    try {
      this.loadingLabel = `Importing ${file.name}...`;
      this.loadingProgress = 0.25;
      this.notify(true);
      const loaded = await loadPointCloudFile(file);
      this.origin = loaded.origin;
      this.config.utmOrigin = [loaded.origin.easting, loaded.origin.northing, loaded.origin.elevation];
      const res = await this.renderer.uploadExternalPointCloud(
        loaded.cloud.positions,
        loaded.cloud.rgba,
        loaded.cloud.intensity,
        file.name,
      );
      this.camera.setStandardView('iso', loaded.cloud.bounds);
      this.config.colorMode = 'rgb';
      this.loadingLabel = '';
      this.loadingProgress = 1;
      this.statusMessage = `Loaded ${file.name}: ${(res.totalPoints / 1e6).toFixed(2)}M real LiDAR points packed into 20-bit SoA GPU batches (${res.vramMb.toFixed(1)} MB VRAM).`;
      this.notify(true);
    } catch (err) {
      this.loadingLabel = '';
      this.loadingProgress = 1;
      this.statusMessage = `Import failed: ${err instanceof Error ? err.message : String(err)}`;
      this.notify(true);
    }
  }

  exportDXF(): void {
    const dxf = exportDeliverablesToDXF(this.doc, this.origin);
    this.downloadBlob(new Blob([dxf], { type: 'application/dxf' }), 'mach9-solarpunk-cad-utm10n.dxf');
    this.statusMessage = 'Exported AutoCAD .DXF in full Float64 NAD83 UTM Zone 10N coordinates.';
    this.notify(true);
  }

  exportGeoJSON(): void {
    const gj = exportDeliverablesToGeoJSON(this.doc, this.origin);
    this.downloadBlob(new Blob([gj], { type: 'application/geo+json' }), 'mach9-solarpunk-cad-utm10n.geojson');
    this.statusMessage = 'Exported .GeoJSON FeatureCollection in EPSG:26910 coordinates.';
    this.notify(true);
  }

  async export3dgsPly(): Promise<void> {
    if (!this.renderer) return;
    this.statusMessage = 'Generating surfel-initialized 3DGS .PLY (SH0, tangent discs) from GPU point store...';
    this.notify(true);
    const blob = await this.renderer.export3dgsPlyAsync(4000, [
      this.origin.easting,
      this.origin.northing,
      this.origin.elevation,
    ]);
    this.downloadBlob(blob, 'mach9-solarpunk-surfels-3dgs.ply');
    this.statusMessage = 'Exported binary 3DGS .PLY (SH0, untrained — ready for gsplat / SuperSplat / Postshot).';
    this.notify(true);
  }

  private downloadBlob(blob: Blob, filename: string): void {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // ---- Pointer & Multi-Touch OrbitControls (THREE.OrbitControls parity!) ----

  private attachPointerHandlers(): void {
    this.canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    // Prevent iOS Safari native pinch-zoom / gesture hijack inside the 3D canvas
    const preventGesture = (e: Event) => e.preventDefault();
    this.canvas.addEventListener('gesturestart', preventGesture, { passive: false });
    this.canvas.addEventListener('gesturechange', preventGesture, { passive: false });
    this.canvas.addEventListener('gestureend', preventGesture, { passive: false });

    // ---- Atomic TouchEvent Handler for Orbit Mode (100% iOS Safari + THREE.OrbitControls TOUCH.ROTATE & DOLLY_PAN parity!) ----
    const syncTouchPinch = (touches: TouchList) => {
      if (touches.length >= 2) {
        const t0 = touches[0];
        const t1 = touches[1];
        this.prevPinchDist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
        this.prevPinchMidX = (t0.clientX + t1.clientX) * 0.5;
        this.prevPinchMidY = (t0.clientY + t1.clientY) * 0.5;
      }
    };

    this.canvas.addEventListener(
      'touchstart',
      (e) => {
        if (this.fp.isActive()) return;
        e.preventDefault();
        this.activeTouchCount = e.touches.length;
        this.velYaw = 0;
        this.velPitch = 0;

        if (e.touches.length === 1) {
          const t = e.touches[0];
          this.touchStartX = t.clientX;
          this.touchStartY = t.clientY;
          this.prevTouchX = t.clientX;
          this.prevTouchY = t.clientY;
          this.touchMoved = false;
        } else if (e.touches.length >= 2) {
          this.touchMoved = true;
          syncTouchPinch(e.touches);
        }
      },
      { passive: false },
    );

    this.canvas.addEventListener(
      'touchmove',
      (e) => {
        if (this.fp.isActive()) return;
        e.preventDefault();
        this.activeTouchCount = e.touches.length;
        const rect = this.canvas.getBoundingClientRect();

        if (e.touches.length >= 2) {
          // Exact THREE.OrbitControls TOUCH.DOLLY_PAN: simultaneous 2-finger pinch dolly + 2-finger screen-space pan!
          const t0 = e.touches[0];
          const t1 = e.touches[1];
          const dist = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
          const midX = (t0.clientX + t1.clientX) * 0.5;
          const midY = (t0.clientY + t1.clientY) * 0.5;

          if (this.prevPinchDist > 4 && dist > 4) {
            // Fingers spread apart (dist > prev) => scale < 1 => dolly IN closer (identical to THREE.OrbitControls)
            const scale = this.prevPinchDist / dist;
            const pushThrough = this.activeImageWorldId ? 2.5 : 0;
            this.camera.dolly(scale, 0.35, 420, pushThrough);
          }
          const panDx = midX - this.prevPinchMidX;
          const panDy = midY - this.prevPinchMidY;
          if (Math.abs(panDx) + Math.abs(panDy) > 0.2) {
            this.camera.pan(panDx, panDy, rect.height, null);
          }
          this.prevPinchDist = dist;
          this.prevPinchMidX = midX;
          this.prevPinchMidY = midY;
          this.touchMoved = true;
          this.velYaw = 0;
          this.velPitch = 0;
          return;
        }

        if (e.touches.length === 1) {
          const t = e.touches[0];
          const dx = t.clientX - this.prevTouchX;
          const dy = t.clientY - this.prevTouchY;
          this.prevTouchX = t.clientX;
          this.prevTouchY = t.clientY;
          if (Math.hypot(t.clientX - this.touchStartX, t.clientY - this.touchStartY) > 6) {
            this.touchMoved = true;
          }
          this.camera.orbitAround(dx, dy, null);
          this.velYaw = dx * 0.68;
          this.velPitch = dy * 0.68;
        }
      },
      { passive: false },
    );

    const onTouchEnd = (e: TouchEvent) => {
      if (this.fp.isActive()) {
        this.activeTouchCount = 0;
        return;
      }
      const wasTap =
        e.touches.length === 0 &&
        this.activeTouchCount === 1 &&
        !this.touchMoved &&
        e.changedTouches.length === 1;
      const tapTouch = wasTap ? e.changedTouches[0] : null;

      this.activeTouchCount = e.touches.length;
      if (e.touches.length >= 2) {
        syncTouchPinch(e.touches);
      } else if (e.touches.length === 1) {
        // Clean 2 -> 1 finger handoff: re-anchor remaining finger so the view NEVER jumps!
        const rem = e.touches[0];
        this.prevTouchX = rem.clientX;
        this.prevTouchY = rem.clientY;
        this.touchMoved = true;
        this.velYaw = 0;
        this.velPitch = 0;
      }

      if (tapTouch) {
        const rect = this.canvas.getBoundingClientRect();
        void this.handleCanvasClick(tapTouch.clientX - rect.left, tapTouch.clientY - rect.top);
      }
    };
    this.canvas.addEventListener('touchend', onTouchEnd);
    this.canvas.addEventListener('touchcancel', onTouchEnd);

    // ---- Desktop Mouse & Stylus PointerEvents (skip touch here so TouchEvents handle iOS/Android cleanly) ----
    this.canvas.addEventListener('pointerdown', (e) => {
      if (this.fp.isActive() || e.pointerType === 'touch') return;
      try { this.canvas.setPointerCapture(e.pointerId); } catch {}
      this.activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY, pointerType: e.pointerType });
      this.velYaw = 0;
      this.velPitch = 0;

      if (this.activePointers.size === 1) {
        this.dragButton = e.button;
        this.dragStartX = e.clientX;
        this.dragStartY = e.clientY;
        this.dragMoved = false;
        this.dragPivot = this.hoverSnap?.position ?? null;
      }
    });

    this.canvas.addEventListener('pointermove', (e) => {
      if (this.fp.isActive() || e.pointerType === 'touch') return;
      const rect = this.canvas.getBoundingClientRect();
      const ox = e.clientX - rect.left;
      const oy = e.clientY - rect.top;

      const prev = this.activePointers.get(e.pointerId);
      if (prev) {
        const dx = e.clientX - prev.x;
        const dy = e.clientY - prev.y;
        prev.x = e.clientX;
        prev.y = e.clientY;

        // Single-pointer drag: LMB = Orbit, RMB / MMB / Shift+LMB = Pan
        if (Math.hypot(e.clientX - this.dragStartX, e.clientY - this.dragStartY) > 4) {
          this.dragMoved = true;
        }
        if (this.dragButton === 2 || e.shiftKey || this.dragButton === 1) {
          this.camera.pan(dx, dy, rect.height, this.dragPivot ?? undefined);
        } else {
          this.camera.orbitAround(dx, dy, this.dragPivot);
          this.velYaw = dx * 0.72;
          this.velPitch = dy * 0.72;
        }
        return;
      }

      // Desktop hover pick (~10 Hz, mouse only so touch never triggers accidental hover work)
      if (e.pointerType === 'mouse') {
        const now = performance.now();
        if (now - this.lastHoverPickAt > 95 && this.renderer && !this.telemetry.isGenerating) {
          this.lastHoverPickAt = now;
          void this.performHoverPick(ox, oy);
        }
      }
    });

    const onPointerEnd = (e: PointerEvent) => {
      if (e.pointerType === 'touch') return;
      const wasSingleClick =
        this.activePointers.size === 1 &&
        !this.dragMoved &&
        this.dragButton === 0;

      this.activePointers.delete(e.pointerId);
      if (this.canvas.hasPointerCapture(e.pointerId)) {
        this.canvas.releasePointerCapture(e.pointerId);
      }
      if (this.activePointers.size === 0) {
        this.dragPivot = null;
      }

      if (wasSingleClick) {
        const rect = this.canvas.getBoundingClientRect();
        void this.handleCanvasClick(e.clientX - rect.left, e.clientY - rect.top);
      }
    };

    this.canvas.addEventListener('pointerup', onPointerEnd);
    this.canvas.addEventListener('pointercancel', onPointerEnd);

    this.canvas.addEventListener(
      'wheel',
      (e) => {
        if (this.fp.isActive()) return;
        e.preventDefault();
        // Smooth dolly for both mouse wheel & trackpad pinch (ctrlKey)
        const scale = e.ctrlKey ? 2.6 : 1.0;
        if (this.activeImageWorldId) {
          const factor = Math.exp(e.deltaY * scale * 0.0012);
          this.camera.dolly(factor, 0.35, 420, 2.5);
        } else {
          this.camera.zoom(e.deltaY * scale, this.hoverSnap?.position ?? null);
        }
      },
      { passive: false },
    );

    // Drag & drop real .las/.ply/.xyz point clouds OR any photo (.jpg/.png/.webp) directly onto the viewport!
    this.canvas.addEventListener('dragover', (e) => e.preventDefault());
    this.canvas.addEventListener('drop', (e) => {
      e.preventDefault();
      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      if (file.type.startsWith('image/') || /\.(png|jpe?g|webp|avif)$/i.test(file.name)) {
        void this.uploadPhotoToWorld(file, 'auto');
      } else {
        void this.importPointCloudFile(file);
      }
    });
  }

  private async performHoverPick(ox: number, oy: number): Promise<void> {
    if (!this.renderer) return;
    const hit = await this.renderer.pickAtAsync(ox, oy);
    if (!hit) {
      if (this.hoverSnap) {
        this.hoverSnap = null;
        this.notify(false);
      }
      return;
    }
    this.hoverSnap = {
      position: hit.position,
      rawPosition: hit.position,
      modeUsed: 'nearest',
      confidence: 0.92,
      detail: hit.precisionMm < 0.1 ? '20-bit GPU Pick' : `10-bit GPU Pick (±${hit.precisionMm.toFixed(1)} mm)`,
      pointIndex: hit.pointIndex,
      pointClass: hit.pointClass,
      pointIntensity: hit.pointIntensity,
      deltaMm: 0,
      precisionMm: hit.precisionMm,
    };
    this.notify(false);
  }

  private async handleCanvasClick(ox: number, oy: number): Promise<void> {
    if (!this.renderer) return;
    const hit = await this.renderer.pickAtAsync(ox, oy);
    if (!hit) return;

    // Refine with GPU neighborhood PCA snapping when enabled!
    const sample = this.pcaSnapEnabled
      ? await this.renderer.queryPointsAsync('radius', hit.position, 0.45, 220)
      : null;
    const snapped = resolveGpuCadSnap(
      sample,
      hit.position,
      hit.pointIndex,
      hit.pointClass,
      hit.pointIntensity,
      this.pcaSnapEnabled,
      this.doc,
      this.getActivePlane(),
    );
    snapped.precisionMm = hit.precisionMm;
    this.hoverSnap = snapped;

    if (this.tool === 'inspect') {
      const utm = localToUtm(snapped.position, this.origin);
      this.statusMessage = `Picked pt #${snapped.pointIndex.toLocaleString()} · E ${utm[0].toFixed(3)} N ${utm[1].toFixed(3)} Z ${utm[2].toFixed(3)} m (${snapped.detail})`;
      this.notify(true);
      return;
    }

    if (this.tool === 'plane-ransac') {
      await this.fitRansacPlaneAt(snapped.position);
      return;
    }

    if (this.tool === 'measure') {
      this.activeDraftPoints.push(snapped.position);
      if (this.activeDraftPoints.length >= 2) {
        const m = createDistanceMeasurement(this.activeDraftPoints[0], this.activeDraftPoints[1]);
        this.doc.distances.push(m);
        this.activeDraftPoints = [];
        this.statusMessage = `3D Distance: ${m.slopeDistM.toFixed(3)} m (horiz ${m.horizDistM.toFixed(2)} m · ΔZ ${m.deltaZM.toFixed(3)} m · grade ${m.gradePct.toFixed(1)}% · az ${m.azimuthDeg.toFixed(1)}°)`;
      } else {
        this.statusMessage = 'Click second point to complete 3D distance measurement...';
      }
      this.notify(true);
      return;
    }

    if (this.tool === 'draft') {
      this.activeDraftPoints.push(snapped.position);
      this.statusMessage = `Drafting polyline (${this.activeDraftPoints.length} vertices, ${snapped.detail}) — press Enter or Esc to finish.`;
      this.notify(true);
    }
  }

  private attachKeyboardHandlers(): void {
    window.addEventListener('keydown', this.onKeyDown);
  }

  private onKeyDown = (e: KeyboardEvent): void => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement) {
      return;
    }
    if ((e.key === 'f' || e.key === 'F') && !e.repeat && !this.fp.isActive()) {
      this.setMovementMode('walk');
      return;
    }
    if (e.key === 'Tab') {
      e.preventDefault();
      this.setMovementMode(this.fp.isActive() ? 'orbit' : 'walk');
      return;
    }
    if (this.fp.isActive()) {
      if (e.key === 'r' || e.key === 'R') {
        if (this.activeImageWorldId) {
          this.fp.spawnAt([0, 0, 1.68], 0, -0.02, this.fp.baseFovRad, 'walk');
          this.notify(true);
        }
      }
      return;
    }
    if (e.key === '1') this.setTool('inspect');
    else if (e.key === '2') this.setTool('measure');
    else if (e.key === '3') this.setTool('draft');
    else if (e.key === '4') this.setTool('plane-ransac');
    else if (e.key === '5') this.setTool('slice');
    else if (e.key === 'g' || e.key === 'G') this.setRenderStyle(this.config.renderStyle === 'points' ? 'surfels' : 'points');
    else if (e.key === 'l' || e.key === 'L') this.setLodEnabled(!this.config.lodEnabled);
    else if (e.key === 'j' || e.key === 'J') this.setFloat32Jitter(!this.config.simulateFloat32Jitter);
    else if (e.key === 'r' || e.key === 'R') this.setCameraPreset('overview');
    else if (e.key === 'Enter' || e.key === 'Escape') {
      if (this.activeDraftPoints.length >= 2) this.finishActiveDraft();
      else {
        this.activeDraftPoints = [];
        this.notify(true);
      }
    }
  };

  dispose(): void {
    this.disposed = true;
    cancelAnimationFrame(this.rafId);
    window.removeEventListener('keydown', this.onKeyDown);
    this.fp.dispose();
    this.renderer?.dispose();
  }
}
