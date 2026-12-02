import { localToUtm } from '../engine/math';
import { ASPRS_CLASS, ASPRS_CLASS_NAMES } from '../engine/lidarGenerator';
import {
  type CadLayerName,
  type CadTool,
  type SnapMode,
  CAD_LAYER_COLORS,
} from '../engine/cadTools';
import { type ColorMode, type GraphicsBackend } from '../engine/rendererTypes';
import {
  LidarCadWorkbench,
  type ShowcaseScenarioId,
  type WorkbenchStateSnapshot,
} from '../engine/workbench';

export interface MountWorkbenchOptions {
  container: HTMLElement;
  fullscreen?: boolean;
  initialPoints?: number;
  preferredBackend?: GraphicsBackend;
  expandHref?: string;
  onOpenBehindTheScenes?: () => void;
}

const TOOLS: Array<{ id: CadTool; label: string; short: string; title: string }> = [
  { id: 'inspect', label: 'Inspect', short: 'INS', title: 'GPU Pick & Coordinate Inspector' },
  { id: 'draft-polyline', label: 'Draft Line', short: 'PLY', title: 'Draft 3D CAD Polyline (Curb / Breakline / Utility)' },
  { id: 'measure-dist', label: '3D Dist', short: 'DST', title: 'Measure 3D Slope Distance, dH, dZ, Grade % & Azimuth' },
  { id: 'measure-clearance', label: 'Clearance', short: 'CLR', title: 'Vertical Overhead Wire / Bridge Clearance to Ground' },
  { id: 'measure-area', label: 'Area Poly', short: 'ARE', title: 'Measure 3D Planar Polygon Area & Perimeter' },
  { id: 'plane-ransac', label: 'RANSAC Plane', short: 'RNS', title: 'Auto-Fit Construction Plane via RANSAC + PCA Refinement' },
  { id: 'plane-3pt', label: '3-Pt Plane', short: '3PT', title: 'Define Construction Plane from 3 Picked Points' },
];

const SNAPS: Array<{ id: SnapMode; label: string }> = [
  { id: 'curb-edge', label: 'PCA Curb / Edge' },
  { id: 'surface-denoise', label: 'PCA Surface Denoise' },
  { id: 'nearest', label: 'Nearest LiDAR Pt' },
  { id: 'plane-lock', label: 'Construction Plane' },
  { id: 'cad-vertex', label: 'CAD Vertex / Mid' },
];

const SCENARIOS: Array<{ id: ShowcaseScenarioId; label: string; badge: string }> = [
  { id: 'overview', label: 'SoMa Corridor', badge: 'Overview' },
  { id: 'large-coords', label: 'Float32 vs RTC', badge: '4.18M m UTM' },
  { id: 'gpu-picking-snap', label: 'GPU Pick + Curb Snap', badge: 'R32UI + PCA' },
  { id: 'ransac-plane', label: 'RANSAC Plane + Heatmap', badge: '±60 mm' },
  { id: 'cross-section', label: 'Corridor Slicer', badge: '2D Profile' },
  { id: 'wire-clearance', label: 'Wire Clearance', badge: 'Catenary' },
  { id: 'octree-lod', label: 'Octree LOD', badge: 'Frustum Cull' },
];

const CLASS_LIST: Array<{ code: number; label: string; color: string }> = [
  { code: ASPRS_CLASS.GROUND, label: 'Ground / Asphalt', color: '#94a3b8' },
  { code: ASPRS_CLASS.ROAD_CURB, label: 'Curb & Sidewalk', color: '#38bdf8' },
  { code: ASPRS_CLASS.BUILDING, label: 'Building Facades', color: '#fb923c' },
  { code: ASPRS_CLASS.HIGH_VEG, label: 'Street Trees', color: '#4ade80' },
  { code: ASPRS_CLASS.WIRE, label: 'Overhead Wires', color: '#facc15' },
  { code: ASPRS_CLASS.POLE_STRUCTURE, label: 'Poles & Signals', color: '#c084fc' },
  { code: ASPRS_CLASS.UNCLASSIFIED, label: 'Vehicles & Assets', color: '#e2e8f0' },
];

export function mountLidarWorkbench(opts: MountWorkbenchOptions): LidarCadWorkbench {
  const {
    container,
    fullscreen = false,
    initialPoints = 2_500_000,
    preferredBackend,
    expandHref,
    onOpenBehindTheScenes,
  } = opts;

  container.innerHTML = `
    <div class="wb-shell ${fullscreen ? 'wb-fullscreen' : ''}">
      <div class="wb-topbar">
        <div class="wb-topbar-left">
          ${fullscreen ? `<a class="wb-back-link" href="./index.html">← Application Profile</a>` : ''}
          <div class="wb-brand">
            <span class="wb-dot" data-el="backend-dot"></span>
            <strong>SURVEYOR ENGINE</strong>
          </div>
          <!-- Live WebGL2 <-> Pure WebGPU Toggle -->
          <div class="wb-backend-toggle" role="group" aria-label="Graphics API Backend">
            <button type="button" class="wb-backend-btn is-active" data-backend="webgl2" title="Universal WebGL2 (GLSL ES 3.00 hardware gl.POINTS + Scissor RGBA32UI Pick)">WebGL2</button>
            <button type="button" class="wb-backend-btn" data-backend="webgpu" data-el="webgpu-btn" title="Pure WebGPU (WGSL Schütz Compute Software Rasterizer · up to 50M pts)">Pure WebGPU ⚡</button>
          </div>
          <div class="wb-scenario-strip" role="group" aria-label="Mach9 Requirement Walkthrough Demos">
            ${SCENARIOS.map((s) => `<button type="button" class="wb-chip" data-scenario="${s.id}" title="${s.badge}">${s.label}</button>`).join('')}
          </div>
        </div>
        <div class="wb-topbar-right">
          <button type="button" class="wb-btn wb-btn-bts" data-action="behind-the-scenes" title="Architecture diagrams, WebGL2 vs WebGPU trade-offs, Frustum Culling & Graphics Papers">Behind the Scenes</button>
          <button type="button" class="wb-btn wb-btn-accent" data-action="export-dxf" title="Download real AutoCAD .DXF in NAD83 UTM coordinates">Export .DXF</button>
          <button type="button" class="wb-btn" data-action="export-geojson" title="Download GeoJSON FeatureCollection">.GeoJSON</button>
          <label class="wb-btn wb-upload-btn" title="Drop or pick a real .las, .ply, or .xyz point cloud">
            Load .LAS/.PLY
            <input type="file" accept=".las,.ply,.xyz,.pts,.csv,.txt" hidden data-input="file" />
          </label>
          ${!fullscreen && expandHref ? `<a class="wb-btn wb-btn-primary" href="${expandHref}" target="_blank" rel="noopener">Fullscreen ↗</a>` : ''}
        </div>
      </div>

      <div class="wb-main">
        <!-- Left CAD Tool Rail -->
        <aside class="wb-rail" aria-label="CAD Tools">
          <div class="wb-rail-section">
            <div class="wb-rail-title">TOOLS</div>
            ${TOOLS.map((t) => `
              <button type="button" class="wb-tool-btn" data-tool="${t.id}" title="${t.title}">
                <span class="wb-tool-code">${t.short}</span>
                <span class="wb-tool-name">${t.label}</span>
              </button>
            `).join('')}
          </div>
          <div class="wb-rail-section">
            <div class="wb-rail-title">VIEWS</div>
            <div class="wb-mini-grid">
              <button type="button" class="wb-mini-btn" data-view="iso" title="Isometric (1)">Iso</button>
              <button type="button" class="wb-mini-btn" data-view="top" title="Plan / Top (2)">Top</button>
              <button type="button" class="wb-mini-btn" data-view="front" title="Cross-Section (3)">Front</button>
              <button type="button" class="wb-mini-btn" data-view="street" title="Street Level">Street</button>
            </div>
            <button type="button" class="wb-mini-btn wb-full-btn" data-action="toggle-proj" title="Toggle Perspective / Orthographic (O)">Persp / Ortho</button>
          </div>
        </aside>

        <!-- Center 3D Viewport + 2D HUD + Optional 2D Cross-Section Strip -->
        <div class="wb-viewport-col">
          <div class="wb-viewport">
            <canvas class="wb-gl-canvas" data-el="gl"></canvas>
            <canvas class="wb-hud-canvas" data-el="hud"></canvas>

            <!-- Floating Telemetry HUD -->
            <div class="wb-hud-top-left" data-el="telemetry"></div>

            <!-- Floating Precision Alert Banner -->
            <div class="wb-jitter-banner" data-el="jitter-banner" hidden>
              <div>
                <strong>NAIVE FLOAT32 UTM PRECISION LOSS ACTIVE</strong>
                <span>Adding Northing 4,181,624 m in Float32 quantizes vertices into 0.25 m blocks.</span>
              </div>
              <button type="button" class="wb-btn wb-btn-primary" data-action="restore-rtc">Switch Back to RTC Precision</button>
            </div>

            <!-- Floating Bottom Coordinate & Snap Readout -->
            <div class="wb-coord-bar">
              <div class="wb-coord-values" data-el="coords">Hover point cloud for 32-bit GPU pick…</div>
              <div class="wb-status-msg" data-el="status"></div>
            </div>
          </div>

          <!-- Live 2D Cross-Section Elevation Profile Strip -->
          <div class="wb-profile-wrap" data-el="profile-wrap" hidden>
            <canvas class="wb-profile-canvas" data-el="profile"></canvas>
          </div>
        </div>

        <!-- Right Engineering Inspector -->
        <aside class="wb-inspector" aria-label="Engineering Inspector">
          <div class="wb-panel">
            <div class="wb-panel-head">
              <span>POINT CLOUD &amp; SCALE</span>
              <span class="wb-mono-tag" data-el="point-count-tag">2.34M pts</span>
            </div>

            <div class="wb-field">
              <label>CPU Octree Cloud (WebGL2 &amp; WebGPU)</label>
              <div class="wb-seg-row">
                <button type="button" class="wb-seg" data-density="1500000">1.5M</button>
                <button type="button" class="wb-seg is-active" data-density="2500000">2.5M</button>
                <button type="button" class="wb-seg" data-density="5000000">5M</button>
              </div>
            </div>

            <div class="wb-field wb-gpu-scale-box">
              <label>
                <span>Pure WebGPU Compute Scale ⚡</span>
                <span class="wb-mono-tag" data-el="gpu-cap-tag">GPU Gen</span>
              </label>
              <div class="wb-seg-row">
                <button type="button" class="wb-seg wb-seg-gpu" data-gpu-scale="10000000">10M</button>
                <button type="button" class="wb-seg wb-seg-gpu" data-gpu-scale="25000000">25M</button>
                <button type="button" class="wb-seg wb-seg-gpu" data-gpu-scale="50000000">50M</button>
              </div>
              <div class="wb-mono-sm" data-el="webgpu-note" style="margin-top:4px;opacity:.8"></div>
            </div>

            <div class="wb-field">
              <label>Colorization Mode</label>
              <select data-select="color-mode" class="wb-select">
                <option value="rgb">True RGB (Scan Reflectance)</option>
                <option value="elevation">Elevation (Turbo Ramp)</option>
                <option value="intensity">LiDAR Return Intensity</option>
                <option value="classification">ASPRS Classification</option>
                <option value="plane-deviation">Plane Deviation (±60 mm)</option>
              </select>
            </div>

            <div class="wb-field">
              <label>CAD Snap Mode</label>
              <select data-select="snap-mode" class="wb-select">
                ${SNAPS.map((s) => `<option value="${s.id}">${s.label}</option>`).join('')}
              </select>
            </div>

            <div class="wb-field">
              <label>Drafting Layer</label>
              <select data-select="cad-layer" class="wb-select">
                ${(Object.keys(CAD_LAYER_COLORS) as CadLayerName[]).map((l) => `<option value="${l}">${l}</option>`).join('')}
              </select>
            </div>

            <div class="wb-field">
              <label>Point Size <span data-el="ps-val">2.3 px</span></label>
              <input type="range" min="1.0" max="5.0" step="0.1" value="2.3" data-range="point-size" />
            </div>

            <div class="wb-field">
              <label>LOD Point Budget <span data-el="pb-val">2.50M</span></label>
              <input type="range" min="250000" max="50000000" step="250000" value="2500000" data-range="point-budget" data-el="pb-slider" />
            </div>

            <div class="wb-check-list">
              <label class="wb-check"><input type="checkbox" checked data-check="edl" /> Eye-Dome Lighting (EDL)</label>
              <label class="wb-check"><input type="checkbox" data-check="octree" /> Show Octree Frustum Bounds</label>
              <label class="wb-check wb-check-warn"><input type="checkbox" data-check="jitter" /> Simulate Naive Float32 Jitter</label>
            </div>
          </div>

          <div class="wb-panel">
            <div class="wb-panel-head"><span>CLIPPING &amp; CROSS-SECTION</span></div>
            <div class="wb-check-list">
              <label class="wb-check"><input type="checkbox" data-check="slice" /> Corridor Cross-Section Slicer + 2D Profile</label>
              <label class="wb-check"><input type="checkbox" data-check="clip" /> 3D Clipping Box</label>
            </div>
            <div class="wb-subcontrols" data-el="slice-controls" hidden>
              <div class="wb-seg-row">
                <button type="button" class="wb-seg" data-slice-axis="x">Along X (East)</button>
                <button type="button" class="wb-seg" data-slice-axis="y">Along Y (North)</button>
              </div>
              <div class="wb-field">
                <label>Slice Station <span data-el="slice-pos-val">-18.0 m</span></label>
                <input type="range" min="-42" max="42" step="0.5" value="-18" data-range="slice-pos" />
              </div>
              <div class="wb-field">
                <label>Half-Thickness <span data-el="slice-thick-val">0.45 m</span></label>
                <input type="range" min="0.15" max="3.0" step="0.05" value="0.45" data-range="slice-thick" />
              </div>
            </div>
            <div class="wb-subcontrols" data-el="clip-controls" hidden>
              <label class="wb-check"><input type="checkbox" data-check="clip-invert" /> Invert Clip (Cutout)</label>
              <div class="wb-field">
                <label>Clip X Min / Max</label>
                <div class="wb-dual-range">
                  <input type="range" min="-48" max="40" step="1" value="-24" data-clip="0-min" />
                  <input type="range" min="-40" max="48" step="1" value="24" data-clip="0-max" />
                </div>
              </div>
              <div class="wb-field">
                <label>Clip Y Min / Max</label>
                <div class="wb-dual-range">
                  <input type="range" min="-30" max="24" step="1" value="-14" data-clip="1-min" />
                  <input type="range" min="-24" max="30" step="1" value="14" data-clip="1-max" />
                </div>
              </div>
              <div class="wb-field">
                <label>Clip Z Max (Ceiling Cut)</label>
                <input type="range" min="0.5" max="18" step="0.5" value="10.5" data-clip="2-max" />
              </div>
            </div>
          </div>

          <div class="wb-panel" data-el="plane-panel" hidden>
            <div class="wb-panel-head"><span>ACTIVE CONSTRUCTION PLANE</span></div>
            <div class="wb-plane-info" data-el="plane-info"></div>
            <div class="wb-seg-row" style="margin-top:8px">
              <button type="button" class="wb-mini-btn" data-action="align-plane">Align Camera</button>
              <button type="button" class="wb-mini-btn" data-action="clear-plane">Clear Plane</button>
            </div>
          </div>

          <div class="wb-panel">
            <div class="wb-panel-head"><span>ASPRS CLASS FILTERS</span></div>
            <div class="wb-class-grid">
              ${CLASS_LIST.map((c) => `
                <label class="wb-class-item">
                  <input type="checkbox" checked data-class="${c.code}" />
                  <span class="wb-swatch" style="background:${c.color}"></span>
                  <span>${c.label}</span>
                </label>
              `).join('')}
            </div>
          </div>

          <div class="wb-panel">
            <div class="wb-panel-head">
              <span>CAD DELIVERABLES</span>
              <div style="display:flex;gap:4px">
                <button type="button" class="wb-tiny-btn" data-action="commit-draft" data-el="commit-btn" hidden>Commit</button>
                <button type="button" class="wb-tiny-btn" data-action="restore-doc">Sample</button>
                <button type="button" class="wb-tiny-btn" data-action="clear-doc">Clear</button>
              </div>
            </div>
            <div class="wb-deliverables" data-el="deliverables"></div>
          </div>
        </aside>
      </div>
    </div>
  `;

  const glCanvas = container.querySelector<HTMLCanvasElement>('[data-el="gl"]')!;
  const hudCanvas = container.querySelector<HTMLCanvasElement>('[data-el="hud"]')!;
  const profileCanvas = container.querySelector<HTMLCanvasElement>('[data-el="profile"]')!;
  const profileWrap = container.querySelector<HTMLElement>('[data-el="profile-wrap"]')!;
  const telemetryEl = container.querySelector<HTMLElement>('[data-el="telemetry"]')!;
  const coordsEl = container.querySelector<HTMLElement>('[data-el="coords"]')!;
  const statusEl = container.querySelector<HTMLElement>('[data-el="status"]')!;
  const jitterBanner = container.querySelector<HTMLElement>('[data-el="jitter-banner"]')!;
  const pointCountTag = container.querySelector<HTMLElement>('[data-el="point-count-tag"]')!;
  const deliverablesEl = container.querySelector<HTMLElement>('[data-el="deliverables"]')!;
  const planePanel = container.querySelector<HTMLElement>('[data-el="plane-panel"]')!;
  const planeInfo = container.querySelector<HTMLElement>('[data-el="plane-info"]')!;
  const sliceControls = container.querySelector<HTMLElement>('[data-el="slice-controls"]')!;
  const clipControls = container.querySelector<HTMLElement>('[data-el="clip-controls"]')!;
  const commitBtn = container.querySelector<HTMLButtonElement>('[data-el="commit-btn"]')!;
  const webgpuBtn = container.querySelector<HTMLButtonElement>('[data-el="webgpu-btn"]')!;
  const webgpuNote = container.querySelector<HTMLElement>('[data-el="webgpu-note"]')!;
  const gpuCapTag = container.querySelector<HTMLElement>('[data-el="gpu-cap-tag"]')!;
  const backendDot = container.querySelector<HTMLElement>('[data-el="backend-dot"]')!;
  const pbSlider = container.querySelector<HTMLInputElement>('[data-el="pb-slider"]')!;

  const syncUi = (st: WorkbenchStateSnapshot) => {
    container.querySelectorAll<HTMLButtonElement>('[data-backend]').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.backend === st.backend);
      b.classList.toggle('is-webgpu', b.dataset.backend === 'webgpu' && st.backend === 'webgpu');
    });
    backendDot.classList.toggle('is-webgpu', st.backend === 'webgpu');
    webgpuBtn.disabled = st.switchingBackend;
    webgpuNote.textContent = st.backend === 'webgpu'
      ? `Active: Compute Rasterizer (max ${(st.maxSupportedPoints / 1_000_000).toFixed(0)}M pts on this GPU)`
      : st.webgpuStatusNote;
    gpuCapTag.textContent = st.gpuGeneratedPoints
      ? `${(st.gpuGeneratedPoints / 1_000_000).toFixed(0)}M LIVE`
      : 'GPU Gen';

    container.querySelectorAll<HTMLButtonElement>('[data-gpu-scale]').forEach((b) => {
      const target = Number(b.dataset.gpuScale);
      b.classList.toggle('is-active', st.gpuGeneratedPoints === target);
      if (st.backend === 'webgpu') {
        b.disabled = target > st.maxSupportedPoints;
      } else {
        b.disabled = !st.webgpuSupported;
      }
    });
    container.querySelectorAll<HTMLButtonElement>('[data-density]').forEach((b) => {
      const target = Number(b.dataset.density);
      b.classList.toggle('is-active', !st.gpuGeneratedPoints && Math.abs(st.telemetry.totalPoints - target) < 350_000);
    });

    container.querySelectorAll<HTMLButtonElement>('[data-tool]').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.tool === st.tool);
    });
    container.querySelectorAll<HTMLButtonElement>('[data-slice-axis]').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.sliceAxis === st.sliceAxis);
    });
    const projBtn = container.querySelector<HTMLButtonElement>('[data-action="toggle-proj"]');
    if (projBtn) projBtn.textContent = st.projection === 'perspective' ? 'Perspective (O)' : 'Orthographic (O)';

    const colorSel = container.querySelector<HTMLSelectElement>('[data-select="color-mode"]');
    if (colorSel) colorSel.value = st.colorMode;
    const snapSel = container.querySelector<HTMLSelectElement>('[data-select="snap-mode"]');
    if (snapSel) snapSel.value = st.snapMode;
    const layerSel = container.querySelector<HTMLSelectElement>('[data-select="cad-layer"]');
    if (layerSel) layerSel.value = st.activeLayer;

    const setCheck = (name: string, val: boolean) => {
      const el = container.querySelector<HTMLInputElement>(`[data-check="${name}"]`);
      if (el) el.checked = val;
    };
    setCheck('edl', st.edlEnabled);
    setCheck('octree', st.showOctreeBounds);
    setCheck('jitter', st.simulateFloat32Jitter);
    setCheck('slice', st.sliceEnabled);
    setCheck('clip', st.clipEnabled);
    setCheck('clip-invert', st.clipInvert);

    jitterBanner.hidden = !st.simulateFloat32Jitter;
    profileWrap.hidden = !st.sliceEnabled;
    sliceControls.hidden = !st.sliceEnabled;
    clipControls.hidden = !st.clipEnabled;
    commitBtn.hidden = st.draftVertexCount < 2;

    const totalPts = st.gpuGeneratedPoints ?? st.telemetry.totalPoints;
    pointCountTag.textContent = `${(totalPts / 1_000_000).toFixed(2)}M pts`;
    pbSlider.max = String(Math.max(5_000_000, st.maxSupportedPoints));
    pbSlider.value = String(Math.min(Number(pbSlider.max), st.pointBudget));
    statusEl.textContent = st.statusMessage;

    const psVal = container.querySelector('[data-el="ps-val"]');
    if (psVal) psVal.textContent = `${st.pointSize.toFixed(1)} px`;
    const pbVal = container.querySelector('[data-el="pb-val"]');
    if (pbVal) pbVal.textContent = `${(st.pointBudget / 1_000_000).toFixed(2)}M`;
    const spVal = container.querySelector('[data-el="slice-pos-val"]');
    if (spVal) spVal.textContent = `${st.slicePos.toFixed(1)} m`;
    const stVal = container.querySelector('[data-el="slice-thick-val"]');
    if (stVal) stVal.textContent = `${st.sliceHalfThick.toFixed(2)} m`;

    if (st.activePlane) {
      planePanel.hidden = false;
      const p = st.activePlane;
      planeInfo.innerHTML = `
        <div><strong>${p.name}</strong></div>
        <div class="wb-mono-sm">Normal: (${p.normal.map((n) => n.toFixed(3)).join(', ')})</div>
        <div class="wb-mono-sm">Slope: ${p.slopeDeg.toFixed(2)}° (${p.slopePct.toFixed(2)}%) · Inliers: ${p.inlierCount}</div>
        <div class="wb-mono-sm">RMS Residual: <strong>${p.rmsErrorMm.toFixed(1)} mm</strong></div>
      `;
    } else {
      planePanel.hidden = true;
    }

    const items: string[] = [];
    for (const poly of st.doc.polylines) {
      const metric = poly.closed && poly.areaM2 !== undefined
        ? `${poly.areaM2.toFixed(1)} m²`
        : `${poly.totalLengthM.toFixed(1)} m (${poly.points.length}v)`;
      items.push(`<div class="wb-deliv-row"><span class="wb-swatch" style="background:${CAD_LAYER_COLORS[poly.layer]}"></span><span>${poly.layer}</span><span class="wb-mono-sm">${metric}</span></div>`);
    }
    for (const d of st.doc.distances) {
      items.push(`<div class="wb-deliv-row"><span class="wb-swatch" style="background:#facc15"></span><span>3D Distance</span><span class="wb-mono-sm">${d.slopeDistM.toFixed(2)} m (${d.gradePct.toFixed(1)}%)</span></div>`);
    }
    for (const cl of st.doc.clearances) {
      items.push(`<div class="wb-deliv-row"><span class="wb-swatch" style="background:${cl.status === 'PASS' ? '#34d399' : '#f87171'}"></span><span>Wire Clearance</span><span class="wb-mono-sm">${cl.clearanceM.toFixed(2)} m · ${cl.status}</span></div>`);
    }
    deliverablesEl.innerHTML = items.length > 0
      ? items.join('')
      : '<div class="wb-mono-sm" style="opacity:.6">No entities yet. Select Draft Line or Measure to create CAD deliverables.</div>';
  };

  const wb = new LidarCadWorkbench(
    glCanvas,
    hudCanvas,
    profileCanvas,
    {
      onStateChange: syncUi,
      onTelemetry: (tel, hover) => {
        const badgeClass = tel.backend === 'webgpu' ? 'wb-api-badge is-webgpu' : 'wb-api-badge';
        const apiLabel = tel.backend === 'webgpu' ? 'WEBGPU COMPUTE' : 'WEBGL2';
        telemetryEl.innerHTML = `
          <span class="${badgeClass}">${apiLabel}</span>
          <span><strong>${tel.fps}</strong> FPS</span>
          <span>${tel.frameMs.toFixed(1)} ms</span>
          <span>Pick <strong>${tel.lastPickMs.toFixed(2)} ms</strong></span>
          <span><strong>${(tel.drawnPoints / 1_000_000).toFixed(2)}M</strong> / ${(tel.totalPoints / 1_000_000).toFixed(2)}M pts</span>
          <span>${tel.gpuGenerated ? `${tel.visibleNodes} compute batches` : `Octree ${tel.visibleNodes} vis / ${tel.culledNodes} culled`}</span>
          <span>${tel.vramMb} MB VRAM</span>
        `;
        if (hover) {
          const utm = localToUtm(hover.position, wb.origin);
          const cls = ASPRS_CLASS_NAMES[hover.pointClass] ?? `Class ${hover.pointClass}`;
          coordsEl.innerHTML = `
            <span class="wb-crs">${wb.origin.epsg}</span>
            <span>E <strong>${utm[0].toFixed(3)}</strong></span>
            <span>N <strong>${utm[1].toFixed(3)}</strong></span>
            <span>Z <strong>${utm[2].toFixed(3)} m</strong></span>
            <span class="wb-sep">·</span>
            <span>${cls}</span>
            <span class="wb-sep">·</span>
            <span class="wb-snap-pill">${hover.detail}</span>
          `;
        }
      },
    },
    initialPoints,
    preferredBackend,
  );

  container.addEventListener('click', (e) => {
    const target = (e.target as HTMLElement).closest<HTMLElement>('[data-backend],[data-gpu-scale],[data-tool],[data-view],[data-scenario],[data-density],[data-slice-axis],[data-action]');
    if (!target) return;

    if (target.dataset.backend) {
      void wb.setBackend(target.dataset.backend as GraphicsBackend);
    } else if (target.dataset.gpuScale) {
      void wb.generateWebGpuScale(Number(target.dataset.gpuScale));
    } else if (target.dataset.tool) {
      wb.setTool(target.dataset.tool as CadTool);
    } else if (target.dataset.view) {
      wb.setStandardView(target.dataset.view as any);
    } else if (target.dataset.scenario) {
      container.querySelectorAll('.wb-chip').forEach((c) => c.classList.remove('is-active'));
      target.classList.add('is-active');
      wb.runShowcaseScenario(target.dataset.scenario as ShowcaseScenarioId);
    } else if (target.dataset.density) {
      wb.regenerateDensity(Number(target.dataset.density));
    } else if (target.dataset.sliceAxis) {
      wb.setSliceAxis(target.dataset.sliceAxis as 'x' | 'y');
    } else if (target.dataset.action) {
      switch (target.dataset.action) {
        case 'behind-the-scenes': onOpenBehindTheScenes?.(); break;
        case 'toggle-proj': wb.setProjection(wb.camera.projection === 'perspective' ? 'orthographic' : 'perspective'); break;
        case 'export-dxf': wb.exportDXF(); break;
        case 'export-geojson': wb.exportGeoJSON(); break;
        case 'restore-rtc': wb.toggleFloat32Jitter(false); break;
        case 'align-plane': wb.alignCameraToPlane(); break;
        case 'clear-plane': wb.clearActivePlane(); break;
        case 'clear-doc': wb.clearDeliverables(); break;
        case 'restore-doc': wb.restoreSampleDeliverables(); break;
        case 'commit-draft': wb.commitCurrentDraft(); break;
      }
    }
  });

  container.addEventListener('change', (e) => {
    const el = e.target as HTMLInputElement | HTMLSelectElement;
    if (el.dataset.select === 'color-mode') wb.setColorMode(el.value as ColorMode);
    else if (el.dataset.select === 'snap-mode') wb.setSnapMode(el.value as SnapMode);
    else if (el.dataset.select === 'cad-layer') wb.setActiveLayer(el.value as CadLayerName);
    else if (el.dataset.check === 'edl') wb.toggleEdl((el as HTMLInputElement).checked);
    else if (el.dataset.check === 'octree') wb.toggleOctreeBounds((el as HTMLInputElement).checked);
    else if (el.dataset.check === 'jitter') wb.toggleFloat32Jitter((el as HTMLInputElement).checked);
    else if (el.dataset.check === 'slice') wb.setSliceEnabled((el as HTMLInputElement).checked);
    else if (el.dataset.check === 'clip') wb.setClipEnabled((el as HTMLInputElement).checked);
    else if (el.dataset.check === 'clip-invert') wb.setClipInvert((el as HTMLInputElement).checked);
    else if (el.dataset.class) wb.toggleClassBit(Number(el.dataset.class));
    else if (el.dataset.input === 'file') {
      const f = (el as HTMLInputElement).files?.[0];
      if (f) void wb.loadLocalFile(f);
    }
  });

  container.addEventListener('input', (e) => {
    const el = e.target as HTMLInputElement;
    if (el.dataset.range === 'point-size') wb.setPointSize(parseFloat(el.value));
    else if (el.dataset.range === 'point-budget') wb.setPointBudget(parseInt(el.value, 10));
    else if (el.dataset.range === 'slice-pos') wb.setSlicePos(parseFloat(el.value));
    else if (el.dataset.range === 'slice-thick') wb.setSliceHalfThick(parseFloat(el.value));
    else if (el.dataset.clip) {
      const [axisStr, bound] = el.dataset.clip.split('-');
      wb.setClipBounds(Number(axisStr) as 0 | 1 | 2, bound as 'min' | 'max', parseFloat(el.value));
    }
  });

  (window as any).__mach9Workbench = wb;
  return wb;
}
