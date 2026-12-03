import {
  LidarCadWorkbench,
  type CameraPresetId,
  type SimplifiedTool,
  type WorkbenchSnapshot,
} from '../engine/workbench';
import { localToUtm } from '../engine/math';
import { HARDWARE_PROFILES, PROFILE_ORDER, type HardwareProfileId } from '../engine/profiles';
import { ASPRS_CLASS_LABELS, type ColorMode } from '../engine/rendererTypes';
import { IMAGE_WORLD_PRESETS } from '../engine/imageWorld';
import type { MovementMode } from '../engine/firstPersonControls';

export interface MountWorkbenchOptions {
  container: HTMLElement;
  fullscreen?: boolean;
  initialProfile?: HardwareProfileId;
  onOpenBehindTheScenes?: () => void;
}

const TOOL_ITEMS: Array<{ id: SimplifiedTool; label: string; key: string; icon: string }> = [
  { id: 'inspect', label: 'Inspect', key: '1', icon: '⌖' },
  { id: 'measure', label: 'Measure', key: '2', icon: '📏' },
  { id: 'draft', label: 'Draft', key: '3', icon: '✎' },
  { id: 'plane-ransac', label: 'RANSAC', key: '4', icon: '◩' },
  { id: 'slice', label: 'Slice', key: '5', icon: '▤' },
];

const CAMERA_PRESETS: Array<{ id: CameraPresetId; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'viaduct', label: 'Viaduct' },
  { id: 'rotunda', label: 'Rotunda' },
];

function fmtPts(n: number): string {
  if (n >= 1_000_000_000) return `${(n / 1_000_000_000).toFixed(2)}B`;
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(n >= 100_000_000 ? 0 : 1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(0)}K`;
  return String(n);
}

function fmtVram(mb: number): string {
  return mb >= 1024 ? `${(mb / 1024).toFixed(2)} GB` : `${mb.toFixed(0)} MB`;
}

export function mountLidarWorkbench(opts: MountWorkbenchOptions): LidarCadWorkbench {
  const { container, fullscreen = false, initialProfile, onOpenBehindTheScenes } = opts;

  container.innerHTML = `
    <div class="wb-shell ${fullscreen ? 'wb-fullscreen' : ''}">
      <canvas class="wb-gpu-canvas" aria-label="Pure WebGPU 500M-Point LiDAR & 2D Gaussian Surfel Viewport"></canvas>

      <!-- TOP FLOATING BAR (Simplified: Hardware Profile · Render Mode · Atmosphere · Behind the Scenes + Export) -->
      <header class="wb-topbar">
        <div class="wb-bar-group wb-profile-group" role="group" aria-label="Hardware Profile">
          ${PROFILE_ORDER.map((id) => {
            const p = HARDWARE_PROFILES[id];
            return `<button type="button" class="wb-pill" data-profile="${id}" title="${p.deviceTag}: ${p.description}">${p.shortLabel}</button>`;
          }).join('')}
          <div class="wb-export-menu">
            <button type="button" class="wb-pill wb-pill-photo" data-action="toggle-photo" title="Turn any photo into an explorable 5.00B-point 3D world with Earth First-Person Walk & Fly">Photo Worlds ▾</button>
            <div class="wb-dropdown wb-photo-dropdown" data-photo-dropdown hidden>
              <div class="wb-dropdown-head">5.00B Photo Worlds · Walk &amp; Fly</div>
              ${IMAGE_WORLD_PRESETS.map((w) => `
                <button type="button" class="wb-photo-menu-item" data-photo-world="${w.id}">
                  <img class="wb-photo-menu-thumb" src="${w.colorUrl}" alt="${w.title}" loading="lazy" />
                  <span class="wb-photo-menu-meta">
                    <strong>${w.title}</strong>
                    <small>5.00B pts · Earth FP Walk/Fly</small>
                  </span>
                </button>
              `).join('')}
              <hr />
              <label class="wb-file-item">
                Upload Any Photo → 5.0B (WebGPU)
                <input type="file" accept="image/*" data-photo-input="browser-webgpu" hidden />
              </label>
              <label class="wb-file-item">
                Upload Photo → Cloud MoGe-2 (HF)
                <input type="file" accept="image/*" data-photo-input="cloud-moge2" hidden />
              </label>
              <hr />
              <button type="button" data-action="toggle-world-strip">Show / Hide World Switcher Bar</button>
              <button type="button" data-action="return-bayfront">Return to 5.0B Bayfront LiDAR City</button>
            </div>
          </div>
        </div>

        <div class="wb-bar-group wb-mode-group">
          <button type="button" class="wb-pill active" data-style="points" title="Pure WebGPU Schütz HPG 2022 Compute Point Cloud + Eye-Dome Lighting (Key: G)">LiDAR + EDL</button>
          <button type="button" class="wb-pill" data-style="surfels" title="Order-Independent 2D Gaussian Surfels (EWA Splatting from same GPU point store, Key: G)">2D Surfels</button>
          <button type="button" class="wb-pill" data-action="cycle-move" title="Switch Camera Mode: CAD Orbit <-> Earth First-Person Walk <-> Fly (Keys: Tab / F)">Orbit</button>
          <select class="wb-select" data-color-mode aria-label="Visualization & Atmosphere">
            <option value="solarpunk">Solarpunk Show</option>
            <option value="rgb">Daylight RGB</option>
            <option value="plane-deviation">RANSAC ±60mm</option>
            <option value="elevation">Elevation</option>
            <option value="intensity">Intensity</option>
            <option value="classification">ASPRS Class</option>
          </select>
        </div>

        <div class="wb-bar-group wb-actions-group">
          <button type="button" class="wb-pill wb-mobile-tools-btn" data-action="toggle-dock">Tools ☰</button>
          <button type="button" class="wb-pill wb-pill-accent" data-action="behind-the-scenes">Behind the Scenes</button>
          <div class="wb-export-menu">
            <button type="button" class="wb-pill" data-action="toggle-export">Export / Load ▾</button>
            <div class="wb-dropdown" data-export-dropdown hidden>
              <button type="button" data-action="export-dxf">Export AutoCAD .DXF (UTM 10N)</button>
              <button type="button" data-action="export-3dgs">Export 3DGS .PLY (Surfels SH0)</button>
              <button type="button" data-action="export-geojson">Export .GeoJSON</button>
              <hr />
              <button type="button" data-action="stream-copc-demo">Stream Demo COPC (.copc.laz Range)</button>
              <button type="button" data-action="stream-copc-url">Stream COPC from URL...</button>
              <label class="wb-file-item">
                Load .COPC.LAZ / .LAS / .PLY / .XYZ
                <input type="file" accept=".laz,.las,.ply,.xyz,.pts,.csv,.txt" data-file-input hidden />
              </label>
              <button type="button" data-action="clear-cad">Clear CAD Entities</button>
            </div>
          </div>
          ${fullscreen ? `<a class="wb-pill" href="./">← Application</a>` : `<a class="wb-pill" href="./demo.html" target="_blank" rel="noopener">Fullscreen ↗</a>`}
        </div>
      </header>

      <!-- COMPACT FLOATING LEFT DOCK (Top 50% essential tools only: 5 Tools · 3 Toggles · 3 Views) -->
      <aside class="wb-dock" aria-label="CAD Tools">
        <div class="wb-dock-section">
          ${TOOL_ITEMS.map((t) => `
            <button type="button" class="wb-tool-btn ${t.id === 'inspect' ? 'active' : ''}" data-tool="${t.id}" title="${t.label} (Key: ${t.key})">
              <span class="wb-tool-ico">${t.icon}</span>
              <span class="wb-tool-lbl">${t.label}</span>
            </button>
          `).join('')}
        </div>

        <div class="wb-dock-sep"></div>

        <div class="wb-dock-section">
          <button type="button" class="wb-toggle-btn active" data-toggle="pca-snap" title="GPU 20-bit Radius Query -> Float64 Jacobi PCA Curb & Surface Snap">
            <span>PCA Snap</span>
            <span class="wb-dot"></span>
          </button>
          <button type="button" class="wb-toggle-btn active" data-toggle="lod" title="Toggle Adaptive R3 Prefix LOD vs Brute-Force All Stored Points (Key: L)">
            <span>Prefix LOD</span>
            <span class="wb-dot"></span>
          </button>
          <button type="button" class="wb-toggle-btn" data-toggle="jitter" title="Compare Camera-Relative Float64 RTC vs Naive Float32 UTM Precision Collapse (Key: J)">
            <span>F32 Jitter</span>
            <span class="wb-dot"></span>
          </button>
        </div>

        <div class="wb-dock-sep"></div>

        <div class="wb-dock-section wb-views-section">
          ${CAMERA_PRESETS.map((c) => `
            <button type="button" class="wb-view-btn" data-view="${c.id}">${c.label}</button>
          `).join('')}
        </div>
      </aside>

      <!-- CONTEXTUAL LOADING BAR (auto-hides once GPU materialization finishes) -->
      <div class="wb-loading-pill" data-loading-pill>
        <div class="wb-loading-text" data-loading-text>Materializing Pure WebGPU Point Store...</div>
        <div class="wb-loading-track"><div class="wb-loading-fill" data-loading-fill style="width: 8%"></div></div>
      </div>

      <!-- CONTEXTUAL FLOAT32 JITTER WARNING BANNER -->
      <div class="wb-jitter-banner" data-jitter-banner hidden>
        <strong>Naive Float32 UTM Simulation Active:</strong> At N 4,183,841 m, raw 32-bit floats collapse onto a 25 cm staircase grid. Toggle <em>F32 Jitter</em> off to restore &lt;8 µm Camera-Relative RTC.
      </div>

      <!-- CONTEXTUAL CROSS-SECTION SLICER DRAWER (only visible when Slice tool is active) -->
      <div class="wb-slice-drawer" data-slice-drawer hidden>
        <div class="wb-slice-head">
          <span class="wb-slice-title">Cross-Section Slicer &amp; 2D Elevation Profile</span>
          <div class="wb-slice-controls">
            <button type="button" class="wb-mini-btn active" data-slice-axis="x">X Slice</button>
            <button type="button" class="wb-mini-btn" data-slice-axis="y">Y Slice</button>
            <label>Pos <input type="range" min="-70" max="70" step="0.5" value="0" data-slice-pos /></label>
            <label>Thick <input type="range" min="0.5" max="8" step="0.25" value="2.8" data-slice-thick /></label>
            <button type="button" class="wb-mini-btn" data-action="close-slice">✕</button>
          </div>
        </div>
        <canvas class="wb-profile-canvas" width="520" height="112" data-profile-canvas></canvas>
      </div>

      <!-- CONTEXTUAL WEBGPU UNAVAILABLE CARD -->
      <div class="wb-error-card" data-error-card hidden>
        <h3>Pure WebGPU Required</h3>
        <p data-error-text></p>
        <p class="wb-error-hint">Open in Chrome 113+, Edge, or Safari 18+ with hardware GPU acceleration enabled.</p>
      </div>

      <!-- FLOATING VISUAL 5.0B IMAGE WORLDS SWITCHER -->
      <div class="wb-world-strip" data-world-strip aria-label="Explore 5.0B Image Worlds">
        <div class="wb-world-strip-head">
          <span class="wb-world-strip-title">5.0B Photo Worlds</span>
          <button type="button" class="wb-world-strip-close" data-action="hide-world-strip" title="Hide Photo Worlds bar (re-open via Photo Worlds ▾)">✕</button>
        </div>
        <div class="wb-world-strip-cards">
          <button type="button" class="wb-world-card wb-world-card-city active" data-action="return-bayfront" title="Explore 5.00B 4-District San Francisco Bayfront LiDAR City">
            <span class="wb-world-city-glyph">SF</span>
            <span class="wb-world-card-lbl">Bayfront</span>
          </button>
          ${IMAGE_WORLD_PRESETS.map((w) => `
            <button type="button" class="wb-world-card" data-photo-world="${w.id}" title="${w.title} — ${w.subtitle}">
              <img src="${w.colorUrl}" alt="${w.title}" loading="lazy" />
              <span class="wb-world-card-lbl">${w.title.split(' ')[0]}</span>
            </button>
          `).join('')}
          <label class="wb-world-card wb-world-card-upload" title="Upload any photo → instant Browser WebGPU 5.00B explorable world">
            <span class="wb-world-upload-plus">+</span>
            <span class="wb-world-card-lbl">Your Photo</span>
            <input type="file" accept="image/*" data-photo-input="browser-webgpu" hidden />
          </label>
        </div>
      </div>

      <!-- MINIMAL FLOATING BOTTOM TELEMETRY & COORDINATE STRIP -->
      <footer class="wb-telemetry-bar">
        <div class="wb-tel-metrics" data-tel-metrics>Pure WebGPU · Initializing...</div>
        <div class="wb-tel-coords" data-tel-coords>LMB Orbit · Shift+LMB / RMB Pan · Scroll Zoom · Drop .LAS/.PLY</div>
      </footer>
    </div>
  `;

  const canvas = container.querySelector<HTMLCanvasElement>('.wb-gpu-canvas')!;
  const wb = new LidarCadWorkbench(canvas, initialProfile);
  (window as unknown as { __mach9Workbench?: LidarCadWorkbench }).__mach9Workbench = wb;

  // Bind UI elements
  const profileBtns = Array.from(container.querySelectorAll<HTMLButtonElement>('[data-profile]'));
  const styleBtns = Array.from(container.querySelectorAll<HTMLButtonElement>('[data-style]'));
  const colorSelect = container.querySelector<HTMLSelectElement>('[data-color-mode]')!;
  const toolBtns = Array.from(container.querySelectorAll<HTMLButtonElement>('[data-tool]'));
  const pcaBtn = container.querySelector<HTMLButtonElement>('[data-toggle="pca-snap"]')!;
  const lodBtn = container.querySelector<HTMLButtonElement>('[data-toggle="lod"]')!;
  const jitterBtn = container.querySelector<HTMLButtonElement>('[data-toggle="jitter"]')!;
  const viewBtns = Array.from(container.querySelectorAll<HTMLButtonElement>('[data-view]'));
  const btsBtn = container.querySelector<HTMLButtonElement>('[data-action="behind-the-scenes"]')!;
  const dockEl = container.querySelector<HTMLElement>('.wb-dock')!;
  const dockToggleBtn = container.querySelector<HTMLButtonElement>('[data-action="toggle-dock"]')!;
  // Start with tool dock collapsed on narrow mobile screens so the touch viewport stays wide open!
  if (window.innerWidth <= 760) {
    dockEl.classList.add('is-collapsed');
  }
  dockToggleBtn.addEventListener('click', () => {
    dockEl.classList.toggle('is-collapsed');
    dockToggleBtn.classList.toggle('active', !dockEl.classList.contains('is-collapsed'));
  });
  const exportToggle = container.querySelector<HTMLButtonElement>('[data-action="toggle-export"]')!;
  const exportDropdown = container.querySelector<HTMLDivElement>('[data-export-dropdown]')!;
  const photoToggle = container.querySelector<HTMLButtonElement>('[data-action="toggle-photo"]')!;
  const photoDropdown = container.querySelector<HTMLDivElement>('[data-photo-dropdown]')!;
  const worldStrip = container.querySelector<HTMLDivElement>('[data-world-strip]')!;
  const photoWorldBtns = Array.from(container.querySelectorAll<HTMLButtonElement>('[data-photo-world]'));
  const returnBayfrontBtns = Array.from(container.querySelectorAll<HTMLButtonElement>('[data-action="return-bayfront"]'));
  const photoInputs = Array.from(container.querySelectorAll<HTMLInputElement>('[data-photo-input]'));
  const moveCycleBtn = container.querySelector<HTMLButtonElement>('[data-action="cycle-move"]')!;
  let worldStripUserHidden = false;
  const fileInput = container.querySelector<HTMLInputElement>('[data-file-input]')!;

  const loadingPill = container.querySelector<HTMLDivElement>('[data-loading-pill]')!;
  const loadingText = container.querySelector<HTMLDivElement>('[data-loading-text]')!;
  const loadingFill = container.querySelector<HTMLDivElement>('[data-loading-fill]')!;
  const jitterBanner = container.querySelector<HTMLDivElement>('[data-jitter-banner]')!;
  const sliceDrawer = container.querySelector<HTMLDivElement>('[data-slice-drawer]')!;
  const sliceAxisBtns = Array.from(container.querySelectorAll<HTMLButtonElement>('[data-slice-axis]'));
  const slicePosInput = container.querySelector<HTMLInputElement>('[data-slice-pos]')!;
  const sliceThickInput = container.querySelector<HTMLInputElement>('[data-slice-thick]')!;
  const profileCanvas = container.querySelector<HTMLCanvasElement>('[data-profile-canvas]')!;
  const errorCard = container.querySelector<HTMLDivElement>('[data-error-card]')!;
  const errorText = container.querySelector<HTMLParagraphElement>('[data-error-text]')!;
  const telMetrics = container.querySelector<HTMLDivElement>('[data-tel-metrics]')!;
  const telCoords = container.querySelector<HTMLDivElement>('[data-tel-coords]')!;

  // Event listeners
  for (const btn of profileBtns) {
    btn.addEventListener('click', () => {
      const id = btn.dataset.profile as HardwareProfileId;
      void wb.setProfile(id);
    });
  }

  for (const btn of styleBtns) {
    btn.addEventListener('click', () => {
      wb.setRenderStyle(btn.dataset.style as 'points' | 'surfels');
    });
  }

  colorSelect.addEventListener('change', () => {
    wb.setColorMode(colorSelect.value as ColorMode);
  });

  for (const btn of toolBtns) {
    btn.addEventListener('click', () => {
      wb.setTool(btn.dataset.tool as SimplifiedTool);
    });
  }

  pcaBtn.addEventListener('click', () => wb.setPcaSnap(!wb.pcaSnapEnabled));
  lodBtn.addEventListener('click', () => wb.setLodEnabled(!wb.config.lodEnabled));
  jitterBtn.addEventListener('click', () => wb.setFloat32Jitter(!wb.config.simulateFloat32Jitter));

  for (const btn of viewBtns) {
    btn.addEventListener('click', () => wb.setCameraPreset(btn.dataset.view as CameraPresetId));
  }

  btsBtn.addEventListener('click', () => onOpenBehindTheScenes?.());

  exportToggle.addEventListener('click', (e) => {
    e.stopPropagation();
    photoDropdown.hidden = true;
    exportDropdown.hidden = !exportDropdown.hidden;
  });
  photoToggle.addEventListener('click', (e) => {
    e.stopPropagation();
    exportDropdown.hidden = true;
    photoDropdown.hidden = !photoDropdown.hidden;
  });
  document.addEventListener('click', () => {
    exportDropdown.hidden = true;
    photoDropdown.hidden = true;
  });

  for (const btn of photoWorldBtns) {
    btn.addEventListener('click', () => {
      photoDropdown.hidden = true;
      const wid = btn.dataset.photoWorld;
      if (wid) void wb.loadImageWorldPreset(wid);
    });
  }
  for (const btn of returnBayfrontBtns) {
    btn.addEventListener('click', () => {
      photoDropdown.hidden = true;
      if (wb.activeImageWorldId || wb.telemetry.profileId !== 'virtual-5b') {
        void wb.setProfile('virtual-5b');
      } else {
        wb.setMovementMode('orbit');
        wb.setCameraPreset('overview');
      }
    });
  }
  container.querySelector('[data-action="hide-world-strip"]')?.addEventListener('click', () => {
    worldStripUserHidden = true;
    worldStrip.hidden = true;
  });
  container.querySelector('[data-action="toggle-world-strip"]')?.addEventListener('click', () => {
    photoDropdown.hidden = true;
    worldStripUserHidden = !worldStripUserHidden;
    worldStrip.hidden = worldStripUserHidden;
  });
  for (const inp of photoInputs) {
    inp.addEventListener('change', () => {
      const file = inp.files?.[0];
      const backend = (inp.dataset.photoInput as 'browser-webgpu' | 'cloud-moge2') ?? 'auto';
      if (file) void wb.uploadPhotoToWorld(file, backend);
      inp.value = '';
      photoDropdown.hidden = true;
    });
  }
  moveCycleBtn.addEventListener('click', () => {
    const next: Record<MovementMode, MovementMode> = { orbit: 'walk', walk: 'fly', fly: 'orbit' };
    wb.setMovementMode(next[wb.fp.mode]);
  });

  container.querySelector('[data-action="export-dxf"]')?.addEventListener('click', () => {
    exportDropdown.hidden = true;
    wb.exportDXF();
  });
  container.querySelector('[data-action="export-3dgs"]')?.addEventListener('click', () => {
    exportDropdown.hidden = true;
    void wb.export3dgsPly();
  });
  container.querySelector('[data-action="export-geojson"]')?.addEventListener('click', () => {
    exportDropdown.hidden = true;
    wb.exportGeoJSON();
  });
  container.querySelector('[data-action="stream-copc-demo"]')?.addEventListener('click', () => {
    exportDropdown.hidden = true;
    void wb.streamCopcDemo();
  });
  container.querySelector('[data-action="stream-copc-url"]')?.addEventListener('click', () => {
    exportDropdown.hidden = true;
    const url = window.prompt(
      'Enter a CORS-enabled .copc.laz URL (HTTP Range 206 Partial Content streaming):',
      'https://s3.amazonaws.com/hobu-lidar/autzen-classified.copc.laz',
    );
    if (url && url.trim()) void wb.streamCopcFromUrl(url.trim());
  });
  container.querySelector('[data-action="clear-cad"]')?.addEventListener('click', () => {
    exportDropdown.hidden = true;
    wb.clearDeliverables();
  });
  fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0];
    if (file) void wb.importPointCloudFile(file);
    fileInput.value = '';
    exportDropdown.hidden = true;
  });

  for (const btn of sliceAxisBtns) {
    btn.addEventListener('click', () => {
      wb.setSliceConfig({ sliceAxis: btn.dataset.sliceAxis as 'x' | 'y' });
    });
  }
  slicePosInput.addEventListener('input', () => {
    wb.setSliceConfig({ slicePos: Number(slicePosInput.value) });
  });
  sliceThickInput.addEventListener('input', () => {
    wb.setSliceConfig({ sliceHalfThick: Number(sliceThickInput.value) });
  });
  container.querySelector('[data-action="close-slice"]')?.addEventListener('click', () => {
    wb.setSliceConfig({ sliceEnabled: false });
    wb.setTool('inspect');
  });

  function drawProfile(snap: WorkbenchSnapshot): void {
    const ctx = profileCanvas.getContext('2d');
    if (!ctx) return;
    const w = profileCanvas.width;
    const h = profileCanvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = 'rgba(7, 11, 22, 0.92)';
    ctx.fillRect(0, 0, w, h);

    // Subtle elevation gridlines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const y = (h * i) / 4;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke();
    }

    const pts = snap.crossSectionSamples;
    if (pts.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '11px Inter, system-ui, sans-serif';
      ctx.fillText('Querying 20-bit cross-section slab on GPU...', 12, h / 2);
      return;
    }

    let minU = Infinity, maxU = -Infinity, minZ = 0, maxZ = 10;
    for (const p of pts) {
      if (p.u < minU) minU = p.u;
      if (p.u > maxU) maxU = p.u;
      if (p.z > maxZ) maxZ = p.z;
    }
    const spanU = Math.max(4, maxU - minU);
    const spanZ = Math.max(4, maxZ - minZ + 2);

    for (const p of pts) {
      const x = 10 + ((p.u - minU) / spanU) * (w - 20);
      const y = h - 10 - ((p.z - minZ) / spanZ) * (h - 20);
      ctx.fillStyle =
        p.cls === 17 ? '#22d3ee' :
        p.cls === 14 ? '#c084fc' :
        p.cls === 5  ? '#4ade80' :
        p.cls === 6  ? '#fb923c' : '#cbd5e1';
      ctx.fillRect(x, y, 2, 2);
    }

    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillText(`${pts.length} GPU slab pts · span ${spanU.toFixed(1)} m · max Z ${maxZ.toFixed(1)} m`, 10, 14);
  }

  // Subscribe to reactive workbench updates
  wb.subscribe((snap) => {
    const t = snap.telemetry;

    for (const btn of profileBtns) {
      btn.classList.toggle('active', !snap.activeImageWorldId && btn.dataset.profile === t.profileId);
    }
    photoToggle.classList.toggle('active', Boolean(snap.activeImageWorldId));
    photoToggle.textContent = snap.activeImageWorldId ? `Photo: ${snap.activeImageWorldTitle?.split(' ')[0] ?? '5.0B'} ▾` : 'Photo Worlds ▾';
    for (const btn of photoWorldBtns) {
      btn.classList.toggle('active', Boolean(snap.activeImageWorldId) && btn.dataset.photoWorld === snap.activeImageWorldId);
    }
    for (const btn of returnBayfrontBtns) {
      btn.classList.toggle('active', !snap.activeImageWorldId);
    }
    worldStrip.hidden = worldStripUserHidden || snap.config.sliceEnabled || Boolean(snap.webgpuError);
    moveCycleBtn.classList.toggle('active', snap.movementMode !== 'orbit');
    moveCycleBtn.textContent =
      snap.movementMode === 'walk' ? 'FP Walk' : snap.movementMode === 'fly' ? 'FP Fly' : 'Orbit';
    for (const btn of styleBtns) {
      btn.classList.toggle('active', btn.dataset.style === snap.config.renderStyle);
    }
    if (colorSelect.value !== snap.config.colorMode) {
      colorSelect.value = snap.config.colorMode;
    }
    for (const btn of toolBtns) {
      btn.classList.toggle('active', btn.dataset.tool === snap.tool);
    }
    pcaBtn.classList.toggle('active', snap.pcaSnapEnabled);
    lodBtn.classList.toggle('active', snap.config.lodEnabled);
    jitterBtn.classList.toggle('active', snap.config.simulateFloat32Jitter);

    // Contextual overlays
    const showLoading = t.isGenerating || snap.loadingProgress < 0.99;
    loadingPill.hidden = !showLoading || Boolean(snap.webgpuError);
    if (showLoading) {
      loadingText.textContent = snap.loadingLabel || 'Materializing GPU Point Store...';
      loadingFill.style.width = `${Math.max(4, Math.round(snap.loadingProgress * 100))}%`;
    }

    jitterBanner.hidden = !snap.config.simulateFloat32Jitter;

    sliceDrawer.hidden = !snap.config.sliceEnabled;
    if (snap.config.sliceEnabled) {
      for (const b of sliceAxisBtns) {
        b.classList.toggle('active', b.dataset.sliceAxis === snap.config.sliceAxis);
      }
      drawProfile(snap);
    }

    errorCard.hidden = !snap.webgpuError;
    if (snap.webgpuError) {
      errorText.textContent = snap.webgpuError;
    }

    // Minimal honest bottom telemetry strip (distinct Virtual Octree vs Resident telemetry!)
    const gpuStr = t.gpuPassMs > 0 ? `GPU ${t.gpuPassMs.toFixed(2)} ms` : `${t.frameMs.toFixed(1)} ms`;
    const drawnStr = snap.config.renderStyle === 'surfels'
      ? `${fmtPts(t.surfelCount)} 2D surfels`
      : `${fmtPts(t.drawnPoints)} drawn (${t.lodEnabled ? 'LOD' : 'Brute'})`;
    const hizStr = t.hizEnabled && t.hizCulledBatches > 0 ? ` · Hi-Z -${t.hizCulledBatches.toLocaleString()}` : '';
    const sgStr = t.hasSubgroups ? ' · Subgroups' : '';
    const wasmStr = t.wasmActive ? (t.hasWasmSimd ? ' · WASM SIMD' : ' · WASM') : '';
    const storeHtml = t.isVirtual
      ? `<strong>${fmtPts(t.canonicalPoints)}</strong> virtual · <strong>${fmtPts(t.totalPoints)}</strong> cached (${t.cachedPages.toLocaleString()}/${t.maxCachePages.toLocaleString()} LRU${t.pagesInPerSec > 0 ? ` · +${t.pagesInPerSec}/s` : ''})`
      : `<strong>${fmtPts(t.totalPoints)}</strong> stored (${fmtVram(t.vramMb)} · ${t.bytesPerPoint} B/pt)`;
    telMetrics.innerHTML = `
      <span class="wb-badge-gpu">Pure WebGPU${sgStr}${wasmStr}</span>
      <span>${storeHtml}</span>
      <span>· ${drawnStr}${hizStr}</span>
      <span>· <strong>${Math.round(t.fps)} FPS</strong> (${gpuStr})</span>
    `;

    if (snap.hoverSnap) {
      const utm = localToUtm(snap.hoverSnap.position, snap.origin);
      const clsName = ASPRS_CLASS_LABELS[snap.hoverSnap.pointClass] ?? `Class ${snap.hoverSnap.pointClass}`;
      const pMm = snap.hoverSnap.precisionMm ?? 0.01;
      const precStr = pMm < 0.1
        ? `±${(pMm * 1000).toFixed(0)} µm`
        : `±${pMm.toFixed(1)} mm`;
      telCoords.textContent = `UTM 10N · E ${utm[0].toFixed(2)} · N ${utm[1].toFixed(2)} · Z ${utm[2].toFixed(2)} m · ${precStr} · ${clsName}`;
    } else {
      telCoords.textContent = snap.statusMessage;
    }
  });

  return wb;
}
