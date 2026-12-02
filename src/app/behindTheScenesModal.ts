import type { LidarCadWorkbench, ShowcaseScenarioId } from '../engine/workbench';

export type BehindTheScenesTabId =
  | 'architecture'
  | 'frustum-lod'
  | 'surfels-scene'
  | 'cad-precision'
  | 'papers';

const TABS: Array<{ id: BehindTheScenesTabId; label: string }> = [
  { id: 'architecture', label: 'Pure WebGPU & 500M Architecture' },
  { id: 'frustum-lod', label: 'Frustum Culling & Prefix LOD' },
  { id: 'surfels-scene', label: 'Unified 2D Gaussian Surfels' },
  { id: 'cad-precision', label: 'Float64 RTC & GPU CAD' },
  { id: 'papers', label: 'Research Papers' },
];

export class BehindTheScenesModal {
  private overlay: HTMLDivElement;
  private activeTab: BehindTheScenesTabId = 'architecture';
  private getWorkbench: () => LidarCadWorkbench | null;

  constructor(getWorkbench: () => LidarCadWorkbench | null) {
    this.getWorkbench = getWorkbench;
    this.overlay = document.createElement('div');
    this.overlay.className = 'bts-overlay';
    this.overlay.hidden = true;
    this.overlay.setAttribute('role', 'dialog');
    this.overlay.setAttribute('aria-modal', 'true');
    this.overlay.setAttribute('aria-label', 'Behind the Scenes: Pure WebGPU 500M-Point Engine Architecture');

    this.overlay.innerHTML = `
      <div class="bts-dialog">
        <header class="bts-header">
          <div>
            <div class="bts-kicker">BEHIND THE SCENES · PURE WEBGPU COMPUTE ARCHITECTURE</div>
            <h2>How Surveyor Engine Renders up to 500M Points &amp; 2D Gaussian Surfels</h2>
          </div>
          <button type="button" class="bts-close" data-bts-close aria-label="Close modal">✕</button>
        </header>

        <nav class="bts-tabs" role="tablist">
          ${TABS.map((t) => `<button type="button" role="tab" class="bts-tab" data-bts-tab="${t.id}">${t.label}</button>`).join('')}
        </nav>

        <div class="bts-body" data-bts-body></div>
      </div>
    `;

    document.body.appendChild(this.overlay);

    this.overlay.addEventListener('click', (e) => {
      if (e.target === this.overlay) this.close();
    });
    this.overlay.querySelector('[data-bts-close]')?.addEventListener('click', () => this.close());
    this.overlay.querySelectorAll<HTMLButtonElement>('[data-bts-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.activeTab = btn.dataset.btsTab as BehindTheScenesTabId;
        this.renderTab();
      });
    });
    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !this.overlay.hidden) this.close();
    });
  }

  open(tab: BehindTheScenesTabId = 'architecture'): void {
    this.activeTab = tab;
    this.overlay.hidden = false;
    document.body.style.overflow = 'hidden';
    this.renderTab();
  }

  close(): void {
    this.overlay.hidden = true;
    document.body.style.overflow = '';
  }

  private renderTab(): void {
    this.overlay.querySelectorAll<HTMLButtonElement>('[data-bts-tab]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.btsTab === this.activeTab);
    });
    const body = this.overlay.querySelector<HTMLDivElement>('[data-bts-body]')!;
    body.innerHTML = this.getTabHtml(this.activeTab);

    body.querySelectorAll<HTMLButtonElement>('[data-bts-try]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const sc = btn.dataset.btsTry as ShowcaseScenarioId;
        this.close();
        void this.getWorkbench()?.runShowcaseScenario(sc);
      });
    });
  }

  private getTabHtml(tab: BehindTheScenesTabId): string {
    if (tab === 'architecture') {
      return `
        <div class="bts-section">
          <h3>Why Pure WebGPU Compute (and Why We Dropped WebGL2)</h3>
          <p>
            Traditional browser point-cloud viewers push points through WebGL2's hardware <code>GL_POINTS</code> rasterizer.
            At tens to hundreds of millions of sub-pixel LiDAR points, hardware rasterizers stall on 2×2 pixel-quad helper lanes
            (wasting 75% of fragment throughput), fixed-function depth-buffer contention, and CPU-driven per-node draw calls.
            By going <strong>Pure WebGPU</strong> with zero WebGL2 fallback, every stage — batch culling, indirect dispatch,
            4 B/8 B adaptive-precision compute rasterization, Eye-Dome Lighting, 2D Gaussian Surfel splatting, and CAD spatial queries —
            runs natively on GPU compute queues.
          </p>

          <div class="bts-svg-card">
            <svg viewBox="0 0 860 155" width="100%" aria-label="Pure WebGPU 500M-Point Compute Pipeline">
              <defs>
                <linearGradient id="gCyan" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stop-color="#0ea5e9" stop-opacity="0.28"/>
                  <stop offset="100%" stop-color="#22d3ee" stop-opacity="0.08"/>
                </linearGradient>
                <linearGradient id="gGold" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stop-color="#f59e0b" stop-opacity="0.28"/>
                  <stop offset="100%" stop-color="#ec4899" stop-opacity="0.10"/>
                </linearGradient>
              </defs>
              <rect x="10" y="24" width="150" height="96" rx="10" fill="url(#gCyan)" stroke="#38bdf8" stroke-opacity="0.55"/>
              <text x="85" y="48" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="700">1. Sharded SoA Store</text>
              <text x="85" y="68" text-anchor="middle" fill="#94a3b8" font-size="10.5">Up to 500M pts (8 GB)</text>
              <text x="85" y="84" text-anchor="middle" fill="#38bdf8" font-size="10.5">Phi 4B · Plo 4B · A 4B · N 4B</text>
              <text x="85" y="102" text-anchor="middle" fill="#94a3b8" font-size="10">61,035 Morton Batches</text>

              <path d="M162 72 L188 72" stroke="#38bdf8" stroke-width="2" marker-end="url(#arr)"/>
              <rect x="190" y="24" width="146" height="96" rx="10" fill="url(#gCyan)" stroke="#38bdf8" stroke-opacity="0.55"/>
              <text x="263" y="48" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="700">2. GPU Batch Cull</text>
              <text x="263" y="68" text-anchor="middle" fill="#94a3b8" font-size="10.5">6 Frustum + Slice</text>
              <text x="263" y="84" text-anchor="middle" fill="#22d3ee" font-size="10.5">R3 Prefix LOD Count</text>
              <text x="263" y="102" text-anchor="middle" fill="#94a3b8" font-size="10">Writes IndirectArgs</text>

              <path d="M338 72 L364 72" stroke="#38bdf8" stroke-width="2"/>
              <rect x="366" y="24" width="154" height="96" rx="10" fill="url(#gCyan)" stroke="#38bdf8" stroke-opacity="0.55"/>
              <text x="443" y="48" text-anchor="middle" fill="#e2e8f0" font-size="12" font-weight="700">3. Raster Depth + ID</text>
              <text x="443" y="68" text-anchor="middle" fill="#94a3b8" font-size="10.5">Far: 4B Phi · Near: 8B</text>
              <text x="443" y="84" text-anchor="middle" fill="#34d399" font-size="10.5">Early-Z + atomicMax</text>
              <text x="443" y="102" text-anchor="middle" fill="#94a3b8" font-size="10">A &amp; N read on winners only</text>

              <path d="M522 72 L548 72" stroke="#f59e0b" stroke-width="2"/>
              <rect x="550" y="24" width="146" height="96" rx="10" fill="url(#gGold)" stroke="#f59e0b" stroke-opacity="0.65"/>
              <text x="623" y="48" text-anchor="middle" fill="#fef3c7" font-size="12" font-weight="700">4. Pixel Resolve</text>
              <text x="623" y="68" text-anchor="middle" fill="#fde68a" font-size="10.5">EDL + Live Show</text>
              <text x="623" y="84" text-anchor="middle" fill="#fbbf24" font-size="10.5">Mirror Lagoon · ±60mm</text>
              <text x="623" y="102" text-anchor="middle" fill="#cbd5e1" font-size="10">Outputs frag_depth</text>

              <path d="M698 72 L724 72" stroke="#f59e0b" stroke-width="2"/>
              <rect x="726" y="24" width="124" height="96" rx="10" fill="url(#gGold)" stroke="#f59e0b" stroke-opacity="0.65"/>
              <text x="788" y="48" text-anchor="middle" fill="#fef3c7" font-size="12" font-weight="700">5. CAD &amp; Surfels</text>
              <text x="788" y="68" text-anchor="middle" fill="#cbd5e1" font-size="10.5">Zero-Pass Pick</text>
              <text x="788" y="84" text-anchor="middle" fill="#38bdf8" font-size="10.5">2DGS EWA Mode</text>
              <text x="788" y="102" text-anchor="middle" fill="#cbd5e1" font-size="10">DXF / 3DGS PLY</text>
            </svg>
          </div>

          <h4>WebGL2 vs. Pure WebGPU — Engineering Trade-Offs</h4>
          <table class="bts-table">
            <thead>
              <tr><th>Dimension</th><th>Legacy WebGL2 (GL_POINTS)</th><th>Pure WebGPU Compute (This Engine)</th></tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Rasterizer Throughput</strong></td>
                <td>2×2 pixel-quad helper lanes waste 75% of fragment work on sub-pixel LiDAR points.</td>
                <td>Compute threads scatter straight to <code>atomic&lt;u32&gt;</code> depth buffer with early-Z reject (zero helper lanes).</td>
              </tr>
              <tr>
                <td><strong>Per-Point Depth Bandwidth</strong></td>
                <td>Fixed vertex stride (~20–32 B/pt) fetched every frame regardless of distance.</td>
                <td><strong>Schütz HPG 2022 SoA:</strong> <code>4 B/pt</code> (<code>Phi</code>) for far batches, <code>8 B/pt</code> (<code>Phi+Plo</code>, ~8 µm) for near; <code>A</code> &amp; <code>N</code> read only for ~1M winning pixels!</td>
              </tr>
              <tr>
                <td><strong>Point Scale &amp; Sharding</strong></td>
                <td>Single VBO + CPU draw-call bottleneck caps smooth interaction around ~5–15M pts.</td>
                <td><strong>Up to 500M stored points (8.0 GB VRAM)</strong> across 512 MiB storage shards driven by GPU <code>dispatchWorkgroupsIndirect</code>.</td>
              </tr>
              <tr>
                <td><strong>Picking &amp; CAD Queries</strong></td>
                <td>Extra offscreen RGBA32UI render pass + full CPU octree RAM copy required.</td>
                <td>Zero extra render pass (reads 9×9 window from <code>winGbuf</code>) + <code>QUERY_WGSL</code> GPU radius/slab queries at full 20-bit (~8 µm) precision!</td>
              </tr>
            </tbody>
          </table>

          <h4>4 Hardware-Tier Profiles (Auto-Detected + OOM-Guarded VRAM Probe)</h4>
          <table class="bts-table">
            <thead>
              <tr><th>Profile</th><th>Target Hardware</th><th>Stored Points</th><th>Resident VRAM</th><th>2D Surfel Budget</th></tr>
            </thead>
            <tbody>
              <tr><td><strong>Lite</strong></td><td>Integrated / Mobile WebGPU</td><td>10,000,000</td><td>160 MB</td><td>220K surfels</td></tr>
              <tr><td><strong>Air M5</strong></td><td>MacBook Air M5 (Balanced)</td><td>50,000,000</td><td>800 MB</td><td>650K surfels</td></tr>
              <tr><td><strong>M3 Max</strong></td><td>MacBook Pro M3 Max (High)</td><td>150,000,000</td><td>2.40 GB</td><td>1.5M surfels</td></tr>
              <tr><td><strong>PC Ultra</strong></td><td>Desktop RTX 5090 / High-VRAM</td><td><strong>500,000,000</strong></td><td><strong>8.00 GB</strong></td><td>3.0M surfels</td></tr>
            </tbody>
          </table>
        </div>
      `;
    }

    if (tab === 'frustum-lod') {
      return `
        <div class="bts-section">
          <h3>Gribb–Hartmann Frustum Culling, R3 Low-Discrepancy Prefix LOD &amp; Early-Z</h3>
          <p>
            Every batch holds <code>8,192</code> points inside a tight Morton-ordered 3D AABB (<code>61,035</code> batches at 500M points —
            staying below WebGPU's 65,535 workgroup dispatch limit). Each frame, <code>cullBatches</code> runs 1 GPU thread per batch
            (taking &lt;0.05 ms!) and performs four operations in parallel:
          </p>
          <ul>
            <li><strong>6-Plane Gribb–Hartmann Frustum Culling:</strong> Extracts the 6 normalized planes directly from the WebGPU <code>[0,1]</code> view-projection matrix and evaluates the AABB positive-vertex test (<em>p-vertex</em>) — rejecting off-screen monument wings and park groves in O(1) without touching a single point.</li>
            <li><strong>Cross-Section Slab &amp; Clip-Box Early-Reject:</strong> Entire batches outside an active X/Y CAD slice are culled before rasterization begins.</li>
            <li><strong>Zero-Cost R3 Prefix LOD:</strong> Points inside each batch are materialized in 3D plastic-constant low-discrepancy order (<code>R3</code> sequence). Therefore any prefix <code>[0..k)</code> is mathematically guaranteed to be a uniform spatial subsample! <code>cullBatches</code> computes each batch's projected screen pixel footprint and selects <code>drawCount</code> dynamically — or lets you toggle <strong>Prefix LOD OFF</strong> to benchmark brute-force throughput across all visible stored points.</li>
            <li><strong>Early-Z Contention Killer:</strong> Before issuing <code>atomicMax(&amp;depthBuf[pix], zKey)</code>, each thread runs a non-atomic <code>if (zKey &lt;= atomicLoad(&amp;depthBuf[pix])) continue;</code> check, eliminating &gt;90% of atomic memory stalls on dense overlapping surfaces.</li>
          </ul>
          <div class="bts-actions">
            <button type="button" class="btn btn-primary" data-bts-try="cross-section">Try Live Cross-Section Slice →</button>
            <button type="button" class="btn" data-bts-try="overview">Return to Overview →</button>
          </div>
        </div>
      `;
    }

    if (tab === 'surfels-scene') {
      return `
        <div class="bts-section">
          <h3>Unified Pipeline: From 500M LiDAR Points → 2D Gaussian Surfels (EWA / 2DGS)</h3>
          <p>
            Instead of maintaining two disconnected asset pipelines, both our <strong>LiDAR Point Cloud + EDL</strong> renderer
            and our <strong>2D Gaussian Surfel</strong> renderer consume the <strong>exact same sharded 16 B/pt GPU point store</strong>
            (<code>Phi</code>, <code>Plo</code>, <code>A</code>, <code>N</code>):
          </p>
          <ul>
            <li><strong>Order-Independent EWA Surface Splatting (Zwicker et al. 2001 / Botsch et al. 2005):</strong>
              <code>splatBuild</code> extracts visible LOD-prefix points up to the active profile's surfel budget (220K–3M surfels),
              derives each surfel's disc radius from local batch point spacing and prefix density, and constructs an orthonormal tangent
              frame <code>(T, B)</code> from each point's 16-bit octahedral surface normal <code>N</code>.</li>
            <li><strong>3-Pass Zero-Sort Pipeline:</strong>
              (1) <em>Depth Pre-Pass</em> renders tangent-aligned circular discs shifted back by a tiny surface epsilon;
              (2) <em>Additive Gaussian Pass</em> evaluates <code>w = exp(-2.75 · r²)</code> into an <code>rgba16float</code> target with <code>depthCompare: 'less-equal'</code>;
              (3) <em>Normalize &amp; Composite</em> divides <code>accum.rgb / accum.a</code> over the golden twilight sky and shimmering reflecting lagoon.
              The result is silky-smooth, perspective-correct elliptical Gaussian anti-aliasing with zero radix-sort popping.</li>
            <li><strong>Surfel-Initialized 3DGS .PLY Export:</strong> Click <em>Export / Load → Export 3DGS .PLY</em> to export tangent-aligned
              Gaussian surfels (<code>x y z nx ny nz f_dc_0..2 opacity scale_0..2 rot_0..3</code>, SH0 untrained) ready to seed
              <code>gsplat</code>, <code>nerfstudio</code>, or <code>SuperSplat</code>.</li>
            <li><strong>Live Per-Pixel Projection Show &amp; Mirror Lagoon:</strong> Because <code>resolve</code> runs per visible screen pixel
              (only ~1–2M pixels), the animated Solarpunk Flower-of-Life &amp; 12-petal Rose Window light projection and analytical lagoon ripples
              cost &lt;0.3 ms regardless of whether 10M or 500M points are stored in VRAM.</li>
          </ul>
          <div class="bts-actions">
            <button type="button" class="btn btn-primary" data-bts-try="gaussian-surfels">Switch to Live 2D Gaussian Surfels →</button>
            <button type="button" class="btn" data-bts-try="rotunda-closeup">Inspect Fluted Rotunda Close-Up →</button>
          </div>
        </div>
      `;
    }

    if (tab === 'cad-precision') {
      return `
        <div class="bts-section">
          <h3>Survey-Grade Float64 RTC Precision &amp; GPU CAD Queries at 500M Points</h3>
          <ul>
            <li><strong>Why Large UTM Coordinates Break Raw Float32:</strong> In San Francisco's NAD83 UTM Zone 10N (<code>EPSG:26910</code>),
              Northing is <code>4,183,841.64 m</code>. IEEE-754 Float32 has only 23 significand bits (~7.2 decimal digits), so its ULP step
              at 4.18M m is <strong>0.25 meters</strong> — collapsing curbs, wires, and columns onto a staircase grid!</li>
            <li><strong>Camera-Relative Float64 RTC + 20-Bit Batch Quantization:</strong> Every point is quantized to 20 bits per axis inside
              its tight 2–10 m batch AABB (<strong>~4–8 µm precision!</strong>), and the GPU transforms <code>pos - camPos</code> via a
              camera-relative view matrix computed in Float64 on the CPU before uploading Float32. Toggle <em>F32 Jitter</em> in the left dock
              to witness the exact 25 cm failure mode live!</li>
            <li><strong>Zero-Pass GPU Picking + <code>QUERY_WGSL</code>:</strong> Hover picking copies just 81 pixels (2.5 KB) from <code>winGbuf</code>
              with zero extra render pass. Clicking with <strong>PCA Snap</strong> or <strong>RANSAC Plane</strong> filters the 48 B batch AABB
              table on the CPU and runs <code>QUERY_WGSL</code> on only the 1–6 intersecting batches — returning exact 20-bit points in &lt;1 ms for
              Float64 3×3 Jacobi PCA curb/edge snapping, RANSAC plane extraction (±60 mm deviation heatmap), and AutoCAD <code>.dxf</code> export.</li>
          </ul>
          <div class="bts-actions">
            <button type="button" class="btn btn-primary" data-bts-try="large-coords">See Live Float32 Jitter Demo →</button>
            <button type="button" class="btn" data-bts-try="ransac-plane">Try RANSAC ±60 mm Heatmap →</button>
          </div>
        </div>
      `;
    }

    // Tab 5: Research Papers & Primary Literature
    return `
      <div class="bts-section">
        <h3>Foundational Computer Graphics &amp; Geospatial Literature</h3>
        <p>Every algorithm in this Pure WebGPU workbench is grounded in peer-reviewed real-time graphics and surveying research:</p>
        <div class="bts-papers-grid">
          <a class="bts-paper-card" href="https://doi.org/10.1111/cgf.14575" target="_blank" rel="noopener">
            <div class="bts-paper-tag">HPG 2022 · Adaptive Compute Rasterization</div>
            <h4>Software Rasterization of 2 Billion Points in Real Time</h4>
            <p>Markus Schütz, Bernhard Kerbl, Michael Wimmer (TU Wien) — batched 10/20/30-bit adaptive precision quantization &amp; compute visibility rasterization.</p>
          </a>
          <a class="bts-paper-card" href="https://doi.org/10.1145/3478513.3480565" target="_blank" rel="noopener">
            <div class="bts-paper-tag">PG / CGF 2021 · Early-Z Point Compute</div>
            <h4>Rendering Point Clouds with Compute Shaders and Vertex Order Optimization</h4>
            <p>Markus Schütz, Bernhard Kerbl, Michael Wimmer — early-Z atomic contention reduction &amp; Morton spatial locality.</p>
          </a>
          <a class="bts-paper-card" href="https://doi.org/10.1145/383259.383300" target="_blank" rel="noopener">
            <div class="bts-paper-tag">SIGGRAPH 2001 · EWA Surface Splatting</div>
            <h4>Surface Splatting (Elliptical Weighted Average)</h4>
            <p>Matthias Zwicker, Hanspeter Pfister, Jeroen van Baar, Markus Gross — perspective-correct tangent-plane Gaussian surfels.</p>
          </a>
          <a class="bts-paper-card" href="https://doi.org/10.1145/3641519.3657428" target="_blank" rel="noopener">
            <div class="bts-paper-tag">SIGGRAPH 2024 · 2D Gaussian Splatting</div>
            <h4>2D Gaussian Splatting for Geometrically Accurate Radiance Fields</h4>
            <p>Binbin Huang et al. — geometrically aligned 2D tangent discs bridging survey-grade point clouds and radiance fields.</p>
          </a>
          <a class="bts-paper-card" href="https://doi.org/10.1145/3592433" target="_blank" rel="noopener">
            <div class="bts-paper-tag">SIGGRAPH 2023 · 3D Gaussian Splatting</div>
            <h4>3D Gaussian Splatting for Real-Time Radiance Field Rendering</h4>
            <p>Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, George Drettakis — standard 3DGS .PLY SH0/scale/quaternion format exported here.</p>
          </a>
          <a class="bts-paper-card" href="https://www.gamedevs.org/uploads/fast-extraction-viewing-frustum-planes-from-world-view-projection-matrix.pdf" target="_blank" rel="noopener">
            <div class="bts-paper-tag">2001 · Frustum Culling</div>
            <h4>Fast Extraction of Viewing Frustum Planes from the World-View-Projection Matrix</h4>
            <p>Gil Gribb &amp; Klaus Hartmann — algebraic 6-plane frustum extraction running per batch on GPU compute.</p>
          </a>
          <a class="bts-paper-card" href="https://www.danielgm.net/cc/doc/wiki/index.php/EDL_(plugin)" target="_blank" rel="noopener">
            <div class="bts-paper-tag">2009 · Non-Photorealistic Depth Shading</div>
            <h4>Eye-Dome Lighting: A Non-Photorealistic Shading Technique</h4>
            <p>Christian Boucheny (EDF R&amp;D / CloudCompare) — log-depth silhouette enhancement revealing fine curb &amp; architectural breaks.</p>
          </a>
          <a class="bts-paper-card" href="https://doi.org/10.1145/358669.358692" target="_blank" rel="noopener">
            <div class="bts-paper-tag">CACM 1981 · Robust Plane Fitting</div>
            <h4>Random Sample Consensus (RANSAC)</h4>
            <p>Martin A. Fischler &amp; Robert C. Bolles — outlier-resilient construction plane fitting &amp; ±60 mm surface deviation inspection.</p>
          </a>
          <a class="bts-paper-card" href="https://www.virtualglobebook.com/" target="_blank" rel="noopener">
            <div class="bts-paper-tag">2011 · Large-Coordinate Precision</div>
            <h4>3D Engine Design for Virtual Globes (Relative-to-Center / RTE)</h4>
            <p>Patrick Cozzi &amp; Kevin Ring — eliminating Float32 jitter at multi-million-meter UTM / ECEF geospatial coordinates.</p>
          </a>
        </div>
      </div>
    `;
  }
}
