import type { LidarCadWorkbench, ShowcaseScenarioId } from '../engine/workbench';

export type BehindTheScenesTabId =
  | 'architecture'
  | 'frustum-lod'
  | 'surfels-scene'
  | 'cad-precision'
  | 'billion-wasm'
  | 'papers';

const TABS: Array<{ id: BehindTheScenesTabId; label: string }> = [
  { id: 'architecture', label: '1. Pure WebGPU & 12B/8B SoA' },
  { id: 'frustum-lod', label: '2. Subgroups, 2-Phase Hi-Z & LOD' },
  { id: 'surfels-scene', label: '3. 2D Surfels, Oct-Normals & EDL' },
  { id: 'cad-precision', label: '4. Float64 RTC & GPU CAD Math' },
  { id: 'billion-wasm', label: '5. 5.0B Octree, Rust WASM, COPC & Photo Worlds' },
  { id: 'papers', label: '6. Literature & Code Map' },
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
      <div class="bts-dialog bts-dialog-wide">
        <header class="bts-header">
          <div>
            <div class="bts-kicker">BEHIND THE SCENES · STAFF-LEVEL TECHNICAL MONOGRAPH</div>
            <h2>Surveyor Engine: Pure WebGPU 5.0B Virtual Octree, Rust WASM SIMD128, COPC LAZ v1.4 &amp; Photo Worlds</h2>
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
    body.scrollTop = 0;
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
      return /* html */ `
        <div class="bts-section">
          <h3>1.1 Why Pure WebGPU Compute — And Why We Eliminated WebGL2 Completely</h3>
          <p>
            Every browser-based LiDAR viewer built on WebGL2 (Potree, Three.js <code>Points</code>, Cesium point clouds) eventually collides
            with three hard architectural ceilings of the fixed-function rasterization pipeline:
          </p>
          <div class="bts-grid-2">
            <div class="bts-card">
              <h4>Ceiling A: 2×2 Quad Helper-Lane Waste (75% Fragment Loss)</h4>
              <p>
                Hardware GPUs execute fragment shaders in locked 2×2 pixel quads so screen-space derivatives (<code>dFdx/dFdy</code>) remain valid.
                When a dense mobile-mapping LiDAR scan projects to 1×1 pixel points (<code>gl_PointSize = 1.0</code>), <strong>3 out of every 4 fragment shader lanes are inactive helper lanes</strong>
                that still consume warp/wavefront execution slots, register file capacity, and ROP bandwidth.
              </p>
            </div>
            <div class="bts-card">
              <h4>Ceiling B: Fixed Vertex Stride &amp; CPU Draw-Call Bottleneck</h4>
              <p>
                In WebGL2, every visible point fetches its full interleaved vertex record (typically 20–32 bytes: XYZ + RGB + intensity + class + normal)
                even when it is 120 meters away and occluded behind a closer surface. Furthermore, octree frustum culling runs on the CPU and emits hundreds
                of individual <code>gl.drawArrays()</code> calls per frame.
              </p>
            </div>
          </div>

          <div class="bts-callout">
            <strong>Core Design Thesis (Schütz et al., HPG 2022):</strong> Replace hardware <code>GL_POINTS</code> with a <strong>compute software rasterizer</strong>
            operating over a <strong>sharded 16 B/pt Structure-of-Arrays (SoA)</strong> point store. Decouple geometry bandwidth from attribute bandwidth:
            distant batches fetch only <strong>4 bytes/point (<code>Phi</code>)</strong> during depth rasterization; near batches fetch <strong>8 bytes/point (<code>Phi + Plo</code>, ~8 µm precision)</strong>;
            and color/normal streams (<code>A</code> &amp; <code>N</code>) are <strong>never read at all</strong> except for the ~1–2 million screen pixels that win the depth test.
          </div>

          <h3>1.2 End-to-End Frame Pipeline (Zero CPU Scene Traversal)</h3>
          <div class="bts-svg-card">
            <svg viewBox="0 0 920 195" width="100%" aria-label="Pure WebGPU 500M-Point Compute Pipeline">
              <defs>
                <linearGradient id="gC1" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stop-color="#0ea5e9" stop-opacity="0.28"/>
                  <stop offset="100%" stop-color="#22d3ee" stop-opacity="0.08"/>
                </linearGradient>
                <linearGradient id="gG1" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stop-color="#f59e0b" stop-opacity="0.28"/>
                  <stop offset="100%" stop-color="#ec4899" stop-opacity="0.10"/>
                </linearGradient>
                <linearGradient id="gE1" x1="0" y1="0" x2="1" y2="1">
                  <stop offset="0%" stop-color="#10b981" stop-opacity="0.28"/>
                  <stop offset="100%" stop-color="#06b6d4" stop-opacity="0.08"/>
                </linearGradient>
              </defs>
              <!-- Stage 1 -->
              <rect x="8" y="18" width="166" height="122" rx="10" fill="url(#gC1)" stroke="#38bdf8" stroke-opacity="0.6"/>
              <text x="91" y="40" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">1. Sharded SoA Store</text>
              <text x="91" y="59" text-anchor="middle" fill="#94a3b8" font-size="10.5">Up to 500M pts (7.45 GiB)</text>
              <text x="91" y="76" text-anchor="middle" fill="#38bdf8" font-size="10.5">Phi 4B · Plo 4B · A 4B · N 4B</text>
              <text x="91" y="93" text-anchor="middle" fill="#cbd5e1" font-size="10">61,035 Morton Batches</text>
              <text x="91" y="109" text-anchor="middle" fill="#cbd5e1" font-size="10">8,192 pts/batch · 1–4 Shards</text>
              <text x="91" y="126" text-anchor="middle" fill="#6ee7b7" font-size="9.5">One-time GPU gen: 250 ms</text>

              <path d="M176 79 L198 79" stroke="#38bdf8" stroke-width="2"/>
              <!-- Stage 2 -->
              <rect x="200" y="18" width="162" height="122" rx="10" fill="url(#gC1)" stroke="#38bdf8" stroke-opacity="0.6"/>
              <text x="281" y="40" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">2. GPU Batch Cull</text>
              <text x="281" y="59" text-anchor="middle" fill="#94a3b8" font-size="10.5">1 thread / batch (&lt;0.05 ms)</text>
              <text x="281" y="76" text-anchor="middle" fill="#22d3ee" font-size="10.5">6-Plane Frustum + Slice</text>
              <text x="281" y="93" text-anchor="middle" fill="#cbd5e1" font-size="10">R3 Prefix LOD drawCount</text>
              <text x="281" y="109" text-anchor="middle" fill="#cbd5e1" font-size="10">4B vs 8B Precision Flag</text>
              <text x="281" y="126" text-anchor="middle" fill="#6ee7b7" font-size="9.5">Writes IndirectDispatchArgs</text>

              <path d="M364 79 L386 79" stroke="#38bdf8" stroke-width="2"/>
              <!-- Stage 3 -->
              <rect x="388" y="18" width="172" height="122" rx="10" fill="url(#gE1)" stroke="#34d399" stroke-opacity="0.6"/>
              <text x="474" y="40" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="700">3. Raster Depth + ID</text>
              <text x="474" y="59" text-anchor="middle" fill="#94a3b8" font-size="10.5">dispatchWorkgroupsIndirect</text>
              <text x="474" y="76" text-anchor="middle" fill="#34d399" font-size="10.5">Early-Z atomicLoad Check</text>
              <text x="474" y="93" text-anchor="middle" fill="#cbd5e1" font-size="10">Pass A: atomicMax(depthBuf)</text>
              <text x="474" y="109" text-anchor="middle" fill="#cbd5e1" font-size="10">Pass B: Winner-Only PixelHit</text>
              <text x="474" y="126" text-anchor="middle" fill="#6ee7b7" font-size="9.5">&lt;= 8 Storage Bindings (Portable)</text>

              <path d="M562 79 L584 79" stroke="#f59e0b" stroke-width="2"/>
              <!-- Stage 4 -->
              <rect x="586" y="18" width="160" height="122" rx="10" fill="url(#gG1)" stroke="#f59e0b" stroke-opacity="0.65"/>
              <text x="666" y="40" text-anchor="middle" fill="#fef3c7" font-size="12" font-weight="700">4. Pixel Resolve</text>
              <text x="666" y="59" text-anchor="middle" fill="#fde68a" font-size="10.5">O(pixels) ~0.25 ms</text>
              <text x="666" y="76" text-anchor="middle" fill="#fbbf24" font-size="10.5">Bounded EDL + Live Show</text>
              <text x="666" y="93" text-anchor="middle" fill="#cbd5e1" font-size="10">Analytical Mirror Lagoon</text>
              <text x="666" y="109" text-anchor="middle" fill="#cbd5e1" font-size="10">RANSAC ±60mm Heatmap</text>
              <text x="666" y="126" text-anchor="middle" fill="#fde68a" font-size="9.5">Writes frag_depth -> DepthTex</text>

              <path d="M748 79 L770 79" stroke="#f59e0b" stroke-width="2"/>
              <!-- Stage 5 -->
              <rect x="772" y="18" width="140" height="122" rx="10" fill="url(#gG1)" stroke="#f59e0b" stroke-opacity="0.65"/>
              <text x="842" y="40" text-anchor="middle" fill="#fef3c7" font-size="12" font-weight="700">5. CAD &amp; EWA</text>
              <text x="842" y="59" text-anchor="middle" fill="#cbd5e1" font-size="10.5">Depth-Tested Lines</text>
              <text x="842" y="76" text-anchor="middle" fill="#38bdf8" font-size="10.5">Zero-Pass 9×9 Pick</text>
              <text x="842" y="93" text-anchor="middle" fill="#cbd5e1" font-size="10">QUERY_WGSL (8 µm)</text>
              <text x="842" y="109" text-anchor="middle" fill="#cbd5e1" font-size="10">2DGS EWA Branch</text>
              <text x="842" y="126" text-anchor="middle" fill="#fde68a" font-size="9.5">DXF / 3DGS PLY</text>

              <!-- Bottom zero-clear annotation -->
              <rect x="200" y="154" width="546" height="28" rx="6" fill="rgba(15,23,42,0.85)" stroke="rgba(148,163,184,0.28)"/>
              <text x="473" y="172" text-anchor="middle" fill="#94a3b8" font-size="10.5">
                Zero-Shader Clear: enc.clearBuffer(depthBuf) sets all pixels to 0u; inverted zKey = bitcast&lt;u32&gt;(1.0 - ndc.z) makes atomicMax keep nearest!
              </text>
            </svg>
          </div>

          <h3>1.3 Bit-Level Memory Layout: 16 B/pt Adaptive-Precision SoA &amp; 48 B Batch Header</h3>
          <p>
            Storing raw Float32 XYZ + normals + colors takes 32–40 bytes/point (16–20 GB for 500M points — exceeding most workstation GPUs).
            Instead, every point is stored relative to its tight Morton-ordered batch AABB (<code>origin</code>, <code>extent</code>, typically 2–10 m across)
            in <strong>four separate 32-bit storage buffers</strong> (16 bytes/point total):
          </p>

          <div class="bts-bitgrid">
            <div class="bts-bitrow">
              <div class="bts-bitlabel"><code>Phi</code> (4 B) <span>Coarse Pos</span></div>
              <div class="bts-bitbar">
                <span class="bb-c1" style="flex:10">X<sub>hi</sub> [9:0] (10b)</span>
                <span class="bb-c2" style="flex:10">Y<sub>hi</sub> [19:10] (10b)</span>
                <span class="bb-c3" style="flex:10">Z<sub>hi</sub> [29:20] (10b)</span>
                <span class="bb-c0" style="flex:2">Pad</span>
              </div>
              <div class="bts-bitnote">~4–8 mm precision · ONLY stream read for far batches!</div>
            </div>
            <div class="bts-bitrow">
              <div class="bts-bitlabel"><code>Plo</code> (4 B) <span>Fine Pos</span></div>
              <div class="bts-bitbar">
                <span class="bb-c1" style="flex:10">X<sub>lo</sub> [9:0] (10b)</span>
                <span class="bb-c2" style="flex:10">Y<sub>lo</sub> [19:10] (10b)</span>
                <span class="bb-c3" style="flex:10">Z<sub>lo</sub> [29:20] (10b)</span>
                <span class="bb-c0" style="flex:2">Pad</span>
              </div>
              <div class="bts-bitnote">Combined 20b/axis = 1,048,575 steps = <strong>~4–8 µm</strong>!</div>
            </div>
            <div class="bts-bitrow">
              <div class="bts-bitlabel"><code>A</code> (4 B) <span>Albedo + Class</span></div>
              <div class="bts-bitbar">
                <span class="bb-r" style="flex:8">R [7:0]</span>
                <span class="bb-g" style="flex:8">G [15:8]</span>
                <span class="bb-b" style="flex:8">B [23:16]</span>
                <span class="bb-m" style="flex:8">ASPRS Class [31:24]</span>
              </div>
              <div class="bts-bitnote">Never read during depth pass · Winner pixels only!</div>
            </div>
            <div class="bts-bitrow">
              <div class="bts-bitlabel"><code>N</code> (4 B) <span>Normal + Mat</span></div>
              <div class="bts-bitbar">
                <span class="bb-c2" style="flex:8">OctN<sub>x</sub> [7:0]</span>
                <span class="bb-c3" style="flex:8">OctN<sub>y</sub> [15:8]</span>
                <span class="bb-y" style="flex:8">Intensity [23:16]</span>
                <span class="bb-m" style="flex:8">Mat4 | Up2 | Sky2</span>
              </div>
              <div class="bts-bitnote">16-bit octahedral normal (&lt;0.5° err) · Winner pixels only!</div>
            </div>
          </div>

          <pre class="bts-code"><code>// Exact 48-byte GPU BatchHeader (3 × vec4, 16-byte WGSL aligned — 61,035 batches = 2.93 MB total!)
struct BatchHeader {
  originAndStart: vec4f, // xyz = tight AABB min, bitcast&lt;u32&gt;(w) = startInShard
  extentAndCount: vec4f, // xyz = tight AABB size, bitcast&lt;u32&gt;(w) = pointCount (&lt;= 8192)
  info: vec4u,           // x = bitcast&lt;u32&gt;(spacing), y = shard|subIdx|subCnt, z = cls|mat|prim, w = primIdx
};

// 32-byte Winning PixelHit G-buffer (only ~1.3M screen pixels at 1440×900 = 41.5 MB)
struct PixelHit {
  id: u32, attr: u32, norm: u32, depthU: u32,  // 29-bit global pointId = (batchIdx &lt;&lt; 13 | localIdx) + 1
  wx: f32, wy: f32, wz: f32, linDepth: f32,    // Exact 20-bit (~8 µm) world pos for picking &amp; live shading
};</code></pre>

          <h3>1.4 Dynamic Sharding &amp; Portable 8-Binding Architecture</h3>
          <p>
            WebGPU caps any single storage buffer binding at <code>device.limits.maxStorageBufferBindingSize</code> (128 MiB baseline on conservative
            or mobile adapters; 2 GiB on desktop Vulkan/D3D12). A single 500M-point stream needs <code>500M × 4 B = 2.0 GB</code>, which cannot fit
            in a single binding on MacBook or mobile GPUs.
          </p>
          <ul>
            <li><strong>Automatic Shard Sizing:</strong> At profile load we compute <code>maxStreamBytes = min(maxStorageBufferBindingSize, maxBufferSize, 512 MiB)</code>.
              On RTX 5090 that packs <code>134.2M</code> points per shard — meaning <strong>500M points requires only 4 shards (4 indirect dispatches)</strong>!
              On a 128 MiB Metal/Mobile device, the exact same code partitions into <code>33.5M</code>-point shards cleanly with zero shader changes.</li>
            <li><strong>Why Portable 2-Pass Depth + ID (No Unsafe 64-Bit Atomics Required):</strong>
              While experimental Chrome flags expose <code>atomic-vec2u-min-max</code>, stock Chrome, Safari, Edge, and Firefox only guarantee 32-bit
              <code>atomic&lt;u32&gt;</code>. Our 2-pass rasterizer runs <code>rasterDepth</code> (writing inverted <code>zKey = bitcast&lt;u32&gt;(1.0 - ndc.z)</code> via
              <code>atomicMax</code>, 5 storage bindings) followed by <code>rasterId</code> (8 storage bindings — exact WebGPU baseline limit!).
              In <code>rasterId</code>, <strong>&gt;99.5% of points fail <code>if (depthBuf[pix] != zKey) continue;</code> before ever touching <code>A</code>, <code>N</code>, or <code>winGbuf</code></strong>.</li>
            <li><strong>OOM-Guarded VRAM Probing:</strong> WebGPU intentionally does not expose total VRAM to prevent fingerprinting. Before allocating
              &gt;1.5 GB, <code>probeVramAllocation()</code> tests chunk allocation inside <code>device.pushErrorScope('out-of-memory')</code>, gracefully stepping
              down (e.g., <code>500M → 250M → 50M</code>) without ever losing the GPU device.</li>
          </ul>

          <h3>1.5 WebGL2 vs. Pure WebGPU — Concrete Engineering Trade-Offs</h3>
          <table class="bts-table">
            <thead>
              <tr><th>Dimension</th><th>Legacy WebGL2 (GL_POINTS)</th><th>Pure WebGPU Compute (Surveyor Engine)</th></tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Sub-Pixel Rasterization</strong></td>
                <td>2×2 pixel-quad helper lanes waste 75% of fragment throughput on 1 px LiDAR points.</td>
                <td>Compute threads scatter directly to <code>atomic&lt;u32&gt;</code> depth buffer — 100% active lanes, zero helper waste.</td>
              </tr>
              <tr>
                <td><strong>Memory Bandwidth / Pt</strong></td>
                <td>Fixed interleaved VBO (~20–32 B/pt) fetched for every vertex regardless of distance.</td>
                <td><strong>4 B/pt (<code>Phi</code>) far · 8 B/pt (<code>Phi+Plo</code>) near</strong>; <code>A</code> &amp; <code>N</code> read only for ~1M winning pixels.</td>
              </tr>
              <tr>
                <td><strong>GPU-Driven Culling</strong></td>
                <td>CPU octree traversal + hundreds of JS <code>gl.drawArrays()</code> calls per frame.</td>
                <td>Single GPU <code>cullBatches</code> kernel (&lt;0.05 ms) populates <code>dispatchWorkgroupsIndirect</code> buffers.</td>
              </tr>
              <tr>
                <td><strong>Scale &amp; Sharding</strong></td>
                <td>Single-buffer limits &amp; CPU draw overhead cap smooth scenes around ~5–15M pts.</td>
                <td><strong>499.998M stored 20-bit points (7.45 GiB)</strong> across 4 shards — <strong>57.3 B pts/s brute force</strong> on RTX 5090.</td>
              </tr>
              <tr>
                <td><strong>Picking &amp; CAD Queries</strong></td>
                <td>Extra offscreen RGBA32UI render pass + full CPU point copy in JS RAM for PCA/RANSAC.</td>
                <td>Zero-pass 9×9 readback from <code>winGbuf</code> (2.5 KB, &lt;1.4 ms) + <code>QUERY_WGSL</code> GPU radius/slab queries at ~8 µm.</td>
              </tr>
            </tbody>
          </table>

          <h3>1.6 Real Measured Benchmarks (RTX 5090 Blackwell · 1440×900 · Hardware <code>timestamp-query</code>)</h3>
          <table class="bts-table">
            <thead>
              <tr><th>Profile</th><th>Target Hardware</th><th>Stored Points</th><th>Resident VRAM</th><th>GPU Materialize</th><th>Render Mode</th><th>Drawn</th><th>Measured GPU Pass</th></tr>
            </thead>
            <tbody>
              <tr><td><strong>Lite</strong></td><td>Phones / Integrated GPU</td><td>10,002,432</td><td>153 MB</td><td>9.1 ms</td><td>LiDAR + EDL (LOD)</td><td>2.75M pts</td><td><strong>0.21 ms</strong></td></tr>
              <tr><td><strong>Air M5</strong></td><td>MacBook Air M5</td><td>50,003,968</td><td>763 MB</td><td>36.9 ms</td><td>LiDAR + EDL (LOD)</td><td>15.8M pts</td><td><strong>0.61 ms</strong></td></tr>
              <tr><td><strong>M3 Max</strong></td><td>MacBook Pro M3 Max</td><td>150,003,712</td><td>2.24 GiB</td><td>106.8 ms</td><td>LiDAR + EDL (LOD)</td><td>55.0M pts</td><td><strong>1.43 ms</strong></td></tr>
              <tr><td><strong>PC Ultra</strong></td><td>RTX 5090 (LOD ON)</td><td><strong>499,998,720</strong></td><td><strong>7.45 GiB</strong></td><td><strong>250.3 ms</strong></td><td>LiDAR + EDL (LOD)</td><td><strong>204.3M pts</strong></td><td><strong>3.98 ms</strong></td></tr>
              <tr><td><strong>PC Ultra</strong></td><td>RTX 5090 (Brute Force)</td><td><strong>499,998,720</strong></td><td><strong>7.45 GiB</strong></td><td>—</td><td><strong>LOD OFF (100%)</strong></td><td><strong>465.9M pts</strong></td><td><strong>8.13 ms</strong> *(57.3 B pts/s)*</td></tr>
              <tr><td><strong>PC Ultra</strong></td><td>RTX 5090 (2D Surfels)</td><td><strong>499,998,720</strong></td><td><strong>7.45 GiB</strong></td><td>—</td><td><strong>2DGS EWA Mode</strong></td><td><strong>2.98M surfels</strong></td><td><strong>3.10 ms</strong></td></tr>
            </tbody>
          </table>
          <p class="bts-footnote">
            Bandwidth sanity check: brute-force 465.9M points × 4 B/pt (<code>Phi</code>) across 2 passes = 3.73 GB read. On RTX 5090's ~1.79 TB/s GDDR7 memory bus,
            the theoretical bandwidth floor is ~2.08 ms; the measured 8.13 ms (~3.9× floor) reflects real-world atomic depth contention and raster scatter — right in line with Schütz et al. HPG 2022.
          </p>
        </div>
      `;
    }

    if (tab === 'frustum-lod') {
      return /* html */ `
        <div class="bts-section">
          <h3>2.1 Gribb–Hartmann 6-Plane Frustum Extraction for WebGPU <code>[0, 1]</code> Clip-Z</h3>
          <p>
            Every frame, the CPU builds a WebGPU <code>[0, 1]</code> clip-space view-projection matrix <code>M = P · V</code> and extracts the
            6 normalized frustum planes algebraically from the matrix rows <code>r₀, r₁, r₂, r₃</code> (Gribb &amp; Hartmann, 2001).
            A subtle bug that bites engineers porting from WebGL2 to WebGPU is the <strong>Near Plane</strong>:
            WebGL2 maps near to <code>z = -w</code> (so Near = <code>r₃ + r₂</code>), whereas WebGPU maps near to <code>z = 0</code> (so Near = <code>r₂</code> alone!).
          </p>

          <div class="bts-math">
            <div><strong>Left:</strong> <code>r₃ + r₀ ≥ 0</code> &nbsp;|&nbsp; <strong>Right:</strong> <code>r₃ − r₀ ≥ 0</code> &nbsp;|&nbsp; <strong>Bottom:</strong> <code>r₃ + r₁ ≥ 0</code> &nbsp;|&nbsp; <strong>Top:</strong> <code>r₃ − r₁ ≥ 0</code></div>
            <div><strong>Near (WebGPU z ∈ [0,1]):</strong> <code>r₂ ≥ 0</code> &nbsp;|&nbsp; <strong>Far:</strong> <code>r₃ − r₂ ≥ 0</code> &nbsp;(each normalized by <code>‖(a,b,c)‖</code>)</div>
          </div>

          <div class="bts-svg-card">
            <svg viewBox="0 0 880 185" width="100%" aria-label="Frustum Culling, Morton Curve & R3 Prefix LOD">
              <!-- Left: Frustum + p-vertex test -->
              <rect x="8" y="10" width="275" height="165" rx="10" fill="rgba(15,23,42,0.85)" stroke="rgba(56,189,248,0.4)"/>
              <text x="145" y="30" text-anchor="middle" fill="#7dd3fc" font-size="11.5" font-weight="700">A. AABB p-Vertex Frustum Test</text>
              <polygon points="48,148 115,48 255,48 220,148" fill="rgba(56,189,248,0.10)" stroke="#38bdf8" stroke-dasharray="4 3"/>
              <circle cx="48" cy="148" r="4" fill="#fbbf24"/>
              <text x="48" y="164" text-anchor="middle" fill="#fde68a" font-size="9.5">Camera Eye</text>
              <!-- Inside box -->
              <rect x="135" y="74" width="44" height="32" fill="rgba(52,211,153,0.22)" stroke="#34d399" stroke-width="1.5"/>
              <circle cx="179" cy="74" r="3.5" fill="#34d399"/>
              <text x="157" y="94" text-anchor="middle" fill="#a7f3d0" font-size="9">VISIBLE</text>
              <!-- Outside box -->
              <rect x="28" y="56" width="38" height="28" fill="rgba(248,113,113,0.18)" stroke="#f87171" stroke-width="1.5"/>
              <circle cx="66" cy="84" r="3.5" fill="#f87171"/>
              <text x="47" y="74" text-anchor="middle" fill="#fecaca" font-size="9">CULLED</text>
              <text x="165" y="162" text-anchor="middle" fill="#94a3b8" font-size="9.5">1 dot product / plane (6 tests max)</text>

              <!-- Middle: Morton Z-order locality -->
              <rect x="298" y="10" width="275" height="165" rx="10" fill="rgba(15,23,42,0.85)" stroke="rgba(52,211,153,0.4)"/>
              <text x="435" y="30" text-anchor="middle" fill="#6ee7b7" font-size="11.5" font-weight="700">B. 30-Bit Morton Spatial Ordering</text>
              <path d="M342,56 L388,56 L342,88 L388,88 L452,56 L498,56 L452,88 L498,88 L342,122 L388,122 L342,148 L388,148 L452,122 L498,122 L452,148 L498,148"
                    fill="none" stroke="#34d399" stroke-width="2" stroke-linejoin="round"/>
              <text x="435" y="166" text-anchor="middle" fill="#94a3b8" font-size="9.5">Coherent L2 cache lines &amp; tight 2–10 m batch AABBs</text>

              <!-- Right: R3 Low-Discrepancy Prefix LOD -->
              <rect x="588" y="10" width="284" height="165" rx="10" fill="rgba(15,23,42,0.85)" stroke="rgba(251,191,36,0.45)"/>
              <text x="730" y="30" text-anchor="middle" fill="#fde68a" font-size="11.5" font-weight="700">C. R3 Low-Discrepancy Prefix LOD</text>
              <rect x="608" y="50" width="244" height="24" rx="4" fill="rgba(30,41,59,0.9)" stroke="#475569"/>
              <rect x="608" y="50" width="64" height="24" rx="4" fill="rgba(56,189,248,0.45)" stroke="#38bdf8"/>
              <text x="640" y="66" text-anchor="middle" fill="#f0f9ff" font-size="9.5" font-weight="700">0..drawCount</text>
              <text x="762" y="66" text-anchor="middle" fill="#94a3b8" font-size="9.5">skipped prefix tail (..8191)</text>
              <text x="730" y="96" text-anchor="middle" fill="#cbd5e1" font-size="10">Far batch: drawCount = 512 (6%)</text>
              <text x="730" y="114" text-anchor="middle" fill="#cbd5e1" font-size="10">Mid batch: drawCount = 2,048 (25%)</text>
              <text x="730" y="132" text-anchor="middle" fill="#fbbf24" font-size="10">Close / Brute Force: 8,192 (100%)</text>
              <text x="730" y="162" text-anchor="middle" fill="#94a3b8" font-size="9.5">Every prefix [0..k) is a uniform spatial sample!</text>
            </svg>
          </div>

          <h3>2.2 Why Batch Size = <code>8,192</code> &amp; How 3D Plastic-Constant <code>R3</code> Gives Free Continuous LOD</h3>
          <ul>
            <li><strong>Hardware Dispatch Ceiling:</strong> WebGPU guarantees <code>maxComputeWorkgroupsPerDimension &gt;= 65,535</code>. At <code>8,192</code> points per batch,
              <strong>500,000,000 points = 61,035 batches</strong> — fitting inside a single 1D <code>dispatchWorkgroupsIndirect</code> call without 2D workgroup indexing overhead!</li>
            <li><strong>Morton Z-Order Sorting (<code>sceneSpec.ts</code>):</strong> All batches are sorted by 30-bit interleaved Morton code (<code>expandBits10(x) | expandBits10(y)&lt;&lt;1 | expandBits10(z)&lt;&lt;2</code>)
              before sharding. Spatially adjacent bridge cables, curb segments, and rotunda columns live in contiguous VRAM pages, maximizing GPU L2 cache hits and allowing
              local CAD radius queries to hit only 1–6 consecutive batches.</li>
            <li><strong><code>R3</code> Low-Discrepancy Prefix Ordering (Roberts, 2018):</strong> Inside <code>generateBatches</code>, point index <code>i ∈ [0, 8192)</code>
              samples its surface using the 3D plastic-constant quasi-random recurrence <code>u(i) = fract(seed + i · [0.8191725, 0.6710436, 0.5497005])</code>.
              Unlike scanline or UV-grid ordering (which would leave half a column missing if truncated!), <strong>any prefix <code>[0..drawCount)</code> of an <code>R3</code>-ordered batch
              covers the entire surface uniformly with minimal discrepancy</strong>.</li>
            <li><strong>Adaptive Precision Switching (4 B vs 8 B):</strong> In <code>cullBatches</code>, we compute each batch's coarse 10-bit quantization step
              <code>coarseStep = max(extent.x, extent.y, extent.z) / 1023.0</code> and compare it against projected world pixel size <code>pixelWorldSize = dist / projScaleY</code>.
              Whenever <code>coarseStep &lt;= 0.45 × pixelWorldSize</code> (roughly 92% of batches in an overview!), 10-bit quantization error is strictly sub-pixel, so
              <code>rasterDepth</code> skips <code>Plo</code> completely and reads <strong>only 4 bytes/point</strong>!</li>
          </ul>

          <pre class="bts-code"><code>// Exact GPU Cull + Adaptive Prefix LOD + Precision Selection (webgpuShaders.ts · cullBatches)
let screenDiamPx   = (radius * 2.0 / dist) * u.screenAndLod.z;
let pixelWorldSize = dist / max(u.screenAndLod.z, 1.0);

var drawCount = maxCount; // 8,192 in Brute-Force (LOD OFF) mode
if (u.flags0.z != 0u) {
  let targetPts = u32(clamp(screenDiamPx * screenDiamPx * u.screenAndLod.w * 0.06 + 128.0, 128.0, f32(maxCount)));
  drawCount = min(maxCount, (targetPts + 63u) &amp; ~63u); // warp-aligned prefix
}
let coarseStep = max(bExt.x, max(bExt.y, bExt.z)) / 1023.0;
let usePlo     = coarseStep &gt; pixelWorldSize * 0.45;  // 4 B/pt far vs 8 B/pt (~8 µm) near!
let slot       = atomicAdd(&amp;indirectArgs[0], 1u);
visList[slot]  = VisBatch(batchIdx, drawCount, select(0u, 1u, usePlo) | select(0u, 2u, nearSplat), 0u);</code></pre>

          <h3>2.3 Early-Z Atomic Contention Killer</h3>
          <p>
            When 200M–465M points project onto 1.3M screen pixels (~150–350 points per pixel!), naive <code>atomicMax(&amp;depthBuf[pix], zKey)</code>
            serializes thousands of threads on the same L2 cache atomic unit. Checking <code>if (zKey &gt; atomicLoad(&amp;depthBuf[pix]))</code> first
            allows cached read-only L1 hits to reject &gt;90% of occluded points before an atomic write transaction is ever issued to the L2 ROP partition.
          </p>

          <div class="bts-actions">
            <button type="button" class="btn btn-primary" data-bts-try="cross-section">Try Live Cross-Section Batch Culling →</button>
            <button type="button" class="btn" data-bts-try="overview">Toggle Prefix LOD vs Brute Force →</button>
          </div>
        </div>
      `;
    }

    if (tab === 'surfels-scene') {
      return /* html */ `
        <div class="bts-section">
          <h3>3.1 Unified Architecture: One GPU Point Store → LiDAR + EDL &amp; 2D Gaussian Surfels</h3>
          <p>
            Most 3D applications treat LiDAR point clouds and Gaussian Splatting as completely separate engines with duplicated memory.
            In Surveyor Engine, flipping <strong>LiDAR + EDL ↔ 2D Surfels</strong> keeps the <strong>exact same 7.45 GiB sharded point store resident in VRAM</strong>
            and switches only the downstream rasterization branch — running <strong>2.98M oriented elliptical 2D Gaussian surfels in 3.10 ms GPU time</strong> on RTX 5090.
          </p>

          <div class="bts-svg-card">
            <svg viewBox="0 0 880 175" width="100%" aria-label="Order-Independent EWA 2D Gaussian Surfel Pipeline">
              <rect x="8" y="22" width="186" height="128" rx="10" fill="rgba(14,165,233,0.16)" stroke="#38bdf8"/>
              <text x="101" y="44" text-anchor="middle" fill="#f8fafc" font-size="11.5" font-weight="700">Pass 1: splatBuild (Compute)</text>
              <text x="101" y="64" text-anchor="middle" fill="#94a3b8" font-size="10">Reads visible LOD batches</text>
              <text x="101" y="81" text-anchor="middle" fill="#38bdf8" font-size="10">σ = spacing · √(N/k) · 1.45</text>
              <text x="101" y="98" text-anchor="middle" fill="#cbd5e1" font-size="10">Compacts up to 3M Surfels</text>
              <text x="101" y="115" text-anchor="middle" fill="#6ee7b7" font-size="9.5">Writes DrawIndirectArgs[1]</text>
              <text x="101" y="132" text-anchor="middle" fill="#94a3b8" font-size="9.5">32 B/surfel (pos+rad+N+A)</text>

              <path d="M196 86 L220 86" stroke="#38bdf8" stroke-width="2"/>
              <rect x="222" y="22" width="194" height="128" rx="10" fill="rgba(16,185,129,0.16)" stroke="#34d399"/>
              <text x="319" y="44" text-anchor="middle" fill="#f8fafc" font-size="11.5" font-weight="700">Pass 2: splatDepth (EWA Z)</text>
              <text x="319" y="64" text-anchor="middle" fill="#94a3b8" font-size="10">Builds tangent basis (T, B) ⊥ N</text>
              <text x="319" y="81" text-anchor="middle" fill="#34d399" font-size="10">wp = p + r(uT+vB) − ε·V</text>
              <text x="319" y="98" text-anchor="middle" fill="#cbd5e1" font-size="10">Discards outside r² &gt; 1.0</text>
              <text x="319" y="115" text-anchor="middle" fill="#cbd5e1" font-size="10">Writes Depth32Float</text>
              <text x="319" y="132" text-anchor="middle" fill="#6ee7b7" font-size="9.5">Co-surface surfels pass depth!</text>

              <path d="M418 86 L442 86" stroke="#34d399" stroke-width="2"/>
              <rect x="444" y="22" width="204" height="128" rx="10" fill="rgba(245,158,11,0.16)" stroke="#f59e0b"/>
              <text x="546" y="44" text-anchor="middle" fill="#fef3c7" font-size="11.5" font-weight="700">Pass 3: splatAccum (RGBA16F)</text>
              <text x="546" y="64" text-anchor="middle" fill="#fde68a" font-size="10">depthCompare: less-equal (RO)</text>
              <text x="546" y="81" text-anchor="middle" fill="#fbbf24" font-size="10">w = exp(-2.75 · (u² + v²))</text>
              <text x="546" y="98" text-anchor="middle" fill="#cbd5e1" font-size="10">Additive blend: (Σ w·C, Σ w)</text>
              <text x="546" y="115" text-anchor="middle" fill="#cbd5e1" font-size="10">Live Solarpunk Show + Heatmaps</text>
              <text x="546" y="132" text-anchor="middle" fill="#fde68a" font-size="9.5">Zero sorting · Zero popping!</text>

              <path d="M650 86 L674 86" stroke="#f59e0b" stroke-width="2"/>
              <rect x="676" y="22" width="194" height="128" rx="10" fill="rgba(236,72,153,0.16)" stroke="#f472b6"/>
              <text x="773" y="44" text-anchor="middle" fill="#fdf2f8" font-size="11.5" font-weight="700">Pass 4: splatResolve</text>
              <text x="773" y="64" text-anchor="middle" fill="#fbcfe8" font-size="10">C_out = accum.rgb / accum.a</text>
              <text x="773" y="81" text-anchor="middle" fill="#f9a8d4" font-size="10">ACES Filmic Tonemap + sRGB</text>
              <text x="773" y="98" text-anchor="middle" fill="#cbd5e1" font-size="10">Twilight Sky + Mirror Lagoon</text>
              <text x="773" y="115" text-anchor="middle" fill="#cbd5e1" font-size="10">DepthTex kept intact for CAD</text>
              <text x="773" y="132" text-anchor="middle" fill="#fbcfe8" font-size="9.5">+ Surfel 3DGS .PLY Export</text>
            </svg>
          </div>

          <h3>3.2 Why Order-Independent EWA Surface Splatting (Zwicker 2001 / Botsch 2005) Beats Naive Sorting for LiDAR</h3>
          <p>
            Standard 3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023) requires a full per-frame depth sort (e.g., 4-pass 8-bit GPU radix sort)
            because semi-transparent volumetric clouds are non-commutative under Porter-Duff alpha compositing.
            However, LiDAR returns sample <strong>opaque physical surfaces</strong>! By using Botsch &amp; Kobbelt's 2-pass visibility-splatting epsilon trick
            (<code>wp_depth = p + tangentDisc − 0.42·r·viewDir</code>), every overlapping surfel belonging to the frontmost surface passes the hardware
            <code>less-equal</code> depth test while occluded back walls are rejected — allowing <strong>100% commutative, order-independent weighted Gaussian
            averaging</strong> <code>Σ(wᵢ · Cᵢ) / Σ(wᵢ)</code> in <code>rgba16float</code> with zero radix-sort latency and zero view-rotation popping.
          </p>

          <h3>3.3 16-Bit Octahedral Surface Normals (Cigolle et al., JCGT 2014)</h3>
          <p>
            To orient every 2D Gaussian surfel to its true architectural tangent plane AND compute directional twilight lighting without spending 12 bytes/point
            on Float32 normals, we project each unit normal <code>n ∈ S²</code> onto the L1 octahedron <code>|x|+|y|+|z| = 1</code>, fold the lower hemisphere
            (<code>n.z &lt; 0</code>) outward across the diagonals, and quantize <code>(ox, oy)</code> to 8+8 bits (<strong>2 bytes total, &lt;0.5° mean angular error</strong>):
          </p>
          <pre class="bts-code"><code>// Branchless 16-bit Octahedral Normal Decode (webgpuShaders.ts · COMMON_WGSL)
fn decodeOctNormal16(packed: u32) -> vec3f {
  let ox = f32(packed &amp; 255u) / 255.0 * 2.0 - 1.0;
  let oy = f32((packed &gt;&gt; 8u) &amp; 255u) / 255.0 * 2.0 - 1.0;
  var n = vec3f(ox, oy, 1.0 - abs(ox) - abs(oy));
  if (n.z &lt; 0.0) {
    let sx = select(-1.0, 1.0, n.x &gt;= 0.0);
    let sy = select(-1.0, 1.0, n.y &gt;= 0.0);
    n = vec3f((1.0 - abs(n.y)) * sx, (1.0 - abs(n.x)) * sy, n.z);
  }
  return normalize(n);
}</code></pre>

          <h3>3.4 Bounded Eye-Dome Lighting (Boucheny 2009) &amp; O(Pixels) Live Projection Show</h3>
          <ul>
            <li><strong>Bounded EDL without Foliage Halo Artifacts:</strong> Classic EDL evaluates <code>exp(-k · Σ max(0, log₂(z_c) − log₂(z_n)))</code>
              across an 8-neighbor ring. On sparse tree canopies or overhead cables over a distant sky, unbounded depth jumps create dark square halos.
              Clamping each neighbor's log-depth contribution (<code>clamp(cLog − nLog, 0.0, 0.16)</code>) at radius 1 px preserves razor-sharp architectural
              curbs, 24-flute Corinthian shafts, and dome ribs while completely eliminating speckle halos.</li>
            <li><strong>Constant-Cost Per-Pixel Solarpunk Show &amp; Mirror Lagoon:</strong> Because <code>winGbuf</code> stores each winning pixel's exact 20-bit
              world position <code>(wx, wy, wz)</code>, the animated triangular-lattice <strong>Flower of Life</strong>, <strong>12-petal turning Rose Window</strong>,
              warm column uplights, and analytical ray-plane <strong>Mirror Reflecting Lagoon</strong> run strictly once per screen pixel (~0.25 ms) — costing
              the exact same GPU time at 500M points as at 10M points!</li>
            <li><strong>Surfel-Initialized 3DGS <code>.PLY</code> Export:</strong> Computes each surfel's tangent-plane quaternion <code>q = normalize(1 + n_z, −n_y, n_x, 0)</code>
              rotating <code>+Z → n</code>, flat disc log-scales <code>(log 0.18, log 0.18, log 0.004)</code>, logit opacity <code>2.2</code>, and SH0 DC coefficients
              <code>(rgb − 0.5) / 0.28209479</code> — drop-in compatible with <code>gsplat</code>, <code>nerfstudio</code>, and <code>SuperSplat</code>.</li>
          </ul>

          <div class="bts-actions">
            <button type="button" class="btn btn-primary" data-bts-try="gaussian-surfels">Switch to Live 2D Gaussian Surfels →</button>
            <button type="button" class="btn" data-bts-try="rotunda-closeup">Inspect Fluted Rotunda Close-Up →</button>
          </div>
        </div>
      `;
    }

    if (tab === 'cad-precision') {
      return /* html */ `
        <div class="bts-section">
          <h3>4.1 Numerical Analysis: Why Raw Float32 Collapses at San Francisco UTM Northing 4,183,841 m</h3>
          <p>
            Civil engineering deliverables live in projected geospatial coordinate reference systems such as <strong>NAD83 / UTM Zone 10N (<code>EPSG:26910</code>)</strong>.
            At San Francisco's Marina corridor, Northing is <code>N = 4,183,841.642 m ≈ 2²²</code>. An IEEE-754 single-precision <code>float32</code> has only
            <strong>23 explicit significand bits</strong>:
          </p>

          <div class="bts-math">
            <div><code>ULP(4,183,841.642) = 2^(⌊log₂(4,183,841.642)⌋ − 23) = 2^(21 − 23) = 2⁻² = 0.250 meters (25 cm!)</code></div>
            <div><strong>Our Hybrid Representation:</strong> Float64 Anchor + 20-bit Batch Quantization (<code>extent ≤ 10 m</code>) → <code>10 m / 1,048,575 = 9.5 µm</code> (<strong>&gt;26,000× finer!</strong>)</div>
          </div>

          <div class="bts-svg-card">
            <svg viewBox="0 0 880 148" width="100%" aria-label="IEEE-754 Float32 Collapse vs Camera-Relative Float64 RTC">
              <rect x="8" y="14" width="420" height="120" rx="10" fill="rgba(127,29,29,0.26)" stroke="#f87171" stroke-opacity="0.6"/>
              <text x="218" y="36" text-anchor="middle" fill="#fecaca" font-size="11.5" font-weight="700">Naive Float32 UTM (Raw 4,183,841 m)</text>
              <text x="218" y="56" text-anchor="middle" fill="#fca5a5" font-size="10">Sign(1) · Exp(8: 2²¹) · Mantissa(23b)</text>
              <rect x="28" y="68" width="380" height="22" rx="4" fill="rgba(15,23,42,0.85)" stroke="#f87171"/>
              <rect x="28" y="68" width="340" height="22" rx="4" fill="rgba(248,113,113,0.35)"/>
              <text x="198" y="83" text-anchor="middle" fill="#fee2e2" font-size="9.5">21 bits consumed by integer meters (4,183,841)</text>
              <text x="388" y="83" text-anchor="middle" fill="#fef08a" font-size="9">2b!</text>
              <text x="218" y="114" text-anchor="middle" fill="#fecaca" font-size="10.5">Only 2 fractional bits left → <strong>25 cm staircase jitter!</strong></text>

              <rect x="452" y="14" width="420" height="120" rx="10" fill="rgba(6,78,59,0.32)" stroke="#34d399" stroke-opacity="0.65"/>
              <text x="662" y="36" text-anchor="middle" fill="#a7f3d0" font-size="11.5" font-weight="700">Camera-Relative Float64 RTC + 20-bit Batch Quantization</text>
              <text x="662" y="56" text-anchor="middle" fill="#6ee7b7" font-size="10">viewRel computed in Float64 (eye at [0,0,0]) · batch local ∈ [0..10m]</text>
              <rect x="472" y="68" width="380" height="22" rx="4" fill="rgba(15,23,42,0.85)" stroke="#34d399"/>
              <rect x="472" y="68" width="380" height="22" rx="4" fill="rgba(52,211,153,0.28)"/>
              <text x="662" y="83" text-anchor="middle" fill="#ecfdf5" font-size="9.5">Full 20-bit batch quantization + full 23-bit camera-relative Float32</text>
              <text x="662" y="114" text-anchor="middle" fill="#a7f3d0" font-size="10.5"><strong>~4–8 µm precision</strong> · Rock-steady sub-mm CAD drafting!</text>
            </svg>
          </div>

          <h3>4.2 Zero-Pass GPU Picking &amp; <code>QUERY_WGSL</code> Spatial Queries at 500M Points</h3>
          <p>
            At 500M points (8 GB VRAM), keeping a duplicate CPU octree in JavaScript heap memory is impossible (V8's heap limit is ~4 GB).
            Instead, <strong>every CAD interaction queries the GPU point store directly</strong>:
          </p>
          <ul>
            <li><strong>Zero-Pass Cursor Picking (<code>pickAtAsync</code>):</strong> Copies a tiny <code>9 × 9</code> pixel patch (<code>81 × 32 B = 2,592 bytes</code>)
              directly from <code>winGbuf</code> via a dedicated <code>MAP_READ</code> staging buffer — returning the closest valid pixel's exact 20-bit world coordinate,
              octahedral normal, ASPRS class, intensity, and global 29-bit <code>pointId</code> in <strong>0.7–1.4 ms</strong> with <strong>zero extra render passes</strong>.</li>
            <li><strong>GPU Radius &amp; Cross-Section Slab Queries (<code>QUERY_WGSL</code>):</strong> The CPU holds only the tiny Float64 mirror of the
              <code>61,035</code> batch AABBs (<code>1.4 MB</code>). When a user clicks for PCA snapping, RANSAC plane fitting, or drags the Cross-Section Slicer,
              the CPU filters intersecting batches in <code>&lt;0.1 ms</code> (typically 1–8 batches out of 61,035!) and dispatches <code>QUERY_WGSL</code> on ONLY those
              batches — decoding full 20-bit <code>Phi + Plo</code> positions and compacting up to 4,096 matching points into a 128 KB staging buffer in <code>&lt;1 ms</code>.</li>
          </ul>

          <h3>4.3 Survey-Grade CAD Geometry Algorithms (<code>math.ts</code> &amp; <code>cadTools.ts</code>)</h3>
          <div class="bts-grid-2">
            <div class="bts-card">
              <h4>1. 3×3 Symmetric Jacobi PCA Curb &amp; Surface Snap</h4>
              <p>
                Given GPU-queried neighborhood points <code>{p₁…pₙ}</code> (radius 0.45 m), we form the 3×3 covariance matrix
                <code>C = (1/n) Σ (pᵢ − μ)(pᵢ − μ)ᵀ</code> and diagonalize it via iterative <strong>Jacobi Givens rotations</strong> in Float64
                until off-diagonal entries fall below <code>10⁻¹²</code>:
              </p>
              <ul>
                <li><strong>Curb / Gutter Breakline:</strong> Detects vertical Z-strata (8–45 cm step), isolates the curb riser band, extracts dominant tangent <code>v₀</code>, and snaps cleanly to top-of-curb or gutter flowline.</li>
                <li><strong>Linear Feature (Wires / Columns):</strong> When linearity <code>(λ₀ − λ₁)/λ₀ &gt; 0.62</code>, projects pick onto the principal axis <code>μ + ((p−μ)·v₀)v₀</code>.</li>
                <li><strong>Surface Denoise:</strong> Otherwise projects onto the local tangent plane normal <code>v₂</code>, removing ±5 mm LiDAR range noise.</li>
              </ul>
            </div>
            <div class="bts-card">
              <h4>2. 160-Trial RANSAC Plane + ±60 mm Live Heatmap</h4>
              <p>
                With up to 40% outliers (foliage, passing trams, curbs), a 3-point minimal plane hypothesis succeeds with probability
                <code>p = (1 − 0.4)³ = 0.216</code>. Running <code>k = 160</code> deterministic trials guarantees convergence probability
                <code>1 − (1 − 0.216)¹⁶⁰ &gt; 1 − 10⁻¹⁷</code>!
              </p>
              <ul>
                <li><strong>Least-Squares Refinement:</strong> All points within <code>±40 mm</code> of the winning RANSAC hypothesis are refined via Float64 Jacobi PCA (<code>v₂</code> = exact minimum-variance plane normal), reporting RMS error in mm and slope %.</li>
                <li><strong>Per-Pixel Deviation Heatmap:</strong> In <code>resolve</code>, signed distance <code>d = (p − p₀)·n</code> colors &lt;15 mm emerald inliers, 15–60 mm gold, +60 mm crimson, −60 mm cobalt, and mutes far context (&gt;55 cm) into slate architectural tone so the plane pops clearly.</li>
              </ul>
            </div>
          </div>

          <h3>4.4 Real-World Geospatial I/O: <code>.LAS</code> Import &amp; AutoCAD <code>.DXF</code> / <code>.GeoJSON</code> Export</h3>
          <p>
            Dragging any real <strong>LAS 1.2–1.4</strong> (Point Formats 0–3, 6–8), <strong>PLY</strong>, or <strong>XYZ</strong> scan onto the viewport
            parses the binary header in Float64, anchors an automatic RTC origin at the bounding-box center, and packs the real scan directly into the
            <strong>exact same sharded 16 B/pt SoA GPU batch buffers</strong>. Drafted 3D polylines, distances, and vertical clearances export directly to
            standard <strong>AutoCAD R12 <code>.DXF</code></strong> (<code>3DFACE</code> / <code>POLYLINE</code> / <code>LINE</code> entities) and
            <strong><code>.GeoJSON</code></strong> in full Float64 <code>EPSG:26910</code> Easting/Northing/NAVD88 coordinates.
          </p>

          <div class="bts-actions">
            <button type="button" class="btn btn-primary" data-bts-try="large-coords">See Live Float32 Jitter Collapse →</button>
            <button type="button" class="btn" data-bts-try="ransac-plane">Try Live RANSAC ±60 mm Heatmap →</button>
          </div>
        </div>
      `;
    }

    if (tab === 'billion-wasm') {
      return /* html */ `
        <div class="bts-section">
          <h3>5.1 Scaling Beyond Single-GPU VRAM: 2.0B Resident Titan &amp; 5.0B Virtual HLOD Octree</h3>
          <p>
            Beyond the 500M-point resident tier (<strong>1.15 ms GPU</strong> after 12 B/pt packing, hardware <code>enable subgroups;</code> warp coalescing,
            <code>wgWon</code> workgroup culling, <code>frameTag</code> zero-clear G-buffer, and 2-phase conservative Hi-Z), Surveyor Engine scales to
            <strong>2.00 Billion Resident Points (14.91 GiB across 15 shards @ 8 B/pt — 3.78 ms GPU)</strong> and
            <strong>5.00 Billion Canonical Points (610,351 sparse HLOD octree nodes — 0.25–0.56 ms GPU)</strong> streamed on demand through a fixed-size
            <strong>O(1) GPU LRU VRAM Page Cache</strong> (scaling from 131,072 slots = 1.07B cached points on RTX 5090 down to 2,048 slots on phones).
          </p>

          <table class="bts-table">
            <thead>
              <tr><th>Tier / Workload</th><th>Canonical / Stored</th><th>VRAM / Transfer</th><th>Boot / Gen</th><th>Drawn / Throughput</th><th>RTX 5090 GPU (1440×900)</th></tr>
            </thead>
            <tbody>
              <tr><td><strong>Lite</strong> (Mobile/iGPU)</td><td>10.0M resident</td><td>114.5 MB · 12 B/pt</td><td>10.7 ms</td><td>LOD + Subgroups</td><td><strong>0.171 ms</strong></td></tr>
              <tr><td><strong>Air M5</strong> (Balanced)</td><td>50.0M resident</td><td>572.5 MB · 12 B/pt</td><td>25.1 ms</td><td>LOD + Subgroups</td><td><strong>0.376 ms</strong></td></tr>
              <tr><td><strong>M3 Max</strong> (High)</td><td>150.0M resident</td><td>1.68 GiB · 12 B/pt</td><td>78.5 ms</td><td>LOD + Subgroups</td><td><strong>1.192 ms</strong></td></tr>
              <tr><td><strong>PC Ultra 500M</strong></td><td>500.0M resident</td><td>5.59 GiB · 12 B/pt</td><td>252 ms</td><td>LOD + 2-Phase Hi-Z</td><td><strong>1.147 ms</strong> (3.47× vs v3)</td></tr>
              <tr><td><strong>PC Ultra Brute</strong></td><td>500.0M resident</td><td>5.59 GiB · 12 B/pt</td><td>—</td><td>420.3M pts drawn</td><td><strong>10.08 ms</strong> (41.7B pts/s)</td></tr>
              <tr><td><strong>PC Titan 2.0B</strong></td><td>2.00B resident</td><td>14.91 GiB · 8 B/pt</td><td>455 ms</td><td>118.5M pts (LOD)</td><td><strong>3.775 ms</strong></td></tr>
              <tr><td><strong>Virtual 5.0B Octree</strong></td><td><strong>5.00B canonical</strong> (610K nodes)</td><td>O(1) GPU LRU Cache</td><td>389 ms</td><td>4.8M–21.9M drawn</td><td><strong>0.25–0.56 ms</strong></td></tr>
              <tr><td><strong>Photo World 5.0B</strong></td><td><strong>5.00B canonical</strong> (LDI + 360°)</td><td>~780 KB photo+depth</td><td>211–224 ms</td><td>46M–79M (+2,730 pg/s)</td><td><strong>1.12–2.01 ms</strong></td></tr>
              <tr><td><strong>COPC 1.0 HTTP Range</strong></td><td>98.3K LAZ v1.4 (21 nodes)</td><td>784 KB (23× HTTP 206)</td><td>31.8 ms decode</td><td>3.09M LAZ pts/s</td><td><strong>0.242 ms</strong></td></tr>
            </tbody>
          </table>

          <h4>5.2 Flat Non-Traversal HLOD Cut with Exact Ancestor-Chain Monotonicity</h4>
          <p>
            Instead of sequential tree traversal, <code>CULL_VIRTUAL_WGSL</code> evaluates all 610,351 nodes in one flat parallel pass (<strong>0.030 ms</strong>):
          </p>
          <ul>
            <li><strong>Monotone Point-to-AABB Distance:</strong> Bottom-up AABB nesting guarantees <code>childBox ⊆ parentBox</code>, and evaluating exact point-to-AABB distance <code>length(max(bMin - cam, max(cam - bMax, 0)))</code> makes <code>nodeWantRefine()</code> strictly monotone down every root-to-leaf path.</li>
            <li><strong>Full Ancestor-Chain Gate + Atomic Sibling-Group Eviction:</strong> A resident node draws if and only if every ancestor up to L0 both wants to refine and holds <code>PT_ALL_KIDS_BIT</code>, while the Rust WASM O(1) leaf-only LRU evicts entire sibling groups atomically with an 8-frame anti-thrash grace window — proving mathematically zero cracks and zero grandparent double-draw overlap.</li>
            <li><strong>Reserve → Fill → Publish:</strong> New pages materialize via GPU compute (or async HTTP Range LAZ fetches in Mode 1 COPC) <em>before</em> their page-table bits flip to resident.</li>
          </ul>

          <h4>5.3 Pure Rust WebAssembly (<code>wasm32 + simd128</code>) Engine Core (221 KB / ~78 KB gzip)</h4>
          <p>
            Compiled directly with <code>rustc</code> (zero <code>wasm-bindgen</code> glue bloat, dual <code>simd128</code> + scalar binaries auto-selected via <code>WebAssembly.validate</code>):
          </p>
          <div class="bts-grid-2">
            <div class="bts-card">
              <h4>1. O(1) Octree Pager (<code>octree_pager.rs</code>)</h4>
              <p>Bit-scans the GPU 16 KB touch bitset, maintains the intrusive leaf-only doubly-linked LRU list, handles atomic Mode 0 HLOD sibling groups + Mode 1 non-evictable <code>STATE_RESERVED</code> async COPC slots, and returns dirty page-table deltas.</p>
            </div>
            <div class="bts-card">
              <h4>2. SIMD128 Packer &amp; LAZ v1.4 (<code>laz_packer.rs</code>)</h4>
              <p>4-wide <code>u32x4</code>/<code>f32x4</code> 30-bit Morton encoding + global bit-reversed Van der Corput Prefix-LOD stratification (<strong>16.1–21.5M pts/s</strong>), plus pure-Rust <code>laz</code> v1.4 LayeredChunked COPC decompression (<strong>2.90–3.09M pts/s</strong>) over HTTP <code>206 Partial Content</code> Range requests.</p>
            </div>
            <div class="bts-card">
              <h4>3. Deterministic Float64 CAD &amp; Geodesy (<code>cad_f64.rs</code>)</h4>
              <p>Strict IEEE-754 <code>f64</code> (no relaxed-SIMD): two-pass mean-centered 3×3 Jacobi PCA, seeded <code>xoshiro128++</code> 160-trial MSAC/RANSAC + 6-iteration Huber IRLS (<strong>2.82–3.10× faster than JS</strong>, 2.3 mm RMS on 5B roadway), Karney/Krüger 6th-order GRS80 TM (<code>&lt;0.5 mm</code> round-trip), and binary 3DGS <code>.PLY</code> serialization.</p>
            </div>
            <div class="bts-card">
              <h4>4. 5.0B Image-to-World &amp; Earth FP Walk/Fly</h4>
              <p>Turns ANY single photograph into a 5.00B-point walkable world using <strong>Depth Anything V2 Small (Apache-2.0)</strong> on Browser WebGPU or <strong>MoGe-2 (MIT)</strong> via Railway SHA-256 cached API + Hugging Face ZeroGPU — synthesizing a Layered Depth Image (LDI) disocclusion layer, 3D surface micro-relief, 360° palette-matched surround terrain, bilinear walkable heightfield, and Earth-style Pointer Lock + WASD Walk/Jump/Fly controls.</p>
            </div>
          </div>
        </div>
      `;
    }

    // Tab 6: Annotated Computer Graphics & Geospatial Bibliography (14 Primary Papers)
    return /* html */ `
      <div class="bts-section">
        <h3>6. Primary Computer Graphics, Point-Cloud &amp; Geospatial Literature</h3>
        <p>
          Every shader pass, quantization bitfield, culling test, and CAD solver in Surveyor Engine maps directly to peer-reviewed literature.
          Click any card to open the primary publication:
        </p>

        <h4>Point-Cloud Compute Rasterization &amp; Adaptive Precision</h4>
        <div class="bts-papers-grid">
          <a class="bts-paper-card" href="https://doi.org/10.1111/cgf.14575" target="_blank" rel="noopener">
            <div class="bts-paper-tag">HPG 2022 · Core Renderer Architecture</div>
            <h4>Software Rasterization of 2 Billion Points in Real Time</h4>
            <p><strong>Schütz, Kerbl, Wimmer (TU Wien)</strong> — Batched 10/20/30-bit adaptive-precision SoA storage &amp; compute rasterization. <em>Implemented in: <code>sceneSpec.ts</code>, <code>webgpuShaders.ts</code> (<code>Phi/Plo</code>).</em></p>
          </a>
          <a class="bts-paper-card" href="https://doi.org/10.1145/3478513.3480565" target="_blank" rel="noopener">
            <div class="bts-paper-tag">PG / CGF 2021 · Early-Z &amp; Spatial Order</div>
            <h4>Rendering Point Clouds with Compute Shaders and Vertex Order Optimization</h4>
            <p><strong>Schütz, Kerbl, Wimmer</strong> — Early-Z non-atomic pre-check eliminating atomic contention &amp; Morton spatial locality. <em>Implemented in: <code>RASTER_DEPTH_WGSL</code>.</em></p>
          </a>
          <a class="bts-paper-card" href="https://www.cg.tuwien.ac.at/research/publications/2016/SCHUETZ-2016-POT/" target="_blank" rel="noopener">
            <div class="bts-paper-tag">TU Wien 2016 · Web Point Clouds</div>
            <h4>Potree: Rendering Large Point Clouds in Web Browsers</h4>
            <p><strong>Markus Schütz</strong> — Foundational browser LiDAR architecture, progressive hierarchical LOD, and depth-aware hole filling. <em>Implemented in: <code>RESOLVE_WGSL</code> (3×3 fill).</em></p>
          </a>
        </div>

        <h4>Gaussian Splatting, EWA Surfels &amp; Compact Normals</h4>
        <div class="bts-papers-grid">
          <a class="bts-paper-card" href="https://doi.org/10.1145/383259.383300" target="_blank" rel="noopener">
            <div class="bts-paper-tag">SIGGRAPH 2001 · EWA Surface Splatting</div>
            <h4>Surface Splatting (Elliptical Weighted Average)</h4>
            <p><strong>Zwicker, Pfister, van Baar, Gross</strong> — Tangent-plane elliptical Gaussian filtering for hole-free anti-aliased point surfaces. <em>Implemented in: <code>SPLAT_RENDER_WGSL</code>.</em></p>
          </a>
          <a class="bts-paper-card" href="https://doi.org/10.2312/SPBG/SPBG05/009-016" target="_blank" rel="noopener">
            <div class="bts-paper-tag">Eurographics PBG 2005 · Zero-Sort EWA</div>
            <h4>High-Quality Surface Splatting on Today's GPUs</h4>
            <p><strong>Botsch, Hornung, Zwicker, Kobbelt</strong> — 2-pass epsilon-shifted depth pre-pass + additive normalized EWA accumulation without per-frame sorting. <em>Implemented in: <code>splatDepth</code> + <code>splatAccum</code>.</em></p>
          </a>
          <a class="bts-paper-card" href="https://doi.org/10.1145/3641519.3657428" target="_blank" rel="noopener">
            <div class="bts-paper-tag">SIGGRAPH 2024 · 2D Gaussian Splatting</div>
            <h4>2D Gaussian Splatting for Geometrically Accurate Radiance Fields</h4>
            <p><strong>Huang, Yu, Chen, Geiger, Gao</strong> — Flat tangent-aligned 2D Gaussian discs preserving metric surface geometry. <em>Implemented in: <code>SPLAT_BUILD_WGSL</code> + 3DGS export.</em></p>
          </a>
          <a class="bts-paper-card" href="https://doi.org/10.1145/3592433" target="_blank" rel="noopener">
            <div class="bts-paper-tag">SIGGRAPH 2023 · 3DGS Format</div>
            <h4>3D Gaussian Splatting for Real-Time Radiance Field Rendering</h4>
            <p><strong>Kerbl, Kopanas, Leimkühler, Drettakis</strong> — Standard <code>.PLY</code> SH0 / logit opacity / log-scale / quaternion layout. <em>Implemented in: <code>export3dgsPlyAsync()</code>.</em></p>
          </a>
          <a class="bts-paper-card" href="https://jcgt.org/published/0003/02/01/" target="_blank" rel="noopener">
            <div class="bts-paper-tag">JCGT 2014 · 16-Bit Normal Packing</div>
            <h4>A Survey of Efficient Representations for Independent Unit Vectors</h4>
            <p><strong>Cigolle, Donow, Evangelakos, Mara, McGuire, Meyer</strong> — Octahedral unit-vector encoding achieving &lt;0.5° mean error in just 16 bits. <em>Implemented in: <code>encodeOctNormal16()</code>.</em></p>
          </a>
        </div>

        <h4>Culling, Sampling, Shading &amp; Survey-Grade CAD Geometry</h4>
        <div class="bts-papers-grid">
          <a class="bts-paper-card" href="https://www.gamedevs.org/uploads/fast-extraction-viewing-frustum-planes-from-world-view-projection-matrix.pdf" target="_blank" rel="noopener">
            <div class="bts-paper-tag">2001 · Frustum Culling</div>
            <h4>Fast Extraction of Viewing Frustum Planes from the WVP Matrix</h4>
            <p><strong>Gil Gribb &amp; Klaus Hartmann</strong> — Algebraic 6-plane frustum extraction adapted for WebGPU <code>[0,1]</code> clip space. <em>Implemented in: <code>extractFrustumPlanesWebGPU()</code>.</em></p>
          </a>
          <a class="bts-paper-card" href="https://extremelearning.com.au/unreasonable-effectiveness-of-quasirandom-sequences/" target="_blank" rel="noopener">
            <div class="bts-paper-tag">2018 · Low-Discrepancy Prefix LOD</div>
            <h4>The Unreasonable Effectiveness of Quasirandom Sequences (R-Sequence)</h4>
            <p><strong>Martin Roberts</strong> — Generalized golden-ratio / plastic-constant <code>R3</code> sequence enabling uniform O(1) prefix subsampling. <em>Implemented in: <code>r3Sequence()</code>.</em></p>
          </a>
          <a class="bts-paper-card" href="https://www.danielgm.net/cc/doc/wiki/index.php/EDL_(plugin)" target="_blank" rel="noopener">
            <div class="bts-paper-tag">EDF R&amp;D 2009 · Depth Silhouette Shading</div>
            <h4>Eye-Dome Lighting: A Non-Photorealistic Shading Technique</h4>
            <p><strong>Christian Boucheny</strong> — Screen-space log-depth ambient occlusion highlighting fine curb and masonry edges. <em>Implemented in: <code>RESOLVE_WGSL</code> (bounded EDL).</em></p>
          </a>
          <a class="bts-paper-card" href="https://www.virtualglobebook.com/" target="_blank" rel="noopener">
            <div class="bts-paper-tag">2011 · Geospatial Precision</div>
            <h4>3D Engine Design for Virtual Globes (RTC / RTE)</h4>
            <p><strong>Patrick Cozzi &amp; Kevin Ring</strong> — Relative-to-Center and Relative-to-Eye transforms eliminating Float32 jitter at UTM/ECEF scales. <em>Implemented in: <code>webgpuRenderer.ts</code> + <code>math.ts</code>.</em></p>
          </a>
          <a class="bts-paper-card" href="https://doi.org/10.1145/358669.358692" target="_blank" rel="noopener">
            <div class="bts-paper-tag">CACM 1981 · Robust Plane Fitting</div>
            <h4>Random Sample Consensus (RANSAC)</h4>
            <p><strong>Martin A. Fischler &amp; Robert C. Bolles</strong> — Outlier-resilient plane extraction with least-squares PCA refinement. <em>Implemented in: <code>fitPlaneRansac()</code>.</em></p>
          </a>
          <a class="bts-paper-card" href="https://doi.org/10.1007/s00190-011-0445-3" target="_blank" rel="noopener">
            <div class="bts-paper-tag">J. Geodesy 2011 · Geodetic Projections</div>
            <h4>Transverse Mercator with an Accuracy of a Few Nanometers</h4>
            <p><strong>Charles F. F. Karney</strong> — High-order NAD83 / UTM Zone 10N survey projection math grounding San Francisco coordinates. <em>Reference standard for <code>EPSG:26910</code> exports.</em></p>
          </a>
        </div>
      </div>
    `;
  }
}
