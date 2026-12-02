# Surveyor Engine — Pure WebGPU 500M-Point LiDAR & 2D Gaussian Surfel CAD Workbench

**Built by Eric Levin** for **Mach9 — Software Engineer, 3D Graphics (Digital Surveyor · San Francisco, SoMa)**

- **Live Personalized Application & Interactive Walkthrough:** [https://www.ericlevin.dev/mach9/](https://www.ericlevin.dev/mach9/)
- **Fullscreen Pure WebGPU Workbench:** [https://www.ericlevin.dev/mach9/demo.html](https://www.ericlevin.dev/mach9/demo.html)
- **GitHub Repository:** [https://github.com/ericrius1/mach9-lidar-cad](https://github.com/ericrius1/mach9-lidar-cad)

---

## Why Pure WebGPU Compute (Zero WebGL2 Fallback)

Hardware `GL_POINTS` rasterizers in WebGL2 waste 75% of fragment throughput on 2×2 pixel-quad helper lanes for sub-pixel LiDAR points, stall on CPU per-node draw calls, and lock vertex bandwidth to a fixed stride regardless of camera distance.

**Surveyor Engine** removes WebGL2 completely in favor of a zero-dependency **Pure WebGPU TypeScript + WGSL compute architecture** grounded in **Schütz et al. (HPG 2022)** adaptive-precision point rasterization and **Zwicker / Botsch EWA** 2D Gaussian Surfel splatting:

1. **Sharded 16 B/pt Structure-of-Arrays (SoA) Point Store (up to 500M stored points / 7.45 GiB VRAM):**
   - `8,192` points per Morton-ordered tight spatial batch (`61,035` batches at 500M < 65,535 WebGPU dispatch limit).
   - Four 4-byte streams per shard (up to 512 MiB per stream → only **4 shards** for 500M points on high-VRAM adapters, automatically sharding down to 128 MiB on conservative adapters):
     - `Phi` (4 B): top 10 bits per axis (`10/10/10`) → ~4–8 mm coarse precision.
     - `Plo` (4 B): low 10 bits per axis (`10/10/10`) → **20 bits/axis = ~4–8 µm precision!**
     - `A` (4 B): RGB8 albedo + 8-bit ASPRS classification.
     - `N` (4 B): 16-bit octahedral surface normal + 8-bit LiDAR intensity + 8-bit material/uplight flags.
   - Far batches touch **only `Phi` (4 B/pt)** during depth rasterization; near batches touch `Phi + Plo` (8 B/pt); `A` and `N` are **never read** during depth rasterization — only for the ~1M winning screen pixels!
2. **GPU Frustum Culling, R3 Low-Discrepancy Prefix LOD & Early-Z Atomic Rejection:**
   - `cullBatches` runs 1 thread per batch (<0.05 ms), performing 6-plane Gribb–Hartmann frustum culling, cross-section slab rejection, adaptive precision selection (`4 B` vs `8 B`), and uniform R3 prefix LOD sizing, writing directly into per-shard `dispatchWorkgroupsIndirect` arguments.
   - Non-atomic early-Z pre-check (`if (zKey <= atomicLoad(&depthBuf[pix])) continue;`) eliminates >90% of atomic memory contention before `atomicMax`.
   - Strictly `<= 8` storage buffers per shader stage (100% portable WebGPU baseline — zero unsafe extensions required).
3. **Unified Pipeline → Order-Independent 2D Gaussian Surfels (EWA / 2DGS) & 3DGS `.PLY` Export:**
   - One click switches the exact same sharded GPU point store into perspective-correct, tangent-aligned **2D Gaussian Surfels** (`splatBuild` → `splatDepth` → additive `rgba16float` Gaussian `exp(-2.75 · r²)` `splatAccum` → `splatResolve`), plus **Surfel-Initialized 3DGS `.PLY`** export (`SH0`, flat tangent discs, normal-aligned quaternions).
4. **Live Per-Pixel Solarpunk Twilight Projection Show & Analytical Mirror Lagoon:**
   - `resolve` runs per visible screen pixel (~1–2M pixels), evaluating Eye-Dome Lighting (Boucheny 2009), animated Flower-of-Life & 12-petal Rose Window architectural lighting, analytical lagoon reflections, and ±60 mm RANSAC plane deviation heatmaps at constant pixel cost independent of whether 10M or 500M points are stored.
5. **Survey-Grade Float64 RTC Precision & GPU CAD Queries (`QUERY_WGSL`):**
   - Full Float64 NAD83 / UTM Zone 10N (`EPSG:26910`, SF Marina: `E 548,542.184 m`, `N 4,183,841.642 m`) camera-relative RTC transforms with a live **F32 Jitter** toggle showing exact 25 cm raw Float32 collapse.
   - Zero-pass GPU cursor picking (reads a 9×9 pixel window = 2.5 KB from `winGbuf` in `< 1.8 ms`).
   - GPU radius & cross-section slab queries (`QUERY_WGSL`) feeding Float64 3×3 Jacobi PCA curb/edge snapping, 160-iteration RANSAC construction plane extraction, live 2D elevation profiles, AutoCAD `.DXF` & `.GeoJSON` export, and drag-and-drop real `.LAS` / `.PLY` / `.XYZ` import.

---

## Measured Real-World Benchmarks (Headless Chrome WebGPU · RTX 5090 Blackwell · 1440×900)

Every profile materializes genuine stored 20-bit points in VRAM via one-time GPU compute (`generateBatches`), with real `timestamp-query` GPU pass timings and **0 console / WebGPU validation errors**:

| Hardware Profile | Target Device | Stored Points | Resident VRAM | Shards | GPU Materialize | Render Mode | Drawn Points / Surfels | Measured GPU Pass |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **Lite** | Integrated / Mobile WebGPU | 10,002,432 | 153 MB | 1 | 8.7 ms | LiDAR + EDL (LOD) | 2.75M pts | **0.21 ms** |
| **Air M5** | MacBook Air M5 (Balanced) | 50,003,968 | 763 MB | 1 | 33.2 ms | LiDAR + EDL (LOD) | 15.8M pts | **0.61 ms** |
| **M3 Max** | MacBook Pro M3 Max (High) | 150,003,712 | 2.24 GiB | 2 | 92.6 ms | LiDAR + EDL (LOD) | 55.0M pts | **1.43 ms** |
| **PC Ultra** | RTX 5090 / High-VRAM PC | **499,998,720** | **7.45 GiB** | 4 | **251.9 ms** | LiDAR + EDL (LOD ON) | **204.3M pts** | **3.80 ms** |
| **PC Ultra** | RTX 5090 (Brute Force) | **499,998,720** | **7.45 GiB** | 4 | **251.9 ms** | **Brute Force (LOD OFF)** | **465.9M pts** | **8.16 ms** *(57.1 B pts/s)* |
| **PC Ultra** | RTX 5090 (2DGS EWA) | **499,998,720** | **7.45 GiB** | 4 | — | **2D Gaussian Surfels** | **2.95M surfels** | **3.08 ms** |

*(Auto-detected on boot from `adapter.info` + `adapter.limits` with OOM-guarded `pushErrorScope('out-of-memory')` allocation probing and automatic fallback so lower-VRAM devices never crash.)*

---

## Run Locally

```bash
npm install
npm test        # 6/6 geometry, DF64 RTC, RANSAC, Jacobi PCA & AutoCAD DXF unit tests
npm run dev     # http://localhost:5189/ (landing + walkthrough) & /demo.html (fullscreen)
npm run build   # TypeScript strict check + Vite production bundle
```

## Source Map

- `src/engine/profiles.ts` — 4 hardware profiles (`lite`, `air-m5`, `m3-max`, `pc-ultra`), adapter heuristics & OOM-safe VRAM probing
- `src/engine/sceneSpec.ts` — Solarpunk Marina Viaduct & Botanical Rotunda spatial catalog & Morton-sorted 48 B batch compiler
- `src/engine/webgpuShaders.ts` — Complete WGSL compute & render pipeline (`generate`, `cull`, `rasterDepth`, `rasterId`, `resolve`, `splat*`, `query`, `cadOverlay`)
- `src/engine/webgpuRenderer.ts` — Sharded Pure WebGPU renderer, zero-pass 9×9 picking, `QUERY_WGSL` client, 3DGS `.PLY` exporter & GPU timestamp profiler
- `src/engine/math.ts` & `src/engine/cadTools.ts` — Float64 UTM/RTC, WebGPU Gribb–Hartmann frustum extraction, 3×3 Jacobi PCA, RANSAC plane fitting, AutoCAD `.DXF` & `.GeoJSON` export
- `src/engine/pointCloudLoader.ts` — Browser-side `.LAS` (1.2–1.4), `.PLY`, and `.XYZ` importer packing straight into the same 20-bit SoA GPU batch format
- `src/app/workbenchUi.ts` — Streamlined floating-glass UI (5 core CAD tools, 4 hardware profile pills, LiDAR ↔ 2D Surfels toggle)
- `src/app/behindTheScenesModal.ts` — Interactive technical deep-dive modal with SVG pipeline diagrams, WebGL2 vs. WebGPU trade-offs, and primary graphics literature links
