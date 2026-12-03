# Surveyor Engine — Pure WebGPU 5.0B Virtual Octree, Rust WASM SIMD128, HTTP Range COPC LAZ v1.4 & 5.0B Photo Worlds

**Built by Eric Levin** for **Mach9 — Software Engineer, 3D Graphics (Digital Surveyor · San Francisco, SoMa)**

- **Live Personalized Application & Interactive Walkthrough:** [https://www.ericlevin.dev/mach9/](https://www.ericlevin.dev/mach9/)
- **Fullscreen Pure WebGPU Workbench:** [https://www.ericlevin.dev/mach9/demo.html](https://www.ericlevin.dev/mach9/demo.html)
- **GitHub Repository:** [https://github.com/ericrius1/mach9-lidar-cad](https://github.com/ericrius1/mach9-lidar-cad)

---

## Core Architecture (Zero WebGL2 · Pure WebGPU + Pure Rust WASM SIMD128)

1. **12 B/pt & 8 B/pt Sharded SoA Compute Rasterizer (10M → 2.0B Resident Points):**
   - Tightly packed 12 B/pt (`Phi` 4B + `Plo` 4B + packed `AN` 4B = 20-bit/axis ~8 µm precision) for `Lite 10M` → `Ultra 500M` (`5.59 GiB`), and 8 B/pt (`Phi` + `AN`) for **`Titan 2.0B` (`14.91 GiB`, 15 shards, 244,141 batches)**.
   - Hardware `enable subgroups;` warp coalescing (`subgroupMax`, `subgroupShuffleXor`, `@builtin(subgroup_invocation_id)`), `wgWon` workgroup skip flag in `rasterId`, `frameTag` eliminating 41 MB/frame `winGbuf` clears, and **2-phase conservative current-frame Hi-Z** (`hizDown0/1` → `retestHiZ`) for zero orbit popping.
2. **5.00 Billion Canonical Point 4-District HLOD Virtual Octree + O(1) GPU LRU VRAM Cache (`610,351` Nodes):**
   - Flat non-traversal GPU HLOD culler (`0.030 ms`) with exact bottom-up nested AABBs, monotone point-to-AABB `nodeWantRefine`, and full ancestor-chain gating (mathematically zero cracks & zero double-draw overlap).
   - Fixed-size GPU LRU VRAM arena pool auto-scales from `131,072` slots (`1.07B` cached points on RTX 5090) down to `2,048` slots (`16.7M` on phones), streaming live at `+2,700 pages/s` (`>22M pts/s`) via Reserve → Fill → Publish.
3. **Pure Rust WebAssembly (`wasm32-unknown-unknown` + `simd128`) Core (`wasm-core/`, 221 KB / ~78 KB gzip):**
   - Zero `wasm-bindgen` bloat; auto-probes SIMD128 via `WebAssembly.validate` and loads `surveyor_core_simd.wasm` or `surveyor_core_scalar.wasm`.
   - `octree_pager.rs`: O(1) leaf-only LRU + atomic sibling-group Mode 0 HLOD & non-evictable `STATE_RESERVED` Mode 1 COPC pager.
   - `laz_packer.rs`: 4-wide SIMD128 30-bit Morton + global bit-reversed Van der Corput Prefix-LOD stratifier (**16.1–21.5M pts/s**), binary LAS 1.2–1.4 parser, and pure-Rust `laz` v1.4 LayeredChunked COPC decompressor (**2.90–3.09M pts/s**).
   - `cad_f64.rs`: Strict deterministic IEEE-754 Float64 two-pass Jacobi PCA, seeded `xoshiro128++` 160-trial MSAC/RANSAC + 6-iter Huber IRLS (**2.82–3.10× faster than JS**), Karney/Krüger 6th-order GRS80 UTM 10N ↔ Geodetic (`<0.5 mm` round-trip), and binary 3DGS `.PLY` exporter.
4. **Real HTTP `Range:` (`206 Partial Content`) COPC 1.0 (`.copc.laz`) Streaming (`src/engine/copcStreamer.ts`):**
   - Fetches ONLY `bytes=0-4095` (LAS 1.4 + `copc` VLR + `laszip encoded` VLR) → root hierarchy page → concurrent octree LAZ v1.4 chunks via HTTP `206` (or zero-RAM `File.slice()` for multi-GB local `.copc.laz` files). Includes bundled real `public/samples/sf-marina-viaduct.copc.laz` (98,304 PDRF 7 points across 21 octree nodes, 781 KB).
5. **5.00 Billion Point Image-to-World System + Earth First-Person Walk/Fly (`src/engine/imageWorld.ts`, `firstPersonControls.ts`, `depthPipeline.ts`, `server/index.mjs`):**
   - Turns **ANY photograph** into an explorable 5.00B-point 3D world with LDI disocclusion synthesis behind foreground silhouettes, procedural 3D surface micro-relief, 360° palette-matched surround continuation, bilinear ground heightfield collision, and Earth-style Pointer Lock + WASD Walk/Jump/Fly controls.
   - Instant free **in-browser WebGPU** depth pass (`onnx-community/depth-anything-v2-small`, Apache-2.0) + optional **Railway SHA-256 cached API + Hugging Face ZeroGPU `Ruicheng/MoGe-2` (MIT)** backend (`server/index.mjs` + `railway.toml`).
   - Ships with 3 instant-load Codex Solarpunk showcase worlds (`?world=canyon`, `?world=conservatory`, `?world=observatory`).

---

## Measured Real-World Benchmarks (Headless Chrome WebGPU · RTX 5090 Blackwell · 1440×900 · 0 Errors)

| Tier / Mode | Canonical / Stored | Resident VRAM / Transfer | Boot / Gen | Drawn / Throughput | Measured GPU Pass |
|---|---|---:|---:|---:|---:|
| **Lite 10M** | 10.0M resident | 114.5 MB (12 B/pt) | 10.7 ms | LOD + Subgroups | **0.171 ms** |
| **Air M5 50M** | 50.0M resident | 572.5 MB (12 B/pt) | 25.1 ms | LOD + Subgroups | **0.376 ms** |
| **M3 Max 150M** | 150.0M resident | 1.68 GiB (12 B/pt) | 78.5 ms | LOD + Subgroups | **1.192 ms** |
| **PC Ultra 500M** | 500.0M resident | 5.59 GiB (12 B/pt) | 252 ms | LOD + 2-Phase Hi-Z | **1.147 ms** |
| **PC Ultra Brute** | 500.0M resident | 5.59 GiB (12 B/pt) | — | 420.3M pts drawn | **10.08 ms** *(41.7B pts/s)* |
| **PC Titan 2.0B** | **2.00B resident** | **14.91 GiB** (8 B/pt, 15 shards) | 455 ms | 118.5M pts (LOD) | **3.775 ms** |
| **Virtual 5.0B Octree** | **5.00B canonical** (610K nodes) | O(1) GPU LRU (up to 1.07B cache) | 389 ms | 4.8M–21.9M drawn | **0.25–0.56 ms** |
| **Photo World 5.0B** | **5.00B canonical** (LDI + 360°) | ~780 KB photo + 16-bit depth | 211–224 ms | 46M–79M (+2,730 pg/s) | **1.12–2.01 ms** |
| **COPC 1.0 Range** | 98,304 LAZ v1.4 (21 nodes) | 784 KB (23× HTTP 206) | 31.8 ms WASM | **3.09M LAZ pts/s** | **0.242 ms** |

---

## Run Locally

```bash
npm install
npm test        # 15/15 geometry, Karney GRS80, Float64 PCA/IRLS, SIMD128 packer, LRU pager & real LAZ v1.4 COPC tests
npm run dev     # http://localhost:5189/ (landing + walkthrough) & /demo.html (fullscreen)
npm run build   # TypeScript strict check + Vite production bundle
node server/index.mjs   # Full-stack Railway-ready HTTP Range (206) + /api/depth server
```
