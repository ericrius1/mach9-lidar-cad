# Surveyor Engine — Browser WebGL2 LiDAR-to-CAD Workbench

> Built by **Eric Levin** ([ericlevin.dev](https://www.ericlevin.dev) · [github.com/ericrius1](https://github.com/ericrius1)) as an engineering showcase for **Mach9 — Software Engineer, 3D Graphics** (Digital Surveyor, San Francisco).

**Live Application Profile & Interactive Workbench:** [https://www.ericlevin.dev/mach9/](https://www.ericlevin.dev/mach9/)  
**Fullscreen Workbench:** [https://www.ericlevin.dev/mach9/demo.html](https://www.ericlevin.dev/mach9/demo.html)

---

## Why I Built This

Mach9's *Digital Surveyor* turns massive real-world LiDAR point clouds into engineering-grade CAD deliverables directly in the browser. Rather than only listing 3D math and shader keywords on a resume, I built a zero-framework **TypeScript** point-cloud renderer and CAD drafting workbench with **two live, hot-swappable graphics backends** modeled on a **SoMa San Francisco urban corridor** (`NAD83 / UTM Zone 10N`, `EPSG:26910`: `E 552,418.342 m, N 4,181,624.815 m`):

1. **WebGL2 (`GLSL ES 3.00`)** — Universal browser compatibility with hardware `gl.POINTS`, `O(N)` progressive spatial octree LOD, MRT Eye-Dome Lighting, and `17×17` scissor-clipped `RGBA32UI` GPU picking (`0 B` extra VRAM).
2. **Pure WebGPU (`WGSL Compute`)** — Implements **Schütz et al. (2021/2022) Compute-Shader Software Point Rasterization** (`atomicMin` linear depth visibility buffer + frontmost-only color & 32-bit pick-ID pass), bypassing hardware `2×2` fragment-quad overshading, plus a **WGSL GPU procedural generator** scaling interactively to **10M / 25M / 50M points** directly in VRAM (`<40 ms` generation) with zero-pass `1.1 KB` async picking readback.

Click **Behind the Scenes** inside the app to inspect architecture diagrams, WebGL2 vs. WebGPU engineering trade-offs, Gribb–Hartmann Frustum Culling, Eye-Dome Lighting, RTC/DF64 precision, RANSAC/PCA math, and direct links to foundational computer graphics papers.

Drop any real **`.las` (1.2–1.4)**, **`.ply`**, or **`.xyz`** file straight onto the viewport, or explore the built-in 1.5M–10M point SoMa corridor scan with real civil engineering features (crowned asphalt roadway, 15 cm vertical curbs & gutter flowlines, ADA ramps, SoMa facades, overhead catenary wires, poles, traffic signals, street trees, and parked vehicles).

## Core Subsystems

| Subsystem | Implementation | Source |
|---|---|---|
| **Compact Point Buffer & Spatial Octree LOD** | 17 bytes/point (`Float32×3` RTC local pos, `Uint8×4` RGB+ASPRS class, `Uint8` intensity). `O(N)` counting-sort spatial octree with coprime golden-ratio leaf permutation for continuous progressive LOD without popping, 6-plane frustum culling, and screen-space radius point-budget allocation. | [`src/engine/octree.ts`](src/engine/octree.ts) |
| **Eye-Dome Lighting (EDL) MRT Pass** | Offscreen `RGBA8` + `R32F` log-depth render target + 8-tap log-depth occlusion post-process shader (with automatic single-target fallback) + hardware depth blit for crisp 3D CAD vector compositing. | [`src/engine/renderer.ts`](src/engine/renderer.ts), [`src/engine/shaders.ts`](src/engine/shaders.ts) |
| **Large-Coordinate Precision (RTC / DF64)** | Full `Float64` NAD83 UTM anchor subtracted prior to Float32 GPU upload, with DF64 split utilities (`splitFloat64`) and a live **Simulate Naive Float32 Jitter** toggle exposing ~0.25–0.5 m quantization artifacts at `4.18×10^6 m` Northing. | [`src/engine/math.ts`](src/engine/math.ts), [`src/engine/shaders.ts`](src/engine/shaders.ts) |
| **Scissor-Clipped 32-Bit GPU Picking** | Dedicated `R32UI` offscreen FBO executed inside a `17×17` `gl.SCISSOR_TEST` cursor window (`<0.3 ms` hover latency). Synthesizes exact point IDs via `uBasePointId + uint(gl_VertexID) + 1u` (0 bytes extra VRAM) with identical GPU clip-box, slice, and class masks. | [`src/engine/renderer.ts`](src/engine/renderer.ts) |
| **Noise-Robust CAD Snapping (Jacobi PCA)** | Nearest LiDAR point, PCA Surface Denoise plane projection, PCA Curb/Gutter vertical-step & linear-feature edge snap, active Construction Plane lock, and magnetic CAD vertex/midpoint snap. | [`src/engine/cadTools.ts`](src/engine/cadTools.ts), [`src/engine/math.ts`](src/engine/math.ts) |
| **RANSAC & 3-Point Construction Planes** | 140-trial deterministic RANSAC plane solver + least-squares PCA inlier refinement reporting plane normal, slope `%`/`°`, inlier count, and **RMS residual in mm**, paired with an orthonormal CAD grid and a GPU `±60 mm` signed deviation heatmap. | [`src/engine/math.ts`](src/engine/math.ts) |
| **Clipping, Cross-Section Slicer & 2D Profile** | GPU 3D Clipping Box (inside/outside invert) + movable Corridor Cross-Section Slicer driving a live 2D elevation profile canvas strip. | [`src/engine/workbench.ts`](src/engine/workbench.ts) |
| **CAD Deliverables & File I/O** | 3D Polyline drafting on civil CAD layers, 3D Distance (`dH`, `dZ`, grade `%`, azimuth), Overhead Catenary Wire Clearance check, 3D Polygon Area, AutoCAD **`.dxf`** & **`.geojson`** export in full Float64 UTM coordinates, and **`.las`/`.ply`/`.xyz`** drag-and-drop import. | [`src/engine/cadTools.ts`](src/engine/cadTools.ts), [`src/engine/pointCloudLoader.ts`](src/engine/pointCloudLoader.ts) |

## Local Development & Tests

```bash
npm install
npm test        # Vitest math, RANSAC, PCA, DF64, octree & DXF invariant tests
npm run dev     # Launches Vite dev server on http://localhost:5189
npm run build   # Typechecks (tsc --noEmit) and builds dist/
```

## Engineering Tradeoffs & Next Steps

- **Why WebGL2 instead of WebGPU here?** My custom engine [`weft`](https://github.com/ericrius1/weft) is pure WebGPU/WGSL, but for an application workbench recruiters and engineers may open on any laptop or browser, WebGL2 guarantees 100% immediate execution while demonstrating direct mastery of Mach9's WebGL/GLSL stack.
- **Out-of-core streaming:** For 500M–10B+ point highway corridors, the next step is streaming COPC / Entwine / Potree octree tiles over HTTP range requests in a Web Worker with an LRU GPU buffer pool (the same spatial-LRU pattern I built for 1.83B Overture footprints in [Earth](https://www.ericlevin.dev/earth/)).
