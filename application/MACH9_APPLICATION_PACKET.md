# Mach9 — Software Engineer, 3D Graphics · Application Packet (Eric Levin)

- **Job Posting:** https://jobs.ashbyhq.com/mach9/b5aaabd0-d286-440c-8e95-c650fceb0fa8
- **Direct Apply Form:** https://jobs.ashbyhq.com/mach9/b5aaabd0-d286-440c-8e95-c650fceb0fa8/application
- **Personalized Application Showcase (Live):** https://www.ericlevin.dev/mach9/
- **Fullscreen Pure WebGPU 500M-Point Demo:** https://www.ericlevin.dev/mach9/demo.html
- **Public Headliner GitHub Repo:** https://github.com/ericrius1/mach9-lidar-cad
- **Tailored 1-Page Resume PDF:** `application/Eric_Levin_Resume_Mach9_3D_Graphics.pdf` (also live at `https://www.ericlevin.dev/mach9/Eric_Levin_Resume_Mach9_3D_Graphics.pdf`)

---

## Ashby Form Answers (Copy-Paste Ready)

- **Name:** `Eric Levin`
- **Email:** `ericrius1@gmail.com`
- **Phone:** `6146385552`
- **Location:** `San Francisco, CA 94117`
- **LinkedIn:** `https://www.linkedin.com/in/eric-l-682b0528/`
- **GitHub:** `https://github.com/ericrius1`
- **Website / Portfolio:** `https://www.ericlevin.dev/mach9/`
- **Resume Upload:** `C:\Users\ericr\codeprojects\mach9-lidar-cad\application\Eric_Levin_Resume_Mach9_3D_Graphics.pdf`

---

## Direct Outreach Email / Note to Hiring Team (Alex, Zachary & Mach9 Engineering)

**Subject:** `Software Engineer, 3D Graphics — built a Pure WebGPU 5.0B Octree + Rust WASM COPC LAZ v1.4 LiDAR CAD engine for Mach9 (SF · 94117)`

```text
Hi Alex, Zachary, and the Mach9 team,

I'm Eric Levin—a San Francisco-based 3D graphics engineer (M.S. CS, University of Utah; previously NVIDIA, High Fidelity, and Lead Engineer at TribeXR)—applying for Software Engineer, 3D Graphics.

Rather than sending just a PDF, I put together a personalized showcase and built a live Pure WebGPU + Rust WebAssembly SIMD128 LiDAR-to-CAD engine specifically around Digital Surveyor's problem space:

  Live Walkthrough & Interactive Engine:  https://www.ericlevin.dev/mach9/
  Fullscreen Pure WebGPU Workbench:       https://www.ericlevin.dev/mach9/demo.html
  Source Code & Technical README:         https://github.com/ericrius1/mach9-lidar-cad

A few highlights you can test right in the browser (plus a 90-second narrated walkthrough and 6-tab Behind the Scenes architecture monograph):
• Pure WebGPU compute rasterizer with hardware `enable subgroups;` warp coalescing and 2-phase conservative Hi-Z scaling across 6 tiers: Lite (10M @ 0.17 ms), Air M5 (50M @ 0.38 ms), M3 Max (150M @ 1.19 ms), PC Ultra (500M @ 1.15 ms / 10.08 ms brute-force @ 41.7B pts/s), PC Titan (2.0B resident @ 14.91 GiB, 3.78 ms), and a 5.00B Canonical Point 4-District HLOD Virtual Octree (610K nodes streamed through an O(1) GPU LRU VRAM cache @ 0.25–0.56 ms).
• Pure Rust WebAssembly (`wasm32 + simd128`, 221 KB / ~78 KB gzipped): O(1) leaf-only LRU octree pager, SIMD128 Morton + Van der Corput packer (16–21M pts/s), genuine HTTP 206 Range COPC 1.0 LAZ v1.4 decompression (`laz` crate @ 3.09M pts/s), deterministic Float64 Jacobi PCA, MSAC + Huber IRLS plane fitting (2.9× faster than JS), Karney 6th-order GRS80 UTM projection (<0.5 mm round-trip), and binary 3DGS .PLY export.
• Unified LiDAR + 2D Gaussian Surfel (EWA) pipeline, zero-pass 9×9 visibility G-buffer picking, live ±60 mm RANSAC deviation heatmaps, Float32 UTM jitter vs. Float64 RTC comparison, AutoCAD .DXF / .GeoJSON export, plus an experimental 5.0B Photo-to-World explorer (Browser WebGPU Depth Anything V2 Small + Earth First-Person Walk/Fly).

I live right here in SF (94117, minutes from SoMa) and would love to stop by in person to talk shop about Digital Surveyor's renderer and CAD geometry pipeline.

Best,
Eric Levin
ericrius1@gmail.com | (614) 638-5552
https://www.ericlevin.dev/mach9/
https://github.com/ericrius1
https://www.linkedin.com/in/eric-l-682b0528/
```
