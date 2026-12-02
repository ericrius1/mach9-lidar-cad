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

**Subject:** `Software Engineer, 3D Graphics — built a Pure WebGPU 500M-pt LiDAR & 2D Surfel CAD engine for Mach9 (SF · 94117)`

```text
Hi Alex, Zachary, and the Mach9 team,

I'm Eric Levin—a San Francisco-based 3D graphics engineer (M.S. CS, University of Utah; previously NVIDIA, High Fidelity, and Lead Engineer at TribeXR)—applying for Software Engineer, 3D Graphics.

Rather than sending just a PDF, I put together a personalized showcase and built a live Pure WebGPU LiDAR-to-CAD engine specifically around Digital Surveyor's problem space:

  Live Walkthrough & Interactive Engine:  https://www.ericlevin.dev/mach9/
  Fullscreen Pure WebGPU Workbench:       https://www.ericlevin.dev/mach9/demo.html
  Source Code & Technical README:         https://github.com/ericrius1/mach9-lidar-cad

A few highlights you can test right in the browser (plus a 90-second narrated walkthrough and Behind the Scenes architecture modal):
• Pure WebGPU Schütz HPG 2022 compute rasterizer scaling across 4 auto-detected hardware profiles: Lite (10M), MacBook Air M5 (50M), MacBook Pro M3 Max (150M), and PC Ultra (500M genuinely stored 20-bit points across 7.45 GiB sharded VRAM — 3.80 ms GPU with R3 prefix LOD / 8.16 ms brute-force across 465.9M visible points on RTX 5090).
• Unified LiDAR + 2D Gaussian Surfel (EWA) pipeline reading the exact same sharded GPU point store, with 3DGS .PLY export alongside AutoCAD .DXF (EPSG:26910) and .GeoJSON.
• Zero-pass 9×9 visibility G-buffer picking (<1.8 ms), GPU radius/slab queries (QUERY_WGSL) feeding Float64 Jacobi PCA curb/edge snapping, RANSAC construction planes + live ±60 mm deviation heatmaps, a live Float32 UTM jitter vs. Float64 RTC toggle, and drag-and-drop .LAS/.PLY/.XYZ import.

I live right here in SF (94117, minutes from SoMa) and would love to stop by in person to talk shop about Digital Surveyor's renderer and CAD geometry pipeline.

Best,
Eric Levin
ericrius1@gmail.com | (614) 638-5552
https://www.ericlevin.dev/mach9/
https://github.com/ericrius1
https://www.linkedin.com/in/eric-l-682b0528/
```
