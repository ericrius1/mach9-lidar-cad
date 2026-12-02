# Mach9 Application Packet — Eric Levin
**Target Role:** Software Engineer – 3D Graphics (San Francisco · SoMa In-Person)  
**Compensation Listed:** $130K – $180K + Equity  
**Exact Application Portal:** https://jobs.ashbyhq.com/mach9/b5aaabd0-d286-440c-8e95-c650fceb0fa8/application  
**Live Application Showcase & Headliner Demo:** https://www.ericlevin.dev/mach9/  
**Fullscreen LiDAR-CAD Headliner Demo:** https://www.ericlevin.dev/mach9/demo.html  
**Headliner GitHub Source:** https://github.com/ericrius1/mach9-lidar-cad  
**Tailored Resume PDF:** `C:\Users\ericr\codeprojects\mach9-lidar-cad\public\Eric_Levin_Resume_Mach9_3D_Graphics.pdf`

---

## Step-by-Step Instructions to Apply

### Step 1 — Submit the Official Online Application (Ashby)
Mach9 manages direct applications on **Ashby**. Open:
👉 **https://jobs.ashbyhq.com/mach9/b5aaabd0-d286-440c-8e95-c650fceb0fa8/application**

Fill in the exact form fields using the prepared copy-paste answers below, and upload **`Eric_Levin_Resume_Mach9_3D_Graphics.pdf`**.

### Step 2 — Send a Short, High-Signal Direct Follow-Up (Same Day)
Because Mach9 is a tight-knit SoMa engineering startup founded by CMU Robotics Institute alumni (**Alexander Baikovitz**, CEO; **Zachary Sussman**, CTO; **Haowen Shi** & **Michael Mong**, Co-Founders), a crisp 4-sentence follow-up linking straight to your live SoMa LiDAR-to-CAD engine gets eyes on your work immediately:
- **LinkedIn DM / Connection Request** to **Zachary Sussman** (Co-Founder & CTO) and **Alexander Baikovitz** (Co-Founder & CEO)
- **Optional direct email** if you have/verify their `@mach9.ai` address (standard YC startup pattern is `first@mach9.ai`, or use the contact form at `https://www.mach9.ai` if you prefer not to guess an email).

---

## Exact Field-by-Field Ashby Application Answers (Copy-Paste Ready)

### 1. Name *(Required)*
`Eric Levin`

### 2. Email *(Required)*
`ericrius1@gmail.com`

### 3. Resume *(Required — File Upload)*
Upload: `C:\Users\ericr\codeprojects\mach9-lidar-cad\public\Eric_Levin_Resume_Mach9_3D_Graphics.pdf`

### 4. LinkedIn *(Optional)*
`https://www.linkedin.com/in/eric-l-682b0528/`

### 5. Personal Website (optional)
`https://www.ericlevin.dev/mach9/`

### 6. Anything else we should know? *(try to fill this in if you are not a bot)*
> Not a bot! I live right here in San Francisco (94117, minutes from SoMa) and genuinely want to spend my days hands-on inside a real production browser 3D renderer and CAD geometry engine—not management or slide decks. I have an M.S. in Computer Science from the University of Utah, previously shipped real-time 3D/VR graphics at NVIDIA, High Fidelity, and TribeXR, and built my own TypeScript WebGPU engine (`weft`) plus planetary/multi-scale floating-origin worlds (`ericlevin.dev/earth`, `ericlevin.dev/universe`).
>
> Because Digital Surveyor's exact challenges—multi-million-point rendering, GPU picking, large-coordinate precision, noise-robust snapping, construction planes, and CAD deliverables—are my favorite kind of engineering problem, I built a live, zero-framework WebGL2 LiDAR-to-CAD Workbench specifically for this application at https://www.ericlevin.dev/mach9/ (with source at https://github.com/ericrius1/mach9-lidar-cad). You can drop a real `.las` or `.ply` file right onto the canvas, toggle Naive Float32 vs. RTC precision at SoMa UTM coordinates (Northing 4,181,624 m), run RANSAC plane fitting with a ±60 mm deviation heatmap, test PCA curb-edge snapping, slice cross-sections, and export `.dxf`. Would love to walk through it with the team in SoMa.

### 7. Can you work in person in San Francisco, CA? *(Required)*
`Yes`

### 8. Are you legally authorized to work in the United States? *(Required)*
`Yes`

### 9. Will you now, or in the future, require sponsorship for employment visa status (e.g. H-1B)? *(Required)*
`No` *(confirm before submitting)*

### 10. Describe a 3D, graphics, or geometry project you built. What was hard, and what did you personally implement? *(Required)*
> I recently built two closely related browser 3D systems from scratch in TypeScript: (1) **weft & loom**, my own WebGPU render-graph engine powering a seamless planetary Earth renderer (`ericlevin.dev/earth`) and a 35-order-of-magnitude continuous-zoom Universe engine (`ericlevin.dev/universe`), and (2) **Surveyor Engine** (`ericlevin.dev/mach9`), a zero-framework WebGL2 LiDAR-to-CAD workbench built directly around Digital Surveyor's technical challenges.
>
> **What was hard & what I personally implemented:**
> - **Large-coordinate numerical stability:** In both *Universe* (10^27 m cosmic web down to 10^-9 m molecules) and *Surveyor Engine* (real SoMa San Francisco NAD83 UTM coordinates around Northing 4,181,624 m), naive Float32 vertex math quantizes positions into visible decimeter steps and shatters depth/temporal reprojection. I implemented a Float64 Relative-to-Center (RTC) coordinate frame ladder and DF64 split helpers so shaders only compute on local offsets (with live toggles in both apps—`?noorigin` in Universe and "Simulate Naive Float32 Jitter" in Surveyor Engine—to prove the fix).
> - **Sub-millisecond 32-bit GPU picking without VRAM bloat:** Storing per-point pick IDs in a 10M-point cloud wastes 40 MB of VRAM, and full-screen pick passes stall hover interactions. I implemented a dedicated `R32UI` offscreen picking FBO that executes inside a `17×17` `gl.SCISSOR_TEST` window centered on the cursor, synthesizing exact point IDs via `uBasePointId + uint(gl_VertexID) + 1u` while running identical GPU clip-box, cross-section slice, and ASPRS class masks—achieving <0.3 ms hover picks.
> - **Progressive octree LOD & Eye-Dome Lighting (EDL):** Packed point buffers to 17 bytes/point (`Float32×3` + `Uint8×4` + `Uint8`), built an O(N) counting-sort spatial octree with a coprime golden-ratio leaf permutation so any prefix draw `0..k` yields a uniform spatial subsample without LOD popping, and added an 8-tap log-depth EDL MRT pass with hardware depth blit for clean 3D CAD vector compositing.
> - **Geometry on noisy point clouds:** Implemented exact 3×3 symmetric Jacobi eigendecomposition (PCA) for curb-face vertical-step/flowline snapping and local surface denoising, a 140-trial RANSAC + least-squares construction plane solver (reporting RMS residual in mm and driving a ±60 mm GPU deviation heatmap), overhead catenary wire clearance checks, real binary `.las`/`.ply`/`.xyz` import, and AutoCAD `.dxf` export in full Float64 UTM coordinates.

### 11. Link to that work if you have it. If you don't, one line saying so. *(Required)*
`https://www.ericlevin.dev/mach9/ (source: https://github.com/ericrius1/mach9-lidar-cad | WebGPU engine: https://github.com/ericrius1/weft)`

---

## Direct Outreach Templates (CTO / CEO Follow-Up)

### Option A — Short LinkedIn / Email to Zachary Sussman (Co-Founder & CTO)
**Subject:** Built a browser WebGL2 LiDAR-to-CAD workbench for Mach9's 3D Graphics role

> Hi Zachary — I just applied for the Software Engineer (3D Graphics) role in SoMa and wanted to share something concrete directly.
>
> I have an M.S. in CS from the University of Utah, previously built real-time 3D/VR graphics at NVIDIA, High Fidelity, and TribeXR, and over the past year built a custom TypeScript WebGPU engine (`weft`) plus planetary/floating-origin worlds (`ericlevin.dev`). Because Digital Surveyor's browser engine problems are right in my wheelhouse, I put together a zero-framework WebGL2 LiDAR-to-CAD workbench for this application:
>
> **Live demo & portfolio:** https://www.ericlevin.dev/mach9/  
> **Source (TypeScript + GLSL):** https://github.com/ericrius1/mach9-lidar-cad
>
> It renders 1.5M–10M points with an O(N) progressive octree + EDL, `<0.3 ms` 17×17 scissor-clipped `R32UI` GPU picking, a Float64 NAD83 UTM RTC vs. Float32 jitter toggle, RANSAC plane fitting (+ ±60 mm deviation heatmap), PCA curb-edge snapping, 2D cross-section slicing, drag-and-drop `.las`/`.ply` import, and `.dxf` export.
>
> I live right here in SF (94117) and would love to grab 20 minutes with you or the graphics team in SoMa.
>
> Best,  
> Eric Levin  
> ericrius1@gmail.com | (614) 638-5552

### Option B — Short LinkedIn Connection Note (<300 chars)
> Hi Zachary — applied for Mach9's 3D Graphics SWE role in SoMa (M.S. CS Utah, ex-NVIDIA/High Fidelity, custom WebGPU engine). Built a live WebGL2 LiDAR-to-CAD workbench for Digital Surveyor (octree LOD, R32UI scissor picking, RTC UTM, RANSAC planes, PCA curb snap, DXF): ericlevin.dev/mach9 — would love to connect!

### Option C — Short Note to Alexander Baikovitz (Co-Founder & CEO)
**Subject:** 3D Graphics Engineer in SF — built a live SoMa LiDAR-to-CAD demo for Mach9

> Hi Alex — I just applied for Mach9's Software Engineer (3D Graphics) role in SoMa. What you and the team are doing with Digital Surveyor—turning massive raw LiDAR clouds into precise CAD deliverables in the browser—is one of the most compelling real-world 3D graphics problems in SF right now.
>
> To show how I think about the renderer and CAD geometry stack, I built a live, zero-framework WebGL2 LiDAR-to-CAD workbench modeled on a SoMa corridor (complete with `.las`/`.ply` drop-in support, 32-bit scissor GPU picking, RTC large-coordinate precision, RANSAC planes, PCA curb snapping, and `.dxf` export), alongside my custom WebGPU engine (`weft`) and geospatial worlds: **https://www.ericlevin.dev/mach9/**
>
> I'm based in SF (94117), hold an M.S. in CS from the University of Utah, and would love the chance to contribute hands-on to Mach9's engine team in SoMa.
>
> Best,  
> Eric Levin  
> ericrius1@gmail.com | (614) 638-5552
