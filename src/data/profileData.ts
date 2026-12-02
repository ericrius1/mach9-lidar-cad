import type { ShowcaseScenarioId } from '../engine/workbench';

export interface RequirementProof {
  requirement: string;
  category: 'Core Impact' | 'Technical Foundation' | 'Bonus Experience';
  headlinerProof: string;
  scenarioId: ShowcaseScenarioId;
  scenarioLabel: string;
  githubProof: string;
  githubUrl: string;
}

export interface PortfolioProject {
  id: string;
  name: string;
  tagline: string;
  liveUrl: string;
  liveLabel: string;
  githubUrl: string;
  githubLabel: string;
  tech: string[];
  mach9Relevance: string;
  readmeSummary: string;
  hardProblems: string[];
  stats: string;
}

export interface ExperienceItem {
  role: string;
  company: string;
  period: string;
  location: string;
  highlights: string[];
}

export const CANDIDATE = {
  name: 'Eric Levin',
  headline: '3D Graphics & Real-Time Engine Engineer',
  subheadline: 'Custom WebGPU/WebGL renderers · Large-coordinate geospatial worlds · GPU geometry & CAD interaction systems',
  location: 'San Francisco, CA (94117 · Minutes from SoMa)',
  email: 'ericrius1@gmail.com',
  phone: '(614) 638-5552',
  website: 'https://www.ericlevin.dev',
  github: 'https://github.com/ericrius1',
  linkedin: 'https://www.linkedin.com/in/eric-l-682b0528/',
  headlinerRepo: 'https://github.com/ericrius1/mach9-lidar-cad',
  ashbyJobUrl: 'https://jobs.ashbyhq.com/mach9/b5aaabd0-d286-440c-8e95-c650fceb0fa8',
  resumePdfHref: './Eric_Levin_Resume_Mach9_3D_Graphics.pdf',
  pitchParagraph:
    "Mach9's Digital Surveyor lives at the exact intersection I love building in: browser-based production 3D engines that stay fast, numerically stable, and geometrically exact on massive, messy real-world spatial data. I hold an M.S. in Computer Science from the University of Utah, previously shipped real-time graphics & XR systems at NVIDIA, High Fidelity, and TribeXR, and over the past year built my own TypeScript WebGPU engine (weft/loom), a whole-planet streaming Earth renderer, and a 35-order-of-magnitude floating-origin Universe engine. I built this live SoMa LiDAR-to-CAD Workbench specifically to show—not just claim—how I approach multi-million-point rendering, scissor-clipped 32-bit GPU picking, large-coordinate precision, RANSAC construction planes, PCA curb snapping, and DXF deliverable generation.",
};

export const MACH9_REQUIREMENT_PROOFS: RequirementProof[] = [
  {
    requirement: 'Render tens of millions of points smoothly in a browser',
    category: 'Core Impact',
    headlinerProof:
      'O(N) counting-sort spatial octree with prime-stride progressive LOD, 6-plane frustum culling, dynamic point-budget allocation (1.5M–10M points), 17-byte/pt compact VBOs, and 8-tap Eye-Dome Lighting (EDL).',
    scenarioId: 'octree-lod',
    scenarioLabel: 'Inspect Octree LOD',
    githubProof: 'weft/loom (GPU-driven multi-draw indirect & frame-budget governor)',
    githubUrl: 'https://github.com/ericrius1/weft',
  },
  {
    requirement: 'Extend point-cloud renderer and GPU picking system',
    category: 'Core Impact',
    headlinerProof:
      'Dedicated R32UI 32-bit integer GPU picking FBO executing inside a 17×17 gl.SCISSOR_TEST cursor window (<0.3 ms hover) using uBasePointId + gl_VertexID (0 bytes extra VRAM) with identical clip/slice masks.',
    scenarioId: 'gpu-picking-snap',
    scenarioLabel: 'Test 32-bit GPU Pick + Snap',
    githubProof: 'weft render graph & Algorythmic Explorations GPU pipelines',
    githubUrl: 'https://github.com/ericrius1/weft',
  },
  {
    requirement: 'Large-coordinate geospatial rendering without Float32 jitter',
    category: 'Bonus Experience',
    headlinerProof:
      'Full Float64 NAD83 / UTM Zone 10N anchor (SoMa SF: E 552,418.342 m, N 4,181,624.815 m) with Relative-to-Center (RTC) local Float32 transforms & DF64 splitting — plus a live Naive Float32 jitter comparison toggle.',
    scenarioId: 'large-coords',
    scenarioLabel: 'Compare Float32 vs RTC',
    githubProof: 'Universe (35 orders of magnitude floating-origin ladder + ?noorigin toggle)',
    githubUrl: 'https://github.com/ericrius1/universe',
  },
  {
    requirement: 'Solve geometry problems: snapping on noisy real-world LiDAR',
    category: 'Core Impact',
    headlinerProof:
      'Multi-mode CAD snapping: Jacobi 3×3 PCA Surface Denoise projection, Curb/Gutter vertical-step breakline & linear-feature edge snap, active Construction Plane projection, and magnetic CAD vertex/midpoint snap.',
    scenarioId: 'gpu-picking-snap',
    scenarioLabel: 'Try PCA Curb Snap',
    githubProof: 'Algorythmic Explorations & Universe analytic SDF/geometry kernels',
    githubUrl: 'https://github.com/ericrius1/AlgorythmicExplorations',
  },
  {
    requirement: 'Construction planes, deviation analysis & planar drafting',
    category: 'Core Impact',
    headlinerProof:
      '140-iteration RANSAC + least-squares PCA plane solver (reporting inliers, slope %, and RMS residual in mm) + 3-point plane builder, orthonormal CAD grid, camera-align-to-plane, and ±60 mm deviation heatmap.',
    scenarioId: 'ransac-plane',
    scenarioLabel: 'Run RANSAC Plane Fit',
    githubProof: 'weft/coplanar & Cell analytic cross-section math',
    githubUrl: 'https://github.com/ericrius1/weft',
  },
  {
    requirement: 'Clipping volumes, cross-section slicing & CAD camera controls',
    category: 'Core Impact',
    headlinerProof:
      'GPU-side 3D Clipping Box (inside/outside invert), interactive Corridor Cross-Section Slicer with a live 2D elevation profile strip, pivot-on-picked-point orbit, depth-matched pan, and Perspective ↔ Orthographic toggle.',
    scenarioId: 'cross-section',
    scenarioLabel: 'Open Corridor Slicer',
    githubProof: 'Cell analytic cross-section wedge & Earth planetary camera controller',
    githubUrl: 'https://www.ericlevin.dev/universe/',
  },
  {
    requirement: 'Engineering deliverables: measurements, clearance & CAD export',
    category: 'Core Impact',
    headlinerProof:
      '3D Polyline drafting on civil CAD layers (CURB_FLOWLINE, CURB_TOP, LANE_CENTER), 3D Distance (dH/dZ/grade%/azimuth), Overhead Catenary Wire Clearance check, Polygon Area, real .DXF & .GeoJSON export, plus drag-and-drop .LAS/.PLY/.XYZ loader.',
    scenarioId: 'wire-clearance',
    scenarioLabel: 'Check Wire Clearance',
    githubProof: 'Earth (1.83B Overture building footprints via 866 PMTiles shards)',
    githubUrl: 'https://www.ericlevin.dev/earth/',
  },
];

export const PORTFOLIO_PROJECTS: PortfolioProject[] = [
  {
    id: 'weft',
    name: 'weft & loom',
    tagline: 'Custom TypeScript WebGPU Engine, Render Graph & Cinematic Renderer',
    liveUrl: 'https://www.ericlevin.dev/',
    liveLabel: 'Live on ericlevin.dev',
    githubUrl: 'https://github.com/ericrius1/weft',
    githubLabel: 'github.com/ericrius1/weft',
    tech: ['TypeScript', 'WebGPU', 'WGSL', 'Vite AST Plugin', 'Multi-Draw Indirect', 'TAAU'],
    mach9Relevance:
      'Direct proof of building a real, reusable browser graphics engine from scratch in TypeScript—owning frame graphs, GPU buffer layouts, indirect draws, double-precision temporal reprojection, and cross-browser performance.',
    readmeSummary:
      'Built because off-the-shelf web wrappers hide GPU pass ordering, resource lifecycles, and shader struct layouts. weft treats a frame as an explicit ordered pass graph over named resources with WGSL as the single source of truth: a custom Vite plugin reflects every .wgsl file into strictly typed TypeScript structs and binding tables with state-preserving HMR. loom layers TAAU (double-precision reprojection), GPU-binned clustered lighting, L1 spherical-harmonic irradiance probes, streamed terrain, GPU-culled instanced forests, and a closed-loop frame-budget governor that holds frame rate on mobile GPUs.',
    hardProblems: [
      'Eliminated CPU/WGSL struct alignment drift via compile-time wgsl_reflect type generation.',
      'Reprojected temporal history in double precision to stop sub-pixel shimmer on large worlds.',
      'Engineered GPU-driven multi-draw indirect + frustum culling and a binding-budget audit for Safari/WebKit.',
    ],
    stats: 'v0.2.31 · 3 packages (weft, loom, cast) · Powers 5 production web worlds',
  },
  {
    id: 'earth',
    name: 'Earth / World',
    tagline: 'Seamless Whole-Planet 3D Streaming Geospatial Engine (Street to Orbit)',
    liveUrl: 'https://www.ericlevin.dev/earth/',
    liveLabel: 'Launch Live Earth',
    githubUrl: 'https://github.com/ericrius1/SanFrancisco',
    githubLabel: 'SanFrancisco Bootloader Repo',
    tech: ['TypeScript', 'WebGPU', 'ECEF / Geodetic', 'PMTiles', 'Overture Maps', 'Spatial LRU'],
    mach9Relevance:
      'Directly mirrors Mach9’s geospatial scale: continuous street-to-planet coordinates, massive real-world vector/elevation datasets, and strict spatial locality so performance never degrades as the world grows.',
    readmeSummary:
      'Evolved from my open-source San Francisco WebGPU bootloader into a continuous planetary renderer. Streams 1.83 billion Overture building footprints globally across 866 PMTiles shards alongside terrain elevation and regional architectural style fields without stalling the main thread. Architected around a strict spatial-locality invariant ("only what is near the eye runs or draws"): every region, tile, and simulation sleeps at zero CPU/GPU cost beyond its radius and wakes deterministically on instant global teleportation.',
    hardProblems: [
      'Solved street-to-space precision and Z-fighting across planetary scales with floating origins and reverse/logarithmic depth tuning.',
      'Built a deterministic spatial LRU cache and worker-based tile compositor to bound memory on massive real-world GIS data.',
      'Added WebCodecs hardware NVENC direct-from-canvas video encoding and edge-cached R2 asset streaming.',
    ],
    stats: '1.83B building footprints · 866 PMTiles shards · Zero-cost spatial sleep LRU',
  },
  {
    id: 'universe',
    name: 'Universe & Cell',
    tagline: '35 Orders of Magnitude Continuous Zoom · Floating Origins & Cross-Section Clipping',
    liveUrl: 'https://www.ericlevin.dev/universe/',
    liveLabel: 'Launch Universe',
    githubUrl: 'https://github.com/ericrius1/universe',
    githubLabel: 'github.com/ericrius1/universe',
    tech: ['TypeScript', 'WebGPU', 'Float64 Frame Ladder', 'Ray-Traced Impostors', 'Analytic Clipping'],
    mach9Relevance:
      'Text-book demonstration of large-coordinate numerical stability (35 powers of ten, complete with a ?noorigin flag to expose raw Float32 breakdown!), GPU impostor rendering, and true cross-section wedge clipping.',
    readmeSummary:
      'Zooms continuously from the observable cosmic web (10^27 m) through the Milky Way, Earth, and a Boulder meadow down into a living human cell and individual Protein Data Bank molecules (10^-9 m). A Float64 ladder of nested coordinate frames ensures the GPU never evaluates arithmetic on large numbers—every shader rebases positions relative to the camera frame before Float32 projection. Inside the cell, procedural molecular fields stream per-frame via indirect draws of ray-traced sphere/capsule impostors, sliced cleanly by an analytic cross-section wedge.',
    hardProblems: [
      'Designed the Float64 frame ladder (frames.ts) & shader origin rebasing (origin.ts) eliminating nanometer jitter.',
      'Kept CPU mesh geometry and GPU procedural molecular placement agreeing to the nanometer via shared analytic SDFs.',
      'Implemented true cross-section cutting planes on volumetric membranes and multi-LOD ray-traced impostors.',
    ],
    stats: '35 orders of magnitude · 10^27 m to 10^-9 m · ?noorigin jitter comparison built-in',
  },
  {
    id: 'gaussian',
    name: 'Erstwhere 4D Gaussian Splatting',
    tagline: 'Real-Time Browser 4D Reality-Capture Splat Viewer',
    liveUrl: 'https://www.ericlevin.dev/gaussian/',
    liveLabel: 'Launch 4D Splat Viewer',
    githubUrl: 'https://github.com/ericrius1/PortfolioII',
    githubLabel: 'PortfolioII Repo',
    tech: ['TypeScript', 'WebGL / WebGPU', 'Gaussian Splatting', 'Binary Chunk Streaming', 'Camera Calibration'],
    mach9Relevance:
      'Hands-on reality-capture point/splat rendering in the browser: multi-camera spatial calibration, custom compressed binary point/splat formats, and streaming real-world capture data smoothly over the web.',
    readmeSummary:
      'An interactive 4D Gaussian Splatting web viewer built for real-world multi-camera spatial capture. Streams custom binary G4D2 chunked splat archives with Brotli compression from an edge CDN and renders hole-free 360° volumetric capture directly in the browser with smooth orbit controls.',
    hardProblems: [
      'Packed temporal 4D splat attributes into compact binary chunks to keep web download times fast.',
      'Aligned 4 calibrated real-world camera viewpoints into a coherent metric 3D reconstruction.',
    ],
    stats: 'Custom G4D2 binary chunks · 4 calibrated cameras · Edge-cached streaming',
  },
  {
    id: 'algorythmic',
    name: 'Algorythmic Explorations',
    tagline: 'Interactive First-Principles GPU Math, Geometry & Simulation Essays',
    liveUrl: 'https://www.ericlevin.dev/algorythmicexplorations/',
    liveLabel: 'Read & Run Live Essays',
    githubUrl: 'https://github.com/ericrius1/AlgorythmicExplorations',
    githubLabel: 'github.com/ericrius1/AlgorythmicExplorations',
    tech: ['TypeScript', 'WebGPU Compute', 'WGSL', 'FFTs', 'Marching Squares', 'Ray Marching'],
    mach9Relevance:
      'Demonstrates strong 3D math, spatial algorithms, numerical methods, and the instinct to investigate hard technical problems from first principles rather than treating graphics as a black box.',
    readmeSummary:
      'A growing interactive library of playable engineering essays that derive GPU algorithms from raw math and run them live inside the page. Covers frequency-space N-body gravity (2D GPU FFT Poisson solver), Smoothed Particle Hydrodynamics (SPH) ferrofluid with GPU marching-squares surface extraction, radiance cascades, ray-marched metaballs, hydraulic terrain erosion, and space-colonization botanical geometry.',
    hardProblems: [
      'Implemented GPU Radix-2 FFTs, SPH spatial hashing, and real-time marching-squares isosurface extraction from scratch.',
      'Tuned compute dispatches and memory layouts so complex multi-pass simulations run interactively on laptops and phones.',
    ],
    stats: '13+ interactive GPU simulations · Compute shaders & numerical methods from scratch',
  },
  {
    id: 'portalverse',
    name: 'Portalverse & Energy Bending',
    tagline: 'Three.js WebGPU + TSL Portal Metaverse & Multiplayer 3D Systems',
    liveUrl: 'https://www.ericlevin.dev/energybending/',
    liveLabel: 'Launch Energy Bending',
    githubUrl: 'https://github.com/ericrius1/portalverse',
    githubLabel: 'github.com/ericrius1/portalverse',
    tech: ['TypeScript', 'Three.js', 'TSL', 'WebGPU', 'WebRTC', 'WASM Physics (Box3D)'],
    mach9Relevance:
      'Proves fluency in Three.js, TypeScript, real-time shader pipelines, reading/extending collaborative codebases, and shipping polished multi-user 3D interactions.',
    readmeSummary:
      'Portalverse is an open-source Three.js WebGPU + TSL collaborative metaverse with recursive portal rendering, multi-user WebRTC voice/state sync, and modular community rooms. Energy Bending pairs procedural GPU fire/water/ice particle systems with real-time multiplayer combat and custom Box3D WASM physics integration (also benchmarked standalone in box3d-wasm-test).',
    hardProblems: [
      'Integrated custom Three.js Shading Language (TSL) node materials alongside raw WebGPU compute passes.',
      'Built deterministic WASM 3D physics bindings (box3d-wasm-test) and low-latency multiplayer state sync.',
    ],
    stats: 'Open-source Three.js + TSL · Box3D WASM physics · Live production deploys',
  },
];

export const EXPERIENCE: ExperienceItem[] = [
  {
    role: 'Independent 3D Graphics & Real-Time Engine Engineer',
    company: 'ericlevin.dev · Open-Source & Production Web Graphics',
    period: '2024 – Present',
    location: 'San Francisco, CA',
    highlights: [
      'Architected and shipped weft & loom, a TypeScript + WebGPU rendering engine with compile-time typed WGSL reflection, double-precision TAAU, GPU-driven multi-draw indirect, clustered lighting, and mobile frame-budget pacing.',
      'Built Earth (street-to-orbit geospatial renderer streaming 1.83B Overture building footprints via 866 PMTiles shards with zero-cost spatial sleep LRU) and Universe (35 orders of magnitude floating-origin renderer with analytic cross-section clipping).',
      'Engineered a browser 4D Gaussian Splatting reality-capture viewer, interactive GPU math/algorithm essays (FFTs, SPH, marching squares, ray marching), and Box3D WASM physics integrations.',
    ],
  },
  {
    role: 'Lead Engineer / Immersive 3D Developer',
    company: 'TribeXR / TribeVR',
    period: '2019 – 2024',
    location: 'San Francisco, CA',
    highlights: [
      'Led engineering for TribeXR’s flagship real-time 3D/VR DJ performance & training platform used globally by students and creators.',
      'Architected the foundational Unreal Engine interaction, spatialized audio, and responsive lighting systems that secured >$500K in early-stage funding and subsequent strategic investment from AlphaTheta (Pioneer DJ).',
    ],
  },
  {
    role: 'WebGL Developer / Interactive Systems Architect',
    company: 'OrbLand',
    period: '2019 – 2023',
    location: 'San Francisco, CA',
    highlights: [
      'Designed and shipped performant custom WebGL / GLSL / Three.js 3D shader environments across five commercial releases generating >$50K in revenue.',
    ],
  },
  {
    role: 'Developer Advocate & Real-Time Experience Engineer',
    company: 'NVIDIA',
    period: '2017 – 2019',
    location: 'Santa Clara / San Francisco, CA',
    highlights: [
      'Built real-time GPU-accelerated interactive demonstrations showcasing generative models (GANs) and Deep Reinforcement Learning agents in live 3D game environments.',
      'Delivered NVIDIA Deep Learning Institute workshops and technical presentations at SIGGRAPH and the O’Reilly AI Conference.',
    ],
  },
  {
    role: 'Co-Founder & Lead Experience Developer',
    company: 'Juno VR',
    period: '2016 – 2018',
    location: 'San Francisco, CA',
    highlights: [
      'Co-founded clinical VR startup and engineered Spaceburgers in Unreal Engine, deployed at Stanford Children’s Hospital to reduce pediatric pre-surgical anxiety.',
    ],
  },
  {
    role: 'Senior Prototyper & 3D Software Engineer',
    company: 'High Fidelity',
    period: '2015 – 2016',
    location: 'San Francisco, CA',
    highlights: [
      'Developed real-time networked 3D spatial interaction tools and multi-avatar environments in C++, JavaScript, Three.js, and WebXR inside Philip Rosedale’s distributed VR engine.',
      '1st Place in High Fidelity Internal VR Hackathon and 1st Place in Microsoft-hosted AVXR Hackathon.',
    ],
  },
];

export const EDUCATION = [
  {
    school: 'University of Utah',
    degree: 'M.S. in Computer Science',
    note: 'Graduate computer science foundation at the historic birthplace of modern 3D computer graphics',
  },
  {
    school: 'Washington University in St. Louis',
    degree: 'B.S. in Neuroscience',
    note: 'Quantitative foundation in visual perception, spatial reasoning, and signal analysis',
  },
];

export const SKILLS_GROUPS = [
  {
    label: 'Browser Graphics & Shaders',
    items: ['TypeScript', 'WebGL2', 'GLSL ES 3.00', 'WebGPU', 'WGSL', 'Three.js / TSL', 'Custom Render Graphs', 'Eye-Dome Lighting (EDL)', 'GPU Picking (R32UI)'],
  },
  {
    label: '3D Math, Geometry & Geospatial',
    items: ['Linear Algebra & Projections', 'Float64 RTC / DF64 Large Coordinates', 'Spatial Octrees & Frustum LOD', 'RANSAC Plane Fitting', 'Jacobi PCA Edge/Surface Snap', 'ECEF / NAD83 UTM / PMTiles', 'LAS / PLY / DXF / GeoJSON'],
  },
  {
    label: 'Systems, Native & Performance',
    items: ['C++', 'C#', 'Python', 'WebAssembly (Box3D)', 'Unreal Engine', 'Unity', 'Blender', 'GPU Profiling & Frame Pacing', 'Multi-Draw Indirect'],
  },
];
