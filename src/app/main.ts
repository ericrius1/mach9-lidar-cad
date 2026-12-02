import {
  CANDIDATE,
  EDUCATION,
  EXPERIENCE,
  MACH9_REQUIREMENT_PROOFS,
  PORTFOLIO_PROJECTS,
  SKILLS_GROUPS,
} from '../data/profileData';
import { mountLidarWorkbench } from './workbenchUi';
import type { ShowcaseScenarioId } from '../engine/workbench';

const app = document.getElementById('app')!;

app.innerHTML = `
<div class="site-bg">
  <header class="nav">
    <div class="nav-inner">
      <a class="nav-brand" href="#top">
        <span>Eric Levin</span>
        <span class="nav-badge">FOR MACH9 · 3D GRAPHICS</span>
      </a>
      <nav class="nav-links" aria-label="Page sections">
        <a href="#workbench">Live LiDAR-CAD Engine</a>
        <a href="#architecture">Engineering README</a>
        <a href="#requirements">Role Fit Matrix</a>
        <a href="#projects">GitHub Portfolio</a>
        <a href="#resume">Resume</a>
        <a class="nav-cta" href="./demo.html" target="_blank" rel="noopener">Fullscreen Workbench ↗</a>
      </nav>
    </div>
  </header>

  <main id="top">
    <section class="hero">
      <div class="container">
        <div class="hero-kicker">
          <span class="pulse"></span>
          <span>Bespoke Application Showcase · Software Engineer, 3D Graphics (San Francisco · SoMa)</span>
        </div>
        <div class="hero-grid">
          <div>
            <h1>Building <span class="accent">Production Browser 3D Engines</span> for Massive Geospatial &amp; LiDAR Data</h1>
            <p class="hero-lede">${CANDIDATE.pitchParagraph}</p>
            <div class="hero-actions">
              <a class="btn btn-primary" href="#workbench">Try Live SoMa LiDAR Workbench ↓</a>
              <a class="btn btn-emerald" href="${CANDIDATE.resumePdfHref}" download>Download Tailored Resume (PDF)</a>
              <a class="btn" href="${CANDIDATE.headlinerRepo}" target="_blank" rel="noopener">Headliner Source on GitHub ↗</a>
              <a class="btn" href="mailto:${CANDIDATE.email}?subject=Mach9%20Software%20Engineer%20-%203D%20Graphics%20(Eric%20Levin)">Email Eric</a>
            </div>
          </div>

          <aside class="candidate-card" aria-label="Candidate snapshot">
            <div class="candidate-meta">
              <div><span>Location</span><strong>San Francisco, CA 94117</strong></div>
              <div><span>Education</span><strong>M.S. CS, Univ. of Utah</strong></div>
              <div><span>Background</span><strong>NVIDIA · High Fidelity · TribeXR</strong></div>
              <div><span>Core Stack</span><strong>TypeScript · WebGL2/WebGPU · C++</strong></div>
            </div>
            <div class="candidate-links">
              <a href="${CANDIDATE.github}" target="_blank" rel="noopener">GitHub / ericrius1 ↗</a>
              <a href="${CANDIDATE.linkedin}" target="_blank" rel="noopener">LinkedIn ↗</a>
              <a href="${CANDIDATE.website}" target="_blank" rel="noopener">ericlevin.dev ↗</a>
              <a href="mailto:${CANDIDATE.email}">${CANDIDATE.email}</a>
            </div>
          </aside>
        </div>
      </div>
    </section>

    <!-- HEADLINER LIVE WORKBENCH -->
    <section class="workbench-section" id="workbench">
      <div class="container">
        <div id="workbench-mount"></div>
      </div>
    </section>

    <!-- HEADLINER ARCHITECTURE / README -->
    <section class="section" id="architecture">
      <div class="container">
        <div class="section-head">
          <div>
            <div class="section-kicker">Headliner Project · Engineering README</div>
            <h2>How Surveyor Engine Works Under the Hood</h2>
            <p class="section-sub">
              Zero external 3D frameworks—pure TypeScript + WebGL2 + GLSL ES 3.00 written specifically for Mach9's Digital Surveyor problem space.
              Drop any real <code>.las</code>, <code>.ply</code>, or <code>.xyz</code> file straight onto the canvas above, or click any walkthrough preset.
            </p>
          </div>
          <a class="btn" href="${CANDIDATE.headlinerRepo}" target="_blank" rel="noopener">Inspect Full Source &amp; Tests on GitHub ↗</a>
        </div>

        <div class="arch-grid">
          <article class="arch-card">
            <span class="tag">01 · POINT-CLOUD RENDERER &amp; OCTREE LOD</span>
            <h3>17 Bytes/Point + O(N) Progressive Octree</h3>
            <p>
              Points are packed tightly (<code>Float32×3</code> local RTC position + <code>Uint8×4</code> RGB &amp; ASPRS class + <code>Uint8</code> intensity = <strong>17 B/pt</strong>; 42 MB for 2.5M points).
              An <code>O(N)</code> counting-sort builder partitions the corridor into spatially coherent octree chunks and applies a coprime golden-ratio stride inside each leaf so any prefix <code>0..k</code> yields a uniform progressive LOD subsample with zero popping.
              Per-frame 6-plane frustum culling and screen-space radius weighting distribute the point budget smoothly, finished with an 8-tap log-depth <strong>Eye-Dome Lighting (EDL)</strong> pass.
            </p>
          </article>

          <article class="arch-card">
            <span class="tag">02 · LARGE-COORDINATE PRECISION (RTC / DF64)</span>
            <h3>Sub-Millimeter Stability at 4,181,624 m Northing</h3>
            <p>
              Survey datasets live in State Plane / UTM meters (here, real SoMa San Francisco <code>EPSG:26910</code>: <code>E 552,418.342 m, N 4,181,624.815 m</code>).
              Standard 32-bit floats only have ~24 bits of mantissa (~0.25–0.5 m ULP at 4.18×10<sup>6</sup> m), shattering CAD geometry.
              The engine anchors coordinates in <code>Float64</code> Relative-to-Center (RTC) space with DF64 splitting helpers, keeping sub-millimeter shader precision—and includes a live <strong>Simulate Naive Float32 Jitter</strong> switch so you can see the exact artifact vanish.
            </p>
          </article>

          <article class="arch-card">
            <span class="tag">03 · SCISSOR-CLIPPED 32-BIT GPU PICKING</span>
            <h3>&lt;0.3 ms Hover Picking with Zero Extra VRAM</h3>
            <p>
              Instead of allocating a 40 MB picking-ID attribute buffer or rendering a full-screen pick target every mouse move, the picking pass binds an offscreen <code>R32UI</code> target with <code>gl.SCISSOR_TEST</code> clipped to a <code>17×17</code> pixel window centered on the cursor.
              Vertex IDs are synthesized on the fly via <code>uBasePointId + uint(gl_VertexID) + 1u</code> using identical clip-box, slice, and class bitmasks, then searched radially from center for exact point lookup.
            </p>
          </article>

          <article class="arch-card">
            <span class="tag">04 · NOISE-ROBUST CAD SNAPPING (PCA)</span>
            <h3>Curb Breaklines &amp; Surface Denoising</h3>
            <p>
              Raw mobile LiDAR returns carry ±8–15 mm range scatter and foliage clutter. Selecting <strong>PCA Curb / Edge</strong> or <strong>PCA Surface Denoise</strong> runs a fast octree radius query and exact 3×3 symmetric Jacobi eigendecomposition (<code>eigenSymmetric3x3</code>) to separate vertical curb steps from gutter flowlines, snap along dominant linear eigenvectors, or project onto the local denoised tangent plane.
            </p>
          </article>

          <article class="arch-card">
            <span class="tag">05 · RANSAC CONSTRUCTION PLANES</span>
            <h3>Outlier-Resistant Plane Fit &amp; ±60 mm Heatmap</h3>
            <p>
              Clicking any road, sidewalk, or facade in <strong>RANSAC Plane</strong> mode runs 140 deterministic RANSAC trials followed by least-squares PCA refinement over inliers, computing exact normal, cross-slope <code>%</code>, and <strong>RMS residual error in millimeters</strong>.
              Switching to <strong>Plane Deviation</strong> colors every point within ±15 mm green and high/low deviations up to ±60 mm red/blue for instant QA.
            </p>
          </article>

          <article class="arch-card">
            <span class="tag">06 · DELIVERABLES, SLICING &amp; REAL I/O</span>
            <h3>AutoCAD .DXF, GeoJSON &amp; .LAS/.PLY Loader</h3>
            <p>
              Supports 3D polyline drafting on civil CAD layers (<code>CURB_FLOWLINE</code>, <code>CURB_TOP</code>, <code>LANE_CENTER</code>, <code>UTILITY_WIRE</code>), 3D slope/grade/azimuth measurements, overhead catenary clearance checks, an interactive 2D elevation cross-section strip, real binary <strong>.LAS 1.2–1.4 / .PLY / .XYZ</strong> drag-and-drop import, and valid AutoCAD <strong>.DXF</strong> export in full <code>Float64</code> NAD83 UTM coordinates.
            </p>
          </article>
        </div>
      </div>
    </section>

    <!-- MACH9 JOB REQUIREMENT -> LIVE PROOF MATRIX -->
    <section class="section" id="requirements">
      <div class="container">
        <div class="section-head">
          <div>
            <div class="section-kicker">Job Announcement Alignment</div>
            <h2>Every Mach9 Requirement → Live Proof</h2>
            <p class="section-sub">Click any button on the right to jump straight into that capability inside the live SoMa workbench above.</p>
          </div>
        </div>

        <div class="matrix-wrap">
          <table class="matrix-table">
            <thead>
              <tr>
                <th style="width:24%">Mach9 Role Requirement</th>
                <th style="width:42%">Built &amp; Verified in Surveyor Engine</th>
                <th style="width:20%">Prior GitHub Proof</th>
                <th style="width:14%">Try It Live</th>
              </tr>
            </thead>
            <tbody>
              ${MACH9_REQUIREMENT_PROOFS.map((row) => `
                <tr>
                  <td>
                    <span class="req-cat">${row.category}</span>
                    <div class="req-title">${row.requirement}</div>
                  </td>
                  <td class="req-proof">${row.headlinerProof}</td>
                  <td><a href="${row.githubUrl}" target="_blank" rel="noopener">${row.githubProof} ↗</a></td>
                  <td>
                    <button type="button" class="try-btn" data-jump-scenario="${row.scenarioId}">${row.scenarioLabel} →</button>
                  </td>
                </tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- CURATED GITHUB PORTFOLIO -->
    <section class="section" id="projects">
      <div class="container">
        <div class="section-head">
          <div>
            <div class="section-kicker">Curated from github.com/ericrius1 (253 Public Repos)</div>
            <h2>Relevant Real-Time Graphics &amp; Geospatial Projects</h2>
            <p class="section-sub">
              Each project runs live in the browser today. Expand any README narrative for the technical architecture and the hard engineering problems solved.
            </p>
          </div>
          <a class="btn" href="${CANDIDATE.github}?tab=repositories" target="_blank" rel="noopener">All Repositories on GitHub ↗</a>
        </div>

        <div class="project-grid">
          ${PORTFOLIO_PROJECTS.map((p) => `
            <article class="project-card" id="proj-${p.id}">
              <div class="project-top">
                <div>
                  <h3>${p.name}</h3>
                  <p class="project-tagline">${p.tagline}</p>
                </div>
                <span class="project-stats">${p.stats}</span>
              </div>

              <div class="tech-row">
                ${p.tech.map((t) => `<span class="tech-pill">${t}</span>`).join('')}
              </div>

              <div class="mach9-note">
                <strong>Why it maps to Mach9:</strong> ${p.mach9Relevance}
              </div>

              <details class="readme-box" open>
                <summary>README · How it was built</summary>
                <p style="margin:0 0 6px">${p.readmeSummary}</p>
                <ul>
                  ${p.hardProblems.map((h) => `<li>${h}</li>`).join('')}
                </ul>
              </details>

              <div class="project-links">
                <a class="btn btn-primary" href="${p.liveUrl}" target="_blank" rel="noopener">${p.liveLabel} ↗</a>
                <a class="btn" href="${p.githubUrl}" target="_blank" rel="noopener">${p.githubLabel} ↗</a>
              </div>
            </article>
          `).join('')}
        </div>
      </div>
    </section>

    <!-- INTEGRATED RESUME & BACKGROUND -->
    <section class="section" id="resume">
      <div class="container">
        <div class="section-head">
          <div>
            <div class="section-kicker">Background &amp; Credentials</div>
            <h2>Experience, Education &amp; Core Skills</h2>
            <p class="section-sub">
              Hands-on individual contributor in San Francisco (94117) ready to work in person in SoMa on Mach9's production browser renderer and CAD geometry tools.
            </p>
          </div>
          <div style="display:flex;gap:10px;flex-wrap:wrap">
            <a class="btn btn-emerald" href="${CANDIDATE.resumePdfHref}" download>Download Tailored Resume (PDF)</a>
            <a class="btn" href="${CANDIDATE.linkedin}" target="_blank" rel="noopener">View LinkedIn Profile ↗</a>
          </div>
        </div>

        <div class="resume-grid">
          <div class="timeline">
            ${EXPERIENCE.map((exp) => `
              <article class="exp-card">
                <div class="exp-head">
                  <div>
                    <div class="exp-role">${exp.role}</div>
                    <div class="exp-co">${exp.company}</div>
                  </div>
                  <div class="exp-period">${exp.period} · ${exp.location}</div>
                </div>
                <ul>
                  ${exp.highlights.map((h) => `<li>${h}</li>`).join('')}
                </ul>
              </article>
            `).join('')}
          </div>

          <aside class="side-stack">
            <div class="side-card">
              <h3>Education</h3>
              ${EDUCATION.map((ed) => `
                <div class="edu-item">
                  <strong>${ed.school}</strong>
                  <div class="deg">${ed.degree}</div>
                  <p>${ed.note}</p>
                </div>
              `).join('')}
            </div>

            <div class="side-card">
              <h3>Technical Stack</h3>
              ${SKILLS_GROUPS.map((g) => `
                <div class="skill-group">
                  <div class="skill-group-label">${g.label}</div>
                  <div class="tech-row">
                    ${g.items.map((item) => `<span class="tech-pill">${item}</span>`).join('')}
                  </div>
                </div>
              `).join('')}
            </div>

            <div class="side-card">
              <h3>Direct Contact</h3>
              <div style="display:grid;gap:6px;font-size:13.5px">
                <div><strong>${CANDIDATE.name}</strong> · ${CANDIDATE.location}</div>
                <div>Email: <a href="mailto:${CANDIDATE.email}">${CANDIDATE.email}</a></div>
                <div>Phone: ${CANDIDATE.phone}</div>
                <div>GitHub: <a href="${CANDIDATE.github}" target="_blank" rel="noopener">github.com/ericrius1</a></div>
                <div>LinkedIn: <a href="${CANDIDATE.linkedin}" target="_blank" rel="noopener">linkedin.com/in/eric-l-682b0528</a></div>
                <div>Portfolio: <a href="${CANDIDATE.website}" target="_blank" rel="noopener">ericlevin.dev</a></div>
              </div>
            </div>
          </aside>
        </div>
      </div>
    </section>
  </main>

  <footer class="footer">
    <div class="container footer-inner">
      <div>
        <strong>Eric Levin</strong> · Tailored application showcase for <strong>Mach9 — Software Engineer, 3D Graphics</strong> (San Francisco, SoMa).
      </div>
      <div style="display:flex;gap:14px;flex-wrap:wrap">
        <a href="./demo.html" target="_blank" rel="noopener">Fullscreen Workbench</a>
        <a href="${CANDIDATE.headlinerRepo}" target="_blank" rel="noopener">Headliner GitHub</a>
        <a href="${CANDIDATE.resumePdfHref}" download>Resume PDF</a>
        <a href="mailto:${CANDIDATE.email}">${CANDIDATE.email}</a>
      </div>
    </div>
  </footer>
</div>
`;

// Mount the live interactive WebGL2 LiDAR-to-CAD Workbench
const wbMount = document.getElementById('workbench-mount')!;
const wb = mountLidarWorkbench({
  container: wbMount,
  fullscreen: false,
  initialPoints: 2_500_000,
  expandHref: './demo.html',
});

// Wire "Try It Live" buttons from the Requirements Matrix directly to the live workbench!
document.querySelectorAll<HTMLButtonElement>('[data-jump-scenario]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const sc = btn.dataset.jumpScenario as ShowcaseScenarioId;
    wb.runShowcaseScenario(sc);
    document.getElementById('workbench')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    wbMount.querySelectorAll<HTMLButtonElement>('.wb-chip').forEach((c) => {
      c.classList.toggle('is-active', c.dataset.scenario === sc);
    });
  });
});
