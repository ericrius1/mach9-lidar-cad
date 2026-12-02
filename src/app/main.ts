import {
  CANDIDATE,
  EDUCATION,
  EXPERIENCE,
  MACH9_REQUIREMENT_PROOFS,
  PORTFOLIO_PROJECTS,
  SKILLS_GROUPS,
} from '../data/profileData';
import { mountLidarWorkbench } from './workbenchUi';
import { BehindTheScenesModal, type BehindTheScenesTabId } from './behindTheScenesModal';
import { ExplainerPlayer } from './explainerPlayer';
import type { ShowcaseScenarioId } from '../engine/workbench';
import type { HardwareProfileId } from '../engine/profiles';
import { HARDWARE_PROFILES } from '../engine/profiles';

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
        <a href="#workbench-mount">Live Engine</a>
        <a href="#letter">Personal Note</a>
        <a href="#resume">Resume</a>
        <a href="#projects">GitHub Portfolio</a>
        <a href="#requirements">Role Fit</a>
        <button type="button" class="nav-bts" data-open-bts="architecture">Behind the Scenes</button>
        <a class="nav-cta" href="./demo.html" target="_blank" rel="noopener">Fullscreen Demo ↗</a>
      </nav>
    </div>
  </header>

  <main id="top">
    <!-- 1. COMPACT INTRO + INTERACTIVE GUIDED EXPLAINER EXPERIENCE AT TOP -->
    <section class="hero hero-compact">
      <div class="container">
        <div class="hero-top-row">
          <div>
            <div class="hero-kicker">
              <span class="pulse"></span>
              <span>Personalized Application Showcase · Mach9 — Software Engineer, 3D Graphics (San Francisco · SoMa)</span>
            </div>
            <h1>Surveyor Engine: <span class="accent">Pure WebGPU 500M-Point</span> LiDAR &amp; 2D Surfels</h1>
            <p class="hero-lede-sm">
              Press <strong>Play Guided Walkthrough</strong> for a 90-second voiceover tour with closed captions &amp; speed control driving the live Pure WebGPU engine below — scaling seamlessly from <strong>Lite (10M)</strong> &amp; <strong>Air M5 (50M)</strong> to <strong>M3 Max (150M)</strong> and <strong>PC Ultra (500M pts)</strong>.
            </p>
          </div>
          <div class="hero-quick-badges">
            <span class="hq-pill"><strong>500M pts</strong> Sharded WebGPU Compute</span>
            <span class="hq-pill"><strong>2D Surfels</strong> Unified EWA + 3DGS PLY</span>
            <span class="hq-pill"><strong>M.S. CS</strong> Univ. of Utah · SF 94117</span>
          </div>
        </div>

        <!-- Interactive Explainer Player Bar (Voiceover + Speed + Chapter Scrubber) -->
        <div id="explainer-mount"></div>

        <!-- Live Interactive Pure WebGPU LiDAR-to-CAD Workbench -->
        <div id="workbench-mount"></div>

        <!-- 2. PROMINENT ACTION LINKS DIRECTLY BELOW THE EXPLAINER -->
        <div class="demo-links-bar">
          <div class="demo-links-left">
            <span class="demo-links-kicker">EXPLORE THIS PROJECT</span>
            <p>Zero-dependency TypeScript &amp; Pure WebGPU WGSL Compute — Schütz HPG 2022 adaptive precision, 2DGS surfels, and GPU CAD tools built specifically for Mach9.</p>
          </div>
          <div class="demo-links-actions">
            <a class="btn btn-primary" href="./demo.html" target="_blank" rel="noopener">Launch Fullscreen Live Demo ↗</a>
            <a class="btn" href="${CANDIDATE.headlinerRepo}" target="_blank" rel="noopener">GitHub Repo &amp; Technical README ↗</a>
            <button type="button" class="btn btn-bts" data-open-bts="architecture">Behind the Scenes · Architecture &amp; Papers</button>
          </div>
        </div>
      </div>
    </section>

    <!-- 3. PERSONALIZED LETTER TO MACH9 + ERIC'S PORTRAIT -->
    <section class="section" id="letter">
      <div class="container">
        <div class="letter-card">
          <div class="letter-photo-col">
            <img class="letter-photo" src="./eric.webp" alt="Eric Levin — 3D Graphics Engineer in San Francisco" width="220" height="220" />
            <div class="letter-photo-meta">
              <strong>Eric Levin</strong>
              <span>3D Graphics &amp; Real-Time Engine Engineer</span>
              <span>San Francisco, CA 94117 · Minutes from SoMa</span>
              <div class="letter-contact-links">
                <a href="mailto:${CANDIDATE.email}">${CANDIDATE.email}</a>
                <a href="${CANDIDATE.github}" target="_blank" rel="noopener">github.com/ericrius1 ↗</a>
                <a href="${CANDIDATE.linkedin}" target="_blank" rel="noopener">LinkedIn ↗</a>
                <a href="${CANDIDATE.website}" target="_blank" rel="noopener">ericlevin.dev ↗</a>
              </div>
            </div>
          </div>

          <div class="letter-body">
            <div class="section-kicker">Personal Note to the Mach9 Engineering Team</div>
            <h2>Hi Alex, Zachary, and the Mach9 Team —</h2>
            <p>
              When I read your posting for <strong>Software Engineer – 3D Graphics</strong>, it jumped out immediately. Most browser 3D roles are marketing microsites; Digital Surveyor is the exact opposite—a genuine production 3D engine where hundreds of millions of noisy LiDAR points, millimeter-accurate CAD picking, large-coordinate stability, and fast geometry tools directly save civil engineers and surveyors weeks of work.
            </p>
            <p>
              I built this personalized application site—and the live <strong>Pure WebGPU Surveyor Engine</strong> above—so you wouldn't have to guess how I approach your problem space. Rather than talking abstractly about shaders and 3D math, I wanted you to orbit a custom Solarpunk San Francisco viaduct &amp; rotunda plaza backed by up to <strong>500 million genuinely stored 20-bit points (8 GB sharded VRAM on RTX 5090, scaled cleanly across M3 Max 150M, MacBook Air M5 50M, and Lite 10M profiles)</strong>, flip into <strong>2D Gaussian Surfels</strong> over the exact same GPU store, watch naive Float32 quantization collapse at Northing 4,183,841 m and vanish under Float64 RTC anchoring, fit a RANSAC plane with a ±60 mm heatmap, snap curbs via GPU-queried Jacobi PCA, and export AutoCAD <code>.dxf</code> or 3DGS <code>.ply</code>.
            </p>
            <p>
              A little about me: I hold an <strong>M.S. in Computer Science from the University of Utah</strong> (and a B.S. in Neuroscience from WashU), live right here in San Francisco (94117, minutes from SoMa), and have spent the last decade building real-time 3D graphics, shaders, and spatial interaction systems—at <strong>NVIDIA</strong> (interactive GPU demos, SIGGRAPH &amp; O'Reilly AI talks), <strong>High Fidelity</strong> (C++/JS networked 3D worlds), and <strong>TribeXR</strong> (Lead Engineer). Over the past year I've gone all-in on browser engines: writing my own TypeScript WebGPU render-graph engine (<strong>weft &amp; loom</strong>), a whole-planet streaming <strong>Earth</strong> engine (1.83B Overture footprints via 866 PMTiles shards), a 35-order-of-magnitude floating-origin <strong>Universe</strong> renderer, and a browser <strong>4D Gaussian Splatting</strong> viewer.
            </p>
            <p>
              I'm looking for a hands-on IC role in San Francisco where I can go deep on a real production renderer and ship practical, fast geometry tools alongside a sharp team. Below you'll find my tailored resume, my most relevant GitHub repos with live demos and concise build notes, and a direct mapping from your job posting to live features you can test right here. I'd love to walk through any of this with you in person in SoMa.
            </p>
            <div class="letter-signoff">
              <strong>— Eric Levin</strong>
              <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:10px">
                <a class="btn btn-emerald" href="${CANDIDATE.resumePdfHref}" download>Download 1-Page Resume (PDF)</a>
                <a class="btn" href="mailto:${CANDIDATE.email}?subject=Mach9%20Software%20Engineer%20-%203D%20Graphics%20(Eric%20Levin)">Email Eric Directly</a>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- 4. CUSTOMIZED RESUME & BACKGROUND -->
    <section class="section" id="resume">
      <div class="container">
        <div class="section-head">
          <div>
            <div class="section-kicker">Customized Resume · Synthesized for Mach9</div>
            <h2>Experience, Education &amp; Core Technical Stack</h2>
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

    <!-- 5. CURATED GITHUB PORTFOLIO WITH LIVE DEMOS & CONCISE BUILD READMES -->
    <section class="section" id="projects">
      <div class="container">
        <div class="section-head">
          <div>
            <div class="section-kicker">Dynamically Curated from github.com/ericrius1 (253 Public Repos)</div>
            <h2>Relevant Real-Time Graphics &amp; Geospatial Projects</h2>
            <p class="section-sub">
              Every project runs live in the browser today, paired with a concise technical README explaining what was hard and how it maps to Mach9.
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

    <!-- 6. MACH9 JOB REQUIREMENT -> LIVE PROOF MATRIX -->
    <section class="section" id="requirements">
      <div class="container">
        <div class="section-head">
          <div>
            <div class="section-kicker">Job Announcement Alignment</div>
            <h2>Every Mach9 Requirement → Live Proof</h2>
            <p class="section-sub">Click any button to jump straight into that capability inside the live Pure WebGPU engine above, or open <strong>Behind the Scenes</strong> for diagrams and papers.</p>
          </div>
          <button type="button" class="btn btn-bts" data-open-bts="frustum-lod">Open Technical Deep-Dive &amp; Papers</button>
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
  </main>

  <footer class="footer">
    <div class="container footer-inner">
      <div>
        <strong>Eric Levin</strong> · Personalized application showcase for <strong>Mach9 — Software Engineer, 3D Graphics</strong> (San Francisco, SoMa).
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

const wbMount = document.getElementById('workbench-mount')!;
const expMount = document.getElementById('explainer-mount')!;
let wbRef: ReturnType<typeof mountLidarWorkbench> | null = null;
const btsModal = new BehindTheScenesModal(() => wbRef);
(window as unknown as { __btsModal?: BehindTheScenesModal }).__btsModal = btsModal;

const params = new URLSearchParams(window.location.search);
const profParam = params.get('profile') as HardwareProfileId | null;
const initialProfile = profParam && profParam in HARDWARE_PROFILES ? profParam : undefined;

const wb = mountLidarWorkbench({
  container: wbMount,
  fullscreen: false,
  initialProfile,
  onOpenBehindTheScenes: () => btsModal.open('architecture'),
});
wbRef = wb;

// Mount the narrated interactive explainer player controlling the live Pure WebGPU workbench
const viewportEl = wbMount.querySelector<HTMLElement>('.wb-shell')!;
const explainer = new ExplainerPlayer(expMount, viewportEl, wb);
(window as unknown as { __explainer?: ExplainerPlayer }).__explainer = explainer;

document.querySelectorAll<HTMLElement>('[data-open-bts]').forEach((el) => {
  el.addEventListener('click', () => btsModal.open((el.dataset.openBts as BehindTheScenesTabId) || 'architecture'));
});

document.querySelectorAll<HTMLButtonElement>('[data-jump-scenario]').forEach((btn) => {
  btn.addEventListener('click', () => {
    const sc = btn.dataset.jumpScenario as ShowcaseScenarioId;
    explainer.pause();
    void wb.runShowcaseScenario(sc);
    document.getElementById('workbench-mount')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
});
