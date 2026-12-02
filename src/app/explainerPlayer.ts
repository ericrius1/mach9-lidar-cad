import type { LidarCadWorkbench } from '../engine/workbench';

export interface ExplainerChapter {
  id: string;
  num: string;
  title: string;
  tag: string;
  audioSrc: string;
  durationSec: number;
  captions: Array<{ at: number; text: string }>;
  onEnter: (wb: LidarCadWorkbench) => void;
  onMidpoint?: (wb: LidarCadWorkbench) => void;
}

const CHAPTERS: ExplainerChapter[] = [
  {
    id: 'intro',
    num: '01',
    title: 'SoMa Corridor & Mission',
    tag: 'Live 3D',
    audioSrc: './audio/ch1-intro.mp3',
    durationSec: 16.5,
    captions: [
      { at: 0.0, text: "Hi Mach9 team — I'm Eric Levin. I built Surveyor Engine specifically for your 3D Graphics Engineer role in SoMa." },
      { at: 0.42, text: 'Everything on screen is running live in your browser: a multi-million-point SoMa San Francisco street corridor with Eye-Dome Lighting,' },
      { at: 0.76, text: 'real NAD83 / UTM Zone 10N coordinates, and interactive CAD drafting tools.' },
    ],
    onEnter: (wb) => {
      wb.runShowcaseScenario('overview');
    },
  },
  {
    id: 'webgpu',
    num: '02',
    title: 'Pure WebGPU · 50M Points',
    tag: 'Compute Raster',
    audioSrc: './audio/ch2-webgpu.mp3',
    durationSec: 17.5,
    captions: [
      { at: 0.0, text: 'To push past hardware gl.POINTS 2×2 quad overshading bottlenecks, I built a second backend in Pure WebGPU' },
      { at: 0.42, text: "implementing Schütz et al.'s compute-shader software rasterizer with atomicMin depth visibility buffers." },
      { at: 0.74, text: 'The GPU generates and renders 25M–50M points at 60 FPS directly in VRAM — toggle WebGL2 ↔ Pure WebGPU anytime.' },
    ],
    onEnter: (wb) => {
      wb.runShowcaseScenario('overview');
      if (wb.webgpuSupported) {
        void wb.generateWebGpuScale(25_000_000);
      } else {
        wb.runShowcaseScenario('octree-lod');
      }
    },
  },
  {
    id: 'precision',
    num: '03',
    title: 'Large-Coordinate RTC Precision',
    tag: '4.18M m UTM',
    audioSrc: './audio/ch3-precision.mp3',
    durationSec: 18.0,
    captions: [
      { at: 0.0, text: 'Real civil surveys live in UTM coordinates in the millions of meters. Right now you are seeing naive Float32 quantization' },
      { at: 0.42, text: 'at San Francisco Northing 4,181,624 m — shattering cars and curbs into 0.25 m blocks.' },
      { at: 0.64, text: 'Switching back to Float64 Relative-to-Center (RTC) anchoring restores sub-millimeter CAD fidelity instantly.' },
    ],
    onEnter: (wb) => {
      wb.runShowcaseScenario('large-coords');
    },
    onMidpoint: (wb) => {
      wb.toggleFloat32Jitter(false);
    },
  },
  {
    id: 'picking',
    num: '04',
    title: '32-Bit GPU Picking & PCA Snap',
    tag: '0 B Extra VRAM',
    audioSrc: './audio/ch4-picking-snap.mp3',
    durationSec: 19.0,
    captions: [
      { at: 0.0, text: 'Drafting precise breaklines on noisy LiDAR requires fast picking and geometry-aware snapping.' },
      { at: 0.34, text: 'WebGL2 runs a 17×17 scissor-clipped RGBA32UI pass with 0 bytes extra VRAM; WebGPU reads the visibility buffer with zero extra pass.' },
      { at: 0.72, text: 'Hovering along the curb runs 3×3 Jacobi PCA to lock cleanly onto the 15 cm gutter flowline.' },
    ],
    onEnter: (wb) => {
      wb.runShowcaseScenario('gpu-picking-snap');
    },
  },
  {
    id: 'ransac',
    num: '05',
    title: 'RANSAC Planes & ±60 mm QA',
    tag: 'RMS Residual',
    audioSrc: './audio/ch5-ransac.mp3',
    durationSec: 15.5,
    captions: [
      { at: 0.0, text: 'For roadway grading and facade QA, clicking any surface runs 140 deterministic RANSAC trials followed by least-squares PCA refinement.' },
      { at: 0.52, text: 'It extracts exact slope % and millimeter RMS residual, while the GPU shades every point within ±60 mm in a live deviation heatmap.' },
    ],
    onEnter: (wb) => {
      wb.runShowcaseScenario('ransac-plane');
    },
  },
  {
    id: 'deliverables',
    num: '06',
    title: 'Cross-Section, .LAS & .DXF',
    tag: 'CAD Export',
    audioSrc: './audio/ch6-deliverables.mp3',
    durationSec: 18.5,
    captions: [
      { at: 0.0, text: 'Surveyors can slice corridor cross-sections with a live 2D elevation profile strip and verify overhead wire clearance.' },
      { at: 0.45, text: 'Drop your own .LAS or .PLY files straight onto the canvas, and export valid AutoCAD .DXF deliverables in full Float64 UTM coordinates.' },
      { at: 0.80, text: 'Scroll below for the fullscreen demo, GitHub repo, Behind the Scenes papers, and my personal note to Mach9.' },
    ],
    onEnter: (wb) => {
      wb.runShowcaseScenario('cross-section');
    },
  },
];

const SPEEDS = [0.85, 1.0, 1.25, 1.5, 2.0];

/**
 * Interactive Guided Video-Style Explainer Controller:
 * Plays neural voiceover MP3s with adjustable playback speed (0.85x–2.0x), live closed captions
 * overlaid on the real 3D viewport, chapter scrubber, and automatic camera/scenario choreography.
 * Respects ?mute and never auto-blasts audio before user interaction.
 */
export class ExplainerPlayer {
  private audio: HTMLAudioElement;
  private chapterIdx = 0;
  private playing = false;
  private muted = /[?&]mute\b/.test(window.location.search);
  private captionsOn = true;
  private speed = 1.0;
  private progress = 0;
  private midpointFired = false;
  private timerId = 0;
  private silentElapsed = 0;
  private lastTickTs = 0;

  private captionEl: HTMLElement | null = null;
  private playBtn: HTMLButtonElement | null = null;
  private fillEl: HTMLElement | null = null;
  private chapterTitleEl: HTMLElement | null = null;
  private muteBtn: HTMLButtonElement | null = null;
  private ccBtn: HTMLButtonElement | null = null;

  constructor(
    private barHost: HTMLElement,
    private viewportEl: HTMLElement,
    private wb: LidarCadWorkbench,
  ) {
    this.audio = new Audio();
    this.audio.preload = 'metadata';
    this.audio.addEventListener('ended', () => {
      if (!this.playing) return;
      if (this.chapterIdx + 1 < CHAPTERS.length) {
        this.goToChapter(this.chapterIdx + 1, true);
      } else {
        this.pause();
        this.setCaptionText('Guided tour complete — explore the live 3D engine above or scroll below for links, letter & resume.');
      }
    });

    this.mountUI();
    this.updateChapterVisuals();
  }

  private mountUI(): void {
    this.barHost.innerHTML = `
      <div class="exp-bar">
        <div class="exp-bar-top">
          <div class="exp-controls">
            <button type="button" class="exp-play-btn" data-exp="play" aria-label="Play interactive narrated walkthrough">
              ▶ Play Guided Walkthrough
            </button>
            <button type="button" class="exp-icon-btn" data-exp="prev" title="Previous chapter">⏮</button>
            <button type="button" class="exp-icon-btn" data-exp="next" title="Next chapter">⏭</button>
            <div class="exp-speed-group" role="group" aria-label="Voiceover playback speed">
              <span class="exp-speed-label">Speed</span>
              ${SPEEDS.map((s) => `<button type="button" class="exp-speed-btn ${s === 1.0 ? 'is-active' : ''}" data-speed="${s}">${s}×</button>`).join('')}
            </div>
            <button type="button" class="exp-icon-btn is-active" data-exp="cc" title="Toggle Closed Captions">CC</button>
            <button type="button" class="exp-icon-btn ${this.muted ? 'is-muted' : ''}" data-exp="mute" title="Mute / Unmute Voiceover">${this.muted ? '🔇' : '🔊'}</button>
          </div>
          <div class="exp-now">
            <span class="exp-now-badge">INTERACTIVE EXPLAINER</span>
            <strong data-exp-el="title">01 · SoMa Corridor &amp; Mission</strong>
          </div>
        </div>

        <div class="exp-progress-track">
          <div class="exp-progress-fill" data-exp-el="fill" style="width:0%"></div>
        </div>

        <div class="exp-chapters" role="tablist" aria-label="Explainer Chapters">
          ${CHAPTERS.map((ch, idx) => `
            <button type="button" class="exp-chap-pill ${idx === 0 ? 'is-active' : ''}" data-chapter="${idx}">
              <span class="exp-chap-num">${ch.num}</span>
              <span class="exp-chap-name">${ch.title}</span>
            </button>
          `).join('')}
        </div>
      </div>
    `;

    // Inject closed-caption overlay inside the live 3D viewport just above the coordinate bar
    const cc = document.createElement('div');
    cc.className = 'exp-cc-overlay';
    cc.innerHTML = `<span class="exp-cc-pill" data-exp-el="cc-text">${CHAPTERS[0].captions[0].text}</span>`;
    this.viewportEl.appendChild(cc);
    this.captionEl = cc;

    this.playBtn = this.barHost.querySelector('[data-exp="play"]');
    this.fillEl = this.barHost.querySelector('[data-exp-el="fill"]');
    this.chapterTitleEl = this.barHost.querySelector('[data-exp-el="title"]');
    this.muteBtn = this.barHost.querySelector('[data-exp="mute"]');
    this.ccBtn = this.barHost.querySelector('[data-exp="cc"]');

    this.barHost.addEventListener('click', (e) => {
      const btn = (e.target as HTMLElement).closest<HTMLElement>('[data-exp],[data-speed],[data-chapter]');
      if (!btn) return;
      if (btn.dataset.exp === 'play') {
        if (this.playing) this.pause();
        else this.play();
      } else if (btn.dataset.exp === 'prev') {
        this.goToChapter(Math.max(0, this.chapterIdx - 1), this.playing);
      } else if (btn.dataset.exp === 'next') {
        this.goToChapter(Math.min(CHAPTERS.length - 1, this.chapterIdx + 1), this.playing);
      } else if (btn.dataset.exp === 'cc') {
        this.captionsOn = !this.captionsOn;
        if (this.captionEl) this.captionEl.hidden = !this.captionsOn;
        this.ccBtn?.classList.toggle('is-active', this.captionsOn);
      } else if (btn.dataset.exp === 'mute') {
        this.muted = !this.muted;
        this.audio.muted = this.muted;
        if (this.muteBtn) {
          this.muteBtn.textContent = this.muted ? '🔇' : '🔊';
          this.muteBtn.classList.toggle('is-muted', this.muted);
        }
      } else if (btn.dataset.speed) {
        this.setSpeed(parseFloat(btn.dataset.speed));
      } else if (btn.dataset.chapter) {
        this.goToChapter(Number(btn.dataset.chapter), true);
      }
    });
  }

  setSpeed(nextSpeed: number): void {
    this.speed = nextSpeed;
    this.audio.playbackRate = nextSpeed;
    this.barHost.querySelectorAll<HTMLButtonElement>('[data-speed]').forEach((b) => {
      b.classList.toggle('is-active', parseFloat(b.dataset.speed || '1') === nextSpeed);
    });
  }

  play(): void {
    this.playing = true;
    this.updatePlayButton();
    this.goToChapter(this.chapterIdx, true, true);
  }

  pause(): void {
    this.playing = false;
    this.audio.pause();
    clearInterval(this.timerId);
    this.timerId = 0;
    this.updatePlayButton();
  }

  goToChapter(idx: number, autoPlay: boolean, resumeCurrent = false): void {
    const ch = CHAPTERS[idx];
    if (!ch) return;
    const changed = idx !== this.chapterIdx || !resumeCurrent;
    this.chapterIdx = idx;

    if (changed) {
      this.progress = 0;
      this.silentElapsed = 0;
      this.midpointFired = false;
      ch.onEnter(this.wb);
      this.audio.src = ch.audioSrc;
      this.audio.currentTime = 0;
    }

    this.audio.muted = this.muted;
    this.audio.playbackRate = this.speed;
    this.updateChapterVisuals();

    if (autoPlay) {
      this.playing = true;
      this.updatePlayButton();
      this.lastTickTs = performance.now();
      this.audio.play().catch(() => {
        // Fallback: if browser blocks audio or audio file unavailable, keep caption & camera choreography advancing smoothly
      });
      if (!this.timerId) {
        this.timerId = window.setInterval(() => this.tick(), 100);
      }
    }
  }

  private tick(): void {
    if (!this.playing) return;
    const ch = CHAPTERS[this.chapterIdx];
    const now = performance.now();
    const dt = (now - this.lastTickTs) / 1000;
    this.lastTickTs = now;

    if (!this.audio.paused && isFinite(this.audio.duration) && this.audio.duration > 0) {
      this.progress = Math.min(1, this.audio.currentTime / this.audio.duration);
    } else {
      this.silentElapsed += dt * this.speed;
      this.progress = Math.min(1, this.silentElapsed / ch.durationSec);
      if (this.progress >= 1) {
        if (this.chapterIdx + 1 < CHAPTERS.length) {
          this.goToChapter(this.chapterIdx + 1, true);
          return;
        }
        this.pause();
      }
    }

    if (!this.midpointFired && this.progress >= 0.60 && ch.onMidpoint) {
      this.midpointFired = true;
      ch.onMidpoint(this.wb);
    }

    // Gentle live orbital drift during intro chapter so the 3D scene feels unmistakably alive!
    if (this.chapterIdx === 0) {
      this.wb.camera.yaw += 0.004 * this.speed;
    }

    if (this.fillEl) {
      const totalFrac = (this.chapterIdx + this.progress) / CHAPTERS.length;
      this.fillEl.style.width = `${(totalFrac * 100).toFixed(1)}%`;
    }

    // Sync active closed caption line
    let activeCap = ch.captions[0].text;
    for (const c of ch.captions) {
      if (this.progress >= c.at) activeCap = c.text;
    }
    this.setCaptionText(activeCap);
  }

  private setCaptionText(text: string): void {
    const el = this.captionEl?.querySelector('[data-exp-el="cc-text"]');
    if (el && el.textContent !== text) el.textContent = text;
  }

  private updatePlayButton(): void {
    if (!this.playBtn) return;
    this.playBtn.textContent = this.playing ? '⏸ Pause Walkthrough' : '▶ Play Guided Walkthrough';
    this.playBtn.classList.toggle('is-playing', this.playing);
  }

  private updateChapterVisuals(): void {
    const ch = CHAPTERS[this.chapterIdx];
    if (this.chapterTitleEl) {
      this.chapterTitleEl.textContent = `${ch.num} · ${ch.title}`;
    }
    this.setCaptionText(ch.captions[0].text);
    this.barHost.querySelectorAll<HTMLButtonElement>('[data-chapter]').forEach((b) => {
      b.classList.toggle('is-active', Number(b.dataset.chapter) === this.chapterIdx);
    });
  }
}
