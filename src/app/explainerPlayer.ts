import type { LidarCadWorkbench, ShowcaseScenarioId } from '../engine/workbench';

export interface ExplainerChapter {
  id: string;
  title: string;
  shortLabel: string;
  audioSrc: string;
  caption: string;
  scenario: ShowcaseScenarioId;
  durationSec: number;
}

export const EXPLAINER_CHAPTERS: ExplainerChapter[] = [
  {
    id: 'ch1-intro',
    title: 'Pure WebGPU: Up to 500M Stored Points',
    shortLabel: '1. 500M WebGPU',
    audioSrc: './audio/ch1-intro.mp3',
    caption:
      "Hi Mach9 team — I'm Eric Levin. You're looking at a live Pure WebGPU LiDAR-to-CAD engine built from scratch in TypeScript and WGSL, scaling from 10M points on Lite devices all the way up to 500 million genuinely stored 20-bit points across 8 gigabytes of sharded VRAM on desktop GPUs.",
    scenario: 'overview',
    durationSec: 17,
  },
  {
    id: 'ch2-culling',
    title: 'Schütz Adaptive Precision & Prefix LOD',
    shortLabel: '2. Compute & LOD',
    audioSrc: './audio/ch2-culling.mp3',
    caption:
      'We dropped WebGL2 completely in favor of a Schütz-style compute software rasterizer: 61,035 Morton-ordered batches undergo Gribb–Hartmann frustum culling on the GPU, fetching just 4 bytes per point in the distance and 8 bytes up close for 8-micrometer precision — with R3 low-discrepancy prefix LOD and early-Z atomic rejection.',
    scenario: 'viaduct',
    durationSec: 19,
  },
  {
    id: 'ch3-surfels',
    title: 'Unified Pipeline → 2D Gaussian Surfels',
    shortLabel: '3. 2D Surfels',
    audioSrc: './audio/ch3-surfels.mp3',
    caption:
      'One click switches the exact same sharded GPU point store into order-independent 2D Gaussian Surfels via EWA surface splatting — oriented to each point’s 16-bit octahedral normal, lit live with our Solarpunk twilight projection show, and ready to export as standard 3DGS PLY.',
    scenario: 'gaussian-surfels',
    durationSec: 16,
  },
  {
    id: 'ch4-precision',
    title: 'Float64 RTC vs. Naive Float32 Jitter',
    shortLabel: '4. UTM Precision',
    audioSrc: './audio/ch4-precision.mp3',
    caption:
      'At San Francisco NAD83 UTM Northing 4.18 million meters, raw 32-bit floats collapse onto a 25-centimeter staircase grid — watch the curb snap into bands here. Our camera-relative Float64 RTC projection plus 20-bit batch quantization eliminates jitter completely.',
    scenario: 'large-coords',
    durationSec: 16,
  },
  {
    id: 'ch5-cad',
    title: 'GPU Point Queries, RANSAC & Cross-Sections',
    shortLabel: '5. GPU CAD Tools',
    audioSrc: './audio/ch5-cad.mp3',
    caption:
      'Every CAD tool runs directly on the GPU point store with zero CPU cloud copies: zero-pass cursor picking reads a 9×9 window from the visibility G-buffer, while GPU radius queries feed Float64 Jacobi PCA curb snapping, RANSAC plane fitting with live ±60 mm heatmaps, and real-time cross-section slicing.',
    scenario: 'ransac-plane',
    durationSec: 18,
  },
  {
    id: 'ch6-deliverables',
    title: 'Hardware Profiles, Real .LAS & AutoCAD .DXF',
    shortLabel: '6. Profiles & DXF',
    audioSrc: './audio/ch6-deliverables.mp3',
    caption:
      'Auto-detected hardware profiles tune the exact same scene for Lite 10M, MacBook Air M5 50M, MacBook Pro M3 Max 150M, and RTX 5090 500M — and you can drag in a real LAS or PLY scan, export AutoCAD DXF in EPSG:26910, or open Behind the Scenes for diagrams and papers.',
    scenario: 'cross-section',
    durationSec: 17,
  },
];

const SPEEDS = [0.85, 1.0, 1.25, 1.5, 1.75, 2.0];

export class ExplainerPlayer {
  private mount: HTMLElement;
  private wb: LidarCadWorkbench;
  private audio: HTMLAudioElement;
  private captionBox: HTMLDivElement;
  private captionTitle: HTMLSpanElement;
  private captionText: HTMLParagraphElement;

  private chapterIdx = 0;
  private playing = false;
  private speed = 1.0;
  private captionsEnabled = true;
  private mutedByUrl: boolean;

  constructor(mount: HTMLElement, viewportContainer: HTMLElement, wb: LidarCadWorkbench) {
    this.mount = mount;
    this.wb = wb;
    this.mutedByUrl = new URLSearchParams(window.location.search).has('mute');
    this.audio = new Audio();
    this.audio.preload = 'none';
    this.audio.muted = this.mutedByUrl;

    this.mount.innerHTML = `
      <div class="exp-bar">
        <div class="exp-left">
          <button type="button" class="exp-play-btn" data-exp-play>
            <span data-exp-play-ico>▶</span>
            <span data-exp-play-lbl>Play Guided Walkthrough</span>
          </button>
          <div class="exp-chapters" role="tablist" aria-label="Walkthrough chapters">
            ${EXPLAINER_CHAPTERS.map(
              (c, i) => `<button type="button" class="exp-ch-btn ${i === 0 ? 'active' : ''}" data-exp-ch="${i}">${c.shortLabel}</button>`,
            ).join('')}
          </div>
        </div>
        <div class="exp-right">
          <label class="exp-speed">
            Speed
            <select data-exp-speed aria-label="Voiceover speed">
              ${SPEEDS.map((s) => `<option value="${s}" ${s === 1 ? 'selected' : ''}>${s}×</option>`).join('')}
            </select>
          </label>
          <button type="button" class="exp-cc-btn active" data-exp-cc title="Toggle closed captions">CC</button>
        </div>
      </div>
    `;

    // Closed-caption overlay pinned softly above the viewport bottom telemetry bar
    this.captionBox = document.createElement('div');
    this.captionBox.className = 'exp-caption-overlay';
    this.captionBox.hidden = true;
    this.captionBox.innerHTML = `
      <div class="exp-caption-head">
        <span class="exp-caption-tag" data-cap-title></span>
        <button type="button" class="exp-caption-close" data-cap-close aria-label="Hide captions">✕</button>
      </div>
      <p class="exp-caption-text" data-cap-text></p>
    `;
    viewportContainer.appendChild(this.captionBox);
    this.captionTitle = this.captionBox.querySelector<HTMLSpanElement>('[data-cap-title]')!;
    this.captionText = this.captionBox.querySelector<HTMLParagraphElement>('[data-cap-text]')!;

    this.mount.querySelector('[data-exp-play]')?.addEventListener('click', () => {
      if (this.playing) this.pause();
      else this.playChapter(this.chapterIdx);
    });

    this.mount.querySelectorAll<HTMLButtonElement>('[data-exp-ch]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.playChapter(Number(btn.dataset.expCh));
      });
    });

    const speedSel = this.mount.querySelector<HTMLSelectElement>('[data-exp-speed]')!;
    speedSel.addEventListener('change', () => {
      this.speed = Number(speedSel.value) || 1.0;
      this.audio.playbackRate = this.speed;
    });

    const ccBtn = this.mount.querySelector<HTMLButtonElement>('[data-exp-cc]')!;
    ccBtn.addEventListener('click', () => {
      this.captionsEnabled = !this.captionsEnabled;
      ccBtn.classList.toggle('active', this.captionsEnabled);
      this.captionBox.hidden = !this.playing || !this.captionsEnabled;
    });

    this.captionBox.querySelector('[data-cap-close]')?.addEventListener('click', () => {
      this.captionsEnabled = false;
      ccBtn.classList.remove('active');
      this.captionBox.hidden = true;
    });

    this.audio.addEventListener('ended', () => {
      if (!this.playing) return;
      if (this.chapterIdx + 1 < EXPLAINER_CHAPTERS.length) {
        this.playChapter(this.chapterIdx + 1);
      } else {
        this.pause();
      }
    });
  }

  playChapter(index: number): void {
    this.chapterIdx = Math.max(0, Math.min(EXPLAINER_CHAPTERS.length - 1, index));
    const ch = EXPLAINER_CHAPTERS[this.chapterIdx];
    this.playing = true;
    this.updateUi();

    void this.wb.runShowcaseScenario(ch.scenario);

    this.captionTitle.textContent = `${ch.shortLabel} · ${ch.title}`;
    this.captionText.textContent = ch.caption;
    this.captionBox.hidden = !this.captionsEnabled;

    if (!this.mutedByUrl) {
      this.audio.src = ch.audioSrc;
      this.audio.playbackRate = this.speed;
      void this.audio.play().catch(() => {
        // Autoplay or audio unavailable: captions still stay visible cleanly!
      });
    }
  }

  pause(): void {
    this.playing = false;
    this.audio.pause();
    this.captionBox.hidden = true;
    this.updateUi();
  }

  private updateUi(): void {
    const ico = this.mount.querySelector('[data-exp-play-ico]')!;
    const lbl = this.mount.querySelector('[data-exp-play-lbl]')!;
    ico.textContent = this.playing ? '❚❚' : '▶';
    lbl.textContent = this.playing ? 'Pause Walkthrough' : 'Play Guided Walkthrough';
    this.mount.querySelectorAll<HTMLButtonElement>('[data-exp-ch]').forEach((btn, idx) => {
      btn.classList.toggle('active', idx === this.chapterIdx);
    });
  }
}
