import { mountLidarWorkbench } from './workbenchUi';
import { BehindTheScenesModal } from './behindTheScenesModal';
import type { ShowcaseScenarioId } from '../engine/workbench';
import type { GraphicsBackend } from '../engine/rendererTypes';

const root = document.getElementById('demo-root')!;
const params = new URLSearchParams(window.location.search);
const ptsParam = Number(params.get('points'));
const initialPoints = Number.isFinite(ptsParam) && ptsParam >= 250_000 && ptsParam <= 10_000_000 ? ptsParam : 2_500_000;
const preferredBackend = params.get('backend') === 'webgpu' ? ('webgpu' as GraphicsBackend) : undefined;

let wbRef: ReturnType<typeof mountLidarWorkbench> | null = null;
const btsModal = new BehindTheScenesModal(() => wbRef);
(window as any).__btsModal = btsModal;

const wb = mountLidarWorkbench({
  container: root,
  fullscreen: true,
  initialPoints,
  preferredBackend,
  onOpenBehindTheScenes: () => btsModal.open('webgl-vs-webgpu'),
});
wbRef = wb;

const scenario = params.get('scenario') as ShowcaseScenarioId | null;
if (scenario) {
  wb.runShowcaseScenario(scenario);
}
