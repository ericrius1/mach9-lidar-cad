import { mountLidarWorkbench } from './workbenchUi';
import type { ShowcaseScenarioId } from '../engine/workbench';

const root = document.getElementById('demo-root')!;
const params = new URLSearchParams(window.location.search);
const ptsParam = Number(params.get('points'));
const initialPoints = Number.isFinite(ptsParam) && ptsParam >= 250_000 && ptsParam <= 10_000_000 ? ptsParam : 2_500_000;

const wb = mountLidarWorkbench({
  container: root,
  fullscreen: true,
  initialPoints,
});

const scenario = params.get('scenario') as ShowcaseScenarioId | null;
if (scenario) {
  wb.runShowcaseScenario(scenario);
}
