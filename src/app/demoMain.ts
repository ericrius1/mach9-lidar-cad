import { mountLidarWorkbench } from './workbenchUi';
import { BehindTheScenesModal } from './behindTheScenesModal';
import type { ShowcaseScenarioId } from '../engine/workbench';
import type { HardwareProfileId } from '../engine/profiles';
import { HARDWARE_PROFILES } from '../engine/profiles';

const root = document.getElementById('demo-root')!;
const params = new URLSearchParams(window.location.search);
const profParam = params.get('profile') as HardwareProfileId | null;
const initialProfile = profParam && profParam in HARDWARE_PROFILES ? profParam : undefined;

let wbRef: ReturnType<typeof mountLidarWorkbench> | null = null;
const btsModal = new BehindTheScenesModal(() => wbRef);
(window as unknown as { __btsModal?: BehindTheScenesModal }).__btsModal = btsModal;

const wb = mountLidarWorkbench({
  container: root,
  fullscreen: true,
  initialProfile,
  onOpenBehindTheScenes: () => btsModal.open('architecture'),
});
wbRef = wb;

const scenario = params.get('scenario') as ShowcaseScenarioId | null;
if (scenario) {
  setTimeout(() => {
    void wb.runShowcaseScenario(scenario);
  }, 450);
}
