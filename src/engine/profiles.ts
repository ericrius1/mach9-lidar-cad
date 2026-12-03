export type HardwareProfileId = 'lite' | 'air-m5' | 'm3-max' | 'pc-ultra' | 'pc-titan' | 'virtual-5b';

export interface HardwareProfile {
  id: HardwareProfileId;
  label: string;
  shortLabel: string;
  deviceTag: string;
  targetPoints: number;
  fallbackPoints: number;
  /** 12 B/pt = Phi(4B) + Plo(4B) + AN(4B) (20-bit ~8 µm); 8 B/pt = Phi(4B) + AN(4B) (10-bit batch-relative) */
  bytesPerPoint: 8 | 12;
  /** When true, streams a 5.0B canonical HLOD octree through a bounded GPU LRU VRAM page cache */
  isVirtual?: boolean;
  /** Maximum resident LRU cache slots (8,192 pts/slot) on flagship GPUs; scales down on smaller GPUs */
  maxVirtualCacheSlots?: number;
  maxSurfels: number;
  estimatedVramGb: number;
  lodDensity: number;
  highQualityLagoon: boolean;
  description: string;
}

export const BATCH_SIZE = 8192; // 1 << 13 points per batch / octree page

export const HARDWARE_PROFILES: Record<HardwareProfileId, HardwareProfile> = {
  lite: {
    id: 'lite',
    label: 'Lite · 10M pts',
    shortLabel: 'Lite 10M',
    deviceTag: 'Phone / Integrated WebGPU',
    targetPoints: 10_000_000,
    fallbackPoints: 5_000_000,
    bytesPerPoint: 12,
    maxSurfels: 220_000,
    estimatedVramGb: 0.12,
    lodDensity: 0.85,
    highQualityLagoon: false,
    description: '10M stored 20-bit points (115 MB VRAM, 12 B/pt) — smooth on phones, tablets & integrated GPUs.',
  },
  'air-m5': {
    id: 'air-m5',
    label: 'Air M5 · 50M pts',
    shortLabel: 'Air M5 50M',
    deviceTag: 'MacBook Air M5 (Balanced)',
    targetPoints: 50_000_000,
    fallbackPoints: 25_000_000,
    bytesPerPoint: 12,
    maxSurfels: 650_000,
    estimatedVramGb: 0.57,
    lodDensity: 1.15,
    highQualityLagoon: false,
    description: '50M stored 20-bit points (572 MB unified memory, 12 B/pt) — tuned for MacBook Air M5 & thin laptops.',
  },
  'm3-max': {
    id: 'm3-max',
    label: 'M3 Max · 150M pts',
    shortLabel: 'M3 Max 150M',
    deviceTag: 'MacBook Pro M3 Max (High)',
    targetPoints: 150_000_000,
    fallbackPoints: 100_000_000,
    bytesPerPoint: 12,
    maxSurfels: 1_500_000,
    estimatedVramGb: 1.72,
    lodDensity: 1.45,
    highQualityLagoon: true,
    description: '150M stored 20-bit points (1.68 GiB unified memory, 12 B/pt) — Apple Silicon Pro/Max & workstation tier.',
  },
  'pc-ultra': {
    id: 'pc-ultra',
    label: 'PC Ultra · 500M pts',
    shortLabel: 'Ultra 500M',
    deviceTag: 'Desktop RTX 5090 / 4090',
    targetPoints: 500_000_000,
    fallbackPoints: 250_000_000,
    bytesPerPoint: 12,
    maxSurfels: 3_000_000,
    estimatedVramGb: 5.60,
    lodDensity: 1.75,
    highQualityLagoon: true,
    description: '500M stored 20-bit points (5.59 GiB VRAM, 12 B/pt, 61,035 batches) — fast desktop default with sub-10 µm precision.',
  },
  'pc-titan': {
    id: 'pc-titan',
    label: 'Titan · 2.0B pts',
    shortLabel: 'Titan 2.0B',
    deviceTag: 'RTX 5090 (32 GB VRAM · 8 B/pt)',
    targetPoints: 2_000_000_000,
    fallbackPoints: 1_000_000_000,
    bytesPerPoint: 8,
    maxSurfels: 3_500_000,
    estimatedVramGb: 14.90,
    lodDensity: 1.85,
    highQualityLagoon: true,
    description: '2.0 BILLION genuinely resident points (14.9 GiB VRAM, 8 B/pt compressed SoA, 244,141 batches, 15 shards) — flagship RTX 5090 stress tier.',
  },
  'virtual-5b': {
    id: 'virtual-5b',
    label: 'Virtual Octree · 5.0B pts',
    shortLabel: '5.0B Octree',
    deviceTag: '4-District HLOD + GPU LRU Cache',
    targetPoints: 5_000_000_000,
    fallbackPoints: 5_000_000_000,
    bytesPerPoint: 8,
    isVirtual: true,
    maxVirtualCacheSlots: 131_072, // Up to 1.07B cached points (8.0 GiB) on RTX 5090; scales down to 16M..537M on smaller GPUs
    maxSurfels: 3_500_000,
    estimatedVramGb: 8.00,
    lodDensity: 1.75,
    highQualityLagoon: true,
    description: '5.0 BILLION canonical points across a 4-district Solarpunk Bayfront (610K HLOD octree pages) streamed through an adaptive GPU LRU VRAM page cache.',
  },
};

export const PROFILE_ORDER: HardwareProfileId[] = ['lite', 'air-m5', 'm3-max', 'pc-ultra', 'pc-titan', 'virtual-5b'];

export interface DetectedGpuInfo {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
  displayLabel: string;
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  hasTimestampQuery: boolean;
  hasSubgroups: boolean;
  recommendedProfile: HardwareProfileId;
}

export function detectHardwareProfile(adapter: GPUAdapter): DetectedGpuInfo {
  const info = (adapter as unknown as { info?: GPUAdapterInfo }).info;
  const vendor = (info?.vendor ?? '').toLowerCase();
  const architecture = (info?.architecture ?? '').toLowerCase();
  const device = (info?.device ?? '').toLowerCase();
  const description = (info?.description ?? '').toLowerCase();
  const combined = `${vendor} ${architecture} ${device} ${description}`;

  const maxBufferSize = adapter.limits.maxBufferSize;
  const maxStorageBufferBindingSize = adapter.limits.maxStorageBufferBindingSize;
  const hasTimestampQuery = adapter.features.has('timestamp-query');
  const hasSubgroups = adapter.features.has('subgroups' as GPUFeatureName);

  let recommendedProfile: HardwareProfileId = 'air-m5';

  const isFlagshipDesktop =
    /5090|4090|5080|4080|3090|7900|a6000|rtx 6000|l40|blackwell|ada lovelace/.test(combined) ||
    (vendor.includes('nvidia') && maxBufferSize >= 2_000_000_000);

  const isAppleMaxOrUltra = /apple/.test(combined) && /max|ultra/.test(combined);
  const isAppleProOrSilicon =
    /apple/.test(combined) || (typeof navigator !== 'undefined' && /Macintosh/.test(navigator.userAgent));

  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
  const isMobileTouch =
    /Android|iPhone|iPad|iPod|Mobile/i.test(ua) ||
    (typeof navigator !== 'undefined' &&
      navigator.maxTouchPoints > 1 &&
      typeof window !== 'undefined' &&
      Math.min(window.screen.width, window.screen.height) <= 920);

  const isLowTier =
    isMobileTouch ||
    /intel|llvmpipe|swiftshader|basic render|adreno|mali|powervr/.test(combined) ||
    maxStorageBufferBindingSize < 256 * 1024 * 1024;

  if (isLowTier) {
    recommendedProfile = 'lite';
  } else if (isFlagshipDesktop) {
    recommendedProfile = 'pc-ultra';
  } else if (isAppleMaxOrUltra) {
    recommendedProfile = 'm3-max';
  } else if (isAppleProOrSilicon) {
    const cores = typeof navigator !== 'undefined' ? (navigator.hardwareConcurrency || 8) : 8;
    recommendedProfile = cores >= 14 ? 'm3-max' : 'air-m5';
  } else if (vendor.includes('nvidia') || vendor.includes('amd')) {
    recommendedProfile = maxBufferSize >= 1_000_000_000 ? 'm3-max' : 'air-m5';
  }

  const prettyDesc =
    info?.description ||
    info?.device ||
    (info?.vendor ? `${info.vendor} ${info.architecture || 'GPU'}` : 'WebGPU Adapter');

  return {
    vendor: info?.vendor ?? 'unknown',
    architecture: info?.architecture ?? '',
    device: info?.device ?? '',
    description: info?.description ?? '',
    displayLabel: prettyDesc.trim(),
    maxBufferSize,
    maxStorageBufferBindingSize,
    hasTimestampQuery,
    hasSubgroups,
    recommendedProfile,
  };
}

/**
 * Safely probes whether the GPU can allocate `totalBytes` across sharded buffers without crashing,
 * using WebGPU's `out-of-memory` error scope.
 */
export async function probeVramAllocation(
  device: GPUDevice,
  totalBytes: number,
  shardBytes: number,
): Promise<boolean> {
  const numChunks = Math.ceil(totalBytes / shardBytes);
  const testBufs: GPUBuffer[] = [];
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  let ok = true;
  try {
    for (let i = 0; i < numChunks; i++) {
      const sz = Math.min(shardBytes, totalBytes - i * shardBytes);
      if (sz <= 0) break;
      const b = device.createBuffer({
        label: `vram-probe-${i}`,
        size: Math.max(16, (sz + 15) & ~15),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      testBufs.push(b);
    }
  } catch {
    ok = false;
  }
  const valErr = await device.popErrorScope();
  const oomErr = await device.popErrorScope();
  for (const b of testBufs) b.destroy();
  return ok && !valErr && !oomErr;
}
