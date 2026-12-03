import type { AABB, Vec3 } from './math';
import type { HardwareProfileId } from './profiles';

export type RenderStyle = 'points' | 'surfels';

export type ColorMode =
  | 'solarpunk'
  | 'rgb'
  | 'plane-deviation'
  | 'elevation'
  | 'intensity'
  | 'classification';

export const ASPRS_CLASS = {
  UNCLASSIFIED: 1,
  GROUND: 2,
  VEGETATION: 5,
  BUILDING: 6,
  ROAD: 11,
  WIRE: 14,
  CURB: 17,
} as const;

/** Compact 3-bit index <-> ASPRS class LUT for 8 B/pt & 12 B/pt packed AN stream */
export const CLASS_INDEX_TO_ASPRS = [1, 2, 5, 6, 11, 14, 17, 1] as const;

export function asprsToClassIndex(cls: number): number {
  if (cls === 2) return 1;
  if (cls === 5) return 2;
  if (cls === 6) return 3;
  if (cls === 11) return 4;
  if (cls === 14) return 5;
  if (cls === 17) return 6;
  return 0;
}

export const ASPRS_CLASS_LABELS: Record<number, string> = {
  1: 'Unclassified / Landmark',
  2: 'Ground / Promenade',
  5: 'Vegetation / Canopy',
  6: 'Architecture / Rotunda',
  11: 'Road Surface',
  14: 'Cable / Overhead Wire',
  17: 'Curb / Retaining Edge',
};

export interface RenderConfig {
  renderStyle: RenderStyle;
  colorMode: ColorMode;
  edlEnabled: boolean;
  edlStrength: number;
  lodEnabled: boolean;
  hizEnabled: boolean;
  holeFillEnabled: boolean;
  simulateFloat32Jitter: boolean;
  utmOrigin: Vec3;
  sliceEnabled: boolean;
  sliceAxis: 'x' | 'y';
  slicePos: number;
  sliceHalfThick: number;
  clipEnabled: boolean;
  clipBox: AABB;
}

export interface GpuPassBreakdownMs {
  cull: number;
  depth: number;
  hiz: number;
  retestDepth: number;
  id: number;
  resolve: number;
}

export interface FrameTelemetry {
  profileId: HardwareProfileId;
  profileLabel: string;
  gpuName: string;
  renderStyle: RenderStyle;
  bytesPerPoint: number;
  hasSubgroups: boolean;
  hasWasmSimd: boolean;
  wasmActive: boolean;
  hizEnabled: boolean;
  isVirtual: boolean;
  canonicalPoints: number;
  cachedPages: number;
  maxCachePages: number;
  totalVirtualNodes: number;
  pagedInTotal: number;
  evictedTotal: number;
  pagesInPerSec: number;
  fps: number;
  frameMs: number;
  gpuPassMs: number;
  rawGpuPassMs: number;
  passMs: GpuPassBreakdownMs;
  lastPickMs: number;
  totalPoints: number;
  drawnPoints: number;
  visibleBatches: number;
  hizCulledBatches: number;
  totalBatches: number;
  farBatches: number;
  nearBatches: number;
  shardCount: number;
  vramMb: number;
  surfelCount: number;
  lodEnabled: boolean;
  genMs: number;
  isGenerating: boolean;
  genProgress: number;
}

export interface PickHit {
  pointIndex: number;
  position: Vec3;
  normal: Vec3;
  pointClass: number;
  pointIntensity: number;
  materialId: number;
  /** Effective quantization cell size in millimeters (~0.01 mm at 12 B/pt, ~1-5 mm in tiled 8 B/pt) */
  precisionMm: number;
  pickMs: number;
}

export interface GpuPointSample {
  xyz: number[];
  normals: number[];
  classes: number[];
  intensities: number[];
  count: number;
  queryMs: number;
}
