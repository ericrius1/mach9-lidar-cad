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
  WIRE: 14,
  ROAD: 11,
  CURB: 17,
} as const;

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

export interface FrameTelemetry {
  profileId: HardwareProfileId;
  profileLabel: string;
  gpuName: string;
  renderStyle: RenderStyle;
  fps: number;
  frameMs: number;
  gpuPassMs: number; // Real GPU timestamp query ms when supported, else -1
  lastPickMs: number;
  totalPoints: number;
  drawnPoints: number;
  visibleBatches: number;
  totalBatches: number;
  farBatches: number;
  nearBatches: number;
  shardCount: number;
  vramMb: number;
  surfelCount: number;
  lodEnabled: boolean;
  genMs: number;
  isGenerating: boolean;
  genProgress: number; // 0..1
}

export interface PickHit {
  pointIndex: number;
  position: Vec3;
  normal: Vec3;
  pointClass: number;
  pointIntensity: number;
  materialId: number;
  pickMs: number;
}

export interface GpuPointSample {
  xyz: number[]; // flat [x0,y0,z0, ...]
  normals: number[];
  classes: number[];
  intensities: number[];
  count: number;
  queryMs: number;
}
