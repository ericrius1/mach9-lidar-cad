import type { AABB, ConstructionPlane, Vec3 } from './math';
import type { PointCloudData } from './octree';
import type { CadCamera } from './camera';
import type { CadDocument } from './cadTools';

export type GraphicsBackend = 'webgl2' | 'webgpu';

export type ColorMode = 'rgb' | 'elevation' | 'intensity' | 'classification' | 'plane-deviation';

export interface RenderConfig {
  colorMode: ColorMode;
  pointSize: number;
  pointBudget: number;
  edlEnabled: boolean;
  edlStrength: number;
  edlRadius: number;
  simulateFloat32Jitter: boolean;
  utmOrigin: Vec3;
  clipEnabled: boolean;
  clipInvert: boolean;
  clipBox: AABB;
  sliceEnabled: boolean;
  sliceAxis: 'x' | 'y';
  slicePos: number;
  sliceHalfThick: number;
  showOctreeBounds: boolean;
  classMask: number;
}

export interface FrameTelemetry {
  backend: GraphicsBackend;
  backendDetail: string;
  fps: number;
  frameMs: number;
  lastPickMs: number;
  drawnPoints: number;
  totalPoints: number;
  visibleNodes: number;
  culledNodes: number;
  vramMb: number;
  hasEdl: boolean;
  gpuGenerated: boolean;
  maxSupportedPoints: number;
}

export interface PickHit {
  pointIndex: number;
  position: Vec3;
  pointClass: number;
  pointIntensity: number;
  pickMs: number;
}

export interface IPointCloudRenderer {
  readonly backend: GraphicsBackend;
  readonly canvas: HTMLCanvasElement;
  readonly maxSupportedPoints: number;
  uploadPointCloud(cloud: PointCloudData): void;
  generateGpuPointCloud?(targetPoints: number): Promise<{ count: number; genMs: number; vramMb: number }>;
  render(
    camera: CadCamera,
    config: RenderConfig,
    doc: CadDocument,
    activeDraftPoints: Vec3[],
    hoverSnapPos: Vec3 | null,
    activePlane: ConstructionPlane | null,
  ): FrameTelemetry;
  pickAt(clientOffsetX: number, clientOffsetY: number, camera: CadCamera, config: RenderConfig): PickHit | null;
  pickAtAsync?(clientOffsetX: number, clientOffsetY: number, camera: CadCamera, config: RenderConfig): Promise<PickHit | null>;
  dispose?(): void;
}
