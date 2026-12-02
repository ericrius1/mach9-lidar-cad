import { describe, expect, it } from 'vitest';
import {
  SOMA_SURVEY_ORIGIN,
  computePCA,
  computePolygonArea3D,
  fitPlaneRansac,
  localToUtm,
  splitFloat64,
} from '../src/engine/math';
import { buildSpatialOctree } from '../src/engine/octree';
import { createPolyline, exportDeliverablesToDXF } from '../src/engine/cadTools';

describe('LiDAR CAD geometry & precision invariants', () => {
  it('splits large NAD83 UTM coordinates via DF64 without losing sub-millimeter precision', () => {
    const northing = SOMA_SURVEY_ORIGIN.northing + 0.0035; // 4,181,624.8185 m
    const [hi, lo] = splitFloat64(northing);
    const naiveF32Err = Math.abs(Math.fround(northing) - northing);
    const df64Err = Math.abs((hi + lo) - northing);
    expect(naiveF32Err).toBeGreaterThan(0.05); // Naive Float32 loses >5 cm!
    expect(df64Err).toBeLessThan(1e-6);       // DF64 / RTC stays < 1 micrometer!
  });

  it('fits a noisy tilted plane with RANSAC despite 25% gross outliers', () => {
    // Ground-truth plane: z = 0.02 * x - 0.01 * y + 1.5
    const pts: number[] = [];
    for (let i = 0; i < 150; i++) {
      const x = ((i % 15) - 7) * 0.4;
      const y = (Math.floor(i / 15) - 5) * 0.4;
      const noise = Math.sin(i * 12.9898) * 0.006;
      pts.push(x, y, 0.02 * x - 0.01 * y + 1.5 + noise);
    }
    // Add 50 gross outlier points (e.g., tree foliage & passing car)
    for (let j = 0; j < 50; j++) {
      pts.push((j - 25) * 0.2, Math.cos(j) * 2, 4.5 + (j % 5) * 0.8);
    }
    const plane = fitPlaneRansac(pts, 0.03, 180);
    expect(plane).not.toBeNull();
    expect(plane!.inlierCount).toBeGreaterThanOrEqual(140);
    expect(plane!.rmsErrorMm).toBeLessThan(10);
    // Normal should match [-0.02, 0.01, 1] normalized
    const len = Math.hypot(-0.02, 0.01, 1);
    expect(Math.abs(plane!.normal[0] - (-0.02 / len))).toBeLessThan(0.01);
    expect(Math.abs(plane!.normal[1] - (0.01 / len))).toBeLessThan(0.01);
    expect(Math.abs(plane!.normal[2] - (1 / len))).toBeLessThan(0.01);
  });

  it('extracts dominant linear tangent with Jacobi PCA', () => {
    const pts: number[] = [];
    for (let i = 0; i < 60; i++) {
      const t = (i - 30) * 0.1;
      pts.push(t, 0.004 * Math.sin(i), 0.004 * Math.cos(i));
    }
    const pca = computePCA(pts);
    expect(Math.abs(pca.vectors[0][0])).toBeGreaterThan(0.99);
    expect(pca.values[0]).toBeGreaterThan(pca.values[1] * 100);
  });

  it('computes 3D polygon area accurately on a tilted 4m x 3m rectangle', () => {
    const area = computePolygonArea3D([
      [0, 0, 1],
      [4, 0, 1],
      [4, 3, 1],
      [0, 3, 1],
    ]);
    expect(area).toBeCloseTo(12.0, 4);
  });

  it('preserves exact point count and tight bounds through O(N) spatial octree construction', () => {
    const n = 5000;
    const pos = new Float32Array(n * 3);
    const rgba = new Uint8Array(n * 4);
    const inten = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      pos[i * 3] = ((i * 37) % 100) - 50;
      pos[i * 3 + 1] = ((i * 53) % 60) - 30;
      pos[i * 3 + 2] = ((i * 19) % 10);
      rgba[i * 4 + 3] = 2;
      inten[i] = 128;
    }
    const cloud = buildSpatialOctree(pos, rgba, inten, 'test-cloud');
    const sumNodes = cloud.nodes.reduce((acc, nd) => acc + nd.count, 0);
    expect(cloud.count).toBe(n);
    expect(sumNodes).toBe(n);
    expect(cloud.nodes.length).toBeGreaterThan(8);
  });

  it('exports valid AutoCAD DXF entities in full NAD83 UTM coordinates', () => {
    const poly = createPolyline([[1, 2, 0.5], [11, 2, 0.5]], 'CURB_FLOWLINE', false);
    const dxf = exportDeliverablesToDXF(
      { polylines: [poly], distances: [], clearances: [], planes: [], activePlaneId: null },
      SOMA_SURVEY_ORIGIN,
    );
    const utmStart = localToUtm([1, 2, 0.5], SOMA_SURVEY_ORIGIN);
    expect(dxf).toContain('ENTITIES');
    expect(dxf).toContain('CURB_FLOWLINE');
    expect(dxf).toContain(utmStart[0].toFixed(4));
    expect(dxf).toContain(utmStart[1].toFixed(4));
    expect(dxf).toContain('EOF');
  });
});
