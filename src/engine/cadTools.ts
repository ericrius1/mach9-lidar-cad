import {
  type ConstructionPlane,
  type SurveyOrigin,
  type Vec3,
  computeAzimuthDeg,
  computePCA,
  computePolygonArea3D,
  dist3,
  dot3,
  localToUtm,
  projectPointToPlane,
  scale3,
  sub3,
  add3,
} from './math';
import { type PointCloudData, queryPointsInRadius } from './octree';
import { ASPRS_CLASS, type GpuPointSample } from './rendererTypes';
import { getWasmCoreSync } from './wasmCore';

export type CadTool =
  | 'inspect'
  | 'measure-dist'
  | 'measure-clearance'
  | 'draft-polyline'
  | 'measure-area'
  | 'plane-ransac'
  | 'plane-3pt';

export type SnapMode =
  | 'nearest'
  | 'surface-denoise'
  | 'curb-edge'
  | 'plane-lock'
  | 'cad-vertex';

export type CadLayerName =
  | 'CURB_FLOWLINE'
  | 'CURB_TOP'
  | 'LANE_CENTER'
  | 'BUILDING_FACE'
  | 'UTILITY_WIRE';

export const CAD_LAYER_COLORS: Record<CadLayerName, string> = {
  CURB_FLOWLINE: '#38bdf8',
  CURB_TOP: '#22d3ee',
  LANE_CENTER: '#facc15',
  BUILDING_FACE: '#f97316',
  UTILITY_WIRE: '#c084fc',
};

export interface SnapResult {
  position: Vec3;
  rawPosition: Vec3;
  modeUsed: SnapMode;
  confidence: number; // 0..1
  detail: string;
  pointIndex: number;
  pointClass: number;
  pointIntensity: number;
  deltaMm: number; // adjustment from raw noisy LiDAR return
  precisionMm?: number; // effective quantization cell size in mm
}

export interface CadPolyline {
  id: string;
  layer: CadLayerName;
  closed: boolean;
  points: Vec3[];
  totalLengthM: number;
  areaM2?: number;
}

export interface DistanceMeasurement {
  id: string;
  a: Vec3;
  b: Vec3;
  slopeDistM: number;
  horizDistM: number;
  deltaZM: number;
  gradePct: number;
  azimuthDeg: number;
}

export interface ClearanceMeasurement {
  id: string;
  topPoint: Vec3;
  groundPoint: Vec3;
  clearanceM: number;
  clearanceFt: number;
  status: 'PASS' | 'WARN';
}

export interface CadDocument {
  polylines: CadPolyline[];
  distances: DistanceMeasurement[];
  clearances: ClearanceMeasurement[];
  planes: ConstructionPlane[];
  activePlaneId: string | null;
}

/**
 * CAD-Grade Noise-Robust Snapping Engine:
 * Takes a GPU-picked raw LiDAR point and refines it according to the active SnapMode:
 * - `nearest`: exact GPU-picked LiDAR return
 * - `surface-denoise`: local PCA plane fit on r=0.28m neighborhood; projects pick onto denoised surface
 * - `curb-edge`: local curb-step & PCA linearity detector locking onto crisp gutter flowlines / top-of-curb edges
 * - `plane-lock`: strict orthogonal projection onto active Construction Plane
 * - `cad-vertex`: magnetic snap to existing drafted CAD vertices and segment midpoints
 */
export function resolveCadSnap(
  cloud: PointCloudData,
  rawPos: Vec3,
  pointIndex: number,
  snapMode: SnapMode,
  doc: CadDocument,
  activePlane: ConstructionPlane | null,
): SnapResult {
  const cls = pointIndex >= 0 && pointIndex < cloud.count ? cloud.rgba[pointIndex * 4 + 3] : 1;
  const inten = pointIndex >= 0 && pointIndex < cloud.count ? cloud.intensity[pointIndex] : 128;

  // Always check magnetic CAD vertex/midpoint snap first if in cad-vertex mode (or very close within 0.22 m)
  const vertexThreshold = snapMode === 'cad-vertex' ? 0.85 : 0.22;
  let bestVertex: Vec3 | null = null;
  let bestVertexDist = vertexThreshold;
  let vertexKind = 'Vertex';

  for (const poly of doc.polylines) {
    for (let i = 0; i < poly.points.length; i++) {
      const d = dist3(rawPos, poly.points[i]);
      if (d < bestVertexDist) {
        bestVertexDist = d;
        bestVertex = poly.points[i];
        vertexKind = `${poly.layer} Vertex`;
      }
      if (i + 1 < poly.points.length) {
        const mid: Vec3 = [
          (poly.points[i][0] + poly.points[i + 1][0]) * 0.5,
          (poly.points[i][1] + poly.points[i + 1][1]) * 0.5,
          (poly.points[i][2] + poly.points[i + 1][2]) * 0.5,
        ];
        const dm = dist3(rawPos, mid);
        if (dm < bestVertexDist) {
          bestVertexDist = dm;
          bestVertex = mid;
          vertexKind = `${poly.layer} Midpoint`;
        }
      }
    }
  }

  if (bestVertex && (snapMode === 'cad-vertex' || bestVertexDist < 0.22)) {
    return {
      position: [...bestVertex],
      rawPosition: rawPos,
      modeUsed: 'cad-vertex',
      confidence: 1.0,
      detail: `Snapped to ${vertexKind}`,
      pointIndex,
      pointClass: cls,
      pointIntensity: inten,
      deltaMm: dist3(rawPos, bestVertex) * 1000,
    };
  }

  if (snapMode === 'plane-lock' && activePlane) {
    const projected = projectPointToPlane(rawPos, activePlane);
    return {
      position: projected,
      rawPosition: rawPos,
      modeUsed: 'plane-lock',
      confidence: 1.0,
      detail: `Projected to ${activePlane.name}`,
      pointIndex,
      pointClass: cls,
      pointIntensity: inten,
      deltaMm: dist3(rawPos, projected) * 1000,
    };
  }

  if (snapMode === 'surface-denoise') {
    const { xyz } = queryPointsInRadius(cloud, rawPos, 0.30, 180);
    if (xyz.length >= 18) {
      const pca = computePCA(xyz);
      const normal = pca.vectors[2];
      // Project raw pick onto local denoised PCA surface plane
      const d = dot3(sub3(rawPos, pca.centroid), normal);
      const denoised = sub3(rawPos, scale3(normal, d));
      return {
        position: denoised,
        rawPosition: rawPos,
        modeUsed: 'surface-denoise',
        confidence: 0.94,
        detail: `PCA Denoised (${xyz.length / 3} pts, Δ${(Math.abs(d) * 1000).toFixed(1)} mm)`,
        pointIndex,
        pointClass: cls,
        pointIntensity: inten,
        deltaMm: Math.abs(d) * 1000,
      };
    }
  }

  if (snapMode === 'curb-edge') {
    const { xyz } = queryPointsInRadius(cloud, rawPos, 0.42, 260);
    const n = Math.floor(xyz.length / 3);
    if (n >= 16) {
      // Detect vertical curb-face breakline by splitting low (gutter) vs high (top-of-curb) strata
      let minZ = Infinity, maxZ = -Infinity;
      for (let i = 0; i < n; i++) {
        const z = xyz[i * 3 + 2];
        if (z < minZ) minZ = z;
        if (z > maxZ) maxZ = z;
      }
      const zSpan = maxZ - minZ;

      if (zSpan > 0.08 && zSpan < 0.45) {
        // Isolate points along the vertical curb transition band
        const zMid = minZ + zSpan * 0.5;
        const band: number[] = [];
        for (let i = 0; i < n; i++) {
          const z = xyz[i * 3 + 2];
          if (Math.abs(z - zMid) <= zSpan * 0.34) {
            band.push(xyz[i * 3], xyz[i * 3 + 1], z);
          }
        }
        if (band.length >= 12) {
          const pca = computePCA(band);
          const lineDir = pca.vectors[0]; // dominant edge direction
          const t = dot3(sub3(rawPos, pca.centroid), lineDir);
          const onLine = add3(pca.centroid, scale3(lineDir, t));
          // Snap Z cleanly to top-of-curb or gutter flowline depending on cursor height
          const snapToTop = rawPos[2] > zMid;
          const edgePt: Vec3 = [onLine[0], onLine[1], snapToTop ? maxZ - 0.008 : minZ + 0.008];
          return {
            position: edgePt,
            rawPosition: rawPos,
            modeUsed: 'curb-edge',
            confidence: 0.96,
            detail: snapToTop
              ? `PCA Curb Top Edge (ΔZ ${(zSpan * 100).toFixed(1)} cm)`
              : `PCA Gutter Flowline (ΔZ ${(zSpan * 100).toFixed(1)} cm)`,
            pointIndex,
            pointClass: cls,
            pointIntensity: inten,
            deltaMm: dist3(rawPos, edgePt) * 1000,
          };
        }
      }

      // Otherwise check PCA linearity for wires/poles/roof edges
      const pca = computePCA(xyz);
      const linearity = (pca.values[0] - pca.values[1]) / Math.max(1e-9, pca.values[0]);
      if (linearity > 0.62) {
        const lineDir = pca.vectors[0];
        const t = dot3(sub3(rawPos, pca.centroid), lineDir);
        const onLine = add3(pca.centroid, scale3(lineDir, t));
        return {
          position: onLine,
          rawPosition: rawPos,
          modeUsed: 'curb-edge',
          confidence: linearity,
          detail: `PCA Linear Feature (linearity ${(linearity * 100).toFixed(0)}%)`,
          pointIndex,
          pointClass: cls,
          pointIntensity: inten,
          deltaMm: dist3(rawPos, onLine) * 1000,
        };
      }
    }
  }

  return {
    position: [...rawPos],
    rawPosition: rawPos,
    modeUsed: 'nearest',
    confidence: 0.85,
    detail: 'Raw LiDAR Return',
    pointIndex,
    pointClass: cls,
    pointIntensity: inten,
    deltaMm: 0,
  };
}

export function createDistanceMeasurement(a: Vec3, b: Vec3): DistanceMeasurement {
  const slopeDistM = dist3(a, b);
  const horizDistM = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const deltaZM = b[2] - a[2];
  const gradePct = horizDistM > 1e-4 ? (deltaZM / horizDistM) * 100 : 0;
  const azimuthDeg = computeAzimuthDeg(a, b);
  return {
    id: `dist-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    a,
    b,
    slopeDistM,
    horizDistM,
    deltaZM,
    gradePct,
    azimuthDeg,
  };
}

/**
 * Overhead wire / bridge vertical clearance computation:
 * Given a picked high point (wire / signal mast), queries ground/roadway points in a
 * vertical cylinder directly beneath it to compute exact civil vertical clearance.
 */
export function computeVerticalClearance(cloud: PointCloudData, topPoint: Vec3): ClearanceMeasurement {
  const groundClasses = new Set<number>([ASPRS_CLASS.GROUND, ASPRS_CLASS.ROAD, ASPRS_CLASS.CURB]);
  // Search cylinder beneath topPoint by probing at estimated ground elevation
  let bestGroundZ = Infinity;
  let found = false;

  for (let probeZ = topPoint[2] - 2.0; probeZ >= cloud.bounds.min[2] - 0.5; probeZ -= 2.2) {
    const { xyz } = queryPointsInRadius(cloud, [topPoint[0], topPoint[1], probeZ], 1.4, 400, groundClasses);
    for (let i = 0; i < xyz.length; i += 3) {
      const dx = xyz[i] - topPoint[0];
      const dy = xyz[i + 1] - topPoint[1];
      if (dx * dx + dy * dy <= 0.65 * 0.65) {
        if (xyz[i + 2] < bestGroundZ) {
          bestGroundZ = xyz[i + 2];
          found = true;
        }
      }
    }
  }

  const groundZ = found ? bestGroundZ : cloud.bounds.min[2] + 0.1;
  const groundPoint: Vec3 = [topPoint[0], topPoint[1], groundZ];
  const clearanceM = Math.max(0, topPoint[2] - groundZ);
  const clearanceFt = clearanceM * 3.28084;
  return {
    id: `clr-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    topPoint,
    groundPoint,
    clearanceM,
    clearanceFt,
    status: clearanceM >= 5.5 ? 'PASS' : 'WARN', // CA DOT minimum roadway clearance ~5.5 m (18 ft)
  };
}

export function createPolyline(points: Vec3[], layer: CadLayerName, closed = false): CadPolyline {
  let len = 0;
  for (let i = 0; i < points.length - 1; i++) len += dist3(points[i], points[i + 1]);
  if (closed && points.length > 2) len += dist3(points[points.length - 1], points[0]);
  return {
    id: `poly-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    layer,
    closed,
    points: points.map((p) => [...p] as Vec3),
    totalLengthM: len,
    areaM2: closed ? computePolygonArea3D(points) : undefined,
  };
}

/**
 * Seed a realistic initial CAD survey deliverable set on the SoMa corridor so first-time
 * visitors immediately see drafted curb lines, roadway width measurement, and wire clearance!
 */
export function createInitialSurveyDeliverables(cloud: PointCloudData): CadDocument {
  const sampleCurbN: Vec3[] = [
    [-34, 7.0, -0.55],
    [-22, 7.0, -0.40],
    [-10.1, 7.0, -0.26],
  ].map((p) => snapZFromCloud(cloud, p as Vec3, 0.5, true));

  const sampleCurbS: Vec3[] = [
    [10.2, -7.0, -0.02],
    [22.0, -7.0, 0.13],
    [34.0, -7.0, 0.27],
  ].map((p) => snapZFromCloud(cloud, p as Vec3, 0.5, true));

  const roadWidthA = snapZFromCloud(cloud, [-18, -7.0, -0.35], 0.5, false);
  const roadWidthB = snapZFromCloud(cloud, [-18, 7.0, -0.35], 0.5, false);

  // Pick actual wire mid-span point above roadway at x=24, y=0 for real clearance
  const wireTop = snapZFromCloud(cloud, [24.0, 0.0, 6.7], 1.2, false, new Set([ASPRS_CLASS.WIRE]));
  const clearance = computeVerticalClearance(cloud, wireTop);

  return {
    polylines: [
      createPolyline(sampleCurbN, 'CURB_TOP', false),
      createPolyline(sampleCurbS, 'CURB_FLOWLINE', false),
    ],
    distances: [createDistanceMeasurement(roadWidthA, roadWidthB)],
    clearances: [clearance],
    planes: [],
    activePlaneId: null,
  };
}

function snapZFromCloud(
  cloud: PointCloudData,
  approx: Vec3,
  radius: number,
  useMaxZ: boolean,
  clsFilter?: Set<number>,
): Vec3 {
  const { xyz } = queryPointsInRadius(cloud, approx, radius, 120, clsFilter);
  if (xyz.length < 3) return approx;
  let bestX = approx[0], bestY = approx[1], bestZ = useMaxZ ? -Infinity : Infinity;
  let bestD2 = Infinity;
  for (let i = 0; i < xyz.length; i += 3) {
    if (clsFilter) {
      const d2 = (xyz[i] - approx[0]) ** 2 + (xyz[i + 1] - approx[1]) ** 2 + (xyz[i + 2] - approx[2]) ** 2;
      if (d2 < bestD2) { bestD2 = d2; bestX = xyz[i]; bestY = xyz[i + 1]; bestZ = xyz[i + 2]; }
    } else if (useMaxZ) {
      if (xyz[i + 2] > bestZ) { bestZ = xyz[i + 2]; bestX = xyz[i]; bestY = xyz[i + 1]; }
    } else {
      if (xyz[i + 2] < bestZ) { bestZ = xyz[i + 2]; bestX = xyz[i]; bestY = xyz[i + 1]; }
    }
  }
  return [bestX, bestY, isFinite(bestZ) ? bestZ : approx[2]];
}

/**
 * Export drafted CAD polylines, distance lines, and vertical clearances to a valid
 * AutoCAD ASCII DXF file in full Float64 NAD83 UTM coordinates (opens directly in Civil 3D / AutoCAD / QGIS).
 */
export function exportDeliverablesToDXF(doc: CadDocument, origin: SurveyOrigin): string {
  const lines: string[] = [
    '0', 'SECTION',
    '2', 'HEADER',
    '9', '$ACADVER', '1', 'AC1009',
    '9', '$INSUNITS', '70', '6', // Meters
    '0', 'ENDSEC',
    '0', 'SECTION',
    '2', 'ENTITIES',
  ];

  const writeLine = (layer: string, a: Vec3, b: Vec3) => {
    const ua = localToUtm(a, origin);
    const ub = localToUtm(b, origin);
    lines.push(
      '0', 'LINE',
      '8', layer,
      '10', ua[0].toFixed(4), '20', ua[1].toFixed(4), '30', ua[2].toFixed(4),
      '11', ub[0].toFixed(4), '21', ub[1].toFixed(4), '31', ub[2].toFixed(4),
    );
  };

  for (const poly of doc.polylines) {
    for (let i = 0; i < poly.points.length - 1; i++) {
      writeLine(poly.layer, poly.points[i], poly.points[i + 1]);
    }
    if (poly.closed && poly.points.length > 2) {
      writeLine(poly.layer, poly.points[poly.points.length - 1], poly.points[0]);
    }
  }

  for (const m of doc.distances) {
    writeLine('MEASURE_3D', m.a, m.b);
  }
  for (const c of doc.clearances) {
    writeLine('WIRE_CLEARANCE', c.groundPoint, c.topPoint);
  }

  lines.push('0', 'ENDSEC', '0', 'EOF');
  return lines.join('\n') + '\n';
}

/** Export drafted CAD deliverables to GeoJSON FeatureCollection with full NAD83 UTM + Karney GRS80 Geodetic coordinates */
export function exportDeliverablesToGeoJSON(doc: CadDocument, origin: SurveyOrigin): string {
  const features: unknown[] = [];
  const wasm = getWasmCoreSync();
  const toGeodetic = (utm: Vec3): [number, number, number] | undefined => {
    if (!wasm) return undefined;
    const [lat, lon] = wasm.utm10nToWgs84F64(utm[0], utm[1]);
    return [Number(lon.toFixed(8)), Number(lat.toFixed(8)), Number(utm[2].toFixed(4))];
  };

  for (const poly of doc.polylines) {
    const utmPts = poly.points.map((p) => localToUtm(p, origin));
    const coords = utmPts.map((u) => u.map((v) => Number(v.toFixed(4))));
    const geoCoords = wasm ? utmPts.map((u) => toGeodetic(u)!) : undefined;
    if (poly.closed && coords.length > 2) {
      coords.push(coords[0]);
      if (geoCoords) geoCoords.push(geoCoords[0]);
    }
    features.push({
      type: 'Feature',
      properties: {
        id: poly.id,
        layer: poly.layer,
        crs: origin.epsg,
        totalLengthMeters: Number(poly.totalLengthM.toFixed(3)),
        areaSqMeters: poly.areaM2 !== undefined ? Number(poly.areaM2.toFixed(3)) : undefined,
        geodeticGRS80: geoCoords,
      },
      geometry: {
        type: poly.closed ? 'Polygon' : 'LineString',
        coordinates: poly.closed ? [coords] : coords,
      },
    });
  }

  for (const m of doc.distances) {
    features.push({
      type: 'Feature',
      properties: {
        type: '3D_DISTANCE',
        slopeDistM: Number(m.slopeDistM.toFixed(3)),
        horizDistM: Number(m.horizDistM.toFixed(3)),
        deltaZM: Number(m.deltaZM.toFixed(3)),
        gradePct: Number(m.gradePct.toFixed(2)),
        azimuthDeg: Number(m.azimuthDeg.toFixed(2)),
      },
      geometry: {
        type: 'LineString',
        coordinates: [localToUtm(m.a, origin), localToUtm(m.b, origin)],
      },
    });
  }

  for (const c of doc.clearances) {
    features.push({
      type: 'Feature',
      properties: {
        type: 'VERTICAL_CLEARANCE',
        clearanceM: Number(c.clearanceM.toFixed(3)),
        clearanceFt: Number(c.clearanceFt.toFixed(2)),
        status: c.status,
      },
      geometry: {
        type: 'LineString',
        coordinates: [localToUtm(c.groundPoint, origin), localToUtm(c.topPoint, origin)],
      },
    });
  }

  return JSON.stringify({
    type: 'FeatureCollection',
    name: `${origin.siteLabel} — CAD Deliverables`,
    crs: { type: 'name', properties: { name: origin.epsg } },
    features,
  }, null, 2);
}

/**
 * GPU-backed CAD Snapping on up to 500M stored WebGPU points:
 * Refines a zero-pass GPU-picked point using exact 20-bit (~8 µm) neighborhood points
 * returned by `QUERY_WGSL` (Jacobi PCA curb/breakline snap, linear feature snap, or surface denoise).
 */
export function resolveGpuCadSnap(
  sample: GpuPointSample | null,
  rawPos: Vec3,
  pointIndex: number,
  cls: number,
  inten: number,
  pcaSnapEnabled: boolean,
  doc: CadDocument,
  activePlane: ConstructionPlane | null,
): SnapResult {
  // Check magnetic CAD vertex snap first (within 0.35m)
  let bestVertex: Vec3 | null = null;
  let bestDist = 0.35;
  for (const poly of doc.polylines) {
    for (const pt of poly.points) {
      const d = dist3(rawPos, pt);
      if (d < bestDist) {
        bestDist = d;
        bestVertex = pt;
      }
    }
  }
  if (bestVertex) {
    return {
      position: [...bestVertex],
      rawPosition: rawPos,
      modeUsed: 'cad-vertex',
      confidence: 1.0,
      detail: 'Snapped to CAD Vertex',
      pointIndex,
      pointClass: cls,
      pointIntensity: inten,
      deltaMm: bestDist * 1000,
    };
  }

  if (pcaSnapEnabled && sample && sample.count >= 16) {
    const xyz = sample.xyz;
    const n = sample.count;
    let minZ = Infinity, maxZ = -Infinity;
    for (let i = 0; i < n; i++) {
      const z = xyz[i * 3 + 2];
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
    const zSpan = maxZ - minZ;

    // Detect crisp curb / vertical step breakline (8 cm – 45 cm)
    if (zSpan > 0.08 && zSpan < 0.45) {
      const zMid = minZ + zSpan * 0.5;
      const band: number[] = [];
      for (let i = 0; i < n; i++) {
        const z = xyz[i * 3 + 2];
        if (Math.abs(z - zMid) <= zSpan * 0.34) {
          band.push(xyz[i * 3], xyz[i * 3 + 1], z);
        }
      }
      if (band.length >= 12) {
        const pca = computePCA(band);
        const dir = pca.vectors[0];
        const t = dot3(sub3(rawPos, pca.centroid), dir);
        const onLine = add3(pca.centroid, scale3(dir, t));
        const topSnap = rawPos[2] > zMid;
        const edgePt: Vec3 = [onLine[0], onLine[1], topSnap ? maxZ - 0.008 : minZ + 0.008];
        return {
          position: edgePt,
          rawPosition: rawPos,
          modeUsed: 'curb-edge',
          confidence: 0.96,
          detail: topSnap ? `PCA Curb Top (ΔZ ${(zSpan * 100).toFixed(1)} cm)` : `PCA Gutter Flowline (ΔZ ${(zSpan * 100).toFixed(1)} cm)`,
          pointIndex,
          pointClass: cls,
          pointIntensity: inten,
          deltaMm: dist3(rawPos, edgePt) * 1000,
        };
      }
    }

    // Check PCA linearity (wires, columns, bridge cables) vs planar surface denoise
    // Uses deterministic two-pass mean-centered Float64 Rust WASM Jacobi PCA when available!
    const wasm = getWasmCoreSync();
    const wasmPca = wasm ? wasm.pca3x3F64(xyz) : null;
    const pca = wasmPca
      ? { centroid: wasmPca.centroid, values: wasmPca.evals, vectors: wasmPca.evecs }
      : computePCA(xyz);
    const linearity = (pca.values[0] - pca.values[1]) / Math.max(1e-9, pca.values[0]);
    if (linearity > 0.62) {
      const dir = pca.vectors[0];
      const t = dot3(sub3(rawPos, pca.centroid), dir);
      const onLine = add3(pca.centroid, scale3(dir, t));
      return {
        position: onLine,
        rawPosition: rawPos,
        modeUsed: 'curb-edge',
        confidence: linearity,
        detail: `PCA Linear Axis (${(linearity * 100).toFixed(0)}%)`,
        pointIndex,
        pointClass: cls,
        pointIntensity: inten,
        deltaMm: dist3(rawPos, onLine) * 1000,
      };
    }

    // Surface denoise onto local PCA tangent plane
    const normal = pca.vectors[2];
    const d = dot3(sub3(rawPos, pca.centroid), normal);
    const denoised = sub3(rawPos, scale3(normal, d));
    return {
      position: denoised,
      rawPosition: rawPos,
      modeUsed: 'surface-denoise',
      confidence: 0.94,
      detail: `PCA Surface Denoise (${n} GPU pts, Δ${(Math.abs(d) * 1000).toFixed(1)} mm)`,
      pointIndex,
      pointClass: cls,
      pointIntensity: inten,
      deltaMm: Math.abs(d) * 1000,
    };
  }

  if (activePlane && pcaSnapEnabled) {
    const projected = projectPointToPlane(rawPos, activePlane);
    if (dist3(rawPos, projected) < 0.12) {
      return {
        position: projected,
        rawPosition: rawPos,
        modeUsed: 'plane-lock',
        confidence: 0.98,
        detail: `Locked to ${activePlane.name}`,
        pointIndex,
        pointClass: cls,
        pointIntensity: inten,
        deltaMm: dist3(rawPos, projected) * 1000,
      };
    }
  }

  return {
    position: [...rawPos],
    rawPosition: rawPos,
    modeUsed: 'nearest',
    confidence: 0.9,
    detail: '20-bit GPU Pick (~8 µm)',
    pointIndex,
    pointClass: cls,
    pointIntensity: inten,
    deltaMm: 0,
  };
}
