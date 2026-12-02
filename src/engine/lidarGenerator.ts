import { buildSpatialOctree, type PointCloudData } from './octree';

/**
 * Standard ASPRS LAS Classification Codes used in civil surveying & mobile LiDAR.
 */
export const ASPRS_CLASS = {
  UNCLASSIFIED: 1,
  GROUND: 2,
  LOW_VEG: 3,
  HIGH_VEG: 5,
  BUILDING: 6,
  ROAD_CURB: 11,
  WIRE: 14,
  POLE_STRUCTURE: 15,
} as const;

export const ASPRS_CLASS_NAMES: Record<number, string> = {
  1: '1 · Street Asset / Vehicle',
  2: '2 · Ground / Roadway',
  3: '3 · Low Vegetation',
  5: '5 · Street Tree Canopy',
  6: '6 · Building Facade',
  11: '11 · Curb, Gutter & Sidewalk',
  14: '14 · Overhead Wire / Catenary',
  15: '15 · Pole / Signal Mast',
};

/**
 * Deterministic fast PRNG (Mulberry32 / Xorshift32) + approximate Gaussian noise
 * for realistic mobile LiDAR return scatter without Math.random overhead.
 */
class FastRng {
  private s: number;
  constructor(seed = 0x9e3779b9) {
    this.s = seed >>> 0;
  }
  next(): number {
    let x = this.s;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.s = x >>> 0;
    return (x >>> 0) / 4294967296;
  }
  gauss(): number {
    // Irwin-Hall 3-uniform sum: mean 0, std ~0.5
    return (this.next() + this.next() + this.next() - 1.5) * 1.414;
  }
}

/**
 * Analytic roadway elevation surface for the SoMa Corridor (Howard St & 2nd St inspired):
 * - Main corridor along X in [-48, 48], half-width 7.0 m (4 lanes + bike lane)
 * - Cross street along Y in [-28, 28], half-width 6.4 m
 * - 1.2% longitudinal street grade rising East (+X)
 * - 2.0% parabolic crown shedding water cleanly toward curb gutters
 */
export function roadElevationAt(x: number, y: number): number {
  const grade = 0.012 * x - 0.004 * y;
  const inMain = Math.abs(y) <= 7.0;
  const inCross = Math.abs(x) <= 6.4;
  if (inMain && inCross) {
    // Smooth intersection crown blend
    const r = Math.hypot(x / 6.4, y / 7.0);
    return grade - 0.09 * Math.min(1, r * r);
  }
  if (inMain) {
    const t = Math.abs(y) / 7.0;
    return grade - 0.14 * t * t; // 2.0% crown drop to gutter
  }
  if (inCross) {
    const t = Math.abs(x) / 6.4;
    return grade - 0.13 * t * t;
  }
  return grade - 0.14;
}

/**
 * Procedurally synthesizes a realistic, engineering-grade mobile LiDAR point cloud of a
 * SoMa San Francisco urban corridor intersection (1.5M to 10M points).
 *
 * Includes real survey geometry:
 * - Crowned asphalt roadway + retroreflective crosswalks, lane stripes, stop bars
 * - Crisp 15 cm vertical curbs, gutter flowlines, 4 m corner curb returns, ADA ramps, concrete sidewalks
 * - 4 distinct SoMa commercial/loft building facades with recessed windows, mullions, cornices & solarpunk rooftop pergolas
 * - Overhead trolley/power catenary cables with cosh sag (ideal for clearance verification)
 * - Utility poles, cobra-head streetlights, cantilevered traffic signal mast arms
 * - Street trees (noisy organic canopy clutter), parked vehicles, fire hydrants, manholes, storm inlets
 */
export function generateSomaCorridorLiDAR(targetPoints = 2_500_000): PointCloudData {
  const count = Math.max(250_000, Math.min(10_000_000, Math.floor(targetPoints)));
  const positions = new Float32Array(count * 3);
  const rgba = new Uint8Array(count * 4);
  const intensity = new Uint8Array(count);
  const rng = new FastRng(0x20261202);

  let idx = 0;
  const emit = (
    x: number,
    y: number,
    z: number,
    r: number,
    g: number,
    b: number,
    cls: number,
    inten: number,
  ) => {
    if (idx >= count) return;
    const p3 = idx * 3;
    positions[p3] = x;
    positions[p3 + 1] = y;
    positions[p3 + 2] = z;
    const c4 = idx * 4;
    rgba[c4] = r < 0 ? 0 : r > 255 ? 255 : r | 0;
    rgba[c4 + 1] = g < 0 ? 0 : g > 255 ? 255 : g | 0;
    rgba[c4 + 2] = b < 0 ? 0 : b > 255 ? 255 : b | 0;
    rgba[c4 + 3] = cls;
    intensity[idx] = inten < 0 ? 0 : inten > 255 ? 255 : inten | 0;
    idx++;
  };

  // Point budgets by civil infrastructure class (proportional to targetPoints)
  const nRoad = Math.floor(count * 0.34);
  const nCurbSidewalk = Math.floor(count * 0.20);
  const nBuildings = Math.floor(count * 0.25);
  const nTrees = Math.floor(count * 0.085);
  const nPolesSignals = Math.floor(count * 0.045);
  const nWires = Math.floor(count * 0.032);
  const nVehiclesAssets = count - (nRoad + nCurbSidewalk + nBuildings + nTrees + nPolesSignals + nWires);

  const CURB_H = 0.15; // exact 15.0 cm civil curb face height
  const MAIN_HALF = 7.0;
  const CROSS_HALF = 6.4;
  const SIDEWALK_W = 3.6;

  // Helper: check if (x, y) lies inside one of the 4 rounded intersection corner quadrants
  const cornerDist = (x: number, y: number): number => {
    const ax = Math.abs(x);
    const ay = Math.abs(y);
    const R = 3.6; // 3.6 m curb return radius
    if (ax > CROSS_HALF && ay > MAIN_HALF) {
      const cx = CROSS_HALF + R;
      const cy = MAIN_HALF + R;
      if (ax < cx && ay < cy) {
        return Math.hypot(cx - ax, cy - ay) - R; // < 0 means still roadway
      }
      return 1; // definitely sidewalk/building
    }
    return -1; // roadway
  };

  // 1. ASPHALT ROADWAY + LANE MARKINGS + CROSSWALKS + MANHOLES
  for (let i = 0; i < nRoad; i++) {
    let x: number, y: number;
    if (rng.next() < 0.72) {
      // Main corridor (X in [-46, 46], Y in [-7.0, 7.0])
      x = (rng.next() * 2 - 1) * 46;
      y = (rng.next() * 2 - 1) * MAIN_HALF;
    } else {
      // Cross street (X in [-6.4, 6.4], Y in [-27, 27])
      x = (rng.next() * 2 - 1) * CROSS_HALF;
      y = (rng.next() * 2 - 1) * 27;
    }

    // Subtle mobile-LiDAR scan-line density modulation
    const scanPhase = Math.sin(x * 7.5 + y * 2.2) * 0.5 + 0.5;
    const z = roadElevationAt(x, y) + rng.gauss() * 0.008;

    // Base weathered asphalt color + aggregate grain
    const grain = (rng.next() - 0.5) * 18 + scanPhase * 6;
    let r = 56 + grain;
    let g = 60 + grain;
    let b = 67 + grain;
    let inten = 48 + grain * 0.8;
    let cls: number = ASPRS_CLASS.GROUND;

    const ax = Math.abs(x);
    const ay = Math.abs(y);

    // Thermoplastic zebra crosswalks at all 4 legs of the intersection
    const inEastWestXwalk = ax > 8.6 && ax < 11.4 && ay < 6.2;
    const inNorthSouthXwalk = ay > 9.0 && ay < 11.8 && ax < 5.6;
    const isStripeEW = inEastWestXwalk && (Math.abs(((y + 10) % 1.05) - 0.525) < 0.24);
    const isStripeNS = inNorthSouthXwalk && (Math.abs(((x + 10) % 1.05) - 0.525) < 0.24);

    // Stop bars
    const isStopBarEW = ax > 12.1 && ax < 12.6 && ay < 6.4 && ((x > 0 && y > 0.3) || (x < 0 && y < -0.3));
    const isStopBarNS = ay > 12.4 && ay < 12.9 && ax < 5.8 && ((y > 0 && x < -0.3) || (y < 0 && x > 0.3));

    // Double yellow centerline on main street outside intersection
    const isCenterYellow = ax > 12.8 && ((Math.abs(ay - 0.14) < 0.065));
    // Dashed white lane dividers (y = ±3.5)
    const isDashedLane = ax > 12.8 && Math.abs(ay - 3.5) < 0.06 && ((Math.abs(x) % 5.5) < 2.2);
    // Protected bike lane green paint along y in [-6.5, -5.2] & [5.2, 6.5]
    const isBikeLane = ax > 12.8 && ay > 5.35 && ay < 6.55;
    // Cross street centerline
    const isCrossYellow = ay > 13.0 && Math.abs(ax - 0.12) < 0.06;

    // Circular cast-iron manhole covers at known survey points
    const manholeDist = Math.min(
      Math.hypot(x - 16.5, y - 1.8),
      Math.hypot(x + 19.2, y + 2.1),
      Math.hypot(x - 1.5, y - 15.8),
    );

    if (manholeDist < 0.42) {
      r = 95 + grain * 0.5; g = 88 + grain * 0.5; b = 82 + grain * 0.5;
      inten = 135;
      cls = ASPRS_CLASS.UNCLASSIFIED;
    } else if (isStripeEW || isStripeNS || isStopBarEW || isStopBarNS || isDashedLane) {
      r = 228 + grain * 0.4; g = 232 + grain * 0.4; b = 235 + grain * 0.4;
      inten = 235;
    } else if (isCenterYellow || isCrossYellow) {
      r = 235; g = 188; b = 52;
      inten = 215;
    } else if (isBikeLane) {
      r = 46 + grain * 0.6; g = 122 + grain * 0.7; b = 82 + grain * 0.6;
      inten = 118;
    }

    emit(x, y, z, r, g, b, cls, inten);
  }

  // 2. CURBS (15 cm VERTICAL FACE), GUTTER FLOWLINES, ROUNDED RETURNS & CONCRETE SIDEWALKS
  const nCurbFaces = Math.floor(nCurbSidewalk * 0.36);
  const nSidewalks = nCurbSidewalk - nCurbFaces;

  // High-density crisp curb faces & gutter pans along both corridors (great for PCA Curb Edge Snapping!)
  for (let i = 0; i < nCurbFaces; i++) {
    const seg = rng.next();
    let x = 0, y = 0;
    const isVerticalFace = rng.next() < 0.62;
    const hFrac = isVerticalFace ? rng.next() : 0; // 0 = gutter flowline, 0..1 = vertical curb face
    const gutterOut = isVerticalFace ? 0 : rng.next() * 0.35;

    if (seg < 0.56) {
      // Main street curbs (north & south) outside corner return radius
      const side = rng.next() < 0.5 ? 1 : -1;
      const halfSpan = rng.next() < 0.5 ? 1 : -1;
      x = halfSpan * (CROSS_HALF + 3.6 + rng.next() * (46 - CROSS_HALF - 3.6));
      y = side * (MAIN_HALF - gutterOut + (isVerticalFace ? 0.02 * rng.next() : 0));
    } else if (seg < 0.84) {
      // Cross street curbs (east & west) outside corner return radius
      const side = rng.next() < 0.5 ? 1 : -1;
      const halfSpan = rng.next() < 0.5 ? 1 : -1;
      y = halfSpan * (MAIN_HALF + 3.6 + rng.next() * (27 - MAIN_HALF - 3.6));
      x = side * (CROSS_HALF - gutterOut + (isVerticalFace ? 0.02 * rng.next() : 0));
    } else {
      // 4 rounded 3.6 m intersection curb returns!
      const sx = rng.next() < 0.5 ? 1 : -1;
      const sy = rng.next() < 0.5 ? 1 : -1;
      const cx = sx * (CROSS_HALF + 3.6);
      const cy = sy * (MAIN_HALF + 3.6);
      const ang = rng.next() * Math.PI * 0.5;
      const rad = 3.6 + gutterOut;
      x = cx - sx * Math.cos(ang) * rad;
      y = cy - sy * Math.sin(ang) * rad;
    }

    const baseZ = roadElevationAt(x, y);
    const z = baseZ + hFrac * CURB_H + rng.gauss() * 0.005;
    const shade = 152 + hFrac * 34 + rng.gauss() * 8;
    // Yellow safety curb paint near intersection corners
    const nearCorner = Math.abs(x) < 13.5 && Math.abs(y) < 13.5;
    if (nearCorner && isVerticalFace && hFrac > 0.35) {
      emit(x, y, z, 215, 165, 55, ASPRS_CLASS.ROAD_CURB, 175);
    } else {
      emit(x, y, z, shade, shade + 2, shade + 4, ASPRS_CLASS.ROAD_CURB, 128 + hFrac * 25);
    }
  }

  // Concrete sidewalks with expansion joint grid & ADA tactile dome ramps
  for (let i = 0; i < nSidewalks; i++) {
    let x = 0, y = 0;
    const pick = rng.next();
    if (pick < 0.62) {
      const side = rng.next() < 0.5 ? 1 : -1;
      x = (rng.next() * 2 - 1) * 46;
      if (Math.abs(x) < CROSS_HALF) continue;
      y = side * (MAIN_HALF + rng.next() * SIDEWALK_W);
    } else {
      const side = rng.next() < 0.5 ? 1 : -1;
      y = (rng.next() * 2 - 1) * 27;
      if (Math.abs(y) < MAIN_HALF) continue;
      x = side * (CROSS_HALF + rng.next() * SIDEWALK_W);
    }
    if (cornerDist(x, y) < 0) continue;

    // 1.5% sidewalk cross-slope draining toward curb
    const distFromCurb = Math.min(Math.max(0, Math.abs(y) - MAIN_HALF), Math.max(0, Math.abs(x) - CROSS_HALF));
    let z = roadElevationAt(x, y) + CURB_H + 0.015 * distFromCurb + rng.gauss() * 0.007;

    // ADA tactile curb ramp depressions at crosswalk landings
    const isAdaRamp = (Math.abs(Math.abs(x) - 10.0) < 1.1 && Math.abs(y) > MAIN_HALF && Math.abs(y) < MAIN_HALF + 1.4)
      || (Math.abs(Math.abs(y) - 10.4) < 1.1 && Math.abs(x) > CROSS_HALF && Math.abs(x) < CROSS_HALF + 1.4);

    let r = 166 + rng.gauss() * 10;
    let g = 168 + rng.gauss() * 10;
    let b = 165 + rng.gauss() * 10;
    let inten = 132;

    if (isAdaRamp) {
      const rampT = Math.min(1, distFromCurb / 1.4);
      z = roadElevationAt(x, y) + CURB_H * rampT + rng.gauss() * 0.006;
      if (rampT < 0.45) {
        // Tactile detectable warning yellow truncated domes
        r = 225; g = 185; b = 48; inten = 195;
      }
    } else {
      // Concrete score/expansion joints every 1.8 m
      if (Math.abs(((x + 50) % 1.8) - 0.9) < 0.03 || Math.abs(((y + 50) % 1.8) - 0.9) < 0.03) {
        r -= 32; g -= 32; b -= 30; inten = 82;
      }
    }
    emit(x, y, z, r, g, b, ASPRS_CLASS.ROAD_CURB, inten);
  }

  // 3. SOMA SAN FRANCISCO BUILDING FACADES (4 distinct architectural blocks)
  interface BuildingDef {
    minX: number; maxX: number; minY: number; maxY: number; height: number;
    style: 'brick' | 'glass' | 'concrete' | 'terracotta';
  }
  const buildings: BuildingDef[] = [
    // NE corner: SoMa Heritage Brick Loft (Mach9-style warehouse studio!)
    { minX: 10.4, maxX: 44.5, minY: 10.8, maxY: 25.5, height: 14.8, style: 'brick' },
    // NW corner: Modern SoMa Glass & Steel Office Tower Podium
    { minX: -44.5, maxX: -10.4, minY: 10.8, maxY: 25.5, height: 16.5, style: 'glass' },
    // SE corner: Warm Terracotta + Timber Solarpunk Mixed-Use
    { minX: 10.4, maxX: 44.5, minY: -25.5, maxY: -10.8, height: 13.6, style: 'terracotta' },
    // SW corner: Architectural Cast Concrete & Louvered Atrium
    { minX: -44.5, maxX: -10.4, minY: -25.5, maxY: -10.8, height: 15.2, style: 'concrete' },
  ];

  for (let i = 0; i < nBuildings; i++) {
    const bld = buildings[i % buildings.length];
    const w = bld.maxX - bld.minX;
    const d = bld.maxY - bld.minY;
    // Sample predominantly street-facing facades (like a mobile LiDAR vehicle scan!) + roof cornice edge
    const facePick = rng.next();
    let x = 0, y = 0, z = 0;
    const isNorthBlock = bld.minY > 0;
    const isEastBlock = bld.minX > 0;
    const baseZ = roadElevationAt(
      isEastBlock ? bld.minX : bld.maxX,
      isNorthBlock ? bld.minY : bld.maxY,
    ) + CURB_H;

    let along = 0;
    let isRoofEdge = false;
    if (facePick < 0.56) {
      // Main-corridor facing facade (south face of N blocks, north face of S blocks)
      x = bld.minX + rng.next() * w;
      y = isNorthBlock ? bld.minY : bld.maxY;
      z = baseZ + rng.next() * bld.height;
      along = x;
    } else if (facePick < 0.88) {
      // Cross-street facing facade
      x = isEastBlock ? bld.minX : bld.maxX;
      y = bld.minY + rng.next() * d;
      z = baseZ + rng.next() * bld.height;
      along = y;
    } else {
      // Parapet / cornice / rooftop solar canopy rim
      isRoofEdge = true;
      if (rng.next() < 0.65) {
        x = bld.minX + rng.next() * w;
        y = isNorthBlock ? bld.minY + rng.next() * 2.4 : bld.maxY - rng.next() * 2.4;
      } else {
        x = isEastBlock ? bld.minX + rng.next() * 2.4 : bld.maxX - rng.next() * 2.4;
        y = bld.minY + rng.next() * d;
      }
      z = baseZ + bld.height + rng.gauss() * 0.04;
      along = x;
    }

    const hAboveBase = z - baseZ;
    // Recessed architectural window bays (3.4 m horizontal bay, 3.6 m floor-to-floor)
    const bayPhase = ((along % 3.4) + 3.4) % 3.4;
    const floorPhase = ((hAboveBase % 3.6) + 3.6) % 3.6;
    const isWindow = !isRoofEdge && hAboveBase > 1.2 && hAboveBase < bld.height - 1.1 && bayPhase > 0.65 && bayPhase < 2.75 && floorPhase > 0.7 && floorPhase < 2.95;

    if (isWindow) {
      // Glass has lower LiDAR return probability (spurious/recessed reflections) — super realistic!
      if (rng.next() < 0.42) continue;
      // Recess window plane inward by 0.18 m
      if (facePick < 0.56) y += isNorthBlock ? 0.18 : -0.18;
      else x += isEastBlock ? 0.18 : -0.18;
    }

    // Subtle facade range noise (σ = 11 mm)
    x += rng.gauss() * 0.011;
    y += rng.gauss() * 0.011;
    z += rng.gauss() * 0.011;

    let r = 160, g = 155, b = 150, inten = 125;
    const noise = rng.gauss() * 10;
    if (isWindow) {
      r = 68 + noise * 0.6; g = 104 + noise * 0.6; b = 132 + noise * 0.6;
      inten = 42;
    } else if (isRoofEdge && bld.style === 'terracotta') {
      // Subtle solarpunk rooftop garden / warm timber cornice
      r = 86 + noise; g = 148 + noise; b = 92 + noise; inten = 110;
    } else if (bld.style === 'brick') {
      r = 166 + noise; g = 96 + noise * 0.7; b = 74 + noise * 0.6; inten = 122;
    } else if (bld.style === 'glass') {
      r = 115 + noise; g = 138 + noise; b = 158 + noise; inten = 148;
    } else if (bld.style === 'terracotta') {
      r = 196 + noise; g = 154 + noise * 0.8; b = 116 + noise * 0.7; inten = 145;
    } else {
      r = 178 + noise; g = 176 + noise; b = 172 + noise; inten = 152;
    }
    // Cornice molding band at top
    if (!isRoofEdge && hAboveBase > bld.height - 0.55) {
      r += 22; g += 22; b += 20; inten += 20;
    }
    emit(x, y, z, r, g, b, ASPRS_CLASS.BUILDING, inten);
  }

  // 4. UTILITY POLES, STREETLIGHTS & CANTILEVERED TRAFFIC SIGNAL MAST ARMS
  interface PoleSpec { x: number; y: number; h: number; hasSignalArm?: [number, number]; hasLightArm?: [number, number] }
  const poles: PoleSpec[] = [
    // 4 Intersection traffic signal mast-arm poles
    { x: 9.8, y: 8.2, h: 7.4, hasSignalArm: [0, -5.6], hasLightArm: [-1.8, -1.8] },
    { x: -9.8, y: -8.2, h: 7.4, hasSignalArm: [0, 5.6], hasLightArm: [1.8, 1.8] },
    { x: -8.0, y: 9.8, h: 7.2, hasSignalArm: [5.4, 0], hasLightArm: [1.6, -1.6] },
    { x: 8.0, y: -9.8, h: 7.2, hasSignalArm: [-5.4, 0], hasLightArm: [-1.6, 1.6] },
    // Corridor utility & streetlight poles supporting catenary wires
    { x: -38, y: 7.6, h: 8.4, hasLightArm: [0, -2.2] },
    { x: -22, y: 7.6, h: 8.4, hasLightArm: [0, -2.2] },
    { x: 24, y: 7.6, h: 8.4, hasLightArm: [0, -2.2] },
    { x: 40, y: 7.6, h: 8.4, hasLightArm: [0, -2.2] },
    { x: -38, y: -7.6, h: 8.4, hasLightArm: [0, 2.2] },
    { x: -22, y: -7.6, h: 8.4, hasLightArm: [0, 2.2] },
    { x: 24, y: -7.6, h: 8.4, hasLightArm: [0, 2.2] },
    { x: 40, y: -7.6, h: 8.4, hasLightArm: [0, 2.2] },
  ];

  for (let i = 0; i < nPolesSignals; i++) {
    const pole = poles[i % poles.length];
    const baseZ = roadElevationAt(pole.x, pole.y) + CURB_H;
    const part = rng.next();

    if (part < 0.65 || (!pole.hasSignalArm && !pole.hasLightArm)) {
      // Tapered vertical cylinder shaft
      const t = rng.next();
      const ang = rng.next() * Math.PI * 2;
      const rad = 0.14 * (1 - t * 0.42);
      const x = pole.x + Math.cos(ang) * rad + rng.gauss() * 0.006;
      const y = pole.y + Math.sin(ang) * rad + rng.gauss() * 0.006;
      const z = baseZ + t * pole.h;
      emit(x, y, z, 118, 128, 138, ASPRS_CLASS.POLE_STRUCTURE, 155);
    } else if (pole.hasSignalArm && part < 0.9) {
      // Horizontal cantilevered traffic signal mast arm at z = baseZ + 5.95 m
      const t = rng.next();
      const ang = rng.next() * Math.PI * 2;
      const rad = 0.08 * (1 - t * 0.35);
      const armX = pole.x + pole.hasSignalArm[0] * t;
      const armY = pole.y + pole.hasSignalArm[1] * t;
      const armZ = baseZ + 5.95 + Math.sin(t * Math.PI) * 0.14;

      // Traffic signal heads hanging at t = 0.45 and t = 0.85
      if (Math.abs(t - 0.48) < 0.06 || Math.abs(t - 0.86) < 0.06) {
        const hx = armX + (rng.next() - 0.5) * 0.32;
        const hy = armY + (rng.next() - 0.5) * 0.32;
        const hz = armZ - 0.15 - rng.next() * 0.85;
        const isLight = hz < armZ - 0.72;
        emit(hx, hy, hz, isLight ? 72 : 215, isLight ? 235 : 178, isLight ? 130 : 48, ASPRS_CLASS.POLE_STRUCTURE, 205);
      } else {
        emit(armX + Math.cos(ang) * rad, armY + Math.sin(ang) * rad, armZ + Math.sin(ang) * rad, 132, 142, 152, ASPRS_CLASS.POLE_STRUCTURE, 162);
      }
    } else if (pole.hasLightArm) {
      // Cobra-head luminaire arm at top
      const t = rng.next();
      const x = pole.x + pole.hasLightArm[0] * t + rng.gauss() * 0.025;
      const y = pole.y + pole.hasLightArm[1] * t + rng.gauss() * 0.025;
      const z = baseZ + pole.h - 0.15 + Math.sin(t * Math.PI * 0.7) * 0.35;
      const isLamp = t > 0.86;
      emit(x, y, z, isLamp ? 255 : 142, isLamp ? 236 : 150, isLamp ? 185 : 158, ASPRS_CLASS.POLE_STRUCTURE, isLamp ? 240 : 150);
    }
  }

  // 5. OVERHEAD CATENARY UTILITY & TROLLEY WIRES (realistic cosh sag for Clearance Tool!)
  interface WireSpan { a: [number, number, number]; b: [number, number, number]; sag: number }
  const wireSpans: WireSpan[] = [];
  const addSpan = (x0: number, y0: number, h0: number, x1: number, y1: number, h1: number, sag: number) => {
    wireSpans.push({
      a: [x0, y0, roadElevationAt(x0, y0) + CURB_H + h0],
      b: [x1, y1, roadElevationAt(x1, y1) + CURB_H + h1],
      sag,
    });
  };
  // Longitudinal multi-conductor distribution runs on North & South poles
  const northX = [-38, -22, 9.8, 24, 40];
  for (let k = 0; k < northX.length - 1; k++) {
    addSpan(northX[k], 7.6, 7.6, northX[k + 1], 7.6, 7.6, 0.75);
    addSpan(northX[k], 7.1, 7.1, northX[k + 1], 7.1, 7.1, 0.92);
  }
  const southX = [-38, -22, -9.8, 24, 40];
  for (let k = 0; k < southX.length - 1; k++) {
    addSpan(southX[k], -7.6, 7.6, southX[k + 1], -7.6, 7.6, 0.78);
    addSpan(southX[k], -7.1, 7.1, southX[k + 1], -7.1, 7.1, 0.95);
  }
  // Cross-roadway Muni trolley / feeder spans directly over the roadway (great clearance check target!)
  addSpan(-22, 7.6, 7.3, -22, -7.6, 7.3, 0.88);
  addSpan(24, 7.6, 7.3, 24, -7.6, 7.3, 0.94);
  addSpan(9.8, 8.2, 6.9, -9.8, -8.2, 6.9, 1.05); // diagonal trolley span wire across intersection!

  for (let i = 0; i < nWires; i++) {
    const sp = wireSpans[i % wireSpans.length];
    const t = rng.next();
    const x = sp.a[0] + (sp.b[0] - sp.a[0]) * t + rng.gauss() * 0.014;
    const y = sp.a[1] + (sp.b[1] - sp.a[1]) * t + rng.gauss() * 0.014;
    // Parabolic / hyperbolic catenary sag peaking at t = 0.5
    const sagOffset = 4 * sp.sag * t * (1 - t);
    const z = sp.a[2] + (sp.b[2] - sp.a[2]) * t - sagOffset + rng.gauss() * 0.014;
    emit(x, y, z, 236, 145, 76, ASPRS_CLASS.WIRE, 168);
  }

  // 6. STREET TREES (organic noisy canopy clutter along sidewalk tree wells)
  const treeCoords: Array<[number, number, number]> = [
    [-31, 8.4, 2.3], [-15.5, 8.4, 2.1], [17.5, 8.4, 2.4], [33.5, 8.4, 2.2],
    [-31, -8.4, 2.2], [-16.5, -8.4, 2.3], [17.5, -8.4, 2.1], [33.5, -8.4, 2.4],
    [7.8, 17.5, 2.0], [-7.8, 17.5, 2.1], [7.8, -17.5, 2.2], [-7.8, -17.5, 2.0],
  ];

  for (let i = 0; i < nTrees; i++) {
    const [tx, ty, rad] = treeCoords[i % treeCoords.length];
    const baseZ = roadElevationAt(tx, ty) + CURB_H;
    if (rng.next() < 0.18) {
      // Trunk
      const h = rng.next() * 2.8;
      const ang = rng.next() * Math.PI * 2;
      const rT = 0.16 * (1 - h / 6);
      emit(tx + Math.cos(ang) * rT, ty + Math.sin(ang) * rT, baseZ + h, 102, 78, 58, ASPRS_CLASS.HIGH_VEG, 88);
    } else {
      // Multi-lobe noisy foliage canopy
      const u = rng.next() * Math.PI * 2;
      const cosP = rng.next() * 2 - 1;
      const sinP = Math.sqrt(Math.max(0, 1 - cosP * cosP));
      const shell = Math.pow(rng.next(), 0.38) * rad;
      const x = tx + shell * sinP * Math.cos(u) + rng.gauss() * 0.12;
      const y = ty + shell * sinP * Math.sin(u) + rng.gauss() * 0.12;
      const z = baseZ + 3.9 + shell * cosP * 0.82 + rng.gauss() * 0.12;
      const sun = Math.max(0, cosP * 0.5 + 0.5);
      emit(
        x, y, z,
        54 + sun * 52 + rng.gauss() * 14,
        118 + sun * 68 + rng.gauss() * 16,
        62 + sun * 34 + rng.gauss() * 12,
        ASPRS_CLASS.HIGH_VEG,
        75 + sun * 65,
      );
    }
  }

  // 7. PARKED VEHICLES, FIRE HYDRANTS & BOLLARDS (Class 1 Unclassified street assets)
  interface CarSpec { x: number; y: number; yaw: number; color: [number, number, number] }
  const cars: CarSpec[] = [
    { x: -28.5, y: -4.2, yaw: 0, color: [195, 202, 210] },
    { x: 29.0, y: 4.2, yaw: Math.PI, color: [68, 108, 152] },
    { x: 18.8, y: -4.2, yaw: 0, color: [188, 86, 74] },
    { x: -16.8, y: 4.2, yaw: Math.PI, color: [104, 114, 124] },
    { x: 4.2, y: 18.2, yaw: Math.PI * 0.5, color: [216, 208, 188] },
  ];
  const hydrants: Array<[number, number]> = [
    [13.4, 7.5], [-13.8, -7.5], [7.3, -14.2],
  ];

  const nHydrants = Math.floor(nVehiclesAssets * 0.12);
  for (let i = 0; i < nHydrants; i++) {
    const [hx, hy] = hydrants[i % hydrants.length];
    const baseZ = roadElevationAt(hx, hy) + CURB_H;
    const h = rng.next() * 0.82;
    const ang = rng.next() * Math.PI * 2;
    const rH = h > 0.68 ? 0.16 * (1 - (h - 0.68) / 0.18) : 0.14;
    emit(hx + Math.cos(ang) * rH, hy + Math.sin(ang) * rH, baseZ + h, 224, 178, 42, ASPRS_CLASS.UNCLASSIFIED, 198);
  }

  for (let i = nHydrants; i < nVehiclesAssets; i++) {
    const car = cars[i % cars.length];
    const baseZ = roadElevationAt(car.x, car.y);
    // Two-box sedan silhouette (lower chassis + upper cabin)
    const isCabin = rng.next() < 0.36;
    const halfL = isCabin ? 1.15 : 2.25;
    const halfW = isCabin ? 0.78 : 0.92;
    const zMin = isCabin ? 0.88 : 0.24;
    const zMax = isCabin ? 1.48 : 0.88;

    let lx = 0, ly = 0, lz = 0;
    const s = rng.next();
    if (s < 0.38) {
      lx = (rng.next() * 2 - 1) * halfL;
      ly = (rng.next() * 2 - 1) * halfW;
      lz = zMax; // roof/hood
    } else if (s < 0.78) {
      lx = (rng.next() * 2 - 1) * halfL;
      ly = (rng.next() < 0.5 ? -1 : 1) * halfW;
      lz = zMin + rng.next() * (zMax - zMin); // side doors
    } else {
      lx = (rng.next() < 0.5 ? -1 : 1) * halfL;
      ly = (rng.next() * 2 - 1) * halfW;
      lz = zMin + rng.next() * (zMax - zMin); // bumpers
    }
    const cosY = Math.cos(car.yaw);
    const sinY = Math.sin(car.yaw);
    const wx = car.x + lx * cosY - ly * sinY + rng.gauss() * 0.01;
    const wy = car.y + lx * sinY + ly * cosY + rng.gauss() * 0.01;
    const wz = baseZ + lz + rng.gauss() * 0.01;
    const shade = isCabin ? 0.82 : 1.0;
    emit(wx, wy, wz, car.color[0] * shade, car.color[1] * shade, car.color[2] * shade, ASPRS_CLASS.UNCLASSIFIED, 142);
  }

  // Trim exact emitted length and construct spatial octree with progressive LOD ordering
  const usedPos = idx === count ? positions : positions.subarray(0, idx * 3);
  const usedRgba = idx === count ? rgba : rgba.subarray(0, idx * 4);
  const usedInten = idx === count ? intensity : intensity.subarray(0, idx);

  return buildSpatialOctree(
    usedPos,
    usedRgba,
    usedInten,
    `SoMa Corridor LiDAR (${(idx / 1_000_000).toFixed(2)}M pts)`,
  );
}
