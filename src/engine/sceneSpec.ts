/**
 * Solarpunk Marina Viaduct & Botanical Rotunda Plaza — Spatial Batch Specification
 *
 * Builds up to 61,035 Morton-ordered tight spatial batches (8,192 points/batch = 500,000,000 points)
 * covering an iconic San Francisco Bayfront engineering & architectural scene:
 *   1. Sweeping 4-lane crowned arterial boulevard (2% cross-slope) + 15 cm vertical curbs + crosswalks
 *   2. Monumental 46 m Art-Deco / Solarpunk twin-pylon suspension bridge tower + parabolic cables + hangers
 *   3. Overhead light-rail catenary wires (6.1 m vertical clearance) + sleek autonomous transit trams
 *   4. Sculptural photovoltaic leaf-ribbed promenade arches + helical solar wind-spires
 *   5. Classical-Solarpunk Botanical Rotunda (16 fluted Corinthian columns, 8 arches, 39.5 m ribbed geodesic dome)
 *   6. Curved twin peristyle colonnade wings embracing the mirror Reflecting Lagoon Basin
 *   7. Terraced hanging-garden pavilions + lush coastal cypress & oak groves
 *
 * Every batch carries a tight 3D AABB (`origin`, `extent`, typically 2–10 m), enabling Schütz HPG 2022
 * 10-bit coarse (`Phi`: ~4–8 mm) + 20-bit full (`Phi + Plo`: ~4–8 µm) adaptive quantization and
 * O(1) low-discrepancy prefix LOD across all 4 hardware profiles (10M / 50M / 150M / 500M points).
 */
import { type SurveyOrigin, type Vec3 } from './math';
import { ASPRS_CLASS } from './rendererTypes';
import { BATCH_SIZE } from './profiles';

/** Real San Francisco Marina NAD83 / UTM Zone 10N anchor (Palace / Marina Bayfront corridor) */
export const MARINA_SURVEY_ORIGIN: SurveyOrigin = {
  crsName: 'NAD83 / UTM Zone 10N',
  epsg: 'EPSG:26910',
  easting: 548542.184,
  northing: 4183841.642,
  elevation: 2.90,
  siteLabel: 'Solarpunk Marina Viaduct & Rotunda Plaza · San Francisco, CA',
};

/** Primitive types evaluated ONCE on the GPU in generate.wgsl to materialize stored points */
export const PRIM = {
  ROAD_CROWN: 0,     // Crowned asphalt roadway slab with lane markings & crosswalks
  CURB_SEGMENT: 1,   // Crisp 15cm vertical curb + gutter flowline + sidewalk lip
  WALKWAY_SLAB: 2,   // Travertine plaza / promenade / terraced platform with slab joints
  BOX_STRUCT: 3,     // Architectural pier, pylon shaft, pedestal, building wing, parapet
  FLUTED_COLUMN: 4,  // 24-flute Corinthian shaft + base plinth + capital
  ARCH_RIB: 5,       // Parabolic/semicircular structural arch or photovoltaic canopy rib
  DOME_SHELL: 6,     // Coffered & ribbed geodesic dome shell with oculus lantern
  CATENARY_CABLE: 7, // Suspension main cable, vertical hanger rod, or overhead transit wire
  CANOPY_TREE: 8,    // Multi-tier Mediterranean cypress / coastal oak foliage + trunk
  TRANSIT_TRAM: 9,   // Sleek curved solarpunk autonomous transit pod
  STEPPED_TERRACE: 10, // Curved amphitheater / lagoon coping steps & retaining ledges
} as const;

/** Architectural material IDs (stored in low 4 bits of N.matAndFlags for live lighting/show!) */
export const MAT = {
  ASPHALT: 0,
  CONCRETE_CURB: 1,
  TRAVERTINE: 2,
  SALMON_COLUMN: 3,
  OCHRE_COLUMN: 4,
  BRONZE_PYLON: 5,
  GOLD_DOME: 6,
  SOLAR_GLASS: 7,
  CABLE_STEEL: 8,
  FOLIAGE: 9,
  TRAM_HULL: 10,
  TERRACOTTA: 11,
  MARKING_WHITE: 12,
} as const;

export interface ScenePrimitive {
  primType: number;
  matId: number;
  asprsClass: number;
  weight: number; // proportional to visible surface area
  min: Vec3;
  max: Vec3;
  // Geometric params passed to GPU generator:
  // p0 = (cx, cy, cz, radiusOrHalfW)
  // p1 = (dirOrEndX, dirOrEndY, dirOrEndZ, heightOrSag)
  // p2 = (extra0, extra1, extra2, extra3)
  p0: [number, number, number, number];
  p1: [number, number, number, number];
  p2: [number, number, number, number];
}

/**
 * Compact 48-byte GPU batch header (`BatchHeader` in WGSL = 12 x f32/u32):
 *   0..2: origin.xyz (f32)       3: startInShard (u32)
 *   4..6: extent.xyz (f32)       7: count (u32, <= 8192)
 *   8: spacing (f32)             9: shardIndex (u32)
 *  10: classAndMat (u32)        11: primIndex (u32)
 */
export const BATCH_HEADER_STRIDE_U32 = 12; // 48 bytes
export const PRIM_RECORD_STRIDE_U32 = 16;  // 64 bytes (4 x vec4)

export interface CompiledSceneBatches {
  primitives: ScenePrimitive[];
  batchCount: number;
  totalPoints: number;
  /** Packed Float32/Uint32 GPU buffer (batchCount * 12 words = 48B/batch) */
  batchHeaderBuffer: ArrayBuffer;
  /** Packed GPU primitive table (primitives.length * 16 words = 64B/prim) */
  primTableBuffer: ArrayBuffer;
  /** Fast CPU Float64 batch bounds mirror for O(log N) GPU radius/slab query culling */
  cpuOrigins: Float64Array; // batchCount * 3
  cpuExtents: Float64Array; // batchCount * 3
  cpuShardIdx: Uint16Array;
  cpuStartInShard: Uint32Array;
  cpuCounts: Uint16Array;
  shardBatchRanges: Array<{ shardIndex: number; firstBatch: number; batchCount: number; pointCount: number }>;
  sceneBounds: { min: Vec3; max: Vec3 };
}

function expandAabb(min: Vec3, max: Vec3, pad = 0.06): { min: Vec3; max: Vec3 } {
  return {
    min: [min[0] - pad, min[1] - pad, min[2] - pad],
    max: [max[0] + pad, max[1] + pad, max[2] + pad],
  };
}

/**
 * Builds the complete architectural & civil infrastructure primitive catalog for the
 * Solarpunk Marina Viaduct & Botanical Rotunda Plaza (~460 tight spatial primitives).
 */
export function buildSolarpunkScenePrimitives(): ScenePrimitive[] {
  const prims: ScenePrimitive[] = [];

  const add = (p: ScenePrimitive) => {
    const b = expandAabb(p.min, p.max, 0.04);
    p.min = b.min;
    p.max = b.max;
    prims.push(p);
  };

  // =========================================================================
  // 1. CROWNED 4-LANE ARTERIAL BOULEVARD & CRISP 15cm CURBS (X: -96..96, Y: -9.5..9.5)
  // =========================================================================
  const roadSegLen = 12;
  for (let x0 = -96; x0 < 96; x0 += roadSegLen) {
    const x1 = x0 + roadSegLen;
    const xm = (x0 + x1) * 0.5;
    // Southbound & Northbound half-road slabs (2% crown from Y=0 down to Y=±9.2)
    for (const side of [-1, 1]) {
      const y0 = side < 0 ? -9.2 : 0.0;
      const y1 = side < 0 ? 0.0 : 9.2;
      add({
        primType: PRIM.ROAD_CROWN,
        matId: MAT.ASPHALT,
        asprsClass: ASPRS_CLASS.ROAD,
        weight: 95,
        min: [x0, y0, -0.02],
        max: [x1, y1, 0.24],
        p0: [x0, y0, x1, y1],
        p1: [0.18, 0.02, Math.abs(xm) < 18 ? 1.0 : 0.0, side],
        p2: [xm, 0, 0, 0],
      });

      // Crisp 15 cm vertical curb & gutter flowline along Y = ±9.35 m
      const cy = side * 9.35;
      add({
        primType: PRIM.CURB_SEGMENT,
        matId: MAT.CONCRETE_CURB,
        asprsClass: ASPRS_CLASS.CURB,
        weight: 42,
        min: [x0, cy - 0.55, 0.0],
        max: [x1, cy + 0.55, 0.28],
        p0: [x0, cy, x1, 0.16], // zTop = 0.16 m above gutter
        p1: [side, 0.45, 0, 0],
        p2: [0, 0, 0, 0],
      });

      // Raised sunlit travertine pedestrian promenade flanking roadway
      const sy0 = side < 0 ? -15.5 : 9.6;
      const sy1 = side < 0 ? -9.6 : 15.5;
      add({
        primType: PRIM.WALKWAY_SLAB,
        matId: MAT.TRAVERTINE,
        asprsClass: ASPRS_CLASS.GROUND,
        weight: 55,
        min: [x0, sy0, 0.14],
        max: [x1, sy1, 0.26],
        p0: [x0, sy0, x1, sy1],
        p1: [0.18, 1.5, 0, 0],
        p2: [0, 0, 0, 0],
      });
    }
  }

  // =========================================================================
  // 2. MONUMENTAL 46m TWIN-PYLON SOLARPUNK SUSPENSION BRIDGE TOWER (X = 0, Y = ±12.6)
  // =========================================================================
  for (const side of [-1, 1]) {
    const py = side * 12.6;
    // Lower pedestal base (0..6m)
    add({
      primType: PRIM.BOX_STRUCT,
      matId: MAT.TRAVERTINE,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 110,
      min: [-3.4, py - 2.8, 0.0],
      max: [3.4, py + 2.8, 6.2],
      p0: [0, py, 3.1, 3.4],
      p1: [2.8, 3.1, 0.08, 1.0], // tapered stepped Art-Deco plinth
      p2: [1, 0, 0, 0],
    });
    // Tapered twin bronze-and-gold pylon shaft segments (6m -> 46m in 4 tight vertical tiers)
    const tiers: Array<[number, number, number, number]> = [
      [6.0, 16.5, 2.55, 2.1],
      [16.5, 27.5, 2.20, 1.85],
      [27.5, 38.0, 1.90, 1.60],
      [38.0, 46.2, 1.60, 1.30],
    ];
    for (const [z0, z1, hx, hy] of tiers) {
      add({
        primType: PRIM.BOX_STRUCT,
        matId: MAT.BRONZE_PYLON,
        asprsClass: ASPRS_CLASS.BUILDING,
        weight: 120,
        min: [-hx, py - hy, z0],
        max: [hx, py + hy, z1],
        p0: [0, py, (z0 + z1) * 0.5, hx],
        p1: [hy, (z1 - z0) * 0.5, 0.14, 2.0], // Art-Deco fluted bronze ribs + golden crown uplight
        p2: [z0, z1, side, 0],
      });
    }
    // Solar spire finial atop each pylon (46m -> 50.5m)
    add({
      primType: PRIM.FLUTED_COLUMN,
      matId: MAT.GOLD_DOME,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 30,
      min: [-0.9, py - 0.9, 46.0],
      max: [0.9, py + 0.9, 50.5],
      p0: [0, py, 46.0, 0.65],
      p1: [4.5, 0.12, 12.0, 1.0],
      p2: [0, 0, 0, 0],
    });
  }

  // 3 Sculpted Cross-Portal Arches tying the Twin Pylons across the Viaduct (Z = 15, 27, 39.5 m)
  for (const [archZ, archRise, thick] of [
    [15.0, 3.8, 1.35],
    [27.2, 3.2, 1.20],
    [39.4, 3.6, 1.15],
  ] as Array<[number, number, number]>) {
    add({
      primType: PRIM.ARCH_RIB,
      matId: MAT.BRONZE_PYLON,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 90,
      min: [-1.8, -12.6, archZ - 0.8],
      max: [1.8, 12.6, archZ + archRise + 1.4],
      p0: [0, 0, archZ, 12.2], // center=(0,0,archZ), halfSpan=12.2 along Y
      p1: [0, 1, archRise, thick], // axis along Y, rise, thickness
      p2: [1.0, 0, 0, 0], // mode=1 (portal arch with golden filigree)
    });
  }

  // Sweeping Parabolic Main Suspension Cables (X = -86..0 and 0..86, Y = ±12.6) + Vertical Hangers
  for (const side of [-1, 1]) {
    const cy = side * 12.6;
    for (const half of [-1, 1]) {
      // Split each cable span into 4 spatial batches for tight AABBs!
      const spanSegs = 4;
      for (let s = 0; s < spanSegs; s++) {
        const u0 = s / spanSegs;
        const u1 = (s + 1) / spanSegs;
        const xA = half * u0 * 84.0;
        const xB = half * u1 * 84.0;
        const zA = 4.2 + (1 - u0) * (1 - u0) * 40.3;
        const zB = 4.2 + (1 - u1) * (1 - u1) * 40.3;
        const minX = Math.min(xA, xB) - 0.45;
        const maxX = Math.max(xA, xB) + 0.45;
        const minZ = Math.min(zA, zB) - 0.55;
        const maxZ = Math.max(zA, zB) + 0.55;
        add({
          primType: PRIM.CATENARY_CABLE,
          matId: MAT.CABLE_STEEL,
          asprsClass: ASPRS_CLASS.WIRE,
          weight: 56,
          min: [minX, cy - 0.45, minZ],
          max: [maxX, cy + 0.45, maxZ],
          p0: [xA, cy, zA, 0.24], // cable radius 24 cm
          p1: [xB, cy, zB, 0.0],  // parabolic curve info in p2
          p2: [half * 84.0, 4.2, 40.3, 1.0], // curveType=1 (suspension main cable)
        });
      }

      // Vertical suspender hanger cables every 6 m (tight vertical cylinders/cables!)
      for (let x = -78; x <= 78; x += 6) {
        if (Math.abs(x) < 4) continue;
        const u = Math.abs(x) / 84.0;
        const zTop = 4.2 + (1 - u) * (1 - u) * 40.3;
        if (zTop < 3.5) continue;
        add({
          primType: PRIM.CATENARY_CABLE,
          matId: MAT.CABLE_STEEL,
          asprsClass: ASPRS_CLASS.WIRE,
          weight: 18,
          min: [x - 0.16, cy - 0.16, 0.2],
          max: [x + 0.16, cy + 0.16, zTop + 0.1],
          p0: [x, cy, 0.2, 0.08],
          p1: [x, cy, zTop, 0.0],
          p2: [0, 0, 0, 0], // straight vertical rod
        });
      }

      // Cable anchorage monument piers at X = ±86, Y = ±12.6
      for (const endX of [-86, 86]) {
        add({
          primType: PRIM.BOX_STRUCT,
          matId: MAT.TRAVERTINE,
          asprsClass: ASPRS_CLASS.BUILDING,
          weight: 60,
          min: [endX - 3.6, cy - 2.6, 0.0],
          max: [endX + 3.6, cy + 2.6, 5.6],
          p0: [endX, cy, 2.8, 3.6],
          p1: [2.6, 2.8, 0.06, 1.0],
          p2: [0, 0, 0, 0],
        });
      }
    }
  }

  // =========================================================================
  // 3. OVERHEAD CATENARY TRANSIT WIRES (6.1m VERTICAL CLEARANCE) & AUTONOMOUS TRAMS
  // =========================================================================
  for (const wy of [-2.4, 2.4]) {
    for (let x0 = -84; x0 < 84; x0 += 28) {
      const x1 = x0 + 28;
      add({
        primType: PRIM.CATENARY_CABLE,
        matId: MAT.CABLE_STEEL,
        asprsClass: ASPRS_CLASS.WIRE,
        weight: 22,
        min: [x0, wy - 0.15, 5.75],
        max: [x1, wy + 0.15, 6.75],
        p0: [x0, wy, 6.35, 0.055],
        p1: [x1, wy, 6.35, 0.42], // 0.42 m catenary sag -> min clearance ~5.93 m!
        p2: [0, 0, 0, 2.0],       // curveType=2 (sagging overhead contact + messenger wire)
      });
    }
  }

  // Overhead signal gantries & sculptural Photovoltaic Leaf-Ribbed Canopy Arches
  for (const ax of [-60, -34, 34, 60]) {
    add({
      primType: PRIM.ARCH_RIB,
      matId: MAT.SOLAR_GLASS,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 78,
      min: [ax - 2.6, -15.4, 0.15],
      max: [ax + 2.6, 15.4, 11.4],
      p0: [ax, 0, 0.2, 14.8], // spans entire roadway & sidewalks
      p1: [0, 1, 10.6, 1.9],  // graceful leaf-ribbed solar canopy arch
      p2: [2.0, 0, 0, 0],     // mode=2 (biophilic solar glass canopy)
    });
  }

  // Two Sleek Autonomous Solarpunk Transit Trams along the central light-rail lanes
  for (const [tx, ty] of [[-26, -2.4], [38, 2.4]] as Array<[number, number]>) {
    add({
      primType: PRIM.TRANSIT_TRAM,
      matId: MAT.TRAM_HULL,
      asprsClass: ASPRS_CLASS.UNCLASSIFIED,
      weight: 75,
      min: [tx - 9.2, ty - 1.45, 0.22],
      max: [tx + 9.2, ty + 1.45, 3.65],
      p0: [tx, ty, 1.9, 9.0],
      p1: [1.35, 1.65, 0, 0],
      p2: [0, 0, 0, 0],
    });
  }

  // =========================================================================
  // 4. CLASSICAL-SOLARPUNK BOTANICAL ROTUNDA & REFLECTING LAGOON (CENTER = (0, 56, 0))
  // =========================================================================
  const rotX = 0.0;
  const rotY = 56.0;

  // Reflecting Lagoon Basin Rim & Terraced Promenade (Lagoon water sits at Y: 18..40, X: -46..46, Z = 0.06 m — NO points on calm water!)
  // South lagoon promenade coping edge (Y = 16.5..18.5)
  for (let x0 = -54; x0 < 54; x0 += 18) {
    add({
      primType: PRIM.STEPPED_TERRACE,
      matId: MAT.TRAVERTINE,
      asprsClass: ASPRS_CLASS.CURB,
      weight: 44,
      min: [x0, 15.5, 0.0],
      max: [x0 + 18, 18.8, 0.65],
      p0: [x0, 15.5, x0 + 18, 18.8],
      p1: [0.55, 3.0, 0, 0],
      p2: [0, 0, 0, 0],
    });
  }
  // West & East lagoon flanking terraces
  for (const side of [-1, 1]) {
    const x0 = side < 0 ? -56 : 45;
    const x1 = side < 0 ? -45 : 56;
    add({
      primType: PRIM.WALKWAY_SLAB,
      matId: MAT.TRAVERTINE,
      asprsClass: ASPRS_CLASS.GROUND,
      weight: 70,
      min: [x0, 15.5, 0.15],
      max: [x1, 66.0, 0.65],
      p0: [x0, 15.5, x1, 66.0],
      p1: [0.45, 1.8, 0, 0],
      p2: [0, 0, 0, 0],
    });
  }

  // Elevated Circular Travertine Rotunda Podium + Stepped Amphitheater (R = 23m, Z = 0..2.2m)
  // Built from 8 radial wedge sectors for tight AABBs!
  for (let i = 0; i < 8; i++) {
    const a0 = (i / 8) * Math.PI * 2;
    const a1 = ((i + 1) / 8) * Math.PI * 2;
    const am = (a0 + a1) * 0.5;
    const R = 23.0;
    const xs = [rotX, rotX + Math.cos(a0) * R, rotX + Math.cos(a1) * R, rotX + Math.cos(am) * R];
    const ys = [rotY, rotY + Math.sin(a0) * R, rotY + Math.sin(a1) * R, rotY + Math.sin(am) * R];
    add({
      primType: PRIM.STEPPED_TERRACE,
      matId: MAT.TRAVERTINE,
      asprsClass: ASPRS_CLASS.GROUND,
      weight: 95,
      min: [Math.min(...xs), Math.min(...ys), 0.0],
      max: [Math.max(...xs), Math.max(...ys), 2.35],
      p0: [rotX, rotY, R, 2.25],
      p1: [a0, a1, 1.0, 6.0], // circular stepped podium (mode=1, 6 steps)
      p2: [0, 0, 0, 0],
    });
  }

  // 16 Monumental Fluted Salmon-Terracotta Corinthian Columns aligned directly beneath the 8 rotunda arch piers!
  const rotColR = 16.5;
  for (let i = 0; i < 16; i++) {
    const ang = (i / 16) * Math.PI * 2;
    const cx = rotX + Math.cos(ang) * rotColR;
    const cy = rotY + Math.sin(ang) * rotColR;
    add({
      primType: PRIM.FLUTED_COLUMN,
      matId: i % 2 === 0 ? MAT.SALMON_COLUMN : MAT.OCHRE_COLUMN,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 82,
      min: [cx - 1.35, cy - 1.35, 2.2],
      max: [cx + 1.35, cy + 1.35, 17.2],
      p0: [cx, cy, 2.2, 0.88],
      p1: [14.8, 0.78, 24.0, 2.0], // height 14.8m, taper 0.78, 24 flutes, ornate plinth+capital
      p2: [ang, 0, 0, 0],
    });
  }

  // Circular Rotunda Entablature, Attic Drum & 8 Classical Arches (Z = 16.8..24.2 m)
  for (let i = 0; i < 8; i++) {
    const a0 = (i / 8) * Math.PI * 2;
    const a1 = ((i + 1) / 8) * Math.PI * 2;
    const am = (a0 + a1) * 0.5;
    const xA = rotX + Math.cos(a0) * rotColR;
    const yA = rotY + Math.sin(a0) * rotColR;
    const xB = rotX + Math.cos(a1) * rotColR;
    const yB = rotY + Math.sin(a1) * rotColR;
    const xm = (xA + xB) * 0.5;
    const ym = (yA + yB) * 0.5;
    const halfSpan = Math.hypot(xB - xA, yB - yA) * 0.5;
    const dx = (xB - xA) / (halfSpan * 2);
    const dy = (yB - yA) / (halfSpan * 2);
    add({
      primType: PRIM.ARCH_RIB,
      matId: MAT.TRAVERTINE,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 92,
      min: [Math.min(xA, xB) - 1.6, Math.min(yA, yB) - 1.6, 16.6],
      max: [Math.max(xA, xB) + 1.6, Math.max(yA, yB) + 1.6, 24.4],
      p0: [xm, ym, 16.8, halfSpan],
      p1: [dx, dy, 5.2, 2.0], // classical rotunda arch + cornice attic
      p2: [3.0, am, 0, 0],    // mode=3 (rotunda drum arch + entablature)
    });
  }

  // Soaring Coffered & Ribbed Geodesic Rotunda Dome (Z = 24.0..39.8 m, R = 16.8 m -> 12 angular sectors!)
  for (let i = 0; i < 12; i++) {
    const a0 = (i / 12) * Math.PI * 2;
    const a1 = ((i + 1) / 12) * Math.PI * 2;
    const am = (a0 + a1) * 0.5;
    const R = 17.2;
    const xs = [rotX, rotX + Math.cos(a0) * R, rotX + Math.cos(a1) * R, rotX + Math.cos(am) * R];
    const ys = [rotY, rotY + Math.sin(a0) * R, rotY + Math.sin(a1) * R, rotY + Math.sin(am) * R];
    add({
      primType: PRIM.DOME_SHELL,
      matId: MAT.GOLD_DOME,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 140,
      min: [Math.min(...xs) - 0.5, Math.min(...ys) - 0.5, 23.6],
      max: [Math.max(...xs) + 0.5, Math.max(...ys) + 0.5, 40.8],
      p0: [rotX, rotY, 24.0, 16.8], // center, baseZ, radius
      p1: [15.5, a0, a1, 1.0],      // domeHeight 15.5m, azimuth sector, coffered + golden ribs + lantern
      p2: [0, 0, 0, 0],
    });
  }

  // =========================================================================
  // 5. CURVED TWIN PERISTYLE COLONNADE WINGS EMBRACING THE LAGOON (24 FLUTED COLUMNS + ENTABLATURE)
  // =========================================================================
  for (const side of [-1, 1]) {
    const wingCenterX = side * 6.0;
    const wingCenterY = 44.0;
    const wingR = 39.0;
    const nCols = 10;
    for (let i = 0; i < nCols; i++) {
      const t = i / (nCols - 1);
      // Sweep from behind the rotunda out toward the lagoon shoreline
      const ang = side < 0
        ? (Math.PI * 0.62 + t * Math.PI * 0.48)
        : (Math.PI * 0.38 - t * Math.PI * 0.48);
      const cx = wingCenterX + Math.cos(ang) * wingR;
      const cy = wingCenterY + Math.sin(ang) * wingR;
      // Double colonnade pair (inner + outer column)
      for (const dr of [-1.8, 1.8]) {
        const px = cx + Math.cos(ang) * dr;
        const py = cy + Math.sin(ang) * dr;
        add({
          primType: PRIM.FLUTED_COLUMN,
          matId: MAT.OCHRE_COLUMN,
          asprsClass: ASPRS_CLASS.BUILDING,
          weight: 52,
          min: [px - 0.95, py - 0.95, 0.4],
          max: [px + 0.95, py + 0.95, 12.6],
          p0: [px, py, 0.4, 0.62],
          p1: [11.8, 0.82, 20.0, 2.0],
          p2: [ang, 0, 0, 0],
        });
      }
      // Connecting entablature / vine-draped pergola beam between consecutive column pairs
      if (i + 1 < nCols) {
        const tNext = (i + 1) / (nCols - 1);
        const angN = side < 0
          ? (Math.PI * 0.62 + tNext * Math.PI * 0.48)
          : (Math.PI * 0.38 - tNext * Math.PI * 0.48);
        const nx = wingCenterX + Math.cos(angN) * wingR;
        const ny = wingCenterY + Math.sin(angN) * wingR;
        const mx = (cx + nx) * 0.5;
        const my = (cy + ny) * 0.5;
        const len = Math.hypot(nx - cx, ny - cy);
        add({
          primType: PRIM.ARCH_RIB,
          matId: MAT.TRAVERTINE,
          asprsClass: ASPRS_CLASS.BUILDING,
          weight: 54,
          min: [Math.min(cx, nx) - 2.6, Math.min(cy, ny) - 2.6, 11.8],
          max: [Math.max(cx, nx) + 2.6, Math.max(cy, ny) + 2.6, 15.6],
          p0: [mx, my, 12.0, len * 0.52],
          p1: [(nx - cx) / len, (ny - cy) / len, 1.4, 2.4],
          p2: [3.0, ang, 0, 0],
        });
      }
    }
  }

  // =========================================================================
  // 6. TERRACED SOLARPUNK PAVILIONS & SOUTH MARINA PARK GARDENS (Y: -56..-16)
  // =========================================================================
  // South park lawn & terraced stone walkways
  for (let x0 = -78; x0 < 78; x0 += 26) {
    add({
      primType: PRIM.WALKWAY_SLAB,
      matId: MAT.TRAVERTINE,
      asprsClass: ASPRS_CLASS.GROUND,
      weight: 80,
      min: [x0, -52, 0.05],
      max: [x0 + 26, -15.5, 0.35],
      p0: [x0, -52, x0 + 26, -15.5],
      p1: [0.18, 2.5, 1.0, 0], // flag=1 -> garden lawn + warm travertine paths
      p2: [0, 0, 0, 0],
    });
  }

  // Two Cantilevered Terracotta-and-Glass Solarpunk Pavilions flanking the south boulevard
  for (const side of [-1, 1]) {
    const bx = side * 46;
    const by = -32;
    // Ground floor stone & glass volume
    add({
      primType: PRIM.BOX_STRUCT,
      matId: MAT.TERRACOTTA,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 165,
      min: [bx - 16, by - 10, 0.15],
      max: [bx + 16, by + 10, 9.6],
      p0: [bx, by, 4.9, 16.0],
      p1: [10.0, 4.7, 0.0, 3.0], // mode=3 (glazed solarpunk facade with cantilevered louvers & warm interior glow)
      p2: [0, 0, 0, 0],
    });
    // Setback terraced second story with rooftop botanical pergola
    add({
      primType: PRIM.BOX_STRUCT,
      matId: MAT.SOLAR_GLASS,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 120,
      min: [bx - 12, by - 7.5, 9.5],
      max: [bx + 12, by + 7.5, 17.2],
      p0: [bx, by, 13.35, 12.0],
      p1: [7.5, 3.85, 0.0, 3.0],
      p2: [1, 0, 0, 0],
    });
    // Rooftop hanging garden trees on top of each pavilion!
    for (const dx of [-7, 0, 7]) {
      add({
        primType: PRIM.CANOPY_TREE,
        matId: MAT.FOLIAGE,
        asprsClass: ASPRS_CLASS.VEGETATION,
        weight: 34,
        min: [bx + dx - 2.6, by - 2.6, 17.0],
        max: [bx + dx + 2.6, by + 2.6, 22.8],
        p0: [bx + dx, by, 17.1, 2.3],
        p1: [5.5, 1.0, 0, 0],
        p2: [0, 0, 0, 0],
      });
    }
  }

  // Sculptural Solar Lotus Streetlamps & Helical Wind-Spires along the Avenue
  for (const side of [-1, 1]) {
    const ly = side * 11.2;
    for (const lx of [-72, -48, -16, 16, 48, 72]) {
      add({
        primType: PRIM.FLUTED_COLUMN,
        matId: MAT.BRONZE_PYLON,
        asprsClass: ASPRS_CLASS.UNCLASSIFIED,
        weight: 16,
        min: [lx - 0.85, ly - 0.85, 0.16],
        max: [lx + 0.85, ly + 0.85, 9.2],
        p0: [lx, ly, 0.16, 0.22],
        p1: [8.8, 0.55, 8.0, 3.0], // mode=3 (solar lotus lamp post with glowing top crown)
        p2: [0, 0, 0, 0],
      });
    }
  }

  // =========================================================================
  // 7. LUSH MEDITERRANEAN CYPRESS & COASTAL OAK GROVES (FRAMING LAGOON & PARK)
  // =========================================================================
  const trees: Array<[number, number, number, number, number]> = [
    // [x, y, groundZ, canopyRadius, height] — Cypress spires flanking colonnade & lagoon
    [-54, 24, 0.4, 3.2, 16.5], [-56, 36, 0.4, 3.6, 18.0], [-52, 50, 0.4, 4.0, 17.5],
    [-42, 64, 0.4, 4.6, 16.0], [-28, 74, 0.4, 4.8, 17.0], [28, 74, 0.4, 4.8, 17.0],
    [42, 64, 0.4, 4.6, 16.0],  [52, 50, 0.4, 4.0, 17.5],  [56, 36, 0.4, 3.6, 18.0],
    [54, 24, 0.4, 3.2, 16.5],  [0, 82, 0.4, 5.2, 19.0],   [-14, 80, 0.4, 4.5, 18.0],
    [14, 80, 0.4, 4.5, 18.0],
    // Coastal Oaks along the South Park & Boulevard edges
    [-22, -20, 0.2, 5.4, 11.5], [-8, -26, 0.2, 5.8, 12.2], [8, -26, 0.2, 5.8, 12.2],
    [22, -20, 0.2, 5.4, 11.5],  [-68, -22, 0.2, 5.6, 13.0], [68, -22, 0.2, 5.6, 13.0],
    [-24, -42, 0.2, 6.0, 13.5], [0, -44, 0.2, 6.4, 14.0],   [24, -42, 0.2, 6.0, 13.5],
    [-72, 18, 0.3, 4.8, 15.0],  [72, 18, 0.3, 4.8, 15.0],
  ];
  for (const [tx, ty, tz, rad, h] of trees) {
    add({
      primType: PRIM.CANOPY_TREE,
      matId: MAT.FOLIAGE,
      asprsClass: ASPRS_CLASS.VEGETATION,
      weight: rad * h * 1.4,
      min: [tx - rad, ty - rad, tz],
      max: [tx + rad, ty + rad, tz + h],
      p0: [tx, ty, tz, rad],
      p1: [h, h > 15.5 ? 2.0 : 1.0, 0, 0], // style 2 = slender Mediterranean cypress, style 1 = coastal oak
      p2: [0, 0, 0, 0],
    });
  }

  return prims;
}

/** 30-bit Morton code for spatial locality sorting of batches */
function expandBits10(v: number): number {
  let x = Math.max(0, Math.min(1023, v | 0));
  x = (x | (x << 16)) & 0x030000ff;
  x = (x | (x << 8)) & 0x0300f00f;
  x = (x | (x << 4)) & 0x030c30c3;
  x = (x | (x << 2)) & 0x09249249;
  return x;
}

export function morton3D(nx: number, ny: number, nz: number): number {
  return (
    expandBits10(Math.floor(nx * 1023)) |
    (expandBits10(Math.floor(ny * 1023)) << 1) |
    (expandBits10(Math.floor(nz * 1023)) << 2)
  );
}

/** Packs architectural primitives into the 64-byte-per-record GPU primitive table */
export function packPrimTableBuffer(primitives: ScenePrimitive[]): ArrayBuffer {
  const primTableBuffer = new ArrayBuffer(Math.max(1, primitives.length) * PRIM_RECORD_STRIDE_U32 * 4);
  const ptF32 = new Float32Array(primTableBuffer);
  const ptU32 = new Uint32Array(primTableBuffer);
  for (let i = 0; i < primitives.length; i++) {
    const p = primitives[i];
    const off = i * PRIM_RECORD_STRIDE_U32;
    ptU32[off + 0] = p.primType;
    ptU32[off + 1] = p.matId;
    ptU32[off + 2] = p.asprsClass;
    ptU32[off + 3] = 0;
    ptF32[off + 4] = p.p0[0];
    ptF32[off + 5] = p.p0[1];
    ptF32[off + 6] = p.p0[2];
    ptF32[off + 7] = p.p0[3];
    ptF32[off + 8] = p.p1[0];
    ptF32[off + 9] = p.p1[1];
    ptF32[off + 10] = p.p1[2];
    ptF32[off + 11] = p.p1[3];
    ptF32[off + 12] = p.p2[0];
    ptF32[off + 13] = p.p2[1];
    ptF32[off + 14] = p.p2[2];
    ptF32[off + 15] = p.p2[3];
  }
  return primTableBuffer;
}

/**
 * Compiles the architectural scene into `ceil(targetPoints / 8192)` Morton-ordered spatial batches
 * distributed proportionally by primitive surface area, partitioned cleanly into shards respecting
 * `maxPointsPerShard` (guaranteeing every individual stream stays within `maxStorageBufferBindingSize`).
 */
export function compileSceneBatches(
  targetPoints: number,
  maxPointsPerShard: number,
): CompiledSceneBatches {
  const primitives = buildSolarpunkScenePrimitives();

  // Compute global scene AABB
  const sceneMin: Vec3 = [Infinity, Infinity, Infinity];
  const sceneMax: Vec3 = [-Infinity, -Infinity, -Infinity];
  let totalWeight = 0;
  for (const p of primitives) {
    totalWeight += p.weight;
    for (let k = 0; k < 3; k++) {
      if (p.min[k] < sceneMin[k]) sceneMin[k] = p.min[k];
      if (p.max[k] > sceneMax[k]) sceneMax[k] = p.max[k];
    }
  }

  const invSpan: Vec3 = [
    1 / Math.max(1e-3, sceneMax[0] - sceneMin[0]),
    1 / Math.max(1e-3, sceneMax[1] - sceneMin[1]),
    1 / Math.max(1e-3, sceneMax[2] - sceneMin[2]),
  ];

  // Assign batch counts to primitives proportionally to surface area (at least 1 batch per primitive)
  const desiredBatches = Math.max(primitives.length, Math.round(targetPoints / BATCH_SIZE));
  const counts = new Uint32Array(primitives.length);
  let assigned = 0;
  for (let i = 0; i < primitives.length; i++) {
    const exact = (primitives[i].weight / totalWeight) * desiredBatches;
    const c = Math.max(1, Math.floor(exact));
    counts[i] = c;
    assigned += c;
  }

  // Distribute remaining batches to highest-weight primitives so total matches desiredBatches cleanly
  const orderByWeight = primitives.map((_, i) => i).sort((a, b) => primitives[b].weight - primitives[a].weight);
  let cursor = 0;
  while (assigned < desiredBatches) {
    counts[orderByWeight[cursor % orderByWeight.length]]++;
    assigned++;
    cursor++;
  }
  while (assigned > desiredBatches) {
    let reduced = false;
    for (const idx of orderByWeight) {
      if (counts[idx] > 1 && assigned > desiredBatches) {
        counts[idx]--;
        assigned--;
        reduced = true;
      }
    }
    if (!reduced) break;
  }

  interface RawBatch {
    primIndex: number;
    primType: number;
    tiledX: boolean;
    subIndex: number;
    subCount: number;
    min: Vec3;
    max: Vec3;
    morton: number;
    spacing: number;
  }

  const rawBatches: RawBatch[] = [];
  for (let i = 0; i < primitives.length; i++) {
    const p = primitives[i];
    const nSub = counts[i];
    const cx = (p.min[0] + p.max[0]) * 0.5;
    const cy = (p.min[1] + p.max[1]) * 0.5;
    const cz = (p.min[2] + p.max[2]) * 0.5;
    const mCode = morton3D((cx - sceneMin[0]) * invSpan[0], (cy - sceneMin[1]) * invSpan[1], (cz - sceneMin[2]) * invSpan[2]);

    // Estimate average inter-point spacing inside this primitive
    const dx = Math.max(0.2, p.max[0] - p.min[0]);
    const dy = Math.max(0.2, p.max[1] - p.min[1]);
    const dz = Math.max(0.2, p.max[2] - p.min[2]);
    const approxArea = Math.max(1.0, 2 * (dx * dy + dy * dz + dz * dx) * 0.35);
    const spacing = Math.sqrt(approxArea / (nSub * BATCH_SIZE));

    // Spatial sub-batch tiling along X for planar/linear primitives!
    // Keeps each batch AABB tight (~0.5-3 m) for crisp precision in 8 B/pt mode AND tighter Hi-Z occlusion!
    const canTileX =
      nSub > 1 &&
      (p.primType === PRIM.ROAD_CROWN ||
        p.primType === PRIM.CURB_SEGMENT ||
        p.primType === PRIM.WALKWAY_SLAB ||
        (p.primType === PRIM.STEPPED_TERRACE && p.p1[2] < 0.5));

    for (let s = 0; s < nSub; s++) {
      let bMin: Vec3 = p.min;
      let bMax: Vec3 = p.max;
      if (canTileX) {
        const xSpan = p.max[0] - p.min[0];
        const t0 = s / nSub;
        const t1 = (s + 1) / nSub;
        bMin = [p.min[0] + xSpan * t0 - 0.02, p.min[1], p.min[2]];
        bMax = [p.min[0] + xSpan * t1 + 0.02, p.max[1], p.max[2]];
      }
      const bcx = (bMin[0] + bMax[0]) * 0.5;
      const bcy = (bMin[1] + bMax[1]) * 0.5;
      const bcz = (bMin[2] + bMax[2]) * 0.5;
      const subMorton = canTileX
        ? morton3D((bcx - sceneMin[0]) * invSpan[0], (bcy - sceneMin[1]) * invSpan[1], (bcz - sceneMin[2]) * invSpan[2])
        : mCode;
      rawBatches.push({
        primIndex: i,
        primType: p.primType,
        tiledX: canTileX,
        subIndex: s,
        subCount: nSub,
        min: bMin,
        max: bMax,
        morton: subMorton,
        spacing,
      });
    }
  }

  // Sort spatially by Morton code so nearby batches share cache & shard locality!
  rawBatches.sort((a, b) => (a.morton - b.morton) || (a.primIndex - b.primIndex) || (a.subIndex - b.subIndex));

  const batchCount = rawBatches.length;
  const totalPoints = batchCount * BATCH_SIZE;

  // Partition into shards without crossing batch boundaries
  const maxBatchesPerShard = Math.max(1, Math.floor(maxPointsPerShard / BATCH_SIZE));
  const shardBatchRanges: Array<{ shardIndex: number; firstBatch: number; batchCount: number; pointCount: number }> = [];

  const batchHeaderBuffer = new ArrayBuffer(batchCount * BATCH_HEADER_STRIDE_U32 * 4);
  const bhF32 = new Float32Array(batchHeaderBuffer);
  const bhU32 = new Uint32Array(batchHeaderBuffer);

  const cpuOrigins = new Float64Array(batchCount * 3);
  const cpuExtents = new Float64Array(batchCount * 3);
  const cpuShardIdx = new Uint16Array(batchCount);
  const cpuStartInShard = new Uint32Array(batchCount);
  const cpuCounts = new Uint16Array(batchCount);

  let firstB = 0;
  let shardIdx = 0;
  while (firstB < batchCount) {
    const countInShard = Math.min(maxBatchesPerShard, batchCount - firstB);
    shardBatchRanges.push({
      shardIndex: shardIdx,
      firstBatch: firstB,
      batchCount: countInShard,
      pointCount: countInShard * BATCH_SIZE,
    });
    for (let localB = 0; localB < countInShard; localB++) {
      const bIdx = firstB + localB;
      const b = rawBatches[bIdx];
      const ox = b.min[0];
      const oy = b.min[1];
      const oz = b.min[2];
      const ex = Math.max(0.05, b.max[0] - b.min[0]);
      const ey = Math.max(0.05, b.max[1] - b.min[1]);
      const ez = Math.max(0.05, b.max[2] - b.min[2]);
      const startPt = localB * BATCH_SIZE;

      const off = bIdx * BATCH_HEADER_STRIDE_U32;
      bhF32[off + 0] = ox;
      bhF32[off + 1] = oy;
      bhF32[off + 2] = oz;
      bhU32[off + 3] = startPt;
      bhF32[off + 4] = ex;
      bhF32[off + 5] = ey;
      bhF32[off + 6] = ez;
      bhU32[off + 7] = BATCH_SIZE;
      bhF32[off + 8] = b.spacing;
      // Full 16-bit subIndex (0..65535) | 16-bit subCount (1..65535) — zero 12-bit overflow!
      bhU32[off + 9] = ((b.subIndex & 0xffff) | ((b.subCount & 0xffff) << 16)) >>> 0;
      // typeFlags: shardIdx (0..7) | primType (8..15) | tiledX (bit 16)
      bhU32[off + 10] = ((shardIdx & 0xff) | ((b.primType & 0xff) << 8) | (b.tiledX ? 0x10000 : 0)) >>> 0;
      bhU32[off + 11] = b.primIndex;

      cpuOrigins[bIdx * 3 + 0] = ox;
      cpuOrigins[bIdx * 3 + 1] = oy;
      cpuOrigins[bIdx * 3 + 2] = oz;
      cpuExtents[bIdx * 3 + 0] = ex;
      cpuExtents[bIdx * 3 + 1] = ey;
      cpuExtents[bIdx * 3 + 2] = ez;
      cpuShardIdx[bIdx] = shardIdx;
      cpuStartInShard[bIdx] = startPt;
      cpuCounts[bIdx] = BATCH_SIZE;
    }
    firstB += countInShard;
    shardIdx++;
  }

  const primTableBuffer = packPrimTableBuffer(primitives);

  return {
    primitives,
    batchCount,
    totalPoints,
    batchHeaderBuffer,
    primTableBuffer,
    cpuOrigins,
    cpuExtents,
    cpuShardIdx,
    cpuStartInShard,
    cpuCounts,
    shardBatchRanges,
    sceneBounds: { min: sceneMin, max: sceneMax },
  };
}
