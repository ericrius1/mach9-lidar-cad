/**
 * Phase 2: 5.0 Billion Point Hierarchical Virtual Octree (HLOD) + O(1) GPU LRU VRAM Page Cache
 *
 * Expands the Solarpunk San Francisco Bayfront into 4 architectural districts (~480 m x 250 m x 56 m)
 * represented as a 610,352-node sparse spatial HLOD hierarchy (610,352 * 8,192 = 5,000,003,584 canonical points).
 *
 * Key invariants (guaranteed zero-hole rendering & bounded VRAM):
 *   1. L0 roots (~550 nodes, ~4.5M pts) are permanently pinned in VRAM slots so every surface always has a fallback.
 *   2. Hierarchy Residency Invariant: a node is resident only if its parent is resident; LRU eviction is leaf-first
 *      (`residentChildCount === 0`) and never evicts pages touched within the last 8 frames.
 *   3. Parent `allChildrenResident` bit (bit 31 of `pageTable[node]`) flips to 1 only when ALL children are materialized,
 *      so cut transitions between coarse parent and fine children are atomic with zero holes and zero overlap!
 *   4. Abstract `VirtualPageJob` output lets GPU procedural generation (Phase 2), Rust WASM LAS/LAZ packing (Phase 3),
 *      and HTTP Range COPC streaming (Phase 4) share the exact same LRU slot pool and rasterizer!
 */
import { type Vec3 } from './math';
import { BATCH_SIZE } from './profiles';
import { ASPRS_CLASS } from './rendererTypes';
import type { SurveyorWasmCore } from './wasmCore';
import {
  BATCH_HEADER_STRIDE_U32,
  MAT,
  PRIM,
  type ScenePrimitive,
  buildSolarpunkScenePrimitives,
  morton3D,
  packPrimTableBuffer,
} from './sceneSpec';

export const VIRTUAL_NODE_STRIDE_U32 = 16; // 64 bytes per VirtualNode on GPU (16-byte aligned, zero denormals!)
export const VIRTUAL_PAGE_SIZE = BATCH_SIZE; // 8,192 points per virtual octree page
export const ARENA_SLOTS = 16384;          // 16,384 slots/arena = 134,217,728 pts/arena (512 MiB per 4B stream, < 65,535 dispatch limit!)

export const PT_RESIDENT_BIT = 0x40000000;
export const PT_ALL_KIDS_BIT = 0x80000000;
export const PT_SLOT_MASK = 0x00ffffff;

/**
 * Expands the signature Central Marina Viaduct & Botanical Rotunda Plaza with 3 surrounding
 * Solarpunk San Francisco Bayfront districts for a true city-scale 5.0B-point canvas:
 *   - District 0 (Center, x in [-96, 96]): Twin-pylon suspension viaduct + Botanical Rotunda + Mirror Lagoon
 *   - District 1 (West,   x in [-246, -96]): Golden Gate Solar Promenade, western span, pergola & wind spires
 *   - District 2 (East,   x in [96, 246]): Marina Ferry Concourse, cantilevered pier & Crystal Conservatory
 *   - District 3 (North,  y in [94, 178]): Hillside Botanical Terraces & Solarpunk Eco-Towers
 */
export function buildBayfrontCityPrimitives(): ScenePrimitive[] {
  const prims = buildSolarpunkScenePrimitives();

  const addBox = (
    cx: number,
    cy: number,
    cz: number,
    hx: number,
    hy: number,
    hz: number,
    taper: number,
    style: number,
    matId: number,
    cls: number,
    weightMul = 1.0,
  ) => {
    const area = 2 * (4 * hx * hy + 4 * hx * hz + 4 * hy * hz);
    prims.push({
      primType: PRIM.BOX_STRUCT,
      matId,
      asprsClass: cls,
      weight: area * weightMul,
      min: [cx - hx - 0.12, cy - hy - 0.12, cz - hz - 0.06],
      max: [cx + hx + 0.12, cy + hy + 0.12, cz + hz + 0.06],
      p0: [cx, cy, cz, hx],
      p1: [hy, hz, taper, style],
      p2: [0, 0, 0, 0],
    });
  };

  // ---- DISTRICT 1: WEST GOLDEN GATE SOLAR PROMENADE (x in [-246, -96]) ----
  prims.push({
    primType: PRIM.ROAD_CROWN,
    matId: MAT.ASPHALT,
    asprsClass: ASPRS_CLASS.ROAD,
    weight: 150 * 18.8 * 1.15,
    min: [-246, -9.4, -0.04],
    max: [-96, 9.4, 0.24],
    p0: [-246, -9.4, -96, 9.4],
    p1: [0.19, 0.02, 0, 0],
    p2: [0, 0, 0, 0],
  });
  for (const side of [-1, 1]) {
    const cy = side * 9.35;
    prims.push({
      primType: PRIM.CURB_SEGMENT,
      matId: MAT.CONCRETE_CURB,
      asprsClass: ASPRS_CLASS.CURB,
      weight: 150 * 1.25 * 1.1,
      min: [-246, cy - 0.45, -0.02],
      max: [-96, cy + 0.45, 0.20],
      p0: [-246, cy, -96, 0.16],
      p1: [side, 0, 0, 0],
      p2: [0, 0, 0, 0],
    });
  }
  prims.push({
    primType: PRIM.WALKWAY_SLAB,
    matId: MAT.TRAVERTINE,
    asprsClass: ASPRS_CLASS.GROUND,
    weight: 150 * 32 * 0.9,
    min: [-246, 9.5, 0.05],
    max: [-96, 42.0, 0.35],
    p0: [-246, 9.5, -96, 42.0],
    p1: [0.18, 2.4, 0, 0],
    p2: [0, 0, 0, 0],
  });
  prims.push({
    primType: PRIM.WALKWAY_SLAB,
    matId: MAT.FOLIAGE,
    asprsClass: ASPRS_CLASS.GROUND,
    weight: 150 * 44 * 0.75,
    min: [-246, -54, -0.05],
    max: [-96, -9.5, 0.40],
    p0: [-246, -54, -96, -9.5],
    p1: [0.14, 2.0, 1.0, 0],
    p2: [0, 0, 0, 0],
  });
  // West secondary Art-Deco suspension tower pair (x = -168)
  for (const pyY of [-12.6, 12.6]) {
    addBox(-168, pyY, 21.5, 2.2, 2.4, 21.5, 0.18, 2.0, MAT.BRONZE_PYLON, ASPRS_CLASS.BUILDING, 1.35);
    addBox(-168, pyY, 44.5, 1.0, 1.0, 2.6, 0.75, 2.0, MAT.GOLD_DOME, ASPRS_CLASS.BUILDING, 1.1);
  }
  prims.push({
    primType: PRIM.ARCH_RIB,
    matId: MAT.GOLD_DOME,
    asprsClass: ASPRS_CLASS.BUILDING,
    weight: 26 * 4.5,
    min: [-170, -12.6, 26],
    max: [-166, 12.6, 36],
    p0: [-168, 0, 27.5, 11.4],
    p1: [0, 1, 5.2, 1.4],
    p2: [1.0, 0, 0, 0],
  });
  // West suspension cables & overhead transit wires
  for (const pyY of [-12.6, 12.6]) {
    prims.push({
      primType: PRIM.CATENARY_CABLE,
      matId: MAT.CABLE_STEEL,
      asprsClass: ASPRS_CLASS.WIRE,
      weight: 150 * 1.4,
      min: [-246, pyY - 0.5, 5.5],
      max: [-96, pyY + 0.5, 42.5],
      p0: [-246, pyY, 9.5, 0.24],
      p1: [-96, pyY, 9.5, 0],
      p2: [78, 9.5, 31.5, 0], // Straight-catenary visual drape
    });
  }
  for (const wy of [-2.4, 2.4]) {
    prims.push({
      primType: PRIM.CATENARY_CABLE,
      matId: MAT.CABLE_STEEL,
      asprsClass: ASPRS_CLASS.WIRE,
      weight: 150 * 0.6,
      min: [-246, wy - 0.2, 5.4],
      max: [-96, wy + 0.2, 6.4],
      p0: [-246, wy, 6.1, 0.055],
      p1: [-96, wy, 6.1, 0.32],
      p2: [0, 0, 0, 2.0],
    });
  }
  // West photovoltaic leaf-ribbed promenade arches + coastal amphitheater + wind spires
  for (let i = 0; i < 6; i++) {
    const ax = -226 + i * 22;
    prims.push({
      primType: PRIM.ARCH_RIB,
      matId: MAT.SOLAR_GLASS,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 16 * 5.2,
      min: [ax - 3.2, 14, 0],
      max: [ax + 3.2, 34, 13.5],
      p0: [ax, 24, 0.2, 9.5],
      p1: [0, 1, 11.2, 2.6],
      p2: [2.0, 0, 0, 0],
    });
  }
  prims.push({
    primType: PRIM.STEPPED_TERRACE,
    matId: MAT.TRAVERTINE,
    asprsClass: ASPRS_CLASS.GROUND,
    weight: 42 * 42 * 0.9,
    min: [-202, 38, 0],
    max: [-142, 96, 4.4],
    p0: [-172, 66, 26, 4.0],
    p1: [-Math.PI, Math.PI, 1.0, 7.0],
    p2: [0, 0, 0, 0],
  });
  for (const sx of [-212, -132]) {
    prims.push({
      primType: PRIM.FLUTED_COLUMN,
      matId: MAT.SOLAR_GLASS,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 34 * 12,
      min: [sx - 4.2, 58 - 4.2, 0],
      max: [sx + 4.2, 58 + 4.2, 36],
      p0: [sx, 58, 0.2, 0.95],
      p1: [34, 0.35, 16, 3.0],
      p2: [0, 0, 0, 0],
    });
  }
  addBox(-192, -32, 9.5, 22, 12, 9.5, 0.0, 3.0, MAT.TERRACOTTA, ASPRS_CLASS.BUILDING, 1.0);
  addBox(-132, -34, 7.5, 18, 11, 7.5, 0.0, 3.0, MAT.TERRACOTTA, ASPRS_CLASS.BUILDING, 1.0);
  prims.push({
    primType: PRIM.TRANSIT_TRAM,
    matId: MAT.TRAM_HULL,
    asprsClass: ASPRS_CLASS.UNCLASSIFIED,
    weight: 18 * 8,
    min: [-152, -4.1, 0.15],
    max: [-134, -0.7, 3.9],
    p0: [-143, -2.4, 2.0, 8.8],
    p1: [1.55, 1.75, 0, 0],
    p2: [0, 0, 0, 0],
  });

  // ---- DISTRICT 2: EAST MARINA FERRY CONCOURSE & CRYSTAL CONSERVATORY (x in [96, 246]) ----
  prims.push({
    primType: PRIM.ROAD_CROWN,
    matId: MAT.ASPHALT,
    asprsClass: ASPRS_CLASS.ROAD,
    weight: 150 * 18.8 * 1.15,
    min: [96, -9.4, -0.04],
    max: [246, 9.4, 0.24],
    p0: [96, -9.4, 246, 9.4],
    p1: [0.19, 0.02, 0, 0],
    p2: [0, 0, 0, 0],
  });
  for (const side of [-1, 1]) {
    const cy = side * 9.35;
    prims.push({
      primType: PRIM.CURB_SEGMENT,
      matId: MAT.CONCRETE_CURB,
      asprsClass: ASPRS_CLASS.CURB,
      weight: 150 * 1.25 * 1.1,
      min: [96, cy - 0.45, -0.02],
      max: [246, cy + 0.45, 0.20],
      p0: [96, cy, 246, 0.16],
      p1: [side, 0, 0, 0],
      p2: [0, 0, 0, 0],
    });
  }
  prims.push({
    primType: PRIM.WALKWAY_SLAB,
    matId: MAT.TRAVERTINE,
    asprsClass: ASPRS_CLASS.GROUND,
    weight: 150 * 58 * 0.9,
    min: [96, 9.5, 0.05],
    max: [246, 68.0, 0.45],
    p0: [96, 9.5, 246, 68.0],
    p1: [0.22, 2.8, 0, 0],
    p2: [0, 0, 0, 0],
  });
  prims.push({
    primType: PRIM.WALKWAY_SLAB,
    matId: MAT.FOLIAGE,
    asprsClass: ASPRS_CLASS.GROUND,
    weight: 150 * 44 * 0.75,
    min: [96, -54, -0.05],
    max: [246, -9.5, 0.40],
    p0: [96, -54, 246, -9.5],
    p1: [0.14, 2.0, 1.0, 0],
    p2: [0, 0, 0, 0],
  });
  // East Crystal Botanical Conservatory (12 fluted columns + 16m ribbed dome @ [168, 52])
  const consCx = 168;
  const consCy = 52;
  const consR = 15.5;
  prims.push({
    primType: PRIM.STEPPED_TERRACE,
    matId: MAT.TRAVERTINE,
    asprsClass: ASPRS_CLASS.GROUND,
    weight: 38 * 38 * 0.9,
    min: [consCx - 20, consCy - 20, 0],
    max: [consCx + 20, consCy + 20, 2.6],
    p0: [consCx, consCy, 19.5, 2.2],
    p1: [-Math.PI, Math.PI, 1.0, 5.0],
    p2: [0, 0, 0, 0],
  });
  for (let i = 0; i < 12; i++) {
    const ang = (i / 12) * Math.PI * 2;
    const cx = consCx + Math.cos(ang) * consR;
    const cy = consCy + Math.sin(ang) * consR;
    prims.push({
      primType: PRIM.FLUTED_COLUMN,
      matId: i % 2 === 0 ? MAT.OCHRE_COLUMN : MAT.SALMON_COLUMN,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 14 * 8,
      min: [cx - 1.2, cy - 1.2, 2.0],
      max: [cx + 1.2, cy + 1.2, 16.5],
      p0: [cx, cy, 2.2, 0.68],
      p1: [14.0, 0.85, 20, 2.0],
      p2: [0, 0, 0, 0],
    });
  }
  prims.push({
    primType: PRIM.DOME_SHELL,
    matId: MAT.GOLD_DOME,
    asprsClass: ASPRS_CLASS.BUILDING,
    weight: 2 * Math.PI * consR * consR * 1.4,
    min: [consCx - consR - 0.8, consCy - consR - 0.8, 15.8],
    max: [consCx + consR + 0.8, consCy + consR + 0.8, 33.5],
    p0: [consCx, consCy, 16.0, consR],
    p1: [14.5, 0, Math.PI * 2, 0],
    p2: [0, 0, 0, 0],
  });
  // East ferry concourse vaulted arches + waterfront pavilions
  for (let i = 0; i < 4; i++) {
    const fx = 114 + i * 18;
    prims.push({
      primType: PRIM.ARCH_RIB,
      matId: MAT.SOLAR_GLASS,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 24 * 6.0,
      min: [fx - 3.0, 12, 0],
      max: [fx + 3.0, 38, 16],
      p0: [fx, 25, 0.2, 12.2],
      p1: [0, 1, 14.2, 2.8],
      p2: [2.0, 0, 0, 0],
    });
  }
  addBox(138, -32, 10.5, 20, 12, 10.5, 0.0, 3.0, MAT.TERRACOTTA, ASPRS_CLASS.BUILDING, 1.0);
  addBox(198, -32, 13.0, 22, 13, 13.0, 0.0, 3.0, MAT.TERRACOTTA, ASPRS_CLASS.BUILDING, 1.0);
  prims.push({
    primType: PRIM.TRANSIT_TRAM,
    matId: MAT.TRAM_HULL,
    asprsClass: ASPRS_CLASS.UNCLASSIFIED,
    weight: 18 * 8,
    min: [148, 0.7, 0.15],
    max: [166, 4.1, 3.9],
    p0: [157, 2.4, 2.0, 8.8],
    p1: [1.55, 1.75, 0, 0],
    p2: [0, 0, 0, 0],
  });

  // ---- DISTRICT 3: NORTH BAY TERRACE & SOLARPUNK HILLSIDE ECO-TOWERS (y in [94, 178]) ----
  prims.push({
    primType: PRIM.STEPPED_TERRACE,
    matId: MAT.TRAVERTINE,
    asprsClass: ASPRS_CLASS.GROUND,
    weight: 340 * 32 * 0.85,
    min: [-175, 92, 0],
    max: [175, 126, 5.2],
    p0: [-175, 92, 175, 126],
    p1: [4.6, 0, 0, 0],
    p2: [0, 0, 0, 0],
  });
  prims.push({
    primType: PRIM.WALKWAY_SLAB,
    matId: MAT.FOLIAGE,
    asprsClass: ASPRS_CLASS.GROUND,
    weight: 360 * 56 * 0.75,
    min: [-185, 124, 4.0],
    max: [185, 180, 5.4],
    p0: [-185, 124, 185, 180],
    p1: [4.6, 2.5, 1.0, 0],
    p2: [0, 0, 0, 0],
  });
  const ecoTowers: Array<[number, number, number, number, number]> = [
    [-148, 146, 15, 12, 18],
    [-92, 150, 14, 11, 22],
    [-34, 156, 16, 12, 26],
    [34, 156, 16, 12, 26],
    [92, 150, 14, 11, 22],
    [148, 146, 15, 12, 18],
  ];
  for (const [tx, ty, hx, hy, hz] of ecoTowers) {
    addBox(tx, ty, 4.6 + hz, hx, hy, hz, 0.06, 3.0, MAT.TERRACOTTA, ASPRS_CLASS.BUILDING, 1.05);
    // Crown skylight lantern + rooftop garden deck
    addBox(tx, ty, 4.6 + hz * 2 + 1.6, hx * 0.55, hy * 0.55, 1.6, 0.25, 2.0, MAT.GOLD_DOME, ASPRS_CLASS.BUILDING, 0.9);
  }
  // Elevated skybridge arches linking the central eco-towers
  for (const bx of [-63, 0, 63]) {
    prims.push({
      primType: PRIM.ARCH_RIB,
      matId: MAT.GOLD_DOME,
      asprsClass: ASPRS_CLASS.BUILDING,
      weight: 34 * 5.0,
      min: [bx - 16, 149, 24],
      max: [bx + 16, 157, 34],
      p0: [bx, 153, 25.0, 15.5],
      p1: [1, 0, 6.2, 3.2],
      p2: [1.0, 0, 0, 0],
    });
  }

  // ---- LUSH COASTAL CYPRESS & OAK GROVES ACROSS WEST, EAST & NORTH DISTRICTS ----
  const extraTrees: Array<[number, number, number, number, number]> = [
    // West promenade & park
    [-228, -22, 0.15, 4.8, 11.5], [-210, -18, 0.15, 3.2, 17.5], [-164, -20, 0.15, 5.2, 12.2],
    [-112, -22, 0.15, 3.4, 18.2], [-234, 48, 0.15, 3.3, 18.5], [-204, 48, 0.15, 4.6, 12.0],
    [-138, 48, 0.15, 3.1, 17.8], [-110, 48, 0.15, 4.9, 12.4],
    // East pier & park
    [112, -22, 0.15, 3.3, 17.8], [166, -20, 0.15, 5.0, 12.0], [224, -22, 0.15, 4.6, 11.4],
    [114, 52, 0.15, 3.2, 18.0], [202, 54, 0.15, 3.4, 18.4], [226, 48, 0.15, 4.8, 12.2],
    [136, 74, 0.15, 3.1, 17.6], [198, 74, 0.15, 3.2, 18.2],
    // North hillside gardens
    [-168, 122, 4.5, 3.5, 18.5], [-120, 124, 4.5, 5.2, 12.5], [-64, 126, 4.5, 3.4, 19.0],
    [0, 126, 4.5, 5.5, 13.0], [64, 126, 4.5, 3.4, 19.0], [120, 124, 4.5, 5.2, 12.5],
    [168, 122, 4.5, 3.5, 18.5], [-92, 172, 4.6, 4.8, 14.0], [92, 172, 4.6, 4.8, 14.0],
  ];
  for (const [tx, ty, tz, rad, h] of extraTrees) {
    prims.push({
      primType: PRIM.CANOPY_TREE,
      matId: MAT.FOLIAGE,
      asprsClass: ASPRS_CLASS.VEGETATION,
      weight: rad * h * 1.4,
      min: [tx - rad, ty - rad, tz],
      max: [tx + rad, ty + rad, tz + h],
      p0: [tx, ty, tz, rad],
      p1: [h, h > 15.5 ? 2.0 : 1.0, 0, 0],
      p2: [0, 0, 0, 0],
    });
  }

  return prims;
}

/**
 * Computes a conservative tight 3D AABB for parametric sub-tile `[u0, u1] x [v0, v1]` of a primitive.
 * Keeps L3/L4 octree leaf boxes compact (~0.5-2.5 m) so even 8 B/pt 10-bit quantization achieves ~1-3 mm accuracy!
 */
export function computePrimUvBounds(
  p: ScenePrimitive,
  u0: number,
  u1: number,
  v0: number,
  v1: number,
): { min: Vec3; max: Vec3 } {
  const pad = 0.08;
  const pt = p.primType;

  if (pt === PRIM.ROAD_CROWN || pt === PRIM.WALKWAY_SLAB || (pt === PRIM.STEPPED_TERRACE && p.p1[2] < 0.5)) {
    const x0 = p.p0[0] + (p.p0[2] - p.p0[0]) * u0;
    const x1 = p.p0[0] + (p.p0[2] - p.p0[0]) * u1;
    const y0 = p.p0[1] + (p.p0[3] - p.p0[1]) * v0;
    const y1 = p.p0[1] + (p.p0[3] - p.p0[1]) * v1;
    return {
      min: [Math.min(x0, x1) - pad, Math.min(y0, y1) - pad, p.min[2]],
      max: [Math.max(x0, x1) + pad, Math.max(y0, y1) + pad, p.max[2]],
    };
  }

  if (pt === PRIM.CURB_SEGMENT) {
    const x0 = p.p0[0] + (p.p0[2] - p.p0[0]) * u0;
    const x1 = p.p0[0] + (p.p0[2] - p.p0[0]) * u1;
    return {
      min: [Math.min(x0, x1) - pad, p.min[1], p.min[2]],
      max: [Math.max(x0, x1) + pad, p.max[1], p.max[2]],
    };
  }

  if (pt === PRIM.FLUTED_COLUMN) {
    const baseZ = p.p0[2];
    const H = p.p1[0];
    const z0 = baseZ + v0 * H;
    const z1 = baseZ + v1 * H;
    const cx = p.p0[0];
    const cy = p.p0[1];
    const maxR = p.p0[3] * (p.p1[3] > 2.5 ? 4.5 : 1.5);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let k = 0; k <= 4; k++) {
      const ang = (u0 + ((u1 - u0) * k) / 4) * Math.PI * 2;
      const x = cx + Math.cos(ang) * maxR;
      const y = cy + Math.sin(ang) * maxR;
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
    }
    // Include inner radius (center) if arc spans > 90 deg or tapers heavily
    if (u1 - u0 > 0.24) {
      minX = Math.min(minX, cx - maxR * 0.2); maxX = Math.max(maxX, cx + maxR * 0.2);
      minY = Math.min(minY, cy - maxR * 0.2); maxY = Math.max(maxY, cy + maxR * 0.2);
    } else {
      for (let k = 0; k <= 2; k++) {
        const ang = (u0 + ((u1 - u0) * k) / 2) * Math.PI * 2;
        const rIn = p.p0[3] * 0.04;
        const x = cx + Math.cos(ang) * rIn;
        const y = cy + Math.sin(ang) * rIn;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
      }
    }
    // P1-1 fix: use computed child bounds + small pad instead of unioning with whole primitive box!
    return {
      min: [minX - pad, minY - pad, z0 - pad],
      max: [maxX + pad, maxY + pad, z1 + pad],
    };
  }

  if (pt === PRIM.DOME_SHELL) {
    const cx = p.p0[0], cy = p.p0[1], baseZ = p.p0[2], R = p.p0[3];
    const H = p.p1[0], a0 = p.p1[1], a1 = p.p1[2];
    const sEl0 = Math.sqrt(Math.max(0.0001, v0));
    const sEl1 = Math.sqrt(Math.min(0.9999, v1));
    // Lantern starts at sinEl > 0.92 => v > 0.92^2 = 0.8464 (fix Claude P0-2!)
    const hitsLantern = v1 > 0.84;
    const rMax = R * Math.sqrt(Math.max(0, 1 - sEl0 * sEl0)) + 0.40;
    const rMin = hitsLantern ? 0.20 : Math.max(0, R * Math.sqrt(Math.max(0, 1 - sEl1 * sEl1)) - 0.40);
    const z0 = baseZ + H * sEl0 - 0.40;
    const z1 = baseZ + H * sEl1 + (hitsLantern ? 3.1 : 0.40);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let k = 0; k <= 6; k++) {
      const ang = a0 + (a1 - a0) * (u0 + ((u1 - u0) * k) / 6);
      const ca = Math.cos(ang), sa = Math.sin(ang);
      for (const r of [rMin, rMax]) {
        const x = cx + ca * r, y = cy + sa * r;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
      }
    }
    return {
      min: [minX - pad, minY - pad, z0 - pad],
      max: [maxX + pad, maxY + pad, z1 + pad],
    };
  }

  if (pt === PRIM.ARCH_RIB) {
    const cx = p.p0[0], cy = p.p0[1], cz = p.p0[2], halfSpan = p.p0[3];
    const len = Math.hypot(p.p1[0], p.p1[1]) || 1;
    const ax = p.p1[0] / len, ay = p.p1[1] / len;
    const px = -ay, py = ax;
    const rise = p.p1[2], thick = p.p1[3] * 1.45; // encloses 1.2x leaf width + rib bump (Claude P0-2!)
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (let k = 0; k <= 4; k++) {
      const s = (u0 + ((u1 - u0) * k) / 4) * 2 - 1;
      const along = s * halfSpan;
      const xC = cx + ax * along;
      const yC = cy + ay * along;
      for (const sgn of [-1, 1]) {
        const x = xC + px * thick * sgn;
        const y = yC + py * thick * sgn;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
      }
      const zLo = cz + Math.min(0, rise * (1 - s * s)) - 0.45;
      const zHi = cz + rise + 2.9;
      if (zLo < minZ) minZ = zLo;
      if (zHi > maxZ) maxZ = zHi;
    }
    return {
      min: [minX - pad, minY - pad, minZ],
      max: [maxX + pad, maxY + pad, maxZ],
    };
  }

  if (pt === PRIM.CATENARY_CABLE) {
    const rad = p.p0[3] + 0.15;
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (let k = 0; k <= 4; k++) {
      const t = u0 + ((u1 - u0) * k) / 4;
      const x = p.p0[0] + (p.p1[0] - p.p0[0]) * t;
      const y = p.p0[1] + (p.p1[1] - p.p0[1]) * t;
      let z = p.p0[2] + (p.p1[2] - p.p0[2]) * t;
      if (p.p2[3] > 0.5 && p.p2[3] < 1.5) {
        const uSpan = Math.abs(x) / Math.max(Math.abs(p.p2[0]), 1);
        z = p.p2[1] + (1 - uSpan) * (1 - uSpan) * p.p2[2];
      } else if (p.p2[3] > 1.5) {
        z -= p.p1[3] * 4 * t * (1 - t);
      }
      if (x - rad < minX) minX = x - rad; if (x + rad > maxX) maxX = x + rad;
      if (y - rad < minY) minY = y - rad; if (y + rad > maxY) maxY = y + rad;
      if (z - rad < minZ) minZ = z - rad; if (z + rad > maxZ) maxZ = z + rad;
    }
    return { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] };
  }

  if (pt === PRIM.STEPPED_TERRACE && p.p1[2] > 0.5) {
    const cx = p.p0[0], cy = p.p0[1], R = p.p0[2];
    const a0 = p.p1[0], a1 = p.p1[1];
    const r0 = R * Math.sqrt(Math.max(0, v0));
    const r1 = R * Math.sqrt(Math.min(1, v1));
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let k = 0; k <= 5; k++) {
      const ang = a0 + (a1 - a0) * (u0 + ((u1 - u0) * k) / 5);
      const ca = Math.cos(ang), sa = Math.sin(ang);
      for (const r of [r0, r1]) {
        const x = cx + ca * r, y = cy + sa * r;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
      }
    }
    return {
      min: [minX - pad, minY - pad, p.min[2]],
      max: [maxX + pad, maxY + pad, p.max[2]],
    };
  }

  // BOX_STRUCT / CANOPY_TREE / TRANSIT_TRAM: exact conservative envelope padded for flutes/cornices/jitter!
  return {
    min: [p.min[0] - 0.18, p.min[1] - 0.18, p.min[2] - 0.12],
    max: [p.max[0] + 0.18, p.max[1] + 0.18, p.max[2] + 0.22],
  };
}

export interface VirtualOctreeData {
  primitives: ScenePrimitive[];
  primTableBuffer: ArrayBuffer;
  nodeCount: number;
  canonicalPoints: number;
  maxDepth: number;
  pinnedNodeCount: number;
  /** Packed GPU node table (nodeCount * 16 u32/f32 = 64 B/node) */
  nodeBuffer: ArrayBuffer;
  /** CPU mirrors for fast O(1) LRU page manager & spatial queries */
  nodeOrigins: Float32Array;
  nodeExtents: Float32Array;
  nodeParent: Int32Array;
  nodeChildFirst: Uint32Array;
  nodeChildCount: Uint8Array;
  nodeLevel: Uint8Array;
  nodeSpacing: Float32Array;
  nodePrimIdx: Uint16Array;
  nodeUvU: Uint32Array;
  nodeUvV: Uint32Array;
  sceneBounds: { min: Vec3; max: Vec3 };
}

/**
 * Builds the 5.0 Billion Canonical Point sparse spatial HLOD tree (~610,352 nodes x 8,192 pts = 5.00B pts)
 * in BFS level order using flat TypedArrays (zero per-node JS object churn, builds in ~25-40 ms!).
 */
export function buildVirtualOctree(targetCanonicalPoints = 5_000_000_000): VirtualOctreeData {
  const primitives = buildBayfrontCityPrimitives();
  const primTableBuffer = packPrimTableBuffer(primitives);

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

  // Distribute total canonical pages (exact 610,352 for 5.00B pts) across primitives by surface area.
  // Give a 1.35x expansion ceiling so BFS fills to exact `targetPages` with complete 2/4-way child groups!
  const targetPages = Math.max(primitives.length * 5, Math.ceil(targetCanonicalPoints / BATCH_SIZE));
  const primBudget = new Uint32Array(primitives.length);
  const inflatedTarget = Math.ceil(targetPages * 1.35);
  for (let i = 0; i < primitives.length; i++) {
    primBudget[i] = Math.max(5, Math.floor((primitives[i].weight / totalWeight) * inflatedTarget));
  }

  // Build hierarchical BFS tree in flat TypedArrays (stops cleanly at exact targetPages = 5.00B pts!)
  const cap = targetPages + 16;
  const origins = new Float32Array(cap * 3);
  const extents = new Float32Array(cap * 3);
  const parents = new Int32Array(cap);
  const childFirst = new Uint32Array(cap);
  const childCount = new Uint8Array(cap);
  const levels = new Uint8Array(cap);
  const spacings = new Float32Array(cap);
  const parentSpacings = new Float32Array(cap);
  const primIdxs = new Uint16Array(cap);
  const uvUs = new Uint32Array(cap);
  const uvVs = new Uint32Array(cap);
  const mortons = new Uint32Array(cap);

  // Per-node remaining descendant page budget during BFS expansion
  const remBudget = new Uint32Array(cap);

  let nodeCount = 0;
  const packU16 = (f: number) => Math.max(0, Math.min(65535, Math.round(f * 65535)));

  const pushNode = (
    primIdx: number,
    parentIdx: number,
    level: number,
    u0: number,
    u1: number,
    v0: number,
    v1: number,
    budget: number,
    parentSp: number,
  ): number => {
    const id = nodeCount++;
    const p = primitives[primIdx];
    const bounds = level === 0 ? { min: p.min, max: p.max } : computePrimUvBounds(p, u0, u1, v0, v1);
    const ox = bounds.min[0], oy = bounds.min[1], oz = bounds.min[2];
    const ex = Math.max(0.05, bounds.max[0] - ox);
    const ey = Math.max(0.05, bounds.max[1] - oy);
    const ez = Math.max(0.05, bounds.max[2] - oz);
    origins[id * 3] = ox; origins[id * 3 + 1] = oy; origins[id * 3 + 2] = oz;
    extents[id * 3] = ex; extents[id * 3 + 1] = ey; extents[id * 3 + 2] = ez;
    parents[id] = parentIdx;
    levels[id] = level;
    primIdxs[id] = primIdx;
    uvUs[id] = (packU16(u0) | (packU16(u1) << 16)) >>> 0;
    uvVs[id] = (packU16(v0) | (packU16(v1) << 16)) >>> 0;
    remBudget[id] = budget;

    // Effective surface spacing halves at each quadtree depth (4x density per level!)
    const dx = Math.max(0.2, p.max[0] - p.min[0]);
    const dy = Math.max(0.2, p.max[1] - p.min[1]);
    const dz = Math.max(0.2, p.max[2] - p.min[2]);
    const approxArea = Math.max(1.0, 2 * (dx * dy + dy * dz + dz * dx) * 0.35);
    const baseSpacing = Math.sqrt(approxArea / BATCH_SIZE);
    const tileFrac = Math.max(1e-6, (u1 - u0) * (v1 - v0));
    spacings[id] = baseSpacing * Math.sqrt(tileFrac);
    parentSpacings[id] = parentSp;

    const cx = ox + ex * 0.5, cy = oy + ey * 0.5, cz = oz + ez * 0.5;
    mortons[id] = morton3D((cx - sceneMin[0]) * invSpan[0], (cy - sceneMin[1]) * invSpan[1], (cz - sceneMin[2]) * invSpan[2]);
    return id;
  };

  // Seed Level 0 roots (1 per primitive, permanently pinned!)
  for (let i = 0; i < primitives.length; i++) {
    pushNode(i, -1, 0, 0, 1, 0, 1, Math.max(1, primBudget[i] - 1), 1e9);
  }
  const pinnedNodeCount = nodeCount; // Level 0 roots always pinned

  // BFS expansion into tight spatial 2x2 (or 1x2 for 1D linear prims) quadtree children
  let maxDepth = 0;
  let cursor = 0;
  while (cursor < nodeCount) {
    const id = cursor++;
    const rem = remBudget[id];
    const lvl = levels[id];
    if (rem < 2 || lvl >= 11) continue;

    const primIdx = primIdxs[id];
    const p = primitives[primIdx];
    const u0 = (uvUs[id] & 0xffff) / 65535;
    const u1 = ((uvUs[id] >>> 16) & 0xffff) / 65535;
    const v0 = (uvVs[id] & 0xffff) / 65535;
    const v1 = ((uvVs[id] >>> 16) & 0xffff) / 65535;

    const is1D = p.primType === PRIM.CURB_SEGMENT || p.primType === PRIM.CATENARY_CABLE || p.primType === PRIM.ARCH_RIB;
    const nKids = is1D || rem < 4 ? 2 : 4;
    if (nodeCount + nKids > targetPages) break;

    childFirst[id] = nodeCount;
    childCount[id] = nKids;
    const childRemTotal = Math.max(0, rem - nKids);
    const baseChildRem = Math.floor(childRemTotal / nKids);
    let extra = childRemTotal - baseChildRem * nKids;
    const nextLvl = lvl + 1;
    if (nextLvl > maxDepth) maxDepth = nextLvl;

    const uMid = (u0 + u1) * 0.5;
    const vMid = (v0 + v1) * 0.5;
    if (nKids === 2) {
      pushNode(primIdx, id, nextLvl, u0, uMid, v0, v1, baseChildRem + (extra-- > 0 ? 1 : 0), spacings[id]);
      pushNode(primIdx, id, nextLvl, uMid, u1, v0, v1, baseChildRem + (extra-- > 0 ? 1 : 0), spacings[id]);
    } else {
      pushNode(primIdx, id, nextLvl, u0, uMid, v0, vMid, baseChildRem + (extra-- > 0 ? 1 : 0), spacings[id]);
      pushNode(primIdx, id, nextLvl, uMid, u1, v0, vMid, baseChildRem + (extra-- > 0 ? 1 : 0), spacings[id]);
      pushNode(primIdx, id, nextLvl, u0, uMid, vMid, v1, baseChildRem + (extra-- > 0 ? 1 : 0), spacings[id]);
      pushNode(primIdx, id, nextLvl, uMid, u1, vMid, v1, baseChildRem + (extra-- > 0 ? 1 : 0), spacings[id]);
    }
  }

  // Bottom-up nesting pass (Claude P0-1b): grow every parent's AABB to strictly enclose all its children!
  // Guarantees nested bounding spheres -> monotone HLOD refine test down the entire tree!
  for (let i = nodeCount - 1; i >= 0; i--) {
    const p = parents[i];
    if (p < 0) continue;
    const cMinX = origins[i * 3], cMinY = origins[i * 3 + 1], cMinZ = origins[i * 3 + 2];
    const cMaxX = cMinX + extents[i * 3], cMaxY = cMinY + extents[i * 3 + 1], cMaxZ = cMinZ + extents[i * 3 + 2];
    const pMinX = origins[p * 3], pMinY = origins[p * 3 + 1], pMinZ = origins[p * 3 + 2];
    const pMaxX = pMinX + extents[p * 3], pMaxY = pMinY + extents[p * 3 + 1], pMaxZ = pMinZ + extents[p * 3 + 2];
    const nMinX = Math.min(pMinX, cMinX), nMinY = Math.min(pMinY, cMinY), nMinZ = Math.min(pMinZ, cMinZ);
    const nMaxX = Math.max(pMaxX, cMaxX), nMaxY = Math.max(pMaxY, cMaxY), nMaxZ = Math.max(pMaxZ, cMaxZ);
    origins[p * 3] = nMinX; origins[p * 3 + 1] = nMinY; origins[p * 3 + 2] = nMinZ;
    extents[p * 3] = Math.max(0.05, nMaxX - nMinX);
    extents[p * 3 + 1] = Math.max(0.05, nMaxY - nMinY);
    extents[p * 3 + 2] = Math.max(0.05, nMaxZ - nMinZ);
  }

  // Pack exact 64-byte-per-node GPU buffer (VirtualNode struct in WGSL)
  const nodeBuffer = new ArrayBuffer(nodeCount * VIRTUAL_NODE_STRIDE_U32 * 4);
  const nf = new Float32Array(nodeBuffer);
  const nu = new Uint32Array(nodeBuffer);
  for (let i = 0; i < nodeCount; i++) {
    const o = i * VIRTUAL_NODE_STRIDE_U32;
    nf[o + 0] = origins[i * 3];
    nf[o + 1] = origins[i * 3 + 1];
    nf[o + 2] = origins[i * 3 + 2];
    nu[o + 3] = parents[i] < 0 ? 0xffffffff : parents[i];
    nf[o + 4] = extents[i * 3];
    nf[o + 5] = extents[i * 3 + 1];
    nf[o + 6] = extents[i * 3 + 2];
    nu[o + 7] = (primIdxs[i] & 0xffff) | ((levels[i] & 0xff) << 16) | ((childCount[i] === 0 ? 1 : 0) << 24);
    nf[o + 8] = spacings[i];
    nf[o + 9] = parentSpacings[i];
    nu[o + 10] = childFirst[i];
    nu[o + 11] = childCount[i];
    nu[o + 12] = uvUs[i];
    nu[o + 13] = uvVs[i];
    nu[o + 14] = mortons[i];
    nu[o + 15] = BATCH_SIZE;
  }

  return {
    primitives,
    primTableBuffer,
    nodeCount,
    canonicalPoints: nodeCount * BATCH_SIZE,
    maxDepth,
    pinnedNodeCount,
    nodeBuffer,
    nodeOrigins: origins.subarray(0, nodeCount * 3),
    nodeExtents: extents.subarray(0, nodeCount * 3),
    nodeParent: parents.subarray(0, nodeCount),
    nodeChildFirst: childFirst.subarray(0, nodeCount),
    nodeChildCount: childCount.subarray(0, nodeCount),
    nodeLevel: levels.subarray(0, nodeCount),
    nodeSpacing: spacings.subarray(0, nodeCount),
    nodePrimIdx: primIdxs.subarray(0, nodeCount),
    nodeUvU: uvUs.subarray(0, nodeCount),
    nodeUvV: uvVs.subarray(0, nodeCount),
    sceneBounds: { min: sceneMin, max: sceneMax },
  };
}

export interface VirtualPageFillJob {
  nodeIdx: number;
  slotIdx: number;
  arenaIdx: number;
  localSlot: number;
}

/**
 * O(1) Doubly-Linked LRU VRAM Page Cache Manager.
 * Maintains the Hierarchy Residency Invariant (never evicts a parent with resident children;
 * never evicts pinned roots or pages touched in the last 8 frames).
 */
export class VirtualPageCache {
  readonly tree: VirtualOctreeData;
  readonly maxSlots: number;
  readonly arenaCount: number;

  // GPU mirror buffers
  readonly pageTableU32: Uint32Array<ArrayBuffer>;
  readonly slotHeadersBuf: ArrayBuffer;
  readonly slotHeadersF32: Float32Array;
  readonly slotHeadersU32: Uint32Array;

  // Slot maps & O(1) intrusive doubly-linked LRU list (head = coldest LRU, tail = hottest MRU)
  readonly slotToNode: Int32Array;
  readonly nodeToSlot: Int32Array;
  private residentChildCount: Uint8Array;
  private pinnedSlot: Uint8Array;
  private lastTouchedFrame: Uint32Array;
  private prevSlot: Int32Array;
  private nextSlot: Int32Array;
  private lruHead = -1;
  private lruTail = -1;
  private freeStack: Int32Array;
  private freeTop = 0;

  // Counters
  cachedPages = 0;
  pagedInTotal = 0;
  evictedTotal = 0;
  usingWasm: boolean;
  private wasm: SurveyorWasmCore | null;

  // Reusable scratch buffers for zero-GC request sorting
  private seenStamp: Uint32Array;
  private stampGen = 1;

  constructor(tree: VirtualOctreeData, maxSlots: number, wasm: SurveyorWasmCore | null = null) {
    this.tree = tree;
    this.maxSlots = Math.max(tree.pinnedNodeCount + 256, maxSlots);
    this.arenaCount = Math.ceil(this.maxSlots / ARENA_SLOTS);
    this.wasm =
      wasm && wasm.initPager(tree.nodeCount, this.maxSlots, 0, tree.nodeParent, tree.nodeChildFirst, tree.nodeChildCount, tree.nodeLevel)
        ? wasm
        : null;
    this.usingWasm = this.wasm !== null;

    this.pageTableU32 = new Uint32Array(tree.nodeCount);
    this.slotHeadersBuf = new ArrayBuffer(this.maxSlots * BATCH_HEADER_STRIDE_U32 * 4);
    this.slotHeadersF32 = new Float32Array(this.slotHeadersBuf);
    this.slotHeadersU32 = new Uint32Array(this.slotHeadersBuf);

    this.slotToNode = new Int32Array(this.maxSlots).fill(-1);
    this.nodeToSlot = new Int32Array(tree.nodeCount).fill(-1);
    this.residentChildCount = new Uint8Array(tree.nodeCount);
    this.pinnedSlot = new Uint8Array(this.maxSlots);
    this.lastTouchedFrame = new Uint32Array(this.maxSlots);
    this.prevSlot = new Int32Array(this.maxSlots).fill(-1);
    this.nextSlot = new Int32Array(this.maxSlots).fill(-1);

    // Initialize free slot stack so slot 0 pops first
    this.freeStack = new Int32Array(this.maxSlots);
    for (let i = 0; i < this.maxSlots; i++) {
      this.freeStack[i] = this.maxSlots - 1 - i;
    }
    this.freeTop = this.maxSlots;

    this.seenStamp = new Uint32Array(tree.nodeCount);
  }

  private lruRemove(slot: number): void {
    const p = this.prevSlot[slot];
    const n = this.nextSlot[slot];
    if (p >= 0) this.nextSlot[p] = n;
    else if (this.lruHead === slot) this.lruHead = n;
    if (n >= 0) this.prevSlot[n] = p;
    else if (this.lruTail === slot) this.lruTail = p;
    this.prevSlot[slot] = -1;
    this.nextSlot[slot] = -1;
  }

  private lruPushTail(slot: number): void {
    this.prevSlot[slot] = this.lruTail;
    this.nextSlot[slot] = -1;
    if (this.lruTail >= 0) this.nextSlot[this.lruTail] = slot;
    else this.lruHead = slot;
    this.lruTail = slot;
  }

  private writeSlotHeader(slot: number, nodeIdx: number): void {
    const t = this.tree;
    const arenaIdx = Math.floor(slot / ARENA_SLOTS);
    const localSlot = slot - arenaIdx * ARENA_SLOTS;
    const o = slot * BATCH_HEADER_STRIDE_U32;
    this.slotHeadersF32[o + 0] = t.nodeOrigins[nodeIdx * 3];
    this.slotHeadersF32[o + 1] = t.nodeOrigins[nodeIdx * 3 + 1];
    this.slotHeadersF32[o + 2] = t.nodeOrigins[nodeIdx * 3 + 2];
    this.slotHeadersU32[o + 3] = localSlot * BATCH_SIZE;
    this.slotHeadersF32[o + 4] = t.nodeExtents[nodeIdx * 3];
    this.slotHeadersF32[o + 5] = t.nodeExtents[nodeIdx * 3 + 1];
    this.slotHeadersF32[o + 6] = t.nodeExtents[nodeIdx * 3 + 2];
    this.slotHeadersU32[o + 7] = BATCH_SIZE;
    this.slotHeadersF32[o + 8] = t.nodeSpacing[nodeIdx];
    this.slotHeadersU32[o + 9] = (0 | (1 << 16)) >>> 0; // subIdx=0, subCnt=1 (each octree node is a unique tile!)
    const primType = t.primitives[t.nodePrimIdx[nodeIdx]]?.primType ?? 0;
    this.slotHeadersU32[o + 10] = ((arenaIdx & 0xff) | ((primType & 0xff) << 8) | 0x10000 | ((t.nodeLevel[nodeIdx] & 0x7f) << 17)) >>> 0;
    this.slotHeadersU32[o + 11] = nodeIdx;
  }

  /**
   * True iff `slot` is on the active resident leaf cut (P1-2 fix: walks full ancestor chain so
   * grandparent eviction can never double-count parent + grandchild in RANSAC / PCA / CAD queries!).
   */
  isOnActiveCut(slot: number): boolean {
    const node = this.slotToNode[slot];
    if (node < 0) return false;
    if ((this.pageTableU32[node] & PT_ALL_KIDS_BIT) !== 0) return false;
    let anc = this.tree.nodeParent[node];
    while (anc >= 0) {
      if ((this.pageTableU32[anc] & PT_ALL_KIDS_BIT) === 0) return false;
      anc = this.tree.nodeParent[anc];
    }
    return true;
  }

  private lruInList(slot: number): boolean {
    return this.lruHead === slot || this.prevSlot[slot] >= 0 || this.nextSlot[slot] >= 0;
  }

  private assignNodeToSlot(
    nodeIdx: number,
    slot: number,
    pin: boolean,
    frameNum: number,
    dirtyNodes: number[],
  ): VirtualPageFillJob {
    this.slotToNode[slot] = nodeIdx;
    this.nodeToSlot[nodeIdx] = slot;
    this.pinnedSlot[slot] = pin ? 1 : 0;
    this.lastTouchedFrame[slot] = frameNum;
    // Leaf-only LRU invariant (Claude P1-2): insert into LRU only if unpinned AND currently has 0 resident children!
    if (!pin && this.residentChildCount[nodeIdx] === 0) {
      this.lruPushTail(slot);
    }

    const kids = this.tree.nodeChildCount[nodeIdx];
    const allKids = kids > 0 && this.residentChildCount[nodeIdx] === kids ? PT_ALL_KIDS_BIT : 0;
    this.pageTableU32[nodeIdx] = (slot & PT_SLOT_MASK) | PT_RESIDENT_BIT | allKids;
    dirtyNodes.push(nodeIdx);

    // Update parent: remove parent from leaf-only LRU once it gains a resident child!
    const parent = this.tree.nodeParent[nodeIdx];
    if (parent >= 0) {
      if (this.residentChildCount[parent] === 0) {
        const pSlot = this.nodeToSlot[parent];
        if (pSlot >= 0 && this.lruInList(pSlot)) {
          this.lruRemove(pSlot);
        }
      }
      this.residentChildCount[parent]++;
      if (this.residentChildCount[parent] === this.tree.nodeChildCount[parent]) {
        this.pageTableU32[parent] = (this.pageTableU32[parent] | PT_ALL_KIDS_BIT) >>> 0;
        dirtyNodes.push(parent);
      }
    }

    this.writeSlotHeader(slot, nodeIdx);
    this.cachedPages++;
    this.pagedInTotal++;

    const arenaIdx = Math.floor(slot / ARENA_SLOTS);
    return { nodeIdx, slotIdx: slot, arenaIdx, localSlot: slot - arenaIdx * ARENA_SLOTS };
  }

  /** Applies Rust WASM pager output (jobs + dirty page-table pairs) to CPU mirrors in O(jobs + dirty) */
  private applyWasmOutputs(
    jobsU32: Uint32Array,
    jobCount: number,
    dirtyPairs: Uint32Array,
    dirtyCount: number,
  ): { jobs: VirtualPageFillJob[]; dirtyNodes: number[] } {
    const jobs: VirtualPageFillJob[] = new Array(jobCount);
    const dirtyNodes: number[] = new Array(dirtyCount);
    for (let i = 0; i < dirtyCount; i++) {
      const nId = dirtyPairs[i * 2];
      const ptVal = dirtyPairs[i * 2 + 1];
      const oldSlot = this.nodeToSlot[nId];
      this.pageTableU32[nId] = ptVal;
      dirtyNodes[i] = nId;
      if ((ptVal & PT_RESIDENT_BIT) !== 0) {
        const slot = ptVal & PT_SLOT_MASK;
        this.nodeToSlot[nId] = slot;
        this.slotToNode[slot] = nId;
      } else if (oldSlot >= 0) {
        this.nodeToSlot[nId] = -1;
        if (this.slotToNode[oldSlot] === nId) this.slotToNode[oldSlot] = -1;
      }
    }
    for (let i = 0; i < jobCount; i++) {
      const nodeIdx = jobsU32[i * 4];
      const slotIdx = jobsU32[i * 4 + 1];
      const arenaIdx = jobsU32[i * 4 + 2];
      const localSlot = jobsU32[i * 4 + 3];
      this.writeSlotHeader(slotIdx, nodeIdx);
      jobs[i] = { nodeIdx, slotIdx, arenaIdx, localSlot };
    }
    return { jobs, dirtyNodes };
  }

  /** Pins all Level 0 roots (and Level 1 blocks if the VRAM pool has headroom) for instant zero-hole boot! */
  allocateInitialPinnedPages(): { jobs: VirtualPageFillJob[]; dirtyNodes: number[] } {
    const maxInitLevel = this.maxSlots >= 6000 ? 1 : 0;
    const pinL1 = this.maxSlots >= 12000;
    if (this.wasm) {
      const res = this.wasm.pagerPinInitial(maxInitLevel, pinL1, Math.min(8192, this.maxSlots));
      this.cachedPages = res.jobCount;
      this.pagedInTotal = res.jobCount;
      return this.applyWasmOutputs(res.jobs, res.jobCount, res.dirtyPairs, res.dirtyCount);
    }
    const jobs: VirtualPageFillJob[] = [];
    const dirtyNodes: number[] = [];
    for (let n = 0; n < this.tree.nodeCount; n++) {
      const lvl = this.tree.nodeLevel[n];
      if (lvl > maxInitLevel) break;
      if (this.freeTop <= 0) break;
      const slot = this.freeStack[--this.freeTop];
      const pin = lvl === 0 || pinL1;
      jobs.push(this.assignNodeToSlot(n, slot, pin, 1, dirtyNodes));
    }
    return { jobs, dirtyNodes };
  }

  /** Rebuild JS LRU fallback state from `pageTableU32` if Rust WASM ever traps (P1-3 resilience!). */
  private disableWasmAndRecover(err: unknown): void {
    console.warn('[VirtualPageCache] Rust WASM pager faulted — recovering seamlessly to JS O(1) LRU:', err);
    this.wasm = null;
    this.usingWasm = false;
    this.lruHead = -1;
    this.lruTail = -1;
    this.prevSlot.fill(-1);
    this.nextSlot.fill(-1);
    this.residentChildCount.fill(0);
    this.freeTop = 0;
    const used = new Uint8Array(this.maxSlots);
    for (let n = 0; n < this.tree.nodeCount; n++) {
      const pt = this.pageTableU32[n];
      if ((pt & PT_RESIDENT_BIT) !== 0) {
        const s = pt & PT_SLOT_MASK;
        if (s < this.maxSlots) {
          used[s] = 1;
          this.slotToNode[s] = n;
          this.nodeToSlot[n] = s;
          this.pinnedSlot[s] = this.tree.nodeLevel[n] === 0 ? 1 : 0;
          const p = this.tree.nodeParent[n];
          if (p >= 0) this.residentChildCount[p]++;
        }
      }
    }
    for (let s = this.maxSlots - 1; s >= 0; s--) {
      if (!used[s]) {
        this.freeStack[this.freeTop++] = s;
      } else {
        const n = this.slotToNode[s];
        if (n >= 0 && !this.pinnedSlot[s] && this.residentChildCount[n] === 0) {
          this.lruPushTail(s);
        }
      }
    }
  }

  /** Single-call per-frame LRU tick: routes directly through Rust WASM `octree_pager.rs` when active! */
  tickFromGpu(
    touchBits: Uint32Array,
    reqRaw: Uint32Array,
    reqCount: number,
    maxPages: number,
    frameNum: number,
  ): { jobs: VirtualPageFillJob[]; dirtyNodes: number[] } {
    if (this.wasm) {
      try {
        const res = this.wasm.pagerTick(touchBits, reqRaw, reqCount, maxPages, frameNum);
        this.cachedPages = res.stats.cachedPages;
        this.pagedInTotal = res.stats.pagedInTotal;
        this.evictedTotal = res.stats.evictedTotal;
        return this.applyWasmOutputs(res.jobs, res.jobCount, res.dirtyPairs, res.dirtyCount);
      } catch (err) {
        this.disableWasmAndRecover(err);
      }
    }
    this.touchFromBitset(touchBits, frameNum);
    return this.processRequests(reqRaw, reqCount, maxPages, frameNum);
  }

  /** Fast bit-scan update of LRU MRU positions from GPU `touchBits` (16 KB bitset) */
  touchFromBitset(touchBits: Uint32Array, frameNum: number): void {
    const words = Math.min(touchBits.length, Math.ceil(this.maxSlots / 32));
    for (let wIdx = 0; wIdx < words; wIdx++) {
      let w = touchBits[wIdx];
      while (w !== 0) {
        const lsb = w & -w;
        const bit = 31 - Math.clz32(lsb);
        w ^= lsb;
        const slot = (wIdx << 5) | bit;
        if (slot < this.maxSlots && this.slotToNode[slot] >= 0) {
          this.lastTouchedFrame[slot] = frameNum;
          if (this.pinnedSlot[slot] === 0 && this.lruInList(slot) && this.lruTail !== slot) {
            this.lruRemove(slot);
            this.lruPushTail(slot);
          }
        }
      }
    }
  }

  /** True O(1) leaf-only LRU eviction (protects parent being refined + skips recent <8 frames) */
  private evictColdLeafSlot(frameNum: number, dirtyNodes: number[], protectNode = -1): number {
    let cur = this.lruHead;
    let steps = 0;
    while (cur >= 0 && steps < 128) {
      const next = this.nextSlot[cur];
      const node = this.slotToNode[cur];
      if (
        node >= 0 &&
        node !== protectNode &&
        this.pinnedSlot[cur] === 0 &&
        this.residentChildCount[node] === 0 &&
        frameNum - this.lastTouchedFrame[cur] >= 8
      ) {
        this.lruRemove(cur);
        this.slotToNode[cur] = -1;
        this.nodeToSlot[node] = -1;
        this.pageTableU32[node] = 0;
        dirtyNodes.push(node);

        const parent = this.tree.nodeParent[node];
        if (parent >= 0) {
          if (this.residentChildCount[parent] > 0) this.residentChildCount[parent]--;
          this.pageTableU32[parent] = (this.pageTableU32[parent] & ~PT_ALL_KIDS_BIT) >>> 0;
          dirtyNodes.push(parent);
          // Re-insert parent into leaf-only LRU once all its children have been evicted!
          if (this.residentChildCount[parent] === 0) {
            const pSlot = this.nodeToSlot[parent];
            if (pSlot >= 0 && this.pinnedSlot[pSlot] === 0 && !this.lruInList(pSlot)) {
              this.lruPushTail(pSlot);
            }
          }
        }
        this.cachedPages--;
        this.evictedTotal++;
        return cur;
      }
      cur = next;
      steps++;
    }
    return -1;
  }

  /**
   * Processes GPU SSE page requests as atomic sibling groups (Claude P0-1a):
   * prioritizes highest-SSE parent groups so all siblings load together cleanly with zero partial overlap!
   */
  processRequests(
    reqRaw: Uint32Array,
    reqCount: number,
    maxPages: number,
    frameNum: number,
  ): { jobs: VirtualPageFillJob[]; dirtyNodes: number[] } {
    if (reqCount <= 0) return { jobs: [], dirtyNodes: [] };
    this.stampGen = (this.stampGen + 1) >>> 0;
    if (this.stampGen === 0) {
      this.seenStamp.fill(0);
      this.stampGen = 1;
    }

    // Group requests by parent node so sibling groups allocate atomically as a unit!
    const parentGroups: Array<{ parent: number; prio: number }> = [];
    const cap = Math.min(reqCount, Math.floor(reqRaw.length / 2));
    for (let i = 0; i < cap; i++) {
      const node = reqRaw[i * 2];
      const prio = reqRaw[i * 2 + 1];
      if (node >= this.tree.nodeCount) continue;
      if (this.nodeToSlot[node] >= 0) continue;
      const parent = this.tree.nodeParent[node];
      if (parent < 0 || this.nodeToSlot[parent] < 0) continue;
      if (this.seenStamp[parent] === this.stampGen) continue;
      this.seenStamp[parent] = this.stampGen;
      parentGroups.push({ parent, prio });
    }

    if (parentGroups.length === 0) return { jobs: [], dirtyNodes: [] };
    parentGroups.sort((a, b) => b.prio - a.prio);

    const jobs: VirtualPageFillJob[] = [];
    const dirtyNodes: number[] = [];

    for (let g = 0; g < parentGroups.length && jobs.length < maxPages; g++) {
      const parent = parentGroups[g].parent;
      const firstKid = this.tree.nodeChildFirst[parent];
      const kidCount = this.tree.nodeChildCount[parent];
      // Count missing siblings in this group
      const missing: number[] = [];
      for (let k = 0; k < kidCount; k++) {
        const cId = firstKid + k;
        if (this.nodeToSlot[cId] < 0) missing.push(cId);
      }
      if (missing.length === 0 || jobs.length + missing.length > maxPages) continue;

      // Reserve slots for the entire sibling group before committing any
      const slots: number[] = [];
      for (let m = 0; m < missing.length; m++) {
        let s = -1;
        if (this.freeTop > 0) s = this.freeStack[--this.freeTop];
        else s = this.evictColdLeafSlot(frameNum, dirtyNodes, parent);
        if (s < 0) break;
        slots.push(s);
      }
      if (slots.length < missing.length) {
        // Return reserved slots if cache couldn't fit the full sibling group
        for (const s of slots) this.freeStack[this.freeTop++] = s;
        break;
      }
      for (let m = 0; m < missing.length; m++) {
        jobs.push(this.assignNodeToSlot(missing[m], slots[m], false, frameNum, dirtyNodes));
      }
    }

    return { jobs, dirtyNodes };
  }
}
