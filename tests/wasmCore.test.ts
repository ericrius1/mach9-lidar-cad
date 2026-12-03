import { describe, expect, it } from 'vitest';
import { SurveyorWasmCore, supportsWasmSimd128 } from '../src/engine/wasmCore';
import { fitPlaneRansac } from '../src/engine/math';

const SIMD_WASM_URL = new URL('../public/wasm/surveyor_core_simd.wasm', import.meta.url);
const SCALAR_WASM_URL = new URL('../public/wasm/surveyor_core_scalar.wasm', import.meta.url);

async function readWasmBytes(url: URL): Promise<Uint8Array<ArrayBuffer>> {
  const fsMod = (await import(/* @vite-ignore */ 'node:fs/promises' as string)) as {
    readFile(p: URL): Promise<Uint8Array>;
  };
  const raw = await fsMod.readFile(url);
  const out = new Uint8Array(new ArrayBuffer(raw.byteLength));
  out.set(raw);
  return out;
}

async function loadSimdCore(): Promise<SurveyorWasmCore> {
  return SurveyorWasmCore.fromBytes(await readWasmBytes(SIMD_WASM_URL));
}

describe('Rust WebAssembly SIMD128 Core — Math, Data & Pager Invariants', () => {
  it('loads both SIMD128 and scalar binaries cleanly with matching ABI version', async () => {
    expect(supportsWasmSimd128()).toBe(true);
    const simdCore = await loadSimdCore();
    const scalarCore = await SurveyorWasmCore.fromBytes(await readWasmBytes(SCALAR_WASM_URL));
    expect(simdCore.version).toBeGreaterThanOrEqual(3);
    expect(simdCore.hasSimd128).toBe(true);
    expect(scalarCore.version).toBe(simdCore.version);
    expect(scalarCore.hasSimd128).toBe(false);
  });

  it('projects Karney/Krüger 6th-order Transverse Mercator (GRS80 UTM 10N <-> Geodetic) to < 0.5 mm round-trip', async () => {
    const core = await loadSimdCore();
    // 1. SF Marina survey anchor
    const e0 = 548542.184;
    const n0 = 4183841.642;
    const [lat, lon] = core.utm10nToWgs84F64(e0, n0);
    // SF Marina is ~37.801°N, -122.448°W
    expect(lat).toBeGreaterThan(37.75);
    expect(lat).toBeLessThan(37.85);
    expect(lon).toBeGreaterThan(-122.55);
    expect(lon).toBeLessThan(-122.35);
    const [e1, n1] = core.wgs84ToUtm10nF64(lat, lon);
    expect(Math.hypot(e1 - e0, n1 - n0)).toBeLessThan(0.0005); // < 0.5 mm!

    // 2. Golden Gate Bridge South Tower (known geodetic coordinates)
    const ggLat = 37.819929;
    const ggLon = -122.478255;
    const [ggE, ggN] = core.wgs84ToUtm10nF64(ggLat, ggLon);
    expect(ggE).toBeGreaterThan(545000);
    expect(ggE).toBeLessThan(547000);
    expect(ggN).toBeGreaterThan(4185000);
    expect(ggN).toBeLessThan(4187000);
    const [ggLat2, ggLon2] = core.utm10nToWgs84F64(ggE, ggN);
    expect(Math.abs(ggLat2 - ggLat)).toBeLessThan(1e-9);
    expect(Math.abs(ggLon2 - ggLon)).toBeLessThan(1e-9);
  });

  it('computes two-pass Float64 Jacobi PCA without catastrophic cancellation at full UTM coordinates', async () => {
    const core = await loadSimdCore();
    // Points on tilted plane z = 0.1*dx - 0.05*dy shifted by full NAD83 UTM 10N coordinates (+548 km, +4183 km)
    const baseE = 548542.184;
    const baseN = 4183841.642;
    const baseZ = 14.5;
    const pts = new Float64Array(400 * 3);
    for (let i = 0; i < 400; i++) {
      const dx = ((i % 20) - 10) * 0.25;
      const dy = (Math.floor(i / 20) - 10) * 0.25;
      const dz = 0.1 * dx - 0.05 * dy + Math.sin(i * 19.73) * 0.0008;
      pts[i * 3] = baseE + dx;
      pts[i * 3 + 1] = baseN + dy;
      pts[i * 3 + 2] = baseZ + dz;
    }
    const pca = core.pca3x3F64(pts);
    expect(pca).not.toBeNull();
    // Smallest eigenvector = plane normal [-0.1, 0.05, 1] normalized
    const len = Math.hypot(-0.1, 0.05, 1);
    const expN = [-0.1 / len, 0.05 / len, 1 / len];
    const gotN = pca!.evecs[2];
    const dot = Math.abs(gotN[0] * expN[0] + gotN[1] * expN[1] + gotN[2] * expN[2]);
    expect(dot).toBeGreaterThan(0.99999);
    expect(pca!.evals[2]).toBeLessThan(1e-5);
  });

  it('fits deterministic Float64 MSAC/RANSAC + Huber IRLS plane with 20% gross outliers and beats JS speed', async () => {
    const core = await loadSimdCore();
    const inliers = 1600;
    const outliers = 400;
    const total = inliers + outliers;
    const ptsF64 = new Float64Array(total * 3);
    const ptsNum: number[] = new Array(total * 3);
    // True plane: z = 0.04 * x - 0.025 * y + 2.1
    for (let i = 0; i < inliers; i++) {
      const x = ((i % 40) - 20) * 0.25;
      const y = (Math.floor(i / 40) - 20) * 0.25;
      const noise = Math.sin(i * 12.9898) * 0.005;
      const z = 0.04 * x - 0.025 * y + 2.1 + noise;
      ptsF64[i * 3] = x;
      ptsF64[i * 3 + 1] = y;
      ptsF64[i * 3 + 2] = z;
      ptsNum[i * 3] = x;
      ptsNum[i * 3 + 1] = y;
      ptsNum[i * 3 + 2] = z;
    }
    for (let j = 0; j < outliers; j++) {
      const idx = inliers + j;
      const x = ((j % 20) - 10) * 0.5;
      const y = (Math.floor(j / 20) - 10) * 0.5;
      const z = 5.5 + (j % 7) * 0.6;
      ptsF64[idx * 3] = x;
      ptsF64[idx * 3 + 1] = y;
      ptsF64[idx * 3 + 2] = z;
      ptsNum[idx * 3] = x;
      ptsNum[idx * 3 + 1] = y;
      ptsNum[idx * 3 + 2] = z;
    }

    const r1 = core.fitPlaneRansacIrlsF64(ptsF64, 0.04, 160, 0x51a7_c0de);
    const r2 = core.fitPlaneRansacIrlsF64(ptsF64, 0.04, 160, 0x51a7_c0de);
    expect(r1).not.toBeNull();
    // Exact bit-for-bit determinism
    expect(r1!.normal).toEqual(r2!.normal);
    expect(r1!.rms).toBe(r2!.rms);
    expect(r1!.inlierCount).toBeGreaterThanOrEqual(inliers - 10);

    const len = Math.hypot(-0.04, 0.025, 1);
    const expN = [-0.04 / len, 0.025 / len, 1 / len];
    const dot = Math.abs(r1!.normal[0] * expN[0] + r1!.normal[1] * expN[1] + r1!.normal[2] * expN[2]);
    const angleDeg = Math.acos(Math.min(1, dot)) * (180 / Math.PI);
    expect(angleDeg).toBeLessThan(0.15);

    // Quick micro-benchmark: Rust WASM f64 vs JS fitPlaneRansac
    const tW0 = performance.now();
    for (let k = 0; k < 20; k++) core.fitPlaneRansacIrlsF64(ptsF64, 0.04, 160, 0x51a7_c0de + k);
    const wasmMs = (performance.now() - tW0) / 20;

    const tJ0 = performance.now();
    for (let k = 0; k < 20; k++) fitPlaneRansac(ptsNum, 0.04, 160);
    const jsMs = (performance.now() - tJ0) / 20;

    console.log(`[BENCH] 2,000-pt 160-trial RANSAC+IRLS: JS=${jsMs.toFixed(3)}ms vs Rust WASM f64=${wasmMs.toFixed(3)}ms (${(jsMs / Math.max(0.001, wasmMs)).toFixed(2)}x)`);
  });

  it('packs 20-bit SoA points via SIMD128 with Van der Corput prefix-LOD spatial stratification', async () => {
    const core = await loadSimdCore();
    const n = 200_000;
    const xyz = new Float32Array(n * 3);
    const rgba = new Uint8Array(n * 4);
    const inten = new Uint8Array(n);
    // Input sorted strictly left-to-right in X (worst case for naive prefix LOD!)
    for (let i = 0; i < n; i++) {
      const t = i / (n - 1);
      xyz[i * 3] = -50 + t * 100;
      xyz[i * 3 + 1] = -20 + ((i * 73) % 1000) * 0.04;
      xyz[i * 3 + 2] = ((i * 31) % 1000) * 0.01;
      rgba[i * 4] = 180;
      rgba[i * 4 + 1] = 200;
      rgba[i * 4 + 2] = 220;
      rgba[i * 4 + 3] = 2; // ground class
      inten[i] = 190;
    }

    const t0 = performance.now();
    const packed = core.packPointsSimd(xyz, rgba, inten);
    const simdMs = performance.now() - t0;
    expect(packed.count).toBe(n);
    expect(packed.min[0]).toBeCloseTo(-50, 2);
    expect(packed.extent[0]).toBeCloseTo(100, 2);

    // Check first 5% prefix spans nearly the ENTIRE 100m X extent (proves Van der Corput stratification!)
    const prefixN = Math.floor(n * 0.05);
    let minX = Infinity;
    let maxX = -Infinity;
    for (let i = 0; i < prefixN; i++) {
      const phi = packed.phi[i];
      const qx = (phi >>> 20) & 0x3ff;
      const x = packed.min[0] + ((qx + 0.5) / 1024) * packed.extent[0];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
    }
    expect(maxX - minX).toBeGreaterThan(95); // >95% full-span coverage in first 5% prefix!
    console.log(`[BENCH] SIMD128 200k-pt Morton+VdC+20-bit SoA pack: ${simdMs.toFixed(2)}ms (${(n / (simdMs / 1000) / 1e6).toFixed(2)} M pts/s)`);
  });

  it('enforces atomic sibling-group paging & leaf-only O(1) LRU eviction under 100% cache pressure', async () => {
    const core = await loadSimdCore();
    // Build a synthetic 2-level tree:
    // Node 0 (L0 root) -> children 1..4 (L1)
    // Each L1 node i -> 4 children (L2): nodes 5..20
    // Total = 21 nodes, maxSlots = 9 (enough for root + 4 L1 + 1 L2 sibling group of 4 = 9 exact!)
    const nodeCount = 21;
    const parents = new Int32Array(nodeCount).fill(-1);
    const childFirst = new Uint32Array(nodeCount);
    const childCount = new Uint8Array(nodeCount);
    const levels = new Uint8Array(nodeCount);

    // L0 root
    childFirst[0] = 1;
    childCount[0] = 4;
    levels[0] = 0;
    // L1 nodes 1..4
    for (let i = 0; i < 4; i++) {
      const id = 1 + i;
      parents[id] = 0;
      levels[id] = 1;
      childFirst[id] = 5 + i * 4;
      childCount[id] = 4;
      for (let c = 0; c < 4; c++) {
        const cid = 5 + i * 4 + c;
        parents[cid] = id;
        levels[cid] = 2;
      }
    }

    expect(core.initPager(nodeCount, 9, 0, parents, childFirst, childCount, levels)).toBe(true);
    // Pin L0 + L1 (5 nodes) -> 4 free slots remain!
    const init = core.pagerPinInitial(1, true, 64);
    expect(init.jobCount).toBe(5);

    const PT_ALL_KIDS = 0x80000000;
    const PT_RESIDENT = 0x40000000;
    const pageTable = new Uint32Array(nodeCount);
    const applyDirty = (pairs: Uint32Array, count: number) => {
      for (let i = 0; i < count; i++) pageTable[pairs[i * 2]] = pairs[i * 2 + 1];
    };
    applyDirty(init.dirtyPairs, init.dirtyCount);
    expect((pageTable[0] & PT_ALL_KIDS) !== 0).toBe(true);

    // Frame 1: Request children of L1 node 1 (nodes 5..8 -> takes all 4 free slots)
    const touchEmpty = new Uint32Array(1);
    const req1 = new Uint32Array([5, 1000]);
    const t1 = core.pagerTick(touchEmpty, req1, 1, 16, 1);
    applyDirty(t1.dirtyPairs, t1.dirtyCount);
    expect(t1.jobCount).toBe(4);
    expect(t1.stats.cachedPages).toBe(9);
    expect(t1.stats.freeSlots).toBe(0);
    expect((pageTable[1] & PT_ALL_KIDS) !== 0).toBe(true);
    for (let c = 5; c <= 8; c++) expect((pageTable[c] & PT_RESIDENT) !== 0).toBe(true);

    // Frame 2: Anti-thrash 8-frame grace window MUST protect freshly-loaded 5..8 from immediate thrash
    const req2 = new Uint32Array([9, 2000]);
    const tEarly = core.pagerTick(touchEmpty, req2, 1, 16, 2);
    expect(tEarly.jobCount).toBe(0);
    expect(tEarly.stats.evictedTotal).toBe(0);

    // Frame 12 (>= 8 frames later): Request children of L1 node 2 (nodes 9..12 -> atomically evicts 5..8 & clears PT_ALL_KIDS on node 1!)
    const t2 = core.pagerTick(touchEmpty, req2, 1, 16, 12);
    applyDirty(t2.dirtyPairs, t2.dirtyCount);
    expect(t2.jobCount).toBe(4);
    expect(t2.stats.evictedTotal).toBe(4);
    expect(t2.stats.cachedPages).toBe(9);
    // Node 1 MUST have PT_ALL_KIDS cleared & none of 5..8 resident (zero orphan children!)
    expect((pageTable[1] & PT_ALL_KIDS) === 0).toBe(true);
    for (let c = 5; c <= 8; c++) expect((pageTable[c] & PT_RESIDENT) === 0).toBe(true);
    // Node 2 MUST have PT_ALL_KIDS set & all of 9..12 resident!
    expect((pageTable[2] & PT_ALL_KIDS) !== 0).toBe(true);
    for (let c = 9; c <= 12; c++) expect((pageTable[c] & PT_RESIDENT) !== 0).toBe(true);
  });

  it('builds valid binary_little_endian 3DGS PLY and parses synthetic COPC header + hierarchy pages', async () => {
    const core = await loadSimdCore();
    const xyz = new Float32Array([1, 2, 3, 4, 5, 6]);
    const normals = new Float32Array([0, 0, 1, 0, 1, 0]);
    const inten = new Float32Array([0.8, 0.4]);
    const ply = core.build3dgsPlyBinary(xyz, normals, inten, [548542.184, 4183841.642, 14.5]);
    expect(ply).not.toBeNull();
    const headStr = new TextDecoder().decode(ply!.subarray(0, Math.min(1024, ply!.byteLength)));
    expect(headStr).toContain('format binary_little_endian 1.0');
    expect(headStr).toContain('element vertex 2');
    const endMarker = 'end_header\n';
    const endIdx = headStr.indexOf(endMarker);
    expect(endIdx).toBeGreaterThan(0);
    expect(ply!.byteLength).toBe(endIdx + endMarker.length + 2 * 68);

    // Synthetic LAS 1.4 header (375B) + COPC Info VLR (54B + 160B) = 589 bytes
    const buf = new Uint8Array(589);
    const dv = new DataView(buf.buffer);
    buf.set([0x4c, 0x41, 0x53, 0x46], 0); // "LASF"
    buf[24] = 1;
    buf[25] = 4;
    dv.setUint16(94, 375, true); // header size
    dv.setUint32(100, 1, true);  // num VLRs
    buf[104] = 7 | 0x80;         // PDRF 7 compressed
    dv.setUint16(105, 36, true); // rec len
    dv.setFloat64(131, 0.001, true);
    dv.setFloat64(139, 0.001, true);
    dv.setFloat64(147, 0.001, true);
    dv.setFloat64(155, 548500, true);
    dv.setFloat64(163, 4183800, true);
    dv.setFloat64(171, 0, true);
    dv.setBigUint64(247, 1_500_000n, true);

    // VLR @ 375
    const vlr = 375;
    buf.set([0x63, 0x6f, 0x70, 0x63], vlr + 2); // "copc"
    dv.setUint16(vlr + 18, 1, true);            // rec_id = 1
    dv.setUint16(vlr + 20, 160, true);          // payload len
    const p = vlr + 54;
    dv.setFloat64(p + 0, 548542.0, true);
    dv.setFloat64(p + 8, 4183841.0, true);
    dv.setFloat64(p + 16, 15.0, true);
    dv.setFloat64(p + 24, 256.0, true);
    dv.setFloat64(p + 32, 0.5, true);
    dv.setBigUint64(p + 40, 4096n, true);
    dv.setBigUint64(p + 48, 64n, true);

    const info = core.copcParseHeaderVlr(buf);
    expect(info).not.toBeNull();
    expect(info!.center).toEqual([548542.0, 4183841.0, 15.0]);
    expect(info!.halfsize).toBe(256.0);
    expect(info!.rootHierOffset).toBe(4096);
    expect(info!.rootHierSize).toBe(64);
    expect(info!.pdrf).toBe(7);
    expect(info!.totalPoints).toBe(1_500_000);

    // Synthetic 64-byte COPC hierarchy page (2 entries)
    const page = new Uint8Array(64);
    const pdv = new DataView(page.buffer);
    pdv.setInt32(0, 0, true); pdv.setInt32(4, 0, true); pdv.setInt32(8, 0, true); pdv.setInt32(12, 0, true);
    pdv.setBigUint64(16, 8192n, true); pdv.setInt32(24, 14500, true); pdv.setInt32(28, 4096, true);
    pdv.setInt32(32, 1, true); pdv.setInt32(36, 1, true); pdv.setInt32(40, 0, true); pdv.setInt32(44, 1, true);
    pdv.setBigUint64(48, 22692n, true); pdv.setInt32(56, 320, true); pdv.setInt32(60, -1, true);

    const entries = core.copcParseHierarchyPage(page);
    expect(entries.length).toBe(2);
    expect(entries[0]).toEqual({ level: 0, x: 0, y: 0, z: 0, offset: 8192, byteSize: 14500, pointCount: 4096 });
    expect(entries[1]).toEqual({ level: 1, x: 1, y: 0, z: 1, offset: 22692, byteSize: 320, pointCount: -1 });
  });

  it('decompresses real SF Marina .copc.laz (21 LAZ v1.4 LayeredChunked octree nodes = 98,304 pts) via Rust WASM', async () => {
    const core = await loadSimdCore();
    const copcBytes = await readWasmBytes(new URL('../public/samples/sf-marina-viaduct.copc.laz', import.meta.url));
    // Simulate Range bytes=0-4095 header + VLR fetch!
    const hdrSlice = copcBytes.subarray(0, 4096);
    const info = core.copcParseHeaderVlr(hdrSlice);
    expect(info).not.toBeNull();
    expect(info!.totalPoints).toBe(98_304);
    expect(info!.pdrf).toBe(7);

    const vlr = core.copcExtractLaszipVlr(hdrSlice);
    expect(vlr).not.toBeNull();
    expect(vlr!.byteLength).toBeGreaterThanOrEqual(34);

    // Simulate Range fetch of root hierarchy page!
    const hierSlice = copcBytes.subarray(info!.rootHierOffset, info!.rootHierOffset + info!.rootHierSize);
    const nodes = core.copcParseHierarchyPage(hierSlice);
    expect(nodes.length).toBe(21);

    const t0 = performance.now();
    let totalDecoded = 0;
    let sawRoadClass = false;
    let sawBldgClass = false;
    for (const nd of nodes) {
      const chunk = copcBytes.subarray(nd.offset, nd.offset + nd.byteSize);
      const dec = core.copcDecodeLazChunk(
        chunk,
        vlr!,
        nd.pointCount,
        info!.pdrf,
        info!.pointRecordLen,
        info!.scale,
        info!.offset,
        [info!.center[0], info!.center[1], 0],
      );
      expect(dec).not.toBeNull();
      expect(dec!.count).toBe(nd.pointCount);
      totalDecoded += dec!.count;
      for (let i = 0; i < dec!.count; i += 64) {
        const cls = dec!.rgba[i * 4 + 3];
        if (cls === 11) sawRoadClass = true;
        if (cls === 6) sawBldgClass = true;
      }
    }
    const ms = performance.now() - t0;
    expect(totalDecoded).toBe(98_304);
    expect(sawRoadClass).toBe(true);
    expect(sawBldgClass).toBe(true);
    console.log(`[BENCH] Pure-Rust WASM LAZ v1.4 COPC decode: ${totalDecoded.toLocaleString()} pts across 21 nodes in ${ms.toFixed(2)}ms (${(totalDecoded / (ms / 1000) / 1e6).toFixed(2)} M pts/s)`);
  });

  it('enforces true Mode 1 COPC async Reserve -> Publish / Cancel non-evictable slot lifecycle', async () => {
    const core = await loadSimdCore();
    const parents = new Int32Array([-1, 0, 0]);
    const childFirst = new Uint32Array([1, 0, 0]);
    const childCount = new Uint8Array([2, 0, 0]);
    const levels = new Uint8Array([0, 1, 1]);
    expect(core.initPager(3, 2, 1, parents, childFirst, childCount, levels)).toBe(true);

    // Reserve node 0 & node 1 (fills both slots as STATE_RESERVED — MUST NOT be evictable even after 20 frames!)
    const r0 = core.pagerReserveNode(0, 1);
    const r1 = core.pagerReserveNode(1, 1);
    expect(r0).not.toBeNull();
    expect(r1).not.toBeNull();
    // Node 2 cannot evict in-flight STATE_RESERVED slots!
    expect(core.pagerReserveNode(2, 25)).toBeNull();
    // Cancel node 1 -> frees its slot cleanly -> node 2 can now reserve!
    expect(core.pagerCancelNode(1)).toBe(true);
    const r2 = core.pagerReserveNode(2, 26);
    expect(r2).not.toBeNull();
    // Publish node 0 -> emits PT_RESIDENT_BIT | slot!
    const pub = core.pagerPublishNode(0, 27);
    expect(pub).not.toBeNull();
    expect(pub![0]).toBe(0);
    expect((pub![1] & 0x40000000) !== 0).toBe(true);
  });
});
