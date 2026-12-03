/**
 * Pure Rust WebAssembly (wasm32 + simd128) Bridge — Zero wasm-bindgen / Zero JS Glue Bloat
 *
 * Automatically probes WebAssembly SIMD128 support via `WebAssembly.validate`, loads either
 * `wasm/surveyor_core_simd.wasm` or `wasm/surveyor_core_scalar.wasm` via `instantiateStreaming`,
 * and exposes zero-panic typed wrappers for:
 *   - O(1) Leaf-Only LRU Sibling-Group Octree Pager (`octree_pager.rs`)
 *   - SIMD128 Point Quantizer + 30-bit Morton + Van der Corput Prefix-LOD Stratifier (`laz_packer.rs`)
 *   - LAS 1.2-1.4 Binary Parser & COPC Header/Hierarchy Parser (`laz_packer.rs`)
 *   - Deterministic Float64 Jacobi PCA, MSAC/RANSAC + Huber IRLS, Karney GRS80 UTM 10N, Binary 3DGS PLY (`cad_f64.rs`)
 */
import type { Vec3 } from './math';

// Minimal valid 29-byte WebAssembly module containing a single `i8x16.splat` SIMD128 instruction
const SIMD128_PROBE_BYTES = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
  0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7b,
  0x03, 0x02, 0x01, 0x00,
  0x0a, 0x08, 0x01, 0x06, 0x00, 0x41, 0x00, 0xfd, 0x0f, 0x0b,
]);

export function supportsWasmSimd128(): boolean {
  try {
    return typeof WebAssembly !== 'undefined' && WebAssembly.validate(SIMD128_PROBE_BYTES);
  } catch {
    return false;
  }
}

interface SurveyorWasmExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  wasm_version(): number;
  wasm_has_simd128(): number;
  wasm_alloc(size: number): number;
  wasm_free(ptr: number, size: number): void;

  // octree_pager.rs
  pager_init(
    nodeCount: number,
    maxSlots: number,
    mode: number,
    parentsPtr: number,
    childFirstPtr: number,
    childCountPtr: number,
    levelsPtr: number,
  ): number;
  pager_pin_initial(
    maxInitLevel: number,
    pinL1: number,
    outJobsPtr: number,
    maxJobs: number,
    outDirtyPtr: number,
    maxDirty: number,
    outCountsPtr: number,
  ): number;
  pager_touch_bitset(touchPtr: number, touchWords: number, frameNum: number): void;
  pager_process_requests(
    reqPtr: number,
    reqCount: number,
    maxPages: number,
    frameNum: number,
    outJobsPtr: number,
    maxJobs: number,
    outDirtyPtr: number,
    maxDirty: number,
    outCountsPtr: number,
  ): number;
  pager_reserve_node(
    nodeId: number,
    frameNum: number,
    outJobPtr: number,
    outDirtyPtr: number,
    maxDirty: number,
    outDirtyCountPtr: number,
  ): number;
  pager_publish_node(nodeId: number, frameNum: number, outDirtyPairPtr: number): number;
  pager_cancel_node(nodeId: number): number;
  pager_stats(outPtr: number): number;

  // laz_packer.rs
  pack_points_f32_simd(
    n: number,
    xyzPtr: number,
    rgbaPtr: number,
    intenPtr: number,
    outBoundsPtr: number,
    outPhiPtr: number,
    outPloPtr: number,
    outAnPtr: number,
  ): number;
  parse_las_to_local_f32(
    bufPtr: number,
    bufLen: number,
    maxPoints: number,
    outMetaF64: number,
    outXyz: number,
    outRgba: number,
    outInten: number,
  ): number;
  copc_parse_header_vlr(bufPtr: number, bufLen: number, outInfoF64: number): number;
  copc_parse_hierarchy_page(pagePtr: number, pageLen: number, outEntriesPtr: number, maxEntries: number): number;
  copc_extract_laszip_vlr(bufPtr: number, bufLen: number, outOffLenPtr: number): number;
  copc_decode_laz_chunk_to_local_f32(
    chunkPtr: number,
    chunkLen: number,
    vlrPtr: number,
    vlrLen: number,
    pointCount: number,
    pdrf: number,
    recLen: number,
    paramsF64Ptr: number,
    outXyzPtr: number,
    outRgbaPtr: number,
    outIntenPtr: number,
  ): number;

  // cad_f64.rs
  pca_3x3_f64(ptsPtr: number, count: number, outPtr: number): number;
  fit_plane_ransac_irls_f64(
    ptsPtr: number,
    count: number,
    inlierTol: number,
    trials: number,
    seed: number,
    outPtr: number,
  ): number;
  utm10n_to_wgs84_f64(easting: number, northing: number, outLatLonPtr: number): void;
  wgs84_to_utm10n_f64(latDeg: number, lonDeg: number, outEnPtr: number): void;
  build_3dgs_ply_binary(
    ptsPtr: number,
    normalsPtr: number,
    intenPtr: number,
    count: number,
    originE: number,
    originN: number,
    originZ: number,
    outLenPtr: number,
  ): number;
}

export interface WasmPlaneFitResult {
  origin: Vec3;
  normal: Vec3;
  u: Vec3;
  v: Vec3;
  rms: number;
  inlierCount: number;
}

export interface WasmPcaResult {
  centroid: Vec3;
  evals: Vec3;
  evecs: [Vec3, Vec3, Vec3];
}

export interface WasmPackedCloud {
  count: number;
  min: Vec3;
  extent: Vec3;
  phi: Uint32Array<ArrayBuffer>;
  plo: Uint32Array<ArrayBuffer>;
  an: Uint32Array<ArrayBuffer>;
}

export interface CopcInfoParsed {
  center: Vec3;
  halfsize: number;
  spacing: number;
  rootHierOffset: number;
  rootHierSize: number;
  scale: Vec3;
  offset: Vec3;
  pdrf: number;
  pointRecordLen: number;
  totalPoints: number;
}

export interface CopcHierarchyEntry {
  level: number;
  x: number;
  y: number;
  z: number;
  offset: number;
  byteSize: number;
  pointCount: number; // -1 => child hierarchy page
}

export class SurveyorWasmCore {
  private readonly ex: SurveyorWasmExports;
  readonly version: number;
  readonly hasSimd128: boolean;

  // Reusable scratch allocations for the per-frame pager bridge (allocated once, zero per-frame alloc!)
  private pagerTouchPtr = 0;
  private pagerTouchBytes = 0;
  private pagerReqPtr = 0;
  private pagerReqBytes = 0;
  private pagerJobsPtr = 0;
  private pagerJobsCap = 0;
  private pagerDirtyPtr = 0;
  private pagerDirtyCap = 0;
  private pagerCountsPtr = 0;

  private constructor(exports: SurveyorWasmExports) {
    this.ex = exports;
    this.version = exports.wasm_version();
    if (this.version < 3) {
      throw new Error(`Incompatible surveyor_core WASM ABI v${this.version} (expected >= 3)`);
    }
    this.hasSimd128 = exports.wasm_has_simd128() !== 0;
    this.pagerCountsPtr = this.mustAlloc(16);
  }

  /** Allocate in WASM linear memory and throw loudly on null (0) so Rust's shadow stack is never corrupted! */
  private mustAlloc(size: number): number {
    const bytes = Math.max(1, size | 0);
    const ptr = this.ex.wasm_alloc(bytes);
    if (ptr === 0) {
      throw new Error(`WASM linear memory OOM allocating ${bytes} bytes`);
    }
    return ptr;
  }

  static async fromBytes(bytes: BufferSource): Promise<SurveyorWasmCore> {
    const mod = await WebAssembly.instantiate(bytes, {});
    const inst = 'instance' in mod ? mod.instance : (mod as WebAssembly.Instance);
    return new SurveyorWasmCore(inst.exports as SurveyorWasmExports);
  }

  static async loadFromUrl(baseUrl = './wasm/'): Promise<SurveyorWasmCore> {
    const simd = supportsWasmSimd128();
    const url = `${baseUrl}${simd ? 'surveyor_core_simd.wasm' : 'surveyor_core_scalar.wasm'}`;
    try {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${url}`);
      if (typeof WebAssembly.instantiateStreaming === 'function') {
        try {
          const { instance } = await WebAssembly.instantiateStreaming(resp.clone(), {});
          return new SurveyorWasmCore(instance.exports as SurveyorWasmExports);
        } catch {
          // Fallback if dev server doesn't send application/wasm Content-Type
        }
      }
      const buf = await resp.arrayBuffer();
      return SurveyorWasmCore.fromBytes(buf);
    } catch (err) {
      if (simd) {
        const resp = await fetch(`${baseUrl}surveyor_core_scalar.wasm`);
        if (resp.ok) return SurveyorWasmCore.fromBytes(await resp.arrayBuffer());
      }
      throw err;
    }
  }

  /** Always view live `memory.buffer` (memory.grow detaches previous TypedArray views!) */
  private buf(): ArrayBuffer {
    return this.ex.memory.buffer;
  }

  private ensurePagerScratch(touchBytes: number, reqBytes: number, maxJobs: number, maxDirty: number): void {
    if (touchBytes > this.pagerTouchBytes) {
      if (this.pagerTouchPtr) this.ex.wasm_free(this.pagerTouchPtr, this.pagerTouchBytes);
      this.pagerTouchBytes = Math.max(touchBytes, 16384);
      this.pagerTouchPtr = this.mustAlloc(this.pagerTouchBytes);
    }
    if (reqBytes > this.pagerReqBytes) {
      if (this.pagerReqPtr) this.ex.wasm_free(this.pagerReqPtr, this.pagerReqBytes);
      this.pagerReqBytes = Math.max(reqBytes, 8192);
      this.pagerReqPtr = this.mustAlloc(this.pagerReqBytes);
    }
    if (maxJobs > this.pagerJobsCap) {
      if (this.pagerJobsPtr) this.ex.wasm_free(this.pagerJobsPtr, this.pagerJobsCap * 16);
      this.pagerJobsCap = Math.max(maxJobs, 4096);
      this.pagerJobsPtr = this.mustAlloc(this.pagerJobsCap * 16);
    }
    if (maxDirty > this.pagerDirtyCap) {
      if (this.pagerDirtyPtr) this.ex.wasm_free(this.pagerDirtyPtr, this.pagerDirtyCap * 8);
      this.pagerDirtyCap = Math.max(maxDirty, 8192);
      this.pagerDirtyPtr = this.mustAlloc(this.pagerDirtyCap * 8);
    }
  }

  // ---- 1. Rust WASM O(1) Octree Pager ----

  initPager(
    nodeCount: number,
    maxSlots: number,
    mode: 0 | 1,
    parents: Int32Array,
    childFirst: Uint32Array,
    childCount: Uint8Array,
    levels: Uint8Array,
  ): boolean {
    const pPtr = this.mustAlloc(nodeCount * 4);
    const cfPtr = this.mustAlloc(nodeCount * 4);
    const ccPtr = this.mustAlloc(nodeCount);
    const lvPtr = this.mustAlloc(nodeCount);
    try {
      // Rebuild views AFTER all 4 allocs (memory.grow safety!)
      new Int32Array(this.buf(), pPtr, nodeCount).set(parents.subarray(0, nodeCount));
      new Uint32Array(this.buf(), cfPtr, nodeCount).set(childFirst.subarray(0, nodeCount));
      new Uint8Array(this.buf(), ccPtr, nodeCount).set(childCount.subarray(0, nodeCount));
      new Uint8Array(this.buf(), lvPtr, nodeCount).set(levels.subarray(0, nodeCount));
      const rc = this.ex.pager_init(nodeCount, maxSlots, mode, pPtr, cfPtr, ccPtr, lvPtr);
      return rc === 0;
    } finally {
      this.ex.wasm_free(pPtr, nodeCount * 4);
      this.ex.wasm_free(cfPtr, nodeCount * 4);
      this.ex.wasm_free(ccPtr, nodeCount);
      this.ex.wasm_free(lvPtr, nodeCount);
    }
  }

  pagerPinInitial(
    maxInitLevel: number,
    pinL1: boolean,
    maxJobs = 8192,
  ): { jobs: Uint32Array; dirtyPairs: Uint32Array; jobCount: number; dirtyCount: number } {
    this.ensurePagerScratch(16384, 8192, maxJobs, maxJobs * 4);
    new Uint32Array(this.buf(), this.pagerCountsPtr, 4).fill(0);
    const rc = this.ex.pager_pin_initial(
      maxInitLevel,
      pinL1 ? 1 : 0,
      this.pagerJobsPtr,
      this.pagerJobsCap,
      this.pagerDirtyPtr,
      this.pagerDirtyCap,
      this.pagerCountsPtr,
    );
    if (rc !== 0 && rc !== -3) {
      throw new Error(`WASM pager_pin_initial failed (rc=${rc})`);
    }
    const counts = new Uint32Array(this.buf(), this.pagerCountsPtr, 2);
    const jobCount = Math.min(counts[0], this.pagerJobsCap);
    const dirtyCount = Math.min(counts[1], this.pagerDirtyCap);
    return {
      jobs: new Uint32Array(this.buf(), this.pagerJobsPtr, jobCount * 4).slice(),
      dirtyPairs: new Uint32Array(this.buf(), this.pagerDirtyPtr, dirtyCount * 2).slice(),
      jobCount,
      dirtyCount,
    };
  }

  pagerTick(
    touchBits: Uint32Array,
    reqPairs: Uint32Array,
    reqCount: number,
    maxPages: number,
    frameNum: number,
  ): {
    jobs: Uint32Array;
    dirtyPairs: Uint32Array;
    jobCount: number;
    dirtyCount: number;
    stats: { cachedPages: number; pagedInTotal: number; evictedTotal: number; freeSlots: number };
  } {
    this.ensurePagerScratch(touchBits.byteLength, Math.max(8, reqCount * 8), Math.max(512, maxPages), Math.max(4096, maxPages * 6));
    new Uint32Array(this.buf(), this.pagerTouchPtr, touchBits.length).set(touchBits);
    this.ex.pager_touch_bitset(this.pagerTouchPtr, touchBits.length, frameNum);

    new Uint32Array(this.buf(), this.pagerCountsPtr, 4).fill(0);
    if (reqCount > 0) {
      new Uint32Array(this.buf(), this.pagerReqPtr, reqCount * 2).set(reqPairs.subarray(0, reqCount * 2));
      const rc = this.ex.pager_process_requests(
        this.pagerReqPtr,
        reqCount,
        maxPages,
        frameNum,
        this.pagerJobsPtr,
        this.pagerJobsCap,
        this.pagerDirtyPtr,
        this.pagerDirtyCap,
        this.pagerCountsPtr,
      );
      if (rc !== 0 && rc !== -3) {
        throw new Error(`WASM pager_process_requests failed (rc=${rc})`);
      }
    }

    const counts = new Uint32Array(this.buf(), this.pagerCountsPtr, 2);
    const jobCount = Math.min(counts[0], this.pagerJobsCap);
    const dirtyCount = Math.min(counts[1], this.pagerDirtyCap);
    const jobs = new Uint32Array(this.buf(), this.pagerJobsPtr, jobCount * 4).slice();
    const dirtyPairs = new Uint32Array(this.buf(), this.pagerDirtyPtr, dirtyCount * 2).slice();

    const sRc = this.ex.pager_stats(this.pagerCountsPtr);
    const st = sRc === 0 ? new Uint32Array(this.buf(), this.pagerCountsPtr, 4) : new Uint32Array(4);
    return {
      jobs,
      dirtyPairs,
      jobCount,
      dirtyCount,
      stats: { cachedPages: st[0], pagedInTotal: st[1], evictedTotal: st[2], freeSlots: st[3] },
    };
  }

  /** Mode 1 (COPC): Reserve a non-evictable slot without publishing to GPU pageTable. */
  pagerReserveNode(
    nodeId: number,
    frameNum: number,
  ): { job: [number, number, number, number]; dirtyPairs: Uint32Array; dirtyCount: number } | null {
    this.ensurePagerScratch(16384, 8192, 64, 512);
    new Uint32Array(this.buf(), this.pagerCountsPtr, 4).fill(0);
    const rc = this.ex.pager_reserve_node(
      nodeId,
      frameNum,
      this.pagerJobsPtr,
      this.pagerDirtyPtr,
      this.pagerDirtyCap,
      this.pagerCountsPtr,
    );
    if (rc !== 0) return null;
    const j = new Uint32Array(this.buf(), this.pagerJobsPtr, 4);
    const dCount = new Uint32Array(this.buf(), this.pagerCountsPtr, 1)[0];
    return {
      job: [j[0], j[1], j[2], j[3]],
      dirtyPairs: new Uint32Array(this.buf(), this.pagerDirtyPtr, dCount * 2).slice(),
      dirtyCount: dCount,
    };
  }

  /** Mode 1 (COPC): Publish a filled reserved slot -> GPU pageTable entry. */
  pagerPublishNode(nodeId: number, frameNum: number): [number, number] | null {
    const rc = this.ex.pager_publish_node(nodeId, frameNum, this.pagerCountsPtr);
    if (rc !== 0) return null;
    const pair = new Uint32Array(this.buf(), this.pagerCountsPtr, 2);
    return [pair[0], pair[1]];
  }

  /** Mode 1 (COPC): Cancel an aborted/failed reserved slot cleanly back to freeStack. */
  pagerCancelNode(nodeId: number): boolean {
    return this.ex.pager_cancel_node(nodeId) === 0;
  }

  // ---- 2. SIMD128 Point Quantizer + Morton + Van der Corput Stratifier + LAS/COPC Parsers ----

  packPointsSimd(xyz: Float32Array, rgba: Uint8Array, intensity: Uint8Array): WasmPackedCloud {
    const n = Math.floor(xyz.length / 3);
    const xyzPtr = this.mustAlloc(n * 12);
    const rgbaPtr = this.mustAlloc(n * 4);
    const intPtr = this.mustAlloc(n);
    const boundsPtr = this.mustAlloc(24);
    const phiPtr = this.mustAlloc(n * 4);
    const ploPtr = this.mustAlloc(n * 4);
    const anPtr = this.mustAlloc(n * 4);
    try {
      new Float32Array(this.buf(), xyzPtr, n * 3).set(xyz.subarray(0, n * 3));
      new Uint8Array(this.buf(), rgbaPtr, n * 4).set(rgba.subarray(0, n * 4));
      new Uint8Array(this.buf(), intPtr, n).set(intensity.subarray(0, n));

      const packed = this.ex.pack_points_f32_simd(n, xyzPtr, rgbaPtr, intPtr, boundsPtr, phiPtr, ploPtr, anPtr);
      const b = new Float32Array(this.buf(), boundsPtr, 6);
      const phi = new Uint32Array(new ArrayBuffer(packed * 4));
      const plo = new Uint32Array(new ArrayBuffer(packed * 4));
      const an = new Uint32Array(new ArrayBuffer(packed * 4));
      phi.set(new Uint32Array(this.buf(), phiPtr, packed));
      plo.set(new Uint32Array(this.buf(), ploPtr, packed));
      an.set(new Uint32Array(this.buf(), anPtr, packed));
      return { count: packed, min: [b[0], b[1], b[2]], extent: [b[3], b[4], b[5]], phi, plo, an };
    } finally {
      this.ex.wasm_free(xyzPtr, n * 12);
      this.ex.wasm_free(rgbaPtr, n * 4);
      this.ex.wasm_free(intPtr, n);
      this.ex.wasm_free(boundsPtr, 24);
      this.ex.wasm_free(phiPtr, n * 4);
      this.ex.wasm_free(ploPtr, n * 4);
      this.ex.wasm_free(anPtr, n * 4);
    }
  }

  parseLasToLocalF32(
    lasBytes: Uint8Array,
    maxPoints = 2_000_000,
  ): {
    positions: Float32Array;
    rgba: Uint8Array;
    intensity: Uint8Array;
    origin: Vec3;
    count: number;
  } | null {
    const inPtr = this.mustAlloc(lasBytes.byteLength);
    const metaPtr = this.mustAlloc(6 * 8);
    // Estimate max output capacity cleanly from file size
    const estMax = Math.min(maxPoints, Math.max(1024, Math.floor(lasBytes.byteLength / 20)));
    const xyzPtr = this.mustAlloc(estMax * 12);
    const rgbaPtr = this.mustAlloc(estMax * 4);
    const intPtr = this.mustAlloc(estMax);
    try {
      new Uint8Array(this.buf(), inPtr, lasBytes.byteLength).set(lasBytes);
      const count = this.ex.parse_las_to_local_f32(inPtr, lasBytes.byteLength, estMax, metaPtr, xyzPtr, rgbaPtr, intPtr);
      if (count === 0) return null;
      const meta = new Float64Array(this.buf(), metaPtr, 6);
      return {
        positions: new Float32Array(this.buf(), xyzPtr, count * 3).slice(),
        rgba: new Uint8Array(this.buf(), rgbaPtr, count * 4).slice(),
        intensity: new Uint8Array(this.buf(), intPtr, count).slice(),
        origin: [meta[0], meta[1], meta[2]],
        count,
      };
    } finally {
      this.ex.wasm_free(inPtr, lasBytes.byteLength);
      this.ex.wasm_free(metaPtr, 6 * 8);
      this.ex.wasm_free(xyzPtr, estMax * 12);
      this.ex.wasm_free(rgbaPtr, estMax * 4);
      this.ex.wasm_free(intPtr, estMax);
    }
  }

  copcParseHeaderVlr(headerAndVlrBytes: Uint8Array): CopcInfoParsed | null {
    const inPtr = this.mustAlloc(headerAndVlrBytes.byteLength);
    const outPtr = this.mustAlloc(16 * 8);
    try {
      new Uint8Array(this.buf(), inPtr, headerAndVlrBytes.byteLength).set(headerAndVlrBytes);
      const rc = this.ex.copc_parse_header_vlr(inPtr, headerAndVlrBytes.byteLength, outPtr);
      if (rc !== 0) return null;
      const d = new Float64Array(this.buf(), outPtr, 16);
      return {
        center: [d[0], d[1], d[2]],
        halfsize: d[3],
        spacing: d[4],
        rootHierOffset: d[5],
        rootHierSize: d[6],
        scale: [d[7], d[8], d[9]],
        offset: [d[10], d[11], d[12]],
        pdrf: d[13],
        pointRecordLen: d[14],
        totalPoints: d[15],
      };
    } finally {
      this.ex.wasm_free(inPtr, headerAndVlrBytes.byteLength);
      this.ex.wasm_free(outPtr, 16 * 8);
    }
  }

  copcParseHierarchyPage(pageBytes: Uint8Array): CopcHierarchyEntry[] {
    const maxEntries = Math.floor(pageBytes.byteLength / 32);
    if (maxEntries === 0) return [];
    const inPtr = this.mustAlloc(pageBytes.byteLength);
    const outPtr = this.mustAlloc(maxEntries * 32);
    try {
      new Uint8Array(this.buf(), inPtr, pageBytes.byteLength).set(pageBytes);
      const n = this.ex.copc_parse_hierarchy_page(inPtr, pageBytes.byteLength, outPtr, maxEntries);
      const i32 = new Int32Array(this.buf(), outPtr, n * 8);
      const out: CopcHierarchyEntry[] = new Array(n);
      for (let i = 0; i < n; i++) {
        const o = i * 8;
        const lo = i32[o + 4] >>> 0;
        const hi = i32[o + 5] >>> 0;
        out[i] = {
          level: i32[o],
          x: i32[o + 1],
          y: i32[o + 2],
          z: i32[o + 3],
          offset: hi * 4294967296 + lo,
          byteSize: i32[o + 6],
          pointCount: i32[o + 7],
        };
      }
      return out;
    } finally {
      this.ex.wasm_free(inPtr, pageBytes.byteLength);
      this.ex.wasm_free(outPtr, maxEntries * 32);
    }
  }

  /** Extracts raw `laszip encoded` VLR payload bytes (record_id=22204) from a LAS 1.4/COPC header buffer. */
  copcExtractLaszipVlr(headerAndVlrBytes: Uint8Array): Uint8Array | null {
    const inPtr = this.mustAlloc(headerAndVlrBytes.byteLength);
    const outPtr = this.mustAlloc(8);
    try {
      new Uint8Array(this.buf(), inPtr, headerAndVlrBytes.byteLength).set(headerAndVlrBytes);
      const rc = this.ex.copc_extract_laszip_vlr(inPtr, headerAndVlrBytes.byteLength, outPtr);
      if (rc !== 0) return null;
      const meta = new Uint32Array(this.buf(), outPtr, 2);
      const off = meta[0];
      const len = meta[1];
      if (off + len > headerAndVlrBytes.byteLength || len < 34) return null;
      return headerAndVlrBytes.slice(off, off + len);
    } finally {
      this.ex.wasm_free(inPtr, headerAndVlrBytes.byteLength);
      this.ex.wasm_free(outPtr, 8);
    }
  }

  /**
   * Decompresses ONE raw COPC 1.0 LAZ v1.4 octree node chunk directly in pure Rust WASM (`laz` crate)
   * with exact Float64 camera-relative origin subtraction -> local Float32 XYZ + RGBA/ASPRS + Intensity!
   */
  copcDecodeLazChunk(
    chunkBytes: Uint8Array,
    laszipVlrBytes: Uint8Array,
    pointCount: number,
    pdrf: number,
    recLen: number,
    scale: Vec3,
    offset: Vec3,
    localOrigin: Vec3,
    minZ = -5,
    maxZ = 45,
  ): { positions: Float32Array; rgba: Uint8Array; intensity: Uint8Array; count: number } | null {
    // P1-13 safety: guard against malicious/corrupt pointCount causing wasm32 usize wrap!
    const safeMaxPts = Math.min(2_000_000, chunkBytes.byteLength * 64);
    if (pointCount <= 0 || pointCount > safeMaxPts || chunkBytes.byteLength === 0) return null;
    const cPtr = this.mustAlloc(chunkBytes.byteLength);
    const vPtr = this.mustAlloc(laszipVlrBytes.byteLength);
    const pPtr = this.mustAlloc(11 * 8);
    const xyzPtr = this.mustAlloc(pointCount * 12);
    const rgbaPtr = this.mustAlloc(pointCount * 4);
    const intPtr = this.mustAlloc(pointCount);
    try {
      new Uint8Array(this.buf(), cPtr, chunkBytes.byteLength).set(chunkBytes);
      new Uint8Array(this.buf(), vPtr, laszipVlrBytes.byteLength).set(laszipVlrBytes);
      new Float64Array(this.buf(), pPtr, 11).set([
        scale[0], scale[1], scale[2],
        offset[0], offset[1], offset[2],
        localOrigin[0], localOrigin[1], localOrigin[2],
        minZ, maxZ,
      ]);
      const decoded = this.ex.copc_decode_laz_chunk_to_local_f32(
        cPtr, chunkBytes.byteLength,
        vPtr, laszipVlrBytes.byteLength,
        pointCount, pdrf, recLen, pPtr,
        xyzPtr, rgbaPtr, intPtr,
      );
      if (decoded === 0) return null;
      return {
        positions: new Float32Array(this.buf(), xyzPtr, decoded * 3).slice(),
        rgba: new Uint8Array(this.buf(), rgbaPtr, decoded * 4).slice(),
        intensity: new Uint8Array(this.buf(), intPtr, decoded).slice(),
        count: decoded,
      };
    } finally {
      this.ex.wasm_free(cPtr, chunkBytes.byteLength);
      this.ex.wasm_free(vPtr, laszipVlrBytes.byteLength);
      this.ex.wasm_free(pPtr, 11 * 8);
      this.ex.wasm_free(xyzPtr, pointCount * 12);
      this.ex.wasm_free(rgbaPtr, pointCount * 4);
      this.ex.wasm_free(intPtr, pointCount);
    }
  }

  // ---- 3. Deterministic Float64 CAD & Geodesy Kernel ----

  pca3x3F64(pts: Float64Array | number[]): WasmPcaResult | null {
    const count = Math.floor(pts.length / 3);
    if (count < 3) return null;
    const inPtr = this.mustAlloc(count * 24);
    const outPtr = this.mustAlloc(15 * 8);
    try {
      new Float64Array(this.buf(), inPtr, count * 3).set(pts);
      const rc = this.ex.pca_3x3_f64(inPtr, count, outPtr);
      if (rc !== 0) return null;
      const o = new Float64Array(this.buf(), outPtr, 15);
      return {
        centroid: [o[0], o[1], o[2]],
        evals: [o[3], o[4], o[5]],
        evecs: [
          [o[6], o[7], o[8]],
          [o[9], o[10], o[11]],
          [o[12], o[13], o[14]],
        ],
      };
    } finally {
      this.ex.wasm_free(inPtr, count * 24);
      this.ex.wasm_free(outPtr, 15 * 8);
    }
  }

  fitPlaneRansacIrlsF64(
    pts: Float64Array | number[],
    inlierTol = 0.04,
    trials = 160,
    seed = 0x51a7_c0de,
  ): WasmPlaneFitResult | null {
    const count = Math.floor(pts.length / 3);
    if (count < 3) return null;
    const inPtr = this.mustAlloc(count * 24);
    const outPtr = this.mustAlloc(14 * 8);
    try {
      new Float64Array(this.buf(), inPtr, count * 3).set(pts);
      const rc = this.ex.fit_plane_ransac_irls_f64(inPtr, count, inlierTol, trials, seed >>> 0, outPtr);
      if (rc !== 0) return null;
      const o = new Float64Array(this.buf(), outPtr, 14);
      return {
        origin: [o[0], o[1], o[2]],
        normal: [o[3], o[4], o[5]],
        u: [o[6], o[7], o[8]],
        v: [o[9], o[10], o[11]],
        rms: o[12],
        inlierCount: Math.round(o[13]),
      };
    } finally {
      this.ex.wasm_free(inPtr, count * 24);
      this.ex.wasm_free(outPtr, 14 * 8);
    }
  }

  utm10nToWgs84F64(easting: number, northing: number): [number, number] {
    const outPtr = this.mustAlloc(16);
    try {
      this.ex.utm10n_to_wgs84_f64(easting, northing, outPtr);
      const d = new Float64Array(this.buf(), outPtr, 2);
      return [d[0], d[1]];
    } finally {
      this.ex.wasm_free(outPtr, 16);
    }
  }

  wgs84ToUtm10nF64(latDeg: number, lonDeg: number): [number, number] {
    const outPtr = this.mustAlloc(16);
    try {
      this.ex.wgs84_to_utm10n_f64(latDeg, lonDeg, outPtr);
      const d = new Float64Array(this.buf(), outPtr, 2);
      return [d[0], d[1]];
    } finally {
      this.ex.wasm_free(outPtr, 16);
    }
  }

  build3dgsPlyBinary(
    xyz: Float32Array | number[],
    normals: Float32Array | number[],
    intensities: Float32Array | number[],
    utmOrigin: Vec3,
  ): Uint8Array | null {
    const count = Math.floor(xyz.length / 3);
    if (count === 0) return null;
    const pPtr = this.mustAlloc(count * 12);
    const nPtr = this.mustAlloc(count * 12);
    const iPtr = this.mustAlloc(count * 4);
    const lenPtr = this.mustAlloc(8);
    let outPtr = 0;
    let outLen = 0;
    try {
      new Float32Array(this.buf(), pPtr, count * 3).set(xyz);
      new Float32Array(this.buf(), nPtr, count * 3).set(normals);
      new Float32Array(this.buf(), iPtr, count).set(intensities);
      outPtr = this.ex.build_3dgs_ply_binary(pPtr, nPtr, iPtr, count, utmOrigin[0], utmOrigin[1], utmOrigin[2], lenPtr);
      if (!outPtr) return null;
      outLen = new Uint32Array(this.buf(), lenPtr, 1)[0];
      return new Uint8Array(this.buf(), outPtr, outLen).slice();
    } finally {
      if (outPtr && outLen) this.ex.wasm_free(outPtr, outLen);
      this.ex.wasm_free(pPtr, count * 12);
      this.ex.wasm_free(nPtr, count * 12);
      this.ex.wasm_free(iPtr, count * 4);
      this.ex.wasm_free(lenPtr, 8);
    }
  }
}

// Singleton lazy loader for browser sessions
let cachedWasmPromise: Promise<SurveyorWasmCore | null> | null = null;
let cachedWasmSync: SurveyorWasmCore | null = null;

export function getWasmCoreSync(): SurveyorWasmCore | null {
  return cachedWasmSync;
}

export function initWasmCore(baseUrl = './wasm/'): Promise<SurveyorWasmCore | null> {
  if (!cachedWasmPromise) {
    cachedWasmPromise = SurveyorWasmCore.loadFromUrl(baseUrl)
      .then((core) => {
        cachedWasmSync = core;
        return core;
      })
      .catch(() => null);
  }
  return cachedWasmPromise;
}
