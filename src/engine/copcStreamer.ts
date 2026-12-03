import type { SurveyOrigin, Vec3 } from './math';
import {
  type CopcHierarchyEntry,
  type CopcInfoParsed,
  type SurveyorWasmCore,
  getWasmCoreSync,
  initWasmCore,
} from './wasmCore';

export interface CopcByteSource {
  readonly label: string;
  readonly isHttpRange: boolean;
  readRange(offset: number, length: number, signal?: AbortSignal): Promise<{ bytes: Uint8Array; httpStatus: number }>;
}

/** Genuine HTTP `Range: bytes=start-end` (206 Partial Content) source — downloads ONLY needed octree chunks! */
export class HttpCopcByteSource implements CopcByteSource {
  readonly label: string;
  readonly isHttpRange = true;
  private readonly url: string;
  private fullFallbackBuf: Uint8Array | null = null;

  constructor(url: string, label?: string) {
    this.url = url;
    this.label = label ?? url.split('/').pop() ?? 'remote.copc.laz';
  }

  async readRange(offset: number, length: number, signal?: AbortSignal): Promise<{ bytes: Uint8Array; httpStatus: number }> {
    if (this.fullFallbackBuf) {
      return {
        bytes: this.fullFallbackBuf.subarray(offset, Math.min(this.fullFallbackBuf.byteLength, offset + length)),
        httpStatus: 200,
      };
    }
    const end = offset + length - 1;
    const resp = await fetch(this.url, {
      headers: { Range: `bytes=${offset}-${end}` },
      signal,
    });
    if (!resp.ok && resp.status !== 206) {
      throw new Error(`HTTP ${resp.status} fetching Range bytes=${offset}-${end} from ${this.url}`);
    }
    const arr = new Uint8Array(await resp.arrayBuffer());
    if (resp.status === 206) {
      return { bytes: arr, httpStatus: 206 };
    }
    // Server ignored Range and returned 200 full file -> cache once and slice locally
    this.fullFallbackBuf = arr;
    return {
      bytes: arr.subarray(offset, Math.min(arr.byteLength, offset + length)),
      httpStatus: 200,
    };
  }
}

/** Zero-RAM local `File.slice()` source — opens multi-GB local `.copc.laz` files without reading into RAM! */
export class FileCopcByteSource implements CopcByteSource {
  readonly label: string;
  readonly isHttpRange = false;
  private readonly file: File;

  constructor(file: File) {
    this.file = file;
    this.label = file.name;
  }

  async readRange(offset: number, length: number): Promise<{ bytes: Uint8Array; httpStatus: number }> {
    const end = Math.min(this.file.size, offset + length);
    const buf = await this.file.slice(offset, end).arrayBuffer();
    return { bytes: new Uint8Array(buf), httpStatus: 206 };
  }
}

export interface CopcStreamProgress {
  phase: 'header' | 'hierarchy' | 'streaming' | 'complete';
  nodesLoaded: number;
  nodesTotal: number;
  pointsLoaded: number;
  pointsTotal: number;
  bytesFetched: number;
  rangeRequests: number;
  partial206Count: number;
  decodeMs: number;
  label: string;
}

export interface CopcStreamResult {
  info: CopcInfoParsed;
  origin: SurveyOrigin;
  positions: Float32Array;
  rgba: Uint8Array;
  intensity: Uint8Array;
  pointCount: number;
  nodesLoaded: number;
  nodesTotal: number;
  bytesFetched: number;
  rangeRequests: number;
  partial206Count: number;
  totalDecodeMs: number;
}

/**
 * Streams a real COPC 1.0 (`.copc.laz`) octree over HTTP `Range:` (`206 Partial Content`) or local
 * `File.slice()`, parses the LAS 1.4 header + `copc` VLR + `laszip encoded` VLR + 32-byte hierarchy
 * pages, and decompresses each LAZ v1.4 chunk natively inside Pure Rust WebAssembly (`laz` crate)!
 */
export async function streamCopcCloud(
  source: CopcByteSource,
  opts: {
    maxPoints?: number;
    concurrency?: number;
    signal?: AbortSignal;
    onProgress?: (p: CopcStreamProgress) => void;
    onBatchReady?: (partial: {
      positions: Float32Array;
      rgba: Uint8Array;
      intensity: Uint8Array;
      origin: SurveyOrigin;
      progress: CopcStreamProgress;
    }) => Promise<void> | void;
  } = {},
): Promise<CopcStreamResult> {
  const maxPoints = opts.maxPoints ?? 1_500_000;
  const concurrency = Math.max(1, Math.min(8, opts.concurrency ?? 6));
  const wasm: SurveyorWasmCore | null = getWasmCoreSync() ?? (await initWasmCore('./wasm/'));
  if (!wasm) {
    throw new Error('Pure Rust WASM LAZ v1.4 decompressor failed to initialize.');
  }

  let bytesFetched = 0;
  let rangeRequests = 0;
  let partial206Count = 0;

  const fetchSpan = async (off: number, len: number): Promise<Uint8Array> => {
    rangeRequests++;
    const res = await source.readRange(off, len, opts.signal);
    bytesFetched += res.bytes.byteLength;
    if (res.httpStatus === 206) partial206Count++;
    return res.bytes;
  };

  // 1. Fetch ONLY the first 4,096 bytes (LAS 1.4 Header + `copc` Info VLR + `laszip encoded` VLR!)
  opts.onProgress?.({
    phase: 'header',
    nodesLoaded: 0,
    nodesTotal: 0,
    pointsLoaded: 0,
    pointsTotal: 0,
    bytesFetched: 0,
    rangeRequests: 0,
    partial206Count: 0,
    decodeMs: 0,
    label: `Fetching COPC header & VLRs (Range bytes=0-4095) from ${source.label}...`,
  });
  let hdrBytes = await fetchSpan(0, 4096);
  const info = wasm.copcParseHeaderVlr(hdrBytes);
  if (!info) {
    throw new Error(`${source.label} is not a valid COPC 1.0 (.copc.laz) file (missing LASF/copc VLR).`);
  }
  // If VLRs extend past 4096 bytes, read exact offsetToData prefix
  let laszipVlr = wasm.copcExtractLaszipVlr(hdrBytes);
  if (!laszipVlr && hdrBytes.byteLength >= 100) {
    const dv = new DataView(hdrBytes.buffer, hdrBytes.byteOffset, hdrBytes.byteLength);
    const offToData = dv.getUint32(96, true);
    if (offToData > 4096 && offToData < 262_144) {
      hdrBytes = await fetchSpan(0, offToData);
      laszipVlr = wasm.copcExtractLaszipVlr(hdrBytes);
    }
  }
  if (!laszipVlr) {
    throw new Error(`${source.label} is missing the LASzip VLR (record_id=22204).`);
  }

  // 2. Fetch root COPC hierarchy page (and up to 12 child hierarchy pages!) via HTTP Range!
  opts.onProgress?.({
    phase: 'hierarchy',
    nodesLoaded: 0,
    nodesTotal: 0,
    pointsLoaded: 0,
    pointsTotal: info.totalPoints,
    bytesFetched,
    rangeRequests,
    partial206Count,
    decodeMs: 0,
    label: `Fetching COPC octree hierarchy (${info.rootHierSize} B @ offset ${info.rootHierOffset})...`,
  });

  const dataNodes: CopcHierarchyEntry[] = [];
  const hierQueue: Array<{ offset: number; size: number }> = [
    { offset: info.rootHierOffset, size: info.rootHierSize },
  ];
  let hierPagesRead = 0;
  while (hierQueue.length > 0 && hierPagesRead < 16) {
    const hp = hierQueue.shift()!;
    if (hp.size < 32) continue;
    const pageBytes = await fetchSpan(hp.offset, hp.size);
    hierPagesRead++;
    const entries = wasm.copcParseHierarchyPage(pageBytes);
    for (const e of entries) {
      if (e.pointCount === -1 && e.byteSize >= 32) {
        hierQueue.push({ offset: e.offset, size: e.byteSize });
      } else if (e.pointCount > 0 && e.byteSize > 0) {
        dataNodes.push(e);
      }
    }
  }

  if (dataNodes.length === 0) {
    throw new Error(`${source.label} COPC hierarchy contains 0 point nodes.`);
  }

  // Sort breadth-first by octree level (L0 root -> L1 -> L2...) so progressive refinement looks instant!
  dataNodes.sort((a, b) => a.level - b.level);

  // Select nodes up to maxPoints budget
  const selectedNodes: CopcHierarchyEntry[] = [];
  let budgetedPts = 0;
  for (const nd of dataNodes) {
    if (budgetedPts + nd.pointCount > maxPoints && selectedNodes.length > 0) continue;
    selectedNodes.push(nd);
    budgetedPts += nd.pointCount;
    if (budgetedPts >= maxPoints) break;
  }

  const localOrigin: Vec3 = [info.center[0], info.center[1], info.center[2] - info.halfsize * 0.25];
  const isSfMarina = Math.abs(localOrigin[0] - 548542) < 5000 && Math.abs(localOrigin[1] - 4183841) < 5000;
  const origin: SurveyOrigin = {
    crsName: `COPC 1.0 LAZ v1.4 (${source.isHttpRange ? 'HTTP Range' : 'File.slice'})`,
    epsg: isSfMarina ? 'EPSG:26910' : 'COPC-CRS',
    easting: localOrigin[0],
    northing: localOrigin[1],
    elevation: localOrigin[2],
    siteLabel: `${source.label} (${dataNodes.length} octree nodes)`,
  };

  // Pre-allocate combined output buffers (filled as concurrent HTTP Range chunks arrive!)
  const allPos = new Float32Array(budgetedPts * 3);
  const allRgba = new Uint8Array(budgetedPts * 4);
  const allInten = new Uint8Array(budgetedPts);
  let writePts = 0;
  let nodesLoaded = 0;
  let totalDecodeMs = 0;

  let nextIdx = 0;
  let lastBatchUploadNodes = 0;

  const worker = async (): Promise<void> => {
    while (nextIdx < selectedNodes.length) {
      if (opts.signal?.aborted) return;
      const nd = selectedNodes[nextIdx++];
      const chunkBytes = await fetchSpan(nd.offset, nd.byteSize);
      const tDec0 = performance.now();
      const dec = wasm.copcDecodeLazChunk(
        chunkBytes,
        laszipVlr!,
        nd.pointCount,
        info.pdrf,
        info.pointRecordLen,
        info.scale,
        info.offset,
        localOrigin,
        info.center[2] - info.halfsize,
        info.center[2] + info.halfsize,
      );
      totalDecodeMs += performance.now() - tDec0;

      if (dec && dec.count > 0 && writePts + dec.count <= budgetedPts) {
        allPos.set(dec.positions.subarray(0, dec.count * 3), writePts * 3);
        allRgba.set(dec.rgba.subarray(0, dec.count * 4), writePts * 4);
        allInten.set(dec.intensity.subarray(0, dec.count), writePts);
        writePts += dec.count;
      }
      nodesLoaded++;

      const prog: CopcStreamProgress = {
        phase: nodesLoaded >= selectedNodes.length ? 'complete' : 'streaming',
        nodesLoaded,
        nodesTotal: selectedNodes.length,
        pointsLoaded: writePts,
        pointsTotal: budgetedPts,
        bytesFetched,
        rangeRequests,
        partial206Count,
        decodeMs: totalDecodeMs,
        label: `COPC ${source.isHttpRange ? 'HTTP Range' : 'Slice'} · ${nodesLoaded}/${selectedNodes.length} nodes · ${(writePts / 1000).toFixed(0)}K LAZ v1.4 pts (${(bytesFetched / 1024).toFixed(0)} KB)`,
      };
      opts.onProgress?.(prog);

      // Push progressive GPU update after root L0 & L1 arrive so the user watches the octree stream live!
      if (opts.onBatchReady && (nodesLoaded === 1 || nodesLoaded === 5 || nodesLoaded - lastBatchUploadNodes >= 8)) {
        lastBatchUploadNodes = nodesLoaded;
        await opts.onBatchReady({
          positions: allPos.subarray(0, writePts * 3),
          rgba: allRgba.subarray(0, writePts * 4),
          intensity: allInten.subarray(0, writePts),
          origin,
          progress: prog,
        });
      }
    }
  };

  await Promise.all(Array.from({ length: Math.min(concurrency, selectedNodes.length) }, () => worker()));

  return {
    info,
    origin,
    positions: allPos.subarray(0, writePts * 3),
    rgba: allRgba.subarray(0, writePts * 4),
    intensity: allInten.subarray(0, writePts),
    pointCount: writePts,
    nodesLoaded,
    nodesTotal: selectedNodes.length,
    bytesFetched,
    rangeRequests,
    partial206Count,
    totalDecodeMs,
  };
}
