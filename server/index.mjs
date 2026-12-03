/**
 * Railway Full-Stack Static + Content-Addressed Depth API Server (Zero External Dependencies)
 *
 * - Serves `dist/` with HTTP `Range:` (206 Partial Content) support for `.copc.laz` streaming
 *   and strict `application/wasm` MIME type for `WebAssembly.instantiateStreaming`.
 * - `GET  /api/health` — service + cache telemetry + model license manifest.
 * - `POST /api/depth`  — SHA-256 content-addressed cache + Hugging Face ZeroGPU Space proxy
 *   (default upstream: Microsoft `Ruicheng/MoGe-2`, MIT license, metric depth + camera FOV).
 *   When upstream HF ZeroGPU is sleeping/quota-limited, returns 503 so the client falls back
 *   transparently to in-browser WebGPU Depth Anything V2 Small (Apache-2.0).
 */
import http from 'node:http';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';

const PORT = Number(process.env.PORT || 8080);
const DIST_DIR = path.resolve(process.cwd(), 'dist');
const CACHE_DIR = path.resolve(process.env.CACHE_DIR || '/tmp/mach9-depth-cache');
const HF_SPACE_URL = (process.env.HF_DEPTH_SPACE_URL || 'https://ruicheng-moge-2.hf.space').replace(/\/$/, '');
const HF_TOKEN = process.env.HF_TOKEN || '';
const MAX_UPLOAD_BYTES = 12 * 1024 * 1024;
const MAX_CACHE_FILES = 256;

fs.mkdirSync(CACHE_DIR, { recursive: true });

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.webp': 'image/webp',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.pdf': 'application/pdf',
  '.laz': 'application/octet-stream',
  '.las': 'application/octet-stream',
  '.ply': 'application/octet-stream',
};

function setCors(res) {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Methods', 'GET, POST, HEAD, OPTIONS');
  res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Range');
  res.setHeader('Access-Control-Expose-Headers', 'Content-Range, Accept-Ranges, Content-Length');
}

async function readBody(req, maxBytes) {
  const chunks = [];
  let total = 0;
  for await (const chunk of req) {
    total += chunk.length;
    if (total > maxBytes) throw new Error('Payload too large');
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}

/** Extract binary image bytes from multipart/form-data or raw image body. */
function extractImageBytes(buf, contentType) {
  if (!contentType || !contentType.includes('multipart/form-data')) {
    return { bytes: buf, filename: 'upload.jpg', mime: contentType || 'image/jpeg' };
  }
  const m = contentType.match(/boundary=([^\s;]+)/i);
  if (!m) throw new Error('Missing multipart boundary');
  const boundary = Buffer.from(`--${m[1].replace(/^"|"$/g, '')}`);
  const start = buf.indexOf(boundary);
  if (start < 0) throw new Error('Malformed multipart payload');
  const headerEnd = buf.indexOf(Buffer.from('\r\n\r\n'), start + boundary.length);
  if (headerEnd < 0) throw new Error('Malformed multipart headers');
  const headerStr = buf.subarray(start, headerEnd).toString('utf8');
  const fnMatch = headerStr.match(/filename="([^"]+)"/i);
  const ctMatch = headerStr.match(/content-type:\s*([^\r\n]+)/i);
  const dataStart = headerEnd + 4;
  const nextBoundary = buf.indexOf(boundary, dataStart);
  const dataEnd = nextBoundary > 2 ? nextBoundary - 2 : buf.length; // strip trailing \r\n
  return {
    bytes: buf.subarray(dataStart, dataEnd),
    filename: fnMatch ? fnMatch[1] : 'upload.jpg',
    mime: ctMatch ? ctMatch[1].trim() : 'image/jpeg',
  };
}

async function pruneCacheIfNeeded() {
  try {
    const names = (await fsp.readdir(CACHE_DIR)).filter((f) => f.endsWith('.json'));
    if (names.length <= MAX_CACHE_FILES) return;
    const stats = await Promise.all(
      names.map(async (f) => ({ f, mt: (await fsp.stat(path.join(CACHE_DIR, f))).mtimeMs })),
    );
    stats.sort((a, b) => a.mt - b.mt);
    for (const s of stats.slice(0, stats.length - MAX_CACHE_FILES)) {
      await fsp.unlink(path.join(CACHE_DIR, s.f)).catch(() => {});
    }
  } catch {}
}

/**
 * Call Hugging Face ZeroGPU Gradio Space (e.g. `Ruicheng/MoGe-2`, MIT) over HTTPS.
 * Supports Gradio v4/v5 `/gradio_api/upload` + `/gradio_api/call/<fn>` SSE protocol!
 */
async function callHuggingFaceDepthSpace(imageBytes, filename, mime) {
  const authHeaders = HF_TOKEN ? { Authorization: `Bearer ${HF_TOKEN}` } : {};
  const fd = new FormData();
  fd.append('files', new Blob([imageBytes], { type: mime }), filename);

  const upResp = await fetch(`${HF_SPACE_URL}/gradio_api/upload`, {
    method: 'POST',
    headers: authHeaders,
    body: fd,
    signal: AbortSignal.timeout(15_000),
  });
  if (!upResp.ok) throw new Error(`HF upload HTTP ${upResp.status}`);
  const uploaded = await upResp.json();
  const remotePath = Array.isArray(uploaded) ? uploaded[0] : null;
  if (!remotePath) throw new Error('HF upload returned empty path');

  // Invoke Gradio inference endpoint (`infer` or `predict`)
  const callResp = await fetch(`${HF_SPACE_URL}/gradio_api/call/infer`, {
    method: 'POST',
    headers: { ...authHeaders, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      data: [{ path: remotePath, meta: { _type: 'gradio.FileData' } }, 'normal', 800],
    }),
    signal: AbortSignal.timeout(15_000),
  });
  if (!callResp.ok) throw new Error(`HF call HTTP ${callResp.status}`);
  const { event_id } = await callResp.json();
  if (!event_id) throw new Error('HF Space returned no event_id');

  const sseResp = await fetch(`${HF_SPACE_URL}/gradio_api/call/infer/${event_id}`, {
    headers: authHeaders,
    signal: AbortSignal.timeout(30_000),
  });
  if (!sseResp.ok) throw new Error(`HF SSE HTTP ${sseResp.status}`);
  const sseText = await sseResp.text();
  const dataLine = sseText
    .split('\n')
    .reverse()
    .find((l) => l.startsWith('data: '));
  if (!dataLine) throw new Error('HF Space returned no completion data');
  const payload = JSON.parse(dataLine.slice(6));
  if (!Array.isArray(payload)) throw new Error('Unexpected HF Gradio payload');

  // Find returned depth image URL in Gradio outputs
  const imgItem = payload.find((x) => x && typeof x === 'object' && (x.url || x.path));
  const imgUrl = imgItem?.url || (imgItem?.path ? `${HF_SPACE_URL}/gradio_api/file=${imgItem.path}` : null);
  if (!imgUrl) throw new Error('HF Space output missing depth image URL');

  // Security (P1-3): Only forward HF_TOKEN when download origin matches HF_SPACE_URL!
  const dlHeaders =
    HF_TOKEN && new URL(imgUrl, HF_SPACE_URL).origin === new URL(HF_SPACE_URL).origin
      ? authHeaders
      : {};
  const dResp = await fetch(imgUrl, { headers: dlHeaders, signal: AbortSignal.timeout(15_000) });
  if (!dResp.ok) throw new Error(`HF depth download HTTP ${dResp.status}`);
  const dBuf = Buffer.from(await dResp.arrayBuffer());
  return {
    depthPngBase64: dBuf.toString('base64'),
    depthFormat: 'grayscale',
    width: 512,
    height: 512,
    fovYDeg: 54,
    model: 'MoGe-2 (MIT · Hugging Face ZeroGPU)',
  };
}

// Simple per-IP sliding-window rate limiter for /api/depth (12 req/min)
const ipHits = new Map();
function allowDepthRate(req) {
  const ip = String(req.headers['x-forwarded-for'] || req.socket?.remoteAddress || 'anon').split(',')[0].trim();
  const now = Date.now();
  const recent = (ipHits.get(ip) || []).filter((t) => now - t < 60_000);
  if (recent.length >= 12) return false;
  recent.push(now);
  ipHits.set(ip, recent);
  if (ipHits.size > 2000) ipHits.clear();
  return true;
}

async function handleDepthApi(req, res) {
  setCors(res);
  if (!allowDepthRate(req)) {
    res.writeHead(429, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ error: 'Rate limit exceeded (12/min)', fallback: 'browser-webgpu-depth-anything-v2-small' }));
    return;
  }
  try {
    const raw = await readBody(req, MAX_UPLOAD_BYTES);
    const { bytes, filename, mime } = extractImageBytes(raw, req.headers['content-type']);
    if (!bytes || bytes.length < 32) {
      res.writeHead(400, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: 'Empty or invalid image upload' }));
      return;
    }

    const hash = crypto.createHash('sha256').update(bytes).digest('hex');
    const cachePath = path.join(CACHE_DIR, `${hash}.json`);
    if (fs.existsSync(cachePath)) {
      const cached = JSON.parse(await fsp.readFile(cachePath, 'utf8'));
      res.writeHead(200, { 'Content-Type': 'application/json', 'X-Cache': 'HIT' });
      res.end(JSON.stringify({ ...cached, cached: true, sha256: hash }));
      return;
    }

    const result = await callHuggingFaceDepthSpace(bytes, filename, mime);
    await fsp.writeFile(cachePath, JSON.stringify(result), 'utf8');
    void pruneCacheIfNeeded();

    res.writeHead(200, { 'Content-Type': 'application/json', 'X-Cache': 'MISS' });
    res.end(JSON.stringify({ ...result, cached: false, sha256: hash }));
  } catch (err) {
    // Clean 503 signals the client to use its instant in-browser WebGPU Depth Anything V2 Small fallback!
    res.writeHead(503, { 'Content-Type': 'application/json' });
    res.end(
      JSON.stringify({
        error: err instanceof Error ? err.message : String(err),
        fallback: 'browser-webgpu-depth-anything-v2-small',
      }),
    );
  }
}

async function serveStatic(req, res, urlPath) {
  setCors(res);
  let rel;
  try {
    rel = decodeURIComponent(urlPath.split('?')[0]);
  } catch {
    res.writeHead(400, { 'Content-Type': 'text/plain' });
    res.end('Bad Request: malformed URI encoding');
    return;
  }
  if (rel === '/' || rel === '') rel = '/demo.html';
  const safePath = path.normalize(path.join(DIST_DIR, rel));
  if (safePath !== DIST_DIR && !safePath.startsWith(DIST_DIR + path.sep)) {
    res.writeHead(403);
    res.end('Forbidden');
    return;
  }
  let target = safePath;
  if (!fs.existsSync(target) || fs.statSync(target).isDirectory()) {
    const idx = path.join(target, 'index.html');
    if (fs.existsSync(idx)) target = idx;
    else {
      res.writeHead(404);
      res.end('Not found');
      return;
    }
  }

  const stat = fs.statSync(target);
  const ext = path.extname(target).toLowerCase();
  const contentType = MIME[ext] || 'application/octet-stream';
  const range = req.headers.range;

  const pipeStream = (opts) => {
    const st = fs.createReadStream(target, opts);
    st.on('error', () => {
      if (!res.headersSent) res.writeHead(500);
      res.end();
    });
    st.pipe(res);
  };

  if (range) {
    const m = range.match(/^bytes=(\d*)-(\d*)$/);
    if (m && (m[1] !== '' || m[2] !== '')) {
      let start;
      let end;
      if (m[1] === '') {
        // Suffix byte range: `bytes=-N` -> last N bytes!
        const suffix = parseInt(m[2], 10);
        if (!Number.isFinite(suffix) || suffix <= 0) {
          res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` });
          res.end();
          return;
        }
        start = Math.max(0, stat.size - suffix);
        end = stat.size - 1;
      } else {
        start = parseInt(m[1], 10);
        end = m[2] !== '' ? Math.min(stat.size - 1, parseInt(m[2], 10)) : stat.size - 1;
      }
      if (start > end || start >= stat.size) {
        res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` });
        res.end();
        return;
      }
      res.writeHead(206, {
        'Content-Type': contentType,
        'Content-Range': `bytes ${start}-${end}/${stat.size}`,
        'Accept-Ranges': 'bytes',
        'Content-Length': String(end - start + 1),
        'Cache-Control': 'public, max-age=3600',
      });
      if (req.method === 'HEAD') {
        res.end();
        return;
      }
      pipeStream({ start, end });
      return;
    }
  }

  res.writeHead(200, {
    'Content-Type': contentType,
    'Accept-Ranges': 'bytes',
    'Content-Length': String(stat.size),
    'Cache-Control': ext === '.html' ? 'no-cache' : 'public, max-age=3600',
  });
  if (req.method === 'HEAD') {
    res.end();
    return;
  }
  pipeStream(undefined);
}

const server = http.createServer(async (req, res) => {
  try {
    const url = req.url || '/';
    if (req.method === 'OPTIONS') {
      setCors(res);
      res.writeHead(204);
      res.end();
      return;
    }
    if (url.startsWith('/api/health')) {
      setCors(res);
      const cacheEntries = fs.existsSync(CACHE_DIR)
        ? fs.readdirSync(CACHE_DIR).filter((f) => f.endsWith('.json')).length
        : 0;
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          ok: true,
          service: 'mach9-image-to-world-5b',
          host: 'Railway (CPU container + SHA-256 cache)',
          upstreamGpuSpace: HF_SPACE_URL,
          browserFallbackModel: 'onnx-community/depth-anything-v2-small (Apache-2.0, WebGPU)',
          upstreamLicense: 'MoGe-2 (MIT)',
          cacheEntries,
        }),
      );
      return;
    }
    if (url.startsWith('/api/depth') && req.method === 'POST') {
      await handleDepthApi(req, res);
      return;
    }
    await serveStatic(req, res, url);
  } catch (err) {
    console.error('[Server Error]', err);
    if (!res.headersSent) {
      res.writeHead(500, { 'Content-Type': 'application/json' });
    }
    res.end(JSON.stringify({ error: 'Internal server error' }));
  }
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`[Surveyor 5.0B Server] listening on http://0.0.0.0:${PORT} (dist=${DIST_DIR}, hf=${HF_SPACE_URL})`);
});
