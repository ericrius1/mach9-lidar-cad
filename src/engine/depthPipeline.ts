import { buildImageWorldPayload, type ImageWorldGpuPayload } from './imageWorld';

export type DepthBackendChoice = 'auto' | 'browser-webgpu' | 'cloud-moge2';

export interface DepthProgressEvent {
  phase: 'loading-model' | 'inferring' | 'building-octree';
  progress: number; // 0..1
  label: string;
}

// Optional external Railway Depth API URL (when static site on ericlevin.dev wants to call Railway API)
const CONFIGURED_API_BASE = (import.meta.env?.VITE_DEPTH_API_URL as string | undefined) ?? '';

type DepthPipelineFn = (
  input: string | HTMLCanvasElement,
) => Promise<{
  depth: { width: number; height: number; data: Uint8Array | Uint8ClampedArray; channels: number };
  predicted_depth?: { data: Float32Array; dims: number[] };
}>;

let cachedWebGpuDepthPipe: Promise<DepthPipelineFn> | null = null;
let cachedWebGpuDevice = 'webgpu';

async function getBrowserDepthPipeline(
  onProgress?: (ev: DepthProgressEvent) => void,
): Promise<DepthPipelineFn> {
  if (cachedWebGpuDepthPipe) return cachedWebGpuDepthPipe;
  cachedWebGpuDepthPipe = (async () => {
    onProgress?.({
      phase: 'loading-model',
      progress: 0.08,
      label: 'Loading Transformers.js + Depth Anything V2 Small (Apache-2.0)...',
    });
    // Load official @huggingface/transformers v3 ESM from jsDelivr on demand (avoids bundling 26 MB ort-wasm into static deploy!)
    const hfUrl = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.5.1';
    const { pipeline, env } = (await import(/* @vite-ignore */ hfUrl)) as {
      pipeline: (task: string, model: string, opts?: Record<string, unknown>) => Promise<unknown>;
      env: { allowLocalModels: boolean };
    };
    env.allowLocalModels = false;
    const progress_callback = (info: { status?: string; progress?: number; file?: string }) => {
      if (typeof info.progress === 'number') {
        const p = Math.max(0.08, Math.min(0.72, 0.08 + (info.progress / 100) * 0.64));
        onProgress?.({
          phase: 'loading-model',
          progress: p,
          label: `Downloading Depth Anything V2 Small (Apache-2.0) · ${Math.round(info.progress)}%`,
        });
      }
    };
    try {
      cachedWebGpuDevice = 'webgpu';
      const pipe = await pipeline('depth-estimation', 'onnx-community/depth-anything-v2-small', {
        device: 'webgpu',
        dtype: 'fp32',
        progress_callback,
      });
      return pipe as unknown as DepthPipelineFn;
    } catch {
      cachedWebGpuDevice = 'wasm';
      const pipe = await pipeline('depth-estimation', 'onnx-community/depth-anything-v2-small', {
        device: 'wasm',
        progress_callback,
      });
      return pipe as unknown as DepthPipelineFn;
    }
  })();

  try {
    return await cachedWebGpuDepthPipe;
  } catch (err) {
    cachedWebGpuDepthPipe = null;
    throw err;
  }
}

/** Decode any user File/Blob into a clean bounded RGBA canvas (max 1024px longest side). */
async function decodeImageFile(file: File | Blob, maxDim = 1024): Promise<{
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  dataUrl: string;
  strippedBlob: Blob;
}> {
  const bmp = await createImageBitmap(file);
  const scale = Math.min(1, maxDim / Math.max(bmp.width, bmp.height));
  const width = Math.max(64, Math.round(bmp.width * scale));
  const height = Math.max(64, Math.round(bmp.height * scale));
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;
  ctx.drawImage(bmp, 0, 0, width, height);
  bmp.close();
  const rgba = ctx.getImageData(0, 0, width, height).data;
  const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
  // EXIF/GPS-stripped JPEG blob for safe optional cloud upload (P1-6!)
  const strippedBlob = await new Promise<Blob>((resolve) =>
    canvas.toBlob((b) => resolve(b ?? file), 'image/jpeg', 0.90),
  );
  return { width, height, rgba, dataUrl, strippedBlob };
}

interface CloudDepthApiResponse {
  depthPngBase64: string;
  depthFormat?: 'packed16' | 'grayscale';
  width: number;
  height: number;
  fovYDeg?: number;
  model: string;
  cached?: boolean;
}

async function tryCloudDepthApi(
  strippedBlob: Blob,
  fileName: string,
  onProgress?: (ev: DepthProgressEvent) => void,
): Promise<{
  depthWidth: number;
  depthHeight: number;
  closeness: Float32Array;
  skyMask?: Uint8Array;
  fovYDeg?: number;
  modelLabel: string;
} | null> {
  // On static hosts without VITE_DEPTH_API_URL (e.g. ericlevin.dev/mach9/), skip /api/depth unless relative health check exists!
  const apiBase = CONFIGURED_API_BASE
    ? CONFIGURED_API_BASE.replace(/\/$/, '')
    : window.location.pathname.startsWith('/mach9')
      ? ''
      : window.location.origin;
  if (!apiBase) return null;
  const endpoint = `${apiBase}/api/depth`;
  onProgress?.({
    phase: 'inferring',
    progress: 0.25,
    label: 'Uploading EXIF-stripped image to Railway + Hugging Face MoGe-2 (MIT) depth API...',
  });
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 20_000);
  try {
    const fd = new FormData();
    fd.append('image', strippedBlob, fileName.replace(/\.[^.]+$/, '.jpg'));
    const resp = await fetch(endpoint, { method: 'POST', body: fd, signal: ctrl.signal });
    if (!resp.ok) return null;
    const ct = resp.headers.get('content-type') || '';
    if (!ct.includes('application/json')) return null;
    const data = (await resp.json()) as CloudDepthApiResponse;
    if (!data.depthPngBase64) return null;

    const binStr = atob(data.depthPngBase64);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
    const bmp = await createImageBitmap(new Blob([bytes], { type: 'image/png' }), {
      colorSpaceConversion: 'none',
      premultiplyAlpha: 'none',
    });
    const dw = bmp.width;
    const dh = bmp.height;
    const c = document.createElement('canvas');
    c.width = dw;
    c.height = dh;
    const ctx = c.getContext('2d')!;
    ctx.drawImage(bmp, 0, 0);
    bmp.close();
    const dRgba = ctx.getImageData(0, 0, dw, dh).data;
    const closeness = new Float32Array(dw * dh);
    let skyMask: Uint8Array | undefined;
    if (data.depthFormat === 'packed16') {
      skyMask = new Uint8Array(dw * dh);
      for (let i = 0; i < dw * dh; i++) {
        closeness[i] = ((dRgba[i * 4] << 8) | dRgba[i * 4 + 1]) / 65535.0;
        skyMask[i] = dRgba[i * 4 + 2];
      }
    } else {
      // Standard grayscale / luminance depth map from HF Space
      const lum = new Float32Array(dw * dh);
      for (let i = 0; i < dw * dh; i++) {
        lum[i] = (0.299 * dRgba[i * 4] + 0.587 * dRgba[i * 4 + 1] + 0.114 * dRgba[i * 4 + 2]) / 255.0;
      }
      closeness.set(normalizeDepthOutput(lum, dw, dh, 1));
    }
    return {
      depthWidth: dw,
      depthHeight: dh,
      closeness,
      skyMask,
      fovYDeg: data.fovYDeg,
      modelLabel: `${data.model}${data.cached ? ' (Cached)' : ''}`,
    };
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/** Robustly normalize raw float depth tensor or uint8 disparity image into [0..1] closeness. */
function normalizeDepthOutput(
  pred: Float32Array | Uint8Array | Uint8ClampedArray,
  w: number,
  h: number,
  channels = 1,
): Float32Array {
  const n = w * h;
  const raw = new Float32Array(n);
  // Sample percentile range [0.5% .. 99.5%] to prevent single outlier pixels from compressing relief
  const sampleStep = Math.max(1, Math.floor(n / 8192));
  const samples: number[] = [];
  for (let i = 0; i < n; i++) {
    const v = Number(pred[i * channels]);
    raw[i] = v;
    if (i % sampleStep === 0 && Number.isFinite(v)) samples.push(v);
  }
  samples.sort((a, b) => a - b);
  const lo = samples[Math.floor(samples.length * 0.005)] ?? 0;
  const hi = samples[Math.floor(samples.length * 0.995)] ?? 1;
  const inv = 1 / Math.max(1e-5, hi - lo);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = Math.max(0, Math.min(1, (raw[i] - lo) * inv));
  }
  return out;
}

/**
 * Full Image-to-World 5.0B Pipeline:
 * Takes ANY uploaded user image (`File`), runs either:
 *   - Cloud Railway + Hugging Face MoGe-2 (MIT) API (if configured/selected)
 *   - In-Browser WebGPU Depth Anything V2 Small (Apache-2.0 via `@huggingface/transformers`)
 * then synthesizes the LDI disocclusion layer, 5-color 360° surround palette, walkable heightfield,
 * and 610,351-node (5.00 Billion Canonical Point) Virtual Octree!
 */
export async function generateImageWorldFromFile(
  file: File,
  backend: DepthBackendChoice = 'auto',
  onProgress?: (ev: DepthProgressEvent) => void,
): Promise<ImageWorldGpuPayload> {
  const decoded = await decodeImageFile(file, 1024);
  const cleanTitle = file.name.replace(/\.[^.]+$/, '').slice(0, 36) || 'Uploaded Photo World';

  let depthWidth = 0;
  let depthHeight = 0;
  let closeness: Float32Array | null = null;
  let skyMask: Uint8Array | undefined;
  let fovYDeg = 54;
  let modelLabel = '';

  // 1. Optional Cloud Depth Path (Railway API + Hugging Face MoGe-2 MIT) using EXIF-stripped 1024px JPEG
  if (backend === 'cloud-moge2' || (backend === 'auto' && CONFIGURED_API_BASE)) {
    const cloud = await tryCloudDepthApi(decoded.strippedBlob, file.name, onProgress);
    if (cloud) {
      depthWidth = cloud.depthWidth;
      depthHeight = cloud.depthHeight;
      closeness = cloud.closeness;
      skyMask = cloud.skyMask;
      if (cloud.fovYDeg && cloud.fovYDeg > 25 && cloud.fovYDeg < 110) fovYDeg = cloud.fovYDeg;
      modelLabel = cloud.modelLabel;
    }
  }

  // 2. Instant Free In-Browser WebGPU Path (Depth Anything V2 Small, Apache-2.0)
  if (!closeness) {
    const pipe = await getBrowserDepthPipeline(onProgress);
    onProgress?.({
      phase: 'inferring',
      progress: 0.78,
      label: `Running Depth Anything V2 Small on Browser ${cachedWebGpuDevice.toUpperCase()}...`,
    });
    const out = await pipe(decoded.dataUrl);
    if (out.predicted_depth && out.predicted_depth.dims.length >= 2) {
      const dims = out.predicted_depth.dims;
      depthHeight = dims[dims.length - 2];
      depthWidth = dims[dims.length - 1];
      closeness = normalizeDepthOutput(out.predicted_depth.data, depthWidth, depthHeight, 1);
    } else {
      depthWidth = out.depth.width;
      depthHeight = out.depth.height;
      closeness = normalizeDepthOutput(out.depth.data, depthWidth, depthHeight, out.depth.channels || 1);
    }
    modelLabel = `Depth Anything V2 Small (Apache-2.0 · Browser ${cachedWebGpuDevice.toUpperCase()})`;
  }

  onProgress?.({
    phase: 'building-octree',
    progress: 0.92,
    label: 'Synthesizing LDI disocclusion, 360° surround & 5.00B HLOD octree...',
  });

  return buildImageWorldPayload({
    id: `upload-${Date.now()}`,
    title: cleanTitle,
    modelLabel,
    colorWidth: decoded.width,
    colorHeight: decoded.height,
    colorRgba: decoded.rgba,
    depthWidth,
    depthHeight,
    closeness,
    skyMask,
    fovYDeg,
    nearM: 1.5,
    farM: 105,
    eyeHeightM: 1.68,
    spawnPitchDeg: -1,
  });
}
