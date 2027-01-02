/**
 * Fast, zero-dependency browser-side color-anomaly pre-triage for aerial SAR video frames.
 *
 * Downscales each incoming frame onto a reusable 320x180 offscreen canvas, converts RGB -> HSV
 * with fast chroma/value rejection, clusters high-vis non-natural backcountry hues via an
 * 8px grid-cell 8-connected BFS flood fill, ranks blobs by colorContrastScore * sqrt(pixelArea),
 * and extracts 160x160 padded JPEG crops straight from the full-resolution source canvas.
 *
 * Target runtime: < 4ms/frame in modern desktop/mobile browsers with zero per-frame typed-array allocations.
 */

export interface DetectedFrameBlob {
  /** Normalized horizontal center coordinate in [0, 1] (0 = left edge, 1 = right edge) */
  imageX: number;
  /** Normalized vertical center coordinate in [0, 1] (0 = top edge, 1 = bottom edge) */
  imageY: number;
  /** Normalized bounding-box width in (0, 1] */
  widthNorm: number;
  /** Normalized bounding-box height in (0, 1] */
  heightNorm: number;
  /** Combined vividness + local background chromatic contrast score in [0, 1] */
  colorContrastScore: number;
  /** Anomaly pixel count on the 320x180 analysis grid */
  pixelArea: number;
  /** Human-readable backcountry triage hint describing the detected color signature */
  labelHint: string;
  /** 160x160 high-resolution padded JPEG crop (quality 0.85) from sourceCanvas */
  cropDataUrl: string;
}

export interface ColorAnomalyScanOptions {
  /** Override minimum HSV saturation in [0, 1] (defaults: 0.56 warm high-vis, 0.62 unnatural blue/cyan) */
  minSaturation?: number;
  /** Minimum cluster pixel area on the 320x180 analysis canvas (default: 6) */
  minAreaPx?: number;
  /** Maximum top-ranked anomaly blobs to return (default: 3) */
  maxBlobs?: number;
}

const ANALYSIS_WIDTH = 320;
const ANALYSIS_HEIGHT = 180;
const ANALYSIS_TOTAL_PX = ANALYSIS_WIDTH * ANALYSIS_HEIGHT;
const MAX_WASH_AREA_PX = Math.floor(ANALYSIS_TOTAL_PX * 0.18);

const CELL_SIZE = 8;
const GRID_COLS = Math.ceil(ANALYSIS_WIDTH / CELL_SIZE); // 40
const GRID_ROWS = Math.ceil(ANALYSIS_HEIGHT / CELL_SIZE); // 23
const GRID_CELLS = GRID_COLS * GRID_ROWS; // 920

const CROP_SIZE = 160;
const CROP_JPEG_QUALITY = 0.85;

const DEFAULT_WARM_MIN_SAT = 0.56;
const DEFAULT_WARM_MIN_VAL = 0.38;
const DEFAULT_COOL_MIN_SAT = 0.62;
const DEFAULT_COOL_MIN_VAL = 0.42;

// Reusable offscreen canvases (lazy-initialized in browser environments)
let analysisCanvas: HTMLCanvasElement | null = null;
let analysisCtx: CanvasRenderingContext2D | null = null;
let cropCanvas: HTMLCanvasElement | null = null;
let cropCtx: CanvasRenderingContext2D | null = null;

// Pre-allocated typed buffers to eliminate per-frame GC churn
const anomalyMask = new Uint8Array(ANALYSIS_TOTAL_PX);
const cellCount = new Uint16Array(GRID_CELLS);
const cellMinX = new Uint16Array(GRID_CELLS);
const cellMaxX = new Uint16Array(GRID_CELLS);
const cellMinY = new Uint16Array(GRID_CELLS);
const cellMaxY = new Uint16Array(GRID_CELLS);
const cellSumS = new Float32Array(GRID_CELLS);
const cellSumV = new Float32Array(GRID_CELLS);
const cellSumR = new Float32Array(GRID_CELLS);
const cellSumG = new Float32Array(GRID_CELLS);
const cellSumB = new Float32Array(GRID_CELLS);
const cellWarmRedOrange = new Uint16Array(GRID_CELLS);
const cellWarmYellow = new Uint16Array(GRID_CELLS);
const cellCoolBlueCyan = new Uint16Array(GRID_CELLS);
const cellVisited = new Uint8Array(GRID_CELLS);
const bfsQueue = new Int16Array(GRID_CELLS);

interface RawBlobCandidate {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  pixelArea: number;
  colorContrastScore: number;
  rankScore: number;
  labelHint: string;
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  if (value <= 0) return 0;
  if (value >= 1) return 1;
  return value;
}

function getAnalysisContext(): CanvasRenderingContext2D | null {
  if (analysisCtx) return analysisCtx;
  if (typeof document === "undefined") return null;
  analysisCanvas = document.createElement("canvas");
  analysisCanvas.width = ANALYSIS_WIDTH;
  analysisCanvas.height = ANALYSIS_HEIGHT;
  analysisCtx = analysisCanvas.getContext("2d", { willReadFrequently: true });
  return analysisCtx;
}

function getCropContext(): { canvas: HTMLCanvasElement; ctx: CanvasRenderingContext2D } | null {
  if (cropCanvas && cropCtx) return { canvas: cropCanvas, ctx: cropCtx };
  if (typeof document === "undefined") return null;
  cropCanvas = document.createElement("canvas");
  cropCanvas.width = CROP_SIZE;
  cropCanvas.height = CROP_SIZE;
  cropCtx = cropCanvas.getContext("2d");
  if (!cropCtx) return null;
  return { canvas: cropCanvas, ctx: cropCtx };
}

/**
 * Samples a thin ring of non-anomaly pixels immediately around the bounding box on the
 * 320x180 ImageData to quantify chromatic contrast against local terrain/foliage.
 */
function computeLocalBgContrast(
  pixels: Uint8ClampedArray,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  meanR: number,
  meanG: number,
  meanB: number
): number | null {
  const pad = 6;
  const rx0 = Math.max(0, minX - pad);
  const rx1 = Math.min(ANALYSIS_WIDTH - 1, maxX + pad);
  const ry0 = Math.max(0, minY - pad);
  const ry1 = Math.min(ANALYSIS_HEIGHT - 1, maxY + pad);

  let bgR = 0;
  let bgG = 0;
  let bgB = 0;
  let bgCount = 0;

  // Sample top/bottom strips and left/right strips in 2px strides for speed
  for (let y = ry0; y <= ry1; y += 2) {
    const insideY = y >= minY && y <= maxY;
    const rowBase = y * ANALYSIS_WIDTH;
    for (let x = rx0; x <= rx1; x += 2) {
      if (insideY && x >= minX && x <= maxX) {
        x = maxX;
        continue;
      }
      const pIdx = rowBase + x;
      if ((anomalyMask[pIdx] ?? 0) !== 0) continue;
      const off = pIdx * 4;
      bgR += pixels[off] ?? 0;
      bgG += pixels[off + 1] ?? 0;
      bgB += pixels[off + 2] ?? 0;
      bgCount += 1;
    }
  }

  if (bgCount === 0) return null;

  const inv = 1 / bgCount;
  const dR = meanR - bgR * inv;
  const dG = meanG - bgG * inv;
  const dB = meanB - bgB * inv;
  const rgbDist = Math.sqrt(dR * dR + dG * dG + dB * dB);
  return clamp01(rgbDist / 255);
}

/**
 * Extracts a clean 160x160 padded square JPEG patch (quality 0.85) directly from sourceCanvas
 * centered on the detected anomaly bounding box.
 */
function extractPaddedCropDataUrl(
  sourceCanvas: HTMLCanvasElement,
  imageX: number,
  imageY: number,
  widthNorm: number,
  heightNorm: number
): string {
  const cropTarget = getCropContext();
  if (!cropTarget) return "";

  const srcW = sourceCanvas.width;
  const srcH = sourceCanvas.height;
  if (srcW <= 0 || srcH <= 0) return "";

  const boxCenterX = imageX * srcW;
  const boxCenterY = imageY * srcH;
  const boxW = widthNorm * srcW;
  const boxH = heightNorm * srcH;

  const minSideDim = Math.min(srcW, srcH);
  const minContextSide = Math.min(minSideDim, Math.max(64, Math.round(minSideDim * 0.14)));
  const paddedSide = Math.max(boxW, boxH) * 2.2;
  const cropSide = Math.max(1, Math.min(minSideDim, Math.max(minContextSide, paddedSide)));

  const cropX = Math.max(0, Math.min(srcW - cropSide, boxCenterX - cropSide * 0.5));
  const cropY = Math.max(0, Math.min(srcH - cropSide, boxCenterY - cropSide * 0.5));

  const { canvas, ctx } = cropTarget;
  ctx.clearRect(0, 0, CROP_SIZE, CROP_SIZE);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(sourceCanvas, cropX, cropY, cropSide, cropSide, 0, 0, CROP_SIZE, CROP_SIZE);

  try {
    return canvas.toDataURL("image/jpeg", CROP_JPEG_QUALITY);
  } catch {
    return "";
  }
}

/**
 * Scans a video/drone HTMLCanvasElement for high-contrast non-natural backcountry color anomalies
 * (warm high-vis red/vermilion/orange/yellow gear or bright unnatural cyan/royal-blue gear),
 * rejecting foliage, brown soil, dark shadows, grey granite, tiny speckles, and full-frame washes.
 */
export function scanCanvasForColorAnomalies(
  sourceCanvas: HTMLCanvasElement,
  options?: ColorAnomalyScanOptions
): DetectedFrameBlob[] {
  if (!sourceCanvas || sourceCanvas.width <= 0 || sourceCanvas.height <= 0) {
    return [];
  }

  const maxBlobs = Math.max(0, Math.floor(options?.maxBlobs ?? 3));
  if (maxBlobs === 0) {
    return [];
  }

  const ctx = getAnalysisContext();
  if (!ctx) {
    return [];
  }

  const minAreaPx = Math.max(1, Math.floor(options?.minAreaPx ?? 6));
  const hasSatOverride =
    typeof options?.minSaturation === "number" && Number.isFinite(options.minSaturation);
  const warmMinSat = hasSatOverride ? clamp01(options.minSaturation!) : DEFAULT_WARM_MIN_SAT;
  const coolMinSat = hasSatOverride ? warmMinSat : DEFAULT_COOL_MIN_SAT;
  const minAnySat = Math.min(warmMinSat, coolMinSat);

  // Downscale source frame to reusable 320x180 analysis buffer
  ctx.drawImage(sourceCanvas, 0, 0, ANALYSIS_WIDTH, ANALYSIS_HEIGHT);

  let pixels: Uint8ClampedArray;
  try {
    pixels = ctx.getImageData(0, 0, ANALYSIS_WIDTH, ANALYSIS_HEIGHT).data;
  } catch {
    return [];
  }

  // Reset reusable typed arrays
  anomalyMask.fill(0);
  cellCount.fill(0);
  cellMinX.fill(ANALYSIS_WIDTH);
  cellMaxX.fill(0);
  cellMinY.fill(ANALYSIS_HEIGHT);
  cellMaxY.fill(0);
  cellSumS.fill(0);
  cellSumV.fill(0);
  cellSumR.fill(0);
  cellSumG.fill(0);
  cellSumB.fill(0);
  cellWarmRedOrange.fill(0);
  cellWarmYellow.fill(0);
  cellCoolBlueCyan.fill(0);
  cellVisited.fill(0);

  // Pass 1: RGB -> HSV scan with fast value/chroma rejection into 8px grid buckets
  let totalMatchedPixels = 0;
  for (let y = 0; y < ANALYSIS_HEIGHT; y++) {
    const rowBase = y * ANALYSIS_WIDTH;
    const cellRowBase = (y >> 3) * GRID_COLS;

    for (let x = 0; x < ANALYSIS_WIDTH; x++) {
      const pIdx = rowBase + x;
      const off = pIdx * 4;
      const a = pixels[off + 3] ?? 255;
      if (a < 16) continue;

      const r = pixels[off] ?? 0;
      const g = pixels[off + 1] ?? 0;
      const b = pixels[off + 2] ?? 0;

      const max = r > g ? (r > b ? r : b) : g > b ? g : b;
      // Fast reject dark shadows (V < 0.38 <=> max < 97 for 8-bit channels)
      if (max < 97) continue;

      const min = r < g ? (r < b ? r : b) : g < b ? g : b;
      const delta = max - min;
      if (delta === 0) continue;

      const s = delta / max;
      if (s < minAnySat) continue;

      const v = max / 255;

      // Exact HSV hue in [0, 360)
      let h: number;
      if (max === r) {
        h = 60 * (((g - b) / delta) % 6);
        if (h < 0) h += 360;
      } else if (max === g) {
        h = 60 * ((b - r) / delta + 2);
      } else {
        h = 60 * ((r - g) / delta + 4);
      }

      // Classify against non-natural backcountry SAR color signatures:
      // 1 = warm high-vis red/vermilion/orange, 2 = warm high-vis yellow, 3 = bright unnatural cyan/royal-blue
      let cls = 0;
      if ((h <= 58 || h >= 338) && s >= warmMinSat && v >= DEFAULT_WARM_MIN_VAL) {
        cls = h > 36 && h <= 58 ? 2 : 1;
      } else if (h >= 195 && h <= 245 && s >= coolMinSat && v >= DEFAULT_COOL_MIN_VAL) {
        cls = 3;
      } else {
        continue;
      }

      anomalyMask[pIdx] = cls;
      totalMatchedPixels += 1;

      const ci = cellRowBase + (x >> 3);
      cellCount[ci] = (cellCount[ci] ?? 0) + 1;
      if (x < (cellMinX[ci] ?? ANALYSIS_WIDTH)) cellMinX[ci] = x;
      if (x > (cellMaxX[ci] ?? 0)) cellMaxX[ci] = x;
      if (y < (cellMinY[ci] ?? ANALYSIS_HEIGHT)) cellMinY[ci] = y;
      if (y > (cellMaxY[ci] ?? 0)) cellMaxY[ci] = y;
      cellSumS[ci] = (cellSumS[ci] ?? 0) + s;
      cellSumV[ci] = (cellSumV[ci] ?? 0) + v;
      cellSumR[ci] = (cellSumR[ci] ?? 0) + r;
      cellSumG[ci] = (cellSumG[ci] ?? 0) + g;
      cellSumB[ci] = (cellSumB[ci] ?? 0) + b;

      if (cls === 1) {
        cellWarmRedOrange[ci] = (cellWarmRedOrange[ci] ?? 0) + 1;
      } else if (cls === 2) {
        cellWarmYellow[ci] = (cellWarmYellow[ci] ?? 0) + 1;
      } else {
        cellCoolBlueCyan[ci] = (cellCoolBlueCyan[ci] ?? 0) + 1;
      }
    }
  }

  if (totalMatchedPixels < minAreaPx) {
    return [];
  }

  // Pass 2: 8-connected BFS across occupied 8px cells to merge adjacent anomaly pixels
  const candidates: RawBlobCandidate[] = [];

  for (let startCell = 0; startCell < GRID_CELLS; startCell++) {
    if ((cellCount[startCell] ?? 0) === 0 || (cellVisited[startCell] ?? 0) !== 0) {
      continue;
    }

    let head = 0;
    let tail = 0;
    bfsQueue[tail++] = startCell;
    cellVisited[startCell] = 1;

    let pixelArea = 0;
    let minX = ANALYSIS_WIDTH;
    let maxX = 0;
    let minY = ANALYSIS_HEIGHT;
    let maxY = 0;
    let sumS = 0;
    let sumV = 0;
    let sumR = 0;
    let sumG = 0;
    let sumB = 0;
    let warmRedOrangePx = 0;
    let warmYellowPx = 0;
    let coolBlueCyanPx = 0;

    while (head < tail) {
      const ci = bfsQueue[head++]!;
      pixelArea += cellCount[ci] ?? 0;

      const cMinX = cellMinX[ci] ?? ANALYSIS_WIDTH;
      const cMaxX = cellMaxX[ci] ?? 0;
      const cMinY = cellMinY[ci] ?? ANALYSIS_HEIGHT;
      const cMaxY = cellMaxY[ci] ?? 0;
      if (cMinX < minX) minX = cMinX;
      if (cMaxX > maxX) maxX = cMaxX;
      if (cMinY < minY) minY = cMinY;
      if (cMaxY > maxY) maxY = cMaxY;

      sumS += cellSumS[ci] ?? 0;
      sumV += cellSumV[ci] ?? 0;
      sumR += cellSumR[ci] ?? 0;
      sumG += cellSumG[ci] ?? 0;
      sumB += cellSumB[ci] ?? 0;
      warmRedOrangePx += cellWarmRedOrange[ci] ?? 0;
      warmYellowPx += cellWarmYellow[ci] ?? 0;
      coolBlueCyanPx += cellCoolBlueCyan[ci] ?? 0;

      const gx = ci % GRID_COLS;
      const gy = (ci - gx) / GRID_COLS;

      for (let dy = -1; dy <= 1; dy++) {
        const ny = gy + dy;
        if (ny < 0 || ny >= GRID_ROWS) continue;
        const nRowBase = ny * GRID_COLS;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = gx + dx;
          if (nx < 0 || nx >= GRID_COLS) continue;
          const ni = nRowBase + nx;
          if ((cellCount[ni] ?? 0) > 0 && (cellVisited[ni] ?? 0) === 0) {
            cellVisited[ni] = 1;
            bfsQueue[tail++] = ni;
          }
        }
      }
    }

    // Filter out tiny speckles and huge full-frame lighting/sky washes (> 18% of frame)
    if (pixelArea < minAreaPx || pixelArea > MAX_WASH_AREA_PX) {
      continue;
    }

    const invArea = 1 / pixelArea;
    const meanS = sumS * invArea;
    const meanV = sumV * invArea;
    const meanR = sumR * invArea;
    const meanG = sumG * invArea;
    const meanB = sumB * invArea;

    const vividness = clamp01(0.65 * meanS + 0.35 * meanV);
    const localBgContrast = computeLocalBgContrast(
      pixels,
      minX,
      maxX,
      minY,
      maxY,
      meanR,
      meanG,
      meanB
    );
    const colorContrastScore =
      localBgContrast !== null
        ? clamp01(0.6 * vividness + 0.4 * localBgContrast)
        : vividness;

    let labelHint: string;
    if (coolBlueCyanPx >= warmRedOrangePx && coolBlueCyanPx >= warmYellowPx) {
      labelHint = "Unnatural blue/cyan gear cluster";
    } else if (warmYellowPx > warmRedOrangePx) {
      labelHint = "High-vis yellow cluster";
    } else {
      labelHint = "High-vis warm red/orange cluster";
    }

    candidates.push({
      minX,
      maxX,
      minY,
      maxY,
      pixelArea,
      colorContrastScore,
      rankScore: colorContrastScore * Math.sqrt(pixelArea),
      labelHint,
    });
  }

  if (candidates.length === 0) {
    return [];
  }

  candidates.sort((a, b) => b.rankScore - a.rankScore);
  const topCandidates = candidates.slice(0, maxBlobs);

  // Pass 3: Extract 160x160 padded JPEG crops from full-res sourceCanvas ONLY for top survivors
  return topCandidates.map((blob) => {
    const rawImageX = clamp01((blob.minX + blob.maxX + 1) * 0.5 / ANALYSIS_WIDTH);
    const rawImageY = clamp01((blob.minY + blob.maxY + 1) * 0.5 / ANALYSIS_HEIGHT);
    const rawWidthNorm = clamp01((blob.maxX - blob.minX + 1) / ANALYSIS_WIDTH);
    const rawHeightNorm = clamp01((blob.maxY - blob.minY + 1) / ANALYSIS_HEIGHT);

    const cropDataUrl = extractPaddedCropDataUrl(
      sourceCanvas,
      rawImageX,
      rawImageY,
      rawWidthNorm,
      rawHeightNorm
    );

    return {
      imageX: Math.round(rawImageX * 10000) / 10000,
      imageY: Math.round(rawImageY * 10000) / 10000,
      widthNorm: Math.round(rawWidthNorm * 10000) / 10000,
      heightNorm: Math.round(rawHeightNorm * 10000) / 10000,
      colorContrastScore: Math.round(blob.colorContrastScore * 1000) / 1000,
      pixelArea: blob.pixelArea,
      labelHint: blob.labelHint,
      cropDataUrl,
    };
  });
}
