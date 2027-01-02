import { PNG } from "pngjs";
import type {
  GeoCoord,
  LocalPointMeters,
  TerrainGrid,
  TerrainRaycastResult,
} from "../types.js";

const METERS_PER_DEG_LAT = 110574;
const EARTH_RADIUS_METERS = 6371008.8;
const TERRARIUM_BASE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium";

/**
 * Official AWS Mapzen Terrarium RGB elevation decoding formula:
 *   height (m) = (R * 256 + G + B / 256) - 32768
 */
export function decodeTerrariumPixelMeters(r: number, g: number, b: number): number {
  return r * 256 + g + b / 256 - 32768;
}

/**
 * Inverse Terrarium encoding (exact up to 1/256 m ~ 3.9 mm) for testing & roundtrip checks.
 */
export function encodeTerrariumPixelMeters(elevMeters: number): [number, number, number] {
  const shifted = Math.max(0, Math.min(65535.996, elevMeters + 32768));
  const r = Math.floor(shifted / 256);
  const rem = shifted - r * 256;
  const g = Math.floor(rem);
  const b = Math.min(255, Math.round((rem - g) * 256));
  return [r, g, b];
}

export function latLonToLocalMeters(origin: GeoCoord, point: GeoCoord): LocalPointMeters {
  const cosLat = Math.cos((origin.latDeg * Math.PI) / 180);
  const metersPerDegLon = 111320 * cosLat;
  return {
    eastMeters: (point.lonDeg - origin.lonDeg) * metersPerDegLon,
    northMeters: (point.latDeg - origin.latDeg) * METERS_PER_DEG_LAT,
  };
}

export function localMetersToLatLon(origin: GeoCoord, local: LocalPointMeters): GeoCoord {
  const cosLat = Math.cos((origin.latDeg * Math.PI) / 180);
  const metersPerDegLon = 111320 * cosLat;
  return {
    latDeg: origin.latDeg + local.northMeters / METERS_PER_DEG_LAT,
    lonDeg: origin.lonDeg + local.eastMeters / metersPerDegLon,
  };
}

export function latLonToTileFloat(
  latDeg: number,
  lonDeg: number,
  zoom: number
): { tileXFloat: number; tileYFloat: number } {
  const n = 2 ** zoom;
  const latRad = (latDeg * Math.PI) / 180;
  const tileXFloat = ((lonDeg + 180) / 360) * n;
  const tileYFloat =
    ((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n;
  return { tileXFloat, tileYFloat };
}

/**
 * Waldo Tobler (1993) Hiking Function:
 *   v(km/h) = 6 * exp(-3.5 * |tan(theta) + 0.05|)
 * Returns speed in meters per second. Peaks around -5% gentle downhill (~1.40 m/s).
 */
export function toblerSpeedMps(signedSlopeTan: number): number {
  const kmh = 6 * Math.exp(-3.5 * Math.abs(signedSlopeTan + 0.05));
  return kmh / 3.6;
}

/**
 * Bilinear interpolation of elevation in meters at any local (eastMeters, northMeters) coordinate.
 */
export function sampleElevationMeters(grid: TerrainGrid, eastMeters: number, northMeters: number): number {
  const fx = (eastMeters - grid.minEastMeters) / grid.cellSizeMeters;
  const fy = (northMeters - grid.minNorthMeters) / grid.cellSizeMeters;

  const c0 = Math.max(0, Math.min(grid.cols - 1, Math.floor(fx)));
  const r0 = Math.max(0, Math.min(grid.rows - 1, Math.floor(fy)));
  const c1 = Math.min(grid.cols - 1, c0 + 1);
  const r1 = Math.min(grid.rows - 1, r0 + 1);

  const tx = Math.max(0, Math.min(1, fx - c0));
  const ty = Math.max(0, Math.min(1, fy - r0));

  const z00 = grid.elevMeters[r0 * grid.cols + c0] ?? 0;
  const z10 = grid.elevMeters[r0 * grid.cols + c1] ?? z00;
  const z01 = grid.elevMeters[r1 * grid.cols + c0] ?? z00;
  const z11 = grid.elevMeters[r1 * grid.cols + c1] ?? z00;

  const z0 = z00 + (z10 - z00) * tx;
  const z1 = z01 + (z11 - z01) * tx;
  return z0 + (z1 - z0) * ty;
}

export function pointToCellIndex(
  grid: TerrainGrid,
  eastMeters: number,
  northMeters: number
): { col: number; row: number; index: number; inBounds: boolean } {
  const col = Math.floor((eastMeters - grid.minEastMeters) / grid.cellSizeMeters);
  const row = Math.floor((northMeters - grid.minNorthMeters) / grid.cellSizeMeters);
  const inBounds = col >= 0 && col < grid.cols && row >= 0 && row < grid.rows;
  const clampedCol = Math.max(0, Math.min(grid.cols - 1, col));
  const clampedRow = Math.max(0, Math.min(grid.rows - 1, row));
  return {
    col: clampedCol,
    row: clampedRow,
    index: clampedRow * grid.cols + clampedCol,
    inBounds,
  };
}

export function cellIndexToLocalCenter(grid: TerrainGrid, index: number): LocalPointMeters {
  const row = Math.floor(index / grid.cols);
  const col = index % grid.cols;
  return {
    eastMeters: grid.minEastMeters + (col + 0.5) * grid.cellSizeMeters,
    northMeters: grid.minNorthMeters + (row + 0.5) * grid.cellSizeMeters,
  };
}

/**
 * Populates slopeTan, downhillEast, downhillNorth, and approximate drainage creekNoiseFactor
 * directly from elevation gradients.
 */
export function computeTerrainDerivatives(grid: TerrainGrid): void {
  const { cols, rows, cellSizeMeters, elevMeters } = grid;
  const flowAccum = new Float32Array(cols * rows);
  flowAccum.fill(1);

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      const zL = elevMeters[r * cols + Math.max(0, c - 1)] ?? 0;
      const zR = elevMeters[r * cols + Math.min(cols - 1, c + 1)] ?? 0;
      const zS = elevMeters[Math.max(0, r - 1) * cols + c] ?? 0;
      const zN = elevMeters[Math.min(rows - 1, r + 1) * cols + c] ?? 0;

      const dx = (zR - zL) / ((c === 0 || c === cols - 1 ? 1 : 2) * cellSizeMeters);
      const dy = (zN - zS) / ((r === 0 || r === rows - 1 ? 1 : 2) * cellSizeMeters);
      const mag = Math.hypot(dx, dy);

      grid.slopeTan[idx] = mag;
      if (mag > 1e-6) {
        // Downhill points opposite the uphill gradient
        grid.downhillEast[idx] = -dx / mag;
        grid.downhillNorth[idx] = -dy / mag;
      } else {
        grid.downhillEast[idx] = 0;
        grid.downhillNorth[idx] = 0;
      }
    }
  }

  // Simple D8 steepest-descent flow accumulation from highest cells down to detect valleys/creeks
  const order = Array.from({ length: cols * rows }, (_, i) => i);
  order.sort((a, b) => (elevMeters[b] ?? 0) - (elevMeters[a] ?? 0));

  for (const idx of order) {
    const r = Math.floor(idx / cols);
    const c = idx % cols;
    const zHere = elevMeters[idx] ?? 0;
    let bestIdx = -1;
    let bestDrop = 0;

    for (let dr = -1; dr <= 1; dr++) {
      for (let dc = -1; dc <= 1; dc++) {
        if (dr === 0 && dc === 0) continue;
        const nr = r + dr;
        const nc = c + dc;
        if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) continue;
        const nIdx = nr * cols + nc;
        const dist = dr !== 0 && dc !== 0 ? Math.SQRT2 : 1;
        const drop = (zHere - (elevMeters[nIdx] ?? zHere)) / dist;
        if (drop > bestDrop) {
          bestDrop = drop;
          bestIdx = nIdx;
        }
      }
    }

    if (bestIdx >= 0) {
      flowAccum[bestIdx] = (flowAccum[bestIdx] ?? 1) + (flowAccum[idx] ?? 1);
    }
  }

  // Only populate default creekNoiseFactor where caller didn't already supply an OSM waterway mask
  const hasExplicitCreek = grid.creekNoiseFactor.some((v) => v > 0);
  if (!hasExplicitCreek) {
    const threshold = Math.max(25, Math.floor(Math.sqrt(cols * rows) * 0.6));
    for (let i = 0; i < cols * rows; i++) {
      const acc = flowAccum[i] ?? 1;
      if (acc >= threshold) {
        // Smooth saturation in [0.25, 1.0] for major drainages/creeks
        grid.creekNoiseFactor[i] = Math.min(1, 0.25 + 0.75 * Math.min(1, (acc - threshold) / (threshold * 4)));
      }
    }
  }

  // Derive realistic topographic canopy contrast when grid has a flat/unpopulated canopy array:
  // exposed upper ridges & steep rocky scree stay open (ideal for drone sweeps), while moist
  // sheltered valley hollows & riparian creek corridors hold denser woodland canopy (Foot/K9).
  let minCan = Infinity;
  let maxCan = -Infinity;
  for (let i = 0; i < grid.canopyDensity.length; i++) {
    const v = grid.canopyDensity[i] ?? 0;
    if (v < minCan) minCan = v;
    if (v > maxCan) maxCan = v;
  }
  if (maxCan - minCan < 0.02) {
    let minZ = Infinity;
    let maxZ = -Infinity;
    for (let i = 0; i < elevMeters.length; i++) {
      const z = elevMeters[i] ?? 0;
      if (z < minZ) minZ = z;
      if (z > maxZ) maxZ = z;
    }
    const zSpan = Math.max(1, maxZ - minZ);
    for (let i = 0; i < cols * rows; i++) {
      const relElev = ((elevMeters[i] ?? minZ) - minZ) / zSpan; // 0 = valley floor, 1 = exposed ridge peak
      const slope = grid.slopeTan[i] ?? 0;
      const creek = grid.creekNoiseFactor[i] ?? 0;
      const northFacing = Math.max(0, -(grid.downhillNorth[i] ?? 0)); // cooler moister north slopes hold trees
      const raw =
        0.58 -
        0.38 * relElev -
        0.22 * Math.min(1, slope / 0.75) +
        0.24 * creek +
        0.12 * northFacing;
      grid.canopyDensity[i] = Math.max(0.08, Math.min(0.88, raw));
    }
  }
}

/**
 * 3D DEM raycast for outdoor acoustic ridge diffraction (ISO 9613-2 / Maekawa) and RF line-of-sight.
 *
 * Acoustic diffraction formula:
 *   pathDetour delta = d1 + d2 - d_direct (meters)
 *   Fresnel number N = 2 * delta / lambda  (lambda = 0.343m for ~1000 Hz human voice)
 *   Maekawa loss = 10 * log10(3 + 20 * N) dB (capped at 24 dB for single outdoor barrier)
 */
export function raycastTerrainBarrier(
  grid: TerrainGrid,
  from: LocalPointMeters,
  to: LocalPointMeters,
  options?: {
    fromHeightAboveGroundMeters?: number;
    toHeightAboveGroundMeters?: number;
    wavelengthMeters?: number;
    stepMeters?: number;
  }
): TerrainRaycastResult {
  const h1 = options?.fromHeightAboveGroundMeters ?? 1.65; // standing human mouth/ear height
  const h2 = options?.toHeightAboveGroundMeters ?? 1.5;
  const wavelengthMeters = options?.wavelengthMeters ?? 0.343; // ~1 kHz human shout dominant band
  const dx = to.eastMeters - from.eastMeters;
  const dy = to.northMeters - from.northMeters;
  const horizDist = Math.hypot(dx, dy);

  if (horizDist < 1) {
    return {
      horizontalDistanceMeters: horizDist,
      isLineOfSightClear: true,
      maxObstructionMeters: 0,
      pathDetourMeters: 0,
      diffractionLossDb: 0,
    };
  }

  const zStart = sampleElevationMeters(grid, from.eastMeters, from.northMeters) + h1;
  const zEnd = sampleElevationMeters(grid, to.eastMeters, to.northMeters) + h2;
  const directDist3D = Math.hypot(horizDist, zEnd - zStart);

  const stepMeters = options?.stepMeters ?? Math.max(8, grid.cellSizeMeters * 0.5);
  const steps = Math.max(2, Math.ceil(horizDist / stepMeters));

  let maxObstructionMeters = 0;
  let maxDetourMeters = 0;

  for (let i = 1; i < steps; i++) {
    const t = i / steps;
    const x = from.eastMeters + dx * t;
    const y = from.northMeters + dy * t;
    const rayZ = zStart + (zEnd - zStart) * t;
    const terrainZ = sampleElevationMeters(grid, x, y);
    const obstruction = terrainZ - rayZ;

    if (obstruction > maxObstructionMeters) {
      maxObstructionMeters = obstruction;
      const d1 = Math.hypot(horizDist * t, terrainZ - zStart);
      const d2 = Math.hypot(horizDist * (1 - t), zEnd - terrainZ);
      const detour = Math.max(0, d1 + d2 - directDist3D);
      if (detour > maxDetourMeters) {
        maxDetourMeters = detour;
      }
    }
  }

  if (maxObstructionMeters <= 0.25) {
    return {
      horizontalDistanceMeters: horizDist,
      isLineOfSightClear: true,
      maxObstructionMeters: 0,
      pathDetourMeters: 0,
      diffractionLossDb: 0,
    };
  }

  const fresnelN = (2 * maxDetourMeters) / wavelengthMeters;
  // Smooth Maekawa single-edge diffraction (5 dB at grazing N=0, rising logarithmically, capped at 24 dB)
  const rawLossDb = 10 * Math.log10(3 + 20 * fresnelN);
  const diffractionLossDb = Math.max(0, Math.min(24, rawLossDb));

  return {
    horizontalDistanceMeters: horizDist,
    isLineOfSightClear: false,
    maxObstructionMeters,
    pathDetourMeters: maxDetourMeters,
    diffractionLossDb,
  };
}

/**
 * Computes RF / Cell-Death Shadow coverage map [0, 1] across the entire DEM from one or more
 * cell-tower / ridge-relay coordinates, incorporating Earth curvature & 700 MHz LTE line-of-sight.
 */
export function computeCellShadowGrid(
  grid: TerrainGrid,
  towers: Array<{ position: LocalPointMeters; antennaHeightMeters: number }>
): Float32Array {
  const coverage = new Float32Array(grid.cols * grid.rows);
  if (towers.length === 0) return coverage;

  for (let r = 0; r < grid.rows; r++) {
    for (let c = 0; c < colsOf(grid); c++) {
      const idx = r * grid.cols + c;
      const cellCenter = cellIndexToLocalCenter(grid, idx);
      let bestSignal = 0;

      for (const tower of towers) {
        const ray = raycastTerrainBarrier(grid, tower.position, cellCenter, {
          fromHeightAboveGroundMeters: tower.antennaHeightMeters,
          toHeightAboveGroundMeters: 1.5,
          wavelengthMeters: 0.428, // 700 MHz LTE rural band
          stepMeters: grid.cellSizeMeters * 1.5,
        });
        // Earth curvature bulge drop at midpoint
        const curvatureDropMeters =
          (ray.horizontalDistanceMeters * ray.horizontalDistanceMeters) / (8 * EARTH_RADIUS_METERS);
        const effObstruction = ray.maxObstructionMeters + curvatureDropMeters;
        const distPenalty = Math.max(0, 1 - ray.horizontalDistanceMeters / 18000);
        const signal = ray.isLineOfSightClear
          ? Math.max(0.25, distPenalty)
          : Math.max(0, distPenalty * Math.exp(-effObstruction / 18));

        if (signal > bestSignal) bestSignal = signal;
      }

      coverage[idx] = bestSignal;
    }
  }

  return coverage;
}

function colsOf(grid: TerrainGrid): number {
  return grid.cols;
}

/**
 * Fetches real AWS Mapzen Terrarium elevation PNG tiles covering a local square bounding box
 * around `origin` and builds an exact meter-scale TerrainGrid.
 */
export async function fetchTerrariumTerrainGrid(params: {
  origin: GeoCoord;
  halfExtentMeters: number;
  cellSizeMeters: number;
  zoom?: number;
  fetchImpl?: typeof fetch;
}): Promise<TerrainGrid> {
  const { origin, halfExtentMeters, cellSizeMeters } = params;
  const zoom = params.zoom ?? 12;
  const fetchFn = params.fetchImpl ?? fetch;

  const cols = Math.round((halfExtentMeters * 2) / cellSizeMeters);
  const rows = cols;
  const minEastMeters = -halfExtentMeters;
  const minNorthMeters = -halfExtentMeters;

  const sw = localMetersToLatLon(origin, { eastMeters: -halfExtentMeters, northMeters: -halfExtentMeters });
  const ne = localMetersToLatLon(origin, { eastMeters: halfExtentMeters, northMeters: halfExtentMeters });

  const tSW = latLonToTileFloat(sw.latDeg, sw.lonDeg, zoom);
  const tNE = latLonToTileFloat(ne.latDeg, ne.lonDeg, zoom);

  const minTileX = Math.floor(Math.min(tSW.tileXFloat, tNE.tileXFloat));
  const maxTileX = Math.floor(Math.max(tSW.tileXFloat, tNE.tileXFloat));
  const minTileY = Math.floor(Math.min(tSW.tileYFloat, tNE.tileYFloat));
  const maxTileY = Math.floor(Math.max(tSW.tileYFloat, tNE.tileYFloat));

  const tileCache = new Map<string, PNG>();
  const tileFetches: Array<Promise<void>> = [];

  for (let tx = minTileX; tx <= maxTileX; tx++) {
    for (let ty = minTileY; ty <= maxTileY; ty++) {
      const key = `${zoom}/${tx}/${ty}`;
      const url = `${TERRARIUM_BASE_URL}/${key}.png`;
      tileFetches.push(
        (async () => {
          const res = await fetchFn(url, { signal: AbortSignal.timeout(5000) });
          if (!res.ok) {
            throw new Error(`Failed to fetch AWS Terrarium tile ${key}: HTTP ${res.status}`);
          }
          const buf = Buffer.from(await res.arrayBuffer());
          const png = PNG.sync.read(buf);
          tileCache.set(key, png);
        })()
      );
    }
  }

  await Promise.all(tileFetches);

  const count = cols * rows;
  const elevMeters = new Float32Array(count);

  for (let r = 0; r < rows; r++) {
    const northMeters = minNorthMeters + (r + 0.5) * cellSizeMeters;
    for (let c = 0; c < cols; c++) {
      const eastMeters = minEastMeters + (c + 0.5) * cellSizeMeters;
      const geo = localMetersToLatLon(origin, { eastMeters, northMeters });
      const { tileXFloat, tileYFloat } = latLonToTileFloat(geo.latDeg, geo.lonDeg, zoom);
      const tx = Math.floor(tileXFloat);
      const ty = Math.floor(tileYFloat);
      const png = tileCache.get(`${zoom}/${tx}/${ty}`);
      if (!png) continue;

      const px = Math.min(png.width - 1, Math.max(0, Math.floor((tileXFloat - tx) * png.width)));
      const py = Math.min(png.height - 1, Math.max(0, Math.floor((tileYFloat - ty) * png.height)));
      const pIdx = (py * png.width + px) * 4;
      const rVal = png.data[pIdx] ?? 0;
      const gVal = png.data[pIdx + 1] ?? 0;
      const bVal = png.data[pIdx + 2] ?? 0;
      elevMeters[r * cols + c] = decodeTerrariumPixelMeters(rVal, gVal, bVal);
    }
  }

  const grid: TerrainGrid = {
    origin,
    cols,
    rows,
    cellSizeMeters,
    minEastMeters,
    minNorthMeters,
    elevMeters,
    slopeTan: new Float32Array(count),
    downhillEast: new Float32Array(count),
    downhillNorth: new Float32Array(count),
    creekNoiseFactor: new Float32Array(count),
    trailFactor: new Float32Array(count),
    canopyDensity: new Float32Array(count).fill(0.45),
    source: `aws-terrarium-z${zoom}`,
  };

  computeTerrainDerivatives(grid);
  return grid;
}

/**
 * Deterministic analytical canyon terrain for sub-50ms offline tests and positive-control mutants:
 * - Central creek drainage flowing south along east = 0 m
 * - Twin steep ridges at east = -650 m and east = +650 m (+180 m high)
 * - Gentle north-to-south downhill valley gradient
 * - Trail running along the west bench at east = -220 m
 */
export function createSyntheticCanyonTerrain(options?: {
  cols?: number;
  rows?: number;
  cellSizeMeters?: number;
  ridgeHeightMeters?: number;
}): TerrainGrid {
  const cols = options?.cols ?? 80;
  const rows = options?.rows ?? 80;
  const cellSizeMeters = options?.cellSizeMeters ?? 50;
  const ridgeHeightMeters = options?.ridgeHeightMeters ?? 180;

  const minEastMeters = -(cols * cellSizeMeters) / 2;
  const minNorthMeters = -(rows * cellSizeMeters) / 2;
  const count = cols * rows;

  const elevMeters = new Float32Array(count);
  const creekNoiseFactor = new Float32Array(count);
  const trailFactor = new Float32Array(count);
  const canopyDensity = new Float32Array(count);

  for (let r = 0; r < rows; r++) {
    const north = minNorthMeters + (r + 0.5) * cellSizeMeters;
    for (let c = 0; c < cols; c++) {
      const east = minEastMeters + (c + 0.5) * cellSizeMeters;
      const idx = r * cols + c;

      // Valley slopes down from north (+2000m) toward south (-2000m)
      const valleySlope = 420 + north * 0.04;
      // Twin Gaussian ridges flanking the central creek
      const westRidge = ridgeHeightMeters * Math.exp(-(((east + 650) / 260) ** 2));
      const eastRidge = ridgeHeightMeters * Math.exp(-(((east - 650) / 260) ** 2));
      // Incised V-creek channel at east = 0
      const creekCut = -32 * Math.exp(-((east / 110) ** 2));

      elevMeters[idx] = valleySlope + westRidge + eastRidge + creekCut;

      // Rushing creek along east = 0
      creekNoiseFactor[idx] = Math.exp(-((east / 85) ** 2));
      // Bench trail along east = -220m
      trailFactor[idx] = Math.exp(-(((east + 220) / 45) ** 2));
      // Shaded west canyon wall & creek bottom hold dense woodland; sunlit east bench opens
      // into alpine meadows interleaved with oak groves (real Drone-open vs Foot/K9-canopy split).
      const baseValleyCanopy = 0.25 + 0.55 * Math.exp(-((east / 400) ** 2));
      const eastMeadowWeight = 1 / (1 + Math.exp(-(east - 45) / 28));
      const eastPatchyCanopy =
        0.18 + 0.34 * (0.5 + 0.5 * Math.sin(east / 110 - 1.5) * Math.cos(north / 110 - 0.2));
      canopyDensity[idx] =
        baseValleyCanopy * (1 - eastMeadowWeight) + eastPatchyCanopy * eastMeadowWeight;
    }
  }

  const grid: TerrainGrid = {
    origin: { latDeg: 37.1868, lonDeg: -121.5472 },
    cols,
    rows,
    cellSizeMeters,
    minEastMeters,
    minNorthMeters,
    elevMeters,
    slopeTan: new Float32Array(count),
    downhillEast: new Float32Array(count),
    downhillNorth: new Float32Array(count),
    creekNoiseFactor,
    trailFactor,
    canopyDensity,
    source: "synthetic-canyon-v1",
  };

  computeTerrainDerivatives(grid);
  return grid;
}
