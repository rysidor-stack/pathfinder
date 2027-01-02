import type {
  DroneFootprintPolygon,
  DroneTelemetrySample,
  FrameAnomalyBox,
  GeoCoord,
  LocalPointMeters,
  MultiFrameTrackCandidate,
  MultiModalAllocationSummary,
  TerrainGrid,
} from "../types.js";

/**
 * Pure-math, browser-safe aerial drone telemetry, camera photogrammetry,
 * multi-frame anomaly clustering, and canopy-aware multi-modal allocation.
 *
 * IMPORTANT: Exported as `@pathfinder/core/aerial` for browser Vite bundles.
 * Must use ZERO Node built-ins and must NOT import `terrarium.ts` (`pngjs`).
 */

export type AerialTerrainSlice = Pick<
  TerrainGrid,
  "cols" | "rows" | "cellSizeMeters" | "minEastMeters" | "minNorthMeters"
> & {
  canopyDensity: ArrayLike<number>;
};

const METERS_PER_DEG_LAT = 110_574;
const METERS_PER_DEG_LON_EQUATOR = 111_320;
const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;
const CANOPY_SPLIT_THRESHOLD = 0.42;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function normalizeHeadingDeg(deg: number): number {
  if (!Number.isFinite(deg)) return 0;
  return ((deg % 360) + 360) % 360;
}

function headingDegBetween(from: LocalPointMeters, to: LocalPointMeters): number {
  const dE = to.eastMeters - from.eastMeters;
  const dN = to.northMeters - from.northMeters;
  if (Math.hypot(dE, dN) < 1e-9) return 0;
  return normalizeHeadingDeg(Math.atan2(dE, dN) * RAD_TO_DEG);
}

function distMeters(a: LocalPointMeters, b: LocalPointMeters): number {
  return Math.hypot(a.eastMeters - b.eastMeters, a.northMeters - b.northMeters);
}

function cellCenter(terrain: AerialTerrainSlice, row: number, col: number): LocalPointMeters {
  return {
    eastMeters: terrain.minEastMeters + (col + 0.5) * terrain.cellSizeMeters,
    northMeters: terrain.minNorthMeters + (row + 0.5) * terrain.cellSizeMeters,
  };
}

function pointOnSegment(
  p: LocalPointMeters,
  a: LocalPointMeters,
  b: LocalPointMeters,
  eps = 1e-6
): boolean {
  const abE = b.eastMeters - a.eastMeters;
  const abN = b.northMeters - a.northMeters;
  const apE = p.eastMeters - a.eastMeters;
  const apN = p.northMeters - a.northMeters;
  const cross = Math.abs(abE * apN - abN * apE);
  const segLen = Math.hypot(abE, abN);
  if (segLen < eps) {
    return Math.hypot(apE, apN) <= eps;
  }
  if (cross > eps * segLen) return false;
  const dot = apE * abE + apN * abN;
  return dot >= -eps * segLen && dot <= segLen * segLen + eps * segLen;
}

/**
 * Exact 2D point-in-polygon inclusion test (boundary-inclusive ray-casting).
 */
export function pointInPolygon(
  point: LocalPointMeters,
  polygon: readonly LocalPointMeters[]
): boolean {
  const n = polygon.length;
  if (n < 3) return false;

  let inside = false;
  const px = point.eastMeters;
  const py = point.northMeters;

  for (let i = 0, j = n - 1; i < n; j = i++) {
    const a = polygon[i]!;
    const b = polygon[j]!;
    if (pointOnSegment(point, a, b)) return true;

    const yi = a.northMeters;
    const yj = b.northMeters;
    const xi = a.eastMeters;
    const xj = b.eastMeters;

    const intersects =
      yi > py !== yj > py &&
      px < ((xj - xi) * (py - yi)) / (yj - yi) + xi;
    if (intersects) inside = !inside;
  }

  return inside;
}

function polygonAreaMeters2(polygon: readonly LocalPointMeters[]): number {
  const n = polygon.length;
  if (n < 3) return 0;
  let twiceArea = 0;
  for (let i = 0; i < n; i++) {
    const a = polygon[i]!;
    const b = polygon[(i + 1) % n]!;
    twiceArea += a.eastMeters * b.northMeters - b.eastMeters * a.northMeters;
  }
  return Math.abs(twiceArea) * 0.5;
}

function parseSrtTimestampSec(
  hoursStr: string,
  minsStr: string,
  secsStr: string,
  msStr: string
): number {
  const h = Number.parseInt(hoursStr, 10);
  const m = Number.parseInt(minsStr, 10);
  const s = Number.parseInt(secsStr, 10);
  const ms = Number.parseInt(msStr.padEnd(3, "0").slice(0, 3), 10);
  return h * 3600 + m * 60 + s + ms / 1000;
}

function matchFiniteNumber(text: string, regex: RegExp): number | undefined {
  const m = regex.exec(text);
  if (!m || m[1] === undefined) return undefined;
  const val = Number.parseFloat(m[1]);
  return Number.isFinite(val) ? val : undefined;
}

/**
 * Parses standard DJI / Autel / Skydio `.SRT` subtitle telemetry blocks into local ENU meters
 * relative to `origin`.
 */
export function parseDjiSrtTelemetry(
  srtText: string,
  origin: GeoCoord
): DroneTelemetrySample[] {
  if (!srtText || typeof srtText !== "string") return [];

  const cosLat = Math.cos(origin.latDeg * DEG_TO_RAD);
  const metersPerDegLon = METERS_PER_DEG_LON_EQUATOR * cosLat;

  const lines = srtText.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n").split("\n");
  const tsPattern =
    /(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})/;

  interface RawCue {
    timeSec: number;
    bodyLines: string[];
  }

  const cues: RawCue[] = [];
  let currentCue: RawCue | null = null;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!.trim();
    const tsMatch = tsPattern.exec(line);
    if (tsMatch) {
      if (currentCue) cues.push(currentCue);
      currentCue = {
        timeSec: parseSrtTimestampSec(tsMatch[1]!, tsMatch[2]!, tsMatch[3]!, tsMatch[4]!),
        bodyLines: [],
      };
      continue;
    }

    if (!currentCue) continue;
    if (line.length === 0) continue;

    // Skip numeric SRT cue index immediately preceding the next timestamp line
    if (/^\d+$/.test(line) && i + 1 < lines.length && tsPattern.test(lines[i + 1]!)) {
      continue;
    }
    currentCue.bodyLines.push(line);
  }
  if (currentCue) cues.push(currentCue);

  interface ParsedEntry {
    sample: DroneTelemetrySample;
    hasExplicitHeading: boolean;
  }

  const parsed: ParsedEntry[] = [];

  for (const cue of cues) {
    const cleanText = cue.bodyLines.join(" ").replace(/<[^>]+>/g, " ");

    let latDeg = matchFiniteNumber(
      cleanText,
      /\b(?:latitude|lat)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)/i
    );
    let lonDeg = matchFiniteNumber(
      cleanText,
      /\b(?:longitude|longtitude|lon|lng)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)/i
    );

    // Fallback for legacy DJI `GPS(lon, lat, sats)` format
    if (latDeg === undefined || lonDeg === undefined) {
      const gpsMatch = /\bGPS\s*\(\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)/i.exec(
        cleanText
      );
      if (gpsMatch && gpsMatch[1] !== undefined && gpsMatch[2] !== undefined) {
        const first = Number.parseFloat(gpsMatch[1]);
        const second = Number.parseFloat(gpsMatch[2]);
        if (Number.isFinite(first) && Number.isFinite(second)) {
          lonDeg = first;
          latDeg = second;
        }
      }
    }

    if (
      latDeg === undefined ||
      lonDeg === undefined ||
      Math.abs(latDeg) > 90 ||
      Math.abs(lonDeg) > 180
    ) {
      continue;
    }

    const relAlt =
      matchFiniteNumber(cleanText, /\brel_alt\s*[:=]\s*([-+]?\d+(?:\.\d+)?)/i) ??
      matchFiniteNumber(cleanText, /\b(?:altitude_agl|alt_agl|agl)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)/i) ??
      matchFiniteNumber(cleanText, /\b(?:altitude|alt)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)/i) ??
      matchFiniteNumber(cleanText, /\bH\s*[:=]?\s*([-+]?\d+(?:\.\d+)?)\s*m?\b/) ??
      65;
    const altitudeAglMeters = relAlt > 0 ? relAlt : 1;

    const explicitHeading = matchFiniteNumber(
      cleanText,
      /\b(?:gb_yaw|gimbal_yaw|heading|hdg|uav_yaw|drone_yaw|yaw)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)/i
    );

    const gimbalPitchDeg =
      matchFiniteNumber(cleanText, /\b(?:gb_pitch|gimbal_pitch|pitch)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)/i) ??
      -85;

    let fovHorizontalDeg = 78;
    let fovVerticalDeg = 50;
    const fovPairMatch =
      /\bfov\s*[:=]\s*([-+]?\d+(?:\.\d+)?)\s*[x×,]\s*([-+]?\d+(?:\.\d+)?)/i.exec(cleanText);
    if (fovPairMatch && fovPairMatch[1] !== undefined && fovPairMatch[2] !== undefined) {
      const fh = Number.parseFloat(fovPairMatch[1]);
      const fv = Number.parseFloat(fovPairMatch[2]);
      if (Number.isFinite(fh)) fovHorizontalDeg = fh;
      if (Number.isFinite(fv)) fovVerticalDeg = fv;
    } else {
      const parsedFovH = matchFiniteNumber(
        cleanText,
        /\b(?:fov_h|hfov|fov_horizontal|fovHorizontal|fov)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)/i
      );
      const parsedFovV = matchFiniteNumber(
        cleanText,
        /\b(?:fov_v|vfov|fov_vertical|fovVertical)\s*[:=]\s*([-+]?\d+(?:\.\d+)?)/i
      );
      if (parsedFovH !== undefined) fovHorizontalDeg = parsedFovH;
      if (parsedFovV !== undefined) fovVerticalDeg = parsedFovV;
    }

    const eastMeters = (lonDeg - origin.lonDeg) * metersPerDegLon;
    const northMeters = (latDeg - origin.latDeg) * METERS_PER_DEG_LAT;

    parsed.push({
      hasExplicitHeading: explicitHeading !== undefined,
      sample: {
        timeSec: cue.timeSec,
        position: { eastMeters, northMeters },
        altitudeAglMeters,
        headingDeg: explicitHeading !== undefined ? normalizeHeadingDeg(explicitHeading) : 0,
        gimbalPitchDeg,
        fovHorizontalDeg,
        fovVerticalDeg,
        latDeg,
        lonDeg,
      },
    });
  }

  // Derive compass heading from consecutive GPS waypoints whenever yaw/heading wasn't explicit
  for (let i = 0; i < parsed.length; i++) {
    const entry = parsed[i]!;
    if (entry.hasExplicitHeading) continue;

    let derivedHeading: number | undefined;
    for (let j = i + 1; j < parsed.length; j++) {
      const next = parsed[j]!;
      if (distMeters(entry.sample.position, next.sample.position) >= 0.25) {
        derivedHeading = headingDegBetween(entry.sample.position, next.sample.position);
        break;
      }
    }

    if (derivedHeading === undefined) {
      for (let j = i - 1; j >= 0; j--) {
        const prev = parsed[j]!;
        if (distMeters(prev.sample.position, entry.sample.position) >= 0.25) {
          derivedHeading = headingDegBetween(prev.sample.position, entry.sample.position);
          break;
        }
      }
    }

    entry.sample.headingDeg =
      derivedHeading ?? (i > 0 ? parsed[i - 1]!.sample.headingDeg : 0);
  }

  return parsed.map((p) => p.sample);
}

/**
 * Exact pinhole camera ray-plane ground projection from drone telemetry sample for
 * normalized image coordinates `(imageX, imageY) in [0, 1] x [0, 1]`
 * (`(0.5, 0.5)` = optical center, `y = 0` = top/forward of frame, `x = 1` = right).
 *
 * Clamped safely to max slant distance `6 * altitudeAglMeters` so shallow gimbal pitches
 * never project to infinity.
 */
export function projectImagePointToGround(
  sample: DroneTelemetrySample,
  imageX: number,
  imageY: number
): LocalPointMeters {
  const alt = Math.max(
    1,
    Number.isFinite(sample.altitudeAglMeters) ? sample.altitudeAglMeters : 65
  );
  const headingRad = normalizeHeadingDeg(sample.headingDeg) * DEG_TO_RAD;
  const pitchDeg = clamp(
    Number.isFinite(sample.gimbalPitchDeg) ? sample.gimbalPitchDeg : -85,
    -90,
    45
  );
  const pitchRad = pitchDeg * DEG_TO_RAD;

  const fovH = clamp(
    Number.isFinite(sample.fovHorizontalDeg) ? sample.fovHorizontalDeg : 78,
    5,
    150
  );
  const fovV = clamp(
    Number.isFinite(sample.fovVerticalDeg) ? sample.fovVerticalDeg : 50,
    5,
    140
  );

  const nx = (clamp(Number.isFinite(imageX) ? imageX : 0.5, 0, 1) - 0.5) * 2;
  const ny = (0.5 - clamp(Number.isFinite(imageY) ? imageY : 0.5, 0, 1)) * 2;

  const tanHalfH = Math.tan(fovH * 0.5 * DEG_TO_RAD);
  const tanHalfV = Math.tan(fovV * 0.5 * DEG_TO_RAD);

  // Horizontal heading and horizontal right unit vectors in ENU
  const sinH = Math.sin(headingRad);
  const cosH = Math.cos(headingRad);
  const fwdHorizE = sinH;
  const fwdHorizN = cosH;
  const rightE = cosH;
  const rightN = -sinH;

  // Orthonormal camera basis (right, up, opticalForward) in ENU
  const cosP = Math.cos(pitchRad);
  const sinP = Math.sin(pitchRad);

  const fE = cosP * fwdHorizE;
  const fN = cosP * fwdHorizN;
  const fZ = sinP;

  const uE = -sinP * fwdHorizE;
  const uN = -sinP * fwdHorizN;
  const uZ = cosP;

  const rawE = fE + nx * tanHalfH * rightE + ny * tanHalfV * uE;
  const rawN = fN + nx * tanHalfH * rightN + ny * tanHalfV * uN;
  const rawZ = fZ + ny * tanHalfV * uZ;

  const rayLen = Math.hypot(rawE, rawN, rawZ) || 1;
  const dE = rawE / rayLen;
  const dN = rawN / rayLen;
  const dZ = rawZ / rayLen;

  const maxSlant = 6 * alt;
  const maxHorizDist = Math.sqrt(maxSlant * maxSlant - alt * alt);

  if (dZ < -1e-6) {
    const slant = -alt / dZ;
    if (slant <= maxSlant) {
      return {
        eastMeters: sample.position.eastMeters + dE * slant,
        northMeters: sample.position.northMeters + dN * slant,
      };
    }
  }

  const horizMag = Math.hypot(dE, dN);
  const dirE = horizMag > 1e-9 ? dE / horizMag : fwdHorizE;
  const dirN = horizMag > 1e-9 ? dN / horizMag : fwdHorizN;
  return {
    eastMeters: sample.position.eastMeters + dirE * maxHorizDist,
    northMeters: sample.position.northMeters + dirN * maxHorizDist,
  };
}

/**
 * Projects the 4 camera frame corners onto the ground plane and evaluates canopy-attenuated
 * effective aerial POD across the swept terrain cells.
 */
export function projectCameraFootprint(
  terrain: AerialTerrainSlice,
  sample: DroneTelemetrySample
): DroneFootprintPolygon {
  const topLeft = projectImagePointToGround(sample, 0, 0);
  const topRight = projectImagePointToGround(sample, 1, 0);
  const bottomRight = projectImagePointToGround(sample, 1, 1);
  const bottomLeft = projectImagePointToGround(sample, 0, 1);
  const corners: LocalPointMeters[] = [topLeft, topRight, bottomRight, bottomLeft];
  const center = projectImagePointToGround(sample, 0.5, 0.5);

  const widthMeters = 0.5 * (distMeters(topLeft, topRight) + distMeters(bottomLeft, bottomRight));
  const topMid: LocalPointMeters = {
    eastMeters: 0.5 * (topLeft.eastMeters + topRight.eastMeters),
    northMeters: 0.5 * (topLeft.northMeters + topRight.northMeters),
  };
  const bottomMid: LocalPointMeters = {
    eastMeters: 0.5 * (bottomLeft.eastMeters + bottomRight.eastMeters),
    northMeters: 0.5 * (bottomLeft.northMeters + bottomRight.northMeters),
  };
  const heightMeters = distMeters(topMid, bottomMid);
  const footprintAreaKm2 = polygonAreaMeters2(corners) / 1_000_000;

  let minE = Infinity;
  let maxE = -Infinity;
  let minN = Infinity;
  let maxN = -Infinity;
  for (const pt of corners) {
    if (pt.eastMeters < minE) minE = pt.eastMeters;
    if (pt.eastMeters > maxE) maxE = pt.eastMeters;
    if (pt.northMeters < minN) minN = pt.northMeters;
    if (pt.northMeters > maxN) maxN = pt.northMeters;
  }

  const minCol = clamp(
    Math.floor((minE - terrain.minEastMeters) / terrain.cellSizeMeters),
    0,
    Math.max(0, terrain.cols - 1)
  );
  const maxCol = clamp(
    Math.floor((maxE - terrain.minEastMeters) / terrain.cellSizeMeters),
    0,
    Math.max(0, terrain.cols - 1)
  );
  const minRow = clamp(
    Math.floor((minN - terrain.minNorthMeters) / terrain.cellSizeMeters),
    0,
    Math.max(0, terrain.rows - 1)
  );
  const maxRow = clamp(
    Math.floor((maxN - terrain.minNorthMeters) / terrain.cellSizeMeters),
    0,
    Math.max(0, terrain.rows - 1)
  );

  let polyCanopySum = 0;
  let polyCount = 0;
  let bboxCanopySum = 0;
  let bboxCount = 0;

  for (let r = minRow; r <= maxRow; r++) {
    for (let c = minCol; c <= maxCol; c++) {
      const idx = r * terrain.cols + c;
      const rawCanopy = terrain.canopyDensity[idx];
      if (rawCanopy === undefined || !Number.isFinite(rawCanopy)) continue;
      const clampedCanopy = clamp(rawCanopy, 0, 1);
      bboxCanopySum += clampedCanopy;
      bboxCount++;

      const pt = cellCenter(terrain, r, c);
      if (pointInPolygon(pt, corners)) {
        polyCanopySum += clampedCanopy;
        polyCount++;
      }
    }
  }

  let meanCanopyDensity = 0.45;
  if (polyCount > 0) {
    meanCanopyDensity = clamp(polyCanopySum / polyCount, 0, 1);
  } else if (bboxCount > 0) {
    meanCanopyDensity = clamp(bboxCanopySum / bboxCount, 0, 1);
  } else if (terrain.cols > 0 && terrain.rows > 0) {
    const col = clamp(
      Math.floor((center.eastMeters - terrain.minEastMeters) / terrain.cellSizeMeters),
      0,
      terrain.cols - 1
    );
    const row = clamp(
      Math.floor((center.northMeters - terrain.minNorthMeters) / terrain.cellSizeMeters),
      0,
      terrain.rows - 1
    );
    const fallback = terrain.canopyDensity[row * terrain.cols + col];
    if (fallback !== undefined && Number.isFinite(fallback)) {
      meanCanopyDensity = clamp(fallback, 0, 1);
    }
  }

  // Smooth altitude resolution factor across 25m-160m AGL (open meadow ~0.72 POD, 0.85 canopy ~0.22 POD at ~65m AGL)
  const alt = Math.max(
    1,
    Number.isFinite(sample.altitudeAglMeters) ? sample.altitudeAglMeters : 65
  );
  const altNorm = clamp((alt - 25) / (160 - 25), 0, 1.4);
  const altFactor = clamp(1.0 - 0.28 * altNorm, 0.55, 1.0);
  const effectiveAerialPod = clamp(
    0.78 * (1 - 0.82 * meanCanopyDensity) * altFactor,
    0.04,
    0.82
  );

  return {
    corners,
    center,
    widthMeters,
    heightMeters,
    footprintAreaKm2,
    meanCanopyDensity,
    effectiveAerialPod,
  };
}

/**
 * Spatially clusters frame-level anomaly detections across distinct `frameIndex` values.
 * Persistent tracks (`frameHits >= minFramesForPersistence`) enter `"uncertain_preview"` awaiting
 * Gemini / commander verification; single-frame transient glare/flicker hits are quarantined.
 */
export function clusterMultiFrameDetections(
  boxes: FrameAnomalyBox[],
  options?: {
    clusterRadiusMeters?: number;
    minFramesForPersistence?: number;
    isSimulatedFlight?: boolean;
  }
): { tracks: MultiFrameTrackCandidate[]; singleFrameGlareCount: number } {
  const clusterRadiusMeters = Math.max(1, options?.clusterRadiusMeters ?? 32);
  const minFramesForPersistence = Math.max(1, Math.round(options?.minFramesForPersistence ?? 2));
  const isSimulatedFlight = Boolean(options?.isSimulatedFlight ?? false);

  const sortedBoxes = [...boxes]
    .filter(
      (b) =>
        Number.isFinite(b.projectedPoint.eastMeters) &&
        Number.isFinite(b.projectedPoint.northMeters) &&
        Number.isFinite(b.frameIndex)
    )
    .sort((a, b) => {
      if (a.timeSec !== b.timeSec) return a.timeSec - b.timeSec;
      if (a.frameIndex !== b.frameIndex) return a.frameIndex - b.frameIndex;
      return a.boxId.localeCompare(b.boxId);
    });

  interface ClusterAccum {
    members: FrameAnomalyBox[];
    distinctFrames: Set<number>;
    sumEast: number;
    sumNorth: number;
    centroidEast: number;
    centroidNorth: number;
  }

  const clusters: ClusterAccum[] = [];

  for (const box of sortedBoxes) {
    let bestCluster: ClusterAccum | null = null;
    let bestDist = Infinity;

    for (const cluster of clusters) {
      const d = Math.hypot(
        box.projectedPoint.eastMeters - cluster.centroidEast,
        box.projectedPoint.northMeters - cluster.centroidNorth
      );
      if (d <= clusterRadiusMeters && d < bestDist) {
        bestDist = d;
        bestCluster = cluster;
      }
    }

    if (bestCluster) {
      bestCluster.members.push(box);
      bestCluster.distinctFrames.add(box.frameIndex);
      bestCluster.sumEast += box.projectedPoint.eastMeters;
      bestCluster.sumNorth += box.projectedPoint.northMeters;
      bestCluster.centroidEast = bestCluster.sumEast / bestCluster.members.length;
      bestCluster.centroidNorth = bestCluster.sumNorth / bestCluster.members.length;
    } else {
      clusters.push({
        members: [box],
        distinctFrames: new Set([box.frameIndex]),
        sumEast: box.projectedPoint.eastMeters,
        sumNorth: box.projectedPoint.northMeters,
        centroidEast: box.projectedPoint.eastMeters,
        centroidNorth: box.projectedPoint.northMeters,
      });
    }
  }

  let singleFrameGlareCount = 0;

  const rawTracks: Array<Omit<MultiFrameTrackCandidate, "trackId"> & { isPersistent: boolean }> = [];

  for (const cluster of clusters) {
    const frameHits = cluster.distinctFrames.size;
    const isPersistent = frameHits >= minFramesForPersistence;
    if (!isPersistent) singleFrameGlareCount++;

    let firstSeenSec = Infinity;
    let lastSeenSec = -Infinity;
    let maxColorScore = 0;
    let bestHint = "";
    let latestCropDataUrl: string | undefined;
    let latestCropTime = -Infinity;

    for (const m of cluster.members) {
      if (m.timeSec < firstSeenSec) firstSeenSec = m.timeSec;
      if (m.timeSec > lastSeenSec) lastSeenSec = m.timeSec;
      if (m.colorContrastScore >= maxColorScore) {
        maxColorScore = m.colorContrastScore;
        if (m.labelHint) bestHint = m.labelHint;
      }
      if (m.cropDataUrl && m.timeSec >= latestCropTime) {
        latestCropTime = m.timeSec;
        latestCropDataUrl = m.cropDataUrl;
      }
    }

    rawTracks.push({
      isPersistent,
      projectedPoint: {
        eastMeters: cluster.centroidEast,
        northMeters: cluster.centroidNorth,
      },
      frameHits,
      firstSeenSec: Number.isFinite(firstSeenSec) ? firstSeenSec : 0,
      lastSeenSec: Number.isFinite(lastSeenSec) ? lastSeenSec : 0,
      maxColorScore,
      latestCropDataUrl,
      geminiVerified: false,
      disposition: isPersistent ? "uncertain_preview" : "quarantined",
      visualEvidence: isPersistent
        ? `Persistent across ${frameHits} frames (${firstSeenSec.toFixed(1)}s-${lastSeenSec.toFixed(1)}s): ${bestHint || "high-contrast surface anomaly"} — awaiting verification`
        : "Single-frame transient glare / flicker rejected",
      isSimulatedFlight,
    });
  }

  rawTracks.sort((a, b) => {
    if (a.isPersistent !== b.isPersistent) return a.isPersistent ? -1 : 1;
    if (b.frameHits !== a.frameHits) return b.frameHits - a.frameHits;
    if (b.maxColorScore !== a.maxColorScore) return b.maxColorScore - a.maxColorScore;
    return a.firstSeenSec - b.firstSeenSec;
  });

  const tracks: MultiFrameTrackCandidate[] = rawTracks.map((t, idx) => ({
    trackId: `trk-${String(idx + 1).padStart(2, "0")}`,
    projectedPoint: t.projectedPoint,
    frameHits: t.frameHits,
    firstSeenSec: t.firstSeenSec,
    lastSeenSec: t.lastSeenSec,
    maxColorScore: t.maxColorScore,
    latestCropDataUrl: t.latestCropDataUrl,
    geminiVerified: t.geminiVerified,
    disposition: t.disposition,
    visualEvidence: t.visualEvidence,
    isSimulatedFlight: t.isSimulatedFlight,
  }));

  return { tracks, singleFrameGlareCount };
}

function selectTopDistinctSectors(
  cells: Array<{ point: LocalPointMeters; score: number }>,
  limit: number,
  minSeparationMeters: number
): LocalPointMeters[] {
  if (cells.length === 0 || limit <= 0) return [];
  cells.sort((a, b) => b.score - a.score);

  const selected: LocalPointMeters[] = [];
  for (const cand of cells) {
    if (selected.every((s) => distMeters(s, cand.point) >= minSeparationMeters)) {
      selected.push(cand.point);
      if (selected.length >= limit) return selected;
    }
  }

  // Fallback fill if POA mass is concentrated inside a small patch narrower than minSeparationMeters
  if (selected.length < limit) {
    for (const cand of cells) {
      if (selected.every((s) => distMeters(s, cand.point) >= 1)) {
        selected.push(cand.point);
        if (selected.length >= limit) break;
      }
    }
  }

  return selected;
}

/**
 * Splits active POA probability mass between open terrain (`canopyDensity < 0.42`, ideal for
 * high-POD Drone Video Sweep) and dense canopy (`canopyDensity >= 0.42`, requiring Foot / K9
 * ground teams), returning the top 3 distinct tactical sectors for each modality.
 */
export function computeMultiModalCanopySplit(
  terrain: AerialTerrainSlice,
  poaGrid: ArrayLike<number>,
  aerialClearedAreaKm2 = 0
): MultiModalAllocationSummary {
  const totalCells = Math.min(terrain.cols * terrain.rows, poaGrid.length);
  let openTerrainPoaMass = 0;
  let denseCanopyPoaMass = 0;

  const openCells: Array<{ point: LocalPointMeters; score: number }> = [];
  const canopyCells: Array<{ point: LocalPointMeters; score: number }> = [];

  for (let i = 0; i < totalCells; i++) {
    const poa = poaGrid[i] ?? 0;
    if (!Number.isFinite(poa) || poa <= 0) continue;

    const rawCanopy = terrain.canopyDensity[i];
    const canopy =
      rawCanopy !== undefined && Number.isFinite(rawCanopy) ? clamp(rawCanopy, 0, 1) : 0.5;
    const row = Math.floor(i / terrain.cols);
    const col = i % terrain.cols;
    const pt = cellCenter(terrain, row, col);

    if (canopy < CANOPY_SPLIT_THRESHOLD) {
      openTerrainPoaMass += poa;
      openCells.push({ point: pt, score: poa });
    } else {
      denseCanopyPoaMass += poa;
      canopyCells.push({ point: pt, score: poa });
    }
  }

  const minSep = Math.max(150, terrain.cellSizeMeters * 2.5);

  return {
    openTerrainPoaMass,
    denseCanopyPoaMass,
    droneRecommendedSectors: selectTopDistinctSectors(openCells, 3, minSep),
    footK9CanopySectors: selectTopDistinctSectors(canopyCells, 3, minSep),
    aerialClearedAreaKm2: Math.max(0, Number.isFinite(aerialClearedAreaKm2) ? aerialClearedAreaKm2 : 0),
  };
}

function orderAnchorsAsCorridor(anchors: LocalPointMeters[]): LocalPointMeters[] {
  if (anchors.length <= 2) return [...anchors];

  // Start at the extremal anchor farthest from centroid so the corridor sweeps end-to-end
  let meanE = 0;
  let meanN = 0;
  for (const p of anchors) {
    meanE += p.eastMeters;
    meanN += p.northMeters;
  }
  meanE /= anchors.length;
  meanN /= anchors.length;

  let startIdx = 0;
  let maxDistFromMean = -1;
  for (let i = 0; i < anchors.length; i++) {
    const d = Math.hypot(anchors[i]!.eastMeters - meanE, anchors[i]!.northMeters - meanN);
    if (d > maxDistFromMean) {
      maxDistFromMean = d;
      startIdx = i;
    }
  }

  // Nearest-neighbor greedy open path
  const remaining = new Set<number>(anchors.map((_, idx) => idx));
  const path: LocalPointMeters[] = [anchors[startIdx]!];
  remaining.delete(startIdx);

  while (remaining.size > 0) {
    const current = path[path.length - 1]!;
    let nextIdx = -1;
    let bestD = Infinity;
    for (const idx of remaining) {
      const d = distMeters(current, anchors[idx]!);
      if (d < bestD) {
        bestD = d;
        nextIdx = idx;
      }
    }
    if (nextIdx < 0) break;
    path.push(anchors[nextIdx]!);
    remaining.delete(nextIdx);
  }

  // 2-opt open-path uncrossing pass to keep the corridor smooth and non-backtracking
  let improved = true;
  let iterations = 0;
  while (improved && iterations < 24) {
    improved = false;
    iterations++;
    for (let i = 0; i < path.length - 2; i++) {
      for (let j = i + 2; j < path.length; j++) {
        const a = path[i]!;
        const b = path[i + 1]!;
        const c = path[j]!;
        const d = j + 1 < path.length ? path[j + 1]! : null;

        const currentCost = distMeters(a, b) + (d ? distMeters(c, d) : 0);
        const swappedCost = distMeters(a, c) + (d ? distMeters(b, d) : 0);
        if (swappedCost + 1e-3 < currentCost) {
          let left = i + 1;
          let right = j;
          while (left < right) {
            const tmp = path[left]!;
            path[left] = path[right]!;
            path[right] = tmp;
            left++;
            right--;
          }
          improved = true;
        }
      }
    }
  }

  return path;
}

function smoothPolylineChaikin(points: LocalPointMeters[]): LocalPointMeters[] {
  if (points.length <= 2) return [...points];
  const out: LocalPointMeters[] = [points[0]!];
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[i]!;
    const p1 = points[i + 1]!;
    if (i > 0) {
      out.push({
        eastMeters: 0.75 * p0.eastMeters + 0.25 * p1.eastMeters,
        northMeters: 0.75 * p0.northMeters + 0.25 * p1.northMeters,
      });
    }
    if (i < points.length - 2) {
      out.push({
        eastMeters: 0.25 * p0.eastMeters + 0.75 * p1.eastMeters,
        northMeters: 0.25 * p0.northMeters + 0.75 * p1.northMeters,
      });
    }
  }
  out.push(points[points.length - 1]!);
  return out;
}

function resamplePolylineEvenly(points: LocalPointMeters[], targetCount: number): LocalPointMeters[] {
  if (points.length === 0 || targetCount <= 0) return [];
  if (points.length === 1 || targetCount === 1) return [points[0]!];

  const cumDist: number[] = [0];
  for (let i = 1; i < points.length; i++) {
    cumDist.push(cumDist[i - 1]! + distMeters(points[i - 1]!, points[i]!));
  }
  const totalLen = cumDist[cumDist.length - 1]!;
  if (totalLen < 1e-6) {
    return Array.from({ length: targetCount }, () => ({ ...points[0]! }));
  }

  const out: LocalPointMeters[] = [];
  let seg = 0;
  for (let k = 0; k < targetCount; k++) {
    const targetD = (k / (targetCount - 1)) * totalLen;
    while (seg < cumDist.length - 2 && cumDist[seg + 1]! < targetD) {
      seg++;
    }
    const d0 = cumDist[seg]!;
    const d1 = cumDist[seg + 1]!;
    const frac = d1 > d0 ? clamp((targetD - d0) / (d1 - d0), 0, 1) : 0;
    const a = points[seg]!;
    const b = points[seg + 1]!;
    out.push({
      eastMeters: a.eastMeters + (b.eastMeters - a.eastMeters) * frac,
      northMeters: a.northMeters + (b.northMeters - a.northMeters) * frac,
    });
  }
  return out;
}

/**
 * Generates a smooth, open-terrain POA-weighted corridor flight plan (default 20 waypoints,
 * 10 m/s cruise, 65m AGL, -82 deg gimbal pitch, 78x50 deg FOV) maximizing searchable open-ground
 * POA cleared per minute.
 */
export function generateOptimalDroneCorridorPath(
  terrain: AerialTerrainSlice,
  poaGrid: ArrayLike<number>,
  options?: { altitudeAglMeters?: number; maxWaypoints?: number }
): DroneTelemetrySample[] {
  const altitudeAglMeters = clamp(
    Number.isFinite(options?.altitudeAglMeters ?? 65) ? (options?.altitudeAglMeters ?? 65) : 65,
    20,
    200
  );
  const targetWaypoints = clamp(Math.round(options?.maxWaypoints ?? 20), 2, 64);
  const cruiseSpeedMps = 10;
  const gimbalPitchDeg = -82;
  const fovHorizontalDeg = 78;
  const fovVerticalDeg = 50;

  const totalCells = Math.min(terrain.cols * terrain.rows, poaGrid.length);
  const scoredCells: Array<{ point: LocalPointMeters; score: number }> = [];

  for (let i = 0; i < totalCells; i++) {
    const poa = poaGrid[i] ?? 0;
    if (!Number.isFinite(poa) || poa <= 0) continue;

    const rawCanopy = terrain.canopyDensity[i];
    const canopy =
      rawCanopy !== undefined && Number.isFinite(rawCanopy) ? clamp(rawCanopy, 0, 1) : 0.5;
    const aerialOpenness = clamp(1 - 0.82 * canopy, 0.05, 1.0);
    const openBonus = canopy < CANOPY_SPLIT_THRESHOLD ? 1.45 : 0.4;
    const score = poa * aerialOpenness * openBonus;

    const row = Math.floor(i / terrain.cols);
    const col = i % terrain.cols;
    scoredCells.push({ point: cellCenter(terrain, row, col), score });
  }

  // Fallback when POA grid is empty: select open cells near terrain center
  if (scoredCells.length === 0 && terrain.cols > 0 && terrain.rows > 0) {
    const midE = terrain.minEastMeters + (terrain.cols * terrain.cellSizeMeters) * 0.5;
    const midN = terrain.minNorthMeters + (terrain.rows * terrain.cellSizeMeters) * 0.5;
    for (let r = 0; r < terrain.rows; r++) {
      for (let c = 0; c < terrain.cols; c++) {
        const idx = r * terrain.cols + c;
        const rawCanopy = terrain.canopyDensity[idx];
        const canopy =
          rawCanopy !== undefined && Number.isFinite(rawCanopy) ? clamp(rawCanopy, 0, 1) : 0.5;
        const pt = cellCenter(terrain, r, c);
        const radialWeight = Math.exp(-((Math.hypot(pt.eastMeters - midE, pt.northMeters - midN) / 600) ** 2));
        scoredCells.push({ point: pt, score: (1 - 0.82 * canopy) * radialWeight });
      }
    }
  }

  if (scoredCells.length === 0) return [];

  const anchorLimit = Math.min(10, Math.max(4, Math.floor(targetWaypoints * 0.55)));
  const anchorSep = Math.max(95, terrain.cellSizeMeters * 1.8);
  let anchors = selectTopDistinctSectors(scoredCells, anchorLimit, anchorSep);

  // If POA is localized to a single point, create a clean 240m sweep pass centered on it
  if (anchors.length === 1) {
    const c = anchors[0]!;
    const minE = terrain.minEastMeters + terrain.cellSizeMeters * 0.5;
    const maxE = terrain.minEastMeters + (terrain.cols - 0.5) * terrain.cellSizeMeters;
    anchors = [
      { eastMeters: clamp(c.eastMeters - 120, minE, maxE), northMeters: c.northMeters },
      c,
      { eastMeters: clamp(c.eastMeters + 120, minE, maxE), northMeters: c.northMeters },
    ];
  }

  const ordered = orderAnchorsAsCorridor(anchors);
  const smoothed = smoothPolylineChaikin(ordered);
  const waypoints = resamplePolylineEvenly(smoothed, targetWaypoints);

  const minE = terrain.minEastMeters;
  const maxE = terrain.minEastMeters + terrain.cols * terrain.cellSizeMeters;
  const minN = terrain.minNorthMeters;
  const maxN = terrain.minNorthMeters + terrain.rows * terrain.cellSizeMeters;

  const samples: DroneTelemetrySample[] = [];
  let elapsedSec = 0;

  for (let i = 0; i < waypoints.length; i++) {
    const rawPt = waypoints[i]!;
    const position: LocalPointMeters = {
      eastMeters: clamp(rawPt.eastMeters, minE, maxE),
      northMeters: clamp(rawPt.northMeters, minN, maxN),
    };

    if (i > 0) {
      const prev = samples[i - 1]!.position;
      const legDist = distMeters(prev, position);
      elapsedSec += Math.max(0.5, legDist / cruiseSpeedMps);
    }

    samples.push({
      timeSec: Math.round(elapsedSec * 100) / 100,
      position,
      altitudeAglMeters,
      headingDeg: 0,
      gimbalPitchDeg,
      fovHorizontalDeg,
      fovVerticalDeg,
    });
  }

  for (let i = 0; i < samples.length; i++) {
    if (i < samples.length - 1) {
      const next = samples[i + 1]!;
      samples[i]!.headingDeg =
        distMeters(samples[i]!.position, next.position) > 1e-3
          ? headingDegBetween(samples[i]!.position, next.position)
          : i > 0
            ? samples[i - 1]!.headingDeg
            : 0;
    } else if (i > 0) {
      samples[i]!.headingDeg = samples[i - 1]!.headingDeg;
    }
  }

  return samples;
}
