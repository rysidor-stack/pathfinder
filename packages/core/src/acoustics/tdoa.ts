import { raycastTerrainBarrier, sampleElevationMeters } from "../terrain/terrarium.js";
import type {
  LocalPointMeters,
  SearcherState,
  SyncAudioDetection,
  TdoaSolution,
  TerrainGrid,
  WeatherConditions,
} from "../types.js";
import { computeBearingDeg, speedOfSoundMps } from "./propagation.js";

/**
 * Computes wind-advected 3D acoustic travel time (in milliseconds) from `source` to `receiver`:
 *   dz = elev(receiver) - elev(source)   (when `terrain` is provided; 0 otherwise)
 *   dist3D = hypot(dx, dy, dz)
 *   c_eff = c(T) + wind_vec . unit3D(source -> receiver)
 *   t_ms = (dist3D / c_eff) * 1000
 */
export function predictAcousticTravelTimeMs(
  source: LocalPointMeters,
  receiver: LocalPointMeters,
  weather: WeatherConditions,
  terrainOrIgnoreWind?: TerrainGrid | boolean,
  ignoreWindForMutant = false
): number {
  const terrain =
    typeof terrainOrIgnoreWind === "object" && terrainOrIgnoreWind !== null
      ? terrainOrIgnoreWind
      : undefined;
  const ignoreWind =
    typeof terrainOrIgnoreWind === "boolean" ? terrainOrIgnoreWind : ignoreWindForMutant;

  const dx = receiver.eastMeters - source.eastMeters;
  const dy = receiver.northMeters - source.northMeters;
  const dz = terrain
    ? sampleElevationMeters(terrain, receiver.eastMeters, receiver.northMeters) -
      sampleElevationMeters(terrain, source.eastMeters, source.northMeters)
    : 0;
  const dist3D = Math.hypot(dx, dy, dz);
  if (dist3D < 1e-6) return 0;

  const c0 = speedOfSoundMps(weather.tempC);
  let windAlongPath = 0;
  if (!ignoreWind && weather.windSpeedMps > 0) {
    const windRad = ((90 - weather.windBlowingTowardDeg) * Math.PI) / 180;
    const windE = Math.cos(windRad) * weather.windSpeedMps;
    const windN = Math.sin(windRad) * weather.windSpeedMps;
    windAlongPath = (windE * dx + windN * dy) / dist3D;
  }

  const cEff = Math.max(250, c0 + windAlongPath);
  return (dist3D / cEff) * 1000;
}

function angularErrorDeg(a: number, b: number): number {
  let diff = ((a - b + 540) % 360) - 180;
  if (diff < -180) diff += 180;
  return diff;
}

function isFiniteDetection(d: SyncAudioDetection): boolean {
  return (
    Boolean(d) &&
    Boolean(d.position) &&
    Number.isFinite(d.position.eastMeters) &&
    Number.isFinite(d.position.northMeters) &&
    Number.isFinite(d.arrivalUnixMs) &&
    Number.isFinite(d.snrDb) &&
    Number.isFinite(d.confidenceNoul)
  );
}

function hasValidBearing(d: SyncAudioDetection): boolean {
  return typeof d.bearingDeg === "number" && Number.isFinite(d.bearingDeg);
}

function computeTdoaGdopFactor(
  terrain: TerrainGrid,
  point: LocalPointMeters,
  sensors: SyncAudioDetection[],
  weather: WeatherConditions,
  ignoreWind: boolean
): number {
  if (sensors.length < 2) return 25.0;
  const sorted = [...sensors].sort((a, b) => a.arrivalUnixMs - b.arrivalUnixMs);
  const ref = sorted[0]!;
  const c0 = speedOfSoundMps(weather.tempC);
  const metersPerMs = c0 / 1000;
  const h = 2.0;

  let h00 = 0;
  let h01 = 0;
  let h11 = 0;

  for (let i = 1; i < sorted.length; i++) {
    const s = sorted[i]!;
    const rangeDiffAt = (e: number, n: number): number => {
      const cand: LocalPointMeters = { eastMeters: e, northMeters: n };
      const dtMs =
        predictAcousticTravelTimeMs(cand, s.position, weather, terrain, ignoreWind) -
        predictAcousticTravelTimeMs(cand, ref.position, weather, terrain, ignoreWind);
      return dtMs * metersPerMs;
    };

    const je =
      (rangeDiffAt(point.eastMeters + h, point.northMeters) -
        rangeDiffAt(point.eastMeters - h, point.northMeters)) /
      (2 * h);
    const jn =
      (rangeDiffAt(point.eastMeters, point.northMeters + h) -
        rangeDiffAt(point.eastMeters, point.northMeters - h)) /
      (2 * h);

    if (Number.isFinite(je) && Number.isFinite(jn)) {
      h00 += je * je;
      h01 += je * jn;
      h11 += jn * jn;
    }
  }

  // Include bearing rows when sensors provide finite compass bearings (e.g., 2-phone + bearing fix)
  for (const s of sorted) {
    if (!hasValidBearing(s)) continue;
    const bearingScaledAt = (e: number, n: number): number => {
      const predBearing = computeBearingDeg(s.position, { eastMeters: e, northMeters: n });
      return angularErrorDeg(predBearing, s.bearingDeg!) * 1.5 * metersPerMs;
    };
    const je =
      (bearingScaledAt(point.eastMeters + h, point.northMeters) -
        bearingScaledAt(point.eastMeters - h, point.northMeters)) /
      (2 * h);
    const jn =
      (bearingScaledAt(point.eastMeters, point.northMeters + h) -
        bearingScaledAt(point.eastMeters, point.northMeters - h)) /
      (2 * h);
    if (Number.isFinite(je) && Number.isFinite(jn)) {
      h00 += je * je;
      h01 += je * jn;
      h11 += jn * jn;
    }
  }

  const det = h00 * h11 - h01 * h01;
  if (!Number.isFinite(det) || det <= 1e-9) {
    return 25.0;
  }

  const traceInv = (h00 + h11) / det;
  if (!Number.isFinite(traceInv) || traceInv <= 0) {
    return 25.0;
  }

  const rawGdop = Math.sqrt(traceInv);
  const clamped = Math.min(25.0, Math.max(1.0, rawGdop));
  return Math.round(clamped * 100) / 100;
}

/**
 * Wind-corrected 3D hyperbolic Time-Difference-of-Arrival (TDOA) Acoustic Triangulation Solver
 * with strict finite validation, DEM ridge-occlusion verification, dual-intersection geometry
 * ambiguity detection, and GDOP-calibrated uncertainty bounds.
 *
 * Supports:
 * - >= 3 synchronized phone microphones (pure hyperbolic TDOA + optional compass bearings)
 * - 2 phones when BOTH provide finite compass bearings + TDOA delta
 */
export function solveAcousticTdoa(params: {
  terrain: TerrainGrid;
  detections: SyncAudioDetection[];
  weather: WeatherConditions;
  /** Maximum acceptable RMS TDOA residual in ms before declaring multipath ambiguity */
  maxRmsResidualMs?: number;
  ignoreWindForMutant?: boolean;
  skipOcclusionCheckForMutant?: boolean;
}): TdoaSolution {
  const { terrain, weather } = params;
  const maxRmsResidualMs = params.maxRmsResidualMs ?? 45;
  const ignoreWind = params.ignoreWindForMutant ?? false;

  if (
    !Number.isFinite(weather.tempC) ||
    !Number.isFinite(weather.windSpeedMps) ||
    !Number.isFinite(weather.windBlowingTowardDeg)
  ) {
    return {
      status: "insufficient_sensors",
      uncertaintyRadiusMeters: Infinity,
      rmsResidualMs: Infinity,
      contributingSensorIds: [],
      rejectedOccludedSensorIds: [],
      hyperbolaPairs: [],
      diagnosticNote: "Non-finite weather telemetry supplied; refusing to compute TDOA lock.",
    };
  }

  // Strict finite validation BEFORE solving + filter low-confidence noise spikes
  const valid = params.detections.filter(
    (d) => isFiniteDetection(d) && d.confidenceNoul >= 0.35 && d.snrDb >= 2
  );
  const bearingCount = valid.filter(hasValidBearing).length;

  if (valid.length < 2 || (valid.length === 2 && bearingCount < 2)) {
    return {
      status: "insufficient_sensors",
      uncertaintyRadiusMeters: Infinity,
      rmsResidualMs: Infinity,
      contributingSensorIds: valid.map((v) => v.searcherId),
      rejectedOccludedSensorIds: [],
      hyperbolaPairs: [],
      diagnosticNote:
        "Need >= 3 finite synchronized phones (or 2 phones with finite compass bearings) for unambiguous triangulation.",
    };
  }

  // Run multi-scale coarse-to-fine 3D search over terrain bounding box
  const firstPass = optimizeTdoaPoint(terrain, valid, weather, ignoreWind);
  if (
    !Number.isFinite(firstPass.point.eastMeters) ||
    !Number.isFinite(firstPass.point.northMeters) ||
    !Number.isFinite(firstPass.rmsResidualMs)
  ) {
    return {
      status: "insufficient_sensors",
      uncertaintyRadiusMeters: Infinity,
      rmsResidualMs: Infinity,
      contributingSensorIds: valid.map((v) => v.searcherId),
      rejectedOccludedSensorIds: [],
      hyperbolaPairs: [],
      diagnosticNote: "Non-finite TDOA optimization state encountered; refusing to lock.",
    };
  }

  // DEM Ridge-Occlusion & Echo Verification (Anti-Hallucination Check!)
  const rejectedOccludedSensorIds: string[] = [];
  const clearSensors: SyncAudioDetection[] = [];

  if (!params.skipOcclusionCheckForMutant) {
    for (const det of valid) {
      const ray = raycastTerrainBarrier(terrain, firstPass.point, det.position);
      // Heavy ridge blockage (>= 30m ridge piercing LOS & >= 16 dB diffraction loss) indicates non-LOS echo / occluded path
      if (!ray.isLineOfSightClear && ray.maxObstructionMeters >= 30 && ray.diffractionLossDb >= 16) {
        rejectedOccludedSensorIds.push(det.searcherId);
      } else {
        clearSensors.push(det);
      }
    }
  } else {
    clearSensors.push(...valid);
  }

  const clearBearings = clearSensors.filter(hasValidBearing).length;
  if (
    !params.skipOcclusionCheckForMutant &&
    (clearSensors.length < 2 || (clearSensors.length === 2 && clearBearings < 2))
  ) {
    return {
      status: "ambiguous_occluded",
      uncertaintyRadiusMeters: 450,
      rmsResidualMs: Math.round(firstPass.rmsResidualMs * 100) / 100,
      contributingSensorIds: clearSensors.map((s) => s.searcherId),
      rejectedOccludedSensorIds,
      hyperbolaPairs: firstPass.hyperbolaPairs,
      diagnosticNote: `Terrain ridge blocks direct acoustic line-of-sight to ${rejectedOccludedSensorIds.length} sensor(s); refusing to lock on probable canyon echo.`,
    };
  }

  // Re-solve cleanly on unoccluded sensors if any occluded echo sensor was pruned
  const finalPass =
    rejectedOccludedSensorIds.length > 0
      ? optimizeTdoaPoint(terrain, clearSensors, weather, ignoreWind)
      : firstPass;

  if (
    !Number.isFinite(finalPass.point.eastMeters) ||
    !Number.isFinite(finalPass.point.northMeters) ||
    !Number.isFinite(finalPass.rmsResidualMs)
  ) {
    return {
      status: "insufficient_sensors",
      uncertaintyRadiusMeters: Infinity,
      rmsResidualMs: Infinity,
      contributingSensorIds: clearSensors.map((s) => s.searcherId),
      rejectedOccludedSensorIds,
      hyperbolaPairs: [],
      diagnosticNote: "Non-finite refined TDOA state; refusing to lock.",
    };
  }

  if (finalPass.rmsResidualMs > maxRmsResidualMs) {
    return {
      status: "ambiguous_occluded",
      uncertaintyRadiusMeters: Math.round(finalPass.rmsResidualMs * 1.8 + 80),
      rmsResidualMs: Math.round(finalPass.rmsResidualMs * 100) / 100,
      contributingSensorIds: clearSensors.map((s) => s.searcherId),
      rejectedOccludedSensorIds,
      hyperbolaPairs: finalPass.hyperbolaPairs,
      diagnosticNote: `High TDOA residual (${finalPass.rmsResidualMs.toFixed(1)} ms > ${maxRmsResidualMs} ms threshold) indicates multipath echo or unsynchronized clocks.`,
    };
  }

  const gdopFactor = computeTdoaGdopFactor(
    terrain,
    finalPass.point,
    clearSensors,
    weather,
    ignoreWind
  );
  const uncertaintyRadiusMeters = Math.round(
    Math.max(
      18,
      Math.hypot(finalPass.rmsResidualMs * 0.343, 18 * gdopFactor * 0.343, 12)
    )
  );

  const bestPt: LocalPointMeters = {
    eastMeters: Math.round(finalPass.point.eastMeters * 10) / 10,
    northMeters: Math.round(finalPass.point.northMeters * 10) / 10,
  };

  // Dual-intersection geometry ambiguity check for 3-sensor hyperbolic arrays
  if (
    clearSensors.length === 3 &&
    finalPass.secondBest &&
    finalPass.secondBest.rmsResidualMs <= Math.max(finalPass.rmsResidualMs * 1.45, 14)
  ) {
    const secondBestPt: LocalPointMeters = {
      eastMeters: Math.round(finalPass.secondBest.point.eastMeters * 10) / 10,
      northMeters: Math.round(finalPass.secondBest.point.northMeters * 10) / 10,
    };
    const sepMeters = Math.round(
      Math.hypot(
        secondBestPt.eastMeters - bestPt.eastMeters,
        secondBestPt.northMeters - bestPt.northMeters
      )
    );
    return {
      status: "ambiguous_geometry",
      estimatedPoint: bestPt,
      secondaryCandidate: secondBestPt,
      uncertaintyRadiusMeters,
      rmsResidualMs: Math.round(finalPass.rmsResidualMs * 100) / 100,
      gdopFactor,
      contributingSensorIds: clearSensors.map((s) => s.searcherId),
      rejectedOccludedSensorIds,
      hyperbolaPairs: finalPass.hyperbolaPairs,
      diagnosticNote: `3-sensor hyperbolic geometry admits a second distinct intersection ${sepMeters}m away (RMS ${finalPass.rmsResidualMs.toFixed(2)} ms vs ${finalPass.secondBest.rmsResidualMs.toFixed(2)} ms, GDOP ${gdopFactor.toFixed(2)}); add a 4th sensor or compass bearing.`,
    };
  }

  return {
    status: "locked",
    estimatedPoint: bestPt,
    uncertaintyRadiusMeters,
    rmsResidualMs: Math.round(finalPass.rmsResidualMs * 100) / 100,
    gdopFactor,
    contributingSensorIds: clearSensors.map((s) => s.searcherId),
    rejectedOccludedSensorIds,
    hyperbolaPairs: finalPass.hyperbolaPairs,
    diagnosticNote: `Acoustic TDOA lock across ${clearSensors.length} sensors (RMS ${finalPass.rmsResidualMs.toFixed(2)} ms, GDOP ${gdopFactor.toFixed(2)}, ±${uncertaintyRadiusMeters}m).`,
  };
}

function reflectPointAcrossLine(
  pt: LocalPointMeters,
  a: LocalPointMeters,
  b: LocalPointMeters
): LocalPointMeters | null {
  const lx = b.eastMeters - a.eastMeters;
  const ly = b.northMeters - a.northMeters;
  const lenSq = lx * lx + ly * ly;
  if (lenSq < 1e-6) return null;
  const px = pt.eastMeters - a.eastMeters;
  const py = pt.northMeters - a.northMeters;
  const t = (px * lx + py * ly) / lenSq;
  const projE = a.eastMeters + t * lx;
  const projN = a.northMeters + t * ly;
  return {
    eastMeters: 2 * projE - pt.eastMeters,
    northMeters: 2 * projN - pt.northMeters,
  };
}

function optimizeTdoaPoint(
  terrain: TerrainGrid,
  sensors: SyncAudioDetection[],
  weather: WeatherConditions,
  ignoreWind: boolean
): {
  point: LocalPointMeters;
  rmsResidualMs: number;
  secondBest?: { point: LocalPointMeters; rmsResidualMs: number };
  hyperbolaPairs: TdoaSolution["hyperbolaPairs"];
} {
  // Anchor on earliest-arriving sensor as reference (sensor 0)
  const sorted = [...sensors].sort((a, b) => a.arrivalUnixMs - b.arrivalUnixMs);
  const ref = sorted[0]!;

  const lossAt = (e: number, n: number): number => {
    const cand: LocalPointMeters = { eastMeters: e, northMeters: n };
    const tRef = predictAcousticTravelTimeMs(cand, ref.position, weather, terrain, ignoreWind);
    let errSq = 0;

    for (let i = 1; i < sorted.length; i++) {
      const s = sorted[i]!;
      const measDeltaMs = s.arrivalUnixMs - ref.arrivalUnixMs;
      const predDeltaMs =
        predictAcousticTravelTimeMs(cand, s.position, weather, terrain, ignoreWind) - tRef;
      const diffMs = predDeltaMs - measDeltaMs;
      const weight = 0.5 + 0.5 * s.confidenceNoul;
      errSq += weight * diffMs * diffMs;
    }

    // Add gentle bearing penalty if finite compass bearings are supplied
    for (const s of sorted) {
      if (hasValidBearing(s)) {
        const predBearing = computeBearingDeg(s.position, cand);
        const degErr = angularErrorDeg(predBearing, s.bearingDeg!);
        // 10 deg bearing error ~ 15 ms equivalent penalty
        errSq += (degErr * 1.5) ** 2;
      }
    }

    return errSq;
  };

  const evaluateRms = (pt: LocalPointMeters): {
    rmsResidualMs: number;
    hyperbolaPairs: TdoaSolution["hyperbolaPairs"];
  } => {
    const tRefFinal = predictAcousticTravelTimeMs(pt, ref.position, weather, terrain, ignoreWind);
    let sumTdoaSq = 0;
    const hyperbolaPairs: TdoaSolution["hyperbolaPairs"] = [];

    for (let i = 1; i < sorted.length; i++) {
      const s = sorted[i]!;
      const measuredDeltaMs = Math.round((s.arrivalUnixMs - ref.arrivalUnixMs) * 100) / 100;
      const predictedDeltaMs =
        Math.round(
          (predictAcousticTravelTimeMs(pt, s.position, weather, terrain, ignoreWind) - tRefFinal) *
            100
        ) / 100;
      const diff = predictedDeltaMs - measuredDeltaMs;
      sumTdoaSq += diff * diff;
      hyperbolaPairs.push({
        sensorAId: ref.searcherId,
        sensorBId: s.searcherId,
        measuredDeltaMs,
        predictedDeltaMs,
      });
    }

    const rmsResidualMs =
      hyperbolaPairs.length > 0 ? Math.sqrt(sumTdoaSq / hyperbolaPairs.length) : 0;
    return { rmsResidualMs, hyperbolaPairs };
  };

  // Stage 1: Coarse grid over the full terrain extent (guarantees global coverage + distinct basins)
  const minE = terrain.minEastMeters;
  const maxE = minE + terrain.cols * terrain.cellSizeMeters;
  const minN = terrain.minNorthMeters;
  const maxN = minN + terrain.rows * terrain.cellSizeMeters;
  const spanE = Math.max(1, maxE - minE);
  const spanN = Math.max(1, maxN - minN);

  const coarseStep = Math.max(45, Math.min(spanE, spanN) / 52);
  const gridCols = Math.max(2, Math.floor(spanE / coarseStep) + 1);
  const gridRows = Math.max(2, Math.floor(spanN / coarseStep) + 1);
  const stepE = spanE / (gridCols - 1);
  const stepN = spanN / (gridRows - 1);

  const coarseLosses = new Float64Array(gridRows * gridCols);
  const coarsePoints: Array<{ e: number; n: number; loss: number; r: number; c: number }> = [];

  for (let r = 0; r < gridRows; r++) {
    const n = minN + r * stepN;
    for (let c = 0; c < gridCols; c++) {
      const e = minE + c * stepE;
      const loss = lossAt(e, n);
      coarseLosses[r * gridCols + c] = loss;
      coarsePoints.push({ e, n, loss, r, c });
    }
  }

  // Multi-scale unconstrained coordinate pattern search from any starting point
  const refineFrom = (
    startE: number,
    startN: number,
    initialStep: number
  ): { point: LocalPointMeters; loss: number } => {
    let curE = Math.max(minE, Math.min(maxE, startE));
    let curN = Math.max(minN, Math.min(maxN, startN));
    let curLoss = lossAt(curE, curN);
    let step = initialStep;

    while (step >= 0.2) {
      let improved = true;
      while (improved) {
        improved = false;
        for (const [de, dn] of [
          [step, 0],
          [-step, 0],
          [0, step],
          [0, -step],
          [step, step],
          [step, -step],
          [-step, step],
          [-step, -step],
        ] as const) {
          const ce = Math.max(minE, Math.min(maxE, curE + de));
          const cn = Math.max(minN, Math.min(maxN, curN + dn));
          const loss = lossAt(ce, cn);
          if (loss < curLoss - 1e-9) {
            curLoss = loss;
            curE = ce;
            curN = cn;
            improved = true;
          }
        }
      }
      step *= 0.45;
    }

    return { point: { eastMeters: curE, northMeters: curN }, loss: curLoss };
  };

  // Collect all coarse 8-neighbor local minima + lowest distinct cells spaced >= 100m apart
  const candidateSeeds: Array<{ e: number; n: number; loss: number }> = [];
  for (let r = 0; r < gridRows; r++) {
    for (let c = 0; c < gridCols; c++) {
      const centerLoss = coarseLosses[r * gridCols + c]!;
      let isLocalMin = true;
      for (let dr = -1; dr <= 1 && isLocalMin; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          if (dr === 0 && dc === 0) continue;
          const nr = r + dr;
          const nc = c + dc;
          if (nr < 0 || nr >= gridRows || nc < 0 || nc >= gridCols) continue;
          if (coarseLosses[nr * gridCols + nc]! < centerLoss) {
            isLocalMin = false;
            break;
          }
        }
      }
      if (isLocalMin) {
        candidateSeeds.push({
          e: minE + c * stepE,
          n: minN + r * stepN,
          loss: centerLoss,
        });
      }
    }
  }

  coarsePoints.sort((a, b) => a.loss - b.loss);
  const selectedSeeds: Array<{ e: number; n: number; loss: number }> = [];
  candidateSeeds.sort((a, b) => a.loss - b.loss);

  for (const seed of candidateSeeds) {
    if (selectedSeeds.every((s) => Math.hypot(s.e - seed.e, s.n - seed.n) >= 60)) {
      selectedSeeds.push(seed);
      if (selectedSeeds.length >= 14) break;
    }
  }
  for (const pt of coarsePoints) {
    if (selectedSeeds.length >= 20) break;
    if (selectedSeeds.every((s) => Math.hypot(s.e - pt.e, s.n - pt.n) >= 110)) {
      selectedSeeds.push({ e: pt.e, n: pt.n, loss: pt.loss });
    }
  }

  const refineInitStep = Math.max(stepE, stepN) * 0.55;
  const refinedMinima: Array<{ point: LocalPointMeters; loss: number }> = [];

  for (const seed of selectedSeeds) {
    refinedMinima.push(refineFrom(seed.e, seed.n, refineInitStep));
  }

  refinedMinima.sort((a, b) => a.loss - b.loss);
  let best =
    refinedMinima[0] ?? refineFrom((minE + maxE) * 0.5, (minN + maxN) * 0.5, refineInitStep);

  // For 3-sensor arrays, also probe reflections of `best` across each sensor baseline so a
  // razor-thin hyperbolic dual intersection is never missed between coarse grid cells.
  if (sorted.length === 3) {
    const pairs: Array<[SyncAudioDetection, SyncAudioDetection]> = [
      [sorted[0]!, sorted[1]!],
      [sorted[0]!, sorted[2]!],
      [sorted[1]!, sorted[2]!],
    ];
    for (const [sA, sB] of pairs) {
      const refl = reflectPointAcrossLine(best.point, sA.position, sB.position);
      if (!refl) continue;
      if (
        refl.eastMeters >= minE &&
        refl.eastMeters <= maxE &&
        refl.northMeters >= minN &&
        refl.northMeters <= maxN
      ) {
        const refinedRefl = refineFrom(refl.eastMeters, refl.northMeters, refineInitStep);
        refinedMinima.push(refinedRefl);
      }
    }
    refinedMinima.sort((a, b) => a.loss - b.loss);
    best = refinedMinima[0]!;
  }

  const bestEval = evaluateRms(best.point);

  // Find strongest distinct local minimum >= 120m away from global best
  let secondBest: { point: LocalPointMeters; rmsResidualMs: number; loss: number } | undefined;
  for (const cand of refinedMinima) {
    const distFromBest = Math.hypot(
      cand.point.eastMeters - best.point.eastMeters,
      cand.point.northMeters - best.point.northMeters
    );
    if (distFromBest < 120) continue;
    const candEval = evaluateRms(cand.point);
    if (
      !secondBest ||
      candEval.rmsResidualMs < secondBest.rmsResidualMs - 1e-9 ||
      (Math.abs(candEval.rmsResidualMs - secondBest.rmsResidualMs) <= 1e-9 &&
        cand.loss < secondBest.loss)
    ) {
      secondBest = {
        point: cand.point,
        rmsResidualMs: candEval.rmsResidualMs,
        loss: cand.loss,
      };
    }
  }

  return {
    point: best.point,
    rmsResidualMs: bestEval.rmsResidualMs,
    secondBest: secondBest
      ? { point: secondBest.point, rmsResidualMs: secondBest.rmsResidualMs }
      : undefined,
    hyperbolaPairs: bestEval.hyperbolaPairs,
  };
}

function createMulberry32(seed: number): () => number {
  let state = (Math.trunc(seed) >>> 0) || 0x9e3779b9;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Generates a completely blind acoustic triangulation drill from `seed` (independent of any `poaGrid`):
 * - Picks a hidden canyon target point deterministically from `seed`
 * - Computes physically authentic 3D travel times (`predictAcousticTravelTimeMs` with `terrain`)
 * - Applies seeded clock jitter (`±clockJitterMs`) and GPS position perturbation (`<= gpsErrorMeters`).
 */
export function createBlindAcousticDrillDetections(params: {
  terrain: TerrainGrid;
  sensors: SearcherState[];
  weather: WeatherConditions;
  seed: number;
  clockJitterMs?: number;
  gpsErrorMeters?: number;
}): { hiddenTruthPoint: LocalPointMeters; detections: SyncAudioDetection[] } {
  const { terrain, sensors, weather, seed } = params;
  const clockJitterMs = Math.max(0, params.clockJitterMs ?? 6);
  const gpsErrorMeters = Math.max(0, params.gpsErrorMeters ?? 4);
  const rng = createMulberry32(seed);

  const usableSensors = sensors.filter(
    (s) =>
      s.isOnline &&
      Number.isFinite(s.position.eastMeters) &&
      Number.isFinite(s.position.northMeters)
  );

  const terrainSpanE = terrain.cols * terrain.cellSizeMeters;
  const terrainSpanN = terrain.rows * terrain.cellSizeMeters;
  const loE = terrain.minEastMeters + terrainSpanE * 0.18;
  const hiE = terrain.minEastMeters + terrainSpanE * 0.82;
  const loN = terrain.minNorthMeters + terrainSpanN * 0.18;
  const hiN = terrain.minNorthMeters + terrainSpanN * 0.82;

  let sampleMinE = loE;
  let sampleMaxE = hiE;
  let sampleMinN = loN;
  let sampleMaxN = hiN;

  if (usableSensors.length >= 2) {
    let minSE = Infinity;
    let maxSE = -Infinity;
    let minSN = Infinity;
    let maxSN = -Infinity;
    for (const s of usableSensors) {
      if (s.position.eastMeters < minSE) minSE = s.position.eastMeters;
      if (s.position.eastMeters > maxSE) maxSE = s.position.eastMeters;
      if (s.position.northMeters < minSN) minSN = s.position.northMeters;
      if (s.position.northMeters > maxSN) maxSN = s.position.northMeters;
    }
    const spanE = maxSE - minSE;
    const spanN = maxSN - minSN;
    const midE = (minSE + maxSE) * 0.5;
    const midN = (minSN + maxSN) * 0.5;
    const halfE = spanE >= 150 ? spanE * 0.42 : 240;
    const halfN = spanN >= 150 ? spanN * 0.42 : 240;

    sampleMinE = Math.max(loE, midE - halfE);
    sampleMaxE = Math.min(hiE, midE + halfE);
    sampleMinN = Math.max(loN, midN - halfN);
    sampleMaxN = Math.min(hiN, midN + halfN);
    if (sampleMinE >= sampleMaxE) {
      sampleMinE = loE;
      sampleMaxE = hiE;
    }
    if (sampleMinN >= sampleMaxN) {
      sampleMinN = loN;
      sampleMaxN = hiN;
    }
  }

  // Pick a seeded blind hidden point inside the canyon preferring clear LOS to usable sensors
  let bestCandidate: LocalPointMeters | null = null;
  let bestClearCount = -1;
  const maxAttempts = 48;

  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const cand: LocalPointMeters = {
      eastMeters: Math.round((sampleMinE + rng() * (sampleMaxE - sampleMinE)) * 10) / 10,
      northMeters: Math.round((sampleMinN + rng() * (sampleMaxN - sampleMinN)) * 10) / 10,
    };

    const farEnough = usableSensors.every(
      (s) =>
        Math.hypot(cand.eastMeters - s.position.eastMeters, cand.northMeters - s.position.northMeters) >=
        55
    );
    if (!farEnough && attempt < maxAttempts - 1) continue;

    let clearCount = 0;
    for (const s of usableSensors) {
      const ray = raycastTerrainBarrier(terrain, cand, s.position);
      const heavilyOccluded =
        !ray.isLineOfSightClear && ray.maxObstructionMeters >= 30 && ray.diffractionLossDb >= 16;
      if (!heavilyOccluded) clearCount++;
    }

    if (clearCount > bestClearCount) {
      bestClearCount = clearCount;
      bestCandidate = cand;
    }
    if (clearCount === usableSensors.length) {
      break;
    }
  }

  const hiddenTruthPoint: LocalPointMeters = bestCandidate ?? {
    eastMeters: Math.round((sampleMinE + rng() * (sampleMaxE - sampleMinE)) * 10) / 10,
    northMeters: Math.round((sampleMinN + rng() * (sampleMaxN - sampleMinN)) * 10) / 10,
  };

  const baseEmissionUnixMs = 1_800_000_000_000 + (Math.abs(Math.trunc(seed)) % 86_400) * 1000;
  const detections: SyncAudioDetection[] = usableSensors.map((sensor) => {
    const trueTravelMs = predictAcousticTravelTimeMs(
      hiddenTruthPoint,
      sensor.position,
      weather,
      terrain
    );
    const jitterMs = clockJitterMs > 0 ? (rng() * 2 - 1) * clockJitterMs : 0;

    let reportedEast = sensor.position.eastMeters;
    let reportedNorth = sensor.position.northMeters;
    if (gpsErrorMeters > 0) {
      const angle = rng() * Math.PI * 2;
      const radius = Math.sqrt(rng()) * gpsErrorMeters;
      reportedEast = Math.round((reportedEast + Math.cos(angle) * radius) * 10) / 10;
      reportedNorth = Math.round((reportedNorth + Math.sin(angle) * radius) * 10) / 10;
    }

    const snrDb = Math.round((8.5 + rng() * 9.5) * 10) / 10;
    const confidenceNoul = Math.round((0.84 + rng() * 0.12) * 100) / 100;

    return {
      searcherId: sensor.id,
      position: {
        eastMeters: reportedEast,
        northMeters: reportedNorth,
      },
      arrivalUnixMs: baseEmissionUnixMs + trueTravelMs + jitterMs,
      snrDb,
      confidenceNoul,
    };
  });

  return { hiddenTruthPoint, detections };
}
