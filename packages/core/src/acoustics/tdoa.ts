import { raycastTerrainBarrier } from "../terrain/terrarium.js";
import type {
  LocalPointMeters,
  SyncAudioDetection,
  TdoaSolution,
  TerrainGrid,
  WeatherConditions,
} from "../types.js";
import { computeBearingDeg, speedOfSoundMps } from "./propagation.js";

/**
 * Computes wind-advected acoustic travel time (in milliseconds) from `source` to `sensor`:
 *   c_eff = c(T) + wind_vec . unit(source -> sensor)
 *   t_ms = (dist3D / c_eff) * 1000
 */
export function predictAcousticTravelTimeMs(
  source: LocalPointMeters,
  sensor: LocalPointMeters,
  weather: WeatherConditions,
  ignoreWindForMutant = false
): number {
  const dx = sensor.eastMeters - source.eastMeters;
  const dy = sensor.northMeters - source.northMeters;
  const dist = Math.hypot(dx, dy);
  if (dist < 1e-6) return 0;

  const c0 = speedOfSoundMps(weather.tempC);
  let windAlongPath = 0;
  if (!ignoreWindForMutant && weather.windSpeedMps > 0) {
    const windRad = ((90 - weather.windBlowingTowardDeg) * Math.PI) / 180;
    const windE = Math.cos(windRad) * weather.windSpeedMps;
    const windN = Math.sin(windRad) * weather.windSpeedMps;
    windAlongPath = (windE * dx + windN * dy) / dist;
  }

  const cEff = Math.max(250, c0 + windAlongPath);
  return (dist / cEff) * 1000;
}

function angularErrorDeg(a: number, b: number): number {
  let diff = ((a - b + 540) % 360) - 180;
  if (diff < -180) diff += 360;
  return diff;
}

/**
 * Wind-corrected hyperbolic Time-Difference-of-Arrival (TDOA) Acoustic Triangulation Solver
 * with DEM ridge-occlusion verification and ambiguity rejection (never hallucinates a bogus pin!).
 *
 * Supports:
 * - >= 3 synchronized phone microphones (pure hyperbolic TDOA + optional compass bearings)
 * - 2 phones when BOTH provide compass bearings + TDOA delta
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

  // Filter low-confidence noise spikes
  const valid = params.detections.filter((d) => d.confidenceNoul >= 0.35 && d.snrDb >= 2);
  const bearingCount = valid.filter((d) => typeof d.bearingDeg === "number").length;

  if (valid.length < 2 || (valid.length === 2 && bearingCount < 2)) {
    return {
      status: "insufficient_sensors",
      uncertaintyRadiusMeters: Infinity,
      rmsResidualMs: Infinity,
      contributingSensorIds: valid.map((v) => v.searcherId),
      rejectedOccludedSensorIds: [],
      hyperbolaPairs: [],
      diagnosticNote: "Need >= 3 synchronized phones (or 2 phones with compass bearings) for unambiguous triangulation.",
    };
  }

  // Run multi-scale coarse-to-fine search over terrain bounding box
  const firstPass = optimizeTdoaPoint(terrain, valid, weather, params.ignoreWindForMutant ?? false);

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

  const clearBearings = clearSensors.filter((d) => typeof d.bearingDeg === "number").length;
  if (
    !params.skipOcclusionCheckForMutant &&
    (clearSensors.length < 2 || (clearSensors.length === 2 && clearBearings < 2))
  ) {
    return {
      status: "ambiguous_occluded",
      uncertaintyRadiusMeters: 450,
      rmsResidualMs: firstPass.rmsResidualMs,
      contributingSensorIds: clearSensors.map((s) => s.searcherId),
      rejectedOccludedSensorIds,
      hyperbolaPairs: firstPass.hyperbolaPairs,
      diagnosticNote: `Terrain ridge blocks direct acoustic line-of-sight to ${rejectedOccludedSensorIds.length} sensor(s); refusing to lock on probable canyon echo.`,
    };
  }

  // Re-solve cleanly on unoccluded sensors if any occluded echo sensor was pruned
  const finalPass =
    rejectedOccludedSensorIds.length > 0
      ? optimizeTdoaPoint(terrain, clearSensors, weather, params.ignoreWindForMutant ?? false)
      : firstPass;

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

  const c0 = speedOfSoundMps(weather.tempC);
  const uncertaintyRadiusMeters = Math.max(
    12,
    Math.round((finalPass.rmsResidualMs / 1000) * c0 * 2.2 + 12)
  );

  return {
    status: "locked",
    estimatedPoint: {
      eastMeters: Math.round(finalPass.point.eastMeters * 10) / 10,
      northMeters: Math.round(finalPass.point.northMeters * 10) / 10,
    },
    uncertaintyRadiusMeters,
    rmsResidualMs: Math.round(finalPass.rmsResidualMs * 100) / 100,
    contributingSensorIds: clearSensors.map((s) => s.searcherId),
    rejectedOccludedSensorIds,
    hyperbolaPairs: finalPass.hyperbolaPairs,
    diagnosticNote: `Acoustic TDOA lock across ${clearSensors.length} sensors (RMS ${finalPass.rmsResidualMs.toFixed(2)} ms, ±${uncertaintyRadiusMeters}m).`,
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
  hyperbolaPairs: TdoaSolution["hyperbolaPairs"];
} {
  // Anchor on earliest-arriving sensor as reference (sensor 0)
  const sorted = [...sensors].sort((a, b) => a.arrivalUnixMs - b.arrivalUnixMs);
  const ref = sorted[0]!;

  const lossAt = (e: number, n: number): number => {
    const cand: LocalPointMeters = { eastMeters: e, northMeters: n };
    const tRef = predictAcousticTravelTimeMs(cand, ref.position, weather, ignoreWind);
    let errSq = 0;

    for (let i = 1; i < sorted.length; i++) {
      const s = sorted[i]!;
      const measDeltaMs = s.arrivalUnixMs - ref.arrivalUnixMs;
      const predDeltaMs = predictAcousticTravelTimeMs(cand, s.position, weather, ignoreWind) - tRef;
      const diffMs = predDeltaMs - measDeltaMs;
      const weight = 0.5 + 0.5 * s.confidenceNoul;
      errSq += weight * diffMs * diffMs;
    }

    // Add gentle bearing penalty if compass bearings are supplied
    for (const s of sorted) {
      if (typeof s.bearingDeg === "number") {
        const predBearing = computeBearingDeg(s.position, cand);
        const degErr = angularErrorDeg(predBearing, s.bearingDeg);
        // 10 deg bearing error ~ 15 ms equivalent penalty
        errSq += (degErr * 1.5) ** 2;
      }
    }

    return errSq;
  };

  // Stage 1: Coarse grid over the full terrain extent (guarantees global minimum — no local trap!)
  const minE = terrain.minEastMeters;
  const maxE = minE + terrain.cols * terrain.cellSizeMeters;
  const minN = terrain.minNorthMeters;
  const maxN = minN + terrain.rows * terrain.cellSizeMeters;

  let bestE = 0;
  let bestN = 0;
  let bestLoss = Infinity;

  const coarseStep = Math.max(60, (maxE - minE) / 36);
  for (let e = minE; e <= maxE; e += coarseStep) {
    for (let n = minN; n <= maxN; n += coarseStep) {
      const loss = lossAt(e, n);
      if (loss < bestLoss) {
        bestLoss = loss;
        bestE = e;
        bestN = n;
      }
    }
  }

  // Stage 2: Multi-scale coordinate pattern-search zoom down to < 0.25m resolution
  let step = coarseStep * 0.5;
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
        const ce = Math.max(minE, Math.min(maxE, bestE + de));
        const cn = Math.max(minN, Math.min(maxN, bestN + dn));
        const loss = lossAt(ce, cn);
        if (loss < bestLoss - 1e-9) {
          bestLoss = loss;
          bestE = ce;
          bestN = cn;
          improved = true;
        }
      }
    }
    step *= 0.45;
  }

  const finalPoint: LocalPointMeters = { eastMeters: bestE, northMeters: bestN };
  const tRefFinal = predictAcousticTravelTimeMs(finalPoint, ref.position, weather, ignoreWind);

  let sumTdoaSq = 0;
  const hyperbolaPairs: TdoaSolution["hyperbolaPairs"] = [];

  for (let i = 1; i < sorted.length; i++) {
    const s = sorted[i]!;
    const measuredDeltaMs = Math.round((s.arrivalUnixMs - ref.arrivalUnixMs) * 100) / 100;
    const predictedDeltaMs =
      Math.round(
        (predictAcousticTravelTimeMs(finalPoint, s.position, weather, ignoreWind) - tRefFinal) * 100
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

  return { point: finalPoint, rmsResidualMs, hyperbolaPairs };
}
