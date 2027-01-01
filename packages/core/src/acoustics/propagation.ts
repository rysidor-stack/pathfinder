import {
  cellIndexToLocalCenter,
  pointToCellIndex,
  raycastTerrainBarrier,
} from "../terrain/terrarium.js";
import type {
  AcousticEnvelope,
  LocalPointMeters,
  LostPersonBehaviorProfile,
  SearcherState,
  SwarmAssignment,
  TerrainGrid,
  WeatherConditions,
} from "../types.js";
import type { LostPersonDigitalTwin } from "../sar/ghostTwin.js";

/**
 * Speed of sound in dry air as a function of temperature (m/s):
 *   c(T) = 331.3 + 0.606 * T_C
 */
export function speedOfSoundMps(tempC: number): number {
  return 331.3 + 0.606 * tempC;
}

/**
 * Models local outdoor ambient noise floor (dB SPL) from baseline quiet terrain,
 * wind turbulence, and proximity to rushing creeks/waterways.
 */
export function estimateAmbientNoiseDb(
  terrain: TerrainGrid,
  point: LocalPointMeters,
  weather: WeatherConditions
): number {
  const cell = pointToCellIndex(terrain, point.eastMeters, point.northMeters);
  const creekFactor = terrain.creekNoiseFactor[cell.index] ?? 0;
  // Wind rustle scales logarithmically with wind speed above ~2 m/s
  const windDb = weather.windSpeedMps > 1.5 ? 9.5 * Math.log2(weather.windSpeedMps / 1.5) : 0;
  // Rushing mountain creek adds up to ~34 dB broadband masking directly beside water
  const creekDb = creekFactor * 34;
  // Power-sum dB levels realistically (not naive linear sum)
  const pBase = 10 ** (weather.ambientNoiseBaseDb / 10);
  const pWind = windDb > 0 ? 10 ** ((weather.ambientNoiseBaseDb + windDb) / 10) : 0;
  const pCreek = creekDb > 0 ? 10 ** ((34 + creekDb) / 10) : 0;
  return Math.min(82, 10 * Math.log10(pBase + pWind + pCreek));
}

/**
 * Computes one-way outdoor sound pressure level (dB SPL) arriving at `receiver`
 * from a source at `sender` emitting `sourceLevelAt1mDb`:
 * - Spherical geometric spreading: 20 * log10(r)
 * - Atmospheric + canopy absorption
 * - Wind-gradient refraction asymmetry (upwind shadow zone vs. downwind ducting)
 * - 3D DEM ridge Fresnel diffraction (Maekawa formula)
 */
export function computeReceivedSoundLevelDb(params: {
  terrain: TerrainGrid;
  sender: LocalPointMeters;
  receiver: LocalPointMeters;
  sourceLevelAt1mDb: number;
  weather: WeatherConditions;
  ignoreWindForMutant?: boolean;
  ignoreTerrainForMutant?: boolean;
}): { receivedDb: number; diffractionLossDb: number; windDeltaDb: number } {
  const { terrain, sender, receiver, sourceLevelAt1mDb, weather } = params;
  const dx = receiver.eastMeters - sender.eastMeters;
  const dy = receiver.northMeters - sender.northMeters;
  const distMeters = Math.max(1, Math.hypot(dx, dy));

  // 1. Spherical spreading loss
  const spreadingLossDb = 20 * Math.log10(distMeters);

  // 2. Atmospheric & canopy absorption
  const midCell = pointToCellIndex(
    terrain,
    (sender.eastMeters + receiver.eastMeters) * 0.5,
    (sender.northMeters + receiver.northMeters) * 0.5
  );
  const canopy = terrain.canopyDensity[midCell.index] ?? 0.4;
  const absorptionLossDb = (0.006 + 0.028 * canopy) * distMeters;

  // 3. Wind-gradient refraction: project wind vector onto sender -> receiver unit vector
  let windDeltaDb = 0;
  if (!params.ignoreWindForMutant && weather.windSpeedMps > 0.25) {
    const windRad = ((90 - weather.windBlowingTowardDeg) * Math.PI) / 180;
    const windE = Math.cos(windRad) * weather.windSpeedMps;
    const windN = Math.sin(windRad) * weather.windSpeedMps;
    const parallelWindMps = (windE * dx + windN * dy) / distMeters; // >0 downwind, <0 upwind

    if (parallelWindMps < 0) {
      // Upwind acoustic shadow bends sound rays upward over receiver
      windDeltaDb = -Math.min(24, 0.042 * Math.abs(parallelWindMps) * distMeters ** 0.85);
    } else {
      // Downwind temperature/wind ducting refracts sound waves gently downward
      windDeltaDb = Math.min(6.5, 0.014 * parallelWindMps * distMeters ** 0.65);
    }
  }

  // 4. 3D DEM ridge Fresnel diffraction
  let diffractionLossDb = 0;
  if (!params.ignoreTerrainForMutant) {
    const ray = raycastTerrainBarrier(terrain, sender, receiver);
    diffractionLossDb = ray.diffractionLossDb;
  }

  const receivedDb =
    sourceLevelAt1mDb - spreadingLossDb - absorptionLossDb - diffractionLossDb + windDeltaDb;

  return { receivedDb, diffractionLossDb, windDeltaDb };
}

/**
 * Computes full 360-degree asymmetric TWO-WAY acoustic + visual detection envelope for a searcher:
 * - Uses searcher's LIVE phone-mic measuredAmbientDb if supplied (instant creek/wind calibration!)
 * - Computes calloutReach (searcher -> subject) AND replyReach (subject -> searcher, OPPOSITE wind!)
 * - Computes twoWayReach = min(calloutReach, replyReach) scaled by subject responsiveness
 * - Computes visual sweep radius (daylight/headlamp + canopy + clothing contrast)
 */
export function computeAcousticEnvelope(params: {
  terrain: TerrainGrid;
  searcher: SearcherState;
  weather: WeatherConditions;
  profile: LostPersonBehaviorProfile;
  useFamiliarVoiceCallout?: boolean;
  polarStepDeg?: number;
  maxRangeMeters?: number;
  ignoreWindForMutant?: boolean;
  ignoreTerrainForMutant?: boolean;
}): AcousticEnvelope {
  const { terrain, searcher, weather, profile } = params;
  const polarStepDeg = params.polarStepDeg ?? 15;
  const maxRangeMeters = params.maxRangeMeters ?? 550;
  const rayCount = Math.round(360 / polarStepDeg);

  const effectiveAmbientDb =
    typeof searcher.measuredAmbientDb === "number"
      ? searcher.measuredAmbientDb
      : estimateAmbientNoiseDb(terrain, searcher.position, weather);

  // Familiar voice broadcast (consented parent/spouse recording) boosts responsiveness for hiding kids/dementia
  const effectiveResponsiveness =
    params.useFamiliarVoiceCallout && profile.benefitsFromFamiliarVoice
      ? Math.min(0.88, profile.responsivenessProbability + 0.45)
      : profile.responsivenessProbability;

  const calloutReachMeters: number[] = [];
  const replyReachMeters: number[] = [];
  const twoWayReachMeters: number[] = [];

  const rangeStep = 15;

  for (let i = 0; i < rayCount; i++) {
    const bearingDeg = i * polarStepDeg;
    const mathRad = ((90 - bearingDeg) * Math.PI) / 180;
    const ux = Math.cos(mathRad);
    const uy = Math.sin(mathRad);

    let maxCallout = 0;
    let maxReply = 0;

    // Binary/step walk outward along ray
    for (let r = rangeStep; r <= maxRangeMeters; r += rangeStep) {
      const target: LocalPointMeters = {
        eastMeters: searcher.position.eastMeters + ux * r,
        northMeters: searcher.position.northMeters + uy * r,
      };
      const targetAmbientDb = estimateAmbientNoiseDb(terrain, target, weather);

      // Leg 1: Searcher shouts -> Subject hears
      const leg1 = computeReceivedSoundLevelDb({
        terrain,
        sender: searcher.position,
        receiver: target,
        sourceLevelAt1mDb: searcher.calloutSourceLevelDb,
        weather,
        ignoreWindForMutant: params.ignoreWindForMutant,
        ignoreTerrainForMutant: params.ignoreTerrainForMutant,
      });
      if (leg1.receivedDb >= targetAmbientDb + 6) {
        maxCallout = r;
      }

      // Leg 2: Subject replies -> Searcher hears (opposite direction = opposite wind vector!)
      const leg2 = computeReceivedSoundLevelDb({
        terrain,
        sender: target,
        receiver: searcher.position,
        sourceLevelAt1mDb: profile.replySourceLevelDb,
        weather,
        ignoreWindForMutant: params.ignoreWindForMutant,
        ignoreTerrainForMutant: params.ignoreTerrainForMutant,
      });
      if (leg2.receivedDb >= effectiveAmbientDb + searcher.detectionSnrThresholdDb) {
        maxReply = r;
      }

      if (r > maxCallout + 45 && r > maxReply + 45) break;
    }

    const twoWay = Math.min(maxCallout, maxReply) * effectiveResponsiveness;
    calloutReachMeters.push(maxCallout);
    replyReachMeters.push(maxReply);
    twoWayReachMeters.push(Math.round(twoWay * 10) / 10);
  }

  // Visual sweep radius (daylight -> headlamp cone transition + canopy + clothing contrast)
  const cell = pointToCellIndex(terrain, searcher.position.eastMeters, searcher.position.northMeters);
  const canopy = terrain.canopyDensity[cell.index] ?? 0.45;
  const lightBaseMeters = 16 + 34 * Math.max(0, Math.min(1, weather.daylightFraction)); // 16m headlamp -> 50m daylight
  const canopyFactor = 1 - 0.62 * canopy;
  const contrastFactor = 0.35 + 0.65 * profile.visualContrastFactor;
  const modalityBoost = searcher.modality === "mounted" ? 1.25 : searcher.modality === "drone" ? 1.6 : 1.0;
  const visualRadiusMeters = Math.max(
    6,
    Math.round(lightBaseMeters * canopyFactor * contrastFactor * modalityBoost * 10) / 10
  );

  // Mean effective detection radius across 360 deg (dominant of visual vs two-way acoustic per bearing)
  let sumEffectiveRadius = 0;
  for (let i = 0; i < rayCount; i++) {
    sumEffectiveRadius += Math.max(visualRadiusMeters, twoWayReachMeters[i] ?? 0);
  }
  const meanRadius = sumEffectiveRadius / rayCount;
  // Effective sweep width W ~ 1.65 * mean lateral detection radius (accounts for lateral-range curve rolloff)
  const effectiveSweepWidthMeters = Math.round(meanRadius * 1.65 * 10) / 10;

  return {
    searcherId: searcher.id,
    polarStepDeg,
    calloutReachMeters,
    replyReachMeters,
    twoWayReachMeters,
    visualRadiusMeters,
    effectiveSweepWidthMeters,
    effectiveAmbientDb: Math.round(effectiveAmbientDb * 10) / 10,
  };
}

/**
 * Dynamic Swarm Fan-Out & Spacing Optimizer:
 * - Assigns every connected searcher to non-overlapping high-POA sectors maximizing POS/minute
 * - Automatically deploys an Upwind-Caller + Downwind-Listener acoustic pair when wind >= 4.5 m/s
 *   and subject is responsive, exploiting wind refraction to double basin coverage
 * - Computes exact dynamic track spacing from live two-way acoustic/visual sweep widths
 */
export function optimizeSwarmAssignments(params: {
  terrain: TerrainGrid;
  twin: LostPersonDigitalTwin;
  searchers: SearcherState[];
  weather: WeatherConditions;
  profile: LostPersonBehaviorProfile;
  useFamiliarVoiceCallout?: boolean;
}): { assignments: SwarmAssignment[]; envelopes: AcousticEnvelope[] } {
  const { terrain, twin, searchers, weather, profile } = params;
  const envelopes = searchers.map((searcher) =>
    computeAcousticEnvelope({
      terrain,
      searcher,
      weather,
      profile,
      useFamiliarVoiceCallout: params.useFamiliarVoiceCallout,
    })
  );

  if (searchers.length === 0) {
    return { assignments: [], envelopes };
  }

  const assignments: SwarmAssignment[] = [];
  // Clone POA grid so greedy submodular allocation never double-assigns the same probability pocket
  const residualPoa = new Float64Array(twin.poaGrid);
  const strongWind = weather.windSpeedMps >= 4.5 && profile.responsivenessProbability >= 0.45;
  const windRad = ((90 - weather.windBlowingTowardDeg) * Math.PI) / 180;
  const windUx = Math.cos(windRad);
  const windUy = Math.sin(windRad);

  // Pair first two foot/mounted searchers as Upwind Caller + Downwind Listener across peak hotspot in strong wind
  const pairedIds = new Set<string>();
  if (strongWind && searchers.length >= 2) {
    const topHotspot = twin.getHotspots(1)[0];
    if (topHotspot) {
      const s0 = searchers[0]!;
      const s1 = searchers[1]!;
      const e0 = envelopes[0]!;
      const e1 = envelopes[1]!;
      const avgSpacing = Math.max(
        25,
        Math.round(Math.min(e0.effectiveSweepWidthMeters, e1.effectiveSweepWidthMeters) * 0.88)
      );
      const standoff = Math.min(180, Math.max(60, avgSpacing * 0.85));

      const upwindTarget: LocalPointMeters = {
        eastMeters: topHotspot.point.eastMeters - windUx * standoff,
        northMeters: topHotspot.point.northMeters - windUy * standoff,
      };
      const downwindTarget: LocalPointMeters = {
        eastMeters: topHotspot.point.eastMeters + windUx * standoff,
        northMeters: topHotspot.point.northMeters + windUy * standoff,
      };

      assignments.push({
        searcherId: s0.id,
        role: "upwind_caller",
        targetPoint: upwindTarget,
        recommendedBearingDeg: computeBearingDeg(s0.position, upwindTarget),
        recommendedSpacingMeters: avgSpacing,
        expectedPosGain: topHotspot.poa * 0.65,
        rationale: `Wind ${weather.windSpeedMps.toFixed(1)} m/s: deploy upwind of top basin so callout carries downwind across target pocket.`,
      });
      assignments.push({
        searcherId: s1.id,
        role: "downwind_listener",
        targetPoint: downwindTarget,
        recommendedBearingDeg: computeBearingDeg(s1.position, downwindTarget),
        recommendedSpacingMeters: avgSpacing,
        expectedPosGain: topHotspot.poa * 0.65,
        rationale: `Paired downwind acoustic catcher (${Math.round(standoff * 2)}m across basin) to hear weak upwind replies carried on the wind.`,
      });

      pairedIds.add(s0.id);
      pairedIds.add(s1.id);
      discountResidualAround(terrain, residualPoa, topHotspot.point, Math.max(120, avgSpacing));
    }
  }

  for (let i = 0; i < searchers.length; i++) {
    const searcher = searchers[i]!;
    if (pairedIds.has(searcher.id)) continue;
    const env = envelopes[i]!;

    // Find highest POS-per-travel-time cell remaining in residualPoa
    let bestScore = -1;
    let bestIdx = 0;
    let bestPoa = 0;

    for (let idx = 0; idx < residualPoa.length; idx++) {
      const poa = residualPoa[idx] ?? 0;
      if (poa < 1e-6) continue;
      const pt = cellIndexToLocalCenter(terrain, idx);
      const dist = Math.hypot(pt.eastMeters - searcher.position.eastMeters, pt.northMeters - searcher.position.northMeters);
      const travelPenaltyMin = 2 + dist / Math.max(0.8, searcher.speedMps * 60);
      const score = poa / Math.sqrt(travelPenaltyMin);
      if (score > bestScore) {
        bestScore = score;
        bestIdx = idx;
        bestPoa = poa;
      }
    }

    const target = cellIndexToLocalCenter(terrain, bestIdx);
    const spacingMeters = Math.max(20, Math.round(env.effectiveSweepWidthMeters * 0.85));

    assignments.push({
      searcherId: searcher.id,
      role: "sweeper",
      targetPoint: target,
      recommendedBearingDeg: computeBearingDeg(searcher.position, target),
      recommendedSpacingMeters: spacingMeters,
      expectedPosGain: bestPoa,
      rationale: `Sweep peak residual POA sector with ${spacingMeters}m track spacing (ambient ${env.effectiveAmbientDb} dB, visual ${env.visualRadiusMeters}m).`,
    });

    discountResidualAround(terrain, residualPoa, target, Math.max(90, spacingMeters));
  }

  return { assignments, envelopes };
}

function discountResidualAround(
  terrain: TerrainGrid,
  residualPoa: Float64Array,
  center: LocalPointMeters,
  radiusMeters: number
): void {
  const cCell = pointToCellIndex(terrain, center.eastMeters, center.northMeters);
  const rCells = Math.ceil(radiusMeters / terrain.cellSizeMeters);
  for (let dr = -rCells; dr <= rCells; dr++) {
    for (let dc = -rCells; dc <= rCells; dc++) {
      const r = cCell.row + dr;
      const c = cCell.col + dc;
      if (r < 0 || r >= terrain.rows || c < 0 || c >= terrain.cols) continue;
      const idx = r * terrain.cols + c;
      const pt = cellIndexToLocalCenter(terrain, idx);
      const d = Math.hypot(pt.eastMeters - center.eastMeters, pt.northMeters - center.northMeters);
      if (d <= radiusMeters) {
        residualPoa[idx] = (residualPoa[idx] ?? 0) * (0.15 + 0.85 * (d / radiusMeters));
      }
    }
  }
}

export function computeBearingDeg(from: LocalPointMeters, to: LocalPointMeters): number {
  const dx = to.eastMeters - from.eastMeters;
  const dy = to.northMeters - from.northMeters;
  const deg = (Math.atan2(dx, dy) * 180) / Math.PI;
  return Math.round(((deg + 360) % 360) * 10) / 10;
}
