import {
  cellIndexToLocalCenter,
  pointToCellIndex,
  raycastTerrainBarrier,
} from "../terrain/terrarium.js";
import type {
  AcousticCooperationGrid,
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

function getEffectiveSearcherAmbientDb(
  terrain: TerrainGrid,
  searcher: SearcherState,
  weather: WeatherConditions
): number {
  return typeof searcher.measuredAmbientDb === "number" &&
    Number.isFinite(searcher.measuredAmbientDb)
    ? searcher.measuredAmbientDb
    : estimateAmbientNoiseDb(terrain, searcher.position, weather);
}

/**
 * Exact acoustic audibility predicate using `computeReceivedSoundLevelDb` with an
 * airtight mathematical upper-bound short-circuit (zero approximation error because
 * windDeltaDb <= 6.5 and diffractionLossDb >= 0 in `computeReceivedSoundLevelDb`).
 */
function canHearAcousticSignal(
  terrain: TerrainGrid,
  sender: LocalPointMeters,
  receiver: LocalPointMeters,
  sourceLevelAt1mDb: number,
  thresholdDb: number,
  weather: WeatherConditions
): boolean {
  const dx = receiver.eastMeters - sender.eastMeters;
  const dy = receiver.northMeters - sender.northMeters;
  const distMeters = Math.max(1, Math.hypot(dx, dy));
  const midCell = pointToCellIndex(
    terrain,
    (sender.eastMeters + receiver.eastMeters) * 0.5,
    (sender.northMeters + receiver.northMeters) * 0.5
  );
  const canopy = terrain.canopyDensity[midCell.index] ?? 0.4;
  const maxWindBoost = weather.windSpeedMps > 0.25 ? 6.5 : 0;
  const maxPossibleDb =
    sourceLevelAt1mDb -
    20 * Math.log10(distMeters) -
    (0.006 + 0.028 * canopy) * distMeters +
    maxWindBoost;
  if (maxPossibleDb + 1e-9 < thresholdDb) {
    return false;
  }

  const { receivedDb } = computeReceivedSoundLevelDb({
    terrain,
    sender,
    receiver,
    sourceLevelAt1mDb,
    weather,
  });
  return receivedDb >= thresholdDb;
}

function computeSearcherOneWayMasks(params: {
  terrain: TerrainGrid;
  searcher: SearcherState;
  weather: WeatherConditions;
  profile: LostPersonBehaviorProfile;
  cellCenters: LocalPointMeters[];
  subjectAmbientByCell: Float64Array;
}): { callMask: Uint8Array; replyMask: Uint8Array } {
  const { terrain, searcher, weather, profile, cellCenters, subjectAmbientByCell } = params;
  const cellCount = terrain.cols * terrain.rows;
  const callMask = new Uint8Array(cellCount);
  const replyMask = new Uint8Array(cellCount);

  if (!searcher.isOnline) {
    return { callMask, replyMask };
  }

  const searcherAmbientDb = getEffectiveSearcherAmbientDb(terrain, searcher, weather);
  const replyThresholdDb = searcherAmbientDb + searcher.detectionSnrThresholdDb;

  for (let c = 0; c < cellCount; c++) {
    const cellPt = cellCenters[c]!;
    const callThresholdDb = (subjectAmbientByCell[c] ?? 0) + 4;
    if (
      canHearAcousticSignal(
        terrain,
        searcher.position,
        cellPt,
        searcher.calloutSourceLevelDb,
        callThresholdDb,
        weather
      )
    ) {
      callMask[c] = 1;
    }

    if (
      canHearAcousticSignal(
        terrain,
        cellPt,
        searcher.position,
        profile.replySourceLevelDb,
        replyThresholdDb,
        weather
      )
    ) {
      replyMask[c] = 1;
    }
  }

  return { callMask, replyMask };
}

function buildCooperationGridFromMasks(params: {
  caller: SearcherState;
  listener: SearcherState;
  poaGrid: Float64Array;
  callerCallMask: Uint8Array;
  callerReplyMask: Uint8Array;
  listenerCallMask: Uint8Array;
  listenerReplyMask: Uint8Array;
  cellCount: number;
}): AcousticCooperationGrid {
  const {
    caller,
    listener,
    poaGrid,
    callerCallMask,
    callerReplyMask,
    listenerCallMask,
    listenerReplyMask,
    cellCount,
  } = params;

  const callerCoverageMask = new Array<number>(cellCount);
  const listenerReplyMaskOut = new Array<number>(cellCount);
  const soloTwoWayMask = new Array<number>(cellCount);
  const additionalPairedMask = new Array<number>(cellCount);

  let soloPoaMass = 0;
  let pairedTotalPoaMass = 0;
  let additionalPairedPoaMass = 0;

  for (let c = 0; c < cellCount; c++) {
    const cI = callerCallMask[c] === 1;
    const rI = callerReplyMask[c] === 1;
    const cJ = listenerCallMask[c] === 1;
    const rJ = listenerReplyMask[c] === 1;

    const soloI = cI && rI;
    const soloJ = cJ && rJ;
    const soloTwoWay = soloI || soloJ;
    const pairedSplit = cI && rJ;
    const additionalPaired = pairedSplit && !soloTwoWay;

    callerCoverageMask[c] = cI ? 1 : 0;
    listenerReplyMaskOut[c] = rJ ? 1 : 0;
    soloTwoWayMask[c] = soloTwoWay ? 1 : 0;
    additionalPairedMask[c] = additionalPaired ? 1 : 0;

    const poa = poaGrid[c] ?? 0;
    if (soloTwoWay) {
      soloPoaMass += poa;
    }
    if (pairedSplit || soloTwoWay) {
      pairedTotalPoaMass += poa;
    }
    if (additionalPaired) {
      additionalPairedPoaMass += poa;
    }
  }

  return {
    callerId: caller.id,
    listenerId: listener.id,
    callerCallsign: caller.callsign,
    listenerCallsign: listener.callsign,
    callerCoverageMask,
    listenerReplyMask: listenerReplyMaskOut,
    soloTwoWayMask,
    additionalPairedMask,
    soloPoaMass,
    pairedTotalPoaMass,
    additionalPairedPoaMass,
    computedAtUnixMs: Date.now(),
  };
}

/**
 * Computes exact grid-wide split acoustic cooperation between an ordered `(caller, listener)` pair:
 * - Respects full wind refraction asymmetry and 3D DEM ridge diffraction via `computeReceivedSoundLevelDb`
 * - Offline searchers immediately yield zero masks and zero POA masses
 * - Separates cells reachable by either solo searcher (`soloTwoWayMask`) from cells unlocked ONLY by
 *   split `caller -> subject -> listener` cooperation (`additionalPairedMask`).
 */
export function computeSplitAcousticCooperation(params: {
  terrain: TerrainGrid;
  poaGrid: Float64Array;
  caller: SearcherState;
  listener: SearcherState;
  weather: WeatherConditions;
  profile: LostPersonBehaviorProfile;
  useFamiliarVoiceCallout?: boolean;
}): AcousticCooperationGrid {
  const { terrain, poaGrid, caller, listener, weather, profile } = params;
  const cellCount = terrain.cols * terrain.rows;

  if (!caller.isOnline || !listener.isOnline) {
    return {
      callerId: caller.id,
      listenerId: listener.id,
      callerCallsign: caller.callsign,
      listenerCallsign: listener.callsign,
      callerCoverageMask: new Array<number>(cellCount).fill(0),
      listenerReplyMask: new Array<number>(cellCount).fill(0),
      soloTwoWayMask: new Array<number>(cellCount).fill(0),
      additionalPairedMask: new Array<number>(cellCount).fill(0),
      soloPoaMass: 0,
      pairedTotalPoaMass: 0,
      additionalPairedPoaMass: 0,
      computedAtUnixMs: Date.now(),
    };
  }

  const callerAmbientDb = getEffectiveSearcherAmbientDb(terrain, caller, weather);
  const listenerAmbientDb = getEffectiveSearcherAmbientDb(terrain, listener, weather);
  const callerReplyThresholdDb = callerAmbientDb + caller.detectionSnrThresholdDb;
  const listenerReplyThresholdDb = listenerAmbientDb + listener.detectionSnrThresholdDb;

  const callerCoverageMask = new Array<number>(cellCount);
  const listenerReplyMask = new Array<number>(cellCount);
  const soloTwoWayMask = new Array<number>(cellCount);
  const additionalPairedMask = new Array<number>(cellCount);

  let soloPoaMass = 0;
  let pairedTotalPoaMass = 0;
  let additionalPairedPoaMass = 0;

  for (let c = 0; c < cellCount; c++) {
    const cellPt = cellIndexToLocalCenter(terrain, c);
    const subjectAmbientDb = estimateAmbientNoiseDb(terrain, cellPt, weather);
    const callThresholdDb = subjectAmbientDb + 4;

    const cI = canHearAcousticSignal(
      terrain,
      caller.position,
      cellPt,
      caller.calloutSourceLevelDb,
      callThresholdDb,
      weather
    );
    const rJ = canHearAcousticSignal(
      terrain,
      cellPt,
      listener.position,
      profile.replySourceLevelDb,
      listenerReplyThresholdDb,
      weather
    );

    // Exact short-circuit for solo checks: Solo_i requires C_i, Solo_j requires R_j
    const soloI =
      cI &&
      canHearAcousticSignal(
        terrain,
        cellPt,
        caller.position,
        profile.replySourceLevelDb,
        callerReplyThresholdDb,
        weather
      );
    const soloJ =
      !soloI &&
      rJ &&
      canHearAcousticSignal(
        terrain,
        listener.position,
        cellPt,
        listener.calloutSourceLevelDb,
        callThresholdDb,
        weather
      );

    const soloTwoWay = soloI || soloJ;
    const pairedSplit = cI && rJ;
    const additionalPaired = pairedSplit && !soloTwoWay;

    callerCoverageMask[c] = cI ? 1 : 0;
    listenerReplyMask[c] = rJ ? 1 : 0;
    soloTwoWayMask[c] = soloTwoWay ? 1 : 0;
    additionalPairedMask[c] = additionalPaired ? 1 : 0;

    const poa = poaGrid[c] ?? 0;
    if (soloTwoWay) {
      soloPoaMass += poa;
    }
    if (pairedSplit || soloTwoWay) {
      pairedTotalPoaMass += poa;
    }
    if (additionalPaired) {
      additionalPairedPoaMass += poa;
    }
  }

  return {
    callerId: caller.id,
    listenerId: listener.id,
    callerCallsign: caller.callsign,
    listenerCallsign: listener.callsign,
    callerCoverageMask,
    listenerReplyMask,
    soloTwoWayMask,
    additionalPairedMask,
    soloPoaMass,
    pairedTotalPoaMass,
    additionalPairedPoaMass,
    computedAtUnixMs: Date.now(),
  };
}

/**
 * Evaluates all ordered pairs of ONLINE searchers and returns the split-cooperation grid
 * maximizing `additionalPairedPoaMass` (tie-breaking by `pairedTotalPoaMass`).
 * Returns `null` when fewer than 2 online searchers are available.
 */
export function findBestCooperativePair(params: {
  terrain: TerrainGrid;
  poaGrid: Float64Array;
  searchers: SearcherState[];
  weather: WeatherConditions;
  profile: LostPersonBehaviorProfile;
  useFamiliarVoiceCallout?: boolean;
}): AcousticCooperationGrid | null {
  const { terrain, poaGrid, searchers, weather, profile } = params;
  const onlineSearchers = searchers.filter((s) => s.isOnline);
  if (onlineSearchers.length < 2) {
    return null;
  }

  const cellCount = terrain.cols * terrain.rows;
  const cellCenters = new Array<LocalPointMeters>(cellCount);
  const subjectAmbientByCell = new Float64Array(cellCount);
  for (let c = 0; c < cellCount; c++) {
    const pt = cellIndexToLocalCenter(terrain, c);
    cellCenters[c] = pt;
    subjectAmbientByCell[c] = estimateAmbientNoiseDb(terrain, pt, weather);
  }

  const perSearcherMasks = onlineSearchers.map((searcher) =>
    computeSearcherOneWayMasks({
      terrain,
      searcher,
      weather,
      profile,
      cellCenters,
      subjectAmbientByCell,
    })
  );

  let bestPair: {
    i: number;
    j: number;
    additionalPairedPoaMass: number;
    pairedTotalPoaMass: number;
  } | null = null;

  const EPS = 1e-12;
  for (let i = 0; i < onlineSearchers.length; i++) {
    const mI = perSearcherMasks[i]!;
    for (let j = 0; j < onlineSearchers.length; j++) {
      if (i === j) continue;
      const mJ = perSearcherMasks[j]!;

      let pairedTotalPoaMass = 0;
      let additionalPairedPoaMass = 0;

      for (let c = 0; c < cellCount; c++) {
        const poa = poaGrid[c] ?? 0;
        if (poa <= 0) continue;
        const cI = mI.callMask[c] === 1;
        const rI = mI.replyMask[c] === 1;
        const cJ = mJ.callMask[c] === 1;
        const rJ = mJ.replyMask[c] === 1;
        const soloTwoWay = (cI && rI) || (cJ && rJ);
        const pairedSplit = cI && rJ;
        if (pairedSplit || soloTwoWay) {
          pairedTotalPoaMass += poa;
          if (pairedSplit && !soloTwoWay) {
            additionalPairedPoaMass += poa;
          }
        }
      }

      if (
        bestPair === null ||
        additionalPairedPoaMass > bestPair.additionalPairedPoaMass + EPS ||
        (Math.abs(additionalPairedPoaMass - bestPair.additionalPairedPoaMass) <= EPS &&
          pairedTotalPoaMass > bestPair.pairedTotalPoaMass + EPS)
      ) {
        bestPair = { i, j, additionalPairedPoaMass, pairedTotalPoaMass };
      }
    }
  }

  if (bestPair === null) {
    return null;
  }

  const mCaller = perSearcherMasks[bestPair.i]!;
  const mListener = perSearcherMasks[bestPair.j]!;
  return buildCooperationGridFromMasks({
    caller: onlineSearchers[bestPair.i]!,
    listener: onlineSearchers[bestPair.j]!,
    poaGrid,
    callerCallMask: mCaller.callMask,
    callerReplyMask: mCaller.replyMask,
    listenerCallMask: mListener.callMask,
    listenerReplyMask: mListener.replyMask,
    cellCount,
  });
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

  const indexedSearchers = searchers.map((searcher, index) => ({
    searcher,
    envelope: envelopes[index]!,
    index,
  }));

  // Priority comparator: online before offline, real human phones (!isSimulated) before simulated teams
  const comparePriority = (
    a: (typeof indexedSearchers)[number],
    b: (typeof indexedSearchers)[number]
  ): number => {
    const onlineDelta = Number(!a.searcher.isOnline) - Number(!b.searcher.isOnline);
    if (onlineDelta !== 0) return onlineDelta;
    const simDelta = Number(Boolean(a.searcher.isSimulated)) - Number(Boolean(b.searcher.isSimulated));
    if (simDelta !== 0) return simDelta;
    return a.index - b.index;
  };

  // Pair first two eligible ONLINE searchers (real phones prioritized ahead of simulated teams)
  // as Upwind Caller + Downwind Listener across peak hotspot in strong wind.
  // Offline searchers are NEVER selected for the upwind/downwind acoustic pair.
  const eligiblePairPool = indexedSearchers
    .filter((entry) => entry.searcher.isOnline)
    .sort(comparePriority);

  const pairedIds = new Set<string>();
  if (strongWind && eligiblePairPool.length >= 2) {
    const topHotspot = twin.getHotspots(1)[0];
    if (topHotspot) {
      const s0 = eligiblePairPool[0]!.searcher;
      const s1 = eligiblePairPool[1]!.searcher;
      const e0 = eligiblePairPool[0]!.envelope;
      const e1 = eligiblePairPool[1]!.envelope;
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

  const prioritizedRemaining = [...indexedSearchers].sort(comparePriority);
  for (const { searcher, envelope: env } of prioritizedRemaining) {
    if (pairedIds.has(searcher.id)) continue;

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
