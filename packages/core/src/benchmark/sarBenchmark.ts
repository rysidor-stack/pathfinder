import {
  computeAcousticEnvelope,
  computeReceivedSoundLevelDb,
  optimizeSwarmAssignments,
} from "../acoustics/propagation.js";
import { evaluateAndApplyClueFirewall } from "../clues/firewall.js";
import { LOST_PERSON_PROFILES } from "../sar/profiles.js";
import { LostPersonDigitalTwin, createSeededRng } from "../sar/ghostTwin.js";
import {
  cellIndexToLocalCenter,
  createSyntheticCanyonTerrain,
  pointToCellIndex,
  sampleElevationMeters,
} from "../terrain/terrarium.js";
import type {
  FieldClueAssessment,
  LocalPointMeters,
  LostPersonBehaviorProfile,
  SearcherState,
  SubjectCategory,
  TerrainGrid,
  WeatherConditions,
} from "../types.js";

export type BenchmarkStrategyId =
  | "expanding_circles"
  | "static_grid"
  | "naive_unfiltered"
  | "no_paired_acoustics"
  | "pathfinder_100x";

export interface PairedProportionDiffCi {
  diffPts: number;
  ci95LowPts: number;
  ci95HighPts: number;
}

export interface StrategyBenchmarkMetrics {
  strategyId: BenchmarkStrategyId;
  label: string;
  missionsRun: number;
  foundBeforeDarknessCount: number;
  beforeDarknessFindRatePct: number;
  unfoundCount: number;
  medianTimeToFindMin: number;
  medianTimeToFindAmongFoundMin: number | null;
  meanTimeToFindMin: number;
  decoyFixationRatePct: number;
  meanCumulativePosAt90Min: number;
  pairedDiffVsCirclesPts: number;
  pairedCi95LowPts: number;
  pairedCi95HighPts: number;
  pairedDiffVsNaivePts: number;
  pairedNaiveCi95LowPts: number;
  pairedNaiveCi95HighPts: number;
}

export interface SarBenchmarkReport {
  generatedAtIso: string;
  missionsPerStrategy: number;
  terrainSource: string;
  horizonMinutes: number;
  isFairMatchedAblation: true;
  strategies: StrategyBenchmarkMetrics[];
  headlineSpeedupPct: number;
  headlineBeforeDarkGainPts: number;
  pairedDiffVsCirclesPts: number;
  pairedCi95LowPts: number;
  pairedCi95HighPts: number;
  pairedDiffVsNaivePts: number;
  pairedNaiveCi95LowPts: number;
  pairedNaiveCi95HighPts: number;
}

/** Shared physical acoustic constants — strictly identical across ALL 5 arms. */
const SHARED_CREEK_NOISE_COEFF_DB = 18;
const SHARED_WIND_NOISE_COEFF_DB_PER_MPS = 1.2;
const SHARED_MAX_ACOUSTIC_RANGE_METERS = 500;

interface TrackedSubjectSample {
  eastMeters: number;
  northMeters: number;
  exited: boolean;
}

interface TrackedTwinLike {
  getTrackedAgentPosition?: (agentIndex: number) => {
    eastMeters: number;
    northMeters: number;
    exited?: boolean;
  } | null;
}

function round1(v: number): number {
  const r = Math.round(v * 10) / 10;
  return r === 0 ? 0 : r;
}

function computeMedian(sortedValues: number[]): number {
  if (sortedValues.length === 0) return 0;
  const mid = Math.floor(sortedValues.length / 2);
  return sortedValues.length % 2 === 0
    ? ((sortedValues[mid - 1] ?? 0) + (sortedValues[mid] ?? 0)) / 2
    : (sortedValues[mid] ?? 0);
}

/**
 * Computes exact matched-pair difference in binary before-darkness find rate plus
 * Agresti-Min (Wald-adjusted) 95% confidence interval on discordant pairs (n10, n01).
 */
function computePairedBinaryDiffCi95(
  outcomesA: boolean[],
  outcomesB: boolean[]
): PairedProportionDiffCi {
  const n = Math.min(outcomesA.length, outcomesB.length);
  if (n === 0) {
    return { diffPts: 0, ci95LowPts: 0, ci95HighPts: 0 };
  }

  let n10 = 0; // A found, B missed
  let n01 = 0; // A missed, B found
  for (let i = 0; i < n; i++) {
    const a = outcomesA[i] === true;
    const b = outcomesB[i] === true;
    if (a && !b) n10++;
    else if (!a && b) n01++;
  }

  const rawDiff = (n10 - n01) / n;
  const diffPts = round1(rawDiff * 100);

  if (outcomesA === outcomesB) {
    return { diffPts: 0, ci95LowPts: 0, ci95HighPts: 0 };
  }

  // Agresti-Min (2005) plus-2 adjustment (adds 0.5 to each cell of the 2x2 matched table)
  const nAdj = n + 2;
  const n10Adj = n10 + 0.5;
  const n01Adj = n01 + 0.5;
  const dAdj = (n10Adj - n01Adj) / nAdj;
  const varAdj = Math.max(0, ((n10Adj + n01Adj) / nAdj - dAdj * dAdj) / nAdj);
  const halfWidth = 1.96 * Math.sqrt(varAdj);

  const low = Math.max(-1, dAdj - halfWidth);
  const high = Math.min(1, dAdj + halfWidth);

  return {
    diffPts,
    ci95LowPts: round1(Math.min(rawDiff, low) * 100),
    ci95HighPts: round1(Math.max(rawDiff, high) * 100),
  };
}

function computeLocalAmbientDb(
  terrain: TerrainGrid,
  point: LocalPointMeters,
  weather: WeatherConditions
): number {
  const cell = pointToCellIndex(terrain, point.eastMeters, point.northMeters);
  return (
    weather.ambientNoiseBaseDb +
    (terrain.creekNoiseFactor[cell.index] ?? 0) * SHARED_CREEK_NOISE_COEFF_DB +
    weather.windSpeedMps * SHARED_WIND_NOISE_COEFF_DB_PER_MPS
  );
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

/**
 * Greedy submodular non-overlapping POA sector assignment WITHOUT upwind/downwind acoustic pairing.
 * Matches the sweeper phase of optimizeSwarmAssignments so ablations isolate paired acoustics cleanly.
 */
function assignSoloSubmodularSweepers(params: {
  terrain: TerrainGrid;
  twin: LostPersonDigitalTwin;
  searchers: SearcherState[];
  weather: WeatherConditions;
  profile: LostPersonBehaviorProfile;
}): LocalPointMeters[] {
  const { terrain, twin, searchers, weather, profile } = params;
  const residualPoa = new Float64Array(twin.poaGrid);
  const targets: LocalPointMeters[] = [];

  for (const searcher of searchers) {
    const env = computeAcousticEnvelope({
      terrain,
      searcher,
      weather,
      profile,
      useFamiliarVoiceCallout: false,
      polarStepDeg: 45,
    });

    let bestScore = -1;
    let bestIdx = 0;
    for (let idx = 0; idx < residualPoa.length; idx++) {
      const poa = residualPoa[idx] ?? 0;
      if (poa < 1e-6) continue;
      const pt = cellIndexToLocalCenter(terrain, idx);
      const dist = Math.hypot(
        pt.eastMeters - searcher.position.eastMeters,
        pt.northMeters - searcher.position.northMeters
      );
      const travelPenaltyMin = 2 + dist / Math.max(0.8, searcher.speedMps * 60);
      const score = poa / Math.sqrt(travelPenaltyMin);
      if (score > bestScore) {
        bestScore = score;
        bestIdx = idx;
      }
    }

    const target = cellIndexToLocalCenter(terrain, bestIdx);
    targets.push(target);
    const spacingMeters = Math.max(20, Math.round(env.effectiveSweepWidthMeters * 0.85));
    discountResidualAround(terrain, residualPoa, target, Math.max(90, spacingMeters));
  }

  return targets;
}

/**
 * Reads the exact single tracked ground-truth subject from a 1-agent LostPersonDigitalTwin
 * (or getTrackedAgentPosition if available) so subject identity NEVER jumps to another agent on exit.
 */
function readTrackedSubject(
  truthTwin: LostPersonDigitalTwin,
  lastKnown: LocalPointMeters
): TrackedSubjectSample {
  const maybeTracked = (truthTwin as unknown as TrackedTwinLike).getTrackedAgentPosition;
  if (typeof maybeTracked === "function") {
    const pos = maybeTracked.call(truthTwin, 0);
    if (pos) {
      return {
        eastMeters: pos.eastMeters,
        northMeters: pos.northMeters,
        exited: Boolean(pos.exited) || truthTwin.exitedProbability >= 0.5,
      };
    }
  }

  const sample = truthTwin.sampleParticles(1)[0];
  if (sample && truthTwin.exitedProbability < 0.5) {
    return {
      eastMeters: sample.eastMeters,
      northMeters: sample.northMeters,
      exited: false,
    };
  }
  return {
    eastMeters: lastKnown.eastMeters,
    northMeters: lastKnown.northMeters,
    exited: true,
  };
}

/**
 * Fair, Matched-Ablation Head-to-Head SAR Benchmark across N randomized terrain-constrained
 * lost-person missions.
 *
 * Scientific fairness guarantees across ALL 5 arms:
 * 1. Single stable tracked ground-truth subject identity per mission (never jumps on particle exit).
 * 2. Faithful real DEM or synthetic TerrainGrid support with honest terrainSource reporting.
 * 3. Identical ground-truth trajectories, identical clue delivery schedule (decoy at t=0, real clue at t=20),
 *    identical subject responsiveness draws, and identical acoustic physics (creek=18 dB, wind=1.2 dB/(m/s),
 *    500m range cap, profile.replySourceLevelDb) across ALL arms.
 * 4. Separates right-censored misses (`unfoundCount`) from `medianTimeToFindAmongFoundMin`.
 * 5. Reports exact matched-pair before-darkness differences and Wald-adjusted (Agresti-Min) 95% CIs.
 */
export function runSarBenchmark(options?: {
  missions?: number;
  terrain?: TerrainGrid;
  seed?: number;
  horizonMinutes?: number;
}): SarBenchmarkReport {
  const missions = options?.missions ?? 60;
  const horizonMinutes = options?.horizonMinutes ?? 110;
  const terrain =
    options?.terrain ?? createSyntheticCanyonTerrain({ cols: 60, rows: 60, cellSizeMeters: 50 });
  const rng = createSeededRng(options?.seed ?? 20270101);

  const terrainWidth = terrain.cols * terrain.cellSizeMeters;
  const terrainHeight = terrain.rows * terrain.cellSizeMeters;
  const minEast = terrain.minEastMeters;
  const maxEast = minEast + terrainWidth;
  const minNorth = terrain.minNorthMeters;
  const maxNorth = minNorth + terrainHeight;
  const centerEast = minEast + terrainWidth * 0.5;
  const centerNorth = minNorth + terrainHeight * 0.5;
  const halfExtent = Math.min(terrainWidth, terrainHeight) * 0.5;
  const boundaryMargin = Math.min(350, halfExtent * 0.22);

  const categories: SubjectCategory[] = ["hiker", "child_7_12", "dementia", "trail_runner"];

  interface GroundTruthMission {
    seed: number;
    category: SubjectCategory;
    weather: WeatherConditions;
    ipp: LocalPointMeters;
    subjectPath: TrackedSubjectSample[];
    responseDraws: number[]; // Identical per-(step, subStep) uniform draws across ALL arms
    decoyClue: FieldClueAssessment;
    realClueAt20Min: FieldClueAssessment;
  }

  const groundTruths: GroundTruthMission[] = [];
  const stepMin = 10;
  const steps = Math.floor(horizonMinutes / stepMin);
  const subSteps = 5;

  for (let m = 0; m < missions; m++) {
    const cat = categories[m % categories.length]!;
    const profile = LOST_PERSON_PROFILES[cat];
    const weather: WeatherConditions = {
      tempC: 4 + rng() * 10,
      windSpeedMps: 4.8 + rng() * 5.2,
      windBlowingTowardDeg: Math.round(rng() * 360),
      precipMmPerHr: rng() < 0.25 ? 1.5 : 0,
      daylightFraction: 0.6,
      minutesToDarkness: 90,
      ambientNoiseBaseDb: 33,
    };

    const ippSpan = Math.min(320, halfExtent * 0.22);
    const northOffset = Math.min(120, halfExtent * 0.08);
    const ipp: LocalPointMeters = {
      eastMeters: centerEast + (rng() - 0.5) * ippSpan,
      northMeters: centerNorth + northOffset + (rng() - 0.5) * ippSpan,
    };

    // Single tracked lost-person simulation (agentCount: 1 => identity NEVER jumps to another agent!)
    const truthTwin = new LostPersonDigitalTwin({
      terrain,
      profile,
      ipp,
      agentCount: 1,
      seed: 10_000 + m * 17,
    });

    // Realistic 30-minute head start stepped at 5-minute increments so last in-bounds position is exact
    let lastKnownPos: LocalPointMeters = { ...ipp };
    for (let h = 0; h < 6; h++) {
      truthTwin.stepMinutes(5, weather);
      const cur = readTrackedSubject(truthTwin, lastKnownPos);
      if (!cur.exited) {
        lastKnownPos = { eastMeters: cur.eastMeters, northMeters: cur.northMeters };
      }
    }

    const subjectPath: TrackedSubjectSample[] = [];
    for (let s = 0; s <= steps; s++) {
      const tracked = readTrackedSubject(truthTwin, lastKnownPos);
      if (!tracked.exited) {
        lastKnownPos = { eastMeters: tracked.eastMeters, northMeters: tracked.northMeters };
      }
      subjectPath.push(tracked);

      if (s < steps) {
        const stepWeather: WeatherConditions = {
          ...weather,
          daylightFraction: Math.max(0.05, weather.daylightFraction - s * 0.05),
          minutesToDarkness: Math.max(0, weather.minutesToDarkness - s * stepMin),
        };
        truthTwin.stepMinutes(5, stepWeather);
        const midSample = readTrackedSubject(truthTwin, lastKnownPos);
        if (!midSample.exited) {
          lastKnownPos = { eastMeters: midSample.eastMeters, northMeters: midSample.northMeters };
        }
        truthTwin.stepMinutes(5, stepWeather);
      }
    }

    // Identical subject acoustic response draws for every (step, substep) across all 5 arms
    const responseDraws: number[] = [];
    for (let i = 0; i < steps * subSteps; i++) {
      responseDraws.push(rng());
    }

    const posAt20 = subjectPath[Math.min(2, subjectPath.length - 1)]!;
    const subjDx = posAt20.eastMeters - ipp.eastMeters;
    const subjDy = posAt20.northMeters - ipp.northMeters;
    const oppAngle =
      Math.hypot(subjDx, subjDy) > 10
        ? Math.atan2(-subjDy, -subjDx) + (rng() - 0.5) * 0.7
        : rng() * Math.PI * 2;
    // Plausible decoy trail-trash clue on opposite spur/drainage within the active search basin
    const decoyDist = Math.min(halfExtent * 0.5, 360 + rng() * 200);
    const decoyLoc: LocalPointMeters = {
      eastMeters: Math.max(
        minEast + boundaryMargin,
        Math.min(maxEast - boundaryMargin, ipp.eastMeters + Math.cos(oppAngle) * decoyDist)
      ),
      northMeters: Math.max(
        minNorth + boundaryMargin,
        Math.min(maxNorth - boundaryMargin, ipp.northMeters + Math.sin(oppAngle) * decoyDist)
      ),
    };

    groundTruths.push({
      seed: 50_000 + m * 31,
      category: cat,
      weather,
      ipp,
      subjectPath,
      responseDraws,
      decoyClue: {
        clueId: `m${m}-decoy`,
        location: decoyLoc,
        description: "Unrelated weathered trail wrapper",
        matchesSubjectNoul: 0.12,
        freshnessValidNoul: 0.16,
        notDecoyNoul: 0.1,
        influenceRadiusMeters: 260,
        timestampUnixMs: 0,
      },
      realClueAt20Min: {
        clueId: `m${m}-boot`,
        location: {
          eastMeters: Math.max(
            minEast + 50,
            Math.min(maxEast - 50, posAt20.eastMeters + (rng() - 0.5) * 45)
          ),
          northMeters: Math.max(
            minNorth + 50,
            Math.min(maxNorth - 50, posAt20.northMeters + (rng() - 0.5) * 45)
          ),
        },
        description: "Fresh matching boot tread",
        matchesSubjectNoul: 0.91,
        freshnessValidNoul: 0.9,
        notDecoyNoul: 0.94,
        influenceRadiusMeters: 220,
        timestampUnixMs: 0,
      },
    });
  }

  const strategyConfigs: Array<{ id: BenchmarkStrategyId; label: string }> = [
    { id: "expanding_circles", label: "Expanding Circles (Baseline)" },
    { id: "static_grid", label: "Static Parallel Grid" },
    { id: "naive_unfiltered", label: "Naive Unfiltered AI (No Firewall)" },
    { id: "no_paired_acoustics", label: "PATHFINDER Ablation (No Paired Acoustics)" },
    { id: "pathfinder_100x", label: "PATHFINDER (Full Planner)" },
  ];

  interface RawStrategyRun {
    config: { id: BenchmarkStrategyId; label: string };
    foundBeforeDarkOutcomes: boolean[];
    foundBeforeDarkCount: number;
    unfoundCount: number;
    censoredTimesMin: number[];
    foundOnlyTimesMin: number[];
    decoyFixations: number;
    posAt90Sum: number;
  }

  const rawRuns: RawStrategyRun[] = [];

  for (const strat of strategyConfigs) {
    const usesClues =
      strat.id === "naive_unfiltered" ||
      strat.id === "no_paired_acoustics" ||
      strat.id === "pathfinder_100x";
    const usesFirewall = strat.id === "no_paired_acoustics" || strat.id === "pathfinder_100x";
    const usesPairedAcoustics = strat.id === "pathfinder_100x";

    const foundBeforeDarkOutcomes: boolean[] = [];
    const censoredTimesMin: number[] = [];
    const foundOnlyTimesMin: number[] = [];
    let foundBeforeDarkCount = 0;
    let unfoundCount = 0;
    let decoyFixations = 0;
    let posAt90Sum = 0;

    for (const mission of groundTruths) {
      const profile = LOST_PERSON_PROFILES[mission.category];
      const twin = new LostPersonDigitalTwin({
        terrain,
        profile,
        ipp: mission.ipp,
        agentCount: 400,
        seed: mission.seed,
      });
      twin.stepMinutes(30, mission.weather);

      // 6-searcher hasty SAR squad starting at identical IPP positions across all 5 arms
      const searchers: SearcherState[] = [0, 1, 2, 3, 4, 5].map((idx) => ({
        id: `s${idx}`,
        callsign: `Team-${idx + 1}`,
        modality: idx === 4 ? "k9" : "foot",
        position: {
          eastMeters: mission.ipp.eastMeters + (idx - 2.5) * 32,
          northMeters: mission.ipp.northMeters + (idx % 2 === 0 ? 18 : -18),
        },
        headingDeg: idx * 60,
        speedMps: idx === 4 ? 1.45 : 1.25,
        calloutSourceLevelDb: 99,
        detectionSnrThresholdDb: 6,
        isOnline: true,
        lastUpdateUnixMs: 0,
      }));

      let foundAtMin: number | null = null;
      let fixatedOnDecoy = false;
      let recordedPosAt90: number | null = null;

      for (let s = 0; s < steps; s++) {
        const curWeather: WeatherConditions = {
          ...mission.weather,
          daylightFraction: Math.max(0.05, mission.weather.daylightFraction - s * 0.05),
          minutesToDarkness: Math.max(0, mission.weather.minutesToDarkness - s * stepMin),
        };

        // IDENTICAL clue delivery schedule across ALL clue-capable arms:
        // t = 0 min: unverified decoy trail-trash clue
        // t = 20 min (s === 2): verified real boot-tread clue (unconditionally delivered to all clue-capable arms)
        if (usesClues && s === 0) {
          const res = evaluateAndApplyClueFirewall(
            twin,
            mission.decoyClue,
            usesFirewall ? undefined : { bypassFirewallForMutant: true }
          );
          if (res.totalVariationShift > 0.12) {
            fixatedOnDecoy = true;
          }
        }
        if (usesClues && s === 2) {
          evaluateAndApplyClueFirewall(
            twin,
            mission.realClueAt20Min,
            usesFirewall ? undefined : { bypassFirewallForMutant: true }
          );
        }

        // Compute target waypoints per matched strategy
        let targets: LocalPointMeters[];
        if (strat.id === "expanding_circles") {
          const ringRadius = 170 + s * 135;
          targets = searchers.map((_, i) => {
            const angle = (i * Math.PI) / 3 + s * 0.45;
            return {
              eastMeters: mission.ipp.eastMeters + Math.cos(angle) * ringRadius,
              northMeters: mission.ipp.northMeters + Math.sin(angle) * ringRadius,
            };
          });
        } else if (strat.id === "static_grid") {
          targets = searchers.map((_, i) => ({
            eastMeters: mission.ipp.eastMeters + (i - 2.5) * 145,
            northMeters: mission.ipp.northMeters - 90 - s * 175 * (i % 2 === 0 ? 1 : -0.7),
          }));
        } else if (strat.id === "naive_unfiltered" || strat.id === "no_paired_acoustics") {
          targets = assignSoloSubmodularSweepers({
            terrain,
            twin,
            searchers,
            weather: curWeather,
            profile,
          });
        } else {
          // Full PATHFINDER planner: digital twin + clue firewall + Upwind-Caller / Downwind-Listener pairing
          const opt = optimizeSwarmAssignments({
            terrain,
            twin,
            searchers,
            weather: curWeather,
            profile,
            useFamiliarVoiceCallout: false,
          });
          targets = searchers.map(
            (sr) =>
              opt.assignments.find((a) => a.searcherId === sr.id)?.targetPoint ?? sr.position
          );
        }

        const prevPositions = searchers.map((sr) => ({ ...sr.position }));
        const endPositions = searchers.map((sr, i) => {
          const tgt = targets[i]!;
          const dx = tgt.eastMeters - sr.position.eastMeters;
          const dy = tgt.northMeters - sr.position.northMeters;
          const dist = Math.hypot(dx, dy);
          const maxStep = sr.speedMps * stepMin * 60 * 0.78;
          const move = Math.min(dist, maxStep);
          if (dist <= 1) return { ...sr.position };
          return {
            eastMeters: sr.position.eastMeters + (dx / dist) * move,
            northMeters: sr.position.northMeters + (dy / dist) * move,
          };
        });

        // Continuous 2-minute sub-stepped physical detection along walked segments
        // Strictly IDENTICAL physics, noise floor (18 / 1.2), 500m range cap, and responsiveness across ALL arms!
        const subjStart = mission.subjectPath[s] ?? {
          eastMeters: mission.ipp.eastMeters,
          northMeters: mission.ipp.northMeters,
          exited: false,
        };
        const subjEnd =
          mission.subjectPath[Math.min(s + 1, mission.subjectPath.length - 1)] ?? subjStart;

        const visualRadius =
          (22 + 54 * curWeather.daylightFraction) *
          (0.45 + 0.55 * profile.visualContrastFactor);
        const subjectReplyDb = profile.replySourceLevelDb;

        if (!subjStart.exited) {
          for (let sub = 1; sub <= subSteps && foundAtMin === null; sub++) {
            const frac = sub / subSteps;
            const curSubj: LocalPointMeters = {
              eastMeters:
                subjStart.eastMeters + (subjEnd.eastMeters - subjStart.eastMeters) * frac,
              northMeters:
                subjStart.northMeters + (subjEnd.northMeters - subjStart.northMeters) * frac,
            };

            if (!pointToCellIndex(terrain, curSubj.eastMeters, curSubj.northMeters).inBounds) {
              continue;
            }

            const subjZ = sampleElevationMeters(terrain, curSubj.eastMeters, curSubj.northMeters);
            const subjAmbientDb = computeLocalAmbientDb(terrain, curSubj, curWeather);
            const subjectResponds =
              (mission.responseDraws[s * subSteps + (sub - 1)] ?? 1) <
              profile.responsivenessProbability;

            const curSearchers = searchers.map((sr, i) => ({
              sr,
              pos: {
                eastMeters:
                  prevPositions[i]!.eastMeters +
                  (endPositions[i]!.eastMeters - prevPositions[i]!.eastMeters) * frac,
                northMeters:
                  prevPositions[i]!.northMeters +
                  (endPositions[i]!.northMeters - prevPositions[i]!.northMeters) * frac,
              },
            }));

            let anyCalloutHeardBySubject = false;

            for (const item of curSearchers) {
              const dist = Math.hypot(
                item.pos.eastMeters - curSubj.eastMeters,
                item.pos.northMeters - curSubj.northMeters
              );
              const zDiff = Math.abs(
                sampleElevationMeters(terrain, item.pos.eastMeters, item.pos.northMeters) - subjZ
              );

              // 1. Direct visual / K9 close-range detection (identical across all arms)
              const closeRange =
                item.sr.modality === "k9" ? Math.max(visualRadius, 75) : visualRadius;
              if (dist <= closeRange && zDiff < 85) {
                foundAtMin = s * stepMin + frac * stepMin;
                break;
              }

              // 2. Directional wind-refracted + DEM-diffracted acoustic callout (identical 500m cap & noise)
              if (dist <= SHARED_MAX_ACOUSTIC_RANGE_METERS && subjectResponds) {
                const callout = computeReceivedSoundLevelDb({
                  terrain,
                  sender: item.pos,
                  receiver: curSubj,
                  sourceLevelAt1mDb: item.sr.calloutSourceLevelDb,
                  weather: curWeather,
                });
                if (callout.receivedDb >= subjAmbientDb + 4) {
                  anyCalloutHeardBySubject = true;

                  // Solo two-way detection: the SAME searcher must hear the return shout back
                  if (!usesPairedAcoustics) {
                    const sAmbient = computeLocalAmbientDb(terrain, item.pos, curWeather);
                    const reply = computeReceivedSoundLevelDb({
                      terrain,
                      sender: curSubj,
                      receiver: item.pos,
                      sourceLevelAt1mDb: subjectReplyDb,
                      weather: curWeather,
                    });
                    if (reply.receivedDb >= sAmbient + item.sr.detectionSnrThresholdDb) {
                      foundAtMin = s * stepMin + frac * stepMin;
                      break;
                    }
                  }
                }
              }
            }

            // 3. Coordinated Upwind-Caller -> Downwind-Listener Silent-Listen Relay (exact same 500m cap & noise)
            if (foundAtMin === null && usesPairedAcoustics && anyCalloutHeardBySubject) {
              for (const item of curSearchers) {
                const dist = Math.hypot(
                  item.pos.eastMeters - curSubj.eastMeters,
                  item.pos.northMeters - curSubj.northMeters
                );
                if (dist > SHARED_MAX_ACOUSTIC_RANGE_METERS) continue;

                const sAmbient = computeLocalAmbientDb(terrain, item.pos, curWeather);
                const reply = computeReceivedSoundLevelDb({
                  terrain,
                  sender: curSubj,
                  receiver: item.pos,
                  sourceLevelAt1mDb: subjectReplyDb,
                  weather: curWeather,
                });
                if (reply.receivedDb >= sAmbient + item.sr.detectionSnrThresholdDb) {
                  foundAtMin = s * stepMin + frac * stepMin;
                  break;
                }
              }
            }
          }
        }

        // Advance searcher state and apply identical Koopman Bayesian negative-search erasure
        for (let i = 0; i < searchers.length; i++) {
          const sr = searchers[i]!;
          const prevPos = prevPositions[i]!;
          sr.position = endPositions[i]!;

          const env = computeAcousticEnvelope({
            terrain,
            searcher: sr,
            weather: curWeather,
            profile,
            useFamiliarVoiceCallout: false,
            polarStepDeg: 45,
          });

          twin.applyKoopmanSearchSegment({
            from: prevPos,
            to: sr.position,
            effectiveSweepWidthMeters: env.effectiveSweepWidthMeters,
          });
        }

        const curMin = (s + 1) * stepMin;
        if (foundAtMin !== null && foundAtMin <= 90) {
          recordedPosAt90 = 1.0;
        } else if (curMin === 90) {
          recordedPosAt90 = twin.cumulativePos;
        }

        twin.stepMinutes(stepMin, curWeather);
        if (foundAtMin !== null) break;
      }

      posAt90Sum += recordedPosAt90 ?? twin.cumulativePos;

      if (fixatedOnDecoy) decoyFixations++;

      const foundBeforeDark =
        foundAtMin !== null && foundAtMin <= mission.weather.minutesToDarkness;
      foundBeforeDarkOutcomes.push(foundBeforeDark);
      if (foundBeforeDark) {
        foundBeforeDarkCount++;
      }

      if (foundAtMin === null) {
        unfoundCount++;
        censoredTimesMin.push(horizonMinutes);
      } else {
        censoredTimesMin.push(foundAtMin);
        foundOnlyTimesMin.push(foundAtMin);
      }
    }

    rawRuns.push({
      config: strat,
      foundBeforeDarkOutcomes,
      foundBeforeDarkCount,
      unfoundCount,
      censoredTimesMin,
      foundOnlyTimesMin,
      decoyFixations,
      posAt90Sum,
    });
  }

  const circlesRun = rawRuns.find((r) => r.config.id === "expanding_circles")!;
  const naiveRun = rawRuns.find((r) => r.config.id === "naive_unfiltered")!;

  const results: StrategyBenchmarkMetrics[] = rawRuns.map((run) => {
    const sortedCensored = [...run.censoredTimesMin].sort((a, b) => a - b);
    const sortedFoundOnly = [...run.foundOnlyTimesMin].sort((a, b) => a - b);

    const medianCensored = computeMedian(sortedCensored);
    const medianAmongFound =
      sortedFoundOnly.length > 0 ? round1(computeMedian(sortedFoundOnly)) : null;
    const meanCensored =
      run.censoredTimesMin.reduce((a, b) => a + b, 0) / Math.max(1, run.censoredTimesMin.length);

    const vsCircles = computePairedBinaryDiffCi95(
      run.foundBeforeDarkOutcomes,
      circlesRun.foundBeforeDarkOutcomes
    );
    const vsNaive = computePairedBinaryDiffCi95(
      run.foundBeforeDarkOutcomes,
      naiveRun.foundBeforeDarkOutcomes
    );

    return {
      strategyId: run.config.id,
      label: run.config.label,
      missionsRun: missions,
      foundBeforeDarknessCount: run.foundBeforeDarkCount,
      beforeDarknessFindRatePct: round1((run.foundBeforeDarkCount / Math.max(1, missions)) * 100),
      unfoundCount: run.unfoundCount,
      medianTimeToFindMin: round1(medianCensored),
      medianTimeToFindAmongFoundMin: medianAmongFound,
      meanTimeToFindMin: round1(meanCensored),
      decoyFixationRatePct: round1((run.decoyFixations / Math.max(1, missions)) * 100),
      meanCumulativePosAt90Min: round1((run.posAt90Sum / Math.max(1, missions)) * 100),
      pairedDiffVsCirclesPts: vsCircles.diffPts,
      pairedCi95LowPts: vsCircles.ci95LowPts,
      pairedCi95HighPts: vsCircles.ci95HighPts,
      pairedDiffVsNaivePts: vsNaive.diffPts,
      pairedNaiveCi95LowPts: vsNaive.ci95LowPts,
      pairedNaiveCi95HighPts: vsNaive.ci95HighPts,
    };
  });

  const baseline = results.find((r) => r.strategyId === "expanding_circles")!;
  const pf = results.find((r) => r.strategyId === "pathfinder_100x")!;
  const headlineSpeedupPct =
    baseline.meanTimeToFindMin > 0
      ? round1(((baseline.meanTimeToFindMin - pf.meanTimeToFindMin) / baseline.meanTimeToFindMin) * 100)
      : 0;
  const headlineBeforeDarkGainPts = round1(
    pf.beforeDarknessFindRatePct - baseline.beforeDarknessFindRatePct
  );

  return {
    generatedAtIso: new Date().toISOString(),
    missionsPerStrategy: missions,
    terrainSource: terrain.source,
    horizonMinutes,
    isFairMatchedAblation: true,
    strategies: results,
    headlineSpeedupPct,
    headlineBeforeDarkGainPts,
    pairedDiffVsCirclesPts: pf.pairedDiffVsCirclesPts,
    pairedCi95LowPts: pf.pairedCi95LowPts,
    pairedCi95HighPts: pf.pairedCi95HighPts,
    pairedDiffVsNaivePts: pf.pairedDiffVsNaivePts,
    pairedNaiveCi95LowPts: pf.pairedNaiveCi95LowPts,
    pairedNaiveCi95HighPts: pf.pairedNaiveCi95HighPts,
  };
}
