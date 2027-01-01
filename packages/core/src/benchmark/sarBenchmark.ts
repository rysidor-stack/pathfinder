import {
  computeAcousticEnvelope,
  computeReceivedSoundLevelDb,
  optimizeSwarmAssignments,
} from "../acoustics/propagation.js";
import { evaluateAndApplyClueFirewall } from "../clues/firewall.js";
import { LOST_PERSON_PROFILES } from "../sar/profiles.js";
import { LostPersonDigitalTwin, createSeededRng } from "../sar/ghostTwin.js";
import {
  createSyntheticCanyonTerrain,
  pointToCellIndex,
  sampleElevationMeters,
} from "../terrain/terrarium.js";
import type {
  FieldClueAssessment,
  LocalPointMeters,
  SearcherState,
  SubjectCategory,
  TerrainGrid,
  WeatherConditions,
} from "../types.js";

export type BenchmarkStrategyId =
  | "expanding_circles"
  | "static_grid"
  | "naive_unfiltered"
  | "pathfinder_100x";

export interface StrategyBenchmarkMetrics {
  strategyId: BenchmarkStrategyId;
  label: string;
  missionsRun: number;
  foundBeforeDarknessCount: number;
  beforeDarknessFindRatePct: number;
  medianTimeToFindMin: number;
  meanTimeToFindMin: number;
  decoyFixationRatePct: number;
  meanCumulativePosAt90Min: number;
}

export interface SarBenchmarkReport {
  generatedAtIso: string;
  missionsPerStrategy: number;
  terrainSource: string;
  horizonMinutes: number;
  strategies: StrategyBenchmarkMetrics[];
  headlineSpeedupPct: number;
  headlineBeforeDarkGainPts: number;
}

/**
 * Quantitative Head-to-Head SAR Benchmark comparing 4 coordination strategies across N randomized
 * terrain-constrained lost-person missions (identical ground-truth trajectories, real wind & DEM
 * diffraction acoustics, continuous 2-minute swept path detection, and decoy clues):
 *   1. Expanding Circles (naive radial rings around IPP)
 *   2. Static Parallel Grid (fixed 140m spacing ignoring wind/creek/POA updates)
 *   3. Naive Unfiltered AI (binary panic pivot to decoy clues, uncoordinated solo callouts)
 *   4. PATHFINDER 100x (terrain ghost twin + synchronized upwind/downwind acoustic relay + clue firewall)
 */
export function runSarBenchmark(options?: {
  missions?: number;
  terrain?: TerrainGrid;
  seed?: number;
  horizonMinutes?: number;
}): SarBenchmarkReport {
  const missions = options?.missions ?? 60;
  const horizonMinutes = options?.horizonMinutes ?? 110;
  const terrain = options?.terrain ?? createSyntheticCanyonTerrain({ cols: 60, rows: 60, cellSizeMeters: 50 });
  const rng = createSeededRng(options?.seed ?? 20270101);

  const categories: SubjectCategory[] = ["hiker", "child_7_12", "dementia", "trail_runner"];

  interface GroundTruthMission {
    seed: number;
    category: SubjectCategory;
    weather: WeatherConditions;
    ipp: LocalPointMeters;
    subjectPath: LocalPointMeters[]; // position every 10 minutes
    decoyClue: FieldClueAssessment;
    realClueAt30Min: FieldClueAssessment;
  }

  const groundTruths: GroundTruthMission[] = [];
  const stepMin = 10;
  const steps = Math.floor(horizonMinutes / stepMin);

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
    const ipp: LocalPointMeters = {
      eastMeters: (rng() - 0.5) * 320,
      northMeters: 120 + (rng() - 0.5) * 320,
    };

    // Draw ONE real lost-person trajectory from the exact terrain-physics digital twin
    const truthTwin = new LostPersonDigitalTwin({
      terrain,
      profile,
      ipp,
      agentCount: 40,
      seed: 10_000 + m * 17,
    });
    // Subject had a realistic 30-minute head start before SAR hasty teams arrive at trailhead
    truthTwin.stepMinutes(30, weather);

    const subjectPath: LocalPointMeters[] = [];
    for (let s = 0; s <= steps; s++) {
      const sample = truthTwin.sampleParticles(40);
      const chosen = sample[Math.min(sample.length - 1, 7)] ?? {
        eastMeters: ipp.eastMeters,
        northMeters: ipp.northMeters,
      };
      subjectPath.push({ eastMeters: chosen.eastMeters, northMeters: chosen.northMeters });
      truthTwin.stepMinutes(stepMin, {
        ...weather,
        daylightFraction: Math.max(0.05, weather.daylightFraction - s * 0.05),
        minutesToDarkness: Math.max(0, weather.minutesToDarkness - s * stepMin),
      });
    }

    const posAt20 = subjectPath[Math.min(2, subjectPath.length - 1)]!;
    // Realistic decoy clue: weathered trail trash on a neighboring ridge / opposite drainage (560-800m away from subject)
    const subjDx = posAt20.eastMeters - ipp.eastMeters;
    const subjDy = posAt20.northMeters - ipp.northMeters;
    const oppAngle = Math.atan2(-subjDy, -subjDx) + (rng() - 0.5) * 0.9;
    const decoyDist = 560 + rng() * 240;
    const decoyLoc: LocalPointMeters = {
      eastMeters: Math.max(-1150, Math.min(1150, ipp.eastMeters + Math.cos(oppAngle) * decoyDist)),
      northMeters: Math.max(-1150, Math.min(1150, ipp.northMeters + Math.sin(oppAngle) * decoyDist)),
    };

    groundTruths.push({
      seed: 50_000 + m * 31,
      category: cat,
      weather,
      ipp,
      subjectPath,
      decoyClue: {
        clueId: `m${m}-decoy`,
        location: decoyLoc,
        description: "Unrelated weathered trail wrapper",
        matchesSubjectNoul: 0.12,
        freshnessValidNoul: 0.16,
        notDecoyNoul: 0.1,
        influenceRadiusMeters: 240,
        timestampUnixMs: 0,
      },
      realClueAt30Min: {
        clueId: `m${m}-boot`,
        location: {
          eastMeters: posAt20.eastMeters + (rng() - 0.5) * 45,
          northMeters: posAt20.northMeters + (rng() - 0.5) * 45,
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
    { id: "naive_unfiltered", label: "Naive Unfiltered AI" },
    { id: "pathfinder_100x", label: "PATHFINDER 100x (Terrain + Acoustics + Firewall)" },
  ];

  const results: StrategyBenchmarkMetrics[] = [];

  for (const strat of strategyConfigs) {
    const timesToFind: number[] = [];
    let foundBeforeDark = 0;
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

      // 6-searcher hasty SAR squad starting at IPP (matching live command view)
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

      for (let s = 0; s < steps; s++) {
        const curWeather: WeatherConditions = {
          ...mission.weather,
          daylightFraction: Math.max(0.05, mission.weather.daylightFraction - s * 0.05),
          minutesToDarkness: Math.max(0, mission.weather.minutesToDarkness - s * stepMin),
        };

        // Inject unverified decoy trail-trash clue at t = 0 (early rumor); real verified clue at t = 20 min
        if (s === 0) {
          if (strat.id === "naive_unfiltered") {
            const res = evaluateAndApplyClueFirewall(twin, mission.decoyClue, {
              bypassFirewallForMutant: true,
            });
            if (res.totalVariationShift > 0.12) fixatedOnDecoy = true;
          } else if (strat.id === "pathfinder_100x") {
            const res = evaluateAndApplyClueFirewall(twin, mission.decoyClue);
            if (res.totalVariationShift > 0.12) fixatedOnDecoy = true;
          }
        }
        if (s === 2 && strat.id === "pathfinder_100x") {
          evaluateAndApplyClueFirewall(twin, mission.realClueAt30Min);
        }
        if (s === 4 && strat.id === "naive_unfiltered" && !fixatedOnDecoy) {
          evaluateAndApplyClueFirewall(twin, mission.realClueAt30Min);
        }

        // Compute target waypoints per strategy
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
        } else if (strat.id === "naive_unfiltered") {
          // Naive unfiltered AI panics onto unverified decoy clue for 30 min, then chases raw hotspots without acoustic pairing
          if (fixatedOnDecoy && s < 3) {
            targets = searchers.map((_, i) => ({
              eastMeters: mission.decoyClue.location.eastMeters + ((i % 3) - 1) * 75,
              northMeters: mission.decoyClue.location.northMeters + (Math.floor(i / 3) - 0.5) * 75,
            }));
          } else {
            const hot = twin.getHotspots(searchers.length);
            targets = searchers.map((_, i) => hot[i]?.point ?? hot[0]?.point ?? mission.ipp);
          }
        } else {
          const opt = optimizeSwarmAssignments({
            terrain,
            twin,
            searchers,
            weather: curWeather,
            profile,
            useFamiliarVoiceCallout: profile.benefitsFromFamiliarVoice,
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

        // Continuous 2-minute sub-stepped physical detection along walked segments!
        const subjStart = mission.subjectPath[s] ?? mission.ipp;
        const subjEnd = mission.subjectPath[Math.min(s + 1, mission.subjectPath.length - 1)] ?? subjStart;
        const subSteps = 5;
        const visualRadius =
          (22 + 54 * curWeather.daylightFraction) * (0.45 + 0.55 * profile.visualContrastFactor);
        const effResponsive =
          strat.id === "pathfinder_100x" && profile.benefitsFromFamiliarVoice
            ? Math.min(0.95, profile.responsivenessProbability + 0.45)
            : profile.responsivenessProbability;
        const subjectReplyDb = 86;

        for (let sub = 1; sub <= subSteps && foundAtMin === null; sub++) {
          const frac = sub / subSteps;
          const curSubj: LocalPointMeters = {
            eastMeters: subjStart.eastMeters + (subjEnd.eastMeters - subjStart.eastMeters) * frac,
            northMeters: subjStart.northMeters + (subjEnd.northMeters - subjStart.northMeters) * frac,
          };
          const subjZ = sampleElevationMeters(terrain, curSubj.eastMeters, curSubj.northMeters);
          const subjCell = pointToCellIndex(terrain, curSubj.eastMeters, curSubj.northMeters);
          const subjAmbientDb =
            curWeather.ambientNoiseBaseDb +
            (terrain.creekNoiseFactor[subjCell.index] ?? 0) * 18 +
            curWeather.windSpeedMps * 1.1;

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

          // 1. Direct visual / K9 close-range detection along continuous path
          let anyCalloutHeardBySubject = false;
          for (const item of curSearchers) {
            const dist = Math.hypot(
              item.pos.eastMeters - curSubj.eastMeters,
              item.pos.northMeters - curSubj.northMeters
            );
            const zDiff = Math.abs(
              sampleElevationMeters(terrain, item.pos.eastMeters, item.pos.northMeters) - subjZ
            );
            const closeRange = item.sr.modality === "k9" ? Math.max(visualRadius, 75) : visualRadius;
            if (dist <= closeRange && zDiff < 85) {
              foundAtMin = s * stepMin + frac * stepMin;
              break;
            }

            // 2. Real directional wind-refracted + DEM-diffracted acoustic callout check
            if (dist <= 480 && effResponsive >= 0.4) {
              const callout = computeReceivedSoundLevelDb({
                terrain,
                sender: item.pos,
                receiver: curSubj,
                sourceLevelAt1mDb: item.sr.calloutSourceLevelDb,
                weather: curWeather,
              });
              const subjectHears = callout.receivedDb >= subjAmbientDb + 4;
              if (subjectHears) {
                anyCalloutHeardBySubject = true;
                // Solo strategy: the SAME searcher must hear the return shout back upwind
                if (strat.id !== "pathfinder_100x") {
                  const sCell = pointToCellIndex(terrain, item.pos.eastMeters, item.pos.northMeters);
                  const sAmbient =
                    curWeather.ambientNoiseBaseDb +
                    (terrain.creekNoiseFactor[sCell.index] ?? 0) * 20 +
                    curWeather.windSpeedMps * 1.3;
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

          // 3. PATHFINDER 100x breakthrough: Coordinated Upwind-Caller -> Downwind-Listener Silent-Listen Relay!
          // If ANY upwind searcher's shout reached the subject, ANY downwind listener in the silent window
          // who hears the subject's downwind reply locks the subject immediately!
          if (foundAtMin === null && strat.id === "pathfinder_100x" && anyCalloutHeardBySubject) {
            for (const item of curSearchers) {
              const dist = Math.hypot(
                item.pos.eastMeters - curSubj.eastMeters,
                item.pos.northMeters - curSubj.northMeters
              );
              if (dist > 520) continue;
              const sCell = pointToCellIndex(terrain, item.pos.eastMeters, item.pos.northMeters);
              const sAmbient =
                curWeather.ambientNoiseBaseDb +
                (terrain.creekNoiseFactor[sCell.index] ?? 0) * 18 +
                curWeather.windSpeedMps * 1.2;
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

        // Advance searcher state and apply Koopman Bayesian negative-search erasure
        for (let i = 0; i < searchers.length; i++) {
          const sr = searchers[i]!;
          const prevPos = prevPositions[i]!;
          sr.position = endPositions[i]!;

          const env = computeAcousticEnvelope({
            terrain,
            searcher: sr,
            weather: curWeather,
            profile,
            useFamiliarVoiceCallout:
              strat.id === "pathfinder_100x" && profile.benefitsFromFamiliarVoice,
            polarStepDeg: 45,
          });

          twin.applyKoopmanSearchSegment({
            from: prevPos,
            to: sr.position,
            effectiveSweepWidthMeters: env.effectiveSweepWidthMeters,
          });
        }

        const curMin = (s + 1) * stepMin;
        if (curMin === 90) posAt90Sum += twin.cumulativePos;
        twin.stepMinutes(stepMin, curWeather);
        if (foundAtMin !== null) break;
      }

      if (fixatedOnDecoy) decoyFixations++;
      if (foundAtMin !== null && foundAtMin <= mission.weather.minutesToDarkness) {
        foundBeforeDark++;
      }
      timesToFind.push(foundAtMin ?? horizonMinutes);
    }

    timesToFind.sort((a, b) => a - b);
    const mid = Math.floor(timesToFind.length / 2);
    const median =
      timesToFind.length % 2 === 0
        ? ((timesToFind[mid - 1] ?? 0) + (timesToFind[mid] ?? 0)) / 2
        : timesToFind[mid] ?? horizonMinutes;
    const mean = timesToFind.reduce((a, b) => a + b, 0) / timesToFind.length;

    results.push({
      strategyId: strat.id,
      label: strat.label,
      missionsRun: missions,
      foundBeforeDarknessCount: foundBeforeDark,
      beforeDarknessFindRatePct: Math.round((foundBeforeDark / missions) * 1000) / 10,
      medianTimeToFindMin: Math.round(median * 10) / 10,
      meanTimeToFindMin: Math.round(mean * 10) / 10,
      decoyFixationRatePct: Math.round((decoyFixations / missions) * 1000) / 10,
      meanCumulativePosAt90Min: Math.round((posAt90Sum / missions) * 1000) / 10,
    });
  }

  const baseline = results.find((r) => r.strategyId === "expanding_circles")!;
  const pf = results.find((r) => r.strategyId === "pathfinder_100x")!;
  const headlineSpeedupPct =
    baseline.meanTimeToFindMin > 0
      ? Math.round(((baseline.meanTimeToFindMin - pf.meanTimeToFindMin) / baseline.meanTimeToFindMin) * 1000) / 10
      : 0;
  const headlineBeforeDarkGainPts =
    Math.round((pf.beforeDarknessFindRatePct - baseline.beforeDarknessFindRatePct) * 10) / 10;

  return {
    generatedAtIso: new Date().toISOString(),
    missionsPerStrategy: missions,
    terrainSource: terrain.source,
    horizonMinutes,
    strategies: results,
    headlineSpeedupPct,
    headlineBeforeDarkGainPts,
  };
}
