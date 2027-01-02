/**
 * Positive-Control Mutant Verification Harness (Behavioral Contract Law).
 *
 * Every contract invariant MUST turn RED when its corresponding bug (mutant) is injected.
 * If ANY mutant survives silently, this runner exits non-zero so theater tests cannot pass.
 */
import {
  LOST_PERSON_PROFILES,
  LostPersonDigitalTwin,
  cellIndexToLocalCenter,
  clusterMultiFrameDetections,
  computeReceivedSoundLevelDb,
  computeTotalVariationDistance,
  createSyntheticCanyonTerrain,
  decodeSatelliteMicroPacket,
  encodeSatelliteMicroPacket,
  evaluateAndApplyClueFirewall,
  optimizeRidgeRelayPlacement,
  pointToCellIndex,
  predictAcousticTravelTimeMs,
  projectCameraFootprint,
  runCounterfactualInterviewAnalysis,
  selectMinimaxRobustCandidate,
  solveAcousticTdoa,
  type DroneTelemetrySample,
  type FieldClueAssessment,
  type FrameAnomalyBox,
  type SyncAudioDetection,
  type WeatherConditions,
} from "../src/index.js";

interface MutantCheck {
  id: string;
  description: string;
  verifyMutantIsCaught: () => { caughtRed: boolean; detail: string };
}

const WEATHER: WeatherConditions = {
  tempC: 8,
  windSpeedMps: 10,
  windBlowingTowardDeg: 180,
  precipMmPerHr: 0,
  daylightFraction: 0.7,
  minutesToDarkness: 90,
  ambientNoiseBaseDb: 32,
};

const canyon = createSyntheticCanyonTerrain();

const mutants: MutantCheck[] = [
  {
    id: "M1-leaky-probability-conservation",
    description: "Skipping Bayes renormalization after Koopman erasure must violate sum(POA) == 1.0",
    verifyMutantIsCaught: () => {
      const twin = new LostPersonDigitalTwin({
        terrain: canyon,
        profile: LOST_PERSON_PROFILES.hiker,
        ipp: { eastMeters: 0, northMeters: 150 },
        agentCount: 2000,
        seed: 1,
      });
      twin.stepMinutes(20, WEATHER);
      twin.applyKoopmanSearchSegment({
        from: { eastMeters: -150, northMeters: 150 },
        to: { eastMeters: 150, northMeters: 150 },
        effectiveSweepWidthMeters: 160,
      });
      // Inject mutant: scale weights down without renormalizing
      twin.applyLikelihoodField(() => 0.5, 0.5);
      // Force non-normalized rebuild
      (twin as unknown as { weight: Float64Array }).weight.forEach((v, i, arr) => {
        arr[i] = v * 0.6;
      });
      twin.rebuildAndNormalizePoa(true);
      const audit = twin.auditConservation();
      return {
        caughtRed: !audit.isConserved,
        detail: `totalConditionalProbability=${audit.totalConditionalProbability.toFixed(4)} (expected RED != 1.0)`,
      };
    },
  },
  {
    id: "M2-ignore-wind-refraction",
    description: "Ignoring wind refraction must fail upwind-vs-downwind acoustic asymmetry check",
    verifyMutantIsCaught: () => {
      const down = computeReceivedSoundLevelDb({
        terrain: canyon,
        sender: { eastMeters: -250, northMeters: 0 },
        receiver: { eastMeters: -250, northMeters: -240 },
        sourceLevelAt1mDb: 96,
        weather: WEATHER,
        ignoreWindForMutant: true,
      });
      const up = computeReceivedSoundLevelDb({
        terrain: canyon,
        sender: { eastMeters: -250, northMeters: 0 },
        receiver: { eastMeters: -250, northMeters: 240 },
        sourceLevelAt1mDb: 96,
        weather: WEATHER,
        ignoreWindForMutant: true,
      });
      const asymmetryDb = down.receivedDb - up.receivedDb;
      // Contract requires > 10 dB asymmetry; mutant collapses to ~0 dB -> caught RED!
      return {
        caughtRed: asymmetryDb <= 10,
        detail: `mutant asymmetry=${asymmetryDb.toFixed(2)} dB (contract requires > 10 dB)`,
      };
    },
  },
  {
    id: "M3-ignore-terrain-diffraction",
    description: "Ignoring 3D DEM ridges must fail cross-ridge attenuation contract",
    verifyMutantIsCaught: () => {
      const realBlocked = computeReceivedSoundLevelDb({
        terrain: canyon,
        sender: { eastMeters: 0, northMeters: 0 },
        receiver: { eastMeters: 1100, northMeters: 0 },
        sourceLevelAt1mDb: 96,
        weather: WEATHER,
      });
      const mutantBlocked = computeReceivedSoundLevelDb({
        terrain: canyon,
        sender: { eastMeters: 0, northMeters: 0 },
        receiver: { eastMeters: 1100, northMeters: 0 },
        sourceLevelAt1mDb: 96,
        weather: WEATHER,
        ignoreTerrainForMutant: true,
      });
      const diffLossDrop = realBlocked.diffractionLossDb - mutantBlocked.diffractionLossDb;
      return {
        caughtRed: mutantBlocked.diffractionLossDb < 12 && diffLossDrop > 14,
        detail: `mutant diffractionLoss=${mutantBlocked.diffractionLossDb.toFixed(2)} dB vs real=${realBlocked.diffractionLossDb.toFixed(2)} dB`,
      };
    },
  },
  {
    id: "M4-skip-tdoa-ridge-occlusion-guard",
    description: "Skipping DEM ridge occlusion check must falsely lock occluded canyon echoes",
    verifyMutantIsCaught: () => {
      const trueSource = { eastMeters: 0, northMeters: 0 };
      const t0 = 1_798_800_000_000;
      const detections: SyncAudioDetection[] = [
        {
          searcherId: "west-occluded",
          position: { eastMeters: -1200, northMeters: 50 },
          arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, { eastMeters: -1200, northMeters: 50 }, WEATHER),
          snrDb: 8,
          confidenceNoul: 0.75,
        },
        {
          searcherId: "east-occluded",
          position: { eastMeters: 1200, northMeters: -50 },
          arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, { eastMeters: 1200, northMeters: -50 }, WEATHER),
          snrDb: 8,
          confidenceNoul: 0.75,
        },
        {
          searcherId: "valley-open",
          position: { eastMeters: 0, northMeters: 300 },
          arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, { eastMeters: 0, northMeters: 300 }, WEATHER),
          snrDb: 12,
          confidenceNoul: 0.85,
        },
      ];
      const mutantSol = solveAcousticTdoa({
        terrain: canyon,
        detections,
        weather: WEATHER,
        skipOcclusionCheckForMutant: true,
      });
      // Contract requires status === "ambiguous_occluded"; mutant wrongly returns "locked" -> caught RED!
      return {
        caughtRed: mutantSol.status !== "ambiguous_occluded",
        detail: `mutant status=${mutantSol.status} (contract requires ambiguous_occluded)`,
      };
    },
  },
  {
    id: "M5-ignore-wind-tdoa-advection",
    description: "Ignoring wind advection in TDOA must degrade high-wind localization accuracy beyond contract bound",
    verifyMutantIsCaught: () => {
      const trueSource = { eastMeters: -80, northMeters: 120 };
      const gale: WeatherConditions = { ...WEATHER, windSpeedMps: 18, windBlowingTowardDeg: 90 };
      const t0 = 1_798_800_000_000;
      const sensors = [
        { id: "p1", pos: { eastMeters: -380, northMeters: -250 } },
        { id: "p2", pos: { eastMeters: 340, northMeters: -120 } },
        { id: "p3", pos: { eastMeters: -40, northMeters: 480 } },
      ];
      const detections: SyncAudioDetection[] = sensors.map((s) => ({
        searcherId: s.id,
        position: s.pos,
        arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, s.pos, gale),
        snrDb: 14,
        confidenceNoul: 0.92,
      }));
      const mutantSol = solveAcousticTdoa({
        terrain: canyon,
        detections,
        weather: gale,
        ignoreWindForMutant: true,
      });
      const err = mutantSol.estimatedPoint
        ? Math.hypot(
            mutantSol.estimatedPoint.eastMeters - trueSource.eastMeters,
            mutantSol.estimatedPoint.northMeters - trueSource.northMeters
          )
        : Infinity;
      // Contract requires < 8m exact recovery; ignoring 18 m/s crosswind pushes error > 12m -> caught RED!
      return {
        caughtRed: err > 8,
        detail: `mutant wind-blind TDOA error=${err.toFixed(1)}m (contract requires < 8m)`,
      };
    },
  },
  {
    id: "M6-bypass-clue-firewall",
    description: "Bypassing calibrated clue firewall must let decoy trash hijack the probability surface",
    verifyMutantIsCaught: () => {
      const twin = new LostPersonDigitalTwin({
        terrain: canyon,
        profile: LOST_PERSON_PROFILES.hiker,
        ipp: { eastMeters: 0, northMeters: 200 },
        agentCount: 4000,
        seed: 77,
      });
      twin.stepMinutes(45, WEATHER);
      const decoy: FieldClueAssessment = {
        clueId: "decoy-hijack",
        location: { eastMeters: 450, northMeters: -250 },
        description: "Old unrelated candy wrapper",
        matchesSubjectNoul: 0.1,
        freshnessValidNoul: 0.15,
        notDecoyNoul: 0.1,
        influenceRadiusMeters: 300,
        timestampUnixMs: Date.now(),
      };
      const res = evaluateAndApplyClueFirewall(twin, decoy, { bypassFirewallForMutant: true });
      // Contract requires quarantined_decoy and TV shift < 0.02; mutant shifts massively -> caught RED!
      return {
        caughtRed: res.verdict !== "quarantined_decoy" && res.totalVariationShift > 0.1,
        detail: `mutant verdict=${res.verdict}, totalVariationShift=${res.totalVariationShift}`,
      };
    },
  },
  {
    id: "M7-corrupted-satellite-micropacket",
    description: "Tampering 1 digit in a 160-byte PF1 satellite SMS packet must fail FNV-1a checksum gate",
    verifyMutantIsCaught: () => {
      const pkt = encodeSatelliteMicroPacket({
        searcherId: "bravo2",
        position: { eastMeters: 120, northMeters: -340 },
        pathDeltasMeters: [{ dEastMeters: 30, dNorthMeters: -25 }],
        ambientDb: 48,
        sweepWidthMeters: 110,
        timestampSec: 1798802000,
      });
      const corrupted = pkt.replace("120", "129");
      let threw = false;
      try {
        decodeSatelliteMicroPacket(corrupted);
      } catch {
        threw = true;
      }
      return {
        caughtRed: threw,
        detail: `corrupted packet length=${pkt.length}B, rejected=${threw}`,
      };
    },
  },
  {
    id: "M8-unnormalized-koopman-swath",
    description: "Skipping lateral kernel normalization and midpoint sampling must violate L * W ± 8% Koopman effort conservation",
    verifyMutantIsCaught: () => {
      const L = 180;
      const W = 250;
      const expectedArea = L * W;
      const from = { eastMeters: -90, northMeters: 0 };
      const to = { eastMeters: 90, northMeters: 0 };

      // Real implementation satisfies L * W ± 8%
      const twin = new LostPersonDigitalTwin({
        terrain: canyon,
        profile: LOST_PERSON_PROFILES.hiker,
        ipp: { eastMeters: 0, northMeters: 0 },
        agentCount: 1000,
        seed: 88,
      });
      const realRes = twin.applyKoopmanSearchSegment({
        from,
        to,
        effectiveSweepWidthMeters: W,
      });
      const realErrRatio = Math.abs(realRes.sweptAreaMeters2 - expectedArea) / expectedArea;

      // Mutant: legacy unnormalized swath (s = 0..steps endpoint double-count + unnormalized lateral Gaussian weights)
      const cellArea = canyon.cellSizeMeters * canyon.cellSizeMeters;
      const halfWidth = W * 0.5;
      const sampleStep = Math.max(10, canyon.cellSizeMeters * 0.4);
      const steps = Math.max(1, Math.ceil(L / sampleStep));
      const stepLen = L / steps;
      const cutoff = halfWidth + canyon.cellSizeMeters * 0.5;
      const swathCellRadius = Math.max(0, Math.ceil(cutoff / canyon.cellSizeMeters));
      const lateralSigma = Math.max(10, halfWidth);
      const dx = to.eastMeters - from.eastMeters;
      const dy = to.northMeters - from.northMeters;
      let mutantSweptArea = 0;

      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        const px = from.eastMeters + dx * t;
        const py = from.northMeters + dy * t;
        const centerCell = pointToCellIndex(canyon, px, py);
        if (!centerCell.inBounds) continue;
        for (let dr = -swathCellRadius; dr <= swathCellRadius; dr++) {
          for (let dc = -swathCellRadius; dc <= swathCellRadius; dc++) {
            const r = centerCell.row + dr;
            const c = centerCell.col + dc;
            if (r < 0 || r >= canyon.rows || c < 0 || c >= canyon.cols) continue;
            const idx = r * canyon.cols + c;
            const cCenter = cellIndexToLocalCenter(canyon, idx);
            const dist = Math.hypot(cCenter.eastMeters - px, cCenter.northMeters - py);
            if (dist > cutoff) continue;
            const lateralWeight = Math.exp(-((dist / lateralSigma) ** 2));
            // Buggy: omits division by weightSum and double-counts endpoints (s = 0..steps)
            const unnormalizedCov = ((stepLen * W) / cellArea) * lateralWeight;
            mutantSweptArea += unnormalizedCov * cellArea;
          }
        }
      }

      const mutantErrRatio = Math.abs(mutantSweptArea - expectedArea) / expectedArea;
      return {
        caughtRed: realErrRatio <= 0.08 && mutantErrRatio > 0.08,
        detail: `realArea=${Math.round(realRes.sweptAreaMeters2)}m² (err ${(realErrRatio * 100).toFixed(2)}%) vs unnormalized mutantArea=${Math.round(mutantSweptArea)}m² (err ${(mutantErrRatio * 100).toFixed(1)}%, contract <= 8%)`,
      };
    },
  },
  {
    id: "M9-leaky-quarantine-drift",
    description: "Applying even a small leaky likelihood boost on 20 repeated 0.349 near-threshold decoys must violate 0.000000 zero-drift contract",
    verifyMutantIsCaught: () => {
      const opts = {
        terrain: canyon,
        profile: LOST_PERSON_PROFILES.hiker,
        ipp: { eastMeters: 0, northMeters: 200 },
        agentCount: 3000,
        seed: 91,
      };
      const baselineTwin = new LostPersonDigitalTwin(opts);
      baselineTwin.stepMinutes(30, WEATHER);
      const realTwin = new LostPersonDigitalTwin(opts);
      realTwin.stepMinutes(30, WEATHER);
      const mutantTwin = new LostPersonDigitalTwin(opts);
      mutantTwin.stepMinutes(30, WEATHER);

      for (let i = 0; i < 20; i++) {
        const loc = { eastMeters: 420 + (i % 4) * 25, northMeters: -320 };
        const decoy: FieldClueAssessment = {
          clueId: `m9-decoy-${i}`,
          location: loc,
          description: "Near-threshold unrelated wrapper",
          matchesSubjectNoul: 0.349,
          freshnessValidNoul: 0.349,
          notDecoyNoul: 0.349,
          influenceRadiusMeters: 240,
          timestampUnixMs: 1_800_000_000_000 + i * 1000,
        };
        evaluateAndApplyClueFirewall(realTwin, decoy);

        // Mutant: leaky quarantine applies small LR = 1.08 instead of exact 1.0 no-op
        mutantTwin.applyLikelihoodField((east, north) => {
          const dist = Math.hypot(east - loc.eastMeters, north - loc.northMeters);
          return 1 + 0.08 * Math.exp(-((dist / 240) ** 2));
        }, 1.0);
      }

      const realDrift = computeTotalVariationDistance(baselineTwin, realTwin);
      const mutantDrift = computeTotalVariationDistance(baselineTwin, mutantTwin);
      return {
        caughtRed: realDrift === 0 && mutantDrift > 0.005,
        detail: `real 20x-decoy drift=${realDrift.toFixed(6)} vs leaky mutant drift=${mutantDrift.toFixed(4)} (contract requires exact 0.000000)`,
      };
    },
  },
  {
    id: "M10-ignore-exited-mass-containment",
    description: "Comparing 95% containment against raw 0.95 instead of 0.95 * sum(poaGrid) must over-select cells whenever exited mass > 5%",
    verifyMutantIsCaught: () => {
      const fixtureCells = [0.6, 0.17, 0.03]; // sum(poaGrid) = 0.80, exitedProbability = 0.20

      const selectCellsActive = (cells: number[]): number => {
        const sorted = cells.filter((p) => p > 0).sort((a, b) => b - a);
        const target = 0.95 * sorted.reduce((a, b) => a + b, 0);
        let acc = 0;
        let count = 0;
        for (const p of sorted) {
          acc += p;
          count++;
          if (acc >= target) break;
        }
        return count;
      };

      const selectCellsMutantIgnoreExited = (cells: number[]): number => {
        const sorted = cells.filter((p) => p > 0).sort((a, b) => b - a);
        let acc = 0;
        let count = 0;
        for (const p of sorted) {
          acc += p;
          count++;
          if (acc >= 0.95) break; // Buggy: ignores exited mass!
        }
        return count;
      };

      const realFixtureCells = selectCellsActive(fixtureCells);
      const mutantFixtureCells = selectCellsMutantIgnoreExited(fixtureCells);

      // Also verify against a live exited counterfactual twin from @pathfinder/core
      const smallTerrain = createSyntheticCanyonTerrain({ cols: 24, rows: 24, cellSizeMeters: 50 });
      const analysis = runCounterfactualInterviewAnalysis({
        terrain: smallTerrain,
        weather: WEATHER,
        baseProfile: LOST_PERSON_PROFILES.hiker,
        ipp: { eastMeters: 0, northMeters: -320 },
        elapsedMinutes: 10,
        searchers: [],
        observations: [],
        questions: [
          {
            questionId: "m10-q",
            question: "containment",
            rationale: "mutant check",
            options: [{ optionId: "b1", label: "b1", summary: "b1", supportingQuote: "" }],
          },
        ],
        seed: 10,
        branchAgentCount: 1500,
      });
      const branch = analysis.questions[0]!.branches[0]!;
      const cellAreaKm2 = (smallTerrain.cellSizeMeters * smallTerrain.cellSizeMeters) / 1_000_000;
      const mutantLiveArea =
        Math.round(selectCellsMutantIgnoreExited(branch.poaGrid) * cellAreaKm2 * 100) / 100;

      return {
        caughtRed:
          realFixtureCells === 2 &&
          mutantFixtureCells !== 2 &&
          branch.exitedProbability > 0.2 &&
          mutantLiveArea > branch.containment95AreaKm2,
        detail: `fixture real=${realFixtureCells} cells vs mutant=${mutantFixtureCells} cells; live exited=${(branch.exitedProbability * 100).toFixed(1)}% realArea=${branch.containment95AreaKm2}km² vs mutantArea=${mutantLiveArea}km²`,
      };
    },
  },
  {
    id: "M11-2d-flat-tdoa-ignores-elevation",
    description: "Ignoring 3D elevation dz in TDOA solver must degrade steep-canyon localization beyond contract error bound",
    verifyMutantIsCaught: () => {
      const steepCanyon = createSyntheticCanyonTerrain({ ridgeHeightMeters: 360 });
      const flatMutantTerrain = {
        ...steepCanyon,
        elevMeters: new Float32Array(steepCanyon.elevMeters.length).fill(420),
      };
      const calm: WeatherConditions = { ...WEATHER, windSpeedMps: 0 };
      const trueSource = { eastMeters: 350, northMeters: 0 };
      const sensors = [
        { id: "s1", pos: { eastMeters: 0, northMeters: -250 } },
        { id: "s2", pos: { eastMeters: 0, northMeters: 250 } },
        { id: "s3", pos: { eastMeters: 620, northMeters: 50 } },
        { id: "s4", pos: { eastMeters: 580, northMeters: -220 } },
      ];
      const t0 = 1_800_000_000_000;
      const detections3D: SyncAudioDetection[] = sensors.map((s) => ({
        searcherId: s.id,
        position: s.pos,
        arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, s.pos, calm, steepCanyon),
        snrDb: 15,
        confidenceNoul: 0.95,
      }));

      const realSol3D = solveAcousticTdoa({
        terrain: steepCanyon,
        detections: detections3D,
        weather: calm,
      });
      const mutantSol2D = solveAcousticTdoa({
        terrain: flatMutantTerrain,
        detections: detections3D,
        weather: calm,
      });

      const err3D = realSol3D.estimatedPoint
        ? Math.hypot(
            realSol3D.estimatedPoint.eastMeters - trueSource.eastMeters,
            realSol3D.estimatedPoint.northMeters - trueSource.northMeters
          )
        : Infinity;
      const err2D = mutantSol2D.estimatedPoint
        ? Math.hypot(
            mutantSol2D.estimatedPoint.eastMeters - trueSource.eastMeters,
            mutantSol2D.estimatedPoint.northMeters - trueSource.northMeters
          )
        : Infinity;

      return {
        caughtRed: err3D < 8 && err2D > 15,
        detail: `real 3D TDOA err=${err3D.toFixed(1)}m vs 2D-flat mutant err=${err2D.toFixed(1)}m (contract requires < 8m)`,
      };
    },
  },
  {
    id: "M12-single-scenario-relay-ignores-minimax",
    description: "Picking ridge relay by single-scenario gain instead of minimax worst-case gain must fail multi-scenario robustness contract",
    verifyMutantIsCaught: () => {
      const candidateGains = [
        [40, 0], // Ridge A: great on Scenario 0, 0% blind on Scenario 1
        [0, 38], // Ridge B: 0% blind on Scenario 0, great on Scenario 1
        [22, 21], // Ridge C: minimax-optimal (+21% worst-case across both scenarios)
      ];

      const realSelection = selectMinimaxRobustCandidate(candidateGains);

      // Mutant: optimizes Scenario 0 only, ignoring worst-case across scenarios
      let mutantBestIdx = -1;
      let mutantBestScenario0 = -Infinity;
      for (let i = 0; i < candidateGains.length; i++) {
        const g0 = candidateGains[i]![0]!;
        if (g0 > mutantBestScenario0) {
          mutantBestScenario0 = g0;
          mutantBestIdx = i;
        }
      }
      const mutantWorstCase = Math.min(...candidateGains[mutantBestIdx]!);

      return {
        caughtRed:
          realSelection.bestIndex === 2 &&
          realSelection.worstCaseGain === 21 &&
          mutantBestIdx !== 2 &&
          mutantWorstCase <= 0,
        detail: `real minimax index=${realSelection.bestIndex} (worstCase=+${realSelection.worstCaseGain}%) vs single-scenario mutant index=${mutantBestIdx} (worstCase=+${mutantWorstCase}%)`,
      };
    },
  },
  {
    id: "M13-ignore-canopy-aerial-pod",
    description: "Treating 85% dense canopy as open meadow (effectiveAerialPod >= 0.70) must violate Contract 15 canopy attenuation check",
    verifyMutantIsCaught: () => {
      const openMeadow = {
        ...canyon,
        canopyDensity: new Float32Array(canyon.canopyDensity.length).fill(0.05),
      };
      const denseForest = {
        ...canyon,
        canopyDensity: new Float32Array(canyon.canopyDensity.length).fill(0.85),
      };
      const sample: DroneTelemetrySample = {
        timeSec: 5,
        position: { eastMeters: 0, northMeters: 150 },
        altitudeAglMeters: 45,
        headingDeg: 180,
        gimbalPitchDeg: -85,
        fovHorizontalDeg: 78,
        fovVerticalDeg: 50,
      };

      const realOpen = projectCameraFootprint(openMeadow, sample);
      const realDense = projectCameraFootprint(denseForest, sample);
      const realRatio = realOpen.effectiveAerialPod / realDense.effectiveAerialPod;

      // Mutant: ignores 85% forest canopy and computes POD as open meadow (0.05 canopy)
      const mutantDense = projectCameraFootprint(openMeadow, sample);
      const mutantRatio = realOpen.effectiveAerialPod / mutantDense.effectiveAerialPod;

      return {
        caughtRed:
          realRatio > 2.5 &&
          mutantDense.effectiveAerialPod >= 0.7 &&
          mutantRatio <= 2.5,
        detail: `real open/dense POD=${realOpen.effectiveAerialPod.toFixed(3)}/${realDense.effectiveAerialPod.toFixed(3)} (${realRatio.toFixed(2)}x > 2.5x) vs canopy-blind mutant dense POD=${mutantDense.effectiveAerialPod.toFixed(3)} (${mutantRatio.toFixed(2)}x, violates Contract 15)`,
      };
    },
  },
  {
    id: "M14-accept-single-frame-glare",
    description: "Promoting frameHits === 1 sun-glare hits to uncertain_preview instead of quarantining must violate Contract 15 glare rejection",
    verifyMutantIsCaught: () => {
      const boxes: FrameAnomalyBox[] = [
        {
          boxId: "m14-glare",
          frameIndex: 1,
          timeSec: 1.0,
          imageX: 0.82,
          imageY: 0.2,
          widthNorm: 0.03,
          heightNorm: 0.03,
          colorContrastScore: 0.92,
          pixelArea: 250,
          projectedPoint: { eastMeters: 420, northMeters: -310 },
          labelHint: "specular creek glare",
        },
        {
          boxId: "m14-t1",
          frameIndex: 1,
          timeSec: 1.0,
          imageX: 0.5,
          imageY: 0.5,
          widthNorm: 0.04,
          heightNorm: 0.04,
          colorContrastScore: 0.88,
          pixelArea: 380,
          projectedPoint: { eastMeters: -120, northMeters: 160 },
          labelHint: "bright orange jacket",
        },
        {
          boxId: "m14-t2",
          frameIndex: 2,
          timeSec: 2.0,
          imageX: 0.5,
          imageY: 0.5,
          widthNorm: 0.04,
          heightNorm: 0.04,
          colorContrastScore: 0.89,
          pixelArea: 400,
          projectedPoint: { eastMeters: -115, northMeters: 165 },
          labelHint: "bright orange jacket",
        },
        {
          boxId: "m14-t3",
          frameIndex: 3,
          timeSec: 3.0,
          imageX: 0.5,
          imageY: 0.5,
          widthNorm: 0.04,
          heightNorm: 0.04,
          colorContrastScore: 0.9,
          pixelArea: 390,
          projectedPoint: { eastMeters: -124, northMeters: 155 },
          labelHint: "bright orange jacket",
        },
      ];

      const realRes = clusterMultiFrameDetections(boxes, {
        clusterRadiusMeters: 32,
        minFramesForPersistence: 2,
      });
      const realGlare = realRes.tracks.find((t) => t.frameHits === 1);

      // Mutant: accepts 1-frame hits into uncertain_preview (minFramesForPersistence = 1)
      const mutantRes = clusterMultiFrameDetections(boxes, {
        clusterRadiusMeters: 32,
        minFramesForPersistence: 1,
      });
      const mutantGlare = mutantRes.tracks.find((t) => t.frameHits === 1);

      return {
        caughtRed:
          realRes.singleFrameGlareCount === 1 &&
          realGlare?.disposition === "quarantined" &&
          mutantRes.singleFrameGlareCount === 0 &&
          mutantGlare?.disposition === "uncertain_preview",
        detail: `real singleFrameGlareCount=${realRes.singleFrameGlareCount} (${realGlare?.disposition}) vs mutant singleFrameGlareCount=${mutantRes.singleFrameGlareCount} (${mutantGlare?.disposition}, violates Contract 15)`,
      };
    },
  },
  {
    id: "M15-ignore-starlink-wifi-45m-range-cap",
    description: "Computing 4 km coverage while claiming starlink_wifi (45m) must violate Contract 16 strict 45m range cap",
    verifyMutantIsCaught: () => {
      const smallCanyon = createSyntheticCanyonTerrain({ cols: 48, rows: 48, cellSizeMeters: 50 });
      const twin = new LostPersonDigitalTwin({
        terrain: smallCanyon,
        profile: LOST_PERSON_PROFILES.hiker,
        ipp: { eastMeters: 150, northMeters: 100 },
        agentCount: 1500,
        seed: 1515,
      });
      twin.stepMinutes(30, WEATHER);
      const existingTowers = [{ position: { eastMeters: -1500, northMeters: 0 }, antennaHeightMeters: 25 }];

      const realWifi = optimizeRidgeRelayPlacement({
        terrain: smallCanyon,
        poaGrid: twin.poaGrid,
        existingTowers,
        hardwareProfile: "starlink_wifi",
        candidateCount: 8,
      });

      // Mutant: claims starlink_wifi profile while computing 4000m range coverage
      const mutantWifi = optimizeRidgeRelayPlacement({
        terrain: smallCanyon,
        poaGrid: twin.poaGrid,
        existingTowers,
        hardwareProfile: "starlink_wifi",
        maxRangeMeters: 4000,
        candidateCount: 8,
      });

      const countCellsGainingBeyond45m = (res: typeof realWifi): number => {
        let leaked = 0;
        for (let i = 0; i < res.optimizedSignalGrid.length; i++) {
          const pt = cellIndexToLocalCenter(smallCanyon, i);
          const dist = Math.hypot(
            pt.eastMeters - res.recommendedRelayPoint.eastMeters,
            pt.northMeters - res.recommendedRelayPoint.northMeters
          );
          if (dist > 45 && (res.optimizedSignalGrid[i] ?? 0) - (res.baselineSignalGrid[i] ?? 0) > 1e-6) {
            leaked++;
          }
        }
        return leaked;
      };

      const realLeaked = countCellsGainingBeyond45m(realWifi);
      const mutantLeaked = countCellsGainingBeyond45m(mutantWifi);

      return {
        caughtRed:
          realWifi.maxRangeMeters === 45 &&
          realLeaked === 0 &&
          mutantWifi.hardwareProfile === "starlink_wifi" &&
          mutantLeaked > 0,
        detail: `real starlink_wifi leakedBeyond45m=${realLeaked} cells vs 4km-mutant claiming starlink_wifi leakedBeyond45m=${mutantLeaked} cells (contract requires 0)`,
      };
    },
  },
];

let survived = 0;
console.log("=== PATHFINDER Positive-Control Mutant Verification ===");
for (const m of mutants) {
  const result = m.verifyMutantIsCaught();
  const badge = result.caughtRed ? "KILLED (RED PROVEN)" : "SURVIVED (WEAK CHECK!)";
  console.log(`[${badge}] ${m.id}: ${result.detail}`);
  if (!result.caughtRed) survived++;
}

if (survived > 0) {
  console.error(`\nFAIL: ${survived} positive-control mutant(s) survived!`);
  process.exit(1);
}
console.log(`\nPASS: All ${mutants.length}/${mutants.length} positive-control mutants killed cleanly.`);
