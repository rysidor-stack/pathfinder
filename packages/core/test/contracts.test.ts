import { describe, expect, it } from "vitest";
import {
  LOST_PERSON_PROFILES,
  LostPersonDigitalTwin,
  MISSION_PRESETS,
  MissionEventLedger,
  RELAY_HARDWARE_PROFILES,
  cellIndexToLocalCenter,
  clusterMultiFrameDetections,
  computeAcousticEnvelope,
  computeCellShadowGrid,
  computeEnvironmentalUrgency,
  computeMinimaxRegretScore,
  computeMultiModalCanopySplit,
  computeReceivedSoundLevelDb,
  computeSplitAcousticCooperation,
  computeTotalVariationDistance,
  countGsm7Septets,
  createBlindAcousticDrillDetections,
  createSyntheticCanyonTerrain,
  decodeOfflinePacketV2,
  decodeSatelliteMicroPacket,
  decodeTerrariumPixelMeters,
  encodeOfflinePacketV2,
  encodeSatelliteMicroPacket,
  encodeTerrariumPixelMeters,
  estimateAmbientNoiseDb,
  evaluateAndApplyClueFirewall,
  extractGroundedWitnessAmbiguities,
  fetchTerrariumTerrainGrid,
  findBestCooperativePair,
  generateOptimalDroneCorridorPath,
  optimizeRidgeRelayPlacement,
  optimizeRobustMinimaxRelay,
  optimizeSwarmAssignments,
  parseDjiSrtTelemetry,
  pointToCellIndex,
  predictAcousticTravelTimeMs,
  projectCameraFootprint,
  projectImagePointToGround,
  rankQuestionByMinimaxRegret,
  raycastTerrainBarrier,
  reconstructMicroPacketPath,
  reconstructPacketV2Path,
  runCounterfactualInterviewAnalysis,
  runSarBenchmark,
  sampleElevationMeters,
  selectMinimaxRobustCandidate,
  solveAcousticTdoa,
  speedOfSoundMps,
  toblerSpeedMps,
  type DroneTelemetrySample,
  type FieldClueAssessment,
  type FrameAnomalyBox,
  type LocalPointMeters,
  type SearcherState,
  type SyncAudioDetection,
  type WeatherConditions,
} from "../src/index.js";

const DEFAULT_WEATHER: WeatherConditions = {
  tempC: 8,
  windSpeedMps: 7.5,
  windBlowingTowardDeg: 180, // Strong wind blowing due South
  precipMmPerHr: 0,
  daylightFraction: 0.75,
  minutesToDarkness: 90,
  ambientNoiseBaseDb: 32,
};

describe("Contract 1 — Terrarium DEM & Real 3D Terrain Physics", () => {
  it("decodes and roundtrips AWS Terrarium RGB pixels within 5mm across extreme Earth elevations", () => {
    const goldenElevations = [-86.0, 0.0, 412.75, 1845.25, 4392.0, 8848.86];
    for (const elev of goldenElevations) {
      const [r, g, b] = encodeTerrariumPixelMeters(elev);
      const decoded = decodeTerrariumPixelMeters(r, g, b);
      expect(Math.abs(decoded - elev)).toBeLessThan(0.005);
    }
    // Canonical white pixel (255,255,255) = 32767.996m
    expect(decodeTerrariumPixelMeters(255, 255, 255)).toBeCloseTo(32767.996, 2);
  });

  it("computes real 3D ridge acoustic diffraction and RF cell-death shadows", () => {
    const canyon = createSyntheticCanyonTerrain();

    // Along central valley floor (clear LOS)
    const clearRay = raycastTerrainBarrier(
      canyon,
      { eastMeters: 0, northMeters: 200 },
      { eastMeters: 0, northMeters: -200 }
    );
    expect(clearRay.isLineOfSightClear).toBe(true);
    expect(clearRay.diffractionLossDb).toBe(0);

    // Across the 180m east ridge (east=0 -> east=1100)
    const blockedRay = raycastTerrainBarrier(
      canyon,
      { eastMeters: 0, northMeters: 0 },
      { eastMeters: 1100, northMeters: 0 }
    );
    expect(blockedRay.isLineOfSightClear).toBe(false);
    expect(blockedRay.maxObstructionMeters).toBeGreaterThan(100);
    expect(blockedRay.diffractionLossDb).toBeGreaterThan(14);

    // Cell tower on far west side should cast an RF shadow behind the east ridge
    const rfGrid = computeCellShadowGrid(canyon, [
      { position: { eastMeters: -1600, northMeters: 0 }, antennaHeightMeters: 30 },
    ]);
    const westFaceIdx = pointToCellIndex(canyon, -1200, 0).index;
    const behindEastRidgeIdx = pointToCellIndex(canyon, 1200, 0).index;
    expect(rfGrid[westFaceIdx]!).toBeGreaterThan(0.6);
    expect(rfGrid[behindEastRidgeIdx]!).toBeLessThan(0.25);
  });

  it("follows Tobler's hiking speed curve peaking near -5% gentle downhill", () => {
    const gentleDown = toblerSpeedMps(-0.05);
    const flat = toblerSpeedMps(0);
    const steepUp = toblerSpeedMps(0.5);
    expect(gentleDown).toBeCloseTo(6 / 3.6, 2);
    expect(gentleDown).toBeGreaterThan(flat);
    expect(flat).toBeGreaterThan(steepUp);
    expect(steepUp).toBeLessThan(0.4);
  });

  it("fetches and decodes LIVE AWS Terrarium elevation tiles for Henry W. Coe State Park, CA", async () => {
    const preset = MISSION_PRESETS.henry_coe!;
    const grid = await fetchTerrariumTerrainGrid({
      origin: preset.origin,
      halfExtentMeters: 1000,
      cellSizeMeters: 100,
      zoom: 12,
    });
    expect(grid.source).toBe("aws-terrarium-z12");
    let minElev = Infinity;
    let maxElev = -Infinity;
    let maxSlope = 0;
    for (let i = 0; i < grid.elevMeters.length; i++) {
      const z = grid.elevMeters[i]!;
      if (z < minElev) minElev = z;
      if (z > maxElev) maxElev = z;
      if (grid.slopeTan[i]! > maxSlope) maxSlope = grid.slopeTan[i]!;
    }
    // Henry W. Coe / Hunting Hollow Diablo Range terrain spans ~250m–950m with real canyon relief
    expect(minElev).toBeGreaterThan(150);
    expect(maxElev).toBeLessThan(1200);
    expect(maxElev - minElev).toBeGreaterThan(120);
    expect(maxSlope).toBeGreaterThan(0.15);
  }, 20_000);
});

describe("Contract 2 — 10,000-Agent Lost-Person Digital Twin & Probability Conservation", () => {
  it("conserves total probability === 1.000000 across stepping, Koopman erasure, and Bayes updates", () => {
    const canyon = createSyntheticCanyonTerrain();
    const twin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: 300 },
      agentCount: 10_000,
      seed: 42,
    });

    expect(twin.auditConservation().isConserved).toBe(true);

    // Step 45 minutes across real canyon terrain
    twin.stepMinutes(45, DEFAULT_WEATHER);
    expect(twin.auditConservation().isConserved).toBe(true);

    // Pick top hotspot and an untouched distant hotspot to verify Bayes' rule lift
    const [topHotspot, ...others] = twin.getHotspots(20);
    expect(topHotspot).toBeDefined();
    const farHotspot = others.find(
      (h) =>
        Math.hypot(
          h.point.eastMeters - topHotspot!.point.eastMeters,
          h.point.northMeters - topHotspot!.point.northMeters
        ) > 400
    );
    expect(farHotspot).toBeDefined();

    const prevTopPoa = twin.poaGrid[topHotspot!.cellIndex]!;
    const prevFarPoa = twin.poaGrid[farHotspot!.cellIndex]!;

    // Sweep straight across the top hotspot with zero find (negative search update)
    const sweep1 = twin.applyKoopmanSearchSegment({
      from: { eastMeters: topHotspot!.point.eastMeters - 120, northMeters: topHotspot!.point.northMeters },
      to: { eastMeters: topHotspot!.point.eastMeters + 120, northMeters: topHotspot!.point.northMeters },
      effectiveSweepWidthMeters: 140,
    });

    expect(sweep1.deltaPos).toBeGreaterThan(0);
    expect(twin.cumulativePos).toBeCloseTo(sweep1.deltaPos, 6);
    expect(twin.auditConservation().isConserved).toBe(true);

    // Swept hotspot drops; untouched distant hotspot RISES via Bayes normalization!
    expect(twin.poaGrid[topHotspot!.cellIndex]!).toBeLessThan(prevTopPoa);
    expect(twin.poaGrid[farHotspot!.cellIndex]!).toBeGreaterThan(prevFarPoa);
  });

  it("differentiates Koester ISRID subject profiles (hiker vs toddler mobility)", () => {
    const canyon = createSyntheticCanyonTerrain();
    const hikerTwin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: 200 },
      agentCount: 4000,
      seed: 101,
    });
    const toddlerTwin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.child_1_3,
      ipp: { eastMeters: 0, northMeters: 200 },
      agentCount: 4000,
      seed: 101,
    });

    hikerTwin.stepMinutes(60, DEFAULT_WEATHER);
    toddlerTwin.stepMinutes(60, DEFAULT_WEATHER);

    const meanRadius = (twin: LostPersonDigitalTwin) => {
      const pts = twin.sampleParticles(2000);
      const sum = pts.reduce(
        (acc, p) => acc + Math.hypot(p.eastMeters - 0, p.northMeters - 200),
        0
      );
      return sum / pts.length;
    };

    expect(meanRadius(hikerTwin)).toBeGreaterThan(meanRadius(toddlerTwin) * 2.2);

    // Verify environmental urgency rises sharply in cold wet darkness
    const mildUrg = computeEnvironmentalUrgency(
      { ...DEFAULT_WEATHER, tempC: 18, windSpeedMps: 1, minutesToDarkness: 240 },
      15
    );
    const harshUrg = computeEnvironmentalUrgency(
      { ...DEFAULT_WEATHER, tempC: -2, windSpeedMps: 11, precipMmPerHr: 3, minutesToDarkness: 10 },
      120
    );
    expect(harshUrg.urgencyScore).toBeGreaterThan(mildUrg.urgencyScore + 0.45);
    expect(harshUrg.priorityBand).toBe("critical_exposure");
  });
});

describe("Contract 3 — Two-Way Asymmetric Acoustic Physics & Dynamic Swarm Spacing", () => {
  it("enforces wind refraction asymmetry, live mic dB creek collapse, ridge blockage, and familiar-voice boost", () => {
    const canyon = createSyntheticCanyonTerrain();

    const baseSearcher: SearcherState = {
      id: "s1",
      callsign: "Alpha-1",
      modality: "foot",
      position: { eastMeters: -250, northMeters: 0 }, // Quiet bench off creek
      headingDeg: 180,
      speedMps: 1.2,
      calloutSourceLevelDb: 96,
      detectionSnrThresholdDb: 6,
      isOnline: true,
      lastUpdateUnixMs: Date.now(),
    };

    // 1. One-way wind refraction: shouting downwind (South = 180 deg) reaches much farther than upwind (North = 0 deg)
    const downwindLevel = computeReceivedSoundLevelDb({
      terrain: canyon,
      sender: baseSearcher.position,
      receiver: { eastMeters: -250, northMeters: -240 }, // South (downwind)
      sourceLevelAt1mDb: 96,
      weather: DEFAULT_WEATHER,
    });
    const upwindLevel = computeReceivedSoundLevelDb({
      terrain: canyon,
      sender: baseSearcher.position,
      receiver: { eastMeters: -250, northMeters: 240 }, // North (upwind)
      sourceLevelAt1mDb: 96,
      weather: DEFAULT_WEATHER,
    });
    expect(downwindLevel.receivedDb).toBeGreaterThan(upwindLevel.receivedDb + 10);

    // 2. Live phone-mic ambient dB override (rushing 68 dB creek collapses sweep width vs 32 dB quiet ridge)
    const quietEnv = computeAcousticEnvelope({
      terrain: canyon,
      searcher: { ...baseSearcher, measuredAmbientDb: 32 },
      weather: DEFAULT_WEATHER,
      profile: LOST_PERSON_PROFILES.hiker,
    });
    const creekEnv = computeAcousticEnvelope({
      terrain: canyon,
      searcher: { ...baseSearcher, measuredAmbientDb: 68 },
      weather: DEFAULT_WEATHER,
      profile: LOST_PERSON_PROFILES.hiker,
    });
    expect(creekEnv.effectiveSweepWidthMeters).toBeLessThan(quietEnv.effectiveSweepWidthMeters * 0.5);

    // 3. Consented familiar voice increases two-way acoustic reach for frightened hiding children
    const strangerChildEnv = computeAcousticEnvelope({
      terrain: canyon,
      searcher: { ...baseSearcher, measuredAmbientDb: 34 },
      weather: DEFAULT_WEATHER,
      profile: LOST_PERSON_PROFILES.child_4_6,
      useFamiliarVoiceCallout: false,
    });
    const parentVoiceChildEnv = computeAcousticEnvelope({
      terrain: canyon,
      searcher: { ...baseSearcher, measuredAmbientDb: 34 },
      weather: DEFAULT_WEATHER,
      profile: LOST_PERSON_PROFILES.child_4_6,
      useFamiliarVoiceCallout: true,
    });
    expect(parentVoiceChildEnv.effectiveSweepWidthMeters).toBeGreaterThan(
      strangerChildEnv.effectiveSweepWidthMeters * 1.3
    );
    const meanTwoWay = (arr: number[]) => arr.reduce((a, b) => a + b, 0) / arr.length;
    expect(meanTwoWay(parentVoiceChildEnv.twoWayReachMeters)).toBeGreaterThan(
      meanTwoWay(strangerChildEnv.twoWayReachMeters) * 2.0
    );

    // 4. Strong wind triggers Upwind-Caller + Downwind-Listener swarm pairing
    const twin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: -100, northMeters: 100 },
      agentCount: 2000,
      seed: 7,
    });
    twin.stepMinutes(30, DEFAULT_WEATHER);
    const { assignments } = optimizeSwarmAssignments({
      terrain: canyon,
      twin,
      searchers: [
        baseSearcher,
        { ...baseSearcher, id: "s2", callsign: "Alpha-2", position: { eastMeters: 200, northMeters: 50 } },
        { ...baseSearcher, id: "s3", callsign: "Bravo-1", position: { eastMeters: 0, northMeters: -300 } },
      ],
      weather: DEFAULT_WEATHER,
      profile: LOST_PERSON_PROFILES.hiker,
    });
    expect(assignments.some((a) => a.role === "upwind_caller")).toBe(true);
    expect(assignments.some((a) => a.role === "downwind_listener")).toBe(true);
  });
});

describe("Contract 4 — Distributed Smartphone TDOA Triangulation & DEM Echo Rejection", () => {
  it("recovers exact canyon voice source within < 10m in strong crosswind and < 25m under ±12ms browser jitter", () => {
    const canyon = createSyntheticCanyonTerrain();
    const trueSource = { eastMeters: -80, northMeters: 120 };
    const t0 = 1_798_800_000_000;
    const crosswind: WeatherConditions = { ...DEFAULT_WEATHER, windSpeedMps: 10, windBlowingTowardDeg: 90 };

    // 3 unoccluded sensors inside the valley basin
    const sensorPositions = [
      { id: "p1", pos: { eastMeters: -320, northMeters: -150 } },
      { id: "p2", pos: { eastMeters: 240, northMeters: -80 } },
      { id: "p3", pos: { eastMeters: -40, northMeters: 420 } },
    ];

    const exactDetections: SyncAudioDetection[] = sensorPositions.map((s) => ({
      searcherId: s.id,
      position: s.pos,
      arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, s.pos, crosswind),
      snrDb: 14,
      confidenceNoul: 0.92,
    }));

    const exactSol = solveAcousticTdoa({
      terrain: canyon,
      detections: exactDetections,
      weather: crosswind,
    });
    expect(exactSol.status).toBe("locked");
    expect(exactSol.estimatedPoint).toBeDefined();
    const exactErrMeters = Math.hypot(
      exactSol.estimatedPoint!.eastMeters - trueSource.eastMeters,
      exactSol.estimatedPoint!.northMeters - trueSource.northMeters
    );
    expect(exactErrMeters).toBeLessThan(8);

    // Realistic browser WebSocket NTP clock jitter (+9ms, -11ms, +6ms)
    const jitters = [9, -11, 6];
    const jitterDetections = exactDetections.map((d, i) => ({
      ...d,
      arrivalUnixMs: d.arrivalUnixMs + jitters[i]!,
    }));
    const jitterSol = solveAcousticTdoa({
      terrain: canyon,
      detections: jitterDetections,
      weather: crosswind,
    });
    expect(jitterSol.status).toBe("locked");
    const jitterErr = Math.hypot(
      jitterSol.estimatedPoint!.eastMeters - trueSource.eastMeters,
      jitterSol.estimatedPoint!.northMeters - trueSource.northMeters
    );
    expect(jitterErr).toBeLessThan(25);
  });

  it("refuses to hallucinate a false lock when steep ridges occlude sensors", () => {
    const canyon = createSyntheticCanyonTerrain();
    const trueSource = { eastMeters: 0, northMeters: 0 };
    const t0 = 1_798_800_000_000;

    // 2 sensors placed on far opposite sides of 180m ridges (completely occluded LOS!)
    const occludedDetections: SyncAudioDetection[] = [
      {
        searcherId: "behind-west-ridge",
        position: { eastMeters: -1200, northMeters: 50 },
        arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, { eastMeters: -1200, northMeters: 50 }, DEFAULT_WEATHER),
        snrDb: 8,
        confidenceNoul: 0.75,
      },
      {
        searcherId: "behind-east-ridge",
        position: { eastMeters: 1200, northMeters: -50 },
        arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, { eastMeters: 1200, northMeters: -50 }, DEFAULT_WEATHER),
        snrDb: 8,
        confidenceNoul: 0.75,
      },
      {
        searcherId: "valley-floor",
        position: { eastMeters: 0, northMeters: 300 },
        arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSource, { eastMeters: 0, northMeters: 300 }, DEFAULT_WEATHER),
        snrDb: 12,
        confidenceNoul: 0.85,
      },
    ];

    const sol = solveAcousticTdoa({
      terrain: canyon,
      detections: occludedDetections,
      weather: DEFAULT_WEATHER,
    });
    expect(sol.status).toBe("ambiguous_occluded");
    expect(sol.rejectedOccludedSensorIds.length).toBeGreaterThanOrEqual(2);
  });
});

describe("Contract 5 — Anti-Hallucination Bayesian Clue Firewall (20-Decoy Immunity)", () => {
  it("quarantines 20 decoy clues while concentrating sharply on 1 verified fresh boot print", () => {
    const canyon = createSyntheticCanyonTerrain();
    const twin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: 200 },
      agentCount: 6000,
      seed: 99,
    });
    twin.stepMinutes(45, DEFAULT_WEATHER);

    // Measure initial probability mass in the northern half (north >= -100m)
    const measureRegionMass = (predicate: (east: number, north: number) => boolean) => {
      let sum = 0;
      for (let r = 0; r < canyon.rows; r++) {
        const north = canyon.minNorthMeters + (r + 0.5) * canyon.cellSizeMeters;
        for (let c = 0; c < canyon.cols; c++) {
          const east = canyon.minEastMeters + (c + 0.5) * canyon.cellSizeMeters;
          if (predicate(east, north)) sum += twin.poaGrid[r * canyon.cols + c]!;
        }
      }
      return sum;
    };

    const trueBasinBefore = measureRegionMass((e, n) => Math.abs(e) <= 500 && n >= -500);

    // Inject 20 decoy clues (old trash / wildlife tracks) in an unrelated distant quadrant
    for (let i = 0; i < 20; i++) {
      const decoy: FieldClueAssessment = {
        clueId: `decoy-${i}`,
        location: { eastMeters: 700 + (i % 4) * 40, northMeters: -900 - Math.floor(i / 4) * 40 },
        description: "Weathered snack wrapper / unrelated track",
        matchesSubjectNoul: 0.14,
        freshnessValidNoul: 0.18,
        notDecoyNoul: 0.12,
        influenceRadiusMeters: 250,
        timestampUnixMs: Date.now(),
      };
      const res = evaluateAndApplyClueFirewall(twin, decoy);
      expect(res.verdict).toBe("quarantined_decoy");
      expect(res.totalVariationShift).toBeLessThan(0.02);
    }

    // Even after 20 decoy clues, > 85% of the true basin's probability stays intact!
    const trueBasinAfterDecoys = measureRegionMass((e, n) => Math.abs(e) <= 500 && n >= -500);
    expect(trueBasinAfterDecoys / trueBasinBefore).toBeGreaterThan(0.85);
    expect(twin.auditConservation().isConserved).toBe(true);

    // Now inject 1 high-confidence matching boot print heading due South (180 deg)
    const realClue: FieldClueAssessment = {
      clueId: "real-boot-001",
      location: { eastMeters: -200, northMeters: 100 },
      description: "Fresh Vibram size-10 boot tread matching subject profile heading south along bench",
      directionOfTravelDeg: 180,
      matchesSubjectNoul: 0.94,
      freshnessValidNoul: 0.91,
      notDecoyNoul: 0.96,
      influenceRadiusMeters: 220,
      timestampUnixMs: Date.now(),
    };
    const southCorridorBefore = measureRegionMass(
      (e, n) => e >= -450 && e <= 50 && n >= -450 && n <= 200
    );
    const verifiedRes = evaluateAndApplyClueFirewall(twin, realClue);
    const southCorridorAfter = measureRegionMass(
      (e, n) => e >= -450 && e <= 50 && n >= -450 && n <= 200
    );

    expect(verifiedRes.verdict).toBe("verified_high");
    expect(southCorridorAfter).toBeGreaterThan(southCorridorBefore * 1.4);
    expect(twin.auditConservation().isConserved).toBe(true);
  });
});

describe("Contract 6 — Starlink Ridge Relay Optimizer, 160-Byte Satellite Micro-Packets & SAR Benchmark", () => {
  it("optimizes ridge relay placement to raise POA-weighted RF coverage and roundtrips <=160-byte PF1 packets", () => {
    const canyon = createSyntheticCanyonTerrain({ cols: 48, rows: 48, cellSizeMeters: 60 });
    const twin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 150, northMeters: 100 },
      agentCount: 2000,
      seed: 12,
    });
    twin.stepMinutes(30, DEFAULT_WEATHER);

    // Existing distant tower blocked by west ridge -> low POA coverage
    const relay = optimizeRidgeRelayPlacement({
      terrain: canyon,
      poaGrid: twin.poaGrid,
      existingTowers: [{ position: { eastMeters: -1500, northMeters: 0 }, antennaHeightMeters: 25 }],
      candidateCount: 8,
    });
    expect(relay.optimizedCoverageFractionOfPoa).toBeGreaterThan(relay.baselineCoverageFractionOfPoa);
    expect(relay.poaCoverageGainPercent).toBeGreaterThan(5);

    // Satellite Direct-to-Cell micro-packet must fit inside 1 single SMS (<= 160 bytes) and roundtrip cleanly
    const encoded = encodeSatelliteMicroPacket({
      searcherId: "alpha1",
      position: { eastMeters: -145, northMeters: 312 },
      pathDeltasMeters: [
        { dEastMeters: 25, dNorthMeters: -40 },
        { dEastMeters: 18, dNorthMeters: -55 },
        { dEastMeters: -12, dNorthMeters: -48 },
        { dEastMeters: 30, dNorthMeters: -35 },
      ],
      ambientDb: 64,
      sweepWidthMeters: 88,
      acousticPeakMs: 1420,
      timestampSec: 1798801200,
    });
    expect(encoded.length).toBeLessThanOrEqual(160);
    const decoded = decodeSatelliteMicroPacket(encoded);
    expect(decoded.searcherId).toBe("alpha1");
    expect(decoded.position).toEqual({ eastMeters: -145, northMeters: 312 });
    expect(decoded.ambientDb).toBe(64);
    expect(decoded.acousticPeakMs).toBe(1420);
    const path = reconstructMicroPacketPath(decoded);
    expect(path.length).toBe(5);
    expect(path[path.length - 1]).toEqual({ eastMeters: -145, northMeters: 312 });

    // Corrupted single bit must be rejected by FNV-1a checksum
    const tampered = encoded.replace("64", "65");
    expect(() => decodeSatelliteMicroPacket(tampered)).toThrow(/checksum/i);
  });

  it("proves PATHFINDER outperforms baselines on the fair matched paired ablation benchmark with 95% CI > 0", () => {
    const report = runSarBenchmark({ missions: 60, seed: 20270101, horizonMinutes: 110 });
    const circles = report.strategies.find((s) => s.strategyId === "expanding_circles")!;
    const naive = report.strategies.find((s) => s.strategyId === "naive_unfiltered")!;
    const pf = report.strategies.find((s) => s.strategyId === "pathfinder_100x")!;

    expect(report.isFairMatchedAblation).toBe(true);
    expect(pf.decoyFixationRatePct).toBe(0);
    expect(naive.decoyFixationRatePct).toBeGreaterThan(50);
    expect(pf.beforeDarknessFindRatePct).toBeGreaterThan(circles.beforeDarknessFindRatePct);
    expect(pf.beforeDarknessFindRatePct).toBeGreaterThan(naive.beforeDarknessFindRatePct);
    expect(pf.pairedCi95LowPts).toBeGreaterThan(0);
    expect(report.pairedCi95LowPts).toBeGreaterThan(0);
    expect(pf.pairedNaiveCi95LowPts).toBeGreaterThan(0);
    expect(pf.meanTimeToFindMin).toBeLessThan(circles.meanTimeToFindMin);
    expect(pf.meanTimeToFindMin).toBeLessThan(naive.meanTimeToFindMin);
  }, 30_000);
});

describe("Contract 7 — Exact Koopman Swath Normalization (Attack A4)", () => {
  it("conserves swept coverage effort integral within L * W ± 8% across W = 30m, 94m, and 250m", () => {
    const flatGrid = createSyntheticCanyonTerrain({
      cols: 24,
      rows: 24,
      cellSizeMeters: 50,
      ridgeHeightMeters: 0,
    });
    const cellArea = flatGrid.cellSizeMeters * flatGrid.cellSizeMeters;
    const segmentLength = 180;

    for (const sweepWidthMeters of [30, 94, 250]) {
      const cellCount = flatGrid.cols * flatGrid.rows;
      const twin = new LostPersonDigitalTwin({
        terrain: flatGrid,
        profile: LOST_PERSON_PROFILES.hiker,
        ipp: { eastMeters: 0, northMeters: 0 },
        agentCount: cellCount,
        seed: 700 + sweepWidthMeters,
      });

      // Populate every cell center uniformly so the empirical POA survival integral covers the entire swath
      const internal = twin as unknown as {
        east: Float32Array;
        north: Float32Array;
        weight: Float64Array;
        exited: Uint8Array;
      };
      for (let idx = 0; idx < cellCount; idx++) {
        const pt = cellIndexToLocalCenter(flatGrid, idx);
        internal.east[idx] = pt.eastMeters;
        internal.north[idx] = pt.northMeters;
        internal.weight[idx] = 1 / cellCount;
        internal.exited[idx] = 0;
      }
      twin.rebuildAndNormalizePoa();

      const poaBefore = new Float64Array(twin.poaGrid);
      const res = twin.applyKoopmanSearchSegment({
        from: { eastMeters: -90, northMeters: 0 },
        to: { eastMeters: 90, northMeters: 0 },
        effectiveSweepWidthMeters: sweepWidthMeters,
        maxPassPod: 0.999999,
      });

      const expectedArea = segmentLength * sweepWidthMeters;
      expect(Math.abs(res.sweptAreaMeters2 - expectedArea) / expectedArea).toBeLessThanOrEqual(0.08);

      // Reconstruct the actual Koopman coverage integral directly from posterior survival ratios:
      //   survival_k = (poa_after[k] / poa_before[k]) / renormFactor = exp(-cov_k)
      const renormFactor = twin.poaGrid[0]! / poaBefore[0]!;
      let empiricalSweptArea = 0;
      for (let i = 0; i < cellCount; i++) {
        const survival = (twin.poaGrid[i]! / poaBefore[i]!) / renormFactor;
        if (survival < 1 - 1e-12) {
          empiricalSweptArea += -Math.log(Math.max(1e-12, survival)) * cellArea;
        }
      }
      expect(Math.abs(empiricalSweptArea - expectedArea) / expectedArea).toBeLessThanOrEqual(0.08);
      expect(twin.auditConservation().isConserved).toBe(true);
    }
  });

  it("does NOT double-count endpoints on short segments or chained sub-segments", () => {
    const canyon = createSyntheticCanyonTerrain();
    const sweepWidthMeters = 94;

    const singleTwin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: 0 },
      agentCount: 4000,
      seed: 742,
    });
    singleTwin.stepMinutes(35, DEFAULT_WEATHER);
    const single = singleTwin.applyKoopmanSearchSegment({
      from: { eastMeters: -100, northMeters: 0 },
      to: { eastMeters: 100, northMeters: 0 },
      effectiveSweepWidthMeters: sweepWidthMeters,
      maxPassPod: 0.999999,
    });

    const chainedTwin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: 0 },
      agentCount: 4000,
      seed: 742,
    });
    chainedTwin.stepMinutes(35, DEFAULT_WEATHER);

    // 10 short 20m segments must sum to the exact same 200m * W swept area without endpoint double-counting
    let chainedSweptArea = 0;
    for (let i = 0; i < 10; i++) {
      const shortSeg = chainedTwin.applyKoopmanSearchSegment({
        from: { eastMeters: -100 + i * 20, northMeters: 0 },
        to: { eastMeters: -100 + (i + 1) * 20, northMeters: 0 },
        effectiveSweepWidthMeters: sweepWidthMeters,
        maxPassPod: 0.999999,
      });
      expect(Math.abs(shortSeg.sweptAreaMeters2 - 20 * sweepWidthMeters) / (20 * sweepWidthMeters)).toBeLessThanOrEqual(
        0.08
      );
      chainedSweptArea += shortSeg.sweptAreaMeters2;
    }

    const expectedTotalArea = 200 * sweepWidthMeters;
    expect(Math.abs(single.sweptAreaMeters2 - expectedTotalArea) / expectedTotalArea).toBeLessThanOrEqual(0.08);
    expect(Math.abs(chainedSweptArea - expectedTotalArea) / expectedTotalArea).toBeLessThanOrEqual(0.08);
    expect(Math.abs(chainedTwin.cumulativePos - singleTwin.cumulativePos)).toBeLessThan(0.002);
  });
});

describe("Contract 8 — Decision-Sensitive Minimax Regret V(q) (Advocate A)", () => {
  it("computes exact 0.30 minimax regret reduction on the 2-sector fixture while clothing gives 0", () => {
    const dirMatrix = [
      [0.42, 0.12],
      [0.08, 0.38],
    ];
    expect(computeMinimaxRegretScore(dirMatrix).minimaxRegret).toBeCloseTo(0.3, 12);

    const directionRank = rankQuestionByMinimaxRegret({
      scenariosByBranch: {
        sector_a: [[0.42, 0.12]],
        sector_b: [[0.08, 0.38]],
      },
    });
    expect(directionRank.regretBefore).toBeCloseTo(0.3, 12);
    expect(directionRank.worstCaseRegretAfter).toBeCloseTo(0, 12);
    expect(directionRank.regretReduction).toBeCloseTo(0.3, 12);

    // Clothing contrast does not separate the two conflicting sectors -> 0 regret reduction
    const clothingJointRank = rankQuestionByMinimaxRegret({
      scenariosByBranch: {
        bright_orange: [
          [0.42, 0.12],
          [0.08, 0.38],
        ],
        olive_green: [
          [0.42, 0.12],
          [0.08, 0.38],
        ],
      },
    });
    expect(clothingJointRank.regretBefore).toBeCloseTo(0.3, 12);
    expect(clothingJointRank.worstCaseRegretAfter).toBeCloseTo(0.3, 12);
    expect(clothingJointRank.regretReduction).toBe(0);

    // Even when clothing alone changes visual sweep slightly without flipping best sector -> 0 regret reduction
    const clothingSoloRank = rankQuestionByMinimaxRegret({
      scenariosByBranch: {
        bright_orange: [[0.48, 0.15]],
        olive_green: [[0.36, 0.1]],
      },
    });
    expect(clothingSoloRank.regretReduction).toBe(0);
  });

  it("grounds every witness quote verbatim and enforces the anti-bias dementia guard", () => {
    const conflictingNarrative =
      "A day hiker wearing either a bright orange jacket or an olive green fleece separated at the fork; his partner thinks he climbed north uphill while another hiker reported him walking south down the creek.";
    const extracted = extractGroundedWitnessAmbiguities(conflictingNarrative);

    expect(extracted.observations.length).toBeGreaterThanOrEqual(4);
    expect(extracted.questions.length).toBeGreaterThanOrEqual(2);
    for (const obs of extracted.observations) {
      expect(obs.quote.length).toBeGreaterThan(0);
      expect(conflictingNarrative.includes(obs.quote)).toBe(true);
    }
    for (const q of extracted.questions) {
      for (const opt of q.options) {
        expect(opt.supportingQuote.length).toBeGreaterThan(0);
        expect(conflictingNarrative.includes(opt.supportingQuote)).toBe(true);
      }
    }

    // Strict anti-bias guardrail: NEVER classify "elderly grandfather with memory issues" as dementia
    const biasTestReport =
      "An elderly grandfather with memory issues walked away from the campground trailhead near dusk.";
    const biasParsed = extractGroundedWitnessAmbiguities(biasTestReport);
    expect(
      biasParsed.observations.some(
        (o) => o.parameter === "category" && o.proposedValue === "dementia"
      )
    ).toBe(false);
    expect(
      biasParsed.questions.some((q) => q.options.some((opt) => opt.category === "dementia"))
    ).toBe(false);
    for (const obs of biasParsed.observations) {
      expect(biasTestReport.includes(obs.quote)).toBe(true);
    }
  });

  it("completes 4-branch counterfactual interview analysis in < 3000ms and ranks direction ahead of clothing", () => {
    const canyon = createSyntheticCanyonTerrain();
    const narrative =
      "A day hiker wearing either a bright orange jacket or an olive green fleece separated at the junction; his spouse thinks he hiked north uphill while another hiker saw him walking south down the creek.";
    const parsed = extractGroundedWitnessAmbiguities(narrative);
    const totalBranches = parsed.questions.reduce((acc, q) => acc + q.options.length, 0);
    expect(totalBranches).toBe(4);

    const searchers: SearcherState[] = [
      {
        id: "cf-s1",
        callsign: "Alpha-1",
        modality: "foot",
        position: { eastMeters: 0, northMeters: 0 },
        headingDeg: 0,
        speedMps: 1.25,
        calloutSourceLevelDb: 96,
        detectionSnrThresholdDb: 6,
        isOnline: true,
        lastUpdateUnixMs: 0,
      },
      {
        id: "cf-s2",
        callsign: "Alpha-2",
        modality: "foot",
        position: { eastMeters: 60, northMeters: 0 },
        headingDeg: 0,
        speedMps: 1.25,
        calloutSourceLevelDb: 96,
        detectionSnrThresholdDb: 6,
        isOnline: true,
        lastUpdateUnixMs: 0,
      },
    ];

    const t0 = performance.now();
    const analysis = runCounterfactualInterviewAnalysis({
      terrain: canyon,
      weather: DEFAULT_WEATHER,
      baseProfile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: 0 },
      elapsedMinutes: 18,
      searchers,
      observations: parsed.observations,
      questions: parsed.questions,
      seed: 2027,
    });
    const elapsedMs = performance.now() - t0;

    expect(elapsedMs).toBeLessThan(3000);
    expect(analysis.computeDurationMs).toBeLessThan(3000);
    expect(analysis.topQuestionId).toBe("q-direction-conflict");
    const dirQ = analysis.questions.find((q) => q.questionId === "q-direction-conflict")!;
    const clothQ = analysis.questions.find((q) => q.questionId === "q-clothing-contrast")!;
    expect(dirQ.regretReductionPct).toBeGreaterThan(5);
    expect(dirQ.changesSectorDecision).toBe(true);
    expect(clothQ.regretReductionPct).toBe(0);
  });
});

describe("Contract 9 — Reversible Evidence Ledger, Zero-Drift Firewall & Active 95% Containment (Attack G3 & Advocate B)", () => {
  it("enforces exact 0.000000 shift on 20 repeated 0.349 near-threshold decoys and holds uncertain clues until accepted", () => {
    const canyon = createSyntheticCanyonTerrain();
    const initOpts = {
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: 200 },
      agentCount: 4000,
      seed: 909,
    };
    const twin = new LostPersonDigitalTwin(initOpts);
    twin.stepMinutes(30, DEFAULT_WEATHER);
    const baselineTwin = new LostPersonDigitalTwin(initOpts);
    baselineTwin.stepMinutes(30, DEFAULT_WEATHER);

    // 20 repeated near-threshold decoys (composite === 0.349 < 0.35) MUST produce exact 0.000000 shift
    for (let i = 0; i < 20; i++) {
      const nearDecoy: FieldClueAssessment = {
        clueId: `near-decoy-${i}`,
        location: { eastMeters: 420 + (i % 5) * 30, northMeters: -380 },
        description: "Ambiguous weathered cloth scrap",
        matchesSubjectNoul: 0.349,
        freshnessValidNoul: 0.349,
        notDecoyNoul: 0.349,
        influenceRadiusMeters: 240,
        timestampUnixMs: 1_800_000_000_000 + i * 1000,
      };
      const res = evaluateAndApplyClueFirewall(twin, nearDecoy);
      expect(res.compositeAuthenticityNoul).toBe(0.349);
      expect(res.verdict).toBe("quarantined_decoy");
      expect(res.disposition).toBe("quarantined");
      expect(res.appliedLikelihoodRatio).toBe(1.0);
      expect(res.totalVariationShift).toBe(0);
    }
    expect(computeTotalVariationDistance(twin, baselineTwin)).toBe(0);

    // Neutral uncertain clue (0.50) produces 0.000000 shift even with forceAccept: true
    const neutralClue: FieldClueAssessment = {
      clueId: "uncertain-50",
      location: { eastMeters: -200, northMeters: -100 },
      description: "Indeterminate scuff mark",
      matchesSubjectNoul: 0.5,
      freshnessValidNoul: 0.5,
      notDecoyNoul: 0.5,
      influenceRadiusMeters: 220,
      timestampUnixMs: 1_800_000_050_000,
    };
    const res50 = evaluateAndApplyClueFirewall(twin, neutralClue);
    expect(res50.disposition).toBe("uncertain_preview");
    expect(res50.appliedLikelihoodRatio).toBe(1.0);
    expect(res50.totalVariationShift).toBe(0);
    const res50Forced = evaluateAndApplyClueFirewall(twin, neutralClue, { forceAccept: true });
    expect(res50Forced.appliedLikelihoodRatio).toBe(1.0);
    expect(res50Forced.totalVariationShift).toBe(0);
    expect(computeTotalVariationDistance(twin, baselineTwin)).toBe(0);

    // Above-neutral uncertain clue (0.55) stays 0.000000 until commander explicitly accepts it
    const uncertain55: FieldClueAssessment = {
      clueId: "uncertain-55",
      location: { eastMeters: -210, northMeters: -80 },
      description: "Possible shoe heel impression near bench trail",
      matchesSubjectNoul: 0.55,
      freshnessValidNoul: 0.55,
      notDecoyNoul: 0.55,
      influenceRadiusMeters: 220,
      timestampUnixMs: 1_800_000_060_000,
    };
    const previewRes = evaluateAndApplyClueFirewall(twin, uncertain55);
    expect(previewRes.disposition).toBe("uncertain_preview");
    expect(previewRes.totalVariationShift).toBe(0);
    expect(previewRes.previewTotalVariationShift).toBeGreaterThan(0);
    expect(computeTotalVariationDistance(twin, baselineTwin)).toBe(0);

    const acceptedRes = evaluateAndApplyClueFirewall(twin, uncertain55, { forceAccept: true });
    expect(acceptedRes.disposition).toBe("accepted");
    expect(acceptedRes.appliedLikelihoodRatio).toBeGreaterThan(1.0);
    expect(acceptedRes.totalVariationShift).toBeGreaterThan(0);
    expect(computeTotalVariationDistance(twin, baselineTwin)).toBeGreaterThan(0);
  });

  it("replays accept -> step -> retract within 1e-9, deduplicates 10x eventId, and rejects stale revisions", () => {
    const canyon = createSyntheticCanyonTerrain();
    const initOpts = {
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: 200 },
      agentCount: 3000,
      seed: 955,
    };

    const ledger = new MissionEventLedger();
    ledger.recordInit({
      twinOptions: initOpts,
      initialWeather: DEFAULT_WEATHER,
      initialStepMinutes: 25,
      eventId: "evt-init",
    });
    const liveTwin = ledger.replayTwin();
    const revAfterInit = ledger.getRevision();

    // Record uncertain 0.55 clue -> accept -> step -> retract
    const clue55: FieldClueAssessment = {
      clueId: "ledger-clue-55",
      location: { eastMeters: -190, northMeters: -40 },
      description: "Partial boot impression",
      matchesSubjectNoul: 0.55,
      freshnessValidNoul: 0.55,
      notDecoyNoul: 0.55,
      influenceRadiusMeters: 220,
      timestampUnixMs: 1_800_000_100_000,
    };
    const fw55 = evaluateAndApplyClueFirewall(liveTwin, clue55);
    expect(fw55.totalVariationShift).toBe(0);

    const evalRec = ledger.recordClueEvaluation(
      "evt-clue-eval",
      clue55,
      fw55,
      "field_phone",
      undefined,
      revAfterInit
    );
    expect(evalRec.duplicate).toBe(false);
    expect(evalRec.staleRevision).toBe(false);

    const accepted = ledger.acceptPendingClue("evt-clue-eval", "evt-clue-accept", liveTwin);
    expect(accepted.entry).not.toBeNull();
    expect(accepted.firewall?.disposition).toBe("accepted");
    expect(accepted.firewall?.totalVariationShift).toBeGreaterThan(0);

    // 10x duplicate eventId on step must apply strictly ONCE
    const revBeforeStep = ledger.getRevision();
    let appliedCount = 0;
    let duplicateCount = 0;
    for (let i = 0; i < 10; i++) {
      const stepRes = ledger.appendStep("evt-step-20", 20, DEFAULT_WEATHER, "system");
      if (stepRes.duplicate) duplicateCount++;
      else appliedCount++;
    }
    expect(appliedCount).toBe(1);
    expect(duplicateCount).toBe(9);
    expect(ledger.getRevision()).toBe(revBeforeStep + 1);

    // Stale expectedRevision MUST be rejected without mutating revision or marking eventId seen
    const currentRev = ledger.getRevision();
    const staleClue: FieldClueAssessment = {
      clueId: "stale-clue",
      location: { eastMeters: 100, northMeters: 100 },
      description: "Stale client submission",
      matchesSubjectNoul: 0.92,
      freshnessValidNoul: 0.92,
      notDecoyNoul: 0.92,
      influenceRadiusMeters: 200,
      timestampUnixMs: 1_800_000_200_000,
    };
    const staleFw = evaluateAndApplyClueFirewall(liveTwin, staleClue, { previewOnly: true });
    const staleRes = ledger.recordClueEvaluation(
      "evt-stale-clue",
      staleClue,
      staleFw,
      "hq_operator",
      undefined,
      currentRev - 1
    );
    expect(staleRes.staleRevision).toBe(true);
    expect(ledger.getRevision()).toBe(currentRev);
    expect(ledger.hasEvent("evt-stale-clue")).toBe(false);

    // Retract the accepted clue -> rebuilt twin MUST match a clean twin (init 25m + step 20m) within 1e-9
    const retracted = ledger.retractEvent("evt-clue-accept", "evt-retract-1");
    const cleanTwin = new LostPersonDigitalTwin(initOpts);
    cleanTwin.stepMinutes(25, DEFAULT_WEATHER);
    cleanTwin.stepMinutes(20, DEFAULT_WEATHER);

    const tvDistance = computeTotalVariationDistance(retracted.twin, cleanTwin);
    expect(tvDistance).toBeLessThanOrEqual(1e-9);
    expect(retracted.twin.auditConservation().isConserved).toBe(true);
  });

  it("computes active 95% containment over 0.95 * sum(poaGrid) — [0.60, 0.17, 0.03] with 0.20 exited selects exactly 2 cells", () => {
    const activeCells = [0.6, 0.17, 0.03];
    const exitedProbability = 0.2;
    const activeSum = activeCells.reduce((a, b) => a + b, 0);
    expect(activeSum + exitedProbability).toBeCloseTo(1.0, 12);

    const selectActiveContainmentCells = (cells: number[], fraction = 0.95): number => {
      const positive = cells.filter((p) => p > 0).sort((a, b) => b - a);
      const poaSum = positive.reduce((a, b) => a + b, 0);
      if (poaSum <= 0) return 0;
      const targetMass = fraction * poaSum;
      let accum = 0;
      let selected = 0;
      for (const p of positive) {
        accum += p;
        selected++;
        if (accum >= targetMass) break;
      }
      return selected;
    };

    // Active target = 0.95 * 0.80 = 0.76; 0.60 + 0.17 = 0.77 >= 0.76 -> exactly 2 cells (NOT all 3!)
    expect(selectActiveContainmentCells(activeCells, 0.95)).toBe(2);

    // Also verify runCounterfactualInterviewAnalysis enforces active 95% containment on a real twin with exited mass > 20%
    const smallTerrain = createSyntheticCanyonTerrain({ cols: 24, rows: 24, cellSizeMeters: 50 });
    const exitedAnalysis = runCounterfactualInterviewAnalysis({
      terrain: smallTerrain,
      weather: DEFAULT_WEATHER,
      baseProfile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: -320 },
      elapsedMinutes: 10,
      searchers: [],
      observations: [],
      questions: [
        {
          questionId: "q-exit-containment",
          question: "Check active 95% containment with exited mass",
          rationale: "Verification fixture",
          options: [{ optionId: "b1", label: "Active", summary: "Active", supportingQuote: "" }],
        },
      ],
      seed: 10,
      branchAgentCount: 1500,
    });
    const branch = exitedAnalysis.questions[0]!.branches[0]!;
    expect(branch.exitedProbability).toBeGreaterThan(0.2);

    const cellAreaKm2 = (smallTerrain.cellSizeMeters * smallTerrain.cellSizeMeters) / 1_000_000;
    const expectedActiveCells = selectActiveContainmentCells(branch.poaGrid, 0.95);
    const allPositiveCells = branch.poaGrid.filter((p) => p > 0).length;
    expect(expectedActiveCells).toBeLessThan(allPositiveCells);
    expect(branch.containment95AreaKm2).toBe(Math.round(expectedActiveCells * cellAreaKm2 * 100) / 100);
  });
});

describe("Contract 10 — Split Caller–Listener Cooperation Field (Advocate D)", () => {
  it("matches an independent cell-by-cell reference within 1e-8 and handles wind, offline, ridge blockage, and wind reversal", () => {
    const smallCanyon = createSyntheticCanyonTerrain({ cols: 32, rows: 32, cellSizeMeters: 50 });
    const cellCount = smallCanyon.cols * smallCanyon.rows;
    const poaGrid = new Float64Array(cellCount);
    let poaSum = 0;
    for (let i = 0; i < cellCount; i++) {
      const pt = cellIndexToLocalCenter(smallCanyon, i);
      const d = Math.hypot(pt.eastMeters - -220, pt.northMeters);
      if (d <= 220) {
        const w = Math.exp(-((d / 110) ** 2));
        poaGrid[i] = w;
        poaSum += w;
      }
    }
    for (let i = 0; i < cellCount; i++) poaGrid[i] = poaGrid[i]! / poaSum;

    const windSouth: WeatherConditions = {
      tempC: 10,
      windSpeedMps: 7,
      windBlowingTowardDeg: 180,
      precipMmPerHr: 0,
      daylightFraction: 0.7,
      minutesToDarkness: 90,
      ambientNoiseBaseDb: 30,
    };
    const windNorth: WeatherConditions = { ...windSouth, windBlowingTowardDeg: 0 };

    const searcherNorth: SearcherState = {
      id: "north-1",
      callsign: "North-1",
      modality: "foot",
      position: { eastMeters: -220, northMeters: 110 },
      headingDeg: 180,
      speedMps: 1.2,
      calloutSourceLevelDb: 102,
      detectionSnrThresholdDb: 6,
      measuredAmbientDb: 34,
      isOnline: true,
      lastUpdateUnixMs: 0,
    };
    const searcherSouth: SearcherState = {
      id: "south-1",
      callsign: "South-1",
      modality: "foot",
      position: { eastMeters: -220, northMeters: -110 },
      headingDeg: 0,
      speedMps: 1.2,
      calloutSourceLevelDb: 102,
      detectionSnrThresholdDb: 6,
      measuredAmbientDb: 34,
      isOnline: true,
      lastUpdateUnixMs: 0,
    };

    const actual = computeSplitAcousticCooperation({
      terrain: smallCanyon,
      poaGrid,
      caller: searcherNorth,
      listener: searcherSouth,
      weather: windSouth,
      profile: LOST_PERSON_PROFILES.hiker,
    });

    // Independent brute-force cell-by-cell reference (zero short-circuiting)
    let refSolo = 0;
    let refTotal = 0;
    let refAdditional = 0;
    const callerReplyThresh = (searcherNorth.measuredAmbientDb ?? 34) + searcherNorth.detectionSnrThresholdDb;
    const listenerReplyThresh = (searcherSouth.measuredAmbientDb ?? 34) + searcherSouth.detectionSnrThresholdDb;

    for (let c = 0; c < cellCount; c++) {
      const cellPt = cellIndexToLocalCenter(smallCanyon, c);
      const callThresh = estimateAmbientNoiseDb(smallCanyon, cellPt, windSouth) + 4;
      const cI =
        computeReceivedSoundLevelDb({
          terrain: smallCanyon,
          sender: searcherNorth.position,
          receiver: cellPt,
          sourceLevelAt1mDb: searcherNorth.calloutSourceLevelDb,
          weather: windSouth,
        }).receivedDb >= callThresh;
      const rI =
        computeReceivedSoundLevelDb({
          terrain: smallCanyon,
          sender: cellPt,
          receiver: searcherNorth.position,
          sourceLevelAt1mDb: LOST_PERSON_PROFILES.hiker.replySourceLevelDb,
          weather: windSouth,
        }).receivedDb >= callerReplyThresh;
      const cJ =
        computeReceivedSoundLevelDb({
          terrain: smallCanyon,
          sender: searcherSouth.position,
          receiver: cellPt,
          sourceLevelAt1mDb: searcherSouth.calloutSourceLevelDb,
          weather: windSouth,
        }).receivedDb >= callThresh;
      const rJ =
        computeReceivedSoundLevelDb({
          terrain: smallCanyon,
          sender: cellPt,
          receiver: searcherSouth.position,
          sourceLevelAt1mDb: LOST_PERSON_PROFILES.hiker.replySourceLevelDb,
          weather: windSouth,
        }).receivedDb >= listenerReplyThresh;

      const soloTwoWay = (cI && rI) || (cJ && rJ);
      const pairedSplit = cI && rJ;
      const additional = pairedSplit && !soloTwoWay;

      expect(actual.callerCoverageMask[c]).toBe(cI ? 1 : 0);
      expect(actual.listenerReplyMask[c]).toBe(rJ ? 1 : 0);
      expect(actual.soloTwoWayMask[c]).toBe(soloTwoWay ? 1 : 0);
      expect(actual.additionalPairedMask[c]).toBe(additional ? 1 : 0);

      const poa = poaGrid[c] ?? 0;
      if (soloTwoWay) refSolo += poa;
      if (pairedSplit || soloTwoWay) refTotal += poa;
      if (additional) refAdditional += poa;
    }

    expect(Math.abs(actual.soloPoaMass - refSolo)).toBeLessThanOrEqual(1e-8);
    expect(Math.abs(actual.pairedTotalPoaMass - refTotal)).toBeLessThanOrEqual(1e-8);
    expect(Math.abs(actual.additionalPairedPoaMass - refAdditional)).toBeLessThanOrEqual(1e-8);
    expect(actual.additionalPairedPoaMass).toBeGreaterThan(0.15);

    // Offline searcher yields exact 0 across all masses and masks
    const offlineCaller = computeSplitAcousticCooperation({
      terrain: smallCanyon,
      poaGrid,
      caller: { ...searcherNorth, isOnline: false },
      listener: searcherSouth,
      weather: windSouth,
      profile: LOST_PERSON_PROFILES.hiker,
    });
    expect(offlineCaller.additionalPairedPoaMass).toBe(0);
    expect(offlineCaller.pairedTotalPoaMass).toBe(0);
    expect(offlineCaller.soloPoaMass).toBe(0);

    const offlineListener = computeSplitAcousticCooperation({
      terrain: smallCanyon,
      poaGrid,
      caller: searcherNorth,
      listener: { ...searcherSouth, isOnline: false },
      weather: windSouth,
      profile: LOST_PERSON_PROFILES.hiker,
    });
    expect(offlineListener.additionalPairedPoaMass).toBe(0);
    expect(offlineListener.pairedTotalPoaMass).toBe(0);

    // Ridge-blocked path across the 180m twin ridges yields exact 0
    const fullCanyon = createSyntheticCanyonTerrain();
    const valleyPoa = new Float64Array(fullCanyon.cols * fullCanyon.rows);
    const centerIdx = pointToCellIndex(fullCanyon, 0, 0).index;
    valleyPoa[centerIdx] = 1.0;
    const ridgeBlocked = computeSplitAcousticCooperation({
      terrain: fullCanyon,
      poaGrid: valleyPoa,
      caller: { ...searcherNorth, position: { eastMeters: -1150, northMeters: 0 } },
      listener: { ...searcherSouth, position: { eastMeters: 1150, northMeters: 0 } },
      weather: windSouth,
      profile: LOST_PERSON_PROFILES.hiker,
    });
    expect(ridgeBlocked.additionalPairedPoaMass).toBe(0);
    expect(ridgeBlocked.pairedTotalPoaMass).toBe(0);

    // Reversing wind flips the preferred caller -> listener geometry
    const bestSouthWind = findBestCooperativePair({
      terrain: smallCanyon,
      poaGrid,
      searchers: [searcherNorth, searcherSouth],
      weather: windSouth,
      profile: LOST_PERSON_PROFILES.hiker,
    });
    const bestNorthWind = findBestCooperativePair({
      terrain: smallCanyon,
      poaGrid,
      searchers: [searcherNorth, searcherSouth],
      weather: windNorth,
      profile: LOST_PERSON_PROFILES.hiker,
    });
    expect(bestSouthWind).not.toBeNull();
    expect(bestNorthWind).not.toBeNull();
    expect(bestSouthWind!.callerId).toBe("north-1");
    expect(bestSouthWind!.listenerId).toBe("south-1");
    expect(bestNorthWind!.callerId).toBe("south-1");
    expect(bestNorthWind!.listenerId).toBe("north-1");
    expect(bestSouthWind!.additionalPairedPoaMass).toBeGreaterThan(0.15);
    expect(bestNorthWind!.additionalPairedPoaMass).toBeGreaterThan(0.15);
  });
});

describe("Contract 11 — True 3D TDOA, GDOP Monte Carlo & NaN Immunity (Attack A5/A6)", () => {
  it("accounts for 3D elevation dz in arrival time, rejects NaN detections cleanly, and flags 3-sensor dual-solution ambiguity", () => {
    const canyon = createSyntheticCanyonTerrain();
    const calmWeather: WeatherConditions = { ...DEFAULT_WEATHER, windSpeedMps: 0 };

    // 1. 3D elevation dz changes acoustic arrival time exactly per hypot(dx, dy, dz) / c(T)
    const valleyFloor: LocalPointMeters = { eastMeters: 0, northMeters: 0 };
    const eastRidgePeak: LocalPointMeters = { eastMeters: 650, northMeters: 0 };
    const dz =
      sampleElevationMeters(canyon, eastRidgePeak.eastMeters, eastRidgePeak.northMeters) -
      sampleElevationMeters(canyon, valleyFloor.eastMeters, valleyFloor.northMeters);
    expect(Math.abs(dz)).toBeGreaterThan(180);

    const t2dMs = predictAcousticTravelTimeMs(valleyFloor, eastRidgePeak, calmWeather);
    const t3dMs = predictAcousticTravelTimeMs(valleyFloor, eastRidgePeak, calmWeather, canyon);
    const expected3dMs = (Math.hypot(650, 0, dz) / speedOfSoundMps(calmWeather.tempC)) * 1000;
    expect(t3dMs).toBeGreaterThan(t2dMs + 80);
    expect(t3dMs).toBeCloseTo(expected3dMs, 6);

    // 2. NaN arrivalUnixMs fails CLOSED to insufficient_sensors with zero NaNs
    const nanSol = solveAcousticTdoa({
      terrain: canyon,
      weather: DEFAULT_WEATHER,
      detections: [
        {
          searcherId: "p1",
          position: { eastMeters: -300, northMeters: -150 },
          arrivalUnixMs: Number.NaN,
          snrDb: 12,
          confidenceNoul: 0.9,
        },
        {
          searcherId: "p2",
          position: { eastMeters: 240, northMeters: -80 },
          arrivalUnixMs: 1_800_000_001_000,
          snrDb: 12,
          confidenceNoul: 0.9,
        },
        {
          searcherId: "p3",
          position: { eastMeters: -40, northMeters: 420 },
          arrivalUnixMs: 1_800_000_001_200,
          snrDb: 12,
          confidenceNoul: 0.9,
        },
      ],
    });
    expect(nanSol.status).toBe("insufficient_sensors");
    expect(nanSol.estimatedPoint).toBeUndefined();
    expect(Number.isNaN(nanSol.uncertaintyRadiusMeters)).toBe(false);
    expect(Number.isNaN(nanSol.rmsResidualMs)).toBe(false);

    // 3. Symmetric collinear 3-sensor geometry admits two exact hyperbolic intersections -> ambiguous_geometry
    const trueSrc: LocalPointMeters = { eastMeters: -220, northMeters: 40 };
    const t0 = 1_800_000_000_000;
    const collinearSensors = [
      { id: "c1", pos: { eastMeters: 0, northMeters: -260 } },
      { id: "c2", pos: { eastMeters: 0, northMeters: 0 } },
      { id: "c3", pos: { eastMeters: 0, northMeters: 260 } },
    ];
    const ambDets: SyncAudioDetection[] = collinearSensors.map((s) => ({
      searcherId: s.id,
      position: s.pos,
      arrivalUnixMs: t0 + predictAcousticTravelTimeMs(trueSrc, s.pos, DEFAULT_WEATHER, canyon),
      snrDb: 14,
      confidenceNoul: 0.92,
    }));
    const ambSol = solveAcousticTdoa({
      terrain: canyon,
      detections: ambDets,
      weather: DEFAULT_WEATHER,
    });
    expect(ambSol.status).toBe("ambiguous_geometry");
    expect(ambSol.estimatedPoint).toBeDefined();
    expect(ambSol.secondaryCandidate).toBeDefined();
    const separation = Math.hypot(
      ambSol.estimatedPoint!.eastMeters - ambSol.secondaryCandidate!.eastMeters,
      ambSol.estimatedPoint!.northMeters - ambSol.secondaryCandidate!.northMeters
    );
    expect(separation).toBeGreaterThanOrEqual(120);
  });

  it("achieves >= 90% stated-radius containment across 40 Monte Carlo 3D trials (±15ms clock, ±10m GPS) and generates poaGrid-independent blind drills", () => {
    const canyon = createSyntheticCanyonTerrain();
    const sensors: SearcherState[] = [
      {
        id: "mc1",
        callsign: "MC-1",
        modality: "foot",
        position: { eastMeters: -320, northMeters: -260 },
        headingDeg: 0,
        speedMps: 1.2,
        calloutSourceLevelDb: 96,
        detectionSnrThresholdDb: 6,
        isOnline: true,
        lastUpdateUnixMs: 0,
      },
      {
        id: "mc2",
        callsign: "MC-2",
        modality: "foot",
        position: { eastMeters: 310, northMeters: -210 },
        headingDeg: 0,
        speedMps: 1.2,
        calloutSourceLevelDb: 96,
        detectionSnrThresholdDb: 6,
        isOnline: true,
        lastUpdateUnixMs: 0,
      },
      {
        id: "mc3",
        callsign: "MC-3",
        modality: "foot",
        position: { eastMeters: 260, northMeters: 320 },
        headingDeg: 0,
        speedMps: 1.2,
        calloutSourceLevelDb: 96,
        detectionSnrThresholdDb: 6,
        isOnline: true,
        lastUpdateUnixMs: 0,
      },
      {
        id: "mc4",
        callsign: "MC-4",
        modality: "foot",
        position: { eastMeters: -280, northMeters: 290 },
        headingDeg: 0,
        speedMps: 1.2,
        calloutSourceLevelDb: 96,
        detectionSnrThresholdDb: 6,
        isOnline: true,
        lastUpdateUnixMs: 0,
      },
    ];

    const trials = 40;
    let lockedCount = 0;
    let containedCount = 0;

    for (let trial = 0; trial < trials; trial++) {
      const drill = createBlindAcousticDrillDetections({
        terrain: canyon,
        sensors,
        weather: DEFAULT_WEATHER,
        seed: 9000 + trial * 37,
        clockJitterMs: 15,
        gpsErrorMeters: 10,
      });
      const sol = solveAcousticTdoa({
        terrain: canyon,
        detections: drill.detections,
        weather: DEFAULT_WEATHER,
      });
      if (sol.status === "locked" && sol.estimatedPoint) {
        lockedCount++;
        const errMeters = Math.hypot(
          sol.estimatedPoint.eastMeters - drill.hiddenTruthPoint.eastMeters,
          sol.estimatedPoint.northMeters - drill.hiddenTruthPoint.northMeters
        );
        if (errMeters <= sol.uncertaintyRadiusMeters) {
          containedCount++;
        }
      }
    }

    expect(lockedCount).toBe(trials);
    expect(containedCount / trials).toBeGreaterThanOrEqual(0.9);

    // Blind drill generator is strictly independent of any twin / poaGrid (deterministic purely by seed)
    const twinA = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: -800, northMeters: 800 },
      agentCount: 500,
      seed: 1,
    });
    const twinB = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.child_1_3,
      ipp: { eastMeters: 800, northMeters: -800 },
      agentCount: 500,
      seed: 2,
    });
    expect(computeTotalVariationDistance(twinA, twinB)).toBeGreaterThan(0.9);

    const drill1 = createBlindAcousticDrillDetections({
      terrain: canyon,
      sensors,
      weather: DEFAULT_WEATHER,
      seed: 424242,
    });
    const drill2 = createBlindAcousticDrillDetections({
      terrain: canyon,
      sensors,
      weather: DEFAULT_WEATHER,
      seed: 424242,
    });
    const drillOtherSeed = createBlindAcousticDrillDetections({
      terrain: canyon,
      sensors,
      weather: DEFAULT_WEATHER,
      seed: 999999,
    });
    expect(drill1.hiddenTruthPoint).toEqual(drill2.hiddenTruthPoint);
    expect(drill1.detections).toEqual(drill2.detections);
    expect(drillOtherSeed.hiddenTruthPoint).not.toEqual(drill1.hiddenTruthPoint);
  });
});

describe("Contract 12 — Minimax Robust Ridge Relay (Advocate G)", () => {
  it("selects Ridge C (index 2) on [[40, 0], [0, 38], [22, 21]] and returns -1 / no_positive_gain when no candidate has positive worst-case gain", () => {
    const minimax = selectMinimaxRobustCandidate([
      [40, 0],
      [0, 38],
      [22, 21],
    ]);
    expect(minimax.bestIndex).toBe(2);
    expect(minimax.worstCaseGain).toBe(21);

    // Zero or negative worst-case gains return bestIndex: -1
    expect(
      selectMinimaxRobustCandidate([
        [0, 0],
        [-3, 18],
        [15, 0],
      ]).bestIndex
    ).toBe(-1);
    expect(selectMinimaxRobustCandidate([]).bestIndex).toBe(-1);

    // Real 3D DEM multi-scenario minimax relay check
    const smallCanyon = createSyntheticCanyonTerrain({ cols: 36, rows: 36, cellSizeMeters: 70 });
    const twinEast = new LostPersonDigitalTwin({
      terrain: smallCanyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 850, northMeters: 0 },
      agentCount: 1000,
      seed: 1,
    });
    const twinWest = new LostPersonDigitalTwin({
      terrain: smallCanyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: -850, northMeters: 0 },
      agentCount: 1000,
      seed: 2,
    });
    twinEast.stepMinutes(15, DEFAULT_WEATHER);
    twinWest.stepMinutes(15, DEFAULT_WEATHER);

    const recommended = optimizeRobustMinimaxRelay({
      terrain: smallCanyon,
      scenarioPoaGrids: [twinEast.poaGrid, twinWest.poaGrid],
      existingTowers: [{ position: { eastMeters: 0, northMeters: -1200 }, antennaHeightMeters: 12 }],
      candidateCount: 10,
    });
    expect(recommended.status).toBe("recommended");
    expect(recommended.worstCaseGainPct).toBeGreaterThan(0);
    expect(recommended.recommendedPoint).toBeDefined();
    expect(recommended.perScenarioGainPct.every((g) => g > 0)).toBe(true);

    // Already-covered scenarios yield status === "no_positive_gain"
    const noGain = optimizeRobustMinimaxRelay({
      terrain: smallCanyon,
      scenarioPoaGrids: [twinEast.poaGrid, twinWest.poaGrid],
      existingTowers: [
        { position: { eastMeters: 850, northMeters: 0 }, antennaHeightMeters: 150 },
        { position: { eastMeters: -850, northMeters: 0 }, antennaHeightMeters: 150 },
      ],
      candidateCount: 6,
    });
    expect(noGain.status).toBe("no_positive_gain");
    expect(noGain.worstCaseGainPct).toBe(0);
    expect(noGain.recommendedPoint).toBeUndefined();
  });
});

describe("Contract 13 — PF2 GSM-7 Safe Offline Codec (Attack PF1 & Advocate C)", () => {
  it("budgets GSM-7 septets accurately, roundtrips full 16-char searcher IDs within <= 160 septets, enforces overflow policy, and rejects checksum tampering", () => {
    expect(countGsm7Septets("|")).toBe(2);
    expect(countGsm7Septets(";")).toBe(1);

    const fullSearcherId = "alpha_team_01234"; // Exact 16-char ID (PF1 truncated at 8!)
    expect(fullSearcherId.length).toBe(16);

    const payload = {
      missionId: "m-a1b2c3d4e5f6",
      eventId: "pkt000012345",
      searcherId: fullSearcherId,
      position: { eastMeters: -145, northMeters: 312 },
      pathDeltasMeters: [
        { dEastMeters: 25, dNorthMeters: -40 },
        { dEastMeters: 18, dNorthMeters: -55 },
        { dEastMeters: -12, dNorthMeters: -48 },
        { dEastMeters: 30, dNorthMeters: -35 },
      ],
      ambientDb: 64,
      sweepWidthMeters: 88,
      kind: "track" as const,
      note: "West creek bench sweep",
      acousticPeakMs: 1420,
      timestampSec: 1798801200,
    };

    const encoded = encodeOfflinePacketV2(payload);
    expect(encoded.packet.startsWith("PF2;")).toBe(true);
    expect(encoded.packet.includes("|")).toBe(false);
    expect(encoded.gsm7Septets).toBeLessThanOrEqual(160);
    expect(countGsm7Septets(encoded.packet)).toBe(encoded.gsm7Septets);
    expect(encoded.truncatedWaypoints).toBe(0);

    const decoded = decodeOfflinePacketV2(encoded.packet);
    expect(decoded.version).toBe(2);
    expect(decoded.missionId).toBe(payload.missionId);
    expect(decoded.eventId).toBe(payload.eventId);
    expect(decoded.searcherId).toBe(fullSearcherId);
    expect(decoded.position).toEqual(payload.position);
    expect(decoded.pathDeltasMeters).toEqual(payload.pathDeltasMeters);
    expect(decoded.ambientDb).toBe(64);
    expect(decoded.sweepWidthMeters).toBe(88);
    expect(decoded.kind).toBe("track");
    expect(decoded.note).toBe("West creek bench sweep");
    expect(decoded.acousticPeakMs).toBe(1420);
    expect(decoded.timestampSec).toBe(1798801200);

    const path = reconstructPacketV2Path(decoded);
    expect(path.length).toBe(payload.pathDeltasMeters.length + 1);
    expect(path[path.length - 1]).toEqual(payload.position);

    // Overflow MUST throw unless allowOldestTrim: true
    const manyDeltas = Array.from({ length: 24 }, (_, idx) => ({
      dEastMeters: 10 + idx,
      dNorthMeters: -15 - idx,
    }));
    const oversized = { ...payload, pathDeltasMeters: manyDeltas };
    expect(() => encodeOfflinePacketV2(oversized)).toThrow(/exceeds 160 GSM-7 septets/i);

    const trimmed = encodeOfflinePacketV2(oversized, { allowOldestTrim: true });
    expect(trimmed.gsm7Septets).toBeLessThanOrEqual(160);
    expect(trimmed.truncatedWaypoints).toBeGreaterThan(0);
    const decodedTrimmed = decodeOfflinePacketV2(trimmed.packet);
    // Must drop OLDEST deltas first and preserve the NEWEST waypoints intact
    expect(decodedTrimmed.pathDeltasMeters).toEqual(manyDeltas.slice(trimmed.truncatedWaypoints));

    // Checksum tamper MUST be rejected
    const tampered = encoded.packet.replace("West creek", "East creek");
    expect(tampered).not.toBe(encoded.packet);
    expect(() => decodeOfflinePacketV2(tampered)).toThrow(/checksum/i);
  });
});

describe("Contract 14 — DJI .SRT Telemetry Parser & Calibrated Pinhole Ground Projection", () => {
  it("parses multi-block DJI .SRT text into finite local ENU samples with computed compass headings", () => {
    const origin = { latDeg: 37.1868, lonDeg: -121.5472 };
    const srtText = [
      "1",
      "00:00:00,000 --> 00:00:01,000",
      '<font size="28">[iso : 100] [shutter : 1/1000.0] [latitude: 37.186800] [longitude: -121.547200] [rel_alt: 65.0 abs_alt: 485.0]</font>',
      "",
      "2",
      "00:00:01,000 --> 00:00:02,000",
      '<font size="28">[iso : 100] [shutter : 1/1000.0] [latitude: 37.187800] [longitude: -121.547200] [rel_alt: 68.5 abs_alt: 488.5]</font>',
      "",
      "3",
      "00:00:02,000 --> 00:00:03,000",
      '<font size="28">[iso : 100] [shutter : 1/1000.0] [latitude: 37.187800] [longitude: -121.546000] [rel_alt: 70.0 abs_alt: 490.0]</font>',
      "",
      "4",
      "00:00:03,000 --> 00:00:04,000",
      '<font size="28">[iso : 100] [shutter : 1/1000.0] [latitude: 37.187800] [longitude: -121.544800] [rel_alt: 72.5 abs_alt: 492.5]</font>',
    ].join("\n");

    const samples = parseDjiSrtTelemetry(srtText, origin);
    expect(samples).toHaveLength(4);

    for (const s of samples) {
      expect(Number.isFinite(s.timeSec)).toBe(true);
      expect(Number.isFinite(s.position.eastMeters)).toBe(true);
      expect(Number.isFinite(s.position.northMeters)).toBe(true);
      expect(Number.isFinite(s.altitudeAglMeters)).toBe(true);
      expect(Number.isFinite(s.headingDeg)).toBe(true);
      expect(s.headingDeg).toBeGreaterThanOrEqual(0);
      expect(s.headingDeg).toBeLessThan(360);
    }

    // Block 1 sits on origin; block 2 flies due North (~110.6m); blocks 3-4 fly due East (~106m/s)
    expect(Math.hypot(samples[0]!.position.eastMeters, samples[0]!.position.northMeters)).toBeLessThan(0.1);
    expect(samples[0]!.altitudeAglMeters).toBeCloseTo(65.0, 4);
    expect(samples[1]!.position.northMeters).toBeCloseTo(110.574, 1);
    expect(samples[1]!.altitudeAglMeters).toBeCloseTo(68.5, 4);
    expect(samples[2]!.position.eastMeters).toBeGreaterThan(100);
    expect(samples[3]!.position.eastMeters).toBeGreaterThan(samples[2]!.position.eastMeters + 100);
    expect(samples[3]!.altitudeAglMeters).toBeCloseTo(72.5, 4);

    // Derived headings without explicit yaw: leg 1->2 due North (~0 deg), legs 2->3 and 3->4 due East (~90 deg)
    const northAngleErr = Math.min(samples[0]!.headingDeg, 360 - samples[0]!.headingDeg);
    expect(northAngleErr).toBeLessThan(1.0);
    expect(Math.abs(samples[1]!.headingDeg - 90)).toBeLessThan(1.0);
    expect(Math.abs(samples[2]!.headingDeg - 90)).toBeLessThan(1.0);
    expect(Math.abs(samples[3]!.headingDeg - 90)).toBeLessThan(1.0);
  });

  it("projects nadir optical center (0.5, 0.5) within < 0.1m, scales footprint quadratically with AGL, and clamps shallow -10 deg pitch cleanly", () => {
    const canyon = createSyntheticCanyonTerrain();
    const nadirSample: DroneTelemetrySample = {
      timeSec: 12,
      position: { eastMeters: -140, northMeters: 235 },
      altitudeAglMeters: 65,
      headingDeg: 137,
      gimbalPitchDeg: -90,
      fovHorizontalDeg: 78,
      fovVerticalDeg: 50,
    };

    const projectedCenter = projectImagePointToGround(nadirSample, 0.5, 0.5);
    const centerErrMeters = Math.hypot(
      projectedCenter.eastMeters - nadirSample.position.eastMeters,
      projectedCenter.northMeters - nadirSample.position.northMeters
    );
    expect(centerErrMeters).toBeLessThan(0.1);

    const nadirFp = projectCameraFootprint(canyon, nadirSample);
    expect(
      Math.hypot(
        nadirFp.center.eastMeters - nadirSample.position.eastMeters,
        nadirFp.center.northMeters - nadirSample.position.northMeters
      )
    ).toBeLessThan(0.1);

    // Quadratic area scaling: 2x AGL (50m -> 100m) yields ~4x ground footprint area
    const fp50 = projectCameraFootprint(canyon, {
      ...nadirSample,
      altitudeAglMeters: 50,
      gimbalPitchDeg: -82,
    });
    const fp100 = projectCameraFootprint(canyon, {
      ...nadirSample,
      altitudeAglMeters: 100,
      gimbalPitchDeg: -82,
    });
    expect(fp50.footprintAreaKm2).toBeGreaterThan(0);
    expect(fp100.footprintAreaKm2 / fp50.footprintAreaKm2).toBeCloseTo(4.0, 2);

    // Shallow gimbal pitch (-10 deg with 50 deg VFOV looks above horizon on upper frame) clamps without Infinity/NaN
    const shallowSample: DroneTelemetrySample = {
      ...nadirSample,
      altitudeAglMeters: 65,
      gimbalPitchDeg: -10,
    };
    const shallowFp = projectCameraFootprint(canyon, shallowSample);
    const maxHorizBound = 6 * shallowSample.altitudeAglMeters;

    expect(shallowFp.corners).toHaveLength(4);
    for (const corner of [...shallowFp.corners, shallowFp.center]) {
      expect(Number.isFinite(corner.eastMeters)).toBe(true);
      expect(Number.isFinite(corner.northMeters)).toBe(true);
      const horizDist = Math.hypot(
        corner.eastMeters - shallowSample.position.eastMeters,
        corner.northMeters - shallowSample.position.northMeters
      );
      expect(horizDist).toBeLessThanOrEqual(maxHorizBound + 1e-6);
    }
    expect(Number.isFinite(shallowFp.footprintAreaKm2)).toBe(true);
    expect(shallowFp.footprintAreaKm2).toBeGreaterThan(0);
    expect(Number.isFinite(shallowFp.widthMeters) && shallowFp.widthMeters > 0).toBe(true);
    expect(Number.isFinite(shallowFp.heightMeters) && shallowFp.heightMeters > 0).toBe(true);
  });
});

describe("Contract 15 — Canopy-Aware Aerial Footprint Erasure & Multi-Frame Sun-Glare Rejection", () => {
  it("yields > 2.5x higher effectiveAerialPod on 5% open meadow than 85% dense forest and conserves probability within 1e-9 on erasure", () => {
    const baseCanyon = createSyntheticCanyonTerrain();
    const openMeadow = {
      ...baseCanyon,
      canopyDensity: new Float32Array(baseCanyon.canopyDensity.length).fill(0.05),
    };
    const denseForest = {
      ...baseCanyon,
      canopyDensity: new Float32Array(baseCanyon.canopyDensity.length).fill(0.85),
    };

    const sample: DroneTelemetrySample = {
      timeSec: 5,
      position: { eastMeters: 0, northMeters: 150 },
      altitudeAglMeters: 65,
      headingDeg: 180,
      gimbalPitchDeg: -85,
      fovHorizontalDeg: 78,
      fovVerticalDeg: 50,
    };

    const openFp = projectCameraFootprint(openMeadow, sample);
    const denseFp = projectCameraFootprint(denseForest, sample);
    expect(openFp.meanCanopyDensity).toBeCloseTo(0.05, 2);
    expect(denseFp.meanCanopyDensity).toBeCloseTo(0.85, 2);
    expect(openFp.effectiveAerialPod).toBeGreaterThan(denseFp.effectiveAerialPod * 2.5);

    // Apply aerial footprint erasure on live digital twin and verify exact conservation & monotonic POS
    const twin = new LostPersonDigitalTwin({
      terrain: baseCanyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 0, northMeters: 150 },
      agentCount: 6000,
      seed: 1515,
    });
    twin.stepMinutes(25, DEFAULT_WEATHER);
    const hotspots = twin.getHotspots(4);
    expect(hotspots.length).toBeGreaterThanOrEqual(2);

    const posBefore1 = twin.cumulativePos;
    const fp1 = projectCameraFootprint(baseCanyon, {
      ...sample,
      position: hotspots[0]!.point,
    });
    const res1 = twin.applyAerialFootprintErasure(fp1);
    expect(res1.cellsSwept).toBeGreaterThan(0);
    expect(res1.deltaPos).toBeGreaterThan(0);
    expect(twin.cumulativePos).toBeGreaterThan(posBefore1);
    expect(twin.cumulativePos).toBeCloseTo(posBefore1 + res1.deltaPos, 12);

    let sum1 = 0;
    for (let i = 0; i < twin.poaGrid.length; i++) sum1 += twin.poaGrid[i]!;
    expect(Math.abs(sum1 + twin.exitedProbability - 1.0)).toBeLessThanOrEqual(1e-9);
    expect(twin.auditConservation(1e-9).isConserved).toBe(true);

    // Second erasure pass must increase cumulativePos monotonically and preserve 1.000000 ± 1e-9
    const posBefore2 = twin.cumulativePos;
    const fp2 = projectCameraFootprint(baseCanyon, {
      ...sample,
      timeSec: 12,
      position: hotspots[1]!.point,
    });
    const res2 = twin.applyAerialFootprintErasure(fp2);
    expect(res2.cellsSwept).toBeGreaterThan(0);
    expect(res2.deltaPos).toBeGreaterThan(0);
    expect(twin.cumulativePos).toBeGreaterThan(posBefore2);

    let sum2 = 0;
    for (let i = 0; i < twin.poaGrid.length; i++) sum2 += twin.poaGrid[i]!;
    expect(Math.abs(sum2 + twin.exitedProbability - 1.0)).toBeLessThanOrEqual(1e-9);
    expect(twin.auditConservation(1e-9).isConserved).toBe(true);
  });

  it("quarantines single-frame sun glare while locking 3-frame anomalies, splits canopy modalities, and plans finite drone corridors", () => {
    const boxes: FrameAnomalyBox[] = [
      {
        boxId: "glare-1",
        frameIndex: 1,
        timeSec: 1.0,
        imageX: 0.82,
        imageY: 0.19,
        widthNorm: 0.03,
        heightNorm: 0.03,
        colorContrastScore: 0.91,
        pixelArea: 260,
        projectedPoint: { eastMeters: 420, northMeters: -310 },
        labelHint: "specular creek glare",
      },
      {
        boxId: "target-f1",
        frameIndex: 1,
        timeSec: 1.0,
        imageX: 0.48,
        imageY: 0.52,
        widthNorm: 0.04,
        heightNorm: 0.04,
        colorContrastScore: 0.87,
        pixelArea: 380,
        projectedPoint: { eastMeters: -120, northMeters: 160 },
        labelHint: "bright orange jacket",
      },
      {
        boxId: "target-f2",
        frameIndex: 2,
        timeSec: 2.0,
        imageX: 0.5,
        imageY: 0.51,
        widthNorm: 0.04,
        heightNorm: 0.04,
        colorContrastScore: 0.89,
        pixelArea: 410,
        projectedPoint: { eastMeters: -114, northMeters: 165 },
        labelHint: "bright orange jacket",
      },
      {
        boxId: "target-f3",
        frameIndex: 3,
        timeSec: 3.0,
        imageX: 0.51,
        imageY: 0.49,
        widthNorm: 0.04,
        heightNorm: 0.04,
        colorContrastScore: 0.9,
        pixelArea: 395,
        projectedPoint: { eastMeters: -125, northMeters: 154 },
        labelHint: "bright orange jacket",
      },
    ];

    const clustered = clusterMultiFrameDetections(boxes, {
      clusterRadiusMeters: 32,
      minFramesForPersistence: 2,
    });
    expect(clustered.singleFrameGlareCount).toBe(1);
    expect(clustered.tracks).toHaveLength(2);

    const persistentTrack = clustered.tracks.find((t) => t.frameHits === 3);
    const glareTrack = clustered.tracks.find((t) => t.frameHits === 1);
    expect(persistentTrack).toBeDefined();
    expect(persistentTrack!.disposition).toBe("uncertain_preview");
    expect(persistentTrack!.geminiVerified).toBe(false);
    expect(
      Math.hypot(
        persistentTrack!.projectedPoint.eastMeters - -120,
        persistentTrack!.projectedPoint.northMeters - 160
      )
    ).toBeLessThan(10);

    expect(glareTrack).toBeDefined();
    expect(glareTrack!.disposition).toBe("quarantined");

    // Multi-modal canopy allocation routes open terrain to drones and dense canopy to Foot/K9
    const canyon = createSyntheticCanyonTerrain();
    const twin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 350, northMeters: 0 },
      agentCount: 5000,
      seed: 1542,
    });
    twin.stepMinutes(45, DEFAULT_WEATHER);

    const split = computeMultiModalCanopySplit(canyon, twin.poaGrid, 0.24);
    expect(split.openTerrainPoaMass).toBeGreaterThan(0.05);
    expect(split.denseCanopyPoaMass).toBeGreaterThan(0.05);
    expect(split.openTerrainPoaMass + split.denseCanopyPoaMass).toBeCloseTo(
      twin.auditConservation().poaGridSum,
      9
    );
    expect(split.aerialClearedAreaKm2).toBeCloseTo(0.24, 6);
    expect(split.droneRecommendedSectors.length).toBeGreaterThanOrEqual(1);
    expect(split.footK9CanopySectors.length).toBeGreaterThanOrEqual(1);

    for (const sector of split.droneRecommendedSectors) {
      const cell = pointToCellIndex(canyon, sector.eastMeters, sector.northMeters);
      expect(cell.inBounds).toBe(true);
      expect(canyon.canopyDensity[cell.index]!).toBeLessThan(0.42);
    }
    for (const sector of split.footK9CanopySectors) {
      const cell = pointToCellIndex(canyon, sector.eastMeters, sector.northMeters);
      expect(cell.inBounds).toBe(true);
      expect(canyon.canopyDensity[cell.index]!).toBeGreaterThanOrEqual(0.42);
    }

    // Optimal drone corridor path yields valid finite telemetry waypoints in bounds
    const corridor = generateOptimalDroneCorridorPath(canyon, twin.poaGrid, {
      altitudeAglMeters: 65,
      maxWaypoints: 16,
    });
    expect(corridor).toHaveLength(16);
    const maxEast = canyon.minEastMeters + canyon.cols * canyon.cellSizeMeters;
    const maxNorth = canyon.minNorthMeters + canyon.rows * canyon.cellSizeMeters;

    for (let i = 0; i < corridor.length; i++) {
      const wp = corridor[i]!;
      expect(Number.isFinite(wp.timeSec)).toBe(true);
      expect(Number.isFinite(wp.position.eastMeters)).toBe(true);
      expect(Number.isFinite(wp.position.northMeters)).toBe(true);
      expect(wp.position.eastMeters).toBeGreaterThanOrEqual(canyon.minEastMeters);
      expect(wp.position.eastMeters).toBeLessThanOrEqual(maxEast);
      expect(wp.position.northMeters).toBeGreaterThanOrEqual(canyon.minNorthMeters);
      expect(wp.position.northMeters).toBeLessThanOrEqual(maxNorth);
      expect(wp.altitudeAglMeters).toBe(65);
      expect(Number.isFinite(wp.headingDeg) && wp.headingDeg >= 0 && wp.headingDeg < 360).toBe(true);
      expect(Number.isFinite(wp.gimbalPitchDeg)).toBe(true);
      expect(Number.isFinite(wp.fovHorizontalDeg) && wp.fovHorizontalDeg > 0).toBe(true);
      expect(Number.isFinite(wp.fovVerticalDeg) && wp.fovVerticalDeg > 0).toBe(true);
      if (i > 0) {
        expect(wp.timeSec).toBeGreaterThan(corridor[i - 1]!.timeSec);
      }
    }
  });
});

describe("Contract 16 — Hardware-Honest Relay Range Profiles", () => {
  it("enforces monotonic coverage starlink_wifi <= outdoor_ap <= lora_vhf and ZERO cells beyond 45m gain signal under starlink_wifi", () => {
    expect(RELAY_HARDWARE_PROFILES.starlink_wifi.maxRangeMeters).toBe(45);
    expect(RELAY_HARDWARE_PROFILES.starlink_outdoor_ap.maxRangeMeters).toBe(500);
    expect(RELAY_HARDWARE_PROFILES.starlink_lora_vhf.maxRangeMeters).toBe(4000);

    const canyon = createSyntheticCanyonTerrain({ cols: 48, rows: 48, cellSizeMeters: 50 });
    const twin = new LostPersonDigitalTwin({
      terrain: canyon,
      profile: LOST_PERSON_PROFILES.hiker,
      ipp: { eastMeters: 150, northMeters: 100 },
      agentCount: 2000,
      seed: 1616,
    });
    twin.stepMinutes(35, DEFAULT_WEATHER);

    const existingTowers = [{ position: { eastMeters: -1500, northMeters: 0 }, antennaHeightMeters: 25 }];

    const wifi = optimizeRidgeRelayPlacement({
      terrain: canyon,
      poaGrid: twin.poaGrid,
      existingTowers,
      hardwareProfile: "starlink_wifi",
      candidateCount: 10,
    });
    const ap = optimizeRidgeRelayPlacement({
      terrain: canyon,
      poaGrid: twin.poaGrid,
      existingTowers,
      hardwareProfile: "starlink_outdoor_ap",
      candidateCount: 10,
    });
    const lora = optimizeRidgeRelayPlacement({
      terrain: canyon,
      poaGrid: twin.poaGrid,
      existingTowers,
      hardwareProfile: "starlink_lora_vhf",
      candidateCount: 10,
    });

    expect(wifi.hardwareProfile).toBe("starlink_wifi");
    expect(wifi.maxRangeMeters).toBe(45);
    expect(ap.hardwareProfile).toBe("starlink_outdoor_ap");
    expect(ap.maxRangeMeters).toBe(500);
    expect(lora.hardwareProfile).toBe("starlink_lora_vhf");
    expect(lora.maxRangeMeters).toBe(4000);

    // Strict range monotonicity across hardware tiers
    expect(wifi.optimizedCoverageFractionOfPoa).toBeLessThanOrEqual(ap.optimizedCoverageFractionOfPoa);
    expect(ap.optimizedCoverageFractionOfPoa).toBeLessThanOrEqual(lora.optimizedCoverageFractionOfPoa);
    expect(lora.optimizedCoverageFractionOfPoa).toBeGreaterThan(wifi.optimizedCoverageFractionOfPoa);

    // ZERO cells farther than 45m from the recommended relay point may gain signal under starlink_wifi
    let wifiLeakedCellsBeyond45m = 0;
    for (let i = 0; i < wifi.optimizedSignalGrid.length; i++) {
      const pt = cellIndexToLocalCenter(canyon, i);
      const dist = Math.hypot(
        pt.eastMeters - wifi.recommendedRelayPoint.eastMeters,
        pt.northMeters - wifi.recommendedRelayPoint.northMeters
      );
      const gain = (wifi.optimizedSignalGrid[i] ?? 0) - (wifi.baselineSignalGrid[i] ?? 0);
      if (dist > 45 && gain > 1e-6) {
        wifiLeakedCellsBeyond45m++;
      }
    }
    expect(wifiLeakedCellsBeyond45m).toBe(0);

    // Outdoor sector AP must also strictly respect its 500m range cap
    let apLeakedCellsBeyond500m = 0;
    for (let i = 0; i < ap.optimizedSignalGrid.length; i++) {
      const pt = cellIndexToLocalCenter(canyon, i);
      const dist = Math.hypot(
        pt.eastMeters - ap.recommendedRelayPoint.eastMeters,
        pt.northMeters - ap.recommendedRelayPoint.northMeters
      );
      const gain = (ap.optimizedSignalGrid[i] ?? 0) - (ap.baselineSignalGrid[i] ?? 0);
      if (dist > 500 && gain > 1e-6) {
        apLeakedCellsBeyond500m++;
      }
    }
    expect(apLeakedCellsBeyond500m).toBe(0);
  });
});
